/*
This file is part of diffmicro.

    Diffmicro is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Diffmicro is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Diffmicro.  If not, see <https://www.gnu.org/licenses/>.
*/

/*!
\file diffmicro_progress.h
Run control for programs that drive diffmicro (GUI, scripts): progress lines, exit codes, stop request.

MACHINE-READABLE OUTPUT (option --progress)
With --progress the program writes, besides its usual text, lines that start with '@' on the standard output.
Each one is a complete line, flushed when written; other lines are human-readable text and must be ignored by a parser.
Fields are separated by one space; the last field of @result (file=) and of @error (msg=) runs to the end of the line
(paths and messages may contain spaces).

  @progress stage=<stage> done=<n> total=<N>
      <stage> is one of
        load         reading the images (and their FFT where the two are done together)
        fft          FFT of the images (when separate from the reading; not used by the current paths)
        correlation  differences / time correlation of the image FFTs
        azimuthal    per-lag outputs: azimuthal averages and spectrum files
        write        final output files (image means, azimuthal averages, time sequence, log)
      Not every path has every stage, and stages may alternate (e.g. load and correlation once per group of
      wavevectors), but done never decreases within a stage, the first line of a stage is always written and the
      last line of a stage always has done = total. Lines are rate limited (at most about 20 per second).
      Paths: FIFO (CPU/GPU): correlation, azimuthal, write. Time correlation CPU and legacy GPU: load, correlation,
      azimuthal, write. Time correlation GPU pipeline: load, correlation, azimuthal, write.
  @result kind=<kind> file=<path>
      an output file has its final name and content (it is written after the final rename, see OUTPUT FILES).
      <kind>: spectra (one line per spectrum file), azimuthal, means, time_sequence, log. All @result lines of a
      successful run come at its end, after the last @progress line and before "@done status=ok".
  @error msg=<text>
      the reason of a failure (also written to the standard error, as before).
  @done status=<status>
      last line of the run. <status>: ok, invalid (configuration / usage), error (runtime), stopped.
      With --check: ok or invalid.

EXIT CODES (also without --progress)
  0 ok, 1 invalid configuration or command line, 2 runtime error (CUDA, memory allocation, reading/writing files),
  3 stopped by the user (SIGINT/SIGTERM; on Windows Ctrl-C / Ctrl-Break).

STOP
SIGINT and SIGTERM (Windows: CTRL_C_EVENT, CTRL_BREAK_EVENT through SetConsoleCtrlHandler) only set a flag (the stop
flag of the run, run_control::stop_flag; a program running the engine in a thread sets the same flag through
dm::engine::request_stop). The flag is checked at safe points (per image or per batch of each computation path). When
it is found set, the run removes its temporary files (see OUTPUT FILES), writes "@done status=stopped" and ends with
code 3.
A second signal while the first one is being handled terminates the program at once (default action), and so does a
signal that arrives before the handlers exist. They are installed first thing in main(), and on Linux (ELF) already
from the .preinit_array of the executable, before the constructors of the shared libraries; what remains is the time
the dynamic loader needs to map and relocate the libraries (CUDA, OpenCV, Qt...): about 10-40 ms here, depending
on the load of the machine. A program that drives diffmicro should therefore send its first SIGTERM only after the
first output line (diffmicro-gui does: dmgui_backend.h, stop_defer_max_ms).
Latency: the GPU time-correlation pipeline queues its correlation batches asynchronously, so a stop requested
during that stage is acted upon when the queued GPU work has finished (well below a second for 2000 x 512^2).
The last safe point is before the log is written: a stop requested later is ignored and the run completes.

OUTPUT FILES (spectra <name>_spectrum_<lag>.mat, <name>_dinamics.mat, <name>_average.vet, <name>_time_sequence.txt,
<name>_log.txt)
A run writes every output file under a temporary name in the output folder, <final name>.part (output_open), and renames
them to their final names only when the whole run has succeeded (outputs_commit, at the end of main, after the log has
been written): spectra in the order in which they were written, then image means, azimuthal averages, time sequence,
and the log last. Each rename replaces an older file of the same name at once (same folder, so the same file system:
rename() on POSIX, MoveFileEx(MOVEFILE_REPLACE_EXISTING) on Windows); "@result" is written right after each rename.
A run that ends with code 2 or 3 removes only its own temporary files (the .part files it created and its
<name>_spectrum_<lag>_partial.tmp files, see writeappend_partial_lutpw): results of earlier runs in the output folder
are not modified. If a rename fails (code 2), the files of the @result lines already written (also listed on the
standard error) hold the results of this run, the other final names keep their previous content (or do not exist),
and the remaining .part files are removed.
A process killed without the chance to clean up (SIGKILL, power loss) can leave .part and _partial.tmp files; the
next run with the same configuration overwrites them, and they can be deleted at any time.
*/

#ifndef _DIFFMICRO_PROGRESS_H_
#define _DIFFMICRO_PROGRESS_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

enum diffmicro_exit_code
{
	DIFFMICRO_EXIT_OK = 0,
	DIFFMICRO_EXIT_INVALID = 1,
	DIFFMICRO_EXIT_RUNTIME = 2,
	DIFFMICRO_EXIT_STOPPED = 3
};

/*!Version string: git describe of the sources at build time (CMake build), else DIFFMICRO_VERSION_BASE.*/
const char* diffmicro_version();

/*!
Run control of one run (member rc of dm_context, diffmicro_context.h): where the text goes, the '@' lines, the
progress state, the output files of the run and the stop request. Before, these were global (one run per process).

The members marked "settings" are set before the run; the others are the state of the run.
The progress functions and the file registry are thread safe (worker threads of a run may call them).
*/
struct run_control
{
	//---- settings
	/*!standard output and error of the run (std::cout / std::cerr for the command-line program)*/
	std::ostream *out = &std::cout;
	std::ostream *err = &std::cerr;
	/*!write the '@' lines on *out (option --progress)*/
	bool progress_lines = false;
	/*!stop request: the run ends at its next safe point when *stop_flag is true (nullptr: never). The command-line
	program sets it from its SIGINT / SIGTERM handler, the engine from engine::request_stop.*/
	const std::atomic<bool> *stop_flag = nullptr;
	/*!a second stop flag (the engine's own flag when the caller also passes one); nullptr: none*/
	const std::atomic<bool> *stop_flag_2 = nullptr;
	/*!optional receivers of the protocol events (also without progress_lines); called with the progress mutex held
	(they must not call back into the run control), from the thread that reports the event*/
	std::function<void(const std::string &stage, std::uint64_t done, std::uint64_t total)> on_progress;
	std::function<void(const std::string &kind, const std::string &file)> on_result;
	std::function<void(const std::string &msg)> on_error;
	std::function<void(const std::string &status)> on_done;

	//---- state of the run
	struct stage_state
	{
		bool started = false;
		bool finished = false;
		std::uint64_t last_done = 0;
	};
	/*!one '@' line at a time, and the stage table*/
	std::mutex mutex;
	std::map<std::string, stage_state> stages;
	std::chrono::steady_clock::time_point last_line;
	/*!files of the run (see OUTPUT FILES above)*/
	struct output_entry
	{
		std::string kind;  // @result kind
		std::string final_name;
		std::string temp_name;
	};
	std::mutex files_mutex;
	std::vector<output_entry> outputs;   // registered outputs not yet renamed
	std::vector<std::string> temps;      // temporary working files (_partial.tmp) still present
	size_t committed = 0;                // outputs renamed to their final names
	/*!the run has ended (run_end_cleanup): no file can be created any more*/
	bool closed = false;
};

/*!
The end of a run before its normal end, thrown by run_exit / run_fail / run_checkpoint and caught by the function that
runs the computation (diffmicro_run, power_spectra.h), which then calls run_end_cleanup. It is not derived from
std::exception, so that no "catch (std::exception&)" of the computation can take it. Thrown only by the thread that
runs the computation (worker threads report errors to it; they are joined before the exception leaves their scope).
*/
struct run_end
{
	int code;
	/*!message for std::cerr and @error ("" for none)*/
	std::string msg;
};

/*!Progress of a stage (rate limited, see the file comment). Thread safe.*/
void progress_update(run_control &rc, const char* stage, std::uint64_t done, std::uint64_t total);
/*!Last line of a stage: done = total (written once per stage).*/
void progress_finish(run_control &rc, const char* stage, std::uint64_t total);
/*!An output file has been written.*/
void progress_result(run_control &rc, const char* kind, const std::string& file);
/*!The reason of a failure (only the '@error' line: the caller writes the message to the error stream as usual).*/
void progress_error(run_control &rc, const std::string& msg);
/*!Last line of the run.*/
void progress_done(run_control &rc, const char* status);

/*!true once a stop has been requested.*/
bool stop_requested(const run_control &rc);

/*!Temporary name of the output file final_name: final_name + ".part".*/
std::string output_temp_name(const std::string& final_name);
/*!Creates (truncates) the temporary file of the output final_name and opens it with mode ("wb", or "w" for text files),
and registers it for outputs_commit (kind: the @result kind) and for removal by run_end_cleanup. NULL if it cannot be
opened. Thread safe. A file registered twice is committed once.*/
FILE* output_open(run_control &rc, const char* kind, const std::string& final_name, const char* mode);
/*!Writes text to the output final_name through output_open (text mode). false on failure.*/
bool output_write_text(run_control &rc, const char* kind, const std::string& final_name, const std::string& text);
/*!Opens a temporary working file of the run that is not an output (e.g. *_partial.tmp) and registers it for removal
by run_end_cleanup. NULL if it cannot be opened. Thread safe.*/
FILE* temp_open(run_control &rc, const std::string& name, const char* mode);
/*!Removes a temporary working file opened with temp_open and forgets it.*/
void temp_remove(run_control &rc, const std::string& name);
/*!End of a successful run: renames every registered output to its final name (registration order, the log last),
writes @result for each one, removes any temporary working file left. A failed rename ends the run with code 2.*/
void outputs_commit(run_control &rc);
/*!Safe point: ends the run with code 3 (throws run_end) if a stop was requested.*/
void run_checkpoint(run_control &rc);
/*!Ends the run with code (throws run_end); msg (may be empty) goes to the error stream and to @error.*/
[[noreturn]] void run_exit(int code, const std::string& msg);
/*!Runtime error (code 2).*/
[[noreturn]] void run_fail(const std::string& msg);
/*!After a run_end: removes the temporary files of the run (codes 2 and 3), writes the message, @error and @done,
flushes the streams. Returns the exit code. After it no file of the run can be created (output_open / temp_open fail).*/
int run_end_cleanup(run_control &rc, int code, const std::string& msg);

#endif
