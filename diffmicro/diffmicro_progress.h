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
SIGINT and SIGTERM (Windows: CTRL_C_EVENT, CTRL_BREAK_EVENT through SetConsoleCtrlHandler) only set a flag. The flag is
checked at safe points (per image or per batch of each computation path). When it is found set, the program removes
the temporary files of the run (see OUTPUT FILES), writes "@done status=stopped" and exits with code 3.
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

#include <cstdint>
#include <cstdio>
#include <string>

enum diffmicro_exit_code
{
	DIFFMICRO_EXIT_OK = 0,
	DIFFMICRO_EXIT_INVALID = 1,
	DIFFMICRO_EXIT_RUNTIME = 2,
	DIFFMICRO_EXIT_STOPPED = 3
};

/*!Version string: git describe of the sources at build time (CMake build), else DIFFMICRO_VERSION_BASE.*/
const char* diffmicro_version();

/*!Enables the '@' lines (option --progress). Without it all progress_* functions write nothing.*/
void progress_enable(bool flg);
bool progress_enabled();

/*!Progress of a stage (rate limited, see the file comment). Thread safe.*/
void progress_update(const char* stage, std::uint64_t done, std::uint64_t total);
/*!Last line of a stage: done = total (written once per stage).*/
void progress_finish(const char* stage, std::uint64_t total);
/*!An output file has been written.*/
void progress_result(const char* kind, const std::string& file);
/*!The reason of a failure (only the '@error' line: the caller writes the message to std::cerr as usual).*/
void progress_error(const std::string& msg);
/*!Last line of the run.*/
void progress_done(const char* status);

/*!Installs the SIGINT/SIGTERM (Windows: console control) handlers that request a stop.*/
void stop_handlers_install();
/*!true once a stop has been requested.*/
bool stop_requested();

/*!Temporary name of the output file final_name: final_name + ".part".*/
std::string output_temp_name(const std::string& final_name);
/*!Creates (truncates) the temporary file of the output final_name and opens it with mode ("wb", or "w" for text files),
and registers it for outputs_commit (kind: the @result kind) and for removal by run_exit. NULL if it cannot be opened.
Thread safe. A file registered twice is committed once.*/
FILE* output_open(const char* kind, const std::string& final_name, const char* mode);
/*!Writes text to the output final_name through output_open (text mode). false on failure.*/
bool output_write_text(const char* kind, const std::string& final_name, const std::string& text);
/*!Opens a temporary working file of the run that is not an output (e.g. *_partial.tmp) and registers it for removal
by run_exit. NULL if it cannot be opened. Thread safe.*/
FILE* temp_open(const std::string& name, const char* mode);
/*!Removes a temporary working file opened with temp_open and forgets it.*/
void temp_remove(const std::string& name);
/*!End of a successful run: renames every registered output to its final name (registration order, the log last),
writes @result for each one, removes any temporary working file left. A failed rename ends the program with code 2.*/
void outputs_commit();
/*!Safe point: exits with code 3 if a stop was requested.*/
void run_checkpoint();
/*!Ends the program: removes the temporary files of the run (codes 2 and 3), writes @error / @done, flushes, exits with code.
msg (may be empty) goes to std::cerr and to @error.*/
[[noreturn]] void run_exit(int code, const std::string& msg);
/*!Runtime error (code 2).*/
[[noreturn]] void run_fail(const std::string& msg);

#endif
