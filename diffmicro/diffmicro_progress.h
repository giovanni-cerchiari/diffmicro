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
      an output file has been written completely. <kind>: spectra (one line per spectrum file), azimuthal,
      means, time_sequence, log.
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
the output files of the run (see run_arm_cleanup), writes "@done status=stopped" and exits with code 3.
A second signal while the first one is being handled terminates the program at once (default action), and so does a
signal that arrives before main() has installed the handlers (the first tens of milliseconds, while libraries load).
Latency: the GPU time-correlation pipeline queues its correlation batches asynchronously, so a stop requested
during that stage is acted upon when the queued GPU work has finished (well below a second for 2000 x 512^2).
Before the computation starts (configuration, GPU initialization) a stop leaves the output folder untouched.
A runtime error during the computation removes the output files in the same way and exits with code 2.
Policy: after exit code 2 or 3 none of the output files of the configuration exists (spectra, partial temporary
files, azimuthal averages, image means, time sequence, log), also not older files with the same names, which the
run had started to replace; what is left in the output folder can never be mistaken for a complete result.
*/

#ifndef _DIFFMICRO_PROGRESS_H_
#define _DIFFMICRO_PROGRESS_H_

#include <cstdint>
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

/*!From now on a failed or stopped run removes the output files of the configuration loaded in useri
(called when the computation starts, after the memory allocation).*/
void run_arm_cleanup();
/*!Safe point: exits with code 3 if a stop was requested.*/
void run_checkpoint();
/*!Ends the program: removes the outputs if armed (codes 2 and 3), writes @error / @done, flushes, exits with code.
msg (may be empty) goes to std::cerr and to @error.*/
[[noreturn]] void run_exit(int code, const std::string& msg);
/*!Runtime error (code 2).*/
[[noreturn]] void run_fail(const std::string& msg);

#endif
