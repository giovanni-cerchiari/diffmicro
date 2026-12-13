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
\file diffmicro_engine.h
Library API of the diffmicro computation (diffmicro_core): configure a run, run it, follow it, stop it.

Used by the command-line program (diffmicro.cpp) and by diffmicro-gui when it runs the computation in its own process
(execution model (b) of the GUI plan: gui/src/dmgui_inprocess_backend.*). This header needs only the C++ standard
library and the format library (dmf); no CUDA / FFTW / OpenCV header.

    dm::engine e;
    dm::run_callbacks cb;
    cb.text = [](const std::string &line, bool is_stderr) { ... };          // the text diffmicro prints
    cb.progress = [](const std::string &stage, std::uint64_t done, std::uint64_t total) { ... };
    e.set_callbacks(cb);
    if (e.configure_file("user.txt")) {
        int code = e.run();               // blocks; 0 ok, 2 error, 3 stopped (DIFFMICRO_EXIT_*)
    }
    // from another thread: e.request_stop();

A run produces exactly the files, the text and the protocol events ('@' lines of diffmicro --progress, see
diffmicro_progress.h) of the command-line program with the same configuration: the program is itself a client of
this API (parse arguments -> configure -> engine::run(context) -> exit code).

THREADS
- run() blocks until the run has ended and must be called by one thread at a time per engine; configure*(),
  set_*() must not be called while run() is in progress.
- request_stop() may be called from any thread at any time (it sets an atomic flag); the run ends at its next safe
  point with code 3 (DIFFMICRO_EXIT_STOPPED): the temporary files of the run are removed, earlier results in the
  output folder are untouched (as for SIGTERM to the program).
- Every callback (run_callbacks, live_observer) is called from the thread that called run() (the text callback also
  from the image-decoding threads of a run, serialized by the engine). Callbacks must return quickly, must not throw,
  and must not call run() / configure*(); request_stop() is allowed.
- ONE RUN AT A TIME PER PROCESS: the CUDA and FFTW code of the computation is not safe against a second run in the same
  process (FFTW planner, device selection, device memory sized from the free memory). run() therefore takes a
  process-wide lock; a run() while another engine is running in the same process returns DIFFMICRO_EXIT_RUNTIME at
  once, with the error "another diffmicro run is in progress in this process" (nothing is computed or written).
- A run leaves no state behind: every buffer, plan and counter belongs to the run's context (diffmicro_context.h),
  created by run() and destroyed when it returns. Two runs of the same configuration give identical files.

CRASH ISOLATION
The computation runs in the caller's process. A crash in it (CUDA driver fault, out-of-memory kill, a bug) ends the
whole program, e.g. diffmicro-gui with its windows. Programs that must survive such failures run the command-line
program as a separate process instead (diffmicro-gui: execution "separate process").
*/

#ifndef _DIFFMICRO_ENGINE_H_
#define _DIFFMICRO_ENGINE_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "diffmicro_live.h"

namespace dmf { class config_document; struct user_config; }
struct dm_context;
struct diffmicro_display_backend;

namespace dm {

/*!command-line style field overrides (diffmicro --set field=value)*/
typedef std::vector< std::pair<std::string, std::string> > field_overrides;

/*!Receivers of what a run reports. Every member is optional.*/
struct run_callbacks
{
	/*!a line of the text the run prints (the standard output / error of the command-line program), without the line
	end. With run_options::progress_lines the '@' lines of the protocol are among them.*/
	std::function<void(const std::string &line, bool is_stderr)> text;
	/*!@progress: same stages, counts and rate limit as the '@progress' lines*/
	std::function<void(const std::string &stage, std::uint64_t done, std::uint64_t total)> progress;
	/*!@result: an output file has its final name*/
	std::function<void(const std::string &kind, const std::string &file)> result;
	/*!@error*/
	std::function<void(const std::string &msg)> error;
	/*!@done: ok, error, stopped (and invalid for a configuration refused by run())*/
	std::function<void(const std::string &status)> done;
};

/*!How a run reports and what it may use.*/
struct run_options
{
	/*!write the '@' lines (diffmicro --progress) into the text output*/
	bool progress_lines = false;
	/*!streams for the text output; nullptr: the text goes to run_callbacks::text (discarded without it)*/
	std::ostream *out = nullptr;
	std::ostream *err = nullptr;
	/*!an additional stop flag read by the run (the command-line program passes the flag set by its signal handlers);
	request_stop() works in any case*/
	const std::atomic<bool> *stop_flag = nullptr;
	/*!GRAPH_MODE windows (the OpenCV displays of the command-line program); nullptr: GRAPH_MODE 1 runs without graphs*/
	const diffmicro_display_backend *graph_backend = nullptr;
	/*!live views (nullptr: none) and their rate*/
	live_observer *live = nullptr;
	live_settings live_rate;
};

class engine
{
public:
	engine();
	~engine();
	engine(const engine &) = delete;
	engine &operator=(const engine &) = delete;

	/*!Reads and validates a configuration file (user.txt), applying the overrides. The messages (errors, warnings, the
	summary of a valid file) go to the text output, as for the command-line program. false if invalid (errors()).
	The "start" field is not used: run() always runs.*/
	bool configure_file(const std::string &path, const field_overrides &overrides = field_overrides());
	/*!As configure_file, for a document in memory (e.g. the form of a GUI; relative paths are relative to the current
	directory of the process).*/
	bool configure_document(const dmf::config_document &doc, const field_overrides &overrides = field_overrides());
	/*!As configure_file, for the values of a configuration (written as a document, then validated).*/
	bool configure(const dmf::user_config &cfg);
	/*!diffmicro --check on the configured values: "configuration valid" and the derived values (images, image size, mode,
	averages, delays, output files) on the text output; nothing is computed or written. false if not configured.*/
	bool check();
	/*!true after a successful configure*()*/
	bool configured() const;
	/*!errors of the last configure*() (one per problem)*/
	const std::vector<std::string> &errors() const;

	void set_callbacks(const run_callbacks &cb);
	void set_options(const run_options &opt);

	/*!Runs the configured computation (see THREADS). Returns the exit code of the command-line program:
	0 ok, 1 not configured / invalid, 2 runtime error, 3 stopped. Writes the outputs as the program does.*/
	int run();
	/*!Runs on a context prepared by the caller (configuration in ctx.ui, settings in ctx.rc and the display members):
	the command-line program builds its context itself. Takes the process-wide run lock as run() does.*/
	static int run(dm_context &ctx);
	/*!Asks the run in progress (or the next one, if called before run()) to stop at its next safe point.*/
	void request_stop();
	/*!The stop flag of this engine (cleared by configure*()).*/
	bool stop_requested() const;

private:
	struct impl;
	std::unique_ptr<impl> m;
};

} // namespace dm

#endif
