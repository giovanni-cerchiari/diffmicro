/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 8/2011
*/

/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

update: 05/2020 - 09/2020
*/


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
\mainpage
diffmicro.cpp : Defines the entry point for the console application.

The calculus that is going to be performed can be explained in the following way.
A set of images equally spaced in time is given.
The pictures are usually taken with a digital camera with a fixed frame rate.
The program must evaluate all the power spectra belonging to the difference of any possible couple of images.
All these power spectra can be organized in groups in respect to the time delay between the two images that generates the differences.
The program should output the average power spectrum of each group and its azimuthal average.\n
Note that, since the power spectrum is a symmetric matrix we can store only the upper half
of the FFTs and perform the difference operation only over this upper half. So the output of the program is
only the upper half of the averaged power spectra.
*/


#include "stdafx.h"
#include "global_define.h"

#include <iostream>
#include <cstdlib>
#include <string>
#include "cuda_init.h"

#include "diffmicro_io.h"
#include "power_spectra.h"
#include "diffmicro_log.h"
#include "correlation.h"
#include "diffmicro_progress.h"
#include "diffmicro_engine.h"
#include "diffmicro_context.h"
#include "diffmicro_run.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <thread>
#include <csignal>
#include <new>
#include <exception>
#include <utility>
#include <vector>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

//------------------------------------------------------------------------------------------------
// State of the command-line program (not of the computation, which is in the run context: diffmicro_context.h,
// run by the engine: diffmicro_engine.h)

/*!stop request of the run, set by SIGINT / SIGTERM (Windows: Ctrl-C / Ctrl-Break); the run checks it at its safe
points (run_control::stop_flag). std::atomic<bool> is lock-free here, so the signal handler may set it.*/
static std::atomic<bool> s_stop_flag(false);

/*!--stop-file: a stop is requested when this file exists (polled every stop_file_poll_ms by a thread of its own). For
programs that cannot send SIGTERM / Ctrl-Break: diffmicro-gui on Windows, where QProcess::terminate() posts WM_CLOSE,
which a console program never receives. The file is never created, read or removed by diffmicro.*/
static const int stop_file_poll_ms = 100;
static void stop_file_watch(const std::string &path)
{
	std::thread([path]() {
		for (;;)
		{
			std::error_code ec;
			// the narrow argv encoding (Windows: the ANSI code page) is the one std::filesystem::path assumes
			if (std::filesystem::exists(std::filesystem::path(path), ec)) { s_stop_flag.store(true); return; }
			std::this_thread::sleep_for(std::chrono::milliseconds(stop_file_poll_ms));
		}
	}).detach();
}

/*!run control of the program outside a run: '@' lines of command-line / configuration errors and of --check*/
static run_control s_cli_rc;

#ifdef _WIN32
static BOOL WINAPI console_ctrl_handler(DWORD type)
{
	if ((CTRL_C_EVENT != type) && (CTRL_BREAK_EVENT != type)) return FALSE;
	if (s_stop_flag.load()) return FALSE; // second request: default action (terminate)
	s_stop_flag.store(true);
	return TRUE;
}
#else
extern "C" void stop_signal_handler(int sig)
{
	if (s_stop_flag.load())
	{
		// second request: terminate at once (default action of the signal)
		std::signal(sig, SIG_DFL);
		std::raise(sig);
		return;
	}
	s_stop_flag.store(true);
}
#endif

/*!Installs the SIGINT/SIGTERM (Windows: console control) handlers that request a stop.*/
static void stop_handlers_install()
{
#ifdef _WIN32
	SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
	struct sigaction sa;
	sa.sa_handler = stop_signal_handler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = SA_RESTART;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
#endif
}

/*!Ends the program (outside a run): message, @error, @done, exit code. No file of a run exists at this point.*/
[[noreturn]] static void cli_exit(int code, const std::string &msg)
{
	run_end_cleanup(s_cli_rc, code, msg);
	std::_Exit(code);
}

static void print_usage(std::ostream &out)
{
	out << "usage : diffmicro [options] user.txt" << std::endl
		<< std::endl
		<< "  diffmicro user.txt        run with the configuration file (\"start 1\"); no window is opened" << std::endl
		<< "  diffmicro-gui [user.txt]  the graphical interface (separate program): configuration form, images, runs" << std::endl
		<< "                            with live graphs, results. It replaces the configuration window and the" << std::endl
		<< "                            GRAPH_MODE windows of earlier versions of diffmicro" << std::endl
		<< std::endl
		<< "options :" << std::endl
		<< "  --check                   load and validate user.txt only: print the errors, or \"configuration valid\"" << std::endl
		<< "                            and the derived values (images, averages, delays, output files). Nothing is" << std::endl
		<< "                            computed or written. Exit code 0 (valid) or 1 (invalid)" << std::endl
		<< "  --set field=value         replace the value of a field of user.txt for this run (the file is not" << std::endl
		<< "                            modified). Repeatable. e.g. --set delay_max=500 --set images_interval=1,100" << std::endl
		<< "  --progress                machine-readable lines on the standard output, for programs driving diffmicro:" << std::endl
		<< "                              @progress stage=<load|fft|correlation|azimuthal|write> done=<n> total=<N>" << std::endl
		<< "                              @result kind=<spectra|azimuthal|means|time_sequence|log> file=<path>" << std::endl
		<< "                              @error msg=<text>" << std::endl
		<< "                              @done status=<ok|invalid|error|stopped>" << std::endl
		<< "  --stop-file <path>        stop the run (as SIGTERM: exit code 3, temporary files removed) as soon as the" << std::endl
		<< "                            file <path> exists (checked every 0.1 s; diffmicro never creates or removes it)." << std::endl
		<< "                            For programs that cannot send signals (diffmicro-gui on Windows)" << std::endl
		<< "  --no-wait                 accepted for compatibility (the program never waits for a key)" << std::endl
		<< "  --version                 print the version and exit" << std::endl
		<< "  -h, --help                this message" << std::endl
		<< "  --gui                     no longer available (exit code 1): use diffmicro-gui [user.txt]" << std::endl
		<< std::endl
		<< "legacy fields of user.txt : \"start 0\" (earlier: open the configuration window) is refused with exit code 1:" << std::endl
		<< "             write \"start 1\", add --set start=1, or open the file with diffmicro-gui. \"GRAPH_MODE 1\"" << std::endl
		<< "             (earlier: graph windows) prints a warning and the run proceeds without graphs; diffmicro-gui" << std::endl
		<< "             shows the graphs live for runs in its own process (Live page)." << std::endl
		<< std::endl
		<< "input images : the .tif / .tiff / .png files of path_images (any case), sorted by the last number in their" << std::endl
		<< "             name; 8 or 16-bit unsigned grayscale, all of the size and depth of the first one. Colour," << std::endl
		<< "             palette, grey + alpha, signed, 32-bit and floating-point images end the run with an error" << std::endl
		<< "             (exit code 2). JPEG and other formats are not read (lossless formats only)." << std::endl
		<< std::endl
		<< "exit codes : 0 ok, 1 invalid configuration or command line, 2 runtime error (CUDA, memory, files)," << std::endl
		<< "             3 stopped by the user (SIGINT/SIGTERM, Ctrl-C, --stop-file)." << std::endl
		<< "outputs : written as <name>.part and renamed at the end of a successful run; a stopped or failed run" << std::endl
		<< "          removes only its temporary files, earlier results are not touched." << std::endl
		<< std::endl
		<< "environment : DIFFMICRO_LEGACY_TIMECORR=1 original time correlation on the GPU; DIFFMICRO_TC_GROUP_FREQS=n" << std::endl
		<< "              wavevectors per group of the GPU time correlation (testing)." << std::endl;
}

/*!Exit with code 1 after a configuration error. The messages have already been written to std::cerr:
here they become @error lines (those of cfg.load(), then msg).*/
[[noreturn]] static void exit_invalid(const diffmicro_user_interface &cfg, const std::string &msg)
{
	for (const std::string &e : cfg.load_errors) progress_error(s_cli_rc, e);
	progress_error(s_cli_rc, msg);
	cli_exit(DIFFMICRO_EXIT_INVALID, "");
}

/*!The configuration window of earlier versions was requested (no configuration file, --gui, or "start 0" in the file).
It was replaced by the separate program diffmicro-gui (Phase 3c of the GUI plan): message on std::cerr (and @error),
exit code 1. why: what asked for the window; file: the configuration file named on the command line ("" if none);
hint: an additional line (none if empty).*/
[[noreturn]] static void exit_gui_moved(const std::string &why, const std::string &file, const std::string &hint = "")
{
	const std::string msg = "error : " + why + " : the configuration window of diffmicro is now the separate program diffmicro-gui";
	std::cerr << msg << std::endl
		<< "        diffmicro-gui " << ((0 < file.size()) ? file : std::string("[user.txt]"))
		<< " : prepare, check and run a configuration (live graphs), show the results" << std::endl
		<< "        diffmicro user.txt : run a configuration file with \"start 1\" here, without windows (diffmicro --help)" << std::endl;
	if (0 < hint.size()) std::cerr << "        " << hint << std::endl;
	progress_error(s_cli_rc, msg);
	cli_exit(DIFFMICRO_EXIT_INVALID, "");
}

static int diffmicro_main(int argc, char* argv[])
{
	std::string path_ui;
	bool flg_file_init = false;
	bool flg_gui_requested = false;
	bool flg_check = false;
	bool flg_progress = false;
	std::vector< std::pair<std::string, std::string> > overrides;
	std::string usage_error;
	std::string stop_file;
	int iarg;
	// the configuration of the run
	diffmicro_user_interface useri;

	// (the SIGINT / SIGTERM handlers are installed by main, or earlier: see early_stop_handlers below)

	// --progress first, so that command-line errors are reported in the machine-readable form too
	for (iarg = 1; iarg < argc; ++iarg)
		if (std::string("--progress") == argv[iarg]) flg_progress = true;
	s_cli_rc.progress_lines = flg_progress;

	for (iarg = 1; (iarg < argc) && (0 == usage_error.size()); ++iarg)
	{
		std::string arg(argv[iarg]);
		if (("-h" == arg) || ("--help" == arg))
		{
			print_usage(std::cout);
			return DIFFMICRO_EXIT_OK;
		}
		else if ("--version" == arg)
		{
			std::cout << diffmicro_version() << std::endl;
			return DIFFMICRO_EXIT_OK;
		}
		else if ("--gui" == arg)      flg_gui_requested = true;
		else if ("--check" == arg)    flg_check = true;
		else if ("--progress" == arg) {}
		else if ("--no-wait" == arg)  {}
		else if (("--stop-file" == arg) || (0 == arg.compare(0, 12, "--stop-file=")))
		{
			if ("--stop-file" == arg)
			{
				if (iarg + 1 >= argc) { usage_error = "--stop-file needs a file name"; break; }
				stop_file = argv[++iarg];
			}
			else stop_file = arg.substr(12);
			if (0 == stop_file.size()) { usage_error = "--stop-file needs a file name"; break; }
		}
		else if (("--set" == arg) || (0 == arg.compare(0, 6, "--set=")))
		{
			std::string kv;
			if ("--set" == arg)
			{
				if (iarg + 1 >= argc) { usage_error = "--set needs field=value"; break; }
				kv = argv[++iarg];
			}
			else kv = arg.substr(6);
			const size_t eq = kv.find('=');
			if ((std::string::npos == eq) || (0 == eq)) { usage_error = "--set needs field=value, found \"" + kv + "\""; break; }
			overrides.push_back(std::make_pair(kv.substr(0, eq), kv.substr(eq + 1)));
		}
		else if ((1 < arg.size()) && ('-' == arg[0]))
			usage_error = "unknown option " + arg;
		else if (false == flg_file_init)
		{
			path_ui = arg;
			flg_file_init = true;
		}
		else
			usage_error = "more than one configuration file on the command line (" + path_ui + ", " + arg + ")";
	}
	if ((0 == usage_error.size()) && flg_check && (false == flg_file_init)) usage_error = "--check needs a configuration file";
	if ((0 == usage_error.size()) && (0 < overrides.size()) && (false == flg_file_init) && (false == flg_gui_requested))
		usage_error = "--set needs a configuration file";
	if (0 < usage_error.size())
	{
		print_usage(std::cerr);
		cli_exit(DIFFMICRO_EXIT_INVALID, "error : " + usage_error);
	}
	useri.cfg_overrides = overrides;
	if (0 < stop_file.size()) stop_file_watch(stop_file);

	std::cout <<"==============================================================="<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2011  Giovanni Cerchiari"<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2020  Giovanni Cerchiari, Mojtaba Norouzisadeh"<<std::endl;
	std::cout <<"This program comes with ABSOLUTELY NO WARRANTY; for details visit : https://www.gnu.org/licenses/"<<std::endl;
	std::cout <<"This is free software, and you are welcome to redistribute it"<<std::endl;
	std::cout <<"under certain conditions;  visit : https://www.gnu.org/licenses/ for details."<<std::endl;
	std::cout <<"==============================================================="<<std::endl;

	// requests for the configuration window of earlier versions (now diffmicro-gui): nothing is loaded or run
	if (true == flg_gui_requested) exit_gui_moved("--gui", path_ui);
	if (false == flg_file_init) exit_gui_moved("no configuration file on the command line", "");

	if (true == flg_check)
	{
		// validation only: nothing is computed or written
		if (false == useri.load(path_ui))
		{
			const std::string msg = "error : invalid configuration file \"" + path_ui + "\" (see the messages above)";
			std::cerr << msg << std::endl;
			exit_invalid(useri, msg);
		}
		print_check_summary(useri, std::cout, std::cerr);
		progress_done(s_cli_rc, "ok");
		return DIFFMICRO_EXIT_OK;
	}

	// An invalid file is an error (the file is not modified)
	if (0 == path_ui.size())
	{
		const std::string msg = "error : empty name of the configuration file";
		std::cerr << msg << std::endl;
		exit_invalid(useri, msg);
	}
	if (false == useri.load(path_ui))
	{
		const std::string msg = "error : invalid configuration file \"" + path_ui + "\" (see the message above). Nothing done, the file was not modified.";
		std::cerr << msg << std::endl;
		exit_invalid(useri, msg);
	}
	// "start 0" asked earlier versions for the configuration window
	if (false == useri.flg_start)
		exit_gui_moved("\"start 0\" in \"" + path_ui + "\" asks for the configuration window", path_ui,
			"to run this file here: write \"start 1\" in it, or add --set start=1");

	// the run: its own state (run context), the streams and '@' lines of this program, the stop flag of the signal
	// handlers
	int code;
	{
		dm_context ctx;
		ctx.ui = useri;
		ctx.rc.out = &std::cout;
		ctx.rc.err = &std::cerr;
		ctx.rc.progress_lines = flg_progress;
		ctx.rc.stop_flag = &s_stop_flag;
		code = dm::engine::run(ctx);
	}
	// as before the run context: a failed or stopped run ends the program at once (no destructors / atexit handlers)
	if (DIFFMICRO_EXIT_OK != code) std::_Exit(code);
	return DIFFMICRO_EXIT_OK;
}

#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
// Stop handlers installed before the constructors of the shared libraries run (.preinit_array of the executable:
// called by the dynamic loader after relocation, before any library or program constructor). Loading the CUDA,
// OpenCV and Qt libraries and running their constructors takes tens of milliseconds; a SIGTERM in that time used to
// kill the program with the default action. What remains unprotected is the exec and the relocation itself
// (a few milliseconds). The handler only sets a flag (stop_requested), acted upon at the first safe point.
static void early_stop_handlers(int, char**, char**) { stop_handlers_install(); }
__attribute__((section(".preinit_array"), used)) static void (*const s_early_stop_handlers)(int, char**, char**) = early_stop_handlers;
#endif

int main(int argc, char* argv[])
	// argv[1] (optional) = configuration file (user.txt); see print_usage for the options
{
	// SIGINT / SIGTERM (Windows: Ctrl-C / Ctrl-Break) request a stop, acted upon at the next safe point.
	// First statement of main (on ELF systems they are already installed, see early_stop_handlers).
	stop_handlers_install();
	try
	{
		return diffmicro_main(argc, argv);
	}
	catch (const std::bad_alloc &)
	{
		cli_exit(DIFFMICRO_EXIT_RUNTIME, "error : out of memory");
	}
	catch (const std::exception &e)
	{
		cli_exit(DIFFMICRO_EXIT_RUNTIME, std::string("error : unexpected exception : ") + e.what());
	}
}
