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
#include "diffmicro_display.h"
#include "diffmicro_progress.h"
#include <new>
#include <exception>
#include <utility>
#include <vector>
#include <sstream>
#ifdef DIFFMICRO_WITH_OPENCV_GUI
#include "diffmicro_config_window.h"
#include "diffmicro_display_opencv.h"
#endif

static void print_usage(std::ostream &out)
{
	out << "usage : diffmicro [options] [user.txt]" << std::endl
		<< std::endl
		<< "  diffmicro user.txt        run with the configuration file; no window is opened unless the file" << std::endl
		<< "                            asks for it (\"start 0\": configuration window, \"GRAPH_MODE 1\": graphs)" << std::endl
		<< "  diffmicro                 open the configuration window (preloaded from ./user.txt if valid)" << std::endl
		<< std::endl
		<< "options :" << std::endl
		<< "  --gui                     open the configuration window preloaded from user.txt" << std::endl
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
		<< "  --no-wait                 never wait for a key at the end (Windows: no \"pause\" after the configuration" << std::endl
		<< "                            window). Runs with a configuration file never wait in any case" << std::endl
		<< "  --version                 print the version and exit" << std::endl
		<< "  -h, --help                this message" << std::endl
		<< std::endl
		<< "input images : the .tif / .tiff / .png files of path_images (any case), sorted by the last number in their" << std::endl
		<< "             name; 8 or 16-bit unsigned grayscale, all of the size and depth of the first one. Colour," << std::endl
		<< "             palette, grey + alpha, signed, 32-bit and floating-point images end the run with an error" << std::endl
		<< "             (exit code 2). JPEG and other formats are not read (lossless formats only)." << std::endl
		<< std::endl
		<< "exit codes : 0 ok, 1 invalid configuration or command line, 2 runtime error (CUDA, memory, files)," << std::endl
		<< "             3 stopped by the user (SIGINT/SIGTERM, Ctrl-C)." << std::endl
		<< "outputs : written as <name>.part and renamed at the end of a successful run; a stopped or failed run" << std::endl
		<< "          removes only its temporary files, earlier results are not touched." << std::endl
		<< std::endl
		<< "environment : DIFFMICRO_LEGACY_TIMECORR=1 original time correlation on the GPU; DIFFMICRO_TC_GROUP_FREQS=n" << std::endl
		<< "              wavevectors per group of the GPU time correlation (testing)." << std::endl;
	if (false == graph_mode_available())
		out << "This build has no graphical interface (DIFFMICRO_WITH_OPENCV_GUI=OFF): the configuration window is not" << std::endl
			<< "available and GRAPH_MODE 1 runs without graphs." << std::endl;
}

/*!Exit with code 1 after a configuration error. The messages have already been written to std::cerr:
here they become @error lines (those of useri.load(), then msg).*/
[[noreturn]] static void exit_invalid(const std::string &msg)
{
	for (const std::string &e : useri.load_errors) progress_error(e);
	progress_error(msg);
	run_exit(DIFFMICRO_EXIT_INVALID, "");
}

/*!--check: summary of a valid configuration (useri loaded).*/
static void print_check_summary(std::ostream &out)
{
	const INDEX n = (INDEX)(useri.file_list.size());
	const bool flg_fifo = useri.flg_execution_mode;
	INDEX dimx = 0, dimy = 0;
	const bool flg_img = load_image(useri.file_list[0], dimy, dimx, false, NULL, false);

	out << "configuration valid" << std::endl;
	out << "images : " << n << " (files " << useri.first_image << " to " << useri.last_image << " of the "
		<< useri.n_files_in_folder << " in " << useri.path_input << ")" << std::endl;
	if (true == flg_img) out << "image size : " << dimx << " x " << dimy << std::endl;
	else                 out << "warning : the first image cannot be read : " << useri.file_list[0] << std::endl;
	out << "execution mode : " << (flg_fifo ? "FIFO" : "time correlation") << " on " << (useri.flg_hardware_selection ? "CPU" : "GPU") << std::endl;
	out << "number_of_averages : " << useri.n_pw_averages << std::endl;
	out << "delay_max : " << useri.dist_max << std::endl;
	out << "frequency_max : " << useri.frequency_max << std::endl;
	out << "output files :" << std::endl;
	if (true == useri.flg_write_power_spectra)
	{
		// FIFO: lags 1 .. min(delay_max, N-1); time correlation: lags 0 .. N-1
		std::uint64_t lo, hi;
		dmf::spectra_lag_range(flg_fifo, useri.dist_max, n, lo, hi);
		out << "  spectra : " << useri.power_spectra_filename << "<lag>.mat, lag = " << lo << " .. " << hi << std::endl;
	}
	if (true == useri.flg_write_azimuthal_avg)
	{
		out << "  azimuthal averages : " << useri.azimuthal_avg_filename;
		if ((true == flg_img) && (dimx != dimy)) out << " (not written: the images are not square)";
		out << std::endl;
	}
	if (true == useri.flg_write_images_avg) out << "  image means : " << useri.images_avg_filename << std::endl;
	out << "  time sequence : " << useri.time_sequence_filename << std::endl;
	out << "  log : " << useri.log_filename << std::endl;
	std::string why;
	if ((true == useri.flg_graph_mode) && (false == gui_display_available(why)))
		out << "note : GRAPH_MODE 1, but " << why << " : the run would proceed without graphs" << std::endl;
	if (false == useri.flg_start)
		out << "note : start 0 : a run opens the configuration window" << std::endl;
}

/*This function decides whether the interactive configuration window is opened, and opens it if needed.
If force_start_gui is false (file given on the command line) the file is only loaded, and the GUI is opened only if the file asks for it ("start 0").
No window is created when the GUI is not opened.
Returns false if the program must stop: invalid file (the file is not modified), or GUI requested but not available
(build with DIFFMICRO_WITH_OPENCV_GUI=OFF, or no display). The reason is printed on std::cerr.
In the GUI the user's file is written only after the values have been confirmed and checked with load().
flg_gui_opened is set to true if the configuration window was shown.*/
static bool start_gui(std::string file_ui, bool force_start_gui, bool &flg_gui_opened)
{
	std::string why, request;

	flg_gui_opened = false;

	if (false == force_start_gui)
	{
		// Non-interactive use: the configuration file was given on the command line.
		// An invalid file is an error. It must not enter the GUI loop: with "start 1" all_setted()
		// can be satisfied without a user (e.g. an empty image folder exists), so the loop would
		// never end and would rewrite the user's file on every pass.
		if (0 == file_ui.size())
		{
			std::cerr << "error : empty name of the configuration file" << std::endl;
			return false;
		}
		if (false == useri.load(file_ui))
		{
			std::cerr << "error : invalid configuration file \"" << file_ui << "\" (see the message above). Nothing done, the file was not modified." << std::endl;
			return false;
		}
		// "start 1": run with the values of the file, no window is created
		if (true == useri.flg_start) return true;
		// "start 0" in a valid file asks for the GUI
		request = "the configuration file \"" + file_ui + "\" asks for it (\"start 0\")";
	}
	else
	{
		request = "no configuration file or --gui on the command line";
	}

	if (false == gui_display_available(why))
	{
		std::cerr << "error : the interactive configuration window was requested (" << request << "), but " << why << "." << std::endl
			<< "        To run without windows use a valid configuration file with \"start 1\" : diffmicro <user.txt>" << std::endl;
		return false;
	}

#ifdef DIFFMICRO_WITH_OPENCV_GUI
	run_configuration_window(file_ui);
	flg_gui_opened = true;
	return true;
#else
	return false; // not reached: gui_display_available() is false without the GUI
#endif
}

static int diffmicro_main(int argc, char* argv[])
{
	INDEX dimx, dimy;
	unsigned short *im = NULL;
	std::string path_ui;
	std::string why;
	bool flg_file_init = false;
	bool flg_gui_requested = false;
	bool flg_gui_opened = false;
	bool flg_check = false;
	bool flg_no_wait = false;
	std::vector< std::pair<std::string, std::string> > overrides;
	std::string usage_error;
	int iarg;

#ifdef DIFFMICRO_WITH_OPENCV_GUI
	// GRAPH_MODE displays of this build (without it the computation runs without graphs)
	diffmicro_display_install_opencv();
#endif

	// (the SIGINT / SIGTERM handlers are installed by main, or earlier: see early_stop_handlers below)

	// --progress first, so that command-line errors are reported in the machine-readable form too
	for (iarg = 1; iarg < argc; ++iarg)
		if (std::string("--progress") == argv[iarg]) progress_enable(true);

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
		else if ("--no-wait" == arg)  flg_no_wait = true;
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
	if ((0 == usage_error.size()) && flg_check && flg_gui_requested) usage_error = "--check and --gui cannot be used together";
	if ((0 == usage_error.size()) && flg_check && (false == flg_file_init)) usage_error = "--check needs a configuration file";
	if ((0 == usage_error.size()) && (0 < overrides.size()) && ((false == flg_file_init) || flg_gui_requested))
		usage_error = "--set needs a configuration file and cannot be used with --gui";
	if (0 < usage_error.size())
	{
		print_usage(std::cerr);
		run_exit(DIFFMICRO_EXIT_INVALID, "error : " + usage_error);
	}
	if (false == flg_file_init) path_ui = "user.txt";
	useri.cfg_overrides = overrides;

	std::cout <<"==============================================================="<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2011  Giovanni Cerchiari"<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2020  Giovanni Cerchiari, Mojtaba Norouzisadeh"<<std::endl;
	std::cout <<"This program comes with ABSOLUTELY NO WARRANTY; for details visit : https://www.gnu.org/licenses/"<<std::endl;
	std::cout <<"This is free software, and you are welcome to redistribute it"<<std::endl;
	std::cout <<"under certain conditions;  visit : https://www.gnu.org/licenses/ for details."<<std::endl;
	std::cout <<"==============================================================="<<std::endl;

	if (true == flg_check)
	{
		// validation only: nothing is computed or written
		if (false == useri.load(path_ui))
		{
			const std::string msg = "error : invalid configuration file \"" + path_ui + "\" (see the messages above)";
			std::cerr << msg << std::endl;
			exit_invalid(msg);
		}
		print_check_summary(std::cout);
		progress_done("ok");
		return DIFFMICRO_EXIT_OK;
	}

	// The configuration window is opened only on request: no file on the command line, --gui,
	// or "start 0" in the file (decided in start_gui). Otherwise no window is created.
	const bool flg_interactive = (false == flg_file_init) || (true == flg_gui_requested);
	if (true == flg_interactive)
	{
		if (false == gui_display_available(why))
		{
			const std::string msg = "error : the interactive configuration window was requested (no configuration file or --gui), but " + why + ".";
			std::cerr << msg << std::endl
				<< "        To run without windows use a valid configuration file with \"start 1\" : diffmicro <user.txt>" << std::endl;
			progress_error(msg);
			run_exit(DIFFMICRO_EXIT_INVALID, "");
		}
		// preload the file (if it exists) into the window. With a file and no --gui, start_gui loads it
		// (once, so that its error messages are not repeated)
		if (0 < path_ui.size())	useri.load(path_ui);
	}

	// start the graphical user interface (only if requested), or stop if the configuration file is invalid
	if (false == start_gui(path_ui, flg_interactive, flg_gui_opened))
		exit_invalid("error : no valid configuration, or the configuration window cannot be opened : nothing done"); // (start_gui wrote why)
	run_checkpoint();

	// graphs during the computation only if the file asks for them explicitly (GRAPH_MODE 1) and they can be shown
	if ((true == useri.flg_graph_mode) && (false == gui_display_available(why)))
	{
		std::cerr << "warning : the configuration file asks for graphs during the computation (GRAPH_MODE 1), but " << why << " : running without graphs." << std::endl;
		useri.flg_graph_mode = false;
	}


	init_log(useri.file_list.size());
	general_stw.start();

	//std::string path = "C:\\samples\\performance_image 512\\pippo_0000.tif";
	// the first image fixes the size and depth of the series (load_image checks the others)
	load_image_reset_reference();
	if (false == load_image(useri.file_list[0], dimy, dimx, false, im, false))
		run_fail("cannot read the first image " + useri.file_list[0]);
	if (useri.flg_graph_mode)
		open_graph_mode(dimx, dimy, useri.file_list.size());
	im = new unsigned short[dimx*dimy];
	if (false == load_image(useri.file_list[0], dimy, dimx, true, im, useri.flg_graph_mode))
		run_fail("cannot read the first image " + useri.file_list[0]);

	if (!useri.flg_execution_mode) 
	{
		useri.execution_mode = DIFFMICRO_MODE_TIMECORRELATION;
		std::cout << "execution in \"time correlation\" mode on ";
	}
	else {
		useri.execution_mode = DIFFMICRO_MODE_FIFO;
		std::cout << "execution in \"FIFO\" mode on " << std::endl;
	}

	if (!useri.flg_hardware_selection)
	{
		useri.hardware = HARDWARE_GPU;
		std::cout << "GPU selected " << std::endl;
	}
	else {
		useri.hardware = HARDWARE_CPU;
		std::cout << "CPU selected " << std::endl;
	}

	if (false == cuda_init(false))
	{
		std::cerr << "Execution on GPU is not possible" << std::endl << "Execuation changed to CPU" << std::endl;

		useri.hardware = HARDWARE_CPU;
	}

	
	hardware_function_selection(useri.hardware);
	run_checkpoint();

	// errors inside end the program with code 2 (run_exit), after removing the temporary files of the run
	if (false == calc_power_spectra(dimy, dimx))
		run_fail("the computation failed (see the messages above)");
	
	plot_dynamics(dimx);
	
	//--------------------------------------------------------------
	// printing elapsed times
	general_stw.stop();

	std::cout <<"-----------------------------------------------------------------"<<std::endl;
	std::cout <<"LOG"<<std::endl<<std::endl;
	print_log(std::cout, dimy, dimx);

	// last safe point: a stop requested later is ignored, the run is complete
	run_checkpoint();
	std::ostringstream log_text;
	print_log(log_text, dimy, dimx);
	if (false == output_write_text("log", useri.log_filename, log_text.str()))
		run_fail("cannot write " + output_temp_name(useri.log_filename));
	progress_update("write", ++write_stage_done, write_stage_total);
	// all outputs written: they get their final names now (@result lines; a failed rename exits with code 2)
	outputs_commit();

	//--------------------------------------------------------------
	close_graph_mode(); // no-op without GRAPH_MODE 1
	delete[] im;
	close_log();
	progress_done("ok");
#ifdef _WIN32
	// keep the console open only for interactive use (e.g. started with a double click); never when
	// started from a script or another program with a configuration file
	if ((true == flg_gui_opened) && (false == flg_no_wait)) system("pause");
#endif
	(void)(flg_no_wait);
//	delete[] im_default;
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
		run_fail("out of memory");
	}
	catch (const std::exception &e)
	{
		run_fail(std::string("unexpected exception : ") + e.what());
	}
}
