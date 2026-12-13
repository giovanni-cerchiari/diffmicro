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

static void print_usage(std::ostream &out)
{
	out << "usage : diffmicro [--gui] [user.txt]" << std::endl
		<< "  diffmicro user.txt        run with the configuration file; no window is opened unless the file" << std::endl
		<< "                            asks for it (\"start 0\": configuration window, \"GRAPH_MODE 1\": graphs)" << std::endl
		<< "  diffmicro                 open the configuration window (preloaded from ./user.txt if valid)" << std::endl
		<< "  diffmicro --gui user.txt  open the configuration window preloaded from user.txt" << std::endl
		<< "  diffmicro --help          this message" << std::endl;
	if (false == graph_mode_available())
		out << "This build has no graphical interface (DIFFMICRO_WITH_OPENCV_GUI=OFF): only \"diffmicro user.txt\" with \"start 1\" and \"GRAPH_MODE 0\" works." << std::endl;
}

 int main(int argc, char* argv[])
	// argc = number of strings for starting the program = 2
	// argv = array containing 'argc' strings for starting the program = diffmicro.exe path\users.txt
	// users.txt contains all the info for starting the program

{

	
	INDEX dimx, dimy;
	unsigned short *im = NULL;
	std::string path_ui;
	std::string why;
	bool flg_file_init = false;
	bool flg_gui_requested = false;
	bool flg_gui_opened = false;
	int iarg;

	for (iarg = 1; iarg < argc; ++iarg)
	{
		std::string arg(argv[iarg]);
		if (("-h" == arg) || ("--help" == arg))
		{
			print_usage(std::cout);
			return 0;
		}
		else if ("--gui" == arg)
		{
			flg_gui_requested = true;
		}
		else if ((1 < arg.size()) && ('-' == arg[0]))
		{
			std::cerr << "error : unknown option " << arg << std::endl;
			print_usage(std::cerr);
			return EXIT_FAILURE;
		}
		else if (false == flg_file_init)
		{
			path_ui = arg;
			flg_file_init = true;
		}
		else
		{
			std::cerr << "error : more than one configuration file on the command line (" << path_ui << ", " << arg << ")" << std::endl;
			print_usage(std::cerr);
			return EXIT_FAILURE;
		}
	}
	if (false == flg_file_init) path_ui = "user.txt";
	
	std::cout <<"==============================================================="<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2011  Giovanni Cerchiari"<<std::endl;
	std::cout <<"diffmicro  Copyright (C) 2020  Giovanni Cerchiari, Mojtaba Norouzisadeh"<<std::endl;
	std::cout <<"This program comes with ABSOLUTELY NO WARRANTY; for details visit : https://www.gnu.org/licenses/"<<std::endl;
	std::cout <<"This is free software, and you are welcome to redistribute it"<<std::endl;
	std::cout <<"under certain conditions;  visit : https://www.gnu.org/licenses/ for details."<<std::endl;
	std::cout <<"==============================================================="<<std::endl;
	
	// The configuration window is opened only on request: no file on the command line, --gui,
	// or "start 0" in the file (decided in start_gui). Otherwise no window is created.
	const bool flg_interactive = (false == flg_file_init) || (true == flg_gui_requested);
	if (true == flg_interactive)
	{
		if (false == gui_display_available(why))
		{
			std::cerr << "error : the interactive configuration window was requested (no configuration file or --gui), but " << why << "." << std::endl
				<< "        To run without windows use a valid configuration file with \"start 1\" : diffmicro <user.txt>" << std::endl;
			return EXIT_FAILURE;
		}
		// preload the file (if it exists) into the window. With a file and no --gui, start_gui loads it
		// (once, so that its error messages are not repeated)
		if (0 < path_ui.size())	useri.load(path_ui);
	}

	// start the graphical user interface (only if requested), or stop if the configuration file is invalid
	if (false == start_gui(path_ui, flg_interactive, flg_gui_opened)) return EXIT_FAILURE;

	// graphs during the computation only if the file asks for them explicitly (GRAPH_MODE 1)
	if ((true == useri.flg_graph_mode) && (false == gui_display_available(why)))
	{
		std::cerr << "error : the configuration file asks for graphs during the computation (GRAPH_MODE 1), but " << why << "." << std::endl
			<< "        Set GRAPH_MODE 0 to run without windows." << std::endl;
		return EXIT_FAILURE;
	}


	init_log(useri.file_list.size());
	general_stw.start();

	//load_binary_image(useri.file_list[0], dimy, dimx, false, im);
	//std::string path = "C:\\samples\\performance_image 512\\pippo_0000.tif";
	load_image(useri.file_list[0], dimy, dimx, false, im, false);
	if (useri.flg_graph_mode)
		open_graph_mode(dimx, dimy, useri.file_list.size());
	im = new unsigned short[dimx*dimy];
	load_image(useri.file_list[0], dimy, dimx, true, im, useri.flg_graph_mode);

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

	calc_power_spectra(dimy, dimx);
	
	plot_dynamics(dimx);
	
	//--------------------------------------------------------------
	// printing elapsed times
	general_stw.stop();

	std::cout <<"-----------------------------------------------------------------"<<std::endl;
	std::cout <<"LOG"<<std::endl<<std::endl;
	print_log(std::cout, dimy, dimx);

	std::fstream fout;
	fout.open( useri.log_filename.c_str(),std::ios::out);
	print_log(fout, dimy, dimx);
	fout.close();

	//--------------------------------------------------------------
	close_graph_mode(); // no-op without GRAPH_MODE 1
	delete[] im;
	close_log();
#ifdef _WIN32
	// keep the console open only for interactive use (e.g. started with a double click); never when
	// started from a script or another program with a configuration file
	if (true == flg_gui_opened) system("pause");
#endif
//	delete[] im_default;
	return 0;
}

