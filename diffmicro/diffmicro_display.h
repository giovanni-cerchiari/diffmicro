/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com

date: 2016
*/
/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

update: 05/2020 - 09/2020
implemented with opencv v 3.0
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

#ifndef _DIFFMICRO_DISPLAY_H_
#define _DIFFMICRO_DISPLAY_H_

/*!
Display of intermediate results during the computation ("GRAPH_MODE 1" in the configuration file).

This interface uses no OpenCV type, so that the computation code (diffmicro_core) does not depend on the GUI.
The functions forward to a backend installed by the executable (diffmicro_display_set_backend); the OpenCV one
(diffmicro_display_opencv.cpp) exists only in builds with DIFFMICRO_WITH_OPENCV_GUI. Without a backend
graph_mode_available() is false and the other functions do nothing.
The functions open windows only after open_graph_mode() has been called, which main() does only when the
configuration file asks for it explicitly (GRAPH_MODE 1).
*/

#include "global_define.h"
#include <string>

/*!Implementation of the displays (function table). Every entry must be set.*/
struct diffmicro_display_backend
{
	/*!see gui_display_available*/
	bool (*display_available)(std::string &why);
	void (*open_graph_mode)(INDEX dimx, INDEX dimy, INDEX dimfile);
	void (*close_graph_mode)();
	void (*display_wait)(int delay_ms);
	void (*display_read)(unsigned short *img);
	void (*display_execution_map)(INDEX dimfilelist, unsigned char *exe_map);
	void (*update_execution_map)(INDEX dimfilelist, unsigned char* exe_map);
	void (*display_average_counter)(INDEX dimfilelist, unsigned int *counter);
	void (*display_image_mean)(INDEX dimfilelist, STORE_REAL *image_mean);
	void (*display_power_spectrum_r)(INDEX dist, STORE_REAL *pw);
	void (*display_power_spectrum_normal)(INDEX dist, STORE_REAL *pw);
	void (*display_radial_lut)(INDEX dimy, INDEX dimx, INDEX dim_radial_lut, unsigned int* lut);
	void (*display_open_azhavg)(INDEX dimr);
	void (*display_update_azhavg)(INDEX dimr, double* azhavg);
};

/*!Installs the display backend (NULL: none). Called by main() before any other function of this file.*/
void diffmicro_display_set_backend(const diffmicro_display_backend *backend);

/*! true if the display of the images read from disk is active (unused: always false, as in the original code)*/
extern bool flg_display_read;

/*!true if this build of diffmicro can open windows (a display backend is installed: CMake option DIFFMICRO_WITH_OPENCV_GUI)*/
bool graph_mode_available();
/*!Returns true if windows can be opened now: GUI compiled in and, on Linux/Unix, a display (DISPLAY or WAYLAND_DISPLAY).
If false, why is set to a message for the user.*/
bool gui_display_available(std::string &why);

/*!Opens the display windows of GRAPH_MODE. It must be called only if the user asked for GRAPH_MODE.*/
void open_graph_mode(INDEX dimx, INDEX dimy, INDEX dimfile);
/*!Closes the display windows of GRAPH_MODE (no-op if open_graph_mode() was not called).*/
void close_graph_mode();
/*!Lets the GRAPH_MODE windows refresh for delay_ms milliseconds. It never waits for the user.*/
void display_wait(int delay_ms);

void display_read(unsigned short *img);
void display_execution_map(INDEX dimfilelist, unsigned char *exe_map);
void update_execution_map(INDEX dimfilelist, unsigned char* exe_map);

/*!plot of the number of averages for each lag*/
void display_average_counter(INDEX dimfilelist, unsigned int *counter);
/*!plot of the image means*/
void display_image_mean(INDEX dimfilelist, STORE_REAL *image_mean);

void display_power_spectrum_r(INDEX dist, STORE_REAL *pw);
void display_power_spectrum_normal(INDEX dist, STORE_REAL *pw);
void display_radial_lut(INDEX dimy, INDEX dimx, INDEX dim_radial_lut, unsigned int* lut);

void display_open_azhavg(INDEX dimr);
void display_update_azhavg(INDEX dimr, double* azhavg);

#endif
