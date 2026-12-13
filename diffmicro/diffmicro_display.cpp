/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 08/2016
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


/*
Display entry points used by the computation code. They forward to the backend installed by the executable
(diffmicro_display_set_backend; the OpenCV one is diffmicro_display_opencv.cpp, built only with
DIFFMICRO_WITH_OPENCV_GUI). Without a backend graph_mode_available() is false and the functions do nothing:
main() then runs without graphs.
*/

#include "stdafx.h"
#include "diffmicro_display.h"

bool flg_display_read(false);

static const diffmicro_display_backend *s_backend = NULL;

void diffmicro_display_set_backend(const diffmicro_display_backend *backend)
{
	s_backend = backend;
}

bool graph_mode_available()
{
	return (NULL != s_backend);
}

bool gui_display_available(std::string &why)
{
	if (NULL == s_backend)
	{
		why = "this diffmicro was built without the OpenCV graphical interface (CMake option DIFFMICRO_WITH_OPENCV_GUI=OFF)";
		return false;
	}
	return s_backend->display_available(why);
}

void open_graph_mode(INDEX dimx, INDEX dimy, INDEX dimfile) { if (NULL != s_backend) s_backend->open_graph_mode(dimx, dimy, dimfile); }
void close_graph_mode() { if (NULL != s_backend) s_backend->close_graph_mode(); }
void display_wait(int delay_ms) { if (NULL != s_backend) s_backend->display_wait(delay_ms); }
void display_read(unsigned short *img) { if (NULL != s_backend) s_backend->display_read(img); }
void display_execution_map(INDEX dimfilelist, unsigned char *exe_map) { if (NULL != s_backend) s_backend->display_execution_map(dimfilelist, exe_map); }
void update_execution_map(INDEX dimfilelist, unsigned char* exe_map) { if (NULL != s_backend) s_backend->update_execution_map(dimfilelist, exe_map); }
void display_average_counter(INDEX dimfilelist, unsigned int *counter) { if (NULL != s_backend) s_backend->display_average_counter(dimfilelist, counter); }
void display_image_mean(INDEX dimfilelist, STORE_REAL *image_mean) { if (NULL != s_backend) s_backend->display_image_mean(dimfilelist, image_mean); }
void display_power_spectrum_r(INDEX dist, STORE_REAL *pw) { if (NULL != s_backend) s_backend->display_power_spectrum_r(dist, pw); }
void display_power_spectrum_normal(INDEX dist, STORE_REAL *pw) { if (NULL != s_backend) s_backend->display_power_spectrum_normal(dist, pw); }
void display_radial_lut(INDEX dimy, INDEX dimx, INDEX dim_radial_lut, unsigned int* lut) { if (NULL != s_backend) s_backend->display_radial_lut(dimy, dimx, dim_radial_lut, lut); }
void display_open_azhavg(INDEX dimr) { if (NULL != s_backend) s_backend->display_open_azhavg(dimr); }
void display_update_azhavg(INDEX dimr, double* azhavg) { if (NULL != s_backend) s_backend->display_update_azhavg(dimr, azhavg); }
