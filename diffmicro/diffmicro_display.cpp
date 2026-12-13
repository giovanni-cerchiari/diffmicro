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
Display entry points used by the computation code. They forward to the backend of the run (dm_context::display_backend;
the OpenCV one is diffmicro_display_opencv.cpp, part of the command-line program built with DIFFMICRO_WITH_OPENCV_GUI).
Without a backend graph_mode_available() is false and the functions do nothing: the run then proceeds without graphs.
*/

#include "stdafx.h"
#include "diffmicro_display.h"
#include "diffmicro_context.h"

#include <chrono>

bool graph_mode_available(const diffmicro_display_backend *backend)
{
	return (NULL != backend);
}

bool gui_display_available(const diffmicro_display_backend *backend, std::string &why)
{
	if (NULL == backend)
	{
		why = "this diffmicro was built without the OpenCV graphical interface (CMake option DIFFMICRO_WITH_OPENCV_GUI=OFF)";
		return false;
	}
	return backend->display_available(why);
}

void open_graph_mode(dm_context &ctx, INDEX dimx, INDEX dimy, INDEX dimfile)
{
	if (NULL == ctx.display_backend) return;
	ctx.display_backend->open_graph_mode(dimx, dimy, dimfile);
	ctx.graph_mode_open = true;
}
void close_graph_mode(dm_context &ctx)
{
	if (NULL == ctx.display_backend) return;
	ctx.display_backend->close_graph_mode();
	ctx.graph_mode_open = false;
}
void display_wait(dm_context &ctx, int delay_ms) { if (NULL != ctx.display_backend) ctx.display_backend->display_wait(delay_ms); }
void display_read(dm_context &ctx, unsigned short *img) { if (NULL != ctx.display_backend) ctx.display_backend->display_read(img); }
void display_execution_map(dm_context &ctx, INDEX dimfilelist, unsigned char *exe_map) { if (NULL != ctx.display_backend) ctx.display_backend->display_execution_map(dimfilelist, exe_map); }
void update_execution_map(dm_context &ctx, INDEX dimfilelist, unsigned char* exe_map) { if (NULL != ctx.display_backend) ctx.display_backend->update_execution_map(dimfilelist, exe_map); }
void display_average_counter(dm_context &ctx, INDEX dimfilelist, unsigned int *counter) { if (NULL != ctx.display_backend) ctx.display_backend->display_average_counter(dimfilelist, counter); }
void display_image_mean(dm_context &ctx, INDEX dimfilelist, STORE_REAL *image_mean) { if (NULL != ctx.display_backend) ctx.display_backend->display_image_mean(dimfilelist, image_mean); }
void display_power_spectrum_r(dm_context &ctx, INDEX dist, STORE_REAL *pw) { if (NULL != ctx.display_backend) ctx.display_backend->display_power_spectrum_r(dist, pw, ctx.dim_radial_lut, ctx.ram_radial_lut); }
void display_power_spectrum_normal(dm_context &ctx, INDEX dist, STORE_REAL *pw) { if (NULL != ctx.display_backend) ctx.display_backend->display_power_spectrum_normal(dist, pw); }
void display_radial_lut(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX dim_radial_lut, unsigned int* lut) { if (NULL != ctx.display_backend) ctx.display_backend->display_radial_lut(dimy, dimx, dim_radial_lut, lut); }
void display_open_azhavg(dm_context &ctx, INDEX dimr) { if (NULL != ctx.display_backend) ctx.display_backend->display_open_azhavg(dimr); }
void display_update_azhavg(dm_context &ctx, INDEX dimr, double* azhavg) { if (NULL != ctx.display_backend) ctx.display_backend->display_update_azhavg(dimr, azhavg); }

bool live_due(dm_context &ctx, live_kind kind, bool last)
{
	if (nullptr == ctx.live) return false;
	const std::int64_t now = (std::int64_t)(std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now().time_since_epoch()).count());
	std::int64_t &prev = ctx.live_last_ms[kind];
	if ((false == last) && (0 <= prev) && (now - prev < (std::int64_t)(ctx.live_settings.interval_ms))) return false;
	prev = now;
	return true;
}
