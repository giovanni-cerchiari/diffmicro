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

// One run of the computation on a run context (diffmicro_run.h), and the construction / destruction of the context.
// The sequence is the one of main() before the run context existed (diffmicro.cpp up to version 3.1-46).

#include "stdafx.h"
#include "diffmicro_run.h"
#include "power_spectra.h"
#include "diffmicro_log.h"
#include "correlation.h"
#include "cuda_init.h"

#include <cstring>
#include <exception>
#include <new>
#include <sstream>
#include <vector>
#include "format/dmf_config.h"

dm_context::dm_context()
{
	std::memset(&device_prop, 0, sizeof(device_prop));
}

dm_context::~dm_context()
{
	// whatever a run that ended early left allocated (after a complete run everything is already released)
	gpu_deallocation(*this);
	cpu_deallocation(*this);
	power_spectra_to_azhavg_free(azh);
	delete[] ram_radial_lut;
	ram_radial_lut = nullptr;
}

/*!The computation; ends with an exception run_end when the run does not complete.*/
static void run_body(dm_context &ctx)
{
	INDEX dimx = 0, dimy = 0;
	std::string why;

	run_checkpoint(ctx.rc);

	// graphs during the computation only if the file asks for them explicitly (GRAPH_MODE 1) and they can be shown
	if ((true == ctx.ui.flg_graph_mode) && (false == gui_display_available(ctx.display_backend, why)))
	{
		ctx.err() << "warning : the configuration file asks for graphs during the computation (GRAPH_MODE 1), but " << why << " : running without graphs." << std::endl;
		ctx.ui.flg_graph_mode = false;
	}

	init_log(ctx, ctx.ui.file_list.size());
	ctx.general_stw.start();

	// the first image fixes the size and depth of the series (load_image checks the others)
	ctx.image_ref = dm_image_reference();
	if (false == load_image(ctx.image_ref, ctx.err(), ctx.ui.file_list[0], dimy, dimx, false, NULL))
		run_fail("cannot read the first image " + ctx.ui.file_list[0]);
	if (ctx.ui.flg_graph_mode)
		open_graph_mode(ctx, dimx, dimy, ctx.ui.file_list.size());
	std::vector<unsigned short> im(dimx * dimy);
	if (false == load_image(ctx.image_ref, ctx.err(), ctx.ui.file_list[0], dimy, dimx, true, im.data()))
		run_fail("cannot read the first image " + ctx.ui.file_list[0]);
	if (ctx.ui.flg_graph_mode) display_read(ctx, im.data());
	ctx.live_first_image = im.data(); // delivered to the live views once their geometry is known (calc_power_spectra)

	if (!ctx.ui.flg_execution_mode)
	{
		ctx.ui.execution_mode = DIFFMICRO_MODE_TIMECORRELATION;
		ctx.out() << "execution in \"time correlation\" mode on ";
	}
	else {
		ctx.ui.execution_mode = DIFFMICRO_MODE_FIFO;
		ctx.out() << "execution in \"FIFO\" mode on " << std::endl;
	}

	if (!ctx.ui.flg_hardware_selection)
	{
		ctx.ui.hardware = HARDWARE_GPU;
		ctx.out() << "GPU selected " << std::endl;
	}
	else {
		ctx.ui.hardware = HARDWARE_CPU;
		ctx.out() << "CPU selected " << std::endl;
	}

	if (false == cuda_init(ctx.device_prop, ctx.out(), false))
	{
		ctx.err() << "Execution on GPU is not possible" << std::endl << "Execuation changed to CPU" << std::endl;

		ctx.ui.hardware = HARDWARE_CPU;
	}

	hardware_function_selection(ctx, ctx.ui.hardware);
	run_checkpoint(ctx.rc);

	// errors inside end the run with code 2 (run_end), after removing the temporary files of the run
	if (false == calc_power_spectra(ctx, dimy, dimx))
		run_fail("the computation failed (see the messages above)");

	ctx.live_first_image = nullptr;
	plot_dynamics(ctx, dimx);

	//--------------------------------------------------------------
	// printing elapsed times
	ctx.general_stw.stop();

	ctx.out() << "-----------------------------------------------------------------" << std::endl;
	ctx.out() << "LOG" << std::endl << std::endl;
	print_log(ctx, ctx.out(), dimy, dimx);

	// last safe point: a stop requested later is ignored, the run is complete
	run_checkpoint(ctx.rc);
	std::ostringstream log_text;
	print_log(ctx, log_text, dimy, dimx);
	if (false == output_write_text(ctx.rc, "log", ctx.ui.log_filename, log_text.str()))
		run_fail("cannot write " + output_temp_name(ctx.ui.log_filename));
	progress_update(ctx.rc, "write", ++ctx.write_stage_done, ctx.write_stage_total);
	// all outputs written: they get their final names now (@result lines; a failed rename ends the run with code 2)
	outputs_commit(ctx.rc);

	//--------------------------------------------------------------
	close_graph_mode(ctx); // no-op without GRAPH_MODE 1
	close_log(ctx);
}

int diffmicro_run(dm_context &ctx)
{
	int code = DIFFMICRO_EXIT_OK;
	std::string msg;
	try
	{
		run_body(ctx);
		progress_done(ctx.rc, "ok");
		ctx.rc.closed = true;
		return DIFFMICRO_EXIT_OK;
	}
	catch (const run_end &e)
	{
		code = e.code;
		msg = e.msg;
	}
	catch (const std::bad_alloc &)
	{
		code = DIFFMICRO_EXIT_RUNTIME;
		msg = "error : out of memory";
	}
	catch (const std::exception &e)
	{
		code = DIFFMICRO_EXIT_RUNTIME;
		msg = std::string("error : unexpected exception : ") + e.what();
	}
	code = run_end_cleanup(ctx.rc, code, msg);
	if (true == ctx.graph_mode_open) close_graph_mode(ctx);
	return code;
}

void print_check_summary(diffmicro_user_interface &useri, const diffmicro_display_backend *graph_backend, std::ostream &out, std::ostream &err)
{
	const INDEX n = (INDEX)(useri.file_list.size());
	const bool flg_fifo = useri.flg_execution_mode;
	INDEX dimx = 0, dimy = 0;
	dm_image_reference ref;
	const bool flg_img = load_image(ref, err, useri.file_list[0], dimy, dimx, false, NULL);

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
	if ((true == useri.flg_graph_mode) && (false == gui_display_available(graph_backend, why)))
		out << "note : GRAPH_MODE 1, but " << why << " : the run would proceed without graphs" << std::endl;
	if (false == useri.flg_start)
		out << "note : start 0 : a run opens the configuration window" << std::endl;
}

