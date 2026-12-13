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
This functions and classes are written for diffmicro.exe application.
*/


#include "stdafx.h"
#include "power_spectra.h"
#include "diffmicro_display.h"
#include "radial_storage_lut.h"
#include "timecorr_gpu.h"
#include "diffmicro_progress.h"
#include "cuda_check.h"
#include <atomic>
#include <memory>
#ifdef DIFFMICRO_WITH_MATLAB
#include <engine.h>
#endif

// The state of the run (sizes, buffers, timers, progress counters, ...) is in dm_context (diffmicro_context.h).

fifo_min::fifo_min()
{
	size = 0;
	current_size = 0;
	file_index = NULL;
	flg_valid_image = NULL;
	ind_fifo = 0;
	ind_file = 0;
	dist_bias = 0;
	dist_map = NULL;
	m_im = NULL;
}
fifo_min::~fifo_min()
{
	this->clear();
}

void fifo_min::clear()
{
	size = 0;
	current_size = 0;
	ind_fifo = 0;
	ind_file = 0;
	dist_bias = 0;

	if(file_index != NULL)
	{
		delete[] file_index;
		file_index = NULL;
	}
	if(dist_map != NULL)
	{
		delete[] dist_map;
		dist_map = NULL;
	}
	if(m_im != NULL)
	{
		delete[] m_im;
		m_im = NULL;
	}
	if (flg_valid_image != NULL)
	{
		delete[] flg_valid_image;
		flg_valid_image = NULL;
	}
}

void fifo_min::init(INDEX _size_fifo, INDEX image_size)
{
	this->clear();
	size = _size_fifo;
	file_index = new INDEX[size];
	flg_valid_image = new bool[size];
	dist_map = new INDEX[size];
	m_im = new unsigned short[image_size];
}

void fifo_min::reset(INDEX _dist_bias)
{
	current_size = 0;
	ind_fifo = 0;
	ind_file = 0;
	dist_bias = _dist_bias;
}

INDEX fifo_min::load_next(dm_context &ctx, INDEX ind_sot, std::vector<bool> &flg_valid_image, STORE_REAL image_mean[])
{
	INDEX i, dimx, dimy;
	INDEX ret;
	// association ind_fifo <-> ind_file
	file_index[ind_fifo] = ind_file;
	// recording if it is a valid image
	flg_valid_image[ind_fifo] = flg_valid_image[ind_file];
	// filling FIFO
	if (current_size != size) ++current_size;

	//calculating the association ind_fifo <-> temporal delay
	for (i = 0; i<current_size; ++i)
		dist_map[i] = ind_sot - file_index[i] - dist_bias;

	if (true == flg_valid_image[ind_file])
	{
		// load image into FIFO
		ctx.time_reading_from_disk.start();
		if (false == load_image(ctx.image_ref, ctx.err(), ctx.ui.file_list[ind_file], dimy, dimx, true, m_im))
			run_fail("cannot read the image " + ctx.ui.file_list[ind_file]);
		ctx.time_reading_from_disk.stop();
		if (live_due(ctx, LIVE_IMAGE, false)) ctx.live->image(ind_file, m_im);
		if (1 == ctx.hw.image_to_dev(ctx, ind_fifo, image_mean[ind_file], m_im, false))
		{
			ctx.err() << "warning an image (index = " << ind_file << " appears to be null" << std::endl
				<< "\t=> average has been put equal to one to avoid bad divisions" << std::endl;
		}
	}
	else
	{
		image_mean[ind_file] = (STORE_REAL)(0.0);
	}

	if (true == flg_valid_image[ind_sot])
	{
		// load image to be subtracted to all images store into the FIFO
		ctx.time_reading_from_disk.start();
		if (false == load_image(ctx.image_ref, ctx.err(), ctx.ui.file_list[ind_sot], dimy, dimx, true, m_im))
			run_fail("cannot read the image " + ctx.ui.file_list[ind_sot]);
		ctx.time_reading_from_disk.stop();
		if (live_due(ctx, LIVE_IMAGE, false)) ctx.live->image(ind_sot, m_im);
		if (1 == ctx.hw.image_to_dev(ctx, -1, image_mean[ind_sot], m_im, false))
		{
			ctx.err() << "warning an image (index = " << ind_sot << " appears to be null" << std::endl
				<< "\t=> average has been put equal to one to avoid bad divisions" << std::endl;
		}
	}
	else
	{
		image_mean[ind_sot] = (STORE_REAL)(0.0);
	}

	//refreshing FIFO indices
	++ind_fifo;
	if (ind_fifo == size) ind_fifo = 0;

	ret = ind_file;
	++ind_file;
	return ret;
}

/*!
This function calculates a group of average of power spectra. See bool calc_power_spectra(INDEX dimy, INDEX dimx) for further details
*/
void calc_diagonal(dm_context &ctx, INDEX starting_index, unsigned int power_spectra_avg_counter[], fifo_min &fifo, INDEX nimages, STORE_REAL image_mean[], bool flg_debug)
{
	
	int flg_continue_averages = 1;
	// initializing array

	fifo.reset(starting_index);
	INDEX i = starting_index;
	while ((i<nimages) && (1 == flg_continue_averages))
	{
		fifo.load_next(ctx, i, ctx.ui.flg_valid_image, image_mean);
		if (true == ctx.ui.flg_valid_image[i])
		{
			ctx.time_differences.start();
			flg_continue_averages = diff_autocorr(ctx, ctx.ui.file_list.size(),fifo.current_size, power_spectra_avg_counter, i, fifo.file_index, fifo.dist_map, ctx.ui.flg_valid_image, ctx.ui.n_pw_averages);
			ctx.time_differences.stop();
			ctx.n_computed_diff += fifo.current_size;
		}

		++i;
		// progress, live view and stop request only (no effect on the computation)
		progress_update(ctx.rc, "correlation", ++ctx.prog_corr, ctx.prog_corr_total);
		if (live_due(ctx, LIVE_EXECUTION_MAP, false)) ctx.live->execution_map(ctx.ui.file_list.size(), ctx.execution_map.data());
		run_checkpoint(ctx.rc);
	}
	// the steps skipped when all the averages of this group are complete count as done
	ctx.prog_corr += (std::uint64_t)(nimages - i);
	progress_update(ctx.rc, "correlation", ctx.prog_corr, ctx.prog_corr_total);
}

/*!
This function unload th averaged power spectra from the video card and start the parallel
evaluation of the azimuthal average with the CPU.
*/
void pw_save_and_azth_avg(dm_context &ctx, unsigned int *radial_lut, INDEX starting_index,
	                         INDEX npw, INDEX dimr, MY_REAL azh_avgs[], STORE_REAL ram_power_spectra[] )
{
	if(true == ctx.ui.flg_write_azimuthal_avg)
		{
			power_spectra_from_dev(ctx, npw, ctx.ram_radial_lut, ram_power_spectra, starting_index, false);

			// writing power spectra to file
			if(true == ctx.ui.flg_write_power_spectra)
				{
					ctx.time_writing_on_disk.start();
					write_power_spectra(ctx, starting_index, npw, ctx.s_load_image.dimy/2, ctx.s_load_image.dimx, ram_power_spectra);
					ctx.time_writing_on_disk.stop();
				}

			power_spectra_to_azhavg(ctx.azh, npw, ram_power_spectra, &(azh_avgs[starting_index * dimr]));
			if (nullptr != ctx.live)
				for (INDEX kk = 0; kk < npw; ++kk)
				{
					const INDEX lag = kk + starting_index;
					if (live_due(ctx, LIVE_AZIMUTHAL, lag == ctx.live_last_lag))
						ctx.live->azimuthal_average(lag, &(azh_avgs[lag * dimr]), lag + 1);
				}

			//--------------------------------------------------------------------
			// Hi,yes, always me, welcome Mojtaba!
			if (ctx.ui.flg_graph_mode)
			{
				for (int kk = 0; kk < npw; ++kk)
				{
					display_update_azhavg(ctx, dimr, &(azh_avgs[(kk + starting_index) * dimr]));
					display_wait(ctx, 10);
				}
			}
			//-------------------------------------------------------------------
		}
	else
		{
			// loading power spectra to ram and eventually write them to file
			power_spectra_from_dev(ctx, npw, ctx.ram_radial_lut ,ram_power_spectra, starting_index, false);
			if(true == ctx.ui.flg_write_power_spectra)
				{
					ctx.time_writing_on_disk.start();
					write_power_spectra(ctx, starting_index, npw, ctx.s_load_image.dimy / 2, ctx.s_load_image.dimx, ram_power_spectra);
					ctx.time_writing_on_disk.stop();
				}
		}
}


int diff_autocorr(dm_context &ctx, INDEX dim_file_list, INDEX dim_fifo, unsigned int* counter_avg, INDEX ind_sot, INDEX* file_index, INDEX* dist_map, std::vector<bool>& flg_valid_image_fifo, INDEX n_max_avg)
{
	INDEX j, ind_dist;
	CUFFT_REAL coef1, coef2;
	int ret = 0;
	unsigned char* exe_map_row = &(ctx.execution_map[ind_sot * dim_file_list]);

	for (j = 0; j < dim_fifo; ++j)
	{
		//----------------------------------------------------------------------------
		// half power spectrum with average
		ind_dist = dist_map[j];

		// if number maximum number of averages have been reached for this power spectrum
		// no difference and refreshing of the power spectrum is made
		if ((n_max_avg != counter_avg[ind_dist]) && (true == flg_valid_image_fifo[j]))
		{
			coef1 = (CUFFT_REAL)(counter_avg[ind_dist]);
			++counter_avg[ind_dist];
			coef2 = (CUFFT_REAL)(1. / (CUFFT_REAL)(counter_avg[ind_dist]));
			coef1 *= coef2;

			ctx.hw.diff_power_spectrum_to_avg(ctx, coef1, coef2, j, ind_dist);

			exe_map_row[file_index[j]] += (unsigned char)(1);

			ret = 1;
		}

	}

	return ret;
}

bool calc_power_spectra(dm_context &ctx, INDEX dimy, INDEX dimx)
{
		//------------------------------------------------------------------
	// declaration

	// allocation
	INDEX j, jj;
	INDEX nimages = (INDEX)(ctx.ui.file_list.size());
	
	int percentexe = 0;
	bool flg_continue = true;
	// work areas of this function: released also when the run ends early (exception run_end)
	STORE_REAL *ram_power_spectra(NULL);
	std::unique_ptr<STORE_REAL[]> ram_power_spectra_mem;
	std::vector<STORE_REAL> image_mean_mem(nimages, (STORE_REAL)(0));
	STORE_REAL *image_mean = image_mean_mem.data();
	std::vector<unsigned int> power_spectra_avg_counter_mem;
	unsigned int* power_spectra_avg_counter(NULL);
	std::vector<MY_REAL> azh_avgs_mem;
	INDEX useri_dist_max;


	// thread init
	INDEX dimr = 0;
	MY_REAL *azh_avgs = NULL;

	std::string filename;

	//--------------------------------------------------------------------
	// radial look up table (lut) preparation
	radial_lut_dimr_from_max_freq(dimy/2, dimx, (float)(ctx.ui.frequency_max), ctx.dim_radial_lut);
	ctx.ram_radial_lut = new unsigned int[ctx.dim_radial_lut];
	ctx.radial_lut_length = ctx.dim_radial_lut;
	radial_storage_lut(dimy/2, dimx, ctx.dim_radial_lut, ctx.ram_radial_lut);

	//--------------------------------------------------------------------
	if (ctx.ui.flg_graph_mode)
	{
		display_radial_lut(ctx, dimy, dimx, ctx.dim_radial_lut, ctx.ram_radial_lut);
		display_wait(ctx, 10);
	}
	//--------------------------------------------------------------------


	//---------------------------------------------------------------------
	// cuda allocation
	// a CUDA error left by an earlier call ends a GPU run (code 2); on CPU it is only reported, as before
	// (e.g. no CUDA device: cuda_init failed and the run was moved to the CPU)
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess)
	{
		if (HARDWARE_GPU == ctx.ui.hardware) DM_CUDA(err);
		ctx.out() << "Error: " << cudaGetErrorString(err) << std::endl;
	}

	// time correlation on GPU: dedicated pipeline (timecorr_gpu.cu) with its own memory management
	const bool flg_tc_gpu_pipeline = (DIFFMICRO_MODE_TIMECORRELATION == ctx.ui.execution_mode) &&
		(HARDWARE_GPU == ctx.ui.hardware) && timecorr_gpu_pipeline_enabled();
	if((false == flg_tc_gpu_pipeline) &&
		 (0 != ctx.hw.diffmicro_allocation(ctx, ctx.ui.execution_mode, nimages, dimy, dimx, ctx.dim_radial_lut, ctx.ram_radial_lut)))
		{
			run_exit(DIFFMICRO_EXIT_RUNTIME, "error in allocating device memory");
		}

	err = cudaGetLastError();
	if (err != cudaSuccess)
	{
		if (HARDWARE_GPU == ctx.ui.hardware) DM_CUDA(err);
		ctx.out() << "Error: " << cudaGetErrorString(err) << std::endl;
	}

	//----------------------------------------------------------------
	// Azimuthal averages initialization
	if((dimx == dimy) && (true == ctx.ui.flg_write_azimuthal_avg))
		{
			power_spectra_to_azhavg_init(ctx.azh, ctx.ui.nthread, dimx/2, dimr);
			// (zero-initialized: the first distance is never calculated and so stays zero)
			azh_avgs_mem.assign(dimr * nimages, (MY_REAL)(0));
			azh_avgs = azh_avgs_mem.data();
		}
	else
		{
			ctx.ui.flg_write_azimuthal_avg = false;
		}

	//-------------------------------------------------------------------
	// printing execution main parameters
	ctx.out() <<"number of images : "<<nimages<<std::endl;
	ctx.out() <<"image size : "<<dimx<<" x "<<dimy<<std::endl;
	if (false == flg_tc_gpu_pipeline)
		ctx.out() <<"number of storable FFTs : "<<ctx.s_fft_images.numerosity<<std::endl<<std::endl;

	// outputs are written under temporary names and renamed at the end of a successful run (diffmicro_progress.h)
	run_checkpoint(ctx.rc);
	ctx.out() <<"calculating power spectra ..."<<std::endl;
	// live views: what the run will deliver (the last lag is set again by the FIFO path, from delay_max)
	ctx.live_last_lag = (0 < nimages) ? nimages - 1 : 0;
	if (nullptr != ctx.live)
		ctx.live->geometry(dimx, dimy, nimages, (true == ctx.ui.flg_write_azimuthal_avg) ? dimr : 0,
			DIFFMICRO_MODE_FIFO == ctx.ui.execution_mode, ctx.dim_radial_lut, ctx.ram_radial_lut);
	if ((nullptr != ctx.live_first_image) && live_due(ctx, LIVE_IMAGE, true)) ctx.live->image(0, ctx.live_first_image);
	//---------------------------------------------------------------------
	// this we need later to show the azimuthal averages
	if (ctx.ui.flg_graph_mode)
		display_open_azhavg(ctx, dimr);
	switch (ctx.ui.execution_mode)
	{
	case DIFFMICRO_MODE_FIFO:
		//-------------------------------------------------------------------
		// group averages initialization
		power_spectra_avg_counter_mem.assign(ctx.ui.file_list.size(), 0u);
		power_spectra_avg_counter = power_spectra_avg_counter_mem.data();
		ram_power_spectra_mem.reset(new STORE_REAL[ctx.s_power_spectra.numerosity * dimx * dimy / 2]);
		ram_power_spectra = ram_power_spectra_mem.get();
		calc_power_spectra_fifo(ctx, nimages, useri_dist_max, image_mean, dimr,
			                      power_spectra_avg_counter, ram_power_spectra, azh_avgs);
		if (ctx.ui.flg_graph_mode)
			display_average_counter(ctx, ctx.ui.file_list.size(), power_spectra_avg_counter);
		if (nullptr != ctx.live) ctx.live->average_counter(ctx.ui.file_list.size(), power_spectra_avg_counter);

		break;
	case DIFFMICRO_MODE_TIMECORRELATION:
		power_spectra_avg_counter_mem.assign(ctx.ui.file_list.size(), 0u);
		power_spectra_avg_counter = power_spectra_avg_counter_mem.data();
		if (true == flg_tc_gpu_pipeline)
		{
			if (false == calc_power_spectra_timecorr_gpu(ctx, dimy, dimx, nimages, image_mean, dimr, azh_avgs))
			{
				run_exit(DIFFMICRO_EXIT_RUNTIME, "error in the time correlation GPU pipeline (see the messages above)");
			}
		}
		else
		{
			ram_power_spectra_mem.reset(new STORE_REAL[ctx.s_power_spectra.numerosity * dimx * dimy / 2]);
			ram_power_spectra = ram_power_spectra_mem.get();
			calc_power_spectra_autocorr(ctx, dimy, dimx, nimages, image_mean, dimr, power_spectra_avg_counter,
				ram_power_spectra, azh_avgs);
		}
		for (INDEX i = 0; i < nimages; i++) 

		{

			power_spectra_avg_counter[i] = nimages - i;

		}
		if (nullptr != ctx.live) ctx.live->average_counter(nimages, power_spectra_avg_counter);
		break;
	default:
		break;
	}
	if (ctx.ui.flg_graph_mode)
	{
		display_image_mean(ctx, ctx.ui.file_list.size(), image_mean);
		display_wait(ctx, 100);
	}
	if (nullptr != ctx.live) ctx.live->image_means(nimages, image_mean);

	ctx.out() << "... power spectra calculated" << std::endl;

	//--------------------------------------------------------------------------
	// write to file section (the log, last file of the write stage, is written by main).
	// The files get their final names, and @result lines, in outputs_commit at the end of main.
	run_checkpoint(ctx.rc);
	ctx.write_stage_done = 0;
	ctx.write_stage_total = (ctx.ui.flg_write_images_avg ? 1 : 0) + (ctx.ui.flg_write_azimuthal_avg ? 1 : 0) + 2;
	progress_update(ctx.rc, "write", ctx.write_stage_done, ctx.write_stage_total);
	ctx.time_writing_on_disk.start();
	if(true == ctx.ui.flg_write_images_avg)
		{
			if (false == write_vet_to_file(ctx.rc, "means", ctx.ui.images_avg_filename, nimages, image_mean))
				run_fail("cannot write " + output_temp_name(ctx.ui.images_avg_filename));
			progress_update(ctx.rc, "write", ++ctx.write_stage_done, ctx.write_stage_total);
		}

	if(true == ctx.ui.flg_write_azimuthal_avg)
		{
			if (false == write_mat_to_file(ctx.rc, "azimuthal", ctx.ui.azimuthal_avg_filename, nimages, dimr, azh_avgs))
				run_fail("cannot write " + output_temp_name(ctx.ui.azimuthal_avg_filename));
			progress_update(ctx.rc, "write", ++ctx.write_stage_done, ctx.write_stage_total);
		}
	ctx.time_writing_on_disk.stop();

	if (false == ctx.ui.write_time_sequence_to_file(ctx.rc))
		run_fail("cannot write " + output_temp_name(ctx.ui.time_sequence_filename));
	progress_update(ctx.rc, "write", ++ctx.write_stage_done, ctx.write_stage_total);

 //--------------------------------------------------------------------------
	// memory free operations
	ctx.hw.diffmicro_deallocation(ctx);
	power_spectra_to_azhavg_free(ctx.azh);
	delete[] ctx.ram_radial_lut;
	ctx.ram_radial_lut = NULL;

	return true;
}

void plot_dynamics(dm_context &ctx, INDEX dimx){
#ifndef DIFFMICRO_WITH_MATLAB
	// plotting is delegated to the MATLAB engine, which is an optional dependency
	ctx.out() << "MATLAB support not compiled in: azimuthal averages written to " << ctx.ui.azimuthal_avg_filename << std::endl;
	return;
#else
	Engine* m_Engine = engOpen(NULL);
	if (NULL == m_Engine)
	{
		ctx.err() << "MATLAB engine could not be started: plot skipped" << std::endl;
		return;
	}
	int d = (int)dimx;
	int fr = (int)ctx.ui.frequency_max;
	std::string pp = ctx.ui.azimuthal_avg_filename;

	//mxArray* path_ = mxCreateDoubleMatrix(100, 1, mxSTRING);
	mxArray* dimx_crop = mxCreateDoubleMatrix(1, 1, mxREAL);
	mxArray* fr_max = mxCreateDoubleMatrix(1, 1, mxREAL);
	mxArray* path_dinamics;
	//memcpy((void*)mxGetPr(dimx_crop), (void*)d, sizeof(int) );
	//engPutVariable(m_Engine, "dimx_cro", dimx_crop);
	//char* pt = mxGetPr(dimx_crop);

	double* d_crop = mxGetPr(dimx_crop);
	d_crop[0] = (double)d;
	engPutVariable(m_Engine, "dimx_cr", dimx_crop);

	double* f = mxGetPr(fr_max);
	f[0] = (double)fr;
	engPutVariable(m_Engine, "frequency_max", fr_max);

	// the file still has its temporary name here (renamed by outputs_commit at the end of main)
	path_dinamics = mxCreateString(output_temp_name(ctx.ui.azimuthal_avg_filename).c_str());
	engPutVariable(m_Engine, "p_dinamics", path_dinamics);

	engEvalString(m_Engine, "fid = fopen(p_dinamics, 'rb');");
	engEvalString(m_Engine, "size = fread(fid, 1, 'uint16');");
	engEvalString(m_Engine, "dimy = fread(fid, 1, 'uint16');");
	engEvalString(m_Engine, "dimx = fread(fid, 1, 'uint16');");
	engEvalString(m_Engine, "azhavgs = fread(fid, [dimx, dimy], 'double');");
	engEvalString(m_Engine, "dimazh = [dimx dimy];");
	engEvalString(m_Engine, "figure(1);");
	engEvalString(m_Engine, "left = 2;");
	engEvalString(m_Engine, "right = min(dimx_cr(1) / 2, frequency_max);");
	engEvalString(m_Engine, "xx = (left:right);");
	engEvalString(m_Engine, "loglog(xx, (azhavgs(left:right, 1)), 'k');");
	engEvalString(m_Engine, "hold on;");
	engEvalString(m_Engine, "n = 2;");
	engEvalString(m_Engine, "while (n <= dimazh(2) / 4) loglog(xx, (azhavgs(left:right, n)), 'k');loglog(xx, (azhavgs(left:right, n + 1)), 'r');loglog(xx, (azhavgs(left:right, n + 2)), 'g');loglog(xx, (azhavgs(left:right, n + 3)), 'b');n = n + 4;end");
#endif
}

void calc_power_spectra_fifo(dm_context &ctx, INDEX nimages, INDEX &useri_dist_max, STORE_REAL* image_mean, INDEX &dimr, unsigned int* power_spectra_avg_counter, STORE_REAL* ram_power_spectra, MY_REAL* azh_avgs)
{
	INDEX j, jj;
	lldiv_t group;
	INDEX n_group, group_rem;
	fifo_min fifo;
	INDEX npw;

	if (nimages <= ctx.ui.dist_max)
	{
		useri_dist_max = nimages - 1;
	}
	else
	{
		useri_dist_max = ctx.ui.dist_max;
	}
	ctx.live_last_lag = useri_dist_max;

	group = std::div((long long)(useri_dist_max), (long long)(ctx.s_power_spectra.numerosity));
	n_group = (INDEX)(group.quot);
	ctx.n_groups_reload = n_group + 1;
	group_rem = (INDEX)(group.rem);
	//----------------------------------------------------------------------
	// progress: one step per image of each group's calc_diagonal loop; one per spectrum unloaded
	{
		std::uint64_t tot = 0;
		const INDEX ngr = n_group + ((0 != group_rem) ? 1 : 0);
		for (INDEX g = 0; g < ngr; ++g)
		{
			const INDEX start = 1 + g * ctx.s_power_spectra.numerosity;
			if (start < nimages) tot += (std::uint64_t)(nimages - start);
		}
		ctx.prog_corr = 0;
		ctx.prog_corr_total = tot;
		ctx.prog_azh = 0;
		ctx.prog_azh_total = (std::uint64_t)(useri_dist_max);
		progress_update(ctx.rc, "correlation", 0, ctx.prog_corr_total);
		progress_update(ctx.rc, "azimuthal", 0, ctx.prog_azh_total);
	}
	//----------------------------------------------------------------------
	if (ctx.ui.flg_graph_mode)
		display_execution_map(ctx, ctx.ui.file_list.size(), ctx.execution_map.data());
	//---------------------------------------------------------------------
	fifo.init(ctx.s_power_spectra.numerosity, ctx.s_load_image.dim);

	// one group of ctx.s_power_spectra.numerosity lags after the other: the groups share the FIFO and the device
	// accumulators of the spectra, so they cannot run concurrently, and a group must be unloaded
	// (pw_save_and_azth_avg) before the next one overwrites the accumulators.
	// (Before: one std::thread per group, all at the same time, and a std::thread th1 that was never joined:
	// std::terminate, exit 134, whenever the lags did not fit in memory in one pass.)
	for (j = 0; j < n_group; ++j)
	{
		jj = 1 + j * ctx.s_power_spectra.numerosity;
		// calculating a group of power spectra
		calc_diagonal(ctx, jj, &(power_spectra_avg_counter[jj]), fifo, nimages, image_mean);
		// npw is the number of power spectra to be transfered from the video card to the ram
		npw = ctx.s_power_spectra.numerosity;
		pw_save_and_azth_avg(ctx, ctx.ram_radial_lut, jj, npw, dimr, azh_avgs, ram_power_spectra);
		ctx.prog_azh += (std::uint64_t)(npw);
		progress_update(ctx.rc, "azimuthal", ctx.prog_azh, ctx.prog_azh_total);
	}
	//----------------------------------------------------------------------
	// out of group elements
	if (0 != group_rem)
	{
		fifo.init(group_rem, ctx.s_load_image.dim);
		jj = 1 + j * ctx.s_power_spectra.numerosity;
		calc_diagonal(ctx, jj, &(power_spectra_avg_counter[jj]), fifo, nimages, image_mean);
		npw = group_rem;
		pw_save_and_azth_avg(ctx, ctx.ram_radial_lut, jj, npw, dimr, azh_avgs, ram_power_spectra);
		ctx.prog_azh += (std::uint64_t)(npw);
		progress_update(ctx.rc, "azimuthal", ctx.prog_azh, ctx.prog_azh_total);
	}
	//-------------------------------------------------------------------------
	update_execution_map(ctx, ctx.ui.file_list.size(), ctx.execution_map.data());
	if (live_due(ctx, LIVE_EXECUTION_MAP, true)) ctx.live->execution_map(ctx.ui.file_list.size(), ctx.execution_map.data());
	progress_finish(ctx.rc, "correlation", ctx.prog_corr_total);
	progress_finish(ctx.rc, "azimuthal", ctx.prog_azh_total);
}

void calc_power_spectra_autocorr(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX nimages, STORE_REAL* image_mean, INDEX& dimr, unsigned int* power_spectra_avg_counter, STORE_REAL* ram_power_spectra, MY_REAL* azh_avgs)
{
	INDEX j,i;
	lldiv_t group;
	INDEX n_group, group_rem;
	fifo_min fifo;
	INDEX npw;
	std::vector<unsigned short> m_im_mem(dimy * dimx);
	unsigned short* m_im = m_im_mem.data();

	group = std::div((long long)(ctx.s_fft_images.dim), (long long)(ctx.s_time_series.numerosity));
	n_group = (INDEX)(group.quot);
	ctx.n_groups_reload = n_group + 1;
	group_rem = (INDEX)(group.rem);
	//-----------------------------------------
	// progress: images read (all of them once per group), groups analysed, lags unloaded
	{
		const std::uint64_t ngr = (std::uint64_t)(n_group) + ((0 != group_rem) ? 1 : 0);
		ctx.prog_load = 0;
		ctx.prog_load_total = ngr * (std::uint64_t)(nimages);
		ctx.prog_corr = 0;
		ctx.prog_corr_total = ngr;
		ctx.prog_azh = 0;
		ctx.prog_azh_total = (std::uint64_t)(nimages);
		progress_update(ctx.rc, "load", 0, ctx.prog_load_total);
		progress_update(ctx.rc, "correlation", 0, ctx.prog_corr_total);
		progress_update(ctx.rc, "azimuthal", 0, ctx.prog_azh_total);
	}
	//-----------------------------------------
	for (i = 0; i < n_group; ++i)
	{
		// 1) load all images to dev and move the fft values into the storage
		load_memory_for_time_correlation(ctx, dimx, dimy, nimages, i* ctx.s_time_series.numerosity, ctx.s_time_series.numerosity, m_im, image_mean);
		// 2) analyze the time series 
		ctx.hw.time_series_analysis(ctx);
		// 3) unrol time series and save partial results
		save_partial_timeseries(ctx, nimages, i, ctx.s_time_series.numerosity, ram_power_spectra);
		progress_update(ctx.rc, "correlation", ++ctx.prog_corr, ctx.prog_corr_total);
	}
	if (0 != group_rem)
	{
		// 1) load all images to dev and move the fft values into the storage
		load_memory_for_time_correlation(ctx, dimx, dimy, nimages, i* ctx.s_time_series.numerosity, group_rem, m_im, image_mean);
		// 2) analyze the time series 
		ctx.hw.time_series_analysis(ctx);
		// 3) unrol time series and save partial results
		save_partial_timeseries(ctx, nimages, i, group_rem, ram_power_spectra);
		progress_update(ctx.rc, "correlation", ++ctx.prog_corr, ctx.prog_corr_total);
	}
	//-------------------------------------------------
	// reload merged partial results 
	read_memory_after_time_correlation(ctx, nimages, dimr, azh_avgs, ram_power_spectra);
}

void load_memory_for_time_correlation(dm_context &ctx, INDEX dimx, INDEX dimy, INDEX nimages, INDEX start_spacial_freq_in_lut, INDEX dimfreq, unsigned short *m_im, FFTW_REAL *image_mean)
{
	INDEX ifile;
	for (ifile = 0; ifile < nimages; ++ifile)
	{
		ctx.time_reading_from_disk.start();
		if (false == load_image(ctx.image_ref, ctx.err(), ctx.ui.file_list[ifile], dimy, dimx, true, m_im))
			run_fail("cannot read the image " + ctx.ui.file_list[ifile]);
		ctx.time_reading_from_disk.stop();
		if (live_due(ctx, LIVE_IMAGE, false)) ctx.live->image(ifile, m_im);
		if (1 == ctx.hw.image_to_dev(ctx, -1, image_mean[ifile], m_im, false))
		{
			ctx.err() << "warning an image (index = " << ifile << " appears to be null" << std::endl
				<< "\t=> average has been put equal to one to avoid bad divisions" << std::endl;
		}
		ctx.time_reshuffling_memory.start();
		ctx.hw.lutfft_to_timeseries(ctx, dimfreq, (FFTW_REAL)(1.0), ifile, start_spacial_freq_in_lut);
		ctx.time_reshuffling_memory.stop();
		progress_update(ctx.rc, "load", ++ctx.prog_load, ctx.prog_load_total);
		run_checkpoint(ctx.rc);
	}
}

void save_partial_timeseries(dm_context &ctx, INDEX nimages, INDEX igroup, INDEX dimgroup, STORE_REAL *ram_power_spectra)
{
	// ram_power_spectra is used as temporary memory area becuase it is big enough
	INDEX i, ifile;
	for (ifile = 0; ifile < nimages; ++ifile)
	{
		// the result can be put at the beggining of the memory area start_freq = 0

		ctx.time_reshuffling_memory.start();
		ctx.hw.timeseries_to_lutpw(ctx, dimgroup, (FFTW_REAL)(1.0), ifile, (INDEX)(0), ram_power_spectra);
		ctx.time_reshuffling_memory.stop();

		ctx.time_writing_on_disk.start();
		writeappend_partial_lutpw(ctx.rc, ctx.ui.power_spectra_filename, igroup, ifile, dimgroup, ram_power_spectra);
		ctx.time_writing_on_disk.stop();
		run_checkpoint(ctx.rc);
	}
}


void read_memory_after_time_correlation(dm_context &ctx, INDEX nimages, INDEX dimr, MY_REAL *azh_avgs, FFTW_REAL *ram_power_spectra)
{
	INDEX i,ifile;
	for (ifile = 0; ifile < nimages; ++ifile)
	{
		// Warning for cpu execution:
		// We load the file to ctx.dev_power_spectra_cpu which is the variable read by the
		// function pw_save_and_azth_avg to simulate the download of data from gpu.

		ctx.time_reading_from_disk.start();
		read_mergedpartial_lutpw(ctx.rc, ctx.ui.power_spectra_filename, ifile, ctx.s_fft_images.dim, ctx.dev_power_spectra_cpu);
		ctx.time_reading_from_disk.stop();

		pw_save_and_azth_avg(ctx, ctx.ram_radial_lut, ifile, (INDEX)(1), dimr, azh_avgs, ram_power_spectra);
		progress_update(ctx.rc, "azimuthal", ++ctx.prog_azh, ctx.prog_azh_total);
		run_checkpoint(ctx.rc);
	}
}

void time_series_analysis_cpu(dm_context &ctx)
{
	ctx.time_time_correlation.start();
	timeseries_analysis_cpu(ctx, ctx.ui.nthread);
	ctx.time_time_correlation.stop();
}

void power_spectra_from_dev(dm_context &ctx, INDEX n_pw, unsigned int* radial_lut, STORE_REAL ram_power_spectra[], INDEX start_dist_display, bool flg_debug)
{
	INDEX i, dim_normal;
	STORE_REAL* power_spectrum_r;
	ctx.time_from_device_to_host.start();

	dim_normal = ctx.s_load_image.dim / 2;

	power_spectrum_r = new STORE_REAL[ctx.s_power_spectra.dim * ctx.s_power_spectra.numerosity];

	ctx.hw.copy_power_spectra_from_dev(ctx, power_spectrum_r);
	//---------------------------------------------------------------
	if (ctx.ui.flg_graph_mode)
	{
		for (int kk = 0; kk < n_pw; ++kk)
		{
			display_power_spectrum_r(ctx, kk + start_dist_display, &(power_spectrum_r[kk * ctx.s_power_spectra.dim]));
			display_wait(ctx, 10);
		}
	}
	if (nullptr != ctx.live)
		for (INDEX kk = 0; kk < n_pw; ++kk)
			if (live_due(ctx, LIVE_SPECTRUM, kk + start_dist_display == ctx.live_last_lag))
				ctx.live->power_spectrum(kk + start_dist_display, &(power_spectrum_r[kk * ctx.s_power_spectra.dim]));
	//---------------------------------------------------------------

	for (i = 0; i < n_pw; ++i)
		radial_lut_rad_to_normal(dim_normal, ctx.s_power_spectra.dim, ctx.ram_radial_lut,
			&(power_spectrum_r[i * ctx.s_power_spectra.dim]), &(ram_power_spectra[i * dim_normal]));

	ctx.time_from_device_to_host.stop();

	delete[] power_spectrum_r;

	if (true == flg_debug && ctx.ui.flg_graph_mode)
	{
		for (i = 0; i < n_pw; ++i)
		{
			display_power_spectrum_normal(ctx, 0, &(ram_power_spectra[i * dim_normal]));
		}
	}

}