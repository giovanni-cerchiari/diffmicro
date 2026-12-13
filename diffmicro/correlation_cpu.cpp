/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 08/2011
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
These functions are written for diffmicro.exe application.
*/

#include "stdafx.h"
#include "correlation.h"
#include <thread>

// The memory areas, FFTW plans and sizes of a run are members of dm_context (diffmicro_context.h).

void shorttorealwithgain_cpu(INDEX dim, unsigned short vets[], FFTW_REAL gain, FFTW_COMPLEX vetc[])
{
	for(INDEX i=0; i<dim; ++i)
		{
			vetc[i][0] = gain * (FFTW_REAL)(vets[i]);
			vetc[i][1] = 0.;
		}
}

void short_to_real_with_gain_cpu(INDEX nth, INDEX dim, unsigned short vets[], FFTW_REAL gain, FFTW_COMPLEX vetc[])
{
	INDEX i;
	lldiv_t d;
	std::thread** th;
	th = new std::thread * [nth];

	d = std::lldiv((long long)dim, (long long)nth);

	// starting all threads
	for (i = 0; i < nth; ++i)
		th[i] = new std::thread(shorttorealwithgain_cpu, d.quot, &(vets[i * d.quot]), gain, &(vetc[i * d.quot]));
	if (0 < d.rem)
		shorttorealwithgain_cpu(d.rem, & (vets[i * d.quot]), gain, & (vetc[i * d.quot]));

	// waiting for all threads to finish
	for (i = 0; i < nth; ++i)
	{
		th[i]->join();
		delete th[i];
	}

	delete[] th;
}

void complextocomplexwithgain_cpu(INDEX dim, FFTW_COMPLEX vets[], FFTW_REAL gain, FFTW_COMPLEX vetc[])
{
	for (INDEX i = 0; i < dim; ++i)
	{
		vetc[i][0] = gain * (FFTW_REAL)(vets[i][0]);
		vetc[i][1] = gain * (FFTW_REAL)(vets[i][1]);
	}
}

void complex_to_complex_with_gain_cpu(INDEX nth, INDEX dim, FFTW_COMPLEX vets[], FFTW_REAL gain, FFTW_COMPLEX vetc[])
{
	INDEX i;
	lldiv_t d;
	std::thread** th;
	th = new std::thread * [nth];

	d = std::lldiv((long long)dim, (long long)nth);

	// starting all threads
	for (i = 0; i < nth; ++i)
		th[i] = new std::thread(complextocomplexwithgain_cpu, d.quot, &(vets[i * d.quot]), gain, &(vetc[i * d.quot]));
	if (0 < d.rem)
		complextocomplexwithgain_cpu(d.rem, &(vets[i * d.quot]), gain, &(vetc[i * d.quot]));

	// waiting for all threads to finish
	for (i = 0; i < nth; ++i)
	{
		th[i]->join();
		delete th[i];
	}

	delete[] th;
}

void complextorealwithgain_cpu(INDEX dim, FFTW_COMPLEX vets[], FFTW_REAL gain, FFTW_REAL vetc[])
{
	for (INDEX i = 0; i < dim; ++i)
	{
		vetc[i] = gain * vets[i][0];
	}
}

void complex_to_real_with_gain_cpu(INDEX nth, INDEX dim, FFTW_COMPLEX vets[], FFTW_REAL gain, FFTW_REAL vetc[])
{
	INDEX i;
	lldiv_t d;
	std::thread** th;
	th = new std::thread * [nth];

	d = std::lldiv((long long)dim, (long long)nth);

	// starting all threads
	for (i = 0; i < nth; ++i)
		th[i] = new std::thread(complextorealwithgain_cpu, d.quot, &(vets[i * d.quot]), gain, &(vetc[i * d.quot]));
	if (0 < d.rem)
		complextorealwithgain_cpu(d.rem, &(vets[i * d.quot]), gain, &(vetc[i * d.quot]));

	// waiting for all threads to finish
	for (i = 0; i < nth; ++i)
	{
		th[i]->join();
		delete th[i];
	}

	delete[] th;
}



void cpx_row2col_gain_cpu(INDEX dim, INDEX dimx_in, INDEX i_row_in, FFTW_COMPLEX in[], FFTW_REAL gain, INDEX dimx_out, INDEX i_col_out, FFTW_COMPLEX out[])
{
	INDEX i_in, i_out;
	for (INDEX i = 0; i < dim; ++i)
	{
		i_in = i_row_in * dimx_in + i;
		i_out = i * dimx_out + i_col_out;

		out[i_out][0] = gain * in[i_in][0];
		out[i_out][1] = gain * in[i_in][1];
	}
}

void cpx_col2row_gain_cpu(INDEX dimcopy, INDEX dimx_in, INDEX i_col_in, FFTW_COMPLEX in[], FFTW_REAL gain, INDEX dimx_out, INDEX i_row_out, FFTW_COMPLEX out[])
{
	INDEX i_in, i_out;
	for (INDEX i = 0; i < dimcopy; ++i)
	{
		i_in = i * dimx_in + i_col_in;
		i_out = i_row_out * dimx_out + i;

		out[i_out][0] = gain * in[i_in][0];
		out[i_out][1] = gain * in[i_in][1];
	}
}

void lutfft_to_timeseries_cpu(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq)
{
	cpx_row2col_gain_cpu(dimcopy, (INDEX)(1), starting_freq, ctx.dev_image_sot_cpu, gain,
		                   ctx.s_time_series.dim, t, ctx.dev_images_cpu);
}

void timeseries_to_lutfft_cpu(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq)
{
	cpx_col2row_gain_cpu(dimcopy, ctx.s_time_series.dim, t, ctx.dev_images_cpu, gain,
		(INDEX)(1), starting_freq, ctx.dev_image_sot_cpu);
}

void timeseries_to_lutpw_cpu(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq, STORE_REAL *ram_power_spectra)
{
	timeseries_to_lutfft_cpu(ctx, dimcopy, gain, t, starting_freq);
	//complex_to_real_with_gain_cpu(ctx.ui.nthread, dimcopy, ctx.dev_image_sot_cpu,
	//		(FFTW_REAL)(1.0), ctx.dev_power_spectra_cpu);
	complex_to_real_with_gain_cpu(ctx.ui.nthread, dimcopy, ctx.dev_image_sot_cpu,
		(FFTW_REAL)(1.0), ram_power_spectra);
}

void timeseriesanalysis_cpu(INDEX dimtimeseries, FFTW_COMPLEX *tseries, INDEX dimfft, FFTW_COMPLEX *fft_memory, fftw_plan *tplan, FFTW_REAL *corr_memory)
{
	INDEX i;
	//----------------------------------------------
	// Calculating the average of the absolute squares
	averagesabs2_array_cpu(dimtimeseries, tseries, corr_memory);

	//----------------------------------------------
	// preparing Fourier variables

	//-----------------------------------------------
	// zeroing all fft memory for zero padding and copying data with normalization to fft memory
	for (i = 0; i < dimfft; ++i)
	{
		fft_memory[i][0] = 0.0;
		fft_memory[i][1] = 0.0;
	}
	gaincomplex_cpu(dimtimeseries, tseries, (FFTW_REAL)(1. / std::sqrt((FFTW_REAL)(dimfft))), fft_memory);
	//----------------------------------------------

	// FFT execution
	fftw_execute(tplan[0]);
	// evaluating abs^2
	complexabs2_cpu(dimfft, fft_memory, fft_memory);
	// FFT execution. Given the conditions
	// - we are only interested in the real part
	// - we start from a real function generated by the absolute value
	// Then the direct and inverse FFT are equivalent. We can re-use plan_direct!
	fftw_execute(tplan[0]);
	updatewithdivrebyramp_cpu(dimtimeseries, dimtimeseries, fft_memory, corr_memory);
	// copy the result  back to original memory area
	for (i = 0; i < dimtimeseries; ++i)
	{
		tseries[i][0] = corr_memory[i];
		tseries[i][1] = 0.0;
	}
}

void timeseriesanalysis_cpu(INDEX dimtimeseries, INDEX dim_t, FFTW_COMPLEX* tseries, INDEX dimfft, FFTW_COMPLEX* fft_memory, fftw_plan* tplan, FFTW_REAL* corr_memory)
{
	INDEX i;
	//----------------------------------------------
	// Calculating the average of the absolute squares
	averagesabs2_array_cpu(dimtimeseries,dim_t, tseries, corr_memory);


	for (INDEX j = 0; j < dim_t; ++j)
	{
		//----------------------------------------------
		// preparing Fourier variables

		//-----------------------------------------------
		// zeroing all fft memory for zero padding and copying data with normalization to fft memory
		for (i = 0; i < dimfft; ++i)
		{
			fft_memory[i][0] = 0.0;
			fft_memory[i][1] = 0.0;
		}
		gaincomplex_cpu(dimtimeseries, tseries, (FFTW_REAL)(1. / std::sqrt((FFTW_REAL)(dimfft))), fft_memory);
		//----------------------------------------------

		// FFT execution
		fftw_execute(tplan[0]);
		// evaluating abs^2
		complexabs2_cpu(dimfft, fft_memory, fft_memory);
		// FFT execution. Given the conditions
		// - we are only interested in the real part
		// - we start from a real function generated by the absolute value
		// Then the direct and inverse FFT are equivalent. We can re-use plan_direct!
		fftw_execute(tplan[0]);
		updatewithdivrebyramp_cpu(dimtimeseries, dimtimeseries, fft_memory, corr_memory);
		// copy the result  back to original memory area
		for (i = 0; i < dimtimeseries; ++i)
		{
			tseries[i][0] = corr_memory[i];
			tseries[i][1] = 0.0;
		}
	}
}

void timeseriesanalysisgroup_cpu(INDEX dimgroup, INDEX dimtimeseries, FFTW_COMPLEX* tseries, INDEX dimfft, FFTW_COMPLEX* fft_memory, fftw_plan *tplan, FFTW_REAL* corr_memory)
{
	INDEX i;
	for (i = 0; i < dimgroup; ++i)
		timeseriesanalysis_cpu(dimtimeseries, &(tseries[i*dimtimeseries]), dimfft, fft_memory, tplan, corr_memory);
}

void timeseries_analysis_cpu(dm_context &ctx, INDEX nth)
{
	INDEX i;
	lldiv_t d;
	std::thread** th;
	th = new std::thread * [nth];

	d = std::lldiv((long long)(ctx.s_time_series.numerosity), (long long)(nth));

	// starting all threads
	// note that of memory areas ctx.dev_fft_time_cpu and ctx.dev_corr_cpu there are only as many as threads to be started!
	// the memory jump should NOT be multiplied by d.quot
	for (i = 0; i < nth; ++i)
		th[i] = new std::thread(timeseriesanalysisgroup_cpu, d.quot, ctx.s_time_series.dim, &(ctx.dev_images_cpu[i * d.quot * ctx.s_time_series.dim]), ctx.s_fft_time.dim,
			      &(ctx.dev_fft_time_cpu[i * ctx.s_fft_time.dim]), &(ctx.fftw_plantime[i]), &(ctx.dev_corr_cpu[i * ctx.s_time_series.dim]) );
	// waiting for all threads to finish
	for (i = 0; i < nth; ++i)
	{
		th[i]->join();
		delete th[i];
	}

	// doing the remanence.
	// This must be done after the join to use the frit existing fftw plan and memory areas
	if (0 < d.rem)
		timeseriesanalysisgroup_cpu(d.rem, ctx.s_time_series.dim, &(ctx.dev_images_cpu[i * d.quot * ctx.s_time_series.dim]), ctx.s_fft_time.dim,
						ctx.dev_fft_time_cpu, ctx.fftw_plantime, ctx.dev_corr_cpu );

	delete[] th;
}



/*! WARNING: Do not use this function in multithreading!!!*/
void gaincomplexlut_cpu(INDEX dim, unsigned int* lut, FFTW_COMPLEX in[], FFTW_REAL gain, FFTW_COMPLEX out[])
{
	for (INDEX i = 0; i < dim; ++i)
	{
		out[i][0] = gain * in[lut[i]][0];
		out[i][1] = gain * in[lut[i]][1];
	}
}


//	cThread *th_diffpw ;
//	diffpwtavg_arg<STORE_REAL, FFT_COMPLEX> *args_diffpw;

//--------------------------------------------------------------------
// vector addition

void diffpwtavg_cpu(INDEX dim, FFTW_COMPLEX min[], FFTW_COMPLEX sot[], FFTW_REAL coef1, FFTW_REAL coef2, FFTW_REAL pw[])
{
	FFTW_REAL difx, dify;
	for(INDEX i=0; i<dim; ++i)
		{
			difx = min[i][0] - sot[i][0];
			dify = min[i][1] - sot[i][1];
			pw[i] = coef1 * pw[i] + coef2 * (difx * difx + dify * dify);
		}
}


void diff_power_spectrum_to_avg_cpu(INDEX nth, INDEX dim, FFTW_COMPLEX min[], FFTW_COMPLEX sot[], FFTW_REAL coef1, FFTW_REAL coef2, FFTW_REAL pw[])
{
	INDEX i;
	lldiv_t d;
	std::thread** th;
	th = new std::thread * [nth];

	d = std::lldiv((long long)dim, (long long)nth);

	// starting all threads
	for (i = 0; i < nth; ++i)
		th[i] = new std::thread(diffpwtavg_cpu, d.quot, &(min[i * d.quot]), &(sot[i * d.quot]), coef1, coef2, &(pw[i * d.quot]));
	if (0 < d.rem)
		diffpwtavg_cpu(d.rem, & (min[i * d.quot]), & (sot[i * d.quot]), coef1, coef2, & (pw[i * d.quot]));

	// waiting for all threads to finish
	for (i = 0; i < nth; ++i)
	{
		th[i]->join();
		delete th[i];
	}

	delete[] th;
}


int cpu_allocation(dm_context &ctx, int flg_mode, INDEX& nimages, INDEX& dimy, INDEX& dimx, INDEX& dim_power_spectrum, unsigned int* ram_radial_lut)
{
//	int alloc_status_li, alloc_status_fft, alloc_status_pw, alloc_status_im, alloc_status_plan;
	INDEX i,free_video_memory, image_p_spectrum_memory;
	INDEX capacity;
	INDEX dimtimeseries_exponent, dimtimeseries_zeropadding;
//	double capacity_d;

	// unitary size to make allocation
	calc_sizes(ctx, dimy, dimx, 1, sizeof(unsigned short), ctx.s_load_image);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(unsigned int), ctx.s_radial_lut);
	calc_sizes(ctx, dimy, dimx, 1, sizeof(FFTW_COMPLEX), ctx.s_fft);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(FFTW_COMPLEX), ctx.s_fft_images);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(STORE_REAL), ctx.s_power_spectra);
	calc_sizes(ctx, 1, nimages, 1, sizeof(FFTW_COMPLEX), ctx.s_time_series);
	// Calculating the closes power of 2 that allows for zero-padding
	dimtimeseries_exponent = (INDEX)(std::ceil(std::log((FFTW_REAL)(nimages)) / std::log(2.0))) + 1;
	dimtimeseries_zeropadding = 1;
	for (i = 0; i < dimtimeseries_exponent; ++i) dimtimeseries_zeropadding *= 2;
	calc_sizes(ctx, 1, dimtimeseries_zeropadding, 1, sizeof(FFTW_COMPLEX), ctx.s_fft_time);

	// extimating video card capability of storing the same number of power spectra and
	// FFT of different images
	if ((INDEX)(ctx.ui.RAM) <= (ctx.s_load_image.memory_tot + ctx.s_fft.memory_tot + ctx.s_fft_images.memory_one))
	{
		ctx.err() << "not enough dedicated RAM memory for this task" << std::endl;
		return 2;
	}
	free_video_memory = (INDEX)(ctx.ui.RAM) - (ctx.s_load_image.memory_tot + ctx.s_fft.memory_tot + ctx.s_fft_images.memory_one);
	switch (ctx.ui.execution_mode)
	{
	case DIFFMICRO_MODE_FIFO:
		image_p_spectrum_memory = ctx.s_power_spectra.memory_one + ctx.s_fft_images.memory_one;
		capacity = free_video_memory / image_p_spectrum_memory;
		if (capacity > nimages) capacity = nimages;
		break;
	case DIFFMICRO_MODE_TIMECORRELATION:
		free_video_memory -= ctx.s_fft_time.memory_tot * ctx.ui.nthread;
		image_p_spectrum_memory = ctx.s_time_series.memory_one;
		capacity = free_video_memory / image_p_spectrum_memory;
		if (capacity > ctx.s_fft_images.dim) capacity = ctx.s_fft_images.dim;
		break;
	default:
		ctx.err() << "invalid diffmicro mode" << std::endl;
		return 1;
		break;
	}

	if(capacity == 0)
		{
			ctx.err() <<"not enough dedicated RAM memory for this task"<<std::endl;
			return 2;
		}
	
		
	ctx.one_over_fft_norm_cpu = (FFTW_REAL)(1./(sqrt((FFTW_REAL)(dimx * dimy))));
	cpu_free_pointers(ctx);

	//----------------------------------------------------------------------------
	// ALLOCATION
	
	// trial and error allocation

	//----------------------------------------------------------
	// FFT initialization
	int rankdim[2];
	rankdim[0] = (int)(dimy); rankdim[1] = (int)(dimx); 
	// this one must  be allocated like this
	ctx.dev_fft_cpu = (FFTW_COMPLEX*)(fftw_malloc(ctx.s_fft.memory_tot ));
	
	fftw_init_threads();
	ctx.fftw_threads = true;
	fftw_plan_with_nthreads(ctx.ui.nthread);
	#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
	 ctx.fftw_plan_img = fftwf_plan_dft(2, rankdim, ctx.dev_fft_cpu, ctx.dev_fft_cpu, FFTW_FORWARD, FFTW_PATIENT);
	#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
	 //plan = fftw_plan_dft(2, rankdim, ctx.dev_fft_cpu, ctx.dev_fft_cpu, FFTW_FORWARD, FFTW_PATIENT);
	 ctx.fftw_plan_img = fftw_plan_dft(2, rankdim, ctx.dev_fft_cpu, ctx.dev_fft_cpu, FFTW_FORWARD, FFTW_ESTIMATE);
	#else
		#error Unknown FFTW type selected
	#endif
	
	ctx.dev_radial_lut_cpu = new unsigned int[ctx.s_radial_lut.dim];

	ctx.dev_image_sot_cpu = new FFTW_COMPLEX[ctx.s_fft_images.dim];
	switch (ctx.ui.execution_mode)
	{
	case DIFFMICRO_MODE_FIFO:
		ctx.dev_images_cpu = new FFTW_COMPLEX[ctx.s_fft_images.dim * capacity];
		// zero-initialized: the first update of an average multiplies the old value by 0, which gives NaN if the memory
		// happens to hold a NaN bit pattern (memory reused from an earlier run in the same process)
		ctx.dev_power_spectra_cpu = new FFTW_REAL[ctx.s_power_spectra.dim * capacity]();
		calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(CUFFT_COMPLEX), ctx.s_fft_images);
		ctx.tot_memory_fft_images = ctx.s_fft_images.memory_tot;
		calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(STORE_REAL), ctx.s_power_spectra);
		ctx.tot_calculation_memory = ctx.s_power_spectra.memory_tot;
		break;
	case DIFFMICRO_MODE_TIMECORRELATION:
		ctx.dev_images_cpu = new FFTW_COMPLEX[ctx.s_time_series.dim * capacity];
		ctx.dev_fft_time_cpu = (FFTW_COMPLEX*)(fftw_malloc(ctx.s_fft_time.memory_tot * ctx.ui.nthread));
		ctx.dev_corr_cpu = new FFTW_REAL[ctx.s_time_series.dim * ctx.ui.nthread];
		ctx.dev_power_spectra_cpu = new FFTW_REAL[ctx.s_power_spectra.dim];
		#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
				ctx.fftw_plantime = new fftwf_plan[ctx.ui.nthread];
		#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
				ctx.fftw_plantime = new fftw_plan[ctx.ui.nthread];
				ctx.fftw_plantime_n = 0;
		#else
		#error Unknown FFTW type selected
		#endif
		rankdim[0] = ctx.s_fft_time.dim;
		fftw_plan_with_nthreads(1);
		for (i = 0; i < ctx.ui.nthread; ++i)
		{
		#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
				ctx.fftw_plantime[i] = fftwf_plan_dft(1, rankdim, ctx.dev_fft_cpu, ctx.dev_fft_cpu, FFTW_FORWARD, FFTW_PATIENT);
		#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
				//plan = fftw_plan_dft(1, rankdim, ctx.dev_fft_cpu, ctx.dev_fft_cpu, FFTW_FORWARD, FFTW_PATIENT);
				ctx.fftw_plantime[i] = fftw_plan_dft(1, rankdim,
					&(ctx.dev_fft_time_cpu[i * ctx.s_fft_time.dim]), &(ctx.dev_fft_time_cpu[i * ctx.s_fft_time.dim]),
					FFTW_FORWARD, FFTW_ESTIMATE);
		#else
		#error Unknown FFTW type selected
		#endif
				ctx.fftw_plantime_n = i + 1;
		}
		calc_sizes(ctx, 1, nimages, capacity, sizeof(FFTW_COMPLEX), ctx.s_time_series);
		ctx.tot_memory_fft_images = ctx.s_time_series.memory_tot;

		calc_sizes(ctx, 1, dimtimeseries_zeropadding, ctx.ui.nthread, sizeof(CUFFT_COMPLEX), ctx.s_fft_time);
		ctx.tot_calculation_memory = ctx.s_fft_time.memory_tot;

		break;
	default:
		break;
	}


	// real size

	

	for (i = 0; i < ctx.s_radial_lut.dim; ++i)
		ctx.dev_radial_lut_cpu[i] = ram_radial_lut[i];

	ctx.n_capacity = capacity;

	if(capacity == 0)	return 1;
	return 0;
}

void cpu_free_pointers(dm_context &ctx)
{
	if (NULL != ctx.dev_im_cpu)
	{
		delete[] ctx.dev_im_cpu;
		ctx.dev_im_cpu = NULL;
	}
	if(NULL != ctx.dev_fft_cpu)
	{
		fftw_free(ctx.dev_fft_cpu);
		ctx.dev_fft_cpu = NULL;
	}
	if (NULL != ctx.dev_fft_time_cpu)
	{
		fftw_free(ctx.dev_fft_time_cpu);
		ctx.dev_fft_time_cpu = NULL;
	}
	if (NULL != ctx.dev_corr_cpu)
	{
		delete[] ctx.dev_corr_cpu;
		ctx.dev_corr_cpu = NULL;
	}
	if(NULL != ctx.dev_images_cpu)
	{
		delete[] ctx.dev_images_cpu;
		ctx.dev_images_cpu = NULL;
	}
	if (NULL != ctx.dev_image_sot_cpu)
	{
		delete[] ctx.dev_image_sot_cpu;
		ctx.dev_image_sot_cpu = NULL;
	}
	if (NULL != ctx.dev_power_spectra_cpu)
	{
		delete[] ctx.dev_power_spectra_cpu;
		ctx.dev_power_spectra_cpu = NULL;
	}
	if (NULL != ctx.dev_radial_lut_cpu)
	{
		delete[] ctx.dev_radial_lut_cpu;
		ctx.dev_radial_lut_cpu = NULL;
	}

}

void cpu_deallocation(dm_context &ctx)
{
	cpu_free_pointers(ctx);
	#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
	 	if (NULL != ctx.fftw_plan_img) fftwf_destroy_plan(ctx.fftw_plan_img);
	#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
	 	if (NULL != ctx.fftw_plan_img) fftw_destroy_plan(ctx.fftw_plan_img);
	#else
		#error Unknown CUDA type selected
	#endif

	ctx.fftw_plan_img = NULL;

	if (NULL != ctx.fftw_plantime)
	{
		for (INDEX i = 0; i < ctx.fftw_plantime_n; ++i)
		{
			#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
						fftwf_destroy_plan(ctx.fftw_plantime[i]);
			#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
						fftw_destroy_plan(ctx.fftw_plantime[i]);
			#else
			#error Unknown CUDA type selected
			#endif
		}
		delete[] ctx.fftw_plantime;
		ctx.fftw_plantime = NULL;
		ctx.fftw_plantime_n = 0;
	}

	if (ctx.fftw_threads) fftw_cleanup_threads();
	ctx.fftw_threads = false;
}


int image_to_dev_cpu(dm_context &ctx, SIGNED_INDEX ind_fifo, MY_REAL &mean, unsigned short *im, bool flg_debug)
{
	FFTW_COMPLEX* dev_store_ptr;
	int ret = 0;
	FFTW_REAL mean_tmp;

	// selecting the correct memory area
	if (0 > ind_fifo)
		dev_store_ptr = ctx.dev_image_sot_cpu;
	else
		dev_store_ptr = &(ctx.dev_images_cpu[ind_fifo * ctx.s_fft_images.dim]);

	ctx.time_fft_norm.start();

	// from image to complex matrix
	short_to_real_with_gain_cpu(ctx.ui.nthread, ctx.s_load_image.dim, im, (FFTW_REAL)(ctx.one_over_fft_norm_cpu / 65536.), ctx.dev_fft_cpu);
	
	// FFT execution
	#if (FFTW_TYPE == FFTW_TYPE_FLOAT)
	 fftwf_execute(ctx.fftw_plan_img);
	#elif (FFTW_TYPE == FFTW_TYPE_DOUBLE)
	 fftw_execute(ctx.fftw_plan_img);
	#else
		#error Unknown FFT type selected
	#endif
	
	
	// normalization
	mean_tmp = ctx.dev_fft_cpu[0][0];

	mean = mean_tmp;
	if(mean < 0.000000000000001)
		{
			mean = 1.;
			mean_tmp = 1.;
			ret = 1;
		}
	mean_tmp =	(FFTW_REAL)(1./mean_tmp);

	//for(int i=0; i<100000; ++i)
	//gain_complex_cpu(ctx.ui.nthread, ctx.s_fft_images.dim, ctx.dev_fft_cpu, mean_tmp, dev_store_ptr);
	gaincomplexlut_cpu(ctx.s_fft_images.dim, ctx.dev_radial_lut_cpu, ctx.dev_fft_cpu, mean_tmp, dev_store_ptr);

	ctx.time_fft_norm.stop();

	++ctx.n_computed_fft;

	return ret;
}

void copy_power_spectra_from_dev_cpu(dm_context &ctx, STORE_REAL* power_spectrum_r)
{
	INDEX i, dim;
	dim = ctx.s_power_spectra.dim * ctx.s_power_spectra.numerosity;
	for (i = 0; i < dim; ++i)
	{
		power_spectrum_r[i] = ctx.dev_power_spectra_cpu[i];
	}
}

void diff_power_spectrum_to_avg_cpu_cpu(dm_context &ctx, FFTW_REAL coef1, FFTW_REAL coef2, INDEX j, INDEX ind_dist)
{
	diff_power_spectrum_to_avg_cpu(ctx.ui.nthread, ctx.s_power_spectra.dim, &(ctx.dev_images_cpu[j * ctx.s_fft_images.dim]), ctx.dev_image_sot_cpu,
		coef1, coef2, &(ctx.dev_power_spectra_cpu[ind_dist * ctx.s_power_spectra.dim]));
	//(ctx.s_power_spectra.dim, &(dev_images_gpu[j * ctx.s_fft_images.dim]), dev_image_sot_gpu, coef1, coef2, &(dev_power_spectra_gpu[ind_dist * ctx.s_power_spectra.dim]));
};

