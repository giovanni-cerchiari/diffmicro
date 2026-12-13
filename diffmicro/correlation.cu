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
This functions are written for diffmicro.exe application.
*/

#include "correlation.h"
#include "cuda_check.h"
#include "device_launch_parameters.h"
// The memory areas, FFT plans and sizes of a run are members of dm_context (diffmicro_context.h).

/*!
from image in unsigned short format to a CUFFT_COMPLEX memory area where the FFT will be calculated
*/
__global__ void short_to_real_with_gain(INDEX dim, unsigned short in[], CUFFT_REAL gain, CUFFT_COMPLEX out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
	{
		out[i].x = gain * (CUFFT_REAL)(in[i]);
		out[i].y = 0.;
	}
}

/*!
Gain of a complex array by a real coefficient
*/
__global__ void gain_complex(CUFFT_REAL gain, INDEX dim, CUFFT_COMPLEX in[], CUFFT_COMPLEX out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
	{
		out[i].x = gain * in[i].x;
		out[i].y = gain * in[i].y;
	}
}


/*!This kernel copy with real gain and lut*/
__global__ void gain_complex_lut(CUFFT_REAL gain, INDEX dim, unsigned int *lut, CUFFT_COMPLEX in[], CUFFT_COMPLEX out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
	{
		out[i].x = gain * in[lut[i]].x;
		out[i].y = gain * in[lut[i]].y;
	}
}


/*!
This kernel executes the difference between the upper half of two Fourier transforms, calulate the power spectrum
and stores the result refreshing the values o a power spectrum out[]. coef1 and coef2 are the refreshing coefficient
used to make a linear combination.
*/
__global__ void diff_power_spectrum_to_avg_gpu
  (INDEX dim, CUFFT_COMPLEX min[], CUFFT_COMPLEX sot[], CUFFT_REAL coef1, CUFFT_REAL coef2, STORE_REAL out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;
	CUFFT_REAL difx, dify;

	if (i < dim)
	{
		difx = min[i].x - sot[i].x;
		dify = min[i].y - sot[i].y;
		out[i] = coef1 * out[i] + coef2 * (difx * difx + dify * dify);
	}
}

__global__ void averagesabs2_array_gpu(INDEX dim, INDEX dim_t, CUFFT_COMPLEX* _in, CUFFT_REAL* out)
{
	INDEX j = blockDim.x * blockIdx.x + threadIdx.x;
	// Does the time series exists?
	if (j < dim_t)
	{
		CUFFT_COMPLEX* in;
		// selection of the time series
		in = &(_in[j * dim]);

		FFTW_REAL avg = 0.0;
		FFTW_REAL coef1, coef2, abs2_fromstart, abs2_fromend;
		INDEX i, ii;
		for (i = 0; i < dim; ++i)
		{
			// next absolute value from the beginning of the array
			abs2_fromstart = in[i ].x * in[i ].x + in[i ].y * in[i ].y;

			// next absolute value from the end of the array
			ii = dim - 1 - i;
			abs2_fromend = in[ii ].x * in[ii ].x + in[ii ].y * in[ii ].y;

			// in-place average
			coef2 = (FFTW_REAL)(1.0) / (FFTW_REAL)(i + 1);
			coef1 = (FFTW_REAL)(i)*coef2;
			avg = coef1 * avg + coef2 * (abs2_fromstart + abs2_fromend);

			// save the result in the output array.
			// This operation must be done inside the for loop.
			// ATTENTION! note the index
			out[ii + j * dim] = avg;
		}
	}
}

__global__ void gaincomplex_gpu(INDEX dim, CUFFT_COMPLEX in[], FFTW_REAL gain, CUFFT_COMPLEX out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if ( i < dim)
	{
		out[i].x = gain * in[i].x;
		out[i].y = gain * in[i].y;
	}
}

__global__ void complexabs2_gpu(INDEX dim, CUFFT_COMPLEX* in, CUFFT_COMPLEX* out)
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if  ( i < dim)
	{
		out[i].x = in[i].x * in[i].x + in[i].y * in[i].y;
		out[i].y = 0.0;
	}
}

__global__ void updatewithdivrebyramp_gpu(INDEX dim, INDEX ramp_start, CUFFT_COMPLEX* in, FFTW_REAL* update)
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
		update[i] -= (2. / (FFTW_REAL)(ramp_start - i)) * in[i].x;
}

__global__ void copyfrom_gpu(INDEX dim, CUFFT_COMPLEX* tseries, FFTW_REAL* corr_memory)
{

	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
	{
		
		tseries[i ].x = corr_memory[i ];
		tseries[i ].y = 0.0;
	}
}


__global__ void cpx_col2row_gain_gpu(INDEX dimcopy, INDEX dimx_in, INDEX i_col_in, CUFFT_COMPLEX in[], CUFFT_REAL gain, INDEX dimx_out, INDEX i_row_out, CUFFT_COMPLEX out[])
{

	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;


	INDEX i_in, i_out;

	if (i < dimcopy)
	{
		i_in = i * dimx_in + i_col_in;
		i_out = i_row_out * dimx_out + i;

		out[i_out].x = gain * in[i_in].x;
		out[i_out].y= gain * in[i_in].y;
	}
}


__global__ void cpx_row2col_gain_gpu(INDEX dim, INDEX dimx_in, INDEX i_row_in, CUFFT_COMPLEX in[], FFTW_REAL gain, INDEX dimx_out, INDEX i_col_out, CUFFT_COMPLEX out[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;
	INDEX i_in, i_out;
	if (i < dim)
	{
		i_in = i_row_in * dimx_in + i;
		i_out = i * dimx_out + i_col_out;

		out[i_out].x = gain * in[i_in].x;
		out[i_out].y = gain * in[i_in].y;
	}
}


__global__ void complextorealwithgain_gpu(INDEX dim, CUFFT_COMPLEX vets[], CUFFT_REAL gain, CUFFT_REAL vetc[])
{
	INDEX i = blockDim.x * blockIdx.x + threadIdx.x;

	if (i < dim)
	{
		vetc[i] = gain * vets[i].x;
	}
}

void time_series_analysis_gpu(dm_context &ctx) {

	cuda_exec mycuda_dim_t, mycuda_dim, mycuda_dim_dim_t;

	lldiv_t group;
	INDEX i, n_group, group_rem;

	ctx.time_time_correlation.start();
	
	calc_cuda_exec(ctx.s_time_series.dim, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim);
	calc_cuda_exec(ctx.ui.nthread_gpu, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_t);
	calc_cuda_exec(ctx.s_time_series.dim * ctx.ui.nthread_gpu, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_dim_t);


	group = std::div((long long)(ctx.s_time_series.numerosity), (long long)(ctx.ui.nthread_gpu));
	n_group = (INDEX)(group.quot);
	group_rem = (INDEX)(group.rem);

	//-----------------------------------------
	// NO GROUP SPLIT, IT IS ASSUMED THAT MEMORY WILL BE ENOUGH... TO BE CHANGED

	for (i = 0; i < n_group; ++i)
	{
		//ctx.out() << i << std::endl;
		timeseriesanalysis_gpu(ctx, ctx.s_time_series.dim, ctx.ui.nthread_gpu , &ctx.dev_images_gpu[i*ctx.ui.nthread_gpu* ctx.s_time_series.dim], ctx.s_fft_time.dim, ctx.dev_fft_time_gpu, &ctx.cufft_tplan, ctx.dev_corr_gpu,
			mycuda_dim_t, mycuda_dim, mycuda_dim_dim_t);

		
		
	}
	if (0 != group_rem)
	{
		calc_cuda_exec(group_rem, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_t);
		calc_cuda_exec(ctx.s_time_series.dim * group_rem, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_dim_t);
		timeseriesanalysis_gpu(ctx, ctx.s_time_series.dim, group_rem, &ctx.dev_images_gpu[i * ctx.ui.nthread_gpu * ctx.s_time_series.dim], ctx.s_fft_time.dim, ctx.dev_fft_time_gpu, &ctx.cufft_tplan, ctx.dev_corr_gpu,
			mycuda_dim_t, mycuda_dim, mycuda_dim_dim_t);

	}

	ctx.time_time_correlation.stop();

	ctx.time_from_device_to_host.start();
	DM_CUDA(cudaMemcpy(ctx.dev_images_cpu, ctx.dev_images_gpu, ctx.s_time_series.memory_tot, cudaMemcpyDeviceToHost));
	ctx.time_from_device_to_host.stop();

	/*timeseriesanalysis_gpu(ctx, ctx.s_time_series.dim, ctx.s_time_series.numerosity, ctx.dev_images_gpu, ctx.s_fft_time.dim, ctx.dev_fft_time_gpu, &ctx.cufft_tplan, ctx.dev_corr_gpu,
		mycuda_dim_t, mycuda_dim, mycuda_dim_dim_t);*/

	//timeseriesanalysis_gpu(ctx, dim, dim_tseries, yinputg2, dimp, yg2, &ctx.cufft_plan, out_f2_g, mycuda_dim_t, mycuda_dim, mycuda_dim_dim_t);
	
}

void timeseries_to_lutpw_gpu(dm_context &ctx, INDEX dimcopy, CUFFT_REAL gain, INDEX t, INDEX starting_freq, STORE_REAL* ram_power_spectra) {

	cuda_exec mycuda_dim_ii;
	calc_cuda_exec(dimcopy, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_ii);

	timeseries_to_lutfft_gpu(ctx, dimcopy, gain, t, starting_freq);
	//complex_to_real_with_gain_cpu(ctx.ui.nthread, dimcopy, ctx.dev_image_sot_cpu,
	//		(FFTW_REAL)(1.0), ctx.dev_power_spectra_cpu);
	complextorealwithgain_gpu<<<mycuda_dim_ii.nbk, mycuda_dim_ii.nth >>>
		( dimcopy, ctx.dev_image_sot_gpu,(FFTW_REAL)(1.0), ctx.dev_power_spectra_gpu);
	DM_CUDA_LAUNCH("complextorealwithgain_gpu");

	DM_CUDA(cudaMemcpy(ram_power_spectra, ctx.dev_power_spectra_gpu, sizeof(CUFFT_REAL)* dimcopy, cudaMemcpyDeviceToHost));



}
void timeseries_to_lutfft_gpu(dm_context &ctx, INDEX dimcopy, CUFFT_REAL gain, INDEX t, INDEX starting_freq) {

	cuda_exec mycuda_dim_ii;
	calc_cuda_exec(dimcopy, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_ii);

	cpx_col2row_gain_gpu<<<mycuda_dim_ii.nbk, mycuda_dim_ii.nth >>>(dimcopy, ctx.s_time_series.dim, t, ctx.dev_images_gpu, gain,
		(INDEX)(1), starting_freq, ctx.dev_image_sot_gpu);
	DM_CUDA_LAUNCH("cpx_col2row_gain_gpu");


}


void lutfft_to_timeseries_gpu(dm_context &ctx, INDEX dimcopy, CUFFT_REAL gain, INDEX t, INDEX starting_freq) {

	cuda_exec mycuda_dim_i;
	calc_cuda_exec(dimcopy, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_i);

	cpx_row2col_gain_gpu<<<mycuda_dim_i.nbk, mycuda_dim_i.nth >>>(dimcopy, (INDEX)(1), starting_freq, ctx.dev_image_sot_gpu, gain,
		ctx.s_time_series.dim, t, ctx.dev_images_gpu);
	DM_CUDA_LAUNCH("cpx_row2col_gain_gpu");

}

/*
void number_bk_th(INDEX dim, unsigned int n_max_th, unsigned int &nbk, unsigned int &nth)
{

	if(dim > n_max_th)
		{
			nth = n_max_th;
			nbk = dim / n_max_th;
		}
	else
		{
			nth = dim;
			nbk = 1;
		}
}*/

void calc_sizes(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX n_tot, INDEX size_of_element, sizes &s)
{
	s.dimx = dimx;
	s.dimy = dimy;
	s.numerosity = n_tot;
	
	s.dim = dimx * dimy;
	s.memory_one = s.dim * size_of_element;
	s.memory_tot = n_tot * s.memory_one;
	calc_cuda_exec(s.dim, ctx.device_prop.maxThreadsPerBlock, &s.cexe);
}


int gpu_allocation(dm_context &ctx, int flg_mode, INDEX &nimages, INDEX &dimy, INDEX &dimx, INDEX &dim_power_spectrum, unsigned int *ram_radial_lut)
{
	int alloc_status_li, alloc_status_fft, alloc_status_pw, alloc_status_im, alloc_status_plan , alloc_status_plan_time, alloc_status_rlut, alloc_status_imsot;
	int alloc_status_fftime, alloc_status_corr_g;
	INDEX i, free_video_memory, image_p_spectrum_memory;
	INDEX capacity;

	INDEX dimtimeseries_exponent, dimtimeseries_zeropadding;
	double capacity_d;

	calc_sizes(ctx, dimy, dimx, 1, sizeof(unsigned short), ctx.s_load_image);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(unsigned int), ctx.s_radial_lut);
	calc_sizes(ctx, dimy, dimx, 1, sizeof(CUFFT_COMPLEX), ctx.s_fft);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(CUFFT_COMPLEX), ctx.s_fft_images);
	calc_sizes(ctx, 1, dim_power_spectrum, 1, sizeof(STORE_REAL), ctx.s_power_spectra);
	calc_sizes(ctx, 1, nimages, 1, sizeof(CUFFT_COMPLEX), ctx.s_time_series);
	// Calculating the closes power of 2 that allows for zero-padding
	dimtimeseries_exponent = (INDEX)(std::ceil(std::log((FFTW_REAL)(nimages)) / std::log(2.0))) + 1;
	dimtimeseries_zeropadding = 1;
	for (i = 0; i < dimtimeseries_exponent; ++i) dimtimeseries_zeropadding *= 2;
	calc_sizes(ctx, 1, dimtimeseries_zeropadding, 1, sizeof(CUFFT_COMPLEX), ctx.s_fft_time);

	// extimating video card capability of storing the same number of power spectra and
	// FFT of different images
	free_video_memory = (INDEX)(ctx.device_prop.totalGlobalMem) - (ctx.s_load_image.memory_tot + ctx.s_fft.memory_tot + ctx.s_radial_lut.memory_tot + ctx.s_fft_images.memory_one);
	

	switch (ctx.ui.execution_mode)
	{
	case DIFFMICRO_MODE_FIFO:
		image_p_spectrum_memory = ctx.s_power_spectra.memory_one + ctx.s_fft_images.memory_one;

		capacity = free_video_memory / image_p_spectrum_memory;
		if (capacity > nimages) capacity = nimages;
		break;
	case DIFFMICRO_MODE_TIMECORRELATION:
		//memory.tot
		free_video_memory -= ctx.s_fft_time.memory_one * ctx.ui.nthread_gpu;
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
			ctx.err() <<"not enough video card memory for this task"<<std::endl;
			return 1; // (was "return false", i.e. 0 = success)
		}

		
	ctx.one_over_fft_norm = (CUFFT_REAL)(1./(sqrt((CUFFT_REAL)(dimx * dimy))));
	gpu_free_pointers(ctx);

	//----------------------------------------------------------------------------
	// ALLOCATION
	
	// trial and error allocation

	//----------------------------------------------------------
	// CUFFT initialization
#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
	alloc_status_plan = cufftPlan2d(&ctx.cufft_plan, dimy, dimx, CUFFT_C2C);
	//cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
	alloc_status_plan = cufftPlan2d(&ctx.cufft_plan, dimy, dimx, CUFFT_Z2Z);
	ctx.has_cufft_plan = (CUFFT_SUCCESS == alloc_status_plan);
	//cufftExecZ2Z(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
#else
#error Unknown CUDA type selected
#endif

	cufft_check_call((cufftResult)(alloc_status_plan), "cufftPlan2d", __FILE__, __LINE__); // plan of the image FFT

	switch (ctx.ui.execution_mode)
	{
	case DIFFMICRO_MODE_FIFO:

		

		alloc_status_im = cudaMalloc(&ctx.dev_images_gpu, ctx.s_fft_images.memory_one * capacity );
		alloc_status_pw = cudaMalloc(&ctx.dev_power_spectra_gpu, ctx.s_power_spectra.memory_one * capacity );
		alloc_status_fft = cudaMalloc(&ctx.dev_fft_gpu, ctx.s_fft.memory_tot );
		alloc_status_li = cudaMalloc(&ctx.dev_im_gpu, ctx.s_load_image.memory_tot );
		alloc_status_rlut = cudaMalloc(&ctx.dev_radial_lut_gpu, ctx.s_radial_lut.memory_tot );
		alloc_status_imsot = cudaMalloc(&ctx.dev_image_sot_gpu, ctx.s_fft_images.memory_one);
		capacity_d = (double)(capacity);
		while((cudaSuccess != alloc_status_pw) || (cudaSuccess != alloc_status_im) ||
					 (cudaSuccess != alloc_status_li) || (cudaSuccess != alloc_status_fft) ||
								(CUFFT_SUCCESS != alloc_status_plan) || (cudaSuccess != alloc_status_rlut) || (cudaSuccess != alloc_status_imsot))
			{
				//printf("capacity %u\r\n", capacity);
				capacity_d *= 0.95;
				capacity_d = std::floor( capacity_d * 0.95);
				capacity = (INDEX)(capacity_d);
				if (0 == capacity) break; // even one image does not fit (the loop never ended before)
				if(CUFFT_SUCCESS == alloc_status_plan) { cufftDestroy(ctx.cufft_plan); ctx.has_cufft_plan = false; }
				if(cudaSuccess == alloc_status_pw) cudaFree(ctx.dev_power_spectra_gpu);
				if(cudaSuccess == alloc_status_im) cudaFree(ctx.dev_images_gpu);
				if(cudaSuccess == alloc_status_li) cudaFree(ctx.dev_im_gpu);
				if(cudaSuccess == alloc_status_fft) cudaFree(ctx.dev_fft_gpu);
				if(cudaSuccess == alloc_status_rlut) cudaFree(ctx.dev_radial_lut_gpu);
				if(cudaSuccess == alloc_status_imsot) cudaFree(ctx.dev_image_sot_gpu);
				//----------------------------------------------------------
				// CUFFT initialization
				#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
					alloc_status_plan = cufftPlan2d(&ctx.cufft_plan, dimy, dimx, CUFFT_C2C);
					//cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
				#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
					alloc_status_plan = cufftPlan2d(&ctx.cufft_plan, dimy, dimx, CUFFT_Z2Z);
	ctx.has_cufft_plan = (CUFFT_SUCCESS == alloc_status_plan);
					//cufftExecZ2Z(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
				#else
					#error Unknown CUDA type selected
				#endif

				alloc_status_im = cudaMalloc(&ctx.dev_images_gpu, ctx.s_fft_images.memory_one * capacity );
				alloc_status_pw = cudaMalloc(&ctx.dev_power_spectra_gpu, ctx.s_power_spectra.memory_one * capacity );
				alloc_status_fft = cudaMalloc(&ctx.dev_fft_gpu, ctx.s_fft.memory_tot );
				alloc_status_li = cudaMalloc(&ctx.dev_im_gpu, ctx.s_load_image.memory_tot );
				alloc_status_rlut = cudaMalloc(&ctx.dev_radial_lut_gpu, ctx.s_radial_lut.memory_tot);
				alloc_status_imsot = cudaMalloc(&ctx.dev_image_sot_gpu, ctx.s_fft_images.memory_one);

			}
		if (0 == capacity)
		{
			ctx.err() << "not enough video card memory for this task (allocation failed down to 0 images)" << std::endl;
			return 1;
		}
		cufft_check_call((cufftResult)(alloc_status_plan), "cufftPlan2d", __FILE__, __LINE__);
		// the failed cudaMalloc calls of the trial-and-error loop above are expected: clear their error state, so that
		// the checks below (DM_CUDA_LAUNCH reads cudaGetLastError) only see errors of the computation
		(void)(cudaGetLastError());


		//----------------------------------------------------------
		//----------------------------------------------------------
		//----------------------------------------------------------
		// this operation that seems unuseful in fact reset the plan in a such a way that, if ever some allocation errors
		// as occured, the program will work properly
		// this fact is purely experimental and I cannot explain why it happens!!!
				// CUFFT initialization
				#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
					DM_CUFFT(cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD));
				#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
					DM_CUFFT(cufftExecZ2Z(ctx.cufft_plan, ctx.dev_fft_gpu, ctx.dev_fft_gpu, CUFFT_FORWARD));
				#else
					#error Unknown CUDA type selected
				#endif
		DM_CUDA(cudaDeviceSynchronize());

		//----------------------------------------------------------
		//----------------------------------------------------------
		//----------------------------------------------------------


		calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(CUFFT_COMPLEX), ctx.s_fft_images);
		ctx.tot_memory_fft_images = ctx.s_fft_images.memory_tot;

		calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(STORE_REAL), ctx.s_power_spectra);
		ctx.tot_calculation_memory = ctx.s_power_spectra.memory_tot;
		// the averages start from 0 (the first update multiplies the old value by 0: a NaN left in the memory by an
		// earlier run in the same process would survive it)
		DM_CUDA(cudaMemset(ctx.dev_power_spectra_gpu, 0, ctx.s_power_spectra.memory_tot));
		DM_CUDA(cudaMemcpy(ctx.dev_radial_lut_gpu, ram_radial_lut, ctx.s_radial_lut.memory_one, cudaMemcpyHostToDevice));
		break;

	case DIFFMICRO_MODE_TIMECORRELATION:
	{
		

		int n[1] = { ctx.s_fft_time.dim };

#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
		alloc_status_plan_time = cufftPlanMany(&ctx.cufft_tplan, 1, n,
			NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
			NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
			CUFFT_C2C, ctx.ui.nthread_gpu);
		//cufftExecC2C(ctx.cufft_tplan, dev_fft, dev_fft, CUFFT_FORWARD);
#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
		alloc_status_plan_time = cufftPlanMany(&ctx.cufft_tplan, 1, n,
			NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
			NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
			CUFFT_Z2Z, ctx.ui.nthread_gpu);
		ctx.has_cufft_tplan = (CUFFT_SUCCESS == alloc_status_plan_time);
		//cufftExecZ2Z(ctx.cufft_tplan, dev_fft, dev_fft, CUFFT_FORWARD);
#else
#error Unknown CUDA type selected
#endif
		DM_CUDA(cudaDeviceSynchronize());

		cufft_check_call((cufftResult)(alloc_status_plan_time), "cufftPlanMany", __FILE__, __LINE__); // plan of the time-series FFTs

		
	

		alloc_status_im = cudaMalloc(&ctx.dev_images_gpu, ctx.s_time_series.memory_one * capacity);
		alloc_status_fftime = cudaMalloc(&ctx.dev_fft_time_gpu, ctx.s_fft_time.memory_one * ctx.ui.nthread_gpu);
		alloc_status_corr_g = cudaMalloc(&ctx.dev_corr_gpu, ctx.s_time_series.memory_one * ctx.ui.nthread_gpu);
		alloc_status_pw = cudaMalloc(&ctx.dev_power_spectra_gpu, ctx.s_power_spectra.memory_one );
		alloc_status_fft = cudaMalloc(&ctx.dev_fft_gpu, ctx.s_fft.memory_tot);
		alloc_status_li = cudaMalloc(&ctx.dev_im_gpu, ctx.s_load_image.memory_tot);
		alloc_status_rlut = cudaMalloc(&ctx.dev_radial_lut_gpu, ctx.s_radial_lut.memory_tot);
		alloc_status_imsot = cudaMalloc(&ctx.dev_image_sot_gpu, ctx.s_fft_images.memory_one);


		
		

		capacity_d = (double)(capacity);

		while ((cudaSuccess != alloc_status_pw) || (cudaSuccess != alloc_status_im) ||
			(cudaSuccess != alloc_status_li) || (cudaSuccess != alloc_status_fft) ||
			(CUFFT_SUCCESS != alloc_status_plan) || (cudaSuccess != alloc_status_rlut) || (cudaSuccess != alloc_status_imsot) ||
			 (cudaSuccess != alloc_status_fftime) || (cudaSuccess != alloc_status_corr_g) )
		{
			//printf("capacity %u\r\n", capacity);
			capacity_d *= 0.95;
			capacity_d = std::floor(capacity_d * 0.95);
			capacity = (INDEX)(capacity_d);
			if (0 == capacity) break; // even one time series does not fit (the loop never ended before)
			if (CUFFT_SUCCESS == alloc_status_plan) { cufftDestroy(ctx.cufft_tplan); ctx.has_cufft_tplan = false; }
			if (cudaSuccess == alloc_status_pw) cudaFree(ctx.dev_power_spectra_gpu);
			if (cudaSuccess == alloc_status_im) cudaFree(ctx.dev_images_gpu);
			if (cudaSuccess == alloc_status_li) cudaFree(ctx.dev_im_gpu);
			if (cudaSuccess == alloc_status_fft) cudaFree(ctx.dev_fft_gpu);
			if (cudaSuccess == alloc_status_rlut) cudaFree(ctx.dev_radial_lut_gpu);
			if (cudaSuccess == alloc_status_imsot) cudaFree(ctx.dev_image_sot_gpu);
			if (cudaSuccess == alloc_status_fftime) cudaFree(ctx.dev_fft_time_gpu);
			if (cudaSuccess == alloc_status_corr_g) cudaFree(ctx.dev_corr_gpu);

			//----------------------------------------------------------
			// CUFFT initialization
#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
			alloc_status_plan_time = cufftPlanMany(&ctx.cufft_tplan, 1, n,
				NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
				NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
				CUFFT_C2C, ctx.ui.nthread_gpu);
			//cufftExecC2C(ctx.cufft_tplan, dev_fft, dev_fft, CUFFT_FORWARD);
#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
			alloc_status_plan_time = cufftPlanMany(&ctx.cufft_tplan, 1, n,
				NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
				NULL, 1, ctx.s_fft_time.dim,  //advanced data layout, NULL shuts it off
				CUFFT_Z2Z, ctx.ui.nthread_gpu);
		ctx.has_cufft_tplan = (CUFFT_SUCCESS == alloc_status_plan_time);
			//cufftExecZ2Z(ctx.cufft_tplan, dev_fft, dev_fft, CUFFT_FORWARD);
#else
#error Unknown CUDA type selected
#endif
			DM_CUDA(cudaDeviceSynchronize());

			alloc_status_im = cudaMalloc(&ctx.dev_images_gpu, ctx.s_time_series.memory_one * capacity);
			alloc_status_corr_g = cudaMalloc(&ctx.dev_corr_gpu, ctx.s_time_series.memory_one * ctx.ui.nthread_gpu);
			alloc_status_fftime = cudaMalloc(&ctx.dev_fft_time_gpu, ctx.s_fft_time.memory_one * ctx.ui.nthread_gpu);
			alloc_status_pw = cudaMalloc(&ctx.dev_power_spectra_gpu, ctx.s_power_spectra.memory_one );
			alloc_status_fft = cudaMalloc(&ctx.dev_fft_gpu, ctx.s_fft.memory_tot);
			alloc_status_li = cudaMalloc(&ctx.dev_im_gpu, ctx.s_load_image.memory_tot);
			alloc_status_rlut = cudaMalloc(&ctx.dev_radial_lut_gpu, ctx.s_radial_lut.memory_tot);
			alloc_status_imsot = cudaMalloc(&ctx.dev_image_sot_gpu, ctx.s_fft_images.memory_one);
			
			

		}



		//----------------------------------------------------------
		//----------------------------------------------------------
		//----------------------------------------------------------
		// this operation that seems unuseful in fact reset the plan in a such a way that, if ever some allocation errors
		// as occured, the program will work properly
		// this fact is purely experimental and I cannot explain why it happens!!!
				// CUFFT initialization
//#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
//		cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
//#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
//		cufftExecZ2Z(ctx.cufft_plan, ctx.dev_fft_gpu, ctx.dev_fft_gpu, CUFFT_FORWARD);
//#else
//#error Unknown CUDA type selected
//#endif
		//cudaDeviceSynchronize();

		//----------------------------------------------------------
		//----------------------------------------------------------
		//----------------------------------------------------------
		if (0 == capacity)
		{
			ctx.err() << "not enough video card memory for this task (allocation failed down to 0 time series)" << std::endl;
			return 1;
		}
		cufft_check_call((cufftResult)(alloc_status_plan_time), "cufftPlanMany", __FILE__, __LINE__);
		// the failed cudaMalloc calls of the trial-and-error loop above are expected: clear their error state, so that
		// the checks below (DM_CUDA_LAUNCH reads cudaGetLastError) only see errors of the computation
		// (it was printed here as "Error: out of memory" and the run went on)
		(void)(cudaGetLastError());

		//calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(CUFFT_COMPLEX), ctx.s_fft_images);
		//calc_sizes(ctx, 1, dim_power_spectrum, capacity, sizeof(STORE_REAL), ctx.s_power_spectra);

		// CUFFT initialization
#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
		DM_CUFFT(cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD));
#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
		DM_CUFFT(cufftExecZ2Z(ctx.cufft_plan, ctx.dev_fft_gpu, ctx.dev_fft_gpu, CUFFT_FORWARD));
#else
#error Unknown CUDA type selected
#endif
		DM_CUDA(cudaDeviceSynchronize());

		calc_sizes(ctx, 1, nimages, capacity, sizeof(CUFFT_COMPLEX), ctx.s_time_series);

		ctx.tot_memory_fft_images = ctx.s_time_series.memory_tot;
		
		calc_sizes(ctx, 1, dimtimeseries_zeropadding, ctx.ui.nthread_gpu, sizeof(CUFFT_COMPLEX), ctx.s_fft_time);
		ctx.tot_calculation_memory = ctx.s_fft_time.memory_tot;

		DM_CUDA(cudaMemcpy(ctx.dev_radial_lut_gpu, ram_radial_lut, ctx.s_radial_lut.memory_one, cudaMemcpyHostToDevice));

		ctx.dev_images_cpu = new FFTW_COMPLEX[ctx.s_time_series.dim * capacity];
		ctx.dev_image_sot_cpu = new FFTW_COMPLEX[ctx.s_fft_images.dim];
		ctx.dev_power_spectra_cpu = new FFTW_REAL[ctx.s_power_spectra.dim];

		break;
	}
	default:
		break;
	}
	/*ctx.dev_radial_lut_gpu = new unsigned int[ctx.s_radial_lut.dim];
	for (i = 0; i < ctx.s_radial_lut.dim; ++i)
		ctx.dev_radial_lut_gpu[i] = ram_radial_lut[i];*/

	ctx.n_capacity = capacity;
	

	if(capacity == 0)	return 1;
	return 0;
}

void gpu_free_pointers(dm_context &ctx)
{
	
	if(NULL != ctx.dev_im_gpu)
		{
			cudaFree(ctx.dev_im_gpu);
			ctx.dev_im_gpu = NULL;
		}
	if(NULL != ctx.dev_fft_gpu)
		{
			cudaFree(ctx.dev_fft_gpu);
			ctx.dev_fft_gpu = NULL;
		}
	if(NULL != ctx.dev_images_gpu)
		{
			cudaFree(ctx.dev_images_gpu);
			ctx.dev_images_gpu = NULL;
		}
	if(NULL != ctx.dev_power_spectra_gpu )
		{
			cudaFree(ctx.dev_power_spectra_gpu);
			ctx.dev_power_spectra_gpu = NULL;
		}
	if (NULL != ctx.dev_radial_lut_gpu)
	{
		cudaFree(ctx.dev_radial_lut_gpu);
		ctx.dev_radial_lut_gpu = NULL;
	}

	if (NULL != ctx.dev_fft_time_gpu)
	{
		cudaFree(ctx.dev_fft_time_gpu);
		ctx.dev_fft_time_gpu = NULL;
	}

	if (NULL != ctx.dev_corr_gpu)
	{
		cudaFree(ctx.dev_corr_gpu);
		ctx.dev_corr_gpu = NULL;
	}

	if (NULL != ctx.dev_image_sot_gpu)
	{
		cudaFree(ctx.dev_image_sot_gpu);
		ctx.dev_image_sot_gpu = NULL;
	}

	if (NULL != ctx.dev_image_sot_cpu)
	{
		delete[] ctx.dev_image_sot_cpu;
		ctx.dev_image_sot_cpu = NULL;
	}

	if (NULL != ctx.dev_images_cpu)
	{
		delete [] ctx.dev_images_cpu;
		ctx.dev_images_cpu = NULL;
	}

	if (NULL != ctx.dev_power_spectra_cpu)
	{
		delete[] ctx.dev_power_spectra_cpu;
		ctx.dev_power_spectra_cpu = NULL;
	}

}

void gpu_deallocation(dm_context &ctx)
{
	gpu_free_pointers(ctx);
	if (ctx.has_cufft_plan) cufftDestroy(ctx.cufft_plan);
	if (ctx.has_cufft_tplan) cufftDestroy(ctx.cufft_tplan);
	ctx.has_cufft_plan = false;
	ctx.has_cufft_tplan = false;
}


int image_to_dev_gpu(dm_context &ctx, SIGNED_INDEX ind_fifo, STORE_REAL &mean, unsigned short *im, bool flg_debug)
{
	CUFFT_COMPLEX* dev_store_ptr;

	// selecting the correct memory area
	if (0 > ind_fifo)
		dev_store_ptr = ctx.dev_image_sot_gpu;
	else
		dev_store_ptr = &(ctx.dev_images_gpu[ind_fifo * ctx.s_fft_images.dim]);

	int ret = 0;
	CUFFT_REAL mean_tmp;

	// memory copy from RAM to video card
	ctx.time_from_host_to_device.start();
	DM_CUDA(cudaMemcpy( ctx.dev_im_gpu, im, ctx.s_load_image.memory_one, cudaMemcpyHostToDevice));
	ctx.time_from_host_to_device.stop();

	ctx.time_fft_norm.start();

	// from image to complex matrix, scaled by g = 1/(sqrt(Npix) * 65536) as in image_to_dev_cpu:
	// 1/sqrt(Npix) makes the FFT unitary, 1/65536 = 2^-16 (exact) maps 16-bit counts into [0,1)
	short_to_real_with_gain<<<ctx.s_load_image.cexe.nbk, ctx.s_load_image.cexe.nth>>>
		                      (ctx.s_load_image.dim ,ctx.dev_im_gpu, (CUFFT_REAL)(ctx.one_over_fft_norm / 65536.), ctx.dev_fft_gpu);
	DM_CUDA_LAUNCH("short_to_real_with_gain");
	DM_CUDA(cudaDeviceSynchronize());




	// FFT execution
	#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
	 DM_CUFFT(cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD));
//		cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
	#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
	 DM_CUFFT(cufftExecZ2Z(ctx.cufft_plan, ctx.dev_fft_gpu, ctx.dev_fft_gpu, CUFFT_FORWARD));
	#else
		#error Unknown CUDA type selected
	#endif


	DM_CUDA(cudaDeviceSynchronize());



	// normalization (same arithmetic as image_to_dev_cpu): the reported mean is the DC term of the
	// scaled transform, DC = S*g = sqrt(Npix)*<I>/65536 (S = pixel sum, <I> = S/Npix); the stored
	// coefficients are FFT(g*I)/DC = FFT(I)/S. Null image (DC < 1e-15): mean 1, coefficients FFT(g*I).
	DM_CUDA(cudaMemcpy( &mean_tmp, ctx.dev_fft_gpu, sizeof(CUFFT_REAL), cudaMemcpyDeviceToHost));

	mean = mean_tmp;
	if(mean < 0.000000000000001)
		{
			mean = 1.;
			mean_tmp = 1.;
			ret = 1;
			// (a waitkeyboard(0) was here: it waited for a key in a window that may not exist.
			//  The caller reports the null image, the run goes on without user interaction.)
		}
	mean_tmp =	(CUFFT_REAL)(1./mean_tmp);
	
	//mean_tmp = 1.0;
	//gain_complex<<<ctx.s_fft_images.cexe.nbk, ctx.s_fft_images.cexe.nth>>>(mean_tmp,ctx.s_fft_images.dim, dev_fft, dev_store_ptr);
	gain_complex_lut<<<ctx.s_fft_images.cexe.nbk, ctx.s_fft_images.cexe.nth >>>
		(mean_tmp, ctx.s_fft_images.dim, ctx.dev_radial_lut_gpu, ctx.dev_fft_gpu, dev_store_ptr);
	DM_CUDA_LAUNCH("gain_complex_lut");
	DM_CUDA(cudaDeviceSynchronize());
	ctx.time_fft_norm.stop();

	



	++ctx.n_computed_fft;

	

	return ret;
}

void copy_power_spectra_from_dev_gpu(dm_context &ctx, STORE_REAL *power_spectrum_r)
{
	DM_CUDA(cudaMemcpy(power_spectrum_r, ctx.dev_power_spectra_gpu, ctx.s_power_spectra.memory_tot, cudaMemcpyDeviceToHost));
}


void diff_power_spectrum_to_avg_gpu_gpu(dm_context &ctx, CUFFT_REAL coef1, CUFFT_REAL coef2, INDEX j, INDEX ind_dist)
{
	diff_power_spectrum_to_avg_gpu << <ctx.s_power_spectra.cexe.nbk, ctx.s_power_spectra.cexe.nth >> >
		(ctx.s_power_spectra.dim, &(ctx.dev_images_gpu[j * ctx.s_fft_images.dim]), ctx.dev_image_sot_gpu, coef1, coef2, &(ctx.dev_power_spectra_gpu[ind_dist * ctx.s_power_spectra.dim]));
	DM_CUDA_LAUNCH("diff_power_spectrum_to_avg_gpu");

	//sync
	DM_CUDA(cudaDeviceSynchronize());
}




/*! Batched version of the per-series gaincomplex_gpu loop: copies dim_t series of length dim into
zero-padded slots of length dimfft, with gain. */
__global__ void gaincomplex_strided_batch_gpu(INDEX dim, INDEX dim_t, CUFFT_COMPLEX in[], FFTW_REAL gain, INDEX dimfft, CUFFT_COMPLEX out[])
{
	INDEX k = (INDEX)blockDim.x * blockIdx.x + threadIdx.x;
	if (k < dim * dim_t)
	{
		INDEX j = k / dim, i = k - j * dim;
		out[j * dimfft + i].x = gain * in[k].x;
		out[j * dimfft + i].y = gain * in[k].y;
	}
}

/*! Batched and fused version of the per-series updatewithdivrebyramp_gpu + copyfrom_gpu loop. */
__global__ void updateramp_copy_batch_gpu(INDEX dim, INDEX dim_t, INDEX dimfft, CUFFT_COMPLEX fft_memory[], FFTW_REAL corr[], CUFFT_COMPLEX tseries[])
{
	INDEX k = (INDEX)blockDim.x * blockIdx.x + threadIdx.x;
	if (k < dim * dim_t)
	{
		INDEX j = k / dim, i = k - j * dim;
		FFTW_REAL c = corr[k] - (2. / (FFTW_REAL)(dim - i)) * fft_memory[j * dimfft + i].x;
		corr[k] = c;
		tseries[k].x = c;
		tseries[k].y = 0.0;
	}
}

void timeseriesanalysis_gpu(dm_context &ctx, INDEX dimtimeseries, INDEX dim_t, CUFFT_COMPLEX* tseries, INDEX dimfft, CUFFT_COMPLEX* fft_memory, cufftHandle* tplan, CUFFT_REAL* corr_memory, cuda_exec mycuda_dim_t, cuda_exec mycuda_dim, cuda_exec mycuda_dim_dim_t)
{
	INDEX i;

	
	cuda_exec mycuda_dim_p;
	cuda_exec mycuda_dim_dim_p;

	calc_cuda_exec(dimfft, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_p);
	calc_cuda_exec(dimfft* dim_t, ctx.device_prop.maxThreadsPerBlock, &mycuda_dim_dim_p);

	

	//----------------------------------------------
	// Calculating the average of the absolute squares
	averagesabs2_array_gpu << < mycuda_dim_t.nbk, mycuda_dim_t.nth >> > (dimtimeseries,dim_t, tseries, corr_memory);
	DM_CUDA_LAUNCH("averagesabs2_array_gpu");
	

	//----------------------------------------------
	// preparing Fourier variables

	//-----------------------------------------------
	// zeroing all fft memory for zero padding and copying data with normalization to fft memory
	/*for (i = 0; i < dimfft; ++i)
	{
		fft_memory[i].x = 0.0;
		fft_memory[i].y = 0.0;
	}*/

	gaincomplex_gpu << <mycuda_dim_dim_p.nbk, mycuda_dim_dim_p.nth >> > (dimfft * dim_t, fft_memory, 0.0, fft_memory);
	DM_CUDA_LAUNCH("gaincomplex_gpu");

	DM_CUDA(cudaDeviceSynchronize());

	//ctx.out() << cudaGetLastError() << std::endl;
	{
		// one launch instead of dim_t synchronized launches
		cuda_exec ex;
		calc_cuda_exec(dimtimeseries * dim_t, ctx.device_prop.maxThreadsPerBlock, &ex);
		gaincomplex_strided_batch_gpu << <ex.nbk, ex.nth >> > (dimtimeseries, dim_t, tseries, (FFTW_REAL)(1. / std::sqrt((FFTW_REAL)(dimfft))), dimfft, fft_memory);
		DM_CUDA_LAUNCH("gaincomplex_strided_batch_gpu");
	}
		// FFT execution
		// FFT execution
		#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
				DM_CUFFT(cufftExecC2C(tplan[0], fft_memory, fft_memory, CUFFT_FORWARD));
				//		cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
		#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
				DM_CUFFT(cufftExecZ2Z(tplan[0], fft_memory, fft_memory, CUFFT_FORWARD));
		#else
		#error Unknown CUDA type selected
		#endif

		DM_CUDA(cudaDeviceSynchronize());
		//ctx.out() << cudaGetLastError() << std::endl;


		//fftw_execute(tplan[0]);

		// evaluating abs^2
		// change my cuda to bigger one
		complexabs2_gpu << <mycuda_dim_dim_p.nbk, mycuda_dim_dim_p.nth >> > (dimfft * dim_t, fft_memory, fft_memory);
		DM_CUDA_LAUNCH("complexabs2_gpu");
		DM_CUDA(cudaDeviceSynchronize());
		//ctx.out() << cudaGetLastError() << std::endl;
		// FFT execution. Given the conditions
		// - we are only interested in the real part
		// - we start from a real function generated by the absolute value
		// Then the direct and inverse FFT are equivalent. We can re-use plan_direct!

		#if (CUFFT_TYPE == CUFFT_TYPE_FLOAT)
				DM_CUFFT(cufftExecC2C(tplan[0], fft_memory, fft_memory, CUFFT_FORWARD));
				//		cufftExecC2C(ctx.cufft_plan, dev_fft, dev_fft, CUFFT_FORWARD);
		#elif (CUFFT_TYPE == CUFFT_TYPE_DOUBLE)
				DM_CUFFT(cufftExecZ2Z(tplan[0], fft_memory, fft_memory, CUFFT_FORWARD));
		#else
		#error Unknown CUDA type selected
		#endif

		DM_CUDA(cudaDeviceSynchronize());
		//ctx.out() << cudaGetLastError() << std::endl;
	{
		// one fused launch instead of 2*dim_t synchronized launches
		cuda_exec ex;
		calc_cuda_exec(dimtimeseries * dim_t, ctx.device_prop.maxThreadsPerBlock, &ex);
		updateramp_copy_batch_gpu << <ex.nbk, ex.nth >> > (dimtimeseries, dim_t, dimfft, fft_memory, corr_memory, tseries);
		DM_CUDA_LAUNCH("updateramp_copy_batch_gpu");
		DM_CUDA(cudaDeviceSynchronize());
	}
}


