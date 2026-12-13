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
GPU pipeline for the time correlation mode: see timecorr_gpu.h for the design.

Notation
  N     number of images (time points)
  P     length of the zero-padded time FFT (power of two >= 2N, as in the original code)
  nfreq number of stored wavevectors (radial look-up table length)
  nf    wavevectors per group: T[N][nf] must fit in the GPU memory (one group if possible)
  nb    wavevectors per time-correlation batch (work buffers of size ~P*nb)
  B     images per batch in the loading stage

For each wavevector the time series x_t is the FFT coefficient of image t normalized by the image
sum: x_t = FFT(g*I_t)/DC_t = FFT(I_t)/S_t, with the image gain g = 1/(sqrt(npix)*65536) and the reported
image mean DC_t = S_t*g, the convention of image_to_dev_cpu (see image_scale_kernel). The structure function is
  d(m) = 1/(N-m) * sum_{n} |x_{n+m} - x_n|^2
       = [ sum_{k=0}^{N-1-m} |x_k|^2 + sum_{n=m}^{N-1} |x_n|^2 - 2 Re c(m) ] / (N-m)
with c(m) the autocorrelation, computed as the FFT of |FFT(x zero padded)|^2 divided by P.
*/
#include "stdafx.h"
#include "timecorr_gpu.h"
#include "correlation.h"
#include "diffmicro_io.h"
#include "diffmicro_log.h"
#include "diffmicro_display.h"
#include "radial_storage_lut.h"
#include "angular_avg.h"
#include "diffmicro_progress.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <thread>
#include <atomic>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>

#define TC_CUDA(call) do { cudaError_t e_ = (call); if (cudaSuccess != e_) { \
	ctx.err() << "CUDA error \"" << cudaGetErrorString(e_) << "\" at " << __FILE__ << ":" << __LINE__ << std::endl; \
	return false; } } while (0)
#define TC_CUFFT(call) do { cufftResult r_ = (call); if (CUFFT_SUCCESS != r_) { \
	ctx.err() << "cuFFT error " << (int)r_ << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
	return false; } } while (0)

bool timecorr_gpu_pipeline_enabled()
{
	const char* v = std::getenv("DIFFMICRO_LEGACY_TIMECORR");
	return (NULL == v) || (0 == std::atoi(v));
}

namespace {

typedef cufftDoubleComplex cpx;

const unsigned int TC_BLOCK = 256;

unsigned int grid_for(size_t n)
{
	size_t g = (n + TC_BLOCK - 1) / TC_BLOCK;
	if (g < 1) g = 1;
	if (g > 1048576) g = 1048576; // kernels use grid-stride loops
	return (unsigned int)(g);
}

//------------------------------------------------------------------------------
// kernels
//------------------------------------------------------------------------------

/*! uint16 pixels to double, multiplied by the image gain g = 1/(sqrt(npix) * 65536) (see image_scale_kernel) */
__global__ void u16_to_real_kernel(size_t n, const unsigned short* in, double gain, double* out)
{
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
		out[i] = gain * (double)(in[i]);
}

/*! Per-image normalization, same convention and arithmetic as image_to_dev_cpu (correlation_cpu.cpp).
The input of the FFT is g*I with g = 1/(sqrt(npix) * 65536): 1/sqrt(npix) makes the FFT unitary and
1/65536 = 2^-16 (exact) maps 16-bit counts into [0,1). fr[b*frdim] is the DC term of this scaled
transform, DC = S*g = sqrt(npix)*<I>/65536 (S = sum of the pixels, <I> = S/npix): it is the reported
mean (<name>_average.vet), and the stored coefficients are FFT(g*I)/DC = FFT(I)/S (scale = 1/DC).
A null image (DC < 1e-15) gets mean 1 and scale 1, i.e. stored coefficients FFT(g*I), as on the CPU. */
__global__ void image_scale_kernel(int nb, const cpx* fr, size_t frdim, double* scale, double* mean_out, int* null_out)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b < nb)
	{
		double dc = fr[b * frdim].x;
		double mean = dc;
		int is_null = 0;
		if (mean < 0.000000000000001)
		{
			mean = 1.;
			dc = 1.;
			is_null = 1;
		}
		mean_out[b] = mean;
		scale[b] = 1. / dc;
		null_out[b] = is_null;
	}
}

/*! Moves the look-up-table coefficients [f0, f0+nfg) of nb real-to-complex image FFTs into rows of T.
The lut indexes the full FFT (row j, column i of a dimy x dimx array); columns beyond dimx/2 are
obtained from the Hermitian symmetry F[j][i] = conj(F[-j][-i]). */
__global__ void gather_lut_kernel(int nb, const cpx* fr, int dimy, int dimx, const unsigned int* lut,
	size_t f0, size_t nfg, const double* scale, cpx* T)
{
	const int dxh = dimx / 2 + 1;
	const size_t frdim = (size_t)(dimy) * dxh;
	const size_t total = (size_t)(nb) * nfg;
	for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x)
	{
		size_t b = k / nfg;
		size_t pl = k - b * nfg;
		unsigned int ii = lut[f0 + pl];
		int i = (int)(ii % (unsigned int)(dimx));
		int j = (int)(ii / (unsigned int)(dimx));
		const cpx* F = fr + b * frdim;
		cpx v;
		if (i < dxh)
		{
			v = F[(size_t)(j) * dxh + i];
		}
		else
		{
			v = F[(size_t)((dimy - j) % dimy) * dxh + (dimx - i)];
			v.y = -v.y;
		}
		double sc = scale[b];
		v.x *= sc;
		v.y *= sc;
		T[k] = v;
	}
}

/*! For each wavevector f < nbb of a batch (time-major, row length nb):
S[m] = sum_{k=0}^{N-1-m} |x_k|^2 + sum_{n=m}^{N-1} |x_n|^2.
Prefix (A) and suffix sums are both accumulated directly, which avoids subtracting large sums.
Neighbouring threads read neighbouring addresses (coalesced). */
__global__ void abs2_prefix_suffix_kernel(int N, size_t nb, size_t nbb, const cpx* Z, double* A, double* S)
{
	size_t f = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (f >= nbb) return;
	double q = 0.;
	for (int t = 0; t < N; ++t)
	{
		cpx x = Z[(size_t)(t) * nb + f];
		q += x.x * x.x + x.y * x.y;
		A[(size_t)(t) * nb + f] = q;
	}
	double s2 = 0.;
	for (int m = N - 1; m >= 0; --m)
	{
		cpx x = Z[(size_t)(m) * nb + f];
		s2 += x.x * x.x + x.y * x.y;
		S[(size_t)(m) * nb + f] = A[(size_t)(N - 1 - m) * nb + f] + s2;
	}
}

__global__ void abs2_kernel(size_t n, const cpx* Z, double* R)
{
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		cpx z = Z[i];
		R[i] = z.x * z.x + z.y * z.y;
	}
}

/*! d(m) = (S[m] - 2 Re C[m] / P) / (N - m), written in place into T (real part, imaginary 0). */
__global__ void finalize_kernel(int N, size_t nb, size_t nbb, double inv_p, const double* S, const cpx* C, cpx* T, size_t nfg, size_t c0)
{
	const size_t total = (size_t)(N) * nbb;
	for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x)
	{
		size_t m = k / nbb;
		size_t f = k - m * nbb;
		double d = (S[m * nb + f] - 2. * inv_p * C[m * nb + f].x) / (double)(N - (int)(m));
		cpx out;
		out.x = d;
		out.y = 0.;
		T[m * nfg + c0 + f] = out;
	}
}

/*! One entry of the azimuthal-average map: quarter-matrix pixel value times weight w.
The quarter pixel is pw[la] (lb == -2) or 0.5 * (pw[la] + pw[lb]); -1 = pixel not stored (zero). */
struct azh_entry
{
	int la;
	int lb;
	double w;
};

/*! Azimuthal integrals (not yet divided by the ring weights) of the lags of a group, accumulated into acc[N][dimr].
One block per lag, one thread per ring; entries of a ring are summed in the same order as the CPU
angular integrator, without fused multiply-add, so that a single group reproduces the CPU sums. */
__global__ void azh_kernel(int dimr, const int* offs, const azh_entry* ent, const cpx* T, size_t nfg, long long f0, double* acc)
{
	const size_t m = blockIdx.x;
	const cpx* row = T + m * nfg;
	for (int r = threadIdx.x; r < dimr; r += blockDim.x)
	{
		double sum = 0.;
		for (int e = offs[r]; e < offs[r + 1]; ++e)
		{
			azh_entry en = ent[e];
			long long la = (long long)(en.la) - f0;
			double a = (en.la >= 0 && la >= 0 && la < (long long)(nfg)) ? row[la].x : 0.;
			double val;
			if (-2 == en.lb)
			{
				val = a;
			}
			else
			{
				long long lb = (long long)(en.lb) - f0;
				double bb = (en.lb >= 0 && lb >= 0 && lb < (long long)(nfg)) ? row[lb].x : 0.;
				val = __dmul_rn(0.5, __dadd_rn(a, bb));
			}
			sum = __dadd_rn(sum, __dmul_rn(en.w, val));
		}
		acc[m * dimr + r] = __dadd_rn(acc[m * dimr + r], sum);
	}
}

/*! Real parts of the lags [m0, m0+nl) of a group, packed contiguously. */
__global__ void pack_rows_kernel(size_t nl, size_t m0, size_t nfg, const cpx* T, double* out)
{
	const size_t total = nl * nfg;
	for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x)
		out[k] = T[m0 * nfg + k].x;
}

//------------------------------------------------------------------------------
// host helpers
//------------------------------------------------------------------------------

/*! Joins a thread when it goes out of scope (also on error paths). */
struct joining_thread
{
	std::thread t;
	~joining_thread() { join(); }
	void join() { if (t.joinable()) t.join(); }
};

/*! Decodes images [first, first+count) into dst with nworkers threads. Sets *err on failure. */
void decode_batch(dm_context* pctx, const std::vector<std::string>* files, size_t first, size_t count, unsigned short* dst,
	size_t npix, INDEX dimy, INDEX dimx, int nworkers, std::atomic<int>* err)
{
	std::atomic<size_t> next(0);
	auto work = [&]() {
		size_t k;
		while ((k = next++) < count)
		{
			std::string fn = (*files)[first + k];
			INDEX ly = 0, lx = 0;
			if (!load_image(pctx->image_ref, pctx->err(), fn, ly, lx, true, dst + k * npix) || ly != dimy || lx != dimx)
			{
				pctx->err() << "error: cannot read image " << fn << " or its size differs from the first image" << std::endl;
				err->store(1);
			}
		}
	};
	int nw = (int)(std::min<size_t>((size_t)(std::max(nworkers, 1)), count));
	std::vector<std::thread> pool;
	for (int i = 1; i < nw; ++i) pool.emplace_back(work);
	work();
	for (auto& th : pool) th.join();
}

/*! Accumulates the GPU time between pairs of events into a stopwatch. */
struct gpu_timer
{
	std::vector<cudaEvent_t> ev;
	stopwatch* stw;
	cudaStream_t st;
	gpu_timer(stopwatch* s, cudaStream_t stream) : stw(s), st(stream) {}
	void mark()
	{
		cudaEvent_t e;
		cudaEventCreate(&e);
		cudaEventRecord(e, st);
		ev.push_back(e);
	}
	/*! call after the stream is synchronized */
	void collect()
	{
		for (size_t i = 0; i + 1 < ev.size(); i += 2)
		{
			float ms = 0.f;
			cudaEventElapsedTime(&ms, ev[i], ev[i + 1]);
			stw->add(1e-3 * ms);
		}
		for (auto e : ev) cudaEventDestroy(e);
		ev.clear();
	}
	~gpu_timer() { for (auto e : ev) cudaEventDestroy(e); }
};

/*! All resources of the pipeline, released by the destructor (also on error paths). */
struct tc_resources
{
	cudaStream_t st = 0;
	cufftHandle plan_img = 0, plan_z = 0, plan_d = 0;
	bool has_plan_img = false, has_plan_z = false, has_plan_d = false;
	unsigned short* h_u16[2] = { NULL, NULL };
	double* h_rows = NULL;
	unsigned short* d_u16 = NULL;
	double* d_real = NULL;
	cpx* d_fr = NULL;
	double* d_scale = NULL;
	double* d_mean = NULL;
	int* d_null = NULL;
	unsigned int* d_lut = NULL;
	cpx* d_T = NULL;
	cpx* d_Z = NULL;
	double* d_R = NULL;
	double* d_A = NULL;
	double* d_S = NULL;
	double* d_rows = NULL;
	int* d_azh_offs = NULL;
	azh_entry* d_azh_ent = NULL;
	double* d_azh_acc = NULL;
	double* d_live_row = NULL; // one spectrum for the live views (no rows on the host)

	void free_workspace()
	{
		if (has_plan_z) cufftDestroy(plan_z);
		if (has_plan_d) cufftDestroy(plan_d);
		has_plan_z = has_plan_d = false;
		cudaFree(d_Z); cudaFree(d_R); cudaFree(d_A); cudaFree(d_S);
		d_Z = NULL; d_R = NULL; d_A = NULL; d_S = NULL;
	}
	~tc_resources()
	{
		if (st) cudaStreamSynchronize(st);
		free_workspace();
		if (has_plan_img) cufftDestroy(plan_img);
		for (int i = 0; i < 2; ++i) if (h_u16[i]) cudaFreeHost(h_u16[i]);
		if (h_rows) cudaFreeHost(h_rows);
		cudaFree(d_u16); cudaFree(d_real); cudaFree(d_fr); cudaFree(d_scale); cudaFree(d_mean); cudaFree(d_null);
		cudaFree(d_lut); cudaFree(d_T); cudaFree(d_rows); cudaFree(d_azh_offs); cudaFree(d_azh_ent); cudaFree(d_azh_acc); cudaFree(d_live_row);
		if (st) cudaStreamDestroy(st);
	}
};

/*! Sparse form of the CPU angular integrator (see angular_avg.cpp, power_spectrum_to_azhavg):
for each ring r the list of (quarter pixel, weight) in increasing quarter-pixel order. */
bool build_azh_map(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX nfreq, const unsigned int* lut, INDEX dimr,
	std::vector<int>& offs, std::vector<azh_entry>& ent, std::vector<double>& wr)
{
	angular_integrator<MY_REAL, STORE_REAL>* ai = power_spectra_to_azhavg_integrator(ctx.azh);
	if (NULL == ai || ai->dimr() != dimr || 2 * ai->dimside() != dimx)
	{
		ctx.err() << "azimuthal average integrator not initialized as expected" << std::endl;
		return false;
	}
	const INDEX dims = ai->dimside();
	const INDEX* ind = ai->ind();
	const MY_REAL* w = ai->w();
	wr.assign(ai->wr(), ai->wr() + dimr);

	std::vector<int> inv((dimy / 2) * dimx, -1);
	for (INDEX p = 0; p < nfreq; ++p) inv[lut[p]] = (int)(p);

	std::vector<std::vector<azh_entry>> rings(dimr);
	for (INDEX j = 0; j < dims; ++j)
		for (INDEX i = 0; i < dims; ++i)
		{
			INDEX q = j * dims + i;
			azh_entry e;
			e.la = inv[j * dimx + i];
			e.lb = (0 == i) ? -2 : inv[j * dimx + (dimx - i)];
			for (int k = 0; k < 3; ++k)
			{
				if (0. == w[3 * q + k]) continue;
				e.w = w[3 * q + k];
				rings[ind[q] + k].push_back(e);
			}
		}
	offs.assign(dimr + 1, 0);
	ent.clear();
	for (INDEX r = 0; r < dimr; ++r)
	{
		ent.insert(ent.end(), rings[r].begin(), rings[r].end());
		offs[r + 1] = (int)(ent.size());
	}
	return true;
}

/*! Display and/or write the power spectrum of lag m given in look-up-table order. */
void output_lag(dm_context &ctx, INDEX m, double* row_lut, std::vector<double>& normal, INDEX dimy, INDEX dimx, INDEX nfreq, INDEX dimr, MY_REAL* azh_avgs, INDEX nlags)
{
	if (live_due(ctx, LIVE_SPECTRUM, m + 1 == nlags)) ctx.live->power_spectrum(m, row_lut);
	if (ctx.ui.flg_write_azimuthal_avg && live_due(ctx, LIVE_AZIMUTHAL, m + 1 == nlags))
		ctx.live->azimuthal_average(m, &(azh_avgs[m * dimr]), m + 1);
	if (ctx.ui.flg_graph_mode)
	{
		display_power_spectrum_r(ctx, m, row_lut);
		display_wait(ctx, 10);
	}
	if (ctx.ui.flg_write_power_spectra)
	{
		radial_lut_rad_to_normal((dimy / 2) * dimx, nfreq, ctx.ram_radial_lut, row_lut, normal.data());
		ctx.time_writing_on_disk.start();
		write_power_spectra(ctx, m, (INDEX)(1), dimy / 2, dimx, normal.data());
		ctx.time_writing_on_disk.stop();
	}
	if (ctx.ui.flg_graph_mode && ctx.ui.flg_write_azimuthal_avg)
	{
		display_update_azhavg(ctx, dimr, &(azh_avgs[m * dimr]));
		display_wait(ctx, 10);
	}
}

} // namespace

bool calc_power_spectra_timecorr_gpu(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX nimages, STORE_REAL* image_mean, INDEX dimr, MY_REAL* azh_avgs)
{
	tc_resources res;
	const int N = (int)(nimages);
	const size_t npix = (size_t)(dimx) * dimy;
	const size_t frdim = (size_t)(dimy) * (dimx / 2 + 1);
	const size_t nfreq = (size_t)(ctx.dim_radial_lut);
	const bool flg_azh = ctx.ui.flg_write_azimuthal_avg;
	const bool flg_rows = ctx.ui.flg_write_power_spectra || ctx.ui.flg_graph_mode;
	const int nworkers = (int)(std::max<INDEX>(ctx.ui.nthread, 1));

	// zero-padded length of the time FFT, as in the original code: 2^(ceil(log2 N) + 1) >= 2N
	size_t P = 1;
	{
		int e = (int)(std::ceil(std::log((double)(N)) / std::log(2.0))) + 1;
		for (int i = 0; i < e; ++i) P *= 2;
	}

	TC_CUDA(cudaStreamCreateWithFlags(&res.st, cudaStreamNonBlocking));

	//--------------------------------------------------------------------------
	// loading stage buffers: B images per batch, double-buffered pinned staging
	size_t per_image = npix * sizeof(unsigned short) + npix * sizeof(double) + 2 * frdim * sizeof(cpx);
	size_t B = (size_t)(256) * 1024 * 1024 / per_image;
	B = std::max<size_t>(1, std::min<size_t>(B, 32));
	B = std::min<size_t>(B, (size_t)(N));
	{
		int n[2] = { (int)(dimy), (int)(dimx) };
		TC_CUFFT(cufftPlanMany(&res.plan_img, 2, n, NULL, 1, 0, NULL, 1, 0, CUFFT_D2Z, (int)(B)));
		res.has_plan_img = true;
		TC_CUFFT(cufftSetStream(res.plan_img, res.st));
	}
	for (int i = 0; i < 2; ++i) TC_CUDA(cudaHostAlloc((void**)&res.h_u16[i], B * npix * sizeof(unsigned short), cudaHostAllocDefault));
	TC_CUDA(cudaMalloc(&res.d_u16, B * npix * sizeof(unsigned short)));
	TC_CUDA(cudaMalloc(&res.d_real, B * npix * sizeof(double)));
	TC_CUDA(cudaMalloc(&res.d_fr, B * frdim * sizeof(cpx)));
	TC_CUDA(cudaMalloc(&res.d_scale, B * sizeof(double)));
	TC_CUDA(cudaMalloc(&res.d_mean, (size_t)(N) * sizeof(double)));
	TC_CUDA(cudaMalloc(&res.d_null, (size_t)(N) * sizeof(int)));
	TC_CUDA(cudaMalloc(&res.d_lut, nfreq * sizeof(unsigned int)));
	TC_CUDA(cudaMemcpy(res.d_lut, ctx.ram_radial_lut, nfreq * sizeof(unsigned int), cudaMemcpyHostToDevice));

	//--------------------------------------------------------------------------
	// azimuthal average map
	std::vector<double> wr;
	if (flg_azh)
	{
		std::vector<int> offs;
		std::vector<azh_entry> ent;
		if (!build_azh_map(ctx, dimy, dimx, nfreq, ctx.ram_radial_lut, dimr, offs, ent, wr)) return false;
		TC_CUDA(cudaMalloc(&res.d_azh_offs, offs.size() * sizeof(int)));
		TC_CUDA(cudaMalloc(&res.d_azh_ent, std::max<size_t>(ent.size(), 1) * sizeof(azh_entry)));
		TC_CUDA(cudaMalloc(&res.d_azh_acc, (size_t)(N) * dimr * sizeof(double)));
		TC_CUDA(cudaMemcpy(res.d_azh_offs, offs.data(), offs.size() * sizeof(int), cudaMemcpyHostToDevice));
		if (!ent.empty()) TC_CUDA(cudaMemcpy(res.d_azh_ent, ent.data(), ent.size() * sizeof(azh_entry), cudaMemcpyHostToDevice));
		TC_CUDA(cudaMemset(res.d_azh_acc, 0, (size_t)(N) * dimr * sizeof(double)));
	}

	//--------------------------------------------------------------------------
	// time-correlation workspace (nb wavevectors) and storage T[N][nf]
	const size_t reserve = (size_t)(320) * 1024 * 1024; // cuFFT/driver headroom + row packing buffers
	size_t free_b = 0, total_b = 0;
	TC_CUDA(cudaMemGetInfo(&free_b, &total_b));
	const size_t ws_per_freq = P * sizeof(cpx) + P * sizeof(double) + 2 * (size_t)(N) * sizeof(double) + P * sizeof(cpx); // Z, R, A, S, cuFFT estimate
	size_t nb = (free_b / 4) / ws_per_freq;
	nb = std::max<size_t>(32, std::min<size_t>(nb, nfreq));
	size_t nf = 0;
	while (true)
	{
		int n[1] = { (int)(P) };
		int nemb_z[1] = { (int)(P) };
		int nemb_h[1] = { (int)(P / 2 + 1) };
		TC_CUFFT(cufftPlanMany(&res.plan_z, 1, n, nemb_z, (int)(nb), 1, nemb_z, (int)(nb), 1, CUFFT_Z2Z, (int)(nb)));
		res.has_plan_z = true;
		TC_CUFFT(cufftPlanMany(&res.plan_d, 1, n, nemb_z, (int)(nb), 1, nemb_h, (int)(nb), 1, CUFFT_D2Z, (int)(nb)));
		res.has_plan_d = true;
		TC_CUDA(cudaMalloc(&res.d_Z, P * nb * sizeof(cpx)));
		TC_CUDA(cudaMalloc(&res.d_R, P * nb * sizeof(double)));
		TC_CUDA(cudaMalloc(&res.d_A, (size_t)(N) * nb * sizeof(double)));
		TC_CUDA(cudaMalloc(&res.d_S, (size_t)(N) * nb * sizeof(double)));
		TC_CUDA(cudaMemGetInfo(&free_b, &total_b));
		nf = (free_b > reserve) ? (free_b - reserve) / ((size_t)(N) * sizeof(cpx)) : 0;
		nf = std::min(nf, nfreq);
		if (nf >= std::min(nb, nfreq) || nb <= 32) break;
		res.free_workspace();
		nb = std::max<size_t>(32, nb / 2);
	}
	{
		// testing knob: force smaller groups to exercise the multi-group path
		const char* cap = std::getenv("DIFFMICRO_TC_GROUP_FREQS");
		if (NULL != cap && 0 < std::atoll(cap)) nf = std::min(nf, (size_t)(std::atoll(cap)));
	}
	if (0 == nf)
	{
		ctx.err() << "not enough video card memory for this task" << std::endl;
		return false;
	}
	TC_CUFFT(cufftSetStream(res.plan_z, res.st));
	TC_CUFFT(cufftSetStream(res.plan_d, res.st));
	TC_CUDA(cudaMemset(res.d_Z, 0, P * nb * sizeof(cpx)));
	TC_CUDA(cudaMalloc(&res.d_T, (size_t)(N) * nf * sizeof(cpx)));

	// lags per packing chunk (rows copied to the host for display / spectrum files)
	size_t nlag_chunk = 0;
	if (flg_rows)
	{
		nlag_chunk = std::max<size_t>(1, std::min<size_t>((size_t)(N), ((size_t)(64) * 1024 * 1024) / (nf * sizeof(double))));
		TC_CUDA(cudaMalloc(&res.d_rows, nlag_chunk * nf * sizeof(double)));
		TC_CUDA(cudaHostAlloc((void**)&res.h_rows, nlag_chunk * nf * sizeof(double), cudaHostAllocDefault));
	}

	const size_t n_groups = (nfreq + nf - 1) / nf;
	ctx.n_groups_reload = (unsigned long)(n_groups);
	ctx.n_capacity = (unsigned long)(nf);
	ctx.tot_memory_fft_images = (unsigned long)((size_t)(N) * nf * sizeof(cpx));
	ctx.tot_calculation_memory = (unsigned long)(nb * ws_per_freq);
	ctx.out() << "time correlation GPU pipeline: " << n_groups << " group(s) of " << nf << " wavevectors, "
		<< "time FFT length " << P << ", " << nb << " wavevectors per batch, " << B << " images per loading batch, "
		<< nworkers << " decoding threads" << std::endl;

	std::vector<double> normal;
	if (ctx.ui.flg_write_power_spectra) normal.resize((dimy / 2) * dimx);
	const std::vector<std::string>& files = ctx.ui.file_list;
	// image gain g = 1/(sqrt(npix) * 65536), computed as one_over_fft_norm_cpu / 65536. in correlation_cpu.cpp
	const double img_gain = (1. / std::sqrt((double)(npix))) / 65536.;
	const size_t nbatch = ((size_t)(N) + B - 1) / B;

	// progress (diffmicro_progress.h): load = images read and transformed (all of them once per group),
	// correlation = wavevectors whose time correlation has been queued, azimuthal = lags output
	const std::uint64_t prog_load_total = (std::uint64_t)(n_groups) * (std::uint64_t)(N);
	std::uint64_t prog_load = 0, prog_corr = 0, prog_azh = 0;
	progress_update(ctx.rc, "load", 0, prog_load_total);
	progress_update(ctx.rc, "correlation", 0, nfreq);
	progress_update(ctx.rc, "azimuthal", 0, (std::uint64_t)(N));

	for (size_t g = 0; g < n_groups; ++g)
	{
		const size_t f0 = g * nf;
		const size_t nfg = std::min(nf, nfreq - f0);

		//----------------------------------------------------------------------
		// 1) load all images, FFT, normalize and store the group's coefficients in T[t][0..nfg)
		{
			gpu_timer tm(&ctx.time_fft_norm, res.st);
			std::atomic<int> derr(0);
			joining_thread dec[2];
			cudaEvent_t ev_h2d[2];
			TC_CUDA(cudaEventCreateWithFlags(&ev_h2d[0], cudaEventDisableTiming));
			TC_CUDA(cudaEventCreateWithFlags(&ev_h2d[1], cudaEventDisableTiming));
			struct ev_guard { cudaEvent_t* e; ~ev_guard() { cudaEventDestroy(e[0]); cudaEventDestroy(e[1]); } } evg{ ev_h2d };

			auto launch = [&](size_t k) {
				size_t first = k * B;
				size_t cnt = std::min(B, (size_t)(N) - first);
				dec[k % 2].t = std::thread(decode_batch, &ctx, &files, first, cnt, res.h_u16[k % 2], npix, dimy, dimx, nworkers, &derr);
			};
			launch(0);
			if (nbatch > 1) launch(1);

			for (size_t k = 0; k < nbatch; ++k)
			{
				const size_t first = k * B;
				const size_t cnt = std::min(B, (size_t)(N) - first);
				unsigned short* h = res.h_u16[k % 2];

				ctx.time_reading_from_disk.start(); // time the GPU waits for the decoding threads
				dec[k % 2].join();
				ctx.time_reading_from_disk.stop();
				if (0 != derr.load()) run_fail("cannot read an image, or its size differs from the first image (see the messages above)");
				if ((0 == g) && live_due(ctx, LIVE_IMAGE, false)) ctx.live->image(first, h);

				tm.mark();
				TC_CUDA(cudaMemcpyAsync(res.d_u16, h, cnt * npix * sizeof(unsigned short), cudaMemcpyHostToDevice, res.st));
				TC_CUDA(cudaEventRecord(ev_h2d[k % 2], res.st));
				u16_to_real_kernel << <grid_for(cnt * npix), TC_BLOCK, 0, res.st >> > (cnt * npix, res.d_u16, img_gain, res.d_real);
				TC_CUFFT(cufftExecD2Z(res.plan_img, res.d_real, res.d_fr));
				image_scale_kernel << <grid_for(cnt), TC_BLOCK, 0, res.st >> > ((int)(cnt), res.d_fr, frdim,
					res.d_scale, res.d_mean + first, res.d_null + first);
				gather_lut_kernel << <grid_for(cnt * nfg), TC_BLOCK, 0, res.st >> > ((int)(cnt), res.d_fr, (int)(dimy), (int)(dimx),
					res.d_lut, f0, nfg, res.d_scale, res.d_T + first * nfg);
				tm.mark();
				TC_CUDA(cudaGetLastError());

				// the staging buffer can be refilled as soon as its upload has completed
				TC_CUDA(cudaEventSynchronize(ev_h2d[k % 2]));
				if (k + 2 < nbatch) launch(k + 2);
				prog_load += (std::uint64_t)(cnt);
				progress_update(ctx.rc, "load", prog_load, prog_load_total);
				run_checkpoint(ctx.rc);
			}
			TC_CUDA(cudaStreamSynchronize(res.st));
			tm.collect();
			ctx.n_computed_fft += (unsigned long)(N);
		}

		//----------------------------------------------------------------------
		// 2) time correlation, batch by batch of wavevectors; d(m) overwrites T in place
		{
			gpu_timer tm(&ctx.time_time_correlation, res.st);
			tm.mark();
			for (size_t c0 = 0; c0 < nfg; c0 += nb)
			{
				const size_t nbb = std::min(nb, nfg - c0);
				TC_CUDA(cudaMemcpy2DAsync(res.d_Z, nb * sizeof(cpx), res.d_T + c0, nfg * sizeof(cpx),
					nbb * sizeof(cpx), (size_t)(N), cudaMemcpyDeviceToDevice, res.st));
				TC_CUDA(cudaMemsetAsync(res.d_Z + (size_t)(N) * nb, 0, (P - (size_t)(N)) * nb * sizeof(cpx), res.st));
				abs2_prefix_suffix_kernel << <grid_for(nbb), TC_BLOCK, 0, res.st >> > (N, nb, nbb, res.d_Z, res.d_A, res.d_S);
				TC_CUFFT(cufftExecZ2Z(res.plan_z, res.d_Z, res.d_Z, CUFFT_FORWARD));
				abs2_kernel << <grid_for(P * nb), TC_BLOCK, 0, res.st >> > (P * nb, res.d_Z, res.d_R);
				TC_CUFFT(cufftExecD2Z(res.plan_d, res.d_R, res.d_Z));
				finalize_kernel << <grid_for((size_t)(N) * nbb), TC_BLOCK, 0, res.st >> > (N, nb, nbb, 1. / (double)(P),
					res.d_S, res.d_Z, res.d_T, nfg, c0);
				TC_CUDA(cudaGetLastError());
				prog_corr += (std::uint64_t)(nbb);
				progress_update(ctx.rc, "correlation", prog_corr, nfreq);
				run_checkpoint(ctx.rc);
			}
			tm.mark();
			TC_CUDA(cudaStreamSynchronize(res.st));
			tm.collect();
		}

		//----------------------------------------------------------------------
		// 3) outputs of this group: azimuthal integrals on the GPU, rows for display / files
		if (flg_azh)
		{
			gpu_timer tm(&ctx.time_azh_avg, res.st);
			tm.mark();
			azh_kernel << <(unsigned int)(N), 128, 0, res.st >> > ((int)(dimr), res.d_azh_offs, res.d_azh_ent, res.d_T, nfg, (long long)(f0), res.d_azh_acc);
			tm.mark();
			TC_CUDA(cudaGetLastError());
			TC_CUDA(cudaStreamSynchronize(res.st));
			tm.collect();
		}
		if (flg_rows && n_groups > 1)
		{
			// several groups: the rows of each lag are completed group by group in temporary files
			for (size_t m0 = 0; m0 < (size_t)(N); m0 += nlag_chunk)
			{
				size_t nl = std::min(nlag_chunk, (size_t)(N) - m0);
				pack_rows_kernel << <grid_for(nl * nfg), TC_BLOCK, 0, res.st >> > (nl, m0, nfg, res.d_T, res.d_rows);
				ctx.time_from_device_to_host.start();
				TC_CUDA(cudaMemcpyAsync(res.h_rows, res.d_rows, nl * nfg * sizeof(double), cudaMemcpyDeviceToHost, res.st));
				TC_CUDA(cudaStreamSynchronize(res.st));
				ctx.time_from_device_to_host.stop();
				ctx.time_writing_on_disk.start();
				for (size_t l = 0; l < nl; ++l) writeappend_partial_lutpw(ctx.rc, ctx.ui.power_spectra_filename, g, m0 + l, nfg, res.h_rows + l * nfg);
				ctx.time_writing_on_disk.stop();
				run_checkpoint(ctx.rc);
			}
		}
	}

	//--------------------------------------------------------------------------
	// results to the host
	ctx.time_from_device_to_host.start();
	TC_CUDA(cudaMemcpy(image_mean, res.d_mean, (size_t)(N) * sizeof(double), cudaMemcpyDeviceToHost));
	{
		std::vector<int> null_img(N);
		TC_CUDA(cudaMemcpy(null_img.data(), res.d_null, (size_t)(N) * sizeof(int), cudaMemcpyDeviceToHost));
		for (int t = 0; t < N; ++t)
			if (null_img[t])
				ctx.err() << "warning an image (index = " << t << ") appears to be null" << std::endl
				<< "\t=> average has been put equal to one to avoid bad divisions" << std::endl;
	}
	if (flg_azh)
	{
		TC_CUDA(cudaMemcpy(azh_avgs, res.d_azh_acc, (size_t)(N) * dimr * sizeof(double), cudaMemcpyDeviceToHost));
		for (size_t m = 0; m < (size_t)(N); ++m)
			for (size_t r = 0; r < dimr; ++r)
				azh_avgs[m * dimr + r] = azh_avgs[m * dimr + r] / wr[r];
	}
	ctx.time_from_device_to_host.stop();

	if (flg_rows)
	{
		if (1 == n_groups)
		{
			// everything is still on the GPU: no temporary files
			for (size_t m0 = 0; m0 < (size_t)(N); m0 += nlag_chunk)
			{
				size_t nl = std::min(nlag_chunk, (size_t)(N) - m0);
				pack_rows_kernel << <grid_for(nl * nf), TC_BLOCK, 0, res.st >> > (nl, m0, nfreq, res.d_T, res.d_rows);
				ctx.time_from_device_to_host.start();
				TC_CUDA(cudaMemcpyAsync(res.h_rows, res.d_rows, nl * nfreq * sizeof(double), cudaMemcpyDeviceToHost, res.st));
				TC_CUDA(cudaStreamSynchronize(res.st));
				ctx.time_from_device_to_host.stop();
				for (size_t l = 0; l < nl; ++l)
				{
					output_lag(ctx, m0 + l, res.h_rows + l * nfreq, normal, dimy, dimx, nfreq, dimr, azh_avgs, (INDEX)(N));
					progress_update(ctx.rc, "azimuthal", ++prog_azh, (std::uint64_t)(N));
					run_checkpoint(ctx.rc);
				}
			}
		}
		else
		{
			std::vector<double> row(nfreq);
			for (size_t m = 0; m < (size_t)(N); ++m)
			{
				ctx.time_reading_from_disk.start();
				read_mergedpartial_lutpw(ctx.rc, ctx.ui.power_spectra_filename, m, nfreq, row.data());
				ctx.time_reading_from_disk.stop();
				output_lag(ctx, m, row.data(), normal, dimy, dimx, nfreq, dimr, azh_avgs, (INDEX)(N));
				progress_update(ctx.rc, "azimuthal", ++prog_azh, (std::uint64_t)(N));
				run_checkpoint(ctx.rc);
			}
		}
	}
	else if (nullptr != ctx.live)
	{
		// no rows on the host (no spectrum files, no GRAPH_MODE): the live views get the azimuthal averages of the lags
		// and, when all the wavevectors are still on the GPU (one group), the spectra of the lags that are due
		std::vector<double> row;
		if (1 == n_groups) TC_CUDA(cudaMalloc(&res.d_live_row, nfreq * sizeof(double)));
		for (size_t m = 0; m < (size_t)(N); ++m)
		{
			const bool last = (m + 1 == (size_t)(N));
			if ((1 == n_groups) && live_due(ctx, LIVE_SPECTRUM, last))
			{
				row.resize(nfreq);
				pack_rows_kernel << <grid_for(nfreq), TC_BLOCK, 0, res.st >> > (1, m, nfreq, res.d_T, res.d_live_row);
				TC_CUDA(cudaGetLastError());
				TC_CUDA(cudaMemcpyAsync(row.data(), res.d_live_row, nfreq * sizeof(double), cudaMemcpyDeviceToHost, res.st));
				TC_CUDA(cudaStreamSynchronize(res.st));
				ctx.live->power_spectrum(m, row.data());
			}
			if (flg_azh && live_due(ctx, LIVE_AZIMUTHAL, last)) ctx.live->azimuthal_average(m, &(azh_avgs[m * dimr]), m + 1);
		}
	}
	progress_finish(ctx.rc, "load", prog_load_total);
	progress_finish(ctx.rc, "correlation", nfreq);
	progress_finish(ctx.rc, "azimuthal", (std::uint64_t)(N));
	return true;
}
