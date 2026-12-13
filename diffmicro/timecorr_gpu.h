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
GPU pipeline for the "time correlation" execution mode (double precision throughout).

Compared with the original implementation (calc_power_spectra_autocorr + time_series_analysis_gpu):
1. Time-major storage T[t][f] of the FFT coefficients (f = position in the radial look-up table).
   Writing the FFT of image t is a contiguous row; the time FFTs read the data with a stride
   (cuFFT advanced layout), so no transposition/reshuffling is needed anywhere.
2. Images are decoded by a pool of CPU threads into pinned buffers while the GPU works on the
   previous batch; batches of images are transformed with one real-to-complex cuFFT call and the
   normalization by the image mean is computed on the device (no per-image synchronization).
   Same convention as image_to_dev_cpu: input scaled by g = 1/(sqrt(Npix)*65536), reported mean
   = DC term S*g (S = pixel sum), stored coefficients FFT(I)/S.
3. The structure function stays on the GPU: azimuthal averages are computed there with the same
   weights as the CPU angular integrator, and no temporary files are written when all
   frequencies fit in the GPU memory (one group).
4. The time correlation of a batch of frequencies is a handful of large launches: coalesced
   prefix/suffix sums of |x|^2, a batched Z2Z FFT, |X|^2, and a batched D2Z FFT (real input).

The original path is still available: set the environment variable DIFFMICRO_LEGACY_TIMECORR=1.
For testing, DIFFMICRO_TC_GROUP_FREQS=n limits the wavevectors per group (forces the multi-group path).
*/
#ifndef _TIMECORR_GPU_H_
#define _TIMECORR_GPU_H_

#include "global_define.h"

/*! true unless the environment variable DIFFMICRO_LEGACY_TIMECORR is set to a non-zero value */
bool timecorr_gpu_pipeline_enabled();

/*!
Computes the structure function in time correlation mode on the GPU and produces the same outputs
as the original path: image_mean[nimages], azh_avgs[nimages * dimr] (if useri.flg_write_azimuthal_avg)
and the power spectrum files (if useri.flg_write_power_spectra). Returns false on error.
*/
struct dm_context;
bool calc_power_spectra_timecorr_gpu(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX nimages, STORE_REAL* image_mean, INDEX dimr, MY_REAL* azh_avgs);

#endif
