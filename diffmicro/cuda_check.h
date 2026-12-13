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
\file cuda_check.h
Checks of the CUDA runtime and cuFFT calls of the FIFO GPU path and of the legacy time-correlation GPU path
(correlation.cu). A failed call is a runtime error: the message (the CUDA / cuFFT error, the call and the place in
the source) goes to the standard error and to "@error", the temporary files of the run are removed and the program
ends with code 2 ("@done status=error"), as for the other runtime errors (run_fail, diffmicro_progress.h).

  DM_CUDA(cudaMemcpy(...));     return value of a CUDA runtime call
  DM_CUFFT(cufftExecZ2Z(...));  return value of a cuFFT call
  kernel<<<nbk, nth>>>(...);
  DM_CUDA_LAUNCH("kernel");     launch error of the kernel just started (cudaGetLastError; errors that happen while the
                                kernel runs are reported by the next checked synchronising call, e.g.
                                DM_CUDA(cudaDeviceSynchronize()) or a checked cudaMemcpy)

The checks do not change what is computed: they only read return values. The time-correlation GPU pipeline
(timecorr_gpu.cu) has its own checks (TC_CUDA / TC_CUFFT) that end in the same way through its caller.
*/

#ifndef _DIFFMICRO_CUDA_CHECK_H_
#define _DIFFMICRO_CUDA_CHECK_H_

#include <cuda_runtime.h>
#include <cufft.h>

/*!Text of a cuFFT result code (cuFFT has no cufftGetErrorString).*/
const char* cufft_result_string(cufftResult r);

/*!Ends the program with code 2 if e is not cudaSuccess. what: the call (text), file / line: where.*/
void cuda_check_call(cudaError_t e, const char* what, const char* file, int line);
/*!Ends the program with code 2 if r is not CUFFT_SUCCESS.*/
void cufft_check_call(cufftResult r, const char* what, const char* file, int line);
/*!Ends the program with code 2 if cudaGetLastError() reports an error (call it right after a kernel launch).*/
void cuda_check_launch(const char* what, const char* file, int line);

#define DM_CUDA(call) cuda_check_call((call), #call, __FILE__, __LINE__)
#define DM_CUFFT(call) cufft_check_call((call), #call, __FILE__, __LINE__)
#define DM_CUDA_LAUNCH(kernel_name) cuda_check_launch(kernel_name, __FILE__, __LINE__)

#endif
