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
\file diffmicro_context.h
State of one diffmicro run (internal header of diffmicro_core).

Everything a run reads or modifies lives in one dm_context object, which is passed (by reference, usually named ctx)
to every function of the computation: the configuration of the run (ui, a copy owned by the run), the sizes of the
memory areas, the GPU / CPU buffers and FFT plans, the functions selected for the hardware (hardware_function_selection),
the radial look-up table, the azimuthal-average workspace, the reference image of the series, the timers and counters
of the log, the progress counters, the display hooks (GRAPH_MODE backend and live observer) and the run control
(progress lines, output files, stop flag: diffmicro_progress.h).

Before, these were global variables (useri, s_power_spectra, dev_*_gpu / dev_*_cpu, plan / tplan / plantime, the function
pointers diffmicro_allocation / image_to_dev / ..., deviceProp, dim_radial_lut / ram_radial_lut, the stopwatches and
counters of diffmicro_log, execution_map, the angular-average thread arguments, the reference image of load_image, the
progress counters of power_spectra.cpp, the display backend). A context is created for one run and destroyed after it:
its destructor releases whatever a failed or stopped run left allocated, so a second run in the same process starts
from a clean state. The names of the members are those of the old globals.

A context is used by one thread at a time (the thread that runs the computation; worker threads started inside the
run only read it, as before). Several contexts may exist, but CUDA / FFTW runs must not overlap: the engine
(diffmicro_engine.h) allows one run at a time per process.
*/

#ifndef _DIFFMICRO_CONTEXT_H_
#define _DIFFMICRO_CONTEXT_H_

#include "global_define.h"
#include "cuda_init.h"
#include "stopwatch.h"
#include "diffmicro_io.h"
#include "diffmicro_display.h"
#include "diffmicro_progress.h"
#include "angular_avg.h"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <vector>

//--------------------------------------------------------------------------
/*!
This structure and the function void calc_sizes(dm_context &ctx, INDEX dimy, INDEX dimx, INDEX n_tot, INDEX size_of_element, sizes &s)
allow to store in a single place the values concerning the memory managment of some allocated memory.
To understand the working principle we will make the example an image. To store a series of images the following data are saved
- dimension in pixels dimx, dimy and dim = dimx*dimy
- numerosity -> the stored number of images
- memory_one -> memory size in byte of one image
- memory_tot -> memory size in byte for the total number of images
- cexe -> CUDA #blocks and #threads necessary to browse all the pixel of a single image as a linear vector
*/
struct sizes
	{
		//! number of colums of the matrix-image
		INDEX dimx;
		//! number of rows of the matrix-image
		INDEX dimy;
		//! = dimx * dimy
		INDEX dim;
		//! number of this matrix-image type storable on the video card (memory already allocated)
		INDEX numerosity;
		//! memory size in byte of a single matrix-image
		INDEX memory_one;
		//! = memory_one * numerosity
		INDEX memory_tot;
		//! #blocks and #threads necessary to browse all the pixel of a single image as a linear vector
		cuda_exec cexe;
		//! # of pixels processable per thread on the CPU given the ammount of CPU specified in N_MAX_THREADS
	};

struct dm_context;

/*!Functions selected for the hardware of the run (hardware_function_selection, correlation_function_selection.cpp).
The same code structure runs on the GPU or on the CPU through these pointers.*/
struct dm_hardware_functions
{
	int (*diffmicro_allocation)(dm_context &ctx, int flg_mode, INDEX& nimages, INDEX& dimy, INDEX& dimx, INDEX& dim_power_spectrum, unsigned int* ram_radial_lut) = nullptr;
	void (*diffmicro_free_pointers)(dm_context &ctx) = nullptr;
	void (*diffmicro_deallocation)(dm_context &ctx) = nullptr;
	int (*image_to_dev)(dm_context &ctx, SIGNED_INDEX ind_fifo, STORE_REAL& mean, unsigned short* im, bool flg_debug) = nullptr;
	void (*copy_power_spectra_from_dev)(dm_context &ctx, STORE_REAL* power_spectrum_r) = nullptr;
	void (*diff_power_spectrum_to_avg)(dm_context &ctx, FFTW_REAL coef1, FFTW_REAL coef2, INDEX j, INDEX ind_dist) = nullptr;
	void (*time_series_analysis)(dm_context &ctx) = nullptr;
	void (*lutfft_to_timeseries)(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq) = nullptr;
	void (*timeseries_to_lutfft)(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq) = nullptr;
	void (*timeseries_to_lutpw)(dm_context &ctx, INDEX dimcopy, FFTW_REAL gain, INDEX t, INDEX starting_freq, STORE_REAL* ram_power_spectra) = nullptr;
};

/*!Size and depth of the first image of the series: load_image checks the other images against it.*/
struct dm_image_reference
{
	bool set = false;
	int rows = 0, cols = 0;
	size_t elem = 0;
	std::string file;
};

/*!Receiver of the intermediate results of a run (live views; successor of the GRAPH_MODE windows).
Called from the thread of the run, with data that is valid only during the call (copy what is kept). The engine calls
the methods at a limited rate (see dm_live_settings); the final values of a stage are always delivered. A method must
return quickly and must not call into the engine (except request_stop). Implemented by diffmicro_engine.h (dm::live_observer).*/
struct dm_live_sink
{
	virtual ~dm_live_sink() {}
	/*!geometry of the run: image size, number of images, number of radial bins (0: no azimuthal averages), FIFO or not,
	the radial look-up table (index of the half-plane spectrum, dimy/2 x dimx, of each stored wavevector)*/
	virtual void geometry(INDEX dimx, INDEX dimy, INDEX nimages, INDEX dimr, bool fifo, INDEX nlut, const unsigned int *lut) = 0;
	/*!an image of the series (index in the run's list), 16-bit pixels, dimx * dimy, row-major*/
	virtual void image(INDEX index, const unsigned short *pixels) = 0;
	/*!execution map of the FIFO mode, n x n (row: image subtracted, column: image of the FIFO; value: differences)*/
	virtual void execution_map(INDEX n, const unsigned char *map) = 0;
	/*!power spectrum of a lag in look-up-table order (nlut values, see geometry)*/
	virtual void power_spectrum(INDEX lag, const STORE_REAL *pw_lut) = 0;
	/*!azimuthal average of a lag (dimr values); lags_done: lags whose average is known so far*/
	virtual void azimuthal_average(INDEX lag, const MY_REAL *azh, INDEX lags_done) = 0;
	/*!number of averages per lag (n values)*/
	virtual void average_counter(INDEX n, const unsigned int *counter) = 0;
	/*!image means (n values, DC term of the scaled image FFT as in _average.vet)*/
	virtual void image_means(INDEX n, const STORE_REAL *means) = 0;
};

/*!Rate control of the live hooks.*/
struct dm_live_settings
{
	/*!minimum time between two calls of the same kind (ms); final values are delivered anyway*/
	int interval_ms = 100;
};

/*!The state of one run. See the file comment.*/
struct dm_context
{
	dm_context();
	/*!releases what the run left allocated (GPU / CPU buffers, FFT plans, workspaces)*/
	~dm_context();
	dm_context(const dm_context &) = delete;
	dm_context &operator=(const dm_context &) = delete;

	//------------------------------------------------------------------
	// configuration of the run (a copy: the run may change some fields, e.g. execution_mode, hardware)
	diffmicro_user_interface ui;

	//------------------------------------------------------------------
	// run control: progress lines, output files, stop flag, text output (diffmicro_progress.h)
	run_control rc;
	/*!standard output / error of the run (std::cout / std::cerr in the command-line program)*/
	std::ostream &out() { return *rc.out; }
	std::ostream &err() { return *rc.err; }

	//------------------------------------------------------------------
	// sizes of the memory areas (correlation.h)
	//! size, dimensions, and memory occupation for the unsigned short image used to load an image on the video card
	sizes s_load_image = {};
	//! size, dimensions, and memory occupation of the radial look up table
	sizes s_radial_lut = {};
	//! size, dimensions, and memory occupation of the temporary memory area where the 2-D FFTs are calculated
	sizes s_fft = {};
	//! size, dimensions, and memory occupation of the storable Fourier transforms
	sizes s_fft_images = {};
	//! size, dimensions, and memory occupation of the storable power spectra
	sizes s_power_spectra = {};
	//! size, dimensions, and memory occupation of the wavevectors' time series
	sizes s_time_series = {};
	//! size, dimensions, and memory occupation of the memory area where the temporal FFTs are calculated
	sizes s_fft_time = {};

	//------------------------------------------------------------------
	// GPU (correlation.cu)
	/*!properties of the GPU selected by cuda_init*/
	cudaDeviceProp device_prop;
	unsigned short *dev_im_gpu = nullptr;
	unsigned int *dev_radial_lut_gpu = nullptr;
	CUFFT_COMPLEX *dev_fft_gpu = nullptr;
	CUFFT_COMPLEX *dev_fft_time_gpu = nullptr;
	CUFFT_REAL *dev_corr_gpu = nullptr;
	CUFFT_COMPLEX *dev_images_gpu = nullptr;
	CUFFT_COMPLEX *dev_image_sot_gpu = nullptr;
	STORE_REAL *dev_power_spectra_gpu = nullptr;
	//! inverse norm of the FFT (1/sqrt(Npix)); the image gain in image_to_dev_gpu is one_over_fft_norm/65536
	CUFFT_REAL one_over_fft_norm = 0;
	//! cuFFT plan of the image FFT, of the time-series FFTs; valid when the flags are true
	cufftHandle cufft_plan = 0, cufft_tplan = 0;
	bool has_cufft_plan = false, has_cufft_tplan = false;

	//------------------------------------------------------------------
	// CPU (correlation_cpu.cpp; the *_cpu areas are also host buffers of the legacy GPU time correlation)
	unsigned short *dev_im_cpu = nullptr;
	unsigned int *dev_radial_lut_cpu = nullptr;
	FFTW_COMPLEX *dev_fft_cpu = nullptr;
	FFTW_COMPLEX *dev_fft_time_cpu = nullptr;
	FFTW_REAL *dev_corr_cpu = nullptr;
	FFTW_COMPLEX *dev_images_cpu = nullptr;
	FFTW_COMPLEX *dev_image_sot_cpu = nullptr;
	STORE_REAL *dev_power_spectra_cpu = nullptr;
	FFTW_REAL one_over_fft_norm_cpu = 0;
	//! FFTW plan of the image FFT; per-thread plans of the time-series FFTs (fftw_plantime_n of them)
	fftw_plan fftw_plan_img = nullptr;
	fftw_plan *fftw_plantime = nullptr;
	INDEX fftw_plantime_n = 0;
	/*!fftw_init_threads has been called by this run (fftw_cleanup_threads at the end)*/
	bool fftw_threads = false;

	//------------------------------------------------------------------
	/*!functions of the hardware of the run*/
	dm_hardware_functions hw;

	//------------------------------------------------------------------
	// radial look-up table (radial_storage_lut.h): length and table in RAM
	INDEX dim_radial_lut = 0;
	unsigned int *ram_radial_lut = nullptr;

	/*!azimuthal averages: integrators and work areas of the threads (angular_avg.h)*/
	azhavg_workspace azh;

	/*!first image of the series (load_image)*/
	dm_image_reference image_ref;

	//------------------------------------------------------------------
	// log of the execution (diffmicro_log.h)
	stopwatch time_reading_from_disk;
	stopwatch time_writing_on_disk;
	stopwatch time_from_host_to_device;
	stopwatch time_from_device_to_host;
	stopwatch time_fft_norm;
	stopwatch time_differences;
	stopwatch time_azh_avg;
	stopwatch general_stw;
	stopwatch time_time_correlation;
	stopwatch time_reshuffling_memory;
	unsigned long n_computed_fft = 0;
	unsigned long n_computed_diff = 0;
	unsigned long n_groups_reload = 0;
	unsigned long radial_lut_length = 0;
	unsigned long n_capacity = 0;
	unsigned long tot_memory_fft_images = 0;
	unsigned long tot_calculation_memory = 0;
	/*!number of differences per pair of images (FIFO), nimages x nimages*/
	std::vector<unsigned char> execution_map;

	//------------------------------------------------------------------
	// progress counters (diffmicro_progress.h). FIFO: correlation = steps of the calc_diagonal loops,
	// azimuthal = spectra unloaded. Time correlation (CPU, legacy GPU): load = images read per group,
	// correlation = groups of wavevectors analysed, azimuthal = lags unloaded.
	std::atomic<std::uint64_t> prog_corr{0}, prog_corr_total{0};
	std::uint64_t prog_load = 0, prog_load_total = 0, prog_azh = 0, prog_azh_total = 0;
	/*!"write" stage: files written / to write, the log included*/
	std::uint64_t write_stage_done = 0, write_stage_total = 0;

	//------------------------------------------------------------------
	// displays (diffmicro_display.h)
	/*!GRAPH_MODE backend (the OpenCV windows of the command-line program); nullptr: none*/
	const diffmicro_display_backend *display_backend = nullptr;
	/*!GRAPH_MODE windows are open (open_graph_mode)*/
	bool graph_mode_open = false;
	/*!live views; nullptr: none*/
	dm_live_sink *live = nullptr;
	dm_live_settings live_settings;
	/*!time of the last call of each live hook (diffmicro_display.cpp)*/
	std::int64_t live_last_ms[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
};

#endif
