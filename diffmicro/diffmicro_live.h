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
\file diffmicro_live.h
Live views of a run: the intermediate results that the GRAPH_MODE windows of the command-line program showed
(diffmicro_display_opencv.cpp, removed in Phase 3c of the GUI plan; last in commit 10b2d22), delivered to an observer
while the computation runs (dm::engine, diffmicro_engine.h).
Standard C++ only.

What the GRAPH_MODE windows showed, and when (as called from power_spectra.cpp / timecorr_gpu.cu up to 10b2d22), and the
hook that replaces each one here:
  "read image" + "read image histogram" (display_read): the first image of the series, once, with a histogram of
      unit-width bins from 0 to its maximum                                          -> image(): the image being read,
      at a limited rate during the loading (FIFO: each image loaded; time correlation: each image of the first group
      of wavevectors); the receiver computes the histogram
  "execution map" (display_execution_map / update_execution_map, FIFO only): an N x N map, row = image subtracted,
      column = image of the FIFO, value = number of differences computed; shown empty at the start, refreshed at
      the end                                                                        -> execution_map(), at a limited
      rate after each group of lags and at the end
  "radial lut" (display_radial_lut): a dimy x dimx matrix with the position in the radial look-up table of each stored
      wavevector, at the start                                                       -> geometry() (the table itself)
  "power spectrum" (display_power_spectrum_r): log of the half-plane spectrum (dimy/2 x dimx) of each lag when it is
      unloaded, with "dist = <lag>"                                                  -> power_spectrum(), in look-up
      table order (the receiver places the values with the table of geometry())
  azimuthal average (display_open_azhavg / display_update_azhavg): log of the azimuthal average versus the radial bin,
      lag after lag                                                                  -> azimuthal_average()
  "avg counter" (display_average_counter, FIFO): number of averages per lag, at the end -> average_counter()
  "average intensity" (display_image_mean): the image means (DC convention of _average.vet), at the end
                                                                                     -> image_means()
Rate: each kind of hook is called at most once per live_settings::interval_ms; the last value of a stage is always
delivered (the last lag of the azimuthal averages and of the spectra, the final execution map / counters / means), so
that a receiver ends with the final values of the run.
Data passed to a hook belongs to the run and is valid only during the call: the receiver copies what it keeps. Nothing
is copied by the engine for a hook that is not due.
Paths without some views: the GPU time-correlation pipeline computes all lags at once (spectra and azimuthal averages
are delivered after the correlation, lag after lag, at the limited rate); when its wavevectors do not fit in the GPU
memory in one group and the spectra are not written to files, no spectrum is delivered (they never exist on the host).
*/

#ifndef _DIFFMICRO_LIVE_H_
#define _DIFFMICRO_LIVE_H_

#include <cstdint>

namespace dm {

/*!Receiver of the live views of a run (see the file comment). Called from the thread of the run.*/
class live_observer
{
public:
	virtual ~live_observer() {}
	/*!At the start of the computation: image size, number of images, number of radial bins of the azimuthal averages
	(0: not computed), FIFO or time correlation, and the radial look-up table: for each of the nlut stored wavevectors
	its index in the half-plane spectrum (dimy/2 rows x dimx columns, row-major).*/
	virtual void geometry(std::uint64_t dimx, std::uint64_t dimy, std::uint64_t nimages, std::uint64_t dimr, bool fifo,
		std::uint64_t nlut, const unsigned int *lut) { (void)dimx; (void)dimy; (void)nimages; (void)dimr; (void)fifo; (void)nlut; (void)lut; }
	/*!An image of the series (index in the list of the run), dimx * dimy 16-bit pixels, row-major.*/
	virtual void image(std::uint64_t index, const std::uint16_t *pixels) { (void)index; (void)pixels; }
	/*!Execution map of the FIFO mode, n x n bytes (row: image subtracted, column: image of the FIFO).*/
	virtual void execution_map(std::uint64_t n, const unsigned char *map) { (void)n; (void)map; }
	/*!Power spectrum of a lag, nlut values in look-up-table order (see geometry()).*/
	virtual void power_spectrum(std::uint64_t lag, const double *pw_lut) { (void)lag; (void)pw_lut; }
	/*!Azimuthal average of a lag, dimr values; lags_done: number of lags whose average is known so far.*/
	virtual void azimuthal_average(std::uint64_t lag, const double *azh, std::uint64_t lags_done) { (void)lag; (void)azh; (void)lags_done; }
	/*!Number of averages per lag, n values (FIFO: counted by the run; time correlation: N - lag).*/
	virtual void average_counter(std::uint64_t n, const unsigned int *counter) { (void)n; (void)counter; }
	/*!Image means, n values (DC term of the scaled image FFT, as in _average.vet).*/
	virtual void image_means(std::uint64_t n, const double *means) { (void)n; (void)means; }
};

/*!Rate of the live hooks.*/
struct live_settings
{
	/*!minimum time between two calls of the same hook (ms); the last value of a stage is delivered anyway.
	Default 100 ms (at most 10 updates per second and per view).*/
	int interval_ms = 100;
};

} // namespace dm

#endif
