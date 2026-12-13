/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail: norouzi.mojtaba.sade@gmail.com

date: 05/2020 - 09/2020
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

#include "correlation.h"

// The selected functions are members of the run context (ctx.hw, dm_hardware_functions in diffmicro_context.h).

void hardware_function_selection(dm_context &ctx, INDEX hardware)
{
	switch (hardware)
	{
	case HARDWARE_CPU:
		ctx.err() << "execution on CPU" << std::endl;
		ctx.hw.diffmicro_allocation = cpu_allocation;
		ctx.hw.diffmicro_free_pointers = cpu_free_pointers;
		ctx.hw.diffmicro_deallocation = cpu_deallocation;
		ctx.hw.image_to_dev = image_to_dev_cpu;
		ctx.hw.copy_power_spectra_from_dev = copy_power_spectra_from_dev_cpu;
		ctx.hw.diff_power_spectrum_to_avg = diff_power_spectrum_to_avg_cpu_cpu;

		ctx.hw.time_series_analysis = time_series_analysis_cpu;
		ctx.hw.timeseries_to_lutpw = timeseries_to_lutpw_cpu;
		ctx.hw.timeseries_to_lutfft = timeseries_to_lutfft_cpu;
		ctx.hw.lutfft_to_timeseries = lutfft_to_timeseries_cpu;
		break;
	case HARDWARE_GPU:
		ctx.err() << "execution on GPU" << std::endl;
		ctx.hw.diffmicro_allocation = gpu_allocation;
		ctx.hw.diffmicro_free_pointers = gpu_free_pointers;
		ctx.hw.diffmicro_deallocation = gpu_deallocation;
		ctx.hw.image_to_dev = image_to_dev_gpu;
		switch (ctx.ui.execution_mode)
		{
		case DIFFMICRO_MODE_FIFO:
			ctx.hw.copy_power_spectra_from_dev = copy_power_spectra_from_dev_gpu;
			break;
		case DIFFMICRO_MODE_TIMECORRELATION:
			ctx.hw.copy_power_spectra_from_dev = copy_power_spectra_from_dev_cpu;
			break;
		default:

			break;
		}
		
		ctx.hw.diff_power_spectrum_to_avg = diff_power_spectrum_to_avg_gpu_gpu;
		ctx.hw.lutfft_to_timeseries = lutfft_to_timeseries_gpu;
		ctx.hw.time_series_analysis = time_series_analysis_gpu;
		ctx.hw.timeseries_to_lutpw = timeseries_to_lutpw_cpu;
		ctx.hw.timeseries_to_lutfft = timeseries_to_lutfft_gpu;

		break;
	default:
		ctx.err() << "error: hardare not defined" << std::endl;
		break;
	}
}

