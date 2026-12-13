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

#include "stdafx.h"
#include "diffmicro_log.h"

void print_log(dm_context &ctx, std::ostream &out, INDEX &dimy, INDEX &dimx)
{
	out << "device : " << ctx.device_prop.name << std::endl << std::endl;
	out <<"EXECUTION_SIZES"<<std::endl;
	out <<"#_images:\t"<<ctx.ui.file_list.size()<<std::endl;
	out <<"image_size:\t"<<dimx<<"\t"<<dimy<<std::endl;
	out <<"#_storable_FFT:\t"<<ctx.s_power_spectra.numerosity<<std::endl;
	out <<"#_averages_requested:\t"<<ctx.ui.n_pw_averages<<std::endl; // (was read back from the GUI control, which held the same value)
	out <<"#_computed_FFTs:\t"<<ctx.n_computed_fft<<std::endl;
	out <<"#_computed_differences:\t"<<ctx.n_computed_diff<<std::endl;
	out <<std::endl<<"ELAPSED_TIMES"<<std::endl;
	out <<"1)reading_from_disk_[s]:\t"<<ctx.time_reading_from_disk.t()<<std::endl;
	out <<"2)writing_to_disk_[s]:\t"<<ctx.time_writing_on_disk.t()<<std::endl;
	out <<"3)comunication_from_host_to_device_[s]:\t"<<ctx.time_from_host_to_device.t()<<std::endl;
	out <<"4)comunication_from_device_to_host_[s]:\t"<<ctx.time_from_device_to_host.t()<<std::endl;
	out <<"5)FFT_and_normalization_of_images_[s]:\t"<<ctx.time_fft_norm.t()<<std::endl;
	out <<"6)differences_between_FFTs_of_images_[s]:\t"<<ctx.time_differences.t()<<std::endl;
	out <<"7)azimuthal_averages_[s]:\t"<<ctx.time_azh_avg.t()<<std::endl;
	if (!ctx.ui.flg_execution_mode)
	{
		out << "8)time_reshuffling_memory_[s]:\t" << ctx.time_reshuffling_memory.t() << std::endl;
		out << "9)time_time_correlation_[s]:\t" << ctx.time_time_correlation.t() << std::endl;
	}
	out <<"total_execution_time_[s]:\t"<<ctx.general_stw.t()<<std::endl;
	
	if (!ctx.ui.flg_execution_mode)
	{
		out << "tot_-_sum_n):\t" << ctx.general_stw.t() -
			(ctx.time_reading_from_disk.t() + ctx.time_writing_on_disk.t() +
				ctx.time_from_host_to_device.t() + ctx.time_from_device_to_host.t() +
				ctx.time_fft_norm.t() + ctx.time_differences.t() + ctx.time_azh_avg.t()+
				ctx.time_reshuffling_memory.t()+ ctx.time_time_correlation.t())
			<< std::endl;
	}
	else
	{
		out << "tot_-_sum_n):\t" << ctx.general_stw.t() -
			(ctx.time_reading_from_disk.t() + ctx.time_writing_on_disk.t() +
				ctx.time_from_host_to_device.t() + ctx.time_from_device_to_host.t() +
				ctx.time_fft_norm.t() + ctx.time_differences.t() + ctx.time_azh_avg.t())
			<< std::endl;
	}
	out << "number_of_groups:\t" << ctx.n_groups_reload << std::endl;
	out << "radial_lut_length:\t" << ctx.radial_lut_length << std::endl;
	out << "n_capacity:\t" << ctx.n_capacity << std::endl;
	out << "tot_memory_fft_images:\t" << ctx.tot_memory_fft_images << std::endl;
	out << "tot_calculation_memory:\t" << ctx.tot_calculation_memory << std::endl;
}

void init_log(dm_context &ctx, INDEX dim)
{
	ctx.execution_map.assign(dim * dim, (unsigned char)(0));
}

void close_log(dm_context &ctx)
{
	std::vector<unsigned char>().swap(ctx.execution_map);
}
