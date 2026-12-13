/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 2016
*/

/*
Copyright: Mojtaba Norouzisadeh, Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
e-mail:norouzi.mojtaba.sade@gmail.com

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
#include "diffmicro_io.h"

bool get_file_lines_number(std::string filename, INDEX &n_lines)
{
	std::fstream fin;
	std::string line;

	fin.open(filename.c_str(), std::ios::in);
	if (!fin.good()) return false;

	n_lines = 0;
	while (fin.good())
	{
		std::getline(fin, line);
		++n_lines;
	}

	fin.close();
	return true;
}


//---------------------------------------------------------------------------------------
// READING AND VALIDATION OF THE CONFIGURATION FILE (user.txt)
//
// The rules and the messages are those of the format library (diffmicro/format/dmf_config.h, validate_config),
// the single implementation used by the runs, --check and the GUIs. Here the result is copied into useri and the
// messages are written to std::cerr.

dmf::user_config diffmicro_user_interface::config_values() const
{
	dmf::user_config c;
	c.path_images = path_input;
	c.first_image = first_image;
	c.last_image = last_image;
	c.flg_file_valid_image = flg_valid_image_file;
	c.file_valid_images = file_valid_images;
	c.number_of_averages = n_pw_averages;
	c.delay_max = dist_max;
	c.frequency_max = frequency_max;
	c.path_output = path_power_spectra;
	c.flg_write_images_average = flg_write_images_avg;
	c.flg_write_power_spectra = flg_write_power_spectra;
	c.flg_write_azimuthal_averages = flg_write_azimuthal_avg;
	c.execution_mode_fifo = flg_execution_mode;
	c.hardware_cpu = flg_hardware_selection;
	c.nthread_gpu = nthread_gpu;
	c.nthread_cpu = nthread;
	c.ram_cpu = RAM;
	c.graph_mode = flg_graph_mode;
	c.start = flg_start;
	return c;
}

bool diffmicro_user_interface::load(std::string file_ui)
{
	dmf::config_document doc;
	std::vector<dmf::message> msgs;

	load_errors.clear();
	if (false == doc.read_file(file_ui, msgs))
	{
		report_messages(msgs);
		return false;
	}
	return load_document(doc);
}

void diffmicro_user_interface::report_messages(const std::vector<dmf::message> &msgs)
{
	for (const dmf::message &m : msgs)
	{
		(*msg_err) << dmf::message_text(m) << std::endl;
		if (dmf::severity::error == m.level) load_errors.push_back(m.text);
	}
}

bool diffmicro_user_interface::load_document(const dmf::config_document &doc)
{
	std::vector<dmf::message> msgs;

	load_errors.clear();
	// fields of the file (warnings: unknown or repeated fields), then the command-line overrides (--set)
	dmf::field_map fields = dmf::parse_fields(doc, msgs);
	const bool flg_override_ok = dmf::apply_overrides(fields, cfg_overrides, msgs);
	// absent optional fields keep their current value (the defaults of the constructor, or the values of an
	// earlier load: the GUI loads twice)
	const dmf::validation_result r = dmf::validate_config(fields, config_values());
	msgs.insert(msgs.end(), r.messages.begin(), r.messages.end());
	report_messages(msgs);

	// the values (on failure: those read up to the error, used to preload the configuration window)
	const dmf::user_config &v = r.values;
	first_image = v.first_image;
	last_image = v.last_image;
	flg_valid_image_file = v.flg_file_valid_image;
	file_valid_images = v.file_valid_images;
	n_pw_averages = v.number_of_averages;
	dist_max = v.delay_max;
	frequency_max = v.frequency_max;
	flg_write_images_avg = v.flg_write_images_average;
	flg_write_power_spectra = v.flg_write_power_spectra;
	flg_write_azimuthal_avg = v.flg_write_azimuthal_averages;
	flg_execution_mode = v.execution_mode_fifo;
	flg_hardware_selection = v.hardware_cpu;
	nthread_gpu = v.nthread_gpu;
	nthread = v.nthread_cpu;
	RAM = v.ram_cpu;
	flg_graph_mode = v.graph_mode;
	flg_start = v.start;
	flg_valid_image = r.valid_image;
	time_step = (MY_REAL)(0.0);

	if (false == r.ok)
	{
		path_input = v.path_images;
		path_power_spectra = v.path_output;
		file_list = r.folder_files;
		n_files_in_folder = 0;
		return false;
	}

	path_input = r.path_images;
	path_power_spectra = r.outputs.folder;
	n_files_in_folder = (INDEX)(r.folder_files.size());
	file_list = r.image_files;
	power_spectra_filename = r.outputs.spectra_prefix;
	azimuthal_avg_filename = r.outputs.azimuthal;
	images_avg_filename = r.outputs.means;
	time_sequence_filename = r.outputs.time_sequence;
	log_filename = r.outputs.log;

	// images equally spaced in time (the time file of older versions is no longer read)
	time_step = (MY_REAL)(1.0);
	time.resize(r.folder_files.size());
	for (INDEX i = 0; i < time.size(); ++i) time[i] = (MY_REAL)(i);

	//---------------------------------------------------------------------------------------
	// PRINTING TO STANDARD OUTPUT
	(*msg_out) << "first_image : " << this->file_list[0] << std::endl;
	(*msg_out) << "last_image : " << this->file_list[this->file_list.size() - 1] << std::endl;
	(*msg_out) << "number_of_averages : " << this->n_pw_averages << std::endl;
	(*msg_out) << "delay_max : " << this->dist_max << std::endl;
	(*msg_out) << "path output : " << this->path_power_spectra << std::endl;

	// validity only: whether to open the GUI ("start" tag, flg_start) is decided by start_gui
	return flg_override_ok;
}
