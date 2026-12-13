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
#include <climits>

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

#ifdef DIFFMICRO_WITH_OPENCV_GUI
// conversion between the values and the OpenCV configuration window, and saving of the window values
void diffmicro_user_interface::variables_to_gui()
{
	set_string(PATH_IMAGES, path_input);
	/*set_string(TIME_FILENAME, file_times);*/
	set_string(VALID_IMAGE_FILENAME, file_valid_images);
	set_int(FIRST_IMAGE, first_image);
	set_int(LAST_IMAGE, last_image);
	set_int(N_PW_AVERAGES, n_pw_averages);
	set_int(DIST_MAX, dist_max);
	/*set_int(TIME_STEP, (INDEX)(time_step));*/
	set_int(FREQUENCY_MAX, frequency_max);

	set_int(NUMBER_THREAD_GPU, nthread_gpu);
	set_int(NUMBER_THREAD_CPU, nthread);
	set_int(RAM_CPU, RAM);

	set_string(PATH_POWER_SPECTRA, path_power_spectra);
	set_bool(FLG_WRITE_POWER_SPECTRA, flg_write_power_spectra);
	set_bool(EXECUTION_MODE, flg_execution_mode);
	set_bool(HARDWARE_SELECTION, flg_hardware_selection);
	set_bool(GRAPH_MODE, flg_graph_mode);

	set_bool(FLG_WRITE_AZIMUTHAL_AVG, flg_write_azimuthal_avg);
	set_bool(FLG_START, flg_start);
	set_bool(FLG_TIME_FILENAME, flg_time_file);
	set_bool(FLG_VALID_IMAGE_FILENAME, flg_valid_image_file);
}


void diffmicro_user_interface::gui_to_variables()
{
	path_input = get_string(PATH_IMAGES);
	first_image = get_int(FIRST_IMAGE);
	last_image = get_int(LAST_IMAGE);
	n_pw_averages = get_int(N_PW_AVERAGES);
	dist_max = get_int(DIST_MAX);
	/*file_times = get_string(TIME_FILENAME);*/
	flg_valid_image_file = get_bool(FLG_VALID_IMAGE_FILENAME);
	file_valid_images = get_string(VALID_IMAGE_FILENAME);
	/*time_step = (MY_REAL)(get_int(TIME_STEP));*/
	frequency_max = get_int(FREQUENCY_MAX);
	path_power_spectra = get_string(PATH_POWER_SPECTRA);
	flg_write_power_spectra = get_bool(FLG_WRITE_POWER_SPECTRA);
	flg_execution_mode = get_bool(EXECUTION_MODE);
	flg_hardware_selection = get_bool(HARDWARE_SELECTION);
	flg_graph_mode= get_bool(GRAPH_MODE);

	nthread_gpu = get_int(NUMBER_THREAD_GPU);
	nthread = get_int(NUMBER_THREAD_CPU);
	RAM = get_int(RAM_CPU);

	flg_write_azimuthal_avg = get_bool(FLG_WRITE_AZIMUTHAL_AVG);
	flg_start = get_bool(FLG_START);
}


bool diffmicro_user_interface::save(std::string filename)
{
	bool flg;
	std::string value;
	std::fstream fout;
	ui_variable *var;
	if (0 == filename.size()) filename = "user.txt";
	
	fout.open(filename.c_str(), std::ios::out);

	if (!fout.good()) return false;

	var = get_variable(PATH_IMAGES); var->control->get_value(&value);
	fout << "path_images\t" << value << std::endl;
	var = get_variable(FIRST_IMAGE); var->control->get_value(&value);
	fout << "images_interval\t" << value;
	var = get_variable(LAST_IMAGE); var->control->get_value(&value);
	fout << "\t" << value << std::endl;
	/*flg = get_bool(FLG_TIME_FILENAME);
	fout << "flg_time_file\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;
	value = get_string(TIME_FILENAME);
	if(0 != value.size()) fout << "file_times\t" << value << std::endl;
	fout << "time_step\t" << get_int(TIME_STEP) << std::endl;*/
	value = get_string(VALID_IMAGE_FILENAME);
	fout << "flg_file_valid_image\t" << get_bool(FLG_VALID_IMAGE_FILENAME) << std::endl;
	if (0 != value.size()) fout << "file_valid_images\t" <<value << std::endl;
	var = get_variable(N_PW_AVERAGES); var->control->get_value(&value);
	fout << "number_of_averages\t" << value << std::endl;
	var = get_variable(DIST_MAX); var->control->get_value(&value);
	fout << "delay_max\t" << value << std::endl;
	var = get_variable(FREQUENCY_MAX); var->control->get_value(&value);
	fout << "frequency_max\t" << value << std::endl;
	var = get_variable(PATH_POWER_SPECTRA); var->control->get_value(&value);
	fout << "path_output\t" << value << std::endl;
	// no GUI control for this option: the value read by load() (default true) is written back
	fout << "flg_write_images_average\t";
	if (true == flg_write_images_avg) fout << "1" << std::endl;
	else                              fout << "0" << std::endl;
	var = get_variable(FLG_WRITE_POWER_SPECTRA); var->control->get_value(&flg);
	fout << "flg_write_power_spectra\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;
	var = get_variable(FLG_WRITE_AZIMUTHAL_AVG); var->control->get_value(&flg);
	fout << "flg_write_azimuthal_averages\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;
	var = get_variable(EXECUTION_MODE); var->control->get_value(&flg);
	fout << "# to specify EXECUTION MODE 1 ---> FIFO , 0----> Time correlation" << std::endl;
	fout << "EXECUTION_MODE\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;
	var = get_variable(HARDWARE_SELECTION); var->control->get_value(&flg);
	fout << "# to specify EXECUTION MODE 1 ---> CPU , 0----> GPU" << std::endl;
	fout << "HARDWARE_SELECTION\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;

	

	var = get_variable(NUMBER_THREAD_GPU); var->control->get_value(&value);
	fout << "NUMBER_THREAD_GPU\t" << value << std::endl;
	var = get_variable(NUMBER_THREAD_CPU); var->control->get_value(&value);
	fout << "NUMBER_THREAD_CPU\t" << value << std::endl;
	var = get_variable(RAM_CPU); var->control->get_value(&value);
	fout << "RAM_CPU\t" << value << std::endl;;

	var = get_variable(GRAPH_MODE); var->control->get_value(&flg);
	fout << "# to show graph 1 ---> show the graph, 0----> don't show" << std::endl;
	fout << "GRAPH_MODE\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;

	var = get_variable(FLG_START); var->control->get_value(&flg);
	fout << "# if (start==1) the graphical user interface will not be opened" << std::endl;
	fout << "start\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;

	fout.close();
	return true;
}

#endif // DIFFMICRO_WITH_OPENCV_GUI

//---------------------------------------------------------------------------------------
// READING AND VALIDATION OF THE CONFIGURATION FILE (user.txt)
//
// load() reads the "field<TAB>value" lines of the file into a table, applies the --set overrides, then calls
// validate_config(), the single place where values are checked and converted.
// Rules (every violation is an error naming the field and the line; the run does not start):
//   path_images                    required; folder that can be read and contains image files (.tif .tiff .dat .bin)
//   path_output                    required; existing folder
//   images_interval  first last    whole numbers >= 0 (0 = first / last file); first <= number of files;
//                                  last > number of files is reduced to it (warning); first < last
//   number_of_averages, delay_max  whole numbers >= 0 (0 = all the images of the interval)
//   frequency_max                  required; whole number >= 1
//   NUMBER_THREAD_GPU / _CPU       whole numbers >= 1
//   RAM_CPU                        whole number >= 1 (bytes)
//   flg_write_images_average, flg_write_power_spectra, flg_write_azimuthal_averages, flg_file_valid_image,
//   EXECUTION_MODE, HARDWARE_SELECTION, GRAPH_MODE, start      0 or 1
//   file_valid_images              file of 0/1 values, one line per image file (empty lines at the end ignored);
//                                  flg_file_valid_image 1 requires it
// Whole numbers are written with digits only (an optional leading '+'): "abc", "12x", "1.5" and negative values
// are errors (they used to be read as 0 or as huge unsigned values). Values are separated from the field name by a
// tab (or spaces); empty lines and lines starting with '#' are comments; unknown fields are reported as warnings
// and ignored; a repeated field: the last value is used (warning).

namespace {

const char* const s_cfg_fields[] = {
	"path_images", "images_interval", "flg_file_valid_image", "file_valid_images", "number_of_averages", "delay_max",
	"frequency_max", "path_output", "flg_write_images_average", "flg_write_power_spectra", "flg_write_azimuthal_averages",
	"EXECUTION_MODE", "HARDWARE_SELECTION", "NUMBER_THREAD_GPU", "NUMBER_THREAD_CPU", "RAM_CPU", "GRAPH_MODE", "start"
};
// fields of older versions, no longer used: ignored without a warning
const char* const s_cfg_fields_obsolete[] = { "file_times", "flg_time_file", "time_step" };

bool cfg_field_known(const std::string& name)
{
	for (const char* f : s_cfg_fields) if (name == f) return true;
	return false;
}
bool cfg_field_obsolete(const std::string& name)
{
	for (const char* f : s_cfg_fields_obsolete) if (name == f) return true;
	return false;
}

bool is_space(char c) { return (' ' == c) || ('\t' == c) || ('\r' == c) || ('\n' == c) || ('\v' == c) || ('\f' == c); }

std::string trim(const std::string& s)
{
	size_t b = 0, e = s.size();
	while ((b < e) && is_space(s[b])) ++b;
	while ((e > b) && is_space(s[e - 1])) --e;
	return s.substr(b, e - b);
}

std::vector<std::string> split_space(const std::string& s)
{
	std::vector<std::string> out;
	std::string field;
	for (char c : s)
	{
		if (is_space(c)) { if (0 < field.size()) out.push_back(field); field.clear(); }
		else field.push_back(c);
	}
	if (0 < field.size()) out.push_back(field);
	return out;
}

/*!Fills a field from the text after the field name.*/
diffmicro_cfg_field make_field(const std::string& text, const std::string& where)
{
	diffmicro_cfg_field f;
	f.text = trim(text);
	f.values = split_space(f.text);
	f.where = where;
	return f;
}

/*!Strict conversion of a whole number in [vmin, vmax]: digits only, optional leading '+'.
On failure why tells what is wrong.*/
bool parse_whole(const std::string& s, std::uint64_t vmin, std::uint64_t vmax, std::uint64_t& out, std::string& why)
{
	const std::string range = "a whole number between " + std::to_string(vmin) + " and " + std::to_string(vmax);
	size_t i = 0;
	if ((0 < s.size()) && (('+' == s[0]) || ('-' == s[0]))) i = 1;
	bool digits = (i < s.size());
	for (size_t k = i; k < s.size(); ++k) if ((s[k] < '0') || (s[k] > '9')) digits = false;
	if (false == digits)
	{
		why = "\"" + s + "\" is not " + range;
		return false;
	}
	if ('-' == s[0])
	{
		bool zero = true;
		for (size_t k = 1; k < s.size(); ++k) if ('0' != s[k]) zero = false;
		if (false == zero)
		{
			why = "negative value " + s + " : must be " + range;
			return false;
		}
	}
	std::uint64_t v = 0;
	for (size_t k = i; k < s.size(); ++k)
	{
		const std::uint64_t d = (std::uint64_t)(s[k] - '0');
		if (v > (vmax - d) / 10)
		{
			why = s + " is too large : must be " + range;
			return false;
		}
		v = v * 10 + d;
	}
	if (v < vmin)
	{
		why = s + " is too small : must be " + range;
		return false;
	}
	out = v;
	return true;
}

} // namespace

bool diffmicro_user_interface::load(std::string file_ui)
{
	std::fstream fin;
	std::string line;
	std::map<std::string, diffmicro_cfg_field> raw;
	INDEX n_line = 0;

	load_errors.clear();

	fin.open(file_ui.c_str(), std::ios::in);
	if (false == fin.good())
	{
		const std::string msg = "error attempting to read : " + file_ui;
		std::cerr << msg << std::endl;
		load_errors.push_back(msg);
		return false;
	}

	//-----------------------------------------------------
	// READING THE FIELDS (the values are checked by validate_config)
	while (std::getline(fin, line))
	{
		++n_line;
		const std::string where = file_ui + " line " + std::to_string(n_line);
		const std::string t = trim(line);
		if ((0 == t.size()) || ('#' == t[0])) continue;

		size_t k = 0;
		while ((k < t.size()) && (false == is_space(t[k]))) ++k;
		const std::string name = t.substr(0, k);
		if (false == cfg_field_known(name))
		{
			if (false == cfg_field_obsolete(name))
				std::cerr << "warning : " << where << " : unknown field \"" << name << "\" ignored" << std::endl;
			continue;
		}
		if (0 != raw.count(name))
			std::cerr << "warning : " << where << " : " << name << " repeated : the value of this line is used ("
			          << raw[name].where << " ignored)" << std::endl;
		raw[name] = make_field(t.substr(k), where);
	}
	fin.close();

	// command-line overrides (--set field=value)
	bool flg_override_ok = true;
	for (const std::pair<std::string, std::string>& o : cfg_overrides)
	{
		if (false == cfg_field_known(o.first))
		{
			const std::string msg = "invalid --set " + o.first + "=" + o.second + " : unknown field \"" + o.first + "\"";
			std::cerr << msg << std::endl;
			load_errors.push_back(msg);
			flg_override_ok = false;
			continue;
		}
		std::string v = o.second;
		if ("images_interval" == o.first) std::replace(v.begin(), v.end(), ',', ' '); // --set images_interval=1,100
		raw[o.first] = make_field(v, "--set " + o.first);
	}

	const bool flg_valid = validate_config(file_ui, raw);
	return flg_valid && flg_override_ok;
}

bool diffmicro_user_interface::validate_config(const std::string &file_ui, const std::map<std::string, diffmicro_cfg_field> &raw)
{
	INDEX i;
	std::string why;
	std::vector< std::string> list_dir, list_file_tmp;
	bool ok = true;

	auto fail = [&](const std::string& msg)
	{
		std::cerr << msg << std::endl;
		load_errors.push_back(msg);
		ok = false;
	};
	auto field = [&](const char* name) -> const diffmicro_cfg_field*
	{
		std::map<std::string, diffmicro_cfg_field>::const_iterator it = raw.find(name);
		return (raw.end() == it) ? NULL : &(it->second);
	};
	auto bad_value = [&](const diffmicro_cfg_field* f, const char* name, const std::string& what)
	{
		fail("invalid " + std::string(name) + " (" + f->where + ") : " + what);
	};
	// one whole number; dst is left unchanged if the field is absent or invalid
	auto get_whole = [&](const char* name, std::uint64_t vmin, std::uint64_t vmax, INDEX& dst) -> bool
	{
		const diffmicro_cfg_field* f = field(name);
		if (NULL == f) return false;
		std::uint64_t v;
		if (1 != f->values.size())
		{
			bad_value(f, name, (0 == f->values.size()) ? std::string("missing value") : ("one value expected, found \"" + f->text + "\""));
			return false;
		}
		if (false == parse_whole(f->values[0], vmin, vmax, v, why)) { bad_value(f, name, why); return false; }
		dst = (INDEX)(v);
		return true;
	};
	auto get_flag = [&](const char* name, bool& dst)
	{
		const diffmicro_cfg_field* f = field(name);
		if (NULL == f) return;
		if ((1 != f->values.size()) || (("0" != f->values[0]) && ("1" != f->values[0])))
		{
			bad_value(f, name, "\"" + f->text + "\" : must be 0 or 1");
			return;
		}
		dst = ("1" == f->values[0]);
	};
	const std::uint64_t int_max = (std::uint64_t)(INT_MAX);

	// load() can run more than once on the same object (GUI: preload of user.txt, then the check of the
	// values before start). The validity flags of a previous file must not survive: they would be taken
	// for a valid-image file of this one (wrong length, or time correlation switched to FIFO)
	this->time_step = (MY_REAL)(0.0);
	this->flg_valid_image.clear();
	this->file_valid_images = "";
	this->n_files_in_folder = 0;

	//-----------------------------------------------------
	// FORM AND RANGE OF EACH VALUE
	// (absent optional fields keep their current value: the defaults of the constructor)
	get_flag("flg_write_images_average", this->flg_write_images_avg);
	get_flag("flg_write_power_spectra", this->flg_write_power_spectra);
	get_flag("flg_write_azimuthal_averages", this->flg_write_azimuthal_avg);
	get_flag("flg_file_valid_image", this->flg_valid_image_file);
	get_flag("EXECUTION_MODE", this->flg_execution_mode);
	get_flag("HARDWARE_SELECTION", this->flg_hardware_selection);
	get_flag("GRAPH_MODE", this->flg_graph_mode);
	get_flag("start", this->flg_start);

	get_whole("number_of_averages", 0, int_max, this->n_pw_averages);
	get_whole("delay_max", 0, int_max, this->dist_max);
	get_whole("NUMBER_THREAD_GPU", 1, int_max, this->nthread_gpu);
	get_whole("NUMBER_THREAD_CPU", 1, int_max, this->nthread);
	get_whole("RAM_CPU", 1, (std::uint64_t)(1) << 62, this->RAM);
	if (NULL == field("frequency_max"))
		fail("invalid frequency_max : missing (required, a whole number >= 1)");
	else
		get_whole("frequency_max", 1, int_max, this->frequency_max);

	INDEX first = 0, last = 0;
	if (const diffmicro_cfg_field* f = field("images_interval"))
	{
		std::uint64_t a, b;
		std::string why_b;
		if (2 != f->values.size())
			bad_value(f, "images_interval", "two values expected (first last), found \"" + f->text + "\"");
		else
		{
			const bool ok_a = parse_whole(f->values[0], 0, int_max, a, why);
			const bool ok_b = parse_whole(f->values[1], 0, int_max, b, why_b);
			if (false == ok_a) bad_value(f, "images_interval", "first image : " + why);
			if (false == ok_b) bad_value(f, "images_interval", "last image : " + why_b);
			if (ok_a && ok_b)
			{
				first = (INDEX)(a);
				last = (INDEX)(b);
			}
		}
	}
	else
	{
		// absent: keep the current values (constructor: 0 0 = all the files)
		first = this->first_image;
		last = this->last_image;
	}

	// input folder and its image files
	std::string path; // path_images as written in the file (its last component names the output files)
	const diffmicro_cfg_field* f_in = field("path_images");
	bool flg_path = false;
	if (NULL == f_in)
		fail("invalid path_images : missing (required)");
	else if (0 == f_in->text.size())
		fail("invalid path_images (" + f_in->where + ") : missing or empty value");
	else
	{
		path = f_in->text;
		this->path_input = path;
		if (false == prep_file_list(this->path_input, this->file_list))
			fail("invalid path_images (" + f_in->where + ") : cannot read the folder " + path);
		else if (0 == this->file_list.size())
			fail("invalid path_images (" + f_in->where + ") : no image files (.tif .tiff .dat .bin) in " + path);
		else
			flg_path = true;
	}

	// output folder
	const diffmicro_cfg_field* f_out = field("path_output");
	bool flg_pathout = false;
	if (NULL == f_out)
		fail("invalid path_output : missing (required)");
	else if (0 == f_out->text.size())
		fail("invalid path_output (" + f_out->where + ") : missing or empty value");
	else
	{
		this->path_power_spectra = f_out->text;
		if (false == list_directory(this->path_power_spectra, list_dir, list_file_tmp))
			fail("invalid path_output (" + f_out->where + ") : cannot read the folder " + this->path_power_spectra);
		else
			flg_pathout = true;
	}

	// valid-image file (read whenever the field is present, as before)
	if (const diffmicro_cfg_field* f = field("file_valid_images"))
	{
		if (0 == f->text.size())
			bad_value(f, "file_valid_images", "missing value");
		else
		{
			// one value per image file, 0 (invalid) or 1 (valid); empty lines at the end are ignored
			this->file_valid_images = f->text;
			std::fstream fv(file_valid_images.c_str(), std::ios::in);
			if (false == fv.good())
				bad_value(f, "file_valid_images", "cannot read " + this->file_valid_images);
			else
			{
				std::string vline;
				INDEX n_vline = 0, n_empty = 0;
				bool flg_vok = true;
				while (std::getline(fv, vline))
				{
					++n_vline;
					const std::string tv = trim(vline);
					if (0 == tv.size()) { ++n_empty; continue; }
					if ((0 < n_empty) || (("0" != tv) && ("1" != tv)))
					{
						bad_value(f, "file_valid_images", this->file_valid_images + " line " + std::to_string((0 < n_empty) ? (n_vline - n_empty) : n_vline) +
							((0 < n_empty) ? std::string(" : empty line") : (" : \"" + tv + "\" must be 0 or 1")));
						flg_vok = false;
						break;
					}
					this->flg_valid_image.push_back("1" == tv);
				}
				if (false == flg_vok) this->flg_valid_image.clear();
				else if (0 == this->flg_valid_image.size()) bad_value(f, "file_valid_images", this->file_valid_images + " is empty");
			}
		}
	}
	if ((true == this->flg_valid_image_file) && (0 == this->flg_valid_image.size()))
		fail("invalid flg_file_valid_image 1 : file_valid_images is missing or unreadable");

	if (false == ok) return false;

	//---------------------------------------------------------------------------------------
	// CONSISTENCY BETWEEN THE FIELDS AND DERIVED VALUES (all the values have a valid form here)
	this->n_files_in_folder = (INDEX)(this->file_list.size());
	if (0 != time.size() && (true == flg_time_file))
	{
		if (time.size() != file_list.size())
		{
			time.clear();
			fail("file_time lenght do not mach number of files #file = " + std::to_string(file_list.size()) + "\t#time = " + std::to_string(time.size()));
			return false;
		}
	}
	else
	{
		time_step = (MY_REAL)(1.0);
		time.resize(file_list.size());
		for (i = 0; i < file_list.size(); ++i) time[i] = (MY_REAL)(i);
	}

	if (0 != flg_valid_image.size())
	{
		// a valid-image file was given (file_valid_images). The time correlation paths use every image
		// and cannot skip the invalid ones: run in FIFO mode, which does.
		// (flg_execution_mode: true = FIFO, false = time correlation. execution_mode is set from it
		// only after load(), so it cannot be tested here)
		if (false == this->flg_execution_mode)
		{
			std::cerr << "warning : time correlation does not support a valid-image file (file_valid_images) : execution mode set to FIFO" << std::endl;
			this->flg_execution_mode = true;
		}

		if (time.size() != flg_valid_image.size())
		{
			const std::string msg = "invalid file_valid_images : " + std::to_string(flg_valid_image.size()) +
				" values for " + std::to_string(file_list.size()) + " image files";
			time.clear();
			flg_valid_image.clear();
			fail(msg);
			return false;
		}
	}
	else
	{
		flg_valid_image.resize(file_list.size());
		for (i = 0; i < flg_valid_image.size(); ++i) flg_valid_image[i] = true;
	}

	// images interval (0 = first / last file)
	{
		const INDEX nfiles = (INDEX)(this->file_list.size());
		const std::string where = (NULL != field("images_interval")) ? (" (" + field("images_interval")->where + ")") : std::string("");
		if (first > nfiles)
		{
			fail("invalid images_interval" + where + " : first image " + std::to_string(first) + " is beyond the " +
				std::to_string(nfiles) + " image files of path_images");
			return false;
		}
		if (last > nfiles)
		{
			std::cerr << "warning : images_interval" << where << " : last image " << last << " is beyond the " << nfiles
			          << " image files of path_images : set to " << nfiles << std::endl;
			last = nfiles;
		}
		if (0 == first) first = 1;
		if (0 == last) last = nfiles;
		if (first >= last)
		{
			fail("invalid images_interval" + where + " : first image (" + std::to_string(first) + ") must be smaller than the last one (" +
				std::to_string(last) + ") : at least two images are needed");
			return false;
		}
		this->first_image = first;
		this->last_image = last;
	}

	// (number_of_averages and delay_max are adjusted after the crop of the file list, see below)
	//---------------------------------------------------------------------------------------

	// constructing paths and file names
	std::string filename;
	std::vector< std::string> path_part;
	INDEX filename_part;
	if (DIFFMICRO_PATH_SEP != path_power_spectra[path_power_spectra.size() - 1]) path_power_spectra = path_power_spectra + DIFFMICRO_PATH_SEP;
	if (DIFFMICRO_PATH_SEP != path_input[path_input.size() - 1]) path_input = path_input + DIFFMICRO_PATH_SEP;
	split(DIFFMICRO_PATH_SEP, path, path_part);
	filename_part = (INDEX)(path_part.size() - 1);
	if ((0 == path_part[filename_part].size()) && (0 < filename_part)) --filename_part;
	filename = path_part[filename_part];
	if (0 == filename.size())
	{
		fail("invalid path_images (" + f_in->where + ") : the folder name is needed to name the output files (" + path + ")");
		return false;
	}

	power_spectra_filename = path_power_spectra + filename + "_spectrum_";
	azimuthal_avg_filename = path_power_spectra + filename + "_dinamics.mat";
	images_avg_filename = path_power_spectra + filename + "_average.vet";
	time_sequence_filename = path_power_spectra + filename + "_time_sequence.txt";

	// cropping file names vector as request by the user
	if (this->file_list.size() != this->last_image)
		file_list.resize(this->last_image);

	if (1 != this->first_image)
	{
		std::vector< std::string>::iterator it;
		it = file_list.begin();
		for (INDEX i = 1; i<this->first_image; ++i) ++it;
		file_list.erase(file_list.begin(), it);
	}

	// force consistency of averages parameters, on the images selected by images_interval
	const INDEX n_images = (INDEX)(this->file_list.size());
	// 0 = all the images of the interval (FIFO: no limit on the averages of each delay)
	if (0 == this->n_pw_averages) this->n_pw_averages = n_images;
	if (0 == this->dist_max) this->dist_max = n_images;
	// time correlation always averages all the image pairs of each delay: it ignores number_of_averages.
	// Any other value is replaced, so that the value used is the one printed and logged
	if ((false == this->flg_execution_mode) && (n_images != this->n_pw_averages))
	{
		std::cerr << "warning : time correlation uses all image pairs : number_of_averages set to " << n_images << std::endl;
		this->n_pw_averages = n_images;
	}

	log_filename = path_power_spectra + filename + "_log.txt";

	if ((0 != time.size()) && (0.99999<time_step) && (true == flg_time_file))
	{
		if (false == adjust_time_spacing(file_list, time, time_step, flg_valid_image))
		{
			fail("file_time was defined, but times values are not adeguate");
			return false;
		}
	}

	//---------------------------------------------------------------------------------------
	// PRINTING TO STANDARD OUTPUT
	std::cout << "first_image : " << this->file_list[0] << std::endl;
	std::cout << "last_image : " << this->file_list[this->file_list.size() - 1] << std::endl;
	std::cout << "number_of_averages : " << this->n_pw_averages << std::endl;
	std::cout << "delay_max : " << this->dist_max << std::endl;
	std::cout << "path output : " << this->path_power_spectra << std::endl;

	// validity only: whether to open the GUI ("start" tag, flg_start) is decided by start_gui
	return true;
}
