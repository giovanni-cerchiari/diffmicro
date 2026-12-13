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

// diffmicro_format: user.txt model, reading / writing, validation (see dmf_config.h).
// The validation reproduces the rules and the messages of validate_config of diffmicro f639a96..116b99b exactly.

#include "dmf_config.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <fstream>
#include <sstream>

#ifdef _WIN32
// bundled Win32 implementation of the POSIX directory API (Toni Ronkko)
#include "../cpp-routine/win_dirent.h"
#else
#include <dirent.h>
#include <sys/stat.h>
#define dirent_opendir opendir
#define dirent_readdir readdir
#define dirent_closedir closedir
#endif

namespace dmf {

//------------------------------------------------------------------------------------------------
// messages

std::string message_text(const message &m)
{
	return (severity::warning == m.level) ? ("warning : " + m.text) : m.text;
}

bool has_error(const std::vector<message> &msgs)
{
	for (const message &m : msgs) if (severity::error == m.level) return true;
	return false;
}

namespace {

message make_message(severity level, const std::string &text, const std::string &field = "", int line = 0)
{
	message m;
	m.level = level;
	m.text = text;
	m.field = field;
	m.line = line;
	return m;
}

bool is_space(char c) { return (' ' == c) || ('\t' == c) || ('\r' == c) || ('\n' == c) || ('\v' == c) || ('\f' == c); }

std::string trim(const std::string &s)
{
	size_t b = 0, e = s.size();
	while ((b < e) && is_space(s[b])) ++b;
	while ((e > b) && is_space(s[e - 1])) --e;
	return s.substr(b, e - b);
}

std::vector<std::string> split_space(const std::string &s)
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

/*!Strict conversion of a whole number in [vmin, vmax]: digits only, optional leading '+'.
On failure why tells what is wrong.*/
bool parse_whole(const std::string &s, std::uint64_t vmin, std::uint64_t vmax, std::uint64_t &out, std::string &why)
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

const char *const s_cfg_fields[] = {
	"path_images", "images_interval", "flg_file_valid_image", "file_valid_images", "number_of_averages", "delay_max",
	"frequency_max", "path_output", "flg_write_images_average", "flg_write_power_spectra", "flg_write_azimuthal_averages",
	"EXECUTION_MODE", "HARDWARE_SELECTION", "NUMBER_THREAD_GPU", "NUMBER_THREAD_CPU", "RAM_CPU", "GRAPH_MODE", "start"
};
// fields of older versions, no longer used: ignored without a warning
const char *const s_cfg_fields_obsolete[] = { "file_times", "flg_time_file", "time_step" };

//------------------------------------------------------------------------------------------------
// directory listing and image file names (same algorithm as diffmicro's list_directory / prep_file_list,
// so that the order of the files is the same)

/*!Type (DT_DIR, DT_REG, ...) of a directory entry; stat() for DT_UNKNOWN and symbolic links (classified by their target)*/
int entry_type(const std::string &dir, const dirent *entry)
{
#ifndef _WIN32
	if (DT_UNKNOWN == entry->d_type || DT_LNK == entry->d_type)
	{
		struct stat st;
		std::string full = dir;
		if (0 < full.size() && path_sep != full[full.size() - 1]) full.push_back(path_sep);
		full += entry->d_name;
		if (0 != stat(full.c_str(), &st)) return DT_UNKNOWN;
		if (S_ISDIR(st.st_mode)) return DT_DIR;
		if (S_ISREG(st.st_mode)) return DT_REG;
		return DT_UNKNOWN;
	}
#endif
	return entry->d_type;
}

/*!sub-folders and files of path, in the order of the directory; false if the folder cannot be opened*/
bool list_directory(const std::string &path, std::vector<std::string> &list_dir, std::vector<std::string> &list_file)
{
	list_dir.clear();
	list_file.clear();
	DIR *dirp = dirent_opendir(path.c_str());
	if (NULL == dirp) return false;
	for (dirent *file = dirent_readdir(dirp); NULL != file; file = dirent_readdir(dirp))
	{
		const int type = entry_type(path, file);
		if (DT_DIR == type) list_dir.push_back(file->d_name);
		if (DT_REG == type) list_file.push_back(file->d_name);
	}
	dirent_closedir(dirp);
	return true;
}

/*!is_numeric of diffmicro's prep_string (a '.' counts as numeric)*/
bool is_numeric(const std::string &str)
{
	unsigned int i, dim, start;
	unsigned int n_point = 0;
	char c;
	dim = (unsigned int)(str.size());
	if (0 == dim) return false;
	if ('-' != str[0]) start = 0;
	else
	{
		if (1 >= dim) return false;
		start = 1;
	}
	for (i = start; i < dim; ++i)
	{
		c = str[i];
		if (((c < '0') || (c > '9')) && (c != '.')) return false;
		if (c == '.') ++n_point;
	}
	return (2 > n_point);
}

/*!split of diffmicro's prep_string: empty fields kept, out unchanged for an empty input*/
void split(char separator, std::string in, std::vector<std::string> &out)
{
	if (0 == in.size()) return;
	std::string field;
	if (in[in.size() - 1] != separator) in.push_back(separator);
	out.clear();
	for (size_t i = 0; i < in.size(); ++i)
	{
		if (in[i] != separator) field.push_back(in[i]);
		else
		{
			out.push_back(field);
			field.clear();
		}
	}
}

struct file_num
{
	std::string filename;
	unsigned int num;
};

bool comp_filenum(const file_num &f1, const file_num &f2)
{
	// same number (e.g. img_7.tif and img_7.png): by name, so that the order is always the same
	if (f1.num != f2.num) return (f1.num < f2.num);
	return (f1.filename < f2.filename);
}

} // namespace

unsigned int image_file_number(const std::string &file)
{
	// diffmicro's file_num_assign: digits (and '.') read backwards from the end of the name, from the
	// first digit found to the next other character; the first character of the name is never read
	size_t i, size;
	std::string character;
	std::string numstr;
	bool isnumeric;
	bool flg_first_number = true;

	size = file.size();
	for (i = 1; i < size; ++i)
	{
		character = file[size - i];
		isnumeric = is_numeric(character);
		if ((true == isnumeric) && (true == flg_first_number)) flg_first_number = false;
		if (true == isnumeric) numstr.push_back(character[0]);
		else if (false == flg_first_number) break;
	}
	if (0 == numstr.size()) return 0;
	std::reverse(numstr.begin(), numstr.end());
	std::stringstream in;
	unsigned int num;
	in << numstr;
	in >> num;
	return num;
}

image_file_type image_file_type_of(const std::string &name)
{
	const size_t dot = name.rfind('.');
	if ((std::string::npos == dot) || (0 == dot)) return image_file_type::none; // no extension or no name before it
	std::string ext = name.substr(dot + 1);
	for (char &c : ext) c = (char)(std::tolower((unsigned char)(c)));
	if (("tif" == ext) || ("tiff" == ext)) return image_file_type::tiff;
	if ("png" == ext) return image_file_type::png;
	return image_file_type::none;
}

bool is_image_file_name(const std::string &name)
{
	return image_file_type::none != image_file_type_of(name);
}

bool list_image_files(const std::string &folder, std::vector<std::string> &files)
{
	std::vector<std::string> list_dir, list_file_tmp;
	if (false == list_directory(folder, list_dir, list_file_tmp)) return false;
	order_image_files(folder, list_file_tmp, files, path_sep);
	return true;
}

void order_image_files(const std::string &folder, const std::vector<std::string> &names, std::vector<std::string> &files,
	char separator)
{
	std::vector<file_num> filenum;
	std::string path = folder;
	if (0 < path.size() && separator != path[path.size() - 1]) path.push_back(separator);

	files.clear();
	for (const std::string &name : names)
	{
		if (true == is_image_file_name(name))
		{
			file_num f;
			f.filename = name;
			f.num = image_file_number(name);
			filenum.push_back(f);
		}
	}
	std::sort(filenum.begin(), filenum.end(), comp_filenum);
	for (const file_num &f : filenum) files.push_back(path + f.filename);
}

std::string output_names::spectrum(std::uint64_t lag) const
{
	return spectra_prefix + std::to_string(lag) + ".mat";
}

bool make_output_names(const std::string &path_images, const std::string &path_output, output_names &out)
{
	return make_output_names(path_images, path_output, out, path_sep);
}

bool make_output_names(const std::string &path_images, const std::string &path_output, output_names &out, char separator)
{
	const char path_sep = separator;
	std::vector<std::string> path_part;
	out = output_names();
	out.folder = path_output;
	if ((0 < out.folder.size()) && (path_sep != out.folder[out.folder.size() - 1])) out.folder.push_back(path_sep);
	split(path_sep, path_images, path_part);
	if (0 == path_part.size()) return false;
	size_t filename_part = path_part.size() - 1;
	if ((0 == path_part[filename_part].size()) && (0 < filename_part)) --filename_part;
	out.base = path_part[filename_part];
	if (0 == out.base.size()) return false;

	out.spectra_prefix = out.folder + out.base + "_spectrum_";
	out.azimuthal = out.folder + out.base + "_dinamics.mat";
	out.means = out.folder + out.base + "_average.vet";
	out.time_sequence = out.folder + out.base + "_time_sequence.txt";
	out.log = out.folder + out.base + "_log.txt";
	return true;
}

//------------------------------------------------------------------------------------------------
// fields

const std::vector<std::string> &config_field_names()
{
	static const std::vector<std::string> names(std::begin(s_cfg_fields), std::end(s_cfg_fields));
	return names;
}

bool is_config_field(const std::string &name)
{
	for (const char *f : s_cfg_fields) if (name == f) return true;
	return false;
}

bool is_obsolete_field(const std::string &name)
{
	for (const char *f : s_cfg_fields_obsolete) if (name == f) return true;
	return false;
}

std::map<std::string, std::string> config_to_text(const user_config &c)
{
	auto flag = [](bool b) { return std::string(b ? "1" : "0"); };
	std::map<std::string, std::string> t;
	t["path_images"] = c.path_images;
	t["images_interval"] = std::to_string(c.first_image) + "\t" + std::to_string(c.last_image);
	t["flg_file_valid_image"] = flag(c.flg_file_valid_image);
	t["file_valid_images"] = c.file_valid_images;
	t["number_of_averages"] = std::to_string(c.number_of_averages);
	t["delay_max"] = std::to_string(c.delay_max);
	t["frequency_max"] = std::to_string(c.frequency_max);
	t["path_output"] = c.path_output;
	t["flg_write_images_average"] = flag(c.flg_write_images_average);
	t["flg_write_power_spectra"] = flag(c.flg_write_power_spectra);
	t["flg_write_azimuthal_averages"] = flag(c.flg_write_azimuthal_averages);
	t["EXECUTION_MODE"] = flag(c.execution_mode_fifo);
	t["HARDWARE_SELECTION"] = flag(c.hardware_cpu);
	t["NUMBER_THREAD_GPU"] = std::to_string(c.nthread_gpu);
	t["NUMBER_THREAD_CPU"] = std::to_string(c.nthread_cpu);
	t["RAM_CPU"] = std::to_string(c.ram_cpu);
	t["GRAPH_MODE"] = flag(c.graph_mode);
	t["start"] = flag(c.start);
	return t;
}

field_value make_field(const std::string &text, const std::string &where, int line)
{
	field_value f;
	f.text = trim(text);
	f.values = split_space(f.text);
	f.where = where;
	f.line = line;
	return f;
}

//------------------------------------------------------------------------------------------------
// document

bool config_document::read_file(const std::string &path, std::vector<message> &msgs)
{
	std::ifstream fin(path.c_str(), std::ios::in | std::ios::binary);
	if (false == fin.good())
	{
		msgs.push_back(make_message(severity::error, "error attempting to read : " + path));
		return false;
	}
	std::ostringstream text;
	text << fin.rdbuf();
	read_string(text.str(), path);
	return true;
}

void config_document::read_string(const std::string &text, const std::string &name)
{
	m_name = name;
	m_lines.clear();
	m_final_newline = (0 < text.size()) && ('\n' == text[text.size() - 1]);
	size_t b = 0;
	while (b < text.size())
	{
		size_t e = text.find('\n', b);
		if (std::string::npos == e) e = text.size();
		m_lines.push_back(text.substr(b, e - b));
		b = e + 1;
	}
	m_eol_cr = ((0 < m_lines.size()) && (0 < m_lines[0].size()) && ('\r' == m_lines[0][m_lines[0].size() - 1])) ? "\r" : "";
	if (0 == text.size()) m_final_newline = true; // an empty document gets "\n" after its first added line
}

std::string config_document::to_string() const
{
	std::string s;
	for (size_t i = 0; i < m_lines.size(); ++i)
	{
		s += m_lines[i];
		if ((i + 1 < m_lines.size()) || m_final_newline) s += "\n";
	}
	return s;
}

bool config_document::write_file(const std::string &path) const
{
	std::ofstream fout(path.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
	if (false == fout.good()) return false;
	const std::string s = to_string();
	fout.write(s.data(), (std::streamsize)(s.size()));
	fout.close();
	return !fout.fail();
}

std::string line_field_name(const std::string &line)
{
	const std::string t = trim(line);
	if ((0 == t.size()) || ('#' == t[0])) return "";
	size_t k = 0;
	while ((k < t.size()) && (false == is_space(t[k]))) ++k;
	return t.substr(0, k);
}

bool config_document::has(const std::string &field) const
{
	for (const std::string &l : m_lines) if (field == line_field_name(l)) return true;
	return false;
}

std::string config_document::get(const std::string &field) const
{
	std::string value;
	for (const std::string &l : m_lines)
	{
		if (field != line_field_name(l)) continue;
		const std::string t = trim(l);
		value = trim(t.substr(field.size()));
	}
	return value;
}

void config_document::set(const std::string &field, const std::string &value)
{
	for (size_t i = m_lines.size(); i > 0; --i)
	{
		std::string &l = m_lines[i - 1];
		if (field != line_field_name(l)) continue;
		const bool cr = (0 < l.size()) && ('\r' == l[l.size() - 1]);
		l = field + "\t" + value + (cr ? "\r" : "");
		return;
	}
	// absent: appended (a document without final line feed gets one before the new line)
	m_lines.push_back(field + "\t" + value + m_eol_cr);
	m_final_newline = true;
}

void config_document::remove(const std::string &field)
{
	std::vector<std::string> kept;
	for (const std::string &l : m_lines) if (field != line_field_name(l)) kept.push_back(l);
	m_lines.swap(kept);
}

void config_document::set_config(const user_config &cfg)
{
	const std::map<std::string, std::string> t = config_to_text(cfg);
	for (const std::string &f : config_field_names())
	{
		if (("file_valid_images" == f) && (0 == cfg.file_valid_images.size())) remove(f);
		else set(f, t.at(f));
	}
}

config_document config_document::from_config(const user_config &cfg, const std::string &name)
{
	// layout of the files written by the old configuration window
	const std::map<std::string, std::string> t = config_to_text(cfg);
	std::ostringstream s;
	s << "path_images\t" << t.at("path_images") << "\n";
	s << "images_interval\t" << t.at("images_interval") << "\n";
	s << "flg_file_valid_image\t" << t.at("flg_file_valid_image") << "\n";
	if (0 != cfg.file_valid_images.size()) s << "file_valid_images\t" << t.at("file_valid_images") << "\n";
	s << "number_of_averages\t" << t.at("number_of_averages") << "\n";
	s << "delay_max\t" << t.at("delay_max") << "\n";
	s << "frequency_max\t" << t.at("frequency_max") << "\n";
	s << "path_output\t" << t.at("path_output") << "\n";
	s << "flg_write_images_average\t" << t.at("flg_write_images_average") << "\n";
	s << "flg_write_power_spectra\t" << t.at("flg_write_power_spectra") << "\n";
	s << "flg_write_azimuthal_averages\t" << t.at("flg_write_azimuthal_averages") << "\n";
	s << "# to specify EXECUTION MODE 1 ---> FIFO , 0----> Time correlation" << "\n";
	s << "EXECUTION_MODE\t" << t.at("EXECUTION_MODE") << "\n";
	s << "# to specify EXECUTION MODE 1 ---> CPU , 0----> GPU" << "\n";
	s << "HARDWARE_SELECTION\t" << t.at("HARDWARE_SELECTION") << "\n";
	s << "NUMBER_THREAD_GPU\t" << t.at("NUMBER_THREAD_GPU") << "\n";
	s << "NUMBER_THREAD_CPU\t" << t.at("NUMBER_THREAD_CPU") << "\n";
	s << "RAM_CPU\t" << t.at("RAM_CPU") << "\n";
	s << "# to show graph 1 ---> show the graph, 0----> don't show" << "\n";
	s << "GRAPH_MODE\t" << t.at("GRAPH_MODE") << "\n";
	s << "# if (start==1) the graphical user interface will not be opened" << "\n";
	s << "start\t" << t.at("start") << "\n";
	config_document doc;
	doc.read_string(s.str(), name);
	return doc;
}

field_map parse_fields(const config_document &doc, std::vector<message> &msgs)
{
	field_map raw;
	int n_line = 0;
	for (const std::string &line : doc.lines())
	{
		++n_line;
		const std::string where = doc.name() + " line " + std::to_string(n_line);
		const std::string name = line_field_name(line);
		if (0 == name.size()) continue;
		if (false == is_config_field(name))
		{
			if (false == is_obsolete_field(name))
				msgs.push_back(make_message(severity::warning, where + " : unknown field \"" + name + "\" ignored", name, n_line));
			continue;
		}
		if (0 != raw.count(name))
			msgs.push_back(make_message(severity::warning, where + " : " + name + " repeated : the value of this line is used (" +
				raw[name].where + " ignored)", name, n_line));
		const std::string t = trim(line);
		raw[name] = make_field(t.substr(name.size()), where, n_line);
	}
	return raw;
}

bool apply_overrides(field_map &fields, const std::vector< std::pair<std::string, std::string> > &overrides,
	std::vector<message> &msgs)
{
	bool ok = true;
	for (const std::pair<std::string, std::string> &o : overrides)
	{
		if (false == is_config_field(o.first))
		{
			msgs.push_back(make_message(severity::error, "invalid --set " + o.first + "=" + o.second + " : unknown field \"" + o.first + "\"", o.first));
			ok = false;
			continue;
		}
		std::string v = o.second;
		if ("images_interval" == o.first) std::replace(v.begin(), v.end(), ',', ' '); // --set images_interval=1,100
		fields[o.first] = make_field(v, "--set " + o.first, 0);
	}
	return ok;
}

//------------------------------------------------------------------------------------------------
// validation

validation_result validate_config(const field_map &raw, const user_config &base)
{
	return validate_config(raw, base, validate_options());
}

validation_result validate_config(const field_map &raw, const user_config &base, const validate_options &options)
{
	const bool check_files = options.check_files;
	const char sep = check_files ? path_sep : options.separator;
	// image files of path_images known (listed here, or given for another computer)
	const bool files_known = check_files || (NULL != options.folder_files);
	// a valid-image file is given (read here, or only named for another computer)
	bool valid_given = false;
	validation_result r;
	user_config &v = r.values;
	std::string why;
	std::vector<std::string> list_dir, list_file_tmp;
	bool ok = true;
	v = base;

	auto field = [&](const char *name) -> const field_value*
	{
		field_map::const_iterator it = raw.find(name);
		return (raw.end() == it) ? NULL : &(it->second);
	};
	auto fail_at = [&](const std::string &msg, const char *name, const field_value *f)
	{
		r.messages.push_back(make_message(severity::error, msg, name, (NULL != f) ? f->line : 0));
		ok = false;
	};
	auto warn_at = [&](const std::string &msg, const char *name, const field_value *f)
	{
		r.messages.push_back(make_message(severity::warning, msg, name, (NULL != f) ? f->line : 0));
	};
	auto bad_value = [&](const field_value *f, const char *name, const std::string &what)
	{
		fail_at("invalid " + std::string(name) + " (" + f->where + ") : " + what, name, f);
	};
	// one whole number; dst is left unchanged if the field is absent or invalid
	auto get_whole = [&](const char *name, std::uint64_t vmin, std::uint64_t vmax, std::uint64_t &dst) -> bool
	{
		const field_value *f = field(name);
		if (NULL == f) return false;
		std::uint64_t x;
		if (1 != f->values.size())
		{
			bad_value(f, name, (0 == f->values.size()) ? std::string("missing value") : ("one value expected, found \"" + f->text + "\""));
			return false;
		}
		if (false == parse_whole(f->values[0], vmin, vmax, x, why)) { bad_value(f, name, why); return false; }
		dst = x;
		return true;
	};
	auto get_flag = [&](const char *name, bool &dst)
	{
		const field_value *f = field(name);
		if (NULL == f) return;
		if ((1 != f->values.size()) || (("0" != f->values[0]) && ("1" != f->values[0])))
		{
			bad_value(f, name, "\"" + f->text + "\" : must be 0 or 1");
			return;
		}
		dst = ("1" == f->values[0]);
	};
	const std::uint64_t int_max = (std::uint64_t)(INT_MAX);

	// the valid-image file of the base values is not used: only the one of these fields
	v.file_valid_images = "";

	//-----------------------------------------------------
	// FORM AND RANGE OF EACH VALUE
	// (absent optional fields keep the base value)
	get_flag("flg_write_images_average", v.flg_write_images_average);
	get_flag("flg_write_power_spectra", v.flg_write_power_spectra);
	get_flag("flg_write_azimuthal_averages", v.flg_write_azimuthal_averages);
	get_flag("flg_file_valid_image", v.flg_file_valid_image);
	get_flag("EXECUTION_MODE", v.execution_mode_fifo);
	get_flag("HARDWARE_SELECTION", v.hardware_cpu);
	get_flag("GRAPH_MODE", v.graph_mode);
	get_flag("start", v.start);

	get_whole("number_of_averages", 0, int_max, v.number_of_averages);
	get_whole("delay_max", 0, int_max, v.delay_max);
	get_whole("NUMBER_THREAD_GPU", 1, int_max, v.nthread_gpu);
	get_whole("NUMBER_THREAD_CPU", 1, int_max, v.nthread_cpu);
	get_whole("RAM_CPU", 1, (std::uint64_t)(1) << 62, v.ram_cpu);
	if (NULL == field("frequency_max"))
		fail_at("invalid frequency_max : missing (required, a whole number >= 1)", "frequency_max", NULL);
	else
		get_whole("frequency_max", 1, int_max, v.frequency_max);

	std::uint64_t first = 0, last = 0;
	if (const field_value *f = field("images_interval"))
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
				first = a;
				last = b;
			}
		}
	}
	else
	{
		// absent: the base values (default 0 0 = all the files)
		first = v.first_image;
		last = v.last_image;
	}

	// input folder and its image files
	std::string path; // path_images as written in the file (its last component names the output files)
	const field_value *f_in = field("path_images");
	if (NULL == f_in)
		fail_at("invalid path_images : missing (required)", "path_images", NULL);
	else if (0 == f_in->text.size())
		fail_at("invalid path_images (" + f_in->where + ") : missing or empty value", "path_images", f_in);
	else
	{
		path = f_in->text;
		v.path_images = path;
		if (false == check_files)
		{
			// another computer: the listing of that computer if given, else nothing to check here
			if (NULL != options.folder_files)
			{
				r.folder_files = *options.folder_files;
				if (0 == r.folder_files.size())
					fail_at("invalid path_images (" + f_in->where + ") : no image files (.tif .tiff .png) in " + path, "path_images", f_in);
			}
		}
		else if (false == list_image_files(path, r.folder_files))
			fail_at("invalid path_images (" + f_in->where + ") : cannot read the folder " + path, "path_images", f_in);
		else if (0 == r.folder_files.size())
			fail_at("invalid path_images (" + f_in->where + ") : no image files (.tif .tiff .png) in " + path, "path_images", f_in);
		else
		{
			// TIFF and PNG together: allowed (same size and depth checked at run time), but often a converted copy
			// left next to the originals, which would double the series
			bool tif = false, png = false;
			for (const std::string &f : r.folder_files)
			{
				const image_file_type t = image_file_type_of(f);
				tif = tif || (image_file_type::tiff == t);
				png = png || (image_file_type::png == t);
			}
			if (tif && png)
				warn_at("path_images (" + f_in->where + ") : the folder holds both TIFF and PNG files : all of them are used, ordered by "
					"the number in their name (same number: by name)", "path_images", f_in);
		}
	}

	// output folder
	const field_value *f_out = field("path_output");
	if (NULL == f_out)
		fail_at("invalid path_output : missing (required)", "path_output", NULL);
	else if (0 == f_out->text.size())
		fail_at("invalid path_output (" + f_out->where + ") : missing or empty value", "path_output", f_out);
	else
	{
		v.path_output = f_out->text;
		if (check_files && false == list_directory(v.path_output, list_dir, list_file_tmp))
			fail_at("invalid path_output (" + f_out->where + ") : cannot read the folder " + v.path_output, "path_output", f_out);
	}

	// valid-image file (read whenever the field is present, also with flg_file_valid_image 0)
	std::vector<bool> &valid = r.valid_image;
	if (const field_value *f = field("file_valid_images"))
	{
		if (0 == f->text.size())
			bad_value(f, "file_valid_images", "missing value");
		else
		{
			// one value per image file, 0 (invalid) or 1 (valid); empty lines at the end are ignored
			v.file_valid_images = f->text;
			valid_given = true;
			std::ifstream fv;
			std::istringstream fv_remote;
			std::istream *in = &fv;
			if (check_files) fv.open(v.file_valid_images.c_str(), std::ios::in);
			else if (NULL != options.valid_images_text) { fv_remote.str(*options.valid_images_text); in = &fv_remote; }
			if ((false == check_files) && (NULL == options.valid_images_text)) {} // on another computer: not read here
			else if (check_files && (false == fv.good()))
				bad_value(f, "file_valid_images", "cannot read " + v.file_valid_images);
			else
			{
				std::string vline;
				std::uint64_t n_vline = 0, n_empty = 0;
				bool flg_vok = true;
				while (std::getline(*in, vline))
				{
					++n_vline;
					const std::string tv = trim(vline);
					if (0 == tv.size()) { ++n_empty; continue; }
					if ((0 < n_empty) || (("0" != tv) && ("1" != tv)))
					{
						bad_value(f, "file_valid_images", v.file_valid_images + " line " + std::to_string((0 < n_empty) ? (n_vline - n_empty) : n_vline) +
							((0 < n_empty) ? std::string(" : empty line") : (" : \"" + tv + "\" must be 0 or 1")));
						flg_vok = false;
						break;
					}
					valid.push_back("1" == tv);
				}
				if (false == flg_vok) valid.clear();
				else if (0 == valid.size()) bad_value(f, "file_valid_images", v.file_valid_images + " is empty");
			}
		}
	}
	if ((true == v.flg_file_valid_image) && (0 == valid.size()) && (check_files || (false == valid_given)))
		fail_at("invalid flg_file_valid_image 1 : file_valid_images is missing or unreadable", "flg_file_valid_image", field("flg_file_valid_image"));

	if (false == ok) return r;

	//---------------------------------------------------------------------------------------
	// CONSISTENCY BETWEEN THE FIELDS AND DERIVED VALUES (all the values have a valid form here)
	const std::uint64_t nfiles = (std::uint64_t)(r.folder_files.size());
	if (valid_given)
	{
		// a valid-image file was given (file_valid_images). The time correlation paths use every image
		// and cannot skip the invalid ones: run in FIFO mode, which does.
		if (false == v.execution_mode_fifo)
		{
			warn_at("time correlation does not support a valid-image file (file_valid_images) : execution mode set to FIFO",
				"file_valid_images", field("file_valid_images"));
			v.execution_mode_fifo = true;
		}
		if (0 == valid.size()) valid.assign(nfiles, true); // not read (another computer): flags unknown
		else if (files_known && (nfiles != valid.size()))
		{
			const std::string msg = "invalid file_valid_images : " + std::to_string(valid.size()) +
				" values for " + std::to_string(nfiles) + " image files";
			valid.clear();
			fail_at(msg, "file_valid_images", field("file_valid_images"));
			return r;
		}
	}
	else
	{
		valid.assign(nfiles, true);
	}

	// images interval (0 = first / last file)
	if (false == files_known)
	{
		// number of files unknown (another computer): only first < last when both are given
		const field_value *f = field("images_interval");
		const std::string where = (NULL != f) ? (" (" + f->where + ")") : std::string("");
		if ((0 != first) && (0 != last) && (first >= last))
		{
			fail_at("invalid images_interval" + where + " : first image (" + std::to_string(first) + ") must be smaller than the last one (" +
				std::to_string(last) + ") : at least two images are needed", "images_interval", f);
			return r;
		}
		v.first_image = first;
		v.last_image = last;
	}
	else
	{
		const field_value *f = field("images_interval");
		const std::string where = (NULL != f) ? (" (" + f->where + ")") : std::string("");
		if (first > nfiles)
		{
			fail_at("invalid images_interval" + where + " : first image " + std::to_string(first) + " is beyond the " +
				std::to_string(nfiles) + " image files of path_images", "images_interval", f);
			return r;
		}
		if (last > nfiles)
		{
			warn_at("images_interval" + where + " : last image " + std::to_string(last) + " is beyond the " + std::to_string(nfiles) +
				" image files of path_images : set to " + std::to_string(nfiles), "images_interval", f);
			last = nfiles;
		}
		if (0 == first) first = 1;
		if (0 == last) last = nfiles;
		if (first >= last)
		{
			fail_at("invalid images_interval" + where + " : first image (" + std::to_string(first) + ") must be smaller than the last one (" +
				std::to_string(last) + ") : at least two images are needed", "images_interval", f);
			return r;
		}
		v.first_image = first;
		v.last_image = last;
	}

	// paths and file names
	r.path_images = path;
	if (sep != r.path_images[r.path_images.size() - 1]) r.path_images.push_back(sep);
	if (false == make_output_names(path, v.path_output, r.outputs, sep))
	{
		fail_at("invalid path_images (" + f_in->where + ") : the folder name is needed to name the output files (" + path + ")", "path_images", f_in);
		r.outputs = output_names();
		return r;
	}
	if (false == files_known)
	{
		// derived values need the number of images: left as given (0 = all the images)
		r.ok = true;
		return r;
	}

	// the images of the run
	r.image_files.assign(r.folder_files.begin() + (first - 1), r.folder_files.begin() + last);

	// force consistency of averages parameters, on the images selected by images_interval
	const std::uint64_t n_images = (std::uint64_t)(r.image_files.size());
	// 0 = all the images of the interval (FIFO: no limit on the averages of each delay)
	if (0 == v.number_of_averages) v.number_of_averages = n_images;
	if (0 == v.delay_max) v.delay_max = n_images;
	// time correlation always averages all the image pairs of each delay: it ignores number_of_averages.
	// Any other value is replaced, so that the value used is the one printed and logged
	if ((false == v.execution_mode_fifo) && (n_images != v.number_of_averages))
	{
		warn_at("time correlation uses all image pairs : number_of_averages set to " + std::to_string(n_images),
			"number_of_averages", field("number_of_averages"));
		v.number_of_averages = n_images;
	}

	r.ok = true;
	return r;
}

void spectra_lag_range(const validation_result &r, std::uint64_t &first_lag, std::uint64_t &last_lag)
{
	spectra_lag_range(r.values.execution_mode_fifo, r.values.delay_max, (std::uint64_t)(r.image_files.size()), first_lag, last_lag);
}

void spectra_lag_range(bool execution_mode_fifo, std::uint64_t delay_max, std::uint64_t n, std::uint64_t &first_lag, std::uint64_t &last_lag)
{
	if (execution_mode_fifo)
	{
		first_lag = 1;
		last_lag = std::min(delay_max, n - 1);
	}
	else
	{
		first_lag = 0;
		last_lag = n - 1;
	}
}

validation_result check_config_file(const std::string &path,
	const std::vector< std::pair<std::string, std::string> > &overrides, const user_config &base)
{
	std::vector<message> msgs;
	config_document doc;
	if (false == doc.read_file(path, msgs))
	{
		validation_result r;
		r.values = base;
		r.messages = msgs;
		return r;
	}
	field_map fields = parse_fields(doc, msgs);
	const bool ok_overrides = apply_overrides(fields, overrides, msgs);
	validation_result r = validate_config(fields, base);
	r.messages.insert(r.messages.begin(), msgs.begin(), msgs.end());
	r.ok = r.ok && ok_overrides;
	return r;
}

} // namespace dmf
