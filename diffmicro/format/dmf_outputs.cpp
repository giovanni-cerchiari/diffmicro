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

// diffmicro_format: readers of the output files (see dmf_outputs.h for the formats).

#include "dmf_outputs.h"

#include <cstring>
#include <fstream>
#include <sstream>

namespace dmf {

namespace {

bool read_all(const std::string &path, std::string &bytes, std::string &error)
{
	std::ifstream fin(path.c_str(), std::ios::in | std::ios::binary);
	if (false == fin.good())
	{
		error = "cannot open " + path;
		return false;
	}
	std::ostringstream s;
	s << fin.rdbuf();
	bytes = s.str();
	return true;
}

std::uint16_t get_u16(const std::string &b, size_t pos)
{
	std::uint16_t v;
	std::memcpy(&v, b.data() + pos, sizeof(v));
	return v;
}

void get_values(const std::string &b, size_t pos, unsigned int elem, std::uint64_t n, std::vector<double> &out)
{
	out.resize(n);
	const char *p = b.data() + pos;
	if (8 == elem)
		std::memcpy(out.data(), p, n * sizeof(double));
	else
		for (std::uint64_t i = 0; i < n; ++i)
		{
			float f;
			std::memcpy(&f, p + i * sizeof(float), sizeof(float));
			out[i] = (double)(f);
		}
}

std::vector<std::string> split_tabs(const std::string &s)
{
	std::vector<std::string> out;
	size_t b = 0;
	while (true)
	{
		const size_t e = s.find('\t', b);
		out.push_back(s.substr(b, (std::string::npos == e) ? std::string::npos : e - b));
		if (std::string::npos == e) break;
		b = e + 1;
	}
	return out;
}

std::string strip_cr(std::string s)
{
	if ((0 < s.size()) && ('\r' == s[s.size() - 1])) s.pop_back();
	return s;
}

} // namespace

bool read_mat_file(const std::string &path, matrix &m, std::string &error)
{
	std::string b;
	m = matrix();
	if (false == read_all(path, b, error)) return false;
	if (b.size() < 6)
	{
		error = path + " : incomplete header (" + std::to_string(b.size()) + " bytes)";
		return false;
	}
	const unsigned int elem = get_u16(b, 0);
	if ((8 != elem) && (4 != elem))
	{
		error = path + " : element size " + std::to_string(elem) + " (expected 8 or 4) : not a diffmicro .mat file";
		return false;
	}
	std::uint64_t rows = get_u16(b, 2);
	const std::uint64_t cols = get_u16(b, 4);
	const std::uint64_t data_bytes = (std::uint64_t)(b.size()) - 6;
	if (0 != data_bytes % elem)
	{
		error = path + " : data size " + std::to_string(data_bytes) + " bytes is not a multiple of the element size " + std::to_string(elem);
		return false;
	}
	const std::uint64_t n = data_bytes / elem;
	if (n != rows * cols)
	{
		// dimensions are uint16: more than 65535 rows are written modulo 65536
		if ((0 < cols) && (0 == n % cols) && ((n / cols) % 65536 == rows) && (n / cols > 65535))
		{
			rows = n / cols;
			m.dims_from_file_size = true;
		}
		else
		{
			error = path + " : " + std::to_string(n) + " values, the header says " + std::to_string(rows) + " x " + std::to_string(cols);
			return false;
		}
	}
	m.elem_size = elem;
	m.rows = rows;
	m.cols = cols;
	get_values(b, 6, elem, n, m.data);
	return true;
}

bool read_vet_file(const std::string &path, std::vector<double> &values, std::string &error,
	unsigned int *elem_size, bool *dims_from_file_size)
{
	std::string b;
	values.clear();
	if (NULL != dims_from_file_size) *dims_from_file_size = false;
	if (false == read_all(path, b, error)) return false;
	if (b.size() < 4)
	{
		error = path + " : incomplete header (" + std::to_string(b.size()) + " bytes)";
		return false;
	}
	const unsigned int elem = get_u16(b, 0);
	if ((8 != elem) && (4 != elem))
	{
		error = path + " : element size " + std::to_string(elem) + " (expected 8 or 4) : not a diffmicro .vet file";
		return false;
	}
	const std::uint64_t dim = get_u16(b, 2);
	const std::uint64_t data_bytes = (std::uint64_t)(b.size()) - 4;
	if (0 != data_bytes % elem)
	{
		error = path + " : data size " + std::to_string(data_bytes) + " bytes is not a multiple of the element size " + std::to_string(elem);
		return false;
	}
	const std::uint64_t n = data_bytes / elem;
	if (n != dim)
	{
		if ((n > 65535) && (n % 65536 == dim))
		{
			if (NULL != dims_from_file_size) *dims_from_file_size = true;
		}
		else
		{
			error = path + " : " + std::to_string(n) + " values, the header says " + std::to_string(dim);
			return false;
		}
	}
	if (NULL != elem_size) *elem_size = elem;
	get_values(b, 4, elem, n, values);
	return true;
}

bool read_time_sequence_file(const std::string &path, std::vector<time_sequence_entry> &entries, std::string &error)
{
	entries.clear();
	std::ifstream fin(path.c_str(), std::ios::in | std::ios::binary);
	if (false == fin.good())
	{
		error = "cannot open " + path;
		return false;
	}
	std::string line;
	int n_line = 0;
	while (std::getline(fin, line))
	{
		++n_line;
		line = strip_cr(line);
		if (0 == line.size()) continue;
		const std::vector<std::string> f = split_tabs(line);
		time_sequence_entry e;
		bool ok = (2 <= f.size()) && (f.size() <= 3) && (0 < f[0].size()) && (std::string::npos == f[0].find_first_not_of("0123456789"));
		if (ok) e.index = std::stoull(f[0]);
		if (ok && (3 == f.size()))
		{
			ok = ("0" == f[1]) || ("1" == f[1]);
			e.valid = ("1" == f[1]) ? 1 : 0;
		}
		if (false == ok)
		{
			error = path + " line " + std::to_string(n_line) + " : expected \"<index>\\t[<valid>\\t]<file>\"";
			entries.clear();
			return false;
		}
		e.image_file = f[f.size() - 1];
		entries.push_back(e);
	}
	return true;
}

bool read_log_file(const std::string &path, std::vector<log_entry> &entries, std::string &error)
{
	entries.clear();
	std::ifstream fin(path.c_str(), std::ios::in | std::ios::binary);
	if (false == fin.good())
	{
		error = "cannot open " + path;
		return false;
	}
	std::string line;
	while (std::getline(fin, line))
	{
		line = strip_cr(line);
		log_entry e;
		const size_t kt = line.find(":\t");
		const size_t ks = line.find(" : ");
		if (std::string::npos != kt)
		{
			e.key = line.substr(0, kt);
			e.values = split_tabs(line.substr(kt + 2));
		}
		else if (std::string::npos != ks)
		{
			e.key = line.substr(0, ks);
			e.values.push_back(line.substr(ks + 3));
		}
		else continue; // empty line or section title
		entries.push_back(e);
	}
	return true;
}

std::string log_value(const std::vector<log_entry> &entries, const std::string &key)
{
	for (const log_entry &e : entries)
		if ((key == e.key) && (0 < e.values.size())) return e.values[0];
	return "";
}

} // namespace dmf
