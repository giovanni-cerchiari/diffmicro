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
\file dmf_outputs.h
diffmicro_format: readers of the output files of diffmicro (plain C++17).

Output files of a run (names: output_names in dmf_config.h; <out> = path_output, <name> = last folder of path_images).
All binary files are written by write_mat_to_file / write_vet_to_file (diffmicro_io.h) in the byte order of the machine
(little endian on x86 / ARM), without padding:

  .mat (matrix)   uint16 elem_size   size in bytes of one element: 8 (double; every file of the current program) or 4 (float)
                  uint16 dimy        rows
                  uint16 dimx        columns
                  dimy * dimx elements, row major (element (i, j) at index i * dimx + j)
  .vet (vector)   uint16 elem_size
                  uint16 dim
                  dim elements

  <out><name>_spectrum_<lag>.mat   power spectrum (structure function in Fourier space) of one lag, written with
                                   flg_write_power_spectra 1: dimy/2 rows x dimx columns of the image size, the half plane
                                   of the 2-D spectrum as computed (FIFO: lags 1 .. min(delay_max, N-1); time correlation:
                                   lags 0 .. N-1, N = number of images)
  <out><name>_dinamics.mat         azimuthal averages (flg_write_azimuthal_averages 1, square images only): N rows (row m =
                                   lag m, m = 0 .. N-1) x dimr columns (radial bins of the wavevector modulus, dimr from
                                   frequency_max). Column k: average over the 2-D spectrum where the modulus of the
                                   wavevector in FFT index units, |(kx, ky)|, lies in [k - 1/2, k + 1/2) (each pixel
                                   shared between neighbouring rings by sub-pixel areas, cpp-routine/angular_integ.h).
                                   In physical units, for an image side of S pixels (image_size of the log), camera
                                   pixel size p and magnification M: q_k = 2 pi k M / (S p) (a pattern of period S/k
                                   pixels has its peak in column k). Files written by versions before the fix of
                                   rad_to_ind_w (December 2026) used only the diagonal sub-pixels of each pixel (slightly
                                   different ring weights): their _dinamics.mat differ slightly; spectra are unchanged.
  <out><name>_average.vet          image means (flg_write_images_average 1): N values, one per image of the run. Value =
                                   DC term of the scaled image FFT = sum / (sqrt(Npix) * 65536) = sqrt(Npix) * <I> / 65536
                                   (the "DC" convention), 1 for a null image
  <out><name>_time_sequence.txt    one line per image: "<index>\t[<valid 0/1>\t]<image file>" (index from 0; the valid flag
                                   column is present only when the run uses every image file of path_images: the flags
                                   are kept per file of the folder, not per image of images_interval)
  <out><name>_log.txt              text, "key:\tvalue[\tvalue]" lines (timings, sizes) between section titles

LIMIT: the dimensions are stored as uint16. A dimension above 65535 is written modulo 65536 (diffmicro does not check):
e.g. a run of 70000 images writes dim = 4464 in _average.vet and _dinamics.mat. The readers below detect it from the
file size: for a .vet the length is taken from the file size; for a .mat the number of rows is recovered from the
file size when the columns are right (dims_from_file_size is then true). Spectra (dimy/2 x dimx) of images larger than
65535 pixels per side cannot be recovered and are reported as an error.
Files under construction have the suffix ".part" (renamed at the end of a successful run): they are not complete.
*/

#ifndef _DIFFMICRO_FORMAT_OUTPUTS_H_
#define _DIFFMICRO_FORMAT_OUTPUTS_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dmf {

/*!A matrix read from a .mat file, converted to double.*/
struct matrix
{
	/*!element size in the file: 8 (double) or 4 (float)*/
	unsigned int elem_size = 8;
	/*!rows (dimy) and columns (dimx)*/
	std::uint64_t rows = 0;
	std::uint64_t cols = 0;
	/*!row major, rows * cols values*/
	std::vector<double> data;
	/*!true if the header dimensions did not match the file (uint16 overflow) and the rows were taken from the file size*/
	bool dims_from_file_size = false;

	double at(std::uint64_t row, std::uint64_t col) const { return data[row * cols + col]; }
};

/*!Reads a .mat file (spectra, _dinamics.mat). On failure returns false and sets error (file missing, header
incomplete, element size not 4 / 8, data shorter or longer than the header says and not explained by the uint16 limit).*/
bool read_mat_file(const std::string &path, matrix &m, std::string &error);

/*!Reads a .vet file (_average.vet) into values (converted to double). elem_size: 8 or 4. dims_from_file_size: see matrix.*/
bool read_vet_file(const std::string &path, std::vector<double> &values, std::string &error,
	unsigned int *elem_size = nullptr, bool *dims_from_file_size = nullptr);

/*!One line of _time_sequence.txt*/
struct time_sequence_entry
{
	std::uint64_t index = 0;
	/*!-1 if the file has no valid-image column, otherwise 0 or 1*/
	int valid = -1;
	std::string image_file;
};

/*!Reads _time_sequence.txt. Returns false on an unreadable file or a malformed line (error names the line).*/
bool read_time_sequence_file(const std::string &path, std::vector<time_sequence_entry> &entries, std::string &error);

/*!One "key:\tvalue..." line of _log.txt (values split at tabs; the "device : <name>" line gives key "device").*/
struct log_entry
{
	std::string key;
	std::vector<std::string> values;
};

/*!Reads _log.txt: the key / value lines in file order (section titles and empty lines are skipped).*/
bool read_log_file(const std::string &path, std::vector<log_entry> &entries, std::string &error);

/*!Value of a key of the log ("" if absent): first value of the first entry with that key.*/
std::string log_value(const std::vector<log_entry> &entries, const std::string &key);

} // namespace dmf

#endif
