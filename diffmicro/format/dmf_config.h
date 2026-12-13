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
\file dmf_config.h
diffmicro_format: the configuration file of diffmicro (user.txt).

Plain C++17, no CUDA / FFTW / OpenCV: used by the diffmicro program and by programs that prepare configurations or
read results (the Qt GUI). The validation here is the only implementation of the rules: diffmicro --check, the runs
and the GUIs give the same messages.

The file is a list of lines "field<TAB>value" (spaces are also accepted as separator); empty lines and lines starting
with '#' are comments. Unknown fields are reported as warnings and ignored; a repeated field: the last one is used
(warning). Rules of the values: see validate_config().

Typical use:
\code
dmf::config_document doc;
std::vector<dmf::message> msgs;
if (doc.read_file("user.txt", msgs))
{
	dmf::field_map fields = dmf::parse_fields(doc, msgs);     // warnings: unknown / repeated fields
	dmf::validation_result r = dmf::validate_config(fields);  // errors and warnings, typed values, derived values
	r.messages.insert(r.messages.begin(), msgs.begin(), msgs.end());
}
doc.set("delay_max", "500");                                     // edit, keeping comments and unknown fields
doc.write_file("user.txt");
\endcode
*/

#ifndef _DIFFMICRO_FORMAT_CONFIG_H_
#define _DIFFMICRO_FORMAT_CONFIG_H_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace dmf {

/*!Directory separator of the host operating system (the program appends it to path_images / path_output).*/
#ifdef _WIN32
const char path_sep = '\\';
#else
const char path_sep = '/';
#endif

//------------------------------------------------------------------------------------------------
// messages

enum class severity { error, warning };

/*!A problem found while reading or validating a configuration.
text is the message without the "warning : " prefix (see message_text()).*/
struct message
{
	severity level = severity::error;
	std::string text;
	/*!field concerned ("" if none, e.g. an unreadable file)*/
	std::string field;
	/*!line of the field in the file, 0 if unknown (absent field, --set override, derived value)*/
	int line = 0;
};

/*!The message as diffmicro prints it on the standard error: errors as they are, warnings with "warning : " in front.*/
std::string message_text(const message &m);
/*!true if msgs contains an error*/
bool has_error(const std::vector<message> &msgs);

//------------------------------------------------------------------------------------------------
// fields

/*!The fields of user.txt, in the order diffmicro writes them.*/
const std::vector<std::string> &config_field_names();
/*!true for the fields of config_field_names()*/
bool is_config_field(const std::string &name);
/*!Fields of older versions (file_times, flg_time_file, time_step): ignored without a warning.*/
bool is_obsolete_field(const std::string &name);

/*!Typed values of all the fields of user.txt. The initial values are the defaults of diffmicro, used for absent
optional fields. Whole numbers are unsigned 64 bit (the program's INDEX).*/
struct user_config
{
	/*!path_images: folder of the images (required). Its last component names the output files.*/
	std::string path_images;
	/*!images_interval first last: positions (1-based) of the first and last image files; 0 = first / last file*/
	std::uint64_t first_image = 0;
	std::uint64_t last_image = 0;
	/*!flg_file_valid_image: 1 = use file_valid_images*/
	bool flg_file_valid_image = false;
	/*!file_valid_images: one line 0 / 1 per image file of the folder*/
	std::string file_valid_images;
	/*!number_of_averages (0 = all images of the interval; time correlation: always all)*/
	std::uint64_t number_of_averages = 0;
	/*!delay_max (0 = all images of the interval)*/
	std::uint64_t delay_max = 0;
	/*!frequency_max (required, >= 1)*/
	std::uint64_t frequency_max = 0;
	/*!path_output: existing folder of the output files (required)*/
	std::string path_output;
	/*!flg_write_images_average: write <name>_average.vet*/
	bool flg_write_images_average = true;
	/*!flg_write_power_spectra: write <name>_spectrum_<lag>.mat*/
	bool flg_write_power_spectra = false;
	/*!flg_write_azimuthal_averages: write <name>_dinamics.mat*/
	bool flg_write_azimuthal_averages = true;
	/*!EXECUTION_MODE: 1 (true) = FIFO, 0 = time correlation*/
	bool execution_mode_fifo = true;
	/*!HARDWARE_SELECTION: 1 (true) = CPU, 0 = GPU*/
	bool hardware_cpu = false;
	/*!NUMBER_THREAD_GPU (>= 1)*/
	std::uint64_t nthread_gpu = 1024;
	/*!NUMBER_THREAD_CPU (>= 1)*/
	std::uint64_t nthread_cpu = 8;
	/*!RAM_CPU: bytes of memory for the CPU paths (>= 1)*/
	std::uint64_t ram_cpu = (std::uint64_t)(1) << 27;
	/*!GRAPH_MODE: 1 = windows with graphs during the run (old OpenCV GUI)*/
	bool graph_mode = false;
	/*!start: 1 = run, 0 = open the old configuration window*/
	bool start = false;
};

/*!The value of each field as text, in the form diffmicro writes it ("1"/"0" for flags, "first<TAB>last" for
images_interval). Paths are written as they are.*/
std::map<std::string, std::string> config_to_text(const user_config &cfg);

/*!One field as read: text after the field name (trimmed), the values split at white space, and where it was found.*/
struct field_value
{
	/*!everything after the field name, without the white space around it (paths may contain spaces)*/
	std::string text;
	/*!text split at white space*/
	std::vector<std::string> values;
	/*!"<file> line <n>" or "--set <field>", used in the messages*/
	std::string where;
	/*!line number in the file (1-based), 0 for overrides*/
	int line = 0;
};

/*!The fields of a configuration (last occurrence of each known field), by name.*/
typedef std::map<std::string, field_value> field_map;

/*!Builds a field from its text (trim, split) as the file reader does.*/
field_value make_field(const std::string &text, const std::string &where, int line = 0);

//------------------------------------------------------------------------------------------------
// the file

/*!The lines of a configuration file. Reading and writing back an unchanged document gives the same bytes;
set() / remove() change only the line of the field concerned, so comments, unknown fields and the order of the
lines are kept.*/
class config_document
{
public:
	config_document() {}

	/*!Reads a file. On failure (file cannot be opened) adds the error "error attempting to read : <path>" to msgs
	and returns false. The document's name (used in the messages: "<name> line <n>") is the path.*/
	bool read_file(const std::string &path, std::vector<message> &msgs);
	/*!Uses text as the content of the file; name is used in the messages.*/
	void read_string(const std::string &text, const std::string &name);

	/*!Writes the document. Returns false if the file cannot be written.*/
	bool write_file(const std::string &path) const;
	/*!The content of the file.*/
	std::string to_string() const;

	/*!A new document with all the fields of cfg in the layout of diffmicro (field order of config_field_names(),
	the comments that the old configuration window writes). file_valid_images is left out when empty.*/
	static config_document from_config(const user_config &cfg, const std::string &name = "user.txt");

	/*!true if the field is present (a known or unknown field name)*/
	bool has(const std::string &field) const;
	/*!Text of the last occurrence of the field ("" if absent), as field_value::text.*/
	std::string get(const std::string &field) const;
	/*!Sets the value of the field: the line of its last occurrence becomes "field<TAB>value" (the line end of the
	file is kept); earlier occurrences are left as they are. An absent field is appended at the end.*/
	void set(const std::string &field, const std::string &value);
	/*!Removes every line of the field.*/
	void remove(const std::string &field);
	/*!Sets every field of cfg (config_to_text). file_valid_images is removed when empty.*/
	void set_config(const user_config &cfg);

	/*!Lines of the file, without the line feed ('\r' of CR LF files is kept)*/
	const std::vector<std::string> &lines() const { return m_lines; }
	/*!Name used in the messages (the path for read_file)*/
	const std::string &name() const { return m_name; }
	void set_name(const std::string &name) { m_name = name; }

private:
	std::vector<std::string> m_lines;
	std::string m_name;
	/*!true if the text ended with a line feed*/
	bool m_final_newline = true;
	/*!"\r\n" if the first line ended with CR LF, "\n" otherwise (used for added lines)*/
	std::string m_eol_cr;
};

/*!Name of the field of a line ("" for empty and comment lines).*/
std::string line_field_name(const std::string &line);

/*!The known fields of the document (last occurrence of each), with where = "<name> line <n>".
Warnings for unknown fields and repeated fields are appended to msgs, in line order.*/
field_map parse_fields(const config_document &doc, std::vector<message> &msgs);

/*!Applies command-line overrides (diffmicro --set field=value): each replaces the field with where = "--set <field>".
For images_interval a ',' separates the two values ("1,100"). An unknown field is an error
("invalid --set f=v : unknown field \"f\""), appended to msgs; returns false if there was any.*/
bool apply_overrides(field_map &fields, const std::vector< std::pair<std::string, std::string> > &overrides,
	std::vector<message> &msgs);

//------------------------------------------------------------------------------------------------
// image files and output names

/*!Input image files: TIFF (.tif, .tiff) and PNG (.png), extension case-insensitive, with at least one character
before the extension. diffmicro reads them with OpenCV and accepts only 8 and 16-bit unsigned grayscale images
(colour, palette, grey + alpha, signed, 32-bit and floating-point images end the run with an error naming the file).
JPEG is not accepted (lossy), nor any other format. TIFF and PNG files may be mixed in a folder (validate_config
warns): every image must have the size and depth of the first one.*/
enum class image_file_type { none, tiff, png };
/*!Type of an image file from its name (the path may include folders).*/
image_file_type image_file_type_of(const std::string &name);
/*!true for the names list_image_files keeps.*/
bool is_image_file_name(const std::string &name);

/*!Image files of a folder, as diffmicro uses them: regular files for which is_image_file_name is true, sorted by
the last number in the name (image_file_number), files with the same number by name, each prefixed with folder
(a path_sep is added if missing). Returns false if the folder cannot be read.*/
bool list_image_files(const std::string &folder, std::vector<std::string> &files);
/*!The same selection and order from a list of file names (no folder read: e.g. names listed on another
computer): keeps the image file names, sorts them as list_image_files and prefixes each with folder
(separator added if missing).*/
void order_image_files(const std::string &folder, const std::vector<std::string> &names, std::vector<std::string> &files,
	char separator = path_sep);

/*!Number used to sort an image file name (the last digits in the name, see list_image_files).*/
unsigned int image_file_number(const std::string &filename);

/*!Names of the output files of a configuration.*/
struct output_names
{
	/*!path_output with a final path_sep*/
	std::string folder;
	/*!last component of path_images*/
	std::string base;
	/*!spectra: spectra_prefix + lag + ".mat" (<folder><base>_spectrum_<lag>.mat)*/
	std::string spectra_prefix;
	/*!<folder><base>_dinamics.mat: azimuthal averages*/
	std::string azimuthal;
	/*!<folder><base>_average.vet: image means*/
	std::string means;
	/*!<folder><base>_time_sequence.txt*/
	std::string time_sequence;
	/*!<folder><base>_log.txt*/
	std::string log;

	/*!spectra_prefix + lag + ".mat"*/
	std::string spectrum(std::uint64_t lag) const;
};

/*!Output names from path_images (as written in the file) and path_output. Returns false if path_images has no
folder name (e.g. "/"): the name of the output files cannot be built.*/
bool make_output_names(const std::string &path_images, const std::string &path_output, output_names &out);
/*!Same with another path separator (paths of another computer).*/
bool make_output_names(const std::string &path_images, const std::string &path_output, output_names &out, char separator);

//------------------------------------------------------------------------------------------------
// validation

/*!Result of validate_config.*/
struct validation_result
{
	/*!false if there is an error (the run must not start)*/
	bool ok = false;
	/*!errors and warnings in the order diffmicro prints them*/
	std::vector<message> messages;

	/*!The values: those of the file over the base values. After a successful validation the effective ones:
	first_image / last_image of the interval (1-based, clamped), number_of_averages and delay_max (0 replaced by the
	number of images, time correlation: number_of_averages = number of images), execution_mode_fifo (true if a
	valid-image file is given). On failure: the values read up to the error.*/
	user_config values;

	/*!image files of path_images, sorted (before the images_interval crop)*/
	std::vector<std::string> folder_files;
	/*!the images of the run: folder_files[first_image-1 .. last_image-1] (valid result only)*/
	std::vector<std::string> image_files;
	/*!one flag per file of folder_files: the valid-image file, or all true without it (valid result only);
	not cropped to images_interval (as in diffmicro)*/
	std::vector<bool> valid_image;
	/*!path_images with a final path_sep (valid result only)*/
	std::string path_images;
	/*!output file names (valid result only)*/
	output_names outputs;
};

/*!The validation of a configuration: form and range of every value, existence of the folders and files,
consistency between the fields, then the derived values (image list cropped to images_interval,
number_of_averages, delay_max, output names). base: values of the absent optional fields.

Rules (every violation is an error naming the field and the line; the run does not start):
  path_images                    required; folder that can be read and contains image files (.tif .tiff .png, any case)
  path_output                    required; existing folder
  images_interval  first last    whole numbers >= 0 (0 = first / last file); first <= number of files;
                                 last > number of files is reduced to it (warning); first < last
  number_of_averages, delay_max  whole numbers >= 0 (0 = all the images of the interval)
  frequency_max                  required; whole number >= 1
  NUMBER_THREAD_GPU / _CPU       whole numbers >= 1 (<= INT_MAX)
  RAM_CPU                        whole number >= 1 (bytes, <= 2^62)
  flg_write_images_average, flg_write_power_spectra, flg_write_azimuthal_averages, flg_file_valid_image,
  EXECUTION_MODE, HARDWARE_SELECTION, GRAPH_MODE, start      0 or 1
  file_valid_images              file of 0/1 values, one line per image file (empty lines at the end ignored);
                                 flg_file_valid_image 1 requires it
Whole numbers are written with digits only (an optional leading '+', at most INT_MAX unless stated): "abc", "12x",
"1.5" and negative values are errors.
Warnings: time correlation with a valid-image file (switched to FIFO); last image beyond the files (reduced);
time correlation with number_of_averages != number of images (replaced).*/
validation_result validate_config(const field_map &fields, const user_config &base = user_config());

/*!Options of validate_config for a configuration whose paths are on another computer (remote run).*/
struct validate_options
{
	/*!false: path_images, path_output and file_valid_images are checked as text only (present, not empty): no folder
	is listed, the valid-image file is not read (its presence still switches time correlation to FIFO, with the
	warning). Rules that need the number of image files (images_interval against the files, derived values,
	file_valid_images count) are skipped unless folder_files is given. The program's own check on that computer
	(diffmicro --check) remains the reference.*/
	bool check_files = true;
	/*!with check_files false: the image files of path_images if they are known (listed on that computer; full
	paths in diffmicro's order, see order_image_files), else NULL*/
	const std::vector<std::string> *folder_files = NULL;
	/*!with check_files false: the content of file_valid_images read on that computer (e.g. over ssh), checked and
	used as a local file would be (same messages); NULL: not read*/
	const std::string *valid_images_text = NULL;
	/*!separator of the paths (output names, path_images with a final separator): '/' for a POSIX remote computer*/
	char separator = path_sep;
};
validation_result validate_config(const field_map &fields, const user_config &base, const validate_options &options);

/*!Lags of the spectrum files of a valid configuration: FIFO 1 .. min(delay_max, N-1), time correlation 0 .. N-1
(N = number of images).*/
void spectra_lag_range(const validation_result &r, std::uint64_t &first_lag, std::uint64_t &last_lag);
/*!Same from the effective values: execution mode, delay_max, number of images n_images (>= 2).*/
void spectra_lag_range(bool execution_mode_fifo, std::uint64_t delay_max, std::uint64_t n_images,
	std::uint64_t &first_lag, std::uint64_t &last_lag);

/*!Reads, parses and validates a file in one call, with command-line style overrides. The messages of all the steps,
in order, are in the result.*/
validation_result check_config_file(const std::string &path,
	const std::vector< std::pair<std::string, std::string> > &overrides = std::vector< std::pair<std::string, std::string> >(),
	const user_config &base = user_config());

} // namespace dmf

#endif
