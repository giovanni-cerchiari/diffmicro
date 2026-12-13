/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 8/2011
update: 1/2015
*/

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

/*!
This functions are written for diffmicro.exe application.
*/


#ifndef _DIFF_MICRO_IO_H_
#define _DIFF_MICRO_IO_H_

#include "dir.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <vector>
#include <list>
#include <string>
#include <map>
#include <utility>
#include <sstream>
#include <cstdio>
#include "global_define.h"
#include "prep_string.h"
#include "diffmicro_display.h"
#include "diffmicro_progress.h"
#include "format/dmf_config.h"

/*!Enumerator that defines the possibile mode of execution according to different algorithms*/
enum ui_execution_mode_enum
{
	/*!FIFO mode is called in the article WITHOUT_FT algorithm.*/
	DIFFMICRO_MODE_FIFO = 0,
	/*!TIMECORRELATION mode is called in the article WITH_FT algorithm.*/
	DIFFMICRO_MODE_TIMECORRELATION = 1
};



/*Image file list, sorting of the file names and output file names: dmf::list_image_files and dmf::make_output_names
(format library, dmf_config.h).*/



/*!
This class is written for diffmicro application.
This class stores all the user preferences about the execution of the program.
*/
class diffmicro_user_interface
{
	public:
		/*!constructor*/
		diffmicro_user_interface();
		/*!destructor*/
		~diffmicro_user_interface();

		bool flg_start;

		/*!index position in the  directory of the first file to be processed*/
		INDEX first_image;
		/*!index position in the  directory of the last file to be processed*/
		INDEX last_image;
		/*!number of maxium averages to calculate a power spectrum*/
		INDEX n_pw_averages;
		/*!maxium temporal delay that must be consider*/
		INDEX dist_max;
		/*!maximum frequency to save for each power spectra*/
		INDEX frequency_max;
		/*!quantization time step. It must fit the minimum time difference between to images so that round(min/time_step)>0*/
		MY_REAL time_step;

		/*!output flag: if ==true write on file the azimuthal averages*/
		bool flg_write_azimuthal_avg;
		/*!output flag: if ==true write on file all the averaged power spectrum*/
		bool flg_write_power_spectra;
		/*!output flag: if ==true write on file the per-image mean value: DC term of the scaled image FFT, sum/(sqrt(Npix)*65536) = sqrt(Npix)*<I>/65536, 1 for a null image (see image_to_dev_cpu)*/
		bool flg_write_images_avg;
		
		/*!Execution flag. See ui_execution_mode_enum for further details.*/
		bool flg_execution_mode;
		/*!Flag that indicates if display of the output should be made.*/
		bool flg_graph_mode;
		/*!Flag that indicates the hardware platform of execution of the algorithm.*/
		bool flg_hardware_selection;

		/*! flag. Does the user provide a file with the times?*/
		bool flg_time_file;
		/*! flag. Does the user provide a file indicating the valid images?*/
		bool flg_valid_image_file;

		/*!execution mode. Use ui_execution_mode_enum to assign meaningful values*/
		int execution_mode;

		/*!output path*/
		std::string path_power_spectra;
		/*!path and generic root name for power spectrum output*/
		std::string power_spectra_filename;
		/*!path and file name for azimuthal averages output*/
		std::string azimuthal_avg_filename;
		/*!path and file name for image averages output*/
		std::string images_avg_filename;
		/*!path and file name for elapsed time output*/
		std::string log_filename;
		/*!path and file name for time sequence interpretation*/
		std::string time_sequence_filename;

		/*!maximum number of threads for CPU execution*/
		INDEX nthread;
		/*!maximum number of threads for GPU execution*/
		INDEX nthread_gpu;
		/*!Ammount of RAM memory that diffmicro can use in case of CPU execution*/
		INDEX RAM;
		/*!Decide the hardware where the computation will be performed*/
		INDEX hardware;
		/*!Input path*/
		std::string path_input;


		std::string file_times;
		/*File that indicates which images are valid. It can only be used in FIFO mode.*/
		std::string file_valid_images;


		/*!
		vector of the files to be processed
		*/
		std::vector< std::string> file_list;
		/*!flg to know if an image is valid or not*/
		std::vector<bool> flg_valid_image;
		/*!time stamp for each image*/
		std::vector<MY_REAL> time;

		/*!
		Reads and validates a configuration file (user.txt) with the format library (dmf_config.h: rules and messages),
		then applies the --set overrides of cfg_overrides. The messages are written to std::cerr (errors also to
		load_errors). On success the values, the image list (cropped to images_interval) and the output file names are
		set, and a summary is printed on std::cout. Returns true if the configuration is valid (whether to run or to open
		the GUI, flg_start, is decided by the caller).
		*/
		bool load(std::string file_ui);
		/*!As load(), for a document already in memory (doc.name() is used in the messages).*/
		bool load_document(const dmf::config_document &doc);
		/*!The current values as a dmf::user_config (the values of the absent fields in load()).*/
		dmf::user_config config_values() const;

		/*!Field overrides from the command line (--set field=value), applied by load() after reading the file.
		Cleared when the interactive configuration window takes over.*/
		std::vector< std::pair<std::string, std::string> > cfg_overrides;
		/*!Error messages of the last load() (also written to std::cerr), one per problem found*/
		std::vector<std::string> load_errors;
		/*!Number of image files found in path_images (before the images_interval crop)*/
		INDEX n_files_in_folder;


		/*!writes <name>_time_sequence.txt (output file of the run rc). Returns false if the file cannot be written.*/
		bool write_time_sequence_to_file(run_control &rc);

		/*!where load() writes its messages (summary, errors and warnings)*/
		std::ostream *msg_out = &std::cout;
		std::ostream *msg_err = &std::cerr;

protected:


private:


	bool adjust_time_spacing(std::vector<std::string> &file_list, std::vector<MY_REAL> time_input, MY_REAL time_step, std::vector<bool> &flg_valid_image);

	/*!messages of load() to std::cerr, errors to load_errors*/
	void report_messages(const std::vector<dmf::message> &msgs);

	void translate();

};

struct dm_image_reference;
struct dm_context;

/*!
This function writes a vector to a binary output file. The data go to the temporary file of filename (output_open),
which gets its final name at the end of a successful run (outputs_commit). kind: the @result kind.
*/
template<typename FLOAT>
bool write_vet_to_file(run_control &rc, const char* kind, std::string &filename, INDEX dim, FLOAT vet[])
{
	unsigned short size;
	FILE *pfile;

	pfile = output_open(rc, kind, filename, "wb");
	if(NULL == pfile)
		{
			(*rc.err) <<"error attempting to write : "<<output_temp_name(filename)<<std::endl;
			return false;
		}

	bool flg_ok = true;
	size = sizeof(FLOAT);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	size = (unsigned short)(dim);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	flg_ok = ((size_t)(dim) == fwrite(vet, sizeof(FLOAT), dim, pfile)) && flg_ok;

	flg_ok = (0 == fclose(pfile)) && flg_ok;
	if (false == flg_ok) (*rc.err) << "error writing : " << output_temp_name(filename) << std::endl;

	return flg_ok;
}

/*!
This function writes a matrix to a binary output file (temporary name until the end of the run, as write_vet_to_file).
*/
template<typename FLOAT>
bool write_mat_to_file(run_control &rc, const char* kind, std::string &filename, INDEX dimy, INDEX dimx, FLOAT mat[])
{
	
	unsigned short size;
	FILE *pfile;

	pfile = output_open(rc, kind, filename, "wb");

	if(NULL == pfile)
		{
			(*rc.err) <<"error attempting to write : "<<output_temp_name(filename)<<std::endl;
			return false;
		}

	bool flg_ok = true;
	size = sizeof(FLOAT);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	size = (unsigned short)(dimy);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;
	size = (unsigned short)(dimx);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	flg_ok = ((size_t)(dimy * dimx) == fwrite(mat, sizeof(FLOAT), dimy * dimx, pfile)) && flg_ok;

	flg_ok = (0 == fclose(pfile)) && flg_ok;
	if (false == flg_ok) (*rc.err) << "error writing : " << output_temp_name(filename) << std::endl;

	return flg_ok;
}

/*!Name of the temporary file that stores the partial results of the timeseries analysis for the lag dist.
It must differ from the names of the final spectrum files (write_power_spectra): with flg_write_power_spectra = 0 these
temporary files would otherwise remain in the output folder looking like (headerless) spectra.
They are working files of the run (temp_open): deleted when read back, or by run_end_cleanup if the run fails or is
stopped. prefix: the spectra prefix of the run (power_spectra_filename).*/
inline std::string partial_lutpw_filename(const std::string &prefix, INDEX dist)
{
	return prefix + convert_to_string(dist) + "_partial.tmp";
}

/*!This function is used to save the partial results of the timeseries analysis to file*/
template<typename FLOAT>
void writeappend_partial_lutpw(run_control &rc, const std::string &prefix, INDEX ichunck, INDEX dist, INDEX dimchunck, FLOAT power_spectrum[])
{
	std::string filename;
	FILE* pfile;

	filename = partial_lutpw_filename(prefix, dist);
	// if it is the first chunck we create the file, otherwise we append the data
	// ("wb" truncates: a file left by an interrupted run cannot be mixed with the new data)
	if (ichunck > 0)
		pfile = temp_open(rc, filename, "ab");
	else
		pfile = temp_open(rc, filename, "wb");
	if (NULL == pfile) run_fail("cannot write the temporary file " + filename);

	const bool flg_ok = ((size_t)(dimchunck) == fwrite(power_spectrum, sizeof(FLOAT), dimchunck, pfile));
	if ((0 != fclose(pfile)) || (false == flg_ok)) run_fail("cannot write the temporary file " + filename);
}


/*!This function is used to read back the partial results of the timeseries analysis from file.
The temporary file is deleted once it has been read.*/
template<typename FLOAT>
void read_mergedpartial_lutpw(run_control &rc, const std::string &prefix, INDEX dist, INDEX dimlut, FLOAT power_spectrum[])
{
	std::string filename;
	FILE* pfile;

	filename = partial_lutpw_filename(prefix, dist);

	pfile = fopen(filename.c_str(), "rb");
	if (NULL == pfile) run_fail("cannot read the temporary file " + filename);

	if ((size_t)(dimlut) != fread(power_spectrum, sizeof(FLOAT), dimlut, pfile))
		run_fail("the temporary file " + filename + " is shorter than expected");

	fclose(pfile);
	temp_remove(rc, filename);
}


/*!
With the help of : bool write_mat_to_file(std::string &filename, INDEX dimy, INDEX dimx, FLOAT mat[])
this function writes to file the power spectra stored in power_spectra[].
The name of the file is fixed and has an increasing index number that starts from start_dist value
*/
void write_power_spectra(dm_context &ctx, INDEX start_dist, INDEX npw, INDEX dimy, INDEX dimx, STORE_REAL power_spectra[]);

/*!Load a TIFF or PNG image (8 or 16-bit unsigned grayscale, see dmf::list_image_files) into im[] (unsigned short,
dimx * dimy) using OpenCV (cv::imread with IMREAD_UNCHANGED: no conversion). Colour, palette, grey + alpha, signed,
32-bit and floating-point images are refused with an error naming the file (return false, exit code 2 in a run).
The first image loaded after load_image_reset_reference() fixes the size and pixel depth of the series. With
read_im == true an image of a different size or depth (it would not fit im[]), or with an unsupported depth, is not
copied: the function prints an error with both sizes and returns false (the callers end the run with code 2).
Thread safe once the reference is set (only read afterwards). ref: the reference of the series (dm_context::image_ref,
a fresh one for each run); err: where the error messages go.*/
bool load_image(dm_image_reference &ref, std::ostream &err, const std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[]);


bool get_file_lines_number(std::string filename, INDEX &n_lines);

template<typename MY_TYPE>
bool load_one_column_file(std::string filename, std::vector<MY_TYPE> &vet)
{
	std::fstream fin;
	std::string line;
	INDEX dim;

	if (false == get_file_lines_number(filename, dim))
	{
		std::cerr << "invalid time file: " << filename << std::endl;
		return false;
	}

	vet.clear();
	vet.reserve(dim);

	fin.open(filename.c_str(), std::ios::in);
	while (fin.good())
	{
		std::getline(fin, line);
		vet.push_back(convert_string<MY_TYPE>(line));
	}
	fin.close();
	return true;
}




#endif