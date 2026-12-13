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
#ifdef DIFFMICRO_WITH_OPENCV_GUI
#include "controls_opencv.h"
#endif

/*!Enumerator that is used to track the variable types*/
enum ui_variable_type_enum
{
	UI_TYPE_INDEX_DIFFMICRO = 0,
	UI_TYPE_MY_REAL_DIFFMICRO = 1,
	UI_TYPE_BOOL_DIFFMICRO = 2,
	UI_TYPE_STRING_DIFFMICRO = 3
};

/*!Enumerator that defines the possibile mode of execution according to different algorithms*/
enum ui_execution_mode_enum
{
	/*!FIFO mode is called in the article WITHOUT_FT algorithm.*/
	DIFFMICRO_MODE_FIFO = 0,
	/*!TIMECORRELATION mode is called in the article WITH_FT algorithm.*/
	DIFFMICRO_MODE_TIMECORRELATION = 1
};

/*!Enumerator used as id of the entries of the graphical user interface window*/
enum ui_variable_enum
{
	/*!index position in the  directory of the first file to be processed*/
	FIRST_IMAGE = 0,
	//INDEX first_image;
	/*!index position in the  directory of the last file to be processed*/
	LAST_IMAGE = 1,
	//INDEX last_image;
	/*!number of maxium averages to calculate a power spectrum*/
	N_PW_AVERAGES = 2,
	//INDEX n_pw_averages;
	/*!maxium temporal delay that must be consider*/
	DIST_MAX = 3,
	//INDEX dist_max;
	//* maximum frequency to save in gpu for each power spectra
	FREQUENCY_MAX = 4,

	TIME_STEP = 5,
	/*!Number of parallel cuda-threads to be used in the GPU core execution*/
	NUMBER_THREAD_GPU = 6,
	/*!Number of parallel cpu threads that will be used in the CPU execution*/
	NUMBER_THREAD_CPU = 7,
	/*!Ammount of memory dedicated on the RAM for the program execution (only valid in CPU mode)*/
	RAM_CPU = 8,

	/*!output flag: if ==true write on file the azimuthal averages*/
	FLG_WRITE_AZIMUTHAL_AVG = 11,
	//bool flg_write_azimuthal_avg;
	/*!output flag: if ==true write on file all the averaged power spectrum*/
	FLG_WRITE_POWER_SPECTRA = 12,
	//bool flg_write_power_spectra;
	/*!output flag: if ==true write on file the per-image mean value: DC term of the scaled image FFT, sum/(sqrt(Npix)*65536) = sqrt(Npix)*<I>/65536, 1 for a null image (see image_to_dev_cpu)*/
	FLG_WRITE_IMAGES_AVG = 13,
	//bool flg_write_images_avg;
	FLG_START = 14,
	
	/*!Execution mode selection*/
	EXECUTION_MODE=15,
	
	/*!Selection between CPU and GPU execution*/
	HARDWARE_SELECTION = 16,

	/*!option to pop up the graphs*/
	GRAPH_MODE = 17,

	/*!input path*/
	PATH_IMAGES = 20,
	/*!output path*/
	PATH_POWER_SPECTRA = 21,
	//std::string path_power_spectra;
	/*!path and generic root name for power spectrum output*/
	POWER_SPECTRA_FILENAME = 22,
	//std::string power_spectra_filename;
	/*!path and file name for azimuthal averages output*/
	AZIMUTHAL_AVG_FILENAME = 23,
	//std::string azimuthal_avg_filename;
	/*!path and file name for image averages output*/
	IMAGES_AVG_FILENAME = 24,
	//std::string images_avg_filename;
	/*!path and file name for elapsed time output*/
	LOG_FILENAME = 25,

	//std::string log_filename;
	/*!
	temporary directory where are store the images that can be loaded with
	bool load_binary_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[]);
	*/
	PATH_TEMPORARY = 26,
	//std::string path_temporary;

	TIME_FILENAME = 27,

	VALID_IMAGE_FILENAME = 28,


	CHECKBOX_PATH_IMAGES = 100,
	CHECKBOX_FIRST_IMAGE = 101,
	CHECKBOX_LAST_IMAGE = 102,
	CHECKBOX_PATH_POWER_SPECTRA = 103,
	CHECKBOX_FREQUENCY_MAX = 104,
	CHECKBOX_TIME_STEP = 105,
	CHECKBOX_POWER_SPECTRA_FILENAME = 122,
	CHECKBOX_AZIMUTHAL_AVG_FILENAME = 123,
	CHECKBOX_LOG_FILENAME = 124,
	CHECKBOX_DIST_MAX = 125,
	CHECKBOX_N_PW_AVERAGES = 126,
	CHECKBOX_TIME_FILENAME = 127,
	CHECKBOX_VALID_IMAGE_FILENAME = 128,

	CHECKBOX_EXECUTION_MODE = 129,
	CHECKBOX_HARDWARE_SELECTION = 130,
	CHECKBOX_NUMBER_THREAD_GPU = 131,
	CHECKBOX_NUMBER_THREAD_CPU = 132,
	CHECKBOX_RAM_CPU = 133,
	CHECKBOX_GRAPH_MODE = 129,


	FLG_TIME_FILENAME = 1027,
	FLG_VALID_IMAGE_FILENAME = 1028

};

#ifdef DIFFMICRO_WITH_OPENCV_GUI
/*!entry of the OpenCV configuration window*/
class ui_variable
{
public:
	ui_variable(int _type){ flg = false; type = _type; control = NULL; }
	virtual ~ui_variable(){ if (NULL != control)delete control; }

	control_opencv *control;

	int type;
	bool flg;
};
#endif



/*!
this structure is used to sort the file names by associating the string of the name to a sorting number
*/
struct file_num
{
	std::string filename;
	unsigned int num;
};

/*!
function used with std::sort for comparisions of file_num structures
*/
bool comp_filenum(file_num &f1, file_num &f2);
/*!
This function calculates the number to assign to the structure filenum starting from the string file.
filenum.num will be the last number readable in the string file
*/
void file_num_assign(std::string &file, file_num &filenum);


/*!One field of a configuration file as read (values split at white space, except paths), and where it came from
("line 7" or "--set").*/
struct diffmicro_cfg_field
{
	std::vector<std::string> values;
	std::string text; // everything after the field name (used for paths, which may contain spaces)
	std::string where;
};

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

#ifdef DIFFMICRO_WITH_OPENCV_GUI
		// ---- OpenCV configuration window (only built with DIFFMICRO_WITH_OPENCV_GUI) ----
		/*!Creates the configuration window and its controls. Called only when the GUI is requested.*/
		void init_gui();

		bool get_bool(int id);
		INDEX get_int(int id);
		std::string get_string(int id);

		bool set_bool(int id, bool value);
		bool set_int(int id, INDEX value);
		bool set_string(int id, std::string value);

		/*!refresh the window on screen*/
		void show();
		/*!resize the window on screen*/
		void resize_window(unsigned int display_dimx, unsigned int display_dimy);
		/*!move window on screen*/
		void move_window(float x, float y);
		/*!move window on screen*/
		void move_window(int x, int y);
		/*!This static method is called on mouse action*/
		static void callback_mouse(int ev, int x, int y, int flags, void* userdata);

		//! active object of the user interface
		ui_variable* active_variable;

		ui_variable* get_variable(int id);
#endif

		/*!
		vector of the files to be processed
		*/
		std::vector< std::string> file_list;
		/*!flg to know if an image is valid or not*/
		std::vector<bool> flg_valid_image;
		/*!time stamp for each image*/
		std::vector<MY_REAL> time;
#ifdef DIFFMICRO_WITH_OPENCV_GUI
		/*!controls of the configuration window (empty until init_gui() is called)*/
		std::list<ui_variable*> option;
#endif

		/*!
		class initialization from file. The input entry must be store in diffrenet The file is made with a series of tags in char* format that sould be satisfaid.
		After the tag a tab ("\t") character should be left to separate the entry value. Tags can be placed in any order
		Returns true if the file is valid (the value of the tag "start" is in flg_start).
		*/
		bool load(std::string file_ui);

		/*!Field overrides from the command line (--set field=value), applied by load() after reading the file.
		Cleared when the interactive configuration window takes over.*/
		std::vector< std::pair<std::string, std::string> > cfg_overrides;
		/*!Error messages of the last load() (also written to std::cerr), one per problem found*/
		std::vector<std::string> load_errors;
		/*!Number of image files found in path_images (before the images_interval crop)*/
		INDEX n_files_in_folder;

#ifdef DIFFMICRO_WITH_OPENCV_GUI
		/*!writes the values of the configuration window to file*/
		bool save(std::string filename = "");

		static int keyboard_refresh(int key);
		/*!This method check if all the values of the GUI is resonable (numeric if it should, if the indicated folders exists...)*/
		bool all_setted();

		/*!This method converts the text useri interface into the graphical user interface*/
		void variables_to_gui();
		/*!This method converts the graphical user interface into the text based one*/
		void gui_to_variables();

		void close_window();
#endif

		/*!writes <name>_time_sequence.txt. Returns false if the file cannot be written.*/
		bool write_time_sequence_to_file();

protected:

#ifdef DIFFMICRO_WITH_OPENCV_GUI
	std::string name;

	cv::Mat panel;

	// mouse position for control manipulation (x_current, y_current, x_previous, y_previous, x_onclick, y_onclick)
	float xx[8];
	float *xx_current;
	float *xx_previous;
	float *xx_onclick;
	float *xx_onrelease;
#endif

private:

	/*!
 This functions returns alla the files contained in path with extension ".dat" sorted in respect to the last number present in the file name
	*/
	bool prep_file_list(std::string path, std::vector<std::string > &list_file);

#ifdef DIFFMICRO_WITH_OPENCV_GUI
	/*! method used by all_setted*/
	int check_path_set_box(int check_box_id, int variable_id);
	/*! method used by all_setted*/
	int check_path_button_set_box(int check_box_id, int button_id, int variable_id);
	/*! method used by all_setted*/
	int check_positive_integer_set_box(int check_box_id, int string_id);
	/*! method used by all_setted*/
	int check_filename_set_box(int check_box_id, int path_id, int filename_id);
	/*!Used at creation of the window of the GUI*/
	void add_input_line(int n_cols, int n_rows, int line, int check_box_id, int label_id, std::string label, int variable_id, int variable_type, std::string defaultvalue = "");
	/*!Used at creation of the window of the GUI*/
	void add_button_line(int n_cols, int n_rows, int line, int check_box_id, int button_id, std::string label_true, std::string label_false, int variable_id, int variable_type, std::string defaultvalue = "");
	void initialize();
	bool flg_gui_initialized;
#endif

	bool adjust_time_spacing(std::vector<std::string> &file_list, std::vector<MY_REAL> time_input, MY_REAL time_step, std::vector<bool> &flg_valid_image);

	/*!The single validation of a configuration (called by load() once all the fields of the file and of --set are known):
	form and range of every value, existence of the folders and files, consistency between the fields, then the derived
	values (file list cropped to images_interval, number_of_averages, delay_max, output file names).
	Every problem is reported with the field and the line (or "--set"); returns false if there is any.*/
	bool validate_config(const std::string &file_ui, const std::map<std::string, diffmicro_cfg_field> &raw);

	void translate();

};

/*!
this is the global instance for the user interfac that is used in the program
*/
extern diffmicro_user_interface useri;

/*!
This function writes a vector to a binary output file. The data go to the temporary file of filename (output_open),
which gets its final name at the end of a successful run (outputs_commit). kind: the @result kind.
*/
template<typename FLOAT>
bool write_vet_to_file(const char* kind, std::string &filename, INDEX dim, FLOAT vet[])
{
	unsigned short size;
	FILE *pfile;

	pfile = output_open(kind, filename, "wb");
	if(NULL == pfile)
		{
			std::cerr <<"error attempting to write : "<<output_temp_name(filename)<<std::endl;
			return false;
		}

	bool flg_ok = true;
	size = sizeof(FLOAT);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	size = (unsigned short)(dim);
	flg_ok = (1 == fwrite(&size, sizeof(unsigned short), 1, pfile)) && flg_ok;

	flg_ok = ((size_t)(dim) == fwrite(vet, sizeof(FLOAT), dim, pfile)) && flg_ok;

	flg_ok = (0 == fclose(pfile)) && flg_ok;
	if (false == flg_ok) std::cerr << "error writing : " << output_temp_name(filename) << std::endl;

	return flg_ok;
}

/*!
This function writes a matrix to a binary output file (temporary name until the end of the run, as write_vet_to_file).
*/
template<typename FLOAT>
bool write_mat_to_file(const char* kind, std::string &filename, INDEX dimy, INDEX dimx, FLOAT mat[])
{
	
	unsigned short size;
	FILE *pfile;

	pfile = output_open(kind, filename, "wb");

	if(NULL == pfile)
		{
			std::cerr <<"error attempting to write : "<<output_temp_name(filename)<<std::endl;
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
	if (false == flg_ok) std::cerr << "error writing : " << output_temp_name(filename) << std::endl;

	return flg_ok;
}

/*!Name of the temporary file that stores the partial results of the timeseries analysis for the lag dist.
It must differ from the names of the final spectrum files (write_power_spectra): with flg_write_power_spectra = 0 these
temporary files would otherwise remain in the output folder looking like (headerless) spectra.
They are working files of the run (temp_open): deleted when read back, or by run_exit if the run fails or is stopped.*/
inline std::string partial_lutpw_filename(INDEX dist)
{
	return useri.power_spectra_filename + convert_to_string(dist) + "_partial.tmp";
}

/*!This function is used to save the partial results of the timeseries analysis to file*/
template<typename FLOAT>
void writeappend_partial_lutpw(INDEX ichunck, INDEX dist, INDEX dimchunck, FLOAT power_spectrum[])
{
	std::string filename;
	FILE* pfile;

	filename = partial_lutpw_filename(dist);
	// if it is the first chunck we create the file, otherwise we append the data
	// ("wb" truncates: a file left by an interrupted run cannot be mixed with the new data)
	if (ichunck > 0)
		pfile = temp_open(filename, "ab");
	else
		pfile = temp_open(filename, "wb");
	if (NULL == pfile) run_fail("cannot write the temporary file " + filename);

	const bool flg_ok = ((size_t)(dimchunck) == fwrite(power_spectrum, sizeof(FLOAT), dimchunck, pfile));
	if ((0 != fclose(pfile)) || (false == flg_ok)) run_fail("cannot write the temporary file " + filename);
}


/*!This function is used to read back the partial results of the timeseries analysis from file.
The temporary file is deleted once it has been read.*/
template<typename FLOAT>
void read_mergedpartial_lutpw(INDEX dist, INDEX dimlut, FLOAT power_spectrum[])
{
	std::string filename;
	FILE* pfile;

	filename = partial_lutpw_filename(dist);

	pfile = fopen(filename.c_str(), "rb");
	if (NULL == pfile) run_fail("cannot read the temporary file " + filename);

	if ((size_t)(dimlut) != fread(power_spectrum, sizeof(FLOAT), dimlut, pfile))
		run_fail("the temporary file " + filename + " is shorter than expected");

	fclose(pfile);
	temp_remove(filename);
}


/*!
With the help of : bool write_mat_to_file(std::string &filename, INDEX dimy, INDEX dimx, FLOAT mat[])
this function writes to file the power spectra stored in power_spectra[].
The name of the file is fixed and has an increasing index number that starts from start_dist value
*/
void write_power_spectra(INDEX start_dist, INDEX npw, INDEX dimy, INDEX dimx, STORE_REAL power_spectra[]);

/*!
This functon reads images that are store with this binary format:
- uint16 dimy x1
- uint16 dimx x1
- uint16 images x(dimx*dimy)

the memory area unsigned short im[] should be prepared in advance. So if you call the function with
read_im == false the image is not read from the hard drive and yuo can recollect the image size
information
*/
bool load_binary_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[], bool flg_display = false);

/*!Load any grayscale image format (8 or 16 bit per pixel) into im[] (unsigned short, dimx * dimy) using opencv.
The first image loaded after load_image_reset_reference() fixes the size and pixel depth of the series. With
read_im == true an image of a different size or depth (it would not fit im[]), or with an unsupported depth, is not
copied: the function prints an error with both sizes and returns false (the callers end the run with code 2).
Thread safe once the reference is set (only read afterwards).*/
bool load_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[], bool flg_display = false);
/*!The next image loaded by load_image becomes the reference (size and depth) for the following ones (main, before
the first image of the run).*/
void load_image_reset_reference();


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

#ifdef DIFFMICRO_WITH_OPENCV_GUI
ui_variable* select_control(ui_variable* to_be_selected, std::list<ui_variable*> lst);
#endif

/*This function decides whether the interactive configuration window is opened, and opens it if needed.
If flg_force_start_gui is false (file given on the command line) the file is only loaded, and the GUI is opened only if the file asks for it ("start 0").
No window is created when the GUI is not opened.
Returns false if the program must stop: invalid file (the file is not modified), or GUI requested but not available
(build with DIFFMICRO_WITH_OPENCV_GUI=OFF, or no display). The reason is printed on std::cerr.
In the GUI the user's file is written only after the values have been confirmed and checked with load().
flg_gui_opened is set to true if the configuration window was shown.*/
bool start_gui(std::string file_ui, bool flg_force_start_gui, bool &flg_gui_opened);

#endif