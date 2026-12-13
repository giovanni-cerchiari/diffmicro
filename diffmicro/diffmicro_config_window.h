/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 08/2016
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


/*!
Old OpenCV configuration window (part of the diffmicro executable, built only with DIFFMICRO_WITH_OPENCV_GUI).
It edits the values of a diffmicro_user_interface (diffmicro_io.h); the configuration file is written and validated through
diffmicro_user_interface::load and the format library, as for the command line.
*/

#ifndef _DIFFMICRO_CONFIG_WINDOW_H_
#define _DIFFMICRO_CONFIG_WINDOW_H_

#include "diffmicro_io.h"
#include "controls_opencv.h"
#include <list>
#include <string>

/*!Enumerator that is used to track the variable types*/
enum ui_variable_type_enum
{
	UI_TYPE_INDEX_DIFFMICRO = 0,
	UI_TYPE_MY_REAL_DIFFMICRO = 1,
	UI_TYPE_BOOL_DIFFMICRO = 2,
	UI_TYPE_STRING_DIFFMICRO = 3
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
	temporary directory (unused)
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

/*!The configuration window: controls, drawing and mouse/keyboard handling. Values are exchanged with *ui
(the configuration of the command-line program, set by run_configuration_window).*/
class diffmicro_config_window
{
public:
	diffmicro_config_window();
	~diffmicro_config_window();

	/*!the values edited by the window*/
	diffmicro_user_interface *ui = nullptr;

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

	/*!controls of the configuration window (empty until init_gui() is called)*/
	std::list<ui_variable*> option;

	/*!The configuration file with the values of the window: the lines of filename if it can be read (comments and
	unknown fields kept), the standard layout otherwise (format library, dmf_config.h).*/
	dmf::config_document document(const std::string &filename);
	/*!writes the values of the configuration window to file (document(filename))*/
	bool save(std::string filename = "");

	static int keyboard_refresh(int key);
	/*!This method check if all the values of the GUI is resonable (numeric if it should, if the indicated folders exists...)*/
	bool all_setted();

	/*!This method converts the text useri interface into the graphical user interface*/
	void variables_to_gui();
	/*!This method converts the graphical user interface into the text based one*/
	void gui_to_variables();

	void close_window();

protected:
	std::string name;

	cv::Mat panel;

	// mouse position for control manipulation (x_current, y_current, x_previous, y_previous, x_onclick, y_onclick)
	float xx[8];
	float *xx_current;
	float *xx_previous;
	float *xx_onclick;
	float *xx_onrelease;

private:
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
};

/*!the configuration window of the program (its controls exist only after init_gui())*/
extern diffmicro_config_window config_window;

ui_variable* select_control(ui_variable* to_be_selected, std::list<ui_variable*> lst);

/*!Interactive configuration window: the user edits the values (preloaded from values) and presses start.
Returns once the values have been checked with values.load_document(); they are then written to file_ui.*/
void run_configuration_window(std::string file_ui, diffmicro_user_interface &values);

#endif
