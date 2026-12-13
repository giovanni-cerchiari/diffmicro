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
Old OpenCV configuration window (DIFFMICRO_WITH_OPENCV_GUI only). Moved out of diffmicro_io.cpp and
diffmicro_io_load.cpp so that the computation library does not depend on the GUI.
*/
#include "stdafx.h"
#include "diffmicro_config_window.h"
#include "figure_opencv.h"
#include <cstdio>

diffmicro_config_window config_window;

diffmicro_config_window::diffmicro_config_window()
{
	// the configuration window is created only on request (init_gui), never when a valid file is given
	flg_gui_initialized = false;
	active_variable = NULL;
	name = "";
}

diffmicro_config_window::~diffmicro_config_window()
{
	while (0 < option.size())
	{
		delete *(option.begin());
		option.pop_front();
	}
	panel.deallocate();
	if (0<name.size())	cv::destroyWindow(name);
}

ui_variable* diffmicro_config_window::get_variable(int id)
{
	std::list<ui_variable*>::iterator it, end;

	end = option.end();
	for (it = option.begin(); it != end; ++it)
	{
		if (id == (*it)->control->id)
		{
			return *it;
		}
	}

	return NULL;
}



bool diffmicro_config_window::get_bool(int id)
{
	bool flg;
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_BOOL_DIFFMICRO != var->type) return false;
	var->control->get_value(&flg);
	return flg;
}

bool diffmicro_config_window::set_bool(int id, bool value)
{
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_BOOL_DIFFMICRO != var->type) return false;
	var->control->set_value(&value);
	return true;
}


INDEX diffmicro_config_window::get_int(int id)
{
	std::string text;
	INDEX val;
	ui_variable* var = get_variable(id);
	if (NULL == var) return 0;
	if (UI_TYPE_INDEX_DIFFMICRO != var->type) return 0;
	var->control->get_value(&text);
	if (false == is_int(text)) return 0;

	return convert_string<INDEX>(text);
}

bool diffmicro_config_window::set_int(int id, INDEX value)
{
	std::string valuestr;
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_INDEX_DIFFMICRO != var->type) return false;
	valuestr = convert_to_string(value);
	var->control->set_value(&valuestr);
	return true;
}

std::string diffmicro_config_window::get_string(int id)
{
	std::string text;
	ui_variable* var = get_variable(id);
	if (NULL == var) return "";
	if (UI_TYPE_STRING_DIFFMICRO != var->type) return "";
	var->control->get_value(&text);
	return text;
}
bool diffmicro_config_window::set_string(int id, std::string value)
{
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_STRING_DIFFMICRO != var->type) return false;
	var->control->set_value(&value);
	return true;
}


void diffmicro_config_window::resize_window(unsigned int display_dimx, unsigned int display_dimy)
{
	unsigned int i;
	unsigned char* panel_data_i_uc;
	panel.deallocate();
	panel.create(display_dimy, display_dimx, CV_8U);
	for (i = 0; i < panel.rows * panel.cols; ++i)
	{
		panel_data_i_uc = (unsigned char*)(&(panel.data[i]));
		panel_data_i_uc[0] = 0;
	}
	cv::cvtColor(panel, panel, cv::COLOR_GRAY2RGB);
}

void diffmicro_config_window::move_window(int x, int y)
{
	int dimx, dimy;
	GetDesktopResolution(dimx, dimy);
	if ((x >= 0) && (y >= 0) && (x < dimx) && (y < dimy))
	{
		cv::moveWindow(name, x, y);
	}
}

void diffmicro_config_window::move_window(float x, float y)
{
	int dimx, dimy;
	GetDesktopResolution(dimx, dimy);
	if ((x >= 0) && (y >= 0) && (x < 1) && (y < 1))
	{
		this->move_window((int)(x*(float)(dimx)), (int)(y*(float)(dimy)));
	}
}

ui_variable* select_control(ui_variable* to_be_selected, std::list<ui_variable*> lst)
{
	int i;
	std::list<ui_variable*>::iterator it, end;
	ui_variable* ct = NULL;

	end = lst.end();
	for (it = lst.begin(), i = 0; it != end; ++it, ++i)
	{
		if (to_be_selected != *it) (*it)->control->deselect();
		else
		{
			ct = *it;
			ct->control->select();
		}
	}

	return ct;
}
void diffmicro_config_window::callback_mouse(int ev, int x, int y, int flags, void* afig)
{
	int i;
	std::list<ui_variable*>::iterator it, end;

	config_window.xx[0] = (float)(x) / (float)(config_window.panel.cols);
	config_window.xx[1] = (float)(y) / (float)(config_window.panel.rows);

	if (cv::EVENT_LBUTTONDOWN == ev)
	{
		config_window.active_variable = NULL;
		// set onclick position parameters
		for (i = 0; i < 2; ++i) config_window.xx[4 + i] = config_window.xx[i];

		end = config_window.option.end();
		for (it = config_window.option.begin(); it != end; ++it)
		{
			if (0 <= (*it)->control->handle(config_window.xx))
			{
				config_window.active_variable = *it;
				select_control(config_window.active_variable, config_window.option);
				break;
			}
		}
		if (NULL != config_window.active_variable) config_window.active_variable->control->onclick(config_window.xx);

	}

	if (cv::EVENT_MOUSEMOVE == ev && cv::EVENT_FLAG_LBUTTON == flags)
	{
		if (NULL != config_window.active_variable) config_window.active_variable->control->onmove(config_window.xx);
	}

	if (cv::EVENT_LBUTTONUP == ev)
	{
		if (NULL != config_window.active_variable)
		{
			config_window.active_variable->control->onrelease(config_window.xx);
			if (CTRL_TEXTBOX != config_window.active_variable->control->type)
			{
				config_window.active_variable->control->deselect();
				config_window.active_variable = NULL;
			}
		}
	}

	// set previous position parameters
	for (i = 0; i < 2; ++i) config_window.xx[2 + i] = config_window.xx[i];
	config_window.show();

}


void diffmicro_config_window::show()
{
	std::list<ui_variable*>::iterator it, end;
	end = option.end();
	for (it = option.begin(); it != end; ++it)
	{
		(*it)->control->draw(this->panel);
	}

	imshow(name, panel);
}

int diffmicro_config_window::keyboard_refresh(int key)
{ 
	std::string txt;

	if (true == config_window.all_setted()) return 27;
	else
	{
		if (0 < key)
		{
			if (NULL != config_window.active_variable)
			{
				if (CTRL_TEXTBOX == config_window.active_variable->control->type)
				{
					config_window.active_variable->control->get_value(&txt);
					switch (key)
					{
					case 8: // backspace
						if (0 < txt.size()) txt.pop_back();
						break;
					default:
						txt.push_back(key);
						break;
					}
					
					config_window.active_variable->control->set_value(&txt);
				}
			}

			config_window.show();
		}
		return key;
	}
}

void diffmicro_config_window::close_window()
{
	if (0<name.size())	cv::destroyWindow(name);
	name = "";
}
void diffmicro_config_window::init_gui()
{
	if (true == flg_gui_initialized) return;
	initialize();
	flg_gui_initialized = true;
}

/*!Interactive configuration window: the GUI helps to create/modify the file.
The user must press start to confirm the values (also when they come from a valid file).*/
void run_configuration_window(std::string file_ui)
{
	ui_variable *var;
	bool flg;
	std::string file_check;

	// --set overrides apply to the file given on the command line only, not to the values edited in the window
	useri.cfg_overrides.clear();
	config_window.init_gui();
	config_window.variables_to_gui();
	flg = false;
	var = config_window.get_variable(FLG_START); var->control->set_value(&flg);

	while (true)
	{
		while (false == config_window.all_setted())
		{
			config_window.show();
			waitkeyboard(100);
		}
		config_window.gui_to_variables();

		// all_setted() only checks the form of the values (e.g. a folder exists, not that it contains images).
		// The values are checked with load() on a scratch copy, so that the user's file is written only with valid values.
		file_check = file_ui + ".check.tmp";
		flg = config_window.save(file_check) && useri.load(file_check);
		std::remove(file_check.c_str());
		if (true == flg)
		{
			config_window.save(file_ui);
			break;
		}

		// wait for the user to correct the values and press start again (instead of retrying the same values forever)
		std::cerr << "invalid settings (see the message above) : correct them and press start again" << std::endl;
		flg = false;
		var = config_window.get_variable(FLG_START); var->control->set_value(&flg);
	}

	config_window.close_window();
}
// conversion between the values and the OpenCV configuration window, and saving of the window values
void diffmicro_config_window::variables_to_gui()
{
	set_string(PATH_IMAGES, useri.path_input);
	/*set_string(TIME_FILENAME, file_times);*/
	set_string(VALID_IMAGE_FILENAME, useri.file_valid_images);
	set_int(FIRST_IMAGE, useri.first_image);
	set_int(LAST_IMAGE, useri.last_image);
	set_int(N_PW_AVERAGES, useri.n_pw_averages);
	set_int(DIST_MAX, useri.dist_max);
	/*set_int(TIME_STEP, (INDEX)(time_step));*/
	set_int(FREQUENCY_MAX, useri.frequency_max);

	set_int(NUMBER_THREAD_GPU, useri.nthread_gpu);
	set_int(NUMBER_THREAD_CPU, useri.nthread);
	set_int(RAM_CPU, useri.RAM);

	set_string(PATH_POWER_SPECTRA, useri.path_power_spectra);
	set_bool(FLG_WRITE_POWER_SPECTRA, useri.flg_write_power_spectra);
	set_bool(EXECUTION_MODE, useri.flg_execution_mode);
	set_bool(HARDWARE_SELECTION, useri.flg_hardware_selection);
	set_bool(GRAPH_MODE, useri.flg_graph_mode);

	set_bool(FLG_WRITE_AZIMUTHAL_AVG, useri.flg_write_azimuthal_avg);
	set_bool(FLG_START, useri.flg_start);
	set_bool(FLG_TIME_FILENAME, useri.flg_time_file);
	set_bool(FLG_VALID_IMAGE_FILENAME, useri.flg_valid_image_file);
}


void diffmicro_config_window::gui_to_variables()
{
	useri.path_input = get_string(PATH_IMAGES);
	useri.first_image = get_int(FIRST_IMAGE);
	useri.last_image = get_int(LAST_IMAGE);
	useri.n_pw_averages = get_int(N_PW_AVERAGES);
	useri.dist_max = get_int(DIST_MAX);
	/*file_times = get_string(TIME_FILENAME);*/
	useri.flg_valid_image_file = get_bool(FLG_VALID_IMAGE_FILENAME);
	useri.file_valid_images = get_string(VALID_IMAGE_FILENAME);
	/*time_step = (MY_REAL)(get_int(TIME_STEP));*/
	useri.frequency_max = get_int(FREQUENCY_MAX);
	useri.path_power_spectra = get_string(PATH_POWER_SPECTRA);
	useri.flg_write_power_spectra = get_bool(FLG_WRITE_POWER_SPECTRA);
	useri.flg_execution_mode = get_bool(EXECUTION_MODE);
	useri.flg_hardware_selection = get_bool(HARDWARE_SELECTION);
	useri.flg_graph_mode= get_bool(GRAPH_MODE);

	useri.nthread_gpu = get_int(NUMBER_THREAD_GPU);
	useri.nthread = get_int(NUMBER_THREAD_CPU);
	useri.RAM = get_int(RAM_CPU);

	useri.flg_write_azimuthal_avg = get_bool(FLG_WRITE_AZIMUTHAL_AVG);
	useri.flg_start = get_bool(FLG_START);
}


bool diffmicro_config_window::save(std::string filename)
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
	fout << "useri.flg_time_file\t";
	if (true == flg) fout << "1" << std::endl;
	else             fout << "0" << std::endl;
	value = get_string(TIME_FILENAME);
	if(0 != value.size()) fout << "file_times\t" << value << std::endl;
	fout << "time_step\t" << get_int(TIME_STEP) << std::endl;*/
	value = get_string(VALID_IMAGE_FILENAME);
	fout << "flg_file_valid_image\t" << get_bool(FLG_VALID_IMAGE_FILENAME) << std::endl;
	if (0 != value.size()) fout << "useri.file_valid_images\t" <<value << std::endl;
	var = get_variable(N_PW_AVERAGES); var->control->get_value(&value);
	fout << "number_of_averages\t" << value << std::endl;
	var = get_variable(DIST_MAX); var->control->get_value(&value);
	fout << "delay_max\t" << value << std::endl;
	var = get_variable(FREQUENCY_MAX); var->control->get_value(&value);
	fout << "useri.frequency_max\t" << value << std::endl;
	var = get_variable(PATH_POWER_SPECTRA); var->control->get_value(&value);
	fout << "path_output\t" << value << std::endl;
	// no GUI control for this option: the value read by load() (default true) is written back
	fout << "flg_write_images_average\t";
	if (true == useri.flg_write_images_avg) fout << "1" << std::endl;
	else                              fout << "0" << std::endl;
	var = get_variable(FLG_WRITE_POWER_SPECTRA); var->control->get_value(&flg);
	fout << "useri.flg_write_power_spectra\t";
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
