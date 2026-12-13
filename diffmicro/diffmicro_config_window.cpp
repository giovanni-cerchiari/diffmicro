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
void run_configuration_window(std::string file_ui, diffmicro_user_interface &values)
{
	ui_variable *var;
	bool flg;
	diffmicro_user_interface *ui = &values;
	config_window.ui = &values;

	// --set overrides apply to the file given on the command line only, not to the values edited in the window
	ui->cfg_overrides.clear();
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
		// The values are checked with load() on the document that would be written (format library), so that the
		// user's file is written only with valid values; messages name the lines of that document.
		const dmf::config_document doc = config_window.document(file_ui);
		flg = ui->load_document(doc);
		if (true == flg)
		{
			if (false == doc.write_file(file_ui))
				std::cerr << "error attempting to write : " << file_ui << std::endl;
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
	set_string(PATH_IMAGES, ui->path_input);
	/*set_string(TIME_FILENAME, file_times);*/
	set_string(VALID_IMAGE_FILENAME, ui->file_valid_images);
	set_int(FIRST_IMAGE, ui->first_image);
	set_int(LAST_IMAGE, ui->last_image);
	set_int(N_PW_AVERAGES, ui->n_pw_averages);
	set_int(DIST_MAX, ui->dist_max);
	/*set_int(TIME_STEP, (INDEX)(time_step));*/
	set_int(FREQUENCY_MAX, ui->frequency_max);

	set_int(NUMBER_THREAD_GPU, ui->nthread_gpu);
	set_int(NUMBER_THREAD_CPU, ui->nthread);
	set_int(RAM_CPU, ui->RAM);

	set_string(PATH_POWER_SPECTRA, ui->path_power_spectra);
	set_bool(FLG_WRITE_POWER_SPECTRA, ui->flg_write_power_spectra);
	set_bool(EXECUTION_MODE, ui->flg_execution_mode);
	set_bool(HARDWARE_SELECTION, ui->flg_hardware_selection);
	set_bool(GRAPH_MODE, ui->flg_graph_mode);

	set_bool(FLG_WRITE_AZIMUTHAL_AVG, ui->flg_write_azimuthal_avg);
	set_bool(FLG_START, ui->flg_start);
	set_bool(FLG_TIME_FILENAME, ui->flg_time_file);
	set_bool(FLG_VALID_IMAGE_FILENAME, ui->flg_valid_image_file);
}


void diffmicro_config_window::gui_to_variables()
{
	ui->path_input = get_string(PATH_IMAGES);
	ui->first_image = get_int(FIRST_IMAGE);
	ui->last_image = get_int(LAST_IMAGE);
	ui->n_pw_averages = get_int(N_PW_AVERAGES);
	ui->dist_max = get_int(DIST_MAX);
	/*file_times = get_string(TIME_FILENAME);*/
	ui->flg_valid_image_file = get_bool(FLG_VALID_IMAGE_FILENAME);
	ui->file_valid_images = get_string(VALID_IMAGE_FILENAME);
	/*time_step = (MY_REAL)(get_int(TIME_STEP));*/
	ui->frequency_max = get_int(FREQUENCY_MAX);
	ui->path_power_spectra = get_string(PATH_POWER_SPECTRA);
	ui->flg_write_power_spectra = get_bool(FLG_WRITE_POWER_SPECTRA);
	ui->flg_execution_mode = get_bool(EXECUTION_MODE);
	ui->flg_hardware_selection = get_bool(HARDWARE_SELECTION);
	ui->flg_graph_mode= get_bool(GRAPH_MODE);

	ui->nthread_gpu = get_int(NUMBER_THREAD_GPU);
	ui->nthread = get_int(NUMBER_THREAD_CPU);
	ui->RAM = get_int(RAM_CPU);

	ui->flg_write_azimuthal_avg = get_bool(FLG_WRITE_AZIMUTHAL_AVG);
	ui->flg_start = get_bool(FLG_START);
}


dmf::config_document diffmicro_config_window::document(const std::string &filename)
{
	bool flg;
	std::string value, value2;
	ui_variable *var;
	std::vector<dmf::message> msgs;
	dmf::config_document doc;

	// the lines of the existing file are kept (comments, unknown fields); a new file gets the standard layout
	if (false == doc.read_file(filename, msgs)) doc = dmf::config_document::from_config(dmf::user_config(), filename);
	doc.set_name(filename);
	auto flag = [](bool b) { return std::string(b ? "1" : "0"); };

	var = get_variable(PATH_IMAGES); var->control->get_value(&value);
	doc.set("path_images", value);
	var = get_variable(FIRST_IMAGE); var->control->get_value(&value);
	var = get_variable(LAST_IMAGE); var->control->get_value(&value2);
	doc.set("images_interval", value + "\t" + value2);
	doc.set("flg_file_valid_image", flag(get_bool(FLG_VALID_IMAGE_FILENAME)));
	value = get_string(VALID_IMAGE_FILENAME);
	if (0 != value.size()) doc.set("file_valid_images", value);
	else                   doc.remove("file_valid_images");
	var = get_variable(N_PW_AVERAGES); var->control->get_value(&value);
	doc.set("number_of_averages", value);
	var = get_variable(DIST_MAX); var->control->get_value(&value);
	doc.set("delay_max", value);
	var = get_variable(FREQUENCY_MAX); var->control->get_value(&value);
	doc.set("frequency_max", value);
	var = get_variable(PATH_POWER_SPECTRA); var->control->get_value(&value);
	doc.set("path_output", value);
	// no GUI control for this option: the value read by load() (default true) is written back
	doc.set("flg_write_images_average", flag(ui->flg_write_images_avg));
	var = get_variable(FLG_WRITE_POWER_SPECTRA); var->control->get_value(&flg);
	doc.set("flg_write_power_spectra", flag(flg));
	var = get_variable(FLG_WRITE_AZIMUTHAL_AVG); var->control->get_value(&flg);
	doc.set("flg_write_azimuthal_averages", flag(flg));
	var = get_variable(EXECUTION_MODE); var->control->get_value(&flg);
	doc.set("EXECUTION_MODE", flag(flg));
	var = get_variable(HARDWARE_SELECTION); var->control->get_value(&flg);
	doc.set("HARDWARE_SELECTION", flag(flg));
	var = get_variable(NUMBER_THREAD_GPU); var->control->get_value(&value);
	doc.set("NUMBER_THREAD_GPU", value);
	var = get_variable(NUMBER_THREAD_CPU); var->control->get_value(&value);
	doc.set("NUMBER_THREAD_CPU", value);
	var = get_variable(RAM_CPU); var->control->get_value(&value);
	doc.set("RAM_CPU", value);
	var = get_variable(GRAPH_MODE); var->control->get_value(&flg);
	doc.set("GRAPH_MODE", flag(flg));
	var = get_variable(FLG_START); var->control->get_value(&flg);
	doc.set("start", flag(flg));
	return doc;
}

bool diffmicro_config_window::save(std::string filename)
{
	if (0 == filename.size()) filename = "user.txt";
	return document(filename).write_file(filename);
}
