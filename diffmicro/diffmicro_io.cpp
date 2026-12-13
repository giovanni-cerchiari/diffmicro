/*
Copyright: Giovanni Cerchiari
e-mail: giovanni.cerchiari@gmail.com
date: 8/2011
update: 1/2016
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
This functions and classes are written for diffmicro.exe application.
*/
#include "stdafx.h"
#include "diffmicro_io.h"
#include "diffmicro_progress.h"
#ifdef DIFFMICRO_WITH_OPENCV_GUI
#include "figure_opencv.h"
#endif
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cstdio>


diffmicro_user_interface useri;

bool comp_filenum(file_num &f1, file_num &f2)
{
	return (f1.num < f2.num);
}


void file_num_assign(std::string &file, file_num &filenum)
{
	INDEX i, size;
	filenum.filename = file;
	std::string character;
	std::string numstr;
	bool isnumeric;
	bool flg_first_number = true;;

	size = (INDEX) (file.size());

	for(i=1; i<size; ++i)
		{
			character = file[size - i];
			isnumeric = is_numeric(character);

			if((true == isnumeric) && (true == flg_first_number))
					flg_first_number = false;

			if(true == isnumeric)	numstr.push_back(character[0]);
			else	                 if(false == flg_first_number) break;

		}

	if(0 != numstr.size())
		{
			std::reverse(numstr.begin(), numstr.end());
			filenum.num = convert_string<unsigned int>(numstr);
		}
	else
		{
			filenum.num = 0;
		}
}


/*!
string comparision for sorting pourposes
*/
bool comp_str(std::string &st1, std::string &st2)
{
	INDEX i;
	i=0;
	while(st1[i] == st2[i]) ++i;

	return (st1[i] < st2[i]);
}




diffmicro_user_interface::diffmicro_user_interface()
{
#ifdef DIFFMICRO_WITH_OPENCV_GUI
	// the configuration window is created only on request (init_gui), never when a valid file is given
	flg_gui_initialized = false;
	active_variable = NULL;
	name = "";
#endif

	first_image = 0;
	last_image = 0;
	n_pw_averages = 0;
	dist_max = 0;
	frequency_max = 0;
	nthread = N_MAX_THREADS;
	nthread_gpu = 1024;
	RAM = (INDEX)(1) << 30;
	RAM = (INDEX)(1) << 27;
	n_files_in_folder = 0;
	//useri.hardware = HARDWARE_GPU,

	// default init
	flg_write_azimuthal_avg = true;
	flg_write_power_spectra = false;
	flg_write_images_avg = true;

	flg_start = false;
	flg_execution_mode = true;
	// no window during the computation unless the file asks for it (GRAPH_MODE 1)
	flg_graph_mode = false;
	//execution_mode = DIFFMICRO_MODE_FIFO;
	//execution_mode = DIFFMICRO_MODE_TIMECORRELATION;
}


diffmicro_user_interface::~diffmicro_user_interface()
{
#ifdef DIFFMICRO_WITH_OPENCV_GUI
	while (0 < option.size())
	{
		delete *(option.begin());
		option.pop_front();
	}
	panel.deallocate();
	if (0<name.size())	cv::destroyWindow(name);
#endif
}

#ifdef DIFFMICRO_WITH_OPENCV_GUI
ui_variable* diffmicro_user_interface::get_variable(int id)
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



bool diffmicro_user_interface::get_bool(int id)
{
	bool flg;
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_BOOL_DIFFMICRO != var->type) return false;
	var->control->get_value(&flg);
	return flg;
}

bool diffmicro_user_interface::set_bool(int id, bool value)
{
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_BOOL_DIFFMICRO != var->type) return false;
	var->control->set_value(&value);
	return true;
}


INDEX diffmicro_user_interface::get_int(int id)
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

bool diffmicro_user_interface::set_int(int id, INDEX value)
{
	std::string valuestr;
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_INDEX_DIFFMICRO != var->type) return false;
	valuestr = convert_to_string(value);
	var->control->set_value(&valuestr);
	return true;
}

std::string diffmicro_user_interface::get_string(int id)
{
	std::string text;
	ui_variable* var = get_variable(id);
	if (NULL == var) return "";
	if (UI_TYPE_STRING_DIFFMICRO != var->type) return "";
	var->control->get_value(&text);
	return text;
}
bool diffmicro_user_interface::set_string(int id, std::string value)
{
	ui_variable* var = get_variable(id);
	if (NULL == var) return false;
	if (UI_TYPE_STRING_DIFFMICRO != var->type) return false;
	var->control->set_value(&value);
	return true;
}
#endif // DIFFMICRO_WITH_OPENCV_GUI





bool load_binary_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[], bool flg_display)
{
	FILE *pfile;
	unsigned short size;

	pfile = fopen(filename.c_str(), "rb");
	if(NULL == pfile)
		{
			std::cerr <<"error attempting to read : "<<filename<<std::endl;
			return false;
		}
	fread(&size, sizeof(unsigned short), 1, pfile);
	dimy = (INDEX)(size);
	fread(&size, sizeof(unsigned short), 1, pfile);
 dimx = (INDEX)(size);
	if(true == read_im) fread(im, sizeof(unsigned short), dimx*dimy, pfile);
	fclose(pfile);


	if (true == flg_display) display_read(im);

	return true;
}





/*!
 This functions returns alla the files contained in path with extension ".dat"
*/
bool diffmicro_user_interface::prep_file_list(std::string path, std::vector<std::string > &list_file)
{
	INDEX i,size_tmp, size;
	std::vector<std::string > list_dir;
	std::vector<std::string > list_file_tmp;
	std::vector< file_num> filenum;
	std::vector< file_num>::iterator it, end;
	file_num filenum_tmp;
	std::string extension;

	if(false == list_directory(path, list_dir, list_file_tmp))
		{
			return false;
		}
	// the file names are appended to path: make sure it ends with a directory separator
	if (0 < path.size() && DIFFMICRO_PATH_SEP != path[path.size() - 1]) path.push_back(DIFFMICRO_PATH_SEP);

	//sort(list_file_tmp.begin(), list_file_tmp.end(), comp_str);

//	for(i=0; i<list_file_tmp.size(); ++i)
//	std::cerr <<list_file_tmp[i]<<std::endl;

	list_file.clear();
	size_tmp = (INDEX)(list_file_tmp.size());
	for(i=0; i<size_tmp; ++i)
		{
			size = (INDEX)(list_file_tmp[i].size());

			if (size > 4)
			{
				extension = list_file_tmp[i].substr(list_file_tmp[i].size() - 4, 4);
				if ((0 == strcmp(".dat", extension.c_str())) ||
					(0 == strcmp(".bin", extension.c_str())) ||
		   			(0 == strcmp(".tif", extension.c_str())) ||
			   		(0 == strcmp("tiff", extension.c_str())) )
					{
						file_num_assign(list_file_tmp[i], filenum_tmp);
						filenum.push_back(filenum_tmp);
					}
				}
		}

	sort(filenum.begin(), filenum.end(), comp_filenum);

	end = filenum.end();
	for(it = filenum.begin(); it!=end; ++it)
		{
			//std::cerr <<it->num<<std::endl;
			list_file.push_back(path + it->filename);
		}

	//std::cout <<"# of files : "<<list_file.size()<<std::endl;

//	for(i=0; i<list_file.size(); ++i)
//	std::cerr <<list_file[i]<<std::endl;

	return true;
}


void write_power_spectra(INDEX start_dist, INDEX npw, INDEX dimy, INDEX dimx, STORE_REAL power_spectra[])
{
	INDEX i;
	INDEX dim = dimx * dimy;
	std::string filename;

	for(i=0; i<npw; ++i)
		{
			filename = useri.power_spectra_filename + convert_to_string(start_dist + i) + ".mat";
			// temporary name until the end of the run (@result written by outputs_commit)
			if (false == write_mat_to_file("spectra", filename, dimy, dimx, &(power_spectra[i * dim])))
				run_fail("cannot write the spectrum file " + output_temp_name(filename));
		}
}

// size and depth of the first image of the series (load_image_reset_reference)
static bool s_ref_image_set = false;
static int s_ref_image_rows = 0, s_ref_image_cols = 0;
static size_t s_ref_image_elem = 0;
static std::string s_ref_image_file;

void load_image_reset_reference()
{
	s_ref_image_set = false;
}

static std::string image_geometry_text(int cols, int rows, size_t elem)
{
	return std::to_string(cols) + " x " + std::to_string(rows) + " pixels, " + std::to_string(8 * elem) + " bit";
}

bool load_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[], bool flg_display)
{
	INDEX i, j;
	cv::Mat img_cv;

	img_cv = cv::imread(filename, cv::IMREAD_ANYDEPTH);

	if (!img_cv.data)                              // Check for invalid input
	{
		std::cerr << "Could not open or find image : " << filename << std::endl;
		return false;
	}

	if (false == s_ref_image_set)
	{
		s_ref_image_set = true;
		s_ref_image_rows = img_cv.rows;
		s_ref_image_cols = img_cv.cols;
		s_ref_image_elem = img_cv.elemSize();
		s_ref_image_file = filename;
	}

	dimx = img_cv.cols;
	dimy = img_cv.rows;
	if (true == read_im)
	{
		// im[] has the size of the first image: anything else would be written past its end (or not at all)
		if ((1 != img_cv.elemSize()) && (2 != img_cv.elemSize()))
		{
			std::cerr << "error : image " << filename << " has " << 8 * img_cv.elemSize()
				<< " bit per pixel : only 8 and 16 bit grayscale images are supported" << std::endl;
			return false;
		}
		if ((img_cv.rows != s_ref_image_rows) || (img_cv.cols != s_ref_image_cols) || (img_cv.elemSize() != s_ref_image_elem))
		{
			std::cerr << "error : image " << filename << " is " << image_geometry_text(img_cv.cols, img_cv.rows, img_cv.elemSize())
				<< ", the first image of the series (" << s_ref_image_file << ") is "
				<< image_geometry_text(s_ref_image_cols, s_ref_image_rows, s_ref_image_elem)
				<< " : all the images must have the same size and depth" << std::endl;
			return false;
		}
	}
	if ((true == read_im) && (1 == img_cv.elemSize()))
	{
		for (j = 0; j < img_cv.rows; ++j)
			for (i = 0; i < img_cv.cols; ++i)
				im[j * dimx + i] = (unsigned short)(img_cv.data[j * img_cv.step[0] + i]);
	}
	if ((true == read_im) && (2 == img_cv.elemSize()))
	{
		for (j = 0; j < img_cv.rows; ++j)
			for (i = 0; i < img_cv.cols; ++i)
				im[j * dimx + i] = *((unsigned short*)(&(img_cv.data[j * img_cv.step[0] + i * img_cv.step[1]])));
	}
	if (true == flg_display) display_read(im);
	return true;
}

#ifdef DIFFMICRO_WITH_OPENCV_GUI


void diffmicro_user_interface::resize_window(unsigned int display_dimx, unsigned int display_dimy)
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

void diffmicro_user_interface::move_window(int x, int y)
{
	int dimx, dimy;
	GetDesktopResolution(dimx, dimy);
	if ((x >= 0) && (y >= 0) && (x < dimx) && (y < dimy))
	{
		cv::moveWindow(name, x, y);
	}
}

void diffmicro_user_interface::move_window(float x, float y)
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
void diffmicro_user_interface::callback_mouse(int ev, int x, int y, int flags, void* afig)
{
	int i;
	std::list<ui_variable*>::iterator it, end;

	useri.xx[0] = (float)(x) / (float)(useri.panel.cols);
	useri.xx[1] = (float)(y) / (float)(useri.panel.rows);

	if (cv::EVENT_LBUTTONDOWN == ev)
	{
		useri.active_variable = NULL;
		// set onclick position parameters
		for (i = 0; i < 2; ++i) useri.xx[4 + i] = useri.xx[i];

		end = useri.option.end();
		for (it = useri.option.begin(); it != end; ++it)
		{
			if (0 <= (*it)->control->handle(useri.xx))
			{
				useri.active_variable = *it;
				select_control(useri.active_variable, useri.option);
				break;
			}
		}
		if (NULL != useri.active_variable) useri.active_variable->control->onclick(useri.xx);

	}

	if (cv::EVENT_MOUSEMOVE == ev && cv::EVENT_FLAG_LBUTTON == flags)
	{
		if (NULL != useri.active_variable) useri.active_variable->control->onmove(useri.xx);
	}

	if (cv::EVENT_LBUTTONUP == ev)
	{
		if (NULL != useri.active_variable)
		{
			useri.active_variable->control->onrelease(useri.xx);
			if (CTRL_TEXTBOX != useri.active_variable->control->type)
			{
				useri.active_variable->control->deselect();
				useri.active_variable = NULL;
			}
		}
	}

	// set previous position parameters
	for (i = 0; i < 2; ++i) useri.xx[2 + i] = useri.xx[i];
	useri.show();

}


void diffmicro_user_interface::show()
{
	std::list<ui_variable*>::iterator it, end;
	end = option.end();
	for (it = option.begin(); it != end; ++it)
	{
		(*it)->control->draw(this->panel);
	}

	imshow(name, panel);
}

int diffmicro_user_interface::keyboard_refresh(int key)
{ 
	std::string txt;

	if (true == useri.all_setted()) return 27;
	else
	{
		if (0 < key)
		{
			if (NULL != useri.active_variable)
			{
				if (CTRL_TEXTBOX == useri.active_variable->control->type)
				{
					useri.active_variable->control->get_value(&txt);
					switch (key)
					{
					case 8: // backspace
						if (0 < txt.size()) txt.pop_back();
						break;
					default:
						txt.push_back(key);
						break;
					}
					
					useri.active_variable->control->set_value(&txt);
				}
			}

			useri.show();
		}
		return key;
	}
}

void diffmicro_user_interface::close_window()
{
	if (0<name.size())	cv::destroyWindow(name);
	name = "";
}
#endif // DIFFMICRO_WITH_OPENCV_GUI

#ifdef DIFFMICRO_WITH_OPENCV_GUI
void diffmicro_user_interface::init_gui()
{
	if (true == flg_gui_initialized) return;
	initialize();
	flg_gui_initialized = true;
}

/*!Interactive configuration window: the GUI helps to create/modify the file.
The user must press start to confirm the values (also when they come from a valid file).*/
static void run_configuration_window(std::string file_ui)
{
	ui_variable *var;
	bool flg;
	std::string file_check;

	// --set overrides apply to the file given on the command line only, not to the values edited in the window
	useri.cfg_overrides.clear();
	useri.init_gui();
	useri.variables_to_gui();
	flg = false;
	var = useri.get_variable(FLG_START); var->control->set_value(&flg);

	while (true)
	{
		while (false == useri.all_setted())
		{
			useri.show();
			waitkeyboard(100);
		}
		useri.gui_to_variables();

		// all_setted() only checks the form of the values (e.g. a folder exists, not that it contains images).
		// The values are checked with load() on a scratch copy, so that the user's file is written only with valid values.
		file_check = file_ui + ".check.tmp";
		flg = useri.save(file_check) && useri.load(file_check);
		std::remove(file_check.c_str());
		if (true == flg)
		{
			useri.save(file_ui);
			break;
		}

		// wait for the user to correct the values and press start again (instead of retrying the same values forever)
		std::cerr << "invalid settings (see the message above) : correct them and press start again" << std::endl;
		flg = false;
		var = useri.get_variable(FLG_START); var->control->set_value(&flg);
	}

	useri.close_window();
}
#endif // DIFFMICRO_WITH_OPENCV_GUI

bool start_gui(std::string file_ui, bool force_start_gui, bool &flg_gui_opened)
{
	std::string why, request;

	flg_gui_opened = false;

	if (false == force_start_gui)
	{
		// Non-interactive use: the configuration file was given on the command line.
		// An invalid file is an error. It must not enter the GUI loop: with "start 1" all_setted()
		// can be satisfied without a user (e.g. an empty image folder exists), so the loop would
		// never end and would rewrite the user's file on every pass.
		if (0 == file_ui.size())
		{
			std::cerr << "error : empty name of the configuration file" << std::endl;
			return false;
		}
		if (false == useri.load(file_ui))
		{
			std::cerr << "error : invalid configuration file \"" << file_ui << "\" (see the message above). Nothing done, the file was not modified." << std::endl;
			return false;
		}
		// "start 1": run with the values of the file, no window is created
		if (true == useri.flg_start) return true;
		// "start 0" in a valid file asks for the GUI
		request = "the configuration file \"" + file_ui + "\" asks for it (\"start 0\")";
	}
	else
	{
		request = "no configuration file or --gui on the command line";
	}

	if (false == gui_display_available(why))
	{
		std::cerr << "error : the interactive configuration window was requested (" << request << "), but " << why << "." << std::endl
			<< "        To run without windows use a valid configuration file with \"start 1\" : diffmicro <user.txt>" << std::endl;
		return false;
	}

#ifdef DIFFMICRO_WITH_OPENCV_GUI
	run_configuration_window(file_ui);
	flg_gui_opened = true;
	return true;
#else
	return false; // not reached: gui_display_available() is false without the GUI
#endif
}


bool diffmicro_user_interface::write_time_sequence_to_file()
{
	INDEX i, dim, j;
	std::ostringstream fout;
	bool flg_write_valid_image = false;

	dim = file_list.size();

	if (flg_valid_image.size() == dim) flg_write_valid_image = true;

	for (i = 0; i < dim; ++i)
	{
		fout << i << "\t";
		if (true == flg_write_valid_image)
		{
			if (true == flg_valid_image[i]) j = 1;
			else                            j = 0;
			fout << j << "\t";
		}
		fout << file_list[i] << std::endl;
	}

	// temporary name until the end of the run (outputs_commit)
	return output_write_text("time_sequence", time_sequence_filename, fout.str());
}

