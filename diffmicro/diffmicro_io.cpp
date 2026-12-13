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
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cstdio>


diffmicro_user_interface useri;

diffmicro_user_interface::diffmicro_user_interface()
{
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

/*!8 or 16-bit unsigned grayscale only: colour (3 / 4 channels, palette PNG), grey + alpha, signed, 32-bit and
floating-point images are refused with a message naming the file (no conversion).*/
static bool image_type_supported(const std::string &filename, const cv::Mat &img_cv)
{
	const char *depth_name[] = { "8-bit unsigned", "8-bit signed", "16-bit unsigned", "16-bit signed", "32-bit signed integer",
		"32-bit floating-point", "64-bit floating-point", "16-bit floating-point" };
	const int depth = img_cv.depth();
	if (1 != img_cv.channels())
	{
		std::cerr << "error : image " << filename << " has " << img_cv.channels() << " channels (colour, palette or grey + alpha image)"
			<< " : only 8 and 16-bit unsigned grayscale images are supported, convert the series to grayscale first" << std::endl;
		return false;
	}
	if ((CV_8U != depth) && (CV_16U != depth))
	{
		std::cerr << "error : image " << filename << " has " << ((depth >= 0 && depth < 8) ? depth_name[depth] : "unknown")
			<< " pixels : only 8 and 16-bit unsigned grayscale images are supported" << std::endl;
		return false;
	}
	return true;
}

bool load_image(std::string &filename, INDEX &dimy, INDEX &dimx, bool read_im, unsigned short im[], bool flg_display)
{
	INDEX i, j;
	cv::Mat img_cv;

	// IMREAD_UNCHANGED: no conversion (IMREAD_ANYDEPTH alone turned colour images into grey silently)
	img_cv = cv::imread(filename, cv::IMREAD_UNCHANGED);

	if (!img_cv.data)                              // Check for invalid input
	{
		std::cerr << "Could not open or find image : " << filename << std::endl;
		return false;
	}
	if (false == image_type_supported(filename, img_cv)) return false;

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

