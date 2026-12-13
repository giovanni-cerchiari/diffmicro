/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtfigure.h: the whole library (include this one), and the figure registry and environment functions that
replace display_opencv/figure_opencv.h and keyboard_opencv.h.

All functions must be called in the GUI thread. A QApplication must exist before the first figure is created:
create it in main() (normal Qt program) or call init_figure_environment() (programs without their own Qt main loop).
*/
#ifndef QTFIGURE_QTFIGURE_H
#define QTFIGURE_QTFIGURE_H

#include <list>
#include <string>
#include <vector>

#include "qtf_math.h"
#include "qtf_items.h"
#include "qtf_figure.h"
#include "qtf_panels.h"

class QWidget;

namespace qtfigure {

/*!Window holding several figures in a grid (figure_grid).*/
class figure_grid_window;

// ---- registry (figure_opencv.h) -----------------------------------------------------------------------------
/*!Figure with this name: existing, or created (id = first free id).*/
figure &figure_by_name(const std::string &name);
/*!nullptr if no figure has this id / name*/
figure *find_figure(int id);
figure *find_figure(const std::string &name);
/*!Existing figure with this id, or a new one ("figure<id>", id = first free id: as open_figure, the requested id
is not used for a new figure)*/
figure &open_figure(int id = -1);
/*!New figure bound to an image, square pixels, shown (new_figure)*/
figure &new_figure(unsigned int dimx, unsigned int dimy, const double *img);
/*!New figure with 1..3 channels (images[c])*/
figure &new_figure(unsigned int dimx, unsigned int dimy, unsigned int dim_channel, const double *const *images);
/*!new_figure_t of convert_figure.h: copies dimx * dimy values of any type into buffer (doubles, owned by the caller,
kept alive while the figure shows it) and opens a figure on it.*/
template <typename T>
figure &new_figure_t(unsigned int dimx, unsigned int dimy, const T *img, double *buffer)
{
	const std::uint64_t n = (std::uint64_t)(dimx) * dimy;
	for (std::uint64_t k = 0; k < n; ++k) buffer[k] = (double)(img[k]);
	return new_figure(dimx, dimy, buffer);
}
/*!plot(id / figure, scatter / barplot): on figure id (new figure if -1 or not found); ownership taken; shown*/
figure &plot(int id_figure, scatter *s);
figure &plot(int id_figure, barplot *b);
figure &plot(figure *f, scatter *s);
figure &plot(figure *f, barplot *b);
void adapt_plot_area_to_function(figure &f, unsigned int dimpoint, const double *x, const double *y);
axes *get_axes(int id_figure);
axes *get_axes(figure *f);
/*!n new figures in a grid inside one window; their ids in id_figure. Returns the window (owned by the registry,
deleted with its last figure or by close_figure_environment).*/
QWidget *figure_grid(unsigned int n_figure, std::list<int> &id_figure);
void delete_figure(int id);
void delete_figures();
/*!All figures, in creation order*/
std::vector<figure *> figure_list();
/*!The figure last created, clicked or entered by the mouse (active_figure); nullptr if none*/
figure *active_figure();
void set_active_figure(figure *f);

/*!Plays a 3-D stack (vol[c] + k * dimx * dimy) in a new figure with a frame player started at the given frame time.
Unlike the OpenCV version it does not block and does not delete the figure at the end: the figure stays, with the
player (slider, play/pause, frame rate). Returns the figure.*/
figure &volume_movie(unsigned int dimx, unsigned int dimy, unsigned int dimz, unsigned int n_channels, const double *const *vol, int frame_time_step_ms);

// ---- environment (figure_opencv.h, keyboard_opencv.h) -------------------------------------------------------
/*!Creates a QApplication if none exists (for programs without their own Qt main loop). Returns false if no Qt
platform can be used (e.g. no display and QT_QPA_PLATFORM not set to offscreen); then no figure may be created.*/
bool init_figure_environment();
/*!Deletes all figures and grid windows (and the QApplication if init_figure_environment created it).*/
void close_figure_environment();
bool figure_environment_ready();

/*!keyboard_opencv refresh functions: refresh(key) is called after each wait of waitkeyboard with the last key
pressed in a figure (-1 if none); waitkeyboard returns when it gives 27 (ESC).*/
int refresh_idle(int key);
int refresh_exit(int key);
extern int (*refresh)(int key);
/*!Runs the Qt event loop: delay_ms > 0: for delay_ms milliseconds (or until a key), then refresh(key);
delay_ms == 0: until a key. Repeats until refresh returns 27, or all figures are closed.
With refresh = refresh_exit (as diffmicro GRAPH_MODE) it is a single pass of delay_ms.*/
void waitkeyboard(int delay_ms = 0);

} // namespace qtfigure

#endif
