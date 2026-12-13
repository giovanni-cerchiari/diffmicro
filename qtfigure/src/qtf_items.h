/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtf_items.h: what can be drawn on a figure besides the bound image (successors of the overlays of
display_opencv/overlay_opencv.h): curves (scatter), bar plots, texts, axis labels, and the regions of interest.
*/
#ifndef QTFIGURE_QTF_ITEMS_H
#define QTFIGURE_QTF_ITEMS_H

#include <QColor>

#include <string>
#include <vector>

#include "qtf_math.h"

namespace qtfigure {

/*!Marker styles (marker_type_opencv): circle, square, cross (an "x", as draw_cross), triangle, diamond.*/
enum marker_type
{
	MARKER_NONE = 0,
	MARKER_CIRCLE = 1,
	MARKER_RECTANGLE = 2,
	MARKER_CROSS = 3,
	MARKER_TRIANGLE = 4,
	MARKER_DIAMOND = 5
};

/*!line_type_opencv*/
enum line_type
{
	LINE_NONE = 0,
	LINE_NORMAL = 1
};

/*!Bar styles (bar_type_opencv): filled, outline, filled with a black outline, top line only.
A bar extends from the midpoint with the previous x to the midpoint with the next x (as draw_*_bar), so the bars
follow uneven x spacings; the first and last bars are symmetric.*/
enum bar_type
{
	BAR_NONE = 0,
	BAR_SOLID = 1,
	BAR_EDGE = 2,
	BAR_SOLIDEDGE = 3,
	BAR_TOPLINE = 4
};

/*!A curve y(x), drawn in array order (successor of scatter_opencv).
Data: either the external arrays x, y (dimpoint values; the figure reads them at every show(), so an external update
followed by show() redraws the curve, as with the OpenCV library; the memory stays owned by the caller), or, if x is
nullptr, the vectors xdata / ydata owned by the object. errx / erry (optional, external arrays of the same length,
also with owned data) are drawn as error bars.
Non-finite values (and values <= 0 on a log axis) leave a gap.*/
struct scatter
{
	unsigned int dimpoint = 0;
	const double *x = nullptr;
	const double *y = nullptr;
	const double *errx = nullptr;
	const double *erry = nullptr;
	std::vector<double> xdata;
	std::vector<double> ydata;

	int marker_size = 4;
	int line_thickness = 2;
	int line_type = LINE_NORMAL;
	/*!invalid colour: one of the default plot colours is assigned*/
	QColor color;
	/*!the curve appears in the legend only with a label*/
	std::string label;

	void set_marker_type(int type) { if (type >= MARKER_NONE && type <= MARKER_DIAMOND) marker_type = type; }
	int get_marker_type() const { return marker_type; }
	/*!stores the data in the object (x = nullptr)*/
	void set_data(std::vector<double> xs, std::vector<double> ys) { x = nullptr; y = nullptr; xdata = std::move(xs); ydata = std::move(ys); }

	int marker_type = MARKER_TRIANGLE;
};

/*!Bar plot (successor of barplot_opencv). Same data rules as scatter.*/
struct barplot
{
	unsigned int dimpoint = 0;
	const double *x = nullptr;
	const double *y = nullptr;
	const double *errx = nullptr;
	const double *erry = nullptr;
	std::vector<double> xdata;
	std::vector<double> ydata;

	QColor color;
	std::string label;

	void set_bar_type(int type) { if (type >= BAR_NONE && type <= BAR_TOPLINE) bar_type = type; }
	int get_bar_type() const { return bar_type; }
	void set_data(std::vector<double> xs, std::vector<double> ys) { x = nullptr; y = nullptr; xdata = std::move(xs); ydata = std::move(ys); }

	int bar_type = BAR_SOLID;
};

/*!Text drawn on the figure (successor of text_relative_opencv / text_absolute_opencv).
relative: x in fractions of the plot area (0,0 = top left, 1,1 = bottom right); absolute: x in data coordinates.*/
struct text_overlay
{
	std::string text;
	double x[2] = { 0.05, 0.05 };
	/*!1.0 = default font size of the figure; 0.6 was the default of the OpenCV library*/
	double font_scale = 1.0;
	int thickness = 2;
	QColor color = QColor(255, 255, 255);
	bool relative = true;
	/*!draws on a dark box (readable on any image)*/
	bool background = true;
};
struct text_relative : public text_overlay { text_relative() { relative = true; } };
struct text_absolute : public text_overlay { text_absolute() { relative = false; } };

/*!Axis labels (the part of axes_opencv that the user set: xlabel, ylabel).*/
struct axes
{
	std::string xlabel;
	std::string ylabel;
	std::string title;
};

/*!Kinds of region of interest / marks (successors of circle_opencv, rectangle_opencv, contour_opencv).*/
enum roi_type
{
	ROI_CIRCLE = 0,      //!<pts[0] centre, pts[1] a point of the circle (x0, y0, x1, y1 of circle_opencv)
	ROI_RECTANGLE = 1,   //!<pts[0], pts[1] opposite corners
	ROI_POLYGON = 2,     //!<closed freehand contour, pts = vertices
	ROI_CONTOUR = 3,     //!<iso-value points (shift + click, equipoints), value = the iso value
	ROI_POINTS = 4,      //!<manual points (ctrl + shift + click or point tool, Enter commits)
	ROI_PINNED = 5       //!<pinned read-out point (plot mode click), pts[0]
};

const char *roi_type_name(int type);

struct roi
{
	int id = -1;
	int type = ROI_CIRCLE;
	std::vector<point> pts;
	/*!iso value of a contour; for a fitted circle the rms distance of the points from it*/
	double value = 0.0;
	QColor color;
	std::string label;
	double radius() const;
	/*!true for the kinds whose points can be fitted with a circle (contour, points, polygon)*/
	bool point_set() const { return ROI_CONTOUR == type || ROI_POINTS == type || ROI_POLYGON == type; }
	/*!true for the kinds with an inside (statistics)*/
	bool has_area() const { return ROI_CIRCLE == type || ROI_RECTANGLE == type || ROI_POLYGON == type; }
};

} // namespace qtfigure

#endif
