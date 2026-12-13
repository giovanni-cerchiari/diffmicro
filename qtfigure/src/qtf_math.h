/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtf_math.h: the numerical part of qtfigure, plain C++17 without Qt (testable alone).
Coordinate convention of the whole library: an image of dimx x dimy pixels stored row major (pixel (i, j) at
data[j * dimx + i]) with physical pixel size (sx, sy) (figure::setscale) has the centre of pixel (i, j) at
(i * sx, j * sy). The pixel covers [i - 1/2, i + 1/2) * sx; the value under a point (x, y) is the pixel
i = round(x / sx), j = round(y / sy) (std::round, as mouse_opencv::draw did).
*/
#ifndef QTFIGURE_QTF_MATH_H
#define QTFIGURE_QTF_MATH_H

#include <cstdint>
#include <vector>

namespace qtfigure {

struct point
{
	double x = 0.0;
	double y = 0.0;
};

/*!Statistics of the pixels inside a region of interest.*/
struct roi_stats
{
	std::uint64_t n_pixel = 0;
	double mean = 0.0;
	/*!population standard deviation (divided by n), as circle_opencv::average*/
	double stddev = 0.0;
	/*!mean * n_pixel ("integ" of circle_opencv::drawtext)*/
	double integral = 0.0;
};

/*!Accumulator with the incremental formulas of circle_opencv::average (overlay_opencv.cpp):
avg = n/(n+1) avg + v/(n+1), sq = n/(n+1) sq + v^2/(n+1), stddev = sqrt(sq - avg^2).
Pixels are added in row-major order (j outer, i inner) as in the original, so the results agree bit for bit
for the same pixel set. Difference: a negative sq - avg^2 (rounding, constant region) gives 0 instead of NaN.*/
struct stats_accumulator
{
	std::uint64_t n = 0;
	double avg = 0.0;
	double sq = 0.0;
	void add(double v)
	{
		double c1 = (double)(n);
		++n;
		double c2 = 1.0 / (double)(n);
		c1 *= c2;
		avg = c1 * avg + c2 * v;
		sq = c1 * sq + c2 * v * v;
	}
	roi_stats result() const;
};

/*!Image dimensions and pixel size used by the ROI functions.*/
struct image_geometry
{
	unsigned int dimx = 0;
	unsigned int dimy = 0;
	double sx = 1.0;
	double sy = 1.0;
};

/*!Pixel-inclusion rules (centre of the pixel inside the shape, boundary included):
circle    (i sx - cx)^2 + (j sy - cy)^2 <= r^2         (exactly circle_opencv::average with scale 1)
rectangle min(x0,x1) <= i sx <= max(x0,x1) and the same for y
polygon   centre inside the closed polygon (crossing number, even-odd) or on one of its edges
Pixels outside the image are never counted. The index lists are row major (ascending j, then i).*/
std::vector<std::uint64_t> pixels_in_circle(const image_geometry &g, double cx, double cy, double r);
std::vector<std::uint64_t> pixels_in_rectangle(const image_geometry &g, double x0, double y0, double x1, double y1);
std::vector<std::uint64_t> pixels_in_polygon(const image_geometry &g, const std::vector<point> &poly);

/*!Statistics of data over a list of pixel indices (in the given order).*/
roi_stats stats_of_pixels(const double *data, const std::vector<std::uint64_t> &pixels);

roi_stats circle_stats(const image_geometry &g, const double *data, double cx, double cy, double r);
roi_stats rectangle_stats(const image_geometry &g, const double *data, double x0, double y0, double x1, double y1);
roi_stats polygon_stats(const image_geometry &g, const double *data, const std::vector<point> &poly);

/*!true if (px, py) is inside the polygon or on one of its edges (the polygon is closed implicitly).*/
bool point_in_polygon(double px, double py, const std::vector<point> &poly);

/*!Algebraic least-squares circle through points: port of circonference_fit (cpp-routine/my_math.h): the points are
centred on their mean and scaled by their mean distance, then x^2 + y^2 = c + 2 a x + 2 b y is solved in the least
squares sense (normal equations), r = sqrt(c + a^2 + b^2). Returns false (cx = cy = r = 0) with fewer than 3 points,
coincident points, a singular system or a negative r^2.*/
bool circle_fit(const std::vector<point> &pts, double &cx, double &cy, double &r);

/*!Port of equipoints_estimate_deviation (cpp-routine/contour.h, window side 3 as used by equipoints):
deviation that selects the pixels "equal" to val (iso-value contour).*/
double equipoints_estimate_deviation(unsigned int dimx, unsigned int dimy, const double *mat, double val, unsigned int windowside = 3);
/*!Port of equipoints: pixels with |mat - val| <= deviation (deviation < 0: estimated as above), row major.
Returned as pixel indices (i, j).*/
std::vector<std::pair<unsigned int, unsigned int>> equipoints(unsigned int dimx, unsigned int dimy, const double *mat, double val, double deviation = -1.0);

/*!Minimum and maximum of the finite values (NaN and inf skipped). Returns false if there is none.*/
bool finite_min_max(std::uint64_t n, const double *data, double &mn, double &mx);

/*!Histogram of the finite values in [lo, hi] with nbins bins (values outside are not counted).*/
struct histogram
{
	double lo = 0.0;
	double hi = 1.0;
	std::vector<std::uint64_t> counts;
	std::uint64_t total = 0;
	double bin_width() const { return counts.empty() ? 0.0 : (hi - lo) / (double)(counts.size()); }
};
histogram make_histogram(std::uint64_t n, const double *data, unsigned int nbins, double lo, double hi);
/*!Percentile p (0..100) estimated from the histogram, numpy "linear" definition (rank p/100 (N-1)), interpolated
inside the bin. Error below one bin width.*/
double histogram_percentile(const histogram &h, double p);
/*!Low and high percentiles of the finite values of data (histogram with nbins bins between min and max).*/
bool percentile_range(std::uint64_t n, const double *data, double p_low, double p_high, double &lo, double &hi, unsigned int nbins = 65536);

/*!The min-max trackbar of window_display_opencv (minmax_trackbar_opencv): the full range [begin, end] is divided in
steps; the handles lo < hi (0 <= lo, hi <= steps) select [begin + lo step, begin + hi step]. The middle handle moves
both (shift). set() keeps the rules of minmax_trackbar::set_value (rejects lo >= hi or values outside 0..steps).*/
struct minmax_trackbar_state
{
	int steps = 32;
	int lo = 0;
	int hi = 32;
	bool set(int new_lo, int new_hi);
	void shift(int delta);
	int middle() const { return (hi - lo) / 2 + lo; }
	void range(double begin, double end, double &mn, double &mx) const;
};

/*!Grid of n figures as figure_grid (figure_opencv.cpp): start with n columns and add rows while the cells are
taller than wide. width / height: available area.*/
void grid_shape(unsigned int n, unsigned int width, unsigned int height, unsigned int &columns, unsigned int &rows);

/*!Azimuthal (angular) average of an image around (cx, cy), rings of width dr (physical units) up to rmax:
ring k holds the pixels with k dr <= distance < (k+1) dr. Returns the mean per ring (NaN for empty rings) and the
ring centres. Built-in analysis (successor of ANGULAR_AVERAGER_ANALYSIS_OPENCV, which was declared but not written).*/
void angular_average(const image_geometry &g, const double *data, double cx, double cy, double dr, double rmax,
	std::vector<double> &radius, std::vector<double> &mean, std::vector<std::uint64_t> *count = nullptr);

} // namespace qtfigure

#endif
