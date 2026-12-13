/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "qtf_math.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qtfigure {

roi_stats stats_accumulator::result() const
{
	roi_stats s;
	s.n_pixel = n;
	s.mean = avg;
	double var = sq - avg * avg;
	s.stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
	s.integral = avg * (double)(n);
	return s;
}

namespace {

/*!Range of indices i with i*s in [lo, hi] (inclusive) clipped to [0, dim-1]; false if empty.*/
bool index_range(unsigned int dim, double s, double lo, double hi, unsigned int &start, unsigned int &end)
{
	if (0 == dim || !(s > 0.0) || !(lo <= hi)) return false;
	double a = std::floor(lo / s);
	double b = std::ceil(hi / s);
	if (b < 0.0) return false;
	if (a > (double)(dim - 1)) return false;
	start = (a < 0.0) ? 0u : (unsigned int)(a);
	end = (b > (double)(dim - 1)) ? dim - 1 : (unsigned int)(b);
	return start <= end;
}

} // namespace

std::vector<std::uint64_t> pixels_in_circle(const image_geometry &g, double cx, double cy, double r)
{
	std::vector<std::uint64_t> out;
	unsigned int i0, i1, j0, j1;
	if (!(r >= 0.0)) return out;
	if (!index_range(g.dimx, g.sx, cx - r, cx + r, i0, i1)) return out;
	if (!index_range(g.dimy, g.sy, cy - r, cy + r, j0, j1)) return out;
	const double r2 = r * r;
	for (unsigned int j = j0; j <= j1; ++j)
	{
		double y2 = (double)(j) * g.sy - cy;
		y2 *= y2;
		for (unsigned int i = i0; i <= i1; ++i)
		{
			double x2 = (double)(i) * g.sx - cx;
			if (r2 >= x2 * x2 + y2) out.push_back((std::uint64_t)(j) * g.dimx + i);
		}
	}
	return out;
}

std::vector<std::uint64_t> pixels_in_rectangle(const image_geometry &g, double x0, double y0, double x1, double y1)
{
	std::vector<std::uint64_t> out;
	double xa = std::min(x0, x1), xb = std::max(x0, x1);
	double ya = std::min(y0, y1), yb = std::max(y0, y1);
	unsigned int i0, i1, j0, j1;
	if (!index_range(g.dimx, g.sx, xa, xb, i0, i1)) return out;
	if (!index_range(g.dimy, g.sy, ya, yb, j0, j1)) return out;
	for (unsigned int j = j0; j <= j1; ++j)
	{
		double y = (double)(j) * g.sy;
		if (y < ya || y > yb) continue;
		for (unsigned int i = i0; i <= i1; ++i)
		{
			double x = (double)(i) * g.sx;
			if (x >= xa && x <= xb) out.push_back((std::uint64_t)(j) * g.dimx + i);
		}
	}
	return out;
}

bool point_in_polygon(double px, double py, const std::vector<point> &poly)
{
	const size_t n = poly.size();
	if (0 == n) return false;
	if (1 == n) return (px == poly[0].x && py == poly[0].y);
	// on an edge (boundary included)
	for (size_t k = 0; k < n; ++k)
	{
		const point &a = poly[k];
		const point &b = poly[(k + 1) % n];
		double cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
		if (0.0 == cross &&
			px >= std::min(a.x, b.x) && px <= std::max(a.x, b.x) &&
			py >= std::min(a.y, b.y) && py <= std::max(a.y, b.y))
			return true;
	}
	// crossing number (half-open rule on y)
	bool inside = false;
	for (size_t k = 0, l = n - 1; k < n; l = k++)
	{
		const point &a = poly[k];
		const point &b = poly[l];
		if ((a.y > py) != (b.y > py))
		{
			double xc = a.x + (py - a.y) * (b.x - a.x) / (b.y - a.y);
			if (px < xc) inside = !inside;
		}
	}
	return inside;
}

std::vector<std::uint64_t> pixels_in_polygon(const image_geometry &g, const std::vector<point> &poly)
{
	std::vector<std::uint64_t> out;
	if (poly.empty()) return out;
	double xa = poly[0].x, xb = poly[0].x, ya = poly[0].y, yb = poly[0].y;
	for (const point &p : poly)
	{
		xa = std::min(xa, p.x); xb = std::max(xb, p.x);
		ya = std::min(ya, p.y); yb = std::max(yb, p.y);
	}
	unsigned int i0, i1, j0, j1;
	if (!index_range(g.dimx, g.sx, xa, xb, i0, i1)) return out;
	if (!index_range(g.dimy, g.sy, ya, yb, j0, j1)) return out;
	for (unsigned int j = j0; j <= j1; ++j)
		for (unsigned int i = i0; i <= i1; ++i)
			if (point_in_polygon((double)(i) * g.sx, (double)(j) * g.sy, poly))
				out.push_back((std::uint64_t)(j) * g.dimx + i);
	return out;
}

roi_stats stats_of_pixels(const double *data, const std::vector<std::uint64_t> &pixels)
{
	stats_accumulator acc;
	if (nullptr != data)
		for (std::uint64_t k : pixels) acc.add(data[k]);
	return acc.result();
}

roi_stats circle_stats(const image_geometry &g, const double *data, double cx, double cy, double r)
{
	return stats_of_pixels(data, pixels_in_circle(g, cx, cy, r));
}

roi_stats rectangle_stats(const image_geometry &g, const double *data, double x0, double y0, double x1, double y1)
{
	return stats_of_pixels(data, pixels_in_rectangle(g, x0, y0, x1, y1));
}

roi_stats polygon_stats(const image_geometry &g, const double *data, const std::vector<point> &poly)
{
	return stats_of_pixels(data, pixels_in_polygon(g, poly));
}

namespace {

/*!Gaussian elimination with partial pivoting of a 3x3 system; returns false if singular.*/
bool solve3(double m[3][3], double v[3], double out[3])
{
	double a[3][4];
	for (int j = 0; j < 3; ++j)
	{
		for (int i = 0; i < 3; ++i) a[j][i] = m[j][i];
		a[j][3] = v[j];
	}
	for (int c = 0; c < 3; ++c)
	{
		int p = c;
		for (int j = c + 1; j < 3; ++j) if (std::fabs(a[j][c]) > std::fabs(a[p][c])) p = j;
		if (std::fabs(a[p][c]) < 1e-14) return false;
		if (p != c) for (int i = 0; i < 4; ++i) std::swap(a[p][i], a[c][i]);
		for (int j = c + 1; j < 3; ++j)
		{
			double f = a[j][c] / a[c][c];
			for (int i = c; i < 4; ++i) a[j][i] -= f * a[c][i];
		}
	}
	for (int c = 2; c >= 0; --c)
	{
		double s = a[c][3];
		for (int i = c + 1; i < 3; ++i) s -= a[c][i] * out[i];
		out[c] = s / a[c][c];
	}
	return true;
}

} // namespace

bool circle_fit(const std::vector<point> &pts, double &cx, double &cy, double &r)
{
	cx = 0.0; cy = 0.0; r = 0.0;
	const size_t n = pts.size();
	if (n < 3) return false;
	// mean position and mean distance (incremental averages as in circonference_fit)
	double avg[2] = { 0.0, 0.0 };
	for (size_t i = 0; i < n; ++i)
	{
		double c2 = 1.0 / (double)(i + 1);
		double c1 = c2 * (double)(i);
		avg[0] = c1 * avg[0] + c2 * pts[i].x;
		avg[1] = c1 * avg[1] + c2 * pts[i].y;
	}
	double avgr = 0.0;
	for (size_t i = 0; i < n; ++i)
	{
		double c2 = 1.0 / (double)(i + 1);
		double c1 = c2 * (double)(i);
		double dx = pts[i].x - avg[0], dy = pts[i].y - avg[1];
		avgr = c1 * avgr + c2 * std::sqrt(dx * dx + dy * dy);
	}
	if (0.00000000001 > avgr) return false;
	// normal equations of  [1, 2x, 2y] . (c, a, b) = x^2 + y^2
	double m[3][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
	double v[3] = { 0, 0, 0 };
	for (size_t i = 0; i < n; ++i)
	{
		double x = (pts[i].x - avg[0]) / avgr;
		double y = (pts[i].y - avg[1]) / avgr;
		double row[3] = { 1.0, 2.0 * x, 2.0 * y };
		double rhs = x * x + y * y;
		for (int a = 0; a < 3; ++a)
		{
			for (int b = 0; b < 3; ++b) m[a][b] += row[a] * row[b];
			v[a] += row[a] * rhs;
		}
	}
	double par[3];
	if (!solve3(m, v, par)) return false;
	double r2 = par[0] + par[1] * par[1] + par[2] * par[2];
	if (r2 < 0.0) return false;
	r = std::sqrt(r2) * avgr;
	cx = par[1] * avgr + avg[0];
	cy = par[2] * avgr + avg[1];
	return true;
}

double equipoints_estimate_deviation(unsigned int dimx, unsigned int dimy, const double *mat, double val, unsigned int windowside)
{
	// faithful port of contour.h (including its search window and the first 2*windowside sorted values)
	unsigned int windowborder = (windowside - 1) / 2;
	if (dimx < 2 * (windowborder + 1) + 1 || dimy < 2 * (windowborder + 1) + 1)
		return 0.0;
	unsigned int xbegin = windowborder + 1, xend = dimx - (windowborder + 1);
	unsigned int ybegin = windowborder + 1, yend = dimy - (windowborder + 1);
	double similarity = std::fabs(mat[ybegin * dimx + xbegin] - val);
	unsigned int i = xbegin, j = ybegin;
	for (unsigned int y = ybegin; y < yend; ++y)
	{
		const double *row = &(mat[(std::uint64_t)(y) * dimx]);
		for (unsigned int x = xbegin; x < xend; ++x)
		{
			if (similarity > std::fabs(row[x] - val))
			{
				similarity = std::fabs(row[x] - val);
				i = x; j = y;
			}
		}
	}
	i -= windowborder;
	j -= windowborder;
	std::vector<double> e(windowside * windowside);
	for (unsigned int y = 0; y < windowside; ++y)
		for (unsigned int x = 0; x < windowside; ++x)
			e[y * windowside + x] = mat[(std::uint64_t)(y + j) * dimx + (x + i)];
	std::sort(e.begin(), e.end());
	double mx = e[0], mn = e[0];
	unsigned int lim = std::min<unsigned int>(2 * windowside, (unsigned int)(e.size()));
	for (unsigned int k = 1; k < lim; ++k)
	{
		if (e[k] > mx) mx = e[k];
		if (e[k] < mn) mn = e[k];
	}
	if (std::fabs(mx - val) > std::fabs(val - mn)) return std::fabs(mx - val);
	return std::fabs(mn - val);
}

std::vector<std::pair<unsigned int, unsigned int>> equipoints(unsigned int dimx, unsigned int dimy, const double *mat, double val, double deviation)
{
	std::vector<std::pair<unsigned int, unsigned int>> out;
	if (nullptr == mat || 0 == dimx || 0 == dimy) return out;
	if (0 > deviation) deviation = equipoints_estimate_deviation(dimx, dimy, mat, val, 3);
	for (unsigned int y = 0; y < dimy; ++y)
	{
		const double *row = &(mat[(std::uint64_t)(y) * dimx]);
		for (unsigned int x = 0; x < dimx; ++x)
			if (deviation >= std::fabs(row[x] - val)) out.emplace_back(x, y);
	}
	return out;
}

bool finite_min_max(std::uint64_t n, const double *data, double &mn, double &mx)
{
	bool found = false;
	mn = 0.0; mx = 0.0;
	if (nullptr == data) return false;
	for (std::uint64_t k = 0; k < n; ++k)
	{
		double v = data[k];
		if (!std::isfinite(v)) continue;
		if (!found) { mn = mx = v; found = true; continue; }
		if (v < mn) mn = v;
		if (v > mx) mx = v;
	}
	return found;
}

histogram make_histogram(std::uint64_t n, const double *data, unsigned int nbins, double lo, double hi)
{
	histogram h;
	h.lo = lo; h.hi = hi;
	if (0 == nbins) nbins = 1;
	h.counts.assign(nbins, 0);
	if (nullptr == data) return h;
	double w = (hi - lo) / (double)(nbins);
	for (std::uint64_t k = 0; k < n; ++k)
	{
		double v = data[k];
		if (!std::isfinite(v) || v < lo || v > hi) continue;
		std::int64_t b = (w > 0.0) ? (std::int64_t)((v - lo) / w) : 0;
		if (b >= (std::int64_t)(nbins)) b = nbins - 1;
		if (b < 0) b = 0;
		++h.counts[(size_t)(b)];
		++h.total;
	}
	return h;
}

namespace {

/*!value of the order statistic r (0-based) from the histogram: the c values of a bin are spread uniformly over it*/
double order_statistic(const histogram &h, std::uint64_t r)
{
	const double w = h.bin_width();
	std::uint64_t cum = 0;
	for (size_t b = 0; b < h.counts.size(); ++b)
	{
		std::uint64_t c = h.counts[b];
		if (0 == c) continue;
		if (cum + c > r) return h.lo + ((double)(b) + ((double)(r - cum) + 0.5) / (double)(c)) * w;
		cum += c;
	}
	return h.hi;
}

} // namespace

double histogram_percentile(const histogram &h, double p)
{
	if (0 == h.total || h.counts.empty()) return h.lo;
	p = std::min(100.0, std::max(0.0, p));
	// numpy "linear": interpolation between the order statistics floor(rank) and floor(rank) + 1
	double rank = p / 100.0 * (double)(h.total - 1);
	std::uint64_t r0 = (std::uint64_t)(std::floor(rank));
	double frac = rank - (double)(r0);
	double v0 = order_statistic(h, r0);
	if (frac <= 0.0 || r0 + 1 >= h.total) return v0;
	return v0 + frac * (order_statistic(h, r0 + 1) - v0);
}

bool percentile_range(std::uint64_t n, const double *data, double p_low, double p_high, double &lo, double &hi, unsigned int nbins)
{
	double mn, mx;
	if (!finite_min_max(n, data, mn, mx)) return false;
	if (mn == mx) { lo = mn; hi = mx; return true; }
	histogram h = make_histogram(n, data, nbins, mn, mx);
	lo = std::max(mn, histogram_percentile(h, p_low));
	hi = std::min(mx, histogram_percentile(h, p_high));
	if (0.0 >= p_low) lo = mn;
	if (100.0 <= p_high) hi = mx;
	return true;
}

bool minmax_trackbar_state::set(int new_lo, int new_hi)
{
	if (0 <= new_lo && new_lo < new_hi && new_hi <= steps)
	{
		lo = new_lo;
		hi = new_hi;
		return true;
	}
	return false;
}

void minmax_trackbar_state::shift(int delta)
{
	set(lo + delta, hi + delta);
}

void minmax_trackbar_state::range(double begin, double end, double &mn, double &mx) const
{
	double step = (end - begin) / (double)(steps);
	mn = (double)(lo) * step + begin;
	mx = (double)(hi) * step + begin;
}

void grid_shape(unsigned int n, unsigned int width, unsigned int height, unsigned int &columns, unsigned int &rows)
{
	if (0 == n) { columns = 0; rows = 0; return; }
	unsigned int xdiv = n, ydiv = 1;
	unsigned int w = width / xdiv, h = height / ydiv;
	while (w < h && ydiv < n)
	{
		ydiv += 1;
		xdiv = (unsigned int)(std::ceil((float)(n) / (float)(ydiv)));
		w = width / xdiv;
		h = height / ydiv;
	}
	columns = xdiv;
	rows = ydiv;
}

void angular_average(const image_geometry &g, const double *data, double cx, double cy, double dr, double rmax,
	std::vector<double> &radius, std::vector<double> &mean, std::vector<std::uint64_t> *count)
{
	radius.clear(); mean.clear();
	if (count) count->clear();
	if (nullptr == data || !(dr > 0.0) || !(rmax > 0.0)) return;
	size_t nr = (size_t)(std::ceil(rmax / dr));
	std::vector<double> sum(nr, 0.0);
	std::vector<std::uint64_t> cnt(nr, 0);
	std::vector<std::uint64_t> pix = pixels_in_circle(g, cx, cy, rmax);
	for (std::uint64_t k : pix)
	{
		double x = (double)(k % g.dimx) * g.sx - cx;
		double y = (double)(k / g.dimx) * g.sy - cy;
		size_t b = (size_t)(std::sqrt(x * x + y * y) / dr);
		if (b >= nr) continue;
		sum[b] += data[k];
		++cnt[b];
	}
	radius.resize(nr);
	mean.resize(nr);
	for (size_t b = 0; b < nr; ++b)
	{
		radius[b] = ((double)(b) + 0.5) * dr;
		mean[b] = cnt[b] ? sum[b] / (double)(cnt[b]) : std::numeric_limits<double>::quiet_NaN();
	}
	if (count) *count = cnt;
}

} // namespace qtfigure
