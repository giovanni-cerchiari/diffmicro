/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

qtfigure_demo: shows every function of the qtfigure library on synthetic data and, if a diffmicro output folder is
given, on real outputs read with the diffmicro_format library.

  qtfigure_demo [diffmicro output folder]
  qtfigure_demo --screenshots <dir> [folder]    renders every tab to <dir>/<tab>.png and exits
                                                (use with QT_QPA_PLATFORM=offscreen to stay off the screen)
  qtfigure_demo --benchmark [side]              timings with a side x side image (default 4096)

Tabs: image (ROIs, contrast, analysis), stack (frame player), curves (log axes, markers, error bars, texts),
bars (bar styles, histogram), grid (figure_grid: RGB / 2-channel images, live view fed by a worker thread),
diffmicro (azimuthal averages vs lag and vs q, spectra with a player, image means, log), help (mouse and keys).
*/
#include "qtfigure.h"
#include "qcustomplot.h"

#ifdef QTFIGURE_DEMO_WITH_DMF
#include "dmf_outputs.h"
#endif

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QGridLayout>
#include <QLabel>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QSplitter>
#include <QTabWidget>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <thread>

using namespace qtfigure;

namespace {

// ---- synthetic data ----------------------------------------------------------------------------------------
/*!512 x 384 image: rings (as a power spectrum), a gradient, Gaussian spots and noise*/
std::vector<double> synthetic_image(unsigned int nx, unsigned int ny)
{
	std::vector<double> v((size_t)(nx) * ny);
	std::mt19937 rng(1);
	std::normal_distribution<double> noise(0.0, 0.05);
	const double cx = 0.45 * nx, cy = 0.5 * ny;
	for (unsigned int j = 0; j < ny; ++j)
		for (unsigned int i = 0; i < nx; ++i)
		{
			double r = std::hypot(i - cx, j - cy);
			double ring = std::exp(-(r - 90) * (r - 90) / 50.0) + 0.6 * std::exp(-(r - 140) * (r - 140) / 30.0);
			double spot = 0.7 * std::exp(-((i - 420.0) * (i - 420.0) + (j - 80.0) * (j - 80.0)) / 200.0)
				+ 0.8 * std::exp(-((i - 60.0) * (i - 60.0) + (j - 320.0) * (j - 320.0)) / 120.0);
			v[(size_t)(j) * nx + i] = ring + spot + 0.3 * (double)(i) / nx + noise(rng);
		}
	return v;
}

/*!stack of nz frames: two blobs moving on circles*/
std::vector<double> synthetic_stack(unsigned int nx, unsigned int ny, unsigned int nz)
{
	std::vector<double> v((size_t)(nx) * ny * nz);
	for (unsigned int k = 0; k < nz; ++k)
	{
		double a = 2 * M_PI * k / nz;
		double x1 = nx / 2 + 60 * std::cos(a), y1 = ny / 2 + 60 * std::sin(a);
		double x2 = nx / 2 + 30 * std::cos(-2 * a), y2 = ny / 2 + 30 * std::sin(-2 * a);
		for (unsigned int j = 0; j < ny; ++j)
			for (unsigned int i = 0; i < nx; ++i)
				v[((size_t)(k) * ny + j) * nx + i] = std::exp(-((i - x1) * (i - x1) + (j - y1) * (j - y1)) / 120.0)
					+ 0.7 * std::exp(-((i - x2) * (i - x2) + (j - y2) * (j - y2)) / 60.0) + 0.05 * std::sin(0.1 * i + 0.2 * k);
	}
	return v;
}

QWidget *labelled(QWidget *w, const QString &text)
{
	QWidget *box = new QWidget;
	QVBoxLayout *l = new QVBoxLayout(box);
	l->setContentsMargins(0, 0, 0, 0);
	QLabel *lab = new QLabel(text);
	lab->setWordWrap(true);
	l->addWidget(lab);
	l->addWidget(w, 1);
	return box;
}

/*!a figure of the registry placed inside a layout*/
figure &embedded(const std::string &name, QLayout *lay)
{
	figure &f = figure_by_name(name);
	lay->addWidget(&f);
	return f;
}

struct demo_data
{
	std::vector<double> image, stack, rgb[3], two[2], live, exec_map;
	std::vector<double> curve_x, curve_y[4], curve_err[4];
	std::atomic<bool> stop{ false };
	std::thread worker;
	// diffmicro outputs
	std::vector<double> means_x, means_y;
	std::vector<std::vector<double>> azh_vs_lag_y, azh_vs_q_y;
	std::vector<double> azh_lag_x, azh_q_x;
	std::vector<double> spectrum;
	std::vector<std::string> spectrum_files;
	std::vector<int> spectrum_lags;
};

// ---- tabs -----------------------------------------------------------------------------------------------------
QWidget *image_tab(demo_data &d)
{
	const unsigned int nx = 512, ny = 384;
	d.image = synthetic_image(nx, ny);
	QWidget *tab = new QWidget;
	QVBoxLayout *lay = new QVBoxLayout(tab);
	figure &f = embedded("image", lay);
	f.bind(nx, ny, d.image.data());
	f.setscale(1, 1);
	f.set_colormap(COLORMAP_VIRIDIS);
	f.get_axes().xlabel = "x (pixel)";
	f.get_axes().ylabel = "y (pixel)";
	f.refresh();
	// regions of interest of every kind (they can be dragged, deleted, fitted)
	f.add_circle(0.45 * nx, 0.5 * ny, 160);   // centred on the rings: see the angular average
	f.add_rectangle(380, 50, 460, 110);
	f.add_polygon({ { 40, 280 }, { 110, 290 }, { 95, 360 }, { 30, 350 } });
	int iso = f.add_contour(1.05);  // iso-value contour (Shift + click): the inner ring
	f.fit_circle(iso);              // "fit circle" of the ROI list
	for (int k = 0; k < 5; ++k) f.add_pending_point(300 + 12 * k, 300 + 6 * k * k / 4.0);
	f.commit_pending_points();      // manual points (Enter)
	f.pin_point(420, 80);           // plot-mode read-out
	f.select_roi(f.rois().front().id);
	register_builtin_analyses(f);
	// a plug-in written by the user of the library: peak position in the region
	f.register_analysis("peak", [](const analysis_input &in) {
		analysis_result r;
		double best = -1e300;
		std::uint64_t at = 0;
		for (auto k : in.pixels) if (in.data[k] > best) { best = in.data[k]; at = k; }
		r.values.push_back({ "max", std::to_string(best) });
		r.values.push_back({ "at (x, y)", std::to_string((at % in.geometry.dimx) * in.geometry.sx) + ", " + std::to_string((at / in.geometry.dimx) * in.geometry.sy) });
		return r;
	});
	f.run_analysis("angular average");
	f.show_side_panel(true);
	f.refresh();
	return labelled(tab, "2-D image bound to a double array: circle, rectangle, freehand polygon, iso-value contour "
		"with its fitted circle, manual points and a pinned read-out; contrast panel (auto / manual / percentiles, "
		"trackbar, colour map, colour bar, histogram), ROI list, analysis plug-ins.");
}

QWidget *stack_tab(demo_data &d)
{
	const unsigned int nx = 256, ny = 256, nz = 64;
	d.stack = synthetic_stack(nx, ny, nz);
	QWidget *tab = new QWidget;
	QVBoxLayout *lay = new QVBoxLayout(tab);
	figure &f = embedded("stack", lay);
	const double *ch[1] = { d.stack.data() };
	f.set_colormap(COLORMAP_JET);
	f.player()->set_stack(nx, ny, nz, 1, ch);
	f.player()->set_frame_rate(20);
	f.player()->set_frame(17);
	f.player()->play();
	return labelled(tab, "3-D stack (volume_movie): frame slider, play / pause, frame rate; the label \"t = k\" is a text overlay.");
}

QWidget *curves_tab(demo_data &d)
{
	QWidget *tab = new QWidget;
	QHBoxLayout *lay = new QHBoxLayout(tab);
	// structure-function-like curves D(q, tau) = A (1 - exp(-tau / tau_q)) + B on log axes, with error bars
	const int n = 60;
	d.curve_x.resize(n);
	for (int k = 0; k < n; ++k) d.curve_x[k] = std::pow(10.0, 0.05 * k);
	figure &f = embedded("curves", lay);
	const int markers[4] = { MARKER_CIRCLE, MARKER_RECTANGLE, MARKER_TRIANGLE, MARKER_DIAMOND };
	for (int c = 0; c < 4; ++c)
	{
		double tau = std::pow(10.0, 0.5 + 0.6 * c);
		d.curve_y[c].resize(n);
		d.curve_err[c].resize(n);
		for (int k = 0; k < n; ++k)
		{
			d.curve_y[c][k] = 1.0 - std::exp(-d.curve_x[k] / tau) + 0.01;
			d.curve_err[c][k] = 0.05 * d.curve_y[c][k];
		}
		scatter *s = new scatter;
		s->dimpoint = n;
		s->x = d.curve_x.data();
		s->y = d.curve_y[c].data();
		s->erry = d.curve_err[c].data();
		s->set_marker_type(markers[c]);
		s->label = "q = " + std::to_string(c + 1);
		f.plot(s);
	}
	scatter fit;
	std::vector<double> fx, fy;
	for (int k = 0; k < n; ++k) { fx.push_back(d.curve_x[k]); fy.push_back(0.5 * std::sqrt(d.curve_x[k]) / 10.0); }
	fit.set_data(fx, fy);
	fit.set_marker_type(MARKER_CROSS);
	fit.line_type = LINE_NONE;
	fit.label = "crosses, no line";
	f.plot(fit);
	f.set_log_x(true);
	f.set_log_y(true);
	f.get_axes().xlabel = "lag";
	f.get_axes().ylabel = "D(q, lag)";
	f.get_axes().title = "log axes, markers, error bars";
	text_relative *t = new text_relative;
	t->text = "relative text (0.05, 0.05)";
	f.add_text(t);
	text_absolute *a = new text_absolute;
	a->text = "absolute text at (30, 0.02)";
	a->x[0] = 30;
	a->x[1] = 0.02;
	a->color = QColor(200, 0, 0);
	a->background = false;
	f.add_text(a);
	f.refresh();
	f.reset_view();
	f.refresh();
	// linear plot with a pinned point
	figure &g = embedded("linear", lay);
	scatter s2;
	std::vector<double> x2, y2;
	for (int k = 0; k <= 100; ++k) { x2.push_back(0.1 * k); y2.push_back(std::sin(0.1 * k) * std::exp(-0.02 * k)); }
	s2.set_data(x2, y2);
	s2.set_marker_type(MARKER_NONE);
	s2.label = "sin(x) exp(-x/5)";
	g.plot(s2);
	g.get_axes().xlabel = "x";
	g.set_mouse_mode(MOUSE_PLOT);
	g.refresh();
	g.pin_point(1.6, 1.0);
	// a region on a plot: listed with the points of the curve inside (mean, std dev of y, x range)
	g.add_rectangle(2.5, -0.6, 5.5, 0.4);
	g.show_side_panel(true);
	g.refresh();
	return labelled(tab, "Curves (scatter): log / linear axes, legend, the five marker styles, error bars, relative and absolute "
		"texts. Right: plot mode, a click pins the nearest data point; a rectangle region with its curve statistics in the ROIs tab.");
}

QWidget *bars_tab(demo_data &d)
{
	QWidget *tab = new QWidget;
	QGridLayout *lay = new QGridLayout(tab);
	const char *names[4] = { "BAR_SOLID", "BAR_EDGE", "BAR_SOLIDEDGE", "BAR_TOPLINE" };
	std::vector<double> x = { 0, 1, 2, 3, 5, 6, 8, 9, 10 }, y = { 3, 5, 2, 7, 4, 6, 1, 3, 2 };
	for (int t = 0; t < 4; ++t)
	{
		figure &f = figure_by_name(std::string("bars ") + names[t]);
		barplot b;
		b.set_data(x, y);
		b.set_bar_type(t + 1);
		b.label = names[t];
		f.plot(b);
		f.get_axes().title = std::string(names[t]) + " (uneven x)";
		f.refresh();
		lay->addWidget(&f, t / 2, t % 2);
	}
	// histogram of the synthetic image as bars (the "read image histogram" window of GRAPH_MODE)
	figure &h = figure_by_name("histogram");
	double mn, mx;
	finite_min_max(d.image.size(), d.image.data(), mn, mx);
	histogram hist = make_histogram(d.image.size(), d.image.data(), 200, mn, mx);
	barplot hb;
	for (size_t k = 0; k < hist.counts.size(); ++k)
	{
		hb.xdata.push_back(mn + (k + 0.5) * hist.bin_width());
		hb.ydata.push_back((double)(hist.counts[k]));
	}
	hb.label = "image histogram";
	h.plot(hb);
	h.set_log_y(true);
	h.get_axes().xlabel = "value";
	h.get_axes().ylabel = "pixels";
	h.refresh();
	h.reset_view();
	h.refresh();
	lay->addWidget(&h, 0, 2, 2, 1);
	return labelled(tab, "Bar plots: the four bar styles of marker_draw_opencv (bars between midpoints, uneven spacing); "
		"histogram of the image on a log axis.");
}

QWidget *grid_tab(demo_data &d)
{
	const unsigned int nx = 200, ny = 150;
	for (int c = 0; c < 3; ++c) d.rgb[c].resize(nx * ny);
	for (int c = 0; c < 2; ++c) d.two[c].resize(nx * ny);
	d.exec_map.resize(64 * 64);
	for (unsigned int j = 0; j < ny; ++j)
		for (unsigned int i = 0; i < nx; ++i)
		{
			size_t k = j * nx + i;
			d.rgb[0][k] = std::exp(-((i - 70.0) * (i - 70.0) + (j - 60.0) * (j - 60.0)) / 1500.0);
			d.rgb[1][k] = std::exp(-((i - 130.0) * (i - 130.0) + (j - 60.0) * (j - 60.0)) / 1500.0);
			d.rgb[2][k] = std::exp(-((i - 100.0) * (i - 100.0) + (j - 105.0) * (j - 105.0)) / 1500.0);
			d.two[0][k] = std::exp(-((i - 100.0) * (i - 100.0) + (j - 75.0) * (j - 75.0)) / 3000.0);   // brightness
			d.two[1][k] = std::atan2(j - 75.0, i - 100.0);                                           // colour (phase)
		}
	for (unsigned int j = 0; j < 64; ++j)
		for (unsigned int i = 0; i < 64; ++i) d.exec_map[j * 64 + i] = (i >= j) ? ((i - j) % 7 == 0 ? 2.0 : 1.0) : 0.0;
	std::list<int> ids;
	QWidget *grid = figure_grid(4, ids);
	auto it = ids.begin();
	figure *rgb = find_figure(*it++);
	figure *two = find_figure(*it++);
	figure *live = find_figure(*it++);
	figure *exe = find_figure(*it++);
	rgb->bind(nx, ny, d.rgb[0].data(), 0);
	rgb->bind(nx, ny, d.rgb[1].data(), 1);
	rgb->bind(nx, ny, d.rgb[2].data(), 2);
	rgb->get_axes().title = "3 channels: RGB";
	rgb->refresh();
	two->bind(nx, ny, d.two[0].data(), 0);
	two->bind(nx, ny, d.two[1].data(), 1);
	two->set_colormap(COLORMAP_SPECTRUM);
	two->intensity_scale(false, -M_PI, M_PI);
	two->get_axes().title = "2 channels: colour of ch 1, brightness of ch 0";
	two->refresh();
	exe->bind(64, 64, d.exec_map.data());
	exe->set_colormap(COLORMAP_HOT);
	exe->get_axes().title = "execution-map-like matrix";
	exe->refresh();
	// live view: frames produced by a worker thread (post_image is thread-safe); F2 pauses
	live->get_axes().title = "live: worker thread, post_image (F2 pauses)";
	live->set_colormap(COLORMAP_MAGMA);
	d.worker = std::thread([live, &d]() {
		const unsigned int w = 160, h = 120;
		int k = 0;
		while (!d.stop)
		{
			std::vector<double> frame(w * h);
			double a = 0.15 * k++;
			for (unsigned int j = 0; j < h; ++j)
				for (unsigned int i = 0; i < w; ++i)
					frame[j * w + i] = std::sin(0.08 * i + a) * std::cos(0.11 * j - 0.5 * a);
			live->post_image(w, h, std::move(frame));
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}
	});
	grid->setWindowFlags(Qt::Widget);
	QWidget *tab = new QWidget;
	QVBoxLayout *lay = new QVBoxLayout(tab);
	lay->addWidget(grid);
	return labelled(tab, "figure_grid(4): RGB image, 2-channel image (colour of channel 1 weighted by channel 0), live view "
		"fed by a worker thread through the thread-safe post_image, matrix with the hot colour map.");
}

#ifdef QTFIGURE_DEMO_WITH_DMF
QWidget *diffmicro_tab(demo_data &d, const QString &folder)
{
	QDir dir(folder);
	QStringList din = dir.entryList({ "*_dinamics.mat" }, QDir::Files);
	if (din.isEmpty()) return new QLabel("no *_dinamics.mat in " + folder);
	QString name = din.front().left(din.front().size() - QString("_dinamics.mat").size());
	QWidget *tab = new QWidget;
	QGridLayout *lay = new QGridLayout(tab);
	std::string err;
	// azimuthal averages: row = lag, column = q bin
	dmf::matrix azh;
	if (dmf::read_mat_file(dir.filePath(din.front()).toStdString(), azh, err))
	{
		const size_t nlag = azh.rows, nq = azh.cols;
		figure &vl = figure_by_name("D(q, lag) vs lag");
		std::vector<size_t> qs;
		for (size_t q : { (size_t)(2), nq / 8, nq / 4, nq / 2, (3 * nq) / 4 }) if (q >= 1 && q < nq && (qs.empty() || q != qs.back())) qs.push_back(q);
		d.azh_lag_x.clear();
		for (size_t m = 1; m < nlag; ++m) d.azh_lag_x.push_back((double)(m));
		d.azh_vs_lag_y.assign(qs.size(), {});
		for (size_t c = 0; c < qs.size(); ++c)
		{
			for (size_t m = 1; m < nlag; ++m) d.azh_vs_lag_y[c].push_back(azh.at(m, qs[c]));
			scatter *s = new scatter;
			s->dimpoint = (unsigned int)(d.azh_lag_x.size());
			s->x = d.azh_lag_x.data();
			s->y = d.azh_vs_lag_y[c].data();
			s->set_marker_type(MARKER_CIRCLE);
			s->marker_size = 2;
			s->line_thickness = 1;
			s->label = "q bin " + std::to_string(qs[c]);
			vl.plot(s);
		}
		vl.set_log_x(true);
		vl.set_log_y(true);
		vl.get_axes().xlabel = "lag (images)";
		vl.get_axes().ylabel = "azimuthal average";
		vl.get_axes().title = (name + "_dinamics.mat vs lag").toStdString();
		vl.refresh(); vl.reset_view(); vl.refresh();
		lay->addWidget(&vl, 0, 0);
		figure &vq = figure_by_name("D(q, lag) vs q");
		std::vector<size_t> lags;
		for (size_t m : { (size_t)(1), (size_t)(3), (size_t)(10), (size_t)(30), (size_t)(100) }) if (m < nlag) lags.push_back(m);
		d.azh_q_x.clear();
		for (size_t q = 1; q < nq; ++q) d.azh_q_x.push_back((double)(q));
		d.azh_vs_q_y.assign(lags.size(), {});
		for (size_t c = 0; c < lags.size(); ++c)
		{
			for (size_t q = 1; q < nq; ++q) d.azh_vs_q_y[c].push_back(azh.at(lags[c], q));
			scatter *s = new scatter;
			s->dimpoint = (unsigned int)(d.azh_q_x.size());
			s->x = d.azh_q_x.data();
			s->y = d.azh_vs_q_y[c].data();
			s->set_marker_type(MARKER_NONE);
			s->label = "lag " + std::to_string(lags[c]);
			vq.plot(s);
		}
		vq.set_log_x(true);
		vq.set_log_y(true);
		vq.get_axes().xlabel = "q bin";
		vq.get_axes().ylabel = "azimuthal average";
		vq.get_axes().title = "vs q (last ring NaN: gap)";
		vq.refresh(); vq.reset_view(); vq.refresh();
		lay->addWidget(&vq, 0, 1);
	}
	// spectra: one file per lag, loaded on demand by the frame player
	QStringList spec = dir.entryList({ name + "_spectrum_*.mat" }, QDir::Files);
	std::map<int, std::string> by_lag;
	for (const QString &s : spec)
	{
		QString num = s.mid(name.size() + QString("_spectrum_").size());
		num.chop(4);
		bool ok;
		int lag = num.toInt(&ok);
		if (ok) by_lag[lag] = dir.filePath(s).toStdString();
	}
	if (!by_lag.empty())
	{
		for (auto &p : by_lag) { d.spectrum_lags.push_back(p.first); d.spectrum_files.push_back(p.second); }
		figure &sp = figure_by_name("spectrum");
		sp.set_colormap(COLORMAP_JET);
		sp.get_axes().xlabel = "kx (index)";
		sp.get_axes().ylabel = "ky (index)";
		sp.player()->set_label_format("");
		text_relative *lab = new text_relative;
		sp.add_text(lab);
		sp.player()->set_frame_source((unsigned int)(d.spectrum_files.size()), [&d, &sp, lab](unsigned int k) {
			dmf::matrix m;
			std::string e;
			if (!dmf::read_mat_file(d.spectrum_files[k], m, e)) { lab->text = e; return; }
			// log of the spectrum, as display_power_spectrum_r
			d.spectrum.resize(m.data.size());
			for (size_t i = 0; i < m.data.size(); ++i) d.spectrum[i] = m.data[i] > 0 ? std::log10(m.data[i]) : std::nan("");
			sp.bind((unsigned int)(m.cols), (unsigned int)(m.rows), d.spectrum.data());
			lab->text = "log10 spectrum, lag " + std::to_string(d.spectrum_lags[k]);
		});
		sp.player()->set_frame(std::min<unsigned int>(10, (unsigned int)(d.spectrum_files.size() - 1)));
		sp.show_side_panel(false);
		lay->addWidget(&sp, 1, 0);
	}
	// image means
	QStringList avg = dir.entryList({ name + "_average.vet" }, QDir::Files);
	figure &mf = figure_by_name("image means");
	if (!avg.isEmpty() && dmf::read_vet_file(dir.filePath(avg.front()).toStdString(), d.means_y, err))
	{
		d.means_x.clear();
		for (size_t k = 0; k < d.means_y.size(); ++k) d.means_x.push_back((double)(k));
		scatter *s = new scatter;
		s->dimpoint = (unsigned int)(d.means_y.size());
		s->x = d.means_x.data();
		s->y = d.means_y.data();
		s->set_marker_type(MARKER_NONE);
		s->label = "_average.vet (DC convention)";
		mf.plot(s);
		mf.get_axes().xlabel = "image";
		mf.get_axes().ylabel = "mean";
		mf.refresh();
	}
	// log
	std::vector<dmf::log_entry> log;
	QPlainTextEdit *txt = new QPlainTextEdit;
	txt->setReadOnly(true);
	if (dmf::read_log_file(dir.filePath(name + "_log.txt").toStdString(), log, err))
		for (auto &e : log)
		{
			QString line = QString::fromStdString(e.key) + ":";
			for (auto &v : e.values) line += "  " + QString::fromStdString(v);
			txt->appendPlainText(line);
		}
	else txt->setPlainText(QString::fromStdString(err));
	QSplitter *right = new QSplitter(Qt::Vertical);
	right->addWidget(&mf);
	right->addWidget(txt);
	lay->addWidget(right, 1, 1);
	return labelled(tab, "diffmicro outputs of " + folder + " (" + name + "), read with diffmicro_format: azimuthal averages "
		"vs lag for chosen q and vs q for chosen lags, spectra (log10) with a player loading the files on demand, image means, log.");
}
#endif

QWidget *help_tab()
{
	QPlainTextEdit *t = new QPlainTextEdit;
	t->setReadOnly(true);
	t->setPlainText(
		"Mouse (drawing mode, the default)\n"
		"  left drag            circle (or the tool chosen in the toolbar: rect, freehand, iso, points)\n"
		"  Ctrl + left drag     rectangle\n"
		"  left click           select the region under the cursor (inside it or on its outline; points: near one);\n"
		"                       overlapping regions: the most recent first, click again at the same place for the next;\n"
		"                       a click on an empty place deselects (with the circle / rect / freehand tools)\n"
		"  right click          on a region: its menu (fit circle, plug-in actions, delete), as in the ROI list\n"
		"  Shift + click        iso-value contour at the value under the cursor\n"
		"  Ctrl + Shift + click manual point (Backspace removes the last, Enter commits)\n"
		"  drag a handle        edit a region (circle: centre moves it, rim point changes the radius)\n"
		"  right / middle drag  pan;   wheel  zoom at the cursor\n"
		"Mouse (plot mode, toolbar 'plot mode')\n"
		"  click                pin a read-out point (on curves: nearest data point)\n"
		"  drag                 pan;   Ctrl + drag  zoom to a rectangle\n"
		"Plot figures (curves / bars, no image): no circle and no iso tool; drag = rectangle (or freehand, points).\n"
		"  The ROIs tab (toolbar 'panel', opened when a region is drawn) lists for each region and curve the data\n"
		"  points inside, mean and std dev of y and the x range. No Contrast / Analysis tab.\n"
		"Keys (click in the figure first)\n"
		"  + / -   zoom        F1  numbered snapshot (snapshot_folder, PNG by default)\n"
		"  F2      pause / resume live updates (and the frame player)\n"
		"  Del     delete the selected region       Esc  cancel / ends waitkeyboard\n"
		"  (Backspace only removes the last manual point, it never deletes a region)\n"
		"Toolbar: drawings (show / hide), flip y, fit, export (PNG / SVG / PDF / JPG / BMP), panel (contrast, ROIs, analysis).\n"
		"ROI list: select (also selects in the figure), delete, clear, 'fit circle' on contours / points / freehand (also right click).\n"
		"Analysis: averager, integrator, angular average (selected circle), histogram, plus plug-ins.\n");
	return t;
}

/*!--benchmark: timings of a 4096 x 4096 image (copy, colours, replot after zoom / pan, contrast change)*/
int benchmark(unsigned int n)
{
	std::vector<double> img((size_t)(n) * n);
	for (unsigned int j = 0; j < n; ++j)
		for (unsigned int i = 0; i < n; ++i)
			img[(size_t)(j) * n + i] = std::sin(0.01 * i) * std::cos(0.013 * j) + 1e-3 * ((i * 7 + j * 13) % 101);
	figure &f = figure_by_name("benchmark");
	f.resize(1400, 1000);
	f.show();
	QCoreApplication::processEvents();
	QElapsedTimer t;
	auto ms = [&t]() { return t.nsecsElapsed() / 1e6; };
	t.start();
	f.bind(n, n, img.data());
	f.refresh();
	std::printf("image %u x %u, plot area %d x %d px\n", n, n, f.display_dimx(), f.display_dimy());
	std::printf("first bind + refresh (copy, min/max, colours, replot): %8.1f ms\n", ms());
	t.restart();
	for (int k = 0; k < 5; ++k) f.refresh();
	std::printf("refresh (new data from the bound memory):             %8.1f ms\n", ms() / 5);
	QCustomPlot *p = f.plot_widget();
	auto replot = [&](const char *what, std::function<void(int)> change) {
		const int reps = 20;
		t.restart();
		for (int k = 0; k < reps; ++k) { change(k); p->replot(QCustomPlot::rpImmediateRefresh); }
		std::printf("%-52s %8.1f ms\n", what, ms() / reps);
	};
	replot("replot, whole image", [](int) {});
	if (getenv("QTFIGURE_BENCH_YUP")) { f.set_y_up(true); replot("replot, whole image, y upwards", [](int) {}); f.set_y_up(false); }
	replot("replot after a zoom step (wheel)", [&](int k) { f.zoom(k % 2 ? 1.0 / 1.15 : 1.15, k % 2 ? 1.0 / 1.15 : 1.15); });
	double tl[2] = { 1000, 1000 }, br[2] = { 1300, 1250 };
	f.set_display_area(tl, br);
	replot("replot zoomed in (300 x 250 pixels visible)", [](int) {});
	replot("replot after a pan step (zoomed in)", [&](int) { p->xAxis->moveRange(3); });
	f.reset_view();
	replot("replot after a pan step (whole image)", [&](int) { p->xAxis->moveRange(20); });
	t.restart();
	for (int k = 0; k < 5; ++k) { f.trackbar().set(k, 32 - k); f.update_colours(); }
	std::printf("contrast change (trackbar), recolour + replot:        %8.1f ms\n", ms() / 5);
	t.restart();
	for (int k = 0; k < 3; ++k) { f.set_colormap(k % 2 ? COLORMAP_VIRIDIS : COLORMAP_GREY); f.update_colours(); }
	std::printf("colour map change:                                     %8.1f ms\n", ms() / 3);
	f.set_percentiles(1, 99);
	t.restart();
	f.update_colours();
	std::printf("percentile scale (histogram of the data):              %8.1f ms\n", ms());
	int id = f.add_circle(2048, 2048, 500);
	t.restart();
	roi_stats st = f.roi_statistics(id);
	std::printf("statistics of a circle of radius 500 (%llu px):     %8.1f ms\n", (unsigned long long)(st.n_pixel), ms());
	return 0;
}

} // namespace

int main(int argc, char **argv)
{
	QApplication app(argc, argv);
	QString shots, folder;
	for (int i = 1; i < argc; ++i)
	{
		QString a = argv[i];
		if ("--screenshots" == a && i + 1 < argc) shots = argv[++i];
		else if ("--benchmark" == a) return benchmark(i + 1 < argc ? (unsigned int)(atoi(argv[i + 1])) : 4096);
		else if ("-h" == a || "--help" == a)
		{
			std::printf("usage: qtfigure_demo [--screenshots <dir>] [diffmicro output folder]\n       qtfigure_demo --benchmark [side]   (timings of a side x side image, default 4096)\n");
			return 0;
		}
		else folder = a;
	}
	demo_data d;
	QMainWindow win;
	win.setWindowTitle("qtfigure demo");
	QTabWidget *tabs = new QTabWidget;
	tabs->addTab(image_tab(d), "image");
	tabs->addTab(stack_tab(d), "stack");
	tabs->addTab(curves_tab(d), "curves");
	tabs->addTab(bars_tab(d), "bars");
	tabs->addTab(grid_tab(d), "grid");
#ifdef QTFIGURE_DEMO_WITH_DMF
	if (!folder.isEmpty()) tabs->addTab(diffmicro_tab(d, folder), "diffmicro");
#else
	if (!folder.isEmpty()) tabs->addTab(new QLabel("built without diffmicro_format: cannot read " + folder), "diffmicro");
#endif
	tabs->addTab(help_tab(), "help");
	win.setCentralWidget(tabs);
	win.resize(1500, 950);
	QObject::connect(&app, &QApplication::aboutToQuit, [&d]() {
		d.stop = true;
		if (d.worker.joinable()) d.worker.join();
	});
	// screenshots: 1200 pixels wide, 256 colours (small files)
	auto small = [](const QPixmap &p) {
		return p.scaledToWidth(1200, Qt::SmoothTransformation).toImage().convertToFormat(QImage::Format_Indexed8, Qt::ThresholdDither);
	};
	if (!shots.isEmpty())
	{
		QDir().mkpath(shots);
		win.show();
		QTimer::singleShot(300, [&]() {
			for (int t = 0; t < tabs->count(); ++t)
			{
				tabs->setCurrentIndex(t);
				for (int k = 0; k < 10; ++k) { QCoreApplication::processEvents(); QThread::msleep(30); }
				for (figure *f : figure_list()) if (f->isVisible()) f->refresh();
				QCoreApplication::processEvents();
				QString file = shots + "/" + tabs->tabText(t) + ".png";
				small(win.grab()).save(file);
				std::printf("%s\n", qPrintable(file));
				figure *im = find_figure(std::string("image"));
				if ("image" == tabs->tabText(t) && im)
				{
					// the other tabs of the side panel: ROI list and analysis
					const char *names[2] = { "image_rois", "image_analysis" };
					for (int k = 1; k <= 2; ++k)
					{
						im->side_panel()->setCurrentIndex(k);
						for (int w = 0; w < 5; ++w) { QCoreApplication::processEvents(); QThread::msleep(20); }
						file = shots + "/" + names[k - 1] + ".png";
						small(win.grab()).save(file);
						std::printf("%s\n", qPrintable(file));
					}
					im->side_panel()->setCurrentIndex(0);
				}
			}
			app.quit();
		});
		return app.exec();
	}
	win.show();
	return app.exec();
}
