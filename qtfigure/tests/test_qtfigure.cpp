/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

Tests of qtfigure (Qt Test). They always run on the offscreen platform (forced in main), never on the screen.
Reference values: roi_reference.txt, computed with numpy by make_roi_reference.py.
*/
#include <QtTest/QtTest>
#include <QApplication>
#include <QDir>
#include <QImage>
#include <QThread>
#include <QMenu>
#include <QTabWidget>
#include <QTimer>
#include <QToolBar>
#include <QTreeWidget>
#include <QPushButton>

#include "qtfigure.h"
#include "qcustomplot.h"
#include "qtf_plottables.h"

#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>

using namespace qtfigure;

namespace {

const unsigned int DIMX = 61, DIMY = 47;

std::vector<double> test_image()
{
	std::vector<double> v((size_t)(DIMX) * DIMY);
	for (unsigned int j = 0; j < DIMY; ++j)
		for (unsigned int i = 0; i < DIMX; ++i)
		{
			long long a = (37LL * i + 91LL * j + 7LL * i * j) % 251;
			v[(size_t)(j) * DIMX + i] = (double)(a) - 100.0 + 0.25 * (double)(i % 4);
		}
	return v;
}

/*!circle_opencv::average and find_interval of display_opencv/overlay_opencv.cpp, copied verbatim (members as
arguments): the reference for the bit-for-bit check of the pixel rule and of the accumulation.*/
struct old_circle
{
	double r;
	double x[4];
	bool find_interval(unsigned int dim, double pos, double scale, unsigned int &start, unsigned int &end)
	{
		int tmp;
		tmp = std::floor((pos - r) * scale);
		if (0 <= tmp) start = (unsigned int)(tmp);
		else start = 0;
		if (start > (dim - 1)) return false;
		tmp = (int)(std::ceil((pos + r) * scale));
		if (0 > tmp) return false;
		if (dim - 1 > (unsigned int)tmp) end = (unsigned int)(tmp);
		else end = dim - 1;
		return true;
	}
	void average(unsigned int dimx, unsigned int dimy, double scalex, double scaley, double *mat, unsigned int &n_pixel, double &avg, double &stddev)
	{
		unsigned int i, j;
		unsigned int starti, endi;
		unsigned int startj, endj;
		double coeff1, coeff2, val;
		double x2, y2, r2;
		r2 = r * r;
		n_pixel = (unsigned int)(0);
		avg = 0.0;
		stddev = 0.0;
		if (false == find_interval(dimx, x[0], scalex, starti, endi)) return;
		if (false == find_interval(dimy, x[1], scaley, startj, endj)) return;
		n_pixel = 0;
		for (j = startj; j <= endj; ++j)
		{
			y2 = ((double)(j) / scaley) - x[1];
			y2 *= y2;
			for (i = starti; i <= endi; ++i)
			{
				x2 = ((double)(i) / scalex) - x[0];
				if (r2 >= x2 * x2 + y2)
				{
					val = mat[j * dimx + i];
					coeff1 = (double(n_pixel));
					++n_pixel;
					coeff2 = (double)(1.0) / (double)(n_pixel);
					coeff1 *= coeff2;
					avg = coeff1 * avg + coeff2 * val;
					stddev = coeff1 * stddev + coeff2 * val * val;
				}
			}
		}
		stddev = sqrt(stddev - avg * avg);
	}
};

struct ref_line
{
	std::string kind;
	std::vector<double> v;
};

std::vector<ref_line> read_reference()
{
	std::vector<ref_line> out;
	std::ifstream f(QTFIGURE_TEST_REF);
	std::string line;
	while (std::getline(f, line))
	{
		if (line.empty() || '#' == line[0]) continue;
		std::istringstream s(line);
		ref_line r;
		s >> r.kind;
		double d;
		while (s >> d) r.v.push_back(d);
		out.push_back(r);
	}
	return out;
}

bool close_rel(double a, double b, double tol = 1e-12)
{
	return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

QString work_dir(const QString &sub)
{
	QString d = QString(QTFIGURE_TEST_WORK) + "/" + sub;
	QDir(d).removeRecursively();
	QDir().mkpath(d);
	return d;
}

/*!sends a mouse event to the plot widget of a figure at a widget position*/
void mouse_px(figure &f, QEvent::Type type, QPointF p, Qt::MouseButton button, Qt::MouseButtons buttons, Qt::KeyboardModifiers mods = Qt::NoModifier)
{
	QMouseEvent ev(type, p, f.plot_widget()->mapToGlobal(p), button, buttons, mods);
	QApplication::sendEvent(f.plot_widget(), &ev);
}

/*!same at data coordinates (converted with the current view)*/
void mouse(figure &f, QEvent::Type type, double x, double y, Qt::MouseButton button, Qt::MouseButtons buttons, Qt::KeyboardModifiers mods = Qt::NoModifier)
{
	mouse_px(f, type, f.data_to_widget(x, y), button, buttons, mods);
}

/*!drag between two data points (screen positions computed before the drag, as a real mouse)*/
void drag(figure &f, double x0, double y0, double x1, double y1, Qt::MouseButton b = Qt::LeftButton, Qt::KeyboardModifiers mods = Qt::NoModifier)
{
	QPointF p0 = f.data_to_widget(x0, y0), p1 = f.data_to_widget(x1, y1);
	mouse_px(f, QEvent::MouseButtonPress, p0, b, b, mods);
	for (int k = 1; k <= 5; ++k) mouse_px(f, QEvent::MouseMove, p0 + (p1 - p0) * (k / 5.0), Qt::NoButton, b, mods);
	mouse_px(f, QEvent::MouseButtonRelease, p1, b, Qt::NoButton, mods);
}

void key(figure &f, int k)
{
	QKeyEvent ev(QEvent::KeyPress, k, Qt::NoModifier);
	QApplication::sendEvent(f.plot_widget(), &ev);
}

/*!click (press + release at the same place) at data coordinates*/
void click(figure &f, double x, double y, Qt::MouseButton b = Qt::LeftButton, Qt::KeyboardModifiers mods = Qt::NoModifier)
{
	mouse(f, QEvent::MouseButtonPress, x, y, b, b, mods);
	mouse(f, QEvent::MouseButtonRelease, x, y, b, Qt::NoButton, mods);
}

/*!Runs fn; if a popup menu opens meanwhile, returns the texts of its actions and triggers the one named choose (closes
it if none). An empty list: no menu was opened.*/
QStringList with_popup(const QString &choose, const std::function<void()> &fn)
{
	QStringList texts;
	QTimer t;
	t.setInterval(20);
	QObject::connect(&t, &QTimer::timeout, [&]() {
		QMenu *m = qobject_cast<QMenu *>(QApplication::activePopupWidget());
		if (!m) return;
		t.stop();
		QAction *c = nullptr;
		for (QAction *a : m->actions())
		{
			texts << a->text();
			if (a->text() == choose) c = a;
		}
		if (c) { m->setActiveAction(c); QTest::keyClick(m, Qt::Key_Return); }
		else m->close();
	});
	t.start();
	fn();
	t.stop();
	return texts;
}

/*!the toolbar action of a figure with this text*/
QAction *tool_action(figure &f, const QString &text)
{
	for (QToolBar *tb : f.findChildren<QToolBar *>())
		for (QAction *a : tb->actions())
			if (a->text() == text) return a;
	return nullptr;
}

/*!id of the region selected in the ROI list (-1: none)*/
int list_selection(figure &f) { return f.rois_panel()->selected_id(); }

} // namespace

class test_qtfigure : public QObject
{
	Q_OBJECT
private slots:
	void cleanup() { qtfigure::delete_figures(); }

	// ---------------------------------------------------------------------------------------- ROI statistics
	void roi_old_rule_bitwise()
	{
		std::vector<double> img = test_image();
		image_geometry g;
		g.dimx = DIMX; g.dimy = DIMY;
		std::mt19937 rng(12345);
		std::uniform_real_distribution<double> ux(-10, 70), uy(-10, 57), ur(0, 30);
		int nonempty = 0;
		for (int t = 0; t < 2000; ++t)
		{
			old_circle oc;
			oc.x[0] = (t % 3 == 0) ? std::round(ux(rng)) : ux(rng);
			oc.x[1] = (t % 3 == 0) ? std::round(uy(rng)) : uy(rng);
			oc.r = (t % 3 == 0) ? std::round(ur(rng)) : ur(rng);
			unsigned int n;
			double avg, sd;
			oc.average(DIMX, DIMY, 1.0, 1.0, img.data(), n, avg, sd);
			roi_stats s = circle_stats(g, img.data(), oc.x[0], oc.x[1], oc.r);
			QCOMPARE((unsigned long long)(s.n_pixel), (unsigned long long)(n));
			if (n > 0)
			{
				++nonempty;
				QCOMPARE(s.mean, avg);   // bit for bit: same pixels, same order, same formulas
				if (std::isfinite(sd)) QCOMPARE(s.stddev, sd);
				else QCOMPARE(s.stddev, 0.0); // old: sqrt of a rounding-negative variance = NaN
			}
		}
		QVERIFY(nonempty > 1000);
	}

	void roi_circle_reference()
	{
		std::vector<double> img = test_image();
		int count = 0;
		for (const ref_line &r : read_reference())
		{
			if ("circle" != r.kind) continue;
			image_geometry g;
			g.dimx = DIMX; g.dimy = DIMY; g.sx = r.v[0]; g.sy = r.v[1];
			roi_stats s = circle_stats(g, img.data(), r.v[2], r.v[3], r.v[4]);
			QCOMPARE((double)(s.n_pixel), r.v[5]);
			QVERIFY2(close_rel(s.mean, r.v[6]), qPrintable(QString("mean %1 vs %2").arg(s.mean, 0, 'g', 17).arg(r.v[6], 0, 'g', 17)));
			QVERIFY2(close_rel(s.stddev, r.v[7], 1e-10), qPrintable(QString("std %1 vs %2").arg(s.stddev, 0, 'g', 17).arg(r.v[7], 0, 'g', 17)));
			QVERIFY(close_rel(s.integral, r.v[6] * r.v[5], 1e-11));
			++count;
		}
		QCOMPARE(count, 10);
	}

	void roi_rectangle_reference()
	{
		std::vector<double> img = test_image();
		int count = 0;
		for (const ref_line &r : read_reference())
		{
			if ("rectangle" != r.kind) continue;
			image_geometry g;
			g.dimx = DIMX; g.dimy = DIMY; g.sx = r.v[0]; g.sy = r.v[1];
			roi_stats s = rectangle_stats(g, img.data(), r.v[2], r.v[3], r.v[4], r.v[5]);
			QCOMPARE((double)(s.n_pixel), r.v[6]);
			QVERIFY(close_rel(s.mean, r.v[7]));
			QVERIFY(close_rel(s.stddev, r.v[8], 1e-10));
			++count;
		}
		QCOMPARE(count, 6);
	}

	void roi_polygon_reference()
	{
		std::vector<double> img = test_image();
		int count = 0;
		for (const ref_line &r : read_reference())
		{
			if ("polygon" != r.kind) continue;
			image_geometry g;
			g.dimx = DIMX; g.dimy = DIMY; g.sx = r.v[0]; g.sy = r.v[1];
			size_t k = (size_t)(r.v[2]);
			std::vector<point> poly;
			for (size_t i = 0; i < k; ++i) poly.push_back({ r.v[3 + 2 * i], r.v[4 + 2 * i] });
			roi_stats s = polygon_stats(g, img.data(), poly);
			QCOMPARE((double)(s.n_pixel), r.v[3 + 2 * k]);
			QVERIFY(close_rel(s.mean, r.v[4 + 2 * k]));
			QVERIFY(close_rel(s.stddev, r.v[5 + 2 * k], 1e-10));
			++count;
		}
		QCOMPARE(count, 6);
	}

	void roi_figure_api()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("roi");
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		image_geometry g = f.geometry();
		int c = f.add_circle(30, 20, 10);
		int r = f.add_rectangle(10, 5, 20, 15);
		int p = f.add_polygon({ { 5, 5 }, { 25, 5 }, { 15, 20 } });
		QCOMPARE((int)(f.rois().size()), 3);
		QCOMPARE((unsigned long long)(f.roi_statistics(c).n_pixel), 317ULL);
		QCOMPARE(f.roi_statistics(c).mean, circle_stats(g, img.data(), 30, 20, 10).mean);
		QCOMPARE((unsigned long long)(f.roi_statistics(r).n_pixel), 121ULL);
		QCOMPARE((unsigned long long)(f.roi_statistics(p).n_pixel), 166ULL);
		// editing: moving the rim point changes the radius, moving the centre moves the circle
		QVERIFY(f.move_roi_point(c, 1, 30, 25));
		QCOMPARE(f.find_roi(c)->radius(), 5.0);
		QVERIFY(f.move_roi_point(c, 0, 0, 0));
		QCOMPARE(f.find_roi(c)->pts[0].x, 0.0);
		QCOMPARE(f.find_roi(c)->radius(), 5.0);
		QCOMPARE((unsigned long long)(f.roi_statistics(c).n_pixel), 26ULL); // corner circle r 5 (reference file)
		// deletion
		QVERIFY(f.erase_overlay(r));
		QVERIFY(!f.find_roi(r));
		QCOMPARE((int)(f.rois().size()), 2);
		// the ROI list shows the remaining ones
		QCOMPARE(f.rois_panel()->tree()->topLevelItemCount(), 2);
		f.clear_rois();
		QCOMPARE((int)(f.rois().size()), 0);
	}

	// ---------------------------------------------------------------------------------------- circle fit
	void circle_fit_exact()
	{
		std::vector<point> pts;
		for (int k = 0; k < 40; ++k)
		{
			double a = 2 * M_PI * k / 40.0;
			pts.push_back({ 12.5 + 7.25 * std::cos(a), -3.0 + 7.25 * std::sin(a) });
		}
		double cx, cy, r;
		QVERIFY(circle_fit(pts, cx, cy, r));
		QVERIFY(std::fabs(cx - 12.5) < 1e-9);
		QVERIFY(std::fabs(cy + 3.0) < 1e-9);
		QVERIFY(std::fabs(r - 7.25) < 1e-9);
		// arc only (a quarter): the algebraic fit is still exact without noise
		pts.clear();
		for (int k = 0; k < 20; ++k)
		{
			double a = 0.5 * M_PI * k / 19.0;
			pts.push_back({ 100 + 50 * std::cos(a), 200 + 50 * std::sin(a) });
		}
		QVERIFY(circle_fit(pts, cx, cy, r));
		QVERIFY(std::fabs(cx - 100) < 1e-7 && std::fabs(cy - 200) < 1e-7 && std::fabs(r - 50) < 1e-7);
		// degenerate inputs
		QVERIFY(!circle_fit({ { 0, 0 }, { 1, 1 } }, cx, cy, r));
		QVERIFY(!circle_fit({ { 1, 1 }, { 1, 1 }, { 1, 1 } }, cx, cy, r));
		QVERIFY(!circle_fit({ { 0, 0 }, { 1, 1 }, { 2, 2 }, { 3, 3 } }, cx, cy, r)); // collinear: singular
	}

	void circle_fit_noisy()
	{
		std::mt19937 rng(7);
		std::normal_distribution<double> noise(0.0, 0.3);
		std::uniform_real_distribution<double> ang(0, 2 * M_PI);
		std::vector<point> pts;
		for (int k = 0; k < 500; ++k)
		{
			double a = ang(rng);
			pts.push_back({ 40 + 25 * std::cos(a) + noise(rng), 30 + 25 * std::sin(a) + noise(rng) });
		}
		double cx, cy, r;
		QVERIFY(circle_fit(pts, cx, cy, r));
		QVERIFY2(std::fabs(cx - 40) < 0.1 && std::fabs(cy - 30) < 0.1 && std::fabs(r - 25) < 0.1,
			qPrintable(QString("%1 %2 %3").arg(cx).arg(cy).arg(r)));
	}

	void fit_circle_on_contour()
	{
		// ring image: iso-value contour (shift + click) then "fit circle" (window_history_opencv right click)
		const unsigned int n = 101;
		std::vector<double> img(n * n);
		for (unsigned int j = 0; j < n; ++j)
			for (unsigned int i = 0; i < n; ++i)
			{
				double d = std::hypot(i - 48.0, j - 53.0);
				img[j * n + i] = std::exp(-(d - 30.0) * (d - 30.0) / 8.0);
			}
		figure &f = figure_by_name("ring");
		f.bind(n, n, img.data());
		f.refresh();
		int ct = f.add_contour(0.5);
		QVERIFY(ct >= 0);
		roi *c = f.find_roi(ct);
		QCOMPARE(c->type, (int)(ROI_CONTOUR));
		QVERIFY(c->pts.size() > 50);
		int fit = f.fit_circle(ct);
		QVERIFY(fit >= 0);
		roi *fc = f.find_roi(fit);
		QCOMPARE(fc->type, (int)(ROI_CIRCLE));
		QVERIFY2(std::fabs(fc->pts[0].x - 48) < 0.5 && std::fabs(fc->pts[0].y - 53) < 0.5, "fitted centre");
		// the 0.5 iso line of the Gaussian ring has two branches (inner, outer) around r = 30
		QVERIFY2(std::fabs(fc->radius() - 30) < 1.0, qPrintable(QString::number(fc->radius())));
		// equipoints deviation estimate and explicit deviation
		auto pts = equipoints(n, n, img.data(), 1.0, 0.0); // exactly at distance 30: (30,0), (18,24), ... x 4
		QCOMPARE((int)(pts.size()), 12);
		QVERIFY(equipoints_estimate_deviation(n, n, img.data(), 0.5) > 0.0);
		// fit on manual points (Enter commits)
		f.add_pending_point(10, 0);
		f.add_pending_point(0, 10);
		f.add_pending_point(-10, 0);
		f.add_pending_point(0, -10);
		int pid = f.commit_pending_points();
		int pf = f.fit_circle(pid);
		QVERIFY(pf >= 0);
		QVERIFY(std::fabs(f.find_roi(pf)->radius() - 10) < 1e-9);
	}

	// ---------------------------------------------------------------------------------------- coordinates
	void bind_scale_flip()
	{
		std::vector<double> img(5 * 3);
		for (int k = 0; k < 15; ++k) img[k] = k;
		figure &f = figure_by_name("coords");
		f.resize(800, 600);
		f.bind(5, 3, img.data());
		f.setscale(2.0, 0.5);
		f.refresh();
		QCOMPARE(f.dimx(), 5u);
		QCOMPARE(f.dimy(), 3u);
		QCOMPARE(f.scalex(), 2.0);
		QCOMPARE(f.scaley(), 0.5);
		// the colour map cells are centred on (i sx, j sy)
		QCPColorMap *cm = nullptr;
		for (int k = 0; k < f.plot_widget()->plottableCount(); ++k)
			if ((cm = qobject_cast<QCPColorMap *>(f.plot_widget()->plottable(k)))) break;
		QVERIFY(cm);
		QCOMPARE(cm->data()->keySize(), 5);
		QCOMPARE(cm->data()->valueSize(), 3);
		QCOMPARE(cm->data()->keyRange().upper, 8.0);
		QCOMPARE(cm->data()->valueRange().upper, 1.0);
		QCOMPARE(cm->data()->cell(3, 2), 13.0);
		// the drawn pixels are where the axes say (colour map drawn with a transform on the reversed axis)
		auto grey = [&f]() {
			f.plot_widget()->replot();
			QImage im = f.plot_widget()->grab().toImage();
			return [&f, im](double x, double y) { QPointF p = f.data_to_widget(x, y); return qGray(im.pixel(p.toPoint())); };
		};
		auto g1 = grey();
		QVERIFY(g1(0, 0) < 10);                       // value 0: black
		QVERIFY(g1(8.0, 1.0) > 245);                  // value 14: white
		QVERIFY(g1(0, 0) < g1(0, 0.5) && g1(0, 0.5) < g1(0, 1.0) && g1(0, 0) < g1(2.0, 0));
		// images: y downwards (row 0 at the top) = reversed value axis
		QVERIFY(!f.y_up());
		QVERIFY(f.plot_widget()->yAxis->rangeReversed());
		QPointF top = f.data_to_widget(0, 0), bottom = f.data_to_widget(0, 1.0);
		QVERIFY(top.y() < bottom.y());
		f.y_flip();
		QVERIFY(f.y_up());
		QVERIFY(!f.plot_widget()->yAxis->rangeReversed());
		top = f.data_to_widget(0, 0); bottom = f.data_to_widget(0, 1.0);
		QVERIFY(top.y() > bottom.y());
		auto g2 = grey();
		QVERIFY(g2(0, 0) < 10 && g2(8.0, 1.0) > 245 && g2(0, 0.5) < g2(0, 1.0));
		// widget <-> data round trip
		double x, y;
		f.widget_to_data(f.data_to_widget(3.3, 0.7), x, y);
		QVERIFY(std::fabs(x - 3.3) < 1e-9 && std::fabs(y - 0.7) < 1e-9);
		// setscale ignores (almost) zero scales, as the original
		f.setscale(0.0, 3.0);
		QCOMPARE(f.scalex(), 1.0);
		QCOMPARE(f.scaley(), 1.0);
		// a fit view with square physical units shows the whole image
		f.setscale(2.0, 0.5);
		f.reset_view();
		f.plot_widget()->replot();
		QCPRange xr = f.plot_widget()->xAxis->range(), yr = f.plot_widget()->yAxis->range();
		QVERIFY(xr.lower <= -1.0 + 1e-9 && xr.upper >= 9.0 - 1e-9);
		QVERIFY(yr.lower <= -0.25 + 1e-9 && yr.upper >= 1.25 - 1e-9);
		double ux = xr.size() / f.plot_widget()->axisRect()->width(), uy = yr.size() / f.plot_widget()->axisRect()->height();
		QVERIFY2(std::fabs(ux / uy - 1.0) < 0.02, qPrintable(QString("%1 %2").arg(ux).arg(uy)));
	}

	void cursor_value_lookup()
	{
		std::vector<double> img(5 * 3);
		for (int k = 0; k < 15; ++k) img[k] = 100 + k;
		figure &f = figure_by_name("lookup");
		f.bind(5, 3, img.data());
		f.setscale(2.0, 0.5);
		double v;
		int i, j;
		QVERIFY(f.value_at(4.0, 0.5, v, 0, &i, &j));
		QCOMPARE(i, 2); QCOMPARE(j, 1); QCOMPARE(v, 107.0);
		QVERIFY(f.value_at(4.9, 0.74, v, 0, &i, &j)); // rounds to the nearest centre
		QCOMPARE(i, 2); QCOMPARE(j, 1);
		QVERIFY(f.value_at(5.0, 0.75, v, 0, &i, &j)); // half way: std::round goes up (as mouse_opencv)
		QCOMPARE(i, 3); QCOMPARE(j, 2); QCOMPARE(v, 113.0);
		QVERIFY(f.value_at(-0.99, -0.24, v));          // still pixel (0,0)
		QCOMPARE(v, 100.0);
		QVERIFY(!f.value_at(-1.0, 0.0, v));            // round(-0.5) = -1: outside
		QVERIFY(!f.value_at(9.0, 0.0, v));             // round(4.5) = 5: outside
		QVERIFY(!f.value_at(0.0, 1.25, v));
		QVERIFY(f.cursor_text(4.0, 0.5).find("[2, 1]") != std::string::npos);
		QVERIFY(f.cursor_text(4.0, 0.5).find("107") != std::string::npos);
		// second channel in the read-out
		std::vector<double> img2(15, -1.5);
		f.bind(5, 3, img2.data(), 1);
		QCOMPARE(f.n_channels(), 2u);
		QVERIFY(f.value_at(4.0, 0.5, v, 1));
		QCOMPARE(v, -1.5);
		QVERIFY(f.cursor_text(4.0, 0.5).find("-1.5") != std::string::npos);
	}

	void cursor_mouse_readout()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("mouse readout");
		f.resize(900, 700);
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		double seen[2] = { -1, -1 };
		int calls = 0;
		f.set_cursor_callback([&](figure &, double x, double y) { seen[0] = x; seen[1] = y; ++calls; });
		mouse(f, QEvent::MouseMove, 12.0, 7.0, Qt::NoButton, Qt::NoButton);
		QVERIFY(calls == 1);
		QVERIFY(std::fabs(seen[0] - 12.0) < 0.2 && std::fabs(seen[1] - 7.0) < 0.2);
		std::string s = f.status_text();
		QVERIFY2(s.find("[12, 7]") != std::string::npos, s.c_str());
		std::ostringstream val;
		val << img[7 * DIMX + 12];
		QVERIFY2(s.find(val.str()) != std::string::npos, s.c_str());
		// paused: the callback is not called (F2 of keyboard_opencv)
		f.set_paused(true);
		mouse(f, QEvent::MouseMove, 13.0, 7.0, Qt::NoButton, Qt::NoButton);
		QCOMPARE(calls, 1);
		f.set_paused(false);
	}

	void display_area_and_zoom()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("area");
		f.resize(900, 700);
		f.bind(DIMX, DIMY, img.data());
		f.set_keep_aspect(false);
		f.refresh();
		double tl[2] = { 10, 5 }, br[2] = { 30, 25 };
		f.set_display_area(tl, br);
		QCOMPARE(f.plot_widget()->xAxis->range().lower, 10.0);
		QCOMPARE(f.plot_widget()->xAxis->range().upper, 30.0);
		QCOMPARE(f.plot_widget()->yAxis->range().lower, 5.0);
		f.zoom(2.0, 2.0);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().size() - 10.0) < 1e-9);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().center() - 20.0) < 1e-9);
		f.plot_widget()->replot();
		f.setdisplayscale(0.1, 0.1);
		QVERIFY(std::fabs(f.display_scalex() - 0.1) < 1e-9);
		QVERIFY(std::fabs(f.display_scaley() - 0.1) < 1e-9);
		QVERIFY(f.display_dimx() > 100);
	}

	// ---------------------------------------------------------------------------------------- colour scale
	void colour_scale_auto_trackbar()
	{
		std::vector<double> img = test_image();
		img[5] = std::numeric_limits<double>::quiet_NaN(); // ignored by the scale
		img[6] = std::numeric_limits<double>::infinity();
		figure &f = figure_by_name("scale");
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		double mn, mx;
		f.current_range(mn, mx);
		QCOMPARE(mn, -100.0);
		QCOMPARE(mx, 150.75);
		QCOMPARE(f.minval(), -100.0);
		QCOMPARE(f.maxval(), 150.75);
		// trackbar: 32 steps of the automatic range, handles 8 and 24 (window_display_opencv::min_max_images)
		QVERIFY(f.trackbar().set(8, 24));
		f.refresh();
		f.current_range(mn, mx);
		double step = 250.75 / 32;
		QVERIFY(close_rel(mn, -100 + 8 * step));
		QVERIFY(close_rel(mx, -100 + 24 * step));
		// rules of minmax_trackbar::set_value
		QVERIFY(!f.trackbar().set(10, 10));
		QVERIFY(!f.trackbar().set(-1, 10));
		QVERIFY(!f.trackbar().set(0, 33));
		f.trackbar().shift(4);
		QCOMPARE(f.trackbar().lo, 12);
		QCOMPARE(f.trackbar().hi, 28);
		f.trackbar().shift(10); // would exceed: refused
		QCOMPARE(f.trackbar().hi, 28);
		// the range slider of the contrast panel follows
		QCOMPARE(f.contrast()->slider()->state().lo, 8);
		f.refresh();
		QCOMPARE(f.contrast()->slider()->state().lo, 12);
		// colour map data range = current range
		QCPColorMap *cm = nullptr;
		for (int k = 0; k < f.plot_widget()->plottableCount(); ++k)
			if ((cm = qobject_cast<QCPColorMap *>(f.plot_widget()->plottable(k)))) break;
		QVERIFY(cm);
		f.current_range(mn, mx);
		QCOMPARE(cm->dataRange().lower, mn);
		QCOMPARE(cm->dataRange().upper, mx);
	}

	void colour_scale_manual()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("manual");
		f.bind(DIMX, DIMY, img.data());
		f.intensity_scale(false, -5.0, 42.0);
		f.refresh();
		double mn, mx;
		f.current_range(mn, mx);
		QCOMPARE(mn, -5.0);
		QCOMPARE(mx, 42.0);
		QCOMPARE(f.get_scale_mode(), (int)(SCALE_MANUAL));
		f.intensity_scale(true);
		f.trackbar().set(0, 32);
		f.refresh();
		f.current_range(mn, mx);
		QCOMPARE(mn, -100.0);
		// constant image: a non-empty range around the value
		std::vector<double> flat(100, 3.0);
		f.bind(10, 10, flat.data());
		f.refresh();
		f.current_range(mn, mx);
		QVERIFY(mn < 3.0 && mx > 3.0);
	}

	void colour_scale_percentiles()
	{
		std::vector<double> img = test_image();
		const double binw = 250.75 / 65536;
		for (const ref_line &r : read_reference())
		{
			if ("percentile" != r.kind) continue;
			double lo, hi;
			QVERIFY(percentile_range(img.size(), img.data(), r.v[0], 100.0, lo, hi));
			QVERIFY2(std::fabs(lo - r.v[1]) <= 2 * binw, qPrintable(QString("p%1: %2 vs numpy %3").arg(r.v[0]).arg(lo, 0, 'g', 10).arg(r.v[1], 0, 'g', 10)));
		}
		figure &f = figure_by_name("percentiles");
		f.bind(DIMX, DIMY, img.data());
		f.set_percentiles(5, 95);
		f.trackbar().set(0, 32);
		f.refresh();
		double mn, mx;
		f.current_range(mn, mx);
		QVERIFY(std::fabs(mn - (-88.0)) <= 2 * binw);
		QVERIFY(std::fabs(mx - 138.75) <= 2 * binw);
		// histogram percentile of a uniform ramp
		std::vector<double> ramp(1001);
		for (int k = 0; k <= 1000; ++k) ramp[k] = k;
		histogram h = make_histogram(ramp.size(), ramp.data(), 1000, 0, 1000);
		QVERIFY(std::fabs(histogram_percentile(h, 50) - 500) <= 1.0);
		QVERIFY(std::fabs(histogram_percentile(h, 10) - 100) <= 1.0);
	}

	void colormaps_and_multichannel()
	{
		std::vector<double> a = test_image(), b(a.size()), c(a.size());
		for (size_t k = 0; k < a.size(); ++k) { b[k] = -a[k]; c[k] = 0.5 * a[k]; }
		figure &f = figure_by_name("channels");
		f.resize(700, 500);
		f.bind(DIMX, DIMY, a.data());
		for (int m = 0; m < COLORMAP_COUNT; ++m)
		{
			f.set_colormap(m);
			f.refresh();
			QCOMPARE(f.get_colormap(), m);
		}
		f.show_colour_bar(false);
		f.refresh();
		QVERIFY(!f.colour_bar_shown());
		f.show_colour_bar(true);
		// 3 channels -> RGB image, every channel scaled to the common range
		f.bind(DIMX, DIMY, b.data(), 1);
		f.bind(DIMX, DIMY, c.data(), 2);
		f.set_colormap(COLORMAP_GREY);
		f.trackbar().set(0, 32);
		f.refresh();
		QCOMPARE(f.n_channels(), 3u);
		QImage shot = f.plot_widget()->toPixmap(600, 400).toImage();
		QVERIFY(!shot.isNull());
		// channel rules of bind: at most 3, in order
		f.unbind();
		f.bind(DIMX, DIMY, a.data(), 2);
		QCOMPARE(f.n_channels(), 0u);
	}

	// ---------------------------------------------------------------------------------------- export
	void export_files()
	{
		QString dir = work_dir("export");
		std::vector<double> img = test_image();
		figure &f = figure_by_name("export");
		f.resize(800, 600);
		f.bind(DIMX, DIMY, img.data());
		f.add_circle(30, 20, 10);
		f.refresh();
		for (const char *ext : { "png", "svg", "pdf", "jpg", "bmp" })
		{
			QString file = dir + "/fig." + ext;
			QVERIFY2(f.save_display(file.toStdString(), 640, 480), ext);
			QFileInfo fi(file);
			QVERIFY2(fi.exists() && fi.size() > 1000, qPrintable(QString("%1: %2 bytes").arg(ext).arg(fi.size())));
		}
		QImage png(dir + "/fig.png");
		QCOMPARE(png.width(), 640);
		QCOMPARE(png.height(), 480);
		QFile svg(dir + "/fig.svg");
		QVERIFY(svg.open(QIODevice::ReadOnly));
		QVERIFY(svg.readAll().contains("<svg"));
		QFile pdf(dir + "/fig.pdf");
		QVERIFY(pdf.open(QIODevice::ReadOnly));
		QVERIFY(pdf.read(5) == "%PDF-");
		// a plot figure exports as well
		scatter *s = new scatter;
		s->set_data({ 1, 2, 3 }, { 1, 4, 9 });
		figure &g = plot(-1, s);
		QVERIFY(g.save_display((dir + "/plot.svg").toStdString()));
		QVERIFY(QFileInfo(dir + "/plot.svg").size() > 1000);
	}

	void snapshot_numbering()
	{
		QString dir = work_dir("snapshots");
		snapshot_folder = dir.toStdString();
		snapshot_sequential_number = 0;
		snapshot_format = "png";
		std::vector<double> img = test_image();
		figure &f = figure_by_name("snap");
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		QCOMPARE(QString::fromStdString(f.snapshot()), dir + "/snapshot000.png");
		key(f, Qt::Key_F1); // F1
		QVERIFY(QFileInfo(dir + "/snapshot001.png").size() > 1000);
		QCOMPARE(snapshot_sequential_number, 2u);
		snapshot_format = "svg";
		key(f, Qt::Key_F1);
		QVERIFY(QFileInfo(dir + "/snapshot002.svg").size() > 1000);
		snapshot_format = "png";
	}

	// ---------------------------------------------------------------------------------------- registry
	void registry_by_name_and_id()
	{
		figure &a = figure_by_name("alpha");
		figure &b = figure_by_name("beta");
		QCOMPARE(&figure_by_name("alpha"), &a);
		QVERIFY(a.id() != b.id());
		QCOMPARE(find_figure(a.id()), &a);
		QCOMPARE(find_figure(std::string("beta")), &b);
		QVERIFY(!find_figure(12345));
		figure &c = open_figure(-1);
		QCOMPARE(c.name(), "figure" + std::to_string(c.id()));
		QCOMPARE(&open_figure(b.id()), &b);
		QCOMPARE((int)(figure_list().size()), 3);
		QCOMPARE(active_figure(), &c);
		int bid = b.id();
		delete_figure(bid);
		QVERIFY(!find_figure(bid));
		QCOMPARE((int)(figure_list().size()), 2);
		// first free id is reused
		figure &d = open_figure(-1);
		QCOMPARE(d.id(), bid);
		axes *ax = get_axes(d.id());
		QVERIFY(ax);
		ax->xlabel = "lag";
		QCOMPARE(d.get_axes().xlabel, std::string("lag"));
		std::vector<double> img = test_image();
		figure &n = new_figure(DIMX, DIMY, img.data());
		QCOMPARE(n.dimx(), DIMX);
		QVERIFY(n.isVisible()); // offscreen platform
		// a top-level image figure opens its side panel at the first bind only
		QVERIFY(n.side_panel_shown());
		n.show_side_panel(false);
		n.bind(DIMX, DIMY, img.data());
		QVERIFY(!n.side_panel_shown());
		std::vector<unsigned short> raw(12, 7);
		std::vector<double> buf(12);
		figure &t = new_figure_t(4, 3, raw.data(), buf.data());
		double v;
		QVERIFY(t.value_at(3, 2, v));
		QCOMPARE(v, 7.0);
		// ROI list actions (successor of history_right_click_on_contour)
		int seen = -1;
		t.register_roi_action("my action", [&seen](figure &, int id) { seen = id; });
		QCOMPARE((int)(t.roi_actions().size()), 1);
		int id = t.add_circle(1, 1, 1);
		t.roi_actions()[0].second(t, id);
		QCOMPARE(seen, id);
	}

	void figure_grid_ids()
	{
		unsigned int cols, rows;
		grid_shape(1, 1600, 900, cols, rows);
		QCOMPARE(cols, 1u); QCOMPARE(rows, 1u);
		grid_shape(4, 1600, 900, cols, rows);
		QCOMPARE(cols, 2u); QCOMPARE(rows, 2u);
		grid_shape(6, 1600, 900, cols, rows);
		QCOMPARE(cols, 3u); QCOMPARE(rows, 2u);
		grid_shape(3, 1600, 900, cols, rows); // 3 x 1 would give cells taller than wide
		QCOMPARE(cols, 2u); QCOMPARE(rows, 2u);
		std::list<int> ids;
		QWidget *w = figure_grid(5, ids);
		QVERIFY(w);
		QCOMPARE((int)(ids.size()), 5);
		for (int id : ids)
		{
			figure *f = find_figure(id);
			QVERIFY(f);
			QCOMPARE(f->window(), w);
		}
		QPointer<QWidget> pw(w);
		for (int id : ids) delete_figure(id);
		QVERIFY(pw.isNull()); // the empty grid window is deleted
	}

	void delete_all_figures()
	{
		figure_by_name("one");
		figure_by_name("two");
		std::list<int> ids;
		figure_grid(2, ids);
		QCOMPARE((int)(figure_list().size()), 4);
		qtfigure::delete_figures();
		QCOMPARE((int)(figure_list().size()), 0);
		QVERIFY(!active_figure());
	}

	// ---------------------------------------------------------------------------------------- frame player
	void frame_player_stepping()
	{
		const unsigned int dx = 8, dy = 6, dz = 5;
		std::vector<double> vol(dx * dy * dz);
		for (size_t k = 0; k < vol.size(); ++k) vol[k] = (double)(k / (dx * dy)); // frame index
		const double *ch[1] = { vol.data() };
		figure &f = figure_by_name("player");
		frame_player *p = f.player();
		unsigned int last = 999;
		QObject::connect(p, &frame_player::frame_changed, [&last](unsigned int k) { last = k; });
		p->set_stack(dx, dy, dz, 1, ch);
		QCOMPARE(p->n_frames(), dz);
		QCOMPARE(p->frame(), 0u);
		QCOMPARE(f.image(0), vol.data());
		p->next();
		QCOMPARE(p->frame(), 1u);
		QCOMPARE(last, 1u);
		QCOMPARE(f.image(0), vol.data() + dx * dy);
		double v;
		QVERIFY(f.value_at(0, 0, v));
		QCOMPARE(v, 1.0);
		p->set_frame(4);
		QCOMPARE(f.image(0), vol.data() + 4 * dx * dy);
		p->next(); // loop
		QCOMPARE(p->frame(), 0u);
		p->previous(); // loop backwards
		QCOMPARE(p->frame(), 4u);
		p->set_frame(100); // clipped
		QCOMPARE(p->frame(), 4u);
		p->set_loop(false);
		p->next();
		QCOMPARE(p->frame(), 4u);
		// label "t = <frame>" as volume_movie
		bool found = false;
		for (auto &t : f.texts()) if (t->text == "t = 4") found = true;
		QVERIFY(found);
		// frames from a function (on-demand loading)
		std::vector<unsigned int> loaded;
		std::vector<double> frame(dx * dy);
		p->set_frame_source(3, [&](unsigned int k) {
			loaded.push_back(k);
			std::fill(frame.begin(), frame.end(), 10.0 * k);
			f.bind(dx, dy, frame.data());
		});
		p->next();
		p->next();
		QCOMPARE((int)(loaded.size()), 3);
		QCOMPARE(loaded.back(), 2u);
		QVERIFY(f.value_at(0, 0, v));
		QCOMPARE(v, 20.0);
	}

	void frame_player_playing()
	{
		const unsigned int dx = 4, dy = 4, dz = 50;
		std::vector<double> vol(dx * dy * dz, 1.0);
		const double *ch[1] = { vol.data() };
		figure &f = figure_by_name("playing");
		frame_player *p = f.player();
		p->set_stack(dx, dy, dz, 1, ch);
		p->set_frame_rate(100);
		QCOMPARE(p->frame_rate(), 100.0);
		p->play();
		QVERIFY(p->playing());
		QTest::qWait(300);
		unsigned int k = p->frame();
		QVERIFY2(k >= 3, qPrintable(QString::number(k)));
		p->pause();
		QVERIFY(!p->playing());
		unsigned int k2 = p->frame();
		QTest::qWait(100);
		QCOMPARE(p->frame(), k2);
		// F2 pauses the player too
		p->play();
		key(f, Qt::Key_F2);
		QVERIFY(f.paused());
		QVERIFY(!p->playing());
		key(f, Qt::Key_F2);
		QVERIFY(!f.paused());
	}

	void volume_movie_api()
	{
		const unsigned int dx = 16, dy = 12, dz = 6;
		std::vector<double> vol(dx * dy * dz);
		for (size_t k = 0; k < vol.size(); ++k) vol[k] = std::sin(0.01 * k);
		const double *ch[1] = { vol.data() };
		figure &f = volume_movie(dx, dy, dz, 1, ch, 40);
		QVERIFY(f.player()->playing());
		QCOMPARE(f.player()->frame_rate(), 25.0);
		QCOMPARE(f.get_colormap(), (int)(COLORMAP_JET));
		QTest::qWait(150);
		QVERIFY(f.player()->frame() > 0);
		f.player()->pause();
	}

	// ---------------------------------------------------------------------------------------- interaction
	void mouse_draw_rois()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("draw");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.show();
		QVERIFY(QTest::qWaitForWindowExposed(&f));
		f.refresh();
		// drag = circle (centre at the press, radius to the release)
		drag(f, 30, 20, 40, 20);
		QCOMPARE((int)(f.rois().size()), 1);
		const roi &c = f.rois().back();
		QCOMPARE(c.type, (int)(ROI_CIRCLE));
		QVERIFY(std::fabs(c.pts[0].x - 30) < 0.15 && std::fabs(c.pts[0].y - 20) < 0.15);
		QVERIFY(std::fabs(c.radius() - 10) < 0.3);
		// Ctrl + drag = rectangle
		drag(f, 5, 5, 15, 12, Qt::LeftButton, Qt::ControlModifier);
		QCOMPARE(f.rois().back().type, (int)(ROI_RECTANGLE));
		// freehand tool
		f.set_roi_tool(TOOL_POLYGON);
		mouse(f, QEvent::MouseButtonPress, 45, 30, Qt::LeftButton, Qt::LeftButton);
		mouse(f, QEvent::MouseMove, 55, 30, Qt::NoButton, Qt::LeftButton);
		mouse(f, QEvent::MouseMove, 55, 40, Qt::NoButton, Qt::LeftButton);
		mouse(f, QEvent::MouseButtonRelease, 45, 40, Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.rois().back().type, (int)(ROI_POLYGON));
		QVERIFY(f.rois().back().pts.size() >= 3);
		QVERIFY(f.roi_statistics(f.rois().back().id).n_pixel > 50);
		f.set_roi_tool(TOOL_CIRCLE);
		// Shift + click = iso-value contour at the value under the cursor
		mouse(f, QEvent::MouseButtonPress, 20, 20, Qt::LeftButton, Qt::LeftButton, Qt::ShiftModifier);
		mouse(f, QEvent::MouseButtonRelease, 20, 20, Qt::LeftButton, Qt::NoButton, Qt::ShiftModifier);
		QCOMPARE(f.rois().back().type, (int)(ROI_CONTOUR));
		QCOMPARE(f.rois().back().value, img[20 * DIMX + 20]);
		// a click without drag adds no circle
		size_t n = f.rois().size();
		mouse(f, QEvent::MouseButtonPress, 50, 10, Qt::LeftButton, Qt::LeftButton);
		mouse(f, QEvent::MouseButtonRelease, 50, 10, Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.rois().size(), n);
		// right drag pans
		double before = f.plot_widget()->xAxis->range().center();
		drag(f, 30, 20, 20, 20, Qt::RightButton);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().center() - before - 10) < 0.3);
		// wheel zooms
		double size_before = f.plot_widget()->xAxis->range().size();
		QPointF p = f.data_to_widget(30, 20);
		QWheelEvent we(p, f.plot_widget()->mapToGlobal(p), QPoint(), QPoint(0, 120), Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, false);
		QApplication::sendEvent(f.plot_widget(), &we);
		QVERIFY(f.plot_widget()->xAxis->range().size() < size_before);
	}

	void keys_points_zoom_pause()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("keys");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		// Ctrl + Shift + click: manual points; Backspace removes the last; Enter commits
		for (int k = 0; k < 4; ++k)
		{
			mouse(f, QEvent::MouseButtonPress, 10 + 5 * k, 10, Qt::LeftButton, Qt::LeftButton, Qt::ControlModifier | Qt::ShiftModifier);
			mouse(f, QEvent::MouseButtonRelease, 10 + 5 * k, 10, Qt::LeftButton, Qt::NoButton, Qt::ControlModifier | Qt::ShiftModifier);
		}
		QCOMPARE((int)(f.pending_points().size()), 4);
		key(f, Qt::Key_Backspace);
		QCOMPARE((int)(f.pending_points().size()), 3);
		key(f, Qt::Key_Return);
		QCOMPARE((int)(f.pending_points().size()), 0);
		QCOMPARE(f.rois().back().type, (int)(ROI_POINTS));
		QCOMPARE((int)(f.rois().back().pts.size()), 3);
		// point tool
		f.set_roi_tool(TOOL_POINTS);
		mouse(f, QEvent::MouseButtonPress, 3, 3, Qt::LeftButton, Qt::LeftButton);
		mouse(f, QEvent::MouseButtonRelease, 3, 3, Qt::LeftButton, Qt::NoButton);
		QCOMPARE((int)(f.pending_points().size()), 1);
		key(f, Qt::Key_Enter);
		QCOMPARE((int)(f.rois().back().pts.size()), 1);
		// + / - zoom
		double s0 = f.plot_widget()->xAxis->range().size();
		key(f, Qt::Key_Plus);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().size() - s0 / 1.25) < 1e-6 * s0);
		key(f, Qt::Key_Minus);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().size() - s0) < 1e-6 * s0);
		// F2 pause / resume
		key(f, Qt::Key_F2);
		QVERIFY(f.paused());
		key(f, Qt::Key_F2);
		QVERIFY(!f.paused());
		// Delete removes the selected region
		int id = f.rois().back().id;
		f.select_roi(id);
		key(f, Qt::Key_Delete);
		QVERIFY(!f.find_roi(id));
		// Escape is reported (waitkeyboard)
		QSignalSpy esc(&f, &figure::escape_pressed);
		key(f, Qt::Key_Escape);
		QCOMPARE(esc.count(), 1);
	}

	void plot_mode_pin_and_zoom()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("plot mode");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.set_keep_aspect(false);
		f.refresh();
		f.set_mouse_mode(MOUSE_PLOT);
		// click = pinned read-out point
		mouse(f, QEvent::MouseButtonPress, 12, 7, Qt::LeftButton, Qt::LeftButton);
		mouse(f, QEvent::MouseButtonRelease, 12, 7, Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.rois().back().type, (int)(ROI_PINNED));
		QCOMPARE(f.rois_panel()->tree()->topLevelItemCount(), 1);
		QVERIFY(f.rois_panel()->tree()->topLevelItem(0)->text(2).contains(QString::number(img[7 * DIMX + 12])));
		// Ctrl + drag = zoom to the rectangle (plot mode of mouse_opencv)
		drag(f, 10, 10, 30, 20, Qt::LeftButton, Qt::ControlModifier);
		QCPRange xr = f.plot_widget()->xAxis->range();
		QVERIFY(std::fabs(xr.lower - 10) < 0.2 && std::fabs(xr.upper - 30) < 0.2);
		// plain drag pans
		double c0 = f.plot_widget()->xAxis->range().center();
		drag(f, 20, 15, 15, 15);
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().center() - c0 - 5) < 0.2);
		QCOMPARE((int)(f.rois().size()), 1); // drags pin nothing
		// curves: the pinned point snaps to the nearest data point
		scatter *s = new scatter;
		s->set_data({ 1, 2, 3, 4 }, { 10, 20, 15, 5 });
		figure &g = plot(-1, s);
		g.resize(800, 600);
		g.refresh();
		g.set_mouse_mode(MOUSE_PLOT);
		mouse(g, QEvent::MouseButtonPress, 2.1, 19, Qt::LeftButton, Qt::LeftButton);
		mouse(g, QEvent::MouseButtonRelease, 2.1, 19, Qt::LeftButton, Qt::NoButton);
		QCOMPARE(g.rois().back().pts[0].x, 2.0);
		QCOMPARE(g.rois().back().pts[0].y, 20.0);
	}

	void edit_roi_handles()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("edit");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		int id = f.add_circle(30, 20, 10);
		// drag the rim handle: radius changes
		drag(f, 40, 20, 45, 20);
		QVERIFY(std::fabs(f.find_roi(id)->radius() - 15) < 0.3);
		QCOMPARE(f.selected_roi(), id);
		// drag the centre handle: the circle moves
		drag(f, 30, 20, 20, 25);
		QVERIFY(std::fabs(f.find_roi(id)->pts[0].x - 20) < 0.2 && std::fabs(f.find_roi(id)->pts[0].y - 25) < 0.2);
		QVERIFY(std::fabs(f.find_roi(id)->radius() - 15) < 0.3);
		QCOMPARE((int)(f.rois().size()), 1);
		// overlays can be hidden (drawings button)
		f.set_overlays_visible(false);
		QVERIFY(!f.plot_widget()->layer("rois")->visible());
		f.set_overlays_visible(true);
	}

	void click_selects_regions()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("select");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.show();
		QVERIFY(QTest::qWaitForWindowExposed(&f));
		f.refresh();
		const int c = f.add_circle(30, 20, 10);
		const int r = f.add_rectangle(3, 3, 15, 12);
		const int p = f.add_polygon({ { 45, 30 }, { 57, 30 }, { 57, 42 }, { 45, 42 } });
		const int pts = f.add_points({ { 5, 35 }, { 10, 40 } });
		const int pin = f.pin_point(20, 42);
		QVERIFY(f.selected_roi() != c);
		const size_t n = f.rois().size();
		// click inside a circle (away from its handles), a rectangle, a freehand contour; near points, a pin
		click(f, 33, 24);
		QCOMPARE(f.selected_roi(), c);
		QCOMPARE(list_selection(f), c);
		click(f, 9, 8);
		QCOMPARE(f.selected_roi(), r);
		QCOMPARE(list_selection(f), r);
		click(f, 50, 37);
		QCOMPARE(f.selected_roi(), p);
		click(f, 10.2, 40.2);
		QCOMPARE(f.selected_roi(), pts);
		click(f, 20.1, 41.9);
		QCOMPARE(f.selected_roi(), pin);
		// near the outline of the circle, just outside (2 pixels)
		const QPointF rim = f.data_to_widget(30, 10);
		mouse_px(f, QEvent::MouseButtonPress, rim + QPointF(0, -2), Qt::LeftButton, Qt::LeftButton);
		mouse_px(f, QEvent::MouseButtonRelease, rim + QPointF(0, -2), Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.selected_roi(), c);
		// a click on the empty image deselects (image and list)
		click(f, 40, 5);
		QCOMPARE(f.selected_roi(), -1);
		QCOMPARE(list_selection(f), -1);
		QCOMPARE(f.rois().size(), n);   // clicks create nothing
		// a small jitter is still a click; a drag inside a circle draws a new circle
		mouse(f, QEvent::MouseButtonPress, 33, 24, Qt::LeftButton, Qt::LeftButton);
		mouse_px(f, QEvent::MouseMove, f.data_to_widget(33, 24) + QPointF(2, 1), Qt::NoButton, Qt::LeftButton);
		mouse_px(f, QEvent::MouseButtonRelease, f.data_to_widget(33, 24) + QPointF(2, 1), Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.selected_roi(), c);
		QCOMPARE(f.rois().size(), n);
		drag(f, 33, 24, 36, 24);
		QCOMPARE(f.rois().size(), n + 1);
		QCOMPARE(f.rois().back().type, (int)(ROI_CIRCLE));
		QVERIFY(std::fabs(f.rois().back().radius() - 3) < 0.3);
		// list -> figure
		const int newest = f.rois().back().id;
		for (int k = 0; k < f.rois_panel()->tree()->topLevelItemCount(); ++k)
			if (f.rois_panel()->tree()->topLevelItem(k)->data(0, Qt::UserRole).toInt() == r)
				f.rois_panel()->tree()->setCurrentItem(f.rois_panel()->tree()->topLevelItem(k));
		QCOMPARE(f.selected_roi(), r);
		// overlapping regions: the most recent first, a repeated click at the same place cycles
		f.erase_overlay(newest);
		const int c2 = f.add_circle(32, 22, 9);
		click(f, 27, 25);
		QCOMPARE(f.selected_roi(), c2);
		click(f, 27, 25);
		QCOMPARE(f.selected_roi(), c);
		QCOMPARE(list_selection(f), c);
		click(f, 27, 25);
		QCOMPARE(f.selected_roi(), c2);
		std::vector<int> under = f.rois_at(f.data_to_widget(27, 25));
		QCOMPARE((int)(under.size()), 2);
		QCOMPARE(under[0], c2);
		// hidden drawings cannot be selected
		f.set_overlays_visible(false);
		click(f, 9, 8);
		QCOMPARE(f.selected_roi(), -1);
		f.set_overlays_visible(true);
		// Del deletes the selected region; Backspace does not (it removes manual points only)
		click(f, 9, 8);
		QCOMPARE(f.selected_roi(), r);
		key(f, Qt::Key_Backspace);
		QVERIFY(f.find_roi(r));
		key(f, Qt::Key_Delete);
		QVERIFY(!f.find_roi(r));
		QCOMPARE(f.selected_roi(), -1);
		// iso-value contour: a click on one of its points
		const int iso = f.add_contour(img[5 * DIMX + 40]);
		QVERIFY(iso > 0);
		const point q = f.find_roi(iso)->pts[f.find_roi(iso)->pts.size() / 2];
		click(f, q.x, q.y);
		QCOMPARE(f.selected_roi(), iso);
		QCOMPARE(list_selection(f), iso);
	}

	void right_click_menu()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("menu");
		f.resize(1000, 800);
		f.bind(DIMX, DIMY, img.data());
		f.show();
		QVERIFY(QTest::qWaitForWindowExposed(&f));
		f.refresh();
		int user_calls = -1;
		f.register_roi_action("my action", [&](figure &, int id) { user_calls = id; });
		const int c = f.add_circle(30, 20, 10);
		const int pts = f.add_points({ { 5, 35 }, { 10, 40 }, { 14, 36 } });
		// circle: user action and delete (no fit); the region becomes selected
		QStringList t = with_popup("my action", [&]() { click(f, 33, 24, Qt::RightButton); });
		QCOMPARE(t, QStringList({ "my action", "delete" }));
		QCOMPARE(user_calls, c);
		QCOMPARE(f.selected_roi(), c);
		// point set: fit circle as in the list
		t = with_popup("fit circle", [&]() { click(f, 10, 40, Qt::RightButton); });
		QCOMPARE(t, QStringList({ "fit circle", "my action", "delete" }));
		QCOMPARE(f.rois().back().type, (int)(ROI_CIRCLE));
		QCOMPARE(QString::fromStdString(f.rois().back().label), QString("fit of #%1").arg(pts));
		// delete from the menu
		t = with_popup("delete", [&]() { click(f, 33, 24, Qt::RightButton); });
		QVERIFY(t.contains("delete"));
		QVERIFY(!f.find_roi(c));
		// the list offers the same menu
		QTreeWidget *tree = f.rois_panel()->tree();
		QTreeWidgetItem *item = nullptr;
		for (int k = 0; k < tree->topLevelItemCount(); ++k)
			if (tree->topLevelItem(k)->data(0, Qt::UserRole).toInt() == pts) item = tree->topLevelItem(k);
		QVERIFY(item);
		t = with_popup("", [&]() { emit tree->customContextMenuRequested(tree->visualItemRect(item).center()); });
		QCOMPARE(t, QStringList({ "fit circle", "my action", "delete" }));
		// right click on the empty image: no menu; right drag pans without a menu
		t = with_popup("", [&]() { click(f, 45, 5, Qt::RightButton); });
		QVERIFY(t.isEmpty());
		const double before = f.plot_widget()->xAxis->range().center();
		t = with_popup("", [&]() { drag(f, 10, 40, 0, 40, Qt::RightButton); });
		QVERIFY(t.isEmpty());
		QVERIFY(std::fabs(f.plot_widget()->xAxis->range().center() - before - 10) < 0.3);
	}

	void plot_figure_regions()
	{
		// a figure with curves only: no circle / iso tools, panel with the ROI list only, curve statistics
		scatter *s = new scatter;
		s->label = "decay";
		std::vector<double> x, y;
		for (int k = 0; k < 50; ++k) { x.push_back(k); y.push_back(100.0 * std::exp(-k / 10.0)); }
		s->set_data(x, y);
		figure &f = plot(-1, s);
		barplot *b = new barplot;
		b->set_data({ 2, 4, 6 }, { 30, 40, 50 });
		f.plot(b);
		f.resize(1000, 700);
		f.show();
		QVERIFY(QTest::qWaitForWindowExposed(&f));
		f.refresh();
		QVERIFY(f.plot_figure());
		QVERIFY(!tool_action(f, "circle")->isVisible());
		QVERIFY(!tool_action(f, "iso")->isVisible());
		QVERIFY(tool_action(f, "rect")->isVisible() && tool_action(f, "rect")->isChecked());
		QVERIFY(tool_action(f, "freehand")->isVisible() && tool_action(f, "points")->isVisible());
		QTabWidget *side = f.side_panel();
		QVERIFY(!side->isTabVisible(side->indexOf((QWidget *)(f.contrast()))));
		QVERIFY(!side->isTabVisible(side->indexOf((QWidget *)(f.analysis()))));
		QVERIFY(side->isTabVisible(side->indexOf((QWidget *)(f.rois_panel()))));
		QVERIFY(!f.side_panel_shown());
		// a plain drag draws a rectangle (not a circle); the list opens with the statistics of each curve
		drag(f, 9.5, 20, 20.5, 45);
		QCOMPARE((int)(f.rois().size()), 1);
		const roi rr = f.rois().back();
		QCOMPARE(rr.type, (int)(ROI_RECTANGLE));
		QVERIFY(f.side_panel_shown());
		QCOMPARE(side->currentWidget(), (QWidget *)(f.rois_panel()));
		double x0 = std::min(rr.pts[0].x, rr.pts[1].x), x1 = std::max(rr.pts[0].x, rr.pts[1].x);
		double y0 = std::min(rr.pts[0].y, rr.pts[1].y), y1 = std::max(rr.pts[0].y, rr.pts[1].y);
		std::vector<double> in;
		for (size_t k = 0; k < x.size(); ++k) if (x[k] >= x0 && x[k] <= x1 && y[k] >= y0 && y[k] <= y1) in.push_back(y[k]);
		QVERIFY(in.size() >= 5);
		double m = 0, q = 0;
		for (double v : in) m += v;
		m /= in.size();
		for (double v : in) q += (v - m) * (v - m);
		const double sd = std::sqrt(q / in.size());
		std::vector<curve_region_stats> st = f.roi_curve_statistics(rr.id);
		QCOMPARE((int)(st.size()), 2);
		QCOMPARE(st[0].label, std::string("decay"));
		QCOMPARE((int)(st[0].n), (int)(in.size()));
		QVERIFY(close_rel(st[0].mean_y, m, 1e-12) && close_rel(st[0].stddev_y, sd, 1e-9));
		QCOMPARE(st[1].label, std::string("bars 1"));
		QCOMPARE((int)(st[1].n), 0);
		QTreeWidgetItem *it = f.rois_panel()->tree()->topLevelItem(0);
		QCOMPARE(it->text(1), QString("rectangle"));
		QCOMPARE(it->childCount(), 2);
		QCOMPARE(it->child(0)->text(1), QString("decay"));
		QCOMPARE(it->child(0)->text(3), QString::number((qulonglong)(in.size())));
		QCOMPARE(it->child(0)->text(4), QString::number(m, 'g', 8));
		QVERIFY(it->child(0)->text(2).startsWith("x "));
		// delete with the button
		click(f, 15, 30);
		QCOMPARE(f.selected_roi(), rr.id);
		for (QPushButton *pb : f.rois_panel()->findChildren<QPushButton *>()) if (pb->text() == "delete") pb->click();
		QVERIFY(f.rois().empty());
		// with Del
		drag(f, 9.5, 20, 20.5, 45);
		click(f, 15, 30);
		key(f, Qt::Key_Delete);
		QVERIFY(f.rois().empty());
		// with the right-click menu
		drag(f, 9.5, 20, 20.5, 45);
		QStringList t = with_popup("delete", [&]() { click(f, 15, 30, Qt::RightButton); });
		QCOMPARE(t, QStringList({ "delete" }));
		QVERIFY(f.rois().empty());
		// Shift+click (iso) does nothing on plots; freehand contour with statistics
		click(f, 15, 30, Qt::LeftButton, Qt::ShiftModifier);
		QVERIFY(f.rois().empty());
		f.set_roi_tool(TOOL_POLYGON);
		mouse(f, QEvent::MouseButtonPress, 0.5, 95, Qt::LeftButton, Qt::LeftButton);
		mouse(f, QEvent::MouseMove, 8.5, 95, Qt::NoButton, Qt::LeftButton);
		mouse(f, QEvent::MouseMove, 8.5, 35, Qt::NoButton, Qt::LeftButton);
		mouse(f, QEvent::MouseButtonRelease, 0.5, 35, Qt::LeftButton, Qt::NoButton);
		QCOMPARE(f.rois().back().type, (int)(ROI_POLYGON));
		st = f.roi_curve_statistics(f.rois().back().id);
		QCOMPARE((int)(st[0].n), 8);     // x = 1 .. 8, y 90.5 .. 44.9
		QCOMPARE(st[0].x_min, 1.0);
		QCOMPARE(st[0].x_max, 8.0);
		QCOMPARE((int)(st[1].n), 2);     // bars at x 4, 6 (y 40, 50); x 2 (y 30) is below
		QCOMPARE(st[1].mean_y, 45.0);
		// a circle added through the API (old code) is kept, listed and deletable
		f.set_roi_tool(TOOL_CIRCLE);     // not offered on plots: drags still draw rectangles
		const int c = f.add_circle(30, 5, 3);
		QVERIFY(f.roi_curve_statistics(c)[0].n >= 1);
		drag(f, 35, 20, 45, 40);
		QCOMPARE(f.rois().back().type, (int)(ROI_RECTANGLE));
		click(f, 31, 6);
		QCOMPARE(f.selected_roi(), c);
		key(f, Qt::Key_Delete);
		QVERIFY(!f.find_roi(c));
		// Ctrl+drag zoom in plot mode is unchanged
		f.set_mouse_mode(MOUSE_PLOT);
		drag(f, 10, 20, 30, 60, Qt::LeftButton, Qt::ControlModifier);
		QCPRange xr = f.plot_widget()->xAxis->range();
		QVERIFY(std::fabs(xr.lower - 10) < 0.3 && std::fabs(xr.upper - 30) < 0.3);
		// binding an image makes it an image figure again (all tools, all tabs)
		std::vector<double> img = test_image();
		f.bind(DIMX, DIMY, img.data());
		QVERIFY(!f.plot_figure());
		QVERIFY(tool_action(f, "circle")->isVisible() && tool_action(f, "circle")->isChecked());
		QVERIFY(side->isTabVisible(side->indexOf((QWidget *)(f.contrast()))));
	}

	// ---------------------------------------------------------------------------------------- plots
	void scatter_bars_legend_log()
	{
		std::vector<double> x(50), y(50);
		for (int k = 0; k < 50; ++k) { x[k] = k + 1; y[k] = std::exp(-0.1 * k); }
		y[10] = std::numeric_limits<double>::quiet_NaN();
		scatter *s = new scatter;
		s->dimpoint = 50; s->x = x.data(); s->y = y.data();
		s->label = "decay";
		figure &f = plot(-1, s);
		QVERIFY(f.y_up()); // plots: y upwards (plot() of the OpenCV library)
		QVERIFY(f.plot_widget()->legend->visible());
		for (int m = MARKER_NONE; m <= MARKER_DIAMOND; ++m)
		{
			scatter t;
			t.set_data({ 1, 2 }, { 0.5, 0.25 });
			t.set_marker_type(m);
			QCOMPARE(t.get_marker_type(), m);
			f.plot(t);
		}
		QCOMPARE((int)(f.scatters().size()), 7);
		f.set_log_y(true);
		f.set_log_x(true);
		f.refresh();
		QCOMPARE(f.plot_widget()->yAxis->scaleType(), QCPAxis::stLogarithmic);
		// external data changed + show(): the curve follows (pointer binding)
		y[0] = 123.0;
		f.refresh();
		QCPCurve *c = qobject_cast<QCPCurve *>(f.plot_widget()->plottable(0));
		QVERIFY(c);
		QCOMPARE(c->data()->at(0)->value, 123.0);
		QVERIFY(std::isnan(c->data()->at(10)->value));
		// bars: edges between the midpoints of uneven x, all styles
		barplot *b = new barplot;
		b->set_data({ 0, 1, 3, 4 }, { 5, 2, 7, 1 });
		b->label = "hist";
		figure &g = plot(-1, b);
		bar_plottable *bp = nullptr;
		for (int k = 0; k < g.plot_widget()->plottableCount(); ++k)
			if ((bp = qobject_cast<bar_plottable *>(g.plot_widget()->plottable(k)))) break;
		QVERIFY(bp);
		double l, r;
		bp->bar_edges(0, l, r); QCOMPARE(l, -0.5); QCOMPARE(r, 0.5);
		bp->bar_edges(1, l, r); QCOMPARE(l, 0.5); QCOMPARE(r, 2.0);
		bp->bar_edges(3, l, r); QCOMPARE(l, 3.5); QCOMPARE(r, 4.5);
		for (int t = BAR_NONE; t <= BAR_TOPLINE; ++t)
		{
			b->set_bar_type(t);
			g.refresh();
			QCOMPARE(bp->bar_type(), t);
			QVERIFY(!g.plot_widget()->toPixmap(300, 200).isNull());
		}
		// erase a curve by its overlay id
		int sid = f.overlay_id(s);
		QVERIFY(sid > 0);
		QVERIFY(f.erase_overlay(sid));
		QCOMPARE((int)(f.scatters().size()), 6);
	}

	void texts_and_axes()
	{
		figure &f = figure_by_name("texts");
		scatter s;
		s.set_data({ 0, 1 }, { 0, 1 });
		f.plot(s);
		text_relative *t = new text_relative;
		t->text = "t = 0";
		f.add_text(t);
		text_absolute *a = new text_absolute;
		a->text = "here";
		a->x[0] = 0.5; a->x[1] = 0.5;
		f.add_text(a);
		f.get_axes().xlabel = "lag";
		f.get_axes().ylabel = "D(q, lag)";
		f.get_axes().title = "title";
		f.refresh();
		QCOMPARE(f.plot_widget()->xAxis->label(), QString("lag"));
		int texts = 0;
		for (int k = 0; k < f.plot_widget()->itemCount(); ++k)
			if (QCPItemText *it = qobject_cast<QCPItemText *>(f.plot_widget()->item(k)))
			{
				if (it->text() == "t = 0") { ++texts; QCOMPARE(it->position->type(), QCPItemPosition::ptAxisRectRatio); }
				if (it->text() == "here") { ++texts; QCOMPARE(it->position->type(), QCPItemPosition::ptPlotCoords); }
			}
		QCOMPARE(texts, 2);
		t->text = "t = 5";
		f.refresh();
		bool found = false;
		for (int k = 0; k < f.plot_widget()->itemCount(); ++k)
			if (QCPItemText *it = qobject_cast<QCPItemText *>(f.plot_widget()->item(k))) if (it->text() == "t = 5") found = true;
		QVERIFY(found);
	}

	void analysis_plugins()
	{
		std::vector<double> img = test_image();
		figure &f = figure_by_name("analysis");
		f.bind(DIMX, DIMY, img.data());
		f.refresh();
		register_builtin_analyses(f);
		QCOMPARE((int)(f.analysis_names().size()), 4);
		int c = f.add_circle(30, 20, 10);
		f.select_roi(c);
		analysis_result r = f.run_analysis("averager");
		QVERIFY(r.error.empty());
		bool ok = false;
		for (auto &kv : r.values) if (kv.first == "pixels" && kv.second == "317") ok = true;
		QVERIFY(ok);
		r = f.run_analysis("angular average");
		QVERIFY(r.error.empty());
		QCOMPARE((int)(r.curve_x.size()), 10);
		// ring 0 = the centre pixel only
		QCOMPARE(r.curve_y[0], img[20 * DIMX + 30]);
		// custom plug-in: receives the pixels of the ROI
		f.register_analysis("count above 0", [](const analysis_input &in) {
			analysis_result res;
			size_t n = 0;
			for (auto k : in.pixels) if (in.data[k] > 0) ++n;
			res.values.push_back({ "n", std::to_string(n) });
			return res;
		});
		r = f.run_analysis("count above 0", c);
		size_t expect = 0;
		for (auto k : f.roi_pixels(c)) if (img[k] > 0) ++expect;
		QCOMPARE(r.values[0].second, std::to_string(expect));
		QVERIFY(f.analysis()->table()->rowCount() >= 1);
		// whole image when nothing is selected
		f.select_roi(-1);
		r = f.run_analysis("averager");
		for (auto &kv : r.values) if (kv.first == "pixels") QCOMPARE(kv.second, std::to_string(DIMX * DIMY));
		// angular average needs a circle
		r = f.run_analysis("angular average");
		QVERIFY(!r.error.empty());
		QVERIFY(!f.run_analysis("nope").error.empty());
	}

	// ---------------------------------------------------------------------------------------- threads
	void thread_safe_updates()
	{
		figure &f = figure_by_name("threads");
		f.refresh();
		unsigned long long r0 = f.refresh_count();
		std::thread worker([&f]() {
			for (int k = 1; k <= 20; ++k)
			{
				std::vector<double> frame(32 * 16, (double)(k));
				f.post_image(32, 16, std::move(frame));
				std::this_thread::sleep_for(std::chrono::milliseconds(2));
			}
		});
		worker.join();
		QTRY_VERIFY(f.refresh_count() > r0);
		QCoreApplication::processEvents();
		QCOMPARE(f.dimx(), 32u);
		double v;
		QVERIFY(f.value_at(0, 0, v));
		QCOMPARE(v, 20.0); // the last frame wins
		QVERIFY(f.refresh_count() - r0 <= 20);
		// notify from a thread: external memory re-read in the GUI thread
		std::vector<double> mem(10 * 10, 1.0);
		f.bind(10, 10, mem.data());
		f.refresh();
		unsigned long long r1 = f.refresh_count();
		std::thread w2([&]() {
			for (int k = 0; k < 100; ++k) f.notify_data_updated(); // coalesced
		});
		w2.join();
		mem[0] = 7.0; // written before the GUI thread runs the queued refresh
		QTRY_VERIFY(f.refresh_count() > r1);
		QCoreApplication::processEvents();
		QVERIFY(f.refresh_count() - r1 <= 2);
		double mn, mx;
		f.current_range(mn, mx);
		QCOMPARE(mx, 7.0);
	}

	void pause_defers_updates()
	{
		figure &f = figure_by_name("pause");
		std::vector<double> mem(10 * 10, 1.0);
		f.bind(10, 10, mem.data());
		f.refresh();
		f.set_paused(true);
		unsigned long long r0 = f.refresh_count();
		f.post_image(4, 4, std::vector<double>(16, 5.0));
		QTest::qWait(50);
		QCOMPARE(f.refresh_count(), r0);
		QCOMPARE(f.dimx(), 10u);
		f.set_paused(false);
		QTRY_COMPARE(f.dimx(), 4u);
		QVERIFY(f.refresh_count() > r0);
	}
};

int main(int argc, char **argv)
{
	// never on the screen
	qputenv("QT_QPA_PLATFORM", "offscreen");
	qunsetenv("DISPLAY");
	qunsetenv("WAYLAND_DISPLAY");
	QApplication app(argc, argv);
	test_qtfigure t;
	return QTest::qExec(&t, argc, argv);
}

#include "test_qtfigure.moc"
