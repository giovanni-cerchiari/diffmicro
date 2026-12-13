/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "qtf_figure.h"
#include "qtf_panels.h"
#include "qtf_plottables.h"

#include "qcustomplot.h"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QFileDialog>
#include <QFileInfo>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QMenu>
#include <QScreen>
#include <QSvgGenerator>
#include <QTabWidget>
#include <QToolBar>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace qtfigure {

namespace {
/*!a press and release closer than this (screen pixels, largest distance during the drag) is a click, not a drag*/
const double CLICK_TOLERANCE = 4.0;
}

std::string snapshot_folder("./");
unsigned int snapshot_sequential_number(0);
std::string snapshot_format("png");

const char *colormap_name(int cmap)
{
	switch (cmap)
	{
	case COLORMAP_GREY: return "grey";
	case COLORMAP_JET: return "jet";
	case COLORMAP_VIRIDIS: return "viridis";
	case COLORMAP_MAGMA: return "magma";
	case COLORMAP_HOT: return "hot";
	case COLORMAP_THERMAL: return "thermal";
	case COLORMAP_POLAR: return "polar";
	case COLORMAP_SPECTRUM: return "spectrum";
	default: return "?";
	}
}

const char *roi_type_name(int type)
{
	switch (type)
	{
	case ROI_CIRCLE: return "circle";
	case ROI_RECTANGLE: return "rectangle";
	case ROI_POLYGON: return "polygon";
	case ROI_CONTOUR: return "contour";
	case ROI_POINTS: return "points";
	case ROI_PINNED: return "point";
	default: return "?";
	}
}

double roi::radius() const
{
	if (pts.size() < 2) return 0.0;
	double dx = pts[1].x - pts[0].x, dy = pts[1].y - pts[0].y;
	return std::sqrt(dx * dx + dy * dy);
}

namespace {

QCPColorGradient make_gradient(int cmap)
{
	QCPColorGradient g;
	auto stops = [&g](std::initializer_list<const char *> cols) {
		g.clearColorStops();
		int n = (int)(cols.size()), k = 0;
		for (const char *c : cols) g.setColorStopAt((double)(k++) / (double)(n - 1), QColor(c));
		g.setColorInterpolation(QCPColorGradient::ciRGB);
	};
	switch (cmap)
	{
	case COLORMAP_JET: g.loadPreset(QCPColorGradient::gpJet); break;
	case COLORMAP_HOT: g.loadPreset(QCPColorGradient::gpHot); break;
	case COLORMAP_THERMAL: g.loadPreset(QCPColorGradient::gpThermal); break;
	case COLORMAP_POLAR: g.loadPreset(QCPColorGradient::gpPolar); break;
	case COLORMAP_SPECTRUM: g.loadPreset(QCPColorGradient::gpSpectrum); break;
	case COLORMAP_VIRIDIS:
		stops({ "#440154", "#472c7a", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725" });
		break;
	case COLORMAP_MAGMA:
		stops({ "#000004", "#1c1044", "#4f127b", "#812581", "#b5367a", "#e55064", "#fb8761", "#fec287", "#fcfdbf" });
		break;
	default: g.loadPreset(QCPColorGradient::gpGrayscale); break;
	}
	g.setNanHandling(QCPColorGradient::nhTransparent);
	g.setLevelCount(512);
	return g;
}

QCPScatterStyle::ScatterShape marker_shape(int m)
{
	switch (m)
	{
	case MARKER_CIRCLE: return QCPScatterStyle::ssCircle;
	case MARKER_RECTANGLE: return QCPScatterStyle::ssSquare;
	case MARKER_CROSS: return QCPScatterStyle::ssCross;
	case MARKER_TRIANGLE: return QCPScatterStyle::ssTriangle;
	case MARKER_DIAMOND: return QCPScatterStyle::ssDiamond;
	default: return QCPScatterStyle::ssNone;
	}
}

std::string fmt(double v, int prec = 6)
{
	std::ostringstream s;
	s.precision(prec);
	s << v;
	return s.str();
}

// plot colours (tab10)
const QColor k_colours[] = { QColor("#1f77b4"), QColor("#ff7f0e"), QColor("#2ca02c"), QColor("#d62728"), QColor("#9467bd"),
	QColor("#8c564b"), QColor("#e377c2"), QColor("#7f7f7f"), QColor("#bcbd22"), QColor("#17becf") };

} // namespace

//==============================================================================================================
figure::figure(const std::string &name, int id, QWidget *parent)
	: QWidget(parent), m_name(name.empty() ? std::string("figure") : name), m_id(id)
{
	setWindowTitle(QString::fromStdString(m_name));
	build_ui();
}

figure::~figure()
{
	if (m_plot) m_plot->removeEventFilter(this);
}

void figure::build_ui()
{
	QVBoxLayout *lay = new QVBoxLayout(this);
	lay->setContentsMargins(2, 2, 2, 2);
	lay->setSpacing(2);

	m_toolbar = new QToolBar(this);
	m_toolbar->setIconSize(QSize(16, 16));
	m_toolbar->setToolButtonStyle(Qt::ToolButtonTextOnly);
	lay->addWidget(m_toolbar);

	QHBoxLayout *row = new QHBoxLayout();
	row->setSpacing(2);
	m_plot = new QCustomPlot(this);
	m_plot->setInteractions(QCP::Interactions());
	m_plot->setMouseTracking(true);
	m_plot->setFocusPolicy(Qt::StrongFocus);
	m_plot->installEventFilter(this);
	m_plot->setMinimumSize(200, 150);
	m_plot->addLayer("rois", m_plot->layer("main"), QCustomPlot::limAbove);
	m_plot->legend->setVisible(false);
	m_plot->xAxis2->setVisible(false);
	m_plot->yAxis2->setVisible(false);
	// square physical units on images (set_keep_aspect), also after resizes
	connect(m_plot, &QCustomPlot::afterLayout, this, [this]() {
		// a view never changed by the user is fitted again when the plot area changes size
		if (m_dimc > 0 && !m_user_view && m_plot->axisRect()->rect().size() != m_fit_size) reset_view(false);
		else enforce_aspect();
	});
	row->addWidget(m_plot, 1);

	m_side = new QTabWidget(this);
	m_side->setMinimumWidth(300);
	m_side->setMaximumWidth(460);
	m_contrast = new contrast_panel(this);
	m_roi_panel = new roi_panel(this);
	m_analysis = new analysis_panel(this);
	m_side->addTab(m_contrast, "Contrast");
	m_side->addTab(m_roi_panel, "ROIs");
	m_side->addTab(m_analysis, "Analysis");
	row->addWidget(m_side, 0);
	m_side->setVisible(false);
	lay->addLayout(row, 1);

	m_status_label = new QLabel(this);
	m_status_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
	m_status_label->setMinimumHeight(m_status_label->fontMetrics().height() + 4);
	lay->addWidget(m_status_label);

	// toolbar (the buttons of window_control_opencv and the keys of keyboard_opencv)
	m_act_mode = m_toolbar->addAction("plot mode");
	m_act_mode->setCheckable(true);
	m_act_mode->setToolTip("drawing mode (unchecked): left drag draws regions; plot mode: click pins a value, drag pans, Ctrl+drag zooms");
	connect(m_act_mode, &QAction::toggled, this, [this](bool on) { set_mouse_mode(on ? MOUSE_PLOT : MOUSE_DRAWING); });
	m_tool_group = new QActionGroup(this);
	const char *tool_names[] = { "circle", "rect", "freehand", "iso", "points" };
	const char *tool_tips[] = { "drag: circle (centre, radius)", "drag: rectangle (also Ctrl+drag)", "drag: freehand closed contour",
		"click: iso-value contour at the value under the cursor (also Shift+click)", "click: manual point (also Ctrl+Shift+click); Backspace removes the last, Enter commits" };
	for (int t = 0; t < 5; ++t)
	{
		QAction *a = m_toolbar->addAction(tool_names[t]);
		a->setCheckable(true);
		a->setToolTip(tool_tips[t]);
		a->setData(t);
		a->setChecked(t == m_tool);
		m_tool_group->addAction(a);
	}
	connect(m_tool_group, &QActionGroup::triggered, this, [this](QAction *a) { set_roi_tool(a->data().toInt()); });
	m_toolbar->addSeparator();
	m_act_overlays = m_toolbar->addAction("drawings");
	m_act_overlays->setCheckable(true);
	m_act_overlays->setChecked(true);
	m_act_overlays->setToolTip("show / hide the regions, marks and texts");
	connect(m_act_overlays, &QAction::toggled, this, [this](bool on) { set_overlays_visible(on); });
	m_act_flip = m_toolbar->addAction("flip y");
	m_act_flip->setToolTip("flip the y axis");
	connect(m_act_flip, &QAction::triggered, this, [this]() { y_flip(); });
	QAction *a = m_toolbar->addAction("fit");
	a->setToolTip("show everything (reset the view)");
	connect(a, &QAction::triggered, this, [this]() { reset_view(); replot_now(); });
	a = m_toolbar->addAction("+");
	a->setToolTip("zoom in (key +)");
	connect(a, &QAction::triggered, this, [this]() { zoom(1.25, 1.25); replot_now(); });
	a = m_toolbar->addAction("-");
	a->setToolTip("zoom out (key -)");
	connect(a, &QAction::triggered, this, [this]() { zoom(0.8, 0.8); replot_now(); });
	m_toolbar->addSeparator();
	a = m_toolbar->addAction("snapshot");
	a->setToolTip("numbered snapshot in the snapshot folder (F1)");
	connect(a, &QAction::triggered, this, [this]() { snapshot(); });
	a = m_toolbar->addAction("export...");
	a->setToolTip("save as PNG, SVG, PDF, JPG or BMP");
	connect(a, &QAction::triggered, this, [this]() {
		QString f = QFileDialog::getSaveFileName(this, "Export figure", QString::fromStdString(m_name) + ".png",
			"PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;JPEG (*.jpg);;BMP (*.bmp)");
		if (!f.isEmpty()) save_display(f.toStdString());
	});
	m_act_pause = m_toolbar->addAction("pause");
	m_act_pause->setCheckable(true);
	m_act_pause->setToolTip("pause / resume live updates (F2)");
	connect(m_act_pause, &QAction::toggled, this, [this](bool on) { if (on != m_paused) set_paused(on); });
	m_act_panel = m_toolbar->addAction("panel");
	m_act_panel->setCheckable(true);
	m_act_panel->setToolTip("contrast / regions / analysis panel");
	connect(m_act_panel, &QAction::toggled, this, [this](bool on) { m_side->setVisible(on); });
	// first in the toolbar: never in the overflow menu of a narrow figure (the ROI list is there)
	m_toolbar->removeAction(m_act_panel);
	m_toolbar->insertAction(m_act_mode, m_act_panel);
	m_toolbar->insertSeparator(m_act_mode);

	set_y_up(false);
	m_y_up_set = false;
	update_figure_kind();
	resize(900, 650);
}

//------------------------------------------------------------------------------------------------------------
// image binding and display

void figure::create_display_window(unsigned int display_dimx, unsigned int display_dimy)
{
	if (0 == display_dimx || 0 == display_dimy) return;
	QSize extra = size() - m_plot->size();
	if (extra.width() < 0 || extra.height() < 0) extra = QSize(0, 60);
	resize((int)(display_dimx) + extra.width(), (int)(display_dimy) + extra.height());
}

void figure::bind(unsigned int dimx, unsigned int dimy, const double *img, unsigned int channel)
{
	if (nullptr == img) return;
	if (channel > m_dimc || 2 < channel)
	{
		std::fprintf(stderr, "qtfigure: bind: channel %u not allowed (bind the channels in order, at most 3)\n", channel);
		return;
	}
	if (0 == channel)
	{
		if (dimx != m_dimx || dimy != m_dimy) m_view_initialised = false;
		m_dimx = dimx;
		m_dimy = dimy;
		if (!m_y_up_set) set_y_up(false);
	}
	m_image[channel] = img;
	if (channel == m_dimc) m_dimc = channel + 1;
	update_figure_kind();
	// a top-level image figure opens its side panel once (the user may close it; later binds leave it closed)
	if (!m_panel_auto_opened && nullptr == parentWidget())
	{
		m_panel_auto_opened = true;
		m_act_panel->setChecked(true);
	}
}

void figure::unbind()
{
	m_dimx = m_dimy = m_dimc = 0;
	for (auto &p : m_image) p = nullptr;
	m_view_initialised = false;
	update_figure_kind();
}

void figure::intensity_scale(bool auto_scale, double mn, double mx)
{
	if (auto_scale) set_scale_mode(SCALE_AUTO);
	else
	{
		m_manual[0] = mn;
		m_manual[1] = mx;
		set_scale_mode(SCALE_MANUAL);
	}
}

void figure::show()
{
	refresh();
	if (!isVisible()) QWidget::show();
}

void figure::refresh()
{
	// a figure that was never shown (offscreen use, exports) still needs the geometry of its plot
	if (!isVisible() && layout())
	{
		layout()->activate();
		m_plot->setViewport(m_plot->rect());
	}
	compute_ranges(true);
	apply_image();
	apply_range();
	apply_plots();
	apply_axes();
	if (!m_view_initialised && (m_dimc > 0))
	{
		reset_view();
		m_view_initialised = true;
	}
	rebuild_overlay_items();
	replot_now();
	m_contrast->sync_from_figure(true);
	m_roi_panel->sync_from_figure();
	m_analysis->auto_run();
	++m_refresh_count;
	emit data_refreshed();
}

void figure::setscale(double scalex, double scaley)
{
	const double epsilon = 1. / 10000000000;
	if (epsilon > std::fabs(scalex) || epsilon > std::fabs(scaley))
	{
		scalex = 1.0;
		scaley = 1.0;
	}
	m_scale[0] = std::fabs(scalex);
	m_scale[1] = std::fabs(scaley);
	m_view_initialised = false;
}

void figure::setdisplayscale(double dsx, double dsy)
{
	m_user_view = true;
	QRect r = m_plot->axisRect()->rect();
	double w = std::max(1, r.width()), h = std::max(1, r.height());
	QCPRange x = m_plot->xAxis->range(), y = m_plot->yAxis->range();
	m_plot->xAxis->setRange(x.lower, x.lower + std::fabs(dsx) * w);
	m_plot->yAxis->setRange(y.lower, y.lower + std::fabs(dsy) * h);
	m_view_initialised = true;
}

void figure::set_display_area(const double top_left[], const double bottom_right[])
{
	m_user_view = true;
	for (int i = 0; i < 2; ++i)
		if (0.000000001 > std::fabs(top_left[i] - bottom_right[i])) return;
	m_plot->xAxis->setRange(std::min(top_left[0], bottom_right[0]), std::max(top_left[0], bottom_right[0]));
	m_plot->yAxis->setRange(std::min(top_left[1], bottom_right[1]), std::max(top_left[1], bottom_right[1]));
	m_view_initialised = true;
	replot_queued();
}

void figure::zoom(double zoomx, double zoomy)
{
	m_user_view = true;
	const double epsilon = 1. / 10000000000;
	if (epsilon > std::fabs(zoomx) || epsilon > std::fabs(zoomy)) { zoomx = 1.0; zoomy = 1.0; }
	m_plot->xAxis->scaleRange(1.0 / zoomx);
	m_plot->yAxis->scaleRange(1.0 / zoomy);
	m_view_initialised = true;
	replot_queued();
}

void figure::movewindow(int x, int y)
{
	QWidget *w = window();
	w->move(x, y);
}

void figure::movewindow(float x, float y)
{
	if (x < 0 || y < 0 || x >= 1 || y >= 1) return;
	QScreen *s = QGuiApplication::primaryScreen();
	if (!s) return;
	QRect g = s->availableGeometry();
	movewindow((int)(g.x() + x * g.width()), (int)(g.y() + y * g.height()));
}

void figure::y_flip()
{
	set_y_up(!m_y_up);
	replot_queued();
}

void figure::set_y_up(bool up)
{
	m_y_up = up;
	m_y_up_set = true;
	m_plot->yAxis->setRangeReversed(!up);
}

double figure::display_scalex() const
{
	int w = std::max(1, m_plot->axisRect()->width());
	return m_plot->xAxis->range().size() / (double)(w);
}

double figure::display_scaley() const
{
	int h = std::max(1, m_plot->axisRect()->height());
	return m_plot->yAxis->range().size() / (double)(h);
}

int figure::display_dimx() const { return m_plot->axisRect()->width(); }
int figure::display_dimy() const { return m_plot->axisRect()->height(); }

double figure::minval() const
{
	double mn, mx;
	finite_min_max((std::uint64_t)(m_dimx) * m_dimy, m_image[0], mn, mx);
	return mn;
}

double figure::maxval() const
{
	double mn, mx;
	finite_min_max((std::uint64_t)(m_dimx) * m_dimy, m_image[0], mn, mx);
	return mx;
}

image_geometry figure::geometry() const
{
	image_geometry g;
	g.dimx = m_dimx;
	g.dimy = m_dimy;
	g.sx = m_scale[0];
	g.sy = m_scale[1];
	return g;
}

bool figure::save_display(const std::string &filename, int width, int height)
{
	QString f = QString::fromStdString(filename);
	QString ext = QFileInfo(f).suffix().toLower();
	if (m_plot->width() <= 1 || m_plot->height() <= 1) m_plot->resize(800, 600);
	if (0 == width) width = m_plot->width();
	if (0 == height) height = m_plot->height();
	m_plot->replot();
	if ("pdf" == ext) return m_plot->savePdf(f, width, height);
	if ("svg" == ext)
	{
		QSvgGenerator gen;
		gen.setFileName(f);
		gen.setSize(QSize(width, height));
		gen.setViewBox(QRect(0, 0, width, height));
		gen.setTitle(QString::fromStdString(m_name));
		QCPPainter painter;
		if (!painter.begin(&gen)) return false;
		m_plot->toPainter(&painter, width, height);
		painter.end();
		return QFileInfo(f).size() > 0;
	}
	if ("jpg" == ext || "jpeg" == ext) return m_plot->saveJpg(f, width, height);
	if ("bmp" == ext) return m_plot->saveBmp(f, width, height);
	if (ext.isEmpty()) f += ".png";
	return m_plot->savePng(f, width, height);
}

//------------------------------------------------------------------------------------------------------------
// intensity scale

void figure::set_scale_mode(int mode)
{
	if (mode < SCALE_AUTO || mode > SCALE_PERCENTILE) return;
	m_scale_mode = mode;
}

void figure::set_manual_range(double mn, double mx)
{
	m_manual[0] = mn;
	m_manual[1] = mx;
	m_scale_mode = SCALE_MANUAL;
}

void figure::set_percentiles(double p_low, double p_high)
{
	m_percentile[0] = std::max(0.0, std::min(100.0, p_low));
	m_percentile[1] = std::max(0.0, std::min(100.0, p_high));
	if (m_percentile[0] > m_percentile[1]) std::swap(m_percentile[0], m_percentile[1]);
	m_scale_mode = SCALE_PERCENTILE;
}

void figure::set_trackbar(int lo, int hi)
{
	m_trackbar.set(lo, hi);
}

void figure::compute_ranges(bool data_changed)
{
	const std::uint64_t n = (std::uint64_t)(m_dimx) * m_dimy;
	double mn = 0.0, mx = 1.0;
	if (data_changed)
	{
		// finite minimum / maximum over all channels (one pass over the data per refresh)
		bool any = false;
		for (unsigned int c = 0; c < m_dimc; ++c)
		{
			double a, b;
			if (!finite_min_max(n, m_image[c], a, b)) continue;
			if (!any) { m_data_range[0] = a; m_data_range[1] = b; any = true; }
			else { m_data_range[0] = std::min(m_data_range[0], a); m_data_range[1] = std::max(m_data_range[1], b); }
		}
		if (!any) { m_data_range[0] = 0.0; m_data_range[1] = 1.0; }
	}
	if (m_dimc > 0)
	{
		if (SCALE_MANUAL == m_scale_mode)
		{
			mn = m_manual[0];
			mx = m_manual[1];
		}
		else if (SCALE_AUTO == m_scale_mode)
		{
			mn = m_data_range[0];
			mx = m_data_range[1];
		}
		else
		{
			bool any = false;
			for (unsigned int c = 0; c < m_dimc; ++c)
			{
				double a, b;
				if (!percentile_range(n, m_image[c], m_percentile[0], m_percentile[1], a, b)) continue;
				if (!any) { mn = a; mx = b; any = true; }
				else { mn = std::min(mn, a); mx = std::max(mx, b); }
			}
		}
	}
	m_base_range[0] = mn;
	m_base_range[1] = mx;
	if (SCALE_MANUAL == m_scale_mode)
	{
		m_range[0] = mn;
		m_range[1] = mx;
	}
	else m_trackbar.range(mn, mx, m_range[0], m_range[1]);
	if (!(m_range[1] > m_range[0]))
	{
		double c = m_range[0];
		m_range[0] = c - 0.5;
		m_range[1] = c + 0.5;
	}
}

void figure::apply_image()
{
	if (0 == m_dimc || nullptr == m_image[0] || 0 == m_dimx || 0 == m_dimy)
	{
		if (m_cmap) m_cmap->setVisible(false);
		if (m_rgb) m_rgb->setVisible(false);
		if (m_colour_scale_in_layout)
		{
			m_plot->plotLayout()->take(m_colour_scale);
			m_plot->plotLayout()->simplify();
			m_colour_scale_in_layout = false;
		}
		return;
	}
	const double sx = m_scale[0], sy = m_scale[1];
	if (1 == m_dimc)
	{
		if (m_rgb) m_rgb->setVisible(false);
		if (!m_cmap)
		{
			m_cmap = new colour_map_plottable(m_plot->xAxis, m_plot->yAxis);
			m_cmap->removeFromLegend();
			m_cmap->setInterpolate(false);
			m_cmap->setTightBoundary(false);
			m_cmap->setGradient(make_gradient(m_colormap));
			m_colour_scale = new QCPColorScale(m_plot);
			m_colour_scale->setType(QCPAxis::atRight);
			m_cmap->setColorScale(m_colour_scale);
			QCPMarginGroup *mg = new QCPMarginGroup(m_plot);
			m_plot->axisRect()->setMarginGroup(QCP::msBottom | QCP::msTop, mg);
			m_colour_scale->setMarginGroup(QCP::msBottom | QCP::msTop, mg);
		}
		m_cmap->setVisible(true);
		QCPColorMapData *d = m_cmap->data();
		if (d->keySize() != (int)(m_dimx) || d->valueSize() != (int)(m_dimy)) d->setSize((int)(m_dimx), (int)(m_dimy));
		double xr = std::max((double)(m_dimx - 1) * sx, 1e-12), yr = std::max((double)(m_dimy - 1) * sy, 1e-12);
		d->setRange(QCPRange(0.0, xr), QCPRange(0.0, yr));
		const double *src = m_image[0];
		for (unsigned int j = 0; j < m_dimy; ++j)
		{
			const double *row = src + (std::uint64_t)(j) * m_dimx;
			for (unsigned int i = 0; i < m_dimx; ++i) d->setCell((int)(i), (int)(j), row[i]);
		}
		m_cmap->mark_data_changed();
		apply_colour_bar();
		return;
	}
	// 2 or 3 channels: composed into a QImage
	if (m_cmap) m_cmap->setVisible(false);
	if (m_colour_scale_in_layout)
	{
		m_plot->plotLayout()->take(m_colour_scale);
		m_plot->plotLayout()->simplify();
		m_colour_scale_in_layout = false;
	}
	if (!m_rgb)
	{
		m_rgb = new rgb_image_plottable(m_plot->xAxis, m_plot->yAxis);
		m_rgb->removeFromLegend();
	}
	m_rgb->setVisible(true);
	QImage img((int)(m_dimx), (int)(m_dimy), QImage::Format_RGB32);
	const double lo = m_range[0], span = m_range[1] - m_range[0];
	auto norm = [lo, span](double v) {
		if (!std::isfinite(v)) return 0.0;
		double t = (v - lo) / span;
		return t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
	};
	QCPColorGradient grad = make_gradient(m_colormap);
	std::vector<QRgb> line(m_dimx);
	for (unsigned int j = 0; j < m_dimy; ++j)
	{
		QRgb *dst = reinterpret_cast<QRgb *>(img.scanLine((int)(j)));
		const std::uint64_t off = (std::uint64_t)(j) * m_dimx;
		if (2 == m_dimc && COLORMAP_GREY != m_colormap)
		{
			// colour of channel 1, brightness of channel 0 (window_display_opencv, colormap on)
			grad.colorize(m_image[1] + off, QCPRange(m_range[0], m_range[1]), line.data(), (int)(m_dimx));
			for (unsigned int i = 0; i < m_dimx; ++i)
			{
				double w = norm(m_image[0][off + i]);
				QRgb c = line[i];
				dst[i] = qRgb((int)(qRed(c) * w), (int)(qGreen(c) * w), (int)(qBlue(c) * w));
			}
		}
		else
		{
			for (unsigned int i = 0; i < m_dimx; ++i)
			{
				int r = (int)(255.0 * norm(m_image[0][off + i]));
				int g = (int)(255.0 * norm(m_image[1][off + i]));
				int b = (3 == m_dimc) ? (int)(255.0 * norm(m_image[2][off + i])) : 0;
				dst[i] = qRgb(r, g, b);
			}
		}
	}
	m_rgb->set_image(img, sx, sy);
}

void figure::apply_colour_bar()
{
	// the colour bar (QCPColorScale) is shown for single-channel images only
	bool want_bar = m_colour_bar_on && m_cmap && m_cmap->visible() && 1 == m_dimc;
	if (!m_colour_scale) return;
	if (want_bar && !m_colour_scale_in_layout)
	{
		m_plot->plotLayout()->addElement(m_plot->plotLayout()->rowCount() - 1, 1, m_colour_scale);
		m_colour_scale_in_layout = true;
	}
	else if (!want_bar && m_colour_scale_in_layout)
	{
		m_plot->plotLayout()->take(m_colour_scale);
		m_plot->plotLayout()->simplify();
		m_colour_scale_in_layout = false;
	}
}

void figure::update_colours()
{
	apply_colour_bar();
	compute_ranges(false);
	if (m_dimc > 1) apply_image(); // the composed RGB image depends on the range
	apply_range();
	replot_now();
	m_contrast->sync_from_figure(false);
}

void figure::apply_range()
{
	if (m_cmap)
	{
		m_cmap->setGradient(make_gradient(m_colormap));
		m_cmap->setDataRange(QCPRange(m_range[0], m_range[1]));
	}
}

void figure::set_colormap(int cmap)
{
	if (cmap < 0 || cmap >= COLORMAP_COUNT) return;
	m_colormap = cmap;
}

void figure::show_colour_bar(bool on)
{
	m_colour_bar_on = on;
}

void figure::set_keep_aspect(bool on)
{
	m_keep_aspect = on;
}

void figure::enforce_aspect()
{
	if (!m_keep_aspect || 0 == m_dimc) return;
	if (m_log[0] || m_log[1]) return;
	m_plot->yAxis->setScaleRatio(m_plot->xAxis, 1.0);
}

void figure::reset_view(bool update_layout)
{
	m_user_view = false;
	if (m_dimc > 0)
	{
		double x0 = -0.5 * m_scale[0], x1 = ((double)(m_dimx) - 0.5) * m_scale[0];
		double y0 = -0.5 * m_scale[1], y1 = ((double)(m_dimy) - 0.5) * m_scale[1];
		if (m_keep_aspect)
		{
			// make sure the layout is up to date, then fit with square physical units
			if (update_layout)
			{
				m_plot->plotLayout()->update(QCPLayoutElement::upPreparation);
				m_plot->plotLayout()->update(QCPLayoutElement::upMargins);
				m_plot->plotLayout()->update(QCPLayoutElement::upLayout);
			}
			m_fit_size = m_plot->axisRect()->rect().size();
			double w = std::max(1, m_plot->axisRect()->width()), h = std::max(1, m_plot->axisRect()->height());
			double u = std::max((x1 - x0) / w, (y1 - y0) / h);
			double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
			m_plot->xAxis->setRange(cx - 0.5 * u * w, cx + 0.5 * u * w);
			m_plot->yAxis->setRange(cy - 0.5 * u * h, cy + 0.5 * u * h);
		}
		else
		{
			m_plot->xAxis->setRange(x0, x1);
			m_plot->yAxis->setRange(y0, y1);
		}
	}
	else
	{
		m_plot->rescaleAxes(true);
		m_plot->xAxis->scaleRange(1.1);
		m_plot->yAxis->scaleRange(1.1);
	}
	m_view_initialised = true;
}

//------------------------------------------------------------------------------------------------------------
// plots

QColor figure::next_colour()
{
	return k_colours[(m_colour_index++) % 10];
}

scatter *figure::plot(scatter *s)
{
	if (!s) return nullptr;
	if (!s->color.isValid()) s->color = next_colour();
	m_scatters.emplace_back(s);
	m_item_ids.emplace_back(s, new_overlay_id());
	if (0 == m_dimc && !(m_y_up_set && m_y_up)) set_y_up(true);
	apply_plots();
	reset_view();
	emit_overlays_changed();
	return s;
}

scatter *figure::plot(const scatter &s) { return plot(new scatter(s)); }

barplot *figure::plot(barplot *b)
{
	if (!b) return nullptr;
	if (!b->color.isValid()) b->color = next_colour();
	m_barplots.emplace_back(b);
	m_item_ids.emplace_back(b, new_overlay_id());
	if (0 == m_dimc && !(m_y_up_set && m_y_up)) set_y_up(true);
	apply_plots();
	reset_view();
	emit_overlays_changed();
	return b;
}

barplot *figure::plot(const barplot &b) { return plot(new barplot(b)); }

text_overlay *figure::add_text(text_overlay *t)
{
	if (!t) return nullptr;
	m_texts.emplace_back(t);
	m_item_ids.emplace_back(t, new_overlay_id());
	emit_overlays_changed();
	return t;
}

text_overlay *figure::add_text(const text_overlay &t) { return add_text(new text_overlay(t)); }

int figure::overlay_id(const void *item) const
{
	for (const auto &p : m_item_ids) if (p.first == item) return p.second;
	return -1;
}

void figure::clear_plots()
{
	for (auto &p : m_curve_map) m_plot->removePlottable(p.second);
	for (auto &p : m_errbar_map) { if (p.second.first) m_plot->removePlottable(p.second.first); if (p.second.second) m_plot->removePlottable(p.second.second); }
	for (auto &p : m_bar_map) m_plot->removePlottable(p.second);
	m_curve_map.clear(); m_errbar_map.clear(); m_bar_map.clear();
	for (auto &s : m_scatters) m_item_ids.erase(std::remove_if(m_item_ids.begin(), m_item_ids.end(), [&](const std::pair<const void *, int> &p) { return p.first == s.get(); }), m_item_ids.end());
	for (auto &b : m_barplots) m_item_ids.erase(std::remove_if(m_item_ids.begin(), m_item_ids.end(), [&](const std::pair<const void *, int> &p) { return p.first == b.get(); }), m_item_ids.end());
	m_scatters.clear();
	m_barplots.clear();
	emit_overlays_changed();
}

void figure::set_log_x(bool on)
{
	m_log[0] = on;
	m_plot->xAxis->setScaleType(on ? QCPAxis::stLogarithmic : QCPAxis::stLinear);
	if (on) m_plot->xAxis->setTicker(QSharedPointer<QCPAxisTickerLog>(new QCPAxisTickerLog));
	else m_plot->xAxis->setTicker(QSharedPointer<QCPAxisTicker>(new QCPAxisTicker));
	apply_plots();
}

void figure::set_log_y(bool on)
{
	m_log[1] = on;
	m_plot->yAxis->setScaleType(on ? QCPAxis::stLogarithmic : QCPAxis::stLinear);
	if (on) m_plot->yAxis->setTicker(QSharedPointer<QCPAxisTickerLog>(new QCPAxisTickerLog));
	else m_plot->yAxis->setTicker(QSharedPointer<QCPAxisTicker>(new QCPAxisTicker));
	apply_plots();
}

void figure::adapt_plot_area_to_function(unsigned int dimpoint, const double *x, const double *y)
{
	double xmn, xmx, ymn, ymx;
	if (!finite_min_max(dimpoint, x, xmn, xmx) || !finite_min_max(dimpoint, y, ymn, ymx)) return;
	if (m_log[0] || m_log[1])
	{
		// positive values only on log axes
		std::vector<double> px, py;
		for (unsigned int k = 0; k < dimpoint; ++k)
			if ((!m_log[0] || x[k] > 0) && (!m_log[1] || y[k] > 0)) { px.push_back(x[k]); py.push_back(y[k]); }
		if (!finite_min_max(px.size(), px.data(), xmn, xmx) || !finite_min_max(py.size(), py.data(), ymn, ymx)) return;
	}
	if (xmx == xmn) { xmn -= 0.5; xmx += 0.5; }
	if (ymx == ymn) { ymn -= 0.5; ymx += 0.5; }
	m_plot->xAxis->setRange(xmn, xmx);
	m_plot->yAxis->setRange(ymn, ymx);
	m_plot->xAxis->scaleRange(1.1);
	m_plot->yAxis->scaleRange(1.1);
	m_view_initialised = true;
}

void figure::apply_plots()
{
	const double nan = std::numeric_limits<double>::quiet_NaN();
	bool any_label = false;
	// curves
	for (auto &sp : m_scatters)
	{
		scatter *s = sp.get();
		QCPCurve *c = nullptr;
		for (auto &p : m_curve_map) if (p.first == s) c = p.second;
		if (!c)
		{
			c = new QCPCurve(m_plot->xAxis, m_plot->yAxis);
			m_curve_map.emplace_back(s, c);
		}
		const double *px = s->x ? s->x : s->xdata.data();
		const double *py = s->x ? s->y : s->ydata.data();
		size_t n = s->x ? (s->y ? s->dimpoint : 0) : std::min(s->xdata.size(), s->ydata.size());
		QVector<double> t(n), k(n), v(n);
		for (size_t i = 0; i < n; ++i)
		{
			t[i] = (double)(i);
			double xv = px[i], yv = py[i];
			bool bad = !std::isfinite(xv) || !std::isfinite(yv) || (m_log[0] && xv <= 0) || (m_log[1] && yv <= 0);
			k[i] = bad ? nan : xv;
			v[i] = bad ? nan : yv;
		}
		c->setData(t, k, v, true);
		QPen pen(s->color);
		pen.setWidthF(std::max(1, s->line_thickness));
		c->setPen(pen);
		c->setLineStyle(LINE_NONE == s->line_type ? QCPCurve::lsNone : QCPCurve::lsLine);
		if (MARKER_NONE == s->marker_type) c->setScatterStyle(QCPScatterStyle(QCPScatterStyle::ssNone));
		else c->setScatterStyle(QCPScatterStyle(marker_shape(s->marker_type), QPen(s->color, 1.5), Qt::NoBrush, 2 * s->marker_size + 1));
		c->setName(QString::fromStdString(s->label));
		if (s->label.empty()) c->removeFromLegend();
		else { c->addToLegend(); any_label = true; }
		// error bars
		std::pair<QCPErrorBars *, QCPErrorBars *> *eb = nullptr;
		for (auto &p : m_errbar_map) if (p.first == s) eb = &p.second;
		const double *errs[2] = { s->errx, s->erry };
		if (s->errx || s->erry)
		{
			if (!eb)
			{
				m_errbar_map.push_back({ s, { nullptr, nullptr } });
				eb = &m_errbar_map.back().second;
			}
			for (int a = 0; a < 2; ++a)
			{
				QCPErrorBars *&bars = a ? eb->second : eb->first;
				if (!errs[a]) { if (bars) { m_plot->removePlottable(bars); bars = nullptr; } continue; }
				if (!bars)
				{
					bars = new QCPErrorBars(m_plot->xAxis, m_plot->yAxis);
					bars->removeFromLegend();
					bars->setErrorType(a ? QCPErrorBars::etValueError : QCPErrorBars::etKeyError);
					bars->setDataPlottable(c);
				}
				QVector<double> e(n);
				for (size_t i = 0; i < n; ++i) e[i] = errs[a][i];
				bars->setData(e);
				bars->setPen(QPen(s->color));
			}
		}
	}
	// bars
	for (auto &bp : m_barplots)
	{
		barplot *b = bp.get();
		bar_plottable *pl = nullptr;
		for (auto &p : m_bar_map) if (p.first == b) pl = p.second;
		if (!pl)
		{
			pl = new bar_plottable(m_plot->xAxis, m_plot->yAxis);
			m_bar_map.emplace_back(b, pl);
		}
		const double *px = b->x ? b->x : b->xdata.data();
		const double *py = b->x ? b->y : b->ydata.data();
		size_t n = b->x ? (b->y ? b->dimpoint : 0) : std::min(b->xdata.size(), b->ydata.size());
		pl->set_data(std::vector<double>(px, px + n), std::vector<double>(py, py + n));
		pl->set_bar_type(b->bar_type);
		pl->setBrush(QBrush(b->color));
		pl->setPen(QPen(b->color));
		pl->setName(QString::fromStdString(b->label));
		if (b->label.empty()) pl->removeFromLegend();
		else { pl->addToLegend(); any_label = true; }
	}
	m_plot->legend->setVisible(any_label);
}

void figure::apply_axes()
{
	m_plot->xAxis->setLabel(QString::fromStdString(m_axes.xlabel));
	m_plot->yAxis->setLabel(QString::fromStdString(m_axes.ylabel));
	QCPTextElement *title = nullptr;
	QCPLayoutGrid *lay = m_plot->plotLayout();
	if (lay->rowCount() > 1)
		title = qobject_cast<QCPTextElement *>(lay->element(0, 0));
	if (!m_axes.title.empty())
	{
		if (!title)
		{
			lay->insertRow(0);
			title = new QCPTextElement(m_plot, "", QFont(font().family(), font().pointSize() + 1, QFont::Bold));
			lay->addElement(0, 0, title);
		}
		title->setText(QString::fromStdString(m_axes.title));
	}
	else if (title)
	{
		lay->remove(title);
		lay->simplify();
	}
}

//------------------------------------------------------------------------------------------------------------
// regions of interest

void figure::emit_overlays_changed()
{
	if (m_plot)
	{
		rebuild_overlay_items();
		replot_queued();
	}
	m_roi_panel->sync_from_figure();
	m_analysis->auto_run();
	emit overlays_changed();
}

int figure::add_circle(double cx, double cy, double r)
{
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_CIRCLE;
	c.pts = { { cx, cy }, { cx + r, cy } };
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

int figure::add_rectangle(double x0, double y0, double x1, double y1)
{
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_RECTANGLE;
	c.pts = { { x0, y0 }, { x1, y1 } };
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

int figure::add_polygon(const std::vector<point> &vertices)
{
	if (vertices.size() < 3) return -1;
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_POLYGON;
	c.pts = vertices;
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

int figure::add_points(const std::vector<point> &pts)
{
	if (pts.empty()) return -1;
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_POINTS;
	c.pts = pts;
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

int figure::add_contour(double val, double deviation)
{
	if (0 == m_dimc || !m_image[0]) return -1;
	auto pix = equipoints(m_dimx, m_dimy, m_image[0], val, deviation);
	if (pix.empty()) return -1;
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_CONTOUR;
	c.value = val;
	c.pts.reserve(pix.size());
	for (auto &p : pix) c.pts.push_back({ p.first * m_scale[0], p.second * m_scale[1] });
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

int figure::add_contour_at(double x, double y)
{
	double v;
	if (!value_at(x, y, v)) return -1;
	return add_contour(v);
}

int figure::pin_point(double x, double y)
{
	roi c;
	c.type = ROI_PINNED;
	double v;
	if (m_dimc > 0 && value_at(x, y, v))
	{
		c.pts = { { x, y } };
	}
	else
	{
		// nearest data point of the curves / bars (screen distance)
		QPointF target = data_to_widget(x, y);
		double best = std::numeric_limits<double>::max();
		point bp{ x, y };
		auto consider = [&](const double *px, const double *py, size_t n) {
			for (size_t i = 0; i < n; ++i)
			{
				if (!std::isfinite(px[i]) || !std::isfinite(py[i])) continue;
				QPointF q = data_to_widget(px[i], py[i]);
				double d = (q.x() - target.x()) * (q.x() - target.x()) + (q.y() - target.y()) * (q.y() - target.y());
				if (d < best) { best = d; bp = { px[i], py[i] }; }
			}
		};
		for (auto &s : m_scatters)
		{
			if (s->x) consider(s->x, s->y, s->dimpoint);
			else consider(s->xdata.data(), s->ydata.data(), std::min(s->xdata.size(), s->ydata.size()));
		}
		for (auto &b : m_barplots)
		{
			if (b->x) consider(b->x, b->y, b->dimpoint);
			else consider(b->xdata.data(), b->ydata.data(), std::min(b->xdata.size(), b->ydata.size()));
		}
		c.pts = { bp };
	}
	c.id = new_overlay_id();
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

roi *figure::find_roi(int id)
{
	for (auto &r : m_rois) if (r.id == id) return &r;
	return nullptr;
}

bool figure::move_roi_point(int id, size_t k, double x, double y)
{
	roi *r = find_roi(id);
	if (!r || k >= r->pts.size()) return false;
	if (ROI_CIRCLE == r->type && 0 == k)
		return translate_roi(id, x - r->pts[0].x, y - r->pts[0].y);
	r->pts[k] = { x, y };
	emit_overlays_changed();
	return true;
}

bool figure::translate_roi(int id, double dx, double dy)
{
	roi *r = find_roi(id);
	if (!r) return false;
	for (auto &p : r->pts) { p.x += dx; p.y += dy; }
	emit_overlays_changed();
	return true;
}

bool figure::erase_overlay(int id)
{
	for (auto it = m_rois.begin(); it != m_rois.end(); ++it)
	{
		if (it->id == id)
		{
			m_rois.erase(it);
			if (m_selected_roi == id) m_selected_roi = -1;
			emit_overlays_changed();
			return true;
		}
	}
	const void *item = nullptr;
	for (auto &p : m_item_ids) if (p.second == id) item = p.first;
	if (!item) return false;
	m_item_ids.erase(std::remove_if(m_item_ids.begin(), m_item_ids.end(), [&](const std::pair<const void *, int> &p) { return p.second == id; }), m_item_ids.end());
	for (auto it = m_scatters.begin(); it != m_scatters.end(); ++it)
	{
		if (it->get() != item) continue;
		for (auto c = m_curve_map.begin(); c != m_curve_map.end(); ++c)
			if (c->first == item) { m_plot->removePlottable(c->second); m_curve_map.erase(c); break; }
		for (auto e = m_errbar_map.begin(); e != m_errbar_map.end(); ++e)
			if (e->first == item)
			{
				if (e->second.first) m_plot->removePlottable(e->second.first);
				if (e->second.second) m_plot->removePlottable(e->second.second);
				m_errbar_map.erase(e);
				break;
			}
		m_scatters.erase(it);
		apply_plots();
		emit_overlays_changed();
		return true;
	}
	for (auto it = m_barplots.begin(); it != m_barplots.end(); ++it)
	{
		if (it->get() != item) continue;
		for (auto c = m_bar_map.begin(); c != m_bar_map.end(); ++c)
			if (c->first == item) { m_plot->removePlottable(c->second); m_bar_map.erase(c); break; }
		m_barplots.erase(it);
		apply_plots();
		emit_overlays_changed();
		return true;
	}
	for (auto it = m_texts.begin(); it != m_texts.end(); ++it)
	{
		if (it->get() != item) continue;
		m_texts.erase(it);
		emit_overlays_changed();
		return true;
	}
	return false;
}

void figure::clear_rois()
{
	m_rois.clear();
	m_pending.clear();
	m_selected_roi = -1;
	emit_overlays_changed();
}

std::vector<std::uint64_t> figure::roi_pixels(int id) const
{
	const roi *r = nullptr;
	for (auto &x : m_rois) if (x.id == id) r = &x;
	if (!r || 0 == m_dimc) return {};
	image_geometry g = geometry();
	switch (r->type)
	{
	case ROI_CIRCLE: return pixels_in_circle(g, r->pts[0].x, r->pts[0].y, r->radius());
	case ROI_RECTANGLE: return pixels_in_rectangle(g, r->pts[0].x, r->pts[0].y, r->pts[1].x, r->pts[1].y);
	case ROI_POLYGON: return pixels_in_polygon(g, r->pts);
	default: return {};
	}
}

roi_stats figure::roi_statistics(int id, unsigned int channel) const
{
	if (channel >= m_dimc) return roi_stats();
	return stats_of_pixels(m_image[channel], roi_pixels(id));
}

int figure::fit_circle(int roi_id)
{
	roi *r = find_roi(roi_id);
	if (!r || r->pts.size() < 3) return -1;
	double cx, cy, rad;
	if (!circle_fit(r->pts, cx, cy, rad)) return -1;
	double rms = 0.0;
	for (auto &p : r->pts)
	{
		double d = std::sqrt((p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy)) - rad;
		rms += d * d;
	}
	rms = std::sqrt(rms / (double)(r->pts.size()));
	roi c;
	c.id = new_overlay_id();
	c.type = ROI_CIRCLE;
	c.pts = { { cx, cy }, { cx + rad, cy } };
	c.value = rms;
	c.color = QColor(255, 100, 0); // the fitted circle of window_history_opencv: (0, 100, 255) BGR
	c.label = "fit of #" + std::to_string(roi_id);
	m_rois.push_back(c);
	emit_overlays_changed();
	return c.id;
}

void figure::register_roi_action(const std::string &name, roi_action fn)
{
	for (auto &a : m_roi_actions)
		if (a.first == name) { a.second = std::move(fn); return; }
	m_roi_actions.emplace_back(name, std::move(fn));
}

void figure::select_roi(int id)
{
	m_selected_roi = id;
	rebuild_overlay_items();
	replot_queued();
	m_roi_panel->sync_from_figure();
	m_analysis->auto_run();
}

void figure::set_overlays_visible(bool on)
{
	m_overlays_visible = on;
	if (m_act_overlays->isChecked() != on) m_act_overlays->setChecked(on);
	m_plot->layer("rois")->setVisible(on);
	replot_queued();
}

void figure::add_pending_point(double x, double y)
{
	m_pending.push_back({ x, y });
	rebuild_overlay_items();
	replot_queued();
}

void figure::remove_last_pending_point()
{
	if (!m_pending.empty()) m_pending.pop_back();
	rebuild_overlay_items();
	replot_queued();
}

int figure::commit_pending_points()
{
	if (m_pending.empty()) return -1;
	std::vector<point> p;
	p.swap(m_pending);
	int id = add_points(p);
	if (roi *r = find_roi(id)) r->color = QColor(200, 100, 50); // committed manual points: (50, 100, 200) BGR
	rebuild_overlay_items();
	replot_queued();
	return id;
}

void figure::rebuild_overlay_items()
{
	for (QCPAbstractItem *it : m_overlay_items) m_plot->removeItem(it);
	for (QCPCurve *c : m_overlay_curves) m_plot->removePlottable(c);
	m_overlay_items.clear();
	m_overlay_curves.clear();
	m_zoom_rect = nullptr;

	const QColor sel(255, 0, 255);
	auto add_curve = [this](const std::vector<point> &pts, bool closed, QColor col, QCPScatterStyle::ScatterShape shape, double size, bool line) {
		QCPCurve *c = new QCPCurve(m_plot->xAxis, m_plot->yAxis);
		c->removeFromLegend();
		c->setLayer("rois");
		size_t n = pts.size() + ((closed && !pts.empty()) ? 1 : 0);
		QVector<double> t(n), k(n), v(n);
		for (size_t i = 0; i < n; ++i)
		{
			const point &p = pts[i % pts.size()];
			t[i] = (double)(i); k[i] = p.x; v[i] = p.y;
		}
		c->setData(t, k, v, true);
		c->setPen(QPen(col, 2));
		c->setLineStyle(line ? QCPCurve::lsLine : QCPCurve::lsNone);
		if (QCPScatterStyle::ssNone != shape) c->setScatterStyle(QCPScatterStyle(shape, QPen(col, 1.5), Qt::NoBrush, size));
		m_overlay_curves.push_back(c);
		return c;
	};
	auto add_text_item = [this](double x, double y, const QString &text, QColor col, bool relative, Qt::Alignment al, double font_scale = 0.9, bool box = true) {
		QCPItemText *t = new QCPItemText(m_plot);
		t->setLayer("rois");
		t->position->setType(relative ? QCPItemPosition::ptAxisRectRatio : QCPItemPosition::ptPlotCoords);
		t->position->setCoords(x, y);
		t->setPositionAlignment(al);
		t->setText(text);
		t->setColor(col);
		QFont f = font();
		f.setPointSizeF(std::max(4.0, f.pointSizeF() * font_scale));
		t->setFont(f);
		if (box)
		{
			t->setBrush(QBrush(QColor(0, 0, 0, 150)));
			t->setPadding(QMargins(3, 1, 3, 1));
		}
		t->setClipToAxisRect(true);
		m_overlay_items.push_back(t);
		return t;
	};
	const bool dragging = (DRAG_EDIT == m_drag);
	for (const roi &r : m_rois)
	{
		bool is_sel = (r.id == m_selected_roi);
		QColor col = r.color;
		if (!col.isValid())
		{
			switch (r.type)
			{
			case ROI_CIRCLE: col = QColor(255, 0, 0); break;
			case ROI_RECTANGLE: col = QColor(255, 255, 0); break;
			case ROI_POLYGON: col = QColor(0, 200, 255); break;
			case ROI_CONTOUR: col = QColor(0, 255, 255); break;
			case ROI_POINTS: col = QColor(200, 100, 50); break;
			default: col = QColor(255, 128, 0); break;
			}
		}
		if (is_sel) col = sel;
		QString label = QString("#%1").arg(r.id);
		roi_stats st;
		if (r.has_area() && m_dimc > 0 && !dragging) st = roi_statistics(r.id);
		auto stats_text = [&]() {
			if (!r.has_area() || 0 == m_dimc) return QString();
			if (dragging) return QString();
			return QString("  avg %1  sd %2  n %3").arg(st.mean, 0, 'g', 5).arg(st.stddev, 0, 'g', 4).arg((qulonglong)(st.n_pixel));
		};
		switch (r.type)
		{
		case ROI_CIRCLE:
		{
			double rad = r.radius();
			QCPItemEllipse *e = new QCPItemEllipse(m_plot);
			e->setLayer("rois");
			e->topLeft->setCoords(r.pts[0].x - rad, r.pts[0].y - rad);
			e->bottomRight->setCoords(r.pts[0].x + rad, r.pts[0].y + rad);
			e->setPen(QPen(col, 2));
			m_overlay_items.push_back(e);
			QCPItemLine *l = new QCPItemLine(m_plot);
			l->setLayer("rois");
			l->start->setCoords(r.pts[0].x, r.pts[0].y);
			l->end->setCoords(r.pts[1].x, r.pts[1].y);
			l->setPen(QPen(col, 1.5));
			m_overlay_items.push_back(l);
			QString t = label + QString(" r %1").arg(rad, 0, 'g', 5) + stats_text();
			if (!r.label.empty()) t += "  (" + QString::fromStdString(r.label) + ")";
			add_text_item(r.pts[1].x, r.pts[1].y, t, col, false, Qt::AlignLeft | Qt::AlignVCenter);
			break;
		}
		case ROI_RECTANGLE:
		{
			QCPItemRect *e = new QCPItemRect(m_plot);
			e->setLayer("rois");
			e->topLeft->setCoords(r.pts[0].x, r.pts[0].y);
			e->bottomRight->setCoords(r.pts[1].x, r.pts[1].y);
			e->setPen(QPen(col, 2));
			m_overlay_items.push_back(e);
			QCPItemLine *l = new QCPItemLine(m_plot);
			l->setLayer("rois");
			l->start->setCoords(r.pts[0].x, r.pts[0].y);
			l->end->setCoords(r.pts[1].x, r.pts[1].y);
			l->setPen(QPen(col, 1, Qt::DashLine));
			m_overlay_items.push_back(l);
			double w = std::fabs(r.pts[1].x - r.pts[0].x), h = std::fabs(r.pts[1].y - r.pts[0].y);
			QString t = label + QString(" %1 x %2, diag %3").arg(w, 0, 'g', 5).arg(h, 0, 'g', 5).arg(std::hypot(w, h), 0, 'g', 5) + stats_text();
			add_text_item(r.pts[1].x, r.pts[1].y, t, col, false, Qt::AlignLeft | Qt::AlignVCenter);
			break;
		}
		case ROI_POLYGON:
			add_curve(r.pts, true, col, QCPScatterStyle::ssNone, 0, true);
			add_text_item(r.pts[0].x, r.pts[0].y, label + stats_text(), col, false, Qt::AlignLeft | Qt::AlignBottom);
			break;
		case ROI_CONTOUR:
			add_curve(r.pts, false, col, QCPScatterStyle::ssDisc, 3, false);
			add_text_item(r.pts[0].x, r.pts[0].y, label + QString(" iso %1 (%2 px)").arg(r.value, 0, 'g', 5).arg((qulonglong)(r.pts.size())), col, false, Qt::AlignLeft | Qt::AlignBottom);
			break;
		case ROI_POINTS:
			add_curve(r.pts, false, col, QCPScatterStyle::ssCross, 9, false);
			add_text_item(r.pts.back().x, r.pts.back().y, label + QString(" %1 points").arg((qulonglong)(r.pts.size())), col, false, Qt::AlignLeft | Qt::AlignBottom);
			break;
		case ROI_PINNED:
		{
			add_curve(r.pts, false, col, QCPScatterStyle::ssPlusCircle, 11, false);
			double v;
			QString t = label + QString(" (%1, %2)").arg(r.pts[0].x, 0, 'g', 6).arg(r.pts[0].y, 0, 'g', 6);
			if (m_dimc > 0 && value_at(r.pts[0].x, r.pts[0].y, v)) t += QString(" = %1").arg(v, 0, 'g', 6);
			add_text_item(r.pts[0].x, r.pts[0].y, t, col, false, Qt::AlignLeft | Qt::AlignBottom);
			break;
		}
		default: break;
		}
		if (is_sel)
		{
			// edit handles
			std::vector<point> h = r.pts;
			if (h.size() > 2000) h.resize(2000);
			add_curve(h, false, sel, QCPScatterStyle::ssSquare, 7, false);
		}
	}
	// manual points not yet committed (green crosses, as mouse_opencv)
	if (!m_pending.empty()) add_curve(m_pending, false, QColor(100, 255, 100), QCPScatterStyle::ssCross, 9, false);
	// shape being drawn
	if (!m_drawing.empty())
	{
		QColor col(255, 0, 255);
		if (DRAG_NEW_CIRCLE == m_drag && m_drawing.size() >= 2)
		{
			double dx = m_drawing[1].x - m_drawing[0].x, dy = m_drawing[1].y - m_drawing[0].y, rad = std::sqrt(dx * dx + dy * dy);
			QCPItemEllipse *e = new QCPItemEllipse(m_plot);
			e->setLayer("rois");
			e->topLeft->setCoords(m_drawing[0].x - rad, m_drawing[0].y - rad);
			e->bottomRight->setCoords(m_drawing[0].x + rad, m_drawing[0].y + rad);
			e->setPen(QPen(col, 2));
			m_overlay_items.push_back(e);
			add_text_item(m_drawing[1].x, m_drawing[1].y, QString("r %1").arg(rad, 0, 'g', 5), col, false, Qt::AlignLeft | Qt::AlignVCenter);
		}
		else if ((DRAG_NEW_RECT == m_drag || DRAG_ZOOM_RECT == m_drag) && m_drawing.size() >= 2)
		{
			QCPItemRect *e = new QCPItemRect(m_plot);
			e->setLayer("rois");
			e->topLeft->setCoords(m_drawing[0].x, m_drawing[0].y);
			e->bottomRight->setCoords(m_drawing[1].x, m_drawing[1].y);
			e->setPen(QPen(col, 2, DRAG_ZOOM_RECT == m_drag ? Qt::DashLine : Qt::SolidLine));
			m_overlay_items.push_back(e);
			if (DRAG_ZOOM_RECT == m_drag) m_zoom_rect = e;
		}
		else if (DRAG_NEW_POLYGON == m_drag)
			add_curve(m_drawing, false, col, QCPScatterStyle::ssNone, 0, true);
	}
	// texts
	for (auto &tp : m_texts)
	{
		const text_overlay *t = tp.get();
		add_text_item(t->x[0], t->x[1], QString::fromStdString(t->text), t->color, t->relative,
			Qt::AlignLeft | Qt::AlignTop, t->font_scale, t->background);
	}
}

//------------------------------------------------------------------------------------------------------------
// read-out

bool figure::value_at(double x, double y, double &value, unsigned int channel, int *pi, int *pj) const
{
	if (channel >= m_dimc || !m_image[channel]) return false;
	double fi = std::round(x / m_scale[0]), fj = std::round(y / m_scale[1]);
	if (fi < 0 || fj < 0 || fi >= (double)(m_dimx) || fj >= (double)(m_dimy)) return false;
	unsigned int i = (unsigned int)(fi), j = (unsigned int)(fj);
	value = m_image[channel][(std::uint64_t)(j) * m_dimx + i];
	if (pi) *pi = (int)(i);
	if (pj) *pj = (int)(j);
	return true;
}

std::string figure::cursor_text(double x, double y) const
{
	std::string s = "x = " + fmt(x) + ", y = " + fmt(y);
	int i, j;
	double v;
	if (m_dimc > 0 && value_at(x, y, v, 0, &i, &j))
	{
		s += "   [" + std::to_string(i) + ", " + std::to_string(j) + "]   value " + fmt(v, 8);
		for (unsigned int c = 1; c < m_dimc; ++c)
			if (value_at(x, y, v, c)) s += ", " + fmt(v, 8);
	}
	return s;
}

std::string figure::status_text() const
{
	return m_status;
}

void figure::update_status(double x, double y)
{
	m_last_cursor[0] = x;
	m_last_cursor[1] = y;
	m_status = cursor_text(x, y);
	if (!m_pending.empty()) m_status += "   (" + std::to_string(m_pending.size()) + " manual points: Enter commits, Backspace removes)";
	if (m_paused) m_status += "   [paused]";
	m_status_label->setText(QString::fromStdString(m_status));
}

QPointF figure::data_to_widget(double x, double y) const
{
	return QPointF(m_plot->xAxis->coordToPixel(x), m_plot->yAxis->coordToPixel(y));
}

void figure::widget_to_data(const QPointF &p, double &x, double &y) const
{
	x = m_plot->xAxis->pixelToCoord(p.x());
	y = m_plot->yAxis->pixelToCoord(p.y());
}

//------------------------------------------------------------------------------------------------------------
// snapshot, pause, threads

std::string figure::snapshot()
{
	char num[32];
	std::snprintf(num, sizeof(num), "%03u", snapshot_sequential_number);
	std::string folder = snapshot_folder;
	if (!folder.empty() && folder.back() != '/' && folder.back() != '\\') folder += "/";
	std::string f = folder + "snapshot" + num + "." + snapshot_format;
	if (save_display(f)) ++snapshot_sequential_number;
	else f.clear();
	return f;
}

void figure::set_paused(bool on)
{
	if (on == m_paused) return;
	m_paused = on;
	if (m_act_pause->isChecked() != on) m_act_pause->setChecked(on);
	if (on && m_player) m_player->pause();
	if (!on)
	{
		bool have;
		{
			std::lock_guard<std::mutex> lk(m_post_mutex);
			have = m_have_posted;
		}
		if (m_pending_refresh || have)
		{
			m_pending_refresh = false;
			QMetaObject::invokeMethod(this, [this]() { notify_data_updated(); }, Qt::QueuedConnection);
		}
	}
	update_status(m_last_cursor[0], m_last_cursor[1]);
}

void figure::notify_data_updated()
{
	if (m_update_queued.exchange(true)) return;
	QMetaObject::invokeMethod(this, [this]() {
		m_update_queued = false;
		if (m_paused) { m_pending_refresh = true; return; }
		{
			std::lock_guard<std::mutex> lk(m_post_mutex);
			if (m_have_posted)
			{
				m_owned_frame.swap(m_posted);
				m_posted.clear();
				m_have_posted = false;
				bind(m_posted_dims[0], m_posted_dims[1], m_owned_frame.data(), 0);
			}
		}
		refresh();
	}, Qt::QueuedConnection);
}

void figure::post_image(unsigned int dimx, unsigned int dimy, std::vector<double> data)
{
	if ((std::uint64_t)(dimx) * dimy > data.size()) return;
	{
		std::lock_guard<std::mutex> lk(m_post_mutex);
		m_posted = std::move(data);
		m_posted_dims[0] = dimx;
		m_posted_dims[1] = dimy;
		m_have_posted = true;
	}
	notify_data_updated();
}

//------------------------------------------------------------------------------------------------------------
// analysis

void figure::register_analysis(const std::string &name, analysis_function fn)
{
	for (auto &a : m_analyses)
		if (a.first == name) { a.second = std::move(fn); m_analysis->sync_from_figure(); return; }
	m_analyses.emplace_back(name, std::move(fn));
	m_analysis->sync_from_figure();
}

std::vector<std::string> figure::analysis_names() const
{
	std::vector<std::string> n;
	for (auto &a : m_analyses) n.push_back(a.first);
	return n;
}

analysis_result figure::run_analysis(const std::string &name, int roi_id)
{
	analysis_result res;
	const analysis_function *fn = nullptr;
	for (auto &a : m_analyses) if (a.first == name) fn = &a.second;
	if (!fn) { res.error = "no analysis named \"" + name + "\""; return res; }
	analysis_input in;
	in.data = m_image[0];
	in.geometry = geometry();
	in.channel = 0;
	if (roi_id < 0) roi_id = m_selected_roi;
	const roi *r = find_roi(roi_id);
	in.region = r;
	if (r && r->has_area()) in.pixels = roi_pixels(roi_id);
	else if (m_dimc > 0)
	{
		std::uint64_t n = (std::uint64_t)(m_dimx) * m_dimy;
		in.pixels.resize(n);
		for (std::uint64_t k = 0; k < n; ++k) in.pixels[k] = k;
	}
	in.stats = stats_of_pixels(in.data, in.pixels);
	if (!in.data) res.error = "no image";
	else res = (*fn)(in);
	m_analysis->show_result(name, res);
	return res;
}

void register_builtin_analyses(figure &f)
{
	f.register_analysis("averager", [](const analysis_input &in) {
		analysis_result r;
		r.values.push_back({ "region", in.region ? std::string(roi_type_name(in.region->type)) + " #" + std::to_string(in.region->id) : std::string("whole image") });
		r.values.push_back({ "pixels", std::to_string(in.stats.n_pixel) });
		r.values.push_back({ "mean", fmt(in.stats.mean, 10) });
		r.values.push_back({ "std dev", fmt(in.stats.stddev, 10) });
		return r;
	});
	f.register_analysis("integrator", [](const analysis_input &in) {
		analysis_result r;
		r.values.push_back({ "region", in.region ? std::string(roi_type_name(in.region->type)) + " #" + std::to_string(in.region->id) : std::string("whole image") });
		r.values.push_back({ "pixels", std::to_string(in.stats.n_pixel) });
		r.values.push_back({ "integral (mean * n)", fmt(in.stats.integral, 12) });
		double area = (double)(in.stats.n_pixel) * in.geometry.sx * in.geometry.sy;
		r.values.push_back({ "integral * pixel area", fmt(in.stats.integral * in.geometry.sx * in.geometry.sy, 12) });
		r.values.push_back({ "area", fmt(area, 10) });
		return r;
	});
	f.register_analysis("angular average", [](const analysis_input &in) {
		analysis_result r;
		if (!in.region || ROI_CIRCLE != in.region->type) { r.error = "select a circle: the average is taken around its centre up to its radius"; return r; }
		std::vector<double> rad, mean;
		std::vector<std::uint64_t> cnt;
		double dr = std::min(in.geometry.sx, in.geometry.sy);
		angular_average(in.geometry, in.data, in.region->pts[0].x, in.region->pts[0].y, dr, in.region->radius(), rad, mean, &cnt);
		r.curve_x = rad;
		r.curve_y = mean;
		r.curve_xlabel = "radius";
		r.curve_ylabel = "mean";
		r.values.push_back({ "centre", fmt(in.region->pts[0].x) + ", " + fmt(in.region->pts[0].y) });
		r.values.push_back({ "rings", std::to_string(rad.size()) });
		r.values.push_back({ "ring width", fmt(dr) });
		return r;
	});
	f.register_analysis("histogram", [](const analysis_input &in) {
		analysis_result r;
		std::vector<double> v;
		v.reserve(in.pixels.size());
		for (auto k : in.pixels) v.push_back(in.data[k]);
		double mn, mx;
		if (!finite_min_max(v.size(), v.data(), mn, mx)) { r.error = "no finite value"; return r; }
		if (mx == mn) mx = mn + 1.0;
		histogram h = make_histogram(v.size(), v.data(), 256, mn, mx);
		for (size_t b = 0; b < h.counts.size(); ++b)
		{
			r.curve_x.push_back(mn + (b + 0.5) * h.bin_width());
			r.curve_y.push_back((double)(h.counts[b]));
		}
		r.curve_xlabel = "value";
		r.curve_ylabel = "pixels";
		r.curve_log_y = true;
		r.values.push_back({ "min", fmt(mn) });
		r.values.push_back({ "max", fmt(mx) });
		r.values.push_back({ "median", fmt(histogram_percentile(h, 50.0)) });
		return r;
	});
}

//------------------------------------------------------------------------------------------------------------
// frame player

frame_player *figure::player()
{
	if (!m_player)
	{
		m_player = new frame_player(this);
		QVBoxLayout *lay = qobject_cast<QVBoxLayout *>(layout());
		lay->insertWidget(lay->count() - 1, m_player);
	}
	return m_player;
}

void figure::show_side_panel(bool on)
{
	m_act_panel->setChecked(on);
	m_side->setVisible(on);
}

bool figure::side_panel_shown() const
{
	return m_side->isVisible() || m_act_panel->isChecked();
}

//------------------------------------------------------------------------------------------------------------
// mouse and keyboard

void figure::set_mouse_mode(int mode)
{
	m_mouse_mode = (MOUSE_PLOT == mode) ? MOUSE_PLOT : MOUSE_DRAWING;
	if (m_act_mode->isChecked() != (MOUSE_PLOT == m_mouse_mode)) m_act_mode->setChecked(MOUSE_PLOT == m_mouse_mode);
	m_act_mode->setText(MOUSE_PLOT == m_mouse_mode ? "plot mode" : "plot mode");
}

void figure::set_roi_tool(int tool)
{
	if (tool < TOOL_CIRCLE || tool > TOOL_POINTS) return;
	m_tool = tool;
	const int t = effective_tool();
	for (QAction *a : m_tool_group->actions()) if (a->data().toInt() == t && !a->isChecked()) a->setChecked(true);
}

bool figure::tool_available(int tool) const
{
	if (tool < TOOL_CIRCLE || tool > TOOL_POINTS) return false;
	// plots: no circle (the user's request: circles on curves make no sense) and no iso-value contour (needs an image)
	return !plot_figure() || (TOOL_CIRCLE != tool && TOOL_CONTOUR != tool);
}

int figure::effective_tool() const
{
	return tool_available(m_tool) ? m_tool : TOOL_RECTANGLE;
}

void figure::update_figure_kind()
{
	const int kind = plot_figure() ? 0 : 1;
	if (kind == m_kind) return;
	m_kind = kind;
	const bool image = (1 == kind);
	for (QAction *a : m_tool_group->actions()) a->setVisible(tool_available(a->data().toInt()));
	set_roi_tool(m_tool);   // checks the effective tool (rectangle on plots if circle / iso was chosen)
	m_side->setTabVisible(m_side->indexOf(m_contrast), image);
	m_side->setTabVisible(m_side->indexOf(m_analysis), image);
	if (!image) m_side->setCurrentWidget(m_roi_panel);
	m_act_panel->setToolTip(image ? "contrast / regions / analysis panel" : "regions panel (rectangles, freehand contours, points: "
		"list, curve statistics, delete)");
	m_act_mode->setToolTip(image ? "drawing mode (unchecked): left drag draws regions, click selects; plot mode: click pins a value, drag pans, Ctrl+drag zooms"
		: "drawing mode (unchecked): left drag draws a rectangle (or freehand contour), click selects; plot mode: click pins a value, drag pans, Ctrl+drag zooms");
	m_roi_panel->sync_from_figure();
}

void figure::replot_queued()
{
	m_plot->replot(QCustomPlot::rpQueuedReplot);
}

void figure::replot_now()
{
	m_plot->replot();
}

void figure::zoom_at(double factor, double px, double py)
{
	m_user_view = true;
	m_plot->xAxis->scaleRange(factor, m_plot->xAxis->pixelToCoord(px));
	m_plot->yAxis->scaleRange(factor, m_plot->yAxis->pixelToCoord(py));
	m_view_initialised = true;
	replot_queued();
}

bool figure::find_handle(const QPointF &pix, int &roi_id, int &k) const
{
	const double tol2 = 7.0 * 7.0;
	double best = tol2;
	roi_id = -1; k = -1;
	auto check = [&](const roi &r) {
		for (size_t i = 0; i < r.pts.size(); ++i)
		{
			QPointF q = data_to_widget(r.pts[i].x, r.pts[i].y);
			double d = (q.x() - pix.x()) * (q.x() - pix.x()) + (q.y() - pix.y()) * (q.y() - pix.y());
			if (d <= best) { best = d; roi_id = r.id; k = (int)(i); }
		}
	};
	// the selected ROI first, then the others
	for (const roi &r : m_rois) if (r.id == m_selected_roi) check(r);
	if (roi_id >= 0) return true;
	for (const roi &r : m_rois) check(r);
	return roi_id >= 0;
}

std::vector<int> figure::rois_at(const QPointF &pix) const
{
	std::vector<int> hits;
	if (!m_overlays_visible) return hits;
	const double tol = 5.0;
	auto dist_segment = [](const QPointF &p, const QPointF &a, const QPointF &b) {
		const QPointF ab = b - a, ap = p - a;
		const double l2 = ab.x() * ab.x() + ab.y() * ab.y();
		double t = (l2 > 0) ? (ap.x() * ab.x() + ap.y() * ab.y()) / l2 : 0.0;
		t = std::max(0.0, std::min(1.0, t));
		const QPointF q = a + ab * t;
		return std::hypot(p.x() - q.x(), p.y() - q.y());
	};
	for (auto it = m_rois.rbegin(); it != m_rois.rend(); ++it)
	{
		const roi &r = *it;
		bool hit = false;
		switch (r.type)
		{
		case ROI_CIRCLE:
		{
			// the circle as drawn (an ellipse on the screen if the axes have different scales)
			const double rad = r.radius();
			const QPointF c = data_to_widget(r.pts[0].x, r.pts[0].y);
			const QPointF a = data_to_widget(r.pts[0].x - rad, r.pts[0].y - rad), b = data_to_widget(r.pts[0].x + rad, r.pts[0].y + rad);
			const double rx = std::max(0.5, std::fabs(b.x() - a.x()) / 2), ry = std::max(0.5, std::fabs(b.y() - a.y()) / 2);
			const double dx = (pix.x() - c.x()) / rx, dy = (pix.y() - c.y()) / ry;
			const double e = std::sqrt(dx * dx + dy * dy);
			hit = (e <= 1.0) || (std::fabs(e - 1.0) * std::min(rx, ry) <= tol);
			break;
		}
		case ROI_RECTANGLE:
		{
			const QPointF a = data_to_widget(r.pts[0].x, r.pts[0].y), b = data_to_widget(r.pts[1].x, r.pts[1].y);
			hit = pix.x() >= std::min(a.x(), b.x()) - tol && pix.x() <= std::max(a.x(), b.x()) + tol &&
				pix.y() >= std::min(a.y(), b.y()) - tol && pix.y() <= std::max(a.y(), b.y()) + tol;
			break;
		}
		case ROI_POLYGON:
		{
			std::vector<point> poly;
			poly.reserve(r.pts.size());
			for (const point &p : r.pts) { const QPointF q = data_to_widget(p.x, p.y); poly.push_back({ q.x(), q.y() }); }
			hit = point_in_polygon(pix.x(), pix.y(), poly);
			for (size_t k = 0; !hit && k < poly.size(); ++k)
			{
				const point &p0 = poly[k], &p1 = poly[(k + 1) % poly.size()];
				hit = dist_segment(pix, QPointF(p0.x, p0.y), QPointF(p1.x, p1.y)) <= tol;
			}
			break;
		}
		default:
			// contours, point sets, pinned marks: near one of the points
			for (const point &p : r.pts)
			{
				const QPointF q = data_to_widget(p.x, p.y);
				if (std::hypot(q.x() - pix.x(), q.y() - pix.y()) <= tol + 1.0) { hit = true; break; }
			}
			break;
		}
		if (hit) hits.push_back(r.id);
	}
	return hits;
}

void figure::click_select(const QPointF &pix)
{
	const std::vector<int> hits = rois_at(pix);
	const bool same_place = std::hypot(pix.x() - m_last_click_pix.x(), pix.y() - m_last_click_pix.y()) < CLICK_TOLERANCE;
	m_last_click_pix = pix;
	rebuild_overlay_items();   // removes the shape of the press
	if (hits.empty()) { select_roi(-1); return; }
	int id = hits.front();
	auto cur = std::find(hits.begin(), hits.end(), m_selected_roi);
	// a repeated click at the same place: the next region underneath (cycles)
	if (same_place && cur != hits.end()) id = (cur + 1 == hits.end()) ? hits.front() : *(cur + 1);
	select_roi(id);
}

void figure::right_click(const QPointF &pix, const QPoint &global_pos)
{
	const std::vector<int> hits = rois_at(pix);
	if (hits.empty()) return;
	// the selected region if it is under the cursor (chosen by repeated clicks), else the topmost
	const int id = (std::find(hits.begin(), hits.end(), m_selected_roi) != hits.end()) ? m_selected_roi : hits.front();
	if (id != m_selected_roi) select_roi(id);
	exec_roi_menu(id, global_pos);
}

void figure::exec_roi_menu(int id, const QPoint &global_pos)
{
	QMenu menu(this);
	roi *r = find_roi(id);
	QAction *fit = nullptr;
	if (r && r->point_set()) fit = menu.addAction("fit circle");
	std::vector<QAction *> user;
	if (r)
		for (auto &ra : m_roi_actions) user.push_back(menu.addAction(QString::fromStdString(ra.first)));
	QAction *del = menu.addAction("delete");
	QAction *chosen = menu.exec(global_pos);
	if (!chosen) return;
	if (chosen == fit) fit_circle(id);
	else if (chosen == del) erase_overlay(id);
	else
		for (size_t k = 0; k < user.size(); ++k)
			if (chosen == user[k]) { auto fn = m_roi_actions[k].second; fn(*this, id); }
}

std::vector<curve_region_stats> figure::roi_curve_statistics(int id) const
{
	std::vector<curve_region_stats> out;
	const roi *r = nullptr;
	for (auto &x : m_rois) if (x.id == id) r = &x;
	if (!r || !r->has_area()) return out;
	// polygon test in the coordinates of the drawing (log10 on log axes: the edges are straight on the screen)
	auto ax = [this](double v) { return m_log[0] ? std::log10(v) : v; };
	auto ay = [this](double v) { return m_log[1] ? std::log10(v) : v; };
	std::vector<point> poly;
	if (ROI_POLYGON == r->type)
		for (const point &p : r->pts) poly.push_back({ ax(p.x), ay(p.y) });
	auto inside = [&](double x, double y) {
		switch (r->type)
		{
		case ROI_CIRCLE:
		{
			const double dx = x - r->pts[0].x, dy = y - r->pts[0].y, rad = r->radius();
			return dx * dx + dy * dy <= rad * rad;
		}
		case ROI_RECTANGLE:
			return x >= std::min(r->pts[0].x, r->pts[1].x) && x <= std::max(r->pts[0].x, r->pts[1].x) &&
				y >= std::min(r->pts[0].y, r->pts[1].y) && y <= std::max(r->pts[0].y, r->pts[1].y);
		case ROI_POLYGON:
			if ((m_log[0] && x <= 0) || (m_log[1] && y <= 0)) return false;
			return point_in_polygon(ax(x), ay(y), poly);
		default: return false;
		}
	};
	auto one = [&](const std::string &label, const double *px, const double *py, size_t n) {
		curve_region_stats c;
		c.label = label;
		stats_accumulator acc;
		for (size_t i = 0; i < n; ++i)
		{
			if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !inside(px[i], py[i])) continue;
			if (0 == acc.n) c.x_min = c.x_max = px[i];
			c.x_min = std::min(c.x_min, px[i]);
			c.x_max = std::max(c.x_max, px[i]);
			acc.add(py[i]);
		}
		const roi_stats st = acc.result();
		c.n = st.n_pixel;
		c.mean_y = st.mean;
		c.stddev_y = st.stddev;
		out.push_back(c);
	};
	int k = 0;
	for (auto &sp : m_scatters)
	{
		++k;
		const scatter *sc = sp.get();
		const std::string label = sc->label.empty() ? "curve " + std::to_string(k) : sc->label;
		if (sc->x) one(label, sc->x, sc->y, sc->dimpoint);
		else one(label, sc->xdata.data(), sc->ydata.data(), std::min(sc->xdata.size(), sc->ydata.size()));
	}
	k = 0;
	for (auto &bp : m_barplots)
	{
		++k;
		const barplot *b = bp.get();
		const std::string label = b->label.empty() ? "bars " + std::to_string(k) : b->label;
		if (b->x) one(label, b->x, b->y, b->dimpoint);
		else one(label, b->xdata.data(), b->ydata.data(), std::min(b->xdata.size(), b->ydata.size()));
	}
	return out;
}

bool figure::handle_mouse_press(QMouseEvent *ev)
{
	m_plot->setFocus();
	emit activated(this);
	QPointF pix = ev->position();
	double x, y;
	widget_to_data(pix, x, y);
	m_press_pix = pix;
	m_press_data[0] = x; m_press_data[1] = y;
	QCPRange rx = m_plot->xAxis->range(), ry = m_plot->yAxis->range();
	m_press_range_x[0] = rx.lower; m_press_range_x[1] = rx.upper;
	m_press_range_y[0] = ry.lower; m_press_range_y[1] = ry.upper;
	const Qt::KeyboardModifiers mods = ev->modifiers();
	const bool ctrl = mods & Qt::ControlModifier, shift = mods & Qt::ShiftModifier;

	m_max_move = 0.0;
	if (Qt::RightButton == ev->button())
	{
		// right click (menu of the region under the cursor) or right drag (pan): decided by the movement
		m_drag = DRAG_RIGHT_CLICK;
		return true;
	}
	if (Qt::MiddleButton == ev->button())
	{
		m_drag = DRAG_PAN;
		return true;
	}
	if (Qt::LeftButton != ev->button()) return false;

	if (MOUSE_PLOT == m_mouse_mode)
	{
		if (ctrl) { m_drag = DRAG_ZOOM_RECT; m_drawing = { { x, y }, { x, y } }; }
		else m_drag = DRAG_PLOT_CLICK;
		return true;
	}
	// drawing mode
	if (ctrl && shift) { add_pending_point(x, y); m_drag = DRAG_NONE; return true; }
	if (shift) { if (!plot_figure()) add_contour_at(x, y); m_drag = DRAG_NONE; return true; }
	if (!ctrl)
	{
		int id, k;
		if (find_handle(pix, id, k))
		{
			m_edit_roi = id;
			m_edit_k = k;
			m_drag = DRAG_EDIT;
			if (m_selected_roi != id) select_roi(id);
			return true;
		}
	}
	// the drag tools start a region; released without moving, the press was a click that selects (release)
	int tool = ctrl ? TOOL_RECTANGLE : effective_tool();
	switch (tool)
	{
	case TOOL_CIRCLE: m_drag = DRAG_NEW_CIRCLE; m_drawing = { { x, y }, { x, y } }; break;
	case TOOL_RECTANGLE: m_drag = DRAG_NEW_RECT; m_drawing = { { x, y }, { x, y } }; break;
	case TOOL_POLYGON: m_drag = DRAG_NEW_POLYGON; m_drawing = { { x, y } }; break;
	case TOOL_CONTOUR: add_contour_at(x, y); m_drag = DRAG_NONE; break;
	case TOOL_POINTS: add_pending_point(x, y); m_drag = DRAG_NONE; break;
	default: break;
	}
	return true;
}

bool figure::handle_mouse_move(QMouseEvent *ev)
{
	QPointF pix = ev->position();
	double x, y;
	widget_to_data(pix, x, y);
	update_status(x, y);
	emit cursor_moved(x, y);
	if (m_cursor_cb && !m_paused) m_cursor_cb(*this, x, y);

	if (DRAG_NONE != m_drag) m_max_move = std::max(m_max_move, std::hypot(pix.x() - m_press_pix.x(), pix.y() - m_press_pix.y()));
	switch (m_drag)
	{
	case DRAG_PLOT_CLICK:
	case DRAG_RIGHT_CLICK:
		if (m_max_move < CLICK_TOLERANCE) return true;
		m_drag = DRAG_PAN;
		// fall through
	case DRAG_PAN:
	{
		m_user_view = true;
		QPointF d = pix - m_press_pix;
		QCPAxis *ax = m_plot->xAxis, *ay = m_plot->yAxis;
		ax->setRange(m_press_range_x[0], m_press_range_x[1]);
		ay->setRange(m_press_range_y[0], m_press_range_y[1]);
		double x0 = ax->pixelToCoord(ax->coordToPixel(m_press_range_x[0]) - d.x());
		double x1 = ax->pixelToCoord(ax->coordToPixel(m_press_range_x[1]) - d.x());
		double y0 = ay->pixelToCoord(ay->coordToPixel(m_press_range_y[0]) - d.y());
		double y1 = ay->pixelToCoord(ay->coordToPixel(m_press_range_y[1]) - d.y());
		ax->setRange(std::min(x0, x1), std::max(x0, x1));
		ay->setRange(std::min(y0, y1), std::max(y0, y1));
		m_view_initialised = true;
		replot_queued();
		return true;
	}
	case DRAG_NEW_CIRCLE:
	case DRAG_NEW_RECT:
	case DRAG_ZOOM_RECT:
		m_drawing[1] = { x, y };
		rebuild_overlay_items();
		replot_queued();
		return true;
	case DRAG_NEW_POLYGON:
	{
		QPointF last = data_to_widget(m_drawing.back().x, m_drawing.back().y);
		if (std::hypot(pix.x() - last.x(), pix.y() - last.y()) >= 3.0)
		{
			m_drawing.push_back({ x, y });
			rebuild_overlay_items();
			replot_queued();
		}
		return true;
	}
	case DRAG_EDIT:
	{
		roi *r = find_roi(m_edit_roi);
		if (!r) return true;
		if (ROI_CIRCLE == r->type && 0 == m_edit_k)
		{
			double dx = x - r->pts[0].x, dy = y - r->pts[0].y;
			for (auto &p : r->pts) { p.x += dx; p.y += dy; }
		}
		else if ((size_t)(m_edit_k) < r->pts.size()) r->pts[(size_t)(m_edit_k)] = { x, y };
		rebuild_overlay_items();
		replot_queued();
		return true;
	}
	default:
		break;
	}
	return false;
}

bool figure::handle_mouse_release(QMouseEvent *ev)
{
	QPointF pix = ev->position();
	double x, y;
	widget_to_data(pix, x, y);
	drag_kind d = m_drag;
	m_drag = DRAG_NONE;
	std::vector<point> drawn;
	drawn.swap(m_drawing);
	const double moved = std::hypot(pix.x() - m_press_pix.x(), pix.y() - m_press_pix.y());
	const bool click = std::max(moved, m_max_move) < CLICK_TOLERANCE;
	// a region drawn on a plot figure: show the list (statistics, delete), which is hidden by default there
	auto reveal_list = [this]() {
		if (!plot_figure()) return;
		if (!m_act_panel->isChecked()) m_act_panel->setChecked(true);
		m_side->setCurrentWidget(m_roi_panel);
	};
	switch (d)
	{
	case DRAG_PLOT_CLICK:
		pin_point(x, y);
		return true;
	case DRAG_RIGHT_CLICK:
		right_click(pix, ev->globalPosition().toPoint());
		return true;
	case DRAG_NEW_CIRCLE:
		if (!click)
		{
			double dx = x - drawn[0].x, dy = y - drawn[0].y;
			int id = add_circle(drawn[0].x, drawn[0].y, std::sqrt(dx * dx + dy * dy));
			if (roi *r = find_roi(id)) r->pts[1] = { x, y };
			emit_overlays_changed();
		}
		else click_select(pix);
		return true;
	case DRAG_NEW_RECT:
		if (!click) { add_rectangle(drawn[0].x, drawn[0].y, x, y); reveal_list(); }
		else click_select(pix);
		return true;
	case DRAG_NEW_POLYGON:
		drawn.push_back({ x, y });
		if (click) click_select(pix);
		else if (drawn.size() >= 3) { add_polygon(drawn); reveal_list(); }
		else { rebuild_overlay_items(); replot_queued(); }
		return true;
	case DRAG_ZOOM_RECT:
		if (moved >= 4.0)
		{
			double tl[2] = { drawn[0].x, drawn[0].y }, br[2] = { x, y };
			set_display_area(tl, br);
		}
		rebuild_overlay_items();
		replot_queued();
		return true;
	case DRAG_EDIT:
		emit_overlays_changed();
		return true;
	case DRAG_PAN:
		return true;
	default:
		return false;
	}
}

bool figure::handle_wheel(QWheelEvent *ev)
{
	double steps = ev->angleDelta().y() / 120.0;
	if (0.0 == steps) return true;
	double factor = std::pow(0.85, steps);
	QPointF p = ev->position();
	zoom_at(factor, p.x(), p.y());
	return true;
}

bool figure::handle_key(int key)
{
	switch (key)
	{
	case Qt::Key_Plus:
	case Qt::Key_Equal:
		zoom(1.25, 1.25);
		return true;
	case Qt::Key_Minus:
		zoom(0.8, 0.8);
		return true;
	case Qt::Key_F1:
		snapshot();
		return true;
	case Qt::Key_F2:
		set_paused(!m_paused);
		return true;
	case Qt::Key_Backspace:
		remove_last_pending_point();
		return true;
	case Qt::Key_Return:
	case Qt::Key_Enter:
		commit_pending_points();
		return true;
	case Qt::Key_Delete:
		if (m_selected_roi >= 0) erase_overlay(m_selected_roi);
		return true;
	case Qt::Key_Escape:
		if (DRAG_NONE != m_drag) { m_drag = DRAG_NONE; m_drawing.clear(); rebuild_overlay_items(); replot_queued(); }
		emit escape_pressed();
		return true;
	default:
		return false;
	}
}

bool figure::eventFilter(QObject *obj, QEvent *ev)
{
	if (obj == m_plot)
	{
		switch (ev->type())
		{
		case QEvent::MouseButtonPress:
		case QEvent::MouseButtonDblClick:
			return handle_mouse_press(static_cast<QMouseEvent *>(ev));
		case QEvent::MouseMove:
			handle_mouse_move(static_cast<QMouseEvent *>(ev));
			return true;
		case QEvent::MouseButtonRelease:
			return handle_mouse_release(static_cast<QMouseEvent *>(ev));
		case QEvent::Wheel:
			return handle_wheel(static_cast<QWheelEvent *>(ev));
		case QEvent::Enter:
			emit activated(this);
			return false;
		case QEvent::KeyPress:
		{
			QKeyEvent *k = static_cast<QKeyEvent *>(ev);
			bool used = handle_key(k->key());
			emit key_pressed(k->key());
			return used;
		}
		default:
			break;
		}
	}
	return QWidget::eventFilter(obj, ev);
}

void figure::keyPressEvent(QKeyEvent *ev)
{
	bool used = handle_key(ev->key());
	emit key_pressed(ev->key());
	if (!used) QWidget::keyPressEvent(ev);
}

void figure::resizeEvent(QResizeEvent *ev)
{
	QWidget::resizeEvent(ev);
	if (m_dimc > 0 && m_keep_aspect) replot_queued();
}

} // namespace qtfigure
