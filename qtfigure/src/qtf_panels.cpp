/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "qtf_panels.h"
#include "qtf_figure.h"

#include "qcustomplot.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QTableWidget>
#include <QTimer>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace qtfigure {

//============================================================================================================
// range_slider

range_slider::range_slider(QWidget *parent) : QWidget(parent)
{
	setMinimumHeight(24);
	setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
	setToolTip("intensity range inside the automatic range: drag the left (minimum), middle (both) or right (maximum) handle");
}

QSize range_slider::sizeHint() const { return QSize(240, 26); }
QSize range_slider::minimumSizeHint() const { return QSize(80, 24); }

void range_slider::set_steps(int steps)
{
	if (steps < 1) return;
	// keep the selected fraction (minmax_trackbar::set_maximum_value only clipped)
	double flo = (double)(m_state.lo) / m_state.steps, fhi = (double)(m_state.hi) / m_state.steps;
	m_state.steps = steps;
	int lo = (int)std::lround(flo * steps), hi = (int)std::lround(fhi * steps);
	if (hi <= lo) hi = std::min(steps, lo + 1);
	if (hi <= lo) lo = hi - 1;
	m_state.lo = std::max(0, lo);
	m_state.hi = std::min(steps, hi);
	update();
}

void range_slider::set_values(int lo, int hi)
{
	if (m_state.set(lo, hi)) update();
}

double range_slider::pos_of(int v) const
{
	const double margin = 8.0;
	return margin + (width() - 2 * margin) * (double)(v) / (double)(m_state.steps);
}

int range_slider::value_at(double px) const
{
	const double margin = 8.0;
	double t = (px - margin) / std::max(1.0, width() - 2 * margin);
	return (int)std::lround(t * m_state.steps);
}

void range_slider::paintEvent(QPaintEvent *)
{
	QPainter p(this);
	p.setRenderHint(QPainter::Antialiasing);
	const int h = height(), cy = h / 2;
	p.setPen(Qt::NoPen);
	p.setBrush(QColor(60, 60, 60));
	p.drawRoundedRect(QRectF(pos_of(0), cy - 3, pos_of(m_state.steps) - pos_of(0), 6), 3, 3);
	p.setBrush(QColor(40, 140, 220));
	p.drawRect(QRectF(pos_of(m_state.lo), cy - 3, pos_of(m_state.hi) - pos_of(m_state.lo), 6));
	// handles: minimum (red), middle (green), maximum (blue), the colours of minmax_trackbar
	const QColor cols[3] = { QColor(200, 0, 0), QColor(0, 160, 0), QColor(0, 0, 200) };
	const int vals[3] = { m_state.lo, m_state.middle(), m_state.hi };
	for (int k = 0; k < 3; ++k)
	{
		p.setBrush(cols[k]);
		p.setPen(QPen(Qt::white, 1));
		double x = pos_of(vals[k]);
		if (1 == k) p.drawEllipse(QPointF(x, cy), 5, 5);
		else p.drawRect(QRectF(x - 4, cy - 9, 8, 18));
	}
}

void range_slider::mousePressEvent(QMouseEvent *ev)
{
	double x = ev->position().x();
	const int vals[3] = { m_state.lo, m_state.middle(), m_state.hi };
	double best = 1e9;
	m_handle = -1;
	for (int k = 0; k < 3; ++k)
	{
		double d = std::fabs(pos_of(vals[k]) - x);
		if (d < best) { best = d; m_handle = k + 1; }
	}
	if (best > 12) m_handle = -1;
	m_press_value = value_at(x);
	m_press_lo = m_state.lo;
	m_press_hi = m_state.hi;
}

void range_slider::mouseMoveEvent(QMouseEvent *ev)
{
	if (m_handle < 0) return;
	int v = std::max(0, std::min(m_state.steps, value_at(ev->position().x())));
	bool changed = false;
	switch (m_handle)
	{
	case 1: changed = m_state.set(v, m_state.hi); break;
	case 3: changed = m_state.set(m_state.lo, v); break;
	case 2:
	{
		int d = v - m_press_value;
		d = std::max(-m_press_lo, std::min(m_state.steps - m_press_hi, d));
		changed = m_state.set(m_press_lo + d, m_press_hi + d);
		break;
	}
	default: break;
	}
	if (changed)
	{
		update();
		emit values_changed(m_state.lo, m_state.hi);
	}
}

void range_slider::mouseReleaseEvent(QMouseEvent *)
{
	m_handle = -1;
}

//============================================================================================================
// contrast_panel

contrast_panel::contrast_panel(figure *f) : QWidget(f), m_fig(f)
{
	QVBoxLayout *v = new QVBoxLayout(this);
	QFormLayout *form = new QFormLayout();
	m_mode = new QComboBox(this);
	m_mode->addItems({ "auto (min - max)", "manual", "percentiles" });
	form->addRow("scale", m_mode);
	m_min = new QDoubleSpinBox(this);
	m_max = new QDoubleSpinBox(this);
	for (QDoubleSpinBox *s : { m_min, m_max })
	{
		s->setRange(-1e300, 1e300);
		s->setDecimals(6);
		s->setKeyboardTracking(false);
	}
	QHBoxLayout *mm = new QHBoxLayout();
	mm->addWidget(m_min);
	mm->addWidget(m_max);
	form->addRow("min / max", mm);
	m_plow = new QDoubleSpinBox(this);
	m_phigh = new QDoubleSpinBox(this);
	for (QDoubleSpinBox *s : { m_plow, m_phigh })
	{
		s->setRange(0, 100);
		s->setDecimals(3);
		s->setSuffix(" %");
		s->setKeyboardTracking(false);
	}
	QHBoxLayout *pp = new QHBoxLayout();
	pp->addWidget(m_plow);
	pp->addWidget(m_phigh);
	form->addRow("percentiles", pp);
	m_steps = new QSpinBox(this);
	m_steps->setRange(1, 100000);
	m_steps->setValue(32);
	m_steps->setToolTip("number of steps of the trackbar (32 in the OpenCV library)");
	form->addRow("trackbar steps", m_steps);
	v->addLayout(form);
	m_slider = new range_slider(this);
	v->addWidget(m_slider);
	QFormLayout *form2 = new QFormLayout();
	m_cmap = new QComboBox(this);
	for (int c = 0; c < COLORMAP_COUNT; ++c) m_cmap->addItem(colormap_name(c));
	form2->addRow("colour map", m_cmap);
	m_colour_bar = new QCheckBox("colour bar", this);
	form2->addRow("", m_colour_bar);
	v->addLayout(form2);
	m_info = new QLabel(this);
	m_info->setWordWrap(true);
	v->addWidget(m_info);
	m_hist = new QCustomPlot(this);
	m_hist->setMinimumHeight(130);
	m_hist->yAxis->setScaleType(QCPAxis::stLogarithmic);
	m_hist->yAxis->setTicker(QSharedPointer<QCPAxisTickerLog>(new QCPAxisTickerLog));
	m_hist->xAxis->setTickLabelFont(QFont(font().family(), 7));
	m_hist->yAxis->setTickLabelFont(QFont(font().family(), 7));
	m_hist_graph = m_hist->addGraph();
	m_hist_graph->setLineStyle(QCPGraph::lsStepCenter);
	m_hist_graph->setPen(QPen(QColor(60, 60, 60)));
	m_hist_graph->setBrush(QColor(120, 120, 120, 100));
	m_line_lo = new QCPItemStraightLine(m_hist);
	m_line_hi = new QCPItemStraightLine(m_hist);
	m_line_lo->setPen(QPen(QColor(200, 0, 0), 1.5));
	m_line_hi->setPen(QPen(QColor(0, 0, 200), 1.5));
	v->addWidget(m_hist, 1);

	connect(m_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int mode) {
		if (m_updating) return;
		if (SCALE_MANUAL == mode)
		{
			double a, b;
			m_fig->current_range(a, b);
			m_fig->set_manual_range(a, b);
		}
		else if (SCALE_PERCENTILE == mode) m_fig->set_percentiles(m_plow->value(), m_phigh->value());
		else m_fig->set_scale_mode(SCALE_AUTO);
		m_fig->update_colours();
	});
	auto manual_changed = [this]() {
		if (m_updating) return;
		m_fig->set_manual_range(m_min->value(), m_max->value());
		m_fig->update_colours();
	};
	connect(m_min, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, manual_changed);
	connect(m_max, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, manual_changed);
	auto perc_changed = [this]() {
		if (m_updating) return;
		m_fig->set_percentiles(m_plow->value(), m_phigh->value());
		m_fig->update_colours();
	};
	connect(m_plow, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, perc_changed);
	connect(m_phigh, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, perc_changed);
	connect(m_steps, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int s) {
		if (m_updating) return;
		m_slider->set_steps(s);
		m_fig->m_trackbar = m_slider->state();
		m_fig->update_colours();
	});
	connect(m_slider, &range_slider::values_changed, this, [this](int lo, int hi) {
		if (m_updating) return;
		if (SCALE_MANUAL == m_fig->get_scale_mode())
		{
			// the trackbar spans the data range and sets min / max
			double mn, mx;
			m_fig->data_range(mn, mx);
			double step = (mx - mn) / m_slider->state().steps;
			m_fig->set_manual_range(mn + lo * step, mn + hi * step);
		}
		else m_fig->set_trackbar(lo, hi);
		m_fig->update_colours();
	});
	connect(m_cmap, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int c) {
		if (m_updating) return;
		m_fig->set_colormap(c);
		m_fig->update_colours();
	});
	connect(m_colour_bar, &QCheckBox::toggled, this, [this](bool on) {
		if (m_updating) return;
		m_fig->show_colour_bar(on);
		m_fig->update_colours();
	});
}

void contrast_panel::sync_from_figure(bool data_changed)
{
	m_updating = true;
	const int mode = m_fig->get_scale_mode();
	m_mode->setCurrentIndex(mode);
	double a, b;
	m_fig->current_range(a, b);
	m_min->setValue(a);
	m_max->setValue(b);
	m_min->setEnabled(SCALE_MANUAL == mode);
	m_max->setEnabled(SCALE_MANUAL == mode);
	double pl, ph;
	m_fig->get_percentiles(pl, ph);
	m_plow->setValue(pl);
	m_phigh->setValue(ph);
	m_plow->setEnabled(SCALE_PERCENTILE == mode);
	m_phigh->setEnabled(SCALE_PERCENTILE == mode);
	const minmax_trackbar_state &t = m_fig->m_trackbar;
	m_steps->setValue(t.steps);
	if (m_slider->state().steps != t.steps) m_slider->set_steps(t.steps);
	if (SCALE_MANUAL != mode) m_slider->set_values(t.lo, t.hi);
	m_cmap->setCurrentIndex(m_fig->get_colormap());
	m_colour_bar->setChecked(m_fig->colour_bar_shown());
	double ba, bb;
	m_fig->base_range(ba, bb);
	const unsigned int nch = m_fig->n_channels();
	if (nch > 0)
	{
		double dmn, dmx;
		m_fig->data_range(dmn, dmx);
		m_info->setText(QString("displayed range [%1, %2]\ndata [%3, %4]%5")
			.arg(a, 0, 'g', 6).arg(b, 0, 'g', 6).arg(dmn, 0, 'g', 6).arg(dmx, 0, 'g', 6)
			.arg(nch > 1 ? QString(", %1 channels").arg(nch) : QString()));
		if (data_changed)
		{
			double lo = dmn, hi = dmx;
			if (!(hi > lo)) hi = lo + 1.0;
			histogram h = make_histogram((std::uint64_t)(m_fig->dimx()) * m_fig->dimy(), m_fig->image(0), 256, lo, hi);
			QVector<double> k(256), v(256);
			for (int i = 0; i < 256; ++i)
			{
				k[i] = lo + (i + 0.5) * h.bin_width();
				v[i] = h.counts[i] > 0 ? (double)(h.counts[i]) : std::numeric_limits<double>::quiet_NaN();
			}
			m_hist_graph->setData(k, v, true);
			m_hist->xAxis->setRange(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo));
			bool found;
			QCPRange vr = m_hist_graph->getValueRange(found, QCP::sdPositive);
			if (found) m_hist->yAxis->setRange(0.8, vr.upper * 1.5);
			m_line_lo->point1->setCoords(a, 1); m_line_lo->point2->setCoords(a, 2);
			m_line_hi->point1->setCoords(b, 1); m_line_hi->point2->setCoords(b, 2);
			m_hist->replot(QCustomPlot::rpQueuedReplot);
		}
	}
	else m_info->setText("no image");
	setEnabled(nch > 0);
	m_updating = false;
}

//============================================================================================================
// roi_panel

roi_panel::roi_panel(figure *f) : QWidget(f), m_fig(f)
{
	QVBoxLayout *v = new QVBoxLayout(this);
	m_tree = new QTreeWidget(this);
	m_tree->setColumnCount(7);
	m_tree->setHeaderLabels({ "id", "type", "value", "n", "mean", "std dev", "integral" });
	m_tree->setRootIsDecorated(false);
	m_tree->setSelectionMode(QAbstractItemView::SingleSelection);
	m_tree->setContextMenuPolicy(Qt::CustomContextMenu);
	m_tree->header()->setSectionResizeMode(QHeaderView::ResizeToContents);
	v->addWidget(m_tree, 1);
	QHBoxLayout *h = new QHBoxLayout();
	m_delete = new QPushButton("delete", this);
	m_fit = new QPushButton("fit circle", this);
	m_fit->setToolTip("least-squares circle through the points of a contour, point set or freehand contour");
	m_clear = new QPushButton("clear regions", this);
	h->addWidget(m_delete);
	h->addWidget(m_fit);
	h->addWidget(m_clear);
	v->addLayout(h);
	m_help = new QLabel(this);
	m_help->setWordWrap(true);
	QFont sf = m_help->font();
	sf.setPointSizeF(sf.pointSizeF() * 0.85);
	m_help->setFont(sf);
	v->addWidget(m_help);

	connect(m_delete, &QPushButton::clicked, this, [this]() { delete_selected(); });
	connect(m_fit, &QPushButton::clicked, this, [this]() { fit_selected(); });
	connect(m_clear, &QPushButton::clicked, this, [this]() { m_fig->clear_rois(); });
	connect(m_tree, &QTreeWidget::itemSelectionChanged, this, [this]() {
		if (m_updating) return;
		int id = selected_id();
		QList<QTreeWidgetItem *> sel = m_tree->selectedItems();
		if (!sel.isEmpty() && sel.front()->parent()) id = sel.front()->parent()->data(0, Qt::UserRole).toInt();
		if (m_fig->find_roi(id)) m_fig->select_roi(id);
		else m_fig->select_roi(-1);
	});
	connect(m_tree, &QTreeWidget::customContextMenuRequested, this, [this](const QPoint &p) { context_menu(p); });
}

int roi_panel::selected_id() const
{
	QList<QTreeWidgetItem *> s = m_tree->selectedItems();
	if (s.isEmpty()) return -1;
	QTreeWidgetItem *it = s.front()->parent() ? s.front()->parent() : s.front();
	return it->data(0, Qt::UserRole).toInt();
}

void roi_panel::delete_selected()
{
	int id = selected_id();
	if (id >= 0) m_fig->erase_overlay(id);
}

void roi_panel::fit_selected()
{
	int id = selected_id();
	if (id >= 0) m_fig->fit_circle(id);
}

void roi_panel::context_menu(const QPoint &pos)
{
	QTreeWidgetItem *it = m_tree->itemAt(pos);
	if (!it) return;
	// statistics rows of a curve belong to their region
	if (it->parent()) it = it->parent();
	m_fig->exec_roi_menu(it->data(0, Qt::UserRole).toInt(), m_tree->viewport()->mapToGlobal(pos));
}

void roi_panel::sync_from_figure()
{
	m_updating = true;
	m_tree->clear();
	QTreeWidgetItem *sel = nullptr;
	auto add = [this](int id, const QString &type, const QString &value) {
		QTreeWidgetItem *it = new QTreeWidgetItem(m_tree);
		it->setText(0, QString::number(id));
		it->setText(1, type);
		it->setText(2, value);
		it->setData(0, Qt::UserRole, id);
		return it;
	};
	for (const roi &r : m_fig->rois())
	{
		QString value;
		switch (r.type)
		{
		case ROI_CIRCLE: value = QString("r = %1").arg(r.radius(), 0, 'g', 6); if (!r.label.empty()) value += QString(" (%1, rms %2)").arg(QString::fromStdString(r.label)).arg(r.value, 0, 'g', 3); break;
		case ROI_RECTANGLE: value = QString("%1 x %2").arg(std::fabs(r.pts[1].x - r.pts[0].x), 0, 'g', 6).arg(std::fabs(r.pts[1].y - r.pts[0].y), 0, 'g', 6); break;
		case ROI_POLYGON: value = QString("%1 vertices").arg((qulonglong)(r.pts.size())); break;
		case ROI_CONTOUR: value = QString("iso %1, %2 px").arg(r.value, 0, 'g', 6).arg((qulonglong)(r.pts.size())); break;
		case ROI_POINTS: value = QString("%1 points").arg((qulonglong)(r.pts.size())); break;
		case ROI_PINNED:
		{
			double v;
			value = QString("(%1, %2)").arg(r.pts[0].x, 0, 'g', 6).arg(r.pts[0].y, 0, 'g', 6);
			if (m_fig->value_at(r.pts[0].x, r.pts[0].y, v)) value += QString(" = %1").arg(v, 0, 'g', 8);
			break;
		}
		default: break;
		}
		QTreeWidgetItem *it = add(r.id, roi_type_name(r.type), value);
		if (r.has_area() && m_fig->plot_figure())
		{
			// plots: one row per curve / bar plot with the data points inside the region
			for (const curve_region_stats &c : m_fig->roi_curve_statistics(r.id))
			{
				QTreeWidgetItem *ci = new QTreeWidgetItem(it);
				ci->setText(1, QString::fromStdString(c.label));
				if (c.n > 0) ci->setText(2, QString("x %1 .. %2").arg(c.x_min, 0, 'g', 6).arg(c.x_max, 0, 'g', 6));
				ci->setText(3, QString::number((qulonglong)(c.n)));
				if (c.n > 0)
				{
					ci->setText(4, QString::number(c.mean_y, 'g', 8));
					ci->setText(5, QString::number(c.stddev_y, 'g', 6));
				}
				ci->setData(0, Qt::UserRole, r.id);
			}
			it->setExpanded(true);
		}
		else if (r.has_area() && m_fig->n_channels() > 0)
		{
			roi_stats s = m_fig->roi_statistics(r.id);
			it->setText(3, QString::number((qulonglong)(s.n_pixel)));
			it->setText(4, QString::number(s.mean, 'g', 8));
			it->setText(5, QString::number(s.stddev, 'g', 6));
			it->setText(6, QString::number(s.integral, 'g', 8));
		}
		if (r.id == m_fig->selected_roi()) sel = it;
	}
	for (auto &s : m_fig->scatters()) add(m_fig->overlay_id(s.get()), "curve", QString::fromStdString(s->label));
	for (auto &b : m_fig->barplots()) add(m_fig->overlay_id(b.get()), "bars", QString::fromStdString(b->label));
	for (auto &t : m_fig->texts()) add(m_fig->overlay_id(t.get()), "text", QString::fromStdString(t->text));
	if (sel) { sel->setSelected(true); m_tree->scrollToItem(sel); }
	const bool plot = m_fig->plot_figure();
	m_tree->setRootIsDecorated(plot);
	m_tree->headerItem()->setText(3, plot ? "n points" : "n");
	m_tree->headerItem()->setText(4, plot ? "mean y" : "mean");
	m_tree->headerItem()->setText(5, plot ? "std dev y" : "std dev");
	m_tree->headerItem()->setToolTip(3, plot ? "data points of the curve inside the region (boundary included)" : "pixels inside the region");
	m_help->setText(plot
		? "drawing mode: drag = rectangle (or freehand with the toolbar), Ctrl+Shift+click = manual point (Enter commits, "
		  "Backspace removes); click on a region selects it (again: the next one underneath), click elsewhere deselects; "
		  "drag a handle to edit; right click on a region: menu; Del deletes the selected region. Each region lists, per curve, "
		  "the data points inside, mean and std dev of y and the x range. Plot mode: click pins a value, Ctrl+drag zooms; "
		  "right drag pans, wheel zooms."
		: "drawing mode: drag = circle (or the tool of the toolbar), Ctrl+drag = rectangle, "
		  "Shift+click = iso-value contour, Ctrl+Shift+click = manual point (Enter commits, Backspace removes); "
		  "click on a region selects it (again: the next one underneath), click elsewhere deselects; "
		  "drag a handle to edit; right click on a region: menu; Del deletes the selected region; right drag pans, wheel zooms.");
	roi *r = m_fig->find_roi(m_fig->selected_roi());
	m_fit->setEnabled(r && r->point_set());
	m_updating = false;
}

//============================================================================================================
// analysis_panel

analysis_panel::analysis_panel(figure *f) : QWidget(f), m_fig(f)
{
	QVBoxLayout *v = new QVBoxLayout(this);
	QHBoxLayout *h = new QHBoxLayout();
	m_choice = new QComboBox(this);
	m_run = new QPushButton("run", this);
	m_auto = new QCheckBox("auto", this);
	m_auto->setToolTip("run again when the data or the regions change");
	h->addWidget(m_choice, 1);
	h->addWidget(m_run);
	h->addWidget(m_auto);
	v->addLayout(h);
	QLabel *help = new QLabel("on the selected region (whole image if none)", this);
	v->addWidget(help);
	m_table = new QTableWidget(0, 2, this);
	m_table->setHorizontalHeaderLabels({ "quantity", "value" });
	m_table->horizontalHeader()->setStretchLastSection(true);
	m_table->verticalHeader()->setVisible(false);
	v->addWidget(m_table, 1);
	m_curve = new QCustomPlot(this);
	m_curve->setMinimumHeight(140);
	m_curve->addGraph();
	m_curve->setVisible(false);
	v->addWidget(m_curve, 1);
	connect(m_run, &QPushButton::clicked, this, [this]() {
		if (m_choice->currentIndex() >= 0) m_fig->run_analysis(m_choice->currentText().toStdString());
	});
}

void analysis_panel::sync_from_figure()
{
	std::vector<std::string> names = m_fig->analysis_names();
	QString cur = m_choice->currentText();
	m_choice->clear();
	for (auto &n : names) m_choice->addItem(QString::fromStdString(n));
	int k = m_choice->findText(cur);
	if (k >= 0) m_choice->setCurrentIndex(k);
}

void analysis_panel::auto_run()
{
	if (m_auto->isChecked() && m_choice->currentIndex() >= 0)
		m_fig->run_analysis(m_choice->currentText().toStdString());
}

void analysis_panel::show_result(const std::string &name, const analysis_result &r)
{
	int k = m_choice->findText(QString::fromStdString(name));
	if (k >= 0 && k != m_choice->currentIndex()) m_choice->setCurrentIndex(k);
	m_table->setRowCount(0);
	auto row = [this](const QString &a, const QString &b) {
		int n = m_table->rowCount();
		m_table->insertRow(n);
		m_table->setItem(n, 0, new QTableWidgetItem(a));
		m_table->setItem(n, 1, new QTableWidgetItem(b));
	};
	if (!r.error.empty()) row("error", QString::fromStdString(r.error));
	for (auto &kv : r.values) row(QString::fromStdString(kv.first), QString::fromStdString(kv.second));
	m_table->resizeColumnToContents(0);
	if (!r.curve_x.empty())
	{
		QVector<double> x(r.curve_x.begin(), r.curve_x.end()), y(r.curve_y.begin(), r.curve_y.end());
		if (r.curve_log_y) for (double &v : y) if (!(v > 0)) v = std::numeric_limits<double>::quiet_NaN();
		m_curve->graph(0)->setData(x, y);
		m_curve->xAxis->setLabel(QString::fromStdString(r.curve_xlabel));
		m_curve->yAxis->setLabel(QString::fromStdString(r.curve_ylabel));
		m_curve->yAxis->setScaleType(r.curve_log_y ? QCPAxis::stLogarithmic : QCPAxis::stLinear);
		if (r.curve_log_y) m_curve->yAxis->setTicker(QSharedPointer<QCPAxisTickerLog>(new QCPAxisTickerLog));
		else m_curve->yAxis->setTicker(QSharedPointer<QCPAxisTicker>(new QCPAxisTicker));
		m_curve->rescaleAxes();
		m_curve->setVisible(true);
		m_curve->replot();
	}
	else m_curve->setVisible(false);
}

//============================================================================================================
// frame_player

frame_player::frame_player(figure *f) : QWidget(f), m_fig(f)
{
	QHBoxLayout *h = new QHBoxLayout(this);
	h->setContentsMargins(2, 0, 2, 0);
	m_play = new QPushButton("play", this);
	m_play->setCheckable(true);
	QPushButton *prev = new QPushButton("<", this);
	QPushButton *next_b = new QPushButton(">", this);
	prev->setMaximumWidth(30);
	next_b->setMaximumWidth(30);
	m_slider = new QSlider(Qt::Horizontal, this);
	m_spin = new QSpinBox(this);
	m_rate = new QDoubleSpinBox(this);
	m_rate->setRange(0.1, 1000);
	m_rate->setValue(m_fps);
	m_rate->setSuffix(" fps");
	h->addWidget(m_play);
	h->addWidget(prev);
	h->addWidget(next_b);
	h->addWidget(m_slider, 1);
	h->addWidget(m_spin);
	h->addWidget(m_rate);
	m_timer = new QTimer(this);
	connect(m_timer, &QTimer::timeout, this, [this]() { tick(); });
	connect(m_play, &QPushButton::toggled, this, [this](bool on) { if (m_updating) return; if (on) play(); else pause(); });
	connect(prev, &QPushButton::clicked, this, [this]() { previous(); });
	connect(next_b, &QPushButton::clicked, this, [this]() { next(); });
	connect(m_slider, &QSlider::valueChanged, this, [this](int v) { if (!m_updating) set_frame((unsigned int)(v)); });
	connect(m_spin, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int v) { if (!m_updating) set_frame((unsigned int)(v)); });
	connect(m_rate, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double v) { if (!m_updating) set_frame_rate(v); });
	update_widgets();
}

void frame_player::set_stack(unsigned int dimx, unsigned int dimy, unsigned int dimz, unsigned int n_channels, const double *const *vol)
{
	m_dimx = dimx;
	m_dimy = dimy;
	m_n = dimz;
	m_nch = std::min(3u, n_channels);
	m_vol.assign(vol, vol + m_nch);
	m_load = nullptr;
	m_frame = 0;
	set_frame(0);
}

void frame_player::set_frame_source(unsigned int n_frames, std::function<void(unsigned int)> load)
{
	m_n = n_frames;
	m_vol.clear();
	m_nch = 0;
	m_load = std::move(load);
	m_frame = 0;
	set_frame(0);
}

void frame_player::set_frame(unsigned int k)
{
	if (0 == m_n) { update_widgets(); return; }
	if (k >= m_n) k = m_n - 1;
	m_frame = k;
	if (!m_vol.empty())
	{
		const std::uint64_t off = (std::uint64_t)(m_dimx) * m_dimy * k;
		for (unsigned int c = 0; c < m_nch; ++c) m_fig->bind(m_dimx, m_dimy, m_vol[c] + off, c);
	}
	else if (m_load) m_load(k);
	if (!m_prefix.empty())
	{
		if (!m_text)
		{
			text_relative *t = new text_relative;
			t->x[0] = 0.05;
			t->x[1] = 0.05;
			m_text = m_fig->add_text(t);
		}
		m_text->text = m_prefix + std::to_string(k);
	}
	m_fig->refresh();
	update_widgets();
	emit frame_changed(k);
}

void frame_player::next()
{
	if (0 == m_n) return;
	if (m_frame + 1 < m_n) set_frame(m_frame + 1);
	else if (m_loop) set_frame(0);
	else pause();
}

void frame_player::previous()
{
	if (0 == m_n) return;
	if (m_frame > 0) set_frame(m_frame - 1);
	else if (m_loop) set_frame(m_n - 1);
}

void frame_player::tick()
{
	if (m_fig->paused()) { pause(); return; }
	next();
}

void frame_player::play()
{
	if (0 == m_n) return;
	m_timer->start((int)std::lround(1000.0 / m_fps));
	update_widgets();
}

void frame_player::pause()
{
	m_timer->stop();
	update_widgets();
}

bool frame_player::playing() const
{
	return m_timer->isActive();
}

void frame_player::set_frame_rate(double fps)
{
	if (!(fps > 0)) return;
	m_fps = fps;
	if (m_timer->isActive()) m_timer->start((int)std::lround(1000.0 / m_fps));
	update_widgets();
}

void frame_player::update_widgets()
{
	m_updating = true;
	int top = m_n > 0 ? (int)(m_n - 1) : 0;
	m_slider->setRange(0, top);
	m_spin->setRange(0, top);
	m_slider->setValue((int)(m_frame));
	m_spin->setValue((int)(m_frame));
	m_rate->setValue(m_fps);
	m_play->setChecked(m_timer->isActive());
	m_play->setText(m_timer->isActive() ? "pause" : "play");
	m_updating = false;
}

} // namespace qtfigure
