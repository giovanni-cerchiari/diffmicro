/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_results.h"

#include "qtfigure.h"
#include "qcustomplot.h"

#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDoubleValidator>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMouseEvent>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSplitter>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextDocument>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <set>

namespace dmgui {

namespace {

QString qs(const std::string &s) { return QString::fromStdString(s); }

const QStringList &single_suffixes()
{
	static const QStringList s = { "_dinamics.mat", "_average.vet", "_time_sequence.txt", "_log.txt" };
	return s;
}

const QRegularExpression &spectrum_re()
{
	static const QRegularExpression re("^(.+)_spectrum_([0-9]+)\\.mat$");
	return re;
}

const QRegularExpression &partial_re()
{
	static const QRegularExpression re("^(.+)_spectrum_([0-9]+)_partial\\.tmp$");
	return re;
}

/*!base of an output file name ("" if not an output name)*/
QString base_of(const QString &name)
{
	for (const QString &s : single_suffixes())
		if (name.endsWith(s) && name.size() > s.size()) return name.left(name.size() - s.size());
	QRegularExpressionMatch m = spectrum_re().match(name);
	if (m.hasMatch()) return m.captured(1);
	return QString();
}

} // namespace

QStringList find_result_bases(const QString &folder)
{
	std::set<QString> bases;
	for (const QString &f : QDir(folder).entryList(QDir::Files))
	{
		const QString b = base_of(f);
		if (!b.isEmpty()) bases.insert(b);
	}
	QStringList l;
	for (const QString &b : bases) l << b;
	return l;
}

results_set scan_results(const QString &folder, const QString &base)
{
	results_set r;
	QDir dir(folder);
	r.folder = dir.absolutePath();
	r.base = base;
	for (const QString &f : dir.entryList(QDir::Files))
	{
		if (!f.startsWith(base + "_")) continue;
		const QString path = dir.filePath(f);
		if (f.endsWith(".part"))
		{
			if (base_of(f.left(f.size() - 5)) == base) r.incomplete << f;
			continue;
		}
		QRegularExpressionMatch pm = partial_re().match(f);
		if (pm.hasMatch() && pm.captured(1) == base) { r.incomplete << f; continue; }
		if (f == base + "_dinamics.mat") r.azimuthal = path;
		else if (f == base + "_average.vet") r.means = path;
		else if (f == base + "_time_sequence.txt") r.time_sequence = path;
		else if (f == base + "_log.txt") r.log = path;
		else
		{
			QRegularExpressionMatch m = spectrum_re().match(f);
			if (m.hasMatch() && m.captured(1) == base) r.spectra.insert(m.captured(2).toInt(), path);
		}
	}
	return r;
}

//============================================================================================================
// results_view

results_view::results_view(QWidget *parent) : QWidget(parent)
{
	QVBoxLayout *lay = new QVBoxLayout(this);
	QHBoxLayout *top = new QHBoxLayout;
	m_folder = new QLineEdit(this);
	m_folder->setPlaceholderText("output folder of a run");
	QPushButton *browse = new QPushButton("Open folder...", this);
	m_base = new QComboBox(this);
	m_base->setToolTip("output name (last folder of path_images) when the folder holds several");
	m_base->setMinimumWidth(140);
	QPushButton *reload_b = new QPushButton("Reload", this);
	top->addWidget(new QLabel("folder", this));
	top->addWidget(m_folder, 1);
	top->addWidget(browse);
	top->addWidget(new QLabel("name", this));
	top->addWidget(m_base);
	top->addWidget(reload_b);
	lay->addLayout(top);
	m_info = new QLabel(this);
	m_info->setWordWrap(true);
	m_info->setTextInteractionFlags(Qt::TextSelectableByMouse);
	lay->addWidget(m_info);

	m_tabs = new QTabWidget(this);
	lay->addWidget(m_tabs, 1);

	// ---- azimuthal averages: q axis panel, selection lists + two plots
	QWidget *azw = new QWidget;
	QVBoxLayout *azv = new QVBoxLayout(azw);
	QHBoxLayout *qh = new QHBoxLayout;
	m_q_phys_box = new QCheckBox("q in rad/\u00b5m: camera pixel", azw);
	m_q_phys_box->setToolTip("q of bin k = 2 pi k M / (N p): N image side (pixels, from the log), p camera pixel size, M magnification. "
		"Saved for this results folder (not in user.txt). Unticked: the bin index k");
	m_pixel_edit = new QLineEdit(azw);
	m_pixel_edit->setPlaceholderText("e.g. 6.5");
	m_pixel_edit->setMaximumWidth(90);
	m_pixel_edit->setValidator(new QDoubleValidator(0, 1e9, 12, m_pixel_edit));
	m_mag_edit = new QLineEdit(azw);
	m_mag_edit->setPlaceholderText("e.g. 20");
	m_mag_edit->setMaximumWidth(90);
	m_mag_edit->setValidator(new QDoubleValidator(0, 1e9, 12, m_mag_edit));
	m_q_info = new QLabel(azw);
	m_q_info->setTextInteractionFlags(Qt::TextSelectableByMouse);
	qh->addWidget(m_q_phys_box);
	qh->addWidget(m_pixel_edit);
	qh->addWidget(new QLabel("\u00b5m, magnification", azw));
	qh->addWidget(m_mag_edit);
	qh->addWidget(m_q_info, 1);
	azv->addLayout(qh);
	QHBoxLayout *azl = new QHBoxLayout;
	azv->addLayout(azl, 1);
	QSplitter *azs = new QSplitter(Qt::Horizontal, azw);
	azl->addWidget(azs);
	QWidget *lists = new QWidget(azs);
	QVBoxLayout *ll = new QVBoxLayout(lists);
	ll->setContentsMargins(0, 0, 0, 0);
	ll->addWidget(new QLabel("q bins (curves vs lag)", lists));
	m_q_list = new QListWidget(lists);
	ll->addWidget(m_q_list, 1);
	ll->addWidget(new QLabel("lags (curves vs q)", lists));
	m_lag_list = new QListWidget(lists);
	ll->addWidget(m_lag_list, 1);
	QLabel *hint = new QLabel("tick to draw; double click on a plot adds / removes the nearest q (or lag) in the other plot", lists);
	hint->setWordWrap(true);
	hint->setStyleSheet("color: palette(mid); font-style: italic;");
	ll->addWidget(hint);
	lists->setMaximumWidth(220);
	auto plot_box = [&](qtfigure::figure *&fig, const QString &name, QCheckBox *&lx, QCheckBox *&ly) {
		QWidget *w = new QWidget(azs);
		QVBoxLayout *v = new QVBoxLayout(w);
		v->setContentsMargins(0, 0, 0, 0);
		QHBoxLayout *h = new QHBoxLayout;
		lx = new QCheckBox("log x", w);
		ly = new QCheckBox("log y", w);
		lx->setChecked(true);
		ly->setChecked(true);
		h->addWidget(lx);
		h->addWidget(ly);
		h->addStretch(1);
		v->addLayout(h);
		fig = new qtfigure::figure(name.toStdString(), 0, w);
		fig->set_mouse_mode(qtfigure::MOUSE_PLOT);
		fig->show_side_panel(false);
		fig->plot_widget()->installEventFilter(this);
		v->addWidget(fig, 1);
	};
	plot_box(m_vs_lag, "azimuthal averages vs lag", m_logx_lag, m_logy_lag);
	plot_box(m_vs_q, "azimuthal averages vs q", m_logx_q, m_logy_q);
	azs->setStretchFactor(1, 1);
	azs->setStretchFactor(2, 1);
	m_tabs->addTab(azw, "Azimuthal averages");

	// ---- spectra
	QWidget *spw = new QWidget;
	QVBoxLayout *spl = new QVBoxLayout(spw);
	QHBoxLayout *sph = new QHBoxLayout;
	m_spec_log_box = new QCheckBox("log10", spw);
	m_spec_log_box->setChecked(true);
	m_spec_info = new QLabel(spw);
	sph->addWidget(m_spec_log_box);
	sph->addWidget(m_spec_info, 1);
	spl->addLayout(sph);
	m_spec_fig = new qtfigure::figure("spectrum", 0, spw);
	m_spec_fig->set_colormap(qtfigure::COLORMAP_JET);
	m_spec_fig->get_axes().xlabel = "kx (index)";
	m_spec_fig->get_axes().ylabel = "ky (index, half plane)";
	spl->addWidget(m_spec_fig, 1);
	m_tabs->addTab(spw, "Spectra");

	// ---- image means + time sequence
	QWidget *mw = new QWidget;
	QVBoxLayout *ml = new QVBoxLayout(mw);
	QHBoxLayout *mh = new QHBoxLayout;
	m_means_int_box = new QCheckBox("show as mean intensity <I> = value x 65536 / sqrt(Npix)", mw);
	m_means_int_box->setToolTip("needs the image size (image_size in the log); a null image is stored as 1, shown converted as well");
	m_means_info = new QLabel(mw);
	m_means_info->setWordWrap(true);
	mh->addWidget(m_means_int_box);
	mh->addWidget(m_means_info, 1);
	ml->addLayout(mh);
	QSplitter *ms = new QSplitter(Qt::Horizontal, mw);
	m_means_fig = new qtfigure::figure("image means", 0, ms);
	m_means_fig->set_mouse_mode(qtfigure::MOUSE_PLOT);
	m_means_fig->show_side_panel(false);
	m_tseq_table = new QTableWidget(ms);
	m_tseq_table->setColumnCount(3);
	m_tseq_table->setHorizontalHeaderLabels({ "index", "valid", "image file" });
	m_tseq_table->horizontalHeader()->setStretchLastSection(true);
	m_tseq_table->verticalHeader()->hide();
	m_tseq_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
	m_tseq_table->setTextElideMode(Qt::ElideLeft);
	ms->addWidget(m_means_fig);
	ms->addWidget(m_tseq_table);
	ms->setStretchFactor(0, 3);
	ms->setStretchFactor(1, 2);
	ml->addWidget(ms, 1);
	m_tabs->addTab(mw, "Image means / time sequence");

	// ---- log
	m_log_table = new QTableWidget;
	m_log_table->setColumnCount(2);
	m_log_table->setHorizontalHeaderLabels({ "key", "values" });
	m_log_table->horizontalHeader()->setStretchLastSection(true);
	m_log_table->verticalHeader()->hide();
	m_log_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
	m_tabs->addTab(m_log_table, "Log");

	connect(browse, &QPushButton::clicked, this, [this]() {
		const QString d = QFileDialog::getExistingDirectory(this, "output folder of a run", m_folder->text());
		if (!d.isEmpty()) open(d);
	});
	connect(m_folder, &QLineEdit::returnPressed, this, [this]() { open(m_folder->text()); });
	connect(reload_b, &QPushButton::clicked, this, [this]() { reload(); });
	connect(m_base, QOverload<int>::of(&QComboBox::activated), this, [this](int) { open(m_folder->text(), m_base->currentText()); });
	auto list_changed = [this](QListWidget *list, bool is_q) {
		if (m_updating) return;
		QList<int> sel;
		for (int k = 0; k < list->count(); ++k)
			if (list->item(k)->checkState() == Qt::Checked) sel << list->item(k)->data(Qt::UserRole).toInt();
		if (is_q) set_selected_q(sel); else set_selected_lags(sel);
	};
	connect(m_q_list, &QListWidget::itemChanged, this, [this, list_changed]() { list_changed(m_q_list, true); });
	connect(m_lag_list, &QListWidget::itemChanged, this, [this, list_changed]() { list_changed(m_lag_list, false); });
	for (QCheckBox *b : { m_logx_lag, m_logy_lag }) connect(b, &QCheckBox::toggled, this, [this]() { draw_vs_lag(); });
	for (QCheckBox *b : { m_logx_q, m_logy_q }) connect(b, &QCheckBox::toggled, this, [this]() { draw_vs_q(); });
	connect(m_spec_log_box, &QCheckBox::toggled, this, [this](bool on) { set_spectrum_log(on); });
	auto q_edited = [this]() {
		if (m_updating) return;
		const bool want = m_q_phys_box->isChecked();
		set_q_physical(want, m_pixel_edit->text().toDouble(), m_mag_edit->text().toDouble());
	};
	connect(m_q_phys_box, &QCheckBox::toggled, this, q_edited);
	connect(m_pixel_edit, &QLineEdit::editingFinished, this, q_edited);
	connect(m_mag_edit, &QLineEdit::editingFinished, this, q_edited);
	connect(m_means_int_box, &QCheckBox::toggled, this, [this](bool on) { if (!set_means_as_intensity(on)) { m_means_int_box->blockSignals(true); m_means_int_box->setChecked(false); m_means_int_box->blockSignals(false); } });
	clear_views();
	m_info->setText("open the output folder of a run (it opens by itself after a successful run)");
}

void results_view::clear_views()
{
	m_azh = dmf::matrix();
	m_azh_ok = false;
	m_means.clear();
	m_log.clear();
	m_tseq.clear();
	m_sel_q.clear();
	m_sel_lag.clear();
	m_spec = dmf::matrix();
	m_spec_disp.clear();
	m_spec_lag = -1;
	m_npix = 0;
	m_side = 0;
	m_q_phys = false;
	for (qtfigure::figure *f : { m_vs_lag, m_vs_q, m_means_fig }) { f->clear_plots(); f->refresh(); }
	m_spec_fig->unbind();
	m_spec_fig->refresh();
	m_q_list->clear();
	m_lag_list->clear();
	m_tseq_table->setRowCount(0);
	m_log_table->setRowCount(0);
	m_spec_info->clear();
	update_q_panel();
	m_means_info->clear();
}

bool results_view::open(const QString &folder, const QString &base_in)
{
	m_folder->setText(QDir::toNativeSeparators(folder));
	const QStringList bases = find_result_bases(folder);
	m_base->blockSignals(true);
	m_base->clear();
	m_base->addItems(bases);
	m_base->blockSignals(false);
	QString base = base_in;
	if (base.isEmpty() && !bases.isEmpty()) base = bases.front();
	clear_views();
	if (!QDir(folder).exists())
	{
		m_set = results_set();
		m_info->setText("folder not found: " + folder);
		return false;
	}
	if (base.isEmpty() || !bases.contains(base))
	{
		m_set = results_set();
		m_set.folder = folder;
		m_info->setText(base.isEmpty() ? ("no diffmicro output files in " + folder) : ("no output files named " + base + "_... in " + folder));
		return false;
	}
	m_base->setCurrentText(base);
	m_set = scan_results(folder, base);
	QStringList info, errors;
	std::string err;
	if (!m_set.azimuthal.isEmpty())
	{
		m_azh_ok = dmf::read_mat_file(m_set.azimuthal.toStdString(), m_azh, err);
		if (m_azh_ok) info << QString("azimuthal averages %1 lags x %2 q bins%3").arg(m_azh.rows).arg(m_azh.cols)
			.arg(m_azh.dims_from_file_size ? " (rows from the file size: more than 65535)" : "");
		else errors << qs(err);
	}
	if (!m_set.means.isEmpty())
	{
		bool from_size = false;
		if (dmf::read_vet_file(m_set.means.toStdString(), m_means, err, nullptr, &from_size)) info << QString("image means %1").arg(m_means.size());
		else { errors << qs(err); m_means.clear(); }
	}
	if (!m_set.spectra.isEmpty())
		info << QString("spectra %1 files (lags %2 .. %3)").arg(m_set.spectra.size()).arg(m_set.spectra.firstKey()).arg(m_set.spectra.lastKey());
	if (!m_set.time_sequence.isEmpty())
	{
		if (dmf::read_time_sequence_file(m_set.time_sequence.toStdString(), m_tseq, err)) info << QString("time sequence %1").arg(m_tseq.size());
		else { errors << qs(err); m_tseq.clear(); }
	}
	if (!m_set.log.isEmpty())
	{
		if (dmf::read_log_file(m_set.log.toStdString(), m_log, err)) info << "log";
		else { errors << qs(err); m_log.clear(); }
		// image size for the means as intensities
		for (const dmf::log_entry &e : m_log)
			if (e.key == "image_size" && e.values.size() >= 2)
			{
				const double a = QString::fromStdString(e.values[0]).toDouble(), b = QString::fromStdString(e.values[1]).toDouble();
				m_npix = a * b;
				if (a == b && a > 0) m_side = (int)(a);   // azimuthal averages: square images only
			}
	}
	// image side for q without a log: the spectrum files are dimy/2 x dimx
	if (m_side == 0 && !m_set.spectra.isEmpty())
	{
		dmf::matrix sp;
		std::string e2;
		if (dmf::read_mat_file(m_set.spectra.first().toStdString(), sp, e2) && sp.cols == 2 * sp.rows && sp.cols > 0) m_side = (int)(sp.cols);
	}
	load_q_settings();
	QString text = "<b>" + QDir::toNativeSeparators(m_set.folder).toHtmlEscaped() + "/" + base.toHtmlEscaped() + "_...</b>: " + info.join(", ");
	if (!m_set.incomplete.isEmpty())
		text += QString("<br><span style='color:#9a5800'>%1 incomplete file(s) (.part / _partial.tmp: a run in progress, or a run "
			"that was killed): not read</span>").arg(m_set.incomplete.size());
	if (!errors.isEmpty()) text += "<br><span style='color:#b00020'>" + errors.join("<br>").toHtmlEscaped() + "</span>";
	m_error = errors.join("\n");
	m_info->setText(text);

	// default selection, as the demo: a few q bins and lags spread over the range
	if (m_azh_ok && m_azh.rows > 0 && m_azh.cols > 0)
	{
		const int nl = (int)(m_azh.rows);
		// q bins with data: the columns beyond frequency_max hold zeros (nothing to draw on a log axis)
		int nq = (int)(m_azh.cols);
		const std::uint64_t row = std::min<std::uint64_t>(1, m_azh.rows - 1);
		while (nq > 1 && !(std::isfinite(m_azh.at(row, (std::uint64_t)(nq - 1))) && m_azh.at(row, (std::uint64_t)(nq - 1)) > 0)) --nq;
		QList<int> qs_, ls;
		for (int q : { 2, nq / 8, nq / 4, nq / 2, (3 * nq) / 4 }) if (q >= 1 && q < nq && !qs_.contains(q)) qs_ << q;
		for (int m : { 1, 3, 10, 30, 100, 300, 1000 }) if (m < nl) ls << m;
		m_sel_q = qs_;
		m_sel_lag = ls;
	}
	fill_lists();
	draw_vs_lag();
	draw_vs_q();
	draw_means();
	fill_tables();
	m_means_int_box->setEnabled(m_npix > 0);
	if (!m_set.spectra.isEmpty())
	{
		const unsigned int n = (unsigned int)(m_set.spectra.size());
		m_spec_fig->player()->set_label_format("");
		m_spec_fig->player()->set_frame_source(n, [this](unsigned int k) {
			const int lag = m_set.spectra.keys().value((int)(k), -1);
			if (lag < 0) return;
			std::string e;
			m_spec_lag = lag;
			if (!dmf::read_mat_file(m_set.spectra.value(lag).toStdString(), m_spec, e))
			{
				m_spec_info->setText(qs(e));
				m_spec_disp.clear();
				m_spec_fig->unbind();
				return;
			}
			m_spec_disp.resize(m_spec.data.size());
			for (size_t i = 0; i < m_spec.data.size(); ++i)
			{
				const double v = m_spec.data[i];
				m_spec_disp[i] = m_spec_log ? (v > 0 ? std::log10(v) : std::nan("")) : v;
			}
			const bool new_size = m_spec_fig->dimx() != m_spec.cols || m_spec_fig->dimy() != m_spec.rows;
			m_spec_fig->bind((unsigned int)(m_spec.cols), (unsigned int)(m_spec.rows), m_spec_disp.data());
			if (new_size) { m_spec_fig->refresh(); m_spec_fig->reset_view(); m_spec_fig->show_side_panel(true); }
			m_spec_info->setText(QString("lag %1: %2 (%3 x %4)%5").arg(lag).arg(QFileInfo(m_set.spectra.value(lag)).fileName())
				.arg(m_spec.cols).arg(m_spec.rows).arg(m_spec_log ? ", log10 (non-positive values blank)" : ""));
		});
		m_spec_fig->player()->set_frame(std::min<unsigned int>(1, n - 1));
	}
	else m_spec_info->setText("no spectrum files (flg_write_power_spectra 0)");
	return true;
}

void results_view::reload()
{
	if (!m_folder->text().isEmpty()) open(m_folder->text(), m_base->currentText());
}

QString results_view::info_text() const
{
	QTextDocument d;
	d.setHtml(m_info->text());
	return d.toPlainText();
}

void results_view::fill_lists()
{
	m_updating = true;
	m_q_list->clear();
	m_lag_list->clear();
	if (m_azh_ok)
	{
		for (int q = 0; q < (int)(m_azh.cols); ++q)
		{
			QListWidgetItem *it = new QListWidgetItem(q_label(q), m_q_list);
			it->setData(Qt::UserRole, q);
			it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
			it->setCheckState(m_sel_q.contains(q) ? Qt::Checked : Qt::Unchecked);
		}
		for (int m = 0; m < (int)(m_azh.rows); ++m)
		{
			QListWidgetItem *it = new QListWidgetItem(QString("lag %1").arg(m), m_lag_list);
			it->setData(Qt::UserRole, m);
			it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
			it->setCheckState(m_sel_lag.contains(m) ? Qt::Checked : Qt::Unchecked);
		}
	}
	m_updating = false;
}

void results_view::sync_list(QListWidget *list, const QList<int> &sel)
{
	m_updating = true;
	for (int k = 0; k < list->count(); ++k)
	{
		const Qt::CheckState s = sel.contains(list->item(k)->data(Qt::UserRole).toInt()) ? Qt::Checked : Qt::Unchecked;
		if (list->item(k)->checkState() != s) list->item(k)->setCheckState(s);
	}
	m_updating = false;
}

void results_view::set_selected_q(const QList<int> &q)
{
	m_sel_q.clear();
	for (int v : q) if (m_azh_ok && v >= 0 && v < (int)(m_azh.cols) && !m_sel_q.contains(v)) m_sel_q << v;
	std::sort(m_sel_q.begin(), m_sel_q.end());
	sync_list(m_q_list, m_sel_q);
	draw_vs_lag();
}

void results_view::set_selected_lags(const QList<int> &lags)
{
	m_sel_lag.clear();
	for (int v : lags) if (m_azh_ok && v >= 0 && v < (int)(m_azh.rows) && !m_sel_lag.contains(v)) m_sel_lag << v;
	std::sort(m_sel_lag.begin(), m_sel_lag.end());
	sync_list(m_lag_list, m_sel_lag);
	draw_vs_q();
}

void results_view::toggle_q_near(double q)
{
	if (!m_azh_ok || !std::isfinite(q)) return;
	if (m_q_phys && q_step() > 0) q /= q_step();   // x of the plot in rad/um -> bin
	const int k = std::max(0, std::min((int)(m_azh.cols) - 1, (int)(std::lround(q))));
	QList<int> s = m_sel_q;
	if (s.contains(k)) s.removeAll(k); else s << k;
	set_selected_q(s);
}

void results_view::toggle_lag_near(double lag)
{
	if (!m_azh_ok || !std::isfinite(lag)) return;
	const int k = std::max(0, std::min((int)(m_azh.rows) - 1, (int)(std::lround(lag))));
	QList<int> s = m_sel_lag;
	if (s.contains(k)) s.removeAll(k); else s << k;
	set_selected_lags(s);
}

namespace {

/*!a curve with the points that can be drawn on the axes (log: positive, finite)*/
qtfigure::scatter *make_curve(const std::vector<double> &x, const std::vector<double> &y, bool logx, bool logy, const std::string &label)
{
	std::vector<double> xs, ys;
	for (size_t k = 0; k < x.size(); ++k)
	{
		if (!std::isfinite(x[k]) || !std::isfinite(y[k])) continue;
		if ((logx && x[k] <= 0) || (logy && y[k] <= 0)) continue;
		xs.push_back(x[k]);
		ys.push_back(y[k]);
	}
	qtfigure::scatter *s = new qtfigure::scatter;
	s->set_data(xs, ys);
	s->dimpoint = (unsigned int)(xs.size());
	s->set_marker_type(qtfigure::MARKER_CIRCLE);
	s->marker_size = 3;
	s->line_thickness = 1;
	s->label = label;
	return s;
}

} // namespace

void results_view::draw_vs_lag()
{
	m_vs_lag->clear_plots();
	if (m_azh_ok)
	{
		const bool lx = m_logx_lag->isChecked(), ly = m_logy_lag->isChecked();
		for (int q : m_sel_q)
		{
			std::vector<double> x, y;
			for (std::uint64_t m = 0; m < m_azh.rows; ++m) { x.push_back((double)(m)); y.push_back(m_azh.at(m, (std::uint64_t)(q))); }
			m_vs_lag->plot(make_curve(x, y, lx, ly, q_label(q).toStdString()));
		}
		m_vs_lag->set_log_x(lx);
		m_vs_lag->set_log_y(ly);
	}
	m_vs_lag->get_axes().xlabel = "lag (images)";
	m_vs_lag->get_axes().ylabel = "azimuthal average";
	m_vs_lag->get_axes().title = (m_set.base + "_dinamics.mat vs lag").toStdString();
	m_vs_lag->refresh();
	m_vs_lag->reset_view();
	m_vs_lag->refresh();
}

void results_view::draw_vs_q()
{
	m_vs_q->clear_plots();
	if (m_azh_ok)
	{
		const bool lx = m_logx_q->isChecked(), ly = m_logy_q->isChecked();
		for (int m : m_sel_lag)
		{
			std::vector<double> x, y;
			for (std::uint64_t q = 0; q < m_azh.cols; ++q) { x.push_back(q_of_bin((int)(q))); y.push_back(m_azh.at((std::uint64_t)(m), q)); }
			m_vs_q->plot(make_curve(x, y, lx, ly, "lag " + std::to_string(m)));
		}
		m_vs_q->set_log_x(lx);
		m_vs_q->set_log_y(ly);
	}
	m_vs_q->get_axes().xlabel = m_q_phys ? QString("q = 2\u03c0 k M / (N p) (rad/\u00b5m)").toStdString()
	                                     : std::string("q bin k (index of the radial bin: |k| in [k-1/2, k+1/2) FFT index units)");
	m_vs_q->get_axes().ylabel = "azimuthal average";
	m_vs_q->get_axes().title = (m_set.base + "_dinamics.mat vs q").toStdString();
	m_vs_q->refresh();
	m_vs_q->reset_view();
	m_vs_q->refresh();
}

//------------------------------------------------------------------------------------------------
// q axis

double results_view::q_step() const
{
	if (!m_q_phys || m_side <= 0 || m_pixel_um <= 0 || m_magnification <= 0) return 0;
	const double two_pi = 6.283185307179586476925286766559;
	return two_pi * m_magnification / ((double)(m_side) * m_pixel_um);
}

double results_view::q_of_bin(int k) const
{
	const double s = q_step();
	return (s > 0) ? s * (double)(k) : (double)(k);
}

QString results_view::q_label(int k) const
{
	if (q_step() > 0) return QString("q bin %1 (q = %2 /\u00b5m)").arg(k).arg(q_of_bin(k), 0, 'g', 4);
	return QString("q bin %1").arg(k);
}

QString results_view::q_axis_text() const
{
	if (m_side <= 0) return "image side unknown (no image_size in the log, no spectrum file): q as bin index";
	if (q_step() > 0)
		return QString("q = 2\u03c0 k M / (N p), N = %1 px: \u0394q = %2 rad/\u00b5m per bin").arg(m_side).arg(q_step(), 0, 'g', 5);
	return QString("bin index k (N = %1 px; give p and M for q = 2\u03c0 k M / (N p))").arg(m_side);
}

static QString q_settings_key(const QString &folder)
{
	const QString canon = QFileInfo(folder).canonicalFilePath();
	return "results_q/" + QString::fromLatin1(QCryptographicHash::hash((canon.isEmpty() ? folder : canon).toUtf8(),
		QCryptographicHash::Sha1).toHex());
}

void results_view::load_q_settings()
{
	QSettings s;
	const QString key = q_settings_key(m_set.folder);
	m_pixel_um = s.value(key + "/pixel_size_um", 0.0).toDouble();
	m_magnification = s.value(key + "/magnification", 0.0).toDouble();
	m_q_phys = s.value(key + "/physical", false).toBool() && m_side > 0 && m_pixel_um > 0 && m_magnification > 0;
	update_q_panel();
}

void results_view::save_q_settings()
{
	if (m_set.folder.isEmpty()) return;
	QSettings s;
	const QString key = q_settings_key(m_set.folder);
	s.setValue(key + "/folder", m_set.folder);
	s.setValue(key + "/pixel_size_um", m_pixel_um);
	s.setValue(key + "/magnification", m_magnification);
	s.setValue(key + "/physical", m_q_phys);
}

void results_view::update_q_panel()
{
	const bool was = m_updating;
	m_updating = true;
	m_q_phys_box->setChecked(m_q_phys);
	m_q_phys_box->setEnabled(m_side > 0);
	m_pixel_edit->setText(m_pixel_um > 0 ? QString::number(m_pixel_um, 'g', 12) : QString());
	m_mag_edit->setText(m_magnification > 0 ? QString::number(m_magnification, 'g', 12) : QString());
	m_q_info->setText(q_axis_text());
	m_updating = was;
}

bool results_view::set_q_physical(bool on, double pixel_size_um, double magnification)
{
	// values given are kept (also with the bin axis), so that they can be typed before ticking the box
	if (pixel_size_um > 0 && std::isfinite(pixel_size_um)) m_pixel_um = pixel_size_um;
	if (magnification > 0 && std::isfinite(magnification)) m_magnification = magnification;
	if (on && (m_side <= 0 || !(m_pixel_um > 0) || !(m_magnification > 0)))
	{
		const bool redraw = m_q_phys;
		m_q_phys = false;
		save_q_settings();
		update_q_panel();
		if (redraw) { fill_lists(); draw_vs_lag(); draw_vs_q(); }
		if (m_side > 0) m_q_info->setText("give a camera pixel size and a magnification > 0 for q in rad/\u00b5m");
		return false;
	}
	m_q_phys = on;
	save_q_settings();
	update_q_panel();
	fill_lists();
	draw_vs_lag();
	draw_vs_q();
	return true;
}

bool results_view::set_means_as_intensity(bool on)
{
	if (on && m_npix <= 0) return false;
	m_means_intensity = on;
	if (m_means_int_box->isChecked() != on)
	{
		m_means_int_box->blockSignals(true);
		m_means_int_box->setChecked(on);
		m_means_int_box->blockSignals(false);
	}
	draw_means();
	return true;
}

void results_view::draw_means()
{
	m_means_fig->clear_plots();
	if (!m_means.empty())
	{
		std::vector<double> x, y;
		const double f = (m_means_intensity && m_npix > 0) ? 65536.0 / std::sqrt(m_npix) : 1.0;
		for (size_t k = 0; k < m_means.size(); ++k) { x.push_back((double)(k)); y.push_back(m_means[k] * f); }
		qtfigure::scatter *s = make_curve(x, y, false, false, m_means_intensity ? "mean intensity <I>" : "image DC term");
		s->set_marker_type(qtfigure::MARKER_NONE);
		m_means_fig->plot(s);
	}
	m_means_fig->get_axes().xlabel = "image (index in the run)";
	m_means_fig->get_axes().ylabel = m_means_intensity ? "mean intensity <I> (grey levels)"
	                                                   : "image DC term = sqrt(Npix) <I> / 65536 (proportional to the mean)";
	m_means_fig->get_axes().title = (m_set.base + "_average.vet").toStdString();
	m_means_fig->refresh();
	m_means_fig->reset_view();
	m_means_fig->refresh();
	if (m_means.empty()) m_means_info->setText("no image means (flg_write_images_average 0)");
	else m_means_info->setText(m_npix > 0 ? QString("Npix = %1 (image_size of the log)").arg(m_npix)
	                                      : QString("image size unknown (no log): values shown as stored"));
}

void results_view::fill_tables()
{
	m_tseq_table->setRowCount((int)(m_tseq.size()));
	for (int k = 0; k < (int)(m_tseq.size()); ++k)
	{
		const dmf::time_sequence_entry &e = m_tseq[(size_t)(k)];
		m_tseq_table->setItem(k, 0, new QTableWidgetItem(QString::number(e.index)));
		m_tseq_table->setItem(k, 1, new QTableWidgetItem(e.valid < 0 ? QString("-") : QString::number(e.valid)));
		m_tseq_table->setItem(k, 2, new QTableWidgetItem(qs(e.image_file)));
	}
	m_tseq_table->resizeColumnToContents(0);
	m_tseq_table->resizeColumnToContents(1);
	m_log_table->setRowCount((int)(m_log.size()));
	for (int k = 0; k < (int)(m_log.size()); ++k)
	{
		const dmf::log_entry &e = m_log[(size_t)(k)];
		QStringList v;
		for (const std::string &s : e.values) v << qs(s);
		m_log_table->setItem(k, 0, new QTableWidgetItem(qs(e.key)));
		m_log_table->setItem(k, 1, new QTableWidgetItem(v.join("    ")));
	}
	m_log_table->resizeColumnToContents(0);
}

void results_view::show_spectrum(int index)
{
	if (m_set.spectra.isEmpty()) return;
	m_spec_fig->player()->set_frame((unsigned int)(std::max(0, std::min((int)(m_set.spectra.size()) - 1, index))));
}

void results_view::set_spectrum_log(bool on)
{
	m_spec_log = on;
	if (m_spec_log_box->isChecked() != on)
	{
		m_spec_log_box->blockSignals(true);
		m_spec_log_box->setChecked(on);
		m_spec_log_box->blockSignals(false);
	}
	if (!m_set.spectra.isEmpty()) m_spec_fig->player()->set_frame(m_spec_fig->player()->frame());
}

bool results_view::eventFilter(QObject *obj, QEvent *ev)
{
	if (ev->type() == QEvent::MouseButtonDblClick)
	{
		QMouseEvent *me = static_cast<QMouseEvent *>(ev);
		if (me->button() == Qt::LeftButton)
		{
			double x, y;
			if (obj == m_vs_q->plot_widget())
			{
				m_vs_q->widget_to_data(me->position(), x, y);
				toggle_q_near(x);
				return true;
			}
			if (obj == m_vs_lag->plot_widget())
			{
				m_vs_lag->widget_to_data(me->position(), x, y);
				toggle_lag_near(x);
				return true;
			}
		}
	}
	return QWidget::eventFilter(obj, ev);
}

} // namespace dmgui
