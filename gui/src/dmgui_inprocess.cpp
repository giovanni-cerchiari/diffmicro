/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
See dmgui_inprocess.h.
*/
#include "dmgui_inprocess.h"

#include "diffmicro_engine.h"
#include "diffmicro_live.h"
#include "qtfigure.h"
#include "qcustomplot.h"

#include <QCheckBox>
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QGridLayout>
#include <QGroupBox>
#include <QLabel>
#include <QPointer>
#include <QShortcut>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>

// version string of the computation (diffmicro_progress.h, part of diffmicro_core)
const char* diffmicro_version();

namespace dmgui {

bool inprocess_available() { return true; }
QString inprocess_version() { return QString::fromUtf8(diffmicro_version()); }

//============================================================================================================
// inprocess_backend

inprocess_backend::inprocess_backend(live_view *live, QObject *parent) : run_backend(parent), m_live(live) {}

inprocess_backend::~inprocess_backend()
{
	if (m_thread)
	{
		// the GUI is closing (or the backend is replaced) during a run: stop it and wait (the run ends at its next safe
		// point; its signals to this object are dropped once it is destroyed)
		if (m_engine) m_engine->request_stop();
		m_thread->wait();
		delete m_thread;
		m_thread = nullptr;
	}
}

qint64 inprocess_backend::process_id() const { return QCoreApplication::applicationPid(); }

bool inprocess_backend::start(const run_request &req)
{
	if (m_running) return false;
	// the arguments of the program: options, then the configuration file
	bool check = false, progress = false;
	dm::field_overrides overrides;
	QString config;
	for (int i = 0; i < req.arguments.size(); ++i)
	{
		const QString &a = req.arguments[i];
		if (a == "--check") check = true;
		else if (a == "--progress") progress = true;
		else if (a == "--no-wait") {}
		else if (a == "--set" && i + 1 < req.arguments.size())
		{
			const QString kv = req.arguments[++i];
			const int eq = kv.indexOf('=');
			if (eq > 0) overrides.push_back(std::make_pair(kv.left(eq).toStdString(), kv.mid(eq + 1).toStdString()));
		}
		else config = a;
	}
	if (config.isEmpty()) return false;
	if (m_thread) { m_thread->wait(); delete m_thread; m_thread = nullptr; }
	m_engine.reset(new dm::engine);
	m_running = true;
	if (m_live && !check) m_live->begin_run();

	dm::engine *e = m_engine.get();
	QPointer<inprocess_backend> self(this);
	dm::run_callbacks cb;
	cb.text = [this](const std::string &line, bool is_stderr) {
		const QString l = QString::fromStdString(line);
		QMetaObject::invokeMethod(this, [this, l, is_stderr]() { emit output_line(l, is_stderr); }, Qt::QueuedConnection);
	};
	e->set_callbacks(cb);
	dm::run_options opt;
	opt.progress_lines = progress;
	opt.live = (m_live && !check) ? m_live->observer() : nullptr;
	e->set_options(opt);
	const QString wd = req.working_dir;
	const std::string cfg = config.toStdString();
	m_thread = QThread::create([this, e, wd, cfg, overrides, check]() {
		// relative paths of the configuration are relative to its folder, as for the program started in that folder
		const QString old_dir = QDir::currentPath();
		if (!wd.isEmpty()) QDir::setCurrent(wd);
		int code;
		if (e->configure_file(cfg, overrides))
			code = check ? (e->check() ? 0 : 1) : e->run();
		else
			code = check ? 1 : e->run(); // run() reports the invalid configuration (@error, @done invalid), code 1
		if (!wd.isEmpty()) QDir::setCurrent(old_dir);
		QMetaObject::invokeMethod(this, [this, code, check]() {
			m_running = false;
			if (m_live && !check) m_live->end_run(code);
			emit finished(code, true);
		}, Qt::QueuedConnection);
	});
	m_thread->setObjectName("diffmicro run");
	QMetaObject::invokeMethod(this, [this]() { emit started(); }, Qt::QueuedConnection);
	m_thread->start();
	return true;
}

void inprocess_backend::request_stop()
{
	if (m_running && m_engine) m_engine->request_stop();
}

void inprocess_backend::kill()
{
	// a computation in this process cannot be killed: the stop flag stays set, the run ends at its next safe point
}

bool inprocess_backend::wait(int timeout_ms)
{
	QElapsedTimer t;
	t.start();
	while (m_running && t.elapsed() < timeout_ms)
	{
		QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
		QThread::msleep(5);
	}
	QCoreApplication::processEvents();
	return !m_running;
}

//============================================================================================================
// live_view

/*!Data of one run, shared by the worker (writes) and the GUI thread (figures bound to the curve arrays).*/
struct live_view::run_data
{
	std::mutex mu; // geometry and the "last" copies
	std::uint64_t dimx = 0, dimy = 0, n = 0, dimr = 0, nlut = 0;
	bool fifo = false;
	std::vector<unsigned int> lut;
	// curves bound to the figures: allocated once (geometry), then only their values change (worker), read at redraw (GUI)
	std::vector<double> azh_x, azh_y, mean_x, mean_y, cnt_x, cnt_y;
	// last values, for the status line and the tests
	std::vector<double> last_azh, last_pw, means;
	std::uint64_t azh_lag = 0, pw_lag = 0;
	std::atomic<std::uint64_t> image_index{ 0 }, azh_lag_now{ 0 }, pw_lag_now{ 0 };
	std::atomic<unsigned int> img_w{ 0 }, img_h{ 0 };
	std::atomic<int> c_geometry{ 0 }, c_image{ 0 }, c_exec{ 0 }, c_pw{ 0 }, c_azh{ 0 }, c_cnt{ 0 }, c_means{ 0 };
};

/*!The receiver of the engine's hooks, in the worker thread. Uses only the thread-safe paths of qtfigure.*/
class live_view::observer_impl : public dm::live_observer
{
public:
	explicit observer_impl(live_view *v) : m_view(v) {}
	std::shared_ptr<run_data> d; // set by begin_run (GUI thread) before the worker starts

	void geometry(std::uint64_t dimx, std::uint64_t dimy, std::uint64_t nimages, std::uint64_t dimr, bool fifo,
		std::uint64_t nlut, const unsigned int *lut) override
	{
		std::shared_ptr<run_data> r = d;
		{
			std::lock_guard<std::mutex> lk(r->mu);
			r->dimx = dimx; r->dimy = dimy; r->n = nimages; r->dimr = dimr; r->fifo = fifo; r->nlut = nlut;
			r->lut.assign(lut, lut + nlut);
			r->azh_x.resize(dimr); r->azh_y.assign(dimr, std::numeric_limits<double>::quiet_NaN());
			for (std::uint64_t i = 0; i < dimr; ++i) r->azh_x[i] = (double)(i);
			r->mean_x.resize(nimages); r->mean_y.assign(nimages, std::numeric_limits<double>::quiet_NaN());
			r->cnt_x.resize(nimages); r->cnt_y.assign(nimages, std::numeric_limits<double>::quiet_NaN());
			for (std::uint64_t i = 0; i < nimages; ++i) r->mean_x[i] = r->cnt_x[i] = (double)(i);
		}
		++r->c_geometry;
		live_view *v = m_view;
		QMetaObject::invokeMethod(v, [v, r]() { if (v->m_run == r) v->setup_geometry(); }, Qt::QueuedConnection);
	}

	void image(std::uint64_t index, const std::uint16_t *px) override
	{
		std::shared_ptr<run_data> r = d;
		const std::uint64_t w = r->dimx, h = r->dimy;
		const std::uint64_t k = std::max<std::uint64_t>(1, (std::max(w, h) + max_side - 1) / max_side);
		const unsigned int ow = (unsigned int)((w + k - 1) / k), oh = (unsigned int)((h + k - 1) / k);
		std::vector<double> v((size_t)(ow) * oh);
		for (unsigned int j = 0; j < oh; ++j)
			for (unsigned int i = 0; i < ow; ++i)
				v[(size_t)(j) * ow + i] = (double)(px[(j * k) * w + i * k]);
		r->img_w = ow;
		r->img_h = oh;
		r->image_index = index;
		++r->c_image;
		fig(0)->post_image(ow, oh, std::move(v));
	}

	void execution_map(std::uint64_t n, const unsigned char *map) override
	{
		std::shared_ptr<run_data> r = d;
		// at most 512 x 512: maximum over blocks of k x k pairs
		const std::uint64_t k = std::max<std::uint64_t>(1, (n + 511) / 512);
		const unsigned int m = (unsigned int)((n + k - 1) / k);
		std::vector<double> v((size_t)(m) * m, 0.);
		for (std::uint64_t j = 0; j < n; ++j)
			for (std::uint64_t i = 0; i < n; ++i)
			{
				double &o = v[(size_t)(j / k) * m + (size_t)(i / k)];
				o = std::max(o, (double)(map[j * n + i]));
			}
		++r->c_exec;
		fig(2)->post_image(m, m, std::move(v));
	}

	void power_spectrum(std::uint64_t lag, const double *pw) override
	{
		std::shared_ptr<run_data> r = d;
		const std::uint64_t w = r->dimx, h = r->dimy / 2;
		{
			std::lock_guard<std::mutex> lk(r->mu);
			r->last_pw.assign(pw, pw + r->nlut);
			r->pw_lag = lag;
		}
		// half-plane spectrum, natural log of the positive values (as the GRAPH_MODE window); the wavevectors that are
		// not stored (beyond frequency_max) and non-positive values get the lowest value; decimated if large
		double lo = std::numeric_limits<double>::infinity();
		for (std::uint64_t i = 0; i < r->nlut; ++i) if (pw[i] > 0) lo = std::min(lo, std::log(pw[i]));
		if (!std::isfinite(lo)) lo = 0.;
		std::vector<double> full(w * h, lo);
		for (std::uint64_t i = 0; i < r->nlut; ++i) full[r->lut[i]] = (pw[i] > 0) ? std::log(pw[i]) : lo;
		const std::uint64_t k = std::max<std::uint64_t>(1, (std::max(w, h) + max_side - 1) / max_side);
		unsigned int ow = (unsigned int)(w), oh = (unsigned int)(h);
		if (k > 1)
		{
			ow = (unsigned int)((w + k - 1) / k); oh = (unsigned int)((h + k - 1) / k);
			std::vector<double> s((size_t)(ow) * oh);
			for (unsigned int j = 0; j < oh; ++j) for (unsigned int i = 0; i < ow; ++i) s[(size_t)(j) * ow + i] = full[(j * k) * w + i * k];
			full.swap(s);
		}
		r->pw_lag_now = lag;
		++r->c_pw;
		fig(4)->post_image(ow, oh, std::move(full));
	}

	void azimuthal_average(std::uint64_t lag, const double *azh, std::uint64_t) override
	{
		std::shared_ptr<run_data> r = d;
		{
			std::lock_guard<std::mutex> lk(r->mu);
			r->last_azh.assign(azh, azh + r->dimr);
			r->azh_lag = lag;
		}
		std::copy(azh, azh + r->dimr, r->azh_y.begin());
		r->azh_lag_now = lag;
		++r->c_azh;
		fig(5)->notify_data_updated();
	}

	void average_counter(std::uint64_t n, const unsigned int *counter) override
	{
		std::shared_ptr<run_data> r = d;
		for (std::uint64_t i = 0; i < n && i < r->cnt_y.size(); ++i) r->cnt_y[i] = (double)(counter[i]);
		++r->c_cnt;
		fig(6)->notify_data_updated();
	}

	void image_means(std::uint64_t n, const double *means) override
	{
		std::shared_ptr<run_data> r = d;
		{
			std::lock_guard<std::mutex> lk(r->mu);
			r->means.assign(means, means + n);
		}
		for (std::uint64_t i = 0; i < n && i < r->mean_y.size(); ++i) r->mean_y[i] = means[i];
		++r->c_means;
		fig(7)->notify_data_updated();
	}

private:
	qtfigure::figure *fig(int k) const { return m_view->m_figs[k]; }
	live_view *m_view;
};

live_view::live_view(QWidget *parent) : QWidget(parent), m_observer(new observer_impl(this))
{
	QVBoxLayout *lay = new QVBoxLayout(this);
	QHBoxLayout *top = new QHBoxLayout;
	m_status = new QLabel("no run in this program yet: choose \"in this program (live views)\" on the Run page and run", this);
	m_status->setWordWrap(true);
	m_pause = new QCheckBox("Pause (F2)", this);
	m_pause->setToolTip("pause all the live views: the updates wait and are applied when the pause ends (the run goes on)");
	top->addWidget(m_status, 1);
	top->addWidget(m_pause);
	lay->addLayout(top);
	QGridLayout *grid = new QGridLayout;
	lay->addLayout(grid, 1);
	m_names = { "image", "histogram", "execution map", "radial lut", "power spectrum", "azimuthal average", "average counter", "image means" };
	const char *titles[] = { "current image", "histogram of the current image", "execution map (FIFO)", "radial look-up table",
		"power spectrum (log)", "azimuthal average", "number of averages per lag", "image means (DC)" };
	for (int k = 0; k < m_names.size(); ++k)
	{
		QGroupBox *box = new QGroupBox(titles[k], this);
		QVBoxLayout *bl = new QVBoxLayout(box);
		bl->setContentsMargins(2, 2, 2, 2);
		qtfigure::figure *f = new qtfigure::figure(("live " + m_names[k]).toStdString(), k, box);
		f->show_side_panel(false);
		bl->addWidget(f);
		grid->addWidget(box, k / 4, k % 4);
		m_figs << f;
		m_boxes << box;
	}
	for (int k : { 1, 5, 6, 7 }) m_figs[k]->set_mouse_mode(qtfigure::MOUSE_PLOT);
	m_figs[0]->set_colormap(qtfigure::COLORMAP_GREY);
	m_figs[2]->set_colormap(qtfigure::COLORMAP_VIRIDIS);
	m_figs[3]->set_colormap(qtfigure::COLORMAP_JET);
	m_figs[4]->set_colormap(qtfigure::COLORMAP_JET);
	// spectra span many decades (near zero at small q for short lags): colour range from the 1 % / 99.5 % percentiles
	m_figs[4]->set_scale_mode(qtfigure::SCALE_PERCENTILE);
	m_figs[4]->set_percentiles(1.0, 99.5);
	m_figs[1]->get_axes().xlabel = "pixel value";
	m_figs[1]->get_axes().ylabel = "pixels";
	m_figs[5]->get_axes().xlabel = "q bin (radial index)";
	m_figs[5]->get_axes().ylabel = "d(q, lag)";
	m_figs[6]->get_axes().xlabel = "lag";
	m_figs[6]->get_axes().ylabel = "averages";
	m_figs[7]->get_axes().xlabel = "image";
	m_figs[7]->get_axes().ylabel = "DC term = sqrt(Npix) <I> / 65536";
	m_figs[5]->set_log_y(true);
	connect(m_figs[0], &qtfigure::figure::data_refreshed, this, [this]() { update_histogram(); });
	// the curves are re-read at every redraw: their axes follow the data (live view; F2 pauses to zoom)
	for (int k : { 5, 6, 7 })
		connect(m_figs[k], &qtfigure::figure::data_refreshed, this, [this, k]() { fit_curve(k); });
	connect(m_pause, &QCheckBox::toggled, this, [this](bool on) { set_paused(on); });
	QShortcut *f2 = new QShortcut(QKeySequence(Qt::Key_F2), this);
	f2->setContext(Qt::WidgetWithChildrenShortcut);
	connect(f2, &QShortcut::activated, this, [this]() { m_pause->toggle(); });
	m_timer = new QTimer(this);
	m_timer->setInterval(250);
	connect(m_timer, &QTimer::timeout, this, [this]() { update_status(); });
}

live_view::~live_view() {}

dm::live_observer *live_view::observer() { return m_observer.get(); }

void live_view::begin_run()
{
	m_run = std::make_shared<run_data>();
	m_observer->d = m_run;
	m_running = true;
	m_last_code = -1;
	for (int k : { 1, 5, 6, 7 }) { m_figs[k]->clear_plots(); m_figs[k]->refresh(); }
	m_boxes[2]->setVisible(true);
	m_timer->start();
	update_status();
}

void live_view::end_run(int exit_code)
{
	m_running = false;
	m_last_code = exit_code;
	m_timer->stop();
	update_status();
}

void live_view::setup_geometry()
{
	std::shared_ptr<run_data> r = m_run;
	if (!r) return;
	std::vector<double> lutimg;
	std::uint64_t w, h;
	{
		std::lock_guard<std::mutex> lk(r->mu);
		w = r->dimx;
		h = r->dimy / 2;
		lutimg.assign(w * h, -1.);
		for (std::uint64_t i = 0; i < r->nlut; ++i) lutimg[r->lut[i]] = (double)(i);
	}
	m_figs[3]->post_image((unsigned int)(w), (unsigned int)(h), std::move(lutimg));
	m_boxes[2]->setVisible(r->fifo);
	auto curve = [](qtfigure::figure *f, const std::vector<double> &x, const std::vector<double> &y, const char *label) {
		f->clear_plots();
		qtfigure::scatter s;
		s.dimpoint = (unsigned int)(x.size());
		s.x = x.data();
		s.y = y.data();
		s.marker_size = 2;
		s.label = label;
		f->plot(s);
		f->notify_data_updated();
	};
	curve(m_figs[5], r->azh_x, r->azh_y, "azimuthal average");
	curve(m_figs[6], r->cnt_x, r->cnt_y, "averages");
	curve(m_figs[7], r->mean_x, r->mean_y, "image means");
}

void live_view::fit_curve(int k)
{
	std::shared_ptr<run_data> r = m_run;
	if (!r) return;
	const std::vector<double> *x = nullptr, *y = nullptr;
	if (k == 5) { x = &r->azh_x; y = &r->azh_y; }
	else if (k == 6) { x = &r->cnt_x; y = &r->cnt_y; }
	else if (k == 7) { x = &r->mean_x; y = &r->mean_y; }
	if (!x || x->empty() || m_figs[k]->scatters().empty()) return;
	// the azimuthal average without the radial bin 0 (DC: zero, off a log axis anyway)
	const size_t first = (k == 5 && x->size() > 1) ? 1 : 0;
	m_figs[k]->adapt_plot_area_to_function((unsigned int)(x->size() - first), x->data() + first, y->data() + first);
	m_figs[k]->plot_widget()->replot(QCustomPlot::rpQueuedReplot);
}

void live_view::update_histogram()
{
	qtfigure::figure *img = m_figs[0];
	qtfigure::figure *hist = m_figs[1];
	if (hist->paused() || !m_run) return;
	const double *p = img->image(0);
	const std::uint64_t n = (std::uint64_t)(m_run->img_w.load()) * m_run->img_h.load();
	if (!p || n == 0) return;
	// unit-width bins from 0 to the maximum, as the GRAPH_MODE window
	double mx = 0;
	for (std::uint64_t i = 0; i < n; ++i) mx = std::max(mx, p[i]);
	const size_t nb = (size_t)(mx) + 1;
	std::vector<double> x(nb), y(nb, 0.);
	for (size_t i = 0; i < nb; ++i) x[i] = (double)(i);
	for (std::uint64_t i = 0; i < n; ++i) y[(size_t)(p[i])] += 1.;
	hist->clear_plots();
	qtfigure::scatter s;
	s.set_data(std::move(x), std::move(y));
	s.set_marker_type(qtfigure::MARKER_NONE);
	s.line_thickness = 1;
	hist->plot(s);
	hist->show();
	const qtfigure::scatter &sh = *hist->scatters().back();
	hist->adapt_plot_area_to_function((unsigned int)(sh.xdata.size()), sh.xdata.data(), sh.ydata.data());
	hist->plot_widget()->replot(QCustomPlot::rpQueuedReplot);
}

void live_view::set_paused(bool on)
{
	for (qtfigure::figure *f : m_figs) f->set_paused(on);
	if (m_pause->isChecked() != on) m_pause->setChecked(on);
	update_status();
}

bool live_view::paused() const { return m_pause->isChecked(); }

live_view::counts live_view::received() const
{
	counts c;
	if (!m_run) return c;
	c.geometry = m_run->c_geometry; c.image = m_run->c_image; c.execution_map = m_run->c_exec; c.power_spectrum = m_run->c_pw;
	c.azimuthal_average = m_run->c_azh; c.average_counter = m_run->c_cnt; c.image_means = m_run->c_means;
	return c;
}

unsigned long long live_view::redraws(const QString &view) const
{
	const int k = m_names.indexOf(view);
	return (k < 0) ? 0 : m_figs[k]->refresh_count();
}

std::vector<double> live_view::last_azimuthal(quint64 &lag) const
{
	lag = 0;
	if (!m_run) return {};
	std::lock_guard<std::mutex> lk(m_run->mu);
	lag = m_run->azh_lag;
	return m_run->last_azh;
}

std::vector<double> live_view::last_means() const
{
	if (!m_run) return {};
	std::lock_guard<std::mutex> lk(m_run->mu);
	return m_run->means;
}

std::vector<double> live_view::last_spectrum(quint64 &lag) const
{
	lag = 0;
	if (!m_run) return {};
	std::lock_guard<std::mutex> lk(m_run->mu);
	lag = m_run->pw_lag;
	return m_run->last_pw;
}

quint64 live_view::last_image_index() const { return m_run ? m_run->image_index.load() : 0; }

qtfigure::figure *live_view::figure_of(const QString &view) const
{
	const int k = m_names.indexOf(view);
	return (k < 0) ? nullptr : m_figs[k];
}

QStringList live_view::views() const { return m_names; }

QString live_view::status_text() const { return m_status->text(); }

void live_view::update_status()
{
	if (!m_run) return;
	const counts c = received();
	const std::uint64_t n = m_run->n;
	QString s = m_running ? QString("run in progress") : QString("run ended (exit code %1)").arg(m_last_code);
	if (c.geometry)
		s += QString(" - %1 images of %2 x %3, %4").arg(n).arg(m_run->dimx).arg(m_run->dimy).arg(m_run->fifo ? "FIFO" : "time correlation");
	s += QString(" - updates: images %1, spectra %2, azimuthal %3%4").arg(c.image).arg(c.power_spectrum).arg(c.azimuthal_average)
		.arg(m_run->fifo ? QString(", execution map %1").arg(c.execution_map) : QString());
	if (paused()) s += " - PAUSED (F2)";
	m_status->setText(s);
	m_boxes[0]->setTitle(c.image ? QString("current image (%1)").arg(m_run->image_index.load()) : QString("current image"));
	m_boxes[4]->setTitle(c.power_spectrum ? QString("power spectrum, lag %1 (log)").arg(m_run->pw_lag_now.load()) : QString("power spectrum (log)"));
	m_boxes[5]->setTitle(c.azimuthal_average ? QString("azimuthal average, lag %1").arg(m_run->azh_lag_now.load()) : QString("azimuthal average"));
}

} // namespace dmgui
