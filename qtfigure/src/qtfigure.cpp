/*
This file is part of qtfigure (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "qtfigure.h"

#include <QApplication>
#include <QEventLoop>
#include <QGridLayout>
#include <QGuiApplication>
#include <QPointer>
#include <QScreen>
#include <QTimer>

#include <algorithm>
#include <cstdio>
#include <memory>

namespace qtfigure {

class figure_grid_window : public QWidget
{
public:
	figure_grid_window() { setWindowTitle("figures"); }
};

namespace {

struct registry
{
	std::vector<QPointer<figure>> figures;
	std::vector<QPointer<QWidget>> grids;
	QPointer<figure> active;
	int last_key = -1;
	bool own_app = false;
	std::unique_ptr<QApplication> app;
	int argc = 1;
	char arg0[16] = "qtfigure";
	char *argv[2] = { arg0, nullptr };
};

registry &reg()
{
	static registry r;
	return r;
}

void prune()
{
	auto &f = reg().figures;
	f.erase(std::remove_if(f.begin(), f.end(), [](const QPointer<figure> &p) { return p.isNull(); }), f.end());
	auto &g = reg().grids;
	g.erase(std::remove_if(g.begin(), g.end(), [](const QPointer<QWidget> &p) { return p.isNull(); }), g.end());
}

int first_free_id()
{
	int id = 0;
	while (nullptr != find_figure(id)) ++id;
	return id;
}

int key_code(int qt_key)
{
	switch (qt_key)
	{
	case Qt::Key_Escape: return 27;
	case Qt::Key_Return:
	case Qt::Key_Enter: return 13;
	case Qt::Key_Backspace: return 8;
	default: return (qt_key >= 32 && qt_key < 127) ? qt_key : qt_key;
	}
}

figure *make_figure(const std::string &name, int id, QWidget *parent)
{
	if (!QApplication::instance())
	{
		std::fprintf(stderr, "qtfigure: no QApplication (create one, or call init_figure_environment())\n");
		return nullptr;
	}
	figure *f = new figure(name, id, parent);
	QObject::connect(f, &figure::activated, [](figure *x) { reg().active = x; });
	QObject::connect(f, &figure::key_pressed, [](int k) { reg().last_key = key_code(k); });
	reg().figures.emplace_back(f);
	reg().active = f;
	return f;
}

} // namespace

figure *find_figure(int id)
{
	prune();
	for (auto &p : reg().figures) if (p && p->id() == id) return p.data();
	return nullptr;
}

figure *find_figure(const std::string &name)
{
	prune();
	for (auto &p : reg().figures) if (p && p->name() == name) return p.data();
	return nullptr;
}

figure &figure_by_name(const std::string &name)
{
	figure *f = find_figure(name);
	if (f) return *f;
	f = make_figure(name, first_free_id(), nullptr);
	if (!f) std::abort();
	return *f;
}

figure &open_figure(int id)
{
	figure *f = find_figure(id);
	if (f) return *f;
	int nid = first_free_id();
	f = make_figure("figure" + std::to_string(nid), nid, nullptr);
	if (!f) std::abort();
	return *f;
}

figure &new_figure(unsigned int dimx, unsigned int dimy, const double *img)
{
	figure &f = open_figure(-1);
	QScreen *s = QGuiApplication::primaryScreen();
	unsigned int side = s ? (unsigned int)(s->availableGeometry().width() / 3) : 600;
	unsigned int sidey = dimx ? (side * dimy) / dimx : side;
	f.create_display_window(side, std::max(100u, sidey));
	f.bind(dimx, dimy, img);
	f.setscale(1, 1);
	f.show();
	return f;
}

figure &new_figure(unsigned int dimx, unsigned int dimy, unsigned int dim_channel, const double *const *images)
{
	if (0 == dim_channel || 3 < dim_channel)
	{
		if (figure *a = active_figure()) return *a;
		return open_figure(-1);
	}
	figure &f = new_figure(dimx, dimy, images[0]);
	for (unsigned int c = 1; c < dim_channel; ++c) f.bind(dimx, dimy, images[c], c);
	f.show();
	return f;
}

figure &plot(int id_figure, scatter *s)
{
	figure &f = open_figure(id_figure);
	f.plot(s);
	f.show();
	reg().active = &f;
	return f;
}

figure &plot(int id_figure, barplot *b)
{
	figure &f = open_figure(id_figure);
	f.plot(b);
	f.show();
	reg().active = &f;
	return f;
}

figure &plot(figure *f, scatter *s) { return plot(f ? f->id() : -1, s); }
figure &plot(figure *f, barplot *b) { return plot(f ? f->id() : -1, b); }

void adapt_plot_area_to_function(figure &f, unsigned int dimpoint, const double *x, const double *y)
{
	f.adapt_plot_area_to_function(dimpoint, x, y);
}

axes *get_axes(int id_figure)
{
	figure *f = find_figure(id_figure);
	return f ? &f->get_axes() : nullptr;
}

axes *get_axes(figure *f)
{
	return f ? &f->get_axes() : nullptr;
}

QWidget *figure_grid(unsigned int n_figure, std::list<int> &id_figure)
{
	id_figure.clear();
	if (0 == n_figure || !QApplication::instance()) return nullptr;
	QRect avail(0, 0, 1600, 900);
	if (QScreen *s = QGuiApplication::primaryScreen()) avail = s->availableGeometry();
	unsigned int w = (unsigned int)(avail.width() * 0.95), h = (unsigned int)(avail.height() * 0.9);
	unsigned int cols, rows;
	grid_shape(n_figure, w, h, cols, rows);
	figure_grid_window *win = new figure_grid_window;
	QGridLayout *lay = new QGridLayout(win);
	lay->setContentsMargins(2, 2, 2, 2);
	lay->setSpacing(2);
	unsigned int k = 0;
	for (unsigned int j = 0; j < rows && k < n_figure; ++j)
		for (unsigned int i = 0; i < cols && k < n_figure; ++i, ++k)
		{
			int nid = first_free_id();
			figure *f = make_figure("figure" + std::to_string(nid), nid, win);
			f->show_side_panel(false);
			lay->addWidget(f, (int)(j), (int)(i));
			id_figure.push_back(nid);
		}
	win->resize((int)(w), (int)(h));
	reg().grids.emplace_back(win);
	win->show();
	return win;
}

void delete_figure(int id)
{
	figure *f = find_figure(id);
	if (!f) return;
	QWidget *parent = f->parentWidget();
	delete f;
	prune();
	if (reg().active.isNull())
		reg().active = reg().figures.empty() ? nullptr : reg().figures.front().data();
	// a grid window without figures left is deleted
	if (parent)
	{
		for (auto &g : reg().grids)
			if (g.data() == parent && parent->findChildren<figure *>().isEmpty()) { delete parent; break; }
		prune();
	}
}

void delete_figures()
{
	prune();
	while (!reg().figures.empty())
	{
		figure *f = reg().figures.front().data();
		if (f) delete_figure(f->id());
		prune();
	}
	for (auto &g : reg().grids) if (g) delete g.data();
	prune();
}

std::vector<figure *> figure_list()
{
	prune();
	std::vector<figure *> v;
	for (auto &p : reg().figures) v.push_back(p.data());
	return v;
}

figure *active_figure()
{
	return reg().active.data();
}

void set_active_figure(figure *f)
{
	reg().active = f;
}

figure &volume_movie(unsigned int dimx, unsigned int dimy, unsigned int dimz, unsigned int n_channels, const double *const *vol, int frame_time_step_ms)
{
	figure &f = new_figure(dimx, dimy, n_channels, vol);
	f.set_colormap(COLORMAP_JET);
	frame_player *p = f.player();
	p->set_stack(dimx, dimy, dimz, n_channels, vol);
	p->set_frame_rate(frame_time_step_ms > 0 ? 1000.0 / frame_time_step_ms : 10.0);
	p->play();
	f.show();
	return f;
}

bool init_figure_environment()
{
	if (QApplication::instance()) return true;
	registry &r = reg();
	r.app.reset(new QApplication(r.argc, r.argv));
	r.own_app = true;
	return nullptr != QApplication::instance();
}

void close_figure_environment()
{
	delete_figures();
	registry &r = reg();
	if (r.own_app)
	{
		r.app.reset();
		r.own_app = false;
	}
}

bool figure_environment_ready()
{
	return nullptr != QApplication::instance();
}

int refresh_idle(int key) { return key; }
int refresh_exit(int) { return 27; }
int (*refresh)(int key) = refresh_idle;

void waitkeyboard(int delay_ms)
{
	if (!QApplication::instance()) return;
	int key = 0;
	while (27 != key)
	{
		if (figure_list().empty()) return;
		reg().last_key = -1;
		QEventLoop loop;
		QTimer timer;
		timer.setSingleShot(true);
		QObject::connect(&timer, &QTimer::timeout, &loop, &QEventLoop::quit);
		std::vector<QMetaObject::Connection> conns;
		for (figure *f : figure_list())
			conns.push_back(QObject::connect(f, &figure::key_pressed, &loop, &QEventLoop::quit, Qt::QueuedConnection));
		if (delay_ms > 0) timer.start(delay_ms);
		else
		{
			// wait for a key; give up when no figure is visible
			bool any = false;
			for (figure *f : figure_list()) if (f->isVisible()) any = true;
			if (!any) return;
			QTimer *poll = new QTimer(&loop);
			QObject::connect(poll, &QTimer::timeout, &loop, [&loop]() {
				bool vis = false;
				for (figure *f : figure_list()) if (f->isVisible()) vis = true;
				if (!vis) loop.quit();
			});
			poll->start(200);
		}
		loop.exec();
		for (auto &c : conns) QObject::disconnect(c);
		key = refresh ? refresh(reg().last_key) : 27;
		if (0 == delay_ms)
		{
			bool vis = false;
			for (figure *f : figure_list()) if (f->isVisible()) vis = true;
			if (!vis) return;
		}
	}
}

} // namespace qtfigure
