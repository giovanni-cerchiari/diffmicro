/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_main_window.h"
#include "dmgui_config.h"
#include "dmgui_images.h"
#include "dmgui_results.h"
#include "dmgui_run.h"

#include "qtfigure.h"

#include <QAction>
#include <QApplication>
#include <QCloseEvent>
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QRegularExpression>
#include <QSettings>
#include <QStatusBar>
#include <QTabWidget>
#include <QThread>

namespace dmgui {

static const int MAX_RECENT = 10;

/*!1200 pixels wide, 256 colours: small files*/
static bool save_small_png(const QPixmap &p, const QString &file)
{
	return p.scaledToWidth(1200, Qt::SmoothTransformation).toImage().convertToFormat(QImage::Format_Indexed8, Qt::ThresholdDither).save(file);
}

main_window::main_window(QWidget *parent) : QMainWindow(parent)
{
	m_model = new config_model(this);
	m_tabs = new QTabWidget(this);
	m_form = new config_form(m_model, m_tabs);
	m_browser = new image_browser(m_tabs);
	m_run = new run_panel(m_model, m_form, m_tabs);
	m_results = new results_view(m_tabs);
	m_tabs->addTab(m_form, "Configuration");
	m_tabs->addTab(m_browser, "Images");
	m_tabs->addTab(m_run, "Run");
	m_tabs->addTab(m_results, "Results");
	setCentralWidget(m_tabs);
	m_status = new QLabel(this);
	statusBar()->addWidget(m_status, 1);

	// ---- menus
	QMenu *file = menuBar()->addMenu("&File");
	file->addAction("&New configuration", QKeySequence::New, this, [this]() { new_config(); });
	file->addAction("&Open configuration...", QKeySequence::Open, this, [this]() {
		const QString p = QFileDialog::getOpenFileName(this, "Open user.txt", m_model->base_folder(), "configuration (*.txt);;all files (*)");
		if (!p.isEmpty()) open_config(p);
	});
	m_recent_menu = file->addMenu("Open &recent");
	file->addAction("&Save", QKeySequence::Save, this, [this]() { save_config(); });
	file->addAction("Save &as...", QKeySequence::SaveAs, this, [this]() { save_config_as(); });
	file->addSeparator();
	file->addAction("Open results &folder...", this, [this]() {
		const QString d = QFileDialog::getExistingDirectory(this, "output folder of a run");
		if (!d.isEmpty()) open_results(d);
	});
	file->addSeparator();
	file->addAction("&Quit", QKeySequence::Quit, this, [this]() { close(); });
	QMenu *run = menuBar()->addMenu("&Run");
	m_act_check = run->addAction("&Check with diffmicro", this, [this]() { m_tabs->setCurrentIndex(PAGE_RUN); m_run->check(); });
	m_act_run = run->addAction("&Run", QKeySequence(Qt::Key_F5), this, [this]() { m_tabs->setCurrentIndex(PAGE_RUN); m_run->run(); });
	m_act_stop = run->addAction("&Stop", this, [this]() { m_run->stop(); });
	m_act_stop->setEnabled(false);
	QMenu *settings = menuBar()->addMenu("&Settings");
	settings->addAction("diffmicro &executable...", this, [this]() {
		const QString p = QFileDialog::getOpenFileName(this, "diffmicro executable", QFileInfo(m_run->diffmicro_path()).absolutePath());
		if (!p.isEmpty()) m_run->set_diffmicro_path(p);
	});
	settings->addAction("&Stop timeout...", this, [this]() {
		bool ok = false;
		const int s = QInputDialog::getInt(this, "Stop timeout", "seconds between SIGTERM and SIGKILL", m_run->controller()->stop_timeout() / 1000, 1, 3600, 1, &ok);
		if (ok) m_run->controller()->set_stop_timeout(s * 1000);
	});
	QMenu *help = menuBar()->addMenu("&Help");
	help->addAction("&About", this, [this]() {
		QMessageBox::about(this, "diffmicro-gui",
			"diffmicro-gui: configuration, image browser, runs and results of diffmicro.\n"
			"It runs the diffmicro program as a separate process (diffmicro --progress).\n"
			"GNU GPL v3 or later. Figures: qtfigure on QCustomPlot.");
	});

	// ---- connections
	connect(m_model, &config_model::dirty_changed, this, [this]() { update_title(); });
	connect(m_model, &config_model::path_changed, this, [this]() { update_title(); });
	connect(m_form, &config_form::validated, this, [this](const dmf::validation_result &r) {
		int ne = 0, nw = 0;
		for (const dmf::message &m : r.messages) (m.level == dmf::severity::error ? ne : nw)++;
		m_status->setText(QString("%1   |   %2").arg(m_model->has_file() ? m_model->path() : QString("untitled (not saved)"))
			.arg(r.ok ? (nw ? QString("valid, %1 warning(s)").arg(nw) : QString("valid")) : QString("invalid: %1 error(s)").arg(ne)));
		update_browser();
	});
	connect(m_browser, &image_browser::interval_edited, this, [this](int f, int l) {
		m_model->set_value("images_interval", QString("%1\t%2").arg(f).arg(l));
	});
	connect(m_run, &run_panel::results_ready, this, [this](const QString &folder, const QString &base) {
		open_results(folder, base);
		m_tabs->setCurrentIndex(PAGE_RESULTS);
	});
	connect(m_run, &run_panel::busy_changed, this, [this](bool busy) {
		m_act_run->setEnabled(!busy);
		m_act_check->setEnabled(!busy);
		m_act_stop->setEnabled(busy);
	});
	connect(m_run, &run_panel::diffmicro_path_changed, this, [](const QString &p) {
		QSettings().setValue("diffmicro_path", p);
	});

	load_settings();
	update_title();
	update_browser();
}

main_window::~main_window() {}

void main_window::load_settings()
{
	QSettings s;
	m_recent = s.value("recent_files").toStringList();
	const QString exe = s.value("diffmicro_path").toString();
	if (!exe.isEmpty() && QFileInfo(exe).isExecutable()) m_run->set_diffmicro_path(exe);
	if (s.contains("stop_timeout_ms")) m_run->controller()->set_stop_timeout(std::max(1000, s.value("stop_timeout_ms").toInt()));
	if (s.contains("open_results")) m_run->set_open_results_when_done(s.value("open_results").toBool());
	if (!restoreGeometry(s.value("window/geometry").toByteArray())) resize(1400, 900);
	restoreState(s.value("window/state").toByteArray());
	update_recent_menu();
}

void main_window::save_settings()
{
	QSettings s;
	s.setValue("recent_files", m_recent);
	s.setValue("diffmicro_path", m_run->diffmicro_path());
	s.setValue("stop_timeout_ms", m_run->controller()->stop_timeout());
	s.setValue("open_results", m_run->open_results_when_done());
	s.setValue("window/geometry", saveGeometry());
	s.setValue("window/state", saveState());
}

void main_window::update_title()
{
	setWindowTitle(QString("diffmicro-gui - %1[*]").arg(m_model->has_file() ? m_model->path() : QString("untitled")));
	setWindowModified(m_model->dirty());
}

void main_window::update_browser()
{
	const dmf::validation_result &r = m_form->last_result();
	QStringList files;
	for (const std::string &f : r.folder_files) files << QString::fromStdString(f);
	QVector<bool> valid;
	if (m_model->has("file_valid_images") && r.valid_image.size() == r.folder_files.size())
		for (bool v : r.valid_image) valid << v;
	int first = 0, last = 0;
	const QStringList iv = m_model->value("images_interval").split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
	if (iv.size() == 2) { first = iv[0].toInt(); last = iv[1].toInt(); }
	const QString path = m_model->value("path_images");
	QString text = files.isEmpty() ? ("path_images: " + (path.isEmpty() ? QString("(not set)") : path) + " - no image files")
	                               : QString("path_images: %1 - %2 image files (diffmicro's list and order)").arg(path).arg(files.size());
	m_browser->set_files(files, valid, first, last, text);
}

bool main_window::maybe_save()
{
	if (!m_model->dirty()) return true;
	if (!m_interactive) return true;
	const auto b = QMessageBox::question(this, "Unsaved changes", "The configuration " + m_model->display_name() + " has unsaved changes.",
		QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Save);
	if (b == QMessageBox::Cancel) return false;
	if (b == QMessageBox::Save) return save_config();
	return true;
}

void main_window::new_config()
{
	if (!maybe_save()) return;
	m_model->new_document();
	m_tabs->setCurrentIndex(PAGE_CONFIG);
}

bool main_window::open_config(const QString &path)
{
	if (!maybe_save()) return false;
	QString err;
	if (!m_model->open(path, err))
	{
		if (m_interactive) QMessageBox::warning(this, "Open", err);
		m_status->setText(err);
		m_recent.removeAll(QFileInfo(path).absoluteFilePath());
		update_recent_menu();
		return false;
	}
	add_recent(m_model->path());
	return true;
}

bool main_window::save_config()
{
	if (!m_model->has_file()) return save_config_as();
	QString err;
	if (!m_model->save(err))
	{
		if (m_interactive) QMessageBox::warning(this, "Save", err);
		m_status->setText(err);
		return false;
	}
	add_recent(m_model->path());
	return true;
}

bool main_window::save_config_as(const QString &path_in)
{
	QString path = path_in;
	if (path.isEmpty())
	{
		path = QFileDialog::getSaveFileName(this, "Save configuration as", m_model->has_file() ? m_model->path() : QDir(m_model->base_folder()).filePath("user.txt"),
			"configuration (*.txt);;all files (*)");
		if (path.isEmpty()) return false;
	}
	QString err;
	if (!m_model->save_as(path, err))
	{
		if (m_interactive) QMessageBox::warning(this, "Save", err);
		m_status->setText(err);
		return false;
	}
	add_recent(m_model->path());
	return true;
}

bool main_window::open_results(const QString &folder, const QString &base)
{
	const bool ok = m_results->open(folder, base);
	if (ok) QSettings().setValue("last_results_folder", folder);
	return ok;
}

void main_window::add_recent(const QString &path)
{
	m_recent.removeAll(path);
	m_recent.prepend(path);
	while (m_recent.size() > MAX_RECENT) m_recent.removeLast();
	QSettings().setValue("recent_files", m_recent);
	update_recent_menu();
}

void main_window::update_recent_menu()
{
	m_recent_menu->clear();
	for (const QString &p : m_recent)
		m_recent_menu->addAction(p, this, [this, p]() { open_config(p); });
	if (m_recent.isEmpty()) m_recent_menu->addAction("(none)")->setEnabled(false);
	else
	{
		m_recent_menu->addSeparator();
		m_recent_menu->addAction("Clear the list", this, [this]() { m_recent.clear(); QSettings().setValue("recent_files", m_recent); update_recent_menu(); });
	}
}

void main_window::closeEvent(QCloseEvent *ev)
{
	if (m_run->controller()->busy())
	{
		if (m_interactive && QMessageBox::question(this, "Run in progress", "A run is in progress. Stop it and quit?") != QMessageBox::Yes)
		{
			ev->ignore();
			return;
		}
		// the backend stops the process when it is deleted (SIGTERM, then SIGKILL)
	}
	if (!maybe_save()) { ev->ignore(); return; }
	save_settings();
	ev->accept();
}

QStringList main_window::save_screenshots(const QString &dir, const QString &prefix)
{
	QDir().mkpath(dir);
	QStringList files;
	static const char *names[] = { "configuration", "images", "run", "results" };
	const int old = m_tabs->currentIndex();
	for (int t = 0; t < m_tabs->count(); ++t)
	{
		m_tabs->setCurrentIndex(t);
		QElapsedTimer clock;
		clock.start();
		while (clock.elapsed() < 300) { QCoreApplication::processEvents(); QThread::msleep(20); }
		const QString file = QDir(dir).filePath(prefix + names[t] + ".png");
		if (save_small_png(grab(), file)) files << file;
		if (t == PAGE_RESULTS && !m_results->files().empty())
		{
			// the other pages of the results viewer
			static const char *sub[] = { "", "results_spectra", "results_means", "results_log" };
			QTabWidget *rt = m_results->tabs();
			const int old_sub = rt->currentIndex();
			for (int k = 1; k < rt->count() && k < 4; ++k)
			{
				rt->setCurrentIndex(k);
				clock.restart();
				while (clock.elapsed() < 300) { QCoreApplication::processEvents(); QThread::msleep(20); }
				const QString f2 = QDir(dir).filePath(prefix + sub[k] + ".png");
				if (save_small_png(grab(), f2)) files << f2;
			}
			rt->setCurrentIndex(old_sub);
		}
	}
	m_tabs->setCurrentIndex(old);
	return files;
}

} // namespace dmgui
