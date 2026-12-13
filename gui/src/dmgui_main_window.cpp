/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_main_window.h"
#ifdef DMGUI_WITH_INPROCESS
#include "dmgui_inprocess.h"
#endif
#include "dmgui_config.h"
#include "dmgui_images.h"
#include "dmgui_results.h"
#include "dmgui_run.h"
#include "dmgui_remote_ui.h"
#include "dmgui_ssh_backend.h"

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
#include <QLineEdit>
#include <QProcess>
#include <QTimer>
#include <QStandardPaths>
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
#ifdef DMGUI_WITH_INPROCESS
	// the computation in this program: live views of its runs (successor of the GRAPH_MODE windows)
	m_live = new live_view(m_tabs);
	m_tabs->addTab(m_live, "Live");
	m_run->set_live_view(m_live);
#endif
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
	run->addSeparator();
	run->addAction("Remote r&uns...", this, [this]() { open_remote_runs_dialog(); });
	QMenu *settings = menuBar()->addMenu("&Settings");
	settings->addAction("diffmicro &executable...", this, [this]() {
		const QString p = QFileDialog::getOpenFileName(this, "diffmicro executable", QFileInfo(m_run->diffmicro_path()).absolutePath());
		if (!p.isEmpty()) m_run->set_diffmicro_path(p);
	});
	settings->addAction("&Remote computers (ssh profiles)...", this, [this]() { open_profiles_dialog(); });
	settings->addAction("ss&h executable...", this, [this]() {
		bool ok = false;
		const QString s = QInputDialog::getText(this, "ssh executable", "OpenSSH client used for the remote runs (name on PATH or full path)",
			QLineEdit::Normal, ssh_program(), &ok);
		if (ok) set_ssh_program(s.trimmed());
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
	connect(m_run, &run_panel::live_requested, this, [this]() { if (m_live) m_tabs->setCurrentIndex(PAGE_LIVE); });
	connect(m_run, &run_panel::busy_changed, this, [this](bool busy) {
		m_act_run->setEnabled(!busy);
		m_act_check->setEnabled(!busy);
		m_act_stop->setEnabled(busy);
	});
	connect(m_run, &run_panel::diffmicro_path_changed, this, [](const QString &p) {
		QSettings().setValue("diffmicro_path", p);
	});
	connect(m_run, &run_panel::host_changed, this, [this](const QString &name) { apply_host(name); });
	connect(m_run, &run_panel::execution_changed, this, [](const QString &e) { QSettings().setValue("execution", e == "remote" ? QString("process") : e); });
	connect(m_run, &run_panel::profiles_requested, this, [this]() { open_profiles_dialog(); });
	connect(m_run, &run_panel::remote_runs_requested, this, [this]() { open_remote_runs_dialog(); });
	connect(m_run, &run_panel::copy_results_requested, this, [this](const QString &id) { open_copy_dialog(id); });
	connect(m_form, &config_form::validated, this, [this]() {
		if (!m_model->remote()) return;
		list_remote_images();
		read_remote_valid_file();
	});

	load_settings();
	update_title();
	update_browser();
}

main_window::~main_window()
{
	// ssh listing / reading still going: their end must not reach the half-destroyed window
	for (QProcess *proc : { m_list_proc, m_valid_proc })
		if (proc)
		{
			proc->disconnect(this);
			proc->kill();
			proc->waitForFinished(2000);
		}
}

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
	// execution: in this program (default when available), separate process, or a remote profile ("host")
	// (both read first: changing the execution saves them)
	const QString exec = s.value("execution").toString();
	const QString host = s.value("host").toString();
	if (!host.isEmpty()) m_run->set_host(host);
	else if (exec == "process") m_run->set_host(QString());
	else if (exec == "inprocess") m_run->set_inprocess(true);
	// remote runs that were running when the GUI was last closed
	int n = 0;
	for (const remote_run_record &r : load_run_records()) if (r.state == "running") ++n;
	if (n > 0)
		m_run->set_notice(QString("%1 remote run(s) were running when the GUI was last closed: Run > Remote runs... to see their state, "
			"re-attach or copy their results").arg(n));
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

void main_window::apply_host(const QString &name)
{
	QSettings().setValue("host", name);
	if (name.isEmpty())
	{
		m_model->set_remote(QString());
		m_browser->set_remote(image_browser::fetch_function(), QString(), QString());
	}
	else
	{
		const remote_profile p = m_run->profile();
		m_model->set_remote(p.name + " (" + p.destination() + ")");
		m_browser->set_remote([p](const QString &remote, const QString &local, QString &err) {
			return remote_fetch::fetch_now(p, { qMakePair(remote, local) }, err);
		}, QDir(remote_frame_cache()).filePath(p.name), p.name + " (" + p.destination() + ")");
	}
	m_list_tried.clear();
	m_list_message.clear();
	m_valid_tried.clear();
	m_valid_message.clear();
	m_form->update_remote_mode();
	update_browser();
}

QString main_window::remote_frame_cache()
{
	return QDir(QStandardPaths::writableLocation(QStandardPaths::CacheLocation)).filePath("remote_frames");
}

void main_window::list_remote_images()
{
	// the image files of the remote path_images, listed over ssh (asynchronous; once per path until it changes)
	const QString path = m_model->value("path_images");
	if (!m_model->remote() || path.isEmpty() || m_list_proc) return;
	if (path == m_model->remote_files_path() || path == m_list_tried) return;
	const remote_profile p = m_run->profile();
	m_list_tried = path;
	m_list_path = path;
	m_list_message = "listing " + path + " on " + p.destination() + " ...";
	update_browser();
	m_list_proc = new QProcess(this);
	QProcess *proc = m_list_proc;
	connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, proc, p](int code, QProcess::ExitStatus st) {
		const QByteArray out = proc->readAllStandardOutput();
		const QString err = QString::fromLocal8Bit(proc->readAllStandardError());
		proc->deleteLater();
		m_list_proc = nullptr;
		if (!m_model->remote() || m_run->profile().name != p.name) return;
		if (st == QProcess::NormalExit && is_sharing_failure(code, err) && disable_connection_sharing(p, err))
		{
			// the listing again, without the connection sharing
			m_list_tried.clear();
			QTimer::singleShot(0, this, [this]() { list_remote_images(); });
			return;
		}
		if (st != QProcess::NormalExit || code != 0)
		{
			QString why = explain_ssh_failure(code, err, p.destination());
			if (why.isEmpty()) why = err.trimmed().isEmpty() ? QString("exit code %1").arg(code) : err.trimmed();
			m_list_message = "cannot list " + m_list_path + " on " + p.destination() + ": " + why;
			m_model->set_remote_files(m_list_path, QStringList(), false);
			return;
		}
		std::vector<std::string> names, ordered;
		for (const QByteArray &l : out.split('\n')) if (!l.isEmpty()) names.push_back(l.toStdString());
		dmf::order_image_files(m_list_path.toStdString(), names, ordered, '/');
		QStringList files;
		for (const std::string &f : ordered) files << QString::fromStdString(f);
		m_list_message.clear();
		m_model->set_remote_files(m_list_path, files, true);
		// path_images edited during the listing: list the new one
		if (m_model->value("path_images") != m_list_path) QTimer::singleShot(0, this, [this]() { list_remote_images(); });
	});
	connect(proc, &QProcess::errorOccurred, this, [this, proc, p](QProcess::ProcessError e) {
		if (e != QProcess::FailedToStart) return;
		proc->deleteLater();
		m_list_proc = nullptr;
		m_list_message = explain_ssh_failure(-1, QString(), p.destination(), true);
		update_browser();
	});
	proc->start(ssh_program(), ssh_arguments(p, script_list_files(p, path)));
	proc->closeWriteChannel();
}

void main_window::read_remote_valid_file()
{
	const QString path = m_model->value("file_valid_images");
	if (!m_model->remote() || !m_model->has("file_valid_images") || path.isEmpty() || m_valid_proc) return;
	if (path == m_model->remote_valid_path() || path == m_valid_tried) return;
	const remote_profile p = m_run->profile();
	m_valid_tried = path;
	m_valid_message = "reading " + path + " on " + p.destination() + " ...";
	m_valid_proc = new QProcess(this);
	QProcess *proc = m_valid_proc;
	connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, proc, p, path](int code, QProcess::ExitStatus st) {
		const QByteArray out = proc->readAllStandardOutput();
		const QString err = QString::fromLocal8Bit(proc->readAllStandardError());
		proc->deleteLater();
		m_valid_proc = nullptr;
		if (!m_model->remote() || m_run->profile().name != p.name) return;
		if (st == QProcess::NormalExit && is_sharing_failure(code, err) && disable_connection_sharing(p, err))
		{
			m_valid_tried.clear();
			QTimer::singleShot(0, this, [this]() { read_remote_valid_file(); });
			return;
		}
		if (st != QProcess::NormalExit || code != 0)
		{
			QString why = explain_ssh_failure(code, err, p.destination());
			if (why.isEmpty())
			{
				QStringList lines;
				for (const QString &l : err.split('\n', Qt::SkipEmptyParts)) lines << (l.startsWith("dmgui: ") ? l.mid(7) : l);
				why = lines.isEmpty() ? QString("exit code %1").arg(code) : lines.join("; ");
			}
			m_valid_message = "valid-image file not read: " + why;
			m_model->set_remote_valid_text(path, QByteArray(), false);
		}
		else
		{
			m_valid_message.clear();
			m_model->set_remote_valid_text(path, out, true);
		}
		update_browser();
		// file_valid_images edited during the reading: read the new one
		if (m_model->has("file_valid_images") && m_model->value("file_valid_images") != path)
			QTimer::singleShot(0, this, [this]() { read_remote_valid_file(); });
	});
	connect(proc, &QProcess::errorOccurred, this, [this, proc, p](QProcess::ProcessError e) {
		if (e != QProcess::FailedToStart) return;
		proc->deleteLater();
		m_valid_proc = nullptr;
		m_valid_message = "valid-image file not read: " + explain_ssh_failure(-1, QString(), p.destination(), true);
		update_browser();
	});
	proc->start(ssh_program(), ssh_arguments(p, script_read_file(p, path, 64LL << 20)));
	proc->closeWriteChannel();
}

profiles_dialog *main_window::open_profiles_dialog()
{
	profiles_dialog *d = new profiles_dialog(this);
	d->setAttribute(Qt::WA_DeleteOnClose, m_interactive);
	if (!m_run->host().isEmpty()) d->select(m_run->host());
	connect(d, &QDialog::accepted, this, [this]() { m_run->reload_profiles(); });
	if (m_interactive) d->exec();
	return m_interactive ? nullptr : d;
}

remote_runs_dialog *main_window::open_remote_runs_dialog()
{
	remote_runs_dialog *d = new remote_runs_dialog(this);
	d->setAttribute(Qt::WA_DeleteOnClose, m_interactive);
	d->set_busy(m_run->controller()->busy());
	connect(d, &remote_runs_dialog::attach_requested, this, [this, d](const QString &id) {
		if (m_run->attach_remote(id))
		{
			m_tabs->setCurrentIndex(PAGE_RUN);
			m_run->set_notice(QString());
			d->accept();
		}
	});
	connect(d, &remote_runs_dialog::copy_requested, this, [this](const QString &id) { open_copy_dialog(id); });
	if (m_interactive) d->exec();
	return m_interactive ? nullptr : d;
}

copy_results_dialog *main_window::open_copy_dialog(const QString &run_id)
{
	remote_run_record r;
	if (!load_run_record(run_id, r)) { m_status->setText("no remote run " + run_id); return nullptr; }
	// the results of the run just followed here, else those of the remote log
	QVector<QPair<QString, QString>> results;
	ssh_backend *sb = qobject_cast<ssh_backend *>(m_run->controller()->backend());
	if (sb && sb->run_id() == run_id && !m_run->controller()->busy()) results = m_run->controller()->progress().results();
	copy_results_dialog *d = new copy_results_dialog(r, results, this);
	d->setAttribute(Qt::WA_DeleteOnClose, m_interactive);
	connect(d, &copy_results_dialog::open_results, this, [this](const QString &folder, const QString &base) {
		if (open_results(folder, base)) m_tabs->setCurrentIndex(PAGE_RESULTS);
	});
	if (m_interactive) d->exec();
	return m_interactive ? nullptr : d;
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
	if (m_model->remote())
	{
		// the valid-image file of the other computer: marks once read over ssh (read_remote_valid_file)
		if (!m_model->remote_valid_known()) valid.clear();
		if (!m_list_message.isEmpty()) text = "remote path_images on " + m_model->remote_label() + ": " + m_list_message;
		else if (!files.isEmpty())
			text = QString("remote path_images on %1: %2 - %3 image files (listed over ssh, diffmicro's order; frames are copied on demand)")
				.arg(m_model->remote_label(), path).arg(files.size());
		else text = "remote path_images on " + m_model->remote_label() + ": " + (path.isEmpty() ? QString("(not set)") : path) + " - not listed";
		if (m_model->has("file_valid_images"))
		{
			if (!valid.isEmpty()) text += QString("; valid-image file read over ssh: %1 of %2 flagged invalid").arg(valid.count(false)).arg(valid.size());
			else if (!m_valid_message.isEmpty()) text += "; " + m_valid_message;
		}
	}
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
		const bool remote = !m_run->controller()->backend()->is_local();
		const QString q = remote ? ("A remote run is in progress on " + m_run->profile().host + ". It goes on without the GUI: "
			"re-attach later with Run > Remote runs. Quit?") : m_run->inprocess()
			? QString("A run is in progress in this program. Stop it (its temporary files are removed) and quit?")
			: QString("A run is in progress. Stop it and quit?");
		if (m_interactive && QMessageBox::question(this, "Run in progress", q) != QMessageBox::Yes)
		{
			ev->ignore();
			return;
		}
		// local: the backend stops the process when it is deleted (SIGTERM, then SIGKILL); remote: only ssh ends
	}
	if (!maybe_save()) { ev->ignore(); return; }
	save_settings();
	ev->accept();
}

QStringList main_window::save_screenshots(const QString &dir, const QString &prefix)
{
	QDir().mkpath(dir);
	QStringList files;
	static const char *names[] = { "configuration", "images", "run", "results", "live" };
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
