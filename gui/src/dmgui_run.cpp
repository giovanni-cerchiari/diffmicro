/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_run.h"
#include "dmgui_config.h"
#include "dmgui_ssh_backend.h"
#ifdef DMGUI_WITH_INPROCESS
#include "dmgui_inprocess.h"
#endif

#include <QCheckBox>
#include <QComboBox>
#include <QSettings>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollBar>
#include <QStandardPaths>
#include <QTextBlock>
#include <QTemporaryDir>
#include <QTimer>
#include <QVBoxLayout>

#include <cmath>

namespace dmgui {

//============================================================================================================
// run_controller

run_controller::run_controller(QObject *parent) : QObject(parent)
{
	m_kill_timer = new QTimer(this);
	m_kill_timer->setSingleShot(true);
	connect(m_kill_timer, &QTimer::timeout, this, [this]() {
		if (m_backend && m_backend->running() && m_backend->can_kill())
		{
			m_killed = true;
			m_backend->kill();
		}
	});
	set_backend(new local_backend);
}

void run_controller::set_backend(run_backend *b)
{
	if (busy() || !b) return;
	if (m_backend) m_backend->deleteLater();
	m_backend = b;
	b->setParent(this);
	connect(b, &run_backend::output_line, this, [this](const QString &line, bool err) {
		m_output << line;
		if (!err && m_progress.feed_line(line)) emit progress_changed();
		emit output_line(line, err);
	});
	connect(b, &run_backend::failed_to_start, this, [this](const QString &why) {
		m_kill_timer->stop();
		m_status = run_status::FAILED_TO_START;
		m_note = why;
		m_elapsed_final = m_clock.isValid() ? m_clock.elapsed() : 0;
		m_last_job = m_job;
		m_job = job::NONE;
		emit finished(m_status);
	});
	connect(b, &run_backend::finished, this, [this](int code, bool normal) { on_finished(code, normal); });
}

QStringList run_controller::run_arguments(const QString &config_file, bool force_start)
{
	QStringList a = { "--progress", "--no-wait" };
	if (force_start) a << "--set" << "start=1";
	a << config_file;
	return a;
}

bool run_controller::start_job(job j, const QString &program, const QStringList &args, const QString &working_dir, QString &error,
	const QString &attach_id)
{
	if (busy()) { error = "a run is in progress"; return false; }
	const QFileInfo fi(program);
	if (m_backend->is_local() && m_backend->uses_program() && (program.isEmpty() || !fi.exists() || !fi.isExecutable() || fi.isDir()))
	{
		error = program.isEmpty() ? QString("no diffmicro executable chosen") : ("not an executable: " + program);
		return false;
	}
	m_job = j;
	m_status = run_status::RUNNING;
	m_note.clear();
	m_exit_code = -1;
	m_stop_requested = false;
	m_killed = false;
	m_output.clear();
	m_args = args;
	m_program = program;
	m_elapsed_final = 0;
	m_clock.start();
	run_request req;
	req.program = program;
	req.arguments = args;
	req.working_dir = working_dir;
	req.fifo = m_fifo;
	req.output_folder = m_out_folder;
	req.output_base = m_out_base;
	if (!(attach_id.isEmpty() ? m_backend->start(req) : m_backend->attach(attach_id)))
	{
		m_job = job::NONE;
		m_status = run_status::FAILED_TO_START;
		error = attach_id.isEmpty() ? QString("the backend is busy") : ("cannot attach to the run " + attach_id);
		return false;
	}
	emit started();
	emit progress_changed();
	return true;
}

bool run_controller::start_run(const QString &program, const QString &config_file, const QString &working_dir, bool fifo,
	bool force_start, QString &error)
{
	if (busy()) { error = "a run is in progress"; return false; }
	m_progress.reset(expected_stages(fifo));
	m_fifo = fifo;
	return start_job(job::RUN, program, run_arguments(config_file, force_start), working_dir, error);
}

bool run_controller::attach_run(const QString &run_id, bool fifo, QString &error)
{
	if (busy()) { error = "a run is in progress"; return false; }
	m_progress.reset(expected_stages(fifo));
	m_fifo = fifo;
	return start_job(job::RUN, QString(), QStringList(), QString(), error, run_id);
}

bool run_controller::start_check(const QString &program, const QString &config_file, const QString &working_dir, QString &error)
{
	if (busy()) { error = "a run is in progress"; return false; }
	m_progress.reset(QStringList());
	return start_job(job::CHECK, program, { "--check", config_file }, working_dir, error);
}

void run_controller::stop()
{
	if (!busy() || !m_backend->running()) return;
	m_stop_requested = true;
	m_backend->request_stop();
	if (m_backend->can_kill()) m_kill_timer->start(m_stop_timeout_ms);
}

void run_controller::on_finished(int code, bool normal_exit)
{
	m_kill_timer->stop();
	m_elapsed_final = m_clock.elapsed();
	m_exit_code = normal_exit ? code : -1;
	if (m_job == job::CHECK)
	{
		// --check: 0 valid, 1 invalid (no @done without --progress)
		m_status = normal_exit ? status_from_exit_code(code) : run_status::KILLED;
		m_note.clear();
	}
	else
		m_status = final_status(code, normal_exit, m_progress.done_status(), m_killed, &m_note);
	QString bnote;
	const run_status bs = m_backend->override_status(bnote);
	if (bs != run_status::NOT_STARTED)
	{
		m_status = bs;
		m_note = bnote;
	}
	m_last_job = m_job;
	m_job = job::NONE;
	emit progress_changed();
	emit finished(m_status);
}

qint64 run_controller::elapsed_ms() const
{
	if (busy() && m_clock.isValid()) return m_clock.elapsed();
	return m_elapsed_final;
}

QString default_diffmicro_path()
{
#ifdef Q_OS_WIN
	const QString exe = "diffmicro.exe";
#else
	const QString exe = "diffmicro";
#endif
	const QString next = QDir(QCoreApplication::applicationDirPath()).filePath(exe);
	if (QFileInfo(next).isExecutable() && !QFileInfo(next).isDir()) return next;
	return QStandardPaths::findExecutable("diffmicro");
}

//============================================================================================================
// run_panel

run_panel::run_panel(config_model *model, config_form *form, QWidget *parent)
	: QWidget(parent), m_model(model), m_form(form)
{
	m_ctrl = new run_controller(this);
	QVBoxLayout *lay = new QVBoxLayout(this);

	QGroupBox *gp = new QGroupBox("Where diffmicro runs", this);
	QGridLayout *gpl = new QGridLayout(gp);
	QHBoxLayout *hostrow = new QHBoxLayout;
	hostrow->addWidget(new QLabel("execution", gp));
	m_host = new QComboBox(gp);
	m_host->setMinimumWidth(300);
	m_host->setToolTip(inprocess_available()
		? "in this program: the computation runs in a thread of diffmicro-gui, with live views (Live page); a crash of the "
		  "computation ends diffmicro-gui.\nseparate process: the diffmicro program on this computer.\nremote: a computer "
		  "reached with ssh (profiles: Settings > Remote computers)"
		: "this computer (the diffmicro program as a separate process), or a remote computer reached with ssh "
		  "(profiles: Settings > Remote computers)");
	hostrow->addWidget(m_host);
	QPushButton *profiles = new QPushButton("Profiles...", gp);
	profiles->setToolTip("remote computers: host, user, key, remote diffmicro, remote work folder");
	m_test = new QPushButton("Test connection", gp);
	m_test->setToolTip("ssh <host> <remote diffmicro> --version (keys only: never asks for a password)");
	QPushButton *runs = new QPushButton("Remote runs...", gp);
	runs->setToolTip("runs started on remote computers: state, re-attach, copy of the results");
	hostrow->addWidget(profiles);
	hostrow->addWidget(m_test);
	hostrow->addWidget(runs);
	hostrow->addStretch(1);
	gpl->addLayout(hostrow, 0, 0, 1, 3);
	m_local_row = new QWidget(gp);
	QHBoxLayout *lr = new QHBoxLayout(m_local_row);
	lr->setContentsMargins(0, 0, 0, 0);
	m_exe = new QLineEdit(m_local_row);
	m_exe->setPlaceholderText("path of the diffmicro program (default: next to diffmicro-gui, else on PATH)");
	QPushButton *browse = new QPushButton("...", m_local_row);
	browse->setMaximumWidth(34);
	QPushButton *def = new QPushButton("default", m_local_row);
	lr->addWidget(new QLabel("executable", m_local_row));
	lr->addWidget(m_exe, 1);
	lr->addWidget(browse);
	lr->addWidget(def);
	gpl->addWidget(m_local_row, 1, 0, 1, 3);
	m_remote_label = new QLabel(gp);
	m_remote_label->setWordWrap(true);
	m_remote_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
	gpl->addWidget(m_remote_label, 2, 0, 1, 3);
	m_version = new QLabel(gp);
	m_version->setWordWrap(true);
	m_version->setTextInteractionFlags(Qt::TextSelectableByMouse);
	gpl->addWidget(m_version, 3, 0, 1, 3);
	lay->addWidget(gp);
	connect(profiles, &QPushButton::clicked, this, [this]() { emit profiles_requested(); });
	connect(runs, &QPushButton::clicked, this, [this]() { emit remote_runs_requested(); });
	connect(m_test, &QPushButton::clicked, this, [this]() { test_connection_now(); });
	connect(m_host, QOverload<int>::of(&QComboBox::activated), this, [this](int k) {
		const QString d = m_host->itemData(k).toString();
		const bool ok = (d == "@inprocess") ? set_inprocess(true) : set_host(d);
		if (!ok) update_host_ui();
	});

	QHBoxLayout *buttons = new QHBoxLayout;
	m_run = new QPushButton("Run", this);
	m_stop = new QPushButton("Stop", this);
	m_check = new QPushButton("Check with diffmicro", this);
	m_run->setToolTip("run diffmicro on the configuration of the form (refused if the configuration is invalid)");
	m_stop->setToolTip("ask diffmicro to stop (SIGTERM): it removes its temporary files, earlier results stay; "
		"killed if it has not ended after the stop timeout");
	m_check->setToolTip("diffmicro --check: the program's own validation of the configuration (nothing is computed)");
	m_open_results = new QCheckBox("open the results when the run ends", this);
	m_open_results->setChecked(true);
	m_copy = new QPushButton("Copy results...", this);
	m_copy->setToolTip("copy the output files of the remote run into a local folder and open them in the Results page");
	m_copy->setEnabled(false);
	m_copy->hide();
	connect(m_copy, &QPushButton::clicked, this, [this]() { if (!m_remote_run.isEmpty()) emit copy_results_requested(m_remote_run); });
	buttons->addWidget(m_run);
	buttons->addWidget(m_stop);
	buttons->addWidget(m_check);
	buttons->addWidget(m_copy);
	buttons->addSpacing(16);
	buttons->addWidget(m_open_results);
	buttons->addStretch(1);
	m_elapsed = new QLabel(this);
	buttons->addWidget(m_elapsed);
	lay->addLayout(buttons);

	m_status = new QLabel("ready", this);
	QFont bf = m_status->font();
	bf.setBold(true);
	m_status->setFont(bf);
	m_status->setWordWrap(true);
	lay->addWidget(m_status);
	m_cfg_label = new QLabel(this);
	m_cfg_label->setWordWrap(true);
	m_cfg_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
	lay->addWidget(m_cfg_label);
	m_notice = new QLabel(this);
	m_notice->setWordWrap(true);
	m_notice->setStyleSheet("color: #5a3d00;");
	m_notice->hide();
	lay->addWidget(m_notice);

	QGroupBox *gb = new QGroupBox("Progress", this);
	QGridLayout *gbl = new QGridLayout(gb);
	int row = 0;
	for (const QString &s : progress_stages())
	{
		QLabel *l = new QLabel(s, gb);
		QProgressBar *b = new QProgressBar(gb);
		b->setRange(0, 1000);
		b->setValue(0);
		b->setFormat("");
		gbl->addWidget(l, row, 0);
		gbl->addWidget(b, row, 1);
		m_bars.insert(s, b);
		m_bar_labels.insert(s, l);
		++row;
	}
	QLabel *ol = new QLabel("overall", gb);
	QFont of = ol->font();
	of.setBold(true);
	ol->setFont(of);
	m_overall = new QProgressBar(gb);
	m_overall->setRange(0, 1000);
	m_overall->setFormat("%p %");
	gbl->addWidget(ol, row, 0);
	gbl->addWidget(m_overall, row, 1);
	lay->addWidget(gb);

	m_show_protocol = new QCheckBox("show the @progress / @result lines of diffmicro --progress", this);
	lay->addWidget(m_show_protocol);
	m_log = new QPlainTextEdit(this);
	m_log->setReadOnly(true);
	m_log->setMaximumBlockCount(20000);
	m_log->setLineWrapMode(QPlainTextEdit::NoWrap);
	QFont mono("monospace");
	mono.setStyleHint(QFont::TypeWriter);
	m_log->setFont(mono);
	lay->addWidget(m_log, 1);

	m_tick = new QTimer(this);
	m_tick->setInterval(200);
	connect(m_tick, &QTimer::timeout, this, [this]() { tick(); });

	connect(browse, &QPushButton::clicked, this, [this]() {
		const QString p = QFileDialog::getOpenFileName(this, "diffmicro executable", QFileInfo(diffmicro_path()).absolutePath());
		if (!p.isEmpty()) set_diffmicro_path(p);
	});
	connect(def, &QPushButton::clicked, this, [this]() { set_diffmicro_path(default_diffmicro_path()); });
	connect(m_exe, &QLineEdit::editingFinished, this, [this]() { update_version(); emit diffmicro_path_changed(diffmicro_path()); });
	connect(m_run, &QPushButton::clicked, this, [this]() { run(); });
	connect(m_stop, &QPushButton::clicked, this, [this]() { stop(); });
	connect(m_check, &QPushButton::clicked, this, [this]() { check(); });
	connect(m_ctrl, &run_controller::output_line, this, [this](const QString &line, bool err) {
		m_lines.push_back(qMakePair(line, err));
		append_output(line, err);
	});
	connect(m_show_protocol, &QCheckBox::toggled, this, [this]() {
		// redraw the output of the job with the new filter (the header line first)
		const QString head = m_log->document()->firstBlock().text();
		m_log->clear();
		if (head.startsWith("$ ")) append_log(head, "#404080");
		for (const auto &l : m_lines) append_output(l.first, l.second);
	});
	connect(m_ctrl, &run_controller::progress_changed, this, [this]() { update_progress(); });
	connect(m_ctrl, &run_controller::finished, this, [this](run_status s) {
		m_tick->stop();
		tick();
		update_progress();
		const bool check_job = (m_ctrl->last_job() == run_controller::job::CHECK);
		QString text;
		if (check_job)
			text = (s == run_status::OK) ? "diffmicro --check: configuration valid" :
			       (s == run_status::INVALID) ? "diffmicro --check: configuration invalid (see the log)" :
			       ("diffmicro --check: " + run_status_text(s));
		else
			text = "run " + run_status_text(s);
		if (m_ctrl->exit_code() >= 0) text += QString(" (exit code %1)").arg(m_ctrl->exit_code());
		if (!m_ctrl->status_note().isEmpty()) text += " - " + m_ctrl->status_note();
		if (!check_job && s == run_status::STOPPED) text += " - temporary files removed, earlier results in the output folder unchanged";
		const bool remote_run = !check_job && !m_ctrl->backend()->is_local();
		if (remote_run)
		{
			if (ssh_backend *sb = qobject_cast<ssh_backend *>(m_ctrl->backend())) if (!sb->run_id().isEmpty()) m_remote_run = sb->run_id();
			m_copy->setEnabled(s == run_status::OK && !m_remote_run.isEmpty());
			if (s == run_status::OK) text += " - the results are on " + m_profile.host + ": \"Copy results...\" copies them here";
		}
		if (!check_job && !m_ctrl->progress().errors().isEmpty()) text += "\nerror: " + m_ctrl->progress().errors().join("; ");
		const char *colour = (s == run_status::OK) ? "#207020" : (s == run_status::STOPPED ? "#9a5800" : "#b00020");
		m_status->setText(text);
		m_status->setStyleSheet(QString("color: %1;").arg(colour));
		append_log(QString("---- %1, %2 ----").arg(text.section('\n', 0, 0)).arg(QDateTime::currentDateTime().toString("yyyy-MM-dd hh:mm:ss")), colour);
		update_buttons();
		emit busy_changed(false);
		if (!check_job && !remote_run && s == run_status::OK && m_open_results->isChecked() && !m_out_folder.isEmpty())
			emit results_ready(m_out_folder, m_out_base);
	});
	connect(m_model, &config_model::changed, this, [this]() { update_buttons(); });
	connect(m_form, &config_form::validated, this, [this]() { update_buttons(); });

	set_diffmicro_path(default_diffmicro_path());
	reload_profiles();
	// default: in this program when it can (the main window applies the saved choice afterwards)
	if (inprocess_available()) set_inprocess(true);
	update_progress();
	update_buttons();
}

run_panel::~run_panel() {}

QString run_panel::diffmicro_path() const
{
	return m_exe->text().trimmed();
}

void run_panel::set_diffmicro_path(const QString &p)
{
	if (m_exe->text() != p) m_exe->setText(p);
	update_version();
	emit diffmicro_path_changed(p);
}

void run_panel::update_version()
{
	if (m_inprocess)
	{
#ifdef DMGUI_WITH_INPROCESS
		m_version->setText("in this program: " + inprocess_version().toHtmlEscaped() + " (live views on the Live page; a crash of the "
			"computation ends diffmicro-gui: use \"separate process\" for long or risky runs)");
#endif
		return;
	}
	if (m_remote)
	{
		if (!m_version_remote.isEmpty()) { m_version->setText(m_version_remote); return; }
		const QString v = QSettings().value("remote_versions/" + m_profile.name).toString();
		m_version->setText(v.isEmpty() ? QString("<i>connection not tested yet: Test connection</i>")
		                               : ("<i>remote version at the last test: " + v.toHtmlEscaped() + "</i>"));
		return;
	}
	const QString p = diffmicro_path();
	if (p.isEmpty()) { m_version->setText("<span style='color:#b00020'>no diffmicro executable found: choose one</span>"); return; }
	const QFileInfo fi(p);
	if (!fi.exists() || !fi.isExecutable() || fi.isDir()) { m_version->setText("<span style='color:#b00020'>not an executable file</span>"); return; }
	QString out;
	const int rc = run_short_command(p, { "--version" }, out, 5000);
	if (rc == 0) m_version->setText("version: " + out.trimmed().section('\n', -1).toHtmlEscaped());
	else m_version->setText("<span style='color:#9a5800'>--version failed: " + out.trimmed().toHtmlEscaped() + "</span>");
}

bool run_panel::open_results_when_done() const { return m_open_results->isChecked(); }
void run_panel::set_open_results_when_done(bool on) { m_open_results->setChecked(on); }

QString run_panel::status_text() const { return m_status->text(); }
QString run_panel::log_text() const { return m_log->toPlainText(); }

void run_panel::append_log(const QString &line, const QString &colour)
{
	if (colour.isEmpty()) m_log->appendPlainText(line);
	else m_log->appendHtml("<span style='color:" + colour + "'>" + line.toHtmlEscaped() + "</span>");
}

void run_panel::set_show_protocol_lines(bool on) { m_show_protocol->setChecked(on); }

void run_panel::append_output(const QString &line, bool is_stderr)
{
	if (is_stderr) { append_log(line, "#b00020"); return; }
	if (line.startsWith("@progress ") || line.startsWith("@result "))
	{
		if (m_show_protocol->isChecked()) append_log(line, "#808080");
		return;
	}
	// @error / @done always shown
	append_log(line, line.startsWith('@') ? QString("#808080") : QString());
}

void run_panel::refuse(const QString &why)
{
	m_status->setText("run refused: " + why);
	m_status->setStyleSheet("color: #b00020;");
	append_log("run refused: " + why, "#b00020");
}

bool run_panel::prepare(QString &config_file, QString &working_dir, bool &fifo, bool &force_start, QString &why)
{
	m_form->validate_now();
	const dmf::validation_result &r = m_form->last_result();
	if (!r.ok)
	{
		int n = 0;
		for (const dmf::message &m : r.messages) if (m.level == dmf::severity::error) ++n;
		why = QString("the configuration is invalid (%1 error(s), see the Configuration page)").arg(n);
		return false;
	}
	working_dir = m_model->base_folder();
	if (m_model->has_file() && !m_model->dirty())
		config_file = m_model->path();
	else
	{
		// unsaved changes: a copy of the form's content, the user's file is not written
		m_tmp.reset(new QTemporaryDir(QDir(QDir::tempPath()).filePath("diffmicro-gui-XXXXXX")));
		if (!m_tmp->isValid()) { why = "cannot create a temporary folder"; return false; }
		config_file = m_tmp->filePath(m_model->has_file() ? QFileInfo(m_model->path()).fileName() : QString("user.txt"));
		if (!m_model->write_copy(config_file, why)) return false;
	}
	fifo = r.values.execution_mode_fifo;
	force_start = !(m_model->has("start") && m_model->value("start") == "1");
	m_out_folder = QString::fromStdString(r.outputs.folder);
	m_out_base = QString::fromStdString(r.outputs.base);
	if (!m_remote && !QDir::isAbsolutePath(m_out_folder)) m_out_folder = QDir(working_dir).absoluteFilePath(m_out_folder);
	return true;
}

bool run_panel::run()
{
	if (m_ctrl->busy()) { refuse("a run is in progress (one run at a time)"); return false; }
	QString cfg, wd, why;
	bool fifo = true, force = false;
	if (!prepare(cfg, wd, fifo, force, why)) { refuse(why); return false; }
	m_ctrl->set_run_outputs(m_out_folder, m_out_base);
	const QString program = m_remote ? m_profile.diffmicro : (m_inprocess ? QString() : diffmicro_path());
	if (!m_ctrl->start_run(program, cfg, wd, fifo, force, why)) { refuse(why); return false; }
	m_config_used = cfg;
	m_lines.clear();
	m_log->clear();
	if (m_remote)
	{
		QStringList a = m_ctrl->arguments();
		a.removeLast();
		append_log("$ ssh " + m_profile.destination() + " " + program + " " + a.join(' ') + " <run folder>/user.txt   (copy of " + cfg +
			"; detached, in " + m_profile.work_folder + ")", "#404080");
		m_copy->setEnabled(false);
		if (ssh_backend *sb = qobject_cast<ssh_backend *>(m_ctrl->backend())) m_remote_run = sb->run_id();
	}
	else if (m_inprocess)
		append_log("$ (in this program) diffmicro " + m_ctrl->arguments().join(' ') + "   (in " + wd + ")", "#404080");
	else
		append_log("$ " + diffmicro_path() + " " + m_ctrl->arguments().join(' ') + "   (in " + wd + ")", "#404080");
	m_cfg_label->setText(cfg == m_model->path() ? ("configuration: " + cfg)
		: ("configuration: unsaved changes, run from a copy: " + cfg + " (the file of the form is not changed)"));
	m_status->setText("running ...");
	m_status->setStyleSheet("");
	m_tick->start();
	update_buttons();
	emit busy_changed(true);
	// GRAPH_MODE 1 (legacy field: graph windows of earlier versions): a run in this program shows the Live page
	if (m_inprocess && !m_remote && m_form->last_result().values.graph_mode) emit live_requested();
	return true;
}

bool run_panel::check()
{
	if (m_ctrl->busy()) { refuse("a run is in progress (one run at a time)"); return false; }
	QString cfg, wd, why;
	wd = m_model->base_folder();
	if (m_model->has_file() && !m_model->dirty()) cfg = m_model->path();
	else
	{
		m_tmp.reset(new QTemporaryDir(QDir(QDir::tempPath()).filePath("diffmicro-gui-XXXXXX")));
		cfg = m_tmp->filePath(m_model->has_file() ? QFileInfo(m_model->path()).fileName() : QString("user.txt"));
		if (!m_tmp->isValid() || !m_model->write_copy(cfg, why)) { refuse(why.isEmpty() ? "cannot create a temporary folder" : why); return false; }
	}
	if (!m_ctrl->start_check(m_remote ? m_profile.diffmicro : (m_inprocess ? QString() : diffmicro_path()), cfg, wd, why)) { refuse(why); return false; }
	m_config_used = cfg;
	m_lines.clear();
	m_log->clear();
	if (m_remote)
		append_log("$ ssh " + m_profile.destination() + " " + m_profile.diffmicro + " --check <copy of " + cfg + ">   (in " + m_profile.work_folder + ")", "#404080");
	else if (m_inprocess)
		append_log("$ (in this program) diffmicro " + m_ctrl->arguments().join(' ') + "   (in " + wd + ")", "#404080");
	else
		append_log("$ " + diffmicro_path() + " " + m_ctrl->arguments().join(' ') + "   (in " + wd + ")", "#404080");
	m_cfg_label->setText("configuration: " + cfg);
	m_status->setText("checking ...");
	m_status->setStyleSheet("");
	m_tick->start();
	update_buttons();
	emit busy_changed(true);
	return true;
}

void run_panel::stop()
{
	if (!m_ctrl->busy()) return;
	m_ctrl->stop();
	if (m_inprocess)
		m_status->setText("stopping ... (stop flag set: the computation ends at its next safe point)");
	else
		m_status->setText(QString("stopping ... (SIGTERM sent%1; killed after %2 s if still running)").arg(m_remote ? QString(" over ssh") : QString())
			.arg(m_ctrl->stop_timeout() / 1000.0));
	append_log("stop requested", "#9a5800");
	update_buttons();
}

void run_panel::tick()
{
	const double s = m_ctrl->elapsed_ms() / 1000.0;
	m_elapsed->setText(QString("elapsed %1:%2").arg((int)(s / 60)).arg(QString::number(std::fmod(s, 60.0), 'f', 1).rightJustified(4, '0')));
}

void run_panel::update_progress()
{
	const run_progress &p = m_ctrl->progress();
	for (auto it = m_bars.begin(); it != m_bars.end(); ++it)
	{
		const run_progress::stage_state *st = p.stage(it.key());
		const bool show = st != nullptr;
		it.value()->setVisible(show);
		m_bar_labels[it.key()]->setVisible(show);
		if (!st) continue;
		it.value()->setValue((int)(1000.0 * st->fraction() + 0.5));
		it.value()->setFormat(st->seen ? QString("%1 / %2").arg(st->done).arg(st->total) : QString("waiting"));
	}
	m_overall->setValue((int)(1000.0 * p.overall() + 0.5));
}

void run_panel::update_buttons()
{
	const bool busy = m_ctrl->busy();
	m_run->setEnabled(!busy);
	m_check->setEnabled(!busy);
	m_stop->setEnabled(busy && !m_ctrl->stop_requested());
	m_exe->setEnabled(!busy);
	m_host->setEnabled(!busy);
	m_check->setText(m_inprocess ? "Check" : "Check with diffmicro");
	m_test->setEnabled(!busy && m_remote);
	if (!busy)
	{
		const bool ok = m_form->last_result().ok;
		m_run->setToolTip(ok ? "run diffmicro on the configuration of the form"
		                     : "the configuration is invalid: see the messages on the Configuration page");
	}
}

//------------------------------------------------------------------------------------------------
// host

QString run_panel::host() const { return m_remote ? m_profile.name : QString(); }

QString run_panel::execution() const { return m_remote ? QString("remote") : (m_inprocess ? QString("inprocess") : QString("process")); }

bool run_panel::inprocess_available()
{
#ifdef DMGUI_WITH_INPROCESS
	return dmgui::inprocess_available();
#else
	return false;
#endif
}

void run_panel::set_live_view(live_view *v)
{
	m_live = v;
#ifdef DMGUI_WITH_INPROCESS
	// the backend feeds the Live page given here
	if (m_inprocess && !m_ctrl->busy()) m_ctrl->set_backend(new inprocess_backend(m_live));
#endif
}

bool run_panel::set_inprocess(bool on)
{
	if (m_ctrl->busy()) return false;
	if (!on) return set_host(QString());
	if (!inprocess_available()) return false;
#ifdef DMGUI_WITH_INPROCESS
	if (!m_inprocess || (qobject_cast<inprocess_backend *>(m_ctrl->backend()) == nullptr)) m_ctrl->set_backend(new inprocess_backend(m_live));
#endif
	const bool host_changes = m_remote;
	m_inprocess = true;
	m_remote = false;
	m_profile = remote_profile();
	m_version_remote.clear();
	update_host_ui();
	update_version();
	update_buttons();
	if (host_changes) emit host_changed(host());
	emit execution_changed(execution());
	return true;
}

bool run_panel::set_host(const QString &name)
{
	if (m_ctrl->busy()) return false;
	if (name.isEmpty())
	{
		if (m_remote || m_inprocess) m_ctrl->set_backend(new local_backend);
		m_remote = false;
		m_inprocess = false;
		m_profile = remote_profile();
	}
	else
	{
		remote_profile p;
		if (!find_profile(name, p)) return false;
		if (!m_remote || !(p == m_profile)) m_ctrl->set_backend(new ssh_backend(p));
		m_remote = true;
		m_inprocess = false;
		m_profile = p;
	}
	m_version_remote.clear();
	update_host_ui();
	update_version();
	update_buttons();
	emit host_changed(host());
	emit execution_changed(execution());
	return true;
}

void run_panel::reload_profiles()
{
	const QString cur = host();
	m_host->clear();
	if (inprocess_available()) m_host->addItem("in this program (live views)", QString("@inprocess"));
	m_host->addItem(inprocess_available() ? "this computer, separate process" : "this computer", QString());
	for (const remote_profile &p : load_profiles()) m_host->addItem(p.name + "  (ssh " + p.destination() + ")", p.name);
	remote_profile p;
	if (m_remote && find_profile(cur, p))
	{
		if (!(p == m_profile) && !m_ctrl->busy()) set_host(cur);
	}
	else if (m_remote && !m_ctrl->busy()) set_host(QString());
	update_host_ui();
}

void run_panel::update_host_ui()
{
	const int k = m_host->findData(m_inprocess ? QString("@inprocess") : host());
	m_host->setCurrentIndex(k >= 0 ? k : 0);
	m_local_row->setVisible(!m_remote && !m_inprocess);
	m_remote_label->setVisible(m_remote);
	m_test->setEnabled(m_remote && !m_ctrl->busy());
	m_copy->setVisible(m_remote || !m_remote_run.isEmpty());
	if (m_remote)
		m_remote_label->setText("remote diffmicro: <b>" + m_profile.diffmicro.toHtmlEscaped() + "</b> on <b>" + m_profile.destination().toHtmlEscaped() +
			"</b>" + (m_profile.port > 0 ? QString(" port %1").arg(m_profile.port) : QString()) + ", work folder " +
			m_profile.work_folder.toHtmlEscaped() + " (ssh with keys only; the paths of the configuration are paths of that computer)");
}

bool run_panel::test_connection_now()
{
	if (!m_remote) return false;
	m_version->setText("connecting to " + m_profile.destination().toHtmlEscaped() + " ...");
	QString version, message;
	const bool ok = test_connection(m_profile, version, message);
	if (ok)
	{
		QSettings().setValue("remote_versions/" + m_profile.name, version);
		m_version->setText("<span style='color:#207020'>connection OK - remote version: " + version.toHtmlEscaped() + "</span>");
	}
	else m_version->setText("<span style='color:#b00020'>connection test failed: " + message.toHtmlEscaped() + "</span>");
	m_version_remote = m_version->text();
	return ok;
}

QString run_panel::version_text() const { return m_version->text(); }

bool run_panel::attach_remote(const QString &run_id)
{
	if (m_ctrl->busy()) { refuse("a run is in progress (one run at a time)"); return false; }
	remote_run_record r;
	if (!load_run_record(run_id, r)) { refuse("no remote run " + run_id); return false; }
	// the profile of the run (as it was at its start)
	remote_profile cur;
	if (find_profile(r.profile.name, cur) && cur == r.profile) set_host(r.profile.name);
	else
	{
		m_ctrl->set_backend(new ssh_backend(r.profile));
		m_remote = true;
		m_inprocess = false;
		m_profile = r.profile;
		update_host_ui();
		update_version();
		emit host_changed(host());
	}
	QString why;
	if (!m_ctrl->attach_run(run_id, r.fifo, why)) { refuse(why); return false; }
	m_remote_run = run_id;
	m_out_folder = r.output_folder;
	m_out_base = r.output_base;
	m_config_used = r.config;
	m_lines.clear();
	m_log->clear();
	append_log("$ (re-attach) ssh " + r.profile.destination() + ": run " + run_id + " in " + r.run_dir, "#404080");
	m_cfg_label->setText("configuration: copy of " + r.config + " in " + r.run_dir);
	m_status->setText("running (re-attached) ...");
	m_status->setStyleSheet("");
	m_copy->setEnabled(false);
	m_tick->start();
	update_buttons();
	emit busy_changed(true);
	return true;
}

void run_panel::set_notice(const QString &text)
{
	m_notice->setText(text);
	m_notice->setVisible(!text.isEmpty());
}

QString run_panel::notice_text() const { return m_notice->text(); }

} // namespace dmgui
