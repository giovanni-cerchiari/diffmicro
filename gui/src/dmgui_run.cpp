/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_run.h"
#include "dmgui_config.h"

#include <QCheckBox>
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
		if (m_backend && m_backend->running())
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

bool run_controller::start_job(job j, const QString &program, const QStringList &args, const QString &working_dir, QString &error)
{
	if (busy()) { error = "a run is in progress"; return false; }
	const QFileInfo fi(program);
	if (program.isEmpty() || !fi.exists() || !fi.isExecutable() || fi.isDir())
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
	if (!m_backend->start(req))
	{
		m_job = job::NONE;
		m_status = run_status::FAILED_TO_START;
		error = "the backend is busy";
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
	return start_job(job::RUN, program, run_arguments(config_file, force_start), working_dir, error);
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
	m_kill_timer->start(m_stop_timeout_ms);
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

	QGroupBox *gp = new QGroupBox("diffmicro executable", this);
	QGridLayout *gpl = new QGridLayout(gp);
	m_exe = new QLineEdit(gp);
	m_exe->setPlaceholderText("path of the diffmicro program (default: next to diffmicro-gui, else on PATH)");
	QPushButton *browse = new QPushButton("...", gp);
	browse->setMaximumWidth(34);
	QPushButton *def = new QPushButton("default", gp);
	m_version = new QLabel(gp);
	gpl->addWidget(m_exe, 0, 0);
	gpl->addWidget(browse, 0, 1);
	gpl->addWidget(def, 0, 2);
	gpl->addWidget(m_version, 1, 0, 1, 3);
	lay->addWidget(gp);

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
	buttons->addWidget(m_run);
	buttons->addWidget(m_stop);
	buttons->addWidget(m_check);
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
		if (!check_job && !m_ctrl->progress().errors().isEmpty()) text += "\nerror: " + m_ctrl->progress().errors().join("; ");
		const char *colour = (s == run_status::OK) ? "#207020" : (s == run_status::STOPPED ? "#9a5800" : "#b00020");
		m_status->setText(text);
		m_status->setStyleSheet(QString("color: %1;").arg(colour));
		append_log(QString("---- %1, %2 ----").arg(text.section('\n', 0, 0)).arg(QDateTime::currentDateTime().toString("yyyy-MM-dd hh:mm:ss")), colour);
		update_buttons();
		emit busy_changed(false);
		if (!check_job && s == run_status::OK && m_open_results->isChecked() && !m_out_folder.isEmpty())
			emit results_ready(m_out_folder, m_out_base);
	});
	connect(m_model, &config_model::changed, this, [this]() { update_buttons(); });
	connect(m_form, &config_form::validated, this, [this]() { update_buttons(); });

	set_diffmicro_path(default_diffmicro_path());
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
	if (!QDir::isAbsolutePath(m_out_folder)) m_out_folder = QDir(working_dir).absoluteFilePath(m_out_folder);
	return true;
}

bool run_panel::run()
{
	if (m_ctrl->busy()) { refuse("a run is in progress (one run at a time)"); return false; }
	QString cfg, wd, why;
	bool fifo = true, force = false;
	if (!prepare(cfg, wd, fifo, force, why)) { refuse(why); return false; }
	if (!m_ctrl->start_run(diffmicro_path(), cfg, wd, fifo, force, why)) { refuse(why); return false; }
	m_config_used = cfg;
	m_lines.clear();
	m_log->clear();
	append_log("$ " + diffmicro_path() + " " + m_ctrl->arguments().join(' ') + "   (in " + wd + ")", "#404080");
	m_cfg_label->setText(cfg == m_model->path() ? ("configuration: " + cfg)
		: ("configuration: unsaved changes, run from a copy: " + cfg + " (the file of the form is not changed)"));
	m_status->setText("running ...");
	m_status->setStyleSheet("");
	m_tick->start();
	update_buttons();
	emit busy_changed(true);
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
	if (!m_ctrl->start_check(diffmicro_path(), cfg, wd, why)) { refuse(why); return false; }
	m_config_used = cfg;
	m_lines.clear();
	m_log->clear();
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
	m_status->setText(QString("stopping ... (SIGTERM sent; killed after %1 s if still running)").arg(m_ctrl->stop_timeout() / 1000.0));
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
	if (!busy)
	{
		const bool ok = m_form->last_result().ok;
		m_run->setToolTip(ok ? "run diffmicro on the configuration of the form"
		                     : "the configuration is invalid: see the messages on the Configuration page");
	}
}

} // namespace dmgui
