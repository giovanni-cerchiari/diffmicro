/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_run.h: running diffmicro from the GUI: execution model (a) of the GUI plan, a separate process (this computer or a
remote one), and (b), the computation in a thread of this program (DIFFMICRO_GUI_INPROCESS builds, dmgui_inprocess.h).
run_controller drives one process at a time through a run_backend (dmgui_backend.h) and turns its output and exit
code into progress and a final status; run_panel is the page of the main window (executable, Run / Stop / Check,
progress per stage and overall, elapsed time, log).

Configuration used by a run: the file itself when it is saved and unchanged; otherwise (unsaved changes or a new
document) a copy of the form's content written to a temporary folder (deleted at the next run and when the GUI
closes): the user's file is never written without a Save. The working directory is the folder of the file (or the
current one), so that relative paths mean the same as in the form.
*/
#ifndef DMGUI_RUN_H
#define DMGUI_RUN_H

#include "dmgui_backend.h"
#include "dmgui_progress.h"
#include "dmgui_remote.h"

#include <QElapsedTimer>
#include <QMap>
#include <QPointer>
#include <QVector>
#include <QWidget>

#include <memory>

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QCheckBox;
class QTimer;
class QTemporaryDir;
class QComboBox;

namespace dmgui {

class config_model;
class config_form;
class live_view;

class run_controller : public QObject
{
	Q_OBJECT
public:
	enum class job { NONE, RUN, CHECK };

	explicit run_controller(QObject *parent = nullptr);
	/*!Replaces the backend (owned by the controller). Not while busy.*/
	void set_backend(run_backend *b);
	run_backend *backend() const { return m_backend; }

	/*!Arguments of a run: --progress --no-wait [--set start=1] <config>.*/
	static QStringList run_arguments(const QString &config_file, bool force_start);
	/*!Starts "diffmicro --progress --no-wait <config_file>"; fifo selects the expected stages. false (and error)
	if busy or the program does not exist.*/
	bool start_run(const QString &program, const QString &config_file, const QString &working_dir, bool fifo,
		bool force_start, QString &error);
	/*!Starts "diffmicro --check <config_file>".*/
	bool start_check(const QString &program, const QString &config_file, const QString &working_dir, QString &error);
	/*!Output folder and base name of the next run (kept in the record of a remote run).*/
	void set_run_outputs(const QString &folder, const QString &base) { m_out_folder = folder; m_out_base = base; }
	/*!Follows a run started earlier (remote backend: run id of a record); fifo: expected stages.*/
	bool attach_run(const QString &run_id, bool fifo, QString &error);
	/*!SIGTERM, then SIGKILL after the stop timeout.*/
	void stop();
	void set_stop_timeout(int ms) { m_stop_timeout_ms = ms; }
	int stop_timeout() const { return m_stop_timeout_ms; }

	bool busy() const { return m_job != job::NONE; }
	job current_job() const { return m_job; }
	job last_job() const { return m_last_job; }
	bool stop_requested() const { return m_stop_requested; }
	const run_progress &progress() const { return m_progress; }
	run_status status() const { return m_status; }
	/*!remark on the final status (killed, @done different from the exit code, ...)*/
	const QString &status_note() const { return m_note; }
	int exit_code() const { return m_exit_code; }
	/*!ms since the start (final value after the end)*/
	qint64 elapsed_ms() const;
	const QStringList &arguments() const { return m_args; }
	const QString &program() const { return m_program; }
	/*!stdout and stderr of the last job*/
	const QStringList &output() const { return m_output; }

signals:
	void started();
	void output_line(const QString &line, bool is_stderr);
	void progress_changed();
	void finished(dmgui::run_status status);

private:
	bool start_job(job j, const QString &program, const QStringList &args, const QString &working_dir, QString &error,
		const QString &attach_id = QString());
	void on_finished(int code, bool normal_exit);
	run_backend *m_backend = nullptr;
	job m_job = job::NONE, m_last_job = job::NONE;
	run_progress m_progress;
	run_status m_status = run_status::NOT_STARTED;
	QString m_note;
	int m_exit_code = -1;
	bool m_stop_requested = false;
	bool m_killed = false;
	int m_stop_timeout_ms = 15000;
	QTimer *m_kill_timer = nullptr;
	QElapsedTimer m_clock;
	qint64 m_elapsed_final = 0;
	QStringList m_args, m_output;
	QString m_program;
	QString m_out_folder, m_out_base;
	bool m_fifo = true;
};

/*!Default executable: "diffmicro" next to the GUI, else the first one on PATH, else "".*/
QString default_diffmicro_path();

class run_panel : public QWidget
{
	Q_OBJECT
public:
	run_panel(config_model *model, config_form *form, QWidget *parent = nullptr);
	~run_panel() override;

	run_controller *controller() const { return m_ctrl; }
	QString diffmicro_path() const;
	void set_diffmicro_path(const QString &p);
	/*!Validates, writes the configuration if needed and starts the run. false if refused (reason in the status
	line and the log).*/
	bool run();
	bool check();
	void stop();
	/*!configuration file of the last run / check*/
	const QString &config_used() const { return m_config_used; }
	QString status_text() const;
	/*!text of the log pane (with the filter of "show @progress / @result lines")*/
	QString log_text() const;
	void set_show_protocol_lines(bool on);
	QProgressBar *stage_bar(const QString &stage) const { return m_bars.value(stage); }
	QProgressBar *overall_bar() const { return m_overall; }
	bool open_results_when_done() const;
	void set_open_results_when_done(bool on);

	//---- where diffmicro runs: in this program (inprocess_backend, DIFFMICRO_GUI_INPROCESS builds), this computer in a
	//     separate process (local_backend), or a remote profile (ssh_backend, Phase 2.5)
	/*!"" = this computer (in this program or in a separate process), else the name of the remote profile*/
	QString host() const;
	/*!"inprocess", "process" (this computer, separate process) or "remote"*/
	QString execution() const;
	/*!true if the computation can run in this program (built with DIFFMICRO_GUI_INPROCESS)*/
	static bool inprocess_available();
	/*!Runs the computation in this program (live views), or (false) in a separate process on this computer.
	false if not available or busy.*/
	bool set_inprocess(bool on);
	bool inprocess() const { return m_inprocess; }
	/*!The Live page fed by in-process runs (set by the main window, before set_inprocess)*/
	void set_live_view(live_view *v);
	bool remote() const { return m_remote; }
	const remote_profile &profile() const { return m_profile; }
	/*!Chooses where the runs go (not while busy; false if the profile is unknown).*/
	bool set_host(const QString &profile_name);
	/*!Reads the profiles again (after the profiles dialog); keeps the choice if the profile still exists.*/
	void reload_profiles();
	/*!Remote: test_connection on the profile; the result is shown under the host choice.*/
	bool test_connection_now();
	/*!text under the executable / host (version or connection test)*/
	QString version_text() const;
	/*!Follows a remote run of a record in this page (re-attach).*/
	bool attach_remote(const QString &run_id);
	/*!id of the last remote run started or attached here ("" if none)*/
	const QString &last_remote_run() const { return m_remote_run; }
	QPushButton *copy_results_button() const { return m_copy; }
	/*!a line above the log (e.g. remote runs left running at the last exit)*/
	void set_notice(const QString &text);
	QString notice_text() const;

signals:
	/*!a run finished with status ok: output folder and output base name*/
	void results_ready(const QString &folder, const QString &base);
	void busy_changed(bool busy);
	/*!a run in this program started with GRAPH_MODE 1 in its configuration: the Live page should be shown*/
	void live_requested();
	void diffmicro_path_changed(const QString &path);
	/*!the host choice changed ("" = this computer)*/
	void host_changed(const QString &profile_name);
	/*!the execution changed (see execution())*/
	void execution_changed(const QString &execution);
	void profiles_requested();
	void remote_runs_requested();
	/*!"Copy results..." of a remote run*/
	void copy_results_requested(const QString &run_id);

private:
	bool prepare(QString &config_file, QString &working_dir, bool &fifo, bool &force_start, QString &why);
	void refuse(const QString &why);
	void append_log(const QString &line, const QString &colour = QString());
	void update_progress();
	void update_buttons();
	void update_version();
	void tick();
	config_model *m_model;
	config_form *m_form;
	run_controller *m_ctrl;
	std::unique_ptr<QTemporaryDir> m_tmp;
	QString m_config_used;
	QString m_out_folder, m_out_base;
	QLineEdit *m_exe = nullptr;
	QLabel *m_version = nullptr;
	QPushButton *m_run = nullptr, *m_stop = nullptr, *m_check = nullptr;
	QCheckBox *m_open_results = nullptr;
	QLabel *m_status = nullptr;
	QLabel *m_elapsed = nullptr;
	QLabel *m_cfg_label = nullptr;
	QMap<QString, QProgressBar *> m_bars;
	QMap<QString, QLabel *> m_bar_labels;
	QProgressBar *m_overall = nullptr;
	QPlainTextEdit *m_log = nullptr;
	QCheckBox *m_show_protocol = nullptr;
	/*!lines of the job (text, is_stderr), for redrawing the log when the filter changes*/
	QVector<QPair<QString, bool>> m_lines;
	void append_output(const QString &line, bool is_stderr);
	QTimer *m_tick = nullptr;
	QComboBox *m_host = nullptr;
	QWidget *m_local_row = nullptr;
	QLabel *m_remote_label = nullptr;
	QPushButton *m_test = nullptr, *m_copy = nullptr;
	QLabel *m_notice = nullptr;
	remote_profile m_profile;
	bool m_remote = false;
	bool m_inprocess = false;
	live_view *m_live = nullptr;
	QString m_remote_run;
	QString m_version_remote;
	void update_host_ui();
};

} // namespace dmgui

#endif
