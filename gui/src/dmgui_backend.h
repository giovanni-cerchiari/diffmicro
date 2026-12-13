/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_backend.h: how a diffmicro run is started and stopped. The GUI talks only to the abstract run_backend:
the local backend (QProcess, a separate process); a remote backend (ssh, Phase 2.5 of the GUI plan) implements the same
interface (ssh_backend, dmgui_ssh_backend.h: detached remote run, lines = the remote log followed over ssh,
request_stop = remote kill of the process id); with the CMake option DIFFMICRO_GUI_INPROCESS also the computation in a
thread of this program (inprocess_backend, dmgui_inprocess.h: lines = the engine's text output, request_stop = the
engine's stop flag, live views).
*/
#ifndef DMGUI_BACKEND_H
#define DMGUI_BACKEND_H

#include <QObject>
#include <QProcess>
#include <QString>
#include <QStringList>
#include <QTemporaryDir>

#include <memory>

#include "dmgui_progress.h"

namespace dmgui {

/*!What to start.*/
struct run_request
{
	/*!the diffmicro executable (local path, or the path on the remote host)*/
	QString program;
	/*!arguments; the last one is the configuration file (a remote backend copies it to the other computer)*/
	QStringList arguments;
	/*!working directory of the process ("" = the GUI's): relative paths of user.txt are resolved there*/
	QString working_dir;
	/*!for the record of a remote run: FIFO (expected stages), output folder and base name of the outputs*/
	bool fifo = true;
	QString output_folder, output_base;
};

/*!A way to run diffmicro. One process at a time. Every signal is emitted in the GUI thread.
Order of the signals of a run: started (or failed_to_start, and nothing else), any number of output_line,
finished (once; all output lines come before it).*/
class run_backend : public QObject
{
	Q_OBJECT
public:
	explicit run_backend(QObject *parent = nullptr) : QObject(parent) {}
	~run_backend() override {}
	/*!"local", "ssh <host>", ...*/
	virtual QString name() const = 0;
	/*!Starts the process; false if one is running (nothing started).*/
	virtual bool start(const run_request &req) = 0;
	/*!Asks the program to stop cleanly (SIGTERM: diffmicro removes its temporary files and exits with code 3).*/
	virtual void request_stop() = 0;
	/*!Ends the process at once (SIGKILL): .part files may be left (the next run overwrites them).*/
	virtual void kill() = 0;
	virtual bool running() const = 0;
	/*!process id (0 if none)*/
	virtual qint64 process_id() const = 0;
	/*!false for a backend running diffmicro on another computer (the program path is then not checked here)*/
	virtual bool is_local() const { return true; }
	/*!false for a backend that does not start a program (the computation in this process: inprocess_backend); the
	program path is then not checked*/
	virtual bool uses_program() const { return true; }
	/*!false if kill() cannot end a run (the computation in this process): the controller then only waits after a stop*/
	virtual bool can_kill() const { return true; }
	/*!Follows a run started earlier (remote runs: re-attach). false if not supported / unknown run.*/
	virtual bool attach(const QString &run_id) { Q_UNUSED(run_id); return false; }
	/*!After finished: a status that replaces the one from the exit code (remote: connection failed / lost),
	NOT_STARTED if none; note: the explanation.*/
	virtual run_status override_status(QString &note) const { note.clear(); return run_status::NOT_STARTED; }

signals:
	void started();
	void failed_to_start(const QString &reason);
	/*!one line of the standard output (is_stderr false) or error; without the line end*/
	void output_line(const QString &line, bool is_stderr);
	/*!normal_exit false: ended by a signal (crash, kill); exit_code is then meaningless*/
	void finished(int exit_code, bool normal_exit);
};

/*!Runs diffmicro on this computer with QProcess.
Stop: QProcess::terminate(), i.e. SIGTERM, on Linux / macOS. On Windows terminate() posts WM_CLOSE, which a console
program never receives: there the program is started with "--stop-file <temporary folder>/stop" (before the
configuration argument) and a stop creates that file; diffmicro polls it every 0.1 s and stops as for SIGTERM
(exit code 3). The temporary folder is removed when the process has ended. Stop-file mode also on other systems with
the environment variable DMGUI_STOP_FILE=1 (tests). kill() is QProcess::kill() (SIGKILL / TerminateProcess).*/
class local_backend : public run_backend
{
	Q_OBJECT
public:
	explicit local_backend(QObject *parent = nullptr);
	~local_backend() override;
	QString name() const override { return "local"; }
	bool start(const run_request &req) override;
	void request_stop() override;
	void kill() override;
	bool running() const override;
	qint64 process_id() const override;
	/*!true: stops through --stop-file (Windows, or DMGUI_STOP_FILE=1), false: SIGTERM*/
	static bool stop_file_mode();
	/*!the stop file of the current / last run ("" in SIGTERM mode)*/
	QString stop_file() const { return m_stop_file; }

private:
	/*!creates the stop file (stop-file mode)*/
	void touch_stop_file();
	std::unique_ptr<QTemporaryDir> m_stop_dir;
	QString m_stop_file;
	void read_channel(QProcess::ProcessChannel ch, bool flush);
	QProcess *m_proc = nullptr;
	void stop_now();
	QByteArray m_partial[2];
	bool m_started = false;
	/*!the program has written something: it is in its main() and handles SIGTERM (see request_stop)*/
	bool m_output_seen = false;
	bool m_stop_deferred = false;
};

/*!A stop asked before the program has written its first output is sent when that output arrives, at the latest after
this time (ms). diffmicro installs its SIGTERM handler only once its libraries are loaded (tens of ms after the start,
diffmicro.cpp early_stop_handlers): a SIGTERM before that would kill it with the default action instead of a clean stop.*/
constexpr int stop_defer_max_ms = 2000;

/*!Runs "<program> <args>" synchronously (for short commands such as --version); returns the exit code, -1 if it
could not be started or timed out. Output: stdout + stderr.*/
int run_short_command(const QString &program, const QStringList &args, QString &output, int timeout_ms = 5000);

} // namespace dmgui

#endif
