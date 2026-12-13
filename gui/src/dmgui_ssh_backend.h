/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_ssh_backend.h: run_backend that runs diffmicro on another computer over ssh (dmgui_remote.h).

A run: one ssh call copies the configuration into a new run folder and starts diffmicro detached (script_start;
the remote process id and folder are saved in a run record), then a second one follows log.txt (script_follow) until
the run has ended: its lines are the output_line signals, exactly as diffmicro writes them, so the controller parses
the same @progress / @result / @done lines as for a local run. The exit code is the one the remote wrapper wrote (rc).
If the connection drops, the backend reconnects and continues from the last byte received; if it cannot, the run
ends here with status "connection lost" while it goes on remotely (re-attach later: attach()).
Stop / kill: kill -TERM / -KILL of the remote process over ssh. Deleting the backend (GUI closed) ends only the local
ssh processes: the remote run continues.
A check: one ssh call, configuration on the standard input, diffmicro --check in the work folder.
*/
#ifndef DMGUI_SSH_BACKEND_H
#define DMGUI_SSH_BACKEND_H

#include "dmgui_backend.h"
#include "dmgui_remote.h"

#include <QPointer>

class QTimer;

namespace dmgui {

class ssh_backend : public run_backend
{
	Q_OBJECT
public:
	explicit ssh_backend(const remote_profile &p, QObject *parent = nullptr);
	~ssh_backend() override;
	QString name() const override { return "ssh " + m_profile.destination(); }
	bool is_local() const override { return false; }
	/*!req.arguments: "--check <cfg>" (a check) or the run arguments ending with the local configuration file, which
	is copied to the remote run folder. req.program is not used (the profile's diffmicro is).*/
	bool start(const run_request &req) override;
	/*!Follows the run of a record (re-attach after a restart or a lost connection).*/
	bool attach(const QString &run_id) override;
	void request_stop() override;
	void kill() override;
	bool running() const override { return m_phase != IDLE; }
	qint64 process_id() const override { return m_pid; }
	run_status override_status(QString &note) const override;

	const remote_profile &profile() const { return m_profile; }
	/*!id of the current / last run ("" for a check)*/
	const QString &run_id() const { return m_record.id; }
	const remote_run_record &record() const { return m_record; }
	/*!bytes of log.txt received*/
	qint64 log_bytes() const { return m_rx; }
	/*!reconnection after a dropped connection: attempts and delay (default 20 x 3 s)*/
	void set_reconnect(int attempts, int delay_ms) { m_max_attempts = attempts; m_retry_ms = delay_ms; }

private:
	enum phase_t { IDLE, CHECKING, STARTING, FOLLOWING, WAITING, FETCHING_REST };
	QProcess *new_ssh(const QString &script, bool allow_sharing = true);
	void begin_follow();
	void follow_ended(int code, QProcess::ExitStatus st);
	void complete();
	void connection_problem(const QString &why);
	void feed(const QByteArray &data, bool is_stderr, bool flush);
	void send_signal(const QString &sig);
	void finish(int code, bool normal);

	remote_profile m_profile;
	run_request m_req;
	phase_t m_phase = IDLE;
	QPointer<QProcess> m_proc;
	QByteArray m_partial[2];
	QByteArray m_err;
	remote_run_record m_record;
	qint64 m_pid = 0;
	qint64 m_rx = 0;
	QString m_end_rc;
	qint64 m_end_size = -1;
	int m_attempts = 0, m_max_attempts = 20, m_retry_ms = 3000;
	/*!stop asked while the run was starting: 1 TERM, 2 KILL (sent once the process id is known)*/
	int m_stop_pending = 0;
	/*!TERM asked before any byte of the log was received: sent with the first bytes, at the latest after
	stop_defer_max_ms (the remote program may still be loading its libraries, see local_backend)*/
	bool m_term_deferred = false;
	void request_term();
	QTimer *m_retry = nullptr;
	run_status m_override = run_status::NOT_STARTED;
	QString m_override_note;
};

} // namespace dmgui

#endif
