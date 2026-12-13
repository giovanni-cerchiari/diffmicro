/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_ssh_backend.h"

#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QTimer>

#include <algorithm>

namespace dmgui {

ssh_backend::ssh_backend(const remote_profile &p, QObject *parent) : run_backend(parent), m_profile(p)
{
	m_retry = new QTimer(this);
	m_retry->setSingleShot(true);
	connect(m_retry, &QTimer::timeout, this, [this]() { if (m_phase == WAITING) begin_follow(); });
}

ssh_backend::~ssh_backend()
{
	// the GUI is closing: only the local ssh processes end, the remote run goes on
	if (m_proc)
	{
		m_proc->disconnect(this);
		if (m_phase == STARTING)
		{
			// the run may be starting remotely: wait for its process id so that the record allows a re-attach
			m_proc->waitForFinished(30000);
			const QString out = QString::fromLocal8Bit(m_proc->readAllStandardOutput());
			const QRegularExpressionMatch mp = QRegularExpression("^@@dmgui-pid (\\d+)", QRegularExpression::MultilineOption).match(out);
			const QRegularExpressionMatch md = QRegularExpression("^@@dmgui-dir (.*)$", QRegularExpression::MultilineOption).match(out);
			if (mp.hasMatch() && md.hasMatch())
			{
				m_record.pid = mp.captured(1).toLongLong();
				m_record.run_dir = md.captured(1);
				save_run_record(m_record);
			}
		}
		m_proc->kill();
		m_proc->waitForFinished(2000);
		delete m_proc;
	}
}

QProcess *ssh_backend::new_ssh(const QString &script, bool allow_sharing)
{
	QProcess *p = new QProcess(this);
	m_proc = p;
	m_err.clear();
	p->setProgram(ssh_program());
	p->setArguments(ssh_arguments(m_profile, script, allow_sharing));
	connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError e) {
		if (p != m_proc || e != QProcess::FailedToStart) return;
		const QString why = explain_ssh_failure(-1, QString(), m_profile.destination(), true);
		m_proc = nullptr;
		p->deleteLater();
		if (m_phase == FOLLOWING) { connection_problem(why); return; }
		m_phase = IDLE;
		m_override = run_status::CONNECTION_FAILED;
		m_override_note = why;
		emit failed_to_start(why);
	});
	return p;
}

void ssh_backend::feed(const QByteArray &data, bool is_stderr, bool flush)
{
	const int k = is_stderr ? 1 : 0;
	m_partial[k] += data;
	int start = 0;
	for (;;)
	{
		const int e = m_partial[k].indexOf('\n', start);
		if (e < 0) break;
		QByteArray line = m_partial[k].mid(start, e - start);
		if (line.endsWith('\r')) line.chop(1);
		emit output_line(QString::fromLocal8Bit(line), is_stderr);
		start = e + 1;
	}
	m_partial[k].remove(0, start);
	if (flush && !m_partial[k].isEmpty())
	{
		emit output_line(QString::fromLocal8Bit(m_partial[k]), is_stderr);
		m_partial[k].clear();
	}
}

void ssh_backend::finish(int code, bool normal)
{
	feed(QByteArray(), false, true);
	feed(QByteArray(), true, true);
	m_phase = IDLE;
	emit finished(code, normal);
}

run_status ssh_backend::override_status(QString &note) const
{
	note = m_override_note;
	return m_override;
}

//------------------------------------------------------------------------------------------------
// start

bool ssh_backend::start(const run_request &req)
{
	if (running()) return false;
	m_req = req;
	m_partial[0].clear();
	m_partial[1].clear();
	m_override = run_status::NOT_STARTED;
	m_override_note.clear();
	m_pid = 0;
	m_rx = 0;
	m_attempts = 0;
	m_stop_pending = 0;
	m_term_deferred = false;
	m_record = remote_run_record();
	const QString problem = m_profile.problem();
	const QString cfg = req.arguments.isEmpty() ? QString() : req.arguments.last();
	QFile f(cfg);
	QByteArray content;
	QString why;
	if (!problem.isEmpty()) why = "remote profile: " + problem;
	else if (cfg.isEmpty() || !f.open(QIODevice::ReadOnly)) why = "cannot read the configuration " + cfg;
	else content = f.readAll();
	if (!why.isEmpty())
	{
		m_override = run_status::CONNECTION_FAILED;
		m_override_note = why;
		QTimer::singleShot(0, this, [this, why]() { emit failed_to_start(why); });
		m_phase = STARTING;   // until the signal
		QTimer::singleShot(0, this, [this]() { m_phase = IDLE; });
		return true;
	}

	if (req.arguments.size() == 2 && req.arguments.first() == "--check")
	{
		// diffmicro --check on the remote computer, configuration on the standard input
		m_phase = CHECKING;
		QProcess *p = new_ssh(script_check(m_profile, QFileInfo(cfg).fileName()));
		connect(p, &QProcess::readyReadStandardOutput, this, [this, p]() { if (p == m_proc) feed(p->readAllStandardOutput(), false, false); });
		connect(p, &QProcess::readyReadStandardError, this, [this, p]() {
			if (p != m_proc) return;
			const QByteArray b = p->readAllStandardError();
			m_err += b;
			feed(b, true, false);
		});
		connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p](int code, QProcess::ExitStatus st) {
			if (p != m_proc) return;
			feed(p->readAllStandardOutput(), false, false);
			feed(p->readAllStandardError(), true, false);
			m_proc = nullptr;
			p->deleteLater();
			if (st == QProcess::NormalExit && is_sharing_failure(code, QString::fromLocal8Bit(m_err)) &&
				disable_connection_sharing(m_profile, QString::fromLocal8Bit(m_err)))
			{
				// the check again, without the connection sharing
				emit output_line(connection_sharing_note(m_profile) + ": checking again without it", true);
				m_phase = IDLE;
				start(m_req);
				return;
			}
			const QString why = explain_ssh_failure(code, QString::fromLocal8Bit(m_err), m_profile.destination());
			if (st != QProcess::NormalExit || !why.isEmpty() || code >= 90)
			{
				m_override = run_status::CONNECTION_FAILED;
				m_override_note = why.isEmpty() ? QString("remote command failed (exit code %1)").arg(code) : why;
			}
			finish(code, st == QProcess::NormalExit);
		});
		p->start();
		p->write(content);
		p->closeWriteChannel();
		return true;
	}

	// a run: copy + detached start
	QStringList args = req.arguments;
	args.removeLast();
	m_record.id = new_run_id();
	m_record.profile = m_profile;
	m_record.run_dir = remote_run_dir(m_profile, m_record.id);
	m_record.started = QDateTime::currentDateTime();
	m_record.config = QFileInfo(cfg).absoluteFilePath();
	m_record.fifo = req.fifo;
	m_record.output_folder = req.output_folder;
	m_record.output_base = req.output_base;
	m_record.state = "running";
	m_phase = STARTING;
	// without connection sharing: a start that failed is never repeated (it may have started the run), so it must
	// not depend on a master connection that may have gone
	QProcess *p = new_ssh(script_start(m_profile, m_record.run_dir, args), false);
	connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p](int code, QProcess::ExitStatus st) {
		if (p != m_proc) return;
		const QString out = QString::fromLocal8Bit(p->readAllStandardOutput());
		const QString err = QString::fromLocal8Bit(p->readAllStandardError());
		m_proc = nullptr;
		p->deleteLater();
		const QRegularExpressionMatch mp = QRegularExpression("^@@dmgui-pid (\\d+)", QRegularExpression::MultilineOption).match(out);
		const QRegularExpressionMatch md = QRegularExpression("^@@dmgui-dir (.*)$", QRegularExpression::MultilineOption).match(out);
		if (st != QProcess::NormalExit || code != 0 || !mp.hasMatch() || !md.hasMatch())
		{
			QString why = explain_ssh_failure(code, err, m_profile.destination());
			if (why.isEmpty()) why = QString("the remote run could not be started (exit code %1)%2").arg(code)
				.arg(err.trimmed().isEmpty() ? QString() : (": " + err.trimmed()));
			m_phase = IDLE;
			m_override = run_status::CONNECTION_FAILED;
			m_override_note = why;
			emit failed_to_start(why);
			return;
		}
		m_pid = mp.captured(1).toLongLong();
		m_record.pid = m_pid;
		m_record.run_dir = md.captured(1).trimmed();
		save_run_record(m_record);
		emit started();
		emit output_line(QString("remote run %1 on %2: process %3, folder %4").arg(m_record.id, m_profile.destination())
			.arg(m_pid).arg(m_record.run_dir), false);
		begin_follow();
		if (2 == m_stop_pending) send_signal("KILL");
		else if (1 == m_stop_pending) request_term();
	});
	p->start();
	p->write(content);
	p->closeWriteChannel();
	return true;
}

bool ssh_backend::attach(const QString &run_id)
{
	if (running()) return false;
	remote_run_record r;
	if (!load_run_record(run_id, r) || r.pid <= 0 || r.run_dir.isEmpty()) return false;
	m_record = r;
	m_profile = r.profile;
	m_pid = r.pid;
	m_rx = 0;
	m_term_deferred = false;
	m_attempts = 0;
	m_partial[0].clear();
	m_partial[1].clear();
	m_override = run_status::NOT_STARTED;
	m_override_note.clear();
	m_phase = FOLLOWING;
	QTimer::singleShot(0, this, [this]() {
		emit started();
		emit output_line(QString("re-attached to the remote run %1 on %2: process %3, folder %4").arg(m_record.id, m_profile.destination())
			.arg(m_pid).arg(m_record.run_dir), false);
		begin_follow();
	});
	return true;
}

//------------------------------------------------------------------------------------------------
// following the log

void ssh_backend::begin_follow()
{
	m_phase = FOLLOWING;
	m_end_rc.clear();
	m_end_size = -1;
	QProcess *p = new_ssh(script_follow(m_record.run_dir, m_pid, m_rx));
	connect(p, &QProcess::readyReadStandardOutput, this, [this, p]() {
		if (p != m_proc) return;
		const QByteArray b = p->readAllStandardOutput();
		m_rx += b.size();
		if (m_term_deferred && (0 < m_rx)) { m_term_deferred = false; send_signal("TERM"); }
		feed(b, false, false);
	});
	connect(p, &QProcess::readyReadStandardError, this, [this, p]() { if (p == m_proc) m_err += p->readAllStandardError(); });
	connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p](int code, QProcess::ExitStatus st) {
		if (p != m_proc) return;
		const QByteArray b = p->readAllStandardOutput();
		m_rx += b.size();
		feed(b, false, false);
		m_err += p->readAllStandardError();
		m_proc = nullptr;
		p->deleteLater();
		follow_ended(code, st);
	});
	p->start();
	p->closeWriteChannel();
}

void ssh_backend::follow_ended(int code, QProcess::ExitStatus st)
{
	const QString err = QString::fromLocal8Bit(m_err);
	const QRegularExpressionMatch m = QRegularExpression("@@dmgui-end rc=(\\S+) size=\\s*(\\d+)").match(err);
	// other remote messages (not ssh's own): shown as errors
	for (const QString &l : err.split('\n', Qt::SkipEmptyParts))
		if (!l.startsWith("@@dmgui-end") && l.startsWith("dmgui:")) emit output_line(l.trimmed(), true);
	if (!m.hasMatch())
	{
		if (st == QProcess::NormalExit && code == REMOTE_NO_RUN_FOLDER)
		{
			m_end_rc = "none";
			m_record.state = "missing";
			save_run_record(m_record);
			m_override = run_status::KILLED;
			m_override_note = "the remote run folder " + m_record.run_dir + " does not exist (removed?)";
			finish(-1, false);
			return;
		}
		if (is_sharing_failure(code, err)) disable_connection_sharing(m_profile, err);   // the reconnection goes without it
		QString why = explain_ssh_failure(code, err, m_profile.destination());
		if (why.isEmpty()) why = QString("the connection to %1 ended (exit code %2)").arg(m_profile.destination()).arg(code);
		connection_problem(why);
		return;
	}
	m_attempts = 0;
	m_end_rc = m.captured(1);
	m_end_size = m.captured(2).toLongLong();
	if (m_rx < m_end_size)
	{
		// the end of the log was not received through tail: fetch it
		m_phase = FETCHING_REST;
		QProcess *p = new_ssh(script_log_from(m_record.run_dir, m_rx));
		connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p](int, QProcess::ExitStatus) {
			if (p != m_proc) return;
			const QByteArray b = p->readAllStandardOutput();
			m_rx += b.size();
			feed(b, false, false);
			m_proc = nullptr;
			p->deleteLater();
			complete();
		});
		p->start();
		p->closeWriteChannel();
		return;
	}
	complete();
}

void ssh_backend::complete()
{
	bool ok = false;
	const int rc = m_end_rc.toInt(&ok);
	if (!ok)
	{
		m_record.state = "lost";
		m_record.exit_code = -1;
		save_run_record(m_record);
		m_override = run_status::KILLED;
		m_override_note = "the remote process ended without an exit code (killed with its wrapper, or the computer restarted): "
			".part / _partial.tmp files may be left in the output folder";
		finish(-1, false);
		return;
	}
	m_record.state = "finished";
	m_record.exit_code = rc;
	save_run_record(m_record);
	// the wrapper's $? : 128 + n when diffmicro was ended by signal n
	if (rc > 128) finish(rc, false);
	else finish(rc, true);
}

void ssh_backend::connection_problem(const QString &why)
{
	if (m_attempts < m_max_attempts)
	{
		++m_attempts;
		emit output_line(QString("%1; reconnecting in %2 s (attempt %3 of %4)").arg(why).arg(m_retry_ms / 1000.0).arg(m_attempts).arg(m_max_attempts), true);
		m_phase = WAITING;
		m_retry->start(m_retry_ms);
		return;
	}
	m_override = run_status::CONNECTION_LOST;
	m_override_note = why + ". The run goes on on " + m_profile.host + ": re-attach with Run > Remote runs (run " + m_record.id + ")";
	finish(-1, false);
}

//------------------------------------------------------------------------------------------------
// stop

void ssh_backend::send_signal(const QString &sig)
{
	if (m_pid <= 0 || m_record.run_dir.isEmpty()) return;
	// a separate process: the follow goes on and sees the end of the run
	QProcess *p = new QProcess(this);
	connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p, sig](int code, QProcess::ExitStatus) {
		const QString err = QString::fromLocal8Bit(p->readAllStandardError()).trimmed();
		const QString out = QString::fromLocal8Bit(p->readAllStandardOutput()).trimmed();
		if (is_sharing_failure(code, err) && disable_connection_sharing(m_profile, err))
		{
			p->deleteLater();
			send_signal(sig);   // again, without the connection sharing (the script checks that the run is still going)
			return;
		}
		if (code != 0)
		{
			QString why = explain_ssh_failure(code, err, m_profile.destination());
			emit output_line("remote kill -" + sig + " failed: " + (why.isEmpty() ? err : why), true);
		}
		else if (!out.isEmpty()) emit output_line(out, true);
		p->deleteLater();
	});
	connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError e) {
		if (e == QProcess::FailedToStart) { emit output_line(explain_ssh_failure(-1, QString(), m_profile.destination(), true), true); p->deleteLater(); }
	});
	p->start(ssh_program(), ssh_arguments(m_profile, script_signal(m_record.run_dir, m_pid, sig)));
	p->closeWriteChannel();
}

void ssh_backend::request_term()
{
	if (0 < m_rx) { send_signal("TERM"); return; }
	if (m_term_deferred) return;
	m_term_deferred = true;
	const qint64 pid = m_pid;
	QTimer::singleShot(stop_defer_max_ms, this, [this, pid]() {
		if (m_term_deferred && (pid == m_pid) && running()) { m_term_deferred = false; send_signal("TERM"); }
	});
}

void ssh_backend::request_stop()
{
	if (m_phase == STARTING) m_stop_pending = std::max(m_stop_pending, 1);
	else if (m_phase == FOLLOWING || m_phase == WAITING || m_phase == FETCHING_REST) request_term();
	else if (m_phase == CHECKING && m_proc) m_proc->kill();
}

void ssh_backend::kill()
{
	if (m_phase == STARTING) m_stop_pending = 2;
	else if (m_phase == FOLLOWING || m_phase == WAITING || m_phase == FETCHING_REST) send_signal("KILL");
	else if (m_phase == CHECKING && m_proc) m_proc->kill();
}

} // namespace dmgui
