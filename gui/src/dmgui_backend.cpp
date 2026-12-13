/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_backend.h"

#include <QDir>
#include <QFile>
#include <QPointer>
#include <QTimer>

namespace dmgui {

local_backend::local_backend(QObject *parent) : run_backend(parent) {}

bool local_backend::stop_file_mode()
{
#ifdef Q_OS_WIN
	return true;
#else
	return qEnvironmentVariable("DMGUI_STOP_FILE") == "1";
#endif
}

void local_backend::touch_stop_file()
{
	if (m_stop_file.isEmpty()) return;
	QFile f(m_stop_file);
	if (f.open(QIODevice::WriteOnly)) f.close();
}

local_backend::~local_backend()
{
	if (m_proc && m_proc->state() != QProcess::NotRunning)
	{
		// the GUI is closing during a run: ask for a clean stop, then make sure the process ends
		if (m_stop_file.isEmpty()) m_proc->terminate();
		else touch_stop_file();
		if (!m_proc->waitForFinished(5000))
		{
			m_proc->kill();
			m_proc->waitForFinished(2000);
		}
	}
}

bool local_backend::start(const run_request &req)
{
	if (running()) return false;
	if (m_proc) m_proc->deleteLater();
	m_proc = new QProcess(this);
	m_partial[0].clear();
	m_partial[1].clear();
	m_started = false;
	m_output_seen = false;
	m_stop_deferred = false;
	m_stop_dir.reset();
	m_stop_file.clear();
	QStringList args = req.arguments;
	if (stop_file_mode())
	{
		// a fresh folder per run: the file cannot exist before the stop request
		m_stop_dir.reset(new QTemporaryDir(QDir(QDir::tempPath()).filePath("diffmicro-gui-stop-XXXXXX")));
		if (m_stop_dir->isValid())
		{
			m_stop_file = QDir::toNativeSeparators(m_stop_dir->filePath("stop"));
			// before the configuration file (the last argument)
			const int at = args.isEmpty() ? 0 : int(args.size()) - 1;
			args.insert(at, m_stop_file);
			args.insert(at, "--stop-file");
		}
	}
	if (!req.working_dir.isEmpty()) m_proc->setWorkingDirectory(req.working_dir);
	QProcess *p = m_proc;
	connect(p, &QProcess::readyReadStandardOutput, this, [this, p]() { if (p == m_proc) read_channel(QProcess::StandardOutput, false); });
	connect(p, &QProcess::readyReadStandardError, this, [this, p]() { if (p == m_proc) read_channel(QProcess::StandardError, false); });
	connect(p, &QProcess::started, this, [this, p]() { if (p == m_proc) { m_started = true; emit started(); } });
	connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError e) {
		if (p != m_proc) return;
		if (e == QProcess::FailedToStart && !m_started) emit failed_to_start(p->errorString());
	});
	connect(p, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, p](int code, QProcess::ExitStatus st) {
		if (p != m_proc) return;
		read_channel(QProcess::StandardOutput, true);
		read_channel(QProcess::StandardError, true);
		m_stop_dir.reset();   // the stop file and its folder (the file name stays readable: stop_file())
		emit finished(code, st == QProcess::NormalExit);
	});
	m_proc->start(req.program, args, QIODevice::ReadOnly);
	return true;
}

void local_backend::read_channel(QProcess::ProcessChannel ch, bool flush)
{
	const int k = (ch == QProcess::StandardOutput) ? 0 : 1;
	m_proc->setReadChannel(ch);
	const QByteArray data = m_proc->readAll();
	m_partial[k] += data;
	if (!data.isEmpty() && !m_output_seen)
	{
		m_output_seen = true;
		if (m_stop_deferred) QTimer::singleShot(0, this, [this]() { if (m_stop_deferred) stop_now(); });
	}
	int start = 0;
	for (;;)
	{
		const int e = m_partial[k].indexOf('\n', start);
		if (e < 0) break;
		QByteArray line = m_partial[k].mid(start, e - start);
		if (line.endsWith('\r')) line.chop(1);
		emit output_line(QString::fromLocal8Bit(line), k == 1);
		start = e + 1;
	}
	m_partial[k].remove(0, start);
	if (flush && !m_partial[k].isEmpty())
	{
		emit output_line(QString::fromLocal8Bit(m_partial[k]), k == 1);
		m_partial[k].clear();
	}
}

void local_backend::request_stop()
{
	if (!running()) return;
	// stop file: read by diffmicro once it runs its main(), no early-signal window to wait for
	if (!m_stop_file.isEmpty()) { touch_stop_file(); return; }
	if (m_output_seen) { stop_now(); return; }
	// nothing written yet: the program may still be loading its libraries, before its SIGTERM handler exists
	m_stop_deferred = true;
	QPointer<QProcess> p(m_proc);
	QTimer::singleShot(stop_defer_max_ms, this, [this, p]() { if (p && p == m_proc && m_stop_deferred) stop_now(); });
}

void local_backend::stop_now()
{
	m_stop_deferred = false;
	if (running()) m_proc->terminate();
}

void local_backend::kill()
{
	if (running()) m_proc->kill();
}

bool local_backend::running() const
{
	return m_proc && m_proc->state() != QProcess::NotRunning;
}

qint64 local_backend::process_id() const
{
	return running() ? m_proc->processId() : 0;
}

int run_short_command(const QString &program, const QStringList &args, QString &output, int timeout_ms)
{
	QProcess p;
	p.setProcessChannelMode(QProcess::MergedChannels);
	p.start(program, args, QIODevice::ReadOnly);
	if (!p.waitForStarted(timeout_ms)) { output = p.errorString(); return -1; }
	if (!p.waitForFinished(timeout_ms)) { p.kill(); p.waitForFinished(1000); output = "timeout"; return -1; }
	output = QString::fromLocal8Bit(p.readAll());
	return (p.exitStatus() == QProcess::NormalExit) ? p.exitCode() : -1;
}

} // namespace dmgui
