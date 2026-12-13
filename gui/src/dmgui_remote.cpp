/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_remote.h"
#include "dmgui_progress.h"

#include "diffmicro_format.h"

#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QMap>
#include <QPointer>
#include <QRandomGenerator>
#include <QRegularExpression>
#include <QSettings>
#include <QStandardPaths>
#include <QTimer>

#include <algorithm>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <string>
#include <vector>

namespace dmgui {

//============================================================================================================
// quoting

QString sh_quote(const QString &s)
{
	QString t = s;
	t.replace(QChar('\0'), QString());   // cannot be passed to a program
	t.replace("'", "'\\''");
	return "'" + t + "'";
}

QString sh_quote_path(const QString &path)
{
	if (path == "~") return "\"$HOME\"";
	if (path.startsWith("~/"))
	{
		const QString rest = path.mid(2);
		return rest.isEmpty() ? QString("\"$HOME\"/") : ("\"$HOME\"/" + sh_quote(rest));
	}
	return sh_quote(path);
}

QString sh_join(const QStringList &words)
{
	QStringList q;
	for (const QString &w : words) q << sh_quote(w);
	return q.join(' ');
}

//============================================================================================================
// profiles

QString remote_profile::destination() const
{
	return user.isEmpty() ? host : (user + "@" + host);
}

QString remote_profile::problem() const
{
	static const QRegularExpression bad("[\\s'\"`$\\\\;&|<>()*?\\[\\]{}!#]");
	if (name.trimmed().isEmpty()) return "the profile has no name";
	if (host.isEmpty()) return "no host";
	if (host.startsWith('-') || host.contains(bad) || host.contains('@')) return "the host name contains characters that are not allowed: " + host;
	if (user.startsWith('-') || user.contains(bad) || user.contains('@')) return "the user name contains characters that are not allowed: " + user;
	if (port < 0 || port > 65535) return QString("port out of range: %1").arg(port);
	if (diffmicro.trimmed().isEmpty()) return "no remote diffmicro executable";
	if (work_folder.trimmed().isEmpty()) return "no remote work folder";
	return QString();
}

bool remote_profile::operator==(const remote_profile &o) const
{
	return name == o.name && host == o.host && user == o.user && port == o.port && identity == o.identity &&
		diffmicro == o.diffmicro && work_folder == o.work_folder && share_connection == o.share_connection;
}

static void write_profile(QSettings &s, const remote_profile &p)
{
	s.setValue("name", p.name);
	s.setValue("host", p.host);
	s.setValue("user", p.user);
	s.setValue("port", p.port);
	s.setValue("identity", p.identity);
	s.setValue("diffmicro", p.diffmicro);
	s.setValue("work_folder", p.work_folder);
	s.setValue("share_connection", p.share_connection);
}

static remote_profile read_profile(QSettings &s)
{
	remote_profile p;
	p.name = s.value("name").toString();
	p.host = s.value("host").toString();
	p.user = s.value("user").toString();
	p.port = s.value("port", 0).toInt();
	p.identity = s.value("identity").toString();
	p.diffmicro = s.value("diffmicro", "diffmicro").toString();
	p.work_folder = s.value("work_folder", "~/diffmicro-runs").toString();
	p.share_connection = s.value("share_connection", true).toBool();
	return p;
}

QVector<remote_profile> load_profiles()
{
	QSettings s;
	QVector<remote_profile> v;
	const int n = s.beginReadArray("remote_profiles");
	for (int i = 0; i < n; ++i)
	{
		s.setArrayIndex(i);
		v << read_profile(s);
	}
	s.endArray();
	return v;
}

void save_profiles(const QVector<remote_profile> &profiles)
{
	QSettings s;
	s.remove("remote_profiles");
	s.beginWriteArray("remote_profiles", profiles.size());
	for (int i = 0; i < profiles.size(); ++i)
	{
		s.setArrayIndex(i);
		write_profile(s, profiles[i]);
	}
	s.endArray();
}

bool find_profile(const QString &name, remote_profile &p)
{
	for (const remote_profile &q : load_profiles())
		if (q.name == name) { p = q; return true; }
	return false;
}

//============================================================================================================
// ssh command lines

QString ssh_program()
{
	const QByteArray env = qgetenv("DMGUI_SSH");
	if (!env.isEmpty()) return QString::fromLocal8Bit(env);
	const QString s = QSettings().value("ssh_executable").toString();
	return s.isEmpty() ? QString("ssh") : s;
}

void set_ssh_program(const QString &path)
{
	QSettings().setValue("ssh_executable", path);
}

//------------------------------------------------------------------------------------------------
// connection sharing

bool connection_sharing_supported()
{
#ifdef _WIN32
	return false;   // Win32-OpenSSH has no ControlMaster (no Unix sockets for it)
#else
	return true;
#endif
}

#ifndef _WIN32
// a folder for the control sockets: owned by us, mode 0700, a path ssh accepts in -o ControlPath=... (no white space,
// no '%' that would be taken for a token) and short enough for a Unix socket (sun_path ~104 bytes) with "/dmgui-%C"
// (%C: 40 hex characters)
static bool usable_socket_dir(const QString &d, bool create)
{
	if (d.isEmpty() || d.contains(QRegularExpression("[\\s%\"']")) || d.toLocal8Bit().size() + 1 + 6 + 40 > 100) return false;
	const QByteArray path = QFile::encodeName(d);
	struct stat st;
	if (0 != ::stat(path.constData(), &st))
	{
		if (!create || 0 != ::mkdir(path.constData(), 0700) || 0 != ::stat(path.constData(), &st)) return false;
	}
	return S_ISDIR(st.st_mode) && st.st_uid == ::getuid() && 0 == (st.st_mode & 077);
}
#endif

QString connection_sharing_dir()
{
#ifdef _WIN32
	return QString();
#else
	static QString dir;
	static bool done = false;
	if (done && (dir.isEmpty() || usable_socket_dir(dir, true))) return dir;
	done = true;
	dir.clear();
	const QString runtime = QString::fromLocal8Bit(qgetenv("XDG_RUNTIME_DIR"));
	if (!runtime.isEmpty() && usable_socket_dir(runtime, false)) dir = runtime;
	else
	{
		const QString t = QDir::tempPath() + QString("/dmgui-ssh-%1").arg((qulonglong)(::getuid()));
		if (usable_socket_dir(t, true)) dir = t;
	}
	return dir;
#endif
}

static QMap<QString, QString> &sharing_off()
{
	static QMap<QString, QString> m;
	return m;
}

static QString sharing_key(const remote_profile &p)
{
	return p.user + "@" + p.host + ":" + QString::number(p.port) + " " + p.identity;
}

bool connection_sharing_active(const remote_profile &p)
{
	return p.share_connection && connection_sharing_supported() && !sharing_off().contains(sharing_key(p)) &&
		!connection_sharing_dir().isEmpty();
}

bool is_sharing_failure(int exit_code, const QString &err)
{
	if (exit_code != 255) return false;
	static const QRegularExpression re("unix_listener|mux_client|muxclient|muxserver|control ?socket|controlpath|"
		"controlmaster|control_persist|percent_expand|unknown key %|multiplex", QRegularExpression::CaseInsensitiveOption);
	return err.contains(re);
}

bool disable_connection_sharing(const remote_profile &p, const QString &why)
{
	const bool was = connection_sharing_active(p);
	if (!sharing_off().contains(sharing_key(p))) sharing_off().insert(sharing_key(p), why.trimmed());
	return was;
}

QString connection_sharing_note(const remote_profile &p)
{
	const auto it = sharing_off().constFind(sharing_key(p));
	if (it == sharing_off().constEnd()) return QString();
	return "connection sharing turned off for " + p.destination() + " after: " + it.value();
}

void reset_connection_sharing()
{
	sharing_off().clear();
}

QStringList ssh_arguments(const remote_profile &p, const QString &script, bool allow_sharing)
{
	QStringList a = { "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
		"-o", "ServerAliveCountMax=4" };
	if (allow_sharing && connection_sharing_active(p))
		a << "-o" << "ControlMaster=auto" << "-o" << ("ControlPath=" + connection_sharing_dir() + "/dmgui-%C")
		  << "-o" << "ControlPersist=120";
	a << "-T";
	if (p.port > 0) a << "-p" << QString::number(p.port);
	if (!p.identity.isEmpty()) a << "-i" << p.identity;
	if (!p.user.isEmpty()) a << "-l" << p.user;
	a << "--" << p.host << ("sh -c " + sh_quote(script));
	return a;
}

QString explain_ssh_failure(int code, const QString &err, const QString &dest, bool failed_to_start)
{
	if (failed_to_start)
		return "the ssh program could not be started (" + ssh_program() + "): install the OpenSSH client (Windows 10 and later: "
			"Settings > Apps > Optional features > OpenSSH Client) or choose it in Settings > ssh executable";
	const QString host = dest.section('@', -1);
	if (err.contains("REMOTE HOST IDENTIFICATION HAS CHANGED") || (err.contains("Host key for") && err.contains("has changed")))
		return "the host key of " + host + " has CHANGED since the last connection (reinstalled server, or someone in between): "
			"check with the administrator of " + host + ", then fix ~/.ssh/known_hosts in a terminal (ssh-keygen -R " + host + "). "
			"The GUI never accepts host keys itself";
	if (err.contains("Host key verification failed") || err.contains("host key is known") || (err.contains("No ") && err.contains("host key")))
		return "unknown host key of " + host + ": connect once in a terminal (ssh " + dest + "), check the fingerprint and accept it; "
			"the GUI uses your known_hosts and never accepts a new host key itself";
	if (err.contains("Permission denied") || err.contains("Too many authentication failures") || err.contains("No more authentication methods"))
		return "authentication failed for " + dest + ": the GUI logs in with keys only (no password prompt). Set up a key: "
			"ssh-keygen, then ssh-copy-id " + dest + " (or append your .pub key to ~/.ssh/authorized_keys on " + host + "), load it in "
			"the ssh agent if it has a passphrase, and check that \"ssh " + dest + "\" works in a terminal without a password";
	if (err.contains("Could not resolve hostname") || err.contains("Name or service not known") || err.contains("nodename nor servname"))
		return "unknown host name: " + host;
	if (err.contains("Connection refused")) return "connection refused by " + host + " (no ssh server on this port?)";
	if (err.contains("timed out")) return "connection to " + host + " timed out";
	if (err.contains("Connection closed") || err.contains("Connection reset") || err.contains("Broken pipe") || err.contains("Timeout, server"))
		return "the connection to " + host + " was lost";
	if (code == REMOTE_NO_DIFFMICRO) return "diffmicro not found on " + host + " (set its full path in the profile): " + err.trimmed();
	if (code == 255)
	{
		const QStringList lines = err.trimmed().split('\n', Qt::SkipEmptyParts);
		return "ssh to " + dest + " failed (exit code 255)" + (lines.isEmpty() ? QString() : (": " + lines.last().trimmed()));
	}
	return QString();
}

//============================================================================================================
// scripts

namespace {

const char *SLEEP_SHORT = "Z() { sleep 0.25 2>/dev/null || sleep 1; }; ";

QString diffmicro_found_check()
{
	return "command -v \"$X\" >/dev/null 2>&1 || { echo \"dmgui: remote diffmicro not found: $X (PATH of a non-interactive shell: $PATH)\" >&2; exit 93; }; ";
}

/*!true if pid $P is diffmicro of the run in $D (where /proc exists; elsewhere: true)*/
const char *IS_THIS_RUN = "{ [ ! -r \"/proc/$P/cmdline\" ] || tr '\\000' '\\n' < \"/proc/$P/cmdline\" | grep -F -x -q -- \"$D/user.txt\"; }";

} // namespace

QString script_version(const remote_profile &p)
{
	return "X=" + sh_quote_path(p.diffmicro) + "; " + diffmicro_found_check() + "exec \"$X\" --version";
}

QString script_check(const remote_profile &p, const QString &name)
{
	return "W=" + sh_quote_path(p.work_folder) + "; X=" + sh_quote_path(p.diffmicro) + "; N=" + sh_quote(name) + "; " +
		diffmicro_found_check() +
		"mkdir -p \"$W\" 2>/dev/null; cd \"$W\" || { echo \"dmgui: cannot enter the remote work folder $W\" >&2; exit 90; }; "
		"C=\".dmgui-check-$$-$N\"; cat > \"$C\" || { rm -f \"$C\"; echo \"dmgui: cannot write $W/$C\" >&2; exit 91; }; "
		"\"$X\" --check \"$C\"; r=$?; rm -f \"$C\"; exit $r";
}

QString script_start(const remote_profile &p, const QString &run_dir, const QStringList &args)
{
	// the wrapper gets the run folder and the command as arguments: nothing is quoted twice by hand
	const QString wrapper = "D=$1; shift; \"$@\" > \"$D/log.txt\" 2>&1 < /dev/null & p=$!; echo \"$p\" > \"$D/pid\"; "
		"wait \"$p\"; r=$?; echo \"$r\" > \"$D/rc.tmp\"; mv -f \"$D/rc.tmp\" \"$D/rc\"";
	return QString(SLEEP_SHORT) + "W=" + sh_quote_path(p.work_folder) + "; D=" + sh_quote_path(run_dir) + "; X=" + sh_quote_path(p.diffmicro) + "; " +
		diffmicro_found_check() +
		"mkdir -p \"$W\" \"$D\" || { echo \"dmgui: cannot create the run folder $D\" >&2; exit 90; }; "
		"D=$(cd \"$D\" && pwd) || exit 90; "
		"cat > \"$D/user.txt\" || { echo \"dmgui: cannot write $D/user.txt\" >&2; exit 91; }; "
		": > \"$D/log.txt\"; "
		"cd \"$W\" || { echo \"dmgui: cannot enter the remote work folder $W\" >&2; exit 90; }; "
		"S=$(command -v setsid 2>/dev/null); "
		"nohup $S sh -c " + sh_quote(wrapper) + " dmgui-run \"$D\" \"$X\" " + sh_join(args) + " \"$D/user.txt\" > /dev/null 2>&1 < /dev/null & "
		"i=0; while [ ! -s \"$D/pid\" ] && [ \"$i\" -lt 120 ]; do Z; i=$((i+1)); done; "
		"if [ -s \"$D/pid\" ]; then echo \"@@dmgui-dir $D\"; echo \"@@dmgui-pid $(cat \"$D/pid\")\"; "
		"else echo \"dmgui: the run did not start (no process id in $D/pid)\" >&2; exit 94; fi";
}

QString script_follow(const QString &run_dir, qint64 pid, qint64 offset)
{
	return QString(SLEEP_SHORT) + "D=" + sh_quote_path(run_dir) + QString("; P=%1; ").arg(pid) +
		"cd \"$D\" || { echo \"dmgui: the run folder $D does not exist\" >&2; exit 95; }; " +
		QString("tail -c +%1 -f log.txt & t=$!; ").arg(offset + 1) +
		"while [ ! -f rc ] && kill -0 \"$P\" 2>/dev/null; do Z; done; "
		"j=0; while [ ! -f rc ] && [ \"$j\" -lt 12 ]; do Z; j=$((j+1)); done; "
		"sleep 1; kill \"$t\" 2>/dev/null; wait \"$t\" 2>/dev/null; "
		"if [ -f rc ]; then r=$(cat rc); else r=none; fi; "
		"echo \"@@dmgui-end rc=$r size=$(wc -c < log.txt)\" >&2";
}

QString script_log_from(const QString &run_dir, qint64 offset)
{
	return "D=" + sh_quote_path(run_dir) + "; cd \"$D\" || exit 95; " + QString("tail -c +%1 log.txt").arg(offset + 1);
}

QString script_signal(const QString &run_dir, qint64 pid, const QString &signal)
{
	return "D=" + sh_quote_path(run_dir) + QString("; P=%1; ").arg(pid) +
		"[ -f \"$D/rc\" ] && { echo \"dmgui: the run has already ended\"; exit 0; }; "
		"[ -d \"$D\" ] || { echo \"dmgui: no run folder $D\" >&2; exit 95; }; "
		"kill -0 \"$P\" 2>/dev/null || { echo \"dmgui: process $P has already ended\"; exit 0; }; "
		"if ! " + IS_THIS_RUN + "; then echo \"dmgui: process $P is not diffmicro of this run: not signalled\" >&2; exit 96; fi; "
		"kill -" + signal + " \"$P\"";
}

QString script_status(const QString &run_dir, qint64 pid)
{
	return "D=" + sh_quote_path(run_dir) + QString("; P=%1; ").arg(pid) +
		"if [ -f \"$D/rc\" ]; then echo \"@@dmgui-status finished rc=$(cat \"$D/rc\")\"; "
		"elif [ ! -d \"$D\" ]; then echo \"@@dmgui-status missing\"; "
		"elif kill -0 \"$P\" 2>/dev/null && " + IS_THIS_RUN + "; then echo \"@@dmgui-status running\"; "
		"else sleep 1; if [ -f \"$D/rc\" ]; then echo \"@@dmgui-status finished rc=$(cat \"$D/rc\")\"; else echo \"@@dmgui-status lost\"; fi; fi";
}

QString script_delete_run(const remote_profile &p, const QString &run_dir, qint64 pid)
{
	// both folders resolved from the login folder (relative work folders are relative to it), symbolic links included
	return "W=" + sh_quote_path(p.work_folder) + "; D=" + sh_quote_path(run_dir) + QString("; P=%1; ").arg(pid) +
		"WR=$(cd \"$W\" 2>/dev/null && pwd -P) || { echo \"dmgui: cannot enter the work folder $W\" >&2; exit 90; }; "
		"[ -d \"$D\" ] || { echo \"@@dmgui-deleted none\"; exit 0; }; "
		"if [ ! -f \"$D/rc\" ] && kill -0 \"$P\" 2>/dev/null && " + IS_THIS_RUN + "; then "
		"echo \"dmgui: the run is still going (process $P): its folder is not deleted\" >&2; exit 96; fi; "
		"DR=$(cd \"$D\" 2>/dev/null && pwd -P) || { echo \"dmgui: cannot enter $D\" >&2; exit 95; }; "
		"case \"$DR\" in \"$WR\"/run-*) ;; *) echo \"dmgui: $DR is not a run folder inside the work folder $WR: not deleted\" >&2; exit 99 ;; esac; "
		"[ \"${DR%/*}\" = \"$WR\" ] || { echo \"dmgui: $DR is not directly inside the work folder $WR: not deleted\" >&2; exit 99; }; "
		"[ -f \"$DR/user.txt\" ] || { echo \"dmgui: $DR has no user.txt, it does not look like a run folder: not deleted\" >&2; exit 99; }; "
		"rm -rf -- \"$DR\" || { echo \"dmgui: $DR could not be deleted completely\" >&2; exit 91; }; "
		"echo \"@@dmgui-deleted $DR\"";
}

QString script_list_files(const remote_profile &p, const QString &folder)
{
	return "W=" + sh_quote_path(p.work_folder) + "; F=" + sh_quote(folder) + "; cd \"$W\" 2>/dev/null; "
		"cd \"$F\" 2>/dev/null || { echo \"dmgui: cannot read the folder $F\" >&2; exit 97; }; "
		"for f in * .[!.]* ..?*; do [ -f \"$f\" ] && printf '%s\\n' \"$f\"; done; exit 0";
}

QString script_read_file(const remote_profile &p, const QString &path, qint64 max_bytes)
{
	return "W=" + sh_quote_path(p.work_folder) + "; F=" + sh_quote(path) + "; cd \"$W\" 2>/dev/null; "
		"{ [ -f \"$F\" ] && [ -r \"$F\" ]; } || { echo \"dmgui: cannot read the file $F\" >&2; exit 98; }; "
		"S=$(wc -c < \"$F\"); [ \"$S\" -le " + QString::number(max_bytes) + " ] || "
		"{ echo \"dmgui: $F is larger than " + QString::number(max_bytes) + " bytes\" >&2; exit 98; }; exec cat \"$F\"";
}

QString script_sizes(const remote_profile &p)
{
	return "W=" + sh_quote_path(p.work_folder) + "; cd \"$W\" 2>/dev/null; "
		"while IFS= read -r f; do if [ -f \"$f\" ]; then printf '%s\\n' \"$(wc -c < \"$f\")\"; else echo -1; fi; done; exit 0";
}

QString script_fetch(const remote_profile &p)
{
	return "W=" + sh_quote_path(p.work_folder) + "; cd \"$W\" 2>/dev/null; "
		"while IFS= read -r f; do if [ -f \"$f\" ] && [ -r \"$f\" ]; then echo \"@@F $(wc -c < \"$f\")\"; cat \"$f\"; "
		"else echo \"@@E\"; fi; done; exit 0";
}

QString remote_run_dir(const remote_profile &p, const QString &id)
{
	QString w = p.work_folder;
	while (w.size() > 1 && w.endsWith('/')) w.chop(1);
	return w + "/" + id;
}

QString new_run_id()
{
	return "run-" + QDateTime::currentDateTime().toString("yyyyMMdd-hhmmss") + "-" +
		QString::number(QRandomGenerator::global()->bounded(0x10000), 16).rightJustified(4, '0');
}

bool delete_remote_run_folder(const remote_run_record &r, QString &message)
{
	static const QRegularExpression id_re("^run-\\d{8}-\\d{6}-[0-9a-f]{4}$");
	if (!id_re.match(r.id).hasMatch()) { message = "\"" + r.id + "\" is not a run id of this GUI: nothing deleted"; return false; }
	const QString problem = r.profile.problem();
	if (!problem.isEmpty()) { message = "remote profile of the run: " + problem; return false; }
	// the recorded folder (the absolute path the start script printed) must end with /<id>; that it is directly inside
	// the work folder is checked on the remote side, with symbolic links resolved (script_delete_run)
	const QStringList parts = r.run_dir.split('/');
	if (parts.size() < 2 || parts.last() != r.id || parts.contains("..") || parts.contains("."))
	{
		message = "the recorded run folder " + r.run_dir + " is not a folder <work folder>/" + r.id + ": nothing deleted";
		return false;
	}
	const ssh_result s = ssh_run(r.profile, script_delete_run(r.profile, r.run_dir, r.pid), QByteArray(), 120000);
	if (!s.ok())
	{
		QStringList lines;
		for (const QString &l : s.err.split('\n', Qt::SkipEmptyParts)) if (l.startsWith("dmgui: ")) lines << l.mid(7);
		message = lines.isEmpty() ? s.problem : lines.join("; ");
		return false;
	}
	const QRegularExpressionMatch m = QRegularExpression("^@@dmgui-deleted (.*)$", QRegularExpression::MultilineOption).match(QString::fromLocal8Bit(s.out));
	if (!m.hasMatch()) { message = "unexpected answer from " + r.profile.destination(); return false; }
	message = (m.captured(1) == "none") ? ("the run folder " + r.run_dir + " did not exist any more on " + r.profile.destination())
	                                    : ("deleted " + m.captured(1) + " on " + r.profile.destination());
	return true;
}

//============================================================================================================
// one ssh call

ssh_result ssh_run(const remote_profile &p, const QString &script, const QByteArray &input, int timeout_ms)
{
	ssh_result r;
	QProcess proc;
	QEventLoop loop;
	QTimer timer;
	timer.setSingleShot(true);
	bool done = false;
	QObject::connect(&proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), &loop, [&]() { done = true; loop.quit(); });
	QObject::connect(&proc, &QProcess::errorOccurred, &loop, [&](QProcess::ProcessError e) {
		if (e == QProcess::FailedToStart) { r.failed_to_start = true; done = true; loop.quit(); }
	});
	QObject::connect(&timer, &QTimer::timeout, &loop, [&]() { r.timed_out = true; loop.quit(); });
	proc.start(ssh_program(), ssh_arguments(p, script));
	if (!r.failed_to_start && proc.waitForStarted(10000))
	{
		if (!input.isEmpty()) proc.write(input);
		proc.closeWriteChannel();
		timer.start(timeout_ms);
		if (!done) loop.exec(QEventLoop::ExcludeUserInputEvents);
	}
	else r.failed_to_start = true;
	if (r.timed_out)
	{
		proc.kill();
		proc.waitForFinished(2000);
	}
	r.out = proc.readAllStandardOutput();
	r.err = QString::fromLocal8Bit(proc.readAllStandardError());
	if (!r.failed_to_start && !r.timed_out)
		r.exit_code = (proc.exitStatus() == QProcess::NormalExit) ? proc.exitCode() : -1;
	if (!r.failed_to_start && !r.timed_out && is_sharing_failure(r.exit_code, r.err) && disable_connection_sharing(p, r.err))
		return ssh_run(p, script, input, timeout_ms);   // again, without the connection sharing
	if (r.failed_to_start) r.problem = explain_ssh_failure(-1, QString(), p.destination(), true);
	else if (r.timed_out) r.problem = QString("no answer from %1 within %2 s").arg(p.destination()).arg(timeout_ms / 1000);
	else if (r.exit_code != 0)
	{
		r.problem = explain_ssh_failure(r.exit_code, r.err, p.destination());
		if (r.problem.isEmpty())
			r.problem = QString("remote command failed (exit code %1)%2").arg(r.exit_code).arg(r.err.trimmed().isEmpty() ? QString() : (": " + r.err.trimmed()));
	}
	return r;
}

bool test_connection(const remote_profile &p, QString &version, QString &message)
{
	version.clear();
	message = p.problem();
	if (!message.isEmpty()) return false;
	const ssh_result r = ssh_run(p, script_version(p), QByteArray(), 30000);
	if (!r.ok()) { message = r.problem; return false; }
	const QStringList lines = QString::fromLocal8Bit(r.out).trimmed().split('\n', Qt::SkipEmptyParts);
	version = lines.isEmpty() ? QString() : lines.last().trimmed();
	message = "connected to " + p.destination() + ": " + version;
	return true;
}

bool list_remote_images(const remote_profile &p, const QString &folder, QStringList &files, QString &message)
{
	files.clear();
	const ssh_result r = ssh_run(p, script_list_files(p, folder), QByteArray(), 60000);
	if (!r.ok()) { message = r.problem; return false; }
	std::vector<std::string> names, ordered;
	for (const QByteArray &l : r.out.split('\n'))
		if (!l.isEmpty()) names.push_back(l.toStdString());
	dmf::order_image_files(folder.toStdString(), names, ordered, '/');
	for (const std::string &f : ordered) files << QString::fromStdString(f);
	message.clear();
	return true;
}

//============================================================================================================
// framed download

remote_fetch::remote_fetch(QObject *parent) : QObject(parent) {}

remote_fetch::~remote_fetch()
{
	if (m_proc)
	{
		m_proc->disconnect(this);
		m_proc->kill();
		m_proc->waitForFinished(2000);
		delete m_proc;
		m_proc = nullptr;
	}
	if (m_out) { m_out->remove(); delete m_out; m_out = nullptr; }
}

bool remote_fetch::start(const remote_profile &p, const QVector<QPair<QString, QString>> &files, qint64 total_bytes)
{
	if (m_proc) return false;
	m_profile = p;
	m_files = files;
	m_buf.clear();
	m_err.clear();
	m_index = 0;
	m_remaining = -1;
	m_bytes = 0;
	m_total = total_bytes;
	m_copied.clear();
	m_failed.clear();
	m_cancelled = false;
	m_local_error.clear();
	if (files.isEmpty())
	{
		QTimer::singleShot(0, this, [this]() { emit finished(true, QString()); });
		return true;
	}
	QByteArray list;
	for (const auto &f : files) list += f.first.toLocal8Bit() + '\n';
	m_proc = new QProcess(this);
	connect(m_proc, &QProcess::readyReadStandardOutput, this, [this]() { on_data(); });
	connect(m_proc, &QProcess::readyReadStandardError, this, [this]() { m_err += m_proc->readAllStandardError(); });
	connect(m_proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this](int c, QProcess::ExitStatus s) { on_end(c, s); });
	connect(m_proc, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
		if (e == QProcess::FailedToStart) finish(false, explain_ssh_failure(-1, QString(), m_profile.destination(), true));
	});
	m_proc->start(ssh_program(), ssh_arguments(p, script_fetch(p)));
	m_proc->write(list);
	m_proc->closeWriteChannel();
	return true;
}

void remote_fetch::cancel()
{
	if (!m_proc) return;
	m_cancelled = true;
	m_proc->kill();
}

bool remote_fetch::open_next()
{
	const QString local = m_files[m_index].second;
	QDir().mkpath(QFileInfo(local).absolutePath());
	m_out = new QFile(local + ".part");
	if (!m_out->open(QIODevice::WriteOnly | QIODevice::Truncate))
	{
		m_local_error = "cannot write " + local + ".part: " + m_out->errorString();
		delete m_out;
		m_out = nullptr;
		return false;
	}
	return true;
}

void remote_fetch::on_data()
{
	if (!m_proc) return;
	m_buf += m_proc->readAllStandardOutput();
	for (;;)
	{
		if (m_index >= m_files.size()) { m_buf.clear(); return; }
		if (m_remaining < 0)
		{
			const int e = m_buf.indexOf('\n');
			if (e < 0)
			{
				if (m_buf.size() > 200) { m_local_error = "unexpected data from the remote side"; m_proc->kill(); }
				return;
			}
			const QByteArray line = m_buf.left(e);
			m_buf.remove(0, e + 1);
			if (line.startsWith("@@F "))
			{
				bool ok = false;
				m_remaining = line.mid(4).trimmed().toLongLong(&ok);
				if (!ok || m_remaining < 0) { m_local_error = "unexpected header from the remote side: " + QString::fromLocal8Bit(line); m_proc->kill(); return; }
				open_next();   // on failure the bytes are skipped (m_out null) and the file reported
			}
			else if (line == "@@E")
			{
				m_failed << m_files[m_index].first;
				++m_index;
				emit progress(m_bytes, m_total, m_index, m_files.size());
				continue;
			}
			else { m_local_error = "unexpected line from the remote side: " + QString::fromLocal8Bit(line.left(120)); m_proc->kill(); return; }
		}
		const qint64 n = std::min<qint64>(m_remaining, m_buf.size());
		if (n > 0)
		{
			if (m_out && m_out->write(m_buf.constData(), n) != n)
			{
				m_local_error = "cannot write " + m_out->fileName() + ": " + m_out->errorString();
				m_out->remove();
				delete m_out;
				m_out = nullptr;
			}
			m_buf.remove(0, (int)(n));
			m_remaining -= n;
			m_bytes += n;
		}
		if (m_remaining > 0) { emit progress(m_bytes, m_total, m_index, m_files.size()); return; }
		// file complete
		const QString local = m_files[m_index].second;
		bool ok = false;
		if (m_out)
		{
			ok = m_out->flush();
			m_out->close();
			if (ok)
			{
				QFile::remove(local);
				ok = m_out->rename(local);
				if (!ok) { m_local_error = "cannot rename " + m_out->fileName() + " to " + local; m_out->remove(); }
			}
			delete m_out;
			m_out = nullptr;
		}
		(ok ? m_copied : m_failed) << m_files[m_index].first;
		++m_index;
		m_remaining = -1;
		emit progress(m_bytes, m_total, m_index, m_files.size());
	}
}

void remote_fetch::on_end(int code, QProcess::ExitStatus st)
{
	if (!m_proc) return;
	on_data();
	m_err += m_proc->readAllStandardError();
	if (m_out) { m_out->remove(); delete m_out; m_out = nullptr; }
	if (m_cancelled) { finish(false, "cancelled"); return; }
	if (st == QProcess::NormalExit && 0 == m_bytes && 0 == m_index && is_sharing_failure(code, QString::fromLocal8Bit(m_err)) &&
		disable_connection_sharing(m_profile, QString::fromLocal8Bit(m_err)))
	{
		// nothing copied: the same copy again, without the connection sharing
		m_proc->disconnect(this);
		m_proc->deleteLater();
		m_proc = nullptr;
		const remote_profile p = m_profile;
		const QVector<QPair<QString, QString>> files = m_files;
		const qint64 total = m_total;
		start(p, files, total);
		return;
	}
	for (int k = m_index; k < m_files.size(); ++k) m_failed << m_files[k].first;
	if (st != QProcess::NormalExit || code != 0 || m_index < m_files.size())
	{
		QString why = explain_ssh_failure(code, QString::fromLocal8Bit(m_err), m_profile.destination());
		if (why.isEmpty()) why = m_local_error;
		if (why.isEmpty()) why = QString("copy interrupted (exit code %1) %2").arg(code).arg(QString::fromLocal8Bit(m_err).trimmed());
		finish(false, why);
		return;
	}
	if (!m_failed.isEmpty())
	{
		finish(false, QString("%1 of %2 files not copied (first: %3)%4").arg(m_failed.size()).arg(m_files.size()).arg(m_failed.first())
			.arg(m_local_error.isEmpty() ? QString() : (" - " + m_local_error)));
		return;
	}
	finish(true, QString());
}

void remote_fetch::finish(bool ok, const QString &message)
{
	if (m_proc)
	{
		m_proc->disconnect(this);
		m_proc->deleteLater();
		m_proc = nullptr;
	}
	emit finished(ok, message);
}

bool remote_fetch::fetch_now(const remote_profile &p, const QVector<QPair<QString, QString>> &files, QString &message, int timeout_ms)
{
	remote_fetch f;
	QEventLoop loop;
	bool done = false, ok = false;
	QObject::connect(&f, &remote_fetch::finished, &loop, [&](bool k, const QString &m) { done = true; ok = k; message = m; loop.quit(); });
	QTimer::singleShot(timeout_ms, &loop, [&]() { if (!done) { message = "timeout"; f.cancel(); } });
	if (!f.start(p, files)) { message = "busy"; return false; }
	if (!done) loop.exec(QEventLoop::ExcludeUserInputEvents);
	return ok;
}

//============================================================================================================
// run records

static const char *RECORDS = "remote_runs";

static remote_run_record read_record(QSettings &s, const QString &id)
{
	remote_run_record r;
	r.id = id;
	s.beginGroup(id);
	s.beginGroup("profile");
	r.profile = read_profile(s);
	s.endGroup();
	r.run_dir = s.value("run_dir").toString();
	r.pid = s.value("pid").toLongLong();
	r.started = s.value("started").toDateTime();
	r.config = s.value("config").toString();
	r.fifo = s.value("fifo", true).toBool();
	r.output_folder = s.value("output_folder").toString();
	r.output_base = s.value("output_base").toString();
	r.state = s.value("state", "running").toString();
	r.exit_code = s.value("exit_code", -1).toInt();
	r.local_copy = s.value("local_copy").toString();
	s.endGroup();
	return r;
}

QVector<remote_run_record> load_run_records()
{
	QSettings s;
	s.beginGroup(RECORDS);
	QVector<remote_run_record> v;
	for (const QString &id : s.childGroups()) v << read_record(s, id);
	s.endGroup();
	std::sort(v.begin(), v.end(), [](const remote_run_record &a, const remote_run_record &b) { return a.started > b.started; });
	return v;
}

bool load_run_record(const QString &id, remote_run_record &r)
{
	QSettings s;
	s.beginGroup(RECORDS);
	if (!s.childGroups().contains(id)) return false;
	r = read_record(s, id);
	return true;
}

void save_run_record(const remote_run_record &r)
{
	QSettings s;
	s.beginGroup(RECORDS);
	s.beginGroup(r.id);
	s.beginGroup("profile");
	write_profile(s, r.profile);
	s.endGroup();
	s.setValue("run_dir", r.run_dir);
	s.setValue("pid", r.pid);
	s.setValue("started", r.started);
	s.setValue("config", r.config);
	s.setValue("fifo", r.fifo);
	s.setValue("output_folder", r.output_folder);
	s.setValue("output_base", r.output_base);
	s.setValue("state", r.state);
	s.setValue("exit_code", r.exit_code);
	s.setValue("local_copy", r.local_copy);
	s.endGroup();
	s.endGroup();
	s.sync();
}

void remove_run_record(const QString &id)
{
	QSettings s;
	s.beginGroup(RECORDS);
	s.remove(id);
	s.endGroup();
}

QVector<QPair<QString, QString>> result_files_of_log(const QString &log_text)
{
	QVector<QPair<QString, QString>> v;
	progress_event ev;
	for (const QString &l : log_text.split('\n'))
		if (parse_progress_line(l, ev) && ev.kind == progress_event::RESULT_LINE) v << qMakePair(ev.result_kind, ev.file);
	return v;
}

} // namespace dmgui
