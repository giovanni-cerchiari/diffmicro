/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_remote.h: runs on another computer through the system OpenSSH client (Phase 2.5 of the GUI plan).

- Login: keys or an ssh agent only. Every ssh call has "-o BatchMode=yes": ssh never asks for a password or a
  passphrase and never accepts an unknown host key; the GUI never asks for or stores a password. Host keys: the user's
  known_hosts (connect once in a terminal to accept a new host).
- Transport: ssh only (no scp / sftp): files go through "cat" on the remote side (upload: the local data on the
  standard input; download: a framed stream "@@F <size>\n<bytes>" per file). One quoting scheme for every path, the
  same behaviour with every OpenSSH version (scp changed its remote path handling in OpenSSH 9).
- Remote computer: POSIX shell (sh) and tools (cat, tail, wc, kill, mkdir, mv, nohup; setsid if present). Every
  command is sent as   sh -c '<script>'   so that the login shell only has to understand single quotes.
- Connection sharing (Linux, macOS; option of the profile, on by default where supported, never on Windows whose
  OpenSSH client has no ControlMaster): -o ControlMaster=auto -o ControlPath=<folder>/dmgui-%C -o ControlPersist=120.
  The first ssh call to a computer starts a master connection in the background, the next calls (listing, frames,
  status, stop, copies) reuse it without a new login; the master ends 120 s after the last use. Folder: the user's
  runtime folder (XDG_RUNTIME_DIR, mode 0700), else <temp>/dmgui-ssh-<uid> created with mode 0700; no sharing if
  neither is usable. A call that fails because of the sharing (control socket cannot be created, master gone, an
  OpenSSH without %C) is repeated without it, and the sharing stays off for that computer until the GUI is closed.
- Paths: user.txt paths (path_images, path_output, file_valid_images) are paths of the remote computer, used as
  written (relative ones are relative to the remote work folder). The profile paths (work folder, diffmicro
  executable, identity file excepted: it is local) may start with "~/": the remote $HOME.

Layout of a remote run: <work folder>/<run id>/ with user.txt (copy of the configuration), log.txt (standard output and
error of diffmicro --progress), pid (process id of diffmicro), rc (exit code, written when diffmicro has ended). The run
is started detached (nohup [setsid] sh -c ...): it survives a closed GUI or a dropped connection. A run record
(QSettings, group remote_runs) keeps what is needed to re-attach later.
*/
#ifndef DMGUI_REMOTE_H
#define DMGUI_REMOTE_H

#include <QByteArray>
#include <QDateTime>
#include <QObject>
#include <QPair>
#include <QProcess>
#include <QString>
#include <QStringList>
#include <QVector>

class QFile;

namespace dmgui {

//------------------------------------------------------------------------------------------------
// quoting (POSIX sh)

/*!One word for a POSIX shell: 'text', with each ' written as '\''. Safe for any text (spaces, quotes, $, `, \, *, ;,
newlines). The empty text gives ''.*/
QString sh_quote(const QString &s);
/*!A path of a profile: "~" and a leading "~/" become "$HOME" (expanded by the remote shell), the rest is quoted with
sh_quote. "~user/..." is not expanded.*/
QString sh_quote_path(const QString &path);
/*!Words quoted with sh_quote, separated by spaces.*/
QString sh_join(const QStringList &words);

//------------------------------------------------------------------------------------------------
// profiles

/*!A remote computer.*/
struct remote_profile
{
	/*!name shown in the GUI (unique)*/
	QString name;
	/*!host name or address (or a Host alias of ~/.ssh/config)*/
	QString host;
	/*!user name ("" = ssh's default: ~/.ssh/config or the local user name)*/
	QString user;
	/*!port (0 = ssh's default, 22 or ~/.ssh/config)*/
	int port = 0;
	/*!private key file on this computer ("" = ssh's default keys and the agent)*/
	QString identity;
	/*!diffmicro on the remote computer: a path or a name found on the remote PATH of a non-interactive shell*/
	QString diffmicro = "diffmicro";
	/*!remote folder of the runs (created if needed); relative paths of user.txt are relative to it*/
	QString work_folder = "~/diffmicro-runs";
	/*!share one ssh connection between the calls (ControlMaster; ignored where not supported, see the file comment)*/
	bool share_connection = true;

	/*!user@host or host*/
	QString destination() const;
	/*!"" if usable, else why not (empty host, characters not allowed, ...)*/
	QString problem() const;
	bool operator==(const remote_profile &o) const;
};

/*!Profiles saved in the settings (group remote_profiles).*/
QVector<remote_profile> load_profiles();
void save_profiles(const QVector<remote_profile> &profiles);
/*!profile by name; false if none*/
bool find_profile(const QString &name, remote_profile &p);

//------------------------------------------------------------------------------------------------
// ssh command lines

/*!The ssh program: environment variable DMGUI_SSH, else the setting "ssh_executable", else "ssh" (searched on PATH;
on Windows 10 and later the OpenSSH client is C:\Windows\System32\OpenSSH\ssh.exe).*/
QString ssh_program();
void set_ssh_program(const QString &path);
/*!Arguments of ssh to run script on the remote computer:
-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4
[-o ControlMaster=auto -o ControlPath=<folder>/dmgui-%C -o ControlPersist=120] -T [-p port] [-i identity] [-l user]
-- host "sh -c '<script>'". The Control options when connection_sharing_active(p) and allow_sharing (the start of a
run is sent without them: it is not repeated after a failure, see the file comment).*/
QStringList ssh_arguments(const remote_profile &p, const QString &script, bool allow_sharing = true);

/*!Connection sharing (ControlMaster) can be used with the ssh client of this system: false on Windows.*/
bool connection_sharing_supported();
/*!Folder of the control sockets ("" if none is usable: no sharing). Created with mode 0700 when needed.*/
QString connection_sharing_dir();
/*!The ssh calls to p use connection sharing now: enabled in the profile, supported, a control folder, and not turned
off for this computer after a failure (disable_connection_sharing).*/
bool connection_sharing_active(const remote_profile &p);
/*!A failed ssh call (exit code, standard error) whose cause is the connection sharing: the control socket cannot be
created or reached, the master has gone, or the ssh client does not know the ControlPath tokens.*/
bool is_sharing_failure(int exit_code, const QString &stderr_text);
/*!Turns the sharing off for p's computer until the GUI ends (why: shown by connection_sharing_note). true if it was
active, i.e. the failed call can be repeated without it.*/
bool disable_connection_sharing(const remote_profile &p, const QString &why);
/*!Why the sharing is off for p's computer in this session ("" if it is not).*/
QString connection_sharing_note(const remote_profile &p);
/*!Turns the sharing on again for every computer (tests; a new GUI session starts with it on).*/
void reset_connection_sharing();

/*!Exit codes of the scripts below for problems found on the remote side (diffmicro uses 0..3, ssh 255).*/
enum remote_exit_code
{
	REMOTE_NO_WORK_FOLDER = 90, //!<work or run folder cannot be created / entered
	REMOTE_WRITE_FAILED = 91,   //!<the configuration cannot be written
	REMOTE_NO_DIFFMICRO = 93,   //!<the diffmicro executable is not found
	REMOTE_NOT_STARTED = 94,    //!<the detached run wrote no process id
	REMOTE_NO_RUN_FOLDER = 95,  //!<the run folder does not exist (removed?)
	REMOTE_NOT_THIS_RUN = 96,   //!<the process id belongs to another program (the run has ended)
	REMOTE_NO_FOLDER = 97,      //!<a folder to list cannot be entered
	REMOTE_NO_FILE = 98,        //!<a file to read does not exist, cannot be read or is too large
	REMOTE_NOT_A_RUN_FOLDER = 99 //!<a folder to delete is not a run folder directly inside the work folder
};

/*!Explanation of a failed ssh call for the user ("" if it is not a connection problem): authentication (keys only),
unknown or changed host key, name resolution, refused / timed out connection, ssh not found (failed_to_start),
missing remote diffmicro. dest: user@host for the messages.*/
QString explain_ssh_failure(int exit_code, const QString &stderr_text, const QString &dest, bool failed_to_start = false);

//------------------------------------------------------------------------------------------------
// remote scripts (POSIX sh; run as sh -c '<script>')

/*!diffmicro --version*/
QString script_version(const remote_profile &p);
/*!configuration on the standard input -> temporary file in the work folder, diffmicro --check on it, file removed;
exit code of diffmicro. name: file name used for the temporary copy (shown in the messages).*/
QString script_check(const remote_profile &p, const QString &name);
/*!Starts a detached run: configuration on the standard input -> <run_dir>/user.txt, then
cd <work folder>; nohup [setsid] sh -c '<wrapper>' dmgui-run <run_dir> <diffmicro> <args> <run_dir>/user.txt &
The wrapper runs diffmicro in the background with the output into log.txt, writes its process id into pid, waits for
it and writes the exit code into rc (rc.tmp, then renamed). Prints "@@dmgui-pid <pid>" when the pid file exists.
args: the diffmicro arguments before the configuration (--progress --no-wait [--set start=1]).*/
QString script_start(const remote_profile &p, const QString &run_dir, const QStringList &args);
/*!Follows log.txt from byte offset (0 = from the start) until the run has ended (rc written, or the process gone),
then writes on the standard error "@@dmgui-end rc=<code or none> size=<bytes of log.txt>".*/
QString script_follow(const QString &run_dir, qint64 pid, qint64 offset);
/*!The bytes of log.txt from offset on.*/
QString script_log_from(const QString &run_dir, qint64 offset);
/*!kill -<signal> pid, only if the run has not ended and the process is diffmicro of this run (Linux: /proc).*/
QString script_signal(const QString &run_dir, qint64 pid, const QString &signal);
/*!"@@dmgui-status running" / "finished rc=<n>" / "lost" (ended without exit code) / "missing" (no run folder)*/
QString script_status(const QString &run_dir, qint64 pid);
/*!Deletes the folder of an ended run (user.txt, log.txt, pid, rc; the outputs are in path_output, not touched):
only if, with symbolic links resolved, it is a run-* folder directly inside the work folder of p and holds a user.txt,
and the run is not going on (no rc and process pid alive and diffmicro of this run: exit REMOTE_NOT_THIS_RUN).
Prints "@@dmgui-deleted <folder>", or "@@dmgui-deleted none" if the folder does not exist (any more).*/
QString script_delete_run(const remote_profile &p, const QString &run_dir, qint64 pid);
/*!names of the regular files of a folder (one per line), the folder relative to the work folder*/
QString script_list_files(const remote_profile &p, const QString &folder);
/*!The content of a (small) text file, the path relative to the work folder; exit code REMOTE_NO_FILE and a "dmgui:"
message on the standard error if it is not a readable file or larger than max_bytes.*/
QString script_read_file(const remote_profile &p, const QString &path, qint64 max_bytes);
/*!file names on the standard input (one per line, relative to the work folder): "<size>" or "-1" per line*/
QString script_sizes(const remote_profile &p);
/*!file names on the standard input: per file "@@F <size>\n" + the bytes, or "@@E\n" if it cannot be read*/
QString script_fetch(const remote_profile &p);

/*!Folder of a run: <work folder>/<id>.*/
QString remote_run_dir(const remote_profile &p, const QString &id);
/*!New run id: run-<yyyyMMdd-hhmmss>-<4 hex digits>.*/
QString new_run_id();

//------------------------------------------------------------------------------------------------
// one ssh call, waited for

struct ssh_result
{
	int exit_code = -1;
	bool failed_to_start = false;
	bool timed_out = false;
	QByteArray out;
	QString err;
	/*!explain_ssh_failure, or the remote error lines for other failures ("" when exit code 0)*/
	QString problem;
	bool ok() const { return exit_code == 0 && !failed_to_start && !timed_out; }
};
/*!Runs ssh with script, input on its standard input, waits at most timeout_ms (the GUI keeps painting: local event
loop without user input).*/
ssh_result ssh_run(const remote_profile &p, const QString &script, const QByteArray &input = QByteArray(), int timeout_ms = 60000);

/*!Test of a profile: diffmicro --version over ssh. version: its last output line. false: problem in message.*/
bool test_connection(const remote_profile &p, QString &version, QString &message);

/*!Image files of a remote folder (dmf::order_image_files on the names listed by script_list_files; full paths with
'/'). false: message.*/
bool list_remote_images(const remote_profile &p, const QString &folder, QStringList &files, QString &message);

//------------------------------------------------------------------------------------------------
// framed download

/*!Copies remote files to local paths in one ssh call (script_fetch). Each file is written as <local>.part and
renamed when complete. Signals in the GUI thread.*/
class remote_fetch : public QObject
{
	Q_OBJECT
public:
	explicit remote_fetch(QObject *parent = nullptr);
	~remote_fetch() override;
	/*!pairs (remote path, local path); total_bytes: for the progress (0 if unknown). false if busy.*/
	bool start(const remote_profile &p, const QVector<QPair<QString, QString>> &files, qint64 total_bytes = 0);
	void cancel();
	bool busy() const { return m_proc != nullptr; }
	/*!files copied, and those that could not be read remotely or written locally*/
	const QStringList &copied() const { return m_copied; }
	const QStringList &failed() const { return m_failed; }
	qint64 bytes() const { return m_bytes; }

	/*!Same, waited for (single frames of the image browser). false: message.*/
	static bool fetch_now(const remote_profile &p, const QVector<QPair<QString, QString>> &files, QString &message, int timeout_ms = 120000);

signals:
	void progress(qint64 bytes, qint64 total, int files_done, int files_total);
	/*!ok: every file copied; message otherwise*/
	void finished(bool ok, const QString &message);

private:
	void on_data();
	void on_end(int code, QProcess::ExitStatus st);
	bool open_next();
	void finish(bool ok, const QString &message);
	QProcess *m_proc = nullptr;
	remote_profile m_profile;
	QVector<QPair<QString, QString>> m_files;
	QByteArray m_buf, m_err;
	int m_index = 0;
	qint64 m_remaining = -1;   //!<bytes left of the current file (-1: header expected)
	qint64 m_bytes = 0, m_total = 0;
	QFile *m_out = nullptr;
	QStringList m_copied, m_failed;
	bool m_cancelled = false;
	QString m_local_error;
};

//------------------------------------------------------------------------------------------------
// run records

/*!What the GUI keeps about a remote run (settings group remote_runs/<id>), to re-attach after a restart.*/
struct remote_run_record
{
	QString id;
	/*!the profile as it was at the start (later edits of the profile do not change the run)*/
	remote_profile profile;
	QString run_dir;
	qint64 pid = 0;
	QDateTime started;
	/*!local configuration file the run was started from (for information)*/
	QString config;
	/*!FIFO (expected stages)*/
	bool fifo = true;
	/*!remote output folder and base name of the outputs*/
	QString output_folder, output_base;
	/*!"running", "finished", "lost" (ended without exit code), "missing" (run folder removed)*/
	QString state = "running";
	int exit_code = -1;
	/*!local folder the results were copied to ("" if none)*/
	QString local_copy;
};

/*!Deletes the remote folder of the run r (script_delete_run) after local checks: a run id of this GUI
(run-yyyyMMdd-hhmmss-xxxx), a recorded run folder <...>/<id>, usable profile (inside the work folder: remote check). false: why in
message (the record is not changed here). message: the deleted folder, or that it was already gone.*/
bool delete_remote_run_folder(const remote_run_record &r, QString &message);

QVector<remote_run_record> load_run_records();
bool load_run_record(const QString &id, remote_run_record &r);
void save_run_record(const remote_run_record &r);
void remove_run_record(const QString &id);

/*!@result lines of a log (kind, file).*/
QVector<QPair<QString, QString>> result_files_of_log(const QString &log_text);

} // namespace dmgui

#endif
