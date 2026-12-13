/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
test_remote.cpp: tests of the remote runs over ssh (Phase 2.5): quoting, command lines, and complete remote runs.

The remote computer is simulated by tests/fake_ssh.sh (DMGUI_SSH): it runs the remote command on this computer through
"sh -c" as sshd does, so the quoting, the detached start, the log following, stop, re-attach and the copies go through
the same code and the same shells as with a real server. Failures of ssh (authentication, unknown host key, refused
connection) are simulated by the fake with the messages of OpenSSH.

With DMGUI_TEST_SSH_HOST=<host> (and optionally DMGUI_TEST_SSH_WORK=<remote folder>), remote_real_ssh runs a remote run
through the real ssh client against that host (e.g. localhost with a key already set up); the test data and diffmicro
must have the same paths there (localhost). Skipped otherwise.
*/
#include "dmgui_backend.h"
#include "dmgui_config.h"
#include "dmgui_images.h"
#include "dmgui_main_window.h"
#include "dmgui_progress.h"
#include "dmgui_remote.h"
#include "dmgui_remote_ui.h"
#include "dmgui_results.h"
#include "dmgui_run.h"
#include "dmgui_ssh_backend.h"

#include <QCheckBox>
#include <QApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QLineEdit>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSignalSpy>
#include <QTabWidget>
#include <QTableWidget>
#include <QTest>

#include <functional>

using namespace dmgui;

namespace {

QString work_dir() { return DMGUI_TEST_WORK; }
QString data_dir() { return DMGUI_TEST_DATA; }
QString diffmicro_exe() { return DMGUI_TEST_DIFFMICRO; }
QString fake_ssh() { return DMGUI_TEST_FAKE_SSH; }
bool have_data() { return !data_dir().isEmpty() && QFileInfo::exists(data_dir() + "/brownian_128"); }
bool have_diffmicro() { return !diffmicro_exe().isEmpty() && QFileInfo(diffmicro_exe()).isExecutable(); }

QByteArray read_all(const QString &path)
{
	QFile f(path);
	if (!f.open(QIODevice::ReadOnly)) return QByteArray();
	return f.readAll();
}

bool write_all(const QString &path, const QByteArray &b)
{
	QFile f(path);
	if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
	return f.write(b) == b.size();
}

QString fresh_dir(const QString &name)
{
	QDir d(work_dir() + "/" + name);
	d.removeRecursively();
	QDir().mkpath(d.path());
	return d.path();
}

QString make_config(const QString &cfg_name, const QString &file, const QMap<QString, QString> &fields)
{
	QString text = QString::fromUtf8(read_all(data_dir() + "/cfg_" + cfg_name + ".txt"));
	for (auto it = fields.begin(); it != fields.end(); ++it)
	{
		QRegularExpression re("^" + QRegularExpression::escape(it.key()) + "[ \\t][^\\n]*$", QRegularExpression::MultilineOption);
		if (text.contains(re)) text.replace(re, it.key() + "\t" + it.value());
		else text += it.key() + "\t" + it.value() + "\n";
	}
	write_all(file, text.toUtf8());
	return file;
}

bool wait_for(const std::function<bool()> &cond, int timeout_ms)
{
	QElapsedTimer t;
	t.start();
	while (!cond())
	{
		if (t.elapsed() > timeout_ms) return false;
		QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
		QTest::qWait(10);
	}
	return true;
}

QMap<QString, QByteArray> folder_md5(const QString &dir, bool skip_log = false)
{
	QMap<QString, QByteArray> m;
	for (const QString &f : QDir(dir).entryList(QDir::Files))
	{
		if (skip_log && f.endsWith("_log.txt")) continue;
		m.insert(f, QCryptographicHash::hash(read_all(dir + "/" + f), QCryptographicHash::Md5).toHex());
	}
	return m;
}

/*!output of "sh -c <script>" (stdout), with extra environment*/
QByteArray run_sh(const QString &program, const QStringList &args, const QMap<QString, QString> &env = {})
{
	QProcess p;
	QProcessEnvironment e = QProcessEnvironment::systemEnvironment();
	for (auto it = env.begin(); it != env.end(); ++it) e.insert(it.key(), it.value());
	p.setProcessEnvironment(e);
	p.start(program, args);
	p.waitForFinished(20000);
	return p.readAllStandardOutput();
}

/*!texts that a quoting helper must survive*/
QStringList nasty_strings()
{
	return { "", "a", "a b", "  two  spaces  ", "it's", "'", "''", "'''a'''", "\"", "\"\"x\"", "$HOME", "${HOME}", "`id`", "$(id)",
		"a\\b", "\\", "\\'", "*", "?", "[a]", "a;b", "a&b", "a|b", "<x>", "!x", "#c", "~", "~/x", "x~", "line1\nline2", "tab\tx",
		"-n", "-e", "--", "-x y", "%s%d", "\xC3\xBC \xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC", "x ", "end\\", "a\rb", "{a,b}", "a=b c" };
}

/*!PNG of a widget, 1200 pixels wide, 256 colours (as main_window::save_screenshots)*/
bool save_small_png(QWidget *w, const QString &file)
{
	QElapsedTimer t;
	t.start();
	while (t.elapsed() < 300) { QCoreApplication::processEvents(); QTest::qWait(20); }
	return w->grab().scaledToWidth(1200, Qt::SmoothTransformation).toImage().convertToFormat(QImage::Format_Indexed8, Qt::ThresholdDither).save(file);
}

QString screenshot_dir()
{
	const QByteArray e = qgetenv("DMGUI_SCREENSHOT_DIR");
	const QString d = e.isEmpty() ? (work_dir() + "/screens_remote") : QString::fromLocal8Bit(e);
	QDir().mkpath(d);
	return d;
}

} // namespace

class test_remote : public QObject
{
	Q_OBJECT

private:
	/*!a profile of the fake remote computer, saved in the settings; work: remote work folder*/
	remote_profile fake_profile(const QString &work, const QString &name = "fake gpu-server")
	{
		remote_profile p;
		p.name = name;
		p.host = "fakehost.example";
		p.user = "tester";
		p.port = 2222;
		p.identity = work_dir() + "/no such key";
		p.diffmicro = diffmicro_exe();
		p.work_folder = work;
		save_profiles({ p });
		return p;
	}
	/*!remote work folder with characters that need quoting*/
	QString nasty_work(const QString &name)
	{
		const QString d = fresh_dir("remote " + name + " it's \"q\" $x;y");
		return d;
	}
	/*!main window, configuration opened, host = the fake profile, remote listing done*/
	bool remote_window(main_window &w, const QString &cfg, const remote_profile &p)
	{
		w.set_interactive(false);
		if (!w.open_config(cfg)) return false;
		w.runner()->set_diffmicro_path(diffmicro_exe());
		if (!w.runner()->set_host(p.name)) return false;
		return wait_for([&]() { return !w.listing_remote() && !w.form()->last_result().image_files.empty(); }, 30000);
	}
	/*!a local run with the controller (reference outputs)*/
	bool local_run(const QString &cfg, bool fifo)
	{
		run_controller c;
		QString err;
		if (!c.start_run(diffmicro_exe(), cfg, QFileInfo(cfg).absolutePath(), fifo, true, err)) return false;
		if (!wait_for([&]() { return !c.busy(); }, 600000)) return false;
		return c.status() == run_status::OK;
	}
	void remote_case(const QString &cfg_name, bool legacy = false);
	void kill_follow(const QString &run_id)
	{
		// the local ssh process following the log (and its shells): as if the connection dropped
		QProcess::execute("pkill", { "-f", QRegularExpression::escape(run_id) + ".*tail -c" });
	}

private slots:
	void initTestCase()
	{
		QDir().mkpath(work_dir());
		QVERIFY2(qgetenv("QT_QPA_PLATFORM") == "offscreen", "the tests run offscreen only (QT_QPA_PLATFORM=offscreen)");
		QVERIFY2(qgetenv("DISPLAY").isEmpty() && qgetenv("WAYLAND_DISPLAY").isEmpty(), "DISPLAY / WAYLAND_DISPLAY must be unset");
		QCoreApplication::setOrganizationName("diffmicro");
		QCoreApplication::setApplicationName("diffmicro-gui-test");
		// these tests run the diffmicro program (separate process); the in-process execution has its own tests (test_inprocess)
		QSettings().setValue("execution", "process");
		QVERIFY(QFileInfo(fake_ssh()).isExecutable());
	}

	void init()
	{
		QSettings().clear();
		reset_connection_sharing();
		qputenv("DMGUI_SSH", fake_ssh().toLocal8Bit());
		qunsetenv("FAKE_SSH_FAIL");
		qunsetenv("FAKE_SSH_FAIL_FILE");
		qunsetenv("FAKE_SSH_LOG");
	}

	//--------------------------------------------------------------------------------------------------------
	// quoting

	void quoting()
	{
		for (const QString &s : nasty_strings())
		{
			const QString q = sh_quote(s);
			// one shell
			QCOMPARE(QString::fromUtf8(run_sh("sh", { "-c", "printf '%s' " + q })), s);
			// two shells, as through ssh: the login shell runs "sh -c '<script>'"
			QCOMPARE(QString::fromUtf8(run_sh("sh", { "-c", "sh -c " + sh_quote("printf '%s' " + q) })), s);
			// bash too, if present (a common login shell)
			if (QFileInfo::exists("/bin/bash"))
				QCOMPARE(QString::fromUtf8(run_sh("/bin/bash", { "-c", "sh -c " + sh_quote("printf '%s' " + q) })), s);
			// the complete ssh command line of the GUI, through the fake ssh
			remote_profile p;
			p.host = "h";
			QCOMPARE(QString::fromUtf8(run_sh(fake_ssh(), ssh_arguments(p, "printf '%s' " + q))), s);
		}
		QCOMPARE(sh_quote(""), QString("''"));
		QCOMPARE(sh_quote("it's"), QString("'it'\\''s'"));
		// words: each one survives as one argument
		const QStringList words = nasty_strings();
		const QString out = QString::fromUtf8(run_sh("sh", { "-c", "for a in " + sh_join(words) + "; do printf '[%s]' \"$a\"; done" }));
		QString expected;
		for (const QString &w : words) expected += "[" + w + "]";
		QCOMPARE(out, expected);
		// profile paths: ~ and ~/ are the remote $HOME, the rest is literal
		const QMap<QString, QString> env = { { "HOME", "/h o'me \"$x\"" } };
		auto expand = [&](const QString &path) { return QString::fromUtf8(run_sh("sh", { "-c", "printf '%s' " + sh_quote_path(path) }, env)); };
		QCOMPARE(expand("~"), QString("/h o'me \"$x\""));
		QCOMPARE(expand("~/"), QString("/h o'me \"$x\"/"));
		QCOMPARE(expand("~/runs it's/$y"), QString("/h o'me \"$x\"/runs it's/$y"));
		QCOMPARE(expand("~user/x"), QString("~user/x"));
		QCOMPARE(expand("/abs/~/x"), QString("/abs/~/x"));
		QCOMPARE(expand("rel dir"), QString("rel dir"));
	}

	//--------------------------------------------------------------------------------------------------------
	// command lines

	void command_lines()
	{
		remote_profile p;
		p.name = "n";
		p.host = "h.example";
		p.user = "bob";
		p.port = 2222;
		p.identity = "/keys/my key";
		p.share_connection = false;   // connection sharing: see connection_sharing()
		QStringList a = ssh_arguments(p, "true");
		QCOMPARE(a, QStringList({ "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
			"-T", "-p", "2222", "-i", "/keys/my key", "-l", "bob", "--", "h.example", "sh -c 'true'" }));
		remote_profile q;
		q.host = "h";
		q.share_connection = false;
		QCOMPARE(ssh_arguments(q, "x y"), QStringList({ "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
			"-o", "ServerAliveCountMax=4", "-T", "--", "h", "sh -c 'x y'" }));
		QCOMPARE(p.destination(), QString("bob@h.example"));
		QCOMPARE(q.destination(), QString("h"));
		// host / user names that ssh could take as options or that are not names
		QVERIFY(p.problem().isEmpty());
		for (const QString &h : { "", "-oProxyCommand=touch x", "a b", "h;rm", "h`x`", "u@h", "$(x)" })
		{
			remote_profile r = p;
			r.host = h;
			QVERIFY2(!r.problem().isEmpty(), qPrintable(h));
		}
		for (const QString &u : { "-l", "a b", "u'", "u@x" })
		{
			remote_profile r = p;
			r.user = u;
			QVERIFY2(!r.problem().isEmpty(), qPrintable(u));
		}
		{ remote_profile r = p; r.name = " "; QVERIFY(!r.problem().isEmpty()); }
		{ remote_profile r = p; r.diffmicro = ""; QVERIFY(!r.problem().isEmpty()); }
		{ remote_profile r = p; r.work_folder = ""; QVERIFY(!r.problem().isEmpty()); }

		// scripts: content, and every one is valid POSIX sh (sh -n), also for bash --posix
		p.work_folder = "~/runs it's";
		p.diffmicro = "/opt/dm $x/diffmicro";
		const QString rd = remote_run_dir(p, "run-1");
		QCOMPARE(rd, QString("~/runs it's/run-1"));
		{ remote_profile r = p; r.work_folder = "/w/"; QCOMPARE(remote_run_dir(r, "id"), QString("/w/id")); }
		QVERIFY(QRegularExpression("^run-\\d{8}-\\d{6}-[0-9a-f]{4}$").match(new_run_id()).hasMatch());
		const QStringList args = run_controller::run_arguments("cfg", true);
		QCOMPARE(args, QStringList({ "--progress", "--no-wait", "--set", "start=1", "cfg" }));
		QStringList a2 = args;
		a2.removeLast();
		const QString start = script_start(p, rd, a2);
		QVERIFY(start.contains("nohup $S sh -c "));
		QVERIFY(start.contains("command -v setsid"));
		QVERIFY(start.contains("dmgui-run \"$D\" \"$X\" '--progress' '--no-wait' '--set' 'start=1' \"$D/user.txt\""));
		QVERIFY(start.contains("D=\"$HOME\"/'runs it'\\''s/run-1'"));
		QVERIFY(start.contains("X='/opt/dm $x/diffmicro'"));
		QVERIFY(start.contains("@@dmgui-pid"));
		QVERIFY(start.contains("< /dev/null &"));
		QVERIFY(script_follow("/r", 42, 100).contains("tail -c +101 -f log.txt"));
		QVERIFY(script_follow("/r", 42, 0).contains("P=42;"));
		QVERIFY(script_log_from("/r", 7).contains("tail -c +8 log.txt"));
		QVERIFY(script_signal("/r", 42, "TERM").contains("kill -TERM \"$P\""));
		QVERIFY(script_signal("/r", 42, "KILL").contains("kill -KILL \"$P\""));
		QVERIFY(script_signal("/r", 42, "TERM").contains("/proc/$P/cmdline"));
		QVERIFY(script_version(p).contains("exec \"$X\" --version"));
		QVERIFY(script_check(p, "user.txt").contains("\"$X\" --check \"$C\""));
		QVERIFY(script_list_files(p, "/img it's/").contains("F='/img it'\\''s/'"));
		QVERIFY(script_sizes(p).contains("read -r f"));
		QVERIFY(script_fetch(p).contains("@@F"));
		const QStringList scripts = { start, script_follow(rd, 42, 0), script_log_from(rd, 0), script_signal(rd, 42, "TERM"),
			script_status(rd, 42), script_version(p), script_check(p, "u it's.txt"), script_list_files(p, "/a b/"), script_sizes(p), script_fetch(p), script_delete_run(p, rd, 42), script_read_file(p, "v it's.txt", 1000) };
		for (const QString &s : scripts)
		{
			QProcess sh;
			sh.start("sh", { "-n", "-c", s });
			QVERIFY(sh.waitForFinished(10000));
			QVERIFY2(sh.exitCode() == 0, qPrintable(s + "\n" + sh.readAllStandardError()));
			if (QFileInfo::exists("/bin/bash"))
			{
				QProcess b;
				b.start("/bin/bash", { "--posix", "-n", "-c", s });
				QVERIFY(b.waitForFinished(10000));
				QVERIFY2(b.exitCode() == 0, qPrintable(s));
			}
			QVERIFY2(!s.contains('\n'), "a script on one line (login shells such as csh refuse newlines in quotes)");
		}

		// ssh failures explained
		const QString d = "bob@h.example";
		QVERIFY(explain_ssh_failure(255, "bob@h.example: Permission denied (publickey,password).", d).contains("authentication failed"));
		QVERIFY(explain_ssh_failure(255, "bob@h.example: Permission denied (publickey,password).", d).contains("ssh-copy-id bob@h.example"));
		QVERIFY(explain_ssh_failure(255, "No ED25519 host key is known for h.example and you have requested strict checking.\r\nHost key verification failed.", d)
			.contains("unknown host key of h.example: connect once in a terminal"));
		QVERIFY(explain_ssh_failure(255, "@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @\nHost key verification failed.", d).contains("CHANGED"));
		QVERIFY(explain_ssh_failure(255, "ssh: Could not resolve hostname h.example: Name or service not known", d).contains("unknown host name"));
		QVERIFY(explain_ssh_failure(255, "ssh: connect to host h.example port 22: Connection refused", d).contains("connection refused"));
		QVERIFY(explain_ssh_failure(255, "ssh: connect to host h.example port 22: Connection timed out", d).contains("timed out"));
		QVERIFY(explain_ssh_failure(255, "something else", d).contains("exit code 255"));
		QVERIFY(explain_ssh_failure(93, "dmgui: remote diffmicro not found: x", d).contains("diffmicro not found"));
		QVERIFY(explain_ssh_failure(1, "invalid path_output", d).isEmpty());
		QVERIFY(explain_ssh_failure(-1, QString(), d, true).contains("OpenSSH"));
		// results of a log
		const auto res = result_files_of_log("text\n@result kind=azimuthal file=/o b/x_dinamics.mat\n@progress stage=load done=1 total=2\n"
			"@result kind=log file=/o b/x_log.txt\r\n@done status=ok\n");
		QCOMPARE(res.size(), 2);
		QCOMPARE(res[0], qMakePair(QString("azimuthal"), QString("/o b/x_dinamics.mat")));
		QCOMPARE(res[1], qMakePair(QString("log"), QString("/o b/x_log.txt")));
		// the dmf ordering used for remote listings is the one of list_image_files
		if (have_data())
		{
			std::vector<std::string> listed, names, ordered;
			QVERIFY(dmf::list_image_files((data_dir() + "/brownian_128/").toStdString(), listed));
			QStringList entries = QDir(data_dir() + "/brownian_128").entryList(QDir::Files);
			std::reverse(entries.begin(), entries.end());
			for (const QString &e : entries) names.push_back(e.toStdString());
			dmf::order_image_files((data_dir() + "/brownian_128/").toStdString(), names, ordered, '/');
			QVERIFY(ordered == listed);
		}
	}

	void dmf_remote_validation()
	{
		// paths of another computer: text only, no folder read here
		dmf::config_document doc;
		doc.read_string("path_images\t/no/such dir/imgs/\npath_output\t/no/out/\nfrequency_max\t64\nEXECUTION_MODE\t0\n"
			"file_valid_images\t/no/valid.txt\nimages_interval\t2 20\n", "user.txt");
		std::vector<dmf::message> msgs;
		const dmf::field_map fields = dmf::parse_fields(doc, msgs);
		QVERIFY(msgs.empty());
		const dmf::validation_result local = dmf::validate_config(fields);
		QVERIFY(!local.ok);   // checked here: the folders do not exist
		dmf::validate_options o;
		o.check_files = false;
		o.separator = '/';
		dmf::validation_result r = dmf::validate_config(fields, dmf::user_config(), o);
		QVERIFY(r.ok);
		QCOMPARE((int)(r.messages.size()), 1);   // time correlation + valid-image file -> FIFO
		QVERIFY(QString::fromStdString(r.messages[0].text).contains("execution mode set to FIFO"));
		QVERIFY(r.values.execution_mode_fifo);
		QVERIFY(r.image_files.empty());
		QCOMPARE(QString::fromStdString(r.outputs.base), QString("imgs"));
		QCOMPARE(QString::fromStdString(r.outputs.azimuthal), QString("/no/out/imgs_dinamics.mat"));
		QCOMPARE(r.values.first_image, (std::uint64_t)(2));
		QCOMPARE(r.values.last_image, (std::uint64_t)(20));
		// with the remote listing: the interval and the derived values
		std::vector<std::string> names = { "b_10.tif", "a_2.tif", "x.txt", "c_1.png" }, files;
		for (int k = 11; k <= 16; ++k) names.push_back("d_" + std::to_string(k) + ".tif");
		dmf::order_image_files("/no/such dir/imgs/", names, files, '/');
		QCOMPARE((int)(files.size()), 9);
		QCOMPARE(QString::fromStdString(files[0]), QString("/no/such dir/imgs/c_1.png"));
		QCOMPARE(QString::fromStdString(files[2]), QString("/no/such dir/imgs/b_10.tif"));
		o.folder_files = &files;
		r = dmf::validate_config(fields, dmf::user_config(), o);
		QVERIFY(r.ok);
		QCOMPARE((int)(r.image_files.size()), 8);   // 2 .. 9 (last reduced from 20, warning)
		QCOMPARE((int)(r.valid_image.size()), 9);   // not read: all valid
		QCOMPARE(r.values.last_image, (std::uint64_t)(9));
		bool warned = false;
		for (const dmf::message &m : r.messages) warned = warned || QString::fromStdString(m.text).contains("is beyond the 9 image files");
		QVERIFY(warned);
		// the valid-image file read on the other computer: same rules and messages as a local file
		{
			dmf::validate_options ov = o;
			const std::string good = "1\n0\n1\n1\n1\n0\n1\n1\n1\n\n";
			ov.valid_images_text = &good;
			dmf::validation_result rv = dmf::validate_config(fields, dmf::user_config(), ov);
			QVERIFY(rv.ok);
			QCOMPARE(rv.valid_image, std::vector<bool>({ true, false, true, true, true, false, true, true, true }));
			const std::string few = "1\n0\n";
			ov.valid_images_text = &few;
			rv = dmf::validate_config(fields, dmf::user_config(), ov);
			QVERIFY(!rv.ok);
			QVERIFY(QString::fromStdString(rv.messages.back().text).contains("invalid file_valid_images : 2 values for 9 image files"));
			const std::string bad = "1\nx\n";
			ov.valid_images_text = &bad;
			rv = dmf::validate_config(fields, dmf::user_config(), ov);
			QVERIFY(!rv.ok);
			bool found = false;
			for (const dmf::message &m : rv.messages) found = found || QString::fromStdString(m.text).contains("/no/valid.txt line 2 : \"x\" must be 0 or 1");
			QVERIFY(found);
		}
		// syntactic errors are still errors; first >= last without listing
		doc.set("images_interval", "5 3");
		doc.set("frequency_max", "x");
		o.folder_files = nullptr;
		r = dmf::validate_config(dmf::parse_fields(doc, msgs), dmf::user_config(), o);
		QVERIFY(!r.ok);
		QCOMPARE((int)(r.messages.size()), 1);   // frequency_max (returns before the interval)
		doc.set("frequency_max", "64");
		r = dmf::validate_config(dmf::parse_fields(doc, msgs), dmf::user_config(), o);
		QVERIFY(!r.ok);
		QVERIFY(QString::fromStdString(r.messages.back().text).contains("must be smaller than the last one"));
		// flg_file_valid_image 1 needs the field, not the file
		doc.set("images_interval", "0 0");
		doc.set("flg_file_valid_image", "1");
		QVERIFY(dmf::validate_config(dmf::parse_fields(doc, msgs), dmf::user_config(), o).ok);
		doc.remove("file_valid_images");
		QVERIFY(!dmf::validate_config(dmf::parse_fields(doc, msgs), dmf::user_config(), o).ok);
	}

	void profiles_and_records()
	{
		remote_profile a;
		a.name = "a";
		a.host = "ha";
		remote_profile b = a;
		b.name = "b b";
		b.user = "u";
		b.port = 22;
		b.identity = "/k";
		b.diffmicro = "~/bin/diffmicro";
		b.work_folder = "/w it's";
		save_profiles({ a, b });
		QCOMPARE(load_profiles().size(), 2);
		remote_profile c;
		QVERIFY(find_profile("b b", c));
		QVERIFY(c == b);
		QVERIFY(!find_profile("x", c));
		remote_run_record r;
		r.id = "run-20261213-120000-abcd";
		r.profile = b;
		r.run_dir = "/w it's/run-20261213-120000-abcd";
		r.pid = 12345;
		r.started = QDateTime::currentDateTime();
		r.config = "/c/user.txt";
		r.fifo = false;
		r.output_folder = "/o/";
		r.output_base = "brownian_128";
		save_run_record(r);
		remote_run_record s;
		QVERIFY(load_run_record(r.id, s));
		QVERIFY(s.profile == b);
		QCOMPARE(s.run_dir, r.run_dir);
		QCOMPARE(s.pid, (qint64)(12345));
		QCOMPARE(s.fifo, false);
		QCOMPARE(s.state, QString("running"));
		QCOMPARE(load_run_records().size(), 1);
		remove_run_record(r.id);
		QVERIFY(!load_run_record(r.id, s));
		// the profiles dialog edits and saves them
		profiles_dialog d;
		QCOMPARE(d.profiles().size(), 2);
		QVERIFY(d.select("b b"));
		QCOMPARE(d.field("host")->text(), QString("ha"));
		d.add_profile();
		QTest::keyClicks(d.field("host"), "new.example");
		QVERIFY(d.save());
		QCOMPARE(load_profiles().size(), 3);
		QCOMPARE(load_profiles()[2].host, QString("new.example"));
		d.field("name")->setText("a");
		emit d.field("name")->textEdited("a");
		QVERIFY(!d.save());   // two profiles named "a"
	}

	//--------------------------------------------------------------------------------------------------------
	// connection

	void connection_and_failures()
	{
		if (!have_diffmicro()) QSKIP("no diffmicro");
		const QString work = nasty_work("conn");
		remote_profile p = fake_profile(work);
		const QString log = work_dir() + "/fake_ssh_conn.log";
		QFile::remove(log);
		qputenv("FAKE_SSH_LOG", log.toLocal8Bit());
		QString version, message;
		QVERIFY2(test_connection(p, version, message), qPrintable(message));
		QVERIFY(version.startsWith("diffmicro v."));
		// every call in BatchMode, with the profile's options
		const QString calls = QString::fromUtf8(read_all(log));
		QVERIFY(calls.startsWith("-o | BatchMode=yes"));
		QVERIFY(calls.contains("-p | 2222 | -i | " + p.identity + " | -l | tester | -- | fakehost.example | sh -c "));
		// remote diffmicro missing
		remote_profile m = p;
		m.diffmicro = "/no/such dir/diffmicro";
		QVERIFY(!test_connection(m, version, message));
		QVERIFY2(message.contains("diffmicro not found"), qPrintable(message));
		// authentication failure: a clear message pointing to the keys
		qputenv("FAKE_SSH_FAIL", "auth");
		QVERIFY(!test_connection(p, version, message));
		QVERIFY2(message.contains("authentication failed for tester@fakehost.example") && message.contains("keys only") &&
			message.contains("ssh-copy-id"), qPrintable(message));
		// unknown host key: ssh's verdict, and connect once in a terminal
		qputenv("FAKE_SSH_FAIL", "hostkey");
		QVERIFY(!test_connection(p, version, message));
		QVERIFY2(message.contains("unknown host key of fakehost.example") && message.contains("connect once in a terminal"), qPrintable(message));
		qputenv("FAKE_SSH_FAIL", "changed");
		QVERIFY(!test_connection(p, version, message));
		QVERIFY2(message.contains("CHANGED"), qPrintable(message));
		// no ssh program
		qputenv("DMGUI_SSH", "/no/such/ssh");
		QVERIFY(!test_connection(p, version, message));
		QVERIFY2(message.contains("could not be started"), qPrintable(message));
		qputenv("DMGUI_SSH", fake_ssh().toLocal8Bit());
		qunsetenv("FAKE_SSH_FAIL");

		// the same through the run page and its runs
		if (!have_data()) return;
		const QString dir = fresh_dir("remote_fail");
		QDir().mkpath(dir + "/out");
		const QString cfg = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		main_window w;
		QVERIFY(remote_window(w, cfg, p));
		QVERIFY(w.runner()->test_connection_now());
		QVERIFY(w.runner()->version_text().contains("connection OK - remote version: diffmicro v."));
		qputenv("FAKE_SSH_FAIL", "auth");
		QVERIFY(!w.runner()->test_connection_now());
		QVERIFY(w.runner()->version_text().contains("authentication failed"));
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 30000));
		QCOMPARE(w.runner()->controller()->status(), run_status::FAILED_TO_START);
		QVERIFY2(w.runner()->status_text().contains("authentication failed") && w.runner()->status_text().contains("ssh-copy-id"),
			qPrintable(w.runner()->status_text()));
		QVERIFY(load_run_records().isEmpty());
		QVERIFY(w.runner()->check());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 30000));
		QCOMPARE(w.runner()->controller()->status(), run_status::CONNECTION_FAILED);
		QVERIFY2(w.runner()->status_text().contains("authentication failed"), qPrintable(w.runner()->status_text()));
		qputenv("FAKE_SSH_FAIL", "hostkey");
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 30000));
		QCOMPARE(w.runner()->controller()->status(), run_status::FAILED_TO_START);
		QVERIFY2(w.runner()->status_text().contains("unknown host key") && w.runner()->status_text().contains("connect once in a terminal"),
			qPrintable(w.runner()->status_text()));
		qunsetenv("FAKE_SSH_FAIL");
		QDir(dir).removeRecursively();
	}

	void connection_sharing()
	{
		// ControlMaster options: on by default where supported, off in the profile; a broken master -> plain connections
		remote_profile q;
		q.host = "h";
		QVERIFY(q.share_connection);
#ifdef _WIN32
		QVERIFY(!connection_sharing_supported());
		QVERIFY(!ssh_arguments(q, "x").join(' ').contains("Control"));
		QSKIP("no connection sharing on Windows");
#endif
		QVERIFY(connection_sharing_supported());
		const QString dir = connection_sharing_dir();
		QVERIFY2(!dir.isEmpty(), "no folder for the control sockets");
		QFileInfo di(dir);
		QVERIFY(di.isDir());
		QCOMPARE(di.permissions() & (QFile::ReadGroup | QFile::WriteGroup | QFile::ExeGroup | QFile::ReadOther | QFile::WriteOther | QFile::ExeOther),
			QFile::Permissions());
		QVERIFY(!dir.contains(' ') && !dir.contains('%'));
		QCOMPARE(ssh_arguments(q, "x y"), QStringList({ "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
			"-o", "ServerAliveCountMax=4", "-o", "ControlMaster=auto", "-o", "ControlPath=" + dir + "/dmgui-%C", "-o", "ControlPersist=120",
			"-T", "--", "h", "sh -c 'x y'" }));
		// not for the start of a run
		QVERIFY(!ssh_arguments(q, "x", false).join(' ').contains("Control"));
		q.share_connection = false;
		QVERIFY(!ssh_arguments(q, "x").join(' ').contains("Control"));
		// saved with the profile; profiles saved before the option have it on
		q.name = "a";
		remote_profile r = q;
		r.name = "b";
		r.share_connection = true;
		save_profiles({ q, r });
		remote_profile l;
		QVERIFY(find_profile("a", l) && !l.share_connection);
		QVERIFY(find_profile("b", l) && l.share_connection);
		QSettings().remove("remote_profiles/2/share_connection");   // profile "b" (arrays count from 1)
		QVERIFY(find_profile("b", l) && l.share_connection);
		profiles_dialog d;
		QVERIFY(d.select("a"));
		QVERIFY(d.share_connection()->isEnabled() && !d.share_connection()->isChecked());
		d.share_connection()->setChecked(true);
		QVERIFY(d.save());
		QVERIFY(find_profile("a", l) && l.share_connection);

		if (!have_diffmicro()) return;
		// broken connection sharing (control socket cannot be created): the call is repeated without it, and the
		// sharing stays off for that computer
		const QString work = nasty_work("mux");
		remote_profile p = fake_profile(work);
		QVERIFY(p.share_connection);
		const QString log = work_dir() + "/fake_ssh_mux.log";
		QFile::remove(log);
		qputenv("FAKE_SSH_LOG", log.toLocal8Bit());
		QString version, message;
		QVERIFY2(test_connection(p, version, message), qPrintable(message));   // sharing works (the fake ignores it)
		QStringList calls = QString::fromUtf8(read_all(log)).split('\n', Qt::SkipEmptyParts);
		QCOMPARE(calls.size(), 1);
		QVERIFY(calls[0].contains("-o | ControlMaster=auto | -o | ControlPath=" + dir + "/dmgui-%C | -o | ControlPersist=120 | -T"));
		qputenv("FAKE_SSH_FAIL", "mux");
		QVERIFY2(test_connection(p, version, message), qPrintable(message));
		QVERIFY(version.startsWith("diffmicro v."));
		calls = QString::fromUtf8(read_all(log)).split('\n', Qt::SkipEmptyParts);
		QCOMPARE(calls.size(), 3);
		QVERIFY(calls[1].contains("ControlMaster=auto"));
		QVERIFY(!calls[2].contains("Control"));
		QVERIFY(!connection_sharing_active(p));
		QVERIFY2(connection_sharing_note(p).contains("unix_listener"), qPrintable(connection_sharing_note(p)));
		QVERIFY(!ssh_arguments(p, "x").join(' ').contains("Control"));
		QVERIFY2(test_connection(p, version, message), qPrintable(message));
		calls = QString::fromUtf8(read_all(log)).split('\n', Qt::SkipEmptyParts);
		QCOMPARE(calls.size(), 4);
		QVERIFY(!calls[3].contains("Control"));
		// other computers keep it
		remote_profile o = p;
		o.host = "other.example";
		QVERIFY(connection_sharing_active(o));

		// listing, frame, check, run and copy with the sharing failing from the start
		if (!have_data()) return;
		reset_connection_sharing();
		const QString d2 = fresh_dir("remote_mux");
		QDir().mkpath(d2 + "/out");
		QDir(main_window::remote_frame_cache()).removeRecursively();
		const QString cfg = make_config("tc_cpu", d2 + "/user.txt", { { "path_output", d2 + "/out/" } });
		main_window w;
		QVERIFY(remote_window(w, cfg, p));   // listing: repeated without sharing
		QVERIFY(!connection_sharing_active(p));
		QCOMPARE(w.browser()->n_files(), 200);
		reset_connection_sharing();
		w.browser()->show_file(3);
		QVERIFY(w.browser()->fetch_current());   // frame copy: repeated without sharing
		QVERIFY(!w.browser()->values().empty());
		QVERIFY(!connection_sharing_active(p));
		reset_connection_sharing();
		QVERIFY(w.runner()->check());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		QVERIFY(!connection_sharing_active(p));
		reset_connection_sharing();
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 600000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		QCOMPARE(w.runner()->controller()->exit_code(), 0);
		const QString id = w.runner()->last_remote_run();
		reset_connection_sharing();
		copy_results_dialog *cd = w.open_copy_dialog(id);
		QVERIFY(cd);
		cd->set_destination(d2 + "/copy");
		QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
		delete cd;
		QVERIFY(!connection_sharing_active(p));
		const QMap<QString, QByteArray> copied = folder_md5(d2 + "/copy"), remote_out = folder_md5(d2 + "/out");
		QCOMPARE(copied.size(), 4);
		for (auto it = copied.constBegin(); it != copied.constEnd(); ++it) QCOMPARE(it.value(), remote_out.value(it.key()));
		// the start was sent without the sharing options, the other calls tried them first
		calls = QString::fromUtf8(read_all(log)).split('\n', Qt::SkipEmptyParts);
		int starts = 0;
		for (const QString &c : calls) if (c.contains("dmgui-run")) { ++starts; QVERIFY(!c.contains("Control")); }
		QCOMPARE(starts, 1);
		qunsetenv("FAKE_SSH_FAIL");
		qunsetenv("FAKE_SSH_LOG");
		QDir(d2).removeRecursively();
		QDir(work).removeRecursively();
	}

	//--------------------------------------------------------------------------------------------------------
	// form, listing, check

	void remote_form_and_check()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("remote_check");
		QDir().mkpath(dir + "/out");
		const QString cfg = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		remote_profile p = fake_profile(nasty_work("check"));
		main_window w;
		QVERIFY(remote_window(w, cfg, p));
		// the form shows the remote mode; pickers of local folders disabled
		QVERIFY(w.form()->remote_banner_text().startsWith("Remote paths on fake gpu-server (tester@fakehost.example)"));
		QVERIFY(w.model()->remote());
		// the listing over ssh = the local listing (the fake remote is this computer)
		std::vector<std::string> local;
		QVERIFY(dmf::list_image_files((data_dir() + "/brownian_128/").toStdString(), local));
		QVERIFY(w.form()->last_result().folder_files == local);
		QVERIFY(w.form()->last_result().ok);
		QCOMPARE((int)(w.form()->last_result().image_files.size()), 200);
		QVERIFY(w.form()->derived_text().contains("listed over ssh"));
		QCOMPARE(w.browser()->n_files(), 200);
		// a path that does not exist here is not an error in remote mode (checked as text); diffmicro --check there finds it
		w.model()->set_value("path_output", dir + "/no such folder/");
		w.form()->validate_now();
		QVERIFY(w.form()->last_result().ok);
		QVERIFY(w.runner()->check());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		QCOMPARE(w.runner()->controller()->status(), run_status::INVALID);
		QVERIFY2(w.runner()->log_text().contains("invalid path_output"), qPrintable(w.runner()->log_text()));
		QVERIFY(w.runner()->status_text().startsWith("diffmicro --check: configuration invalid"));
		w.model()->set_value("path_output", dir + "/out/");
		QVERIFY(w.runner()->check());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		QVERIFY2(w.runner()->log_text().contains("configuration valid"), qPrintable(w.runner()->log_text()));
		QVERIFY(w.runner()->log_text().startsWith("$ ssh tester@fakehost.example "));
		// messages of the remote check = those of a local check of the same content (file names aside)
		QProcess loc;
		loc.setProcessChannelMode(QProcess::MergedChannels);
		loc.start(diffmicro_exe(), { "--check", cfg });
		QVERIFY(loc.waitForFinished(60000));
		const QString lout = QString::fromLocal8Bit(loc.readAll());
		QCOMPARE(lout.count('\n') > 3, true);
		QVERIFY(w.runner()->log_text().contains("images after crop") == lout.contains("images after crop"));
		// a folder that cannot be listed remotely
		w.model()->set_value("path_images", dir + "/missing images/");
		QVERIFY(wait_for([&]() { return !w.listing_remote() && w.remote_list_message().contains("cannot list"); }, 30000));
		QVERIFY(w.form()->last_result().image_files.empty());
		QCOMPARE(w.browser()->n_files(), 0);
		// back to local: local checks again
		QVERIFY(w.runner()->set_host(QString()));
		QVERIFY(!w.model()->remote());
		QVERIFY(w.form()->remote_banner_text().isEmpty());
		QVERIFY(!w.form()->last_result().ok);   // missing images folder, checked locally
		QDir(dir).removeRecursively();
	}

	void remote_frames()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("remote_frames");
		QDir(main_window::remote_frame_cache()).removeRecursively();   // copies of an earlier test run
		const QString cfg = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/" } });
		remote_profile p = fake_profile(nasty_work("frames"));
		main_window w;
		QVERIFY(remote_window(w, cfg, p));
		image_browser *b = w.browser();
		QVERIFY(b->remote());
		QCOMPARE(b->n_files(), 200);
		b->show_file(4);
		QVERIFY2(b->info_text().contains("not copied yet"), qPrintable(b->info_text()));
		QVERIFY(b->values().empty());
		QVERIFY(b->fetch_current());
		QVERIFY(!b->values().empty());
		image_data ref;
		QString err;
		const QString remote_file = QString::fromStdString(w.form()->last_result().folder_files[4]);
		QVERIFY(read_image_file(remote_file, ref, err));
		QCOMPARE(b->image().pixels, ref.pixels);
		QCOMPARE(read_all(b->cached_path(remote_file)), read_all(remote_file));
		QVERIFY(b->cached_path(remote_file).startsWith(main_window::remote_frame_cache()));
		// cached: shown again without ssh
		b->show_file(5);
		b->show_file(4);
		QCOMPARE(b->image().pixels, ref.pixels);
		// fetch on each change
		b->set_fetch_on_change(true);
		b->show_file(7);
		QVERIFY(!b->values().empty());
		QDir(dir).removeRecursively();
	}

	void remote_valid_file()
	{
		// the valid-image file of the other computer, read over ssh: same flags as a local file, marks in the browser
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("remote_valid");
		remote_profile p = fake_profile(nasty_work("valid"));
		QDir().mkpath(p.work_folder);
		QByteArray valid;
		for (int k = 0; k < 200; ++k) valid += (k % 50 == 7) ? "0\n" : "1\n";
		write_all(p.work_folder + "/valid it's.txt", valid);   // relative path: from the remote work folder
		const QString cfg = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/" },
			{ "file_valid_images", "valid it's.txt" }, { "flg_file_valid_image", "1" } });
		main_window w;
		QVERIFY(remote_window(w, cfg, p));
		QVERIFY(wait_for([&]() { return !w.reading_remote_valid() && w.model()->remote_valid_known(); }, 30000));
		QVERIFY(wait_for([&]() { return w.form()->last_result().valid_image.size() == 200; }, 10000));
		const dmf::validation_result &r = w.form()->last_result();
		QVERIFY(r.ok);
		QCOMPARE((int)(std::count(r.valid_image.begin(), r.valid_image.end(), false)), 4);
		image_browser *b = w.browser();
		QCOMPARE(b->n_files(), 200);
		b->show_file(57);
		QVERIFY2(b->info_text().contains("INVALID"), qPrintable(b->info_text()));
		b->show_file(58);
		QVERIFY(!b->info_text().contains("INVALID"));
		// same flags as the local reading of the same file (local paths)
		main_window wl;
		wl.set_interactive(false);
		const QString cfg_local = make_config("fifo_cpu", dir + "/user_local.txt", { { "path_output", dir + "/" },
			{ "file_valid_images", p.work_folder + "/valid it's.txt" }, { "flg_file_valid_image", "1" } });
		QVERIFY(wl.open_config(cfg_local));
		QVERIFY(wl.runner()->set_host(QString()));   // local paths
		QCOMPARE(wl.form()->last_result().valid_image, r.valid_image);
		// a file that cannot be read: said in the browser, no marks; flg_file_valid_image 1 is left to the remote check
		w.model()->set_value("file_valid_images", "no such file.txt");
		QVERIFY(wait_for([&]() { return !w.reading_remote_valid() && w.remote_valid_message().contains("cannot read the file no such file.txt"); }, 30000));
		QVERIFY(!w.model()->remote_valid_known());
		b->show_file(57);
		QVERIFY(!b->info_text().contains("INVALID"));
		// wrong content: the messages of a local file
		write_all(p.work_folder + "/bad.txt", "1\nx\n");
		w.model()->set_value("file_valid_images", "bad.txt");
		QVERIFY(wait_for([&]() { return !w.reading_remote_valid() && w.model()->remote_valid_known(); }, 30000));
		QVERIFY(wait_for([&]() {
			for (const dmf::message &m : w.form()->last_result().messages)
				if (QString::fromStdString(m.text).contains("bad.txt line 2 : \"x\" must be 0 or 1")) return true;
			return false;
		}, 10000));
		QVERIFY(!w.form()->last_result().ok);
		// too few values for the 200 files
		write_all(p.work_folder + "/few.txt", "1\n0\n");
		w.model()->set_value("file_valid_images", "few.txt");
		QVERIFY(wait_for([&]() {
			for (const dmf::message &m : w.form()->last_result().messages)
				if (QString::fromStdString(m.text).contains("2 values for 200 image files")) return true;
			return false;
		}, 30000));
		QDir(dir).removeRecursively();
		QDir(p.work_folder).removeRecursively();
	}

	void remote_forget()
	{
		// Forget, with or without the deletion of the remote run folder (fake remote = this computer)
		if (!have_diffmicro()) QSKIP("no diffmicro");
		const QString work = nasty_work("forget");
		remote_profile p = fake_profile(work);
		QDir().mkpath(work);
		const QString wabs = QDir(work).canonicalPath();
		auto make_run = [&](const QString &id, bool rc) {
			remote_run_record r;
			r.id = id;
			r.profile = p;
			r.run_dir = wabs + "/" + id;
			r.pid = 999999999;   // no such process
			r.state = rc ? "finished" : "running";
			r.exit_code = 0;
			r.output_folder = work + "/out";
			QDir().mkpath(r.run_dir);
			write_all(r.run_dir + "/user.txt", "x\n");
			write_all(r.run_dir + "/log.txt", "@done status=ok\n");
			if (rc) write_all(r.run_dir + "/rc", "0\n");
			save_run_record(r);
			return r;
		};
		QDir().mkpath(work + "/out");
		write_all(work + "/out/result.mat", "data");
		const remote_run_record a = make_run("run-20261213-120000-000a", true);
		const remote_run_record b = make_run("run-20261213-120000-000b", true);
		remote_runs_dialog d;
		QVERIFY(d.select_id(a.id));
		QVERIFY(d.forget_question(a.id).contains(a.run_dir) && d.forget_question(a.id).contains("never deleted"));
		QString msg;
		// forget only: the folder stays
		QVERIFY(d.forget(a.id, false, msg));
		remote_run_record gone;
		QVERIFY(!load_run_record(a.id, gone));
		QVERIFY(QFileInfo::exists(a.run_dir + "/log.txt"));
		// forget and delete: only that folder
		QVERIFY2(d.forget(b.id, true, msg), qPrintable(msg));
		QVERIFY2(msg.contains("deleted " + b.run_dir), qPrintable(msg));
		QVERIFY(!QFileInfo::exists(b.run_dir));
		QVERIFY(QFileInfo::exists(a.run_dir + "/log.txt"));
		QVERIFY(QFileInfo::exists(work + "/out/result.mat"));
		remote_run_record tmp;
		QVERIFY(!load_run_record(b.id, tmp));
		QVERIFY(d.info_text().contains("forgotten"));
		// already gone: forgotten, said so
		const remote_run_record c = make_run("run-20261213-120000-000c", true);
		QDir(c.run_dir).removeRecursively();
		QVERIFY2(d.forget(c.id, true, msg), qPrintable(msg));
		QVERIFY(msg.contains("did not exist"));
		// still going (no rc, the process is diffmicro of this run): neither deleted nor forgotten
		remote_run_record e = make_run("run-20261213-120000-000e", false);
		QProcess live;
		live.start("sh", { "-c", "sleep 60", "dmgui-run", e.run_dir + "/user.txt" });
		QVERIFY(live.waitForStarted());
		e.pid = live.processId();
		save_run_record(e);
		QVERIFY(d.forget_question(e.id).contains("still running"));
		QVERIFY(!d.forget(e.id, true, msg));
		QVERIFY2(msg.contains("still going"), qPrintable(msg));
		QVERIFY(QFileInfo::exists(e.run_dir + "/user.txt"));
		QVERIFY(load_run_record(e.id, tmp));
		live.kill();
		live.waitForFinished();
		// a recorded folder that is not <...>/<id>: refused here
		remote_run_record f = make_run("run-20261213-120000-000f", true);
		f.run_dir = wabs + "/out";
		save_run_record(f);
		QVERIFY(!d.forget(f.id, true, msg));
		QVERIFY2(msg.contains("nothing deleted"), qPrintable(msg));
		QVERIFY(QFileInfo::exists(work + "/out/result.mat"));
		QVERIFY(load_run_record(f.id, tmp));
		// a run folder outside the work folder: refused on the remote side
		const QString outside = fresh_dir("forget_outside");
		remote_run_record g = make_run("run-20261213-120000-0001", true);
		QDir().mkpath(outside + "/" + g.id);
		write_all(outside + "/" + g.id + "/user.txt", "x\n");
		g.run_dir = QDir(outside).canonicalPath() + "/" + g.id;
		save_run_record(g);
		QVERIFY(!d.forget(g.id, true, msg));
		QVERIFY2(msg.contains("not a run folder inside the work folder"), qPrintable(msg));
		QVERIFY(QFileInfo::exists(outside + "/" + g.id + "/user.txt"));
		// a symbolic link in the work folder to a folder elsewhere: refused (links resolved)
		const QString id_h = "run-20261213-120000-0002";
		QDir(wabs + "/" + id_h).removeRecursively();
		QVERIFY(QFile::link(QDir(outside).canonicalPath() + "/" + g.id, wabs + "/" + id_h));
		remote_run_record h = g;
		h.id = id_h;
		h.run_dir = wabs + "/" + id_h;
		save_run_record(h);
		QVERIFY(!d.forget(h.id, true, msg));
		QVERIFY2(msg.contains("not a run folder inside the work folder"), qPrintable(msg));
		QVERIFY(QFileInfo::exists(outside + "/" + g.id + "/user.txt"));
		// not a run id of this GUI
		remote_run_record k = make_run("run-20261213-120000-000a", true);
		k.id = "run-x y";
		k.run_dir = wabs + "/" + k.id;
		save_run_record(k);
		QVERIFY(!d.forget(k.id, true, msg));
		QVERIFY2(msg.contains("not a run id"), qPrintable(msg));
		QDir(work).removeRecursively();
		QDir(outside).removeRecursively();
	}

	//--------------------------------------------------------------------------------------------------------
	// complete runs

	void remote_tc_cpu() { remote_case("tc_cpu"); }
	void remote_fifo_cpu() { remote_case("fifo_cpu"); }
	void remote_gpu_paths()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		QProcess smi;
		smi.start("nvidia-smi", { "-L" });
		if (!smi.waitForFinished(20000) || smi.exitStatus() != QProcess::NormalExit || smi.exitCode() != 0) QSKIP("no NVIDIA GPU");
		remote_case("tc_gpu");
		if (QTest::currentTestFailed()) return;
		remote_case("fifo_gpu");
	}

	void remote_stop()
	{
		if (!have_diffmicro() || !have_data() || !QFileInfo::exists(data_dir() + "/brownian_512")) QSKIP("no diffmicro / testdata/brownian_512");
		const QString dir = fresh_dir("remote_stop");
		QDir().mkpath(dir + "/out");
		const QString cfg = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" },
			{ "path_images", data_dir() + "/brownian_512/" }, { "images_interval", "1\t20" }, { "frequency_max", "256" },
			{ "flg_write_power_spectra", "1" }, { "delay_max", "0" }, { "number_of_averages", "0" } });
		remote_profile p = fake_profile(nasty_work("stop"));
		main_window w;
		QVERIFY(remote_window(w, cfg, p));
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 300000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		const QMap<QString, QByteArray> before = folder_md5(dir + "/out");
		QCOMPARE(before.size(), 19 + 4);
		w.model()->set_value("images_interval", "1\t2000");
		w.model()->set_value("flg_write_power_spectra", "0");
		QString err;
		QVERIFY(w.model()->save(err));
		QVERIFY(wait_for([&]() { return !w.listing_remote(); }, 30000));
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() {
			const run_progress::stage_state *s = w.runner()->controller()->progress().stage("correlation");
			return (s && s->done > 20) || !w.runner()->controller()->busy();
		}, 300000));
		QVERIFY2(w.runner()->controller()->busy(), "the run ended before the stop");
		const QString id = w.runner()->last_remote_run();
		remote_run_record rec;
		QVERIFY(load_run_record(id, rec));
		QElapsedTimer t;
		t.start();
		w.runner()->stop();
		QVERIFY(w.runner()->status_text().contains("over ssh"));
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		qInfo("remote stop: %lld ms to the end of the run as seen by the GUI", t.elapsed());
		QCOMPARE(w.runner()->controller()->status(), run_status::STOPPED);
		QCOMPARE(w.runner()->controller()->exit_code(), 3);
		QCOMPARE(w.runner()->controller()->progress().done_status(), QString("stopped"));
		QVERIFY(w.runner()->status_text().startsWith("run stopped (exit code 3)"));
		QVERIFY(w.runner()->overall_bar()->value() < 1000);
		QCOMPARE(folder_md5(dir + "/out"), before);
		QVERIFY(load_run_record(id, rec));
		QCOMPARE(rec.state, QString("finished"));
		QCOMPARE(rec.exit_code, 3);
		QCOMPARE(read_all(rec.run_dir + "/rc").trimmed(), QByteArray("3"));
		QVERIFY(!w.runner()->copy_results_button()->isEnabled());
		QDir(dir).removeRecursively();
	}

	void remote_reattach()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("remote_reattach");
		QDir().mkpath(dir + "/out");
		QDir().mkpath(dir + "/out_local");
		const QString cfg = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		const QString cfg_local = make_config("fifo_cpu", dir + "/user_local.txt", { { "path_output", dir + "/out_local/" } });
		QVERIFY(local_run(cfg_local, true));
		remote_profile p = fake_profile(nasty_work("reattach"));
		QString id;
		qint64 pid = 0;
		{
			main_window w;
			QVERIFY(remote_window(w, cfg, p));
			QVERIFY(w.runner()->run());
			QVERIFY(wait_for([&]() {
				const run_progress::stage_state *s = w.runner()->controller()->progress().stage("correlation");
				return (s && s->done > 0) || !w.runner()->controller()->busy();
			}, 120000));
			QVERIFY2(w.runner()->controller()->busy(), "the run ended before the GUI was closed");
			id = w.runner()->last_remote_run();
			pid = w.runner()->controller()->backend()->process_id();
			QVERIFY(pid > 0);
			w.close();
		}   // the GUI is gone (backend deleted): the remote run goes on
		remote_run_record rec;
		QVERIFY(load_run_record(id, rec));
		QCOMPARE(rec.state, QString("running"));
		QCOMPARE(rec.pid, pid);
		QCOMPARE(QProcess::execute("kill", { "-0", QString::number(pid) }), 0);   // still running after the GUI closed
		QTest::qWait(300);
		main_window w2;
		w2.set_interactive(false);
		QVERIFY2(w2.runner()->notice_text().startsWith("1 remote run(s) were running"), qPrintable(w2.runner()->notice_text()));
		QCOMPARE(w2.runner()->host(), p.name);   // the host choice is kept
		remote_runs_dialog *d = w2.open_remote_runs_dialog();
		QVERIFY(d);
		QCOMPARE(d->table()->rowCount(), 1);
		d->refresh_status();
		QVERIFY(d->select_id(id));
		emit d->attach_requested(id);
		QVERIFY(w2.runner()->controller()->busy());
		QCOMPARE(w2.pages()->currentIndex(), (int)(main_window::PAGE_RUN));
		QVERIFY(wait_for([&]() { return !w2.runner()->controller()->busy(); }, 300000));
		run_controller *c = w2.runner()->controller();
		QCOMPARE(c->status(), run_status::OK);
		QCOMPARE(c->exit_code(), 0);
		QCOMPARE(c->progress().done_status(), QString("ok"));
		QCOMPARE(w2.runner()->overall_bar()->value(), 1000);
		QVERIFY(w2.runner()->log_text().contains("re-attached to the remote run " + id));
		QVERIFY(load_run_record(id, rec));
		QCOMPARE(rec.state, QString("finished"));
		QCOMPARE(rec.exit_code, 0);
		// results copied back from the record (log read remotely), equal to the local run
		copy_results_dialog *cd = w2.open_copy_dialog(id);
		QVERIFY(cd);
		cd->set_destination(dir + "/copy");
		cd->set_kind_selected("spectra", true);
		QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
		QCOMPARE(folder_md5(dir + "/copy", true), folder_md5(dir + "/out_local", true));
		QCOMPARE(folder_md5(dir + "/copy"), folder_md5(dir + "/out"));
		QCOMPARE(w2.pages()->currentIndex(), (int)(main_window::PAGE_RESULTS));
		delete cd;
		delete d;
		QDir(dir).removeRecursively();
	}

	void remote_reconnect()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("remote_reconnect");
		QDir().mkpath(dir + "/out");
		const QString cfg = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		remote_profile p = fake_profile(nasty_work("reconnect"));
		const QString fail = dir + "/fail";
		write_all(fail, "");
		qputenv("FAKE_SSH_FAIL_FILE", fail.toLocal8Bit());
		// 1. dropped connection, refused for a while, then back: the log goes on from the last byte received
		{
			run_controller c;
			ssh_backend *b = new ssh_backend(p);
			b->set_reconnect(100, 200);
			c.set_backend(b);
			QString err;
			QVERIFY(c.start_run(p.diffmicro, cfg, QString(), true, true, err));
			QVERIFY(wait_for([&]() { const auto *s = c.progress().stage("correlation"); return (s && s->done > 0) || !c.busy(); }, 120000));
			QVERIFY(c.busy());
			const QString id = b->run_id();
			write_all(fail, "refused");
			kill_follow(id);
			QVERIFY(wait_for([&]() { return c.output().filter("reconnecting").size() >= 2 || !c.busy(); }, 30000));
			QVERIFY(c.busy());
			write_all(fail, "");
			QVERIFY(wait_for([&]() { return !c.busy(); }, 300000));
			QCOMPARE(c.status(), run_status::OK);
			QCOMPARE(c.exit_code(), 0);
			QCOMPARE(c.progress().done_status(), QString("ok"));
			// every line of the remote log once, in order
			remote_run_record rec;
			QVERIFY(load_run_record(id, rec));
			const QStringList remote_lines = QString::fromLocal8Bit(read_all(rec.run_dir + "/log.txt")).split('\n', Qt::SkipEmptyParts);
			QStringList got;
			for (const QString &l : c.output())
				if (!l.contains("reconnecting") && !l.startsWith("remote run ")) got << l;
			got.removeAll(QString());
			QCOMPARE(got, remote_lines);
			QCOMPARE(b->log_bytes(), (qint64)(read_all(rec.run_dir + "/log.txt").size()));
		}
		// 2. the connection does not come back: "connection lost", the run goes on; re-attach later
		{
			run_controller c;
			ssh_backend *b = new ssh_backend(p);
			b->set_reconnect(2, 100);
			c.set_backend(b);
			QString err;
			QVERIFY(c.start_run(p.diffmicro, cfg, QString(), true, true, err));
			QVERIFY(wait_for([&]() { const auto *s = c.progress().stage("correlation"); return (s && s->done > 0) || !c.busy(); }, 120000));
			const QString id = b->run_id();
			write_all(fail, "refused");
			kill_follow(id);
			QVERIFY(wait_for([&]() { return !c.busy(); }, 60000));
			QCOMPARE(c.status(), run_status::CONNECTION_LOST);
			QVERIFY2(c.status_note().contains("re-attach") && c.status_note().contains(id), qPrintable(c.status_note()));
			remote_run_record rec;
			QVERIFY(load_run_record(id, rec));
			QCOMPARE(rec.state, QString("running"));
			write_all(fail, "");
			c.set_backend(new ssh_backend(p));
			QVERIFY(c.attach_run(id, true, err));
			QVERIFY(wait_for([&]() { return !c.busy(); }, 300000));
			QCOMPARE(c.status(), run_status::OK);
			QCOMPARE(c.exit_code(), 0);
			QCOMPARE(c.progress().overall(), 1.0);
		}
		qunsetenv("FAKE_SSH_FAIL_FILE");
		QDir(dir).removeRecursively();
	}

	void remote_kill_after_timeout()
	{
		// a remote program that ignores SIGTERM: KILL over ssh after the stop timeout, status killed
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("remote_kill");
		const QString stub = dir + "/stubborn.sh";
		write_all(stub, "#!/bin/sh\necho started\ntrap '' TERM\nsleep 60 &\nwait $!\nwait $!\n");
		QFile(stub).setPermissions(QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
		remote_profile p = fake_profile(nasty_work("kill"));
		p.diffmicro = stub;
		run_controller c;
		c.set_backend(new ssh_backend(p));
		c.set_stop_timeout(1000);
		write_all(dir + "/user.txt", "x\n");
		QString err;
		QVERIFY(c.start_run(stub, dir + "/user.txt", QString(), true, true, err));
		QVERIFY(wait_for([&]() { return c.output().contains("started"); }, 20000));
		c.stop();
		QVERIFY(wait_for([&]() { return !c.busy(); }, 30000));
		QCOMPARE(c.status(), run_status::KILLED);
		QVERIFY2(c.status_note().contains("killed after the stop timeout"), qPrintable(c.status_note()));
		QDir(dir).removeRecursively();
	}

	//--------------------------------------------------------------------------------------------------------
	// pictures

	void remote_screenshots()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString shots = screenshot_dir();
		const QString dir = fresh_dir("remote_shots");
		QDir().mkpath(dir + "/out");
		const QString cfg = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		// the "remote" home: a test folder (the fake ssh runs the commands here with this HOME): ~/ paths in the profile
		const QString home = fresh_dir("remote_home");
		QDir().mkpath(home + "/bin");
		QVERIFY(QFile::link(diffmicro_exe(), home + "/bin/diffmicro"));
		const QByteArray old_home = qgetenv("HOME");
		qputenv("HOME", home.toLocal8Bit());
		remote_profile p = fake_profile("~/diffmicro-runs", "gpu-server");
		p.diffmicro = "~/bin/diffmicro";
		p.host = "gpu-server.lab.example";
		p.user = "alice";
		p.port = 0;
		p.identity = "";
		save_profiles({ p });
		main_window w;
		w.resize(1400, 900);
		QVERIFY(remote_window(w, cfg, p));
		w.show();
		QVERIFY(w.runner()->test_connection_now());
		profiles_dialog *pd = w.open_profiles_dialog();
		QVERIFY(pd);
		pd->select("gpu-server");
		QVERIFY(pd->test_selected());
		pd->resize(900, 520);
		pd->show();
		QVERIFY(save_small_png(pd, shots + "/remote_profiles.png"));
		delete pd;
		w.pages()->setCurrentIndex(main_window::PAGE_IMAGES);
		w.browser()->show_file(0);
		QVERIFY(w.browser()->fetch_current());
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 300000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		w.pages()->setCurrentIndex(main_window::PAGE_RUN);
		QVERIFY(save_small_png(&w, shots + "/remote_run.png"));
		w.pages()->setCurrentIndex(main_window::PAGE_CONFIG);
		QVERIFY(save_small_png(&w, shots + "/remote_configuration.png"));
		w.pages()->setCurrentIndex(main_window::PAGE_IMAGES);
		QVERIFY(save_small_png(&w, shots + "/remote_images.png"));
		copy_results_dialog *cd = w.open_copy_dialog(w.runner()->last_remote_run());
		QVERIFY(cd);
		cd->set_destination(dir + "/copy");
		cd->resize(780, 420);
		cd->show();
		QVERIFY(save_small_png(cd, shots + "/remote_copy_results.png"));
		QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
		QCOMPARE(cd->kinds(), QStringList({ "azimuthal", "means", "time_sequence", "log", "spectra" }));
		QCOMPARE(cd->file_count("spectra"), 200);
		QVERIFY(cd->kind_size("spectra") > 0);
		QVERIFY(!cd->kind_selected("spectra"));
		QCOMPARE(cd->copied().size(), 4);
		delete cd;
		remote_runs_dialog *rd = w.open_remote_runs_dialog();
		rd->resize(1100, 300);
		rd->show();
		QVERIFY(save_small_png(rd, shots + "/remote_runs.png"));
		delete rd;
		qInfo("screenshots in %s", qPrintable(shots));
		QVERIFY(QDir(home + "/diffmicro-runs").entryList({ "run-*" }, QDir::Dirs).size() == 1);
		qputenv("HOME", old_home);
		QDir(dir).removeRecursively();
		QDir(home).removeRecursively();
	}

	//--------------------------------------------------------------------------------------------------------
	// real ssh (optional)

	void remote_real_ssh()
	{
		const QString host = QString::fromLocal8Bit(qgetenv("DMGUI_TEST_SSH_HOST"));
		if (host.isEmpty()) QSKIP("DMGUI_TEST_SSH_HOST not set: the real ssh client is not tested");
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		qunsetenv("DMGUI_SSH");
		remote_profile p;
		p.name = "real";
		p.host = host;
		p.diffmicro = diffmicro_exe();
		const QByteArray w = qgetenv("DMGUI_TEST_SSH_WORK");
		p.work_folder = w.isEmpty() ? QString("/tmp/dmgui-test-work it's") : QString::fromLocal8Bit(w);
		save_profiles({ p });
		QString version, message;
		QVERIFY2(test_connection(p, version, message), qPrintable(message));
		qInfo("real ssh: %s", qPrintable(message));
		const QString dir = fresh_dir("remote_real");
		QDir().mkpath(dir + "/out");
		QDir().mkpath(dir + "/out_local");
		const QString cfg = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		QVERIFY(local_run(make_config("tc_cpu", dir + "/user_local.txt", { { "path_output", dir + "/out_local/" } }), false));
		main_window win;
		QVERIFY(remote_window(win, cfg, p));
		QVERIFY(win.runner()->run());
		QVERIFY(wait_for([&]() { return !win.runner()->controller()->busy(); }, 300000));
		QCOMPARE(win.runner()->controller()->status(), run_status::OK);
		copy_results_dialog *cd = win.open_copy_dialog(win.runner()->last_remote_run());
		cd->set_destination(dir + "/copy");
		cd->set_kind_selected("spectra", true);
		QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
		QCOMPARE(folder_md5(dir + "/copy", true), folder_md5(dir + "/out_local", true));
		delete cd;
		QDir(dir).removeRecursively();
	}
};

void test_remote::remote_case(const QString &cfg_name, bool legacy)
{
	if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
	const QString dir = fresh_dir("remote_e2e_" + cfg_name);
	QDir().mkpath(dir + "/out");
	QDir().mkpath(dir + "/out_local");
	const bool fifo = cfg_name.startsWith("fifo");
	if (legacy) qputenv("DIFFMICRO_LEGACY_TIMECORR", "1");
	// reference: the same configuration run locally
	QVERIFY(local_run(make_config(cfg_name, dir + "/user_local.txt", { { "path_output", dir + "/out_local/" } }), fifo));
	const QString cfg = make_config(cfg_name, dir + "/user.txt", { { "path_output", dir + "/out/" } });
	remote_profile p = fake_profile(nasty_work("e2e"));
	main_window w;
	QVERIFY(remote_window(w, cfg, p));
	QElapsedTimer t;
	t.start();
	QVERIFY(w.runner()->run());
	QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 600000));
	if (legacy) qunsetenv("DIFFMICRO_LEGACY_TIMECORR");
	run_controller *c = w.runner()->controller();
	qInfo("remote %s: %lld ms, status \"%s\"", qPrintable(cfg_name), t.elapsed(), qPrintable(w.runner()->status_text()));
	QCOMPARE(c->status(), run_status::OK);
	QCOMPARE(c->exit_code(), 0);
	QCOMPARE(c->progress().done_status(), QString("ok"));
	QVERIFY2(c->status_note().isEmpty(), qPrintable(c->status_note()));
	QCOMPARE(w.runner()->overall_bar()->value(), 1000);
	for (const QString &s : expected_stages(fifo))
	{
		QVERIFY2(w.runner()->stage_bar(s)->isVisibleTo(w.runner()), qPrintable(s));
		QCOMPARE(w.runner()->stage_bar(s)->value(), 1000);
	}
	QVERIFY(w.runner()->status_text().startsWith("run finished (ok) (exit code 0)"));
	QVERIFY(w.runner()->status_text().contains("Copy results"));
	QVERIFY(w.runner()->copy_results_button()->isEnabled());
	QVERIFY(w.pages()->currentIndex() != (int)(main_window::PAGE_RESULTS));   // remote results are not opened by themselves
	// the record
	const QString id = w.runner()->last_remote_run();
	remote_run_record rec;
	QVERIFY(load_run_record(id, rec));
	QCOMPARE(rec.state, QString("finished"));
	QCOMPARE(rec.exit_code, 0);
	QCOMPARE(rec.fifo, fifo);
	QCOMPARE(rec.output_base, QString("brownian_128"));
	QVERIFY(rec.run_dir.startsWith(p.work_folder + "/run-"));
	QCOMPARE(read_all(rec.run_dir + "/user.txt"), read_all(cfg));
	QCOMPARE(read_all(rec.run_dir + "/rc").trimmed(), QByteArray("0"));
	// the GUI saw every line of the remote log
	const QStringList remote_lines = QString::fromLocal8Bit(read_all(rec.run_dir + "/log.txt")).split('\n', Qt::SkipEmptyParts);
	for (const QString &l : remote_lines) QVERIFY2(c->output().contains(l), qPrintable(l));
	// copy back: default selection (no spectra), then everything
	copy_results_dialog *cd = w.open_copy_dialog(id);
	QVERIFY(cd);
	QVERIFY(!cd->kind_selected("spectra"));
	QVERIFY(cd->kind_selected("azimuthal") && cd->kind_selected("log"));
	cd->set_destination(dir + "/copy");
	QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
	QCOMPARE(cd->copied().size(), (int)(QStringList({ "azimuthal", "means", "time_sequence", "log" }).size()));
	cd->set_kind_selected("spectra", true);
	QVERIFY2(cd->copy_now(), qPrintable(cd->status_text()));
	delete cd;
	// byte-identical to the local run (log excepted: times), and to the remote files (log included)
	const QMap<QString, QByteArray> copy = folder_md5(dir + "/copy", true), local = folder_md5(dir + "/out_local", true);
	QCOMPARE(copy.size(), local.size());
	QCOMPARE(copy, local);
	QCOMPARE(folder_md5(dir + "/copy"), folder_md5(dir + "/out"));
	qInfo("remote %s: %d files copied back, identical to the local run", qPrintable(cfg_name), (int)(copy.size()));
	QVERIFY(QDir(dir + "/copy").entryList({ "*.part" }, QDir::Files).isEmpty());
	// opened in the results viewer
	QCOMPARE(w.pages()->currentIndex(), (int)(main_window::PAGE_RESULTS));
	QCOMPARE(QDir(w.results()->files().folder).canonicalPath(), QDir(dir + "/copy").canonicalPath());
	QVERIFY(load_run_record(id, rec));
	QCOMPARE(rec.local_copy, dir + "/copy");
	QDir(dir).removeRecursively();
	QDir(p.work_folder).removeRecursively();
}

QTEST_MAIN(test_remote)
#include "test_remote.moc"
