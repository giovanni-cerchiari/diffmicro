/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

Tests of diffmicro-gui (Qt Test). Run offscreen only (ctest sets QT_QPA_PLATFORM=offscreen and removes DISPLAY /
WAYLAND_DISPLAY; settings go to XDG_CONFIG_HOME in the work folder). Paths compiled in:
  DMGUI_TEST_REF       gui/tests/ref (recorded diffmicro output, image reference values)
  DMGUI_TEST_WORK      work folder (created)
  DMGUI_TEST_DATA      testdata folder (brownian_128, brownian_512, cfg_*.txt, out_tc_cpu, conv_after); tests skipped without it
  DMGUI_TEST_DIFFMICRO the diffmicro program for the end-to-end tests (skipped without it)
The testdata folder is only read: every run writes into the work folder.
*/
#include "dmgui_backend.h"
#include "dmgui_config.h"
#include "dmgui_images.h"
#include "dmgui_main_window.h"
#include "dmgui_progress.h"
#include "dmgui_results.h"
#include "dmgui_run.h"

#include "diffmicro_format.h"
#include "qtfigure.h"
#include "qcustomplot.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QLineEdit>
#include <QListWidget>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSignalSpy>
#include <QTabWidget>
#include <QTest>
#include <QTextStream>

#include <cmath>
#include <cstring>

using namespace dmgui;

namespace {

QString ref_dir() { return DMGUI_TEST_REF; }
QString work_dir() { return DMGUI_TEST_WORK; }
QString data_dir() { return DMGUI_TEST_DATA; }
QString diffmicro_exe() { return DMGUI_TEST_DIFFMICRO; }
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

/*!a clean folder under the work folder*/
QString fresh_dir(const QString &name)
{
	QDir d(work_dir() + "/" + name);
	d.removeRecursively();
	QDir().mkpath(d.path());
	return d.path();
}

/*!copy of testdata/cfg_<name>.txt with fields replaced (path_output always), written to file*/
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

QStringList message_texts(const std::vector<dmf::message> &msgs)
{
	QStringList l;
	for (const dmf::message &m : msgs) l << QString::fromStdString(dmf::message_text(m));
	return l;
}

/*!md5 of every file of a folder (name -> md5)*/
QMap<QString, QByteArray> folder_md5(const QString &dir)
{
	QMap<QString, QByteArray> m;
	for (const QString &f : QDir(dir).entryList(QDir::Files))
		m.insert(f, QCryptographicHash::hash(read_all(dir + "/" + f), QCryptographicHash::Md5).toHex());
	return m;
}

/*!lines of a recorded diffmicro --progress output (gui/tests/ref)*/
QStringList recorded(const QString &name)
{
	return QString::fromUtf8(read_all(ref_dir() + "/" + name)).split('\n');
}

} // namespace

class test_gui : public QObject
{
	Q_OBJECT

private:
	/*!runs a configuration through the main window; returns false if the run did not end in time*/
	bool run_in_window(main_window &w, int timeout_ms = 600000)
	{
		if (!w.runner()->run()) return false;
		return wait_for([&]() { return !w.runner()->controller()->busy(); }, timeout_ms);
	}
	void check_results_equal_dmf(results_view *rv);
	void e2e_case(const QString &cfg_name, bool legacy = false);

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
	}

	//--------------------------------------------------------------------------------------------------------
	// progress lines

	void parse_lines()
	{
		progress_event e;
		QVERIFY(parse_progress_line("@progress stage=correlation done=12 total=200", e));
		QCOMPARE(e.kind, progress_event::PROGRESS_LINE);
		QCOMPARE(e.stage, QString("correlation"));
		QCOMPARE(e.done, (std::uint64_t)(12));
		QCOMPARE(e.total, (std::uint64_t)(200));
		QVERIFY(parse_progress_line("@progress stage=load done=0 total=0\r", e));
		QCOMPARE(e.total, (std::uint64_t)(0));
		QVERIFY(parse_progress_line("@result kind=spectra file=/a b/c d_spectrum_3.mat", e));
		QCOMPARE(e.kind, progress_event::RESULT_LINE);
		QCOMPARE(e.result_kind, QString("spectra"));
		QCOMPARE(e.file, QString("/a b/c d_spectrum_3.mat"));
		QVERIFY(parse_progress_line("@error msg=error : cannot read the image x y.tif", e));
		QCOMPARE(e.msg, QString("error : cannot read the image x y.tif"));
		QVERIFY(parse_progress_line("@done status=stopped", e));
		QCOMPARE(e.status, QString("stopped"));
		// text lines and malformed '@' lines
		QVERIFY(!parse_progress_line("delay_max : 200", e));
		QVERIFY(!parse_progress_line(" @progress stage=load done=1 total=2", e));
		QVERIFY(!parse_progress_line("@progress stage=load done=x total=2", e));
		QVERIFY(!parse_progress_line("@progress stage=load done=1", e));
		QVERIFY(!parse_progress_line("@progress stage=load done=-1 total=2", e));
		QVERIFY(!parse_progress_line("@done status=", e));
		QVERIFY(!parse_progress_line("@done status=ok extra", e));
		QVERIFY(!parse_progress_line("@unknown x=1", e));
		QCOMPARE(e.kind, progress_event::NONE_LINE);
		// a stage not expected is inserted in protocol order; done never decreases
		run_progress p;
		p.reset(expected_stages(true));
		QVERIFY(p.feed_line("@progress stage=fft done=1 total=4"));
		QCOMPARE(p.stages().front().name, QString("fft"));
		p.feed_line("@progress stage=correlation done=5 total=10");
		p.feed_line("@progress stage=correlation done=3 total=10");
		QCOMPARE(p.stage("correlation")->done, (std::uint64_t)(5));
		QVERIFY(!p.feed_line("@bogus"));
		QCOMPARE(p.malformed_lines(), 1);
	}

	void parse_recorded_runs()
	{
		struct rec { const char *file; bool fifo; const char *done; int results; int errors; };
		// recorded with diffmicro --progress --no-wait on brownian_128 (and brownian_512 for the stop), see tests/ref
		const rec runs[] = {
			{ "run_tc_cpu_ok.txt", false, "ok", 204, 0 },
			{ "run_tc_gpu_ok.txt", false, "ok", 204, 0 },
			{ "run_fifo_cpu_ok.txt", true, "ok", 203, 0 },
			{ "run_fifo_cpu_stopped.txt", true, "stopped", 0, 1 },
			{ "run_error.txt", false, "error", 0, 1 },
			{ "run_invalid.txt", false, "invalid", 0, 2 },
		};
		for (const rec &r : runs)
		{
			run_progress p;
			p.reset(expected_stages(r.fifo));
			int n_at = 0;
			double last_overall = 0;
			for (const QString &l : recorded(r.file))
			{
				if (p.feed_line(l)) ++n_at;
				// the overall fraction never decreases
				QVERIFY2(p.overall() + 1e-12 >= last_overall, r.file);
				last_overall = p.overall();
			}
			QVERIFY2(n_at > 0, r.file);
			QCOMPARE(p.malformed_lines(), 0);
			QCOMPARE(p.done_status(), QString(r.done));
			QCOMPARE((int)(p.results().size()), r.results);
			QCOMPARE((int)(p.errors().size()), r.errors);
			if (QString(r.done) == "ok")
			{
				QCOMPARE(p.overall(), 1.0);
				for (const run_progress::stage_state &s : p.stages())
				{
					QVERIFY2(s.seen, qPrintable(QString(r.file) + " " + s.name));
					QCOMPARE(s.done, s.total);
				}
				QCOMPARE(p.results().back().first, QString("log"));
			}
			if (QString(r.done) == "stopped")
			{
				QVERIFY(p.overall() > 0.0 && p.overall() < 0.5);
				QCOMPARE(p.current_stage(), QString("correlation"));
				QCOMPARE(p.errors().front(), QString("stopped by the user"));
			}
		}
	}

	void final_status_mapping()
	{
		QString note;
		QCOMPARE(final_status(0, true, "ok", false, &note), run_status::OK);
		QVERIFY(note.isEmpty());
		QCOMPARE(final_status(1, true, "invalid", false, &note), run_status::INVALID);
		QCOMPARE(final_status(2, true, "error", false, &note), run_status::RUNTIME_ERROR);
		QCOMPARE(final_status(3, true, "stopped", false, &note), run_status::STOPPED);
		QVERIFY(note.isEmpty());
		QCOMPARE(final_status(0, true, "", false, &note), run_status::OK);
		QCOMPARE(note, QString("no @done line"));
		QCOMPARE(final_status(3, true, "ok", false, &note), run_status::STOPPED);
		QVERIFY(note.contains("exit code 3"));
		QCOMPARE(final_status(0, false, "", false, &note), run_status::KILLED);
		QCOMPARE(final_status(9, true, "", true, &note), run_status::KILLED);
		QVERIFY(note.contains("killed after the stop timeout"));
		QCOMPARE(final_status(7, true, "", false, &note), run_status::UNKNOWN_EXIT);
		QCOMPARE(run_status_text(run_status::STOPPED), QString("stopped"));
	}

	//--------------------------------------------------------------------------------------------------------
	// configuration form

	void round_trip_unchanged()
	{
		const QString dir = fresh_dir("round_trip");
		QStringList inputs;
		// a file with everything the reader keeps: comments, unknown and repeated fields, spaces, CR LF, no final newline
		const QByteArray odd = "# my comment\r\npath_images   /nowhere/imgs/\r\nmy_tag\tkeep me\r\nimages_interval 1 10\r\n"
		                       "delay_max\t5\r\ndelay_max\t7\r\n\r\nfrequency_max\t+12\r\n#end";
		write_all(dir + "/odd.txt", odd);
		inputs << dir + "/odd.txt";
		write_all(dir + "/empty.txt", QByteArray());
		inputs << dir + "/empty.txt";
		if (have_data())
			for (const QString &f : QDir(data_dir()).entryList({ "cfg*.txt" }, QDir::Files)) inputs << data_dir() + "/" + f;
		QVERIFY(inputs.size() >= 2);
		for (const QString &in : inputs)
		{
			config_model m;
			config_form form(&m);
			QString err;
			QVERIFY2(m.open(in, err), qPrintable(err));
			form.validate_now();
			QVERIFY(!m.dirty());
			const QString copy = dir + "/copy_" + QFileInfo(in).fileName();
			QVERIFY(m.save_as(copy, err));
			QCOMPARE(read_all(copy), read_all(in));
			// Save on the same file: same bytes again
			QVERIFY(m.save(err));
			QCOMPARE(read_all(copy), read_all(in));
		}
		// the odd file: its other lines are listed, the form shows the last delay_max
		config_model m;
		config_form form(&m);
		QString err;
		QVERIFY(m.open(dir + "/odd.txt", err));
		QVERIFY(form.other_lines_text().contains("my_tag\tkeep me"));
		QVERIFY(form.other_lines_text().contains("# my comment"));
		QCOMPARE(form.line_edit("delay_max")->text(), QString("7"));
		QCOMPARE(form.interval_edit(0)->text(), QString("1"));
		QCOMPARE(form.interval_edit(1)->text(), QString("10"));
	}

	void round_trip_edit()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("round_trip_edit");
		QDir().mkpath(dir + "/out");
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		const QByteArray before = read_all(file);
		config_model m;
		config_form form(&m);
		QString err;
		QVERIFY(m.open(file, err));
		form.show();
		// typing into the widgets, as a user does
		QLineEdit *fm = form.line_edit("frequency_max");
		fm->selectAll();
		QTest::keyClicks(fm, "32");
		QLineEdit *dm = form.line_edit("delay_max");
		dm->selectAll();
		QTest::keyClicks(dm, "abc50");   // the validator accepts digits only
		QCOMPARE(dm->text(), QString("50"));
		form.interval_edit(0)->selectAll();
		QTest::keyClicks(form.interval_edit(0), "5");
		form.interval_edit(1)->selectAll();
		QTest::keyClicks(form.interval_edit(1), "150");
		QTest::mouseClick(form.check_box("flg_write_power_spectra"), Qt::LeftButton);
		QComboBox *mode = form.combo_box("EXECUTION_MODE");
		mode->setCurrentIndex(mode->findData("1"));
		emit mode->activated(mode->currentIndex());
		QVERIFY(m.dirty());
		QVERIFY(m.save(err));
		QVERIFY(!m.dirty());
		const dmf::validation_result r = dmf::check_config_file(file.toStdString());
		QVERIFY(r.ok);
		QCOMPARE(r.values.frequency_max, (std::uint64_t)(32));
		QCOMPARE(r.values.delay_max, (std::uint64_t)(50));
		QCOMPARE(r.values.first_image, (std::uint64_t)(5));
		QCOMPARE(r.values.last_image, (std::uint64_t)(150));
		QCOMPARE(r.values.flg_write_power_spectra, false);
		QCOMPARE(r.values.execution_mode_fifo, true);
		// only the edited lines changed
		const QStringList a = QString::fromUtf8(before).split('\n'), b = QString::fromUtf8(read_all(file)).split('\n');
		QCOMPARE(a.size(), b.size());
		QStringList changed;
		for (int k = 0; k < a.size(); ++k) if (a[k] != b[k]) changed << b[k].section('\t', 0, 0);
		changed.sort();
		QCOMPARE(changed, QStringList({ "EXECUTION_MODE", "delay_max", "flg_write_power_spectra", "frequency_max", "images_interval" }));
		// clearing an optional field removes its line; the program then uses its default
		dm->selectAll();
		QTest::keyClick(dm, Qt::Key_Delete);
		QVERIFY(!m.has("delay_max"));
	}

	void messages_equal_validate_config()
	{
		const QString dir = fresh_dir("messages");
		QDir().mkpath(dir + "/out");
		QDir().mkpath(dir + "/imgs_empty");
		QStringList files;
		auto add = [&](const QString &name, const QByteArray &text) { write_all(dir + "/" + name, text); files << dir + "/" + name; };
		const QByteArray imgs = have_data() ? (data_dir() + "/brownian_128/").toUtf8() : QByteArray("/nonexistent/");
		const QByteArray out = (dir + "/out/").toUtf8();
		add("bad_numbers.txt", "path_images\t" + imgs + "\npath_output\t" + out + "\nfrequency_max\tabc\ndelay_max\t-3\nNUMBER_THREAD_CPU\t0\nRAM_CPU\t1.5\n");
		add("bad_flags.txt", "path_images\t" + imgs + "\npath_output\t" + out + "\nfrequency_max\t10\nEXECUTION_MODE\t2\nGRAPH_MODE\tyes\nmystery\t1\nfrequency_max\t11\n");
		add("missing.txt", "images_interval\t1\n");
		add("folders.txt", "path_images\t" + (dir + "/imgs_empty/").toUtf8() + "\npath_output\t/nonexistent/out/\nfrequency_max\t10\n");
		add("interval.txt", "path_images\t" + imgs + "\npath_output\t" + out + "\nfrequency_max\t10\nimages_interval\t300\t400\n");
		add("tc_warnings.txt", "path_images\t" + imgs + "\npath_output\t" + out + "\nfrequency_max\t10\nimages_interval\t1\t500\nEXECUTION_MODE\t0\nnumber_of_averages\t7\n");
		add("valid_file.txt", "path_images\t" + imgs + "\npath_output\t" + out + "\nfrequency_max\t10\nflg_file_valid_image\t1\nfile_valid_images\t" + (dir + "/nofile.txt").toUtf8() + "\n");
		for (const QString &f : files)
		{
			config_model m;
			config_form form(&m);
			QString err;
			QVERIFY(m.open(f, err));
			form.validate_now();
			const dmf::validation_result ref = dmf::check_config_file(f.toStdString());
			QCOMPARE(form.messages(), message_texts(ref.messages));
			QCOMPARE(form.last_result().ok, ref.ok);
			QVERIFY2(!ref.messages.empty(), qPrintable(f));
			// next to the fields: each message under its field
			for (const dmf::message &msg : ref.messages)
			{
				if (msg.field.empty() || !form.editor(QString::fromStdString(msg.field))) continue;
				QVERIFY2(form.field_message(QString::fromStdString(msg.field)).contains(QString::fromStdString(dmf::message_text(msg))),
					qPrintable(f + ": " + QString::fromStdString(msg.field)));
			}
		}
	}

	void messages_equal_cli_check()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		messages_equal_validate_config();   // writes the files
		const QString dir = work_dir() + "/messages";
		for (const QString &name : QDir(dir).entryList({ "*.txt" }, QDir::Files))
		{
			const QString f = dir + "/" + name;
			config_model m;
			config_form form(&m);
			QString err;
			QVERIFY(m.open(f, err));
			form.validate_now();
			QProcess p;
			p.start(diffmicro_exe(), { "--check", f });
			QVERIFY(p.waitForFinished(60000));
			const int rc = p.exitCode();
			QCOMPARE(rc, form.last_result().ok ? 0 : 1);
			QStringList err_lines = QString::fromLocal8Bit(p.readAllStandardError()).split('\n', Qt::SkipEmptyParts);
			// the program adds its own last line for an invalid file
			if (rc == 1 && !err_lines.isEmpty() && err_lines.back().startsWith("error : invalid configuration file")) err_lines.removeLast();
			QCOMPARE(err_lines, form.messages());
		}
	}

	void mode_dependent_fields()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("modes");
		QDir().mkpath(dir + "/out");
		// valid-image file: 200 lines, 3 invalid
		QByteArray valid;
		for (int k = 0; k < 200; ++k) valid += (k == 10 || k == 11 || k == 150) ? "0\n" : "1\n";
		write_all(dir + "/valid.txt", valid);
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		config_model m;
		config_form form(&m);
		QString err;
		QVERIFY(m.open(file, err));
		form.validate_now();
		QVERIFY(form.last_result().ok);
		// CPU: RAM_CPU enabled, GPU threads not
		QVERIFY(form.editor("RAM_CPU")->isEnabled());
		QVERIFY(!form.editor("NUMBER_THREAD_GPU")->isEnabled());
		QVERIFY(form.field_note("RAM_CPU").contains("GiB"));
		// time correlation: notes on number_of_averages / delay_max
		QVERIFY(form.field_note("number_of_averages").contains("time correlation"));
		QVERIFY(form.field_note("delay_max").contains("ignored in time correlation"));
		QVERIFY(form.derived_text().contains("200 (files 1 .. 200 of the 200"));
		QVERIFY(form.derived_text().contains("128 x 128, 16 bit"));
		QVERIFY(form.derived_text().contains("time correlation on CPU"));
		QVERIFY(form.derived_text().contains("lag 0 .. 199 (200 files)"));
		// GPU
		m.set_value("HARDWARE_SELECTION", "0");
		form.validate_now();
		QVERIFY(!form.editor("RAM_CPU")->isEnabled());
		QVERIFY(form.editor("NUMBER_THREAD_GPU")->isEnabled());
		// valid-image file in time correlation: the program's warning, run in FIFO
		m.set_value("file_valid_images", dir + "/valid.txt");
		m.set_value("flg_file_valid_image", "1");
		form.validate_now();
		QVERIFY(form.last_result().ok);
		QVERIFY(form.field_message("file_valid_images").contains("execution mode set to FIFO"));
		QVERIFY(form.derived_text().contains("switched from time correlation"));
		QVERIFY(form.derived_text().contains("3 of 200 files flagged invalid"));
		QVERIFY(form.field_note("file_valid_images").contains("FIFO"));
		// FIFO: effective values
		m.set_value("EXECUTION_MODE", "1");
		m.set_value("delay_max", "0");
		form.validate_now();
		QVERIFY(form.field_note("delay_max").contains("effective: 200"));
		QVERIFY(form.field_message("file_valid_images").isEmpty());
	}

	void new_document_and_dirty()
	{
		config_model m;
		config_form form(&m);
		QSignalSpy spy(&m, &config_model::dirty_changed);
		QVERIFY(!m.dirty());
		QVERIFY(!m.has_file());
		QCOMPARE(m.value("start"), QString("1"));
		form.validate_now();
		QVERIFY(!form.last_result().ok);   // path_images, path_output, frequency_max missing
		m.set_value("frequency_max", "10");
		QVERIFY(m.dirty());
		m.set_value("frequency_max", "0");
		QVERIFY(!m.dirty());               // back to the initial content
		QCOMPARE(spy.count(), 2);
	}

	//--------------------------------------------------------------------------------------------------------
	// images

	void tiff_pixels_reference()
	{
		if (!have_data()) QSKIP("no testdata");
		const QStringList lines = recorded("image_reference.txt");
		int n = 0;
		for (const QString &l : lines)
		{
			if (l.isEmpty() || l.startsWith('#')) continue;
			const QStringList t = l.split(' ');
			image_data img;
			QString err;
			QVERIFY2(read_image_file(data_dir() + "/" + t[0], img, err), qPrintable(err));
			QCOMPARE(img.dimx, t[1].toUInt());
			QCOMPARE(img.dimy, t[2].toUInt());
			QCOMPARE(img.bits, t[3].toInt());
			std::uint64_t h = 0xCBF29CE484222325ull, sum = 0, sum2 = 0;
			std::uint16_t mn = 65535, mx = 0;
			for (std::uint16_t v : img.pixels)
			{
				const unsigned char b[2] = { (unsigned char)(v & 0xff), (unsigned char)(v >> 8) };
				for (unsigned char c : b) { h ^= c; h *= 0x100000001B3ull; }
				sum += v;
				sum2 += (std::uint64_t)(v) * v;
				mn = std::min(mn, v);
				mx = std::max(mx, v);
			}
			QCOMPARE(h, t[4].toULongLong());
			QCOMPARE(sum, t[5].toULongLong());
			QCOMPARE(sum2, t[6].toULongLong());
			QCOMPARE((int)(mn), t[7].toInt());
			QCOMPARE((int)(mx), t[8].toInt());
			for (int k = 9; k < t.size(); ++k)
			{
				const QStringList s = t[k].split(',');
				QCOMPARE((int)(img.pixels[(size_t)(s[1].toUInt()) * img.dimx + s[0].toUInt()]), s[2].toInt());
			}
			unsigned int sx, sy;
			int bits;
			QVERIFY(read_image_size(data_dir() + "/" + t[0], sx, sy, bits, err));
			QCOMPARE(sx, img.dimx);
			QCOMPARE(sy, img.dimy);
			QCOMPARE(bits, 16);
			++n;
		}
		QCOMPARE(n, 6);
	}

	void png_tiff_formats()
	{
		// ref/formats (make_image_reference.py): what diffmicro's load_image accepts (checked there with OpenCV,
		// IMREAD_UNCHANGED) must be what read_image_file accepts, with the same values
		const QString fdir = ref_dir() + "/formats";
		auto v16 = [](unsigned i, unsigned j) { return (int)((i * 4099 + j * 9001 + 65535) % 65536); };
		auto v8 = [](unsigned i, unsigned j) { return (int)((i * 37 + j * 101 + 255) % 256); };
		int n_ok = 0, n_refused = 0;
		for (const QString &l : QString::fromUtf8(read_all(fdir + "/expected.txt")).split('\n'))
		{
			if (l.isEmpty() || l.startsWith('#')) continue;
			const QStringList t = l.split(' ');
			const QString path = fdir + "/" + t[0];
			image_data img;
			QString err;
			const bool ok = read_image_file(path, img, err);
			unsigned int sx = 0, sy = 0;
			int bits = 0;
			QString err2;
			const bool ok_size = read_image_size(path, sx, sy, bits, err2);
			if (t[1] == "1")
			{
				QVERIFY2(ok, qPrintable(t[0] + ": " + err));
				QVERIFY2(ok_size, qPrintable(t[0] + ": " + err2));
				QCOMPARE(img.bits, t[2].toInt());
				QCOMPARE(sx, img.dimx);
				QCOMPARE(sy, img.dimy);
				QCOMPARE(img.format, QString(t[0].toLower().endsWith(".png") ? "png" : "tiff"));
				for (unsigned j = 0; j < img.dimy; ++j)
					for (unsigned i = 0; i < img.dimx; ++i)
					{
						const int want = t[0] == "g1.png" ? 255 * (int)((i + j + 1) % 2) : (img.bits == 16 ? v16(i, j) : v8(i, j));
						QCOMPARE((int)(img.pixels[(size_t)(j) * img.dimx + i]), want);
					}
				if (img.bits == 16) QVERIFY(*std::max_element(img.pixels.begin(), img.pixels.end()) == 65535);
				++n_ok;
			}
			else
			{
				QVERIFY2(!ok, qPrintable(t[0]));
				QVERIFY2(err.contains(path), qPrintable(err));             // names the file
				QVERIFY2(err.contains("8 and 16-bit unsigned grayscale"), qPrintable(err));
				QVERIFY2(!ok_size || t[0] == "ga8.png" || t[0] == "rgba8.png", qPrintable(t[0])); // header check where the header tells
				QVERIFY(img.pixels.empty());
				++n_refused;
			}
		}
		QCOMPARE(n_ok, 6);
		QCOMPARE(n_refused, 10);
		// the file list: TIFF and PNG (any case), not JPEG; same rule as diffmicro (dmf::list_image_files)
		std::vector<std::string> files;
		QVERIFY(dmf::list_image_files(fdir.toStdString(), files));
		QCOMPARE((int)(files.size()), 15);   // 16 images, g8.jpg not listed
		for (const std::string &f : files) QVERIFY(!QString::fromStdString(f).endsWith(".jpg"));
		// form and browser: a colour image is reported with its name, not shown converted
		const QString dir = fresh_dir("formats");
		QDir().mkpath(dir + "/imgs");
		QDir().mkpath(dir + "/out");
		QFile::copy(fdir + "/rgb8.png", dir + "/imgs/a_1.png");
		QFile::copy(fdir + "/g8.png", dir + "/imgs/a_2.png");
		write_all(dir + "/user.txt", "path_images\t" + dir.toUtf8() + "/imgs/\npath_output\t" + dir.toUtf8() + "/out/\nfrequency_max\t3\n");
		{
			main_window w;
			w.set_interactive(false);
			QVERIFY(w.open_config(dir + "/user.txt"));
			QVERIFY(w.form()->last_result().ok);
			QVERIFY2(w.form()->derived_text().contains("a_1.png"), qPrintable(w.form()->derived_text()));
			QVERIFY(w.form()->derived_text().contains("colour image"));
			QCOMPARE(w.browser()->n_files(), 2);
			QVERIFY(w.browser()->info_text().contains("a_1.png"));
			QVERIFY(w.browser()->info_text().contains("colour image"));
			QVERIFY(w.browser()->values().empty());
			w.browser()->show_file(1);
			QCOMPARE(w.browser()->values()[0], 255.0);
		}
	}

	void cli_png_input()
	{
		// brownian_128 converted to 16-bit PNG (lossless): diffmicro's outputs identical to the TIFF run
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("png_input");
		const QString imgs = dir + "/brownian_128";   // same folder name: same output names
		QDir().mkpath(imgs);
		QDir().mkpath(dir + "/out");
		const QStringList tifs = QDir(data_dir() + "/brownian_128").entryList({ "*.tif" }, QDir::Files, QDir::Name);
		QCOMPARE(tifs.size(), 200);
		for (const QString &f : tifs)
		{
			image_data a, b;
			QString err;
			QVERIFY2(read_image_file(data_dir() + "/brownian_128/" + f, a, err), qPrintable(err));
			QImage q((int)(a.dimx), (int)(a.dimy), QImage::Format_Grayscale16);
			for (unsigned j = 0; j < a.dimy; ++j)
				std::memcpy(q.scanLine((int)(j)), &a.pixels[(size_t)(j) * a.dimx], a.dimx * sizeof(std::uint16_t));
			const QString png = imgs + "/" + QFileInfo(f).completeBaseName() + ".png";
			QVERIFY(q.save(png, "PNG"));
			QVERIFY2(read_image_file(png, b, err), qPrintable(err));
			QCOMPARE(b.bits, 16);
			QVERIFY(a.pixels == b.pixels);
		}
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" }, { "path_images", imgs + "/" } });
		auto run = [&](QByteArray &out, QByteArray &err) {
			QProcess p;
			p.setWorkingDirectory(dir);
			p.start(diffmicro_exe(), { "--progress", "--no-wait", file });
			if (!p.waitForFinished(300000)) { p.kill(); p.waitForFinished(); return -1; }
			out = p.readAllStandardOutput();
			err = p.readAllStandardError();
			return p.exitStatus() == QProcess::NormalExit ? p.exitCode() : -1;
		};
		QByteArray out, err;
		QCOMPARE(run(out, err), 0);
		const QMap<QString, QByteArray> a = folder_md5(dir + "/out"), b = folder_md5(data_dir() + "/conv_after/tc_cpu");
		int n = 0;
		for (auto it = b.begin(); it != b.end(); ++it)
		{
			if (it.key().endsWith("_log.txt") || it.key().endsWith("_time_sequence.txt")) continue; // timings; image paths
			QVERIFY2(a.value(it.key()) == it.value(), qPrintable(it.key()));
			++n;
		}
		QVERIFY(n > 200);
		const QByteArray ts = read_all(dir + "/out/brownian_128_time_sequence.txt");
		QVERIFY(ts.contains("img_0199.png") && !ts.contains(".tif"));
		qInfo("PNG input: %d output files identical to conv_after/tc_cpu", n);
		// a colour image in the series: exit 2, the message names the file, no output left
		QDir(dir + "/out").removeRecursively();
		QDir().mkpath(dir + "/out");
		const QString bad = imgs + "/img_0003.png";
		QVERIFY(QFile::remove(bad));
		QVERIFY(QFile::copy(ref_dir() + "/formats/rgb8.png", bad));
		QCOMPARE(run(out, err), 2);
		QVERIFY2(err.contains(bad.toUtf8()) && err.contains("3 channels"), err.constData());
		QVERIFY(out.contains("@done status=error"));
		QVERIFY(QDir(dir + "/out").entryList(QDir::Files).isEmpty());
		QDir(dir).removeRecursively();
	}

	void browser_interval_and_flags()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("browser");
		QDir().mkpath(dir + "/out");
		QByteArray valid;
		for (int k = 0; k < 200; ++k) valid += (k % 50 == 7) ? "0\n" : "1\n";
		write_all(dir + "/valid.txt", valid);
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" },
			{ "images_interval", "11\t120" }, { "file_valid_images", dir + "/valid.txt" }, { "flg_file_valid_image", "1" } });
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(file));
		image_browser *b = w.browser();
		QCOMPARE(b->n_files(), 200);
		QCOMPARE(b->strip()->first(), 11);
		QCOMPARE(b->strip()->last(), 120);
		// first file shown: the first of images_interval, its pixels bound to the figure
		QCOMPARE(b->current(), 10);
		image_data ref;
		QString err;
		QVERIFY(read_image_file(data_dir() + "/brownian_128/img_0010.tif", ref, err));
		QCOMPARE(b->values().size(), ref.pixels.size());
		QCOMPARE(b->values()[5], (double)(ref.pixels[5]));
		QCOMPARE(b->fig()->dimx(), 128u);
		QVERIFY(!b->info_text().contains("outside images_interval"));
		b->show_file(0);
		QVERIFY(b->info_text().contains("outside images_interval"));
		b->show_file(57);
		QVERIFY(b->info_text().contains("INVALID"));
		QVERIFY(b->info_text().contains("img_0057.tif"));
		// "first = this file" / "last = this file": the configuration follows
		b->show_file(20);
		for (QPushButton *p : b->findChildren<QPushButton *>())
			if (p->text() == "first = this file") QTest::mouseClick(p, Qt::LeftButton);
		QCOMPARE(w.model()->value("images_interval"), QString("21\t120"));
		QCOMPARE(w.form()->interval_edit(0)->text(), QString("21"));
		b->show_file(99);
		for (QPushButton *p : b->findChildren<QPushButton *>())
			if (p->text() == "last = this file") QTest::mouseClick(p, Qt::LeftButton);
		QCOMPARE(w.model()->value("images_interval"), QString("21\t100"));
		// dragging the end of the band on the strip
		frame_strip *s = b->strip();
		s->resize(600, 34);
		const QPoint from((int)(std::lround(6.0 + (s->width() - 12.0) * 100 / 200)), 17);
		const QPoint to((int)(std::lround(s->x_of(149))), 17);
		QTest::mousePress(s, Qt::LeftButton, Qt::NoModifier, from);
		QMouseEvent move(QEvent::MouseMove, QPointF(to), s->mapToGlobal(QPointF(to)), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
		QApplication::sendEvent(s, &move);
		QTest::mouseRelease(s, Qt::LeftButton, Qt::NoModifier, to);
		QCOMPARE(w.model()->value("images_interval"), QString("21\t150"));
		// the form edit moves the band
		w.model()->set_value("images_interval", "2\t30");
		w.form()->validate_now();
		QCOMPARE(s->first(), 2);
		QCOMPARE(s->last(), 30);
	}

	//--------------------------------------------------------------------------------------------------------
	// runs

	void run_refused_invalid()
	{
		const QString dir = fresh_dir("refused");
		write_all(dir + "/user.txt", "path_images\t/nonexistent/\npath_output\t/nonexistent/\nfrequency_max\tabc\n");
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(dir + "/user.txt"));
		// a program that would leave a trace if it were started
		const QString fake = dir + "/fake_diffmicro.sh";
		// (the panel asks every executable for its --version: that call is allowed)
		write_all(fake, "#!/bin/sh\n[ \"$1\" = --version ] && { echo fake; exit 0; }\ntouch \"" + (dir + "/started").toUtf8() + "\"\n");
		QFile(fake).setPermissions(QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
		w.runner()->set_diffmicro_path(fake);
		QVERIFY(!w.runner()->run());
		QVERIFY(w.runner()->status_text().contains("run refused: the configuration is invalid"));
		QVERIFY(!w.runner()->controller()->busy());
		QCOMPARE(w.runner()->controller()->status(), run_status::NOT_STARTED);
		QTest::qWait(200);
		QVERIFY(!QFileInfo::exists(dir + "/started"));
	}

	void run_missing_executable()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("missing_exe");
		QDir().mkpath(dir + "/out");
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(file));
		w.runner()->set_diffmicro_path(dir + "/no_such_program");
		QVERIFY(!w.runner()->run());
		QVERIFY(w.runner()->status_text().contains("not an executable"));
		QVERIFY(QDir(dir + "/out").entryList(QDir::Files).isEmpty());
	}

	void e2e_tc_cpu() { e2e_case("tc_cpu"); }
	void e2e_fifo_cpu() { e2e_case("fifo_cpu"); }
	void e2e_gpu_paths()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		// no GPU (or a build without CUDA devices): skip
		QProcess smi;
		smi.start("nvidia-smi", { "-L" });
		if (!smi.waitForFinished(20000) || smi.exitStatus() != QProcess::NormalExit || smi.exitCode() != 0) QSKIP("no NVIDIA GPU");
		e2e_case("tc_gpu");
		if (QTest::currentTestFailed()) return;
		e2e_case("fifo_gpu");
		if (QTest::currentTestFailed()) return;
		e2e_case("tc_gpu_legacy", true);
	}

	void e2e_unsaved_copy()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("e2e_unsaved");
		QDir().mkpath(dir + "/out");
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" }, { "start", "0" } });
		const QByteArray bytes = read_all(file);
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(file));
		w.runner()->set_diffmicro_path(diffmicro_exe());
		w.model()->set_value("images_interval", "1\t40");   // unsaved change
		QVERIFY(w.model()->dirty());
		QVERIFY(run_in_window(w));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		// ran from a copy, with --set start=1 (start 0 in the file); the file is unchanged
		QVERIFY(w.runner()->config_used() != file);
		QVERIFY(w.runner()->controller()->arguments().contains("start=1"));
		QCOMPARE(read_all(file), bytes);
		QVERIFY(w.model()->dirty());
		std::vector<double> means;
		std::string err;
		QVERIFY(dmf::read_vet_file((dir + "/out/brownian_128_average.vet").toStdString(), means, err));
		QCOMPARE((int)(means.size()), 40);
		QCOMPARE(w.results()->means().size(), means.size());
	}

	void stop_keeps_earlier_results()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		const QString dir = fresh_dir("stop");
		QDir().mkpath(dir + "/out");
		// a complete short run first (FIFO CPU, 20 images of 512^2), then a long one in the same folder, stopped
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" },
			{ "path_images", data_dir() + "/brownian_512/" }, { "images_interval", "1\t20" }, { "frequency_max", "256" },
			{ "flg_write_power_spectra", "1" }, { "delay_max", "0" }, { "number_of_averages", "0" } });
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(file));
		w.runner()->set_diffmicro_path(diffmicro_exe());
		QVERIFY(run_in_window(w));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		const QMap<QString, QByteArray> before = folder_md5(dir + "/out");
		QCOMPARE(before.size(), 19 + 4);   // spectra 1..19, means, azimuthal, time sequence, log
		w.model()->set_value("images_interval", "1\t2000");
		w.model()->set_value("flg_write_power_spectra", "0");
		QString err;
		QVERIFY(w.model()->save(err));
		QVERIFY(w.runner()->run());
		// stop in the middle of the correlation stage
		QVERIFY(wait_for([&]() {
			const run_progress::stage_state *s = w.runner()->controller()->progress().stage("correlation");
			return (s && s->done > 20) || !w.runner()->controller()->busy();
		}, 300000));
		QVERIFY2(w.runner()->controller()->busy(), "the run ended before the stop");
		QElapsedTimer t;
		t.start();
		w.runner()->stop();
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		const qint64 latency = t.elapsed();
		qInfo("stop latency %lld ms, correlation %llu / %llu", latency,
			(unsigned long long)(w.runner()->controller()->progress().stage("correlation")->done),
			(unsigned long long)(w.runner()->controller()->progress().stage("correlation")->total));
		QCOMPARE(w.runner()->controller()->status(), run_status::STOPPED);
		QCOMPARE(w.runner()->controller()->exit_code(), 3);
		QCOMPARE(w.runner()->controller()->progress().done_status(), QString("stopped"));
		QVERIFY(w.runner()->status_text().startsWith("run stopped (exit code 3)"));
		QVERIFY(w.runner()->overall_bar()->value() < 1000);
		// earlier results intact, no .part left
		QCOMPARE(folder_md5(dir + "/out"), before);
		// the results page still shows the complete run (a stopped run does not open its folder)
		QCOMPARE(w.results()->files().spectra.size(), 19);
	}

	void stop_right_after_start()
	{
		// a stop asked at once, while diffmicro may still be loading its libraries (before its SIGTERM handler is
		// installed): the backend holds the SIGTERM back until the first output, so the run ends cleanly (exit 3)
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		for (int i = 0; i < 5; ++i)
		{
			const QString dir = fresh_dir(QString("stop_early_%1").arg(i));
			QDir().mkpath(dir + "/out");
			const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
			run_controller c;
			QString err;
			QVERIFY2(c.start_run(diffmicro_exe(), file, dir, false, false, err), qPrintable(err));
			c.stop();
			QVERIFY(wait_for([&]() { return !c.busy(); }, 60000));
			QCOMPARE(c.status(), run_status::STOPPED);
			QCOMPARE(c.exit_code(), 3);
			QCOMPARE(QDir(dir + "/out").entryList(QDir::Files).size(), 0);
		}
	}

	/*!Stop through --stop-file (the Windows mechanism; DMGUI_STOP_FILE=1 forces it here): the program gets
	"--stop-file <file>" before the configuration, a stop creates the file, diffmicro ends with exit code 3, the earlier
	results stay, the temporary folder of the file is removed. Also a stop at once after the start (no deferral needed).*/
	void stop_with_stop_file()
	{
		if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
		qputenv("DMGUI_STOP_FILE", "1");
		QVERIFY(local_backend::stop_file_mode());
		const QString dir = fresh_dir("stop_file");
		QDir().mkpath(dir + "/out");
		for (const QString &f : QDir(data_dir() + "/conv_after/fifo_cpu").entryList(QDir::Files))
			QFile::copy(data_dir() + "/conv_after/fifo_cpu/" + f, dir + "/out/" + f);
		const QMap<QString, QByteArray> before = folder_md5(dir + "/out");
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		{
			run_controller c;
			QString err;
			QVERIFY2(c.start_run(diffmicro_exe(), file, dir, true, false, err), qPrintable(err));
			local_backend *b = qobject_cast<local_backend *>(c.backend());
			QVERIFY(b);
			const QString sf = b->stop_file();
			QVERIFY(!sf.isEmpty());
			QVERIFY(!QFileInfo::exists(sf));
			QVERIFY(QFileInfo(sf).dir().exists());
			QVERIFY(wait_for([&]() { const run_progress::stage_state *s = c.progress().stage("correlation"); return s && s->done >= 10; }, 60000));
			QElapsedTimer t;
			t.start();
			c.stop();
			QVERIFY(QFileInfo::exists(sf));
			QVERIFY(wait_for([&]() { return !c.busy(); }, 30000));
			QCOMPARE(c.status(), run_status::STOPPED);
			QCOMPARE(c.exit_code(), 3);
			QCOMPARE(c.progress().done_status(), QString("stopped"));
			QCOMPARE(folder_md5(dir + "/out"), before);
			QVERIFY(!QFileInfo(sf).dir().exists());   // folder removed after the run
			qInfo("stop through the stop file: %lld ms from Stop to the end", t.elapsed());
		}
		for (int i = 0; i < 3; ++i)
		{
			const QString d2 = fresh_dir(QString("stop_file_early_%1").arg(i));
			QDir().mkpath(d2 + "/out");
			const QString f2 = make_config("tc_cpu", d2 + "/user.txt", { { "path_output", d2 + "/out/" } });
			run_controller c;
			QString err;
			QVERIFY2(c.start_run(diffmicro_exe(), f2, d2, false, false, err), qPrintable(err));
			c.stop();
			QVERIFY(wait_for([&]() { return !c.busy(); }, 60000));
			QCOMPARE(c.status(), run_status::STOPPED);
			QCOMPARE(c.exit_code(), 3);
			QCOMPARE(QDir(d2 + "/out").entryList(QDir::Files).size(), 0);
		}
		qunsetenv("DMGUI_STOP_FILE");
		QVERIFY(!local_backend::stop_file_mode());
	}

	void stop_timeout_kills()
	{
		// a program that ignores SIGTERM: killed after the stop timeout, status "killed"
		const QString dir = fresh_dir("stop_kill");
		const QString fake = dir + "/stubborn.sh";
		write_all(fake, "#!/bin/sh\necho started\ntrap '' TERM\nexec sleep 60\n");
		QFile(fake).setPermissions(QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
		run_controller c;
		c.set_stop_timeout(1000);
		QString err;
		QVERIFY(c.start_run(fake, dir + "/user.txt", dir, true, false, err));
		QVERIFY(c.busy());
		QVERIFY(!c.start_check(fake, dir + "/user.txt", dir, err));   // one job at a time
		QVERIFY(wait_for([&]() { return c.output().contains("started"); }, 10000));
		QElapsedTimer t;
		t.start();
		c.stop();
		QVERIFY(wait_for([&]() { return !c.busy(); }, 20000));
		QVERIFY(t.elapsed() >= 900);
		QCOMPARE(c.status(), run_status::KILLED);
		QVERIFY(c.status_note().contains("killed after the stop timeout"));
	}

	//--------------------------------------------------------------------------------------------------------
	// results viewer

	void results_values_equal_dmf()
	{
		if (!have_data() || !QFileInfo::exists(data_dir() + "/out_tc_cpu/brownian_128_dinamics.mat")) QSKIP("no testdata/out_tc_cpu");
		results_view rv;
		rv.resize(1200, 800);
		QVERIFY(rv.open(data_dir() + "/out_tc_cpu"));
		QCOMPARE(rv.files().base, QString("brownian_128"));
		QCOMPARE(rv.files().spectra.size(), 200);
		check_results_equal_dmf(&rv);
		// selection by list and by the "double click" helpers
		rv.set_selected_q({ 3, 7 });
		QCOMPARE((int)(rv.fig_vs_lag()->scatters().size()), 2);
		rv.toggle_q_near(9.4);
		QCOMPARE(rv.selected_q(), QList<int>({ 3, 7, 9 }));
		rv.toggle_q_near(7.2);
		QCOMPARE(rv.selected_q(), QList<int>({ 3, 9 }));
		rv.toggle_lag_near(42.0);
		QVERIFY(rv.selected_lags().contains(42));
		check_results_equal_dmf(&rv);
		// a double click on the "vs q" plot adds the nearest q bin
		rv.show();
		rv.tabs()->setCurrentIndex(0);
		QTest::qWait(100);
		qtfigure::figure *fq = rv.fig_vs_q();
		const QPointF p = fq->data_to_widget(20.0, std::sqrt(fq->plot_widget()->yAxis->range().lower * fq->plot_widget()->yAxis->range().upper));
		QTest::mouseDClick(fq->plot_widget(), Qt::LeftButton, Qt::NoModifier, p.toPoint());
		QVERIFY2(rv.selected_q().contains(20), qPrintable(QString("selected: %1").arg(rv.selected_q().size())));
		// spectra: loaded on demand, log10 or linear
		rv.show_spectrum(37);
		dmf::matrix sp;
		std::string err;
		QVERIFY(dmf::read_mat_file(rv.files().spectra.value(rv.spectrum_lag()).toStdString(), sp, err));
		QCOMPARE(rv.spectrum_lag(), 37);
		QVERIFY(rv.spectrum().data == sp.data);
		QCOMPARE(rv.fig_spectrum()->dimx(), (unsigned int)(sp.cols));
		QCOMPARE(rv.fig_spectrum()->dimy(), (unsigned int)(sp.rows));
		for (size_t k = 0; k < sp.data.size(); k += 97)
			if (sp.data[k] > 0) QCOMPARE(rv.spectrum_display()[k], std::log10(sp.data[k]));
		rv.set_spectrum_log(false);
		QVERIFY(rv.spectrum_display() == sp.data);
		// image means as intensities (Npix from the log: 128 x 128)
		QVERIFY(rv.set_means_as_intensity(true));
		const qtfigure::scatter &ms = *rv.fig_means()->scatters().front();
		QCOMPARE(ms.ydata[5], rv.means()[5] * 65536.0 / 128.0);
		QVERIFY(rv.fig_means()->get_axes().ylabel.find("mean intensity") != std::string::npos);
		QVERIFY(rv.set_means_as_intensity(false));
		QVERIFY(rv.fig_means()->get_axes().ylabel.find("proportional to the mean") != std::string::npos);
	}

	void results_q_axis()
	{
		// q axis: bin index by default; q = 2 pi k M / (N p) with a pixel size and a magnification, saved per folder
		if (!have_data() || !QFileInfo::exists(data_dir() + "/out_tc_cpu/brownian_128_dinamics.mat")) QSKIP("no testdata/out_tc_cpu");
		QSettings().remove("results_q");
		const QString dir = fresh_dir("results_q");
		for (const QString &f : QDir(data_dir() + "/out_tc_cpu").entryList({ "*_dinamics.mat", "*_log.txt" }, QDir::Files))
			QVERIFY(QFile::copy(data_dir() + "/out_tc_cpu/" + f, dir + "/" + f));
		results_view rv;
		rv.resize(1200, 800);
		QVERIFY(rv.open(dir));
		QCOMPARE(rv.image_side(), 128);
		QVERIFY(!rv.q_physical());
		QCOMPARE(rv.q_of_bin(7), 7.0);
		QVERIFY(QString::fromStdString(rv.fig_vs_q()->get_axes().xlabel).startsWith("q bin k"));
		QVERIFY(!rv.set_q_physical(true, 0, 0));   // no values yet
		QVERIFY(!rv.q_physical());
		QVERIFY(rv.set_q_physical(true, 6.5, 20));
		QVERIFY(rv.q_physical());
		const double step = 2.0 * 3.14159265358979323846 * 20.0 / (128.0 * 6.5);
		QVERIFY(std::fabs(rv.q_step() - step) < 1e-15);
		QVERIFY(std::fabs(rv.q_of_bin(10) - 10 * step) < 1e-14);
		QVERIFY(QString::fromStdString(rv.fig_vs_q()->get_axes().xlabel).contains("rad/"));
		QVERIFY(rv.q_axis_text().contains("N = 128 px"));
		// double click position in rad/um -> nearest bin
		const QList<int> before = rv.selected_q();
		const int k = before.contains(9) ? 11 : 9;
		rv.toggle_q_near(rv.q_of_bin(k) + 0.3 * step);
		QVERIFY(rv.selected_q().contains(k));
		// remembered for this folder, not for another one
		results_view rv2;
		QVERIFY(rv2.open(dir));
		QVERIFY(rv2.q_physical());
		QVERIFY(std::fabs(rv2.q_step() - step) < 1e-15);
		results_view rv3;
		QVERIFY(rv3.open(data_dir() + "/out_tc_cpu"));
		QVERIFY(!rv3.q_physical());
		// back to bins; the values stay
		QVERIFY(rv2.set_q_physical(false));
		results_view rv4;
		QVERIFY(rv4.open(dir));
		QVERIFY(!rv4.q_physical());
		QVERIFY(rv4.set_q_physical(true));   // stored p and M
		QVERIFY(std::fabs(rv4.q_step() - step) < 1e-15);
		// no log and no spectra: N unknown, bins only
		QFile::remove(dir + "/brownian_128_log.txt");
		results_view rv5;
		QVERIFY(rv5.open(dir));
		QCOMPARE(rv5.image_side(), 0);
		QVERIFY(!rv5.q_physical());
		QVERIFY(!rv5.set_q_physical(true, 6.5, 20));
		QDir(dir).removeRecursively();
	}

	void results_incomplete_and_bases()
	{
		if (!have_data() || !QFileInfo::exists(data_dir() + "/out_tc_cpu/brownian_128_dinamics.mat")) QSKIP("no testdata/out_tc_cpu");
		const QString dir = fresh_dir("results_bases");
		const QString src = data_dir() + "/out_tc_cpu/brownian_128";
		for (const QString &s : { "_dinamics.mat", "_average.vet", "_log.txt", "_spectrum_3.mat" })
		{
			QVERIFY(QFile::copy(src + s, dir + "/brownian_128" + s));
			QVERIFY(QFile::copy(src + s, dir + "/other" + s));
		}
		write_all(dir + "/brownian_128_spectrum_4.mat.part", "xx");
		write_all(dir + "/brownian_128_spectrum_5_partial.tmp", "xx");
		write_all(dir + "/notes.txt", "x");
		QCOMPARE(find_result_bases(dir), QStringList({ "brownian_128", "other" }));
		results_view rv;
		QVERIFY(rv.open(dir));
		QCOMPARE(rv.files().base, QString("brownian_128"));
		QCOMPARE(rv.files().incomplete.size(), 2);
		QCOMPARE(rv.files().spectra.keys(), QList<int>({ 3 }));
		QVERIFY(rv.files().time_sequence.isEmpty());
		QVERIFY(rv.info_text().contains("2 incomplete file(s)"));
		QVERIFY(rv.open(dir, "other"));
		QVERIFY(rv.files().incomplete.isEmpty());
		QVERIFY(!rv.open(dir + "/nothing_here"));
		// a corrupt file: error shown, no crash
		write_all(dir + "/other_dinamics.mat", "abc");
		QVERIFY(rv.open(dir, "other"));
		QVERIFY(rv.azimuthal().data.empty());
		QVERIFY(!rv.info_text().isEmpty());
	}

	//--------------------------------------------------------------------------------------------------------
	// main window

	void settings_and_recent_files()
	{
		const QString dir = fresh_dir("settings");
		write_all(dir + "/a.txt", "frequency_max\t1\n");
		write_all(dir + "/b.txt", "frequency_max\t2\n");
		const QString exe = have_diffmicro() ? diffmicro_exe() : QString();
		{
			main_window w;
			w.set_interactive(false);
			QVERIFY(w.open_config(dir + "/a.txt"));
			QVERIFY(w.open_config(dir + "/b.txt"));
			QCOMPARE(w.recent_files().mid(0, 2), QStringList({ dir + "/b.txt", dir + "/a.txt" }));
			if (!exe.isEmpty()) w.runner()->set_diffmicro_path(exe);
			w.runner()->controller()->set_stop_timeout(7000);
			w.resize(1111, 777);
			w.close();
		}
		{
			main_window w;
			QCOMPARE(w.recent_files().mid(0, 2), QStringList({ dir + "/b.txt", dir + "/a.txt" }));
			if (!exe.isEmpty()) QCOMPARE(w.runner()->diffmicro_path(), exe);
			QCOMPARE(w.runner()->controller()->stop_timeout(), 7000);
			// window layout saved (the offscreen screen, 800 x 600, limits the restored size)
			QVERIFY(!QSettings().value("window/geometry").toByteArray().isEmpty());
			w.set_interactive(false);
			// a recent file that no longer exists is dropped when opened
			QFile::remove(dir + "/a.txt");
			QVERIFY(!w.open_config(dir + "/a.txt"));
			QVERIFY(!w.recent_files().contains(dir + "/a.txt"));
		}
		// dirty state in the title
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.open_config(dir + "/b.txt"));
		QVERIFY(!w.isWindowModified());
		w.model()->set_value("frequency_max", "3");
		QVERIFY(w.isWindowModified());
		QVERIFY(w.save_config());
		QVERIFY(!w.isWindowModified());
		QCOMPARE(read_all(dir + "/b.txt"), QByteArray("frequency_max\t3\n"));
	}

	void screenshots()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("screens");
		QDir().mkpath(dir + "/out");
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		main_window w;
		w.set_interactive(false);
		w.resize(1400, 900);
		QVERIFY(w.open_config(file));
		if (QFileInfo::exists(data_dir() + "/out_tc_cpu")) QVERIFY(w.open_results(data_dir() + "/out_tc_cpu"));
		w.show();
		const QStringList files = w.save_screenshots(dir + "/png");
		// 4 pages (+ the Live page in builds with the in-process execution) + 3 sub-pages of the results
		QCOMPARE(files.size(), (QFileInfo::exists(data_dir() + "/out_tc_cpu") ? 7 : 4) + ((w.live() != nullptr) ? 1 : 0));
		for (const QString &f : files)
		{
			QImage im(f);
			QCOMPARE(im.width(), 1200);
			QVERIFY(QFileInfo(f).size() < 400000);
		}
	}
};

void test_gui::check_results_equal_dmf(results_view *rv)
{
	dmf::matrix azh;
	std::vector<double> means;
	std::vector<dmf::log_entry> log;
	std::vector<dmf::time_sequence_entry> ts;
	std::string err;
	QVERIFY(dmf::read_mat_file(rv->files().azimuthal.toStdString(), azh, err));
	QCOMPARE(rv->azimuthal().rows, azh.rows);
	QCOMPARE(rv->azimuthal().cols, azh.cols);
	QVERIFY(rv->azimuthal().data == azh.data);
	if (!rv->files().means.isEmpty())
	{
		QVERIFY(dmf::read_vet_file(rv->files().means.toStdString(), means, err));
		QVERIFY(rv->means() == means);
	}
	QVERIFY(dmf::read_log_file(rv->files().log.toStdString(), log, err));
	QCOMPARE(rv->log().size(), log.size());
	if (!rv->files().time_sequence.isEmpty())
	{
		QVERIFY(dmf::read_time_sequence_file(rv->files().time_sequence.toStdString(), ts, err));
		QCOMPARE(rv->time_sequence().size(), ts.size());
	}
	// every point drawn is a value of the file (log axes: positive values only)
	int k = 0;
	QCOMPARE((int)(rv->fig_vs_lag()->scatters().size()), rv->selected_q().size());
	for (const auto &s : rv->fig_vs_lag()->scatters())
	{
		const int q = rv->selected_q()[k++];
		int n_pos = 0;
		for (std::uint64_t m = 0; m < azh.rows; ++m) if (m > 0 && std::isfinite(azh.at(m, q)) && azh.at(m, q) > 0) ++n_pos;
		QCOMPARE((int)(s->xdata.size()), n_pos);
		for (size_t i = 0; i < s->xdata.size(); ++i) QCOMPARE(s->ydata[i], azh.at((std::uint64_t)(s->xdata[i]), q));
	}
	k = 0;
	QCOMPARE((int)(rv->fig_vs_q()->scatters().size()), rv->selected_lags().size());
	for (const auto &s : rv->fig_vs_q()->scatters())
	{
		const int m = rv->selected_lags()[k++];
		QVERIFY(!s->xdata.empty());
		for (size_t i = 0; i < s->xdata.size(); ++i) QCOMPARE(s->ydata[i], azh.at(m, (std::uint64_t)(s->xdata[i])));
	}
	if (!means.empty())
	{
		const qtfigure::scatter &ms = *rv->fig_means()->scatters().front();
		QCOMPARE(ms.ydata.size(), means.size());
		for (size_t i = 0; i < means.size(); ++i) QCOMPARE(ms.ydata[i], means[i]);
	}
}

void test_gui::e2e_case(const QString &cfg_name, bool legacy)
{
	if (!have_diffmicro() || !have_data()) QSKIP("no diffmicro / testdata");
	const QString dir = fresh_dir("e2e_" + cfg_name);
	QDir().mkpath(dir + "/out");
	const QString file = make_config(cfg_name, dir + "/user.txt", { { "path_output", dir + "/out/" } });
	if (legacy) qputenv("DIFFMICRO_LEGACY_TIMECORR", "1");
	main_window w;
	w.set_interactive(false);
	QVERIFY(w.open_config(file));
	w.runner()->set_diffmicro_path(diffmicro_exe());
	QSignalSpy started(w.runner()->controller(), &run_controller::started);
	QElapsedTimer t;
	t.start();
	const bool ended = run_in_window(w);
	if (legacy) qunsetenv("DIFFMICRO_LEGACY_TIMECORR");
	QVERIFY(ended);
	qInfo("%s: %lld ms, status \"%s\"", qPrintable(cfg_name), t.elapsed(), qPrintable(w.runner()->status_text()));
	QCOMPARE(started.count(), 1);
	run_controller *c = w.runner()->controller();
	QCOMPARE(c->status(), run_status::OK);
	QCOMPARE(c->exit_code(), 0);
	QCOMPARE(c->progress().done_status(), QString("ok"));
	QVERIFY(c->status_note().isEmpty());
	QCOMPARE(w.runner()->config_used(), file);   // saved and unchanged: the file itself
	QCOMPARE(c->arguments(), QStringList({ "--progress", "--no-wait", file }));
	// progress reached 100 %
	QCOMPARE(w.runner()->overall_bar()->value(), 1000);
	for (const QString &s : expected_stages(cfg_name.startsWith("fifo")))
	{
		QVERIFY2(w.runner()->stage_bar(s)->isVisibleTo(w.runner()), qPrintable(s));
		QCOMPARE(w.runner()->stage_bar(s)->value(), 1000);
	}
	QVERIFY(w.runner()->status_text().startsWith("run finished (ok) (exit code 0)"));
	QVERIFY(w.runner()->log_text().contains("@done status=ok"));
	QVERIFY(!w.runner()->log_text().contains("@result kind="));   // hidden by default
	w.runner()->set_show_protocol_lines(true);
	QVERIFY(w.runner()->log_text().contains("@result kind=log file="));
	QVERIFY(w.runner()->log_text().startsWith("$ " + diffmicro_exe()));
	// every @result file exists; results page opened by itself on the same folder
	QVERIFY(c->progress().results().size() > 4);
	for (const auto &r : c->progress().results()) QVERIFY2(QFileInfo::exists(r.second), qPrintable(r.second));
	QCOMPARE(w.pages()->currentIndex(), (int)(main_window::PAGE_RESULTS));
	QCOMPARE(QDir(w.results()->files().folder).canonicalPath(), QDir(dir + "/out").canonicalPath());
	check_results_equal_dmf(w.results());
	// outputs identical to the reference outputs of the program (testdata/conv_after/<case>), log excepted
	const QString ref = data_dir() + "/conv_after/" + cfg_name;
	if (QFileInfo::exists(ref))
	{
		const QMap<QString, QByteArray> a = folder_md5(dir + "/out"), b = folder_md5(ref);
		int n = 0;
		for (auto it = b.begin(); it != b.end(); ++it)
		{
			if (it.key().endsWith("_log.txt")) continue;
			QVERIFY2(a.value(it.key()) == it.value(), qPrintable(it.key()));
			++n;
		}
		qInfo("%s: %d output files identical to conv_after/%s", qPrintable(cfg_name), n, qPrintable(cfg_name));
	}
	// remove the large outputs (spectra) once checked
	QDir(dir + "/out").removeRecursively();
}

QTEST_MAIN(test_gui)
#include "test_gui.moc"
