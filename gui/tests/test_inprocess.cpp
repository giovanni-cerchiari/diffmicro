/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
Tests of the in-process execution (execution model (b), dmgui_inprocess.h; built with DIFFMICRO_GUI_INPROCESS). Offscreen
only (ctest sets QT_QPA_PLATFORM=offscreen and removes DISPLAY / WAYLAND_DISPLAY; settings in XDG_CONFIG_HOME of the work
folder). Paths compiled in: DMGUI_TEST_WORK, DMGUI_TEST_DATA (testdata: brownian_128, cfg_*.txt, conv_after),
DMGUI_TEST_DIFFMICRO (the program, for the comparison with a separate-process run).
Environment: DMGUI_SCREENSHOT_DIR = folder for the pictures of live_screenshots (default: the work folder).
*/
#include "dmgui_backend.h"
#include "dmgui_config.h"
#include "dmgui_inprocess.h"
#include "dmgui_main_window.h"
#include "dmgui_progress.h"
#include "dmgui_run.h"
#include "diffmicro_format.h"
#include "qtfigure.h"

#include <cuda_runtime.h>

#include <QApplication>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QProgressBar>
#include <QRegularExpression>
#include <QSettings>
#include <QSignalSpy>
#include <QTabWidget>
#include <QTest>

#include <cstring>

using namespace dmgui;

namespace {

QString work_dir() { return DMGUI_TEST_WORK; }
QString data_dir() { return DMGUI_TEST_DATA; }
QString diffmicro_exe() { return DMGUI_TEST_DIFFMICRO; }
bool have_data() { return !data_dir().isEmpty() && QFileInfo::exists(data_dir() + "/brownian_128"); }
bool have_gpu()
{
	int n = 0;
	const bool ok = (cudaSuccess == cudaGetDeviceCount(&n)) && (n > 0);
	(void)cudaGetLastError();
	return ok;
}

QByteArray read_all(const QString &path)
{
	QFile f(path);
	if (!f.open(QIODevice::ReadOnly)) return QByteArray();
	return f.readAll();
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
	QFile f(file);
	if (f.open(QIODevice::WriteOnly | QIODevice::Truncate)) f.write(text.toUtf8());
	return file;
}

bool wait_for(const std::function<bool()> &cond, int timeout_ms)
{
	QElapsedTimer t;
	t.start();
	while (!cond())
	{
		if (t.elapsed() > timeout_ms) return false;
		QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
		QTest::qWait(5);
	}
	return true;
}

QMap<QString, QByteArray> folder_md5(const QString &dir, bool with_log = true)
{
	QMap<QString, QByteArray> m;
	for (const QString &f : QDir(dir).entryList(QDir::Files))
	{
		if (!with_log && f.endsWith("_log.txt")) continue;
		m.insert(f, QCryptographicHash::hash(read_all(dir + "/" + f), QCryptographicHash::Md5).toHex());
	}
	return m;
}

/*!pages saved like main_window::save_screenshots (1200 pixels wide, 256 colours)*/
bool save_picture(QWidget *w, const QString &file)
{
	return w->grab().scaledToWidth(1200, Qt::SmoothTransformation).toImage().convertToFormat(QImage::Format_Indexed8, Qt::ThresholdDither).save(file);
}

} // namespace

class test_inprocess : public QObject
{
	Q_OBJECT

	/*!runs cfg_name in the window (in this program) and checks progress, status, outputs and live views*/
	void run_case(const QString &cfg_name, bool legacy = false);

private slots:
	void initTestCase()
	{
		QDir().mkpath(work_dir());
		QVERIFY2(qgetenv("QT_QPA_PLATFORM") == "offscreen", "the tests run offscreen only (QT_QPA_PLATFORM=offscreen)");
		QVERIFY2(qgetenv("DISPLAY").isEmpty() && qgetenv("WAYLAND_DISPLAY").isEmpty(), "DISPLAY / WAYLAND_DISPLAY must be unset");
		QCoreApplication::setOrganizationName("diffmicro");
		QCoreApplication::setApplicationName("diffmicro-gui-test");
		QSettings().clear();
	}

	/*!without a saved choice the computation runs in this program; the choice is kept in the settings*/
	void default_execution()
	{
		QSettings().clear();
		{
			main_window w;
			w.set_interactive(false);
			QVERIFY(run_panel::inprocess_available());
			QVERIFY(w.runner()->inprocess());
			QCOMPARE(w.runner()->execution(), QString("inprocess"));
			QVERIFY(w.live() != nullptr);
			QCOMPARE(w.pages()->tabText(main_window::PAGE_LIVE), QString("Live"));
			QVERIFY(qobject_cast<inprocess_backend *>(w.runner()->controller()->backend()) != nullptr);
			QComboBox *combo = w.runner()->findChild<QComboBox *>();
			QVERIFY(combo);
			QCOMPARE(combo->itemText(0), QString("in this program (live views)"));
			QCOMPARE(combo->itemText(1), QString("this computer, separate process"));
			QVERIFY(w.runner()->set_host(QString()));
			QCOMPARE(w.runner()->execution(), QString("process"));
			QVERIFY(qobject_cast<local_backend *>(w.runner()->controller()->backend()) != nullptr);
		}
		{
			main_window w;   // the choice of the last window
			QCOMPARE(w.runner()->execution(), QString("process"));
			QVERIFY(w.runner()->set_inprocess(true));
		}
		main_window w;
		QCOMPARE(w.runner()->execution(), QString("inprocess"));
	}

	void inprocess_tc_cpu() { run_case("tc_cpu"); }
	void inprocess_fifo_cpu() { run_case("fifo_cpu"); }
	void inprocess_gpu_paths()
	{
		if (!have_gpu()) QSKIP("no CUDA device");
		run_case("fifo_gpu");
		run_case("tc_gpu");
		run_case("tc_gpu_legacy", true);
	}

	/*!Check in this program: the summary of diffmicro --check*/
	void inprocess_check()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("ip_check");
		const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/" } });
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.runner()->set_inprocess(true));
		QVERIFY(w.open_config(file));
		QVERIFY(w.runner()->check());
		QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 60000));
		QCOMPARE(w.runner()->controller()->status(), run_status::OK);
		QVERIFY(w.runner()->log_text().contains("configuration valid"));
		QVERIFY(w.runner()->log_text().contains("image size : 128 x 128"));
		QCOMPARE(QDir(dir).entryList(QDir::Files).size(), 1);   // nothing written
		// invalid (form edited, not saved: run from a copy)
		w.model()->set_value("frequency_max", "0");
		QVERIFY(!w.runner()->run());                              // refused by the form's validation
		QVERIFY(w.runner()->status_text().startsWith("run refused"));
	}

	/*!Stop during the correlation: exit code 3, status stopped, earlier results unchanged, nothing left; the next run is complete*/
	void inprocess_stop()
	{
		if (!have_data()) QSKIP("no testdata");
		const QString dir = fresh_dir("ip_stop");
		QDir().mkpath(dir + "/out");
		for (const QString &f : QDir(data_dir() + "/conv_after/fifo_cpu").entryList(QDir::Files))
			QFile::copy(data_dir() + "/conv_after/fifo_cpu/" + f, dir + "/out/" + f);
		const QMap<QString, QByteArray> before = folder_md5(dir + "/out");
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		main_window w;
		w.set_interactive(false);
		QVERIFY(w.runner()->set_inprocess(true));
		QVERIFY(w.open_config(file));
		QVERIFY(w.runner()->run());
		run_controller *c = w.runner()->controller();
		QVERIFY(wait_for([&]() { const run_progress::stage_state *s = c->progress().stage("correlation"); return s && s->done >= 20; }, 60000));
		QElapsedTimer t;
		t.start();
		w.runner()->stop();
		QVERIFY(wait_for([&]() { return !c->busy(); }, 30000));
		const qint64 latency = t.elapsed();
		QCOMPARE(c->status(), run_status::STOPPED);
		QCOMPARE(c->exit_code(), 3);
		QCOMPARE(c->progress().done_status(), QString("stopped"));
		QVERIFY(w.runner()->status_text().contains("earlier results in the output folder unchanged"));
		QCOMPARE(folder_md5(dir + "/out"), before);
		QVERIFY(w.live()->status_text().startsWith("run ended (exit code 3)"));
		qInfo("stop in this program: %lld ms from Stop to the end, folder unchanged (%d files)", latency, (int)(before.size()));
		// the same window runs the configuration to the end afterwards
		QVERIFY(w.runner()->run());
		QVERIFY(wait_for([&]() { return !c->busy(); }, 120000));
		QCOMPARE(c->status(), run_status::OK);
		const QMap<QString, QByteArray> after = folder_md5(dir + "/out", false), ref = folder_md5(data_dir() + "/conv_after/fifo_cpu", false);
		QCOMPARE(after, ref);
	}

	/*!in this program, then a separate process, then in this program again: identical outputs*/
	void inprocess_and_process_alternate()
	{
		if (!have_data()) QSKIP("no testdata");
		if (diffmicro_exe().isEmpty() || !QFileInfo(diffmicro_exe()).isExecutable()) QSKIP("no diffmicro program");
		main_window w;
		w.set_interactive(false);
		w.runner()->set_diffmicro_path(diffmicro_exe());
		QMap<QString, QByteArray> first;
		for (int k = 0; k < 3; ++k)
		{
			const bool inproc = (k != 1);
			QVERIFY(inproc ? w.runner()->set_inprocess(true) : w.runner()->set_host(QString()));
			const QString dir = fresh_dir(QString("ip_alt_%1").arg(k));
			QDir().mkpath(dir + "/out");
			const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
			QVERIFY(w.open_config(file));
			QVERIFY(w.runner()->run());
			QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 120000));
			QCOMPARE(w.runner()->controller()->status(), run_status::OK);
			QVERIFY(w.runner()->log_text().startsWith(inproc ? "$ (in this program) diffmicro --progress" : ("$ " + diffmicro_exe())));
			const QMap<QString, QByteArray> m = folder_md5(dir + "/out", false);
			QCOMPARE(m, folder_md5(data_dir() + "/conv_after/tc_cpu", false));
			if (k == 0) first = m;
			else QCOMPARE(m, first);
		}
	}

	/*!GRAPH_MODE 1 (legacy field, the graph windows of earlier versions): a run in this program brings the Live page to
	the front and prints no warning; a separate-process run prints the program's warning and has no live views; outputs
	identical either way. GRAPH_MODE 0: the page stays.*/
	void graph_mode_live_page()
	{
		if (!have_data()) QSKIP("no testdata");
		if (diffmicro_exe().isEmpty() || !QFileInfo(diffmicro_exe()).isExecutable()) QSKIP("no diffmicro program");
		main_window w;
		w.set_interactive(false);
		w.runner()->set_diffmicro_path(diffmicro_exe());
		w.runner()->set_open_results_when_done(false);
		struct one { bool inproc; QString graph; bool live_page; bool warning; };
		const one cases[] = { { true, "1", true, false }, { true, "0", false, false }, { false, "1", false, true } };
		int k = 0;
		for (const one &o : cases)
		{
			QVERIFY(o.inproc ? w.runner()->set_inprocess(true) : w.runner()->set_host(QString()));
			const QString dir = fresh_dir(QString("ip_graph_%1").arg(k++));
			QDir().mkpath(dir + "/out");
			const QString file = make_config("tc_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" }, { "GRAPH_MODE", o.graph } });
			QVERIFY(w.open_config(file));
			w.pages()->setCurrentIndex(main_window::PAGE_RUN);
			QSignalSpy asked(w.runner(), &run_panel::live_requested);
			QVERIFY(w.runner()->run());
			QCOMPARE(asked.count(), o.live_page ? 1 : 0);
			QCOMPARE(w.pages()->currentIndex(), (int)(o.live_page ? main_window::PAGE_LIVE : main_window::PAGE_RUN));
			QVERIFY(wait_for([&]() { return !w.runner()->controller()->busy(); }, 120000));
			QCOMPARE(w.runner()->controller()->status(), run_status::OK);
			const QString log = w.runner()->log_text();
			QCOMPARE(log.contains("warning : the configuration file asks for graphs during the computation (GRAPH_MODE 1) : "
				"graphs are shown live by diffmicro-gui (run it in this program) : running without graphs."), o.warning);
			QCOMPARE(folder_md5(dir + "/out", false), folder_md5(data_dir() + "/conv_after/tc_cpu", false));
		}
	}

	/*!pictures of the Live page during and after a run (FIFO CPU with a small RAM_CPU: several passes, the azimuthal
	averages appear pass after pass), and of the Run page*/
	void live_screenshots()
	{
		if (!have_data()) QSKIP("no testdata");
		QString shots = qEnvironmentVariable("DMGUI_SCREENSHOT_DIR");
		if (shots.isEmpty()) shots = work_dir() + "/shots_inprocess";
		QDir().mkpath(shots);
		const QString dir = fresh_dir("ip_shots");
		QDir().mkpath(dir + "/out");
		const QString file = make_config("fifo_cpu", dir + "/user.txt", { { "path_output", dir + "/out/" } });
		main_window w;
		w.set_interactive(false);
		w.resize(1500, 950);
		w.show();
		QVERIFY(w.runner()->set_inprocess(true));
		QVERIFY(w.open_config(file));
		w.model()->set_value("RAM_CPU", "4000000");   // unsaved change: run from a copy; ~25 lags per pass
		w.runner()->set_open_results_when_done(false);
		QVERIFY(w.runner()->run());
		w.pages()->setCurrentIndex(main_window::PAGE_LIVE);
		run_controller *c = w.runner()->controller();
		QVERIFY(wait_for([&]() { const run_progress::stage_state *s = c->progress().stage("azimuthal"); return s && s->done * 3 >= s->total && s->total > 0; }, 120000));
		QTest::qWait(150);
		QVERIFY(save_picture(&w, shots + "/live_running.png"));
		w.pages()->setCurrentIndex(main_window::PAGE_RUN);
		QTest::qWait(300);
		QVERIFY(save_picture(&w, shots + "/run_inprocess.png"));
		w.pages()->setCurrentIndex(main_window::PAGE_LIVE);
		QVERIFY(wait_for([&]() { return !c->busy(); }, 300000));
		QCOMPARE(c->status(), run_status::OK);
		QTest::qWait(500);
		QVERIFY(save_picture(&w, shots + "/live_done.png"));
		const live_view::counts n = w.live()->received();
		qInfo("live views during the multi-pass FIFO run: images %d, execution map %d, spectra %d, azimuthal %d", n.image, n.execution_map,
			n.power_spectrum, n.azimuthal_average);
		QVERIFY(n.azimuthal_average > 2);
		// F2: pause, updates wait
		w.live()->set_paused(true);
		QVERIFY(w.live()->figure_of("image")->paused());
		w.live()->set_paused(false);
		QVERIFY(!w.live()->figure_of("azimuthal average")->paused());
		qInfo("pictures in %s", qPrintable(shots));
	}
};

void test_inprocess::run_case(const QString &cfg_name, bool legacy)
{
	if (!have_data()) QSKIP("no testdata");
	const QString dir = fresh_dir("ip_" + cfg_name);
	QDir().mkpath(dir + "/out");
	const QString file = make_config(cfg_name, dir + "/user.txt", { { "path_output", dir + "/out/" } });
	if (legacy) qputenv("DIFFMICRO_LEGACY_TIMECORR", "1");
	main_window w;
	w.set_interactive(false);
	QVERIFY(w.runner()->set_inprocess(true));
	QVERIFY(w.open_config(file));
	QSignalSpy started(w.runner()->controller(), &run_controller::started);
	QElapsedTimer t;
	t.start();
	QVERIFY(w.runner()->run());
	run_controller *c = w.runner()->controller();
	QVERIFY(c->busy());
	const bool ended = wait_for([&]() { return !c->busy(); }, 300000);
	if (legacy) qunsetenv("DIFFMICRO_LEGACY_TIMECORR");
	QVERIFY(ended);
	QCoreApplication::processEvents();
	QTest::qWait(200);   // the last redraws of the live views
	qInfo("%s in this program: %lld ms, status \"%s\"", qPrintable(cfg_name), t.elapsed(), qPrintable(w.runner()->status_text()));
	QCOMPARE(started.count(), 1);
	QCOMPARE(c->status(), run_status::OK);
	QCOMPARE(c->exit_code(), 0);
	QCOMPARE(c->progress().done_status(), QString("ok"));
	QCOMPARE(w.runner()->overall_bar()->value(), 1000);
	for (const QString &s : expected_stages(cfg_name.startsWith("fifo")))
		QCOMPARE(w.runner()->stage_bar(s)->value(), 1000);
	QVERIFY(w.runner()->status_text().startsWith("run finished (ok) (exit code 0)"));
	QVERIFY(w.runner()->log_text().startsWith("$ (in this program) diffmicro --progress --no-wait"));
	QVERIFY(w.runner()->log_text().contains("@done status=ok"));
	for (const auto &r : c->progress().results()) QVERIFY2(QFileInfo::exists(r.second), qPrintable(r.second));
	QCOMPARE(w.pages()->currentIndex(), (int)(main_window::PAGE_RESULTS));
	// outputs identical to the program's reference outputs
	const QMap<QString, QByteArray> a = folder_md5(dir + "/out", false), b = folder_md5(data_dir() + "/conv_after/" + cfg_name, false);
	QCOMPARE(a.size(), b.size());
	QVERIFY(a == b);
	// live views: received and drawn, last values equal the files
	live_view *lv = w.live();
	const live_view::counts n = lv->received();
	QCOMPARE(n.geometry, 1);
	QVERIFY(n.image > 0);
	QVERIFY(n.power_spectrum > 0);
	QVERIFY(n.azimuthal_average > 0);
	QCOMPARE(n.image_means, 1);
	QCOMPARE(n.average_counter, 1);
	if (cfg_name.startsWith("fifo")) QVERIFY(n.execution_map > 0);
	for (const QString &v : { "image", "histogram", "radial lut", "power spectrum", "azimuthal average", "image means", "average counter" })
		QVERIFY2(lv->redraws(v) > 0, qPrintable(v));
	quint64 lag = 0;
	const std::vector<double> azh = lv->last_azimuthal(lag);
	QCOMPARE(lag, (quint64)(199));
	dmf::matrix m;
	std::string err;
	QVERIFY(dmf::read_mat_file((dir + "/out/brownian_128_dinamics.mat").toStdString(), m, err));
	QCOMPARE((size_t)(m.cols), azh.size());
	QVERIFY(0 == std::memcmp(&m.data[lag * m.cols], azh.data(), azh.size() * sizeof(double)));
	std::vector<double> means;
	QVERIFY(dmf::read_vet_file((dir + "/out/brownian_128_average.vet").toStdString(), means, err));
	const std::vector<double> lm = lv->last_means();
	QVERIFY(means.size() == lm.size() && 0 == std::memcmp(means.data(), lm.data(), means.size() * sizeof(double)));
	qInfo("%s live: images %d, execution map %d, spectra %d, azimuthal %d; redraws image %llu, azimuthal %llu; last lag %llu == file",
		qPrintable(cfg_name), n.image, n.execution_map, n.power_spectrum, n.azimuthal_average, lv->redraws("image"),
		lv->redraws("azimuthal average"), (unsigned long long)(lag));
	QDir(dir + "/out").removeRecursively();
}

QTEST_MAIN(test_inprocess)
#include "test_inprocess.moc"
