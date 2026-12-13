/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).

diffmicro-gui: Qt interface of diffmicro. It prepares the configuration file (user.txt), shows the images, runs the
computation and shows the results. Runs go to the diffmicro program as a separate process (diffmicro --progress, this
computer or a remote one) or, in builds with DIFFMICRO_GUI_INPROCESS, to the engine in a thread of this program with
live views (dmgui_inprocess.h). Without that option it links Qt, qtfigure and the diffmicro_format library only (no CUDA,
FFTW or OpenCV): it builds and starts on a computer without a GPU.

  diffmicro-gui [user.txt] [--results <output folder>] [--diffmicro <executable>]
  diffmicro-gui --screenshots <dir> [--run] [user.txt] [--results <folder>]
      saves every page as a PNG and exits (use with QT_QPA_PLATFORM=offscreen); --run: runs the configuration first
      and takes the pictures when the run has ended (results opened)
*/
#include "dmgui_config.h"
#include "dmgui_main_window.h"
#include "dmgui_run.h"

#include <QApplication>
#include <QCommandLineParser>
#include <QElapsedTimer>
#include <QTabWidget>
#include <QThread>
#include <QTimer>

#include <cstdio>

int main(int argc, char **argv)
{
	QApplication app(argc, argv);
	QApplication::setOrganizationName("diffmicro");
	QApplication::setApplicationName("diffmicro-gui");

	QCommandLineParser cl;
	cl.setApplicationDescription("Qt interface of diffmicro: configuration, images, runs (in this program with live views, or diffmicro as a separate process), results.");
	cl.addHelpOption();
	cl.addPositionalArgument("user.txt", "configuration file to open", "[user.txt]");
	QCommandLineOption o_results("results", "open this output folder in the Results page", "folder");
	QCommandLineOption o_exe("diffmicro", "diffmicro executable to use (saved in the settings)", "path");
	QCommandLineOption o_shots("screenshots", "save every page as <dir>/<page>.png and exit", "dir");
	QCommandLineOption o_run("run", "with --screenshots: run the configuration first, take the pictures after the run");
	cl.addOption(o_results);
	cl.addOption(o_exe);
	cl.addOption(o_shots);
	cl.addOption(o_run);
	cl.process(app);

	dmgui::main_window win;
	const QString shots = cl.value(o_shots);
	if (!shots.isEmpty()) win.set_interactive(false);
	if (cl.isSet(o_exe)) win.runner()->set_diffmicro_path(cl.value(o_exe));
	if (!cl.positionalArguments().isEmpty()) win.open_config(cl.positionalArguments().front());
	if (cl.isSet(o_results)) { win.open_results(cl.value(o_results)); win.pages()->setCurrentIndex(dmgui::main_window::PAGE_RESULTS); }
	if (shots.isEmpty())
	{
		win.show();
		return app.exec();
	}

	// pictures of the pages (offscreen)
	win.resize(1500, 950);
	win.show();
	int rc = 0;
	QTimer::singleShot(200, [&]() {
		if (cl.isSet(o_run))
		{
			win.runner()->set_open_results_when_done(true);
			if (!win.runner()->run()) { std::fprintf(stderr, "%s\n", qPrintable(win.runner()->status_text())); rc = 1; }
			else
			{
				QElapsedTimer t;
				t.start();
				while (win.runner()->controller()->busy() && t.elapsed() < 600000) { QCoreApplication::processEvents(); QThread::msleep(20); }
				std::printf("%s\n", qPrintable(win.runner()->status_text()));
			}
		}
		win.pages()->setCurrentIndex(dmgui::main_window::PAGE_CONFIG);
		for (const QString &f : win.save_screenshots(shots)) std::printf("%s\n", qPrintable(f));
		QCoreApplication::exit(rc);
	});
	return app.exec();
}
