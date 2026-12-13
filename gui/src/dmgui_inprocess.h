/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_inprocess.h: execution model (b) of the GUI plan, the diffmicro computation in this program (built with the CMake option
DIFFMICRO_GUI_INPROCESS, which links diffmicro_core: CUDA, cuFFT, FFTW, OpenCV).

inprocess_backend: a run_backend (dmgui_backend.h) that runs the engine (diffmicro_engine.h, dm::engine) in a worker thread.
It turns the engine's text output into output_line signals (the same lines as "diffmicro --progress", '@' lines included),
so that the run controller shows progress, log and status as for the separate process. Stop = dm::engine::request_stop
(the cooperative stop flag; the run ends at its next safe point with code 3, temporary files removed). There is no kill:
a run that does not reach a safe point cannot be ended from the GUI (the separate process can).

live_view: the "Live" page, the successor of the GRAPH_MODE windows of the command-line program: current image and its
histogram, execution map (FIFO), radial look-up table, power spectrum of the last lag delivered, azimuthal averages,
number of averages per lag, image means (DC convention of _average.vet). It receives the engine's live hooks
(diffmicro_live.h) in the worker thread and feeds qtfigure figures through their thread-safe paths only: post_image()
for images (a copy made in the worker; images larger than live_view::max_side are decimated) and notify_data_updated()
for curves bound to arrays of the run. The engine calls each hook at most every 100 ms (at most 10 updates per second and
per view), and always with the final values. F2 (or "Pause") pauses all the views; the updates wait and are applied when
the pause ends.

CRASH ISOLATION: the computation runs in this process. A crash in it (CUDA driver fault, out of memory, a bug) ends
diffmicro-gui with its windows and unsaved configuration. The separate-process execution ("this computer, separate
process") stays available for long or risky runs. Only one in-process run at a time (the engine's process-wide lock).
During an in-process run the current directory of the program is the folder of the configuration (relative paths of
user.txt mean the same as for the separate process); it is restored afterwards.
*/
#ifndef DMGUI_INPROCESS_H
#define DMGUI_INPROCESS_H

#include "dmgui_backend.h"

#include <QWidget>

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

class QLabel;
class QThread;
class QCheckBox;
class QGroupBox;

namespace dm { class engine; class live_observer; }
namespace qtfigure { class figure; }

namespace dmgui {

/*!true if this diffmicro-gui contains the computation (DIFFMICRO_GUI_INPROCESS)*/
bool inprocess_available();
/*!version of the computation linked into this program ("diffmicro v.x.y-...")*/
QString inprocess_version();

class live_view;

class inprocess_backend : public run_backend
{
	Q_OBJECT
public:
	/*!live: the Live page fed during the runs (nullptr: none)*/
	explicit inprocess_backend(live_view *live = nullptr, QObject *parent = nullptr);
	/*!A run in progress is stopped (request_stop) and waited for.*/
	~inprocess_backend() override;
	QString name() const override { return "in-process"; }
	/*!req.arguments as for the program: [--check] [--progress] [--no-wait] [--set field=value]... <configuration>.
	req.program is not used.*/
	bool start(const run_request &req) override;
	void request_stop() override;
	/*!Not possible for a computation in this process: does nothing (the stop flag stays set).*/
	void kill() override;
	bool running() const override { return m_running; }
	qint64 process_id() const override;
	bool uses_program() const override { return false; }
	bool can_kill() const override { return false; }
	/*!Waits until the run in progress has ended (tests); false on time-out.*/
	bool wait(int timeout_ms);

private:
	live_view *m_live;
	std::unique_ptr<dm::engine> m_engine;
	QThread *m_thread = nullptr;
	bool m_running = false;
};

/*!The Live page (see the file comment).*/
class live_view : public QWidget
{
	Q_OBJECT
public:
	/*!images with a side longer than this are decimated (every k-th pixel) before they are handed to the figures*/
	static constexpr unsigned int max_side = 1024;

	explicit live_view(QWidget *parent = nullptr);
	~live_view() override;

	/*!The receiver of the engine's live hooks (called in the worker thread).*/
	dm::live_observer *observer();
	/*!GUI thread, before a run: forget the data of the previous run.*/
	void begin_run();
	/*!GUI thread, after a run.*/
	void end_run(int exit_code);

	/*!Pauses / resumes all the views (F2).*/
	void set_paused(bool on);
	bool paused() const;

	/*!Statistics and the last data, for tests and the status line: hooks received from the engine*/
	struct counts
	{
		int geometry = 0, image = 0, execution_map = 0, power_spectrum = 0, azimuthal_average = 0, average_counter = 0, image_means = 0;
	};
	counts received() const;
	/*!redraws of each view (GUI thread)*/
	unsigned long long redraws(const QString &view) const;
	/*!the last azimuthal average received (lag, values), the image means, the last spectrum (lag, look-up-table order)*/
	std::vector<double> last_azimuthal(quint64 &lag) const;
	std::vector<double> last_means() const;
	std::vector<double> last_spectrum(quint64 &lag) const;
	quint64 last_image_index() const;
	qtfigure::figure *figure_of(const QString &view) const;
	QStringList views() const;
	QString status_text() const;

private:
	class observer_impl;
	struct run_data;
	void setup_geometry();
	void update_histogram();
	void fit_curve(int k);
	void update_status();
	std::unique_ptr<observer_impl> m_observer;
	std::shared_ptr<run_data> m_run;
	QList<qtfigure::figure *> m_figs;
	QStringList m_names;
	QList<QGroupBox *> m_boxes;
	QLabel *m_status = nullptr;
	QCheckBox *m_pause = nullptr;
	class QTimer *m_timer = nullptr;
	bool m_running = false;
	int m_last_code = -1;
};

} // namespace dmgui

#endif
