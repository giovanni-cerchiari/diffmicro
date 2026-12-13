/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
dmgui_progress.h: the machine-readable lines of "diffmicro --progress" (protocol: diffmicro/diffmicro_progress.h)
and the state of a run built from them and from the exit code. No widget, no process: testable on recorded output.
*/
#ifndef DMGUI_PROGRESS_H
#define DMGUI_PROGRESS_H

#include <QString>
#include <QStringList>
#include <QVector>

#include <cstdint>

namespace dmgui {

/*!One '@' line of diffmicro --progress.*/
struct progress_event
{
	enum kind_t { NONE_LINE, PROGRESS_LINE, RESULT_LINE, ERROR_LINE, DONE_LINE };
	kind_t kind = NONE_LINE;
	/*!@progress: stage (load, fft, correlation, azimuthal, write), done, total*/
	QString stage;
	std::uint64_t done = 0, total = 0;
	/*!@result: kind (spectra, azimuthal, means, time_sequence, log) and file (to the end of the line)*/
	QString result_kind, file;
	/*!@error: message (to the end of the line)*/
	QString msg;
	/*!@done: status (ok, invalid, error, stopped)*/
	QString status;
};

/*!Parses one line of the standard output (without the line end; a final '\r' is ignored). Returns false for the
human-readable lines (not starting with '@') and for malformed '@' lines (then ev.kind is NONE_LINE).*/
bool parse_progress_line(const QString &line, progress_event &ev);

/*!The stages of the protocol, in their usual order.*/
const QStringList &progress_stages();
/*!The stages a run is expected to go through: FIFO correlation, azimuthal, write; time correlation also load.*/
QStringList expected_stages(bool execution_mode_fifo);

/*!Final state of a run (from the exit code, the @done line and the way the process ended).*/
enum class run_status
{
	NOT_STARTED,
	RUNNING,
	OK,              //!<exit code 0 (and @done status=ok)
	INVALID,         //!<exit code 1: invalid configuration or command line
	RUNTIME_ERROR,   //!<exit code 2: CUDA, memory, reading / writing files
	STOPPED,         //!<exit code 3: stopped by the user (SIGTERM / SIGINT)
	KILLED,          //!<ended by a signal (e.g. killed after the stop timeout): .part files may be left
	FAILED_TO_START, //!<the program could not be started
	UNKNOWN_EXIT,    //!<any other exit code
	CONNECTION_FAILED, //!<remote run: ssh could not connect / log in, or the remote side refused (nothing started)
	CONNECTION_LOST  //!<remote run: the connection was lost and could not be restored; the run goes on remotely (re-attach)
};

/*!Short text of a status ("ok", "invalid configuration", "runtime error", "stopped", ...).*/
QString run_status_text(run_status s);
/*!Status from the exit code of diffmicro (0, 1, 2, 3; other values: UNKNOWN_EXIT).*/
run_status status_from_exit_code(int code);

/*!Progress of a run, fed with the lines of diffmicro --progress.*/
class run_progress
{
public:
	struct stage_state
	{
		QString name;
		std::uint64_t done = 0, total = 0;
		bool seen = false;
		double fraction() const { return (total > 0) ? (double)(done) / (double)(total) : (seen ? 1.0 : 0.0); }
	};

	/*!stages: those expected (expected_stages()); others are added when they appear.*/
	void reset(const QStringList &stages);
	/*!Feeds one line; returns true if it was an '@' line of the protocol.*/
	bool feed_line(const QString &line);
	void feed(const progress_event &ev);

	const QVector<stage_state> &stages() const { return m_stages; }
	const stage_state *stage(const QString &name) const;
	/*!Overall fraction 0..1: mean of the fractions of the expected stages (1 once @done status=ok).*/
	double overall() const;
	/*!stage of the last @progress line ("" before the first)*/
	const QString &current_stage() const { return m_current; }

	/*!@result lines: (kind, file)*/
	const QVector<QPair<QString, QString>> &results() const { return m_results; }
	/*!@error messages*/
	const QStringList &errors() const { return m_errors; }
	/*!status of the @done line ("" if none yet)*/
	const QString &done_status() const { return m_done_status; }
	/*!number of '@' lines that could not be parsed*/
	int malformed_lines() const { return m_malformed; }

private:
	QVector<stage_state> m_stages;
	QVector<QPair<QString, QString>> m_results;
	QStringList m_errors;
	QString m_done_status;
	QString m_current;
	int m_malformed = 0;
};

/*!Final status of a finished process: exit_code and normal_exit (false: ended by a signal / crash), the @done
status seen (may be empty), stop_requested (the user pressed Stop), killed (the GUI killed it after the stop timeout).
A process ended by a signal is KILLED. When the @done line disagrees with the exit code, the exit code wins and
note explains the difference.*/
run_status final_status(int exit_code, bool normal_exit, const QString &done_status, bool killed, QString *note = nullptr);

} // namespace dmgui

#endif
