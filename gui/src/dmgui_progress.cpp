/*
This file is part of diffmicro-gui (diffmicro project), GNU GPL v3 or later (see LICENSE of the repository).
*/
#include "dmgui_progress.h"

#include <algorithm>

namespace dmgui {

namespace {

// "key=value" at the start of s (from position pos); to_end: the value runs to the end of the line
bool take_field(const QString &s, int &pos, const QString &key, QString &value, bool to_end)
{
	const QString k = key + "=";
	if (s.mid(pos, k.size()) != k) return false;
	pos += k.size();
	if (to_end)
	{
		value = s.mid(pos);
		pos = s.size();
		return true;
	}
	int e = s.indexOf(' ', pos);
	if (e < 0) e = s.size();
	value = s.mid(pos, e - pos);
	pos = (e < s.size()) ? e + 1 : e;
	return true;
}

bool parse_u64(const QString &s, std::uint64_t &v)
{
	if (s.isEmpty()) return false;
	for (QChar c : s) if (!c.isDigit()) return false;
	bool ok = false;
	v = s.toULongLong(&ok);
	return ok;
}

} // namespace

bool parse_progress_line(const QString &line_in, progress_event &ev)
{
	ev = progress_event();
	QString line = line_in;
	if (line.endsWith('\r')) line.chop(1);
	if (!line.startsWith('@')) return false;
	int pos;
	if (line.startsWith("@progress "))
	{
		pos = 10;
		QString stage, done, total;
		if (!take_field(line, pos, "stage", stage, false) || !take_field(line, pos, "done", done, false) ||
			!take_field(line, pos, "total", total, false) || pos != line.size())
			return false;
		std::uint64_t d, t;
		if (stage.isEmpty() || !parse_u64(done, d) || !parse_u64(total, t)) return false;
		ev.kind = progress_event::PROGRESS_LINE;
		ev.stage = stage;
		ev.done = d;
		ev.total = t;
		return true;
	}
	if (line.startsWith("@result "))
	{
		pos = 8;
		QString kind, file;
		if (!take_field(line, pos, "kind", kind, false) || !take_field(line, pos, "file", file, true)) return false;
		if (kind.isEmpty()) return false;
		ev.kind = progress_event::RESULT_LINE;
		ev.result_kind = kind;
		ev.file = file;
		return true;
	}
	if (line.startsWith("@error "))
	{
		pos = 7;
		QString msg;
		if (!take_field(line, pos, "msg", msg, true)) return false;
		ev.kind = progress_event::ERROR_LINE;
		ev.msg = msg;
		return true;
	}
	if (line.startsWith("@done "))
	{
		pos = 6;
		QString status;
		if (!take_field(line, pos, "status", status, false) || pos != line.size() || status.isEmpty()) return false;
		ev.kind = progress_event::DONE_LINE;
		ev.status = status;
		return true;
	}
	return false;
}

const QStringList &progress_stages()
{
	static const QStringList s = { "load", "fft", "correlation", "azimuthal", "write" };
	return s;
}

QStringList expected_stages(bool execution_mode_fifo)
{
	if (execution_mode_fifo) return { "correlation", "azimuthal", "write" };
	return { "load", "correlation", "azimuthal", "write" };
}

QString run_status_text(run_status s)
{
	switch (s)
	{
	case run_status::NOT_STARTED: return "not started";
	case run_status::RUNNING: return "running";
	case run_status::OK: return "finished (ok)";
	case run_status::INVALID: return "invalid configuration";
	case run_status::RUNTIME_ERROR: return "runtime error";
	case run_status::STOPPED: return "stopped";
	case run_status::KILLED: return "killed";
	case run_status::FAILED_TO_START: return "failed to start";
	case run_status::UNKNOWN_EXIT: return "unexpected exit code";
	case run_status::CONNECTION_FAILED: return "connection failed";
	case run_status::CONNECTION_LOST: return "connection lost (the remote run goes on)";
	}
	return "";
}

run_status status_from_exit_code(int code)
{
	switch (code)
	{
	case 0: return run_status::OK;
	case 1: return run_status::INVALID;
	case 2: return run_status::RUNTIME_ERROR;
	case 3: return run_status::STOPPED;
	default: return run_status::UNKNOWN_EXIT;
	}
}

run_status final_status(int exit_code, bool normal_exit, const QString &done_status, bool killed, QString *note)
{
	if (note) note->clear();
	if (!normal_exit || killed)
	{
		if (note) *note = killed ? "killed after the stop timeout: .part / _partial.tmp files may be left in the output folder"
		                         : "ended by a signal: .part / _partial.tmp files may be left in the output folder";
		return run_status::KILLED;
	}
	const run_status s = status_from_exit_code(exit_code);
	static const char *expected[] = { "ok", "invalid", "error", "stopped" };
	if (note && exit_code >= 0 && exit_code <= 3)
	{
		if (done_status.isEmpty()) *note = "no @done line";
		else if (done_status != expected[exit_code])
			*note = "the @done line says \"" + done_status + "\", the exit code " + QString::number(exit_code);
	}
	if (note && s == run_status::UNKNOWN_EXIT) *note = "exit code " + QString::number(exit_code);
	return s;
}

//============================================================================================================
// run_progress

void run_progress::reset(const QStringList &stages)
{
	m_stages.clear();
	for (const QString &s : stages)
	{
		stage_state st;
		st.name = s;
		m_stages.push_back(st);
	}
	m_results.clear();
	m_errors.clear();
	m_done_status.clear();
	m_current.clear();
	m_malformed = 0;
}

bool run_progress::feed_line(const QString &line)
{
	progress_event ev;
	if (!parse_progress_line(line, ev))
	{
		if (line.startsWith('@')) ++m_malformed;
		return false;
	}
	feed(ev);
	return true;
}

void run_progress::feed(const progress_event &ev)
{
	switch (ev.kind)
	{
	case progress_event::PROGRESS_LINE:
	{
		auto it = std::find_if(m_stages.begin(), m_stages.end(), [&](const stage_state &s) { return s.name == ev.stage; });
		if (it == m_stages.end())
		{
			// a stage not expected for this path (e.g. fft): added, in the order of the protocol
			stage_state st;
			st.name = ev.stage;
			const int rank = progress_stages().indexOf(ev.stage);
			int k = 0;
			while (k < m_stages.size() && rank >= 0 && progress_stages().indexOf(m_stages[k].name) >= 0 &&
				progress_stages().indexOf(m_stages[k].name) < rank) ++k;
			if (rank < 0) k = m_stages.size();
			m_stages.insert(k, st);
			it = m_stages.begin() + k;
		}
		// done never decreases within a stage (protocol); keep the largest seen
		it->seen = true;
		it->total = ev.total;
		it->done = std::max(it->done, std::min(ev.done, ev.total));
		m_current = ev.stage;
		break;
	}
	case progress_event::RESULT_LINE:
		m_results.push_back(qMakePair(ev.result_kind, ev.file));
		break;
	case progress_event::ERROR_LINE:
		m_errors.push_back(ev.msg);
		break;
	case progress_event::DONE_LINE:
		m_done_status = ev.status;
		break;
	default:
		break;
	}
}

const run_progress::stage_state *run_progress::stage(const QString &name) const
{
	for (const stage_state &s : m_stages) if (s.name == name) return &s;
	return nullptr;
}

double run_progress::overall() const
{
	if (m_done_status == "ok") return 1.0;
	if (m_stages.isEmpty()) return 0.0;
	double sum = 0.0;
	int n = 0;
	for (const stage_state &s : m_stages)
	{
		// a stage the path does not use (fft) counts only when it appears
		if (s.name == "fft" && !s.seen) continue;
		sum += s.seen ? s.fraction() : 0.0;
		++n;
	}
	return n ? std::min(1.0, sum / n) : 0.0;
}

} // namespace dmgui
