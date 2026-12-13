/*
This file is part of diffmicro.

    Diffmicro is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Diffmicro is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Diffmicro.  If not, see <https://www.gnu.org/licenses/>.
*/

// Run control: progress lines, exit codes, stop request. The protocol is described in diffmicro_progress.h.

#include "stdafx.h"
#include "diffmicro_progress.h"
#include "diffmicro_io.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <cerrno>
#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef DIFFMICRO_HAVE_VERSION_HEADER
#include "diffmicro_version_git.h" // generated at build time by cmake/diffmicro_version.cmake
#endif
#ifndef DIFFMICRO_GIT_DESCRIBE
#define DIFFMICRO_GIT_DESCRIBE ""
#endif
#define DIFFMICRO_VERSION_BASE "diffmicro (no version information: built without git)"

const char* diffmicro_version()
{
	static const std::string v = (0 < std::string(DIFFMICRO_GIT_DESCRIBE).size()) ?
		(std::string("diffmicro ") + DIFFMICRO_GIT_DESCRIBE) : std::string(DIFFMICRO_VERSION_BASE);
	return v.c_str();
}

namespace {

const std::chrono::milliseconds s_min_interval(50); // at most ~20 progress lines per second

// one '@' line; std::endl flushes. The caller holds rc.mutex.
void write_line(run_control &rc, const std::string& line)
{
	if (rc.progress_lines) (*rc.out) << line << std::endl;
}

std::string one_line(const std::string& msg)
{
	std::string s(msg);
	for (char& c : s) if (('\n' == c) || ('\r' == c)) c = ' ';
	return s;
}

bool rename_replace(const std::string& from, const std::string& to)
{
#ifdef _WIN32
	return 0 != MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
	return 0 == std::rename(from.c_str(), to.c_str());
#endif
}

std::string last_error_text()
{
#ifdef _WIN32
	return "Windows error " + std::to_string((unsigned long)(GetLastError()));
#else
	return std::strerror(errno);
#endif
}

// the caller holds rc.files_mutex
size_t remove_run_files(run_control &rc)
{
	size_t n = 0;
	for (const run_control::output_entry& e : rc.outputs)
		if (0 == std::remove(e.temp_name.c_str())) ++n;
	for (const std::string& t : rc.temps)
		if (0 == std::remove(t.c_str())) ++n;
	rc.outputs.clear();
	rc.temps.clear();
	return n;
}

} // namespace

void progress_update(run_control &rc, const char* stage, std::uint64_t done, std::uint64_t total)
{
	if ((false == rc.progress_lines) && (!rc.on_progress)) return;
	std::lock_guard<std::mutex> lock(rc.mutex);
	run_control::stage_state& st = rc.stages[stage];
	if (true == st.finished) return;
	if (done > total) done = total;
	if ((true == st.started) && (done < st.last_done)) return; // never backwards
	const bool first = (false == st.started);
	const bool last = (done == total);
	const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
	if ((false == first) && (false == last) && (now - rc.last_line < s_min_interval)) return;
	st.started = true;
	st.finished = last;
	st.last_done = done;
	rc.last_line = now;
	write_line(rc, std::string("@progress stage=") + stage + " done=" + std::to_string(done) + " total=" + std::to_string(total));
	if (rc.on_progress) rc.on_progress(stage, done, total);
}

void progress_finish(run_control &rc, const char* stage, std::uint64_t total)
{
	progress_update(rc, stage, total, total);
}

void progress_result(run_control &rc, const char* kind, const std::string& file)
{
	std::lock_guard<std::mutex> lock(rc.mutex);
	write_line(rc, std::string("@result kind=") + kind + " file=" + one_line(file));
	if (rc.on_result) rc.on_result(kind, file);
}

void progress_error(run_control &rc, const std::string& msg)
{
	std::lock_guard<std::mutex> lock(rc.mutex);
	write_line(rc, "@error msg=" + one_line(msg));
	if (rc.on_error) rc.on_error(msg);
}

void progress_done(run_control &rc, const char* status)
{
	std::lock_guard<std::mutex> lock(rc.mutex);
	write_line(rc, std::string("@done status=") + status);
	if (rc.on_done) rc.on_done(status);
}

bool stop_requested(const run_control &rc)
{
	return ((nullptr != rc.stop_flag) && rc.stop_flag->load()) || ((nullptr != rc.stop_flag_2) && rc.stop_flag_2->load());
}

std::string output_temp_name(const std::string& final_name) { return final_name + ".part"; }

FILE* output_open(run_control &rc, const char* kind, const std::string& final_name, const char* mode)
{
	const std::string temp_name = output_temp_name(final_name);
	std::lock_guard<std::mutex> lock(rc.files_mutex);
	if (true == rc.closed) return NULL;
	FILE* f = std::fopen(temp_name.c_str(), mode);
	if (NULL == f) return NULL;
	bool flg_known = false;
	for (const run_control::output_entry& e : rc.outputs)
		if (e.final_name == final_name) { flg_known = true; break; }
	if (false == flg_known)
	{
		run_control::output_entry e;
		e.kind = kind;
		e.final_name = final_name;
		e.temp_name = temp_name;
		rc.outputs.push_back(e);
	}
	return f;
}

bool output_write_text(run_control &rc, const char* kind, const std::string& final_name, const std::string& text)
{
	FILE* f = output_open(rc, kind, final_name, "w");
	if (NULL == f)
	{
		(*rc.err) << "error attempting to write : " << output_temp_name(final_name) << std::endl;
		return false;
	}
	bool flg_ok = (text.size() == std::fwrite(text.data(), 1, text.size(), f));
	flg_ok = (0 == std::fclose(f)) && flg_ok;
	if (false == flg_ok) (*rc.err) << "error writing : " << output_temp_name(final_name) << std::endl;
	return flg_ok;
}

FILE* temp_open(run_control &rc, const std::string& name, const char* mode)
{
	std::lock_guard<std::mutex> lock(rc.files_mutex);
	if (true == rc.closed) return NULL;
	FILE* f = std::fopen(name.c_str(), mode);
	if (NULL == f) return NULL;
	bool flg_known = false;
	for (const std::string& t : rc.temps)
		if (t == name) { flg_known = true; break; }
	if (false == flg_known) rc.temps.push_back(name);
	return f;
}

void temp_remove(run_control &rc, const std::string& name)
{
	std::lock_guard<std::mutex> lock(rc.files_mutex);
	std::remove(name.c_str());
	for (size_t i = 0; i < rc.temps.size(); ++i)
		if (rc.temps[i] == name) { rc.temps.erase(rc.temps.begin() + i); break; }
}

void outputs_commit(run_control &rc)
{
	std::string fail_msg;
	{
		std::lock_guard<std::mutex> lock(rc.files_mutex);
		// the log last: its presence with the new content marks a complete run
		std::vector<run_control::output_entry> order;
		for (const run_control::output_entry& e : rc.outputs) if ("log" != e.kind) order.push_back(e);
		for (const run_control::output_entry& e : rc.outputs) if ("log" == e.kind) order.push_back(e);
		std::vector<std::string> done;
		for (const run_control::output_entry& e : order)
		{
			if (false == rename_replace(e.temp_name, e.final_name))
			{
				const std::string why = last_error_text();
				(*rc.err) << "error : cannot rename " << e.temp_name << " to " << e.final_name << " (" << why << ")" << std::endl;
				(*rc.err) << "files that hold the results of this run (" << done.size() << " of " << order.size() << "):" << std::endl;
				for (const std::string& d : done) (*rc.err) << "  " << d << std::endl;
				fail_msg = "renaming " + e.temp_name + " to " + e.final_name + " failed (" + why + ") : " +
					std::to_string(done.size()) + " of " + std::to_string(order.size()) +
					" output files hold the results of this run (listed above, and the @result lines), the others keep"
					" their previous content";
				break;
			}
			done.push_back(e.final_name);
			++rc.committed;
			for (size_t i = 0; i < rc.outputs.size(); ++i)
				if (rc.outputs[i].final_name == e.final_name) { rc.outputs.erase(rc.outputs.begin() + i); break; }
			progress_result(rc, e.kind.c_str(), e.final_name);
		}
		if (0 == fail_msg.size())
		{
			for (const std::string& t : rc.temps) std::remove(t.c_str());
			rc.temps.clear();
		}
	}
	if (0 < fail_msg.size()) run_fail(fail_msg);
}

void run_checkpoint(run_control &rc)
{
	if (stop_requested(rc)) run_exit(DIFFMICRO_EXIT_STOPPED, "stopped by the user");
}

void run_exit(int code, const std::string& msg)
{
	throw run_end{ code, msg };
}

void run_fail(const std::string& msg)
{
	run_exit(DIFFMICRO_EXIT_RUNTIME, "error : " + msg);
}

int run_end_cleanup(run_control &rc, int code, const std::string& msg)
{
	if (0 < msg.size()) (*rc.err) << msg << std::endl;
	{
		// from here on no file of the run can be created
		std::lock_guard<std::mutex> lock(rc.files_mutex);
		rc.closed = true;
		if ((DIFFMICRO_EXIT_RUNTIME == code) || (DIFFMICRO_EXIT_STOPPED == code))
		{
			if ((0 < remove_run_files(rc)) && (0 == rc.committed))
				(*rc.err) << "the temporary files of this run have been removed; earlier results in the output folder are unchanged" << std::endl;
			else if (0 < rc.committed)
				(*rc.err) << "the remaining temporary files of this run have been removed" << std::endl;
		}
	}
	if (0 < msg.size()) progress_error(rc, msg);
	switch (code)
	{
	case DIFFMICRO_EXIT_OK:      progress_done(rc, "ok"); break;
	case DIFFMICRO_EXIT_INVALID: progress_done(rc, "invalid"); break;
	case DIFFMICRO_EXIT_STOPPED: progress_done(rc, "stopped"); break;
	default:                     progress_done(rc, "error"); break;
	}
	rc.out->flush();
	rc.err->flush();
	std::fflush(stdout);
	std::fflush(stderr);
	return code;
}
