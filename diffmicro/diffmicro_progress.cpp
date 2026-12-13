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
#include <csignal>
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

std::atomic<bool> s_progress(false);
std::mutex s_mutex; // one '@' line at a time, and the stage table

struct stage_state
{
	bool started = false;
	bool finished = false;
	std::uint64_t last_done = 0;
};
std::map<std::string, stage_state> s_stages;
std::chrono::steady_clock::time_point s_last_line;
const std::chrono::milliseconds s_min_interval(50); // at most ~20 progress lines per second

volatile std::sig_atomic_t s_stop = 0;
std::atomic_flag s_exiting = ATOMIC_FLAG_INIT;

// one '@' line; std::endl flushes. The caller holds s_mutex.
void write_line(const std::string& line)
{
	std::cout << line << std::endl;
}

std::string one_line(const std::string& msg)
{
	std::string s(msg);
	for (char& c : s) if (('\n' == c) || ('\r' == c)) c = ' ';
	return s;
}

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD type)
{
	if ((CTRL_C_EVENT != type) && (CTRL_BREAK_EVENT != type)) return FALSE;
	if (0 != s_stop) return FALSE; // second request: default action (terminate)
	s_stop = 1;
	return TRUE;
}
#else
extern "C" void stop_signal_handler(int sig)
{
	if (0 != s_stop)
	{
		// second request: terminate at once (default action of the signal)
		std::signal(sig, SIG_DFL);
		std::raise(sig);
		return;
	}
	s_stop = 1;
}
#endif

// Files of this run (see OUTPUT FILES in diffmicro_progress.h). s_files_mutex is taken by run_exit and never released,
// so that no file can be created after the cleanup.
struct output_entry
{
	std::string kind;  // @result kind
	std::string final_name;
	std::string temp_name;
};
std::mutex s_files_mutex;
std::vector<output_entry> s_outputs;   // registered outputs not yet renamed
std::vector<std::string> s_temps;      // temporary working files (_partial.tmp) still present
size_t s_committed = 0;                // outputs renamed to their final names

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

// the caller holds s_files_mutex
size_t remove_run_files()
{
	size_t n = 0;
	for (const output_entry& e : s_outputs)
		if (0 == std::remove(e.temp_name.c_str())) ++n;
	for (const std::string& t : s_temps)
		if (0 == std::remove(t.c_str())) ++n;
	s_outputs.clear();
	s_temps.clear();
	return n;
}

} // namespace

void progress_enable(bool flg) { s_progress = flg; }
bool progress_enabled() { return s_progress; }

void progress_update(const char* stage, std::uint64_t done, std::uint64_t total)
{
	if (false == s_progress) return;
	std::lock_guard<std::mutex> lock(s_mutex);
	stage_state& st = s_stages[stage];
	if (true == st.finished) return;
	if (done > total) done = total;
	if ((true == st.started) && (done < st.last_done)) return; // never backwards
	const bool first = (false == st.started);
	const bool last = (done == total);
	const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
	if ((false == first) && (false == last) && (now - s_last_line < s_min_interval)) return;
	st.started = true;
	st.finished = last;
	st.last_done = done;
	s_last_line = now;
	write_line(std::string("@progress stage=") + stage + " done=" + std::to_string(done) + " total=" + std::to_string(total));
}

void progress_finish(const char* stage, std::uint64_t total)
{
	progress_update(stage, total, total);
}

void progress_result(const char* kind, const std::string& file)
{
	if (false == s_progress) return;
	std::lock_guard<std::mutex> lock(s_mutex);
	write_line(std::string("@result kind=") + kind + " file=" + one_line(file));
}

void progress_error(const std::string& msg)
{
	if (false == s_progress) return;
	std::lock_guard<std::mutex> lock(s_mutex);
	write_line("@error msg=" + one_line(msg));
}

void progress_done(const char* status)
{
	if (false == s_progress) return;
	std::lock_guard<std::mutex> lock(s_mutex);
	write_line(std::string("@done status=") + status);
}

void stop_handlers_install()
{
#ifdef _WIN32
	SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
	struct sigaction sa;
	sa.sa_handler = stop_signal_handler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = SA_RESTART;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
#endif
}

bool stop_requested() { return 0 != s_stop; }

std::string output_temp_name(const std::string& final_name) { return final_name + ".part"; }

FILE* output_open(const char* kind, const std::string& final_name, const char* mode)
{
	const std::string temp_name = output_temp_name(final_name);
	std::lock_guard<std::mutex> lock(s_files_mutex);
	FILE* f = std::fopen(temp_name.c_str(), mode);
	if (NULL == f) return NULL;
	bool flg_known = false;
	for (const output_entry& e : s_outputs)
		if (e.final_name == final_name) { flg_known = true; break; }
	if (false == flg_known)
	{
		output_entry e;
		e.kind = kind;
		e.final_name = final_name;
		e.temp_name = temp_name;
		s_outputs.push_back(e);
	}
	return f;
}

bool output_write_text(const char* kind, const std::string& final_name, const std::string& text)
{
	FILE* f = output_open(kind, final_name, "w");
	if (NULL == f)
	{
		std::cerr << "error attempting to write : " << output_temp_name(final_name) << std::endl;
		return false;
	}
	bool flg_ok = (text.size() == std::fwrite(text.data(), 1, text.size(), f));
	flg_ok = (0 == std::fclose(f)) && flg_ok;
	if (false == flg_ok) std::cerr << "error writing : " << output_temp_name(final_name) << std::endl;
	return flg_ok;
}

FILE* temp_open(const std::string& name, const char* mode)
{
	std::lock_guard<std::mutex> lock(s_files_mutex);
	FILE* f = std::fopen(name.c_str(), mode);
	if (NULL == f) return NULL;
	bool flg_known = false;
	for (const std::string& t : s_temps)
		if (t == name) { flg_known = true; break; }
	if (false == flg_known) s_temps.push_back(name);
	return f;
}

void temp_remove(const std::string& name)
{
	std::lock_guard<std::mutex> lock(s_files_mutex);
	std::remove(name.c_str());
	for (size_t i = 0; i < s_temps.size(); ++i)
		if (s_temps[i] == name) { s_temps.erase(s_temps.begin() + i); break; }
}

void outputs_commit()
{
	std::string fail_msg;
	{
		std::lock_guard<std::mutex> lock(s_files_mutex);
		// the log last: its presence with the new content marks a complete run
		std::vector<output_entry> order;
		for (const output_entry& e : s_outputs) if ("log" != e.kind) order.push_back(e);
		for (const output_entry& e : s_outputs) if ("log" == e.kind) order.push_back(e);
		std::vector<std::string> done;
		for (const output_entry& e : order)
		{
			if (false == rename_replace(e.temp_name, e.final_name))
			{
				const std::string why = last_error_text();
				std::cerr << "error : cannot rename " << e.temp_name << " to " << e.final_name << " (" << why << ")" << std::endl;
				std::cerr << "files that hold the results of this run (" << done.size() << " of " << order.size() << "):" << std::endl;
				for (const std::string& d : done) std::cerr << "  " << d << std::endl;
				fail_msg = "renaming " + e.temp_name + " to " + e.final_name + " failed (" + why + ") : " +
					std::to_string(done.size()) + " of " + std::to_string(order.size()) +
					" output files hold the results of this run (listed above, and the @result lines), the others keep"
					" their previous content";
				break;
			}
			done.push_back(e.final_name);
			++s_committed;
			for (size_t i = 0; i < s_outputs.size(); ++i)
				if (s_outputs[i].final_name == e.final_name) { s_outputs.erase(s_outputs.begin() + i); break; }
			progress_result(e.kind.c_str(), e.final_name);
		}
		if (0 == fail_msg.size())
		{
			for (const std::string& t : s_temps) std::remove(t.c_str());
			s_temps.clear();
		}
	}
	if (0 < fail_msg.size()) run_fail(fail_msg);
}

void run_checkpoint()
{
	if (0 != s_stop) run_exit(DIFFMICRO_EXIT_STOPPED, "stopped by the user");
}

void run_exit(int code, const std::string& msg)
{
	// one thread ends the program; any other one that gets here waits for the exit
	if (true == s_exiting.test_and_set())
		while (true) std::this_thread::sleep_for(std::chrono::seconds(1));

	if (0 < msg.size()) std::cerr << msg << std::endl;
	// from here on no file can be created (s_files_mutex is never released)
	s_files_mutex.lock();
	if ((DIFFMICRO_EXIT_RUNTIME == code) || (DIFFMICRO_EXIT_STOPPED == code))
	{
		if ((0 < remove_run_files()) && (0 == s_committed))
			std::cerr << "the temporary files of this run have been removed; earlier results in the output folder are unchanged" << std::endl;
		else if (0 < s_committed)
			std::cerr << "the remaining temporary files of this run have been removed" << std::endl;
	}
	if (0 < msg.size()) progress_error(msg);
	switch (code)
	{
	case DIFFMICRO_EXIT_OK:      progress_done("ok"); break;
	case DIFFMICRO_EXIT_INVALID: progress_done("invalid"); break;
	case DIFFMICRO_EXIT_STOPPED: progress_done("stopped"); break;
	default:                     progress_done("error"); break;
	}
	std::cout.flush();
	std::cerr.flush();
	std::fflush(stdout);
	std::fflush(stderr);
	// no destructors / atexit handlers: other threads (image decoding, FFTW, GPU streams) may still be running.
	// The operating system releases memory, files and the GPU context.
	std::_Exit(code);
}

void run_fail(const std::string& msg)
{
	run_exit(DIFFMICRO_EXIT_RUNTIME, "error : " + msg);
}
