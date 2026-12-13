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
std::atomic<bool> s_cleanup_armed(false);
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

void remove_outputs()
{
	// the names are fixed by the configuration (diffmicro_user_interface::load)
	const diffmicro_user_interface& u = useri;
	const INDEX n = (INDEX)(u.file_list.size());
	for (INDEX i = 0; i <= n; ++i)
	{
		std::remove(partial_lutpw_filename(i).c_str());
		if (true == u.flg_write_power_spectra)
			std::remove((u.power_spectra_filename + convert_to_string(i) + ".mat").c_str());
	}
	if (true == u.flg_write_azimuthal_avg) std::remove(u.azimuthal_avg_filename.c_str());
	if (true == u.flg_write_images_avg) std::remove(u.images_avg_filename.c_str());
	std::remove(u.time_sequence_filename.c_str());
	std::remove(u.log_filename.c_str());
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

void run_arm_cleanup() { s_cleanup_armed = true; }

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
	if (((DIFFMICRO_EXIT_RUNTIME == code) || (DIFFMICRO_EXIT_STOPPED == code)) && (true == s_cleanup_armed))
	{
		remove_outputs();
		std::cerr << "the output files of this run have been removed" << std::endl;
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
