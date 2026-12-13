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

// Library API of the computation (diffmicro_engine.h).

#include "stdafx.h"
#include "diffmicro_engine.h"
#include "diffmicro_run.h"
#include "format/dmf_config.h"

#include <iostream>
#include <mutex>
#include <ostream>
#include <streambuf>

namespace {

/*!One run at a time per process (CUDA device selection and memory sizing, FFTW planner: diffmicro_engine.h).*/
std::mutex g_run_lock;

/*!Stream buffer that cuts the text into lines and hands each complete line to a function. Thread safe (the decoding
threads of a run write error messages too). A line still incomplete at the end is delivered by flush_partial().*/
class line_buffer : public std::streambuf
{
public:
	explicit line_buffer(std::function<void(const std::string &)> sink) : m_sink(std::move(sink)) {}
	void flush_partial()
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (!m_line.empty()) emit();
	}

protected:
	int overflow(int c) override
	{
		if (traits_type::eof() == c) return traits_type::not_eof(c);
		std::lock_guard<std::mutex> lock(m_mutex);
		put((char)(c));
		return c;
	}
	std::streamsize xsputn(const char *s, std::streamsize n) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		for (std::streamsize i = 0; i < n; ++i) put(s[i]);
		return n;
	}

private:
	void put(char c)
	{
		if ('\n' == c) emit();
		else m_line.push_back(c);
	}
	void emit()
	{
		std::string line;
		line.swap(m_line);
		if (!line.empty() && ('\r' == line[line.size() - 1])) line.resize(line.size() - 1);
		if (m_sink) m_sink(line);
	}
	std::mutex m_mutex;
	std::string m_line;
	std::function<void(const std::string &)> m_sink;
};

/*!Takes the process-wide run lock, or reports that another run is in progress.*/
class run_lock
{
public:
	run_lock() : m_lock(g_run_lock, std::try_to_lock) {}
	bool owns() const { return m_lock.owns_lock(); }
private:
	std::unique_lock<std::mutex> m_lock;
};

const char *const k_busy = "another diffmicro run is in progress in this process (one run at a time)";

} // namespace

namespace dm {

struct engine::impl
{
	diffmicro_user_interface ui;
	bool configured = false;
	std::vector<std::string> errors;
	run_callbacks cb;
	run_options opt;
	std::atomic<bool> stop{ false };

	// text output through cb.text (used when opt.out / opt.err are not set)
	line_buffer out_buf{ [this](const std::string &l) { if (cb.text) cb.text(l, false); } };
	line_buffer err_buf{ [this](const std::string &l) { if (cb.text) cb.text(l, true); } };
	std::ostream out_stream{ &out_buf };
	std::ostream err_stream{ &err_buf };

	std::ostream &out() { return (nullptr != opt.out) ? *opt.out : out_stream; }
	std::ostream &err() { return (nullptr != opt.err) ? *opt.err : err_stream; }
	void flush_text()
	{
		out().flush();
		err().flush();
		out_buf.flush_partial();
		err_buf.flush_partial();
	}

	bool configure_with(const dmf::config_document &doc, const field_overrides &overrides)
	{
		ui = diffmicro_user_interface();
		ui.msg_out = &out();
		ui.msg_err = &err();
		ui.cfg_overrides = overrides;
		stop = false;
		configured = ui.load_document(doc);
		errors = ui.load_errors;
		flush_text();
		return configured;
	}
};

engine::engine() : m(new impl) {}
engine::~engine() {}

bool engine::configure_file(const std::string &path, const field_overrides &overrides)
{
	dmf::config_document doc;
	std::vector<dmf::message> msgs;
	if (false == doc.read_file(path, msgs))
	{
		m->ui = diffmicro_user_interface();
		m->configured = false;
		m->errors.clear();
		for (const dmf::message &msg : msgs)
		{
			m->err() << dmf::message_text(msg) << std::endl;
			if (dmf::severity::error == msg.level) m->errors.push_back(msg.text);
		}
		m->flush_text();
		return false;
	}
	return m->configure_with(doc, overrides);
}

bool engine::configure_document(const dmf::config_document &doc, const field_overrides &overrides)
{
	return m->configure_with(doc, overrides);
}

bool engine::configure(const dmf::user_config &cfg)
{
	return m->configure_with(dmf::config_document::from_config(cfg, "configuration"), field_overrides());
}

bool engine::check()
{
	if (false == m->configured) return false;
	print_check_summary(m->ui, m->opt.graph_backend, m->out(), m->err());
	m->flush_text();
	return true;
}

bool engine::configured() const { return m->configured; }
const std::vector<std::string> &engine::errors() const { return m->errors; }
void engine::set_callbacks(const run_callbacks &cb) { m->cb = cb; }
void engine::set_options(const run_options &opt) { m->opt = opt; }
void engine::request_stop() { m->stop = true; }
bool engine::stop_requested() const { return m->stop.load(); }

int engine::run()
{
	int code;
	{
		// the state of this run: created here, destroyed (everything released) when the run returns
		dm_context ctx;
		ctx.rc.out = &m->out();
		ctx.rc.err = &m->err();
		ctx.rc.progress_lines = m->opt.progress_lines;
		ctx.rc.stop_flag = &m->stop;
		ctx.rc.stop_flag_2 = m->opt.stop_flag;
		ctx.rc.on_progress = m->cb.progress;
		ctx.rc.on_result = m->cb.result;
		ctx.rc.on_error = m->cb.error;
		ctx.rc.on_done = m->cb.done;
		ctx.display_backend = m->opt.graph_backend;
		ctx.live = m->opt.live;
		ctx.live_settings = m->opt.live_rate;
		if (false == m->configured)
		{
			for (const std::string &e : m->errors) progress_error(ctx.rc, e);
			code = run_end_cleanup(ctx.rc, DIFFMICRO_EXIT_INVALID, "error : no valid configuration : nothing done");
		}
		else
		{
			ctx.ui = m->ui;
			code = run(ctx);
		}
	}
	m->flush_text();
	return code;
}

int engine::run(dm_context &ctx)
{
	run_lock lock;
	if (false == lock.owns()) return run_end_cleanup(ctx.rc, DIFFMICRO_EXIT_RUNTIME, std::string("error : ") + k_busy);
	return diffmicro_run(ctx);
}

} // namespace dm
