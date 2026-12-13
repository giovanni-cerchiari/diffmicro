/*
This file is part of diffmicro (GNU GPL v3 or later, see LICENSE of the repository).

Tests of the library API of the computation (diffmicro_engine.h), without the command-line program:
  repeat   several runs in one process (the 5 paths, different configurations one after the other, then the first one
           again): every output file (log excepted) byte-identical to the reference outputs of the command-line program
           (testdata/conv_after/<case>), and the repeated run identical to the first one
  live     live views on the 5 paths (+ the GPU pipeline without spectrum files): every hook called, the last azimuthal
           average / spectrum / image means equal to the output files
  stop     engine::request_stop during the correlation (FIFO CPU), the loading (time correlation CPU) and the GPU pipeline:
           exit code 3, @done stopped, the output folder (filled with an earlier complete run) unchanged, nothing left
  busy     a second run while one is running in the same process: refused (exit code 2), the first one unaffected
  invalid  invalid configuration: configure fails with the messages of the format library, run() returns 1, nothing written
usage: test_engine <work folder> <testdata folder> <group>...
GPU cases are skipped without a CUDA device.
*/

#include "diffmicro_engine.h"
#include "format/dmf_config.h"
#include "format/dmf_outputs.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string g_work, g_data;
static int g_failures = 0;
static bool g_gpu = false;

#define CHECK(cond, what) do { if (!(cond)) { ++g_failures; std::cerr << "FAIL " << __LINE__ << ": " << what << std::endl; } } while (0)

static std::string read_all(const std::string &path)
{
	std::ifstream f(path, std::ios::binary);
	std::ostringstream s;
	s << f.rdbuf();
	return s.str();
}

/*!files of a folder (name -> content), the log excluded*/
static std::map<std::string, std::string> folder_content(const std::string &dir, bool with_log = false)
{
	std::map<std::string, std::string> m;
	if (!fs::exists(dir)) return m;
	for (const auto &e : fs::directory_iterator(dir))
	{
		const std::string n = e.path().filename().string();
		if (!with_log && (n.size() > 8) && (n.substr(n.size() - 8) == "_log.txt")) continue;
		m[n] = read_all(e.path().string());
	}
	return m;
}

/*!a configuration of testdata (cfg_<name>.txt) writing into out (created empty)*/
static std::string make_config(const std::string &name, const std::string &out, const std::string &tag)
{
	fs::remove_all(out);
	fs::create_directories(out);
	std::istringstream in(read_all(g_data + "/cfg_" + name + ".txt"));
	std::ostringstream cfg;
	std::string line;
	while (std::getline(in, line))
	{
		if (0 == line.compare(0, 11, "path_output")) line = "path_output\t" + out + "/";
		cfg << line << "\n";
	}
	const std::string path = g_work + "/" + tag + ".txt";
	std::ofstream(path) << cfg.str();
	return path;
}

static bool is_gpu_case(const std::string &c) { return std::string::npos != c.find("gpu"); }

/*!runs case c (testdata cfg_<c>.txt) with an engine; legacy: original GPU time correlation*/
struct run_record
{
	int code = -1;
	std::vector<std::string> out_lines, err_lines;
	std::string done;
	std::map<std::string, int> stage_last;
};

static void set_legacy(bool on)
{
#ifdef _WIN32
	_putenv_s("DIFFMICRO_LEGACY_TIMECORR", on ? "1" : "0");
#else
	if (on) setenv("DIFFMICRO_LEGACY_TIMECORR", "1", 1); else unsetenv("DIFFMICRO_LEGACY_TIMECORR");
#endif
}

static int run_engine(dm::engine &e, run_record &rec, dm::live_observer *live = nullptr,
	std::function<void(const std::string &, std::uint64_t, std::uint64_t)> on_progress = nullptr)
{
	std::mutex mu;
	dm::run_callbacks cb;
	cb.text = [&](const std::string &l, bool is_err) { std::lock_guard<std::mutex> g(mu); (is_err ? rec.err_lines : rec.out_lines).push_back(l); };
	cb.done = [&](const std::string &s) { rec.done = s; };
	cb.progress = [&](const std::string &st, std::uint64_t d, std::uint64_t t) {
		rec.stage_last[st] = (int)(t ? (100 * d) / t : 100);
		if (on_progress) on_progress(st, d, t);
	};
	e.set_callbacks(cb);
	dm::run_options opt;
	opt.progress_lines = true;
	opt.live = live;
	e.set_options(opt);
	rec.code = e.run();
	// the callbacks refer to locals of this function: the engine must not keep them (configure* writes text too)
	e.set_callbacks(dm::run_callbacks());
	return rec.code;
}

static std::string case_cfg_name(const std::string &c) { return (c == "tc_gpu_legacy") ? "tc_gpu_legacy" : c; }

//------------------------------------------------------------------------------------------------
// repeat

static void test_repeat()
{
	// different configurations one after the other in one process, the first one again at the end; one of them through
	// configure(dmf::user_config)
	std::vector<std::string> cases = { "tc_cpu", "fifo_gpu", "tc_gpu", "tc_gpu_legacy", "fifo_cpu", "tc_cpu" };
	if (const char *only = std::getenv("ENGINE_TEST_REPEAT_CASES"))
	{
		// (debugging) another sequence, e.g. "fifo_cpu,fifo_cpu"
		cases.clear();
		std::istringstream in(only);
		std::string c;
		while (std::getline(in, c, ',')) cases.push_back(c);
	}
	std::map<std::string, std::map<std::string, std::string>> first;
	int k = 0;
	for (const std::string &c : cases)
	{
		++k;
		if (is_gpu_case(c) && !g_gpu) { std::cout << "SKIPPED (no CUDA device): " << c << std::endl; continue; }
		const std::string out = g_work + "/repeat/" + std::to_string(k) + "_" + c;
		const std::string cfg = make_config(case_cfg_name(c), out, "repeat_" + std::to_string(k));
		set_legacy(c == "tc_gpu_legacy");
		dm::engine e;
		bool ok;
		if (c == "fifo_gpu")
		{
			dmf::config_document doc;
			std::vector<dmf::message> msgs;
			doc.read_file(cfg, msgs);
			const dmf::validation_result r = dmf::validate_config(dmf::parse_fields(doc, msgs));
			ok = r.ok && e.configure(r.values);
		}
		else ok = e.configure_file(cfg);
		CHECK(ok, c << ": configure");
		run_record rec;
		const auto t0 = std::chrono::steady_clock::now();
		run_engine(e, rec);
		set_legacy(false);
		const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		CHECK(0 == rec.code, c << ": exit code " << rec.code);
		CHECK("ok" == rec.done, c << ": done " << rec.done);
		CHECK(!rec.out_lines.empty() && rec.out_lines.back() == "@done status=ok", c << ": last text line");
		const auto ref = folder_content(g_data + "/conv_after/" + (c == "tc_gpu_legacy" ? std::string("tc_gpu_legacy") : c));
		const auto got = folder_content(out);
		int diff = 0;
		for (const auto &kv : ref) if (!got.count(kv.first) || got.at(kv.first) != kv.second) ++diff;
		CHECK(ref.size() == got.size(), c << ": " << got.size() << " files, reference " << ref.size());
		CHECK(0 == diff, c << ": " << diff << " files differ from the reference");
		bool part = false;
		for (const auto &kv : folder_content(out, true)) if (kv.first.find(".part") != std::string::npos || kv.first.find("_partial.tmp") != std::string::npos) part = true;
		CHECK(!part, c << ": temporary files left");
		if (first.count(c)) CHECK(first[c] == got, c << ": repeated run differs from the first one");
		else first[c] = got;
		std::cout << "repeat " << k << " " << c << ": rc " << rec.code << ", " << got.size() << " files, " << (ref.size() - (size_t)diff)
			<< " identical to the reference, " << dt << " s" << std::endl;
	}
}

//------------------------------------------------------------------------------------------------
// live

struct recorder : dm::live_observer
{
	std::map<std::string, int> calls;
	std::uint64_t dimx = 0, dimy = 0, nimages = 0, dimr = 0, nlut = 0;
	bool fifo = false;
	std::vector<unsigned int> lut;
	std::uint64_t last_image = 0, image_sum = 0;
	std::uint64_t last_azh_lag = 0, last_pw_lag = 0;
	std::vector<double> last_azh, last_pw, means;
	std::vector<unsigned int> counter;
	std::vector<unsigned char> exec_map;
	std::vector<std::chrono::steady_clock::time_point> azh_times;

	void geometry(std::uint64_t x, std::uint64_t y, std::uint64_t n, std::uint64_t r, bool f, std::uint64_t nl, const unsigned int *l) override
	{
		++calls["geometry"]; dimx = x; dimy = y; nimages = n; dimr = r; fifo = f; nlut = nl; lut.assign(l, l + nl);
	}
	void image(std::uint64_t index, const std::uint16_t *px) override
	{
		++calls["image"]; last_image = index;
		image_sum = 0;
		for (std::uint64_t i = 0; i < dimx * dimy; ++i) image_sum += px[i];
	}
	void execution_map(std::uint64_t n, const unsigned char *m) override { ++calls["execution_map"]; exec_map.assign(m, m + n * n); }
	void power_spectrum(std::uint64_t lag, const double *pw) override { ++calls["power_spectrum"]; last_pw_lag = lag; last_pw.assign(pw, pw + nlut); }
	void azimuthal_average(std::uint64_t lag, const double *azh, std::uint64_t) override
	{
		++calls["azimuthal_average"]; last_azh_lag = lag; last_azh.assign(azh, azh + dimr);
		azh_times.push_back(std::chrono::steady_clock::now());
	}
	void average_counter(std::uint64_t n, const unsigned int *c) override { ++calls["average_counter"]; counter.assign(c, c + n); }
	void image_means(std::uint64_t n, const double *m) override { ++calls["image_means"]; means.assign(m, m + n); }
};

static void test_live()
{
	struct live_case { std::string name, cfg; dm::field_overrides ov; };
	const std::vector<live_case> cases = {
		{ "tc_cpu", "tc_cpu", {} }, { "fifo_cpu", "fifo_cpu", {} }, { "fifo_gpu", "fifo_gpu", {} }, { "tc_gpu", "tc_gpu", {} },
		{ "tc_gpu_legacy", "tc_gpu_legacy", {} },
		{ "tc_gpu_nospectra", "tc_gpu", { { "flg_write_power_spectra", "0" } } } };
	for (const live_case &lc : cases)
	{
		if (is_gpu_case(lc.name) && !g_gpu) { std::cout << "SKIPPED (no CUDA device): " << lc.name << std::endl; continue; }
		const std::string out = g_work + "/live/" + lc.name;
		const std::string cfg = make_config(lc.cfg, out, "live_" + lc.name);
		set_legacy(lc.name == "tc_gpu_legacy");
		dm::engine e;
		CHECK(e.configure_file(cfg, lc.ov), lc.name << ": configure");
		recorder r;
		run_record rec;
		run_engine(e, rec, &r);
		set_legacy(false);
		CHECK(0 == rec.code, lc.name << ": exit code " << rec.code);
		const std::uint64_t N = 200;
		const std::string base = out + "/brownian_128";
		CHECK(1 == r.calls["geometry"] && r.dimx == 128 && r.dimy == 128 && r.nimages == N && r.dimr > 0 && r.nlut > 0, lc.name << ": geometry");
		CHECK(r.calls["image"] > 0, lc.name << ": images");
		CHECK(r.calls["azimuthal_average"] > 0, lc.name << ": azimuthal averages");
		CHECK(1 == r.calls["image_means"] && 1 == r.calls["average_counter"], lc.name << ": means / counter");
		const bool fifo = (lc.name.compare(0, 4, "fifo") == 0);
		CHECK(r.fifo == fifo, lc.name << ": fifo flag");
		if (fifo) CHECK(r.calls["execution_map"] > 0 && r.exec_map.size() == N * N, lc.name << ": execution map");
		// the last azimuthal average is the last row of _dinamics.mat
		dmf::matrix azh;
		std::string err;
		CHECK(dmf::read_mat_file(base + "_dinamics.mat", azh, err), lc.name << ": read dinamics " << err);
		const std::uint64_t last_lag = N - 1;
		CHECK(r.last_azh_lag == last_lag, lc.name << ": last azimuthal lag " << r.last_azh_lag);
		bool azh_equal = (azh.cols == r.dimr) && (r.last_azh.size() == r.dimr);
		for (std::uint64_t i = 0; azh_equal && i < r.dimr; ++i) azh_equal = (0 == std::memcmp(&azh.data[last_lag * azh.cols + i], &r.last_azh[i], sizeof(double)));
		CHECK(azh_equal, lc.name << ": last azimuthal average == _dinamics.mat row " << last_lag);
		// image means == _average.vet
		std::vector<double> means;
		CHECK(dmf::read_vet_file(base + "_average.vet", means, err), lc.name << ": read means");
		CHECK(means.size() == r.means.size() && 0 == std::memcmp(means.data(), r.means.data(), means.size() * sizeof(double)), lc.name << ": image means == _average.vet");
		// counter: time correlation N - lag; FIFO counted
		bool counter_ok = (r.counter.size() == N);
		if (!fifo) for (std::uint64_t i = 0; counter_ok && i < N; ++i) counter_ok = (r.counter[i] == N - i);
		else counter_ok = counter_ok && (r.counter[1] > 0);
		CHECK(counter_ok, lc.name << ": average counter");
		// last spectrum == the spectrum file of its lag (placed with the look-up table)
		if (lc.name != "tc_gpu_nospectra")
		{
			CHECK(r.calls["power_spectrum"] > 0 && r.last_pw_lag == last_lag, lc.name << ": last spectrum lag " << r.last_pw_lag);
			dmf::matrix pw;
			CHECK(dmf::read_mat_file(base + "_spectrum_" + std::to_string(r.last_pw_lag) + ".mat", pw, err), lc.name << ": read spectrum " << err);
			std::vector<double> normal(pw.rows * pw.cols, 0.);
			for (std::uint64_t i = 0; i < r.nlut; ++i) normal[r.lut[i]] = r.last_pw[i];
			CHECK(pw.data.size() == normal.size() && 0 == std::memcmp(pw.data.data(), normal.data(), normal.size() * sizeof(double)),
				lc.name << ": last spectrum == spectrum file");
		}
		else
		{
			// no spectrum files: the spectra still come from the GPU (one group); compare with the run that wrote them
			dmf::matrix pw;
			CHECK(r.calls["power_spectrum"] > 0 && r.last_pw_lag == last_lag, lc.name << ": last spectrum lag " << r.last_pw_lag);
			CHECK(dmf::read_mat_file(g_data + "/conv_after/tc_gpu/brownian_128_spectrum_" + std::to_string(last_lag) + ".mat", pw, err), "read reference spectrum");
			bool eq = (r.last_pw.size() == r.nlut);
			for (std::uint64_t i = 0; eq && i < r.nlut; ++i) eq = (0 == std::memcmp(&pw.data[r.lut[i]], &r.last_pw[i], sizeof(double)));
			CHECK(eq, lc.name << ": last spectrum == reference spectrum file");
			// the other files equal the reference
			const auto ref = folder_content(g_data + "/conv_after/tc_gpu");
			int nd = 0, nc = 0;
			for (const auto &kv : folder_content(out)) { ++nc; if (!ref.count(kv.first) || ref.at(kv.first) != kv.second) ++nd; }
			CHECK(0 == nd && 3 == nc, lc.name << ": " << nc << " files, " << nd << " differ");
		}
		// rate: at most ~1 azimuthal call per interval (100 ms) plus the final one
		int fast = 0;
		for (size_t i = 1; i + 1 < r.azh_times.size(); ++i)
			if (std::chrono::duration<double>(r.azh_times[i] - r.azh_times[i - 1]).count() < 0.095) ++fast;
		CHECK(0 == fast, lc.name << ": " << fast << " azimuthal calls closer than the interval");
		std::cout << "live " << lc.name << ":";
		for (const auto &kv : r.calls) std::cout << " " << kv.first << "=" << kv.second;
		std::cout << " (last lag " << r.last_azh_lag << ", rc " << rec.code << ")" << std::endl;
	}
}

//------------------------------------------------------------------------------------------------
// stop

static void test_stop()
{
	struct stop_case { std::string name; std::string stage; std::uint64_t at; };
	const std::vector<stop_case> cases = { { "fifo_cpu", "correlation", 20 }, { "tc_cpu", "load", 50 }, { "tc_gpu", "load", 64 }, { "fifo_gpu", "correlation", 30 } };
	for (const stop_case &sc : cases)
	{
		if (is_gpu_case(sc.name) && !g_gpu) { std::cout << "SKIPPED (no CUDA device): " << sc.name << std::endl; continue; }
		const std::string out = g_work + "/stop/" + sc.name;
		const std::string cfg = make_config(sc.name, out, "stop_" + sc.name);
		// an earlier complete run in the output folder
		for (const auto &e : fs::directory_iterator(g_data + "/conv_after/" + sc.name)) fs::copy(e.path(), out + "/" + e.path().filename().string());
		const auto before = folder_content(out, true);
		dm::engine e;
		CHECK(e.configure_file(cfg), sc.name << ": configure");
		run_record rec;
		std::uint64_t seen = 0;
		const auto t0 = std::chrono::steady_clock::now();
		std::chrono::steady_clock::time_point t_stop;
		run_engine(e, rec, nullptr, [&](const std::string &st, std::uint64_t d, std::uint64_t) {
			if (st == sc.stage && d >= sc.at && !e.stop_requested()) { seen = d; t_stop = std::chrono::steady_clock::now(); e.request_stop(); }
		});
		const double latency = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stop).count();
		CHECK(3 == rec.code, sc.name << ": exit code " << rec.code);
		CHECK("stopped" == rec.done, sc.name << ": done " << rec.done);
		const auto after = folder_content(out, true);
		CHECK(before == after, sc.name << ": output folder changed (" << before.size() << " -> " << after.size() << " files)");
		std::cout << "stop " << sc.name << ": stop at " << sc.stage << " " << seen << ", rc " << rec.code << ", " << rec.done
			<< ", latency " << latency << " s, folder " << (before == after ? "unchanged" : "CHANGED") << " (" << after.size() << " files), total "
			<< std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s" << std::endl;
		// the same engine runs again to the end afterwards (stop flag cleared by configure)
		if (sc.name == "tc_cpu")
		{
			CHECK(e.configure_file(cfg), "configure again");
			run_record rec2;
			run_engine(e, rec2);
			CHECK(0 == rec2.code, "run after a stop: exit code " << rec2.code);
			const auto ref = folder_content(g_data + "/conv_after/tc_cpu");
			CHECK(ref == folder_content(out), "run after a stop: outputs == reference");
			std::cout << "stop tc_cpu: next run rc " << rec2.code << ", outputs " << (ref == folder_content(out) ? "identical" : "DIFFERENT") << std::endl;
		}
	}
}

//------------------------------------------------------------------------------------------------
// busy

static void test_busy()
{
	const std::string out1 = g_work + "/busy/first", out2 = g_work + "/busy/second";
	const std::string cfg1 = make_config("fifo_cpu", out1, "busy_1"), cfg2 = make_config("tc_cpu", out2, "busy_2");
	dm::engine e1, e2;
	CHECK(e1.configure_file(cfg1) && e2.configure_file(cfg2), "configure");
	std::atomic<bool> started(false);
	run_record rec1, rec2;
	std::thread th([&]() {
		run_engine(e1, rec1, nullptr, [&](const std::string &st, std::uint64_t d, std::uint64_t) { if (st == "correlation" && d > 5) started = true; });
	});
	while (!started && rec1.code < 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	run_engine(e2, rec2);
	e1.request_stop();
	th.join();
	bool busy_msg = false;
	for (const std::string &l : rec2.err_lines) if (l.find("another diffmicro run is in progress") != std::string::npos) busy_msg = true;
	CHECK(2 == rec2.code && "error" == rec2.done && busy_msg, "second run: code " << rec2.code << " " << rec2.done);
	CHECK(folder_content(out2, true).empty(), "second run wrote files");
	CHECK(3 == rec1.code, "first run (stopped afterwards): code " << rec1.code);
	std::cout << "busy: second run rc " << rec2.code << " (" << rec2.done << "), first run rc " << rec1.code << std::endl;
}

//------------------------------------------------------------------------------------------------
// invalid

static void test_invalid()
{
	const std::string out = g_work + "/invalid";
	const std::string cfg = make_config("tc_cpu", out, "invalid");
	dm::engine e;
	run_record rec;
	std::vector<std::string> lines;
	dm::run_callbacks cb;
	cb.text = [&](const std::string &l, bool) { lines.push_back(l); };
	e.set_callbacks(cb);
	const bool ok = e.configure_file(cfg, { { "frequency_max", "abc" } });
	CHECK(!ok && !e.errors().empty(), "invalid configuration accepted");
	bool msg = false;
	for (const std::string &l : lines) if (l.find("invalid frequency_max (--set frequency_max) : \"abc\" is not a whole number") != std::string::npos) msg = true;
	CHECK(msg, "message of the format library");
	run_engine(e, rec);
	CHECK(1 == rec.code && "invalid" == rec.done, "run of an invalid configuration: " << rec.code << " " << rec.done);
	CHECK(folder_content(out, true).empty(), "files written");
	CHECK(!e.configure_file(g_work + "/does_not_exist.txt"), "missing file accepted");
	std::cout << "invalid: configure false, run rc " << rec.code << ", " << e.errors().size() << " error(s)" << std::endl;
}

int main(int argc, char **argv)
{
	if (argc < 4)
	{
		std::cerr << "usage: test_engine <work folder> <testdata folder> <group>..." << std::endl;
		return 2;
	}
	g_work = argv[1];
	g_data = argv[2];
	fs::create_directories(g_work);
	int ndev = 0;
	g_gpu = (cudaSuccess == cudaGetDeviceCount(&ndev)) && (0 < ndev);
	(void)cudaGetLastError();
	for (int i = 3; i < argc; ++i)
	{
		const std::string g = argv[i];
		if (g == "repeat") test_repeat();
		else if (g == "live") test_live();
		else if (g == "stop") test_stop();
		else if (g == "busy") test_busy();
		else if (g == "invalid") test_invalid();
		else { std::cerr << "unknown group " << g << std::endl; return 2; }
	}
	std::cout << (g_failures ? "FAILED" : "PASSED") << " (" << g_failures << " failure(s))" << std::endl;
	return g_failures ? 1 : 0;
}
