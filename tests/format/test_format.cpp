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

// Tests of the diffmicro_format library (no dependency other than the library).
//
// usage: test_format <work folder> <reference folder (tests/format/ref)> [<testdata folder>]
// The testdata folder (configurations cfg*.txt and output folders conv_after/<case>) is optional: without it the
// tests that need it are skipped. Exit code 0: all passed, 1: failures.

#include "diffmicro_format.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int s_checks = 0, s_failures = 0;

#define CHECK(cond) do { ++s_checks; if (!(cond)) { ++s_failures; std::cerr << __FILE__ << ":" << __LINE__ << ": FAILED: " #cond << std::endl; } } while (0)
#define CHECK_EQ(a, b) do { ++s_checks; const auto va_ = (a); const auto vb_ = (b); if (!(va_ == vb_)) { ++s_failures; \
	std::cerr << __FILE__ << ":" << __LINE__ << ": FAILED: " #a " == " #b << std::endl << "    left : " << va_ << std::endl << "    right: " << vb_ << std::endl; } } while (0)

static std::string read_bytes(const std::string &path)
{
	std::ifstream f(path.c_str(), std::ios::binary);
	std::ostringstream s;
	s << f.rdbuf();
	return s.str();
}

static void write_bytes(const std::string &path, const std::string &bytes)
{
	std::ofstream f(path.c_str(), std::ios::binary | std::ios::trunc);
	f.write(bytes.data(), (std::streamsize)(bytes.size()));
}

static std::string all_messages(const std::vector<dmf::message> &msgs)
{
	std::string s;
	for (const dmf::message &m : msgs) s += dmf::message_text(m) + "\n";
	return s;
}

//------------------------------------------------------------------------------------------------
// config_document

static void test_document()
{
	const std::string text =
		"# comment\n"
		"path_images\t/a/b/\n"
		"\n"
		"my_own_tag\tkeep me\n"
		"delay_max   12  \n"
		"delay_max\t13\n"
		"start\t1";                       // no final line feed
	dmf::config_document doc;
	doc.read_string(text, "u.txt");
	CHECK_EQ(doc.to_string(), text);     // unchanged document: same bytes
	CHECK_EQ(doc.lines().size(), (size_t)(7));
	CHECK(doc.has("my_own_tag"));
	CHECK(!doc.has("comment"));
	CHECK_EQ(doc.get("delay_max"), std::string("13"));
	CHECK_EQ(doc.get("my_own_tag"), std::string("keep me"));

	std::vector<dmf::message> msgs;
	dmf::field_map f = dmf::parse_fields(doc, msgs);
	CHECK_EQ(msgs.size(), (size_t)(2));
	if (2 == msgs.size())
	{
		CHECK_EQ(dmf::message_text(msgs[0]), std::string("warning : u.txt line 4 : unknown field \"my_own_tag\" ignored"));
		CHECK_EQ(dmf::message_text(msgs[1]), std::string("warning : u.txt line 6 : delay_max repeated : the value of this line is used (u.txt line 5 ignored)"));
		CHECK_EQ(msgs[1].line, 6);
		CHECK_EQ(msgs[1].field, std::string("delay_max"));
	}
	CHECK_EQ(f.size(), (size_t)(3));
	CHECK_EQ(f["delay_max"].where, std::string("u.txt line 6"));
	CHECK_EQ(f["path_images"].text, std::string("/a/b/"));

	doc.set("delay_max", "50");          // last occurrence replaced, the rest untouched
	doc.set("frequency_max", "7");       // appended
	doc.remove("path_images");
	CHECK_EQ(doc.to_string(), std::string(
		"# comment\n"
		"\n"
		"my_own_tag\tkeep me\n"
		"delay_max   12  \n"
		"delay_max\t50\n"
		"start\t1\n"
		"frequency_max\t7\n"));

	// CR LF files keep their line ends
	dmf::config_document crlf;
	crlf.read_string("start\t0\r\nfoo\tbar\r\n", "c.txt");
	crlf.set("start", "1");
	crlf.set("delay_max", "3");
	CHECK_EQ(crlf.to_string(), std::string("start\t1\r\nfoo\tbar\r\ndelay_max\t3\r\n"));
	msgs.clear();
	f = dmf::parse_fields(crlf, msgs);
	CHECK_EQ(f["start"].values.size(), (size_t)(1));
	CHECK_EQ(f["start"].values[0], std::string("1"));

	// standard layout from typed values, and back
	dmf::user_config c;
	c.path_images = "/x/y z/imgs";
	c.first_image = 3;
	c.last_image = 99;
	c.frequency_max = 40;
	c.execution_mode_fifo = false;
	c.ram_cpu = 4000000000ULL;
	dmf::config_document canon = dmf::config_document::from_config(c);
	CHECK(!canon.has("file_valid_images"));
	CHECK_EQ(canon.get("images_interval"), std::string("3\t99"));
	CHECK_EQ(canon.get("path_images"), std::string("/x/y z/imgs"));
	CHECK_EQ(canon.get("EXECUTION_MODE"), std::string("0"));
	CHECK_EQ(canon.get("RAM_CPU"), std::string("4000000000"));
	CHECK_EQ(canon.get("flg_write_images_average"), std::string("1"));
	msgs.clear();
	f = dmf::parse_fields(canon, msgs);
	CHECK(msgs.empty());
	CHECK_EQ(f.size(), (size_t)(17));
	c.file_valid_images = "/v.txt";
	canon.set_config(c);
	CHECK_EQ(canon.get("file_valid_images"), std::string("/v.txt"));
	c.file_valid_images = "";
	canon.set_config(c);
	CHECK(!canon.has("file_valid_images"));

	// overrides
	msgs.clear();
	f = dmf::parse_fields(doc, msgs);
	msgs.clear();
	CHECK(dmf::apply_overrides(f, { {"images_interval", "1,100"}, {"delay_max", "9"} }, msgs));
	CHECK_EQ(f["images_interval"].values.size(), (size_t)(2));
	CHECK_EQ(f["images_interval"].where, std::string("--set images_interval"));
	CHECK_EQ(f["delay_max"].text, std::string("9"));
	CHECK(!dmf::apply_overrides(f, { {"nope", "1"} }, msgs));
	CHECK_EQ(all_messages(msgs), std::string("invalid --set nope=1 : unknown field \"nope\"\n"));
}

//------------------------------------------------------------------------------------------------
// image list, names

static void test_files(const fs::path &work)
{
	const fs::path d = work / "files";
	fs::remove_all(d);
	fs::create_directories(d / "sub.tif");      // a folder: not an image
	for (const char *n : { "a_10.tif", "a_2.TIF", "a_1.png", "b.tiff", "c.PNG", "a_2.png", "notes.txt", "x.jpg", "x.jpeg", "y.dat",
		"z.bin", ".tif", ".png", "tif", "notiff" })
		write_bytes((d / n).string(), "");
	std::vector<std::string> files;
	CHECK(dmf::list_image_files(d.string(), files));
	const std::string p = d.string() + dmf::path_sep;
	// TIFF and PNG, extension in any case; no JPEG, no .dat / .bin, nothing without a name before the extension.
	// Sorted by the last number of the name ("b.tiff": no digits -> 0), the same number by name
	CHECK_EQ(files.size(), (size_t)(6));
	if (6 == files.size())
	{
		CHECK_EQ(files[0], p + "b.tiff");
		CHECK_EQ(files[1], p + "c.PNG");
		CHECK_EQ(files[2], p + "a_1.png");
		CHECK_EQ(files[3], p + "a_2.TIF");
		CHECK_EQ(files[4], p + "a_2.png");
		CHECK_EQ(files[5], p + "a_10.tif");
	}
	CHECK(dmf::image_file_type::tiff == dmf::image_file_type_of("/x/a.Tiff"));
	CHECK(dmf::image_file_type::png == dmf::image_file_type_of("a.pNg"));
	CHECK(dmf::image_file_type::none == dmf::image_file_type_of("a.jpg"));
	CHECK(dmf::image_file_type::none == dmf::image_file_type_of(".png"));
	CHECK(!dmf::is_image_file_name("a.tif.txt"));
	// TIFF and PNG in one folder: valid, with a warning
	{
		const fs::path out = d / "out_mixed";
		fs::create_directories(out);
		dmf::user_config c;
		c.path_images = p;
		c.path_output = out.string() + "/";
		c.frequency_max = 3;
		c.first_image = 1;
		c.last_image = 6;
		c.start = true;
		const std::string cfg = (d / "mixed.txt").string();
		CHECK(dmf::config_document::from_config(c, cfg).write_file(cfg));
		const dmf::validation_result r = dmf::check_config_file(cfg);
		CHECK(r.ok);
		CHECK_EQ(all_messages(r.messages), "warning : path_images (" + cfg + " line 1) : the folder holds both TIFF and PNG files : "
			"all of them are used, ordered by the number in their name (same number: by name)\n");
		CHECK_EQ(r.image_files.size(), (size_t)(6));
	}
	CHECK(!dmf::list_image_files((d / "missing").string(), files));
	CHECK_EQ(dmf::image_file_number("img_0042.tif"), 42u);
	CHECK_EQ(dmf::image_file_number("run3_img_7.tif"), 7u);
	CHECK_EQ(dmf::image_file_number("plain.tif"), 0u);

	dmf::output_names o;
	CHECK(dmf::make_output_names("/data/brownian_128/", "/out", o));
	CHECK_EQ(o.base, std::string("brownian_128"));
	CHECK_EQ(o.folder, std::string("/out") + dmf::path_sep);
	CHECK_EQ(o.spectrum(12), std::string("/out") + dmf::path_sep + "brownian_128_spectrum_12.mat");
	CHECK_EQ(o.azimuthal, std::string("/out") + dmf::path_sep + "brownian_128_dinamics.mat");
	CHECK_EQ(o.means, std::string("/out") + dmf::path_sep + "brownian_128_average.vet");
	CHECK_EQ(o.time_sequence, std::string("/out") + dmf::path_sep + "brownian_128_time_sequence.txt");
	CHECK_EQ(o.log, std::string("/out") + dmf::path_sep + "brownian_128_log.txt");
	CHECK(dmf::make_output_names("/data/imgs//", "/out/", o));
	CHECK_EQ(o.base, std::string("imgs"));
	CHECK(!dmf::make_output_names(std::string(1, dmf::path_sep), "/out/", o));
}

//------------------------------------------------------------------------------------------------
// validation (the cases of Phase 0: same messages as diffmicro 116b99b)

struct vcase
{
	const char *name;
	std::vector<std::pair<std::string, std::string> > edits;   // field -> value ("" + "-" = remove)
	bool ok;
	std::string expected;                                       // all messages, "@" = the configuration file name
};

static std::string replace_all(std::string s, const std::string &a, const std::string &b)
{
	for (size_t i = s.find(a); std::string::npos != i; i = s.find(a, i + b.size())) s.replace(i, a.size(), b);
	return s;
}

static void test_validation(const fs::path &work)
{
	const fs::path root = work / "validation";
	fs::remove_all(root);
	const fs::path imgs = root / "imgs", out = root / "out", empty = root / "emptydir";
	fs::create_directories(imgs);
	fs::create_directories(out);
	fs::create_directories(empty);
	char name[64];
	for (int i = 0; i < 200; ++i)
	{
		std::snprintf(name, sizeof(name), "img_%04d.tif", i);
		write_bytes((imgs / name).string(), "");   // validation does not decode the images
	}
	std::string v200, v50;
	for (int i = 0; i < 200; ++i) v200 += (i % 3) ? "1\n" : "0\n";
	for (int i = 0; i < 50; ++i) v50 += "1\n";
	write_bytes((root / "valid200.txt").string(), v200);
	write_bytes((root / "valid50.txt").string(), v50);
	write_bytes((root / "validbad.txt").string(), "1\n2\n");
	write_bytes((root / "validgap.txt").string(), "1\n\n1\n");

	const std::string I = imgs.string() + "/", O = out.string() + "/";
	const dmf::user_config base_values = [&]() {
		dmf::user_config c;
		c.path_images = I; c.first_image = 1; c.last_image = 200; c.number_of_averages = 200; c.delay_max = 200;
		c.frequency_max = 64; c.path_output = O; c.flg_write_power_spectra = true; c.hardware_cpu = true;
		c.nthread_gpu = 2000; c.ram_cpu = 4000000000ULL; c.start = true;
		return c; }();
	const std::string R = root.string();
	const std::vector<vcase> cases = {
		{ "val01_base", {}, true, "" },
		{ "inv01_fmax_abc", { {"frequency_max", "abc"} }, false,
		  "invalid frequency_max (@ line 6) : \"abc\" is not a whole number between 1 and 2147483647\n" },
		{ "inv02_fmax_0", { {"frequency_max", "0"} }, false,
		  "invalid frequency_max (@ line 6) : 0 is too small : must be a whole number between 1 and 2147483647\n" },
		{ "inv03_navg_neg", { {"number_of_averages", "-5"} }, false,
		  "invalid number_of_averages (@ line 4) : negative value -5 : must be a whole number between 0 and 2147483647\n" },
		{ "inv04_interval_neg", { {"images_interval", "-1\t20"} }, false,
		  "invalid images_interval (@ line 2) : first image : negative value -1 : must be a whole number between 0 and 2147483647\n" },
		{ "inv05_ram_neg", { {"RAM_CPU", "-1"} }, false,
		  "invalid RAM_CPU (@ line 17) : negative value -1 : must be a whole number between 1 and 4611686018427387904\n" },
		{ "inv06_thr0", { {"NUMBER_THREAD_CPU", "0"} }, false,
		  "invalid NUMBER_THREAD_CPU (@ line 16) : 0 is too small : must be a whole number between 1 and 2147483647\n" },
		{ "inv07_gthr_frac", { {"NUMBER_THREAD_GPU", "2.5"} }, false,
		  "invalid NUMBER_THREAD_GPU (@ line 15) : \"2.5\" is not a whole number between 1 and 2147483647\n" },
		{ "inv08_mode2", { {"EXECUTION_MODE", "2"} }, false, "invalid EXECUTION_MODE (@ line 12) : \"2\" : must be 0 or 1\n" },
		{ "inv09_noimgdir", { {"path_images", "/nonexistent/dir/"} }, false,
		  "invalid path_images (@ line 1) : cannot read the folder /nonexistent/dir/\n" },
		{ "inv10_nooutdir", { {"path_output", "/nonexistent/out/"} }, false,
		  "invalid path_output (@ line 7) : cannot read the folder /nonexistent/out/\n" },
		{ "inv11_first_beyond", { {"images_interval", "300\t400"} }, false,
		  "invalid images_interval (@ line 2) : first image 300 is beyond the 200 image files of path_images\n" },
		{ "inv12_first_eq_last", { {"images_interval", "50\t50"} }, false,
		  "invalid images_interval (@ line 2) : first image (50) must be smaller than the last one (50) : at least two images are needed\n" },
		{ "inv13_validflag_nofile", { {"flg_file_valid_image", "1"} }, false,
		  "invalid flg_file_valid_image 1 : file_valid_images is missing or unreadable\n" },
		{ "inv14_dmax_12x", { {"delay_max", "12x"} }, false,
		  "invalid delay_max (@ line 5) : \"12x\" is not a whole number between 0 and 2147483647\n" },
		{ "inv15_fmax_missing", { {"frequency_max", "-"} }, false, "invalid frequency_max : missing (required, a whole number >= 1)\n" },
		{ "inv16_interval_onevalue", { {"images_interval", "5"} }, false,
		  "invalid images_interval (@ line 2) : two values expected (first last), found \"5\"\n" },
		{ "inv17_emptydir", { {"path_images", empty.string() + "/"} }, false,
		  "invalid path_images (@ line 1) : no image files (.tif .tiff .png) in " + empty.string() + "/\n" },
		{ "inv18_validfile_len", { {"flg_file_valid_image", "1"}, {"file_valid_images", R + "/valid50.txt"} }, false,
		  "invalid file_valid_images : 50 values for 200 image files\n" },
		{ "inv19_multi", { {"number_of_averages", "-5"}, {"frequency_max", "abc"}, {"GRAPH_MODE", "yes"} }, false,
		  "invalid GRAPH_MODE (@ line 19) : \"yes\" : must be 0 or 1\n"
		  "invalid number_of_averages (@ line 4) : negative value -5 : must be a whole number between 0 and 2147483647\n"
		  "invalid frequency_max (@ line 6) : \"abc\" is not a whole number between 1 and 2147483647\n" },
		{ "inv20_navg_huge", { {"number_of_averages", "99999999999999999999999"} }, false,
		  "invalid number_of_averages (@ line 4) : 99999999999999999999999 is too large : must be a whole number between 0 and 2147483647\n" },
		{ "inv21_validbad", { {"file_valid_images", R + "/validbad.txt"} }, false,
		  "invalid file_valid_images (@ line 4) : " + R + "/validbad.txt line 2 : \"2\" must be 0 or 1\n" },
		{ "inv22_validgap", { {"flg_file_valid_image", "1"}, {"file_valid_images", R + "/validgap.txt"} }, false,
		  "invalid file_valid_images (@ line 4) : " + R + "/validgap.txt line 2 : empty line\n"
		  "invalid flg_file_valid_image 1 : file_valid_images is missing or unreadable\n" },
		{ "inv23_root", { {"path_images", "/"} }, false, "" },   // messages depend on the files in "/": only ok is checked
		{ "val02_interval_clamp", { {"images_interval", "1\t100000"} }, true,
		  "warning : images_interval (@ line 2) : last image 100000 is beyond the 200 image files of path_images : set to 200\n" },
		{ "val06_tc_navg", { {"EXECUTION_MODE", "0"}, {"number_of_averages", "50"} }, true,
		  "warning : time correlation uses all image pairs : number_of_averages set to 200\n" },
		{ "val08_tc_valid", { {"EXECUTION_MODE", "0"}, {"flg_file_valid_image", "1"}, {"file_valid_images", R + "/valid200.txt"} }, true,
		  "warning : time correlation does not support a valid-image file (file_valid_images) : execution mode set to FIFO\n" },
		{ "val09_interval_crop", { {"images_interval", "51\t150"}, {"number_of_averages", "0"}, {"delay_max", "0"} }, true, "" },
		{ "val10_no_interval", { {"images_interval", "-"} }, true, "" },
	};

	for (const vcase &c : cases)
	{
		const std::string cfg = (root / (std::string(c.name) + ".txt")).string();
		dmf::config_document doc = dmf::config_document::from_config(base_values, cfg);
		// the line numbers in the expected messages are those of the standard layout (no file_valid_images line):
		// put file_valid_images at line 4 as diffmicro writes it
		for (const std::pair<std::string, std::string> &e : c.edits)
		{
			if ("-" == e.second) doc.remove(e.first);
			else if (("file_valid_images" == e.first) && !doc.has(e.first))
			{
				dmf::user_config t = base_values;
				t.file_valid_images = e.second;
				dmf::config_document d2 = dmf::config_document::from_config(t, cfg);
				for (const std::pair<std::string, std::string> &e2 : c.edits)
					if ("-" == e2.second) d2.remove(e2.first); else d2.set(e2.first, e2.second);
				doc = d2;
				break;
			}
			else doc.set(e.first, e.second);
		}
		CHECK(doc.write_file(cfg));
		const dmf::validation_result r = dmf::check_config_file(cfg);
		if (r.ok != c.ok) std::cerr << "case " << c.name << " : " << all_messages(r.messages);
		CHECK_EQ(r.ok, c.ok);
		if (std::string("inv23_root") != c.name) CHECK_EQ(all_messages(r.messages), replace_all(c.expected, "@", cfg));
		if (!r.ok) continue;

		// derived values
		CHECK_EQ(r.folder_files.size(), (size_t)(200));
		CHECK_EQ(r.valid_image.size(), (size_t)(200));
		CHECK_EQ(r.path_images, I);
		CHECK_EQ(r.outputs.azimuthal, O + "imgs_dinamics.mat");
		CHECK_EQ(r.outputs.spectrum(3), O + "imgs_spectrum_3.mat");
		const std::string n = c.name;
		std::uint64_t lo, hi;
		dmf::spectra_lag_range(r, lo, hi);
		if ("val09_interval_crop" == n)
		{
			CHECK_EQ(r.image_files.size(), (size_t)(100));
			CHECK_EQ(r.image_files[0], I + "img_0050.tif");
			CHECK_EQ(r.values.number_of_averages, (std::uint64_t)(100));
			CHECK_EQ(r.values.delay_max, (std::uint64_t)(100));
			CHECK_EQ(lo, (std::uint64_t)(1));
			CHECK_EQ(hi, (std::uint64_t)(99));
		}
		else
		{
			CHECK_EQ(r.image_files.size(), (size_t)(200));
			CHECK_EQ(r.values.first_image, (std::uint64_t)(1));
			CHECK_EQ(r.values.last_image, (std::uint64_t)(200));
		}
		if ("val06_tc_navg" == n)
		{
			CHECK(!r.values.execution_mode_fifo);
			CHECK_EQ(r.values.number_of_averages, (std::uint64_t)(200));
			CHECK_EQ(lo, (std::uint64_t)(0));
			CHECK_EQ(hi, (std::uint64_t)(199));
		}
		if ("val08_tc_valid" == n)
		{
			CHECK(r.values.execution_mode_fifo);
			CHECK(!r.valid_image[0]);
			CHECK(r.valid_image[1]);
		}
	}

	// --set overrides through check_config_file
	const std::string cfg = (root / "val01_base.txt").string();
	dmf::validation_result r = dmf::check_config_file(cfg, { {"delay_max", "50"}, {"images_interval", "3,77"} });
	CHECK(r.ok);
	CHECK_EQ(r.values.delay_max, (std::uint64_t)(50));
	CHECK_EQ(r.image_files.size(), (size_t)(75));
	r = dmf::check_config_file(cfg, { {"delay_max", "-3"} });
	CHECK(!r.ok);
	CHECK_EQ(all_messages(r.messages), std::string("invalid delay_max (--set delay_max) : negative value -3 : must be a whole number between 0 and 2147483647\n"));
	r = dmf::check_config_file(cfg, { {"foo", "1"} });
	CHECK(!r.ok);
	r = dmf::check_config_file((root / "missing.txt").string());
	CHECK(!r.ok);
	CHECK_EQ(all_messages(r.messages), "error attempting to read : " + (root / "missing.txt").string() + "\n");
}

//------------------------------------------------------------------------------------------------
// round trip of the configurations of testdata

static int test_testdata_configs(const fs::path &testdata)
{
	int n = 0;
	for (const fs::directory_entry &e : fs::directory_iterator(testdata))
	{
		const std::string fname = e.path().filename().string();
		if ((0 != fname.compare(0, 3, "cfg")) || (".txt" != e.path().extension())) continue;
		++n;
		const std::string path = e.path().string();
		std::vector<dmf::message> msgs;
		dmf::config_document doc;
		CHECK(doc.read_file(path, msgs));
		CHECK_EQ(doc.to_string(), read_bytes(path));     // unchanged document: same bytes
		const dmf::field_map f = dmf::parse_fields(doc, msgs);
		CHECK(!dmf::has_error(msgs));
		// typed values -> standard layout -> typed values
		const dmf::validation_result r = dmf::validate_config(f);
		if (!r.ok)
		{
			std::cout << "  " << fname << " : not valid on this machine (" << all_messages(r.messages) << "), round trip of the text only" << std::endl;
			continue;
		}
		const dmf::config_document canon = dmf::config_document::from_config(r.values, path);
		std::vector<dmf::message> msgs2;
		const dmf::validation_result r2 = dmf::validate_config(dmf::parse_fields(canon, msgs2));
		CHECK(r2.ok);
		CHECK(dmf::config_to_text(r2.values) == dmf::config_to_text(r.values));
		CHECK(r2.image_files == r.image_files);
		CHECK_EQ(r2.outputs.log, r.outputs.log);
		// the original document with all its fields set from the values: same values
		dmf::config_document edited = doc;
		edited.set_config(r.values);
		msgs2.clear();
		const dmf::validation_result r3 = dmf::validate_config(dmf::parse_fields(edited, msgs2));
		CHECK(r3.ok);
		CHECK(dmf::config_to_text(r3.values) == dmf::config_to_text(r.values));
	}
	return n;
}

//------------------------------------------------------------------------------------------------
// readers

static std::string header_u16(std::initializer_list<unsigned> v)
{
	std::string s;
	for (unsigned x : v) { const std::uint16_t u = (std::uint16_t)(x); s.append((const char *)(&u), 2); }
	return s;
}

template<typename T>
static std::string payload(const std::vector<T> &v)
{
	return std::string((const char *)(v.data()), v.size() * sizeof(T));
}

static void test_readers_synthetic(const fs::path &work)
{
	const fs::path d = work / "readers";
	fs::remove_all(d);
	fs::create_directories(d);
	std::string err;

	// double matrix 2 x 3
	const std::vector<double> m6 = { 1.5, -2.0, 3.25, 1e-300, 0.0, 6.0 };
	write_bytes((d / "a.mat").string(), header_u16({ 8, 2, 3 }) + payload(m6));
	dmf::matrix m;
	CHECK(dmf::read_mat_file((d / "a.mat").string(), m, err));
	CHECK_EQ(m.rows, (std::uint64_t)(2));
	CHECK_EQ(m.cols, (std::uint64_t)(3));
	CHECK(m.data == m6);
	CHECK_EQ(m.at(1, 0), 1e-300);
	CHECK(!m.dims_from_file_size);

	// float matrix
	const std::vector<float> f4 = { 0.5f, 0.25f, -1.0f, 3.0f };
	write_bytes((d / "f.mat").string(), header_u16({ 4, 2, 2 }) + payload(f4));
	CHECK(dmf::read_mat_file((d / "f.mat").string(), m, err));
	CHECK_EQ(m.elem_size, 4u);
	CHECK_EQ(m.at(1, 1), 3.0);

	// errors: wrong size, bad element size, short header, missing file
	write_bytes((d / "short.mat").string(), header_u16({ 8, 2, 3 }) + payload(std::vector<double>(5, 1.0)));
	CHECK(!dmf::read_mat_file((d / "short.mat").string(), m, err));
	write_bytes((d / "elem.mat").string(), header_u16({ 2, 1, 1 }) + "ab");
	CHECK(!dmf::read_mat_file((d / "elem.mat").string(), m, err));
	write_bytes((d / "hdr.mat").string(), header_u16({ 8 }));
	CHECK(!dmf::read_mat_file((d / "hdr.mat").string(), m, err));
	CHECK(!dmf::read_mat_file((d / "none.mat").string(), m, err));

	// uint16 limit: 65537 rows x 2 are written as 1 x 2 -> recovered from the file size
	std::vector<double> big(65537 * 2);
	for (size_t i = 0; i < big.size(); ++i) big[i] = (double)(i);
	write_bytes((d / "big.mat").string(), header_u16({ 8, 65537 % 65536, 2 }) + payload(big));
	CHECK(dmf::read_mat_file((d / "big.mat").string(), m, err));
	CHECK(m.dims_from_file_size);
	CHECK_EQ(m.rows, (std::uint64_t)(65537));
	CHECK_EQ(m.at(65536, 1), 131073.0);

	// vectors
	std::vector<double> v;
	unsigned int elem = 0;
	bool from_size = true;
	write_bytes((d / "a.vet").string(), header_u16({ 8, 3 }) + payload(std::vector<double>{ 1.0, 2.0, 0.125 }));
	CHECK(dmf::read_vet_file((d / "a.vet").string(), v, err, &elem, &from_size));
	CHECK((v == std::vector<double>{ 1.0, 2.0, 0.125 }));
	CHECK_EQ(elem, 8u);
	CHECK(!from_size);
	std::vector<double> bigv(70000, 0.5);
	write_bytes((d / "big.vet").string(), header_u16({ 8, 70000 % 65536 }) + payload(bigv));
	CHECK(dmf::read_vet_file((d / "big.vet").string(), v, err, &elem, &from_size));
	CHECK_EQ(v.size(), (size_t)(70000));
	CHECK(from_size);
	write_bytes((d / "bad.vet").string(), header_u16({ 8, 4 }) + payload(std::vector<double>{ 1.0 }));
	CHECK(!dmf::read_vet_file((d / "bad.vet").string(), v, err));

	// time sequence and log
	write_bytes((d / "ts.txt").string(), "0\t1\t/a/img_0.tif\n1\t0\t/a/img 1.tif\n");
	std::vector<dmf::time_sequence_entry> ts;
	CHECK(dmf::read_time_sequence_file((d / "ts.txt").string(), ts, err));
	CHECK_EQ(ts.size(), (size_t)(2));
	if (2 == ts.size())
	{
		CHECK_EQ(ts[1].index, (std::uint64_t)(1));
		CHECK_EQ(ts[1].valid, 0);
		CHECK_EQ(ts[1].image_file, std::string("/a/img 1.tif"));
	}
	write_bytes((d / "ts2.txt").string(), "0\t/a/x.tif\n1\t/a/y.tif\n");
	CHECK(dmf::read_time_sequence_file((d / "ts2.txt").string(), ts, err));
	CHECK((2 == ts.size()) && (-1 == ts[0].valid));
	write_bytes((d / "ts3.txt").string(), "zero\t/a/x.tif\n");
	CHECK(!dmf::read_time_sequence_file((d / "ts3.txt").string(), ts, err));

	write_bytes((d / "log.txt").string(), "device : GPU X\n\nEXECUTION_SIZES\n#_images:\t200\nimage_size:\t128\t64\n");
	std::vector<dmf::log_entry> log;
	CHECK(dmf::read_log_file((d / "log.txt").string(), log, err));
	CHECK_EQ(log.size(), (size_t)(3));
	CHECK_EQ(dmf::log_value(log, "device"), std::string("GPU X"));
	CHECK_EQ(dmf::log_value(log, "#_images"), std::string("200"));
	CHECK((3 == log.size()) && (2 == log[2].values.size()) && ("64" == log[2].values[1]));
}

/*!Compares the readers with the values computed by numpy (tests/format/make_reference.py).*/
static void test_readers_reference(const fs::path &folder, const fs::path &ref)
{
	std::ifstream in(ref);
	std::string line, err;
	dmf::matrix m;
	bool loaded = false;
	while (std::getline(in, line))
	{
		std::istringstream s(line);
		std::string tag;
		s >> tag;
		if ("file" == tag)
		{
			std::string name, kind;
			unsigned int elem;
			std::uint64_t rows, cols = 0;
			s >> name >> kind >> elem >> rows;
			if ("mat" == kind)
			{
				s >> cols;
				loaded = dmf::read_mat_file((folder / name).string(), m, err);
			}
			else
			{
				std::vector<double> v;
				loaded = dmf::read_vet_file((folder / name).string(), v, err, &m.elem_size);
				m.rows = 1; m.cols = v.size(); m.data = v;
				cols = rows; rows = 1;
			}
			if (!loaded) std::cerr << err << std::endl;
			CHECK(loaded);
			CHECK_EQ(m.elem_size, elem);
			CHECK_EQ(m.rows, rows);
			CHECK_EQ(m.cols, cols);
			loaded = loaded && (m.rows == rows) && (m.cols == cols);
		}
		else if (("sum" == tag) && loaded)
		{
			std::string text;
			s >> text;
			const double expected = std::strtod(text.c_str(), NULL);
			double sum = 0.0, sum_abs = 0.0;
			for (double x : m.data) { sum += x; sum_abs += std::fabs(x); }
			CHECK(std::fabs(sum - expected) <= 1e-12 * sum_abs);
		}
		else if (("v" == tag) && loaded)
		{
			std::uint64_t r, c;
			std::string text;
			s >> r >> c >> text;
			CHECK_EQ(m.at(r, c), std::strtod(text.c_str(), NULL));   // exact
		}
	}
}

int main(int argc, char *argv[])
{
	if (argc < 3)
	{
		std::cerr << "usage : test_format <work folder> <reference folder> [<testdata folder>]" << std::endl;
		return 2;
	}
	const fs::path work = argv[1], refdir = argv[2];
	const fs::path testdata = (3 < argc) ? fs::path(argv[3]) : fs::path();
	fs::create_directories(work);

	test_document();
	test_files(work);
	test_validation(work);
	test_readers_synthetic(work);

	if (!testdata.empty() && fs::is_directory(testdata))
	{
		const int n = test_testdata_configs(testdata);
		std::cout << "testdata : " << n << " configurations" << std::endl;
		CHECK(0 < n);
		for (const char *c : { "tc_cpu", "fifo_cpu" })
		{
			const fs::path folder = testdata / "conv_after" / c;
			const fs::path ref = refdir / (std::string("conv_after_") + c + ".txt");
			if (fs::is_directory(folder)) test_readers_reference(folder, ref);
			else std::cout << "skipped (missing) : " << folder.string() << std::endl;
		}
		// time sequence and log of a real run
		const fs::path tc = testdata / "conv_after" / "tc_cpu";
		std::vector<dmf::time_sequence_entry> ts;
		std::vector<dmf::log_entry> log;
		std::string err;
		if (fs::is_directory(tc))
		{
			CHECK(dmf::read_time_sequence_file((tc / "brownian_128_time_sequence.txt").string(), ts, err));
			CHECK_EQ(ts.size(), (size_t)(200));
			CHECK(dmf::read_log_file((tc / "brownian_128_log.txt").string(), log, err));
			CHECK_EQ(dmf::log_value(log, "#_images"), std::string("200"));
		}
	}
	else
		std::cout << "skipped : tests on the testdata folder (not given or missing)" << std::endl;

	std::cout << s_checks << " checks, " << s_failures << " failures" << std::endl;
	return (0 == s_failures) ? 0 : 1;
}
