**Diffmicro**

<!-- CI badge: replace OWNER/REPO once the repository runs .github/workflows/ci.yml on GitHub, and uncomment:
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
-->

This program implements the Differential Dynamic Algorithm.

Given sequence of $`N`$ images $`I_n`$ equally spaced in time the program calculates the structure function $`d(m)`$ given by the following formula: 

$`d\left(m\right)=\frac{1}{N-m}\sum_{n=m}^{N-1}\lvert F_{xy} \left(I_{n-m}-I_{m}\right)\rvert^2`$ ,
where
- $`n`$ and $`m`$ are indices in the interval $`[0, N-1]`$,
- $`F_{xy}`$ indicates the bidimensional FFT over the pixels of the images,
- $`\lvert \ldots \rvert^2`$ indicates the modulus square of each amplitude of the bi-dimensional FFT.

The computation can be carried out by the program with two alghoritms either on CPU or GPU hardware for a total of four different modes.

The first alghortim is called "FIFO" and it is described in this article: https://aip.scitation.org/doi/10.1063/1.4755747.   

The second algorithm is called "time correlation" and it is described in this article: .  This article also contains a performance comparison between the "FIFO" and the "time correlation" alghoritms.

**External dependencies and installation**
This program is using the following external libraries.
* The Fast Fourier transfer package FFTW version 3.3.3 which can be found at this address: http://fftw.org/download.html.
* OpenCV (3 or 4; modules core, imgproc, imgcodecs) to read the images, which can be found at this address https://opencv.org/releases/.
* Qt 6 (Widgets, PrintSupport, Svg) for the graphical interface `diffmicro-gui` and the figure library `qtfigure` (optional).
* CUDA toolkit version 10.2 (visit https://developer.nvidia.com/cuda-10.2-download-archive)
* file "dirent.h" (Copyright (C) 2006 Toni Ronkko) which is already included in the repository.
External dependencies dlls should be placed either in the working directory of the program or in "C:\Windows\System32".

**Build**
The folder "bin" holds the Windows release 3.0 of the program (`bin/diffmicro_v_3_0.exe`, 2020), built with Visual Studio 2013
tools (v120) for x64 hardware (https://visualstudio.microsoft.com/vs/older-downloads/). It predates the current sources (no
`--progress`, `--check`, ... and none of the later fixes) and needs the DLLs listed above next to it.
The old Visual Studio installer project (`Setup/Setup.vdproj`, 2021) was removed: it packaged DLLs from the folders of
one developer's computer (OpenCV 3.0, ICU, MATLAB runtime) and could not be built elsewhere; `cpack` makes the Windows
package now (ZIP / NSIS with windeployqt, see "Install and packages"; untested).
CMake (below) is the build of diffmicro. The Visual Studio solution `diffmicro.sln` / `diffmicro/diffmicro.vcxproj` is
**deprecated**: it builds the command-line program only (not `diffmicro-gui`, `qtfigure` or the tests), still refers to the
toolsets v120/v141, the CUDA 10.2 build customization and the MATLAB paths of the original computer, and has not been built
since the CMake split; its source list is kept in step with `CMakeLists.txt`. With Visual Studio 2019 or 2022 open the
repository folder instead (File > Open > Folder: Visual Studio uses `CMakeLists.txt` directly), or generate a solution
with `cmake -S . -B build -G "Visual Studio 17 2022" -DCMAKE_PREFIX_PATH=<CUDA, FFTW, OpenCV, Qt 6 prefixes>` (untested on
Windows).

**Build with CMake (Linux; Windows untested)**
Requirements: a CUDA toolkit (10.2 or newer, tested target up to CUDA 13), FFTW3, OpenCV (3 or 4) and CMake >= 3.18.
On Debian/Ubuntu: `apt install cmake nvidia-cuda-toolkit libfftw3-dev libopencv-dev`.
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/diffmicro path/to/user.txt
```
With the conda-forge environment of `environment.yml` (gcc 13, CUDA 12.6 toolkit, FFTW, OpenCV 4.13, Qt 6.12, doxygen;
the versions the program is developed and tested with; any of micromamba / mamba / conda):
```
./build.sh --create-env ./env --test      # creates ./env from environment.yml, builds in build/, runs ctest (offscreen)
./build.sh --env /path/to/env --package   # an existing environment; cpack afterwards
./build.sh                                # $DIFFMICRO_ENV, the active conda env, ./env or ../env if present, else the system
```
`build.sh --help` lists the options; extra CMake arguments go after `--`. Without an environment (`--no-env`) the
system toolchain and libraries are used, as with the plain `cmake` commands above.

**Continuous integration** (`.github/workflows/ci.yml`, written but never run: no runner and no `act` here, expect fixes at
the first run). Linux job (Ubuntu, micromamba environment from `environment.yml`, CUDA toolkit without a GPU,
`CMAKE_CUDA_ARCHITECTURES=75;86`): build, the tests that need neither a GPU nor a display (Qt offscreen; the GPU cases
skip themselves, the command-line runs on images need the test data, which is not in the repository), `cpack`, a check
of the package in a clean environment, the archive as an artifact. Windows job (Visual Studio 2022 + the environment of
`environment-windows.yml`): build, the same tests, the ZIP package. Simulated here: a build without test data and
`CUDA_VISIBLE_DEVICES=` (no GPU visible) passes its 37 tests.

**Windows build (untested: no Windows computer or cross compiler was available)**
1. Install Visual Studio 2022 (workload "Desktop development with C++") and micromamba (or Miniforge).
2. In a "x64 Native Tools Command Prompt for VS 2022", from the repository folder:
   ```
   micromamba create -p .\env -f environment-windows.yml
   micromamba activate .\env
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=%CD%\env\Library -DCMAKE_CUDA_ARCHITECTURES=native
   cmake --build build
   cd build && ctest --output-on-failure && cpack -G ZIP
   ```
   (`CMAKE_CUDA_ARCHITECTURES=native` needs the GPU in that computer; give e.g. `75;86;89` otherwise.) The CUDA toolkit
   from NVIDIA's installer and Qt from the Qt installer (or aqtinstall) work as well: put their folders in
   `CMAKE_PREFIX_PATH`.
3. The ZIP contains `bin\diffmicro.exe`, `bin\diffmicro-gui.exe`, the DLLs of CUDA / cuFFT / FFTW / OpenCV, the Qt DLLs
   and plugins (windeployqt) and the MSVC run-time. Windows-specific code: Ctrl-C / Ctrl-Break handler
   (`SetConsoleCtrlHandler`), output renames with `MoveFileExA(MOVEFILE_REPLACE_EXISTING)`, stop of separate-process
   runs from diffmicro-gui through `--stop-file` (QProcess cannot send a termination request to a console program on
   Windows), the built-in OpenSSH client for remote runs (no connection sharing). Paths with characters outside the
   ANSI code page cannot be passed to diffmicro.exe (narrow `argv`, `fopen`).
Targets:
* `diffmicro_format` (static library, `diffmicro/format/`, namespace `dmf`): the configuration file `user.txt` (all fields
  with their defaults, reading and writing that keeps comments and unknown fields, the validation with its messages)
  and readers of the output files (`.mat`, `.vet`, time sequence, log; binary formats documented in
  `diffmicro/format/dmf_outputs.h`). Plain C++17, it needs no CUDA, FFTW or OpenCV: programs that prepare
  configurations or read results can link it alone.
* `diffmicro_core` (static library): the computation (CPU and GPU paths, FFTs, azimuthal averages, image loading,
  progress / stop / output files). It contains no `main()` and opens no window. Its API for programs is the engine
  `dm::engine` (`diffmicro/diffmicro_engine.h`, standard C++ + `dmf` only): configure a run from a `user.txt`, a
  `dmf::config_document` or a `dmf::user_config` (same validation and messages as the program), run it (blocking) with
  callbacks for the text output, `@progress` / `@result` / `@error` / `@done`, and live views
  (`diffmicro/diffmicro_live.h`: image, execution map, radial look-up table, spectrum, azimuthal average, average
  counter, image means; at most one call per 100 ms per view); `request_stop()` from any thread is the cooperative stop.
  Everything a run uses lives in its run context (`dm_context`, `diffmicro/diffmicro_context.h`), created for the run and
  released after it: two runs in one process give the same files. One run at a time per process (CUDA / FFTW; a second
  concurrent `run()` returns 2 at once). Thread model and crash isolation are described in the header.
* `diffmicro`: the command-line program (`diffmicro/diffmicro.cpp` + the libraries). It opens no window. It parses the
  arguments, builds the run context (its SIGINT / SIGTERM handlers set the run's stop flag) and calls `dm::engine::run`.
* `qtfigure` (static library, `qtfigure/`): Qt 6 figure library built on QCustomPlot (`third_party/qcustomplot`), the
  successor of the OpenCV display library `display_opencv/`, with its demo `qtfigure_demo` and tests. Independent of the
  rest of diffmicro (no CUDA, FFTW, OpenCV); see `qtfigure/README.md`.
* `diffmicro-gui` (`gui/`): the Qt 6 interface (below), built next to `diffmicro`. It links Qt 6, qtfigure and
  `diffmicro_format`, and with `DIFFMICRO_GUI_INPROCESS` (default ON) also `diffmicro_core`, to run the computation in
  its own process with live views. Without that option, and when built alone without the CUDA toolkit
  (`cmake -S gui -B build_gui -DCMAKE_PREFIX_PATH=<Qt 6 prefix>`), it needs no CUDA, FFTW or OpenCV and starts on a
  computer without a GPU (runs then use the diffmicro program as a separate process).

Options:
* `-DDIFFMICRO_WITH_MATLAB=ON`: final plot through the MATLAB engine (optional).
* `-DDIFFMICRO_BUILD_QTFIGURE=ON/OFF`: the qtfigure library, `qtfigure_demo` and its tests; default ON when Qt 6
  (Widgets, PrintSupport, Svg; conda-forge package `qt6-main`) is found. The qtfigure tests run offscreen.
* `-DDIFFMICRO_BUILD_GUI=ON/OFF`: `diffmicro-gui` and its tests; default ON when Qt 6 is found (needs qtfigure).
* `-DDIFFMICRO_GUI_INPROCESS=ON/OFF`: `diffmicro-gui` can also run the computation in its own process (Run page,
  execution "in this program (live views)"; links `diffmicro_core`); default ON. OFF: the GUI links no CUDA / FFTW /
  OpenCV library.
* `-DDIFFMICRO_BUILD_TESTS=ON` (default): `ctest --test-dir build` runs the tests of the format library
  (`tests/format/test_format.cpp`) and, if `-DDIFFMICRO_TESTDATA_DIR=<testdata>` is given (or `../testdata` exists next to
  the sources), headless runs of the program on `brownian_128` (CPU paths) compared byte by byte with the reference outputs,
  and on Linux `cli_cuda_faults`: CUDA / cuFFT failures injected with an `LD_PRELOAD` library
  (`tests/cuda_faults/`) in the FIFO GPU and legacy time-correlation GPU paths must end the run with exit code 2 and
  remove its temporary files (skipped without a usable GPU); `engine_*`: the engine API without the program (several
  runs of different configurations in one process byte-identical to the program's outputs, live views equal to the
  output files, stop, one run at a time, invalid configuration; `tests/engine/test_engine.cpp`); `cli_legacy_gui`: the
  messages and exit codes of the requests for the removed windows (no file, `--gui`, `start 0`, `GRAPH_MODE 1`).
  The old development programs `test_Cpu_Gpu.cpp`, `cpu_gpu_load_next.cpp`, `Test_CPUvsGPU.cpp`, `test_img_to_dev.cpp`
  are not built: they were written on the former global state of the computation or on functions that no longer exist.

**Install and packages**
```
cmake --install build --prefix /opt/diffmicro         # or any folder
cd build && cpack                                     # Linux: diffmicro-<version>-Linux.tar.gz
cd build && cpack -G DEB                              # Linux: diffmicro_<version>_amd64.deb (installs under /opt/diffmicro)
```
The installed tree: `bin/diffmicro`, `bin/diffmicro-gui` (it runs the `diffmicro` next to it), `share/doc/diffmicro/`
(README, LICENSE, an example `user.txt`, `THIRD_PARTY_NOTICES.md`, `BUNDLED_LIBRARIES.txt`). With
`-DDIFFMICRO_BUNDLE_LIBS=ON` (default) the libraries the programs load are copied into `lib/` (CUDA runtime and cuFFT,
FFTW, OpenCV and its codecs, Qt 6 with the plugins xcb / offscreen / image formats in `lib/qt6/plugins`, the toolchain's
libstdc++), and the programs get the RPATH `$ORIGIN/../lib`: the package runs without the build environment (e.g. the
micromamba env) and without `LD_LIBRARY_PATH`, from any folder. No launcher script. Not copied, taken from the computer:
the C library (glibc not older than the build's: 2.38 with the sysroot of `environment.yml`, i.e. Debian 13,
Ubuntu 24.04 or newer), the NVIDIA driver (`libcuda`, needed for the GPU paths only),
OpenGL / EGL, X11 / xcb core, fontconfig / freetype (same choice as the AppImage exclude list; regular expressions in
`DIFFMICRO_BUNDLE_EXCLUDE`); libraries of the system folders are not copied either. Built from the env of this
repository the archive is about 300 MB (560 MB unpacked, of which cuFFT is 280 MB). The licences allow the
redistribution (CUDA runtime / cuFFT: NVIDIA EULA Attachment A; Qt LGPL v3, dynamically linked; OpenCV Apache 2.0; FFTW
GPL v2+; diffmicro GPL v3+): `packaging/THIRD_PARTY_NOTICES.md`. `-DDIFFMICRO_BUNDLE_LIBS=OFF` installs the programs only
(they then need the libraries of the build: system packages, or the env). `-DDIFFMICRO_INSTALL_QTFIGURE_DEV=ON` also
installs the qtfigure static library and its headers (`include/qtfigure`). Windows: `cpack` makes a ZIP (and an NSIS
installer if `makensis` is found); the DLLs of CUDA / FFTW / OpenCV are copied next to the programs, `windeployqt` adds
the Qt DLLs and plugins, and the MSVC run-time DLLs are included (untested: no Windows build here).

**The OpenCV interface of earlier versions (removed)**
Up to commit `10b2d22` (2026-12-14) the program contained an interface written with OpenCV highgui: the figure library
`diffmicro/display_opencv/` (G. Cerchiari), the configuration window (opened by `diffmicro` without a file, with `--gui`
or with `start 0` in the file) and the `GRAPH_MODE 1` graph windows during the run (CMake option
`DIFFMICRO_WITH_OPENCV_GUI`). They were replaced by `diffmicro-gui` (configuration form, image browser, Live page with
the same graphs) and the figure library `qtfigure` (old -> new mapping in `qtfigure/README.md`), and removed with
the demo programs built on them. The code is in the git history: `git show 10b2d22:diffmicro/display_opencv/figure_opencv.h`,
or `git archive 10b2d22 | tar -x -C <folder>` for the whole tree of that version. The command-line program now needs
only the OpenCV modules core, imgproc and imgcodecs.

Source documentation (Doxygen): `cmake --build build --target doc` writes `build/doc/html/index.html` (sources of
`diffmicro/`, `gui/src/`, `qtfigure/src/`, settings from the `Doxyfile` of the repository; needs `doxygen`, e.g.
`apt install doxygen` or the conda-forge package, found when CMake configures the build folder). The generated HTML
is no longer kept in the repository (`doc/html`, `doc/latex` were removed: about 10 MB that went stale with every
source change; a CI job can publish it instead).

In "time correlation" mode on the GPU a dedicated pipeline is used (`diffmicro/timecorr_gpu.cu`, double precision):
time-major storage without memory reshuffling, multithreaded image decoding overlapped with the GPU work,
batched real-to-complex FFTs, and azimuthal averages computed on the GPU without temporary files when the data fit in the GPU memory.
Set `DIFFMICRO_LEGACY_TIMECORR=1` to run the original implementation (e.g. for comparisons).
`DIFFMICRO_TC_GROUP_FREQS=n` limits the wavevectors kept on the GPU at once (testing of the multi-group path).
The number of image decoding threads is `NUMBER_THREAD_CPU`.

**Qt interface (diffmicro-gui)**
`diffmicro-gui [user.txt] [--results <output folder>] [--diffmicro <executable>]` prepares configurations, shows the
images, runs diffmicro and shows the results. The command line and `user.txt` stay the reference: the GUI edits the same
file and runs the same computation, either in its own process (execution "in this program (live views)", builds with
`DIFFMICRO_GUI_INPROCESS`, the default there) or as a separate process (`diffmicro --progress --no-wait user.txt`, on this
computer or a remote one).
* Configuration: one field per line of `user.txt`, grouped (input, range, analysis, output, hardware, legacy fields).
  Legacy fields: `GRAPH_MODE 1` brings the Live page to the front when a run in this program starts (the live views are
  shown for every such run); `start` is kept for runs started by hand (runs from the GUI use `--set start=1`). The validation is the one of diffmicro (`dmf::validate_config`): the messages next to the fields and in the
  list are the ones `diffmicro --check` prints; "Check with diffmicro" runs `diffmicro --check` itself. Derived values
  (images after `images_interval`, image size, effective `number_of_averages` / `delay_max`, output files) are shown.
  Open / Save / Save as keep comments and unknown fields; an unchanged file is written back byte for byte.
* Images: the image files of `path_images` in diffmicro's order, a slider with `images_interval` (drag its ends, or
  "first / last = this file") and the files flagged 0 in the valid-image file; the image in a qtfigure figure (contrast,
  colour maps, regions of interest, export). Images are read with Qt (TIFF/PNG) with the same rules as diffmicro: an image
  diffmicro would refuse (colour, palette, float...) is reported with its name instead of being shown converted.
* Run: Run / Stop / Check, progress per stage and overall, elapsed time, log, final status from the exit code. A run is
  refused while the configuration is invalid. A saved, unchanged configuration runs from its file; with unsaved changes
  the content of the form runs from a temporary copy (the file is not written without Save). The working directory is
  the folder of the file. Stop sends SIGTERM (diffmicro removes its temporary files and earlier results stay), and
  SIGKILL after the stop timeout (Settings). On Windows, where a console program cannot receive a termination request
  from QProcess, the program is started with `--stop-file <temporary folder>/stop` and Stop creates that file (same
  clean stop, exit code 3); `DMGUI_STOP_FILE=1` selects this mode on Linux too (tests). Runs started from the GUI use `--set start=1` when the file has `start 0`.
* Results: opened by itself after a successful run, or by hand for older runs (File > Open results folder): azimuthal
  averages versus lag for chosen q bins and versus q for chosen lags (log axes; choose in the lists or double click on
  the other plot); the q axis is the bin index k by default, or q = 2&pi; k M / (N p) in rad/&micro;m when a camera pixel
  size p (&micro;m) and a magnification M are given above the plots (remembered per results folder by the GUI, not
  written in `user.txt`; N = image side from the log). Bin k averages the spectrum over |k| in [k - 1/2, k + 1/2) FFT
  index units, i.e. a pattern of period N/k pixels peaks in bin k (`diffmicro/format/dmf_outputs.h`); spectra with a frame player (files read when shown), image DC terms (`_average.vet`, proportional to
  the image means; optionally converted to mean intensities with the image size of the log), time sequence, log.
  Every figure exports to PNG / SVG / PDF.
* Execution (Run page): "in this program (live views)": the engine runs in a thread of diffmicro-gui, the progress, log
  and status are the same as for the program, Stop sets the engine's stop flag (the run ends at its next safe point with
  code 3; there is no kill), and the Live page shows the current image and its histogram, the execution map (FIFO), the
  radial look-up table, the spectrum of the last lag delivered (log), the azimuthal average, the averages per lag and the
  image means while the run goes on (at most 10 updates per second and per view; F2 or "Pause" pauses them). A crash
  of the computation (CUDA driver fault, out of memory) ends diffmicro-gui with it: for long or risky runs choose "this
  computer, separate process", which runs the diffmicro program as before. During an in-process run the current folder
  of the GUI is the folder of the configuration (relative paths as for the program).
* Remote runs (ssh): the Run page chooses where diffmicro runs, this computer or a remote profile (Settings > Remote
  computers: name, host, user, port, optional private key file, remote diffmicro, remote work folder; "Test connection"
  runs `diffmicro --version` there). See "Remote runs" below.
Settings (execution, executable, recent files, window layout, remote profiles and remote runs) are kept with QSettings
(Linux: `~/.config/diffmicro/diffmicro-gui.conf`).

**Remote runs (diffmicro-gui over ssh)**
The GUI runs diffmicro on another computer (e.g. a GPU server) with the system OpenSSH client (`ssh`; on Windows 10 and
later the built-in OpenSSH client; another program: Settings > ssh executable). Only ssh is used (no scp / sftp): files go
through `cat` on the remote side.
* Login: keys or the ssh agent only. Every call has `-o BatchMode=yes`: ssh never asks for a password or passphrase and
  never accepts an unknown host key; the GUI never asks for or stores a password. Set up once, in a terminal:
  `ssh-keygen` (if you have no key), `ssh-copy-id user@host` (or append your `.pub` key to `~/.ssh/authorized_keys` on the
  server), load a key with a passphrase in the agent (`ssh-add`), then `ssh user@host` once to check and accept the host
  key (it goes into your `known_hosts`). A failed login, an unknown or changed host key, a refused connection are reported
  with what to do.
* Remote computer: a POSIX shell (`sh`, any login shell that understands single quotes) and the usual tools (`cat`,
  `tail`, `wc`, `kill`, `mkdir`, `mv`, `nohup`; `setsid` if present), diffmicro installed. A non-interactive ssh shell may
  have a shorter PATH than a terminal: give the full path of diffmicro in the profile if "Test connection" does not find
  it. Profile paths may start with `~/` (the remote home).
* Paths: with a remote profile, `path_images`, `path_output` and `file_valid_images` are paths of the remote computer
  (relative ones: from the remote work folder). The form says so at the top, checks these fields as text only and lists
  the image files of `path_images` over ssh (the derived values then use that list); "Check with diffmicro" runs
  `diffmicro --check` on the remote computer (configuration sent on the standard input) and shows its messages.
* Run: the configuration is copied to `<work folder>/run-<date>-<time>-<id>/user.txt` and diffmicro is started there
  detached (`nohup setsid sh -c '...'`, output into `log.txt`, process id into `pid`, exit code into `rc` when it ends);
  the run survives a closed GUI or a dropped connection. The GUI follows `log.txt` over ssh (`tail -c +N -f`), so the
  progress and the log are those of a local run; after a dropped connection it reconnects and continues from the last
  byte received (up to 20 attempts, 3 s apart; then the status is "connection lost" and the run goes on remotely).
  Stop = `kill -TERM` of the remote process over ssh (then `kill -KILL` after the stop timeout); the process id is
  checked against the run folder first (Linux `/proc`). On Linux servers with systemd `KillUserProcesses=yes`, processes
  are killed at logout whatever `nohup`/`setsid` do: ask the administrator for `loginctl enable-linger <user>`.
* Remote runs (Run > Remote runs): the runs started from this GUI (records in the settings: computer, run folder,
  process id, state, exit code); "Refresh state" asks the computers, "Attach" follows a run again in the Run page (after
  a restart of the GUI, or a lost connection), "Copy results" copies its outputs, "Forget" removes the run from the list
  and, if asked in its confirmation, also deletes the run folder on the remote computer (configuration copy, log, pid,
  exit code; never the output files). The folder is deleted only if, with symbolic links resolved, it is a `run-*`
  folder directly inside the profile's work folder with a `user.txt`, and the run is not going on; otherwise nothing is
  deleted and the run stays in the list. At start the Run page says how many remote runs were still running.
* Results: "Copy results..." copies the output files of a finished remote run (the `@result` lines of its log) into a
  local folder (default `<Documents>/diffmicro-remote/<run>`): azimuthal averages, image means, time sequence and log by
  default, the spectra optionally (their number and total size are shown); then the Results page opens on that folder.
  Files are written as `<name>.part` and renamed when complete.
* Images: the image files of the remote `path_images` are listed over ssh; a frame is shown once copied into a local cache
  ("Fetch this frame", or "fetch on each change"). The remote `file_valid_images` (relative: from the remote work folder)
  is read over ssh (up to 64 MiB) and checked like a local one (0/1 per line, one per listed image file, same messages);
  its invalid files are marked in the browser. If it cannot be read the browser says why and shows no marks.
* Connection sharing (Linux and macOS; profile option "share one ssh connection", on by default; not available with the
  Windows OpenSSH client): the calls add `-o ControlMaster=auto -o ControlPath=<folder>/dmgui-%C -o ControlPersist=120`,
  so the listing, frames, status, stop and copies reuse one login; the background master connection ends 120 s after
  the last call. Control sockets in `$XDG_RUNTIME_DIR`, else `<temp>/dmgui-ssh-<uid>` (mode 0700). If a call fails
  because of the sharing (socket cannot be created, master gone, an old OpenSSH without `%C`), it is repeated without
  it and the sharing stays off for that computer until the GUI is closed ("Test connection" says so). The start of a run
  never uses the sharing (it is not repeated after a failure).
* Not done: Windows as the GUI side is untested (the remote side must be POSIX).

**Input** 
The input images are the files of one folder (`path_images`) whose names end with `.tif`, `.tiff` or `.png` (any case);
other files in the folder are ignored. They are sorted by the last number in the name (ex: image_0000, image_0001...
image_0010, ...; names without a number count as 0, files with the same number are sorted by name).
Only lossless standard formats are read: TIFF and PNG, 8 or 16-bit **unsigned integer grayscale** (16-bit values up to
65535). JPEG is not accepted (lossy compression changes the pixel values), nor any other format. Colour (RGB / RGBA),
palette, grey + alpha, signed-integer, 32-bit and floating-point images are not converted: the run ends with an error
that names the file (exit code 2); convert such a series to 8 or 16-bit grayscale TIFF or PNG first. A folder may
mix TIFF and PNG files (`--check` and the GUI warn, since this is often a converted copy left next to the originals:
all the files are used). A TIFF series and its lossless PNG copy give identical results.
All the images of a series must have the size and bit depth of the first one: an image that differs (or has another depth) ends the run with an error that names the file and both sizes (exit code 2). The check is made when each image is read, not by `--check`, which reads only the first image.

**Output**
The program outputs the structure function $`d(m)`$ and their azimuthal average in a dedicated output folder specified by the user.
Azimuthal averages (`_dinamics.mat`) written by versions before December 2026 sampled only the diagonal sub-pixels of each
pixel when sharing it between neighbouring rings (slightly different ring weights), so old and new `_dinamics.mat` differ
slightly (typically below 1 %, up to a few % for single bins); the spectra are unchanged.
A log file is created after execution of the program which contains some informations on the run, for example execution time, etc ... .

**Usage**
The program needs a configuration file (`user.txt`, see `diffmicro/user.txt` and `diffmicro/format/dmf_config.h`) given on
the command line: `diffmicro user.txt`. It can be prepared with `diffmicro-gui` (or any text editor), and the program can be
run from scripts, MATLAB, Python, a cluster queue. Do not use spaces in the paths.

`diffmicro user.txt` with a valid file containing `start 1` runs without opening any window and without waiting for the user,
also on a machine without a display; an invalid file stops the program with an error (exit code 1) and is not modified.
The program opens no window. The requests that opened the OpenCV windows of earlier versions are answered with a message
pointing to `diffmicro-gui` and exit code 1 (`@error` and `@done status=invalid` with `--progress`): `diffmicro` without a
configuration file, `diffmicro --gui [user.txt]`, a file with `start 0` (write `start 1`, or add `--set start=1`, to run it
with the program; `diffmicro-gui user.txt` opens it in the GUI). `GRAPH_MODE 1` (graphs during the run) prints a warning
("graphs are shown live by diffmicro-gui (run it in this program)") and the run proceeds without graphs, with the same
outputs. Both fields are still read and written, so older files stay valid (`--check` adds a note for each).
`diffmicro --help` lists the options.

Command-line options (`diffmicro --help`):

* `--check user.txt` loads and validates the file only: it prints the errors, or `configuration valid` with the derived
  values (number of images after `images_interval`, effective `number_of_averages`, `delay_max`, output file names).
  Nothing is computed or written; exit code 0 (valid) or 1 (invalid).
* `--set field=value` replaces a field of the file for this run, without modifying the file (repeatable,
  e.g. `--set delay_max=500 --set images_interval=1,100`).
* `--progress` writes machine-readable lines on the standard output, for programs that drive diffmicro (see below).
* `--stop-file <path>` stops the run as SIGTERM does (exit code 3, temporary files removed, earlier results kept) as soon
  as the file `<path>` exists (checked every 0.1 s by a thread of the program; diffmicro never creates or removes it).
  For programs that cannot send signals: diffmicro-gui uses it on Windows.
* `--no-wait` is accepted for compatibility (the program never waits for a key).
* `--version` prints the version (`git describe` of the sources at build time), `--help` the usage.

The values of `user.txt` are checked before the run: every field must have the expected form and range (whole numbers
written with digits only, flags 0 or 1, `frequency_max` >= 1, thread numbers >= 1, existing folders, ...).
Each problem is reported with the field name and the line; the run does not start (exit code 1).
The rules are listed in `diffmicro/format/dmf_config.h` (`dmf::validate_config`, the single implementation used by the
runs, `--check` and diffmicro-gui).

Exit codes: 0 ok, 1 invalid configuration or command line, 2 runtime error (CUDA, memory allocation, reading or
writing files), 3 stopped by the user.

Stopping a run: SIGINT or SIGTERM (Ctrl-C; on Windows Ctrl-C or Ctrl-Break, e.g. `GenerateConsoleCtrlEvent` on a
process started with `CREATE_NEW_PROCESS_GROUP`), or the creation of the `--stop-file`, is acted upon at the next safe
point (every image or batch of images). A second signal terminates the program at once.

Output files are replaced only by a complete run: a run writes all its outputs (spectra, `_dinamics.mat`,
`_average.vet`, `_time_sequence.txt`, `_log.txt`) under temporary names `<final name>.part` in the output folder and
renames them to their final names only at the end of a successful run, the log last (each rename replaces an older
file of the same name at once). A stopped run (exit code 3) or a run ended by a runtime error (exit code 2) deletes only
its own temporary files (`.part` and the `_spectrum_<lag>_partial.tmp` files of the time-correlation mode): the results
of earlier runs in the output folder are not touched. If one of the final renames fails (exit code 2), the files
already renamed (listed on the standard error and in the `@result` lines) hold the new results and the others keep
their previous content. `.part` / `_partial.tmp` files can only be left by a process that was killed (SIGKILL, power
loss); they can be deleted.

Machine-readable output (`--progress`), one complete line each, flushed; all other lines are text for people:

    @progress stage=<load|fft|correlation|azimuthal|write> done=<n> total=<N>
    @result kind=<spectra|azimuthal|means|time_sequence|log> file=<path>
    @error msg=<text>
    @done status=<ok|invalid|error|stopped>

Within a stage `done` never decreases; the first line of each stage and the line with `done = total` are always written,
the others are limited to about 20 per second. `file=` and `msg=` extend to the end of the line. `@done` is the last line.
`@result` is written when the file has its final name, i.e. all `@result` lines of a successful run come at its end,
after the final renames.
Details in `diffmicro/diffmicro_progress.h`.

**License**
Diffmicro is free software: it can be redistributed or modified under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
Diffmicro is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
A copy of the GNU General Public License is distributed along with Diffmicro, and can be seen at: <https://www.gnu.org/licenses/>.

**Cite**
If you wish to cite this program in your work the file "citation_diffmicro.bib" contains all the relevant citations in Bibtex format.
