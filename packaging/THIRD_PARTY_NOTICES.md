# Third-party software in the diffmicro packages

diffmicro is free software under the GNU General Public License v3 or later (`LICENSE`).
The binary packages made with `cpack` (`DIFFMICRO_BUNDLE_LIBS=ON`, see `cmake/diffmicro_package.cmake`) contain, next to
diffmicro, the shared libraries the programs load. `BUNDLED_LIBRARIES.txt` (same folder) lists every copied file with
the package it comes from, its version and licence (conda-forge metadata of the build environment).

| Component | Licence | Notes |
|---|---|---|
| NVIDIA CUDA runtime (`libcudart`), cuFFT (`libcufft`) | NVIDIA CUDA Toolkit End User License Agreement | redistributable with an application under Attachment A of the EULA (https://docs.nvidia.com/cuda/eula/). The NVIDIA driver (`libcuda`) is not included. |
| Qt 6 (Core, Gui, Widgets, PrintSupport, Svg, DBus, XcbQpa, plugins) | GNU LGPL v3 | dynamically linked; the files in `lib/` (Windows: `bin/`) can be replaced by other builds of the same Qt version. Source: https://download.qt.io/official_releases/qt/ ; licence: https://www.gnu.org/licenses/lgpl-3.0.html |
| QCustomPlot 2.1.1 (in diffmicro-gui, `third_party/qcustomplot`) | GNU GPL v3 | Emanuel Eichhammer, https://www.qcustomplot.com |
| OpenCV (core, imgproc, imgcodecs) and its image codecs (libtiff, libpng, libjpeg-turbo, libwebp, OpenEXR, ...) | Apache 2.0 (OpenCV); permissive licences (codecs, see BUNDLED_LIBRARIES.txt) | https://opencv.org |
| FFTW 3 | GNU GPL v2 or later | http://fftw.org ; compatible with diffmicro's GPL v3 |
| GCC run-time libraries (libstdc++, libgcc_s, libgomp, libquadmath, libgfortran) | GPL v3 with the GCC Runtime Library Exception | |
| Other libraries (ICU, glib, zstd, ...) | see BUNDLED_LIBRARIES.txt | sources: https://github.com/conda-forge/<package>-feedstock |

Not included (taken from the computer): the C library, the NVIDIA driver, OpenGL / EGL, X11 / xcb core, fontconfig /
freetype.

Before a public release, the licence texts of the bundled components (LGPL v3, Apache 2.0, the NVIDIA EULA, the
permissive licences of the codecs) should be added to the package; the conda environment of the build does not keep
them (they are in the conda package cache, `pkgs/<package>/info/licenses`).
