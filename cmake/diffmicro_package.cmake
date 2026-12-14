# Install rules and CPack packages of diffmicro (included at the end of the top-level CMakeLists.txt).
#
#   cmake --install build --prefix <folder>         the programs, README, LICENSE (and the bundled libraries, below)
#   cd build && cpack                               Linux: diffmicro-<version>-Linux.tar.gz (cpack -G DEB: a .deb)
#                                                   Windows: a ZIP, and an NSIS installer if makensis is found
#
# Layout (Linux):  bin/diffmicro, bin/diffmicro-gui, bin/qt.conf, lib/ (bundled libraries), lib/qt6/plugins/,
#                  share/doc/diffmicro/ (README.md, LICENSE, BUNDLED_LIBRARIES.txt)
# Layout (Windows): bin/ (programs, DLLs, Qt plugins from windeployqt), doc/
#
# DIFFMICRO_BUNDLE_LIBS (default ON): the libraries the programs load are copied into the package, so that it runs
# without the build environment (e.g. the micromamba env) and without LD_LIBRARY_PATH: CUDA runtime and cuFFT, FFTW,
# OpenCV (core, imgproc, imgcodecs and their codecs), Qt 6 and the Qt plugins the GUI needs, libstdc++ / libgcc_s of the
# toolchain. Linux: the programs get RPATH $ORIGIN/../lib (no launcher script). Libraries of the system folders (/lib,
# /usr/lib, /lib64, ...) are not copied, nor those that must match the computer: the C library, the NVIDIA driver
# (libcuda), OpenGL / EGL (libglvnd, Mesa / driver), X11 / xcb core, fontconfig / freetype (list:
# DIFFMICRO_BUNDLE_EXCLUDE; same choice as the AppImage exclude list). The target computer needs an NVIDIA driver for
# the GPU paths (the CPU paths and the GUI start without one), a glibc not older than the build one, and the usual
# desktop libraries (libGL, libX11, libxcb, fontconfig) for the GUI.
# Licences of the bundled libraries: CUDA runtime / cuFFT are redistributable under the NVIDIA CUDA EULA (Attachment A);
# Qt 6 LGPL v3 (dynamically linked, replaceable files in lib/); OpenCV Apache 2.0; FFTW GPL v2+ (diffmicro is GPL v3+,
# compatible). BUNDLED_LIBRARIES.txt lists every copied file with its conda package, version and licence when the
# build used a conda environment.
# OFF: only the programs are installed; they then find the libraries as at build time (system packages, or the
# environment through the RPATH given with -DCMAKE_EXE_LINKER_FLAGS).

include(GNUInstallDirs)

option(DIFFMICRO_BUNDLE_LIBS "Copy the run-time libraries (CUDA runtime, cuFFT, FFTW, OpenCV, Qt + plugins) into the installed tree / package" ON)
option(DIFFMICRO_INSTALL_QTFIGURE_DEV "Install the qtfigure static library and headers (for other programs)" OFF)
set(DIFFMICRO_BUNDLE_EXCLUDE
  "^ld-linux" "^libc\\.so" "^libm\\.so" "^libdl\\.so" "^libpthread\\.so" "^librt\\.so" "^libresolv\\.so" "^libutil\\.so"
  "^libanl\\.so" "^libnsl\\.so" "^libmvec\\.so"
  "^libcuda\\.so" "^libnvidia-" "^libnvcuvid" "^libnvoptix"
  "^libGL\\.so" "^libEGL\\.so" "^libGLX\\.so" "^libGLdispatch\\.so" "^libOpenGL\\.so" "^libGLESv[12]" "^libdrm\\.so" "^libgbm\\.so"
  "^libX11\\.so" "^libX11-xcb\\.so" "^libxcb\\.so\\.1$" "^libfontconfig\\.so" "^libfreetype\\.so"
  CACHE STRING "Regular expressions (file names) of libraries never copied into the package (Linux)")

if(WIN32)
  set(DIFFMICRO_DOC_DIR doc)
else()
  set(DIFFMICRO_DOC_DIR ${CMAKE_INSTALL_DOCDIR})
endif()

# ---- programs and documents ---------------------------------------------------------------------------
set(DIFFMICRO_INSTALLED_PROGRAMS diffmicro)
if(TARGET diffmicro-gui)
  list(APPEND DIFFMICRO_INSTALLED_PROGRAMS diffmicro-gui)
endif()
if(DIFFMICRO_BUNDLE_LIBS AND NOT WIN32)
  # RPATH of the installed programs = $ORIGIN/../lib only, set by diffmicro_bundle.cmake (file(RPATH_SET) replaces
  # the whole entry, also an RPATH given in the linker flags, which CMake's own install rewriting refuses). The build
  # RPATH gets $ORIGIN/../lib too, so that the entry exists and is long enough; CMake leaves it alone at install.
  set_property(TARGET ${DIFFMICRO_INSTALLED_PROGRAMS} APPEND PROPERTY BUILD_RPATH "$ORIGIN/../lib")
  set(CMAKE_SKIP_INSTALL_RPATH ON)
endif()
install(TARGETS ${DIFFMICRO_INSTALLED_PROGRAMS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(WIN32)
  # MSVC run-time DLLs next to the programs
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ${CMAKE_INSTALL_BINDIR})
  include(InstallRequiredSystemLibraries)
endif()
install(FILES README.md LICENSE citation_diffmicro.bib packaging/THIRD_PARTY_NOTICES.md DESTINATION ${DIFFMICRO_DOC_DIR})
install(FILES diffmicro/user.txt DESTINATION ${DIFFMICRO_DOC_DIR} RENAME user_example.txt)

if(DIFFMICRO_INSTALL_QTFIGURE_DEV AND TARGET qtfigure)
  install(TARGETS qtfigure qcustomplot ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY qtfigure/src/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/qtfigure FILES_MATCHING PATTERN "*.h")
  install(FILES third_party/qcustomplot/qcustomplot.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/qtfigure)
  install(FILES qtfigure/README.md DESTINATION ${DIFFMICRO_DOC_DIR}/qtfigure)
endif()

# ---- bundled libraries --------------------------------------------------------------------------------
if(DIFFMICRO_BUNDLE_LIBS)
  # Qt plugins of the GUI (platforms: xcb for X11 / XWayland, offscreen, minimal; images; icons; input methods)
  set(DIFFMICRO_QT_PLUGIN_DIR "")
  if(TARGET diffmicro-gui)
    if(QT6_INSTALL_PREFIX AND QT6_INSTALL_PLUGINS AND EXISTS "${QT6_INSTALL_PREFIX}/${QT6_INSTALL_PLUGINS}")
      set(DIFFMICRO_QT_PLUGIN_DIR "${QT6_INSTALL_PREFIX}/${QT6_INSTALL_PLUGINS}")
    endif()
  endif()
  if(WIN32)
    # windeployqt (Qt's tool) copies the Qt DLLs and plugins next to diffmicro-gui.exe; the other DLLs (CUDA, FFTW,
    # OpenCV, ...) are copied by diffmicro_bundle.cmake. Untested: no Windows build here.
    find_program(DIFFMICRO_WINDEPLOYQT windeployqt windeployqt6
      HINTS "${QT6_INSTALL_PREFIX}/bin" "${QT6_INSTALL_PREFIX}/Library/bin" "${Qt6_DIR}/../../../bin")
  endif()
  set(DIFFMICRO_BUNDLE_SEARCH_DIRS "")
  foreach(p ${CMAKE_PREFIX_PATH})
    list(APPEND DIFFMICRO_BUNDLE_SEARCH_DIRS "${p}/lib" "${p}/bin" "${p}/Library/bin")
  endforeach()
  if(CUDAToolkit_LIBRARY_DIR)
    list(APPEND DIFFMICRO_BUNDLE_SEARCH_DIRS "${CUDAToolkit_LIBRARY_DIR}")
  endif()
  if(CUDAToolkit_BIN_DIR)
    list(APPEND DIFFMICRO_BUNDLE_SEARCH_DIRS "${CUDAToolkit_BIN_DIR}")
  endif()
  set(_progs "")
  foreach(t ${DIFFMICRO_INSTALLED_PROGRAMS})
    list(APPEND _progs "$<TARGET_FILE:${t}>")
  endforeach()
  # (bracket arguments: the values are written as they are, regular expressions included)
  install(CODE "
    set(DMB_PROGRAMS [==[${_progs}]==])
    set(DMB_PROGRAM_NAMES [==[${DIFFMICRO_INSTALLED_PROGRAMS}]==])
    set(DMB_BINDIR [==[${CMAKE_INSTALL_BINDIR}]==])
    set(DMB_LIBDIR [==[lib]==])
    set(DMB_DOCDIR [==[${DIFFMICRO_DOC_DIR}]==])
    set(DMB_QT_PLUGIN_DIR [==[${DIFFMICRO_QT_PLUGIN_DIR}]==])
    set(DMB_EXCLUDE [==[${DIFFMICRO_BUNDLE_EXCLUDE}]==])
    set(DMB_SEARCH_DIRS [==[${DIFFMICRO_BUNDLE_SEARCH_DIRS}]==])
    set(DMB_WINDEPLOYQT [==[${DIFFMICRO_WINDEPLOYQT}]==])
    set(DMB_WIN32 [==[${WIN32}]==])
  ")
  install(SCRIPT ${CMAKE_CURRENT_LIST_DIR}/diffmicro_bundle.cmake)
endif()

# ---- CPack --------------------------------------------------------------------------------------------
# version from "git describe" (v.3.1-63-gabcdef -> 3.1.63), 3.1.0 without git
set(DIFFMICRO_PACKAGE_VERSION "3.1.0")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --tags --match "v.*" --long
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE _desc RESULT_VARIABLE _rc
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_rc EQUAL 0 AND _desc MATCHES "^v\\.([0-9]+)\\.([0-9]+)-([0-9]+)-g")
    set(DIFFMICRO_PACKAGE_VERSION "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
  endif()
endif()
set(CPACK_PACKAGE_NAME "diffmicro")
set(CPACK_PACKAGE_VENDOR "diffmicro (G. Cerchiari, M. Norouzisadeh)")
set(CPACK_PACKAGE_VERSION "${DIFFMICRO_PACKAGE_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Differential dynamic microscopy on CPU and GPU (command line and Qt interface)")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/giovanni-cerchiari/diffmicro")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "diffmicro")
set(CPACK_PACKAGE_EXECUTABLES "diffmicro-gui;diffmicro-gui")
set(CPACK_STRIP_FILES OFF)
if(WIN32)
  find_program(DIFFMICRO_MAKENSIS makensis)
  if(DIFFMICRO_MAKENSIS)
    set(CPACK_GENERATOR "ZIP;NSIS")
  else()
    set(CPACK_GENERATOR "ZIP")
  endif()
  set(CPACK_NSIS_MODIFY_PATH ON)
  set(CPACK_NSIS_DISPLAY_NAME "diffmicro")
  set(CPACK_NSIS_MUI_FINISHPAGE_RUN "diffmicro-gui.exe")
else()
  set(CPACK_GENERATOR "TGZ")
  set(CPACK_SET_DESTDIR OFF)
  # cpack -G DEB: installs under /opt/diffmicro (self-contained tree, as the archive)
  set(CPACK_DEBIAN_PACKAGE_MAINTAINER "diffmicro developers")
  set(CPACK_DEBIAN_PACKAGE_SECTION "science")
  set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
  # glibc: the programs built with the conda sysroot of environment.yml (2.39) need GLIBC_2.38 (objdump -T); the bundled
  # libraries need less. Set DIFFMICRO_DEB_MIN_GLIBC for other toolchains.
  set(DIFFMICRO_DEB_MIN_GLIBC "2.38" CACHE STRING "libc6 version required by the .deb package")
  set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= ${DIFFMICRO_DEB_MIN_GLIBC}), libgl1, libegl1, libx11-6, libxcb1, libfontconfig1, libfreetype6")
  set(CPACK_DEBIAN_PACKAGE_RECOMMENDS "nvidia-driver | libcuda1")
  set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
  set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_LIST_DIR}/diffmicro_cpack_options.cmake")   # DEB: /opt/diffmicro
endif()
set(CPACK_SOURCE_GENERATOR "TGZ")
set(CPACK_SOURCE_IGNORE_FILES "/\\\\.git/" "/build[^/]*/" "/doc/html/" "/doc/latex/")
include(CPack)
