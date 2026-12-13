# Cross-platform build for diffmicro (Linux / Windows).
# CMake is the primary build. The Visual Studio solution (diffmicro.sln) builds the same program as one project.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# Dependencies: CUDA toolkit (cudart, cufft), FFTW3 (double + float + threads), OpenCV (core, imgproc, imgcodecs;
# highgui only with DIFFMICRO_WITH_OPENCV_GUI=ON).
# Optional: MATLAB engine for the final plot (-DDIFFMICRO_WITH_MATLAB=ON).
#
# -DDIFFMICRO_WITH_OPENCV_GUI=OFF builds a command-line-only program (no OpenCV highgui, no windows):
# "diffmicro user.txt" with "start 1" is the only way to run it (GRAPH_MODE 1 runs without graphs).
# -DDIFFMICRO_BUILD_DEMOS=ON also builds the old demo / test programs of the source tree.

cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)   # the GPU(s) of the build machine
  else()
    set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
  endif()
endif()

project(diffmicro LANGUAGES CXX CUDA)

option(DIFFMICRO_WITH_MATLAB "Plot the azimuthal averages through the MATLAB engine at the end of the run" OFF)
option(DIFFMICRO_WITH_OPENCV_GUI "Old OpenCV configuration window and GRAPH_MODE displays (needs OpenCV highgui)" ON)
option(DIFFMICRO_BUILD_TESTS "Tests (CTest): diffmicro_format library, command-line runs on testdata" ON)
option(DIFFMICRO_BUILD_DEMOS "Old demo and test programs of the source tree (not needed by diffmicro)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
if(DIFFMICRO_WITH_OPENCV_GUI)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
else()
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
endif()
find_package(Threads REQUIRED)

# ---- FFTW3 (double, float, threads) -------------------------------------------
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_FFTW3 QUIET fftw3)
endif()
find_path(FFTW3_INCLUDE_DIR fftw3.h HINTS ${PC_FFTW3_INCLUDE_DIRS})
find_library(FFTW3_LIB         NAMES fftw3 libfftw3-3       HINTS ${PC_FFTW3_LIBRARY_DIRS})
find_library(FFTW3F_LIB        NAMES fftw3f libfftw3f-3     HINTS ${PC_FFTW3_LIBRARY_DIRS})
find_library(FFTW3_THREADS_LIB NAMES fftw3_threads          HINTS ${PC_FFTW3_LIBRARY_DIRS})
if(NOT FFTW3_INCLUDE_DIR OR NOT FFTW3_LIB OR NOT FFTW3F_LIB)
  message(FATAL_ERROR "FFTW3 not found (need fftw3.h, libfftw3 and libfftw3f). "
                      "Debian/Ubuntu: apt install libfftw3-dev")
endif()
set(FFTW3_LIBRARIES ${FFTW3_LIB} ${FFTW3F_LIB})
if(FFTW3_THREADS_LIB)
  # on Windows the threads API is part of libfftw3-3.dll
  list(PREPEND FFTW3_LIBRARIES ${FFTW3_THREADS_LIB})
endif()

# ---- sources -----------------------------------------------------------------
# Targets:
#   diffmicro_format   static library, plain C++17 without CUDA / FFTW / OpenCV: user.txt (read, write, validate)
#                      and readers of the output files (diffmicro/format/, namespace dmf). Used by the program and
#                      by programs that prepare configurations or read results (GUI).
#   diffmicro_core     static library: the computation (CPU/GPU paths, FFTs, azimuthal averages, image loading,
#                      progress / stop / output files). No main(), no OpenCV GUI (displays through diffmicro_display.h).
#   diffmicro_display_opencv  static library (DIFFMICRO_WITH_OPENCV_GUI only): the OpenCV figure library display_opencv/
#   diffmicro          the command-line program: main() + core; with DIFFMICRO_WITH_OPENCV_GUI also the old
#                      configuration window and the GRAPH_MODE displays
#   demo programs      optional (DIFFMICRO_BUILD_DEMOS), see below
set(SRC diffmicro)
set(CORE_CXX_SOURCES
  ${SRC}/correlation_cpu.cpp
  ${SRC}/correlation_function_selection.cpp
  ${SRC}/cpp-routine/angular_avg.cpp
  ${SRC}/cpp-routine/dir.cpp
  ${SRC}/cpp-routine/prep_matrix.cpp
  ${SRC}/cpp-routine/prep_string.cpp
  ${SRC}/cpp-routine/prep_vet.cpp
  ${SRC}/cuda_check.cpp
  ${SRC}/diffmicro_display.cpp
  ${SRC}/diffmicro_engine.cpp
  ${SRC}/diffmicro_io.cpp
  ${SRC}/diffmicro_io_load.cpp
  ${SRC}/diffmicro_log.cpp
  ${SRC}/diffmicro_progress.cpp
  ${SRC}/diffmicro_run.cpp
  ${SRC}/diffmicro_valid_images.cpp
  ${SRC}/power_spectra.cpp
  ${SRC}/radial_storage_lut.cpp
  ${SRC}/stdafx.cpp
  ${SRC}/timeavg_by_correlation.cpp
)
# compiled with nvcc in the Visual Studio project ("CudaCompile")
set(CORE_CUDA_SOURCES
  ${SRC}/correlation.cu
  ${SRC}/cpp-routine/cuda_init.cu
  ${SRC}/timecorr_gpu.cu
)
# OpenCV figure library (windows, plots, controls), used by the old GUI and by some demos
set(DISPLAY_OPENCV_SOURCES
  ${SRC}/display_opencv/analysis_opencv.cpp
  ${SRC}/display_opencv/button_opencv.cpp
  ${SRC}/display_opencv/configure_gui_opencv.cpp
  ${SRC}/display_opencv/control_opencv.cpp
  ${SRC}/display_opencv/figure_opencv.cpp
  ${SRC}/display_opencv/keyboard_opencv.cpp
  ${SRC}/display_opencv/marker_draw_opencv.cpp
  ${SRC}/display_opencv/minmax_trackbar_opencv.cpp
  ${SRC}/display_opencv/mouse_opencv.cpp
  ${SRC}/display_opencv/overlay_opencv.cpp
  ${SRC}/display_opencv/single_value_trackbar_opencv.cpp
  ${SRC}/display_opencv/textbox_opencv.cpp
  ${SRC}/display_opencv/trackbar_opencv.cpp
  ${SRC}/display_opencv/window_control_opencv.cpp
  ${SRC}/display_opencv/window_display_opencv.cpp
  ${SRC}/display_opencv/window_history_opencv.cpp
)
# old OpenCV GUI of the program: configuration window and GRAPH_MODE displays
# (diffmicro_ui.cpp/.h, an unused older declaration of the configuration class, is not built)
set(CLI_GUI_SOURCES
  ${SRC}/diffmicro_config_window.cpp
  ${SRC}/diffmicro_display_opencv.cpp
  ${SRC}/diffmicro_io_allsetted.cpp
  ${SRC}/diffmicro_io_initialization.cpp
)

set(FORMAT_SOURCES
  ${SRC}/format/dmf_config.cpp
  ${SRC}/format/dmf_outputs.cpp
)

# ---- diffmicro_format -----------------------------------------------------------
# no dependency: only the C++ standard library (and dirent / the bundled win_dirent.h)
add_library(diffmicro_format STATIC ${FORMAT_SOURCES})
target_include_directories(diffmicro_format PUBLIC ${SRC}/format)
target_compile_features(diffmicro_format PUBLIC cxx_std_17)
target_compile_definitions(diffmicro_format PRIVATE $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)

# flags shared by the targets that compile diffmicro sources
add_library(diffmicro_build_flags INTERFACE)
target_compile_definitions(diffmicro_build_flags INTERFACE $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)
# the code base predates -Wall cleanliness: keep the build log readable
target_compile_options(diffmicro_build_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177,--diag_suppress=550 -Wno-deprecated-gpu-targets>)

# ---- diffmicro_core -----------------------------------------------------------
add_library(diffmicro_core STATIC ${CORE_CXX_SOURCES} ${CORE_CUDA_SOURCES})
target_include_directories(diffmicro_core PUBLIC
  ${SRC} ${SRC}/cpp-routine
  ${FFTW3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
# OpenCV: core, imgproc, imgcodecs only (image loading); highgui is linked by the GUI targets
target_link_libraries(diffmicro_core PUBLIC
  diffmicro_format
  CUDA::cudart CUDA::cufft
  opencv_core opencv_imgproc opencv_imgcodecs ${FFTW3_LIBRARIES} Threads::Threads
  PRIVATE diffmicro_build_flags)
if(DIFFMICRO_WITH_MATLAB)
  find_package(Matlab REQUIRED COMPONENTS ENG_LIBRARY MX_LIBRARY)
  target_compile_definitions(diffmicro_core PRIVATE DIFFMICRO_WITH_MATLAB)
  target_include_directories(diffmicro_core PRIVATE ${Matlab_INCLUDE_DIRS})
  target_link_libraries(diffmicro_core PUBLIC ${Matlab_ENG_LIBRARY} ${Matlab_MX_LIBRARY})
endif()

# ---- OpenCV figure library ------------------------------------------------------
if(DIFFMICRO_WITH_OPENCV_GUI OR DIFFMICRO_BUILD_DEMOS)
  if(NOT DIFFMICRO_WITH_OPENCV_GUI)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
  endif()
  add_library(diffmicro_display_opencv STATIC ${DISPLAY_OPENCV_SOURCES})
  target_include_directories(diffmicro_display_opencv PUBLIC ${SRC}/display_opencv)
  # uses global_define.h and the string / directory routines of the core
  target_link_libraries(diffmicro_display_opencv PUBLIC diffmicro_core opencv_highgui PRIVATE diffmicro_build_flags)
endif()

# ---- diffmicro (command line) ----------------------------------------------------
add_executable(diffmicro ${SRC}/diffmicro.cpp)
target_link_libraries(diffmicro PRIVATE diffmicro_core diffmicro_build_flags)
if(DIFFMICRO_WITH_OPENCV_GUI)
  target_sources(diffmicro PRIVATE ${CLI_GUI_SOURCES})
  target_compile_definitions(diffmicro PRIVATE DIFFMICRO_WITH_OPENCV_GUI)
  target_link_libraries(diffmicro PRIVATE diffmicro_display_opencv)
endif()

# version string (diffmicro --version): "git describe" of the sources, regenerated at every build
# (the header is rewritten only when the description changes). Without git: a fixed text.
set(DIFFMICRO_VERSION_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/diffmicro_version_git.h)
add_custom_target(diffmicro_version
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${DIFFMICRO_VERSION_HEADER}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/diffmicro_version.cmake
  BYPRODUCTS ${DIFFMICRO_VERSION_HEADER}
  COMMENT "diffmicro version from git describe")
# used by diffmicro_version() in diffmicro_progress.cpp
add_dependencies(diffmicro_core diffmicro_version)
target_compile_definitions(diffmicro_core PRIVATE DIFFMICRO_HAVE_VERSION_HEADER)
target_include_directories(diffmicro_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# ---- demo and test programs (not part of diffmicro) -------------------------------
# Old development programs. Their main() was renamed (e.g. popo_main) when they were part of the
# Visual Studio project of diffmicro; here each one is built as its own program with that function as main().
if(DIFFMICRO_BUILD_DEMOS)
  # function_name: the renamed main() of the file
  function(diffmicro_demo name file function_name)
    add_executable(${name} ${file})
    target_compile_definitions(${name} PRIVATE ${function_name}=main)
    target_link_libraries(${name} PRIVATE diffmicro_core diffmicro_build_flags ${ARGN})
  endfunction()
  # not built, they do not compile (older than the current code, not fixed):
  #   Test_CPUvsGPU.cpp (lll_main): uses functions that no longer exist (initilize_display, close_display,
  #                                 diffmicro_user_interface::variables_to_gui, start_gui with 2 arguments)
  #   test_img_to_dev.cpp (zdf_main): passes unsigned long long to INDEX& (std::uint64_t) arguments
  #   test_Cpu_Gpu.cpp (popo_main), cpu_gpu_load_next.cpp (dfd_main), memory_managment_timeseries_demo.cpp (ddd_main),
  #   timeavg_correlation_gpu.cpp (sdsdf_main): written on the global state of the computation (useri, deviceProp,
  #                                 s_*, dev_*, cuda_init()), which is now the run context dm_context
  #                                 (diffmicro_context.h); the engine (diffmicro_engine.h) is the API for programs
  diffmicro_demo(diffmicro_timeavg_by_correlation_demo ${SRC}/timeavg_by_correlation_demo.cpp dd_main diffmicro_display_opencv)
  add_executable(diffmicro_prova_opencv ${SRC}/display_opencv/prova_opencv.cpp)
  target_link_libraries(diffmicro_prova_opencv PRIVATE diffmicro_display_opencv diffmicro_build_flags)
endif()

# ---- tests (ctest) -----------------------------------------------------------------
# DIFFMICRO_TESTDATA_DIR: folder with the test images and reference outputs (testdata/brownian_128, cfg_*.txt,
# conv_after/<case>); not part of the repository. Default: ../testdata next to the source tree, if present.
# The tests that need it are skipped without it.
if(DIFFMICRO_BUILD_TESTS)
  enable_testing()
  if(NOT DEFINED DIFFMICRO_TESTDATA_DIR AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../testdata/brownian_128)
    set(DIFFMICRO_TESTDATA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../testdata)
  endif()
  set(DIFFMICRO_TESTDATA_DIR "${DIFFMICRO_TESTDATA_DIR}" CACHE PATH "testdata folder for the tests (optional)")

  # the format library alone (no CUDA / FFTW / OpenCV)
  add_executable(test_format tests/format/test_format.cpp)
  target_link_libraries(test_format PRIVATE diffmicro_format)
  add_test(NAME format
    COMMAND test_format ${CMAKE_CURRENT_BINARY_DIR}/test_work/format ${CMAKE_CURRENT_SOURCE_DIR}/tests/format/ref
            ${DIFFMICRO_TESTDATA_DIR})

  # headless runs of the program on brownian_128 (CPU paths), outputs compared with the reference outputs
  if(DIFFMICRO_TESTDATA_DIR)
    foreach(case tc_cpu fifo_cpu)
      add_test(NAME cli_${case}
        COMMAND ${CMAKE_COMMAND} -DBIN=$<TARGET_FILE:diffmicro> -DCFG=${DIFFMICRO_TESTDATA_DIR}/cfg_${case}.txt
                -DREF=${DIFFMICRO_TESTDATA_DIR}/conv_after/${case} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/test_work/cli_${case}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run.cmake)
    endforeach()
    add_test(NAME cli_check_invalid
      COMMAND ${CMAKE_COMMAND} -DBIN=$<TARGET_FILE:diffmicro> -DCFG=${DIFFMICRO_TESTDATA_DIR}/cfg_tc_cpu.txt
              -DOUT=${CMAKE_CURRENT_BINARY_DIR}/test_work/cli_check_invalid -DINVALID=1
              -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run.cmake)
    # the library API (diffmicro_engine.h) without the program: repeated runs in one process, live views, stop, one run
    # at a time, invalid configuration (tests/engine/test_engine.cpp; GPU cases skipped without a CUDA device)
    add_executable(test_engine tests/engine/test_engine.cpp)
    target_link_libraries(test_engine PRIVATE diffmicro_core diffmicro_build_flags)
    foreach(group repeat live stop busy invalid)
      add_test(NAME engine_${group}
        COMMAND test_engine ${CMAKE_CURRENT_BINARY_DIR}/test_work/engine_${group} ${DIFFMICRO_TESTDATA_DIR} ${group})
      set_tests_properties(engine_${group} PROPERTIES TIMEOUT 900
        ENVIRONMENT_MODIFICATION "DISPLAY=unset:;WAYLAND_DISPLAY=unset:;DIFFMICRO_LEGACY_TIMECORR=unset:;DIFFMICRO_TC_GROUP_FREQS=unset:")
    endforeach()
    # CUDA / cuFFT failures in the FIFO GPU and legacy time-correlation GPU paths, injected with an LD_PRELOAD library
    # (Linux; skipped without a usable GPU)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_library(cuda_fault_shim MODULE tests/cuda_faults/cuda_fault_shim.cpp)
      target_link_libraries(cuda_fault_shim PRIVATE ${CMAKE_DL_LIBS})
      add_test(NAME cli_cuda_faults
        COMMAND ${CMAKE_COMMAND} -DBIN=$<TARGET_FILE:diffmicro> -DSHIM=$<TARGET_FILE:cuda_fault_shim>
                -DDATA=${DIFFMICRO_TESTDATA_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/test_work/cli_cuda_faults
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_faults/cli_cuda_faults.cmake)
      set_tests_properties(cli_cuda_faults PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED: no usable CUDA device" TIMEOUT 900)
    endif()
  endif()
endif()

# ---- qtfigure (Qt 6 figure library, successor of display_opencv) ------------------------------------
# Separate library in qtfigure/ (no CUDA / FFTW / OpenCV / diffmicro headers), with its demo and tests; it also
# builds alone (cmake -S qtfigure). Needs Qt 6 Widgets, PrintSupport, Svg (Test for the tests).
find_package(Qt6 QUIET COMPONENTS Widgets PrintSupport Svg)
if(Qt6_FOUND)
  set(DIFFMICRO_QTFIGURE_DEFAULT ON)
else()
  set(DIFFMICRO_QTFIGURE_DEFAULT OFF)
endif()
option(DIFFMICRO_BUILD_QTFIGURE "qtfigure library, qtfigure_demo and its tests (needs Qt 6)" ${DIFFMICRO_QTFIGURE_DEFAULT})
if(DIFFMICRO_BUILD_QTFIGURE)
  set(QTFIGURE_BUILD_TESTS ${DIFFMICRO_BUILD_TESTS} CACHE BOOL "qtfigure tests (Qt Test, run offscreen)")
  add_subdirectory(qtfigure)
endif()

# ---- diffmicro-gui (Qt 6 interface: configuration, images, runs, results, live views) -----------------------------
# gui/: links Qt 6, qtfigure and diffmicro_format; runs the diffmicro program as a separate process, and with
# DIFFMICRO_GUI_INPROCESS also the computation in its own process (diffmicro_core). Built next to diffmicro (the GUI
# finds it there). Also builds alone (cmake -S gui), then without the in-process execution.
option(DIFFMICRO_BUILD_GUI "diffmicro-gui, the Qt 6 interface (needs Qt 6 and qtfigure)" ${DIFFMICRO_QTFIGURE_DEFAULT})
# execution model (b): diffmicro-gui runs the computation in a thread of its own process (live views); it then links
# diffmicro_core (CUDA, cuFFT, FFTW, OpenCV). OFF: diffmicro-gui links Qt, qtfigure and diffmicro_format only and runs
# the diffmicro program as a separate process (as when gui/ is built alone).
option(DIFFMICRO_GUI_INPROCESS "diffmicro-gui can run the computation in its own process, with live views (links diffmicro_core)" ON)
if(DIFFMICRO_BUILD_GUI)
  if(NOT DIFFMICRO_BUILD_QTFIGURE)
    message(FATAL_ERROR "DIFFMICRO_BUILD_GUI needs DIFFMICRO_BUILD_QTFIGURE (Qt 6)")
  endif()
  set(DMGUI_BUILD_TESTS ${DIFFMICRO_BUILD_TESTS} CACHE BOOL "diffmicro-gui tests (Qt Test, run offscreen)")
  set(DMGUI_INPROCESS ${DIFFMICRO_GUI_INPROCESS})
  add_subdirectory(gui)
endif()

# ---- documentation (Doxygen) ------------------------------------------------------------------------
# cmake --build build --target doc  ->  build/doc/html/index.html. Generated, not kept in the repository (it changes with
# every source change). Settings: the Doxyfile of the repository (which, run by hand from the source folder, writes into
# doc/, ignored by git); here only the input folders and the output folder are set.
find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
  set(DIFFMICRO_DOXYFILE ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.doc)
  file(WRITE ${DIFFMICRO_DOXYFILE}
    "@INCLUDE = \"${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile\"\n"
    "OUTPUT_DIRECTORY = \"${CMAKE_CURRENT_BINARY_DIR}/doc\"\n"
    "INPUT = \"${CMAKE_CURRENT_SOURCE_DIR}/diffmicro\" \"${CMAKE_CURRENT_SOURCE_DIR}/gui/src\" \"${CMAKE_CURRENT_SOURCE_DIR}/qtfigure/src\"\n"
    "STRIP_FROM_PATH = \"${CMAKE_CURRENT_SOURCE_DIR}\"\n"
    "WARN_LOGFILE = \"${CMAKE_CURRENT_BINARY_DIR}/doc/doxygen_warnings.txt\"\n")
  add_custom_target(doc
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/doc
    COMMAND Doxygen::doxygen ${DIFFMICRO_DOXYFILE}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Doxygen documentation in ${CMAKE_CURRENT_BINARY_DIR}/doc/html"
    VERBATIM)
else()
  add_custom_target(doc
    COMMAND ${CMAKE_COMMAND} -E echo "Doxygen was not found when this build folder was configured: install doxygen and run cmake again"
    COMMAND ${CMAKE_COMMAND} -E false
    VERBATIM)
endif()
