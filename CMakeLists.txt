# Cross-platform build for diffmicro (Linux / Windows).
# The Visual Studio solution (diffmicro.sln) is kept for reference; this file mirrors its source list.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# Dependencies: CUDA toolkit (cudart, cufft), FFTW3 (double + float + threads), OpenCV (core, imgproc, imgcodecs;
# highgui only with DIFFMICRO_WITH_OPENCV_GUI=ON).
# Optional: MATLAB engine for the final plot (-DDIFFMICRO_WITH_MATLAB=ON).
#
# -DDIFFMICRO_WITH_OPENCV_GUI=OFF builds a command-line-only program (no OpenCV highgui, no windows):
# "diffmicro user.txt" with "start 1" and "GRAPH_MODE 0" is the only way to run it.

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
set(SRC diffmicro)
set(CXX_SOURCES
  ${SRC}/correlation_cpu.cpp
  ${SRC}/correlation_function_selection.cpp
  ${SRC}/cpp-routine/angular_avg.cpp
  ${SRC}/cpp-routine/dir.cpp
  ${SRC}/cpp-routine/prep_matrix.cpp
  ${SRC}/cpp-routine/prep_string.cpp
  ${SRC}/cpp-routine/prep_vet.cpp
  ${SRC}/cpu_gpu_load_next.cpp
  ${SRC}/diffmicro.cpp
  ${SRC}/diffmicro_display.cpp
  ${SRC}/diffmicro_io.cpp
  ${SRC}/diffmicro_io_load.cpp
  ${SRC}/diffmicro_log.cpp
  ${SRC}/diffmicro_progress.cpp
  ${SRC}/diffmicro_valid_images.cpp
  ${SRC}/power_spectra.cpp
  ${SRC}/radial_storage_lut.cpp
  ${SRC}/stdafx.cpp
  ${SRC}/test_Cpu_Gpu.cpp
  ${SRC}/timeavg_by_correlation.cpp
)
# compiled with nvcc in the Visual Studio project ("CudaCompile")
set(CUDA_SOURCES
  ${SRC}/correlation.cu
  ${SRC}/cpp-routine/cuda_init.cu
  ${SRC}/timecorr_gpu.cu
)
# old OpenCV GUI (configuration window, GRAPH_MODE displays) and the demo code that uses its figures
set(GUI_CXX_SOURCES
  ${SRC}/diffmicro_io_allsetted.cpp
  ${SRC}/diffmicro_io_initialization.cpp
  ${SRC}/diffmicro_ui.cpp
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
  ${SRC}/timeavg_by_correlation_demo.cpp
)
set(GUI_CUDA_SOURCES
  ${SRC}/memory_managment_timeseries_demo.cpp
  ${SRC}/timeavg_correlation_gpu.cpp      # #includes timecorr_demo.cu, which is therefore not listed
)
set_source_files_properties(
  ${SRC}/memory_managment_timeseries_demo.cpp
  ${SRC}/timeavg_correlation_gpu.cpp
  PROPERTIES LANGUAGE CUDA)

if(DIFFMICRO_WITH_OPENCV_GUI)
  add_executable(diffmicro ${CXX_SOURCES} ${CUDA_SOURCES} ${GUI_CXX_SOURCES} ${GUI_CUDA_SOURCES})
  target_compile_definitions(diffmicro PRIVATE DIFFMICRO_WITH_OPENCV_GUI)
  target_include_directories(diffmicro PRIVATE ${SRC}/display_opencv)
else()
  add_executable(diffmicro ${CXX_SOURCES} ${CUDA_SOURCES})
endif()

# version string (diffmicro --version): "git describe" of the sources, regenerated at every build
# (the header is rewritten only when the description changes). Without git: a fixed text.
set(DIFFMICRO_VERSION_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/diffmicro_version_git.h)
add_custom_target(diffmicro_version
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${DIFFMICRO_VERSION_HEADER}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/diffmicro_version.cmake
  BYPRODUCTS ${DIFFMICRO_VERSION_HEADER}
  COMMENT "diffmicro version from git describe")
add_dependencies(diffmicro diffmicro_version)
target_compile_definitions(diffmicro PRIVATE DIFFMICRO_HAVE_VERSION_HEADER)

target_include_directories(diffmicro PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}/generated
  ${SRC} ${SRC}/cpp-routine
  ${FFTW3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})

target_link_libraries(diffmicro PRIVATE
  CUDA::cudart CUDA::cufft
  ${OpenCV_LIBS} ${FFTW3_LIBRARIES} Threads::Threads)

target_compile_definitions(diffmicro PRIVATE $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)
# the code base predates -Wall cleanliness: keep the build log readable
target_compile_options(diffmicro PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177,--diag_suppress=550 -Wno-deprecated-gpu-targets>)

if(DIFFMICRO_WITH_MATLAB)
  find_package(Matlab REQUIRED COMPONENTS ENG_LIBRARY MX_LIBRARY)
  target_compile_definitions(diffmicro PRIVATE DIFFMICRO_WITH_MATLAB)
  target_include_directories(diffmicro PRIVATE ${Matlab_INCLUDE_DIRS})
  target_link_libraries(diffmicro PRIVATE ${Matlab_ENG_LIBRARY} ${Matlab_MX_LIBRARY})
endif()
