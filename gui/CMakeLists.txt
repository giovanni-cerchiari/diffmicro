# diffmicro-gui: Qt 6 interface of diffmicro (configuration, image browser, runs, results).
# Links Qt 6, qtfigure (../qtfigure) and diffmicro_format (../diffmicro/format) only: no CUDA, FFTW or OpenCV,
# so it builds and starts on a computer without a GPU. It runs the diffmicro program as a separate process.
#
# Inside the diffmicro build: option DIFFMICRO_BUILD_GUI (default ON when Qt 6 is found).
# Alone (no CUDA toolkit needed):
#   cmake -S gui -B build_gui -DCMAKE_PREFIX_PATH=<Qt 6 prefix> && cmake --build build_gui
#
# Targets: diffmicro_gui_lib (static, the GUI classes), diffmicro-gui (program).

cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED PROJECT_NAME)
  project(diffmicro_gui LANGUAGES CXX)
  set(DMGUI_STANDALONE ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  enable_testing()
else()
  set(DMGUI_STANDALONE OFF)
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets PrintSupport Svg)

# the format library and qtfigure: targets of the diffmicro build, or built here
set(DMGUI_DMF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../diffmicro/format)
if(NOT TARGET diffmicro_format)
  add_library(diffmicro_format STATIC ${DMGUI_DMF_DIR}/dmf_config.cpp ${DMGUI_DMF_DIR}/dmf_outputs.cpp)
  target_include_directories(diffmicro_format PUBLIC ${DMGUI_DMF_DIR})
  set_target_properties(diffmicro_format PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endif()
if(NOT TARGET qtfigure)
  set(QTFIGURE_BUILD_TESTS OFF CACHE BOOL "qtfigure tests (Qt Test, run offscreen)")
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../qtfigure ${CMAKE_CURRENT_BINARY_DIR}/qtfigure)
endif()

add_library(diffmicro_gui_lib STATIC
  src/dmgui_progress.cpp src/dmgui_progress.h
  src/dmgui_backend.cpp src/dmgui_backend.h
  src/dmgui_config.cpp src/dmgui_config.h
  src/dmgui_images.cpp src/dmgui_images.h
  src/dmgui_run.cpp src/dmgui_run.h
  src/dmgui_results.cpp src/dmgui_results.h
  src/dmgui_main_window.cpp src/dmgui_main_window.h)
set_target_properties(diffmicro_gui_lib PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(diffmicro_gui_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(diffmicro_gui_lib PUBLIC qtfigure diffmicro_format Qt6::Widgets)
target_compile_options(diffmicro_gui_lib PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>)

add_executable(diffmicro-gui src/main.cpp)
set_target_properties(diffmicro-gui PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON WIN32_EXECUTABLE ON)
target_link_libraries(diffmicro-gui PRIVATE diffmicro_gui_lib)
if(NOT DMGUI_STANDALONE)
  # next to the diffmicro program: the GUI finds it there by default
  set_target_properties(diffmicro-gui PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()
