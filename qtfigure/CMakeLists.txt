# qtfigure: Qt 6 figure library (successor of display_opencv), built on QCustomPlot (../third_party/qcustomplot).
# Independent of diffmicro: no CUDA, FFTW, OpenCV or diffmicro header in the library.
#
# Inside the diffmicro build: option DIFFMICRO_BUILD_QTFIGURE (default ON when Qt 6 is found).
# Alone:   cmake -S qtfigure -B build_qtfigure -DCMAKE_PREFIX_PATH=<Qt 6 prefix> && cmake --build build_qtfigure
#
# Targets: qcustomplot (static), qtfigure (static), qtfigure_demo (QTFIGURE_BUILD_DEMO), test_qtfigure (QTFIGURE_BUILD_TESTS).
# The demo reads diffmicro output folders with the diffmicro_format library (target of the diffmicro build, or built
# here from ../diffmicro/format when qtfigure is built alone).

cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED PROJECT_NAME)
  project(qtfigure LANGUAGES CXX)
  set(QTFIGURE_STANDALONE ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  enable_testing()
else()
  set(QTFIGURE_STANDALONE OFF)
endif()

option(QTFIGURE_BUILD_DEMO "qtfigure_demo program" ON)
option(QTFIGURE_BUILD_TESTS "qtfigure tests (Qt Test, run offscreen)" ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets PrintSupport Svg)

# ---- QCustomPlot (vendored, unmodified) ---------------------------------------------
set(QTFIGURE_QCP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/qcustomplot)
add_library(qcustomplot STATIC ${QTFIGURE_QCP_DIR}/qcustomplot.cpp ${QTFIGURE_QCP_DIR}/qcustomplot.h)
set_target_properties(qcustomplot PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(qcustomplot SYSTEM PUBLIC ${QTFIGURE_QCP_DIR})
target_link_libraries(qcustomplot PUBLIC Qt6::Widgets Qt6::PrintSupport)
# third-party code: no warnings in our build log
target_compile_options(qcustomplot PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-w> $<$<CXX_COMPILER_ID:MSVC>:/w>)

# ---- qtfigure ---------------------------------------------------------------------------
add_library(qtfigure STATIC
  src/qtf_math.cpp src/qtf_math.h
  src/qtf_items.h
  src/qtf_plottables.cpp src/qtf_plottables.h
  src/qtf_figure.cpp src/qtf_figure.h
  src/qtf_panels.cpp src/qtf_panels.h
  src/qtfigure.cpp src/qtfigure.h)
set_target_properties(qtfigure PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(qtfigure PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qtfigure PUBLIC qcustomplot Qt6::Widgets Qt6::PrintSupport Qt6::Svg)
target_compile_options(qtfigure PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>)

# ---- demo -----------------------------------------------------------------------------------
if(QTFIGURE_BUILD_DEMO)
  set(QTFIGURE_DMF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../diffmicro/format)
  if(NOT TARGET diffmicro_format AND EXISTS ${QTFIGURE_DMF_DIR}/dmf_outputs.cpp)
    add_library(diffmicro_format STATIC ${QTFIGURE_DMF_DIR}/dmf_config.cpp ${QTFIGURE_DMF_DIR}/dmf_outputs.cpp)
    target_include_directories(diffmicro_format PUBLIC ${QTFIGURE_DMF_DIR})
    set_target_properties(diffmicro_format PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  endif()
  add_executable(qtfigure_demo demo/qtfigure_demo.cpp)
  set_target_properties(qtfigure_demo PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(qtfigure_demo PRIVATE qtfigure)
  if(TARGET diffmicro_format)
    target_link_libraries(qtfigure_demo PRIVATE diffmicro_format)
    target_compile_definitions(qtfigure_demo PRIVATE QTFIGURE_DEMO_WITH_DMF)
  endif()
endif()

# ---- tests ------------------------------------------------------------------------------------
if(QTFIGURE_BUILD_TESTS)
  find_package(Qt6 REQUIRED COMPONENTS Test)
  add_executable(test_qtfigure tests/test_qtfigure.cpp)
  set_target_properties(test_qtfigure PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_qtfigure PRIVATE qtfigure Qt6::Test)
  target_compile_definitions(test_qtfigure PRIVATE
    QTFIGURE_TEST_REF="${CMAKE_CURRENT_SOURCE_DIR}/tests/roi_reference.txt"
    QTFIGURE_TEST_WORK="${CMAKE_CURRENT_BINARY_DIR}/test_work")
  # one ctest entry per group of Qt Test functions; never on the screen: offscreen platform, no display variables
  set(QTFIGURE_TEST_GROUPS
    "roi_statistics:roi_old_rule_bitwise,roi_circle_reference,roi_rectangle_reference,roi_polygon_reference,roi_figure_api"
    "circle_fit:circle_fit_exact,circle_fit_noisy,fit_circle_on_contour"
    "coordinates:bind_scale_flip,cursor_value_lookup,cursor_mouse_readout,display_area_and_zoom"
    "colour_scale:colour_scale_auto_trackbar,colour_scale_manual,colour_scale_percentiles,colormaps_and_multichannel"
    "export:export_files,snapshot_numbering"
    "registry:registry_by_name_and_id,figure_grid_ids,delete_all_figures"
    "frame_player:frame_player_stepping,frame_player_playing,volume_movie_api"
    "interaction:mouse_draw_rois,keys_points_zoom_pause,plot_mode_pin_and_zoom,edit_roi_handles"
    "selection:click_selects_regions,right_click_menu,plot_figure_regions"
    "plots:scatter_bars_legend_log,texts_and_axes,analysis_plugins"
    "threads:thread_safe_updates,pause_defers_updates")
  foreach(group ${QTFIGURE_TEST_GROUPS})
    string(REPLACE ":" ";" parts "${group}")
    list(GET parts 0 name)
    list(GET parts 1 funcs)
    string(REPLACE "," ";" funcs "${funcs}")
    add_test(NAME qtfigure_${name} COMMAND test_qtfigure ${funcs})
    set_tests_properties(qtfigure_${name} PROPERTIES
      ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
      ENVIRONMENT_MODIFICATION "DISPLAY=unset:;WAYLAND_DISPLAY=unset:"
      TIMEOUT 120)
  endforeach()
endif()
