# diffmicro-gui: Qt 6 interface of diffmicro (configuration, image browser, runs, results, live views).
# Links Qt 6, qtfigure (../qtfigure) and diffmicro_format (../diffmicro/format); it runs the diffmicro program as a
# separate process (this computer or a remote one over ssh).
# With DMGUI_INPROCESS (inside the diffmicro build: CMake option DIFFMICRO_GUI_INPROCESS, default ON) it also links
# diffmicro_core (CUDA, cuFFT, FFTW, OpenCV) and can run the computation in a thread of its own process, with the
# Live page (src/dmgui_inprocess.*). Without it (and always when built alone) it needs no CUDA, FFTW or OpenCV:
# it builds and starts on a computer without a GPU.
#
# Inside the diffmicro build: option DIFFMICRO_BUILD_GUI (default ON when Qt 6 is found).
# Alone (no CUDA toolkit needed):
#   cmake -S gui -B build_gui -DCMAKE_PREFIX_PATH=<Qt 6 prefix> && cmake --build build_gui
#
# Targets: diffmicro_gui_lib (static, the GUI classes), diffmicro-gui (program), test_gui (DMGUI_BUILD_TESTS).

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

option(DMGUI_BUILD_TESTS "diffmicro-gui tests (Qt Test, run offscreen)" ON)
# the computation in this program: only inside the diffmicro build (needs the diffmicro_core target)
if(NOT DEFINED DMGUI_INPROCESS)
  set(DMGUI_INPROCESS OFF)
endif()
if(DMGUI_INPROCESS AND NOT TARGET diffmicro_core)
  message(STATUS "diffmicro-gui: no diffmicro_core target, the in-process execution is not built")
  set(DMGUI_INPROCESS OFF)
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
  src/dmgui_remote.cpp src/dmgui_remote.h
  src/dmgui_ssh_backend.cpp src/dmgui_ssh_backend.h
  src/dmgui_remote_ui.cpp src/dmgui_remote_ui.h
  src/dmgui_config.cpp src/dmgui_config.h
  src/dmgui_images.cpp src/dmgui_images.h
  src/dmgui_run.cpp src/dmgui_run.h
  src/dmgui_results.cpp src/dmgui_results.h
  src/dmgui_main_window.cpp src/dmgui_main_window.h)
set_target_properties(diffmicro_gui_lib PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(diffmicro_gui_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(diffmicro_gui_lib PUBLIC qtfigure diffmicro_format Qt6::Widgets)
target_compile_options(diffmicro_gui_lib PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>)
if(DMGUI_INPROCESS)
  target_sources(diffmicro_gui_lib PRIVATE src/dmgui_inprocess.cpp src/dmgui_inprocess.h)
  target_compile_definitions(diffmicro_gui_lib PUBLIC DMGUI_WITH_INPROCESS)
  target_link_libraries(diffmicro_gui_lib PUBLIC diffmicro_core)
  message(STATUS "diffmicro-gui: in-process execution with live views (links diffmicro_core)")
endif()

add_executable(diffmicro-gui src/main.cpp)
set_target_properties(diffmicro-gui PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON WIN32_EXECUTABLE ON)
target_link_libraries(diffmicro-gui PRIVATE diffmicro_gui_lib)
if(NOT DMGUI_STANDALONE)
  # next to the diffmicro program: the GUI finds it there by default
  set_target_properties(diffmicro-gui PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

if(DMGUI_BUILD_TESTS)
  find_package(Qt6 REQUIRED COMPONENTS Test)
  add_executable(test_gui tests/test_gui.cpp)
  set_target_properties(test_gui PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(test_gui PRIVATE diffmicro_gui_lib Qt6::Test)
  # the diffmicro program for the end-to-end tests (skipped without it) and the test images (DIFFMICRO_TESTDATA_DIR)
  if(TARGET diffmicro)
    set(DMGUI_TEST_DIFFMICRO $<TARGET_FILE:diffmicro>)
  else()
    set(DMGUI_TEST_DIFFMICRO "" CACHE FILEPATH "diffmicro executable for the end-to-end tests of the GUI (optional)")
  endif()
  if(NOT DEFINED DIFFMICRO_TESTDATA_DIR AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../../testdata/brownian_128)
    set(DIFFMICRO_TESTDATA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../testdata)
  endif()
  target_compile_definitions(test_gui PRIVATE
    DMGUI_TEST_REF="${CMAKE_CURRENT_SOURCE_DIR}/tests/ref"
    DMGUI_TEST_WORK="${CMAKE_CURRENT_BINARY_DIR}/test_work"
    DMGUI_TEST_DATA="${DIFFMICRO_TESTDATA_DIR}"
    DMGUI_TEST_DIFFMICRO="${DMGUI_TEST_DIFFMICRO}")
  # one ctest entry per group of Qt Test functions; never on the screen: offscreen platform, no display variables;
  # settings (QSettings) in the work folder, not in the user's
  set(DMGUI_TEST_GROUPS
    "progress_parser:parse_lines,parse_recorded_runs,final_status_mapping"
    "config_form:round_trip_unchanged,round_trip_edit,messages_equal_validate_config,messages_equal_cli_check,mode_dependent_fields,new_document_and_dirty"
    "image_reader:tiff_pixels_reference,png_tiff_formats,browser_interval_and_flags"
    "png_input:cli_png_input"
    "run_refused:run_refused_invalid,run_missing_executable"
    "end_to_end:e2e_tc_cpu,e2e_fifo_cpu,e2e_gpu_paths,e2e_unsaved_copy"
    "stop:stop_keeps_earlier_results,stop_right_after_start,stop_with_stop_file,stop_timeout_kills"
    "results_viewer:results_values_equal_dmf,results_q_axis,results_incomplete_and_bases"
    "main_window:settings_and_recent_files,screenshots")
  foreach(group ${DMGUI_TEST_GROUPS})
    string(REPLACE ":" ";" parts "${group}")
    list(GET parts 0 name)
    list(GET parts 1 funcs)
    string(REPLACE "," ";" funcs "${funcs}")
    add_test(NAME gui_${name} COMMAND test_gui ${funcs})
    set_tests_properties(gui_${name} PROPERTIES
      ENVIRONMENT "QT_QPA_PLATFORM=offscreen;XDG_CONFIG_HOME=${CMAKE_CURRENT_BINARY_DIR}/test_work/config_${name}"
      ENVIRONMENT_MODIFICATION "DISPLAY=unset:;WAYLAND_DISPLAY=unset:"
      TIMEOUT 900)
  endforeach()

  # the computation in this program (DMGUI_INPROCESS): runs, live views, stop, check, alternation with the program
  if(DMGUI_INPROCESS)
    add_executable(test_inprocess tests/test_inprocess.cpp)
    set_target_properties(test_inprocess PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_link_libraries(test_inprocess PRIVATE diffmicro_gui_lib Qt6::Test)
    target_compile_definitions(test_inprocess PRIVATE
      DMGUI_TEST_WORK="${CMAKE_CURRENT_BINARY_DIR}/test_work"
      DMGUI_TEST_DATA="${DIFFMICRO_TESTDATA_DIR}"
      DMGUI_TEST_DIFFMICRO="${DMGUI_TEST_DIFFMICRO}")
    set(DMGUI_INPROCESS_TEST_GROUPS
      "default:default_execution"
      "runs:inprocess_tc_cpu,inprocess_fifo_cpu,inprocess_gpu_paths"
      "check:inprocess_check"
      "stop:inprocess_stop"
      "alternate:inprocess_and_process_alternate"
      "graph_mode:graph_mode_live_page"
      "screenshots:live_screenshots")
    foreach(group ${DMGUI_INPROCESS_TEST_GROUPS})
      string(REPLACE ":" ";" parts "${group}")
      list(GET parts 0 name)
      list(GET parts 1 funcs)
      string(REPLACE "," ";" funcs "${funcs}")
      add_test(NAME gui_inprocess_${name} COMMAND test_inprocess ${funcs})
      set_tests_properties(gui_inprocess_${name} PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;XDG_CONFIG_HOME=${CMAKE_CURRENT_BINARY_DIR}/test_work/config_inprocess_${name}"
        ENVIRONMENT_MODIFICATION "DISPLAY=unset:;WAYLAND_DISPLAY=unset:;DIFFMICRO_LEGACY_TIMECORR=unset:"
        TIMEOUT 900)
    endforeach()
  endif()

  # remote runs (Phase 2.5): a fake ssh (tests/fake_ssh.sh) runs the "remote" commands on this computer through sh -c;
  # remote_real_ssh uses the real ssh client only with DMGUI_TEST_SSH_HOST set (skipped otherwise)
  if(UNIX)
    add_executable(test_remote tests/test_remote.cpp)
    set_target_properties(test_remote PROPERTIES AUTOMOC ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_link_libraries(test_remote PRIVATE diffmicro_gui_lib Qt6::Test)
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/tests/fake_ssh.sh DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/test_tools
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    target_compile_definitions(test_remote PRIVATE
      DMGUI_TEST_WORK="${CMAKE_CURRENT_BINARY_DIR}/test_work"
      DMGUI_TEST_DATA="${DIFFMICRO_TESTDATA_DIR}"
      DMGUI_TEST_DIFFMICRO="${DMGUI_TEST_DIFFMICRO}"
      DMGUI_TEST_FAKE_SSH="${CMAKE_CURRENT_BINARY_DIR}/test_tools/fake_ssh.sh")
    set(DMGUI_REMOTE_TEST_GROUPS
      "quoting:quoting"
      "commands:command_lines,dmf_remote_validation,profiles_and_records"
      "connection:connection_and_failures,connection_sharing"
      "check:remote_form_and_check,remote_frames,remote_valid_file"
      "end_to_end:remote_tc_cpu,remote_fifo_cpu,remote_gpu_paths"
      "stop:remote_stop,remote_kill_after_timeout"
      "reattach:remote_reattach,remote_reconnect,remote_forget"
      "screenshots:remote_screenshots"
      "real_ssh:remote_real_ssh")
    foreach(group ${DMGUI_REMOTE_TEST_GROUPS})
      string(REPLACE ":" ";" parts "${group}")
      list(GET parts 0 name)
      list(GET parts 1 funcs)
      string(REPLACE "," ";" funcs "${funcs}")
      add_test(NAME gui_remote_${name} COMMAND test_remote ${funcs})
      set(w ${CMAKE_CURRENT_BINARY_DIR}/test_work)
      set_tests_properties(gui_remote_${name} PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;XDG_CONFIG_HOME=${w}/config_remote_${name};XDG_CACHE_HOME=${w}/cache_remote_${name};XDG_DATA_HOME=${w}/data_remote_${name}"
        ENVIRONMENT_MODIFICATION "DISPLAY=unset:;WAYLAND_DISPLAY=unset:"
        TIMEOUT 1200)
    endforeach()
  endif()
endif()
