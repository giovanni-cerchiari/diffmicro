# Headless run of diffmicro for ctest (DISPLAY / WAYLAND_DISPLAY removed: no window can be opened).
#   -DBIN=<diffmicro> -DCFG=<configuration> -DOUT=<work folder> [-DREF=<folder of reference outputs>] [-DINVALID=1]
# The configuration is copied with path_output set to OUT/out. With REF: exit code 0 and every file of REF
# (except the log) identical in OUT/out. With INVALID: frequency_max is set to "abc"; --check must exit with
# code 1 and print the message of the format library, and nothing may be written.
file(REMOVE_RECURSE ${OUT})
file(MAKE_DIRECTORY ${OUT}/out)
file(READ ${CFG} text)
string(REGEX REPLACE "path_output[^\n]*" "path_output\t${OUT}/out/" text "${text}")
if(INVALID)
  string(REGEX REPLACE "frequency_max[^\n]*" "frequency_max\tabc" text "${text}")
endif()
file(WRITE ${OUT}/user.txt "${text}")

if(INVALID)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env --unset=DISPLAY --unset=WAYLAND_DISPLAY ${BIN} --check ${OUT}/user.txt
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
  if(NOT rc EQUAL 1)
    message(FATAL_ERROR "exit code ${rc} (expected 1)\n${err}")
  endif()
  if(NOT err MATCHES "invalid frequency_max \\([^)]*user.txt line [0-9]+\\) : \"abc\" is not a whole number between 1 and 2147483647")
    message(FATAL_ERROR "message not found:\n${err}")
  endif()
  file(GLOB written ${OUT}/out/*)
  if(written)
    message(FATAL_ERROR "files written: ${written}")
  endif()
  return()
endif()

execute_process(COMMAND ${CMAKE_COMMAND} -E env --unset=DISPLAY --unset=WAYLAND_DISPLAY ${BIN} --progress ${OUT}/user.txt
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 600)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "exit code ${rc}\n${err}")
endif()
if(NOT out MATCHES "@done status=ok")
  message(FATAL_ERROR "no \"@done status=ok\" line")
endif()
file(GLOB refs RELATIVE ${REF} ${REF}/*)
set(n 0)
foreach(f ${refs})
  if(f MATCHES "_log.txt$" OR f MATCHES "_time_sequence.txt$")
    continue() # log: timings; time sequence: absolute image paths
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${REF}/${f} ${OUT}/out/${f} RESULT_VARIABLE d)
  if(NOT d EQUAL 0)
    message(FATAL_ERROR "different: ${f}")
  endif()
  math(EXPR n "${n}+1")
endforeach()
message(STATUS "${n} files identical to ${REF}")
file(REMOVE_RECURSE ${OUT})
