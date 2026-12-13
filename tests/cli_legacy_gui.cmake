# The requests for the configuration window and the graph windows of earlier versions (removed in Phase 3c of the GUI
# plan; diffmicro-gui replaces them): messages and exit codes of the command-line program, headless.
#   -DBIN=<diffmicro> -DCFG=<a valid configuration (cfg_tc_cpu.txt)> -DREF=<its reference outputs> -DOUT=<work folder>
# - no configuration file, --gui, "start 0": exit code 1, a message naming diffmicro-gui, @error + "@done status=invalid"
#   with --progress, nothing written
# - "start 0" with --set start=1: runs; --check of a file with start 0 / GRAPH_MODE 1: exit 0 with the legacy notes
# - GRAPH_MODE 1: warning, the run proceeds without graphs, outputs identical to REF
# - --help names diffmicro-gui and the legacy fields
file(REMOVE_RECURSE ${OUT})
file(MAKE_DIRECTORY ${OUT}/out)
file(READ ${CFG} text)
string(REGEX REPLACE "path_output[^\n]*" "path_output\t${OUT}/out/" text "${text}")
string(REGEX REPLACE "\nstart[ \t][^\n]*" "" text "${text}")
string(REGEX REPLACE "\nGRAPH_MODE[ \t][^\n]*" "" text "${text}")
file(WRITE ${OUT}/start0.txt "${text}start\t0\n")
file(WRITE ${OUT}/graph1.txt "${text}GRAPH_MODE\t1\nstart\t1\n")

set(MOVED "the configuration window of diffmicro is now the separate program diffmicro-gui")

# run_case(<name> <expected exit code> <args...>): out_<name>, err_<name>
function(run_case name expect)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env --unset=DISPLAY --unset=WAYLAND_DISPLAY ${BIN} ${ARGN}
    WORKING_DIRECTORY ${OUT} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 600)
  if(NOT rc EQUAL expect)
    message(FATAL_ERROR "${name}: exit code ${rc} (expected ${expect})\n${out}\n${err}")
  endif()
  set(out_${name} "${out}" PARENT_SCOPE)
  set(err_${name} "${err}" PARENT_SCOPE)
endfunction()
function(must_match name text regex)
  if(NOT text MATCHES "${regex}")
    message(FATAL_ERROR "${name}: \"${regex}\" not found in:\n${text}")
  endif()
endfunction()
function(nothing_written name)
  file(GLOB written ${OUT}/out/*)
  if(written)
    message(FATAL_ERROR "${name}: files written: ${written}")
  endif()
endfunction()

# no configuration file (a valid user.txt in the current folder is not used either)
file(WRITE ${OUT}/user.txt "${text}start\t1\n")
run_case(nofile 1)
must_match(nofile "${err_nofile}" "error : no configuration file on the command line : ${MOVED}\n")
must_match(nofile "${err_nofile}" "diffmicro-gui \\[user.txt\\] : prepare, check and run a configuration")
nothing_written(nofile)
run_case(nofile_progress 1 --progress)
must_match(nofile_progress "${out_nofile_progress}" "@error msg=error : no configuration file on the command line : ${MOVED}\n@done status=invalid\n$")

# --gui (with or without a file)
run_case(gui 1 --progress --gui ${OUT}/graph1.txt)
must_match(gui "${err_gui}" "error : --gui : ${MOVED}\n")
must_match(gui "${err_gui}" "diffmicro-gui [^\n]*graph1.txt : prepare")
must_match(gui "${out_gui}" "@error msg=error : --gui : ${MOVED}\n@done status=invalid\n$")
nothing_written(gui)
run_case(gui_nofile 1 --gui)
must_match(gui_nofile "${err_gui_nofile}" "error : --gui : ${MOVED}\n")

# start 0
run_case(start0 1 --progress ${OUT}/start0.txt)
must_match(start0 "${err_start0}" "error : \"start 0\" in \"[^\"]*start0.txt\" asks for the configuration window : ${MOVED}\n")
must_match(start0 "${err_start0}" "to run this file here: write \"start 1\" in it, or add --set start=1\n")
must_match(start0 "${out_start0}" "@error msg=error : \"start 0\" in [^\n]*\n@done status=invalid\n$")
nothing_written(start0)
run_case(start0_check 0 --check ${OUT}/start0.txt)
must_match(start0_check "${out_start0_check}" "note : start 0 \\(legacy\\) : \"diffmicro <file>\" refuses to run it \\(exit code 1\\); use start 1, --set start=1 or diffmicro-gui <file>")
nothing_written(start0_check)

# GRAPH_MODE 1: warning, run without graphs, same outputs
run_case(graph1_check 0 --check ${OUT}/graph1.txt)
must_match(graph1_check "${out_graph1_check}" "note : GRAPH_MODE 1 \\(legacy\\) : diffmicro runs without graphs; diffmicro-gui shows them live")
run_case(graph1 0 --progress ${OUT}/graph1.txt)
must_match(graph1 "${err_graph1}" "warning : the configuration file asks for graphs during the computation \\(GRAPH_MODE 1\\) : graphs are shown live by diffmicro-gui \\(run it in this program\\) : running without graphs.\n")
must_match(graph1 "${out_graph1}" "@done status=ok\n$")
file(GLOB refs RELATIVE ${REF} ${REF}/*)
set(n 0)
foreach(f ${refs})
  if(f MATCHES "_log.txt$" OR f MATCHES "_time_sequence.txt$")
    continue()
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${REF}/${f} ${OUT}/out/${f} RESULT_VARIABLE d)
  if(NOT d EQUAL 0)
    message(FATAL_ERROR "GRAPH_MODE 1: different: ${f}")
  endif()
  math(EXPR n "${n}+1")
endforeach()

# start 0 overridden on the command line: runs (outputs replaced by identical ones)
run_case(start0_set 0 --set start=1 ${OUT}/start0.txt)

# --help
run_case(help 0 --help)
must_match(help "${out_help}" "diffmicro-gui \\[user.txt\\]  the graphical interface")
must_match(help "${out_help}" "--gui +no longer available \\(exit code 1\\): use diffmicro-gui")
must_match(help "${out_help}" "legacy fields of user.txt : \"start 0\"")

message(STATUS "legacy GUI requests: messages and exit codes as expected; GRAPH_MODE 1 run: ${n} files identical to ${REF}")
file(REMOVE_RECURSE ${OUT})
