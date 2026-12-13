# Install-time script (cmake --install / cpack) of DIFFMICRO_BUNDLE_LIBS: copies the run-time libraries of the installed
# programs into the installed tree. Variables set by cmake/diffmicro_package.cmake (install(CODE) before this script):
#   DMB_PROGRAMS       the programs in the build tree (their RPATH still points to the build libraries)
#   DMB_PROGRAM_NAMES  their names in <prefix>/<DMB_BINDIR>
#   DMB_BINDIR, DMB_LIBDIR, DMB_DOCDIR   folders of the installed tree
#   DMB_QT_PLUGIN_DIR  Qt plugin folder of the build ("" without the GUI)
#   DMB_EXCLUDE        regular expressions of library file names never copied (Linux)
#   DMB_SEARCH_DIRS    folders where libraries are searched in addition to the RPATH (and PATH on Windows)
#   DMB_WINDEPLOYQT    windeployqt (Windows)
#   DMB_WIN32          true on Windows
# Linux: libraries -> <prefix>/lib, Qt plugins -> <prefix>/lib/qt6/plugins/<kind>, bin/qt.conf, RPATH $ORIGIN/../lib of
# the programs; Windows: DLLs -> <prefix>/bin, then windeployqt for the Qt DLLs and plugins (untested).
# Writes <prefix>/<DMB_DOCDIR>/BUNDLED_LIBRARIES.txt (file, conda package, version, licence when known).

cmake_minimum_required(VERSION 3.21)
if(POLICY CMP0207)
  cmake_policy(SET CMP0207 NEW)
endif()
set(dest "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}")
if(DMB_WIN32)
  set(libdest "${dest}/${DMB_BINDIR}")
else()
  set(libdest "${dest}/${DMB_LIBDIR}")
endif()
message(STATUS "Bundling the run-time libraries into ${libdest}")

# ---- Qt plugins (Linux; on Windows windeployqt does it) -------------------------------------------------
set(plugins_src "")
set(plugins_copied "")
if(DMB_QT_PLUGIN_DIR AND NOT DMB_WIN32)
  # platforms: X11 (also under XWayland), offscreen (headless use and tests), minimal
  set(wanted
    "platforms/libqxcb.so" "platforms/libqoffscreen.so" "platforms/libqminimal.so"
    "xcbglintegrations/*.so" "imageformats/*.so" "iconengines/*.so" "platforminputcontexts/*.so")
  foreach(w ${wanted})
    file(GLOB found "${DMB_QT_PLUGIN_DIR}/${w}")
    foreach(f ${found})
      file(RELATIVE_PATH rel "${DMB_QT_PLUGIN_DIR}" "${f}")
      get_filename_component(sub "${rel}" DIRECTORY)
      file(COPY "${f}" DESTINATION "${dest}/${DMB_LIBDIR}/qt6/plugins/${sub}")
      list(APPEND plugins_src "${f}")
      list(APPEND plugins_copied "${DMB_LIBDIR}/qt6/plugins/${rel}")
    endforeach()
  endforeach()
  file(WRITE "${dest}/${DMB_BINDIR}/qt.conf" "[Paths]\nPrefix = ..\nPlugins = ${DMB_LIBDIR}/qt6/plugins\n")
endif()

# ---- dependencies ---------------------------------------------------------------------------------------
set(dirs ${DMB_SEARCH_DIRS})
if(DMB_WIN32)
  file(TO_CMAKE_PATH "$ENV{PATH}" envpath)
  list(APPEND dirs ${envpath})
  set(pre_excl "^api-ms-" "^ext-ms-" "^nvcuda\\.dll$" "^hvsifiledialog")
  set(post_excl ".*[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\].*" ".*[/\\\\][Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\\\].*")
else()
  set(pre_excl ${DMB_EXCLUDE})
  # libraries of the system: from the distribution, matching the computer
  set(post_excl "^/lib/" "^/lib64/" "^/usr/lib/" "^/usr/lib64/" "^/lib32/" "^/usr/lib32/")
endif()
set(mods ${plugins_src})
file(GET_RUNTIME_DEPENDENCIES
  EXECUTABLES ${DMB_PROGRAMS}
  MODULES ${mods}
  RESOLVED_DEPENDENCIES_VAR deps
  UNRESOLVED_DEPENDENCIES_VAR unresolved
  CONFLICTING_DEPENDENCIES_PREFIX conflict
  DIRECTORIES ${dirs}
  PRE_EXCLUDE_REGEXES ${pre_excl}
  POST_EXCLUDE_REGEXES ${post_excl})
foreach(c ${conflict_FILENAMES})
  list(GET conflict_${c} 0 first)
  message(STATUS "  ${c}: found in several folders, using ${first}")
  list(APPEND deps "${first}")
endforeach()
if(unresolved)
  message(WARNING "libraries not found (not bundled): ${unresolved}")
endif()
list(REMOVE_DUPLICATES deps)
list(SORT deps)
foreach(d ${deps})
  file(COPY "${d}" DESTINATION "${libdest}" FOLLOW_SYMLINK_CHAIN)
endforeach()
list(LENGTH deps ndeps)
message(STATUS "  ${ndeps} libraries copied")

# ---- RPATH of the programs (Linux): the bundled libraries, nothing of the build machine ----------------------
if(NOT DMB_WIN32)
  foreach(p ${DMB_PROGRAM_NAMES})
    set(f "${dest}/${DMB_BINDIR}/${p}")
    file(RPATH_SET FILE "${f}" NEW_RPATH "$ORIGIN/../${DMB_LIBDIR}")
  endforeach()
endif()

# ---- Windows: Qt DLLs and plugins ---------------------------------------------------------------------------
if(DMB_WIN32)
  list(FIND DMB_PROGRAM_NAMES "diffmicro-gui" gi)
  if(gi GREATER -1)
    if(DMB_WINDEPLOYQT)
      execute_process(COMMAND "${DMB_WINDEPLOYQT}" --release --no-translations --compiler-runtime
                              --dir "${dest}/${DMB_BINDIR}" "${dest}/${DMB_BINDIR}/diffmicro-gui.exe"
                      RESULT_VARIABLE rc)
      if(NOT rc EQUAL 0)
        message(WARNING "windeployqt failed (${rc}): the Qt plugins may be missing")
      endif()
    else()
      message(WARNING "windeployqt not found: the Qt plugins are not in the package")
    endif()
  endif()
endif()

# ---- list of the bundled files, with the conda package they come from -------------------------------------
set(meta_dirs "")
set(listing "Libraries copied into this package from the build environment (see THIRD_PARTY_NOTICES.md).\n")
string(APPEND listing "Licences: CUDA runtime / cuFFT: NVIDIA CUDA EULA, Attachment A (redistributable); Qt 6: LGPL v3; ")
string(APPEND listing "OpenCV: Apache 2.0; FFTW: GPL v2 or later; others: see the package licence below.\n")
string(APPEND listing "Sources of the conda-forge packages: https://github.com/conda-forge/<package>-feedstock\n\n")
set(all ${deps})
foreach(pf ${plugins_src})
  list(APPEND all "${pf}")
endforeach()
# conda environments: <env>/conda-meta/*.json list the files of each package
set(jsons "")
foreach(d ${all})
  get_filename_component(dir "${d}" DIRECTORY)
  foreach(up "${dir}/.." "${dir}/../.." "${dir}/../../.." "${dir}/../../../..")
    get_filename_component(cand "${up}/conda-meta" ABSOLUTE)
    if(IS_DIRECTORY "${cand}")
      list(APPEND meta_dirs "${cand}")
      break()
    endif()
  endforeach()
endforeach()
if(meta_dirs)
  list(REMOVE_DUPLICATES meta_dirs)
  foreach(m ${meta_dirs})
    file(GLOB j "${m}/*.json")
    list(APPEND jsons ${j})
  endforeach()
endif()
set(nj 0)
foreach(j ${jsons})
  file(READ "${j}" jtext_${nj})
  math(EXPR nj "${nj} + 1")
endforeach()
foreach(d ${all})
  get_filename_component(name "${d}" NAME)
  get_filename_component(dir "${d}" DIRECTORY)
  set(info "")
  set(k 0)
  while(k LESS nj)
    string(FIND "${jtext_${k}}" "/${name}\"" pos)
    if(pos GREATER -1)
      string(JSON pn ERROR_VARIABLE e GET "${jtext_${k}}" name)
      string(JSON pv ERROR_VARIABLE e GET "${jtext_${k}}" version)
      string(JSON pl ERROR_VARIABLE e GET "${jtext_${k}}" license)
      set(info "conda package ${pn} ${pv}, licence ${pl}")
      break()
    endif()
    math(EXPR k "${k} + 1")
  endwhile()
  if(NOT info)
    set(info "from ${dir}")
  endif()
  string(APPEND listing "${name}\t${info}\n")
endforeach()
file(WRITE "${dest}/${DMB_DOCDIR}/BUNDLED_LIBRARIES.txt" "${listing}")
