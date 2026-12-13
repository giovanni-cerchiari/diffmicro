#!/bin/bash
# Configure and build diffmicro (Linux) with CMake, optionally with the conda environment of environment.yml.
#
#   ./build.sh [options] [-- extra cmake arguments]
#     --env <prefix>       use the conda / micromamba environment at <prefix> (compilers, CUDA, FFTW, OpenCV, Qt)
#     --create-env <prefix> create it first from environment.yml (micromamba, mamba or conda), then use it
#     --no-env             use the system toolchain and libraries (apt packages, CUDA in /usr/local/cuda, ...)
#     --build-dir <dir>    build folder (default: build)
#     --type <type>        CMAKE_BUILD_TYPE (default: Release)
#     --test               run ctest after the build (offscreen, no display)
#     --package            run cpack after the build (Linux: diffmicro-<version>-Linux.tar.gz)
# Without --env / --no-env the environment is, in this order: $DIFFMICRO_ENV, the active conda environment
# ($CONDA_PREFIX), ./env, ../env (the layout of the development machine); else the system.
# Environment variable DIFFMICRO_TESTDATA_DIR: test data folder for ctest (see README).
# With an environment its gcc / nvcc are used and the programs get an RPATH to <prefix>/lib (its libstdc++ is newer
# than the system's); the installed / packaged programs get $ORIGIN/../lib instead (cmake/diffmicro_package.cmake).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_PREFIX=""
ENV_MODE=auto
CREATE=""
BUILD_DIR="$ROOT/build"
TYPE=Release
DO_TEST=0
DO_PACKAGE=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_PREFIX="$2"; ENV_MODE=env; shift 2;;
    --create-env) CREATE="$2"; ENV_PREFIX="$2"; ENV_MODE=env; shift 2;;
    --no-env) ENV_MODE=none; shift;;
    --build-dir) BUILD_DIR="$2"; shift 2;;
    --type) TYPE="$2"; shift 2;;
    --test) DO_TEST=1; shift;;
    --package) DO_PACKAGE=1; shift;;
    --) shift; EXTRA=("$@"); break;;
    -h|--help) sed -n '2,17p' "$0"; exit 0;;
    *) echo "build.sh: unknown argument $1 (see --help)" >&2; exit 1;;
  esac
done

if [ -n "$CREATE" ]; then
  if [ -e "$CREATE" ]; then echo "build.sh: $CREATE exists already (use --env)" >&2; exit 1; fi
  for m in micromamba mamba conda; do
    if command -v $m > /dev/null; then
      echo "creating $CREATE from environment.yml with $m"
      $m create -y -p "$CREATE" -f "$ROOT/environment.yml"
      break
    fi
  done
  [ -d "$CREATE" ] || { echo "build.sh: no micromamba / mamba / conda found to create $CREATE" >&2; exit 1; }
fi
if [ "$ENV_MODE" = auto ]; then
  for c in "${DIFFMICRO_ENV:-}" "${CONDA_PREFIX:-}" "$ROOT/env" "$ROOT/../env"; do
    if [ -n "$c" ] && [ -x "$c/bin/nvcc" ] && [ -x "$c/bin/g++" ]; then ENV_PREFIX="$(cd "$c" && pwd)"; break; fi
  done
fi

ARGS=(-DCMAKE_BUILD_TYPE="$TYPE")
if [ -n "$ENV_PREFIX" ] && [ "$ENV_MODE" != none ]; then
  E="$ENV_PREFIX"
  echo "environment: $E"
  export PATH="$E/bin:$PATH"
  ARGS+=(-DCMAKE_PREFIX_PATH="$E" -DCMAKE_CXX_COMPILER="$E/bin/g++"
         -DCMAKE_CUDA_COMPILER="$E/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$E/bin/g++"
         -DCMAKE_EXE_LINKER_FLAGS="-L$E/lib -Wl,-rpath,$E/lib")
else
  echo "environment: none (system toolchain and libraries)"
fi
# test data (optional; CMake also looks for ../testdata next to the sources)
if [ -n "${DIFFMICRO_TESTDATA_DIR:-}" ]; then ARGS+=(-DDIFFMICRO_TESTDATA_DIR="$DIFFMICRO_TESTDATA_DIR"); fi
cmake -S "$ROOT" -B "$BUILD_DIR" "${ARGS[@]}" "${EXTRA[@]}"
cmake --build "$BUILD_DIR" -j"$(nproc)"
if [ $DO_TEST = 1 ]; then
  (cd "$BUILD_DIR" && env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen ctest --output-on-failure -j"$(nproc)")
fi
if [ $DO_PACKAGE = 1 ]; then
  (cd "$BUILD_DIR" && cpack)
fi
