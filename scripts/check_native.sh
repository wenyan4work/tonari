#!/usr/bin/env bash
# Configure, build, test, install, and consume one native CMake preset from the
# source root. Each preset gets its own build, install, and consumer tree under
# .artifacts/. The cuda-mpi preset requires an MPI installation.
set -euo pipefail
usage="usage: bash scripts/check_native.sh <cuda|cuda-mpi>"
preset=${1:?$usage}
case "$preset" in
  cuda|cuda-mpi) ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac
if [[ $preset == cuda-mpi ]] && ! command -v mpiexec >/dev/null 2>&1; then
  echo "blocked: cuda-mpi requires an MPI installation (mpiexec not found on PATH)" >&2
  exit 3
fi
build=".artifacts/$preset"
prefix="$PWD/$build/install"
consumer="$build/consumer"
args=()
if [[ $preset == *-mpi ]]; then args+=(-DTONARI_TEST_MPI=ON); fi
cmake --preset "$preset"
cmake --build --preset "$preset" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
ctest --preset "$preset" --output-junit "$PWD/$build/results.xml"
cmake --install "$build" --prefix "$prefix"
cmake -S tests/native/consumer -B "$consumer" -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_PREFIX_PATH=$prefix" "${args[@]}"
cmake --build "$consumer" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
ctest --test-dir "$consumer" --output-on-failure --no-tests=error
