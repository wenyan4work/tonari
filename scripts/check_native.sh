#!/usr/bin/env bash
# Run from the source root. Each preset gets its own install and consumer tree.
set -euo pipefail
preset=${1:?expected cuda or cuda-mpi}
case "$preset" in
  cuda|cuda-mpi) ;;
  *) exit 2 ;;
esac
build=".artifacts/$preset"
prefix="$PWD/$build/install"
consumer="$build/consumer"
args=()
if [[ $preset == *-mpi ]]; then args+=(-DUSE_MPI=ON); fi
cmake --preset "$preset"
cmake --build --preset "$preset" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
ctest --preset "$preset" --output-junit "$PWD/$build/results.xml"
cmake --install "$build" --prefix "$prefix"
cmake -S tests/native/consumer -B "$consumer" -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_PREFIX_PATH=$prefix" "${args[@]}"
cmake --build "$consumer" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
ctest --test-dir "$consumer" --output-on-failure --no-tests=error
