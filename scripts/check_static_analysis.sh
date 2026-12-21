#!/usr/bin/env bash
# Run portable C++ static analysis (clang-tidy with Clang Static Analyzer, and
# optionally GCC -fanalyzer) from the repository root. Run through
# `uv run --locked --no-sync` to use the clang-tidy pinned in uv.lock, or set
# CLANG_TIDY to override.
set -euo pipefail

gcc_analyzer=0
files=()
for arg in "$@"; do
  case "$arg" in
    --gcc-analyzer) gcc_analyzer=1 ;;
    *) files+=("$arg") ;;
  esac
done

tidy=${CLANG_TIDY:-clang-tidy}
if ! command -v "$tidy" >/dev/null 2>&1; then
  echo "error: clang-tidy not found (run via 'uv run --locked --no-sync' or set CLANG_TIDY)" >&2
  exit 1
fi

build_dir=".artifacts/cuda"
if [[ ! -f "$build_dir/compile_commands.json" ]]; then
  cmake --preset cuda >/dev/null
fi

targets=()
if [[ ${#files[@]} -eq 0 ]]; then
  for src in csrc/core/*.cpp; do
    [[ -f "$src" ]] && targets+=("$src")
  done
else
  has_header=0
  for path in "${files[@]}"; do
    case "$path" in
      csrc/core/*.cpp)
        [[ -f "$path" ]] && targets+=("$path")
        ;;
      include/tonari/neighbor_list.hpp|csrc/core/*.h|csrc/core/*.hpp)
        has_header=1
        ;;
    esac
  done
  if [[ $has_header -eq 1 ]]; then
    targets=()
    for src in csrc/core/*.cpp; do
      [[ -f "$src" ]] && targets+=("$src")
    done
  fi
fi

if [[ ${#targets[@]} -gt 0 ]]; then
  extra_args=()
  cxx=${CXX:-c++}
  if command -v "$cxx" >/dev/null 2>&1; then
    crt=$("$cxx" -print-file-name=crtbegin.o 2>/dev/null || true)
    if [[ -n "$crt" && "$crt" != "crtbegin.o" && -f "$crt" ]]; then
      extra_args+=(--extra-arg="--gcc-install-dir=$(dirname "$crt")")
    fi
  fi
  "$tidy" --quiet --warnings-as-errors='*' "${extra_args[@]}" -p "$build_dir" "${targets[@]}"
fi

if [[ $gcc_analyzer -eq 1 ]]; then
  analyzer_dir=".artifacts/analyze"
  cmake -S . -B "$analyzer_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=OFF \
    -DTONARI_BUILD_MPI=OFF \
    -DTONARI_ENABLE_ANALYZER=ON
  cmake --build "$analyzer_dir" --target tonari_core --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
fi
