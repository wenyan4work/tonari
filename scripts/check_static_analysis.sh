#!/usr/bin/env bash
# Run portable C++ static analysis (clang-tidy with Clang Static Analyzer, and
# optionally GCC -fanalyzer) from the repository root.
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
  echo "error: clang-tidy not found on PATH (set CLANG_TIDY or install clang-tidy)" >&2
  exit 1
fi

build_dir=".artifacts/cpu"
if [[ ! -f "$build_dir/compile_commands.json" ]]; then
  cmake --preset cpu -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null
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
      include/tonari/*.hpp|csrc/core/*.h|csrc/core/*.hpp)
        has_header=1
        ;;
    esac
  done
  if [[ $has_header -eq 1 && ${#targets[@]} -eq 0 ]]; then
    for src in csrc/core/*.cpp; do
      [[ -f "$src" ]] && targets+=("$src")
    done
  fi
fi

if [[ ${#targets[@]} -gt 0 ]]; then
  "$tidy" --quiet --warnings-as-errors='*' -p "$build_dir" "${targets[@]}"
fi

if [[ $gcc_analyzer -eq 1 ]]; then
  analyzer_dir=".artifacts/analyze"
  cmake -S . -B "$analyzer_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=OFF \
    -DTONARI_BUILD_CUDA=OFF \
    -DTONARI_BUILD_MPI=OFF \
    -DTONARI_ENABLE_ANALYZER=ON
  cmake --build "$analyzer_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
fi
