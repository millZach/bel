#!/usr/bin/env bash
# Build offline. Use a local Jolt 5.6 Release library compiled with AVX2.
set -euo pipefail
cd "$(dirname "$0")"
root=${JOLT_HOME:-local/Jolt}
test -s "$root/lib/libJolt.a"
mkdir -p build
opts=(-std=c++20 -O3 -ffp-contract=off -fPIC -fopenmp -pthread -DNDEBUG -DJPH_USE_CPU_COMPUTE -DJPH_OBJECT_STREAM -mavx2 -mbmi -mpopcnt -mlzcnt -mf16c -mfma -mfpmath=sse)
for v in AVX2 AVX SSE4_1 SSE4_2 LZCNT TZCNT F16C FMADD; do opts+=("-DJPH_USE_$v"); done
target=stride
if [[ ${FL_ARMOR:-0} == 1 ]]; then
  target=outer
  opts+=(-DFL_ARMOR)
  test -s src/outer.hpp
fi
if [[ ${FL_TRACK:-0} == 1 ]]; then
  target=course
  opts+=(-DFL_TRACK -DFL_ARMOR)
  test -s src/track.hpp
fi
if [[ ${FL_LAND:-0} == 1 || ${FL_CAST:-0} == 1 ]]; then
  if [[ $target == course ]]; then
    # Terrain tiles with the landing contact, for jumps and landings on a course.
    test "${FL_CAST:-0}" != 1
    target=arena
    opts+=(-DFL_LAND)
  else
    opts+=(-DFL_ARMOR)
    if [[ ${FL_CAST:-0} == 1 ]]; then
      target=cast
      opts+=(-DFL_CAST)
    else
      target=landing
      opts+=(-DFL_LAND)
    fi
  fi
fi
if [[ ${FL_GRIP:-0} == 1 ]]; then
  test "$target" = stride
  target=grip
  opts+=(-DFL_GRIP)
fi
nice -n 15 g++ "${opts[@]}" -isystem "$root/include" -shared -Wl,-z,defs src/world.cpp "$root/lib/libJolt.a" -o "build/lib$target.next.so"
mv "build/lib$target.next.so" "build/lib$target.so"
