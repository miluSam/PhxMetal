#!/bin/sh
# Builds air2aco (Open-Source Apple AIR -> Mesa NIR -> Mesa ACO -> RDNA3 ISA compiler & 780M runner).
set -eu
MESA_SRC=${1:-${MESA_SRC:-$HOME/mesa-src}}
MESA_BLD=${2:-$MESA_SRC/build}
HERE=$(cd "$(dirname "$0")" && pwd)

INCS="-I$HERE
  -I$HERE/../../include
  -I$MESA_SRC/include
  -I$MESA_SRC/src
  -I$MESA_SRC/src/compiler
  -I$MESA_SRC/src/compiler/nir
  -I$MESA_SRC/src/amd/common
  -I$MESA_SRC/src/amd/compiler
  -I$MESA_BLD/src
  -I$MESA_BLD/src/compiler
  -I$MESA_BLD/src/compiler/nir
  -I$MESA_BLD/src/amd/common
  -I$MESA_BLD/src/amd/compiler"

LIBS="$MESA_BLD/src/amd/compiler/libaco.a
  $MESA_BLD/src/amd/common/libamd_common.a
  $MESA_BLD/src/amd/addrlib/libaddrlib.a
  $MESA_BLD/src/compiler/nir/libnir.a
  $MESA_BLD/src/compiler/libcompiler.a
  $MESA_BLD/src/util/libmesa_util.a
  $MESA_BLD/src/c11/impl/libmesa_util_c11.a
  $MESA_BLD/src/util/blake3/libblake3.a
  $MESA_BLD/src/util/libmesa_util_simd.a"

clang++ -std=c++17 -O2 -DNDEBUG -DMESA_DEBUG=0 -DBUILDING_MESA \
  -DHAVE_FUNC_ATTRIBUTE_PACKED -DHAVE_FUNC_ATTRIBUTE_FLATTEN -DHAVE_FUNC_ATTRIBUTE_UNUSED \
  -DHAVE_FUNC_ATTRIBUTE_CONST -DHAVE_FUNC_ATTRIBUTE_PURE -DHAVE_FUNC_ATTRIBUTE_MALLOC \
  -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL -DHAVE_FUNC_ATTRIBUTE_NORETURN \
  -Wall -Wno-unused-function -Wno-c99-designator \
  -DHAVE_PTHREAD=1 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_TIMESPEC_GET=1 -D_GNU_SOURCE $INCS \
  "$HERE/air_text_parser.cpp" \
  "$HERE/air_bitcode.cpp" \
  "$HERE/air_to_nir_aco.cpp" \
  "$HERE/phx_direct_compute.cpp" \
  "$HERE/air2aco_main.cpp" \
  $LIBS \
  -framework IOKit -framework CoreFoundation -lz -lm -lpthread \
  -o "$HERE/air2aco"

echo "built $HERE/air2aco"
