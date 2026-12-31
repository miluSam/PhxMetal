#!/bin/sh
# Builds phxmtl_bench (Open-Source Direct-PM4 PhxMTLRuntime + air2aco benchmark on Radeon 780M).
set -eu
MESA_SRC=${1:-${MESA_SRC:-$HOME/mesa-src}}
MESA_BLD=${2:-$MESA_SRC/build}
HERE=$(cd "$(dirname "$0")" && pwd)
AIR2ACO=${3:-$HERE/../../compiler/air2aco}

INCS="-I$HERE
  -I$AIR2ACO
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

DEFS="-DNDEBUG -DMESA_DEBUG=0 -DBUILDING_MESA \
  -DHAVE_FUNC_ATTRIBUTE_PACKED -DHAVE_FUNC_ATTRIBUTE_FLATTEN -DHAVE_FUNC_ATTRIBUTE_UNUSED \
  -DHAVE_FUNC_ATTRIBUTE_CONST -DHAVE_FUNC_ATTRIBUTE_PURE -DHAVE_FUNC_ATTRIBUTE_MALLOC \
  -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL -DHAVE_FUNC_ATTRIBUTE_NORETURN \
  -DHAVE_PTHREAD=1 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_TIMESPEC_GET=1 -D_GNU_SOURCE"

LIBS="$MESA_BLD/src/amd/compiler/libaco.a
  $MESA_BLD/src/amd/common/libamd_common.a
  $MESA_BLD/src/amd/addrlib/libaddrlib.a
  $MESA_BLD/src/compiler/nir/libnir.a
  $MESA_BLD/src/compiler/libcompiler.a
  $MESA_BLD/src/util/libmesa_util.a
  $MESA_BLD/src/c11/impl/libmesa_util_c11.a
  $MESA_BLD/src/util/blake3/libblake3.a
  $MESA_BLD/src/util/libmesa_util_simd.a"

clang++ -std=c++17 -O2 $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_text_parser.cpp" -o "$HERE/air_text_parser.o"
clang++ -std=c++17 -O2 $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_bitcode.cpp" -o "$HERE/air_bitcode.o"
clang++ -std=c++17 -O2 $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_to_nir_aco.cpp" -o "$HERE/air_to_nir_aco.o"
clang++ -std=c++17 -O2 -fobjc-arc $DEFS -Wall -Wno-unused-function $INCS \
  -c "$HERE/PhxMTLRuntime.mm" -o "$HERE/PhxMTLRuntime.o"
clang++ -std=c++17 -O2 -fobjc-arc $DEFS -Wall -Wno-unused-function $INCS \
  -c "$HERE/phxmtl_bench.mm" -o "$HERE/phxmtl_bench.o"

clang++ -std=c++17 -O2 -fobjc-arc \
  "$HERE/air_text_parser.o" "$HERE/air_bitcode.o" "$HERE/air_to_nir_aco.o" \
  "$HERE/PhxMTLRuntime.o" "$HERE/phxmtl_bench.o" \
  $LIBS \
  -framework Foundation -framework Metal -framework IOKit -framework CoreFoundation -lz -lm -lpthread \
  -o "$HERE/phxmtl_bench"

echo "built $HERE/phxmtl_bench"
