#!/bin/sh
# Builds clean-room PhxMTLDriver.bundle (macOS Metal Driver Plugin powered by air2aco + PhxGPU.kext).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
MESA_SRC=${1:-${MESA_SRC:-$HOME/mesa-src}}
MESA_BLD=${2:-$MESA_SRC/build}
AIR2ACO=${3:-$HERE/../../compiler/air2aco}
OUT="$HERE/PhxMTLDriver.bundle"

mkdir -p "$OUT/Contents/MacOS"
cp "$HERE/Info.plist" "$OUT/Contents/Info.plist"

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

clang++ -std=c++17 -O2 -fPIC $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_text_parser.cpp" -o "$HERE/air_text_parser.o"
clang++ -std=c++17 -O2 -fPIC $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_bitcode.cpp" -o "$HERE/air_bitcode.o"
clang++ -std=c++17 -O2 -fPIC $DEFS -Wall -Wno-unused-function -Wno-c99-designator $INCS \
  -c "$AIR2ACO/air_to_nir_aco.cpp" -o "$HERE/air_to_nir_aco.o"
clang++ -std=c++17 -O3 -mavx2 -mf16c -fPIC -fobjc-arc $DEFS -Wall -Wno-unused-function -Wno-protocol -Wno-nullability-completeness -Wno-objc-protocol-property-synthesis $INCS \
  -c "$HERE/PhxMTLDriver.mm" -o "$HERE/PhxMTLDriver.o"

clang++ -std=c++17 -O2 -bundle -fobjc-arc \
  "$HERE/air_text_parser.o" "$HERE/air_bitcode.o" "$HERE/air_to_nir_aco.o" \
  "$HERE/PhxMTLDriver.o" \
  $LIBS \
  -framework Foundation -framework Metal -framework IOSurface -framework IOKit -framework CoreFoundation \
  -lz -lm -lpthread \
  -o "$OUT/Contents/MacOS/PhxMTLDriver"

codesign -s - --force "$OUT" >/dev/null 2>&1 || true
echo "built $OUT ($(stat -f%z "$OUT/Contents/MacOS/PhxMTLDriver") bytes)"
