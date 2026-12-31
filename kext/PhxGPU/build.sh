#!/bin/sh
# Builds clean-room PhxGPU.kext (com.phxmetal.PhxGPU) on macOS using MacKernelSDK.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
KSDK=${1:-${MAC_KERNEL_SDK:-$HOME/MacKernelSDK}}
OUT="$HERE/PhxGPU.kext"

mkdir -p "$OUT/Contents/MacOS"
cp "$HERE/Info.plist" "$OUT/Contents/Info.plist"

CFLAGS="-arch x86_64 -mkernel -nostdinc -fno-builtin -fno-common \
  -fno-exceptions -fno-rtti -fapple-kext -mno-red-zone -mcmodel=kernel \
  -DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE -DAPPLE -DNeXT \
  -O2 -Wall -Wno-unused-function -Wno-unused-parameter \
  -isysroot $KSDK \
  -I$KSDK/Headers \
  -I$KSDK/Headers/libkern \
  -I$KSDK/Headers/bsd \
  -I$KSDK/Headers/mach \
  -I$HERE \
  -I$HERE/../../include"

clang -arch x86_64 -mkernel -nostdinc -fno-builtin -fno-common -mno-red-zone -mcmodel=kernel \
  -DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE -DAPPLE -DNeXT -O2 \
  -isysroot "$KSDK" -I"$KSDK/Headers" -I"$KSDK/Headers/mach" \
  -c "$HERE/PhxGPU_info.c" -o "$HERE/PhxGPU_info.o"
clang++ -std=c++17 $CFLAGS -c "$HERE/PhxGpuVm.cpp" -o "$HERE/PhxGpuVm.o"
clang++ -std=c++17 $CFLAGS -c "$HERE/PhxGPU.cpp"   -o "$HERE/PhxGPU.o"

clang++ -arch x86_64 -mkernel -nostdlib -Xlinker -kext \
  -isysroot "$KSDK" \
  -L"$KSDK/Library/universal" \
  -L"$(xcrun --show-sdk-path)/usr/lib" \
  "$HERE/PhxGPU_info.o" "$HERE/PhxGpuVm.o" "$HERE/PhxGPU.o" \
  -lkmodc++ -lkmod -lcc_kext \
  -o "$OUT/Contents/MacOS/PhxGPU"

codesign -s - --force "$OUT" >/dev/null 2>&1 || true
echo "built $OUT ($(stat -f%z "$OUT/Contents/MacOS/PhxGPU") bytes)"
