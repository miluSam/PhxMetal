#!/bin/sh
# Builds clean-room libphxvcn.a and phx_vcn_test (AMD VCN 4.0.2 hardware video decoder).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
clang++ -std=c++17 -O2 -Wall -Wextra -I"$HERE/../include" -c "$HERE/phx_vcn_dec.cpp" -o "$HERE/phx_vcn_dec.o"
ar rcs "$HERE/libphxvcn.a" "$HERE/phx_vcn_dec.o"
clang++ -std=c++17 -O2 -fobjc-arc -Wall -Wextra -I"$HERE/../include" \
    "$HERE/phx_vcn_test.mm" "$HERE/libphxvcn.a" \
    -framework Foundation -framework IOKit -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
    -o "$HERE/phx_vcn_test"
echo "built $HERE/libphxvcn.a and $HERE/phx_vcn_test"
