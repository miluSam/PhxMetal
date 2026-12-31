#!/bin/sh
# SPDX-License-Identifier: MIT
#
# Installs a macOS DisplayVendorID Retina HiDPI override plist for PhxDisplay panels.
# Automatically detects the active DisplayVendorID and DisplayProductID from ioreg,
# or accepts explicit arguments: ./install_hidpi.sh <width> <height> [vendorHex] [productHex]
#
set -eu

W="${1:-2880}"
H="${2:-1800}"

detect_display_ids() {
    python3 - <<'PY'
import subprocess, re
out = subprocess.check_output(["ioreg", "-r", "-c", "AppleDisplay", "-d", "1"], text=True, errors="ignore")
if "DisplayVendorID" not in out:
    out = subprocess.check_output(["ioreg", "-r", "-c", "AppleBacklightDisplay", "-d", "1"], text=True, errors="ignore")
v = re.search(r'"DisplayVendorID"\s*=\s*(\d+)', out)
p = re.search(r'"DisplayProductID"\s*=\s*(\d+)', out)
if v and p:
    print(f"{int(v.group(1)):x} {int(p.group(1)):x}")
else:
    print("410c 7800")
PY
}

if [ $# -ge 4 ]; then
    VID="$3"
    PID="$4"
else
    read -r VID PID <<EOF
$(detect_display_ids)
EOF
fi

W2=$((W / 2))
H2=$((H / 2))
OUT_DIR="/Library/Displays/Contents/Resources/Overrides/DisplayVendorID-${VID}"
OUT_FILE="${OUT_DIR}/DisplayProductID-${PID}"

echo "Installing HiDPI override for ${W}x${H} (2x Retina ${W2}x${H2}) -> ${OUT_FILE}"
sudo mkdir -p "$OUT_DIR"

python3 - "$W" "$H" "$VID" "$PID" "$OUT_FILE" <<'PY'
import plistlib, struct, sys

w = int(sys.argv[1])
h = int(sys.argv[2])
vid = int(sys.argv[3], 16)
pid = int(sys.argv[4], 16)
out_file = sys.argv[5]

# Candidate logical HiDPI resolutions (scaled 2x backing) + native
modes = [
    (w, h, 0x00000001),           # native 1x
    (w // 2, h // 2, 0x00000001), # crisp 2x Retina default
]
# Add intermediate HiDPI scaled options preserving aspect ratio
for scale in (0.60, 0.55, 0.45):
    sw = int(round((w * scale) / 16.0)) * 16
    sh = int(round((sw * h) / float(w) / 2.0)) * 2
    if sw >= 1024 and sh >= 640 and (sw, sh) not in [(m[0], m[1]) for m in modes]:
        modes.append((sw, sh, 0x00000001))

scale_res = []
for mw, mh, flags in modes:
    # 16-byte CoreDisplay scale-resolutions entry: width, height, flags (0x1 = HiDPI)
    scale_res.append(struct.pack(">IIII", mw, mh, flags, 0x00200000))

plist = {
    "DisplayProductName": "PhxMetal Retina Display",
    "DisplayVendorID": vid,
    "DisplayProductID": pid,
    "scale-resolutions": scale_res,
}
tmp = "/tmp/phx_hidpi.plist"
with open(tmp, "wb") as f:
    plistlib.dump(plist, f)
PY

sudo cp /tmp/phx_hidpi.plist "$OUT_FILE"
sudo chown root:wheel "$OUT_FILE"
sudo chmod 644 "$OUT_FILE"
rm -f /tmp/phx_hidpi.plist
echo "Done! Reboot or re-login to apply Retina HiDPI scaling."
