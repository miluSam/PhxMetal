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
    print("4118 780")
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

echo "Installing full Retina HiDPI + scaled resolution override for ${W}x${H} (2x Retina ${W2}x${H2}) -> ${OUT_FILE}"
sudo mkdir -p "$OUT_DIR"

python3 - "$W" "$H" "$VID" "$PID" "$OUT_FILE" <<'PY'
import plistlib, struct, sys

w = int(sys.argv[1])
h = int(sys.argv[2])
vid = int(sys.argv[3], 16)
pid = int(sys.argv[4], 16)
out_file = sys.argv[5]

aspect = w / float(h)

# Complete aspect-matched logical resolution ladder (HiDPI 2x + Low-Res 1x)
if abs(aspect - 1.6) < 0.03:  # 16:10 (2880x1800, 2560x1600, 3072x1920, etc.)
    hidpi_candidates = [
        (1024, 640),
        (1152, 720),
        (1280, 800),
        (1440, 900),
        (1536, 960),
        (1680, 1050),
        (1728, 1080),
        (1920, 1200),
        (2048, 1280),
        (2304, 1440),
    ]
    lores_candidates = [
        (1280, 800),
        (1440, 900),
        (1680, 1050),
        (1920, 1200),
        (2048, 1280),
        (2304, 1440),
        (2560, 1600),
        (w, h),
    ]
else:  # Generic 16:9 / 3:2 / ultrawide panels
    hidpi_candidates = []
    for scale in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.6667, 0.75):
        sw = int(round((w * scale) / 16.0)) * 16
        sh = int(round((sw / aspect) / 2.0)) * 2
        if sw >= 1024 and sh >= 576:
            hidpi_candidates.append((sw, sh))
    lores_candidates = [(sw, sh) for sw, sh in hidpi_candidates] + [(w, h)]

# Ensure exact native 2x (w//2, h//2) is always included
native_2x = (w // 2, h // 2)
if native_2x not in hidpi_candidates:
    hidpi_candidates.append(native_2x)

# Filter to valid backing sizes (<= 8192x4096 scaler limit) and deduplicate
scale_res = []
seen = set()

# 1. HiDPI 2x modes (16-byte entry: width, height, flags=0x1 [or 0x9 default], 0x00200000)
for mw, mh in sorted(set(hidpi_candidates)):
    if mw * 2 <= 8192 and mh * 2 <= 4096 and mw <= w and mh <= h:
        flags = 0x00000009 if (mw, mh) == native_2x else 0x00000001
        key = (mw, mh, 1)
        if key not in seen:
            seen.add(key)
            scale_res.append(struct.pack(">IIII", mw, mh, flags, 0x00200000))

# 2. Standard 1x (Low-Res) modes (8-byte entry: width, height) for "Show all resolutions"
for mw, mh in sorted(set(lores_candidates)):
    if mw <= w and mh <= h:
        key = (mw, mh, 0)
        if key not in seen:
            seen.add(key)
            scale_res.append(struct.pack(">II", mw, mh))

plist = {
    "DisplayProductName": "PhxMetal Retina Display",
    "DisplayVendorID": vid,
    "DisplayProductID": pid,
    "default-resolution": struct.pack(">IIII", native_2x[0], native_2x[1], 0x00000001, 0x00200000),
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
