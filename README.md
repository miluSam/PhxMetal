<h1 align="center">PhxMetal</h1>

<p align="center">
  <b>100% Clean-Room Native AMD Phoenix / Hawk Point (RDNA3 / Radeon 780M / 740M) macOS GPU, Display, Metal, VCN &amp; Platform Stack</b><br>
  AIR → NIR → ACO → GFX11 PM4 · DCN 3.1.4 120 Hz Zero-Copy &amp; HW Cursor · VCN 4.0.2 HW Decode · Zen 4 CPPC · Native AMD USB4 Patch
</p>

<p align="center">
  <a href="README_CN.md">简体中文</a> ·
  <a href="LICENSE">MIT License</a>
</p>

---

## Overview

**PhxMetal** is an open-source, 100% clean-room native macOS graphics, display, and platform driver stack for **AMD Ryzen 7040 ("Phoenix") / 8040 ("Hawk Point") RDNA3 APUs** (`gfx1103`).

Unlike translation layers that route Metal through Vulkan/SPIR-V, PhxMetal compiles Apple Metal **AIR bitcode** directly through **Mesa NIR + Mesa ACO** into native **RDNA3 (GFX11) machine code** and submits raw **PM4 packets** directly to hardware rings managed by `PhxGPU.kext` — with zero closed-source graphics dependencies.

### Architecture

```
macOS Apps / SkyLight WindowServer / CoreImage / AppKit / Safari
                           │
                           ▼
        PhxMTLDriver.bundle  (Native Metal Driver Plugin)
          ├── compiler/air2aco  (Apple AIR → Mesa NIR → Mesa ACO → GFX11 ISA)
          ├── video/            (VCN 4.0.2 HEVC/H.264/AV1/VP9 HW Video Decoder)
          └── Direct GFX11 PM4 Command Buffer & Zero-Copy IOSurface Submission
                           │  IOConnectCallMethod (phx_gpu_abi.h)
                           ▼
         PhxGPU.kext (com.phxmetal.PhxGPU)
          ├── PSP 13.0.4 Firmware Loader & SMU 13.0.4 DPM / GFXCLK Control
          ├── GFX11 4-Level GPUVM (per-process VMID LRU + UTCL2 TLB) & PM4 Rings
          ├── DCN 3.1.4 Zero-Copy GART Scanout, 120 Hz eDP Link Training & HW Cursor
          ├── DCN 3.1.4 PWM / DPCD AUX Backlight, Night Shift 3×3 Color Matrix
          ├── VCN 4.0.2 Unified Queue & MMHUB 3.0.1 Bring-Up
          └── AMD Zen 4 Native Hardware Autonomous CPPC + CPB Boost (4.5+ GHz)
                           │
                           ▼
       PhxDisplay.kext (com.phxmetal.PhxDisplay)
          ├── PhxAMDFramebuffer (IOFramebuffer, 120 Hz / 60 Hz ProMotion-style modes, HiDPI)
          ├── PhxAccelerator & PhxAGDC (IOPresentment, CompositorMetal, Activity Monitor GPU History)
          ├── PhxBacklightHandler & PhxAcpiHotkeys (Fn brightness/media keys, Lenovo VPC0 + generic)
          └── Native Clamshell Lid-Close Pitch-Black Sleep, Auto-Lock & Instant Wake (~34 ms)
```

---

## Verified Features

Hardware-verified on **Lenovo Xiaoxin Pro 14 2024** (AMD Ryzen 7 7840HS / Radeon 780M `1002:15bf` rev `0xc7`, 2880×1800 @ 120 Hz eDP, macOS Tahoe 26.7.5) and generalized for AMD Phoenix / Hawk Point APUs:

| Subsystem | Status | Highlights |
| --- | --- | --- |
| **Native Metal 3D & Compute** | ✅ Verified | `PhxMTLDriver.bundle` + `air2aco` (AIR → NIR → ACO → GFX11 ISA → raw PM4); SkyLight Liquid Glass / blur / CoreImage / SF Symbols / dynamic wallpapers |
| **DCN 3.1.4 Zero-Copy Display** | ✅ Verified | Zero-copy IOSurface GART scanout, auto-detected 256 B EDID (CEA-861 + DisplayID 1.3/2.0) with universal `OTG0`/`HUBP0` fallback, ProMotion-style **120 Hz / 60 Hz** mode switching, Retina HiDPI |
| **Native Hardware Cursor** | ✅ Verified | Double-buffered DCN 3.1.4 `HUBP0` + `CNVC0` hardware cursor (bypasses Metal compositing for zero-latency 120 Hz pointer) |
| **VCN 4.0.2 Hardware Video** | ✅ Verified | In-kernel VCN 4.0.2 unified queue + `video/` library |
| **Zen 4 Autonomous CPPC Boost** | ✅ Verified | Unlocks Zen 4 P0 + CPB + hardware CPPC autonomous boost across all cores via `mp_rendezvous_no_intrs` (1.39 GHz UEFI lock → 4.5+ GHz), with AC/Battery adaptive EPP & GFXCLK profiles |
| **Native Clamshell Lid Sleep & Auto-Lock** | ✅ Verified | Hooks `IOPMrootDomain` clamshell events, cuts hardware `PWRSEQ0_PANEL_PWRSEQ_CNTL[PANEL_BLON]` for true LED-off pitch-black sleep, drops GPU/CPU to low power, dispatches native `Ctrl+Cmd+Q` lock screen, wakes in ~34 ms with HiDPI 120 Hz intact |
| **Backlight, Night Shift & GPU History** | ✅ Verified | Auto-detects PWM (`PWRSEQ0`) or DPCD AUX backlight, native `Night Shift` / ColorSync 3×3 gamut matrix, live **Activity Monitor → GPU History** (`PerformanceStatistics`) |
| **AMD USB4 / Thunderbolt 40 Gbps Patch** | ✅ Verified | `patches/openusb4_amd_phoenix.patch` adds native AMD Pink Sardine (`1022:1668`/`1669`) & Rembrandt (`1022:162e`/`162f`) SW CM support to [OpenUSB4](https://github.com/yuanshuai2017/OpenUSB4) (40 Gb/s, `GP11` `1022:14ef` TRP pairing, native System Information & Thunderbolt networking) |

### Supported PCI IDs (`PhxGPU.kext`)

| PCI ID | APU / GPU | CUs |
| --- | --- | --- |
| `1002:15bf` | AMD Radeon 780M (Phoenix) | 12 CU |
| `1002:1900` | AMD Radeon 780M (Hawk Point) | 12 CU |
| `1002:15c8` | AMD Radeon 740M (Phoenix2) | 4 CU |
| `1002:164e` | AMD Radeon Graphics (Raphael / Phoenix) | 2 CU |

---

## Repository Structure

```
PhxMetal/
├── include/
│   └── phx_gpu_abi.h              # Shared kernel <-> userspace IOUserClient ABI
├── kext/
│   ├── PhxGPU/                    # Primary PCI GPU, VM, PM4, DCN 3.1.4, VCN 4.0.2 & Zen 4 CPPC kext
│   └── PhxDisplay/                # IOFramebuffer, IOAccelerator, AGDC, Backlight, Hotkeys & Lid-Sleep kext
├── compiler/
│   └── air2aco/                   # Apple AIR bitcode/text -> Mesa NIR -> Mesa ACO -> RDNA3 ISA compiler
├── plugin/
│   └── PhxMTLDriver/              # macOS Metal Driver Plugin bundle (PhxMTLDriver.bundle)
├── runtime/
│   └── phxmtl/                    # Standalone Metal runtime & benchmark harness
├── video/                         # VCN 4.0.2 hardware video decode library & test
├── patches/
│   ├── mesa_aco_optimizer.patch   # Upstream Mesa ACO null parent_instr guard patch (MIT)
│   └── openusb4_amd_phoenix.patch # AMD Phoenix/Rembrandt USB4 SW CM patch for OpenUSB4 (BSD-3-Clause)
├── scripts/
│   └── install_hidpi.sh           # macOS DisplayVendorID Retina HiDPI override helper
├── LICENSE
├── README.md
└── README_CN.md
```

---

## Building

### Prerequisites (on macOS x86_64)
1. **Xcode Command Line Tools** (`clang`, `clang++`, `kmutil`).
2. **[MacKernelSDK](https://github.com/acidanthera/MacKernelSDK)** (default path `$HOME/MacKernelSDK` or pass via `$1` / `MAC_KERNEL_SDK`).
3. **Mesa (MIT)** source built with `-Dgallium-drivers= -Dvulkan-drivers=amd` (static `libaco.a`, `libnir.a`, `libamd_common.a`, `libaddrlib.a`, `libmesa_util.a`), with `patches/mesa_aco_optimizer.patch` applied (default path `$HOME/mesa-src` or pass via `$1` / `MESA_SRC`).
4. **AMD Phoenix firmware blobs** (`psp_13_0_4_toc.bin`, `gc_11_0_1_*.bin`, `sdma_6_0_1.bin`, `dcn_3_1_4_dmcub.bin`, `vcn_4_0_2.bin` from `linux-firmware/amdgpu/`) placed in `/Users/Shared/gpu/fw/`.

### Build Steps

```bash
# 1. Build PhxGPU.kext (install into OpenCore EFI/OC/Kexts)
./kext/PhxGPU/build.sh /path/to/MacKernelSDK

# 2. Build PhxDisplay.kext (install into /Library/Extensions & rebuild AuxiliaryKernelExtensions.kc)
./kext/PhxDisplay/build.sh /path/to/MacKernelSDK

# 3. Build PhxMTLDriver.bundle (install into /Library/GPUBundles/PhxMTLDriver.bundle)
./plugin/PhxMTLDriver/build.sh /path/to/mesa-src /path/to/mesa-src/build

# 4. (Optional) Build standalone air2aco CLI & VCN decode library
./compiler/air2aco/build.sh /path/to/mesa-src /path/to/mesa-src/build
./video/build.sh

# 5. (Optional) Install Retina HiDPI scaling override for your panel
./scripts/install_hidpi.sh 2880 1800
```

### AMD USB4 / Thunderbolt 40 Gbps (Optional Companion)

```bash
git clone https://github.com/yuanshuai2017/OpenUSB4.git
cd OpenUSB4
git apply /path/to/PhxMetal/patches/openusb4_amd_phoenix.patch
make
# Copy build/OpenUSB4.kext into OpenCore EFI/OC/Kexts and add it to config.plist
```

---

## Boot-Args & Runtime Sysctls

### Boot-Args
- `phx_edp120=0|1` — Force disable (`0`) or force enable (`1`) 120 Hz eDP retraining (default: auto from EDID).
- `phx_hwcursor=0|1` — Enable/disable DCN 3.1.4 native hardware cursor (default: `1`).
- `phx_zerocopy=0|1` — Enable/disable zero-copy IOSurface GART scanout (default: `1`).
- `phx_epp=0..255` — Initial Zen 4 CPPC Energy Performance Preference on AC (default: `32` = `0x20`).
- `phx_gfxmin=400..2700` — Initial SMU soft minimum GFXCLK in MHz on AC (default: `1800`).
- `phx_lid_action=0|1|2` — Clamshell lid-close action: `0` = off, `1` = hardware panel-off + low-power sleep, `2` = hardware panel-off + low-power sleep + auto-lock screen (default: `2`).

### Live Telemetry (`sysctl debug.phx*`)
- `debug.phxgpu_booted`, `debug.phxgpu_hangs`, `debug.phxgpu_gfxclk`, `debug.phxgpu_edp_mhz`, `debug.phxgpu_vcn_ready`
- `debug.phxgpu_cpu_cppc`, `debug.phxgpu_cpu_epp` (RW), `debug.phxgpu_bl_level` (RW)
- `debug.phxdisp_hwcursor`, `debug.phxdisp_zerocopy`, `debug.phxdisp_lid_action` (RW), `debug.phxdisp_ac_power`

---

## Roadmap
- Multi-head external HDMI 2.1 / USB-C DisplayPort output (DCN 3.1.4 Pipe 1 hotplug, DDC I2C / DP AUX1–4 EDID, and `HDAU` audio ELD).
- Additional RDNA3 / RDNA3.5 APU families (Strix Point / Krackan Point).

## License

PhxMetal is licensed under the **MIT License** — see [LICENSE](LICENSE) for full details and third-party notices.
