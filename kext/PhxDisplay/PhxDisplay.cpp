// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room macOS Display, AGDC & Accelerator Kext (PhxDisplay.kext).
//
#include "PhxDisplay.h"

#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsTypes.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <IOKit/pwr_mgt/RootDomain.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSSerialize.h>
#include <kern/clock.h>
#include <pexpert/pexpert.h>
#include <sys/sysctl.h>
#include <string.h>

// Live diagnostic switch:
//   0 = safe boot (AGDC reports 0 fbs -> guaranteed SSH boot)
//   1 = AGDC reports 1 fb + DisplayPipe enabled (no presentSurface / no async callback)
//   2 = + presentSurface (IOSurface -> DCN VRAM scanout copy)
//   3 = + sendAsyncResult64 transaction completion notification (full CompositorMetal)
static int gPhxDispMode = 3;
static int gPhxDispPresents = 0;
static int gPhxDispZeroCopy = 1; // DCN 3.1.4 zero-copy GART scanout flip (toggleable live via sysctl)
static int gPhxDispZeroCopyFlips = 0;
static int gPhxDispHwCursor = 1; // DCN 3.1.4 native hardware cursor (toggleable live via sysctl)
static int gPhxDispLidState = 1; // 1=open, 0=closed (PNP0C0D _LID)
static int gPhxDispLidAction = 2; // 0=off, 1=clamshell low-power sleep, 2=clamshell sleep + auto lock screen (MacBook default!)
static int gPhxDispAcPower = 1;   // 1=AC power, 0=Battery (ACPI0003 _PSR)
static int gPhxDispRealEdid = 0;  // 0=dynamic timing+gamut PHX EDID (preserves HiDPI), 1=raw hardware EDID
static int gPhxDispVblPll = 1;    // 1=DCN 3.1.4 hardware OTG0 scanline-phase-locked VBL PLL
static int gPhxDispVblErrUs = 0;  // Last measured VBL-to-hardware-VBlank phase error (microseconds)
static bool gPhxDispSysctlReg = false;
static PhxAcpiHotkeys *gPhxHotkeysInst = nullptr;
static PhxHotkeyHID *gPhxHidInst = nullptr;
static PhxDisplayController *gPhxDispCtrlInst = nullptr;

static int phxDispTestKeySysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = 0;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxHidInst) {
        switch (val) {
            case 1: gPhxHidInst->sendConsumerKey(kHIDUsage_Csmr_DisplayBrightnessIncrement); break;
            case 2: gPhxHidInst->sendConsumerKey(kHIDUsage_Csmr_DisplayBrightnessDecrement); break;
            case 3: gPhxHidInst->sendConsumerKey(kHIDUsage_Csmr_Mute); break;
            case 4: gPhxHidInst->sendConsumerKey(kHIDUsage_Csmr_VolumeIncrement); break;
            case 5: gPhxHidInst->sendConsumerKey(kHIDUsage_Csmr_VolumeDecrement); break;
            case 6: gPhxHidInst->sendLockScreenShortcut(); break; // macOS Ctrl+Cmd+Q Lock Screen
            default: break;
        }
    }
    return err;
}

static int phxDispTestLidSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxDispLidState;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxDispCtrlInst) {
        gPhxDispCtrlInst->simulateLidState(val != 0);
    }
    return err;
}

SYSCTL_INT(_debug, OID_AUTO, phxdisp_mode, CTLFLAG_RW, &gPhxDispMode, 0, "PhxDisplay IOPresentment stage");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_presents, CTLFLAG_RD, &gPhxDispPresents, 0, "PhxDisplay presentSurface count");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_zerocopy, CTLFLAG_RW, &gPhxDispZeroCopy, 0, "PhxDisplay zero-copy GART scanout enable");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_zc_flips, CTLFLAG_RD, &gPhxDispZeroCopyFlips, 0, "PhxDisplay zero-copy flip count");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_hwcursor, CTLFLAG_RW, &gPhxDispHwCursor, 0, "PhxDisplay DCN 3.1.4 native hardware cursor enable");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_lid_state, CTLFLAG_RD, &gPhxDispLidState, 0, "PhxDisplay ACPI lid state (1=open, 0=closed)");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_lid_action, CTLFLAG_RW, &gPhxDispLidAction, 0, "PhxDisplay lid-close action (0=off, 1=sleep, 2=sleep+lock)");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_ac_power, CTLFLAG_RD, &gPhxDispAcPower, 0, "PhxDisplay AC power state (1=AC, 0=Battery)");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_real_edid, CTLFLAG_RW, &gPhxDispRealEdid, 0, "PhxDisplay raw hardware EDID passthrough toggle");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_vbl_pll, CTLFLAG_RW, &gPhxDispVblPll, 0, "PhxDisplay hardware OTG0 scanline-locked VBL PLL enable");
SYSCTL_INT(_debug, OID_AUTO, phxdisp_vbl_err_us, CTLFLAG_RD, &gPhxDispVblErrUs, 0, "PhxDisplay VBL-to-HW-VBlank phase error (us)");
SYSCTL_PROC(_debug, OID_AUTO, phxdisp_test_key, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY,
            nullptr, 0, phxDispTestKeySysctl, "I", "PhxDisplay HID hotkey test (1=Br+,2=Br-,3=Mute,4=Vol+,5=Vol-,6=Lock)");
SYSCTL_PROC(_debug, OID_AUTO, phxdisp_test_lid, CTLTYPE_INT | CTLFLAG_RW,
            nullptr, 0, phxDispTestLidSysctl, "I", "PhxDisplay simulate clamshell lid state (0=close, 1=open)");

namespace {

static constexpr uint32_t kPhxBaseModeFlags =
    kDisplayModeValidFlag | kDisplayModeSafeFlag |
    kDisplayModeAlwaysShowFlag | kDisplayModeBuiltInFlag |
    kDisplayModeValidForMirroringFlag | kDisplayModeAcceleratorBackedFlag |
    kDisplayModeValidForHiResFlag | kDisplayModeNativeFlag;

// Standards-compliant VESA EDID 1.4 block synthesized dynamically from real hardware timing,
// physical size, and (when available) real panel chromaticity from AUX EDID.
static void buildDynamicPanelEdid(uint8_t edid[128], const PhxDispHwInfo &di) {
    if (di.hasRealEdid && gPhxDispRealEdid != 0) {
        memcpy(edid, di.edid, 128);
        return;
    }
    bzero(edid, 128);
    // Header
    edid[0] = 0x00; edid[1] = 0xFF; edid[2] = 0xFF; edid[3] = 0xFF;
    edid[4] = 0xFF; edid[5] = 0xFF; edid[6] = 0xFF; edid[7] = 0x00;
    // Manufacturer "PHX" (P=16, H=8, X=24 -> 0x4118) & Product code 0x0780
    edid[8] = 0x41; edid[9] = 0x18;
    edid[10] = 0x80; edid[11] = 0x07;
    // Manufacture week 1, year 2026
    edid[16] = 1; edid[17] = 36;
    // EDID 1.4
    edid[18] = 1; edid[19] = 4;
    // Digital DisplayPort input, 10-bit color depth (bits 6:4 = 011 -> 10bpc)
    edid[20] = 0xB5;
    // Physical size in cm from real panel EDID/hardware
    const uint32_t mmW = di.physMmW ? di.physMmW : 301u;
    const uint32_t mmH = di.physMmH ? di.physMmH : 188u;
    edid[21] = static_cast<uint8_t>((mmW + 5u) / 10u);
    edid[22] = static_cast<uint8_t>((mmH + 5u) / 10u);
    // Gamma 2.20
    edid[23] = di.hasRealEdid ? di.edid[23] : 120;
    // Feature support: sRGB, preferred timing
    edid[24] = 0x0A;
    // Chromaticity: preserve real panel primaries when AUX EDID was read, else sRGB
    if (di.hasRealEdid) {
        memcpy(edid + 25, di.edid + 25, 10);
    } else {
        edid[25] = 0xEE; edid[26] = 0x91; edid[27] = 0xA3; edid[28] = 0x54;
        edid[29] = 0x4C; edid[30] = 0x99; edid[31] = 0x26; edid[32] = 0x0F;
        edid[33] = 0x50; edid[34] = 0x54;
    }
    for (int i = 38; i < 54; i += 2) { edid[i] = 0x01; edid[i + 1] = 0x01; }

    auto writeDtd = [&](uint8_t *d, uint32_t w, uint32_t h, uint32_t hb, uint32_t vb,
                        uint32_t hso, uint32_t hsw, uint32_t vso, uint32_t vsw, uint32_t hz) {
        uint64_t pclkHz = static_cast<uint64_t>(w + hb) * static_cast<uint64_t>(h + vb) * hz;
        if (pclkHz > 655350000ull && hb > 80u) {
            // Use CVT-RBv2 reduced blanking so high-refresh pixel clock fits EDID 1.4 16-bit pclk10k!
            hb = 80u; vb = 44u; hso = 32u; hsw = 32u; vso = 3u; vsw = 6u;
            pclkHz = static_cast<uint64_t>(w + hb) * static_cast<uint64_t>(h + vb) * hz;
        }
        uint32_t pclk10k = static_cast<uint32_t>((pclkHz + 5000ull) / 10000ull);
        if (pclk10k > 0xFFFFu) pclk10k = 0xFFFFu;
        d[0]  = static_cast<uint8_t>(pclk10k & 0xFFu);
        d[1]  = static_cast<uint8_t>((pclk10k >> 8) & 0xFFu);
        d[2]  = static_cast<uint8_t>(w & 0xFFu);
        d[3]  = static_cast<uint8_t>(hb & 0xFFu);
        d[4]  = static_cast<uint8_t>((((w >> 8) & 0xFu) << 4) | ((hb >> 8) & 0xFu));
        d[5]  = static_cast<uint8_t>(h & 0xFFu);
        d[6]  = static_cast<uint8_t>(vb & 0xFFu);
        d[7]  = static_cast<uint8_t>((((h >> 8) & 0xFu) << 4) | ((vb >> 8) & 0xFu));
        d[8]  = static_cast<uint8_t>(hso & 0xFFu);
        d[9]  = static_cast<uint8_t>(hsw & 0xFFu);
        d[10] = static_cast<uint8_t>(((vso & 0xFu) << 4) | (vsw & 0xFu));
        d[11] = static_cast<uint8_t>((((hso >> 8) & 0x3u) << 6) | (((hsw >> 8) & 0x3u) << 4) |
                                     (((vso >> 4) & 0x3u) << 2) | ((vsw >> 4) & 0x3u));
        d[12] = static_cast<uint8_t>(mmW & 0xFFu);
        d[13] = static_cast<uint8_t>(mmH & 0xFFu);
        d[14] = static_cast<uint8_t>((((mmW >> 8) & 0xFu) << 4) | ((mmH >> 8) & 0xFu));
        d[17] = 0x1E; // Digital separate sync
    };

    const uint32_t w   = di.width  ? di.width  : 2880u;
    const uint32_t h   = di.height ? di.height : 1800u;
    const uint32_t hb  = di.hBlank ? di.hBlank : 80u;
    const uint32_t vb  = di.vBlank ? di.vBlank : 44u;
    const uint32_t hso = di.hSyncOff   ? di.hSyncOff   : 32u;
    const uint32_t hsw = di.hSyncWidth ? di.hSyncWidth : 32u;
    const uint32_t vso = di.vSyncOff   ? di.vSyncOff   : 3u;
    const uint32_t vsw = di.vSyncWidth ? di.vSyncWidth : 6u;
    const uint32_t maxHz = di.maxHz ? di.maxHz : 60u;

    // Descriptor #1 (byte 54..71): Native resolution @ maxHz
    writeDtd(edid + 54, w, h, hb, vb, hso, hsw, vso, vsw, maxHz);

    // Descriptor #2 (byte 72..89): Secondary 60 Hz timing if high-refresh panel, else Monitor Name
    if (maxHz >= 90u) {
        writeDtd(edid + 72, w, h, hb, vb, hso, hsw, vso, vsw, 60u);
        edid[90] = 0; edid[91] = 0; edid[92] = 0; edid[93] = 0xFC; edid[94] = 0;
        const char *name = "PhxMetal eDP\n";
        memcpy(edid + 95, name, 13);
    } else {
        edid[72] = 0; edid[73] = 0; edid[74] = 0; edid[75] = 0xFC; edid[76] = 0;
        const char *name = "PhxMetal eDP\n";
        memcpy(edid + 77, name, 13);
        edid[90] = 0; edid[91] = 0; edid[92] = 0; edid[93] = 0x10;
    }
    edid[108] = 0; edid[109] = 0; edid[110] = 0; edid[111] = 0x10;

    uint8_t sum = 0;
    for (int i = 0; i < 127; i++) sum += edid[i];
    edid[127] = static_cast<uint8_t>(256u - sum);
}

} // namespace

// ---- PhxAMDFramebuffer --------------------------------------------------------------------------

OSDefineMetaClassAndStructors(PhxAMDFramebuffer, IOFramebuffer)

bool PhxAMDFramebuffer::initWithGpu(IOService *gpu) {
    if (!IOFramebuffer::init() || !gpu) return false;
    gpu_ = gpu;
    gpu_->retain();
    refreshDisplayInfo();
    return true;
}

void PhxAMDFramebuffer::refreshDisplayInfo() {
    bzero(&dispInfo_, sizeof(dispInfo_));
    if (gpu_)
        (void)gpu_->callPlatformFunction("PhxGetDisplayInfo", false, &dispInfo_, nullptr, nullptr, nullptr);
    if (dispInfo_.width < 640u || dispInfo_.width > 7680u)   dispInfo_.width = 2880u;
    if (dispInfo_.height < 480u || dispInfo_.height > 4320u) dispInfo_.height = 1800u;
    if (dispInfo_.maxHz < 30u || dispInfo_.maxHz > 360u)     dispInfo_.maxHz = 120u;
    if (dispInfo_.curHz < 30u || dispInfo_.curHz > 360u)     dispInfo_.curHz = dispInfo_.maxHz;
    if (!dispInfo_.hBlank)     dispInfo_.hBlank = 80u;
    if (!dispInfo_.hSyncOff)   dispInfo_.hSyncOff = 32u;
    if (!dispInfo_.hSyncWidth) dispInfo_.hSyncWidth = 32u;
    if (!dispInfo_.vBlank)     dispInfo_.vBlank = 44u;
    if (!dispInfo_.vSyncOff)   dispInfo_.vSyncOff = 3u;
    if (!dispInfo_.vSyncWidth) dispInfo_.vSyncWidth = 6u;
    if (!dispInfo_.physMmW)    dispInfo_.physMmW = 301u;
    if (!dispInfo_.physMmH)    dispInfo_.physMmH = 188u;

    modes_[0] = { 1, dispInfo_.width, dispInfo_.height, dispInfo_.maxHz,
                  kPhxBaseModeFlags | kDisplayModeDefaultFlag, false, 0u, 0u, 0u };
    uint32_t cnt = 1u;
    if (dispInfo_.maxHz >= 90u) {
        modes_[cnt++] = { 2, dispInfo_.width, dispInfo_.height, 60u, kPhxBaseModeFlags, false, 0u, 0u, 0u };
    }

    // Populate universal aspect-matched GPU-scaled modes (2x Retina HiDPI backing + standard 1x)
    // directly into IOFBModes so System Settings -> Displays exposes the full Retina scaling ladder
    // and "Show all resolutions" list out of the box (even before external DisplayOverrides).
    const uint32_t physW = dispInfo_.width;
    const uint32_t physH = dispInfo_.height;
    const uint32_t scaledFlags = (kPhxBaseModeFlags & ~static_cast<uint32_t>(kDisplayModeNativeFlag));
    auto addScaledPair = [&](uint32_t sw, uint32_t sh) {
        if (sw < 640u || sw > 8192u || sh < 480u || sh > 4096u) return;
        if (sw == physW && sh == physH) return;
        for (uint32_t k = 0; k < cnt; ++k) {
            if (modes_[k].width == sw && modes_[k].height == sh) return;
        }
        if (cnt < kMaxModes) {
            modes_[cnt] = { static_cast<IODisplayModeID>(cnt + 1u), sw, sh, dispInfo_.maxHz,
                            scaledFlags, true, 0u, 0u, 0u };
            cnt++;
        }
        if (dispInfo_.maxHz >= 90u && cnt < kMaxModes) {
            modes_[cnt] = { static_cast<IODisplayModeID>(cnt + 1u), sw, sh, 60u,
                            scaledFlags, true, 0u, 0u, 0u };
            cnt++;
        }
    };

    // Check 16:10 (e.g. 2880x1800, 2560x1600, 3072x1920) vs generic aspect panels
    const bool is16by10 = (physW * 10u >= physH * 15u + physH / 2u) &&
                          (physW * 10u <= physH * 16u + physH / 2u);
    if (is16by10 && physW >= 2560u) {
        // Backing resolutions for 1920x1200, 1680x1050, 1280x800, 1024x640 (2x HiDPI) + 1x modes
        static const uint32_t k1610[][2] = {
            { 3840u, 2400u }, // -> 1920x1200 HiDPI ("More Space")
            { 3360u, 2100u }, // -> 1680x1050 HiDPI
            { 2560u, 1600u }, // -> 1280x800  HiDPI
            { 2048u, 1280u }, // -> 1024x640  HiDPI ("Larger Text")
            { 1920u, 1200u },
            { 1680u, 1050u },
            { 1440u,  900u },
            { 1280u,  800u },
        };
        for (size_t i = 0; i < sizeof(k1610) / sizeof(k1610[0]); ++i)
            addScaledPair(k1610[i][0], k1610[i][1]);
    } else if (physW >= 1920u) {
        // Generic high-res 16:9 / 3:2 / ultrawide scaling ladder (4/3x, 7/6x, 8/9x, 3/4x, 2/3x, 1/2x)
        static const uint32_t kNum[] = { 4u, 7u, 8u, 3u, 2u, 1u };
        static const uint32_t kDen[] = { 3u, 6u, 9u, 4u, 3u, 2u };
        for (size_t i = 0; i < sizeof(kNum) / sizeof(kNum[0]); ++i) {
            const uint32_t sw = ((physW * kNum[i] / kDen[i]) + 8u) & ~15u;
            const uint32_t sh = ((physH * kNum[i] / kDen[i]) + 1u) & ~1u;
            addScaledPair(sw, sh);
        }
    }

    baseModeCount_ = cnt;
    modeCount_     = cnt;
    currentMode_   = 1;
}

void PhxAMDFramebuffer::stop(IOService *provider) {
    if (vblTimer_) {
        vblTimer_->cancelTimeout();
        if (IOWorkLoop *wl = getWorkLoop())
            wl->removeEventSource(vblTimer_);
        vblTimer_->release();
        vblTimer_ = nullptr;
    }
    if (convBuf_) {
        IOFree(convBuf_, convBufBytes_);
        convBuf_ = nullptr;
        convBufBytes_ = 0;
    }
    if (cursorBuf_) {
        IOFree(cursorBuf_, 256u * 256u * 4u);
        cursorBuf_ = nullptr;
    }
    for (int i = 0; i < 2; i++) {
        if (shadowBuf_[i]) {
            IOFree(shadowBuf_[i], shadowBytes_);
            shadowBuf_[i] = nullptr;
        }
        if (scanMap_[i]) {
            scanMap_[i]->release();
            scanMap_[i] = nullptr;
            scanVramPtr_[i] = nullptr;
        }
        if (scanDesc_[i]) {
            scanDesc_[i]->release();
            scanDesc_[i] = nullptr;
        }
    }
    shadowBytes_ = 0;
    if (gpu_) {
        gpu_->release();
        gpu_ = nullptr;
    }
    IOFramebuffer::stop(provider);
}

IOReturn PhxAMDFramebuffer::enableController() {
    if (!gpu_) return kIOReturnNotReady;

    refreshDisplayInfo();
    gpu_->callPlatformFunction("PhxGetFbInfo", false, &fbMcBase_, &fbAperMem_, nullptr, nullptr);

    const uint32_t actW = dispInfo_.width;
    const uint32_t actH = dispInfo_.height;
    const uint32_t actHz = modes_[0].refreshHz ? modes_[0].refreshHz : 60u;
    const uint64_t frameBytes = static_cast<uint64_t>(actW) * static_cast<uint64_t>(actH) * 4ull;
    const uint32_t clearBytes = (frameBytes <= kScanoutSlotSize) ? static_cast<uint32_t>(frameBytes)
                                                                 : static_cast<uint32_t>(kScanoutSlotSize);

    // Map both 20 MiB double-buffered scanout slots with explicit PAT Write-Combining (overrides MTRR=UC!)
    const uint64_t slotOffs[2] = { kScanoutVramOff0, kScanoutVramOff1 };
    const IOPhysicalAddress fbPhys = fbAperMem_ ? fbAperMem_->getPhysicalAddress() : 0;
    for (int i = 0; i < 2; i++) {
        uint64_t scanOff = slotOffs[i];
        (void)gpu_->callPlatformFunction("PhxZeroScanout", false, &scanOff,
                                         reinterpret_cast<void *>(static_cast<uintptr_t>(clearBytes)),
                                         nullptr, nullptr);
        if (fbAperMem_ && !scanMap_[i]) {
            if (fbPhys) {
                scanDesc_[i] = IOMemoryDescriptor::withPhysicalAddress(
                    fbPhys + slotOffs[i], kScanoutSlotSize, kIODirectionOut);
                if (scanDesc_[i]) {
                    scanMap_[i] = scanDesc_[i]->createMappingInTask(
                        kernel_task, 0, kIOMapAnywhere | kIOMapWriteCombineCache);
                }
            }
            if (!scanMap_[i]) {
                if (scanDesc_[i]) { scanDesc_[i]->release(); scanDesc_[i] = nullptr; }
                scanDesc_[i] = IODeviceMemory::withSubRange(fbAperMem_, slotOffs[i], kScanoutSlotSize);
                if (scanDesc_[i]) {
                    scanMap_[i] = scanDesc_[i]->createMappingInTask(
                        kernel_task, 0, kIOMapAnywhere | kIOMapWriteCombineCache);
                    if (!scanMap_[i]) scanMap_[i] = scanDesc_[i]->map(kIOMapWriteCombineCache);
                    if (!scanMap_[i]) scanMap_[i] = scanDesc_[i]->map();
                }
            }
            if (scanMap_[i]) {
                scanVramPtr_[i] = reinterpret_cast<uint8_t *>(scanMap_[i]->getVirtualAddress());
            }
        }
    }
    // Hardware self-test slot 1 to guarantee it is normal writable VRAM (never protected PSP TMR!)
    if (scanVramPtr_[1]) {
        volatile uint32_t *probe = reinterpret_cast<volatile uint32_t *>(scanVramPtr_[1]);
        probe[0] = 0x50485831u;
        __asm__ __volatile__("sfence" ::: "memory");
        const uint32_t rb = probe[0];
        probe[0] = 0u;
        __asm__ __volatile__("sfence" ::: "memory");
        if (rb != 0x50485831u) {
            IOLog("PhxDisplay: slot 1 VRAM probe FAILED (rb=0x%08x), falling back to single-buffer slot 0\n", rb);
            scanMap_[1]->release();  scanMap_[1] = nullptr;
            scanDesc_[1]->release(); scanDesc_[1] = nullptr;
            scanVramPtr_[1] = nullptr;
        }
    }
    if (!convBuf_) {
        convBufBytes_ = static_cast<size_t>(actW) * 4u * kConvStripRows;
        convBuf_ = static_cast<uint32_t *>(IOMalloc(convBufBytes_));
    }
    if (!cursorBuf_) {
        cursorBuf_ = static_cast<uint32_t *>(IOMalloc(256u * 256u * 4u));
    }
    shadowBytes_ = static_cast<size_t>(clearBytes);
    for (int i = 0; i < 2; i++) {
        if (scanVramPtr_[i] && !shadowBuf_[i] && shadowBytes_ > 0) {
            shadowBuf_[i] = static_cast<uint8_t *>(IOMalloc(shadowBytes_));
            if (shadowBuf_[i]) bzero(shadowBuf_[i], shadowBytes_);
        }
    }
    // Benchmark 2 MiB sequential WC write speed into slot 0
    uint64_t wc2MbUs = 0;
    if (scanVramPtr_[0]) {
        uint64_t t0 = 0, t1 = 0, dtNs = 0;
        clock_get_uptime(&t0);
        uint64_t *p64 = reinterpret_cast<uint64_t *>(scanVramPtr_[0]);
        for (size_t k = 0; k < (2u * 1024u * 1024u) / 8u; k++) p64[k] = 0ull;
        __asm__ __volatile__("sfence" ::: "memory");
        clock_get_uptime(&t1);
        absolutetime_to_nanoseconds(t1 - t0, &dtNs);
        wc2MbUs = dtNs / 1000ull;
    }
    frontSlot_ = 0;

    // Point DCN 3.1.4 primary surface at slot 0
    uint64_t scanMc = fbMcBase_ + kScanoutVramOff0;
    uint64_t frame = 0;
    const uintptr_t dims = (static_cast<uintptr_t>(actH) << 16) | actW;
    (void)gpu_->callPlatformFunction("PhxFlipPrimary", false, &scanMc,
                                     reinterpret_cast<void *>(static_cast<uintptr_t>(actW)),
                                     reinterpret_cast<void *>(dims), &frame);
    lastOtgFrame_ = static_cast<uint32_t>(frame);

    setProperty("IOFBDependentID", reinterpret_cast<uint64_t>(this), 64);
    setProperty("IOFBDependentIndex", 0ull, 32);

    IODisplayScalerInformation scalerInfo;
    bzero(&scalerInfo, sizeof(scalerInfo));
    scalerInfo.version             = 0;
    scalerInfo.scalerFeatures      = kIOScaleCanUpSamplePixels | kIOScaleCanDownSamplePixels | kIOScaleCanSupportInset;
    scalerInfo.maxHorizontalPixels = 8192;
    scalerInfo.maxVerticalPixels   = 4096;
    setProperty(kIOFBScalerInfoKey, &scalerInfo, sizeof(scalerInfo));

    // Publish kIOFBTimingRangeKey so IOGraphicsFamily / CoreDisplay accepts OS-programmed detailed
    // scaled timings from DisplayOverrides & third-party tools via validateDetailedTiming/setDetailedTimings.
    IODisplayTimingRangeV2 timingRange;
    bzero(&timingRange, sizeof(timingRange));
    timingRange.version                        = kIOTimingRangeV2;
    timingRange.minPixelClock                  = 10000000ull;
    timingRange.maxPixelClock                  = 2400000000ull;
    timingRange.maxPixelError                  = 1000000u;
    timingRange.supportedSyncFlags             = kIORangeSupportsSeparateSyncs;
    timingRange.supportedSignalLevels          = kIORangeSupportsSignal_0700_0300;
    timingRange.minFrameRate                   = 24u;
    timingRange.maxFrameRate                   = 240u;
    timingRange.minLineRate                    = 15000u;
    timingRange.maxLineRate                    = 400000u;
    timingRange.maxHorizontalTotal             = 8192u;
    timingRange.maxVerticalTotal               = 4096u;
    timingRange.charSizeHorizontalActive       = 1u;
    timingRange.charSizeHorizontalBlanking     = 1u;
    timingRange.charSizeHorizontalSyncOffset   = 1u;
    timingRange.charSizeHorizontalSyncPulse    = 1u;
    timingRange.charSizeVerticalActive         = 1u;
    timingRange.charSizeVerticalBlanking       = 1u;
    timingRange.charSizeVerticalSyncOffset     = 1u;
    timingRange.charSizeVerticalSyncPulse      = 1u;
    timingRange.charSizeHorizontalTotal        = 1u;
    timingRange.charSizeVerticalTotal          = 1u;
    timingRange.minHorizontalActiveClocks      = 640u;
    timingRange.maxHorizontalActiveClocks      = 8192u;
    timingRange.minHorizontalBlankingClocks    = 16u;
    timingRange.maxHorizontalBlankingClocks    = 2048u;
    timingRange.minHorizontalSyncOffsetClocks  = 8u;
    timingRange.maxHorizontalSyncOffsetClocks  = 1024u;
    timingRange.minHorizontalPulseWidthClocks  = 8u;
    timingRange.maxHorizontalPulseWidthClocks  = 1024u;
    timingRange.minVerticalActiveClocks        = 480u;
    timingRange.maxVerticalActiveClocks        = 4096u;
    timingRange.minVerticalBlankingClocks      = 4u;
    timingRange.maxVerticalBlankingClocks      = 512u;
    timingRange.minVerticalSyncOffsetClocks    = 1u;
    timingRange.maxVerticalSyncOffsetClocks    = 256u;
    timingRange.minVerticalPulseWidthClocks    = 1u;
    timingRange.maxVerticalPulseWidthClocks    = 256u;
    timingRange.maxNumLinks                    = 1u;
    timingRange.minLink0PixelClock             = 10000u;
    timingRange.maxLink0PixelClock             = 2400000u;
    timingRange.supportedPixelEncoding         = kIORangePixelEncodingRGB444;
    timingRange.supportedBitsPerColorComponent = kIORangeBitsPerColorComponent8 | kIORangeBitsPerColorComponent10;
    timingRange.supportedColorimetryModes      = kIORangeColorimetryNativeRGB | kIORangeColorimetrysRGB | kIORangeColorimetryDCIP3;
    timingRange.supportedDynamicRangeModes     = kIORangeDynamicRangeSDR;
    setProperty(kIOFBTimingRangeKey, &timingRange, sizeof(timingRange));

    if (IOWorkLoop *wl = getWorkLoop()) {
        vblTimer_ = IOTimerEventSource::timerEventSource(this, vblTimerFired);
        if (vblTimer_) {
            wl->addEventSource(vblTimer_);
            // Zero-leeway phase-locked VBL clock matching detected panel refresh rate
            const uint64_t periodNs = 1000000000ull / actHz;
            nanoseconds_to_absolutetime(periodNs, &vblPeriodAbs_);
            clock_get_uptime(&lastVblAbs_);
            nextVblAbs_ = lastVblAbs_ + vblPeriodAbs_;
            vblTimer_->wakeAtTime(kIOTimeOptionsWithLeeway, nextVblAbs_, 0);
        }
    }
    setProperty("IOFBMemorySize", 4096ull << 20, 64);
    IOLog("PhxDisplay: PhxAMDFramebuffer enabled (%ux%u @ %u Hz, modes=%u, edid=%u, mc0=0x%llx phys=0x%llx slot1=%d wc2MB=%lluus)\n",
          actW, actH, actHz, modeCount_, dispInfo_.hasRealEdid,
          (unsigned long long)scanMc, (unsigned long long)fbPhys, scanVramPtr_[1] ? 1 : 0, (unsigned long long)wc2MbUs);
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::presentSurface(IOMemoryDescriptor *md, uint32_t width,
                                           uint32_t height, uint32_t srcStride, uint32_t pixelFormat) {
    if (!md) return kIOReturnBadArgument;
    if (md->prepare() != kIOReturnSuccess)
        return kIOReturnNotReady;
    IOMemoryMap *srcMap = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapDefaultCache);
    const uint8_t *srcBase = srcMap ? reinterpret_cast<const uint8_t *>(srcMap->getVirtualAddress()) : nullptr;
    IOReturn ret = srcBase ? presentSurfaceMapped(srcBase, md->getLength(), width, height, srcStride, pixelFormat)
                           : kIOReturnNoMemory;
    if (srcMap) srcMap->release();
    md->complete();
    return ret;
}

IOReturn PhxAMDFramebuffer::presentSurfaceMapped(const uint8_t *srcBase, IOByteCount mdLen, uint32_t width,
                                                 uint32_t height, uint32_t srcStride, uint32_t pixelFormat) {
    const uint32_t backSlot = (scanVramPtr_[1] != nullptr) ? (frontSlot_ ^ 1u) : 0u;
    uint8_t *dstVram = scanVramPtr_[backSlot];
    if (!srcBase || !dstVram || width == 0 || height == 0 || srcStride == 0)
        return kIOReturnBadArgument;

    const ActiveModeDesc &m = modes_[0];
    const uint32_t dstW = m.width;
    const uint32_t dstH = m.height;
    const uint32_t dstStride = dstW * 4u;
    const uint32_t copyW = (width < dstW) ? width : dstW;
    const uint32_t copyH = (height < dstH) ? height : dstH;
    const uint32_t copyRowBytes = copyW * 4u;

    uint64_t tStart = 0;
    clock_get_uptime(&tStart);

    // Detect 10-bit BGR10A2 ('l10r' / 'R10b' / 'w30r') vs 8-bit BGRA8 ('BGRA')
    const bool is10BitUnorm = (pixelFormat == 0x6c313072u /* 'l10r' */ ||
                               pixelFormat == 0x52313062u /* 'R10b' */ ||
                               pixelFormat == 0x32303152u /* '201R' */);
    const bool is10BitXr    = (pixelFormat == 0x77333072u /* 'w30r' */ ||
                               pixelFormat == 0x77333062u /* 'w30b' */);
    uint8_t *shadow = shadowBuf_[backSlot];
    const bool forceFull = (!shadow || shadowFmt_[backSlot] != pixelFormat);
    if (shadow) shadowFmt_[backSlot] = pixelFormat;
    const uint32_t pairs = copyW / 2u;
    uint64_t changedQwords = 0;

    // 4x-unrolled 64-bit source diff in cached RAM (using persistent IOSurface mapping — zero TLB shootdowns!)
    // + contiguous 64-bit WC burst writes to BAR0 VRAM.
    uint64_t *convRow64 = convBuf_ ? reinterpret_cast<uint64_t *>(convBuf_ + dstW) : nullptr;
    for (uint32_t y = 0; y < copyH; ++y) {
        const IOByteCount srcOff = static_cast<IOByteCount>(y) * srcStride;
        const size_t dstOff = static_cast<size_t>(y) * dstStride;
        if (srcOff + copyRowBytes > mdLen || dstOff + copyRowBytes > kScanoutSlotSize) break;
        const uint64_t *in64 = reinterpret_cast<const uint64_t *>(srcBase + srcOff);
        uint64_t *s64 = shadow ? reinterpret_cast<uint64_t *>(shadow + dstOff) : nullptr;
        uint32_t x0 = 0, x1 = pairs;
        if (!forceFull && s64) {
            while (x0 + 4u <= pairs &&
                   ((in64[x0] ^ s64[x0]) | (in64[x0 + 1] ^ s64[x0 + 1]) |
                    (in64[x0 + 2] ^ s64[x0 + 2]) | (in64[x0 + 3] ^ s64[x0 + 3])) == 0ull) {
                x0 += 4u;
            }
            while (x0 < pairs && in64[x0] == s64[x0]) ++x0;
            if (x0 == pairs) continue; // Entire row identical — zero conversion, zero BAR0 traffic!
            x1 = pairs;
            while (x1 >= x0 + 4u &&
                   ((in64[x1 - 1] ^ s64[x1 - 1]) | (in64[x1 - 2] ^ s64[x1 - 2]) |
                    (in64[x1 - 3] ^ s64[x1 - 3]) | (in64[x1 - 4] ^ s64[x1 - 4])) == 0ull) {
                x1 -= 4u;
            }
            while (x1 > x0 && in64[x1 - 1] == s64[x1 - 1]) --x1;
        }
        const uint32_t runLen = x1 - x0;
        if (s64) memcpy(s64 + x0, in64 + x0, static_cast<size_t>(runLen) * 8u);
        changedQwords += runLen;

        uint64_t *v64 = reinterpret_cast<uint64_t *>(dstVram + dstOff) + x0;
        if ((is10BitUnorm || is10BitXr) && convRow64) {
            const uint32_t *srcPx = reinterpret_cast<const uint32_t *>(in64 + x0);
            if (is10BitXr) {
                for (uint32_t k = 0; k < runLen; ++k) {
                    const uint32_t p0 = srcPx[k * 2];
                    const uint32_t p1 = srcPx[k * 2 + 1];
                    int32_t b0 = static_cast<int32_t>(p0 & 0x3FFu) - 384;
                    int32_t g0 = static_cast<int32_t>((p0 >> 10) & 0x3FFu) - 384;
                    int32_t r0 = static_cast<int32_t>((p0 >> 20) & 0x3FFu) - 384;
                    b0 = (b0 <= 0) ? 0 : (b0 >= 511 ? 255 : (b0 >> 1));
                    g0 = (g0 <= 0) ? 0 : (g0 >= 511 ? 255 : (g0 >> 1));
                    r0 = (r0 <= 0) ? 0 : (r0 >= 511 ? 255 : (r0 >> 1));
                    const uint32_t c0 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(g0) << 8) |
                                        (static_cast<uint32_t>(r0) << 16) | 0xFF000000u;
                    int32_t b1 = static_cast<int32_t>(p1 & 0x3FFu) - 384;
                    int32_t g1 = static_cast<int32_t>((p1 >> 10) & 0x3FFu) - 384;
                    int32_t r1 = static_cast<int32_t>((p1 >> 20) & 0x3FFu) - 384;
                    b1 = (b1 <= 0) ? 0 : (b1 >= 511 ? 255 : (b1 >> 1));
                    g1 = (g1 <= 0) ? 0 : (g1 >= 511 ? 255 : (g1 >> 1));
                    r1 = (r1 <= 0) ? 0 : (r1 >= 511 ? 255 : (r1 >> 1));
                    const uint32_t c1 = static_cast<uint32_t>(b1) | (static_cast<uint32_t>(g1) << 8) |
                                        (static_cast<uint32_t>(r1) << 16) | 0xFF000000u;
                    convRow64[k] = static_cast<uint64_t>(c0) | (static_cast<uint64_t>(c1) << 32);
                }
            } else {
                for (uint32_t k = 0; k < runLen; ++k) {
                    const uint32_t p0 = srcPx[k * 2];
                    const uint32_t p1 = srcPx[k * 2 + 1];
                    const uint32_t c0 = ((p0 >> 2) & 0xFFu) | (((p0 >> 12) & 0xFFu) << 8) |
                                        (((p0 >> 22) & 0xFFu) << 16) | 0xFF000000u;
                    const uint32_t c1 = ((p1 >> 2) & 0xFFu) | (((p1 >> 12) & 0xFFu) << 8) |
                                        (((p1 >> 22) & 0xFFu) << 16) | 0xFF000000u;
                    convRow64[k] = static_cast<uint64_t>(c0) | (static_cast<uint64_t>(c1) << 32);
                }
            }
            for (uint32_t k = 0; k < runLen; ++k) v64[k] = convRow64[k];
        } else {
            const uint64_t *srcBurst = in64 + x0;
            for (uint32_t k = 0; k < runLen; ++k) v64[k] = srcBurst[k];
        }
    }

    if (changedQwords > 0)
        __asm__ __volatile__("sfence" ::: "memory");

    // Flush AMD HDP write-combine buffer & atomically flip DCN 3.1.4 to the completed back buffer
    if (gpu_) {
        uint64_t slotOff = (backSlot == 1u) ? kScanoutVramOff1 : kScanoutVramOff0;
        if (changedQwords > 0)
            (void)gpu_->callPlatformFunction("PhxZeroScanout", false, &slotOff, nullptr, nullptr, nullptr);
        if (fbMcBase_) {
            uint64_t scanMc = fbMcBase_ + slotOff;
            const uintptr_t dims = (static_cast<uintptr_t>(dstH) << 16) | dstW;
            (void)gpu_->callPlatformFunction("PhxFlipPrimary", false, &scanMc,
                                             reinterpret_cast<void *>(static_cast<uintptr_t>(dstW)),
                                             reinterpret_cast<void *>(dims), nullptr);
        }
    }
    frontSlot_ = backSlot;

    presentCount_++;
    gPhxDispPresents = static_cast<int>(presentCount_);
    if (presentCount_ == 1 || presentCount_ == 5 || presentCount_ == 15 ||
        presentCount_ == 50 || (presentCount_ % 600) == 0) {
        uint64_t tEnd = 0, dtNs = 0;
        clock_get_uptime(&tEnd);
        absolutetime_to_nanoseconds(tEnd - tStart, &dtNs);
        const uint32_t *px = reinterpret_cast<const uint32_t *>(dstVram);
        const uint32_t p0 = px[0];
        const uint32_t pMid = px[(dstH / 2) * dstW + (dstW / 2)];
        IOLog("PhxDisplay: presentSurface #%llu fmt=0x%08x slot=%u chg=%llu dt=%lluus (%ux%u, p0=0x%08x pMid=0x%08x)\n",
              (unsigned long long)presentCount_, pixelFormat, backSlot, (unsigned long long)changedQwords,
              (unsigned long long)(dtNs / 1000ull), width, height, p0, pMid);
    }
    return kIOReturnSuccess;
}

void PhxAMDFramebuffer::getActiveModeDims(uint32_t &wOut, uint32_t &hOut) const {
    const ActiveModeDesc &m = modes_[0];
    wOut = m.width;
    hOut = m.height;
}

void PhxAMDFramebuffer::getActiveTiming(PhxDispHwInfo &out) const {
    out = dispInfo_;
}

void PhxAMDFramebuffer::getVblTiming(uint64_t &lastVblOut, uint64_t &nextVblOut, uint64_t &periodOut) const {
    uint64_t period = vblPeriodAbs_;
    if (!period) nanoseconds_to_absolutetime(8333333ull, &period);
    uint64_t last = lastVblAbs_;
    uint64_t next = nextVblAbs_;
    if (!last || !next || next <= last) {
        clock_get_uptime(&last);
        next = last + period;
    }
    lastVblOut = last;
    nextVblOut = next;
    periodOut  = period;
}

void PhxAMDFramebuffer::setBacklightHandler(PhxBacklightHandler *bl) {
    blHandler_ = bl;
}

void PhxAMDFramebuffer::setAccelerator(PhxAccelerator *accel) {
    accel_ = accel;
}

void PhxAMDFramebuffer::applyPowerState(bool on) {
    powered_ = on;
    if (!on) {
        if (vblTimer_) vblTimer_->cancelTimeout();
        if (blHandler_) blHandler_->setPowerBlank(true);
        if (accel_) accel_->setPerfPollingActive(false);
        if (gpu_)
            (void)gpu_->callPlatformFunction("PhxSetDisplayPower", false, nullptr, nullptr, nullptr, nullptr);
    } else {
        if (gpu_)
            (void)gpu_->callPlatformFunction("PhxSetDisplayPower", false,
                                             reinterpret_cast<void *>(static_cast<uintptr_t>(1u)),
                                             nullptr, nullptr, nullptr);
        if (blHandler_) blHandler_->setPowerBlank(false);
        if (accel_) accel_->setPerfPollingActive(true);
        if (vblTimer_ && vblPeriodAbs_) {
            clock_get_uptime(&lastVblAbs_);
            nextVblAbs_ = lastVblAbs_ + vblPeriodAbs_;
            vblTimer_->wakeAtTime(kIOTimeOptionsWithLeeway, nextVblAbs_, 0);
        }
    }
}

void PhxAMDFramebuffer::handleLidState(bool lidOpen) {
    if (lidOpen_ == lidOpen) return;
    lidOpen_ = lidOpen;
    gPhxDispLidState = lidOpen ? 1 : 0;
    IOLog("PhxDisplay: clamshell lid -> %s (action=%d)\n", lidOpen ? "OPEN" : "CLOSED", gPhxDispLidAction);
    if (gPhxDispLidAction <= 0) return;

    // IMPORTANT: Do NOT emit out-of-band kIOFBNotifyWillPowerOff/DidPowerOff here!
    // Sending out-of-band power-off notifications while IODisplayWrangler is still awake causes
    // CoreDisplay to tear down its HiDPI scaled mode table (falling back to 2880x1800 @ 0 Hz).
    // Hardware PANEL_BLON cutoff + VBL pause + GFXOFF + CPPC EPP=0xFF + Ctrl+Cmd+Q lock keeps
    // CoreDisplay's HiDPI 1440x900 @ 120 Hz mode table 100% intact across every lid close/open!
    if (!lidOpen) {
        if (gPhxDispLidAction >= 2 && gPhxHidInst)
            gPhxHidInst->sendLockScreenShortcut(); // Native macOS Ctrl+Cmd+Q Lock Screen before panel power-off
        applyPowerState(false);
    } else {
        applyPowerState(true);
    }
}

IOReturn PhxAMDFramebuffer::mapScanoutSlot(uint32_t slot, IOMemoryDescriptor *md,
                                           uint64_t byteLen, uint64_t *gartVaOut) {
    if (!gpu_ || !md || !byteLen || !gartVaOut) return kIOReturnBadArgument;
    const uint64_t numPages = (byteLen + 4095ull) >> 12;
    if (numPages == 0 || numPages > 6144ull) return kIOReturnBadArgument;

    uint64_t *pages = static_cast<uint64_t *>(IOMalloc(numPages * sizeof(uint64_t)));
    if (!pages) return kIOReturnNoMemory;

    bool ok = true;
    IOByteCount off = 0;
    uint64_t p = 0;
    while (p < numPages) {
        IOByteCount segLen = 0;
        IOPhysicalAddress pa = md->getPhysicalSegment(off, &segLen, kIOMemoryMapperNone);
        if (!pa || (pa & 0xFFFull) != 0 || segLen < 4096u) {
            ok = false;
            break;
        }
        uint64_t segPages = segLen >> 12;
        if (p + segPages > numPages) segPages = numPages - p;
        for (uint64_t k = 0; k < segPages; ++k) {
            pages[p++] = static_cast<uint64_t>(pa) + (k << 12);
        }
        off += static_cast<IOByteCount>(segPages << 12);
    }

    IOReturn ret = kIOReturnError;
    if (ok) {
        struct MapSlotReq {
            uint32_t        slot;
            uint32_t        reserved;
            const uint64_t *physPages;
            uint64_t        numPages;
            uint64_t       *gartVaOut;
        } req = { slot, 0u, pages, numPages, gartVaOut };
        ret = gpu_->callPlatformFunction("PhxMapScanoutSlot", false, &req, nullptr, nullptr, nullptr);
    }
    IOFree(pages, numPages * sizeof(uint64_t));
    return ret;
}

IOReturn PhxAMDFramebuffer::presentSurfaceZeroCopy(uint64_t gartVa, uint32_t width, uint32_t height,
                                                   uint32_t pitchPixels, uint32_t pixelFormat,
                                                   uint32_t dcnPixFmt) {
    if (!gpu_ || !gartVa || pitchPixels < 64u) return kIOReturnBadArgument;
    uint64_t tStart = 0;
    clock_get_uptime(&tStart);

    uint64_t frame = 0;
    struct FlipExReq {
        uint64_t  mcAddr;
        uint32_t  pitchPixels;
        uint32_t  width;
        uint32_t  height;
        uint32_t  dcnPixFmt;
        uint32_t  waitVsync;
        uint64_t *frameOut;
    } req = { gartVa, pitchPixels, width, height, dcnPixFmt, 0u, &frame };

    IOReturn ret = gpu_->callPlatformFunction("PhxFlipPrimaryEx", false, &req, nullptr, nullptr, nullptr);
    if (ret != kIOReturnSuccess) return ret;

    presentCount_++;
    gPhxDispPresents = static_cast<int>(presentCount_);
    gPhxDispZeroCopyFlips++;
    if (gPhxDispZeroCopyFlips <= 5 || (gPhxDispZeroCopyFlips % 600) == 0) {
        uint64_t tEnd = 0, dtNs = 0;
        clock_get_uptime(&tEnd);
        absolutetime_to_nanoseconds(tEnd - tStart, &dtNs);
        IOLog("PhxDisplay: zeroCopy #%d fmt=0x%08x dcn=%u gart=0x%llx pitch=%u (%ux%u) dt=%lluus\n",
              gPhxDispZeroCopyFlips, pixelFormat, dcnPixFmt, (unsigned long long)gartVa,
              pitchPixels, width, height, (unsigned long long)(dtNs / 1000ull));
    }
    return kIOReturnSuccess;
}

void PhxAMDFramebuffer::vblTimerFired(OSObject *owner, IOTimerEventSource *) {
    if (PhxAMDFramebuffer *self = OSDynamicCast(PhxAMDFramebuffer, owner))
        self->handleVblTick();
}

void PhxAMDFramebuffer::handleVblTick() {
    uint64_t now = 0;
    clock_get_uptime(&now);
    lastVblAbs_ = now;
    if (powered_) {
        for (size_t i = 0; i < kMaxVblListeners; ++i) {
            if (vblListeners_[i].enabled && vblListeners_[i].proc)
                vblListeners_[i].proc(vblListeners_[i].target, vblListeners_[i].ref);
        }
    }
    if (vblTimer_ && vblPeriodAbs_) {
        // Hardware scanline-phase-locked VBL PLL with adaptive wakeup-latency feedforward:
        // read DCN 3.1.4 OTG0_STATUS_POSITION adjacent to clock_get_uptime() and wake right on
        // the real hardware vBlankStart edge (centered near 0 us error, zero beat-frequency judder).
        bool pllLocked = false;
        if (powered_ && gPhxDispVblPll != 0 && gpu_) {
            PhxDispOtgPhase ph{};
            uint64_t tPhase = 0;
            clock_get_uptime(&tPhase);
            if (gpu_->callPlatformFunction("PhxReadOtgPhase", false, &ph, nullptr, nullptr, nullptr) == kIOReturnSuccess &&
                ph.vTotal >= 480u && ph.vTotal <= 8192u && ph.vBlankStart < ph.vTotal &&
                ph.exactMilliHz >= 23000u && ph.exactMilliHz <= 360000u) {
                const uint64_t hwFrameNs = 1000000000000ull / ph.exactMilliHz;
                const uint32_t activeIdx = (currentMode_ >= 1 && static_cast<uint32_t>(currentMode_) <= modeCount_)
                                               ? static_cast<uint32_t>(currentMode_ - 1) : 0u;
                const uint32_t modeHz = modes_[activeIdx].refreshHz ? modes_[activeIdx].refreshHz : 60u;
                const uint32_t div = (modeHz <= 65u && ph.exactMilliHz >= 100000u) ? 2u : 1u;
                const uint64_t effPeriodNs = hwFrameNs * div;
                nanoseconds_to_absolutetime(effPeriodNs, &vblPeriodAbs_);

                // Signed distance from vBlankStart at tick arrival (positive = woke after vBlankStart)
                int32_t errLines = static_cast<int32_t>(ph.vCount) - static_cast<int32_t>(ph.vBlankStart);
                const int32_t halfVt = static_cast<int32_t>(ph.vTotal / 2u);
                if (errLines > halfVt) errLines -= static_cast<int32_t>(ph.vTotal);
                if (errLines < -halfVt) errLines += static_cast<int32_t>(ph.vTotal);
                const int64_t errNs = (static_cast<int64_t>(errLines) * static_cast<int64_t>(hwFrameNs)) /
                                      static_cast<int64_t>(ph.vTotal);
                gPhxDispVblErrUs = static_cast<int>(errNs / 1000ll);

                // Gently adapt XNU wakeup-latency lead compensation (I-term, clamped 0..1.2 ms)
                if (errNs > -2000000ll && errNs < 2000000ll) {
                    vblLeadNs_ += errNs / 8ll;
                    if (vblLeadNs_ < 0) vblLeadNs_ = 0;
                    if (vblLeadNs_ > 1200000ll) vblLeadNs_ = 1200000ll;
                }

                // Exact scanlines remaining until the NEXT hardware vBlankStart edge
                uint32_t linesToVbl = (ph.vBlankStart >= ph.vCount)
                                          ? (ph.vBlankStart - ph.vCount)
                                          : (ph.vTotal - ph.vCount + ph.vBlankStart);
                // If we arrived just before or right on vBlankStart, target next frame (never double-fire)
                if (linesToVbl < (ph.vTotal / 4u))
                    linesToVbl += ph.vTotal;

                uint64_t hwDelayNs = (static_cast<uint64_t>(linesToVbl) * hwFrameNs) / ph.vTotal;
                if (div > 1u) hwDelayNs += hwFrameNs * (div - 1u);
                const uint64_t minNs = effPeriodNs / 2u;
                const uint64_t maxNs = effPeriodNs + hwFrameNs;
                if (hwDelayNs < minNs) hwDelayNs = minNs;
                if (hwDelayNs > maxNs) hwDelayNs = maxNs;

                // Report exact hardware next-VBlank timestamp to DisplayPipe, while waking the timer
                // vblLeadNs_ earlier so the callback lands right on hardware vBlankStart!
                uint64_t hwDelayAbs = 0;
                nanoseconds_to_absolutetime(hwDelayNs, &hwDelayAbs);
                nextVblAbs_ = tPhase + hwDelayAbs;

                uint64_t wakeDelayNs = (hwDelayNs > static_cast<uint64_t>(vblLeadNs_) + minNs)
                                           ? (hwDelayNs - static_cast<uint64_t>(vblLeadNs_))
                                           : minNs;
                uint64_t wakeDelayAbs = 0;
                nanoseconds_to_absolutetime(wakeDelayNs, &wakeDelayAbs);
                vblTimer_->wakeAtTime(kIOTimeOptionsWithLeeway, tPhase + wakeDelayAbs, 0);
                pllLocked = true;
            }
        }
        if (!pllLocked) {
            nextVblAbs_ += vblPeriodAbs_;
            if (nextVblAbs_ <= now || (nextVblAbs_ - now) > vblPeriodAbs_ * 2ull)
                nextVblAbs_ = now + vblPeriodAbs_;
            vblTimer_->wakeAtTime(kIOTimeOptionsWithLeeway, nextVblAbs_, 0);
        }
    }
}

IOReturn PhxAMDFramebuffer::registerForInterruptType(IOSelect interruptType, IOFBInterruptProc proc,
                                                     OSObject *target, void *ref, void **interruptRef) {
    if (interruptType != kIOFBVBLInterruptType || !proc || !interruptRef)
        return kIOReturnUnsupported;
    for (size_t i = 0; i < kMaxVblListeners; ++i) {
        if (!vblListeners_[i].proc) {
            vblListeners_[i].proc    = proc;
            vblListeners_[i].target  = target;
            vblListeners_[i].ref     = ref;
            vblListeners_[i].enabled = true;
            *interruptRef = reinterpret_cast<void *>(0x50485850ull + i); // "PHXP" + slot
            return kIOReturnSuccess;
        }
    }
    return kIOReturnNoResources;
}

IOReturn PhxAMDFramebuffer::unregisterInterrupt(void *interruptRef) {
    const uintptr_t tok = reinterpret_cast<uintptr_t>(interruptRef);
    if (tok < 0x50485850ull || tok >= 0x50485850ull + kMaxVblListeners)
        return kIOReturnBadArgument;
    const size_t idx = static_cast<size_t>(tok - 0x50485850ull);
    vblListeners_[idx].enabled = false;
    vblListeners_[idx].proc    = nullptr;
    vblListeners_[idx].target  = nullptr;
    vblListeners_[idx].ref     = nullptr;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    const uintptr_t tok = reinterpret_cast<uintptr_t>(interruptRef);
    if (tok < 0x50485850ull || tok >= 0x50485850ull + kMaxVblListeners)
        return kIOReturnBadArgument;
    const size_t idx = static_cast<size_t>(tok - 0x50485850ull);
    if (!vblListeners_[idx].proc)
        return kIOReturnBadArgument;
    vblListeners_[idx].enabled = (state != 0);
    return kIOReturnSuccess;
}

const char *PhxAMDFramebuffer::getPixelFormats() {
    static const char kFormats[] = IO32BitDirectPixels "\0\0";
    return kFormats;
}

IOItemCount PhxAMDFramebuffer::getDisplayModeCount() {
    return modeCount_;
}

IOReturn PhxAMDFramebuffer::getDisplayModes(IODisplayModeID *allDisplayModes) {
    if (!allDisplayModes) return kIOReturnBadArgument;
    for (uint32_t i = 0; i < modeCount_; ++i)
        allDisplayModes[i] = modes_[i].id;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getInformationForDisplayMode(IODisplayModeID displayMode,
                                                         IODisplayModeInformation *info) {
    if (!info) return kIOReturnBadArgument;
    const uint32_t idx = (displayMode >= 1 && static_cast<uint32_t>(displayMode) <= modeCount_)
                             ? static_cast<uint32_t>(displayMode - 1) : 0u;
    const ActiveModeDesc &m = modes_[idx];
    bzero(info, sizeof(*info));
    info->nominalWidth  = m.width;
    info->nominalHeight = m.height;
    info->refreshRate   = static_cast<IOFixed1616>(m.refreshHz << 16);
    info->maxDepthIndex = 0;
    info->flags         = m.flags;
    return kIOReturnSuccess;
}

UInt64 PhxAMDFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex) {
    return 0;
}

IOReturn PhxAMDFramebuffer::getPixelInformation(IODisplayModeID displayMode, IOIndex depth,
                                                IOPixelAperture aperture, IOPixelInformation *pixelInfo) {
    if (!pixelInfo || depth != 0 || aperture != kIOFBSystemAperture)
        return kIOReturnBadArgument;
    const uint32_t idx = (displayMode >= 1 && static_cast<uint32_t>(displayMode) <= modeCount_)
                             ? static_cast<uint32_t>(displayMode - 1) : 0u;
    const ActiveModeDesc &m = modes_[idx];
    bzero(pixelInfo, sizeof(*pixelInfo));
    pixelInfo->bytesPerRow        = m.width * 4u;
    pixelInfo->bytesPerPlane      = 0;
    pixelInfo->bitsPerPixel       = 32;
    pixelInfo->pixelType          = kIORGBDirectPixels;
    pixelInfo->componentCount     = 3;
    pixelInfo->bitsPerComponent   = 8;
    pixelInfo->componentMasks[0]  = 0x00FF0000;
    pixelInfo->componentMasks[1]  = 0x0000FF00;
    pixelInfo->componentMasks[2]  = 0x000000FF;
    strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    pixelInfo->flags              = 0;
    pixelInfo->activeWidth        = m.width;
    pixelInfo->activeHeight       = m.height;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    if (displayMode) *displayMode = currentMode_;
    if (depth) *depth = currentDepth_;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::setDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    if (depth != 0) return kIOReturnBadArgument;
    const uint32_t idx = (displayMode >= 1 && static_cast<uint32_t>(displayMode) <= modeCount_)
                             ? static_cast<uint32_t>(displayMode - 1) : 0u;
    const ActiveModeDesc &m = modes_[idx];
    currentMode_  = m.id;
    currentDepth_ = 0;

    // Update phase-locked VBL rate immediately (e.g. 120 Hz <-> 60 Hz ProMotion-style switcher)
    const uint32_t hz = m.refreshHz ? m.refreshHz : 60u;
    nanoseconds_to_absolutetime(1000000000ull / hz, &vblPeriodAbs_);
    if (vblTimer_ && powered_) {
        clock_get_uptime(&lastVblAbs_);
        nextVblAbs_ = lastVblAbs_ + vblPeriodAbs_;
        vblTimer_->wakeAtTime(kIOTimeOptionsWithLeeway, nextVblAbs_, 0);
    }

    if (gpu_ && fbMcBase_) {
        // Always program DCN 3.1.4 primary scanout with physical panel dimensions (CoreDisplay GPU DisplayPipe
        // scales any logical/HiDPI backing resolution onto the physical scanout surface).
        const uint32_t physW = dispInfo_.width  ? dispInfo_.width  : 2880u;
        const uint32_t physH = dispInfo_.height ? dispInfo_.height : 1800u;
        uint64_t scanMc = fbMcBase_ + ((frontSlot_ == 1u) ? kScanoutVramOff1 : kScanoutVramOff0);
        const uintptr_t dims = (static_cast<uintptr_t>(physH) << 16) | physW;
        (void)gpu_->callPlatformFunction("PhxFlipPrimary", false, &scanMc,
                                         reinterpret_cast<void *>(static_cast<uintptr_t>(physW)),
                                         reinterpret_cast<void *>(dims), nullptr);
    }
    IOLog("PhxDisplay: setDisplayMode id=%d (%ux%u @ %u Hz, scaled=%d)\n",
          (int)m.id, m.width, m.height, hz, m.isScaled ? 1 : 0);
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    if (displayMode) *displayMode = 1;
    if (depth) *depth = 0;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    if (depth != 0) return kIOReturnBadArgument;
    currentMode_  = 1;
    currentDepth_ = 0;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    switch (attribute) {
        case kIOPowerAttribute:
        case kIOPowerStateAttribute:
            if (value) *value = powered_ ? 1 : 0;
            return kIOReturnSuccess;
        case kIOHardwareCursorAttribute:
            if (value) *value = (gPhxDispHwCursor != 0) ? 1 : 0;
            return kIOReturnSuccess;
        case kIOMirrorDefaultAttribute:
        case kIOVRAMSaveAttribute:
            if (value) *value = 0;
            return kIOReturnSuccess;
        default:
            return IOFramebuffer::getAttribute(attribute, value);
    }
}

IOReturn PhxAMDFramebuffer::setAttribute(IOSelect attribute, uintptr_t value) {
    if (attribute == kIOPowerAttribute || attribute == kIOPowerStateAttribute) {
        const bool on = (value != 0);
        handleEvent(on ? kIOFBNotifyWillPowerOn : kIOFBNotifyWillPowerOff);
        applyPowerState(on);
        handleEvent(on ? kIOFBNotifyDidPowerOn : kIOFBNotifyDidPowerOff);
        return kIOReturnSuccess;
    }
    return IOFramebuffer::setAttribute(attribute, value);
}

IOReturn PhxAMDFramebuffer::setCursorImage(void *cursorImage) {
    if (!gpu_ || gPhxDispHwCursor == 0) return kIOReturnUnsupported;
    if (!cursorBuf_) {
        cursorBuf_ = static_cast<uint32_t *>(IOMalloc(256u * 256u * 4u));
        if (!cursorBuf_) return kIOReturnNoMemory;
    }

    // Note: cursorImage is a frame index cast to void* (frame 0 == nullptr!), so NEVER reject nullptr!
    IOHardwareCursorDescriptor desc;
    bzero(&desc, sizeof(desc));
    desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
    desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
    desc.width        = 256u;
    desc.height       = 256u;
    desc.bitDepth     = 32u; // IOFramebuffer::convertCursorImage outputs native LE un-premultiplied 0xAARRGGBB

    IOHardwareCursorInfo info;
    bzero(&info, sizeof(info));
    info.majorVersion       = kHardwareCursorInfoMajorVersion;
    info.minorVersion       = kHardwareCursorInfoMinorVersion;
    info.hardwareCursorData = reinterpret_cast<UInt8 *>(cursorBuf_);

    if (!convertCursorImage(cursorImage, &desc, &info) || info.cursorWidth == 0 || info.cursorHeight == 0) {
        return kIOReturnUnsupported;
    }

    struct CursorImgReq {
        const uint32_t *pixels;
        uint32_t        width;
        uint32_t        height;
        uint32_t        stridePx;
        uint32_t        premultiplied;
    } req = { cursorBuf_, info.cursorWidth, info.cursorHeight, info.cursorWidth, 0u };
    return gpu_->callPlatformFunction("PhxSetCursorImage", false, &req, nullptr, nullptr, nullptr);
}

IOReturn PhxAMDFramebuffer::setCursorState(SInt32 x, SInt32 y, bool visible) {
    if (!gpu_ || gPhxDispHwCursor == 0) return kIOReturnUnsupported;
    return gpu_->callPlatformFunction("PhxSetCursorState", false,
                                      reinterpret_cast<void *>(static_cast<intptr_t>(x)),
                                      reinterpret_cast<void *>(static_cast<intptr_t>(y)),
                                      reinterpret_cast<void *>(static_cast<uintptr_t>(visible ? 1u : 0u)),
                                      nullptr);
}

IOReturn PhxAMDFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) {
    return setGammaTable(channelCount, dataCount, dataWidth, data, false);
}

IOReturn PhxAMDFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data, bool syncToVBL) {
    (void)syncToVBL;
    if (!gpu_ || !data || dataCount < 2u || (channelCount != 1u && channelCount != 3u))
        return kIOReturnSuccess;

    uint32_t rTop = 0, gTop = 0, bTop = 0;
    uint32_t maxVal = 255u;
    const size_t last = static_cast<size_t>(dataCount - 1u);
    if (dataWidth <= 8u) {
        const uint8_t *t = static_cast<const uint8_t *>(data);
        maxVal = (dataWidth > 0u) ? ((1u << dataWidth) - 1u) : 255u;
        rTop = t[last];
        gTop = (channelCount == 3u) ? t[dataCount + last] : rTop;
        bTop = (channelCount == 3u) ? t[2u * dataCount + last] : rTop;
    } else if (dataWidth <= 16u) {
        const uint16_t *t = static_cast<const uint16_t *>(data);
        maxVal = (1u << dataWidth) - 1u;
        rTop = t[last];
        gTop = (channelCount == 3u) ? t[dataCount + last] : rTop;
        bTop = (channelCount == 3u) ? t[2u * dataCount + last] : rTop;
    } else {
        return kIOReturnSuccess;
    }
    if (maxVal == 0u) maxVal = 1u;
    const uint16_t rS213 = static_cast<uint16_t>((rTop * 0x2000u + maxVal / 2u) / maxVal);
    const uint16_t gS213 = static_cast<uint16_t>((gTop * 0x2000u + maxVal / 2u) / maxVal);
    const uint16_t bS213 = static_cast<uint16_t>((bTop * 0x2000u + maxVal / 2u) / maxVal);
    (void)gpu_->callPlatformFunction("PhxSetGammaMatrix", false,
                                     reinterpret_cast<void *>(static_cast<uintptr_t>(rS213)),
                                     reinterpret_cast<void *>(static_cast<uintptr_t>(gS213)),
                                     reinterpret_cast<void *>(static_cast<uintptr_t>(bS213)),
                                     nullptr);
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID displayMode, IOTimingInformation *info) {
    if (!info) return kIOReturnBadArgument;
    const uint32_t idx = (displayMode >= 1 && static_cast<uint32_t>(displayMode) <= modeCount_)
                             ? static_cast<uint32_t>(displayMode - 1) : 0u;
    const ActiveModeDesc &m = modes_[idx];
    const uint32_t physW = dispInfo_.width  ? dispInfo_.width  : 2880u;
    const uint32_t physH = dispInfo_.height ? dispInfo_.height : 1800u;
    bzero(info, sizeof(*info));
    info->appleTimingID = kIOTimingIDInvalid;
    info->flags = kIODetailedTimingValid;
    IODetailedTimingInformationV2 &t = info->detailedInfo.v2;
    t.horizontalActive         = physW;
    t.horizontalBlanking       = dispInfo_.hBlank;
    t.horizontalSyncOffset     = dispInfo_.hSyncOff;
    t.horizontalSyncPulseWidth = dispInfo_.hSyncWidth;
    t.verticalActive           = physH;
    t.verticalBlanking         = dispInfo_.vBlank;
    t.verticalSyncOffset       = dispInfo_.vSyncOff;
    t.verticalSyncPulseWidth   = dispInfo_.vSyncWidth;
    t.pixelClock               = static_cast<UInt64>(physW + dispInfo_.hBlank) *
                                 static_cast<UInt64>(physH + dispInfo_.vBlank) * m.refreshHz;
    t.minPixelClock            = t.pixelClock;
    t.maxPixelClock            = t.pixelClock;
    t.signalConfig             = kIODigitalSignal;
    t.signalLevels             = 0;
    if (m.isScaled) {
        t.horizontalScaled      = m.width;
        t.verticalScaled        = m.height;
        t.horizontalScaledInset = m.hInset;
        t.verticalScaledInset   = m.vInset;
        t.scalerFlags           = m.scalerFlags;
    }
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::validateDetailedTiming(void *description, IOByteCount descripSize) {
    if (!description || descripSize < sizeof(IODetailedTimingInformationV2))
        return kIOReturnBadArgument;
    IODetailedTimingInformationV2 *dt = static_cast<IODetailedTimingInformationV2 *>(description);
    const uint32_t physW = dispInfo_.width  ? dispInfo_.width  : 2880u;
    const uint32_t physH = dispInfo_.height ? dispInfo_.height : 1800u;
    const uint32_t sw = dt->horizontalScaled ? dt->horizontalScaled : dt->horizontalActive;
    const uint32_t sh = dt->verticalScaled   ? dt->verticalScaled   : dt->verticalActive;
    if (sw < 640u || sw > 8192u || sh < 480u || sh > 4096u)
        return kIOReturnUnsupportedMode;
    // Always preserve physical panel active timing while allowing OS GPU-scaled source resolutions.
    // Compute intended refresh rate from the original timing BEFORE remapping active dims, then
    // rescale pixelClock to match physical panel totals so setDetailedTimings() reads exact Hz.
    const uint32_t origHAct = dt->horizontalActive ? dt->horizontalActive : physW;
    const uint32_t origVAct = dt->verticalActive   ? dt->verticalActive   : physH;
    const uint32_t origHBlk = dt->horizontalBlanking ? dt->horizontalBlanking : dispInfo_.hBlank;
    const uint32_t origVBlk = dt->verticalBlanking   ? dt->verticalBlanking   : dispInfo_.vBlank;
    uint32_t targetHz = dispInfo_.maxHz ? dispInfo_.maxHz : 60u;
    if (dt->pixelClock > 0 && (origHAct + origHBlk) > 0 && (origVAct + origVBlk) > 0) {
        const uint64_t origTot = static_cast<uint64_t>(origHAct + origHBlk) *
                                 static_cast<uint64_t>(origVAct + origVBlk);
        const uint32_t calcHz = static_cast<uint32_t>((dt->pixelClock + origTot / 2ull) / origTot);
        if (dispInfo_.maxHz >= 90u)
            targetHz = (calcHz <= 75u) ? 60u : dispInfo_.maxHz;
        else if (calcHz >= 30u && calcHz <= 360u)
            targetHz = calcHz;
    }

    if (dt->horizontalActive == 0u || dt->verticalActive == 0u) {
        dt->horizontalActive         = physW;
        dt->horizontalBlanking       = dispInfo_.hBlank;
        dt->horizontalSyncOffset     = dispInfo_.hSyncOff;
        dt->horizontalSyncPulseWidth = dispInfo_.hSyncWidth;
        dt->verticalActive           = physH;
        dt->verticalBlanking         = dispInfo_.vBlank;
        dt->verticalSyncOffset       = dispInfo_.vSyncOff;
        dt->verticalSyncPulseWidth   = dispInfo_.vSyncWidth;
        dt->pixelClock               = static_cast<UInt64>(physW + dispInfo_.hBlank) *
                                       static_cast<UInt64>(physH + dispInfo_.vBlank) * targetHz;
        dt->minPixelClock            = dt->pixelClock;
        dt->maxPixelClock            = dt->pixelClock;
    } else if (dt->horizontalActive != physW || dt->verticalActive != physH) {
        // Re-map non-native detailed timing into a scaled mode targeting the native panel timing
        dt->horizontalScaled         = dt->horizontalActive;
        dt->verticalScaled           = dt->verticalActive;
        dt->horizontalActive         = physW;
        dt->horizontalBlanking       = dispInfo_.hBlank;
        dt->horizontalSyncOffset     = dispInfo_.hSyncOff;
        dt->horizontalSyncPulseWidth = dispInfo_.hSyncWidth;
        dt->verticalActive           = physH;
        dt->verticalBlanking         = dispInfo_.vBlank;
        dt->verticalSyncOffset       = dispInfo_.vSyncOff;
        dt->verticalSyncPulseWidth   = dispInfo_.vSyncWidth;
        dt->pixelClock               = static_cast<UInt64>(physW + dispInfo_.hBlank) *
                                       static_cast<UInt64>(physH + dispInfo_.vBlank) * targetHz;
        dt->minPixelClock            = dt->pixelClock;
        dt->maxPixelClock            = dt->pixelClock;
    }
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::setDetailedTimings(OSArray *array) {
    modeCount_ = baseModeCount_;
    if (!array) return kIOReturnSuccess;
    const uint32_t physW = dispInfo_.width  ? dispInfo_.width  : 2880u;
    const uint32_t physH = dispInfo_.height ? dispInfo_.height : 1800u;
    const uint32_t n = array->getCount();
    uint32_t added = 0u;
    const uint32_t scaledBaseFlags = (kPhxBaseModeFlags & ~static_cast<uint32_t>(kDisplayModeNativeFlag));

    for (uint32_t i = 0; i < n && modeCount_ < kMaxModes; ++i) {
        OSData *data = OSDynamicCast(OSData, array->getObject(i));
        if (!data || data->getLength() < sizeof(IODetailedTimingInformationV2))
            continue;
        const IODetailedTimingInformationV2 *dt =
            static_cast<const IODetailedTimingInformationV2 *>(data->getBytesNoCopy());
        if (!dt) continue;
        const uint32_t sw = dt->horizontalScaled ? dt->horizontalScaled : dt->horizontalActive;
        const uint32_t sh = dt->verticalScaled   ? dt->verticalScaled   : dt->verticalActive;
        if (sw < 640u || sw > 8192u || sh < 480u || sh > 4096u)
            continue;

        const uint64_t hTot = static_cast<uint64_t>(dt->horizontalActive ? dt->horizontalActive : physW) +
                              static_cast<uint64_t>(dt->horizontalBlanking ? dt->horizontalBlanking : dispInfo_.hBlank);
        const uint64_t vTot = static_cast<uint64_t>(dt->verticalActive ? dt->verticalActive : physH) +
                              static_cast<uint64_t>(dt->verticalBlanking ? dt->verticalBlanking : dispInfo_.vBlank);
        uint32_t hz = dispInfo_.maxHz ? dispInfo_.maxHz : 60u;
        if (dt->pixelClock > 0 && hTot > 0 && vTot > 0) {
            const uint32_t calcHz = static_cast<uint32_t>((dt->pixelClock + (hTot * vTot) / 2ull) / (hTot * vTot));
            if (dispInfo_.maxHz >= 90u) {
                hz = (calcHz <= 75u) ? 60u : dispInfo_.maxHz;
            } else if (calcHz >= 30u && calcHz <= 360u) {
                hz = calcHz;
            }
        }

        // Deduplicate against already registered modes
        bool dup = false;
        for (uint32_t k = 0; k < modeCount_; ++k) {
            if (modes_[k].width == sw && modes_[k].height == sh && modes_[k].refreshHz == hz) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const bool isScaled = (sw != physW || sh != physH || dt->horizontalScaled != 0 || dt->verticalScaled != 0);
        const IODisplayModeID newId = static_cast<IODisplayModeID>(modeCount_ + 1u);
        modes_[modeCount_++] = {
            newId, sw, sh, hz, scaledBaseFlags, isScaled,
            dt->scalerFlags, dt->horizontalScaledInset, dt->verticalScaledInset
        };
        added++;
    }
    IOLog("PhxDisplay: setDetailedTimings installed %u scaled modes (total=%u)\n", added, modeCount_);
    return kIOReturnSuccess;
}

IODeviceMemory *PhxAMDFramebuffer::getApertureRange(IOPixelAperture aperture) {
    if (aperture != kIOFBSystemAperture || !gpu_) return nullptr;
    if (!fbAperMem_)
        gpu_->callPlatformFunction("PhxGetFbInfo", false, &fbMcBase_, &fbAperMem_, nullptr, nullptr);
    if (!fbAperMem_) return nullptr;
    return IODeviceMemory::withSubRange(fbAperMem_, kScanoutVramOff0, kScanoutSlotSize);
}

IODeviceMemory *PhxAMDFramebuffer::getVRAMRange() {
    if (!gpu_) return nullptr;
    if (!fbAperMem_)
        gpu_->callPlatformFunction("PhxGetFbInfo", false, &fbMcBase_, &fbAperMem_, nullptr, nullptr);
    if (!fbAperMem_) return nullptr;
    // Expose full 256 MiB BAR0 VRAM range so IOGraphics allows large Retina HiDPI scaled backing
    // surfaces (e.g. 3840x2400 = 35 MiB, 3360x2100 = 27 MiB); scanout aperture stays 20 MiB at slot 0.
    fbAperMem_->retain();
    return fbAperMem_;
}

bool PhxAMDFramebuffer::isConsoleDevice() {
    return true;
}

IOItemCount PhxAMDFramebuffer::getConnectionCount() {
    return 1;
}

IOReturn PhxAMDFramebuffer::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) {
    if (connectIndex != 0 || !flags) return kIOReturnBadArgument;
    const uint32_t idx = (displayMode >= 1 && static_cast<uint32_t>(displayMode) <= modeCount_)
                             ? static_cast<uint32_t>(displayMode - 1) : 0u;
    *flags = modes_[idx].flags;
    return kIOReturnSuccess;
}

IOReturn PhxAMDFramebuffer::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) {
    if (connectIndex != 0) return kIOReturnBadArgument;
    switch (attribute) {
        case kConnectionEnable:
        case kConnectionCheckEnable:
            if (value) *value = powered_ ? 1 : 0;
            return kIOReturnSuccess;
        case kConnectionFlags:
            if (value) *value = kIOConnectionBuiltIn;
            return kIOReturnSuccess;
        case kConnectionSupportsHLDDCSense:
            if (value) *value = 1;
            return kIOReturnSuccess;
        case kConnectionSupportsAppleSense:
        case kConnectionSupportsLLDDCSense:
            return kIOReturnUnsupported;
        case kConnectionPower:
            if (value) *value = powered_ ? 1 : 0;
            return kIOReturnSuccess;
        case kConnectionSyncEnable:
            if (value) *value = 0x1F;
            return kIOReturnSuccess;
        case kConnectionProbe:
        case kConnectionChanged:
            if (value) *value = 0;
            return kIOReturnSuccess;
        default:
            return kIOReturnUnsupported;
    }
}

IOReturn PhxAMDFramebuffer::setAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t value) {
    if (connectIndex != 0) return kIOReturnBadArgument;
    if (attribute == kConnectionPower || attribute == kConnectionEnable) {
        powered_ = (value != 0);
        return kIOReturnSuccess;
    }
    return kIOReturnUnsupported;
}

bool PhxAMDFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    return connectIndex == 0;
}

IOReturn PhxAMDFramebuffer::getDDCBlock(IOIndex connectIndex, UInt32 blockNumber, IOSelect,
                                        IOOptionBits, UInt8 *data, IOByteCount *length) {
    if (connectIndex != 0 || blockNumber != 1 || !data || !length || *length < 128)
        return kIOReturnBadArgument;
    buildDynamicPanelEdid(data, dispInfo_);
    *length = 128;
    IOLog("PhxDisplay: served 128B EDID block 1 (%ux%u @ %u Hz, realEdid=%u/%d)\n",
          dispInfo_.width, dispInfo_.height, dispInfo_.maxHz, dispInfo_.hasRealEdid, gPhxDispRealEdid);
    return kIOReturnSuccess;
}

// ---- PhxAGDC (AppleGraphicsDeviceControl implementation for IOPresentment) ----------------------

OSDefineMetaClassAndStructors(PhxAGDC, AppleGraphicsDeviceControl)

bool PhxAGDC::start(IOService *provider) {
    if (!AppleGraphicsDeviceControl::start(provider)) {
        IOLog("PhxDisplay: AppleGraphicsDeviceControl::start failed\n");
        return false;
    }
    IOLog("PhxDisplay: PhxAGDC started\n");
    registerService();
    return true;
}

void PhxAGDC::stop(IOService *provider) {
    if (fb_) { fb_->release(); fb_ = nullptr; }
    AppleGraphicsDeviceControl::stop(provider);
}

void PhxAGDC::setFramebuffer(PhxAMDFramebuffer *fb) {
    if (fb_) fb_->release();
    fb_ = fb;
    if (fb_) fb_->retain();
}

IOReturn PhxAGDC::vendor_doDeviceAttribute_v1(uint32_t attribute,
                                              unsigned long *inBuf, unsigned long inSize,
                                              unsigned long *outBuf, unsigned long *outSize) {
    return vendor_doDeviceAttribute(attribute, inBuf, inSize, outBuf, outSize, nullptr);
}

IOReturn PhxAGDC::vendor_doDeviceAttribute(uint32_t attribute,
                                           unsigned long *inBuf, unsigned long inSize,
                                           unsigned long *outBuf, unsigned long *outSize,
                                           AGDCClientState_t *clientState) {
    (void)clientState;
    uint8_t *outBytes = reinterpret_cast<uint8_t *>(outBuf);
    const uint8_t *inBytes = reinterpret_cast<const uint8_t *>(inBuf);
    const size_t avail = (outSize ? static_cast<size_t>(*outSize) : 0);

    switch (attribute) {
        case 0x001: { // kAGDCVendorInfo (0x2c bytes)
            if (!outBytes || avail < 0x2c) return kIOReturnBadArgument;
            bzero(outBytes, 0x2c);
            strlcpy(reinterpret_cast<char *>(outBytes), "AMD", 16);
            *reinterpret_cast<uint16_t *>(outBytes + 0x24) = 0x1002u; // AMD vendor ID
            *reinterpret_cast<uint32_t *>(outBytes + 0x28) = 2u;      // AGDC API version 2
            *outSize = 0x2c;
            return kIOReturnSuccess;
        }
        case 0x921: { // LogicalDeviceCapabilities (0xb0 bytes)
            if (!outBytes || avail < 0xb0) return kIOReturnBadArgument;
            uint32_t fbIdx = (inBytes && inSize >= 4) ? *reinterpret_cast<const uint32_t *>(inBytes) : 0u;
            bzero(outBytes, 0xb0);
            PhxDispHwInfo di{};
            if (fb_) fb_->getActiveTiming(di);
            const uint32_t w   = di.width  ? di.width  : 2880u;
            const uint32_t h   = di.height ? di.height : 1800u;
            const uint32_t hb  = di.hBlank ? di.hBlank : 80u;
            const uint32_t hso = di.hSyncOff   ? di.hSyncOff   : 32u;
            const uint32_t hsw = di.hSyncWidth ? di.hSyncWidth : 32u;
            const uint32_t vb  = di.vBlank ? di.vBlank : 44u;
            const uint32_t vso = di.vSyncOff   ? di.vSyncOff   : 3u;
            const uint32_t vsw = di.vSyncWidth ? di.vSyncWidth : 6u;
            const uint32_t hz  = di.maxHz ? di.maxHz : 120u;
            const uint64_t pclk = static_cast<uint64_t>(w + hb) * static_cast<uint64_t>(h + vb) * hz;
            *reinterpret_cast<uint32_t *>(outBytes + 0x00) = fbIdx;
            *reinterpret_cast<uint32_t *>(outBytes + 0x1c) = w;    // -> caps+0x19b18 (active width)
            *reinterpret_cast<uint32_t *>(outBytes + 0x20) = h;    // -> caps+0x19b1c (active height)
            *reinterpret_cast<uint64_t *>(outBytes + 0x2c) = pclk; // -> caps+0x19b28 (pixelClock)
            *reinterpret_cast<uint64_t *>(outBytes + 0x34) = pclk; // -> caps+0x19b30 (minPixelClock)
            *reinterpret_cast<uint64_t *>(outBytes + 0x3c) = pclk; // -> caps+0x19b38 (maxPixelClock)
            *reinterpret_cast<uint32_t *>(outBytes + 0x44) = w;    // -> caps+0x19b40 (horizontalActive)
            *reinterpret_cast<uint32_t *>(outBytes + 0x48) = hb;   // -> caps+0x19b44 (horizontalBlanking)
            *reinterpret_cast<uint32_t *>(outBytes + 0x4c) = hso;  // -> caps+0x19b48 (horizontalSyncOffset)
            *reinterpret_cast<uint32_t *>(outBytes + 0x50) = hsw;  // -> caps+0x19b4c (horizontalSyncPulseWidth)
            *reinterpret_cast<uint32_t *>(outBytes + 0x54) = h;    // -> caps+0x19b50 (verticalActive)
            *reinterpret_cast<uint32_t *>(outBytes + 0x58) = vb;   // -> caps+0x19b54 (verticalBlanking)
            *reinterpret_cast<uint32_t *>(outBytes + 0x5c) = vso;  // -> caps+0x19b58 (verticalSyncOffset)
            *reinterpret_cast<uint32_t *>(outBytes + 0x60) = vsw;  // -> caps+0x19b5c (verticalSyncPulseWidth)
            *outSize = 0xb0;
            return kIOReturnSuccess;
        }
        case 0x711: { // DisplayPipelineCapabilities (0x196c bytes)
            if (!inBytes || inSize < 12 || !outBytes || avail < 0x196c)
                return kIOReturnBadArgument;
            const uint32_t fbIdx   = *reinterpret_cast<const uint32_t *>(inBytes + 0);
            const uint32_t capType = *reinterpret_cast<const uint32_t *>(inBytes + 4);
            if (capType == 0x10u) { // Plane Scaler / Plane format capabilities
                bzero(outBytes, 0x196c);
                *reinterpret_cast<uint32_t *>(outBytes + 0x00) = fbIdx;
                *reinterpret_cast<uint32_t *>(outBytes + 0x04) = 0x10u;
                *reinterpret_cast<uint32_t *>(outBytes + 0x08) = 1u; // numPlanes = 1
                // Plane 0 starts at offset 0x0c (stride 0x32c)
                uint8_t *p0 = outBytes + 0x0c;
                *reinterpret_cast<uint32_t *>(p0 + 0x00) = 0u;   // flags
                *reinterpret_cast<uint32_t *>(p0 + 0x04) = 0u;   // blendType
                *reinterpret_cast<uint64_t *>(p0 + 0x1c) = 1ull; // numScalerEntries = 1
                // Scaler entry 0 (32 bytes starting at p0 + 0x24):
                // pshufd $0xb1 maps [minH, minW, maxH, maxW] -> [W, H, maxW, maxH]
                *reinterpret_cast<uint32_t *>(p0 + 0x24) = 1u;    // minHeight
                *reinterpret_cast<uint32_t *>(p0 + 0x28) = 1u;    // minWidth
                *reinterpret_cast<uint32_t *>(p0 + 0x2c) = 4096u; // maxHeight
                *reinterpret_cast<uint32_t *>(p0 + 0x30) = 8192u; // maxWidth
                // 0x10000 -> BGRA (1ULL<<48), 0x20000 -> BGRX (1ULL<<49), 0x1/0x2 -> ARGB/RGBX
                *reinterpret_cast<uint32_t *>(p0 + 0x34) = 0x00030003u;
                *reinterpret_cast<uint32_t *>(p0 + 0x38) = 1u;    // filterType
                *outSize = 0x196c;
                IOLog("PhxDisplay: AGDC served PlaneScaler caps (fb=%u, 1 plane, 1..8192x4096 BGRA/BGRX)\n", fbIdx);
                return kIOReturnSuccess;
            }
            return kIOReturnUnsupported;
        }
        case 0x980: { // kAGDCGPUCapability (0xdc = 220 bytes)
            if (!outBytes || avail < 0xdc) return kIOReturnBadArgument;
            bzero(outBytes, 0xdc);
            if (fb_ && gPhxDispMode >= 1) {
                // AppleGraphicsDeviceControl::filtered_doDeviceAttribute converts kernel
                // IORegistryEntry* pointers at +0x3c[] into registry IDs before copying out!
                *reinterpret_cast<uint32_t *>(outBytes + 0x30) = 1u;
                *reinterpret_cast<IORegistryEntry **>(outBytes + 0x3c) = fb_;
                IOLog("PhxDisplay: AGDC kAGDCGPUCapability (1 fb=%p, regID=0x%llx)\n",
                      fb_, (unsigned long long)fb_->getRegistryEntryID());
            }
            *outSize = 0xdc;
            return kIOReturnSuccess;
        }
        case 0x925:
        case 0x988:
        case 0x2001: { // kAGDCEnableController
            if (outBytes && avail > 0) bzero(outBytes, avail);
            return kIOReturnSuccess;
        }
        default: {
            if (unknownLogCount_ < 16) {
                unknownLogCount_++;
                IOLog("PhxDisplay: AGDC unsupported attr=0x%x in=%lu out=%lu\n",
                      attribute, inSize, avail);
            }
            return kIOReturnUnsupported;
        }
    }
}

// ---- PhxDisplayPipeUserClient (IOAccelDisplayPipe type 4) ---------------------------------------

OSDefineMetaClassAndStructors(PhxDisplayPipeUserClient, IOUserClient)

bool PhxDisplayPipeUserClient::initWithTaskAndFb(task_t owningTask, PhxAMDFramebuffer *fb) {
    if (!IOUserClient::initWithTask(owningTask, nullptr, 4))
        return false;
    owningTask_ = owningTask;
    fb_ = fb;
    if (fb_) fb_->retain();
    return true;
}

bool PhxDisplayPipeUserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider)) return false;
    IOLog("PhxDisplay: PhxDisplayPipeUserClient started (fb=%p)\n", fb_);
    return true;
}

void PhxDisplayPipeUserClient::clearSurfaceCache() {
    for (size_t i = 0; i < kSurfCacheSize; ++i) {
        CachedSurface &e = surfCache_[i];
        if (e.map)  { e.map->release();  e.map = nullptr; }
        if (e.md)   { e.md->complete();  e.md = nullptr; }
        if (e.surf) { e.surf->release(); e.surf = nullptr; }
        e.surfID     = 0;
        e.base       = nullptr;
        e.len        = 0;
        e.lastUse    = 0;
        e.gartVa     = 0;
        e.gartSlot   = -1;
        e.gartMapped = false;
        e.gartFailed = false;
    }
}

void PhxDisplayPipeUserClient::stop(IOService *provider) {
    clearSurfaceCache();
    if (iosRoot_) { iosRoot_->release(); iosRoot_ = nullptr; }
    if (fb_)      { fb_->release();      fb_ = nullptr; }
    IOUserClient::stop(provider);
}

IOReturn PhxDisplayPipeUserClient::clientClose() {
    hasNotify_ = false;
    clearSurfaceCache();
    terminate();
    return kIOReturnSuccess;
}

IOSurfaceRoot *PhxDisplayPipeUserClient::ensureSurfaceRoot() {
    if (iosRoot_) return iosRoot_;
    OSDictionary *match = IOService::serviceMatching("IOSurfaceRoot");
    if (!match) return nullptr;
    OSIterator *iter = IOService::getMatchingServices(match);
    match->release();
    if (!iter) return nullptr;
    IOService *svc = OSDynamicCast(IOService, iter->getNextObject());
    if (svc) {
        iosRoot_ = reinterpret_cast<IOSurfaceRoot *>(svc);
        iosRoot_->retain();
    }
    iter->release();
    return iosRoot_;
}

IOReturn PhxDisplayPipeUserClient::externalMethod(uint32_t selector,
                                                  IOExternalMethodArguments *args,
                                                  IOExternalMethodDispatch *,
                                                  OSObject *, void *) {
    if (!args) return kIOReturnBadArgument;

    switch (selector) {
        case 0: { // IOAccelDisplayPipeCreate(service, fbIndex)
            if (args->scalarInputCount >= 1)
                fbIndex_ = static_cast<uint32_t>(args->scalarInput[0]);
            if (args->scalarOutputCount >= 1 && args->scalarOutput) {
                args->scalarOutput[0] = 0; // accelID = 0
                args->scalarOutputCount = 1;
            }
            IOLog("PhxDisplay: DisplayPipe Create(fbIndex=%u)\n", fbIndex_);
            return kIOReturnSuccess;
        }
        case 2: { // IOAccelDisplayPipeCopyCapabilities -> OSSerialize XML dictionary
            // Note: XNU always sets args->structureOutput to a non-null MIG stack buffer
            // with structureOutputSize==0 when an OOL structureOutputDescriptor (>4KB) is used!
            // Therefore we MUST check structureOutputDescriptor first.
            const bool isOol = (args->structureOutputDescriptor != nullptr);
            const size_t outCap = isOol
                ? static_cast<size_t>(args->structureOutputDescriptorSize)
                : (args->structureOutput ? static_cast<size_t>(args->structureOutputSize) : 0);
            if (outCap < 64) {
                IOLog("PhxDisplay: DisplayPipe CopyCapabilities bad cap=%zu (ool=%d)\n",
                      outCap, isOol ? 1 : 0);
                return kIOReturnBadArgument;
            }
            OSDictionary *dict = OSDictionary::withCapacity(4);
            if (!dict) return kIOReturnNoMemory;
            OSNumber *one1 = OSNumber::withNumber(1u, 32);
            OSNumber *one2 = OSNumber::withNumber(1u, 32);
            if (one1) { dict->setObject("DisplayPipeSupported", one1); one1->release(); }
            if (one2) { dict->setObject("TransactionsSupported", one2); one2->release(); }
            OSSerialize *ser = OSSerialize::withCapacity(1024);
            if (!ser) { dict->release(); return kIOReturnNoMemory; }
            bool ok = dict->serialize(ser);
            dict->release();
            if (!ok) { ser->release(); return kIOReturnError; }
            const uint32_t len = ser->getLength();
            if (len > outCap) {
                ser->release();
                return kIOReturnNoSpace;
            }
            if (isOol) {
                IOReturn pr = args->structureOutputDescriptor->prepare(kIODirectionIn);
                if (pr != kIOReturnSuccess) {
                    ser->release();
                    return pr;
                }
                args->structureOutputDescriptor->writeBytes(0, ser->text(), len);
                if (len < outCap) {
                    const uint8_t nul = 0;
                    args->structureOutputDescriptor->writeBytes(len, &nul, 1);
                }
                args->structureOutputDescriptor->complete(kIODirectionIn);
                args->structureOutputDescriptorSize = len;
            } else {
                memcpy(args->structureOutput, ser->text(), len);
                args->structureOutputSize = len;
            }
            ser->release();
            IOLog("PhxDisplay: DisplayPipe CopyCapabilities (%u bytes, ool=%d)\n",
                  len, isOol ? 1 : 0);
            return kIOReturnSuccess;
        }
        case 3: { // IOAccelDisplayPipeSetTransactionNotifyPort (async)
            if (args->asyncWakePort != MACH_PORT_NULL &&
                args->asyncReference &&
                args->asyncReferenceCount >= 3) {
                bzero(notifyRef_, sizeof(notifyRef_));
                setAsyncReference64(notifyRef_,
                                    args->asyncWakePort,
                                    static_cast<mach_vm_address_t>(args->asyncReference[kIOAsyncCalloutFuncIndex]),
                                    args->asyncReference[kIOAsyncCalloutRefconIndex],
                                    owningTask_);
                hasNotify_ = true;
                IOLog("PhxDisplay: DisplayPipe SetTransactionNotifyPort registered (wakePort=%p)\n",
                      args->asyncWakePort);
            }
            return kIOReturnSuccess;
        }
        case 4: { // IOAccelDisplayPipeTransactionBegin -> scalarOut[0] = txId
            const uint32_t txId = nextTxId_++;
            if (nextTxId_ == 0) nextTxId_ = 1;
            if (args->scalarOutputCount >= 1 && args->scalarOutput) {
                args->scalarOutput[0] = txId;
                args->scalarOutputCount = 1;
            }
            return kIOReturnSuccess;
        }
        case 8: { // IOAccelDisplayPipeTransactionEnd (0x118 bytes structIn)
            if (!args->structureInput || args->structureInputSize < 0x118)
                return kIOReturnBadArgument;
            const uint8_t *tx = reinterpret_cast<const uint8_t *>(args->structureInput);
            const uint64_t dirtyMask = *reinterpret_cast<const uint64_t *>(tx + 0x00);
            const uint32_t txId      = *reinterpret_cast<const uint32_t *>(tx + 0x10);
            const uint32_t p0Type    = *reinterpret_cast<const uint32_t *>(tx + 0x18);
            const uint32_t surfID    = *reinterpret_cast<const uint32_t *>(tx + 0x20);
            const uint64_t compBlock = *reinterpret_cast<const uint64_t *>(tx + 0x100);

            if (txId <= 5) {
                IOLog("PhxDisplay: DisplayPipe TxEnd tx=%u dirty=0x%llx p0=%u surf=%u blk=0x%llx\n",
                      txId, (unsigned long long)dirtyMask, p0Type, surfID, (unsigned long long)compBlock);
            }
            if ((dirtyMask & ~1ull) != 0) {
                static uint32_t sExtraDirtyLogs = 0;
                if (sExtraDirtyLogs < 8) {
                    sExtraDirtyLogs++;
                    IOLog("PhxDisplay: DisplayPipe TxEnd extra dirty=0x%llx p0=%u surf=%u\n",
                          (unsigned long long)dirtyMask, p0Type, surfID);
                }
            }

            if (gPhxDispMode >= 2 && (dirtyMask & 1ull) && p0Type == 1u && surfID != 0 && fb_) {
                if (IOSurfaceRoot *root = ensureSurfaceRoot()) {
                    IOSurface *surf = root->lookupSurface(surfID, owningTask_);
                    if (surf) {
                        const uint32_t w   = surf->getWidth();
                        const uint32_t h   = surf->getHeight();
                        const uint32_t bpr = surf->getBytesPerRow();
                        const uint32_t fmt = surf->getPixelFormat();
                        const uint64_t useSeq = ++surfUseSeq_;

                        CachedSurface *hit = nullptr;
                        size_t evictIdx = 0;
                        uint64_t oldestUse = ~0ull;
                        for (size_t i = 0; i < kSurfCacheSize; ++i) {
                            if (surfCache_[i].surfID == surfID && surfCache_[i].surf == surf && surfCache_[i].base) {
                                hit = &surfCache_[i];
                                break;
                            }
                            if (!surfCache_[i].surf) {
                                evictIdx = i;
                                oldestUse = 0;
                            } else if (surfCache_[i].lastUse < oldestUse) {
                                oldestUse = surfCache_[i].lastUse;
                                evictIdx = i;
                            }
                        }

                        CachedSurface *entry = hit;
                        if (hit) {
                            hit->lastUse = useSeq;
                            surf->release();
                        } else {
                            IOMemoryDescriptor *md = surf->getMemoryDescriptor();
                            if (md && md->prepare() == kIOReturnSuccess) {
                                IOMemoryMap *mp = md->createMappingInTask(kernel_task, 0, kIOMapAnywhere | kIOMapDefaultCache);
                                if (mp) {
                                    CachedSurface &slot = surfCache_[evictIdx];
                                    if (slot.map)  { slot.map->release();  slot.map = nullptr; }
                                    if (slot.md)   { slot.md->complete();  slot.md = nullptr; }
                                    if (slot.surf) { slot.surf->release(); slot.surf = nullptr; }
                                    slot.surfID     = surfID;
                                    slot.surf       = surf; // transfer lookupSurface ref into cache
                                    slot.md         = md;
                                    slot.map        = mp;
                                    slot.base       = reinterpret_cast<const uint8_t *>(mp->getVirtualAddress());
                                    slot.len        = md->getLength();
                                    slot.lastUse    = useSeq;
                                    slot.gartVa     = 0;
                                    slot.gartSlot   = -1;
                                    slot.gartMapped = false;
                                    slot.gartFailed = false;
                                    entry = &slot;
                                } else {
                                    md->complete();
                                    surf->release();
                                }
                            } else {
                                surf->release();
                            }
                        }

                        if (entry) {
                            bool didZeroCopy = false;
                            if (gPhxDispZeroCopy != 0 && entry->md) {
                                uint32_t activeW = 0, activeH = 0;
                                fb_->getActiveModeDims(activeW, activeH);
                                uint32_t dcnFmt = 0;
                                if (fmt == 0x42475241u /* 'BGRA' */)
                                    dcnFmt = 8u;
                                else if (fmt == 0x6c313072u /* 'l10r' */ ||
                                         fmt == 0x52313062u /* 'R10b' */ ||
                                         fmt == 0x32303152u /* '201R' */)
                                    dcnFmt = 10u;

                                const uint64_t needBytes = static_cast<uint64_t>(h) * bpr;
                                if (dcnFmt != 0 && w == activeW && h == activeH &&
                                    (bpr % 256u) == 0 && needBytes <= entry->len) {
                                    if (!entry->gartMapped && !entry->gartFailed) {
                                        // Pick a free GART slot (0..4) that is NEITHER currently scanning out nor the previous frame
                                        uint32_t gSlot = nextGartSlot_ % 5u;
                                        for (uint32_t tries = 0; tries < 5u; ++tries) {
                                            uint32_t cand = (nextGartSlot_ + tries) % 5u;
                                            if (static_cast<int32_t>(cand) != lastGartSlot_ &&
                                                static_cast<int32_t>(cand) != prevGartSlot_) {
                                                gSlot = cand;
                                                break;
                                            }
                                        }
                                        nextGartSlot_ = (gSlot + 1u) % 5u;
                                        // Invalidate any other cached entry previously owning this GART slot
                                        for (size_t k = 0; k < kSurfCacheSize; ++k) {
                                            if (&surfCache_[k] != entry && surfCache_[k].gartSlot == static_cast<int32_t>(gSlot)) {
                                                surfCache_[k].gartSlot   = -1;
                                                surfCache_[k].gartVa     = 0;
                                                surfCache_[k].gartMapped = false;
                                            }
                                        }
                                        uint64_t gVa = 0;
                                        if (fb_->mapScanoutSlot(gSlot, entry->md, needBytes, &gVa) == kIOReturnSuccess) {
                                            entry->gartSlot   = static_cast<int32_t>(gSlot);
                                            entry->gartVa     = gVa;
                                            entry->gartMapped = true;
                                            IOLog("PhxDisplay: mapped surf=%u into GART slot=%u va=0x%llx (%ux%u bpr=%u fmt=0x%08x)\n",
                                                  entry->surfID, gSlot, (unsigned long long)gVa, w, h, bpr, fmt);
                                        } else {
                                            entry->gartFailed = true;
                                            IOLog("PhxDisplay: GART map failed for surf=%u (%ux%u bpr=%u), using CPU fallback\n",
                                                  entry->surfID, w, h, bpr);
                                        }
                                    }
                                    if (entry->gartMapped && entry->gartVa) {
                                        if (fb_->presentSurfaceZeroCopy(entry->gartVa, w, h, bpr / 4u, fmt, dcnFmt) == kIOReturnSuccess) {
                                            if (entry->gartSlot != lastGartSlot_) {
                                                prevGartSlot_ = lastGartSlot_;
                                                lastGartSlot_ = entry->gartSlot;
                                            }
                                            didZeroCopy = true;
                                        }
                                    }
                                }
                            }
                            if (!didZeroCopy) {
                                (void)fb_->presentSurfaceMapped(entry->base, entry->len, w, h, bpr, fmt);
                            }
                        }
                    }
                }
            }

            if (gPhxDispMode >= 3 && hasNotify_ && compBlock != 0) {
                uint64_t now = 0, lastVbl = 0, nextVbl = 0, vblPeriod = 0, vblBlank = 0;
                clock_get_uptime(&now);
                if (fb_) {
                    fb_->getVblTiming(lastVbl, nextVbl, vblPeriod);
                } else {
                    nanoseconds_to_absolutetime(8333333ull, &vblPeriod);
                    lastVbl = now;
                    nextVbl = now + vblPeriod;
                }
                nanoseconds_to_absolutetime(200000ull, &vblBlank); // ~0.2 ms vblank window
                io_user_reference_t asyncArgs[11];
                bzero(asyncArgs, sizeof(asyncArgs));
                asyncArgs[0] = compBlock;
                asyncArgs[1] = static_cast<uint64_t>(txId);
                asyncArgs[2] = now;                        // perform timestamp
                asyncArgs[3] = now;                        // completion timestamp
                asyncArgs[4] = lastVbl;                    // phase-locked current VBL start
                asyncArgs[5] = lastVbl + vblBlank;         // current VBL end
                asyncArgs[6] = nextVbl;                    // phase-locked next VBL start
                asyncArgs[7] = nextVbl + vblBlank;         // next VBL end
                asyncArgs[8] = 1ull; // bit 0 -> complete (kIOPresentmentEventTransactionPerformed)
                sendAsyncResult64(notifyRef_, kIOReturnSuccess, asyncArgs, 11);
            }
            return kIOReturnSuccess;
        }
        case 9: { // IOAccelDisplayPipeTransactionWait (12 bytes structIn)
            return kIOReturnSuccess;
        }
        default: {
            static uint32_t sUnkSelLogs = 0;
            if (sUnkSelLogs < 16) {
                sUnkSelLogs++;
                IOLog("PhxDisplay: DisplayPipe sel=%u sin=%u sout=%u stin=%u stout=%u\n",
                      selector, args->scalarInputCount, args->scalarOutputCount,
                      args->structureInputSize, args->structureOutputSize);
            }
            // Optional pipe setters (gamma, rotation, CSC, VBL ext, etc.): succeed cleanly.
            return kIOReturnSuccess;
        }
    }
}

// ---- PhxAccelerator (Public IOAccelerator provider for Metal.framework + DisplayPipe) -----------

OSDefineMetaClassAndStructors(PhxAccelerator, IOAccelerator)

bool PhxAccelerator::initWithGpu(IOService *gpu) {
    if (!IOAccelerator::init() || !gpu) return false;
    gpu_ = gpu;
    gpu_->retain();
    return true;
}

void PhxAccelerator::setFramebuffer(PhxAMDFramebuffer *fb) {
    if (fb_) fb_->release();
    fb_ = fb;
    if (fb_) fb_->retain();
}

bool PhxAccelerator::start(IOService *provider) {
    if (!IOAccelerator::start(provider)) return false;

    PhxDispHwInfo di{};
    if (gpu_)
        (void)gpu_->callPlatformFunction("PhxGetDisplayInfo", false, &di, nullptr, nullptr, nullptr);
    const char *modelStr = di.modelName[0] ? di.modelName : "AMD Radeon 780M";

    setProperty("MetalPluginName",      "../../../Library/GPUBundles/PhxMTLDriver");
    setProperty("MetalPluginClassName", "PhxMTLPluginDevice");
    setProperty("IOPCIMatch",           "0x15bf1002 0x15c81002 0x164e1002 0x19001002");
    setProperty("model",                modelStr);
    setProperty("VRAM,totalMB",         4096ull, 32);
    setProperty("IOAccelRevision",      2ull, 32);
    setProperty("IOAccelIndex",         0ull, 32);

    // Publish live PerformanceStatistics every 1s for native macOS Activity Monitor -> GPU History
    updatePerfStats();
    perfWl_ = IOWorkLoop::workLoop();
    if (perfWl_) {
        perfTimer_ = IOTimerEventSource::timerEventSource(this, perfTimerFired);
        if (perfTimer_) {
            perfWl_->addEventSource(perfTimer_);
            perfTimer_->setTimeoutMS(1000u);
        }
    }

    IOLog("PhxDisplay: PhxAccelerator registered (model=%s, MetalPluginName=PhxMTLDriver)\n", modelStr);
    registerService();
    return true;
}

void PhxAccelerator::perfTimerFired(OSObject *owner, IOTimerEventSource *) {
    if (PhxAccelerator *self = OSDynamicCast(PhxAccelerator, owner)) {
        self->updatePerfStats();
        if (self->perfActive_ && self->perfTimer_)
            self->perfTimer_->setTimeoutMS(1000u);
    }
}

void PhxAccelerator::setPerfPollingActive(bool active) {
    perfActive_ = active;
    if (!perfTimer_) return;
    if (!active) perfTimer_->cancelTimeout();
    else         perfTimer_->setTimeoutMS(1000u);
}

void PhxAccelerator::updatePerfStats() {
    if (!gpu_) return;
    PhxDispPerfStats st{};
    if (gpu_->callPlatformFunction("PhxGetPerfStats", false, &st, nullptr, nullptr, nullptr) != kIOReturnSuccess)
        return;
    OSDictionary *dict = OSDictionary::withCapacity(10);
    if (!dict) return;
    auto putNum = [&](const char *k, uint64_t v, unsigned int bits) {
        if (OSNumber *n = OSNumber::withNumber(v, bits)) {
            dict->setObject(k, n);
            n->release();
        }
    };
    const uint64_t freeVram = (st.vramTotalBytes > st.vramUsedBytes) ? (st.vramTotalBytes - st.vramUsedBytes) : 0ull;
    putNum("Device Utilization %",   st.busyPct, 32);
    putNum("Renderer Utilization %", st.busyPct, 32);
    putNum("Tiler Utilization %",    st.busyPct, 32);
    putNum("Core Clock(MHz)",        st.gfxclkMhz, 32);
    putNum("Alloc system memory",    st.allocSysBytes, 64);
    putNum("In use system memory",   st.inUseSysBytes, 64);
    putNum("vramUsedBytes",          st.vramUsedBytes, 64);
    putNum("vramFreeBytes",          freeVram, 64);
    setProperty("PerformanceStatistics", dict);
    dict->release();
}

void PhxAccelerator::stop(IOService *provider) {
    perfActive_ = false;
    if (perfTimer_) {
        perfTimer_->cancelTimeout();
        if (perfWl_) perfWl_->removeEventSource(perfTimer_);
        perfTimer_->release();
        perfTimer_ = nullptr;
    }
    if (perfWl_) { perfWl_->release(); perfWl_ = nullptr; }
    if (fb_)  { fb_->release();  fb_ = nullptr; }
    if (gpu_) { gpu_->release(); gpu_ = nullptr; }
    IOAccelerator::stop(provider);
}

IOReturn PhxAccelerator::newUserClient(task_t owningTask, void *securityID, UInt32 type,
                                       OSDictionary *properties, IOUserClient **handler) {
    if (!gpu_ || !handler) return kIOReturnNotReady;

    // Type 4: IOAccelDisplayPipe user client for IOPresentment / SkyLight CompositorMetal!
    if (type == 4) {
        PhxDisplayPipeUserClient *uc = OSTypeAlloc(PhxDisplayPipeUserClient);
        if (!uc) return kIOReturnNoMemory;
        if (!uc->initWithTaskAndFb(owningTask, fb_) || !uc->attach(this) || !uc->start(this)) {
            uc->release();
            return kIOReturnError;
        }
        *handler = uc;
        return kIOReturnSuccess;
    }

    // Type 0: PhxGPUUserClient (Metal command/BO transport).
    // Reject legacy OpenGL/IOAccelSurface client types.
    if (type != 0) return kIOReturnUnsupported;

    struct OpenReq {
        IOService    *attachProvider;
        task_t        owningTask;
        void         *securityID;
        UInt32        type;
        OSDictionary *properties;
        IOUserClient **handler;
    } req = { this, owningTask, securityID, type, properties, handler };
    return gpu_->callPlatformFunction("PhxOpenClient", false, &req, nullptr, nullptr, nullptr);
}

// ---- PhxBacklightHandler (Native macOS Control Center / System Settings Brightness) -------------

OSDefineMetaClassAndStructors(PhxBacklightHandler, IODisplayParameterHandler)

bool PhxBacklightHandler::initWithGpu(IOService *gpu) {
    if (!IODisplayParameterHandler::init() || !gpu) return false;
    gpu_ = gpu;
    gpu_->retain();
    return true;
}

bool PhxBacklightHandler::start(IOService *provider) {
    if (!IODisplayParameterHandler::start(provider)) return false;
    uint32_t cur = 768u, mode = 0u;
    if (gpu_)
        (void)gpu_->callPlatformFunction("PhxGetBrightness", false, &cur, &mode, nullptr, nullptr);
    savedLevel_ = (cur <= 1024u) ? cur : 768u;
    IOLog("PhxDisplay: PhxBacklightHandler started (level=%u/1024 mode=%u)\n", savedLevel_, mode);
    registerService();
    return true;
}

void PhxBacklightHandler::stop(IOService *provider) {
    display_ = nullptr;
    if (gpu_) { gpu_->release(); gpu_ = nullptr; }
    IODisplayParameterHandler::stop(provider);
}

bool PhxBacklightHandler::setDisplay(IODisplay *display) {
    display_ = display;
    if (!display_) return false;

    uint32_t cur = savedLevel_, mode = 0u;
    if (gpu_)
        (void)gpu_->callPlatformFunction("PhxGetBrightness", false, &cur, &mode, nullptr, nullptr);
    savedLevel_ = (cur <= 1024u) ? cur : 768u;

    OSDictionary *params = OSDictionary::withCapacity(4);
    if (!params) return false;

    const OSSymbol *brSym  = OSSymbol::withCString(kIODisplayBrightnessKey);
    const OSSymbol *linSym = OSSymbol::withCString("linear-brightness");
    if (brSym) {
        IODisplay::addParameter(params, brSym, 0, 1024);
        IODisplay::setParameter(params, brSym, static_cast<SInt32>(savedLevel_));
        brSym->release();
    }
    if (linSym) {
        IODisplay::addParameter(params, linSym, 0, 1024);
        IODisplay::setParameter(params, linSym, static_cast<SInt32>(savedLevel_));
        linSym->release();
    }
    display_->setProperty(kIODisplayParametersKey, params);
    setProperty(kIODisplayParametersKey, params);
    params->release();
    IOLog("PhxDisplay: PhxBacklightHandler bound to %s (level=%u/1024)\n",
          display_->getName(), savedLevel_);
    return true;
}

bool PhxBacklightHandler::doIntegerSet(OSDictionary *params, const OSSymbol *paramName, UInt32 value) {
    if (!paramName || !gpu_) return false;
    if (paramName->isEqualTo(kIODisplayBrightnessKey) || paramName->isEqualTo("linear-brightness")) {
        if (value > 1024u) value = 1024u;
        savedLevel_ = value;
        if (!blanked_) {
            (void)gpu_->callPlatformFunction("PhxSetBrightness", false,
                                             reinterpret_cast<void *>(static_cast<uintptr_t>(value)),
                                             nullptr, nullptr, nullptr);
        }
        if (params) {
            const OSSymbol *brSym  = OSSymbol::withCString(kIODisplayBrightnessKey);
            const OSSymbol *linSym = OSSymbol::withCString("linear-brightness");
            if (brSym)  { IODisplay::setParameter(params, brSym, static_cast<SInt32>(value));  brSym->release(); }
            if (linSym) { IODisplay::setParameter(params, linSym, static_cast<SInt32>(value)); linSym->release(); }
        }
        return true;
    }
    return false;
}

bool PhxBacklightHandler::doDataSet(const OSSymbol *, OSData *) {
    return false;
}

bool PhxBacklightHandler::doUpdate(void) {
    return true;
}

void PhxBacklightHandler::setPowerBlank(bool blank) {
    blanked_ = blank;
    if (!gpu_) return;
    const uint32_t target = blank ? 0u : savedLevel_;
    (void)gpu_->callPlatformFunction("PhxSetBrightness", false,
                                     reinterpret_cast<void *>(static_cast<uintptr_t>(target)),
                                     nullptr, nullptr, nullptr);
}

// ---- PhxHotkeyHID & PhxAcpiHotkeys (Clean-Room ACPI Brightness & Media Keys) --------------------

OSDefineMetaClassAndStructors(PhxHotkeyHID, IOHIDEventService)

bool PhxHotkeyHID::handleStart(IOService *provider) {
    if (!IOHIDEventService::handleStart(provider)) return false;
    setProperty("HIDDefaultBehavior", "");
    setProperty("VendorID",         static_cast<uint64_t>(0x17AAu), 32);
    setProperty("ProductID",        static_cast<uint64_t>(0x3818u), 32);
    setProperty("Transport",        "ACPI");
    setProperty("Product",          "PhxMetal ACPI Hotkeys");
    if (!gPhxHidInst) gPhxHidInst = this;
    return true;
}

void PhxHotkeyHID::handleStop(IOService *provider) {
    if (gPhxHidInst == this) gPhxHidInst = nullptr;
    IOHIDEventService::handleStop(provider);
}

OSString *PhxHotkeyHID::getTransport()       { return OSString::withCString("ACPI"); }
OSString *PhxHotkeyHID::getProduct()         { return OSString::withCString("PhxMetal ACPI Hotkeys"); }
UInt32    PhxHotkeyHID::getVendorID()        { return 0x17AAu; }
UInt32    PhxHotkeyHID::getProductID()       { return 0x3818u; }
UInt32    PhxHotkeyHID::getPrimaryUsagePage() { return kHIDPage_GenericDesktop; }
UInt32    PhxHotkeyHID::getPrimaryUsage()     { return kHIDUsage_GD_Keyboard; }

OSArray *PhxHotkeyHID::getDeviceUsagePairs() {
    OSArray *arr = OSArray::withCapacity(2);
    if (!arr) return nullptr;
    auto addPair = [&](uint32_t page, uint32_t usage) {
        OSDictionary *d = OSDictionary::withCapacity(2);
        if (!d) return;
        OSNumber *p = OSNumber::withNumber(page, 32);
        OSNumber *u = OSNumber::withNumber(usage, 32);
        if (p) { d->setObject(kIOHIDDeviceUsagePageKey, p); p->release(); }
        if (u) { d->setObject(kIOHIDDeviceUsageKey, u); u->release(); }
        arr->setObject(d);
        d->release();
    };
    addPair(kHIDPage_GenericDesktop, kHIDUsage_GD_Keyboard);
    addPair(kHIDPage_Consumer,       kHIDUsage_Csmr_ConsumerControl);
    return arr;
}

void PhxHotkeyHID::sendConsumerKey(uint32_t usage) {
    AbsoluteTime ts;
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_Consumer, usage, 1u, 0);
    IODelay(500);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_Consumer, usage, 0u, 0);
}

void PhxHotkeyHID::sendLockScreenShortcut() {
    // Dispatch native macOS Lock Screen shortcut: Control + Command + Q with monotonic timestamps
    AbsoluteTime ts;
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardLeftControl, 1u, 0);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardLeftGUI,     1u, 0);
    IODelay(1500);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardQ,           1u, 0);
    IODelay(1500);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardQ,           0u, 0);
    IODelay(1000);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardLeftGUI,     0u, 0);
    clock_get_uptime(&ts);
    dispatchKeyboardEvent(ts, kHIDPage_KeyboardOrKeypad, kHIDUsage_KeyboardLeftControl, 0u, 0);
}

OSDefineMetaClassAndStructors(PhxAcpiHotkeys, IOService)

uint32_t PhxAcpiHotkeys::evalVpcr(uint32_t offset) {
    if (!vpc_) return 0;
    OSNumber *arg = OSNumber::withNumber(offset, 32);
    if (!arg) return 0;
    OSObject *params[1] = { arg };
    UInt32 res = 0;
    IOReturn ret = vpc_->evaluateInteger("VPCR", &res, params, 1);
    arg->release();
    return (ret == kIOReturnSuccess) ? static_cast<uint32_t>(res) : 0u;
}

IOReturn PhxAcpiHotkeys::lcdInterestCallback(void *target, void *, UInt32 messageType,
                                             IOService *, void *messageArgument, vm_size_t) {
    PhxAcpiHotkeys *self = static_cast<PhxAcpiHotkeys *>(target);
    if (!self || messageType != kIOACPIMessageDeviceNotification) return kIOReturnSuccess;
    const uint32_t code = messageArgument ? *static_cast<const uint32_t *>(messageArgument) : 0u;
    if (self->logCount_ < 32u) {
        self->logCount_++;
        IOLog("PhxDisplay: ACPI LCD notify 0x%x\n", code);
    }
    if (code == 0x86u)
        self->dispatchUsage(kHIDUsage_Csmr_DisplayBrightnessIncrement);
    else if (code == 0x87u)
        self->dispatchUsage(kHIDUsage_Csmr_DisplayBrightnessDecrement);
    return kIOReturnSuccess;
}

bool PhxAcpiHotkeys::start(IOService *provider) {
    if (!IOService::start(provider)) return false;
    vpc_ = OSDynamicCast(IOACPIPlatformDevice, provider);

    hid_ = OSTypeAlloc(PhxHotkeyHID);
    if (hid_ && hid_->init() && hid_->attach(this)) {
        if (!hid_->start(this)) {
            hid_->detach(this);
            hid_->release();
            hid_ = nullptr;
        }
    }

    // Dynamically discover ANY ACPI LCD / internal panel device for standard 0x86/0x87 brightness keys
    if (OSDictionary *acpiMatch = IOService::serviceMatching("IOACPIPlatformDevice")) {
        if (OSIterator *it = IOService::getMatchingServices(acpiMatch)) {
            while (IOService *svc = OSDynamicCast(IOService, it->getNextObject())) {
                const char *nm = svc->getName();
                if (!nm) continue;
                if (strncmp(nm, "LCD", 3) == 0 || strcmp(nm, "DD01") == 0 ||
                    strcmp(nm, "DD02") == 0 || strcmp(nm, "PNLF") == 0) {
                    if (IOACPIPlatformDevice *ad = OSDynamicCast(IOACPIPlatformDevice, svc)) {
                        lcd_ = ad;
                        lcd_->retain();
                        lcdNotifier_ = lcd_->registerInterest(gIOGeneralInterest, lcdInterestCallback, this, nullptr);
                        IOLog("PhxDisplay: bound ACPI brightness hotkey notify on %s\n", nm);
                        break;
                    }
                }
            }
            it->release();
        }
        acpiMatch->release();
    }

    gPhxHotkeysInst = this;
    IOLog("PhxDisplay: PhxAcpiHotkeys started (vpc=%p lcd=%p hid=%p)\n", vpc_, lcd_, hid_);
    registerService();
    return true;
}

void PhxAcpiHotkeys::stop(IOService *provider) {
    if (gPhxHotkeysInst == this) gPhxHotkeysInst = nullptr;
    if (lcdNotifier_) { lcdNotifier_->remove(); lcdNotifier_ = nullptr; }
    if (lcd_) { lcd_->release(); lcd_ = nullptr; }
    if (hid_) { hid_->terminate(); hid_->release(); hid_ = nullptr; }
    vpc_ = nullptr;
    IOService::stop(provider);
}

void PhxAcpiHotkeys::dispatchUsage(uint32_t usage) {
    if (hid_) hid_->sendConsumerKey(usage);
}

void PhxAcpiHotkeys::dispatchLockScreen() {
    if (hid_) hid_->sendLockScreenShortcut();
}

IOReturn PhxAcpiHotkeys::message(UInt32 type, IOService *provider, void *argument) {
    if (type == kIOACPIMessageDeviceNotification) {
        const uint32_t code = argument ? *static_cast<const uint32_t *>(argument) : 0u;
        if (code == 0x80u && vpc_) {
            const uint32_t lo = evalVpcr(0x10u) & 0xFFu;
            const uint32_t hi = evalVpcr(0x11u) & 0xFFu;
            const uint32_t vpcMask = lo | (hi << 8);
            const uint32_t aux12   = evalVpcr(0x12u) & 0xFFu;
            if (logCount_ < 64u) {
                logCount_++;
                IOLog("PhxDisplay: ACPI VPC0 notify=0x%x vpcMask=0x%04x vpcr12=0x%02x\n",
                      code, vpcMask, aux12);
            }
            // Bit 1 / Bit 2: Lenovo IdeaPad VPC brightness notification (fallback if LCD@110 does not notify)
            if (vpcMask & 0x0002u) {
                // Check direction via VPCR(0x12) if needed; LCD@110 handles 0x86/0x87 directly when active
            }
        } else if (code == 0x86u) {
            dispatchUsage(kHIDUsage_Csmr_DisplayBrightnessIncrement);
        } else if (code == 0x87u) {
            dispatchUsage(kHIDUsage_Csmr_DisplayBrightnessDecrement);
        }
        return kIOReturnSuccess;
    }
    return IOService::message(type, provider, argument);
}

// ---- PhxDisplayController (Provider Matcher on PhxGPUDevice) ------------------------------------

static IOPMPowerState kDispCtrlPowerStates[2] = {
    { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { kIOPMPowerStateVersion1, kIOPMPowerOn | kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0 }
};

OSDefineMetaClassAndStructors(PhxDisplayController, IOService)

IOReturn PhxDisplayController::pmRootInterestCallback(void *target, void *, UInt32 messageType,
                                                      IOService *, void *messageArgument, vm_size_t) {
    PhxDisplayController *self = static_cast<PhxDisplayController *>(target);
    if (!self) return kIOReturnSuccess;
    if (messageType == kIOPMMessageClamshellStateChange) {
        const uintptr_t bits = reinterpret_cast<uintptr_t>(messageArgument);
        const bool lidClosed = (bits & kClamshellStateBit) != 0;
        IOLog("PhxDisplay: IOPMrootDomain clamshell event bits=0x%lx -> %s\n",
              (unsigned long)bits, lidClosed ? "CLOSED" : "OPEN");
        if (self->fb_) self->fb_->handleLidState(!lidClosed);
    } else if (messageType == kIOMessageSystemHasPoweredOn ||
               messageType == kIOMessageSystemWillNotSleep) {
        self->updateAcState();
    }
    return kIOReturnSuccess;
}

IOReturn PhxDisplayController::lidInterestCallback(void *target, void *, UInt32 messageType,
                                                   IOService *, void *messageArgument, vm_size_t) {
    PhxDisplayController *self = static_cast<PhxDisplayController *>(target);
    if (!self || !self->lidDev_ || messageType != kIOACPIMessageDeviceNotification)
        return kIOReturnSuccess;
    const uint32_t code = messageArgument ? *static_cast<const uint32_t *>(messageArgument) : 0u;
    if (code == 0x80u) {
        UInt32 lidVal = 1u;
        if (self->lidDev_->evaluateInteger("_LID", &lidVal) == kIOReturnSuccess && self->fb_) {
            self->fb_->handleLidState(lidVal != 0u);
        }
    }
    return kIOReturnSuccess;
}

IOReturn PhxDisplayController::acInterestCallback(void *target, void *, UInt32 messageType,
                                                  IOService *, void *messageArgument, vm_size_t) {
    PhxDisplayController *self = static_cast<PhxDisplayController *>(target);
    if (!self || messageType != kIOACPIMessageDeviceNotification)
        return kIOReturnSuccess;
    const uint32_t code = messageArgument ? *static_cast<const uint32_t *>(messageArgument) : 0u;
    if (code == 0x80u) self->updateAcState();
    return kIOReturnSuccess;
}

void PhxDisplayController::updateAcState() {
    if (!acDev_ || !gpu_) return;
    UInt32 psr = 1u;
    if (acDev_->evaluateInteger("_PSR", &psr) == kIOReturnSuccess) {
        const bool onAc = (psr != 0u);
        gPhxDispAcPower = onAc ? 1 : 0;
        (void)gpu_->callPlatformFunction("PhxSetPowerSource", false,
                                         reinterpret_cast<void *>(static_cast<uintptr_t>(onAc ? 1u : 0u)),
                                         nullptr, nullptr, nullptr);
    }
}

void PhxDisplayController::simulateLidState(bool lidOpen) {
    if (fb_) fb_->handleLidState(lidOpen);
}

void PhxDisplayController::attachAcpiPowerMonitors() {
    // 0. Native macOS IOPMrootDomain Clamshell & Power Event Interest (universal across ALL laptops!)
    if (IOPMrootDomain *rd = getPMRootDomain()) {
        pmRootNotifier_ = rd->registerInterest(gIOGeneralInterest, pmRootInterestCallback, this, nullptr);
        IOLog("PhxDisplay: registered IOPMrootDomain clamshell interest (%p)\n", pmRootNotifier_);
    }

    // 1. Universal ACPI Lid Switch (PNP0C0D) for initial _LID state & fallback notify
    if (OSDictionary *lidMatch = IOService::nameMatching("PNP0C0D")) {
        if (OSIterator *it = IOService::getMatchingServices(lidMatch)) {
            if (IOACPIPlatformDevice *ad = OSDynamicCast(IOACPIPlatformDevice, it->getNextObject())) {
                lidDev_ = ad;
                lidDev_->retain();
                UInt32 lidVal = 1u;
                if (lidDev_->evaluateInteger("_LID", &lidVal) == kIOReturnSuccess)
                    gPhxDispLidState = (lidVal != 0u) ? 1 : 0;
                lidNotifier_ = lidDev_->registerInterest(gIOGeneralInterest, lidInterestCallback, this, nullptr);
                IOLog("PhxDisplay: attached universal ACPI lid monitor on %s (_LID=%d)\n",
                      lidDev_->getName(), gPhxDispLidState);
            }
            it->release();
        }
        lidMatch->release();
    }

    // 2. Universal ACPI AC Adapter (ACPI0003) for adaptive AC/Battery Zen4 CPPC + GPU DPM scaling
    if (OSDictionary *acMatch = IOService::nameMatching("ACPI0003")) {
        if (OSIterator *it = IOService::getMatchingServices(acMatch)) {
            if (IOACPIPlatformDevice *ad = OSDynamicCast(IOACPIPlatformDevice, it->getNextObject())) {
                acDev_ = ad;
                acDev_->retain();
                acNotifier_ = acDev_->registerInterest(gIOGeneralInterest, acInterestCallback, this, nullptr);
                updateAcState();
                IOLog("PhxDisplay: attached universal ACPI AC monitor on %s (_PSR=%d)\n",
                      acDev_->getName(), gPhxDispAcPower);
            }
            it->release();
        }
        acMatch->release();
    }
}

bool PhxDisplayController::start(IOService *provider) {
    if (!IOService::start(provider) || !provider) return false;
    gpu_ = provider;
    gPhxDispCtrlInst = this;

    // Optional boot-arg overrides for universal deployment across Phoenix / Hawk Point machines
    int argVal = 0;
    if (PE_parse_boot_argn("phx_hwcursor", &argVal, sizeof(argVal))) gPhxDispHwCursor = (argVal != 0) ? 1 : 0;
    if (PE_parse_boot_argn("phx_zerocopy", &argVal, sizeof(argVal))) gPhxDispZeroCopy = (argVal != 0) ? 1 : 0;
    if (PE_parse_boot_argn("phx_real_edid", &argVal, sizeof(argVal))) gPhxDispRealEdid = (argVal != 0) ? 1 : 0;
    if (PE_parse_boot_argn("phx_lid_action", &argVal, sizeof(argVal))) gPhxDispLidAction = argVal;

    if (!gPhxDispSysctlReg) {
        sysctl_register_oid(&sysctl__debug_phxdisp_mode);
        sysctl_register_oid(&sysctl__debug_phxdisp_presents);
        sysctl_register_oid(&sysctl__debug_phxdisp_zerocopy);
        sysctl_register_oid(&sysctl__debug_phxdisp_zc_flips);
        sysctl_register_oid(&sysctl__debug_phxdisp_hwcursor);
        sysctl_register_oid(&sysctl__debug_phxdisp_lid_state);
        sysctl_register_oid(&sysctl__debug_phxdisp_lid_action);
        sysctl_register_oid(&sysctl__debug_phxdisp_ac_power);
        sysctl_register_oid(&sysctl__debug_phxdisp_real_edid);
        sysctl_register_oid(&sysctl__debug_phxdisp_vbl_pll);
        sysctl_register_oid(&sysctl__debug_phxdisp_vbl_err_us);
        sysctl_register_oid(&sysctl__debug_phxdisp_test_key);
        sysctl_register_oid(&sysctl__debug_phxdisp_test_lid);
        gPhxDispSysctlReg = true;
    }

    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, kDispCtrlPowerStates, 2);
    changePowerStateTo(1);

    PhxDispHwInfo di{};
    (void)gpu_->callPlatformFunction("PhxGetDisplayInfo", false, &di, nullptr, nullptr, nullptr);
    const char *modelStr = di.modelName[0] ? di.modelName : "AMD Radeon 780M";

    setProperty("model",        modelStr);
    setProperty("VRAM,totalMB", 4096ull, 32);

    // 1. Start PhxAGDC (AppleGraphicsDeviceControl) so AppleGPUWrangler & IOPresentment see our AGDC node
    agdc_ = OSTypeAlloc(PhxAGDC);
    if (agdc_ && agdc_->init() && agdc_->attach(this)) {
        if (!agdc_->start(this)) {
            agdc_->detach(this);
            agdc_->release();
            agdc_ = nullptr;
        }
    }

    // 2. Start PhxAccelerator BEFORE PhxAMDFramebuffer so IOAccelFindAccelerator() binds fb0:0
    accel_ = OSTypeAlloc(PhxAccelerator);
    if (accel_ && accel_->initWithGpu(gpu_) && accel_->attach(this)) {
        if (!accel_->start(this)) {
            accel_->detach(this);
            accel_->release();
            accel_ = nullptr;
        }
    }

    // 3. Start PhxAMDFramebuffer and link it both to PhxAccelerator (IOAccelTypes) and PhxAGDC
    fb_ = OSTypeAlloc(PhxAMDFramebuffer);
    if (fb_ && fb_->initWithGpu(gpu_) && fb_->attach(this)) {
        fb_->setProperty("model",        modelStr);
        fb_->setProperty("VRAM,totalMB", 4096ull, 32);
        if (agdc_) agdc_->setFramebuffer(fb_);
        if (accel_) {
            accel_->setFramebuffer(fb_);
            fb_->setAccelerator(accel_);
            char pathBuf[512];
            int pathLen = static_cast<int>(sizeof(pathBuf) - 1);
            bzero(pathBuf, sizeof(pathBuf));
            if (accel_->getPath(pathBuf, &pathLen, gIOServicePlane)) {
                char fullPath[544];
                if (strncmp(pathBuf, "IOService:", 10) == 0)
                    strlcpy(fullPath, pathBuf, sizeof(fullPath));
                else
                    snprintf(fullPath, sizeof(fullPath), "IOService:%s", pathBuf);
                fb_->setProperty("IOAccelTypes", fullPath);
                fb_->setProperty("IOAccelIndex", 0ull, 32);
                IOLog("PhxDisplay: linked PhxAMDFramebuffer -> IOAccelTypes=%s\n", fullPath);
            }
        }
        if (!fb_->start(this)) {
            if (agdc_) agdc_->setFramebuffer(nullptr);
            if (accel_) accel_->setFramebuffer(nullptr);
            fb_->detach(this);
            fb_->release();
            fb_ = nullptr;
        } else {
            // 4. Attach PhxBacklightHandler (IODisplayParameterHandler) to PhxAMDFramebuffer
            //    so AppleDisplay automatically publishes native Control Center / System Settings brightness!
            blHandler_ = OSTypeAlloc(PhxBacklightHandler);
            if (blHandler_ && blHandler_->initWithGpu(gpu_) && blHandler_->attach(fb_)) {
                if (blHandler_->start(fb_)) {
                    fb_->setBacklightHandler(blHandler_);
                } else {
                    blHandler_->detach(fb_);
                    blHandler_->release();
                    blHandler_ = nullptr;
                }
            }
        }
    }

    attachAcpiPowerMonitors();
    // Ensure a universal HID keyboard/consumer service exists on non-Lenovo laptops too
    if (!gPhxHidInst) {
        fallbackHid_ = OSTypeAlloc(PhxHotkeyHID);
        if (fallbackHid_ && fallbackHid_->init() && fallbackHid_->attach(this)) {
            if (!fallbackHid_->start(this)) {
                fallbackHid_->detach(this);
                fallbackHid_->release();
                fallbackHid_ = nullptr;
            }
        }
    }
    IOLog("PhxDisplay: controller started (model=%s agdc=%p fb=%p accel=%p)\n", modelStr, agdc_, fb_, accel_);
    registerService();
    return (fb_ != nullptr || accel_ != nullptr);
}

IOReturn PhxDisplayController::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    (void)powerStateOrdinal;
    (void)whatDevice;
    return kIOPMAckImplied;
}

void PhxDisplayController::stop(IOService *provider) {
    if (gPhxDispCtrlInst == this) gPhxDispCtrlInst = nullptr;
    if (fallbackHid_) { fallbackHid_->terminate(); fallbackHid_->release(); fallbackHid_ = nullptr; }
    if (pmRootNotifier_) { pmRootNotifier_->remove(); pmRootNotifier_ = nullptr; }
    if (lidNotifier_) { lidNotifier_->remove(); lidNotifier_ = nullptr; }
    if (lidDev_)      { lidDev_->release();     lidDev_      = nullptr; }
    if (acNotifier_)  { acNotifier_->remove();  acNotifier_  = nullptr; }
    if (acDev_)       { acDev_->release();      acDev_       = nullptr; }
    if (gPhxDispSysctlReg) {
        sysctl_unregister_oid(&sysctl__debug_phxdisp_test_lid);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_test_key);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_vbl_err_us);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_vbl_pll);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_real_edid);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_ac_power);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_lid_action);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_lid_state);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_hwcursor);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_zc_flips);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_zerocopy);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_presents);
        sysctl_unregister_oid(&sysctl__debug_phxdisp_mode);
        gPhxDispSysctlReg = false;
    }
    if (blHandler_) { if (fb_) fb_->setBacklightHandler(nullptr); blHandler_->terminate(); blHandler_->release(); blHandler_ = nullptr; }
    if (accel_) { if (fb_) fb_->setAccelerator(nullptr); accel_->setFramebuffer(nullptr); accel_->terminate(); accel_->release(); accel_ = nullptr; }
    if (agdc_)  { agdc_->setFramebuffer(nullptr);  agdc_->terminate(0); agdc_->release();  agdc_ = nullptr; }
    if (fb_)    { fb_->terminate(0); fb_->release(); fb_ = nullptr; }
    PMstop();
    gpu_ = nullptr;
    IOService::stop(provider);
}
