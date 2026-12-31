// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room AMD Phoenix (RDNA3 / Radeon 780M) macOS Kernel GPU Driver.
// kext/PhxGPU/PhxGPU.cpp
//
#include "PhxGPU.h"
#include "psp_gfx_if.h"

// Minimal clearstate_defs types required by AMD's MIT clearstate_gfx11.h
enum cs_section_id { SECT_NONE = 0, SECT_CONTEXT = 1 };
struct cs_extent_def {
    const unsigned int *extent;
    unsigned int reg_index;
    unsigned int reg_count;
};
struct cs_section_def {
    const struct cs_extent_def *section;
    enum cs_section_id id;
};
#include "clearstate_gfx11.h"

#include <IOKit/IOLib.h>
#include <IOKit/IOSubMemoryDescriptor.h>
#include <libkern/OSAtomic.h>
#include <mach/clock_types.h>
#include <kern/clock.h>
#include <pexpert/pexpert.h>
#include <sys/sysctl.h>
#include <string.h>

extern "C" {
void mp_rendezvous_no_intrs(void (*action_func)(void *), void *arg);
int  rdmsr64_carefully(uint32_t msr, uint64_t *val);
int  wrmsr_carefully(uint32_t msr, uint64_t val);
}

// ---- Sysctl Telemetry (debug.phxgpu_*) ----------------------------------------------------------

static int gPhxBooted   = 0;
static int gPhxStage    = 0;
static int gPhxErr      = 0;
static int gPhxErrVal   = 0;
static int gPhxHangs    = 0;
static int gPhxEdpMhz   = 0;
static int gPhxEdidBytes = 0;
static int gPhxVcnReady = 0;
static int gPhxFlips    = 0;
static int gPhxDcnGart  = 0;
static int gPhxBlMode   = 0;
static int gPhxBlLevel  = 768;
static int gPhxBlRaw    = 0;
static int gPhxGammaRgb = 0x00FFFFFF;
static int gPhxGfxclk   = 0;
static int gPhxGfxMin   = 1800;
static int gPhxGfxMax   = 2700;
static int gPhxGfxHard  = 0;
static int gPhxSubmits    = 0;
static int gPhxVmidEvicts = 0;
static int gPhxTlbFlushes = 0;
static int gPhxCpuCppc    = 0;
static int gPhxCpuCap1    = 0;
static int gPhxCpuEpp     = 0x20; // 0x20 = Snappy Performance (instant 4.4-5.1 GHz boost, still downclocks cleanly at idle)
static int gPhxCursorImgs = 0;
static int gPhxCursorMoves = 0;
static int gPhxCursorMode = 3;    // 3=UN_PRE_MULTIPLIED_ALPHA (matches IOFramebuffer::convertCursorImage 32-bit output!)
static int gPhxCursorSwap = 0;    // 0=native LE ARGB8888, 1=byte-swap BE->LE
static PhxGPUDevice *gPhxGpuInst = nullptr;

static int phxCpuEppSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxCpuEpp;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxGpuInst) {
        if (val < 0) val = 0;
        if (val > 255) val = 255;
        gPhxCpuEpp = val;
        gPhxGpuInst->configureCpuCppc(static_cast<uint8_t>(val));
    }
    return err;
}

static int phxBlLevelSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxBlLevel;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxGpuInst) {
        if (val < 0) val = 0;
        if (val > 1024) val = 1024;
        gPhxGpuInst->setBrightness(static_cast<uint32_t>(val));
    }
    return err;
}

static int phxGfxclkSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxGpuInst ? static_cast<int>(gPhxGpuInst->queryGfxclkMhz()) : gPhxGfxclk;
    return sysctl_handle_int(oidp, &val, 0, req);
}

static int phxGfxMinSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxGfxMin;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxGpuInst) {
        if (val < 400) val = 400;
        if (val > 2700) val = 2700;
        gPhxGpuInst->setGfxclkMinMhz(static_cast<uint32_t>(val));
    }
    return err;
}

static int phxGfxMaxSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxGfxMax;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxGpuInst) {
        if (val < 400) val = 400;
        if (val > 2700) val = 2700;
        gPhxGpuInst->setGfxclkMaxMhz(static_cast<uint32_t>(val));
    }
    return err;
}

static int phxGfxHardSysctl(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req) {
    (void)arg1; (void)arg2;
    int val = gPhxGfxHard;
    int err = sysctl_handle_int(oidp, &val, 0, req);
    if (!err && req->newptr && gPhxGpuInst) {
        if (val < 0) val = 0;
        if (val > 2700) val = 2700;
        gPhxGpuInst->setGfxclkHardMinMhz(static_cast<uint32_t>(val));
    }
    return err;
}

SYSCTL_INT(_debug, OID_AUTO, phxgpu_booted,    CTLFLAG_RD, &gPhxBooted,   0, "PhxGPU kernel bring-up status");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_stage,     CTLFLAG_RD, &gPhxStage,    0, "PhxGPU bring-up stage telemetry");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_err,       CTLFLAG_RD, &gPhxErr,      0, "PhxGPU bring-up sub-step error code");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_err_val,   CTLFLAG_RD, &gPhxErrVal,   0, "PhxGPU bring-up sub-step error value");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_hangs,     CTLFLAG_RD, &gPhxHangs,    0, "PhxGPU ring fence timeouts");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_edp_mhz,   CTLFLAG_RD, &gPhxEdpMhz,   0, "PhxGPU measured eDP refresh (milliHz)");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_edid_bytes, CTLFLAG_RD, &gPhxEdidBytes, 0, "PhxGPU real AUX EDID bytes read (0/128/256)");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_vcn_ready, CTLFLAG_RD, &gPhxVcnReady, 0, "PhxGPU VCN 4.0.2 ready flag");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_flips,     CTLFLAG_RD, &gPhxFlips,    0, "PhxGPU zero-copy scanout flips");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_dcn_gart,  CTLFLAG_RD, &gPhxDcnGart,  0, "PhxGPU DCN GART MMMC_VM_FB_OFFSET telemetry");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_bl_mode,   CTLFLAG_RD, &gPhxBlMode,   0, "PhxGPU backlight mode (1=PWM, 2=DPCD_AUX)");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_bl_raw,    CTLFLAG_RD, &gPhxBlRaw,    0, "PhxGPU backlight raw hardware state");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_gamma_rgb, CTLFLAG_RD, &gPhxGammaRgb, 0, "PhxGPU active Night Shift / gamma RGB888");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_submits,   CTLFLAG_RD, &gPhxSubmits,  0, "PhxGPU total ring IB submissions");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_vmid_evicts, CTLFLAG_RD, &gPhxVmidEvicts, 0, "PhxGPU hardware VMID LRU evictions");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_tlb_flushes, CTLFLAG_RD, &gPhxTlbFlushes, 0, "PhxGPU hardware UTCL2 TLB flushes");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cpu_cppc,  CTLFLAG_RD, &gPhxCpuCppc,  0, "PhxGPU Zen4 CPPC boost status (1=CPPC, 2=P0)");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cpu_cap1,  CTLFLAG_RD, &gPhxCpuCap1,  0, "PhxGPU Zen4 MSR_AMD_CPPC_CAP1 raw value");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cursor_imgs, CTLFLAG_RD, &gPhxCursorImgs, 0, "PhxGPU DCN3.1.4 HW cursor image updates");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cursor_moves, CTLFLAG_RD, &gPhxCursorMoves, 0, "PhxGPU DCN3.1.4 HW cursor state/position updates");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cursor_mode, CTLFLAG_RW, &gPhxCursorMode, 0, "PhxGPU DCN3.1.4 HW cursor mode (2=premul, 3=unpremul)");
SYSCTL_INT(_debug, OID_AUTO, phxgpu_cursor_swap, CTLFLAG_RW, &gPhxCursorSwap, 0, "PhxGPU DCN3.1.4 HW cursor byte-swap toggle");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_cpu_epp, CTLTYPE_INT | CTLFLAG_RW,
            nullptr, 0, phxCpuEppSysctl, "I", "PhxGPU Zen4 CPPC Energy Performance Preference (0..255)");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_bl_level, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY,
            nullptr, 0, phxBlLevelSysctl, "I", "PhxGPU eDP backlight brightness (0..1024)");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_gfxclk, CTLTYPE_INT | CTLFLAG_RD,
            nullptr, 0, phxGfxclkSysctl, "I", "PhxGPU live Radeon 780M GFXCLK (MHz)");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_gfxclk_min, CTLTYPE_INT | CTLFLAG_RW,
            nullptr, 0, phxGfxMinSysctl, "I", "PhxGPU SMU SoftMinGfxclk (MHz)");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_gfxclk_max, CTLTYPE_INT | CTLFLAG_RW,
            nullptr, 0, phxGfxMaxSysctl, "I", "PhxGPU SMU SoftMaxGfxClk (MHz)");
SYSCTL_PROC(_debug, OID_AUTO, phxgpu_gfxclk_hardmin, CTLTYPE_INT | CTLFLAG_RW,
            nullptr, 0, phxGfxHardSysctl, "I", "PhxGPU SMU HardMinGfxClk (MHz)");

static IOPMPowerState gPhxPowerStates[2] = {
    { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { kIOPMPowerStateVersion1, kIOPMPowerOn | kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0 }
};

// Build GFX11 Clear State Buffer (CSB) directly from AMD's MIT clearstate_gfx11.h
static uint32_t buildGfx11Csb(uint32_t *buf, uint32_t maxDw) {
    uint32_t n = 0;
    auto push = [&](uint32_t v) { if (n < maxDw) buf[n++] = v; };

    push(phxhw::pkt3(phxhw::kPkt3PreambleCntl, 0));
    push(phxhw::kPreambleBeginClearState);
    push(phxhw::pkt3(phxhw::kPkt3ContextControl, 1));
    push(0x80000000u);
    push(0x80000000u);

    for (const cs_section_def *sect = gfx11_cs_data; sect->section != nullptr; ++sect) {
        if (sect->id != SECT_CONTEXT) continue;
        for (const cs_extent_def *ext = sect->section; ext->extent != nullptr; ++ext) {
            push(phxhw::pkt3(phxhw::kPkt3SetContextReg, ext->reg_count));
            push(ext->reg_index - phxhw::kPkt3SetContextRegStart);
            for (unsigned int i = 0; i < ext->reg_count; i++)
                push(ext->extent[i]);
        }
    }

    push(phxhw::pkt3(phxhw::kPkt3PreambleCntl, 0));
    push(phxhw::kPreambleEndClearState);
    push(phxhw::pkt3(phxhw::kPkt3ClearState, 0));
    push(0u);
    return n;
}

// ---- PhxGPUDevice -------------------------------------------------------------------------------

OSDefineMetaClassAndStructors(PhxGPUDevice, IOService)

uint32_t PhxGPUDevice::rdReg(uint32_t dwOff) const {
    if (!mmioVirt_) return 0xFFFFFFFFu;
    return *reinterpret_cast<const volatile uint32_t *>(mmioVirt_ + static_cast<size_t>(dwOff) * 4u);
}

void PhxGPUDevice::wrReg(uint32_t dwOff, uint32_t val) const {
    if (!mmioVirt_) return;
    *reinterpret_cast<volatile uint32_t *>(mmioVirt_ + static_cast<size_t>(dwOff) * 4u) = val;
}

void PhxGPUDevice::hdpFlush() const {
    wrReg(phxhw::kRegHdpMemCoherencyFlush, 0u);
    (void)rdReg(phxhw::kRegHdpMemCoherencyFlush);
}

void PhxGPUDevice::ringDoorbell(uint64_t byteOff, uint32_t val) const {
    if (!dbVirt_) return;
    __asm__ __volatile__("sfence" ::: "memory");
    *reinterpret_cast<volatile uint32_t *>(dbVirt_ + byteOff) = val;
    __asm__ __volatile__("sfence" ::: "memory");
}

uint32_t PhxGPUDevice::vramRd32(uint64_t byteOff) const {
    if (!fbVirt_ || byteOff + 4u > fbAperLen_) return 0;
    return *reinterpret_cast<const volatile uint32_t *>(fbVirt_ + byteOff);
}

void PhxGPUDevice::vramWr32(uint64_t byteOff, uint32_t val) const {
    if (!fbVirt_ || byteOff + 4u > fbAperLen_) return;
    *reinterpret_cast<volatile uint32_t *>(fbVirt_ + byteOff) = val;
}

void PhxGPUDevice::vramZero(uint64_t byteOff, uint32_t bytes) const {
    if (!fbVirt_ || byteOff + bytes > fbAperLen_) return;
    volatile uint32_t *p = reinterpret_cast<volatile uint32_t *>(fbVirt_ + byteOff);
    for (uint32_t i = 0; i < bytes / 4u; i++) p[i] = 0;
    __asm__ __volatile__("sfence" ::: "memory");
}

void PhxGPUDevice::vramCopy(uint64_t byteOff, const void *src, uint32_t bytes) const {
    if (!fbVirt_ || !src || byteOff + bytes > fbAperLen_) return;
    const uint32_t *s = static_cast<const uint32_t *>(src);
    volatile uint32_t *d = reinterpret_cast<volatile uint32_t *>(fbVirt_ + byteOff);
    for (uint32_t i = 0; i < bytes / 4u; i++) d[i] = s[i];
    __asm__ __volatile__("sfence" ::: "memory");
}

IODeviceMemory *PhxGPUDevice::fbApertureDescriptor() const {
    return pci_ ? pci_->getDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0) : nullptr;
}

bool PhxGPUDevice::start(IOService *provider) {
    if (!IOService::start(provider)) return false;

    pci_ = OSDynamicCast(IOPCIDevice, provider);
    if (!pci_) return false;

    pci_->setMemoryEnable(true);
    pci_->setBusMasterEnable(true);

    vendorId_ = pci_->configRead16(kIOPCIConfigVendorID);
    deviceId_ = pci_->configRead16(kIOPCIConfigDeviceID);
    revId_    = pci_->configRead8(kIOPCIConfigRevisionID);

    fbMap_   = pci_->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0, kIOMapWriteCombineCache);
    dbMap_   = pci_->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2, kIOMapInhibitCache);
    mmioMap_ = pci_->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress5, kIOMapInhibitCache);
    if (!fbMap_ || !dbMap_ || !mmioMap_) {
        IOLog("PhxGPU: failed to map PCI BAR0/BAR2/BAR5\n");
        stop(provider);
        return false;
    }

    fbVirt_    = reinterpret_cast<uint8_t *>(fbMap_->getVirtualAddress());
    dbVirt_    = reinterpret_cast<uint8_t *>(dbMap_->getVirtualAddress());
    mmioVirt_  = reinterpret_cast<uint8_t *>(mmioMap_->getVirtualAddress());
    fbPhys_    = static_cast<uint64_t>(fbMap_->getPhysicalAddress());
    fbAperLen_ = static_cast<uint64_t>(fbMap_->getLength());

    // Read FB MC base/top from MMHUB 3.0.1 (always powered at cold boot, unlike GC which is RLC power-gated)
    uint32_t fbLocBase = rdReg(phxhw::kRegMmmcVmFbLocBase) & 0xFFFFFFu;
    uint32_t fbLocTop  = rdReg(phxhw::kRegMmmcVmFbLocTop)  & 0xFFFFFFu;
    if (fbLocBase == 0 || fbLocBase == 0xFFFFFFu) {
        fbLocBase = rdReg(phxhw::kRegGcmcVmFbLocBase) & 0xFFFFFFu;
        fbLocTop  = rdReg(phxhw::kRegGcmcVmFbLocTop)  & 0xFFFFFFu;
    }
    fbMcBase_ = static_cast<uint64_t>(fbLocBase) << 24;
    fbSize_   = (fbLocTop >= fbLocBase) ? (static_cast<uint64_t>(fbLocTop - fbLocBase + 1u) << 24) : fbAperLen_;
    if (fbSize_ < fbAperLen_) fbSize_ = fbAperLen_;

    IOLog("PhxGPU: started PCI %04x:%04x rev=0x%02x fbPhys=0x%llx fbMc=0x%llx fbSize=%llu MiB aper=%llu MiB\n",
          vendorId_, deviceId_, revId_,
          (unsigned long long)fbPhys_, (unsigned long long)fbMcBase_,
          (unsigned long long)(fbSize_ >> 20), (unsigned long long)(fbAperLen_ >> 20));

    submitLock_ = IOLockAlloc();
    vramLock_   = IOLockAlloc();
    flipLock_   = IOLockAlloc();
    smuLock_    = IOLockAlloc();
    if (!submitLock_ || !vramLock_ || !flipLock_ || !smuLock_) {
        stop(provider);
        return false;
    }

    vmidPool_.reset();
    gPhxGpuInst = this;

    // Auto-detect GPU CU count & optional boot-arg overrides (universal across Phoenix / Hawk Point / Raphael)
    if (deviceId_ == 0x15BFu || deviceId_ == 0x1900u)      numCu_ = 12u; // Radeon 780M (12 CU / 6 WGP)
    else if (deviceId_ == 0x15C8u)                         numCu_ = 4u;  // Radeon 740M (4 CU / 2 WGP)
    else if (deviceId_ == 0x164Eu)                         numCu_ = 2u;  // Raphael iGPU (2 CU / 1 WGP)
    else                                                   numCu_ = 12u;

    int argVal = 0;
    if (PE_parse_boot_argn("phx_epp", &argVal, sizeof(argVal))) {
        if (argVal < 0) argVal = 0;
        if (argVal > 255) argVal = 255;
        gPhxCpuEpp = argVal;
    }
    if (PE_parse_boot_argn("phx_gfxmin", &argVal, sizeof(argVal))) {
        if (argVal >= 400 && argVal <= 2700) {
            gPhxGfxMin = argVal;
            acGfxMin_ = static_cast<uint32_t>(argVal);
        }
    }
    if (PE_parse_boot_argn("phx_edp120", &argVal, sizeof(argVal))) {
        bootEdp120Mode_ = (argVal != 0) ? 1 : 0;
    }

    configureCpuCppc(static_cast<uint8_t>(gPhxCpuEpp));
    probeDisplayHardware();
    initBacklight();

    sysctl_register_oid(&sysctl__debug_phxgpu_booted);
    sysctl_register_oid(&sysctl__debug_phxgpu_stage);
    sysctl_register_oid(&sysctl__debug_phxgpu_err);
    sysctl_register_oid(&sysctl__debug_phxgpu_err_val);
    sysctl_register_oid(&sysctl__debug_phxgpu_hangs);
    sysctl_register_oid(&sysctl__debug_phxgpu_edp_mhz);
    sysctl_register_oid(&sysctl__debug_phxgpu_edid_bytes);
    sysctl_register_oid(&sysctl__debug_phxgpu_vcn_ready);
    sysctl_register_oid(&sysctl__debug_phxgpu_flips);
    sysctl_register_oid(&sysctl__debug_phxgpu_dcn_gart);
    sysctl_register_oid(&sysctl__debug_phxgpu_bl_mode);
    sysctl_register_oid(&sysctl__debug_phxgpu_bl_raw);
    sysctl_register_oid(&sysctl__debug_phxgpu_bl_level);
    sysctl_register_oid(&sysctl__debug_phxgpu_gamma_rgb);
    sysctl_register_oid(&sysctl__debug_phxgpu_submits);
    sysctl_register_oid(&sysctl__debug_phxgpu_vmid_evicts);
    sysctl_register_oid(&sysctl__debug_phxgpu_tlb_flushes);
    sysctl_register_oid(&sysctl__debug_phxgpu_cpu_cppc);
    sysctl_register_oid(&sysctl__debug_phxgpu_cpu_cap1);
    sysctl_register_oid(&sysctl__debug_phxgpu_cpu_epp);
    sysctl_register_oid(&sysctl__debug_phxgpu_cursor_imgs);
    sysctl_register_oid(&sysctl__debug_phxgpu_cursor_moves);
    sysctl_register_oid(&sysctl__debug_phxgpu_cursor_mode);
    sysctl_register_oid(&sysctl__debug_phxgpu_cursor_swap);
    sysctl_register_oid(&sysctl__debug_phxgpu_gfxclk);
    sysctl_register_oid(&sysctl__debug_phxgpu_gfxclk_min);
    sysctl_register_oid(&sysctl__debug_phxgpu_gfxclk_max);
    sysctl_register_oid(&sysctl__debug_phxgpu_gfxclk_hardmin);

    // Expose accurate GPU name & 4 GB unified VRAM directly on PCI VGA@0 for About This Mac / System Information
    const char *modelStr = gpuModelName();
    pci_->setProperty("model", modelStr);
    pci_->setProperty("VRAM,totalMB", 4096ull, 32);
    const uint64_t memSz = 4096ull << 20;
    pci_->setProperty("ATY,memsize", const_cast<uint64_t *>(&memSz), sizeof(memSz));
    setProperty("model", modelStr);
    setProperty("VRAM,totalMB", 4096ull, 32);

    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, gPhxPowerStates, 2);

    // Launch pure in-kernel RDNA3 hardware bring-up thread (waits for root FS & firmware blobs)
    bringupCall_ = thread_call_allocate(bringupThreadEntry, this);
    if (bringupCall_)
        thread_call_enter(bringupCall_);

    setProperty("PhxGPUVendorID", vendorId_, 32);
    setProperty("PhxGPUDeviceID", deviceId_, 32);
    setProperty("PhxGPUABIVersion", PHX_GPU_ABI_VERSION, 32);
    registerService();
    return true;
}

void PhxGPUDevice::stop(IOService *provider) {
    stopping_ = true;
    if (bringupCall_) {
        thread_call_cancel_wait(bringupCall_);
        thread_call_free(bringupCall_);
        bringupCall_ = nullptr;
    }

    sysctl_unregister_oid(&sysctl__debug_phxgpu_booted);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_stage);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_err);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_err_val);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_hangs);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_edp_mhz);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_edid_bytes);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_vcn_ready);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_flips);
    if (gPhxGpuInst == this) gPhxGpuInst = nullptr;
    sysctl_unregister_oid(&sysctl__debug_phxgpu_gfxclk_hardmin);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_gfxclk_max);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_gfxclk_min);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_gfxclk);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cursor_swap);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cursor_mode);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cursor_moves);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cursor_imgs);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cpu_epp);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cpu_cap1);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_cpu_cppc);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_tlb_flushes);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_vmid_evicts);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_submits);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_gamma_rgb);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_bl_level);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_bl_raw);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_bl_mode);
    sysctl_unregister_oid(&sysctl__debug_phxgpu_dcn_gart);

    PMstop();
    fwCache_.releaseAll();

    if (smuLock_)    { IOLockFree(smuLock_);    smuLock_    = nullptr; }
    if (flipLock_)   { IOLockFree(flipLock_);   flipLock_   = nullptr; }
    if (vramLock_)   { IOLockFree(vramLock_);   vramLock_   = nullptr; }
    if (submitLock_) { IOLockFree(submitLock_); submitLock_ = nullptr; }

    if (mmioMap_) { mmioMap_->release(); mmioMap_ = nullptr; mmioVirt_ = nullptr; }
    if (dbMap_)   { dbMap_->release();   dbMap_   = nullptr; dbVirt_   = nullptr; }
    if (fbMap_)   { fbMap_->release();   fbMap_   = nullptr; fbVirt_   = nullptr; }
    pci_ = nullptr;

    IOService::stop(provider);
}

IOReturn PhxGPUDevice::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    const unsigned long prev = powerState_;
    powerState_ = powerStateOrdinal;
    if (powerStateOrdinal == 0) {
        IOLog("PhxGPU: entering sleep (powerState=0)\n");
        if (curLoaded_) (void)setCursorState(curX_, curY_, false);
        hwBooted_ = false;
        gPhxBooted = 0;
        for (uint32_t i = 0; i < PHX_RING_COUNT; i++) rings_[i].ready = false;
        vmidPool_.reset();
    } else if (prev == 0 && powerStateOrdinal == 1 && fwCache_.isLoaded()) {
        IOLog("PhxGPU: waking from sleep — running atomic in-kernel RDNA3 restore\n");
        if (pci_) {
            pci_->setMemoryEnable(true);
            pci_->setBusMasterEnable(true);
        }
        if (bringupAll(true)) {
            hwBooted_ = true;
            gPhxBooted = 2;
        }
    }
    return kIOPMAckImplied;
}

IOReturn PhxGPUDevice::newUserClientForProvider(IOService *attachProvider, task_t owningTask,
                                                void *securityID, UInt32 type,
                                                OSDictionary *properties, IOUserClient **handler) {
    PhxGPUUserClient *uc = OSTypeAlloc(PhxGPUUserClient);
    if (!uc) return kIOReturnNoMemory;
    uc->setGpuDevice(this);
    if (!uc->initWithTask(owningTask, securityID, type, properties) ||
        !uc->attach(attachProvider) ||
        !uc->start(attachProvider)) {
        uc->release();
        return kIOReturnError;
    }
    *handler = uc;
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::newUserClient(task_t owningTask, void *securityID, UInt32 type,
                                     OSDictionary *properties, IOUserClient **handler) {
    return newUserClientForProvider(this, owningTask, securityID, type, properties, handler);
}

IOReturn PhxGPUDevice::callPlatformFunction(const OSSymbol *functionName, bool waitForFunction,
                                            void *param1, void *param2, void *param3, void *param4) {
    if (functionName) {
        if (functionName->isEqualTo("PhxGetFbInfo")) {
            if (param1) *static_cast<uint64_t *>(param1) = fbMcBase_;
            if (param2) *static_cast<IODeviceMemory **>(param2) = fbApertureDescriptor();
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxZeroScanout")) {
            const uint64_t off   = param1 ? *static_cast<const uint64_t *>(param1) : 0ull;
            const uint32_t bytes = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param2));
            vramZero(off, bytes);
            hdpFlush();
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxFlipPrimary")) {
            const uint64_t mcAddr = param1 ? *static_cast<const uint64_t *>(param1) : 0ull;
            const uint32_t pitch  = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param2));
            const uint32_t dims   = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param3));
            uint64_t *frameOut    = static_cast<uint64_t *>(param4);
            return flipPrimarySurface(mcAddr, pitch, dims & 0xFFFFu, dims >> 16, false, frameOut, 8u);
        }
        if (functionName->isEqualTo("PhxFlipPrimaryEx")) {
            struct FlipExReq {
                uint64_t  mcAddr;
                uint32_t  pitchPixels;
                uint32_t  width;
                uint32_t  height;
                uint32_t  dcnPixFmt;
                uint32_t  waitVsync;
                uint64_t *frameOut;
            };
            FlipExReq *req = static_cast<FlipExReq *>(param1);
            if (!req) return kIOReturnBadArgument;
            return flipPrimarySurface(req->mcAddr, req->pitchPixels, req->width, req->height,
                                      req->waitVsync != 0, req->frameOut, req->dcnPixFmt);
        }
        if (functionName->isEqualTo("PhxMapScanoutSlot")) {
            struct MapSlotReq {
                uint32_t        slot;
                uint32_t        reserved;
                const uint64_t *physPages;
                uint64_t        numPages;
                uint64_t       *gartVaOut;
            };
            MapSlotReq *req = static_cast<MapSlotReq *>(param1);
            if (!req || !req->physPages || !req->gartVaOut) return kIOReturnBadArgument;
            return mapGartScanoutSlot(req->slot, req->physPages, req->numPages, req->gartVaOut);
        }
        if (functionName->isEqualTo("PhxGetBrightness")) {
            if (param1) *static_cast<uint32_t *>(param1) = blLevel_;
            if (param2) *static_cast<uint32_t *>(param2) = blMode_;
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxSetBrightness")) {
            const uint32_t level = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param1));
            return setBrightness(level);
        }
        if (functionName->isEqualTo("PhxSetGammaMatrix")) {
            const uint16_t r = static_cast<uint16_t>(reinterpret_cast<uintptr_t>(param1));
            const uint16_t g = static_cast<uint16_t>(reinterpret_cast<uintptr_t>(param2));
            const uint16_t b = static_cast<uint16_t>(reinterpret_cast<uintptr_t>(param3));
            return setGammaMatrix(r, g, b);
        }
        if (functionName->isEqualTo("PhxSetCursorImage")) {
            struct CursorImgReq {
                const uint32_t *pixels;
                uint32_t        width;
                uint32_t        height;
                uint32_t        stridePx;
                uint32_t        premultiplied;
            };
            CursorImgReq *req = static_cast<CursorImgReq *>(param1);
            if (!req || !req->pixels) return kIOReturnBadArgument;
            return setCursorImage(req->pixels, req->width, req->height, req->stridePx, req->premultiplied != 0);
        }
        if (functionName->isEqualTo("PhxSetCursorState")) {
            const int32_t x = static_cast<int32_t>(reinterpret_cast<intptr_t>(param1));
            const int32_t y = static_cast<int32_t>(reinterpret_cast<intptr_t>(param2));
            const bool vis  = (reinterpret_cast<uintptr_t>(param3) != 0);
            return setCursorState(x, y, vis);
        }
        if (functionName->isEqualTo("PhxGetDisplayInfo")) {
            PhxDisplayInfoOut *out = static_cast<PhxDisplayInfoOut *>(param1);
            if (!out) return kIOReturnBadArgument;
            getDisplayInfo(*out);
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxSetDisplayPower")) {
            const bool on = (reinterpret_cast<uintptr_t>(param1) != 0);
            setDisplayPower(on);
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxSetPowerSource")) {
            const bool onAc = (reinterpret_cast<uintptr_t>(param1) != 0);
            setPowerSource(onAc);
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxGetPerfStats")) {
            PhxPerfStatsOut *out = static_cast<PhxPerfStatsOut *>(param1);
            if (!out) return kIOReturnBadArgument;
            getPerfStats(*out);
            return kIOReturnSuccess;
        }
        if (functionName->isEqualTo("PhxReadOtgPhase")) {
            PhxOtgPhaseOut *out = static_cast<PhxOtgPhaseOut *>(param1);
            if (!out) return kIOReturnBadArgument;
            return readOtgPhase(*out) ? kIOReturnSuccess : kIOReturnNotReady;
        }
        if (functionName->isEqualTo("PhxOpenClient")) {
            struct OpenReq {
                IOService    *attachProvider;
                task_t        owningTask;
                void         *securityID;
                UInt32        type;
                OSDictionary *properties;
                IOUserClient **handler;
            };
            OpenReq *req = static_cast<OpenReq *>(param1);
            if (!req || !req->attachProvider || !req->handler) return kIOReturnBadArgument;
            return newUserClientForProvider(req->attachProvider, req->owningTask, req->securityID,
                                            req->type, req->properties, req->handler);
        }
    }
    return IOService::callPlatformFunction(functionName, waitForFunction, param1, param2, param3, param4);
}

// ---- PSP 13.0.4 & SMU 13.0.4 --------------------------------------------------------------------

IOReturn PhxGPUDevice::pspDestroyRing() {
    wrReg(phxhw::kRegMp0C2p64, GFX_CTRL_CMD_ID_DESTROY_RINGS);
    IOSleep(20);
    for (int i = 0; i < 200; i++) {
        if (rdReg(phxhw::kRegMp0C2p64) & GFX_FLAG_RESPONSE)
            return kIOReturnSuccess;
        IOSleep(5);
    }
    return kIOReturnTimeout;
}

IOReturn PhxGPUDevice::pspCreateRing(uint64_t ringVramOff) {
    vramZero(ringVramOff, 4096u);
    vramZero(phxhw::kVramPspCmdOff, 4096u);
    vramZero(phxhw::kVramPspFenceOff, 4096u);
    hdpFlush();

    for (int i = 0; i < 400; i++) {
        if (rdReg(phxhw::kRegMp0C2p64) & GFX_FLAG_RESPONSE) break;
        IOSleep(5);
    }
    const uint64_t ringMc = fbMcBase_ + ringVramOff;
    wrReg(phxhw::kRegMp0C2p69, static_cast<uint32_t>(ringMc));
    wrReg(phxhw::kRegMp0C2p70, static_cast<uint32_t>(ringMc >> 32));
    wrReg(phxhw::kRegMp0C2p71, 4096u);
    wrReg(phxhw::kRegMp0C2p64, GFX_CTRL_CMD_ID_INIT_GPCOM_RING);
    IOSleep(20);

    for (int i = 0; i < 400; i++) {
        const uint32_t v = rdReg(phxhw::kRegMp0C2p64);
        if (v & GFX_FLAG_RESPONSE) {
            pspRingWptr_ = 0;
            pspFenceSeq_ = 0;
            return kIOReturnSuccess;
        }
        IOSleep(5);
    }
    return kIOReturnTimeout;
}

IOReturn PhxGPUDevice::pspStageFirmware(uint32_t fwBufOff, const void *data, uint32_t len) {
    if (!data || !len || static_cast<uint64_t>(fwBufOff) + len > phxhw::kVramFwBufSize)
        return kIOReturnBadArgument;
    const uint32_t aligned = (len + 3u) & ~3u;
    vramCopy(phxhw::kVramFwBufOff + fwBufOff, data, aligned);
    hdpFlush();
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::pspSubmitRaw(uint32_t cmdId, const uint32_t payload[6], uint64_t out[4]) {
    if (out) bzero(out, 4 * sizeof(uint64_t));

    uint8_t cmdBuf[1024];
    bzero(cmdBuf, sizeof(cmdBuf));
    auto put32 = [&](uint32_t byteOff, uint32_t val) {
        memcpy(cmdBuf + byteOff, &val, 4);
    };
    put32(0,  1024u); // buf_size
    put32(4,  1u);    // buf_version (PSP_GFX_CMD_BUF_VERSION)
    put32(8,  cmdId);
    if (payload) {
        for (uint32_t i = 0; i < 6; i++)
            put32(28u + i * 4u, payload[i]);
    }

    vramCopy(phxhw::kVramPspCmdOff, cmdBuf, sizeof(cmdBuf));
    const uint32_t fenceVal = ++pspFenceSeq_;
    vramWr32(phxhw::kVramPspFenceOff, 0u);

    psp_gfx_rb_frame frame;
    bzero(&frame, sizeof(frame));
    const uint64_t cmdMc   = fbMcBase_ + phxhw::kVramPspCmdOff;
    const uint64_t fenceMc = fbMcBase_ + phxhw::kVramPspFenceOff;
    frame.cmd_buf_addr_lo = static_cast<uint32_t>(cmdMc);
    frame.cmd_buf_addr_hi = static_cast<uint32_t>(cmdMc >> 32);
    frame.cmd_buf_size    = 1024u;
    frame.fence_addr_lo   = static_cast<uint32_t>(fenceMc);
    frame.fence_addr_hi   = static_cast<uint32_t>(fenceMc >> 32);
    frame.fence_value     = fenceVal;

    const uint32_t curWptr = rdReg(phxhw::kRegMp0C2p67) & 0x3FFu;
    vramCopy(phxhw::kVramPspRingOff + static_cast<uint64_t>(curWptr) * 4u, &frame, sizeof(frame));
    hdpFlush();

    pspRingWptr_ = (curWptr + 16u) & 0x3FFu; // 64 bytes = 16 dwords
    wrReg(phxhw::kRegMp0C2p67, pspRingWptr_);

    bool done = false;
    for (int i = 0; i < 600; i++) {
        if (vramRd32(phxhw::kVramPspFenceOff) == fenceVal) {
            done = true;
            break;
        }
        IOSleep(5);
    }
    if (!done) return kIOReturnTimeout;

    if (out) {
        out[0] = vramRd32(phxhw::kVramPspCmdOff + 864u + 0u);  // resp.status
        out[1] = vramRd32(phxhw::kVramPspCmdOff + 864u + 4u);  // resp.session_id
        out[2] = vramRd32(phxhw::kVramPspCmdOff + 864u + 8u);  // resp.fw_addr_lo
        out[3] = vramRd32(phxhw::kVramPspCmdOff + 864u + 12u); // resp.fw_addr_hi
    }
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::pspLoadIpFw(uint32_t fwType, uint32_t fwBufOff, uint32_t len, uint64_t out[4]) {
    const uint64_t fwMc = fbMcBase_ + phxhw::kVramFwBufOff + fwBufOff;
    uint32_t w[6] = {
        static_cast<uint32_t>(fwMc),
        static_cast<uint32_t>(fwMc >> 32),
        len,
        fwType,
        0, 0
    };
    return pspSubmitRaw(GFX_CMD_ID_LOAD_IP_FW, w, out);
}

IOReturn PhxGPUDevice::pspAutoloadRlc(uint64_t out[4]) {
    const uint32_t zero[6] = {};
    return pspSubmitRaw(GFX_CMD_ID_AUTOLOAD_RLC, zero, out);
}

IOReturn PhxGPUDevice::smuSend(uint32_t msg, uint32_t arg, uint32_t *respOut, uint32_t *argOut) {
    if (smuLock_) IOLockLock(smuLock_);
    if (smuPrimed_) {
        for (int i = 0; i < 100000; i++) {
            if (rdReg(phxhw::kRegSmuResp) != 0) break;
            IODelay(10);
        }
    }
    wrReg(phxhw::kRegSmuResp, 0u);
    wrReg(phxhw::kRegSmuArg, arg);
    wrReg(phxhw::kRegSmuMsg, msg);
    smuPrimed_ = true;

    uint32_t resp = 0;
    for (int i = 0; i < 200000; i++) {
        resp = rdReg(phxhw::kRegSmuResp);
        if (resp != 0) break;
        IODelay(10);
    }
    const uint32_t outArg = rdReg(phxhw::kRegSmuArg);
    if (smuLock_) IOLockUnlock(smuLock_);
    if (respOut) *respOut = resp;
    if (argOut)  *argOut  = outArg;
    return (resp != 0) ? kIOReturnSuccess : kIOReturnTimeout;
}

uint32_t PhxGPUDevice::queryGfxclkMhz() {
    if (!mmioVirt_ || !hwBooted_) return static_cast<uint32_t>(gPhxGfxclk);
    uint32_t resp = 0, mhz = 0;
    if (smuSend(phxhw::kPpsmcGetGfxclkFreq, 0u, &resp, &mhz) == kIOReturnSuccess && resp == 1u) {
        gPhxGfxclk = static_cast<int>(mhz);
        return mhz;
    }
    return static_cast<uint32_t>(gPhxGfxclk);
}

IOReturn PhxGPUDevice::setGfxclkMinMhz(uint32_t mhz) {
    if (!mmioVirt_) return kIOReturnNotReady;
    uint32_t resp = 0, out = 0;
    IOReturn r = smuSend(phxhw::kPpsmcSetSoftMinGfxclk, mhz, &resp, &out);
    if (r == kIOReturnSuccess && resp == 1u) {
        gPhxGfxMin = static_cast<int>(mhz);
        if (hwBooted_) (void)queryGfxclkMhz();
        return kIOReturnSuccess;
    }
    return kIOReturnError;
}

IOReturn PhxGPUDevice::setGfxclkMaxMhz(uint32_t mhz) {
    if (!mmioVirt_) return kIOReturnNotReady;
    uint32_t resp = 0, out = 0;
    IOReturn r = smuSend(phxhw::kPpsmcSetSoftMaxGfxClk, mhz, &resp, &out);
    if (r == kIOReturnSuccess && resp == 1u) {
        gPhxGfxMax = static_cast<int>(mhz);
        if (hwBooted_) (void)queryGfxclkMhz();
        return kIOReturnSuccess;
    }
    return kIOReturnError;
}

IOReturn PhxGPUDevice::setGfxclkHardMinMhz(uint32_t mhz) {
    if (!mmioVirt_) return kIOReturnNotReady;
    uint32_t resp = 0, out = 0;
    IOReturn r = smuSend(phxhw::kPpsmcSetHardMinGfxClk, mhz, &resp, &out);
    if (r == kIOReturnSuccess && resp == 1u) {
        gPhxGfxHard = static_cast<int>(mhz);
        if (hwBooted_) (void)queryGfxclkMhz();
        return kIOReturnSuccess;
    }
    return kIOReturnError;
}

void PhxGPUDevice::configureGfxClocks() {
    if (!mmioVirt_) return;
    uint32_t resp = 0, bootMhz = 0, afterMhz = 0;
    (void)smuSend(phxhw::kPpsmcGetGfxclkFreq, 0u, &resp, &bootMhz);
    // Keep GFX awake (avoid GFXOFF re-entry micro-stutter on 120Hz desktop) and unlock full 2700 MHz DPM range
    uint32_t rDis = 0, rMax = 0, rMin = 0, dummy = 0;
    (void)smuSend(phxhw::kPpsmcDisallowGfxOff, 0u, &rDis, &dummy);
    (void)smuSend(phxhw::kPpsmcSetSoftMaxGfxClk, static_cast<uint32_t>(gPhxGfxMax), &rMax, &dummy);
    (void)smuSend(phxhw::kPpsmcSetSoftMinGfxclk, static_cast<uint32_t>(gPhxGfxMin), &rMin, &dummy);
    IOSleep(10);
    (void)smuSend(phxhw::kPpsmcGetGfxclkFreq, 0u, &resp, &afterMhz);
    gPhxGfxclk = static_cast<int>(afterMhz ? afterMhz : bootMhz);
    IOLog("PhxGPU: SMU GFXCLK boot=%uMHz -> active=%uMHz (disallowGfxOff=0x%x setMax(%d)=0x%x setMin(%d)=0x%x)\n",
          bootMhz, afterMhz, rDis, gPhxGfxMax, rMax, gPhxGfxMin, rMin);
}

// ---- GPUVM Hardware Context & TLB Control -------------------------------------------------------

void PhxGPUDevice::programVmidContext(uint32_t vmid, uint64_t pdb2Phys) {
    if (vmid < 1u || vmid >= 16u) return;
    const uint64_t baseVal = (pdb2Phys & 0x0000FFFFFFFFF000ull) | phxhw::kPdeValidSys;
    // 4-level GFX11 page table (PAGE_TABLE_DEPTH=3, ENABLE_CONTEXT=1, RETRY=0 / noretry=1,
    // all *_PROTECTION_FAULT_ENABLE_DEFAULT=1 -> 0x00555407; no IH fault interrupt flood).
    // 1. GCVM 11.0.1 (Compute & GFX rings)
    wrReg(phxhw::kRegGcvmCtx0Cntl + vmid, 0x00555407u);
    wrReg(phxhw::kRegGcvmCtx0PtStartLo + 2u * vmid, 0u);
    wrReg(phxhw::kRegGcvmCtx0PtStartHi + 2u * vmid, 0u);
    wrReg(phxhw::kRegGcvmCtx0PtEndLo   + 2u * vmid, 0xFFFFFFFFu);
    wrReg(phxhw::kRegGcvmCtx0PtEndHi   + 2u * vmid, 0x0000000Fu);
    wrReg(phxhw::kRegGcvmCtx0PtBaseLo  + 2u * vmid, static_cast<uint32_t>(baseVal));
    wrReg(phxhw::kRegGcvmCtx0PtBaseHi  + 2u * vmid, static_cast<uint32_t>(baseVal >> 32));
    // 2. MMHUB 3.0.1 (VCN 4.0.2 unified queue — shares identical 4-level page tables!)
    wrReg(phxhw::kRegMmvmCtx0Cntl + vmid, 0x00555407u);
    wrReg(phxhw::kRegMmvmCtx0PtStartLo + 2u * vmid, 0u);
    wrReg(phxhw::kRegMmvmCtx0PtStartHi + 2u * vmid, 0u);
    wrReg(phxhw::kRegMmvmCtx0PtEndLo   + 2u * vmid, 0xFFFFFFFFu);
    wrReg(phxhw::kRegMmvmCtx0PtEndHi   + 2u * vmid, 0x0000000Fu);
    wrReg(phxhw::kRegMmvmCtx0PtBaseLo  + 2u * vmid, static_cast<uint32_t>(baseVal));
    wrReg(phxhw::kRegMmvmCtx0PtBaseHi  + 2u * vmid, static_cast<uint32_t>(baseVal >> 32));
}

void PhxGPUDevice::noteVmidEvict() {
    OSIncrementAtomic(&gPhxVmidEvicts);
}

void PhxGPUDevice::flushVmidTlb(uint32_t vmid) {
    if (vmid >= 16u) return;
    OSIncrementAtomic(&gPhxTlbFlushes);
    // GFX11 GCVM_INVALIDATE_ENG17_REQ:
    // [15:0]=PER_VMID_INVALIDATE_REQ, [18:16]=FLUSH_TYPE(0=all),
    // [23:19]=L2_PTES(19)|PDE0(20)|PDE1(21)|PDE2(22)|L1_PTES(23) == 0x00F80000
    const uint32_t mask = (1u << vmid);
    const uint32_t req = mask | 0x00F80000u;
    wrReg(phxhw::kRegGcvmInvEng17Req, req);
    for (int i = 0; i < 2000; i++) {
        if ((rdReg(phxhw::kRegGcvmInvEng17Ack) & mask) == mask)
            return;
        IODelay(5);
    }
}

void PhxGPUDevice::flushMmhubTlb(uint32_t vmid) {
    if (vmid >= 16u || !mmioVirt_) return;
    hdpFlush();
    const uint32_t mask = (1u << vmid);
    const uint32_t req = mask | 0x00F80000u;
    wrReg(phxhw::kRegMmvmInvEng17Req, req);
    for (int i = 0; i < 2000; i++) {
        if ((rdReg(phxhw::kRegMmvmInvEng17Ack) & mask) == mask)
            break;
        IODelay(2);
    }
    // MMHUB private L2 cache invalidation (gmc_v11_0_flush_gpu_tlb)
    const uint32_t cid2 = rdReg(phxhw::kRegMmvmL2BankSelCid2);
    wrReg(phxhw::kRegMmvmL2BankSelCid2, cid2 | (1u << 25));
    (void)rdReg(phxhw::kRegMmvmL2BankSelCid2);
}

void PhxGPUDevice::drainRingsFor(uint32_t ringId) {
    // GFX/Compute share GCVM; VCN runs independently on MMHUB. Never let a VCN timeout stall GFX/WindowServer.
    if (ringId == PHX_RING_VCN) {
        if (rings_[PHX_RING_VCN].ready && rings_[PHX_RING_VCN].lastSeq != 0 &&
            queryFence(PHX_RING_VCN) < rings_[PHX_RING_VCN].lastSeq) {
            uint64_t done = 0; uint32_t us = 0; bool to = false;
            waitFence(PHX_RING_VCN, rings_[PHX_RING_VCN].lastSeq, 500000u, done, us, to);
        }
        return;
    }
    for (uint32_t r = 0; r < PHX_RING_COUNT; r++) {
        if (r == PHX_RING_VCN) continue;
        if (!rings_[r].ready || rings_[r].lastSeq == 0) continue;
        uint64_t done = 0; uint32_t us = 0; bool to = false;
        waitFence(r, rings_[r].lastSeq, 500000u, done, us, to);
    }
}

void PhxGPUDevice::drainAllRings() {
    drainRingsFor(PHX_RING_GFX);
}

void PhxGPUDevice::detachVmSpace(PhxGpuVmSpace *vm) {
    IOLockLock(submitLock_);
    for (uint32_t r = 0; r < PHX_RING_COUNT; r++)
        if (rings_[r].lastVm == vm) rings_[r].lastVm = nullptr;
    vmidPool_.detachSpace(vm);
    IOLockUnlock(submitLock_);
}

// ---- VRAM Pool Allocator ------------------------------------------------------------------------

bool PhxGPUDevice::allocVramBlock(uint64_t size, uint64_t align, uint64_t &vramOffOut) {
    if (align < 4096ull) align = 4096ull;
    const uint64_t sz = (size + 4095ull) & ~4095ull;
    IOLockLock(vramLock_);
    // First-fit reuse of freed blocks
    for (uint32_t i = 0; i < kMaxVramBlocks; i++) {
        if (!vramBlocks_[i].used && vramBlocks_[i].size >= sz && (vramBlocks_[i].off % align) == 0) {
            vramBlocks_[i].used = true;
            vramOffOut = vramBlocks_[i].off;
            IOLockUnlock(vramLock_);
            return true;
        }
    }
    uint64_t off = (vramCursor_ + align - 1ull) & ~(align - 1ull);
    if (off + sz > phxhw::kVramUserPoolEnd) {
        IOLockUnlock(vramLock_);
        return false;
    }
    for (uint32_t i = 0; i < kMaxVramBlocks; i++) {
        if (vramBlocks_[i].size == 0) {
            vramBlocks_[i] = { off, sz, true };
            vramCursor_ = off + sz;
            vramOffOut = off;
            IOLockUnlock(vramLock_);
            return true;
        }
    }
    IOLockUnlock(vramLock_);
    return false;
}

void PhxGPUDevice::freeVramBlock(uint64_t vramOff, uint64_t size) {
    IOLockLock(vramLock_);
    for (uint32_t i = 0; i < kMaxVramBlocks; i++) {
        if (vramBlocks_[i].used && vramBlocks_[i].off == vramOff) {
            vramBlocks_[i].used = false;
            break;
        }
    }
    IOLockUnlock(vramLock_);
}

// ---- Ring Adoption, Submission & Low-Latency Fence Wait -----------------------------------------

void PhxGPUDevice::adoptHwRing(uint32_t ringId, uint64_t ringOff, uint32_t ringDw,
                               uint64_t wbOff, uint64_t fenceOff, uint64_t dbByteOff, uint32_t initWptr) {
    if (ringId >= PHX_RING_COUNT) return;
    PhxHwRing &r = rings_[ringId];
    r.ringVramOff     = ringOff;
    r.ringDw          = ringDw;
    r.wbVramOff       = wbOff;
    r.fenceVramOff    = fenceOff;
    r.doorbellByteOff = dbByteOff;
    r.wptr            = initWptr & (ringDw - 1u);
    r.lastSeq         = 0;
    vramWr32(fenceOff,     0u);
    vramWr32(fenceOff + 4, 0u);
    hdpFlush();
    r.ready           = true;
}

uint64_t PhxGPUDevice::queryFence(uint32_t ringId) const {
    if (ringId >= PHX_RING_COUNT || !rings_[ringId].ready) return 0;
    const uint64_t off = rings_[ringId].fenceVramOff;
    if (ringId == PHX_RING_VCN)
        return static_cast<uint64_t>(vramRd32(off));
    const uint32_t lo = vramRd32(off);
    const uint32_t hi = vramRd32(off + 4u);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

IOReturn PhxGPUDevice::submitIbs(PhxGpuVmSpace *vm, uint32_t ringId, const PhxIbDesc *ibs,
                                 uint32_t numIbs, uint64_t &seqOut, uint32_t &vmidOut) {
    if (!hwBooted_ || ringId >= PHX_RING_COUNT || !rings_[ringId].ready || !ibs || !numIbs || numIbs > PHX_MAX_SUBMIT_IBS)
        return kIOReturnBadArgument;

    IOLockLock(submitLock_);
    bool needsFlush = false;
    const uint32_t vmid = vmidPool_.bindSpace(this, vm, ringId, needsFlush);
    (void)needsFlush;
    PhxHwRing &r = rings_[ringId];
    r.lastVmid = vmid;
    r.lastVm   = vm;
    const uint32_t mask = r.ringDw - 1u;
    const uint64_t seq = ++r.lastSeq;
    vmidPool_.recordSubmit(vmid, ringId, seq);
    OSIncrementAtomic(&gPhxSubmits);

    auto push = [&](uint32_t v) {
        vramWr32(r.ringVramOff + static_cast<uint64_t>(r.wptr & mask) * 4u, v);
        r.wptr = (r.wptr + 1u) & mask;
    };

    if (ringId == PHX_RING_COMPUTE || ringId == PHX_RING_GFX) {
        const uint32_t ibValidBit = (ringId == PHX_RING_COMPUTE) ? (1u << 23) : 0u; // INDIRECT_BUFFER_VALID on MEC
        for (uint32_t i = 0; i < numIbs; i++) {
            // PM4 Type-3 INDIRECT_BUFFER with explicit VMID in bits [27:24]
            push(phxhw::pkt3(phxhw::kPkt3IndirectBuffer, 2u));
            push(static_cast<uint32_t>(ibs[i].gpu_va) & ~3u);
            push(static_cast<uint32_t>(ibs[i].gpu_va >> 32));
            push(ibValidBit | (ibs[i].ndw & 0x000FFFFFu) | ((vmid & 0xFu) << 24));
        }

        // PM4 Type-3 RELEASE_MEM (GFX11 nvd.h exact bit positions):
        // EVENT_TYPE=20 (CACHE_FLUSH_AND_INV_TS_EVENT), EVENT_INDEX=5 (EOP),
        // GCR_GLM_WB(1<<12) | GCR_GLM_INV(1<<13) | GCR_GL2_WB(1<<21) | GCR_SEQ(1<<22) | CACHE_POLICY(3<<25)
        const uint64_t fenceMc = fbMcBase_ + r.fenceVramOff;
        const uint32_t dw1 = 20u | (5u << 8) | (1u << 12) | (1u << 13) | (1u << 21) | (1u << 22) | (3u << 25);
        // DST_SEL=0 (MC), INT_SEL=0 (NONE), DATA_SEL=2 (64-bit immediate)
        const uint32_t dw2 = (2u << 29);
        push(phxhw::pkt3(phxhw::kPkt3ReleaseMem, 6u));
        push(dw1);
        push(dw2);
        push(static_cast<uint32_t>(fenceMc) & ~7u);
        push(static_cast<uint32_t>(fenceMc >> 32));
        push(static_cast<uint32_t>(seq));
        push(static_cast<uint32_t>(seq >> 32));
        push(0u); // int_ctxid (required 7th payload dword on GFX9+/GFX11)

        // GFX11 requires 8-dw alignment on GFX ring
        if (ringId == PHX_RING_GFX) {
            while (r.wptr & 7u) push(phxhw::kPkt3NopPad);
        }

        vramWr32(r.wbVramOff + 16u, r.wptr);
        vramWr32(r.wbVramOff + 20u, 0u);
        __asm__ __volatile__("sfence" ::: "memory");
        hdpFlush();
        ringDoorbell(r.doorbellByteOff, r.wptr);
    } else if (ringId == PHX_RING_VCN) {
        flushMmhubTlb(vmid);
        const uint64_t fenceMc = fbMcBase_ + r.fenceVramOff;
        for (uint32_t i = 0; i < numIbs; i++) {
            push(2u); // VCN_ENC_CMD_IB
            push(vmid);
            push(static_cast<uint32_t>(ibs[i].gpu_va));
            push(static_cast<uint32_t>(ibs[i].gpu_va >> 32));
            push(ibs[i].ndw);
        }
        push(3u); // VCN_ENC_CMD_FENCE
        push(static_cast<uint32_t>(fenceMc));
        push(static_cast<uint32_t>(fenceMc >> 32));
        push(static_cast<uint32_t>(seq));
        push(1u);
        while (r.wptr & 0x3Fu) push(0u);
        __asm__ __volatile__("sfence" ::: "memory");
        hdpFlush();
        ringDoorbell(r.doorbellByteOff, r.wptr);
        wrReg(phxhw::kVcnBase + 0x00ADu, r.wptr);
    }

    seqOut  = seq;
    vmidOut = vmid;
    IOLockUnlock(submitLock_);
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::waitFence(uint32_t ringId, uint64_t seq, uint32_t timeoutUs,
                                 uint64_t &completedOut, uint32_t &elapsedUsOut, bool &timedOut) {
    if (ringId >= PHX_RING_COUNT || !rings_[ringId].ready)
        return kIOReturnNotReady;
    if (timeoutUs == 0) timeoutUs = 2000000u; // 2s default guard
    if (timeoutUs > 10000000u) timeoutUs = 10000000u;

    const uint64_t t0 = mach_absolute_time();
    uint64_t nowNs = 0;
    uint64_t cur = queryFence(ringId);
    timedOut = false;

    while (cur < seq) {
        absolutetime_to_nanoseconds(mach_absolute_time() - t0, &nowNs);
        const uint64_t us = nowNs / 1000ull;
        if (us >= timeoutUs) {
            timedOut = true;
            OSIncrementAtomic(&gPhxHangs);
            const uint32_t fstat = rdReg(phxhw::kRegGcvmFaultStatus);
            const uint64_t faddr = (static_cast<uint64_t>(rdReg(phxhw::kRegGcvmFaultAddrHi)) << 32) |
                                   rdReg(phxhw::kRegGcvmFaultAddrLo);
            // Clear fault latch so subsequent faults report fresh status
            wrReg(phxhw::kRegGcvmFaultCntl, rdReg(phxhw::kRegGcvmFaultCntl) | 1u);
            const uint32_t vmid = rings_[ringId].lastVmid;
            const uint32_t ctxCntl = vmid ? rdReg(phxhw::kRegGcvmCtx0Cntl + vmid) : 0;
            const uint32_t ptLo    = vmid ? rdReg(phxhw::kRegGcvmCtx0PtBaseLo + 2u * vmid) : 0;
            const uint32_t ptHi    = vmid ? rdReg(phxhw::kRegGcvmCtx0PtBaseHi + 2u * vmid) : 0;
            uint64_t walk[4] = {};
            if (rings_[ringId].lastVm)
                rings_[ringId].lastVm->debugWalk(faddr << 12, walk);
            const uint32_t rptr = (ringId == PHX_RING_VCN)
                                      ? rdReg(phxhw::kVcnBase + 0x00ACu)
                                      : vramRd32(rings_[ringId].wbVramOff);
            const uint32_t wptr = (ringId == PHX_RING_VCN)
                                      ? rdReg(phxhw::kVcnBase + 0x00ADu)
                                      : rings_[ringId].wptr;
            const uint32_t grbm2 = rdReg(0x2002u);
            IOLog("PhxGPU: ring %u TIMEOUT (got=%llu want=%llu rp=%u wp=%u vmid=%u grbm=0x%x grbm2=0x%x cp=0x%x fault=0x%x va=0x%llx cntl=0x%x pt=0x%08x_%08x walk=%llx/%llx/%llx/%llx)\n",
                  ringId, (unsigned long long)cur, (unsigned long long)seq, rptr, wptr, vmid,
                  rdReg(phxhw::kRegGrbmStatus), grbm2, rdReg(phxhw::kRegCpStat), fstat, (unsigned long long)(faddr << 12),
                  ctxCntl, ptHi, ptLo,
                  (unsigned long long)walk[0], (unsigned long long)walk[1],
                  (unsigned long long)walk[2], (unsigned long long)walk[3]);
            break;
        }
        // Adaptive microsecond wait: eliminates IOSleep(1) 1.5-2.5ms jitter on 120Hz frames
        // while stepping backoff for long waits to avoid XNU 45k wakeups/300s kills.
        if (us < 200ull) {
            IODelay(5);
        } else if (us < 4000ull) {
            IODelay(20);
        } else {
            uint64_t deadline = 0;
            const uint32_t sleepUs = (us < 50000ull) ? 500u : 2000u;
            clock_interval_to_deadline(sleepUs, kMicrosecondScale, &deadline);
            clock_delay_until(deadline);
        }
        cur = queryFence(ringId);
    }

    absolutetime_to_nanoseconds(mach_absolute_time() - t0, &nowNs);
    completedOut = cur;
    elapsedUsOut = static_cast<uint32_t>(nowNs / 1000ull);
    if (!timedOut && elapsedUsOut > 0u)
        OSAddAtomic64(static_cast<SInt64>(elapsedUsOut), &gpuBusyUsAccum_);
    return timedOut ? kIOReturnTimeout : kIOReturnSuccess;
}

// ---- DCN 3.1.4 eDP Backlight (PWM / DPCD AUX Auto-Detect) & Night Shift Gamut Matrix ------------

void PhxGPUDevice::initBacklight() {
    if (!mmioVirt_) return;
    const uint32_t pwmCntl   = rdReg(phxhw::kRegPwrseq0BlPwmCntl);
    const uint32_t pwmPeriod = rdReg(phxhw::kRegPwrseq0BlPwmPeriod);
    const bool pwmEn   = (pwmCntl & (1u << 31)) != 0;
    const bool pwmFrac = (pwmCntl & (1u << 30)) != 0;
    const uint32_t periodVal = pwmPeriod & 0xFFFFu;
    const uint32_t activeVal = pwmCntl & 0xFFFFu;

    uint8_t edpCaps[4] = {};
    uint8_t edpMode[4] = {};
    const bool auxCapsOk = (dpcdXfer(9, 0x00700u, edpCaps, 4) >= 4);
    const bool auxModeOk = (dpcdXfer(9, 0x00720u, edpMode, 4) >= 4);
    const bool auxCapable = auxCapsOk && ((edpCaps[1] & 0x01u) != 0) && ((edpCaps[2] & 0x04u) != 0);
    const bool auxActive  = auxModeOk && ((edpMode[1] & 0x03u) == 0x02u);
    const bool aux16Bit   = auxCapsOk && ((edpCaps[2] & 0x08u) != 0);

    if (auxCapable && (auxActive || !pwmEn)) {
        blMode_ = 2u; // eDP DPCD AUX backlight
        blAux16Bit_ = aux16Bit;
        uint32_t curRaw = aux16Bit ? ((static_cast<uint32_t>(edpMode[2]) << 8) | edpMode[3]) : edpMode[2];
        uint32_t maxRaw = aux16Bit ? 65535u : 255u;
        blLevel_ = (maxRaw > 0) ? ((curRaw * 1024u + maxRaw / 2u) / maxRaw) : 768u;
        if (blLevel_ == 0 && (edpMode[0] & 1u)) blLevel_ = 768u;
        gPhxBlRaw = static_cast<int>((static_cast<uint32_t>(edpMode[0]) << 24) |
                                     (static_cast<uint32_t>(edpMode[1]) << 16) |
                                     (curRaw & 0xFFFFu));
    } else if (pwmEn || periodVal > 0) {
        blMode_ = 1u; // DCN 3.1.4 PWRSEQ0 BL_PWM
        blPwmFrac_ = pwmFrac;
        blPwmPeriod_ = (periodVal > 0) ? periodVal : 0xFFFFu;
        const uint32_t maxVal = pwmFrac ? 0xFFFFu : blPwmPeriod_;
        blLevel_ = (maxVal > 0) ? ((activeVal * 1024u + maxVal / 2u) / maxVal) : 768u;
        if (blLevel_ > 1024u) blLevel_ = 1024u;
        gPhxBlRaw = static_cast<int>((periodVal << 16) | activeVal);
    } else {
        blMode_ = 0u;
        gPhxBlRaw = 0;
    }

    gPhxBlMode  = static_cast<int>(blMode_);
    gPhxBlLevel = static_cast<int>(blLevel_);
    IOLog("PhxGPU: initBacklight mode=%u level=%u/1024 pwm(cntl=0x%08x per=0x%08x) aux(ok=%d/%d caps=%02x,%02x,%02x mode=%02x,%02x,%02x,%02x 16b=%d)\n",
          blMode_, blLevel_, pwmCntl, pwmPeriod, auxCapsOk ? 1 : 0, auxModeOk ? 1 : 0,
          edpCaps[0], edpCaps[1], edpCaps[2], edpMode[0], edpMode[1], edpMode[2], edpMode[3],
          aux16Bit ? 1 : 0);
}

IOReturn PhxGPUDevice::setBrightness(uint32_t level0To1024) {
    if (!mmioVirt_) return kIOReturnNotReady;
    if (level0To1024 > 1024u) level0To1024 = 1024u;
    if (blMode_ == 0u) initBacklight();

    IOLockLock(flipLock_);
    if (blMode_ == 2u) {
        // eDP DPCD AUX backlight (0x0720..0x0723)
        uint8_t dispCtl = (level0To1024 > 0u) ? 0x01u : 0x00u;
        uint8_t modeSet = 0x02u; // DP_EDP_BACKLIGHT_CONTROL_MODE_DPCD
        uint8_t br[2] = {};
        if (blAux16Bit_) {
            const uint32_t v16 = (level0To1024 * 65535u + 512u) / 1024u;
            br[0] = static_cast<uint8_t>((v16 >> 8) & 0xFFu);
            br[1] = static_cast<uint8_t>(v16 & 0xFFu);
            dpcdXfer(8, 0x00721u, &modeSet, 1);
            dpcdXfer(8, 0x00722u, br, 2);
            dpcdXfer(8, 0x00720u, &dispCtl, 1);
            gPhxBlRaw = static_cast<int>((static_cast<uint32_t>(dispCtl) << 24) |
                                         (static_cast<uint32_t>(modeSet) << 16) | v16);
        } else {
            const uint32_t v8 = (level0To1024 * 255u + 512u) / 1024u;
            br[0] = static_cast<uint8_t>(v8 & 0xFFu);
            dpcdXfer(8, 0x00721u, &modeSet, 1);
            dpcdXfer(8, 0x00722u, br, 1);
            dpcdXfer(8, 0x00720u, &dispCtl, 1);
            gPhxBlRaw = static_cast<int>((static_cast<uint32_t>(dispCtl) << 24) |
                                         (static_cast<uint32_t>(modeSet) << 16) | v8);
        }
    } else if (blMode_ == 1u) {
        // DCN 3.1.4 PWRSEQ0 BL_PWM + hardware PANEL_BLON pin override (guarantees 100% pitch-black LED off at level 0!)
        const uint32_t maxVal = blPwmFrac_ ? 0xFFFFu : blPwmPeriod_;
        const uint32_t active = (level0To1024 * maxVal + 512u) / 1024u;
        const uint32_t lockReg = rdReg(phxhw::kRegPwrseq0BlPwmLock);
        wrReg(phxhw::kRegPwrseq0BlPwmLock, lockReg | 1u);
        uint32_t cntl = rdReg(phxhw::kRegPwrseq0BlPwmCntl);
        cntl = (cntl & ~0xFFFFu) | (active & 0xFFFFu);
        if (level0To1024 > 0u) cntl |= (1u << 31);
        else cntl &= ~(1u << 31);
        wrReg(phxhw::kRegPwrseq0BlPwmCntl, cntl);
        wrReg(phxhw::kRegPwrseq0BlPwmLock, (lockReg & ~1u) | (1u << 16));

        uint32_t pseq = rdReg(phxhw::kRegPwrseq0PanelCntl);
        if (level0To1024 == 0u) {
            // Assert PANEL_BLON_OVRD=1, PANEL_BLON=0 -> physically cuts eDP LED backlight power enable pin!
            pseq = (pseq & ~(1u << 24)) | (1u << 25);
        } else {
            // Restore PANEL_BLON=1, release override back to hardware power sequencer
            pseq = (pseq | (1u << 24)) & ~(1u << 25);
        }
        wrReg(phxhw::kRegPwrseq0PanelCntl, pseq);
        gPhxBlRaw = static_cast<int>((blPwmPeriod_ << 16) | (active & 0xFFFFu));
    }
    // Also cut/restore PANEL_BLON pin in DPCD AUX mode when turning completely off/on
    if (blMode_ == 2u) {
        uint32_t pseq = rdReg(phxhw::kRegPwrseq0PanelCntl);
        if (level0To1024 == 0u) pseq = (pseq & ~(1u << 24)) | (1u << 25);
        else                    pseq = (pseq | (1u << 24)) & ~(1u << 25);
        wrReg(phxhw::kRegPwrseq0PanelCntl, pseq);
    }
    blLevel_ = level0To1024;
    gPhxBlLevel = static_cast<int>(level0To1024);
    IOLockUnlock(flipLock_);
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::setGammaMatrix(uint16_t rS213, uint16_t gS213, uint16_t bS213) {
    if (!mmioVirt_) return kIOReturnNotReady;
    // Clamp S2.13 fixed-point RGB gains to [0.0625 .. 1.0] (0x0200 .. 0x2000) so display can never blank on corrupt LUT
    if (rS213 < 0x0200u) rS213 = 0x0200u;
    if (gS213 < 0x0200u) gS213 = 0x0200u;
    if (bS213 < 0x0200u) bS213 = 0x0200u;
    if (rS213 > 0x2000u) rS213 = 0x2000u;
    if (gS213 > 0x2000u) gS213 = 0x2000u;
    if (bS213 > 0x2000u) bS213 = 0x2000u;

    IOLockLock(flipLock_);
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 1u);
    if (rS213 == 0x2000u && gS213 == 0x2000u && bS213 == 0x2000u) {
        wrReg(phxhw::kRegCm0GamutRemapControl, 0u); // Bypass (identity)
    } else {
        const uint32_t curMode = (rdReg(phxhw::kRegCm0GamutRemapControl) >> 4) & 3u;
        const uint32_t nextSet = (curMode == 1u) ? 2u : 1u;
        const uint32_t baseReg = (nextSet == 1u) ? phxhw::kRegCm0GamutRemapC11C12 : phxhw::kRegCm0GamutRemapBC11C12;
        wrReg(baseReg + 0u, static_cast<uint32_t>(rS213));         // C11=R, C12=0
        wrReg(baseReg + 1u, 0u);                                   // C13=0, C14=0
        wrReg(baseReg + 2u, static_cast<uint32_t>(gS213) << 16);   // C21=0, C22=G
        wrReg(baseReg + 3u, 0u);                                   // C23=0, C24=0
        wrReg(baseReg + 4u, 0u);                                   // C31=0, C32=0
        wrReg(baseReg + 5u, static_cast<uint32_t>(bS213));         // C33=B, C34=0
        wrReg(phxhw::kRegCm0GamutRemapControl, nextSet);
    }
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 0u);
    const uint32_t r8 = (static_cast<uint32_t>(rS213) * 255u) / 0x2000u;
    const uint32_t g8 = (static_cast<uint32_t>(gS213) * 255u) / 0x2000u;
    const uint32_t b8 = (static_cast<uint32_t>(bS213) * 255u) / 0x2000u;
    gPhxGammaRgb = static_cast<int>((r8 << 16) | (g8 << 8) | b8);
    IOLockUnlock(flipLock_);
    return kIOReturnSuccess;
}

// ---- AMD Zen 4 (Ryzen 7 7840HS) Native Hardware Autonomous CPPC + P0/CPB Boost ------------------

struct PhxCpuCppcCtx {
    bool      cppcSupported;
    uint8_t   epp;
    SInt32    coresDone;
    SInt32    cppcEnabledCores;
    uint32_t  firstBeforePstate;
    uint32_t  firstCap1;
};

static void phxCpuCppcRendezvous(void *arg) {
    PhxCpuCppcCtx *ctx = static_cast<PhxCpuCppcCtx *>(arg);
    if (!ctx) return;

    const SInt32 idx = OSIncrementAtomic(&ctx->coresDone);

    // 1. Ensure Core Performance Boost (CPB) is enabled (MSR_K7_HWCR bit 25 = 0)
    uint64_t hwcr = 0;
    if (rdmsr64_carefully(phxhw::kMsrAmdHwcr, &hwcr) == 0) {
        if (hwcr & (1ull << 25))
            (void)wrmsr_carefully(phxhw::kMsrAmdHwcr, hwcr & ~(1ull << 25));
    }

    // 2. Request P0 (nominal 3.8 GHz + CPB boost up to 5.1 GHz) instead of UEFI boot P2 (1.4 GHz)
    uint64_t pstat = 0;
    if (rdmsr64_carefully(phxhw::kMsrAmdPstateStatus, &pstat) == 0 && idx == 0)
        ctx->firstBeforePstate = static_cast<uint32_t>(pstat & 0x7u);
    (void)wrmsr_carefully(phxhw::kMsrAmdPstateCtl, 0ull);

    // 3. Enable AMD Hardware Autonomous CPPC (SMU scales dynamically from idle to 5.1 GHz boost!)
    if (ctx->cppcSupported) {
        uint64_t cap1 = 0;
        if (rdmsr64_carefully(phxhw::kMsrAmdCppcCap1, &cap1) == 0 && cap1 != 0) {
            if (idx == 0) ctx->firstCap1 = static_cast<uint32_t>(cap1);
            const uint32_t highest   = static_cast<uint32_t>((cap1 >> 24) & 0xFFu);
            const uint32_t lowNonLin = static_cast<uint32_t>((cap1 >> 8)  & 0xFFu);
            const uint32_t lowest    = static_cast<uint32_t>(cap1 & 0xFFu);
            const uint32_t maxPerf   = highest ? highest : 255u;
            const uint32_t minPerf   = lowNonLin ? lowNonLin : (lowest ? lowest : 1u);
            if (wrmsr_carefully(phxhw::kMsrAmdCppcEnable, 1ull) == 0) {
                const uint64_t req = static_cast<uint64_t>(maxPerf & 0xFFu) |
                                     (static_cast<uint64_t>(minPerf & 0xFFu) << 8) |
                                     (0ull << 16) | // DES_PERF = 0 -> autonomous HW mode
                                     (static_cast<uint64_t>(ctx->epp) << 24);
                if (wrmsr_carefully(phxhw::kMsrAmdCppcReq, req) == 0)
                    OSIncrementAtomic(&ctx->cppcEnabledCores);
            }
        }
    }
}

void PhxGPUDevice::configureCpuCppc(uint8_t epp) {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u));
    // Verify AuthenticAMD ("Auth" "cAMD" "enti")
    if (ebx != 0x68747541u || edx != 0x69746E65u || ecx != 0x444D4163u) return;

    uint32_t extMax = 0;
    __asm__ __volatile__("cpuid" : "=a"(extMax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000000u));
    bool cppcSup = false;
    if (extMax >= 0x80000008u) {
        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0x80000008u));
        cppcSup = ((ebx & (1u << 27)) != 0);
    }

    PhxCpuCppcCtx ctx{};
    ctx.cppcSupported = cppcSup;
    ctx.epp = epp;
    mp_rendezvous_no_intrs(phxCpuCppcRendezvous, &ctx);

    gPhxCpuCap1 = static_cast<int>(ctx.firstCap1);
    gPhxCpuCppc = (ctx.cppcEnabledCores > 0) ? 1 : 2;
    IOLog("PhxGPU: Zen4 CPU power boost configured across %d logical cores (cppc=%d/%d beforePstate=%u cap1=0x%08x max=%u nom=%u min=%u epp=0x%02x)\n",
          ctx.coresDone, ctx.cppcEnabledCores, ctx.cppcSupported ? 1 : 0,
          ctx.firstBeforePstate, ctx.firstCap1,
          (ctx.firstCap1 >> 24) & 0xFFu, (ctx.firstCap1 >> 16) & 0xFFu,
          (ctx.firstCap1 >> 8) & 0xFFu, epp);
}

// ---- DCN 3.1.4 Native Hardware Cursor (HUBP0 + CNVC0) -------------------------------------------

static inline uint32_t phxDcnCursorPitchEnum(uint32_t pitchPx) {
    if (pitchPx <= 64u)  return 0u; // CURSOR_PITCH_64_PIXELS
    if (pitchPx <= 128u) return 1u; // CURSOR_PITCH_128_PIXELS
    return 2u;                      // CURSOR_PITCH_256_PIXELS
}

static inline uint32_t phxDcnCursorLpcEnum(uint32_t width) {
    // Official DCN2+/DCN3.1.4 hubp2_get_lines_per_chunk for 32bpp ARGB8888:
    if (width <= 32u)  return 4u; // CURSOR_LINE_PER_CHUNK_16
    if (width <= 64u)  return 3u; // CURSOR_LINE_PER_CHUNK_8
    if (width <= 128u) return 2u; // CURSOR_LINE_PER_CHUNK_4
    return 1u;                    // CURSOR_LINE_PER_CHUNK_2
}

IOReturn PhxGPUDevice::setCursorImage(const uint32_t *argbPixels, uint32_t width, uint32_t height,
                                      uint32_t srcStridePx, bool premultiplied) {
    if (!mmioVirt_ || !fbVirt_ || !fbMcBase_ || !argbPixels || width == 0 || height == 0)
        return kIOReturnBadArgument;
    if (width > 256u) width = 256u;
    if (height > 256u) height = 256u;
    if (srcStridePx < width) srcStridePx = width;

    const uint32_t hwPitchPx = (width <= 64u) ? 64u : (width <= 128u) ? 128u : 256u;
    const uint32_t pitchEnum = phxDcnCursorPitchEnum(hwPitchPx);
    const uint32_t lpcEnum   = phxDcnCursorLpcEnum(width);
    const uint32_t mode      = (gPhxCursorMode == 2 || gPhxCursorMode == 3)
                                   ? static_cast<uint32_t>(gPhxCursorMode)
                                   : (premultiplied ? 2u : 3u);
    const bool doSwap        = (gPhxCursorSwap != 0);

    IOLockLock(flipLock_);
    const uint32_t nextSlot = curSlot_ ^ 1u;
    const uint64_t slotOff  = (nextSlot == 0u) ? phxhw::kVramCursorOff0 : phxhw::kVramCursorOff1;
    const uint64_t slotMc   = fbMcBase_ + slotOff;

    volatile uint32_t *dst = reinterpret_cast<volatile uint32_t *>(fbVirt_ + slotOff);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *srcRow = argbPixels + static_cast<size_t>(y) * srcStridePx;
        volatile uint32_t *dstRow = dst + static_cast<size_t>(y) * hwPitchPx;
        if (doSwap) {
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t p = srcRow[x];
                dstRow[x] = ((p & 0x000000FFu) << 24) | ((p & 0x0000FF00u) << 8) |
                            ((p & 0x00FF0000u) >> 8)  | ((p & 0xFF000000u) >> 24);
            }
        } else {
            for (uint32_t x = 0; x < width; ++x) dstRow[x] = srcRow[x];
        }
        for (uint32_t x = width; x < hwPitchPx; ++x) dstRow[x] = 0u;
    }
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();

    curSlot_    = nextSlot;
    curWidth_   = width;
    curHeight_  = height;
    curPitchPx_ = hwPitchPx;
    curMode_    = mode;
    curLoaded_  = true;

    const int32_t dispW = static_cast<int32_t>(display_.width ? display_.width : 2880u);
    const int32_t dispH = static_cast<int32_t>(display_.height ? display_.height : 1800u);
    const bool inBounds = (curX_ < dispW) && (curX_ + static_cast<int32_t>(width) > 0) &&
                          (curY_ < dispH) && (curY_ + static_cast<int32_t>(height) > 0);
    const uint32_t curEn = (curVisible_ && inBounds) ? 1u : 0u;

    const uint32_t curCtl  = curEn | ((mode & 0x7u) << 8) | ((pitchEnum & 0x3u) << 16) | ((lpcEnum & 0x1Fu) << 24);
    const uint32_t cnvcCtl = curEn | ((mode & 0x7u) << 4);

    wrReg(phxhw::kRegOtg0MasterUpdateLock, 1u);
    wrReg(phxhw::kRegHubpreq0CursorSettings, 0x00000300u); // DST_Y_OFFSET=0, CHUNK_HDL_ADJUST=3
    wrReg(phxhw::kRegCursor0SurfAddrHi, static_cast<uint32_t>(slotMc >> 32));
    wrReg(phxhw::kRegCursor0SurfAddrLo, static_cast<uint32_t>(slotMc));
    wrReg(phxhw::kRegCursor0Size, ((width & 0x1FFu) << 16) | (height & 0x1FFu));
    wrReg(phxhw::kRegCursor0Control, curCtl);
    wrReg(phxhw::kRegCnvcCur0Control, cnvcCtl);
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 0u);

    const SInt32 n = OSIncrementAtomic(&gPhxCursorImgs) + 1;
    if (n <= 5) {
        uint32_t samplePx = 0;
        for (uint32_t y = 0; y < height && !samplePx; ++y)
            for (uint32_t x = 0; x < width && !samplePx; ++x)
                if (argbPixels[static_cast<size_t>(y) * srcStridePx + x] != 0u)
                    samplePx = argbPixels[static_cast<size_t>(y) * srcStridePx + x];
        IOLog("PhxGPU: HW cursor img #%d (%ux%u pitch=%u mode=%u mc=0x%llx en=%u sample=0x%08x)\n",
              n, width, height, hwPitchPx, mode, (unsigned long long)slotMc, curEn, samplePx);
    }
    IOLockUnlock(flipLock_);
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::setCursorState(int32_t x, int32_t y, bool visible) {
    if (!mmioVirt_) return kIOReturnNotReady;

    IOLockLock(flipLock_);
    curX_ = x;
    curY_ = y;
    curVisible_ = visible;

    const int32_t dispW = static_cast<int32_t>(display_.width ? display_.width : 2880u);
    const int32_t dispH = static_cast<int32_t>(display_.height ? display_.height : 1800u);
    const bool inBounds = curLoaded_ && curWidth_ > 0 && curHeight_ > 0 &&
                          (x < dispW) && (x + static_cast<int32_t>(curWidth_) > 0) &&
                          (y < dispH) && (y + static_cast<int32_t>(curHeight_) > 0);
    const uint32_t curEn = (visible && inBounds) ? 1u : 0u;

    uint32_t hwPosX = (x >= 0) ? static_cast<uint32_t>(x) : 0u;
    uint32_t hwHotX = (x < 0)  ? static_cast<uint32_t>(-x) : 0u;
    if (curWidth_ > 0 && hwHotX >= curWidth_) hwHotX = curWidth_ - 1u;

    uint32_t hwPosY = (y >= 0) ? static_cast<uint32_t>(y) : 0u;
    uint32_t hwHotY = (y < 0)  ? static_cast<uint32_t>(-y) : 0u;
    if (curHeight_ > 0 && hwHotY >= curHeight_) hwHotY = curHeight_ - 1u;

    // Official DCN hubp2_cursor_set_position: dst_x_offset = (src_x_offset >= 0 ? src_x_offset : 0) * ref_clk / pix_clk
    const uint32_t dstXOff = (x > 0) ? static_cast<uint32_t>((static_cast<uint64_t>(x) * 48000ull) / 654989ull) : 0u;
    const uint32_t pitchEnum = phxDcnCursorPitchEnum(curPitchPx_);
    const uint32_t lpcEnum   = phxDcnCursorLpcEnum(curWidth_ ? curWidth_ : 64u);
    const uint32_t mode      = (gPhxCursorMode == 2 || gPhxCursorMode == 3)
                                   ? static_cast<uint32_t>(gPhxCursorMode)
                                   : curMode_;
    const uint32_t curCtl  = curEn | ((mode & 0x7u) << 8) | ((pitchEnum & 0x3u) << 16) | ((lpcEnum & 0x1Fu) << 24);
    const uint32_t cnvcCtl = curEn | ((mode & 0x7u) << 4);

    wrReg(phxhw::kRegOtg0MasterUpdateLock, 1u);
    wrReg(phxhw::kRegCursor0Control, curCtl);
    wrReg(phxhw::kRegCnvcCur0Control, cnvcCtl);
    wrReg(phxhw::kRegCursor0Position, ((hwPosX & 0x3FFFu) << 16) | (hwPosY & 0x3FFFu));
    wrReg(phxhw::kRegCursor0HotSpot,  ((hwHotX & 0xFFu) << 16) | (hwHotY & 0xFFu));
    wrReg(phxhw::kRegCursor0DstOffset, dstXOff & 0x1FFFu);
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 0u);

    const SInt32 n = OSIncrementAtomic(&gPhxCursorMoves) + 1;
    if (n <= 5) {
        IOLog("PhxGPU: HW cursor state #%d (x=%d y=%d vis=%d en=%u pos=%u,%u hot=%u,%u dstX=%u)\n",
              n, x, y, visible ? 1 : 0, curEn, hwPosX, hwPosY, hwHotX, hwHotY, dstXOff);
    }
    IOLockUnlock(flipLock_);
    return kIOReturnSuccess;
}

// ---- Universal Phoenix / Hawk Point Display Probe, Power Management & Perf Telemetry ------------

const char *PhxGPUDevice::gpuModelName() const {
    switch (deviceId_) {
        case 0x15BFu: return "AMD Radeon 780M";
        case 0x1900u: return "AMD Radeon 780M";
        case 0x15C8u: return "AMD Radeon 740M";
        case 0x164Eu: return "AMD Radeon Graphics";
        default:      return "AMD Radeon RDNA3 Graphics";
    }
}

bool PhxGPUDevice::readAuxEdid(uint8_t edidOut[256], uint32_t &bytesOut) const {
    bytesOut = 0;
    if (!mmioVirt_ || !edidOut) return false;
    static const uint8_t kEdidHdr[8] = { 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00 };

    // Retry up to 4 times with I2C STOP + adaptive <=8B chunking (eDP 1.4 TCONs often return short ACKs!)
    for (int attempt = 0; attempt < 4; ++attempt) {
        bzero(edidOut, 256);
        (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
        IODelay(300);

        uint8_t zeroOff = 0u;
        if (auxI2cXfer(0x4u, 0x50u, &zeroOff, 1u) < 0) {
            (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
            IOSleep(10);
            continue;
        }
        bool blk0Ok = true;
        uint32_t off = 0u;
        uint32_t guard = 0u;
        while (off < 128u && guard++ < 64u) {
            const uint32_t reqLen = ((128u - off) > 8u) ? 8u : (128u - off);
            const int got = auxI2cXfer(0x5u, 0x50u, edidOut + off, reqLen);
            if (got <= 0) {
                blk0Ok = false;
                break;
            }
            off += static_cast<uint32_t>(got);
        }
        if (!blk0Ok || off < 128u || memcmp(edidOut, kEdidHdr, 8) != 0) {
            (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
            IOSleep(10);
            continue;
        }
        uint8_t sum = 0;
        for (int i = 0; i < 128; i++) sum += edidOut[i];
        if (sum != 0) {
            (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
            IOSleep(10);
            continue;
        }
        bytesOut = 128u;

        // If EDID advertises >=1 extension block (CEA-861 or DisplayID for 120/144/165Hz), read Block 1 too!
        if (edidOut[126] >= 1u) {
            bool extOk = true;
            uint32_t eoff = 128u;
            uint32_t eguard = 0u;
            while (eoff < 256u && eguard++ < 64u) {
                const uint32_t reqLen = ((256u - eoff) > 8u) ? 8u : (256u - eoff);
                const uint8_t cmd = (eoff + reqLen < 256u) ? 0x5u : 0x1u;
                const int got = auxI2cXfer(cmd, 0x50u, edidOut + eoff, reqLen);
                if (got <= 0) {
                    extOk = false;
                    break;
                }
                eoff += static_cast<uint32_t>(got);
            }
            if (extOk && eoff >= 256u) {
                uint8_t esum = 0;
                for (int i = 128; i < 256; i++) esum += edidOut[i];
                if (esum == 0) bytesOut = 256u;
            } else {
                (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
            }
        } else {
            (void)auxI2cXfer(0x0u, 0x50u, nullptr, 0u);
        }
        gPhxEdidBytes = static_cast<int>(bytesOut);
        return true;
    }
    gPhxEdidBytes = 0;
    return false;
}

void PhxGPUDevice::probeDisplayHardware() {
    if (!mmioVirt_) return;

    // 1. Read live OTG0 & HUBP0 active dimensions (works on ANY eDP, DP, or HDMI display!)
    const uint32_t hTotalReg = (rdReg(phxhw::kRegOtg0HTotal) & 0x7FFFu) + 1u;
    const uint32_t hBlkReg   = rdReg(phxhw::kRegOtg0HBlankStartEnd);
    const uint32_t hBlkStart = hBlkReg & 0x7FFFu;
    const uint32_t hBlkEnd   = (hBlkReg >> 16) & 0x7FFFu;
    const uint32_t vTotalReg = (rdReg(phxhw::kRegOtg0VTotal) & 0x7FFFu) + 1u;
    const uint32_t vBlkReg   = rdReg(phxhw::kRegOtg0VBlankStartEnd);
    const uint32_t vBlkStart = vBlkReg & 0x7FFFu;
    const uint32_t vBlkEnd   = (vBlkReg >> 16) & 0x7FFFu;
    const uint32_t vpDim     = rdReg(phxhw::kRegHubp0PriViewportDim);
    const uint32_t vpW       = vpDim & 0x3FFFu;
    const uint32_t vpH       = (vpDim >> 16) & 0x3FFFu;

    uint32_t detW = (hBlkStart > hBlkEnd) ? (hBlkStart - hBlkEnd) : 0u;
    uint32_t detH = (vBlkStart > vBlkEnd) ? (vBlkStart - vBlkEnd) : 0u;
    if ((detW < 640u || detW > 7680u || detH < 480u || detH > 4320u) &&
        vpW >= 640u && vpW <= 7680u && vpH >= 480u && vpH <= 4320u) {
        detW = vpW;
        detH = vpH;
    }
    if (detW >= 640u && detW <= 7680u && detH >= 480u && detH <= 4320u) {
        display_.width       = detW;
        display_.height      = detH;
        display_.bytesPerRow = detW * 4u;
        if (hTotalReg > detW && (hTotalReg - detW) <= 2048u) display_.hBlank = hTotalReg - detW;
        if (vTotalReg > detH && (vTotalReg - detH) <= 512u)  display_.vBlank = vTotalReg - detH;
    }
    const uint32_t measMhz = measureOtgMilliHz(100);
    if (measMhz >= 23000u && measMhz <= 360000u) {
        display_.millihz = measMhz;
        display_.maxHz   = (measMhz + 500u) / 1000u;
    }

    // 2. Read real VESA EDID (Block 0 + Extension Block 1 for 120/144/165Hz CEA-861 & DisplayID!)
    uint8_t edid[256] = {};
    uint32_t edidBytes = 0;
    if (readAuxEdid(edid, edidBytes)) {
        memcpy(display_.edid, edid, 128);
        display_.hasRealEdid = true;
        uint32_t bestHz = display_.maxHz;
        bool parsedFirst = false;

        auto parseDtd18 = [&](const uint8_t *p) {
            const uint32_t pclk10k = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
            if (pclk10k == 0) return;
            const uint32_t hAct = static_cast<uint32_t>(p[2]) | ((static_cast<uint32_t>(p[4] >> 4) & 0xFu) << 8);
            const uint32_t hBlk = static_cast<uint32_t>(p[3]) | ((static_cast<uint32_t>(p[4]) & 0xFu) << 8);
            const uint32_t vAct = static_cast<uint32_t>(p[5]) | ((static_cast<uint32_t>(p[7] >> 4) & 0xFu) << 8);
            const uint32_t vBlk = static_cast<uint32_t>(p[6]) | ((static_cast<uint32_t>(p[7]) & 0xFu) << 8);
            const uint32_t hSO  = static_cast<uint32_t>(p[8]) | ((static_cast<uint32_t>(p[11] >> 6) & 0x3u) << 8);
            const uint32_t hSW  = static_cast<uint32_t>(p[9]) | ((static_cast<uint32_t>(p[11] >> 4) & 0x3u) << 8);
            const uint32_t vSO  = ((static_cast<uint32_t>(p[10]) >> 4) & 0xFu) | ((static_cast<uint32_t>(p[11] >> 2) & 0x3u) << 4);
            const uint32_t vSW  = (static_cast<uint32_t>(p[10]) & 0xFu) | ((static_cast<uint32_t>(p[11]) & 0x3u) << 4);
            const uint32_t mmW  = static_cast<uint32_t>(p[12]) | ((static_cast<uint32_t>(p[14] >> 4) & 0xFu) << 8);
            const uint32_t mmH  = static_cast<uint32_t>(p[13]) | ((static_cast<uint32_t>(p[14]) & 0xFu) << 8);
            const uint64_t totPx = static_cast<uint64_t>(hAct + hBlk) * static_cast<uint64_t>(vAct + vBlk);
            if (!totPx || hAct < 640u || vAct < 480u) return;
            const uint32_t hz = static_cast<uint32_t>((static_cast<uint64_t>(pclk10k) * 10000ull + totPx / 2ull) / totPx);
            if (!parsedFirst) {
                parsedFirst = true;
                display_.width       = hAct;
                display_.height      = vAct;
                display_.bytesPerRow = hAct * 4u;
                display_.hBlank      = hBlk;
                display_.hSyncOff    = hSO ? hSO : 32u;
                display_.hSyncWidth  = hSW ? hSW : 32u;
                display_.vBlank      = vBlk;
                display_.vSyncOff    = vSO ? vSO : 3u;
                display_.vSyncWidth  = vSW ? vSW : 6u;
                if (mmW >= 100u && mmH >= 60u) { display_.physMmW = mmW; display_.physMmH = mmH; }
                bestHz = hz;
            } else if (hAct == display_.width && vAct == display_.height && hz > bestHz) {
                bestHz = hz;
                display_.hBlank     = hBlk;
                display_.hSyncOff   = hSO ? hSO : display_.hSyncOff;
                display_.hSyncWidth = hSW ? hSW : display_.hSyncWidth;
                display_.vBlank     = vBlk;
                display_.vSyncOff   = vSO ? vSO : display_.vSyncOff;
                display_.vSyncWidth = vSW ? vSW : display_.vSyncWidth;
            }
        };

        // Parse Block 0 DTDs & Monitor Range Limits (0xFD -> maxVRate)
        for (int d = 0; d < 4; ++d) {
            const uint8_t *p = edid + 54 + d * 18;
            if (p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0xFDu) {
                const uint32_t maxV = static_cast<uint32_t>(p[6]) + ((p[4] & 0x02u) ? 255u : 0u);
                if (maxV > bestHz && maxV <= 360u) bestHz = maxV;
            } else {
                parseDtd18(p);
            }
        }

        // Parse Extension Block 1 (CEA-861 0x02 DTDs OR DisplayID 0x70 Type I timings!)
        if (edidBytes == 256u) {
            const uint8_t *ext = edid + 128;
            if (ext[0] == 0x02u && ext[2] >= 4u && ext[2] <= 109u) {
                for (uint32_t off = ext[2]; off + 18u <= 127u; off += 18u) {
                    if (ext[off] == 0 && ext[off + 1] == 0) break;
                    parseDtd18(ext + off);
                }
            } else if (ext[0] == 0x70u) {
                // VESA DisplayID 1.3 / 2.0 container starts at ext[1]: [ver, len, prod, extCnt, blocks...]
                const uint32_t secLen = ext[2];
                const uint32_t secEnd = (5u + secLen <= 126u) ? (5u + secLen) : 126u;
                uint32_t pos = 5u;
                while (pos + 3u <= secEnd) {
                    const uint8_t tag = ext[pos];
                    const uint8_t blen = ext[pos + 2u];
                    pos += 3u;
                    if (pos + blen > secEnd) break;
                    if (tag == 0x03u || tag == 0x22u) { // Type I Detailed Timing (20 bytes each)
                        const uint64_t pclkMul = (tag == 0x22u) ? 1000ull : 10000ull; // DisplayID 2.0=1kHz, 1.3=10kHz
                        for (uint32_t k = 0; k + 20u <= blen; k += 20u) {
                            const uint8_t *t = ext + pos + k;
                            const uint32_t pclkRaw = (static_cast<uint32_t>(t[0]) | (static_cast<uint32_t>(t[1]) << 8) |
                                                      (static_cast<uint32_t>(t[2]) << 16)) + 1u;
                            const uint32_t hAct = (static_cast<uint32_t>(t[4]) | (static_cast<uint32_t>(t[5]) << 8)) + 1u;
                            const uint32_t hBlk = (static_cast<uint32_t>(t[6]) | (static_cast<uint32_t>(t[7]) << 8)) + 1u;
                            const uint32_t hSO  = (static_cast<uint32_t>(t[8]) | ((static_cast<uint32_t>(t[9]) & 0x7Fu) << 8)) + 1u;
                            const uint32_t hSW  = (static_cast<uint32_t>(t[10]) | (static_cast<uint32_t>(t[11]) << 8)) + 1u;
                            const uint32_t vAct = (static_cast<uint32_t>(t[12]) | (static_cast<uint32_t>(t[13]) << 8)) + 1u;
                            const uint32_t vBlk = (static_cast<uint32_t>(t[14]) | (static_cast<uint32_t>(t[15]) << 8)) + 1u;
                            const uint32_t vSO  = (static_cast<uint32_t>(t[16]) | ((static_cast<uint32_t>(t[17]) & 0x7Fu) << 8)) + 1u;
                            const uint32_t vSW  = (static_cast<uint32_t>(t[18]) | (static_cast<uint32_t>(t[19]) << 8)) + 1u;
                            const uint64_t totPx = static_cast<uint64_t>(hAct + hBlk) * static_cast<uint64_t>(vAct + vBlk);
                            if (!totPx) continue;
                            const uint32_t hz = static_cast<uint32_t>((static_cast<uint64_t>(pclkRaw) * pclkMul + totPx / 2ull) / totPx);
                            if (hAct == display_.width && vAct == display_.height && hz > bestHz && hz <= 360u) {
                                bestHz = hz;
                                display_.hBlank     = hBlk;
                                display_.hSyncOff   = hSO;
                                display_.hSyncWidth = hSW;
                                display_.vBlank     = vBlk;
                                display_.vSyncOff   = vSO;
                                display_.vSyncWidth = vSW;
                            }
                        }
                    }
                    pos += blen;
                }
            }
        }
        if (bestHz >= 30u && bestHz <= 360u) display_.maxHz = bestHz;
    } else if (bootEdp120Mode_ != 0 && display_.width == 2880u && display_.height == 1800u && display_.maxHz < 120u) {
        // Fallback if early AUX EDID read was busy: verify 4-lane HBR2+ DPCD for 2880x1800@120Hz panels
        uint8_t caps[4] = {};
        if (dpcdXfer(9, 0x00000u, caps, 4) >= 4 && (caps[2] & 0x1Fu) >= 4 && caps[1] >= 0x14) {
            display_.maxHz  = 120u;
            display_.hBlank = 80u;
            display_.vBlank = 44u;
        }
    }

    IOLog("PhxGPU: display probe %ux%u (otg=%u.%03uHz max=%uHz edid=%uB extTag=0x%02x mm=%ux%u blk=%u/%u model=%s cu=%u)\n",
          display_.width, display_.height, display_.millihz / 1000u, display_.millihz % 1000u,
          display_.maxHz, edidBytes, (edidBytes == 256u) ? edid[128] : 0u,
          display_.physMmW, display_.physMmH, display_.hBlank, display_.vBlank, gpuModelName(), numCu_);
}

void PhxGPUDevice::getDisplayInfo(PhxDisplayInfoOut &out) const {
    bzero(&out, sizeof(out));
    out.width       = display_.width ? display_.width : 2880u;
    out.height      = display_.height ? display_.height : 1800u;
    out.hBlank      = display_.hBlank ? display_.hBlank : 80u;
    out.hSyncOff    = display_.hSyncOff ? display_.hSyncOff : 32u;
    out.hSyncWidth  = display_.hSyncWidth ? display_.hSyncWidth : 32u;
    out.vBlank      = display_.vBlank ? display_.vBlank : 44u;
    out.vSyncOff    = display_.vSyncOff ? display_.vSyncOff : 3u;
    out.vSyncWidth  = display_.vSyncWidth ? display_.vSyncWidth : 6u;
    out.maxHz       = display_.maxHz ? display_.maxHz : 60u;
    out.curHz       = display_.millihz ? ((display_.millihz + 500u) / 1000u) : out.maxHz;
    out.physMmW     = display_.physMmW ? display_.physMmW : 301u;
    out.physMmH     = display_.physMmH ? display_.physMmH : 188u;
    out.numCu       = numCu_;
    out.deviceId    = deviceId_;
    out.hasRealEdid = display_.hasRealEdid ? 1u : 0u;
    strlcpy(out.modelName, gpuModelName(), sizeof(out.modelName));
    if (display_.hasRealEdid) memcpy(out.edid, display_.edid, 128);
}

void PhxGPUDevice::setDisplayPower(bool on) {
    if (displayPowered_ == on) return;
    displayPowered_ = on;
    if (!on) {
        if (curLoaded_) (void)setCursorState(curX_, curY_, false);
        // Ultra-low-power display/clamshell idle: CPU CPPC PowerSave + GPU GFXOFF + 400 MHz floor
        configureCpuCppc(0xFFu);
        if (hwBooted_) {
            (void)setGfxclkMinMhz(400u);
            uint32_t resp = 0, out = 0;
            (void)smuSend(phxhw::kPpsmcAllowGfxOff, 0u, &resp, &out);
        }
        IOLog("PhxGPU: display power OFF -> low-power idle (CPPC EPP=0xFF, GFXOFF allowed, GFXmin=400MHz)\n");
    } else {
        // Instant MacBook wake: restore adaptive AC/Battery CPPC + SMU clocks
        const uint8_t targetEpp   = onAcPower_ ? static_cast<uint8_t>(gPhxCpuEpp) : 0x60u;
        const uint32_t targetMin  = onAcPower_ ? acGfxMin_ : 600u;
        const uint32_t targetMax  = onAcPower_ ? acGfxMax_ : 2200u;
        configureCpuCppc(targetEpp);
        if (hwBooted_) {
            uint32_t resp = 0, out = 0;
            (void)smuSend(phxhw::kPpsmcDisallowGfxOff, 0u, &resp, &out);
            (void)setGfxclkMaxMhz(targetMax);
            (void)setGfxclkMinMhz(targetMin);
        }
        IOLog("PhxGPU: display power ON -> instant wake (ac=%d EPP=0x%02x GFX=%u..%uMHz)\n",
              onAcPower_ ? 1 : 0, targetEpp, targetMin, targetMax);
    }
}

void PhxGPUDevice::setPowerSource(bool onAc) {
    if (onAcPower_ == onAc) return;
    onAcPower_ = onAc;
    if (!displayPowered_) return;
    const uint8_t targetEpp  = onAc ? static_cast<uint8_t>(gPhxCpuEpp) : 0x60u;
    const uint32_t targetMin = onAc ? acGfxMin_ : 600u;
    const uint32_t targetMax = onAc ? acGfxMax_ : 2200u;
    configureCpuCppc(targetEpp);
    if (hwBooted_) {
        (void)setGfxclkMaxMhz(targetMax);
        (void)setGfxclkMinMhz(targetMin);
    }
    IOLog("PhxGPU: power source -> %s (EPP=0x%02x GFX=%u..%uMHz)\n",
          onAc ? "AC" : "Battery", targetEpp, targetMin, targetMax);
}

void PhxGPUDevice::accountBoBytes(int64_t sysDelta, int64_t vramDelta) {
    if (sysDelta)  OSAddAtomic64(static_cast<SInt64>(sysDelta),  &allocSysBytes_);
    if (vramDelta) OSAddAtomic64(static_cast<SInt64>(vramDelta), &allocVramBytes_);
}

void PhxGPUDevice::getPerfStats(PhxPerfStatsOut &out) {
    bzero(&out, sizeof(out));
    uint64_t nowAbs = mach_absolute_time(), nowNs = 0;
    absolutetime_to_nanoseconds(nowAbs, &nowNs);

    const int64_t curBusyUs   = allocSysBytes_ >= 0 ? gpuBusyUsAccum_ : gpuBusyUsAccum_;
    const int32_t curSubmits  = gPhxSubmits;
    uint32_t busyPct = 0;
    if (lastPerfTsNs_ != 0 && nowNs > lastPerfTsNs_) {
        const uint64_t dtUs = (nowNs - lastPerfTsNs_) / 1000ull;
        const int64_t dBusy = curBusyUs - lastPerfBusyUs_;
        if (dtUs > 1000ull && dBusy > 0) {
            uint64_t pct = (static_cast<uint64_t>(dBusy) * 100ull) / dtUs;
            if (pct > 100ull) pct = 100ull;
            busyPct = static_cast<uint32_t>(pct);
        } else if (curSubmits != lastPerfSubmits_ && busyPct == 0) {
            busyPct = 1u;
        }
    }
    lastPerfTsNs_    = nowNs;
    lastPerfBusyUs_  = curBusyUs;
    lastPerfSubmits_ = curSubmits;

    const int64_t sysB  = allocSysBytes_ > 0 ? allocSysBytes_ : 0;
    const int64_t vramB = allocVramBytes_ > 0 ? allocVramBytes_ : 0;
    const uint64_t vramTot = 4096ull << 20;
    const uint64_t usedAll = static_cast<uint64_t>(sysB) + static_cast<uint64_t>(vramB);

    out.busyPct        = busyPct;
    out.gfxclkMhz      = hwBooted_ ? queryGfxclkMhz() : 0u;
    out.allocSysBytes  = static_cast<uint64_t>(sysB);
    out.inUseSysBytes  = static_cast<uint64_t>(sysB);
    out.vramUsedBytes  = (usedAll < vramTot) ? usedAll : vramTot;
    out.vramTotalBytes = vramTot;
    out.submits        = static_cast<uint64_t>(curSubmits > 0 ? curSubmits : 0);
}

// ---- DCN 3.1.4 Zero-Copy Primary Scanout Flip ---------------------------------------------------

uint32_t PhxGPUDevice::readOtgFrameCount() const {
    return rdReg(phxhw::kRegOtg0FrameCount) & 0xFFFFFFu;
}

bool PhxGPUDevice::readOtgPhase(PhxOtgPhaseOut &out) const {
    if (!mmioVirt_) return false;
    const uint32_t pos = rdReg(phxhw::kRegOtg0StatusPosition);
    const uint32_t vt  = (rdReg(phxhw::kRegOtg0VTotal) & 0x7FFFu) + 1u;
    const uint32_t vb  = rdReg(phxhw::kRegOtg0VBlankStartEnd);
    out.vCount       = pos & 0x7FFFu;
    out.vTotal       = vt;
    out.vBlankStart  = vb & 0x7FFFu;
    out.vBlankEnd    = (vb >> 16) & 0x7FFFu;
    out.frameCount   = rdReg(phxhw::kRegOtg0FrameCount) & 0xFFFFFFu;
    out.exactMilliHz = display_.millihz ? display_.millihz : (display_.maxHz * 1000u);
    return (vt >= 480u && vt <= 8192u);
}

void PhxGPUDevice::getDisplayState(PhxDisplayState &out) const {
    out = display_;
}

IOReturn PhxGPUDevice::flipPrimarySurface(uint64_t mcAddr, uint32_t pitchPixels, uint32_t width,
                                          uint32_t height, bool waitVsync, uint64_t *frameOut,
                                          uint32_t dcnPixFmt) {
    if (!mmioVirt_ || !mcAddr) return kIOReturnNotReady;
    IOLockLock(flipLock_);

    const uint32_t fBefore = readOtgFrameCount();
    // Atomic OTG master update lock -> program HUBP0/CNVC0 format, pitch & primary surface MC address -> unlock
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 1u);
    if (dcnPixFmt != 0u) {
        if (curDcnPixFmt_ == 0u)
            curDcnPixFmt_ = rdReg(phxhw::kRegHubp0SurfConfig) & 0x7Fu;
        if (dcnPixFmt != curDcnPixFmt_) {
            const uint32_t sc = rdReg(phxhw::kRegHubp0SurfConfig);
            wrReg(phxhw::kRegHubp0SurfConfig, (sc & ~0x7Fu) | (dcnPixFmt & 0x7Fu));
            const uint32_t cf = rdReg(phxhw::kRegCnvc0SurfPixFmt);
            wrReg(phxhw::kRegCnvc0SurfPixFmt, (cf & ~0x7Fu) | (dcnPixFmt & 0x7Fu));
            curDcnPixFmt_ = dcnPixFmt;
        }
    }
    if (pitchPixels >= 64u)
        wrReg(phxhw::kRegHubpreq0SurfPitch, pitchPixels - 1u);
    wrReg(phxhw::kRegHubpreq0PrimAddrHi, static_cast<uint32_t>(mcAddr >> 32));
    wrReg(phxhw::kRegHubpreq0PrimAddrLo, static_cast<uint32_t>(mcAddr));
    wrReg(phxhw::kRegOtg0MasterUpdateLock, 0u);

    if (waitVsync) {
        for (int i = 0; i < 400; i++) {
            if (readOtgFrameCount() != fBefore) break;
            IODelay(50);
        }
    }
    const uint32_t fAfter = readOtgFrameCount();
    if (width)  display_.width = width;
    if (height) display_.height = height;
    if (pitchPixels) display_.bytesPerRow = pitchPixels * 4u;
    OSIncrementAtomic(&gPhxFlips);

    if (frameOut) *frameOut = fAfter;
    IOLockUnlock(flipLock_);
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::mapGartScanoutSlot(uint32_t slot, const uint64_t *physPages, uint64_t numPages,
                                          uint64_t *gartVaOut) {
    // 5 dedicated 24 MiB GART scanout slots covering pages 2048..32767 (120 MiB inside 128 MiB GART)
    static constexpr uint32_t kNumSlots  = 5u;
    static constexpr uint64_t kSlotPages = 6144ull; // 24 MiB (> 2880x1800x4 = 5063 pages)
    if (!dcnGartReady_ || slot >= kNumSlots || !physPages || !numPages || numPages > kSlotPages || !fbVirt_ || !gartVaOut)
        return kIOReturnBadArgument;

    IOLockLock(flipLock_);
    const uint64_t basePage = 2048ull + static_cast<uint64_t>(slot) * kSlotPages;
    const uint64_t slotVa   = 0x7FFF00000000ull + basePage * 4096ull;
    // Never rewrite PTEs while HUBP0 is actively scanning out this exact GART slot
    const uint64_t inuseAddr = (static_cast<uint64_t>(rdReg(phxhw::kRegHubpreq0InuseHi)) << 32) |
                               rdReg(phxhw::kRegHubpreq0InuseLo);
    if (inuseAddr >= slotVa && inuseAddr < slotVa + kSlotPages * 4096ull) {
        const uint32_t f0 = readOtgFrameCount();
        for (int i = 0; i < 200; i++) {
            if (readOtgFrameCount() != f0) break;
            IODelay(50);
        }
    }
    volatile uint32_t *pt = reinterpret_cast<volatile uint32_t *>(fbVirt_ + 0x2400000ull);
    const uint64_t pteFlags = phxhw::kPteValid | phxhw::kPteSystem | phxhw::kPteSnooped |
                              phxhw::kPteExecutable | phxhw::kPteReadable | phxhw::kPteMtypeUc;
    for (uint64_t i = 0; i < numPages; i++) {
        const uint64_t pte = (physPages[i] & 0x0000FFFFFFFFF000ull) | pteFlags;
        const uint64_t idx = basePage + i;
        pt[idx * 2]     = static_cast<uint32_t>(pte);
        pt[idx * 2 + 1] = static_cast<uint32_t>(pte >> 32);
    }
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();
    flushMmhubTlb(0u);
    flushVmidTlb(0u);
    IOLockUnlock(flipLock_);

    *gartVaOut = slotVa;
    return kIOReturnSuccess;
}

IOReturn PhxGPUDevice::mapAndFlipPages(const uint64_t *physPages, uint64_t numPages,
                                       uint32_t pitchPixels, uint32_t width, uint32_t height,
                                       bool waitVsync, uint64_t *frameOut) {
    const uint32_t slot = (gartFlipSlot_ = (gartFlipSlot_ + 1u) % 5u);
    uint64_t gartVa = 0;
    IOReturn ret = mapGartScanoutSlot(slot, physPages, numPages, &gartVa);
    if (ret != kIOReturnSuccess) return ret;
    return flipPrimarySurface(gartVa, pitchPixels, width, height, waitVsync, frameOut, 8u);
}

uint32_t PhxGPUDevice::allocClientId() {
    return static_cast<uint32_t>(OSIncrementAtomic(reinterpret_cast<SInt32 *>(&nextClientId_)));
}

void PhxGPUDevice::getGpuInfo(PhxGpuInfo &out, uint32_t clientId) const {
    bzero(&out, sizeof(out));
    out.abi_version = PHX_GPU_ABI_VERSION;
    out.vendor_id   = vendorId_;
    out.device_id   = deviceId_;
    out.rev_id      = revId_;
    out.ring_mask   = (rings_[PHX_RING_COMPUTE].ready ? PHX_RING_MASK_COMPUTE : 0u) |
                      (rings_[PHX_RING_GFX].ready     ? PHX_RING_MASK_GFX     : 0u) |
                      (rings_[PHX_RING_VCN].ready     ? PHX_RING_MASK_VCN     : 0u);
    out.client_id   = clientId;
    out.edp_width   = display_.width;
    out.edp_height  = display_.height;
    out.edp_millihz = display_.millihz;
    out.num_cu      = numCu_;
    out.fb_mc_base  = fbMcBase_;
    out.fb_size     = fbSize_;
    out.gart_va     = 0x7FFF00000000ull;
    out.va_start    = PhxGpuVmSpace::kVaStart;
    out.va_end      = PhxGpuVmSpace::kVaEnd;
}

// ---- Bring-up Worker Thread ---------------------------------------------------------------------

void PhxGPUDevice::bringupThreadEntry(thread_call_param_t param0, thread_call_param_t) {
    PhxGPUDevice *self = static_cast<PhxGPUDevice *>(param0);
    if (self) self->runBringupWorker();
}

void PhxGPUDevice::runBringupWorker() {
    gPhxStage = 1; // Waiting for IOBSD resource
    if (OSDictionary *bsdMatch = resourceMatching("IOBSD")) {
        IOService *bsd = waitForMatchingService(bsdMatch, 60ull * kSecondScale);
        bsdMatch->release();
        if (bsd) bsd->release();
    }
    if (stopping_) return;
    IOSleep(1000);

    gPhxStage = 2; // Waiting for /Users/Shared/gpu/fw on Data volume
    char probePath[160];
    snprintf(probePath, sizeof(probePath), "%s/%s", PhxFwCache::kFwDir, PhxFwCache::blobName(kPhxFwToc));
    for (int i = 0; i < 450 && !stopping_; i++) {
        if (PhxFwCache::fileExists(probePath)) break;
        IOSleep(100);
    }
    if (stopping_) return;

    if (!fwCache_.loadAll()) {
        gPhxStage = -1;
        IOLog("PhxGPU: firmware cache load failed — hardware bring-up deferred\n");
        return;
    }
    gPhxStage = 3; // Firmware cached in wired kernel RAM

    if (bringupAll(false)) {
        hwBooted_ = true;
        gPhxBooted = 2;
        gPhxStage = 10;
        IOLog("PhxGPU: pure in-kernel RDNA3 bring-up complete (rings=0x%x edp=%u.%03u Hz)\n",
              (rings_[0].ready ? 1u : 0u) | (rings_[1].ready ? 2u : 0u) | (rings_[2].ready ? 4u : 0u),
              display_.millihz / 1000u, display_.millihz % 1000u);
    } else {
        IOLog("PhxGPU: hardware bring-up FAILED at stage %d\n", gPhxStage);
    }
}

// Include our pure in-kernel RDNA3 bring-up implementation
#include "PhxKernelBringup.h"

// ---- PhxGPUUserClient ---------------------------------------------------------------------------

OSDefineMetaClassAndStructors(PhxGPUUserClient, IOUserClient)

bool PhxGPUUserClient::initWithTask(task_t owningTask, void *securityID, UInt32 type, OSDictionary *properties) {
    if (!IOUserClient::initWithTask(owningTask, securityID, type, properties))
        return false;
    task_ = owningTask;
    return true;
}

bool PhxGPUUserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider)) return false;
    if (!dev_) dev_ = OSDynamicCast(PhxGPUDevice, provider);
    if (!dev_) return false;

    boLock_ = IOLockAlloc();
    bos_ = static_cast<PhxClientBo *>(IOMalloc(kMaxClientBos * sizeof(PhxClientBo)));
    if (!boLock_ || !bos_ || !vm_.init()) {
        stop(provider);
        return false;
    }
    bzero(bos_, kMaxClientBos * sizeof(PhxClientBo));
    clientId_ = dev_->allocClientId();
    return true;
}

void PhxGPUUserClient::stop(IOService *provider) {
    freeAllBos();
    if (dev_) dev_->detachVmSpace(&vm_);
    vm_.destroy();
    if (bos_)    { IOFree(bos_, kMaxClientBos * sizeof(PhxClientBo)); bos_ = nullptr; }
    if (boLock_) { IOLockFree(boLock_); boLock_ = nullptr; }
    dev_ = nullptr;
    IOUserClient::stop(provider);
}

IOReturn PhxGPUUserClient::clientClose() {
    terminate();
    return kIOReturnSuccess;
}

void PhxGPUUserClient::releaseBo(PhxClientBo &bo) {
    if (!bo.inUse) return;
    if (bo.gpuVa && bo.numPages)
        vm_.unmapPages(bo.gpuVa, bo.numPages);
    if (bo.physPages) {
        IOFree(bo.physPages, bo.numPages * sizeof(uint64_t));
        bo.physPages = nullptr;
    }
    if (bo.memDesc) {
        if (bo.prepared) bo.memDesc->complete(kIODirectionInOut);
        bo.memDesc->release();
        bo.memDesc = nullptr;
    }
    if (bo.vramOff && dev_) {
        dev_->freeVramBlock(bo.vramOff, bo.size);
        dev_->accountBoBytes(0, -static_cast<int64_t>(bo.size));
    } else if (bo.size && dev_) {
        dev_->accountBoBytes(-static_cast<int64_t>(bo.size), 0);
    }
    bzero(&bo, sizeof(bo));
}

void PhxGPUUserClient::freeAllBos() {
    if (!bos_ || !boLock_) return;
    IOLockLock(boLock_);
    for (uint32_t i = 0; i < kMaxClientBos; i++)
        if (bos_[i].inUse) releaseBo(bos_[i]);
    IOLockUnlock(boLock_);
}

PhxClientBo *PhxGPUUserClient::findBo(uint32_t handle) {
    if (!bos_ || !handle) return nullptr;
    for (uint32_t i = 0; i < kMaxClientBos; i++)
        if (bos_[i].inUse && bos_[i].handle == handle) return &bos_[i];
    return nullptr;
}

static bool extractPhysPages(IOMemoryDescriptor *md, uint64_t numPages, uint64_t **pagesOut) {
    uint64_t *pages = static_cast<uint64_t *>(IOMalloc(numPages * sizeof(uint64_t)));
    if (!pages) return false;
    IOByteCount off = 0;
    for (uint64_t p = 0; p < numPages; p++, off += 4096u) {
        IOByteCount segLen = 0;
        IOPhysicalAddress pa = md->getPhysicalSegment(off, &segLen, kIOMemoryMapperNone);
        if (!pa) {
            IOFree(pages, numPages * sizeof(uint64_t));
            return false;
        }
        pages[p] = static_cast<uint64_t>(pa) & 0x0000FFFFFFFFF000ull;
    }
    *pagesOut = pages;
    return true;
}

IOReturn PhxGPUUserClient::opGetInfo(IOExternalMethodArguments *args) {
    if (!args->structureOutput || args->structureOutputSize < sizeof(PhxGpuInfo))
        return kIOReturnBadArgument;
    PhxGpuInfo info;
    dev_->getGpuInfo(info, clientId_);
    memcpy(args->structureOutput, &info, sizeof(info));
    args->structureOutputSize = sizeof(info);
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opAllocBo(IOExternalMethodArguments *args) {
    if (!args->structureInput || args->structureInputSize < sizeof(PhxAllocBoIn) ||
        !args->structureOutput || args->structureOutputSize < sizeof(PhxAllocBoOut))
        return kIOReturnBadArgument;

    PhxAllocBoIn in;
    memcpy(&in, args->structureInput, sizeof(in));
    if (!in.size || in.size > (256ull << 20)) return kIOReturnBadArgument;

    const uint64_t alignedSize = (in.size + 4095ull) & ~4095ull;
    const uint64_t numPages = alignedSize >> 12;
    const uint64_t align = (in.align >= 4096ull) ? in.align : 4096ull;
    const bool isVram = (in.flags & PHX_BO_VRAM_LOCAL) != 0;

    uint64_t pteFlags = phxhw::kPteValid | phxhw::kPteReadable | phxhw::kPteWriteable;
    if (in.flags & PHX_BO_EXECUTABLE) pteFlags |= phxhw::kPteExecutable;
    pteFlags |= (in.flags & PHX_BO_UNCACHED) ? phxhw::kPteMtypeUc : phxhw::kPteMtypeNc;
    if (!isVram) pteFlags |= phxhw::kPteSystem | phxhw::kPteSnooped;

    IOLockLock(boLock_);
    PhxClientBo *slot = nullptr;
    for (uint32_t i = 0; i < kMaxClientBos; i++) {
        if (!bos_[i].inUse) { slot = &bos_[i]; break; }
    }
    if (!slot) { IOLockUnlock(boLock_); return kIOReturnNoSpace; }

    uint64_t gpuVa = (in.flags & PHX_BO_FIXED_VA) ? (in.fixed_gpu_va & ~0xFFFull) : vm_.allocVa(alignedSize, align);
    if (!gpuVa) { IOLockUnlock(boLock_); return kIOReturnNoMemory; }

    if (isVram) {
        uint64_t vramOff = 0;
        if (!dev_->allocVramBlock(alignedSize, align, vramOff)) {
            IOLockUnlock(boLock_);
            return kIOReturnNoMemory;
        }
        IOMemoryDescriptor *fbDesc = dev_->fbApertureDescriptor();
        IOMemoryDescriptor *sub = fbDesc ? IOSubMemoryDescriptor::withSubRange(fbDesc, vramOff, alignedSize, kIODirectionInOut) : nullptr;
        if (!sub || !vm_.mapContiguous(gpuVa, dev_->fbMcBase() + vramOff, numPages, pteFlags)) {
            if (sub) sub->release();
            dev_->freeVramBlock(vramOff, alignedSize);
            IOLockUnlock(boLock_);
            return kIOReturnNoMemory;
        }
        slot->inUse    = true;
        slot->handle   = nextHandle_++;
        slot->flags    = in.flags;
        slot->gpuVa    = gpuVa;
        slot->size     = alignedSize;
        slot->vramOff  = vramOff;
        slot->memDesc  = sub;
        slot->prepared = false;
        slot->numPages = numPages;
        dev_->accountBoBytes(0, static_cast<int64_t>(alignedSize));
    } else {
        IOBufferMemoryDescriptor *md = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
            kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared,
            alignedSize, 0x0000FFFFFFFFF000ull);
        if (!md || md->prepare(kIODirectionInOut) != kIOReturnSuccess) {
            if (md) md->release();
            IOLockUnlock(boLock_);
            return kIOReturnNoMemory;
        }
        bzero(md->getBytesNoCopy(), alignedSize);
        uint64_t *pages = nullptr;
        if (!extractPhysPages(md, numPages, &pages) || !vm_.mapPages(gpuVa, pages, numPages, pteFlags)) {
            if (pages) IOFree(pages, numPages * sizeof(uint64_t));
            md->complete(kIODirectionInOut);
            md->release();
            IOLockUnlock(boLock_);
            return kIOReturnNoMemory;
        }
        slot->inUse     = true;
        slot->handle    = nextHandle_++;
        slot->flags     = in.flags;
        slot->gpuVa     = gpuVa;
        slot->size      = alignedSize;
        slot->memDesc   = md;
        slot->prepared  = true;
        slot->physPages = pages;
        slot->numPages  = numPages;
        dev_->accountBoBytes(static_cast<int64_t>(alignedSize), 0);
    }

    PhxAllocBoOut out;
    out.bo_handle = slot->handle;
    out.mmap_type = slot->handle;
    out.gpu_va    = slot->gpuVa;
    out.size      = slot->size;
    IOLockUnlock(boLock_);

    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opFreeBo(IOExternalMethodArguments *args) {
    if (args->scalarInputCount < 1) return kIOReturnBadArgument;
    const uint32_t handle = static_cast<uint32_t>(args->scalarInput[0]);
    IOLockLock(boLock_);
    PhxClientBo *bo = findBo(handle);
    if (!bo) { IOLockUnlock(boLock_); return kIOReturnNotFound; }
    releaseBo(*bo);
    IOLockUnlock(boLock_);
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opImportUserptr(IOExternalMethodArguments *args) {
    if (!args->structureInput || args->structureInputSize < sizeof(PhxImportUserptrIn) ||
        !args->structureOutput || args->structureOutputSize < sizeof(PhxImportUserptrOut))
        return kIOReturnBadArgument;

    PhxImportUserptrIn in;
    memcpy(&in, args->structureInput, sizeof(in));
    if (!in.user_va || !in.size || in.size > (256ull << 20)) return kIOReturnBadArgument;

    const uint64_t pageOff     = in.user_va & 0xFFFull;
    const uint64_t alignedVa   = in.user_va & ~0xFFFull;
    const uint64_t alignedSize = ((in.size + pageOff) + 4095ull) & ~4095ull;
    const uint64_t numPages    = alignedSize >> 12;

    IODirection dir = kIODirectionInOut;
    IOMemoryDescriptor *md = IOMemoryDescriptor::withAddressRange(
        static_cast<mach_vm_address_t>(alignedVa), alignedSize, dir, task_);
    if (!md || md->prepare(dir) != kIOReturnSuccess) {
        if (md) md->release();
        // Retry read-only for PROT_READ mmap'd buffers (e.g. QuartzCore glyph/image caches)
        dir = kIODirectionOut;
        md = IOMemoryDescriptor::withAddressRange(
            static_cast<mach_vm_address_t>(alignedVa), alignedSize, dir, task_);
        if (!md || md->prepare(dir) != kIOReturnSuccess) {
            if (md) md->release();
            return kIOReturnVMError;
        }
    }

    uint64_t *pages = nullptr;
    if (!extractPhysPages(md, numPages, &pages)) {
        md->complete(dir);
        md->release();
        return kIOReturnNoMemory;
    }

    uint64_t pteFlags = phxhw::kPteValid | phxhw::kPteSystem | phxhw::kPteSnooped |
                        phxhw::kPteReadable | phxhw::kPteMtypeNc;
    if (dir == kIODirectionInOut) pteFlags |= phxhw::kPteWriteable;
    if (in.flags & PHX_BO_EXECUTABLE) pteFlags |= phxhw::kPteExecutable;

    IOLockLock(boLock_);
    PhxClientBo *slot = nullptr;
    for (uint32_t i = 0; i < kMaxClientBos; i++) {
        if (!bos_[i].inUse) { slot = &bos_[i]; break; }
    }
    uint64_t gpuVa = slot ? vm_.allocVa(alignedSize, 4096ull) : 0;
    if (!slot || !gpuVa || !vm_.mapPages(gpuVa, pages, numPages, pteFlags)) {
        IOLockUnlock(boLock_);
        IOFree(pages, numPages * sizeof(uint64_t));
        md->complete(kIODirectionInOut);
        md->release();
        return kIOReturnNoMemory;
    }

    slot->inUse     = true;
    slot->handle    = nextHandle_++;
    slot->flags     = in.flags | PHX_BO_HOST_COHERENT;
    slot->gpuVa     = gpuVa;
    slot->size      = alignedSize;
    slot->memDesc   = md;
    slot->prepared  = true;
    slot->physPages = pages;
    slot->numPages  = numPages;
    dev_->accountBoBytes(static_cast<int64_t>(alignedSize), 0);

    PhxImportUserptrOut out;
    out.bo_handle = slot->handle;
    out.reserved  = 0;
    out.gpu_va    = gpuVa + pageOff;
    out.size      = in.size;
    IOLockUnlock(boLock_);

    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opSubmit(IOExternalMethodArguments *args) {
    if (!args->structureInput || args->structureInputSize < sizeof(PhxSubmitIn) ||
        !args->structureOutput || args->structureOutputSize < sizeof(PhxSubmitOut))
        return kIOReturnBadArgument;

    PhxSubmitIn in;
    memcpy(&in, args->structureInput, sizeof(in));
    uint64_t seq = 0; uint32_t vmid = 0;
    IOReturn r = dev_->submitIbs(&vm_, in.ring, in.ibs, in.num_ibs, seq, vmid);
    if (r != kIOReturnSuccess) return r;

    PhxSubmitOut out;
    out.fence_seq = seq;
    out.vmid_used = vmid;
    out.reserved  = 0;
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opWaitFence(IOExternalMethodArguments *args) {
    if (!args->structureInput || args->structureInputSize < sizeof(PhxWaitFenceIn) ||
        !args->structureOutput || args->structureOutputSize < sizeof(PhxWaitFenceOut))
        return kIOReturnBadArgument;

    PhxWaitFenceIn in;
    memcpy(&in, args->structureInput, sizeof(in));
    uint64_t done = 0; uint32_t elapsed = 0; bool to = false;
    IOReturn r = dev_->waitFence(in.ring, in.fence_seq, in.timeout_us, done, elapsed, to);

    PhxWaitFenceOut out;
    out.completed_seq = done;
    out.elapsed_us    = elapsed;
    out.timed_out     = to ? 1u : 0u;
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return r;
}

IOReturn PhxGPUUserClient::opQueryFence(IOExternalMethodArguments *args) {
    if (args->scalarInputCount < 1 || args->scalarOutputCount < 1)
        return kIOReturnBadArgument;
    args->scalarOutput[0] = dev_->queryFence(static_cast<uint32_t>(args->scalarInput[0]));
    args->scalarOutputCount = 1;
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::opFlipScanout(IOExternalMethodArguments *args) {
    if (!args->structureInput || args->structureInputSize < sizeof(PhxFlipScanoutIn) ||
        !args->structureOutput || args->structureOutputSize < sizeof(PhxFlipScanoutOut))
        return kIOReturnBadArgument;

    PhxFlipScanoutIn in;
    memcpy(&in, args->structureInput, sizeof(in));
    const uint32_t pitchPx = in.bytes_per_row ? (in.bytes_per_row / 4u) : in.width;

    IOLockLock(boLock_);
    PhxClientBo *bo = findBo(in.bo_handle);
    if (!bo) { IOLockUnlock(boLock_); return kIOReturnNotFound; }

    uint64_t frame = 0;
    IOReturn r = kIOReturnError;
    if (bo->vramOff) {
        const uint64_t mc = dev_->fbMcBase() + bo->vramOff;
        IOLockUnlock(boLock_);
        r = dev_->flipPrimarySurface(mc, pitchPx, in.width, in.height, in.wait_vsync != 0, &frame);
    } else if (bo->physPages && bo->numPages) {
        // Hold boLock only while copying page list into GART
        r = dev_->mapAndFlipPages(bo->physPages, bo->numPages, pitchPx, in.width, in.height, in.wait_vsync != 0, &frame);
        IOLockUnlock(boLock_);
    } else {
        IOLockUnlock(boLock_);
    }

    PhxFlipScanoutOut out{ frame, static_cast<uint32_t>(r), 0 };
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return r;
}

IOReturn PhxGPUUserClient::opFlushTlb(IOExternalMethodArguments *) {
    // Next submit automatically flushes if dirty; mark dirty now
    return kIOReturnSuccess;
}

IOReturn PhxGPUUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                                          IOExternalMethodDispatch *, OSObject *, void *) {
    if (!dev_) return kIOReturnNotAttached;
    switch (selector) {
        case PHX_UC_GET_INFO:       return opGetInfo(args);
        case PHX_UC_ALLOC_BO:       return opAllocBo(args);
        case PHX_UC_FREE_BO:        return opFreeBo(args);
        case PHX_UC_IMPORT_USERPTR: return opImportUserptr(args);
        case PHX_UC_SUBMIT:         return opSubmit(args);
        case PHX_UC_WAIT_FENCE:     return opWaitFence(args);
        case PHX_UC_QUERY_FENCE:    return opQueryFence(args);
        case PHX_UC_FLIP_SCANOUT:   return opFlipScanout(args);
        case PHX_UC_FLUSH_TLB:      return opFlushTlb(args);
        default:                    return kIOReturnUnsupported;
    }
}

IOReturn PhxGPUUserClient::clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) {
    IOLockLock(boLock_);
    PhxClientBo *bo = findBo(type);
    if (!bo || !bo->memDesc) {
        IOLockUnlock(boLock_);
        return kIOReturnNotFound;
    }
    bo->memDesc->retain();
    *memory = bo->memDesc;
    *options = bo->vramOff ? kIOMapWriteCombineCache : kIOMapDefaultCache;
    IOLockUnlock(boLock_);
    return kIOReturnSuccess;
}
