//
//  PhxKernelBringup.h — Pure in-kernel AMD Phoenix (RDNA3 / Radeon 780M) hardware bring-up.
//  Pure in-kernel PSP/RLC/SMU, GART + MES + Compute/GFX queues,
//  DMCUB + 4-lane eDP 120 Hz, and MMHUB + VCN 4.0.2 unified queue
//  directly inside PhxGPUDevice (included by PhxGPU.cpp).
//
#ifndef PHX_KERNEL_BRINGUP_H
#define PHX_KERNEL_BRINGUP_H

#include "mes_v11_api_def.h"
// GFX11 CSB built dynamically from AMD MIT clearstate_gfx11.h via buildGfx11Csb()

namespace phxkb {

static inline uint32_t le32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
static inline void put32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

static constexpr uint32_t kSeg0(uint32_t o) { return 0x1260u + o; }
static constexpr uint32_t kSeg1(uint32_t o) { return 0xA000u + o; }

// VRAM carve-out layout for RDNA3 queues, DMCUB, and VCN (inside 256 MiB BAR0)
static constexpr uint64_t kGartVa    = 0x7FFF00000000ull;
static constexpr uint64_t kGartPtOff = 0x2400000ull;
static constexpr uint64_t kGartPages = 32768ull;

static constexpr uint64_t kKiqRing   = 0x2500000ull;
static constexpr uint64_t kKiqWb     = 0x2501000ull;
static constexpr uint64_t kKiqMqd    = 0x2502000ull;
static constexpr uint64_t kKiqEop    = 0x2503000ull;

static constexpr uint64_t kSchRing   = 0x2510000ull;
static constexpr uint64_t kSchWb     = 0x2511000ull;
static constexpr uint64_t kSchMqd    = 0x2512000ull;
static constexpr uint64_t kSchEop    = 0x2513000ull;
static constexpr uint64_t kTestBuf   = 0x2520000ull;

static constexpr uint64_t kCmpRing   = 0x2540000ull;
static constexpr uint64_t kCmpWb     = 0x2541000ull;
static constexpr uint64_t kCmpMqd    = 0x2542000ull;
static constexpr uint64_t kCmpEop    = 0x2543000ull;
static constexpr uint64_t kCmpFence  = 0x2550000ull;

static constexpr uint64_t kGfxRing   = 0x2570000ull;
static constexpr uint32_t kGfxRdw    = 2048u;
static constexpr uint64_t kGfxWb     = 0x2574000ull;
static constexpr uint64_t kGfxMqd    = 0x2575000ull;
static constexpr uint64_t kGfxCsb    = 0x2576000ull;
static constexpr uint64_t kGfxFence  = 0x2580000ull;
static constexpr uint64_t kDummyFaultPage = 0x2590000ull;
static constexpr uint32_t kGfxDb     = 0x116u;

static constexpr uint64_t kDmubVram  = 0x06000000ull;

// VCN 4.0.2 BAR0 layout (88..96 MiB window)
static constexpr uint64_t kVcnVramBase = 0x05800000ull;
static constexpr uint64_t kVcnStackOff = kVcnVramBase + 0x000000ull;
static constexpr uint32_t kVcnStackSz  = 128u * 1024u;
static constexpr uint64_t kVcnCtxOff   = kVcnVramBase + 0x020000ull;
static constexpr uint32_t kVcnCtxSz    = 512u * 1024u;
static constexpr uint64_t kVcnFwShOff  = kVcnVramBase + 0x0A0000ull;
static constexpr uint64_t kVcnRingOff  = kVcnVramBase + 0x0A1000ull;
static constexpr uint32_t kVcnRingDw   = 1024u;
static constexpr uint64_t kVcnFenceOff = kVcnVramBase + 0x0A2000ull;
static constexpr uint64_t kVcnIbOff    = kVcnVramBase + 0x0A3000ull;
static constexpr uint64_t kVcnMsgOff   = kVcnVramBase + 0x0A4000ull;
static constexpr uint64_t kVcnFwLogOff = kVcnVramBase + 0x0A8000ull;
static constexpr uint32_t kVcnDbIndex  = 0x312u;

struct Vcn4FwShared {
    uint32_t present_flag_0;
    uint8_t  pad[12];
    uint8_t  sq_is_enabled;
    uint8_t  sq_queue_mode;
    uint8_t  sq_queue_status;
    uint8_t  sq_pad[5];
    uint8_t  pad1[8];
    uint8_t  fw_log_is_enabled;
    uint8_t  fw_log_pad[3];
    uint32_t fw_log_addr_lo;
    uint32_t fw_log_addr_hi;
    uint32_t fw_log_size;
    uint8_t  pad2[20];
    uint32_t rb_enabled_flags;
    uint32_t rb_words[12];
    uint8_t  smu_interface_type;
    uint8_t  smu_pad[3];
    uint8_t  drm_key_method;
    uint8_t  drm_key_res[3];
    uint8_t  pad3[9];
    uint8_t  decouple_is_enabled;
    uint8_t  decouple_res[7];
};

// DCN 3.1.4 / eDP 120 Hz register indices
enum : uint32_t {
    kDcnS            = 0x34c0u,
    kAux0            = kDcnS + 0x1f50u,
    kAuxSwCtl        = 1u,
    kAuxArb          = 2u,
    kAuxIrq          = 3u,
    kAuxStatus       = 4u,
    kAuxData         = 6u,

    kRegRegion5Off   = kDcnS + 0x0198u,
    kRegRegion5OffHi = kDcnS + 0x0199u,
    kRegRegion5Top   = kDcnS + 0x01a2u,
    kRegCw3Base      = kDcnS + 0x01a8u,
    kRegCw4Base      = kDcnS + 0x01a9u,
    kRegCw5Base      = kDcnS + 0x01aau,
    kRegCw6Base      = kDcnS + 0x01abu,
    kRegCw3Top       = kDcnS + 0x01b0u,
    kRegCw4Top       = kDcnS + 0x01b1u,
    kRegCw5Top       = kDcnS + 0x01b2u,
    kRegCw6Top       = kDcnS + 0x01b3u,
    kRegCw4Off       = kDcnS + 0x01bdu,
    kRegCw4OffHi     = kDcnS + 0x01beu,
    kRegCw5Off       = kDcnS + 0x01bfu,
    kRegCw5OffHi     = kDcnS + 0x01c0u,
    kRegCw6Off       = kDcnS + 0x01c1u,
    kRegCw6OffHi     = kDcnS + 0x01c2u,
    kRegInbox1Base   = kDcnS + 0x01d4u,
    kRegInbox1Size   = kDcnS + 0x01d5u,
    kRegInbox1Wptr   = kDcnS + 0x01d6u,
    kRegInbox1Rptr   = kDcnS + 0x01d7u,
    kRegOutbox0Base  = kDcnS + 0x01d8u,
    kRegOutbox0Size  = kDcnS + 0x01d9u,
    kRegOutbox0Wptr  = kDcnS + 0x01dau,
    kRegOutbox0Rptr  = kDcnS + 0x01dbu,
    kRegOutbox1Base  = kDcnS + 0x01dcu,
    kRegOutbox1Size  = kDcnS + 0x01ddu,
    kRegOutbox1Wptr  = kDcnS + 0x01deu,
    kRegOutbox1Rptr  = kDcnS + 0x01dfu,
    kRegScratch0     = kDcnS + 0x01e3u,
    kRegScratch15    = kDcnS + 0x01f2u,
    kRegDmubCntl     = kDcnS + 0x01f6u,
    kRegGpintDataIn1 = kDcnS + 0x01f8u,
    kRegDmubCntl2    = kDcnS + 0x0200u,
    kRegMmhubbubSrst = kDcnS + 0x0342u,

    kRegDentist      = 0x00124u,
    kRegPixDiv       = 0x0012fu,
    kRegOtg0Phase    = 0x00141u,
    kRegHubp0Cntl    = 0x03ab3u,
    kRegOptcGlb      = 0x04f8au,
    kRegOtg0Frame    = 0x0500cu,

    kRegDig0Fifo     = 0x05551u,
    kRegDig0BeCtl    = 0x05571u,
    kRegDig0BeEn     = 0x05572u,

    kRegDp0Link      = 0x055c8u,
    kRegDp0PixFmt    = 0x055c9u,
    kRegDp0Config    = 0x055cbu,
    kRegDp0Stream    = 0x055ccu,
    kRegDp0Steer     = 0x055cdu,
    kRegDp0IntCtl    = 0x055cfu,
    kRegDp0VidTim    = 0x055d0u,
    kRegDp0VidM      = 0x055d2u,
    kRegDp0Framing   = 0x055d3u,
    kRegDp0Dphy      = 0x055d7u,
    kRegDp0Tps       = 0x055d8u,
    kRegDp0Prbs      = 0x055ddu,
    kRegDp0Scram     = 0x055deu,

    // DAL SMU mailbox (MP1 C2PMSG_67/83/91 — separate from PMFW mailbox 0x16282/92/9A)
    kRegDalSmuMsg    = 0x16283u,
    kRegDalSmuArg    = 0x16293u,
    kRegDalSmuResp   = 0x1629bu,
};

// VCN 4.0.2 register offsets (base 0x7E00)
enum : uint32_t {
    kVcnBase              = 0x7E00u,
    kVcnPgfsmConfig       = 0x0000u,
    kVcnPgfsmStatus       = 0x0001u,
    kVcnPowerStatus       = 0x0002u,
    kVcnDpgPause          = 0x0014u,
    kVcnGfx10AddrConfig   = 0x0042u,
    kVcnRb1DbCtrl         = 0x0072u,
    kVcnRbEnable          = 0x0085u,
    kVcnRbRptr            = 0x00acu,
    kVcnRbWptr            = 0x00adu,
    kVcnMastIntEn         = 0x00e1u,
    kVcnRbBaseLo          = 0x00eau,
    kVcnRbBaseHi          = 0x00ebu,
    kVcnRbSize            = 0x00ecu,
    kVcnStatus            = 0x0143u,
    kVcnVcpuCacheOff0     = 0x0180u,
    kVcnVcpuCacheSz0      = 0x0181u,
    kVcnVcpuCacheOff1     = 0x0182u,
    kVcnVcpuCacheSz1      = 0x0183u,
    kVcnVcpuCacheOff2     = 0x0184u,
    kVcnVcpuCacheSz2      = 0x0185u,
    kVcnVcpuNcOff0        = 0x0192u,
    kVcnVcpuNcSz0         = 0x0193u,
    kVcnVcpuCntl          = 0x0196u,
    kVcnMpcCntl           = 0x01d4u,
    kVcnMpcSetMuxA0       = 0x01d6u,
    kVcnMpcSetMuxB0       = 0x01d8u,
    kVcnMpcSetMux         = 0x01dau,
    kVcnLmiVcpuNc0Lo      = 0x0240u,
    kVcnLmiVcpuNc0Hi      = 0x0241u,
    kVcnLmiVcpuCache0Lo   = 0x0244u,
    kVcnLmiVcpuCache0Hi   = 0x0245u,
    kVcnLmiVcpuCache1Lo   = 0x0270u,
    kVcnLmiVcpuCache1Hi   = 0x0271u,
    kVcnLmiVcpuCache2Lo   = 0x0274u,
    kVcnLmiVcpuCache2Hi   = 0x0275u,
    kVcnLmiCtrl2          = 0x02aeu,
    kVcnLmiCtrl           = 0x02b0u,
};

static inline uint32_t vcnDpgOff(uint32_t reg) {
    const uint32_t addr = (kVcnBase + reg) << 2;
    const uint32_t low = addr & 0xFFFFFu;
    uint32_t internal;
    if (low >= 0x1FB00u && low < 0x1FB00u + 0x2600u)
        internal = (low - 0x1FB00u);
    else if (low >= 0x1F800u && low < 0x1F800u + 0x600u)
        internal = (low - 0x1F800u) + 0x30000u;
    else
        internal = low;
    return internal >> 2;
}

} // namespace phxkb

// ---- PhxGPU pure-kernel bring-up helpers & methods ---------------------------------------------------

inline void PhxGPUDevice::grbmSelect(uint32_t me, uint32_t pipe, uint32_t queue, uint32_t vmid) const {
    wrReg(phxkb::kSeg1(0x900u), pipe | (me << 2) | (vmid << 4) | (queue << 8));
    (void)rdReg(phxkb::kSeg1(0x900u));
}

bool PhxGPUDevice::stageAndLoadFw(PhxFwId id, uint32_t fileOff, uint32_t len, uint32_t fwType, uint32_t fwBufOff, uint64_t *tmrAddrOut) {
    const PhxFwBlob &b = fwCache_.get(id);
    if (!b.data || fileOff + len > b.size) {
        IOLog("PhxGPU: kbStageAndLoadFw bad slice id=%u off=%u len=%u size=%u\n", id, fileOff, len, b.size);
        return false;
    }
    IOReturn r = pspStageFirmware(fwBufOff, b.data + fileOff, len);
    if (r != kIOReturnSuccess) {
        IOLog("PhxGPU: fwStage failed id=%u r=0x%x\n", id, r);
        return false;
    }
    uint64_t out[4] = {};
    r = pspLoadIpFw(fwType, fwBufOff, len, out);
    if (r != kIOReturnSuccess || out[0] != 0) {
        IOLog("PhxGPU: loadIpFw type=%u id=%u failed r=0x%x status=0x%llx\n",
              fwType, id, r, static_cast<unsigned long long>(out[0]));
        return false;
    }
    if (tmrAddrOut)
        *tmrAddrOut = (out[3] << 32) | (out[2] & 0xFFFFFFFFull);
    return true;
}

// ---- Stage A2a: PSP + RLC + SMU (bringup5.sh) ------------------------------------------------------------
bool PhxGPUDevice::bringupPspSmu() {
    if (!mmioVirt_ || !fbVirt_ || !fbPhys_ || !fbMcBase_ ||
        (fbPhys_ & 0xFFFFFFull) || (fbMcBase_ & 0xFFFFFFull) ||
        fbSize_ < 0xC000000ull || fbAperLen_ < 0xC000000ull) {
        gPhxErr = -201; gPhxErrVal = static_cast<int>(fbAperLen_ >> 20);
        IOLog("PhxGPU: invalid FB layout (phys=0x%llx mc=0x%llx sz=0x%llx aper=0x%llx)\n",
              (unsigned long long)fbPhys_, (unsigned long long)fbMcBase_,
              (unsigned long long)fbSize_, (unsigned long long)fbAperLen_);
        return false;
    }

    uint64_t out[4] = {};
    (void)pspDestroyRing();
    if (pspCreateRing(phxhw::kVramPspRingOff) != kIOReturnSuccess) {
        gPhxErr = -202; gPhxErrVal = static_cast<int>(rdReg(phxhw::kRegMp0C2p64));
        IOLog("PhxGPU: PSP ring create failed\n");
        return false;
    }

    // Load TOC
    const PhxFwBlob &toc = fwCache_.get(kPhxFwToc);
    if (!toc.data || toc.size < 256u + 2304u) { gPhxErr = -203; return false; }
    if (pspStageFirmware(0x0u, toc.data + 256u, 2304u) != kIOReturnSuccess) { gPhxErr = -203; return false; }
    const uint64_t tocMc = fbMcBase_ + phxhw::kVramFwBufOff;
    uint32_t tocW[6] = { static_cast<uint32_t>(tocMc), static_cast<uint32_t>(tocMc >> 32), 0x900u, 0, 0, 0 };
    if (pspSubmitRaw(0x20u, tocW, out) != kIOReturnSuccess || out[0] != 0) {
        gPhxErr = -203; gPhxErrVal = static_cast<int>(out[0]);
        IOLog("PhxGPU: PSP LOAD_TOC failed status=0x%llx\n", (unsigned long long)out[0]);
        return false;
    }

    // Setup 64 MiB TMR at VRAM +128 MiB
    const uint64_t tmrMc = fbMcBase_ + 0x8000000ull;
    const uint64_t tmrPa = fbPhys_ + 0x8000000ull;
    uint32_t tmrW[6] = {
        static_cast<uint32_t>(tmrMc), static_cast<uint32_t>(tmrMc >> 32),
        0x4000000u, 0x2u,
        static_cast<uint32_t>(tmrPa), static_cast<uint32_t>(tmrPa >> 32)
    };
    if (pspSubmitRaw(0x5u, tmrW, out) != kIOReturnSuccess || out[0] != 0) {
        gPhxErr = -204; gPhxErrVal = static_cast<int>(out[0]);
        IOLog("PhxGPU: PSP SETUP_TMR failed status=0x%llx\n", (unsigned long long)out[0]);
        return false;
    }

    // Load all 17 GFX/SDMA/MES/IMU/RLC firmware segments in exact bringup5.sh order
    struct FwSeg { PhxFwId id; uint32_t fileOff, len, fwType, bufOff; };
    static const FwSeg kSegs[] = {
        { kPhxFwPfp,  256,    263168, 2,  0x000000 },
        { kPhxFwMe,   256,    263168, 1,  0x100000 },
        { kPhxFwMec,  256,    267008, 4,  0x200000 },
        { kPhxFwSdma, 256,    17408,  71, 0x380000 },
        { kPhxFwSdma, 17664,  16896,  72, 0x3C0000 },
        { kPhxFwMes2, 256,    135648, 33, 0x400000 },
        { kPhxFwMes2, 135904, 131072, 34, 0x440000 },
        { kPhxFwMes1, 256,    104272, 81, 0x480000 },
        { kPhxFwMes1, 104528, 131072, 82, 0x4C0000 },
        { kPhxFwImu,  256,    66048,  68, 0x500000 },
        { kPhxFwImu,  66304,  66048,  69, 0x600000 },
        { kPhxFwRlc,  25344,  2560,   20, 0x700000 },
        { kPhxFwRlc,  27904,  21104,  21, 0x720000 },
        { kPhxFwRlc,  49008,  66048,  26, 0x800000 },
        { kPhxFwRlc,  115056, 33280,  48, 0x840000 },
        { kPhxFwRlc,  148336, 8704,   25, 0x880000 },
        { kPhxFwRlc,  256,    25088,  8,  0x300000 },
    };
    for (const FwSeg &s : kSegs) {
        if (!stageAndLoadFw(s.id, s.fileOff, s.len, s.fwType, s.bufOff)) {
            gPhxErr = -205; gPhxErrVal = static_cast<int>(s.fwType);
            return false;
        }
    }

    // AUTOLOAD_RLC
    if (pspAutoloadRlc(out) != kIOReturnSuccess || out[0] != 0) {
        gPhxErr = -206; gPhxErrVal = static_cast<int>(out[0]);
        IOLog("PhxGPU: PSP AUTOLOAD_RLC failed status=0x%llx\n", (unsigned long long)out[0]);
        return false;
    }

    // SMU power-up sequence (Linux order: 0x3, 0x2, EnableGfxImu(1))
    if (rdReg(phxhw::kRegSmuResp) == 0)
        smuPrimed_ = false;
    uint32_t resp = 0, after = 0;
    smuSend(0x3u, 0, &resp, &after);
    smuSend(0x2u, 0, &resp, &after);
    if (smuSend(0x16u, 1u, &resp, &after) != kIOReturnSuccess || resp != 1u) {
        gPhxErr = -207; gPhxErrVal = static_cast<int>(resp);
        IOLog("PhxGPU: SMU EnableGfxImu(1) failed resp=0x%x\n", resp);
        return false;
    }

    // Wait for GC 11.0.1 GB_ADDR_CONFIG to come alive (typically ~100-300 ms, cap 2.5 s)
    bool alive = false;
    for (int i = 0; i < 125; i++) {
        if (rdReg(0x263eu) == phxhw::kGbAddrConfigPhoenix) {
            alive = true;
            break;
        }
        IOSleep(20);
    }
    if (!alive) { gPhxErr = -208; gPhxErrVal = static_cast<int>(rdReg(0x263eu)); }
    IOSleep(200);
    if (alive) configureGfxClocks();
    IOLog("PhxGPU: PSP/RLC/SMU bring-up %s (gb=0x%x grbm=0x%x cp=0x%x)\n",
          alive ? "OK" : "TIMEOUT", rdReg(0x263eu), rdReg(0x2004u), rdReg(0x21a0u));
    return alive;
}

// ---- Stage A2b: GART + MES + Compute/GFX Queues (full.sh + mesboot.c) ------------------------------------
void PhxGPUDevice::buildComputeMqd(uint64_t mqd, uint64_t ring, uint64_t wb, uint64_t eop, uint32_t dbIndex) const {
    vramZero(mqd, 512u * 4u);
    auto mc = [this](uint64_t off) -> uint64_t { return fbMcBase_ + off; };
    auto put = [this, mqd](uint32_t idx, uint32_t val) { vramWr32(mqd + idx * 4u, val); };

    put(0, 0xC0310800u);
    put(11, 1u);
    put(23, 0xFFFFFFFFu); put(24, 0xFFFFFFFFu); put(26, 0xFFFFFFFFu); put(27, 0xFFFFFFFFu);
    put(32, 7u);
    put(128, static_cast<uint32_t>(mc(mqd)) & 0xFFFFFFFCu);
    put(129, static_cast<uint32_t>(mc(mqd) >> 32));
    put(130, 1u);
    put(131, 0u);
    put(132, (0x0be05501u & ~(0xFFu << 8)) | (0x55u << 8));
    put(135, 0u);
    put(136, static_cast<uint32_t>(mc(ring) >> 8));
    put(137, static_cast<uint32_t>(mc(ring) >> 40));
    put(138, 0u);
    put(139, static_cast<uint32_t>(mc(wb)) & 0xFFFFFFFCu);
    put(140, static_cast<uint32_t>(mc(wb) >> 32) & 0xFFFFu);
    put(141, static_cast<uint32_t>(mc(wb + 16u)) & 0xFFFFFFF8u);
    put(142, static_cast<uint32_t>(mc(wb + 16u) >> 32) & 0xFFFFu);
    put(143, (dbIndex << 2) | (1u << 30));

    uint32_t pq = 0x00308509u;
    pq = (pq & ~0xFFu) | 9u;
    pq = (pq & ~(0x3Fu << 8)) | (9u << 8);
    pq |= (1u << 28) | (1u << 30) | (1u << 31) | (1u << 27);
    pq &= ~(1u << 29);
    put(145, pq);
    put(149, 0x00300000u); put(150, 0u);
    put(162, 0x00000100u);
    put(165, static_cast<uint32_t>(mc(eop) >> 8));
    put(166, static_cast<uint32_t>(mc(eop) >> 40));
    put(167, 8u);
    put(182, 0u); put(183, 0u);
    __asm__ __volatile__("sfence" ::: "memory");
}

void PhxGPUDevice::programHqd(uint32_t me, uint32_t pipe, uint64_t mqd, uint64_t ring, uint64_t wb, uint32_t pq, uint32_t db) const {
    auto mc = [this](uint64_t off) -> uint64_t { return fbMcBase_ + off; };
    grbmSelect(me, pipe, 0, 0);
    wrReg(phxkb::kSeg0(0x1fabu), 0);
    wrReg(phxkb::kSeg0(0x1fb3u), 0);
    wrReg(phxkb::kSeg0(0x323fu), 0);
    wrReg(phxkb::kSeg0(0x3240u), 0);
    wrReg(phxkb::kSeg0(0x1facu), 0);
    wrReg(phxkb::kSeg0(0x1fb8u), 0);
    wrReg(phxkb::kSeg0(0x1fa9u), static_cast<uint32_t>(mc(mqd)) & 0xFFFFFFFCu);
    wrReg(phxkb::kSeg0(0x1faau), static_cast<uint32_t>(mc(mqd) >> 32));
    wrReg(phxkb::kSeg0(0x1fcbu), 0);
    wrReg(phxkb::kSeg0(0x1fb1u), static_cast<uint32_t>(mc(ring) >> 8));
    wrReg(phxkb::kSeg0(0x1fb2u), static_cast<uint32_t>(mc(ring) >> 40));
    wrReg(phxkb::kSeg0(0x1fb4u), static_cast<uint32_t>(mc(wb)) & 0xFFFFFFFCu);
    wrReg(phxkb::kSeg0(0x1fb5u), static_cast<uint32_t>(mc(wb) >> 32) & 0xFFFFu);
    wrReg(phxkb::kSeg0(0x1fbau), pq);
    wrReg(phxkb::kSeg0(0x1fb6u), static_cast<uint32_t>(mc(wb + 16u)) & 0xFFFFFFF8u);
    wrReg(phxkb::kSeg0(0x1fb7u), static_cast<uint32_t>(mc(wb + 16u) >> 32) & 0xFFFFu);
    wrReg(phxkb::kSeg0(0x1fb8u), db);
    wrReg(phxkb::kSeg0(0x1fadu), (0x0be05501u & ~(0xFFu << 8)) | (0x55u << 8));
    wrReg(phxkb::kSeg0(0x1fabu), 1u);
    grbmSelect(0, 0, 0, 0);
}

bool PhxGPUDevice::mesSubmit(void *pkt, size_t size, size_t apiStatusOff, uint32_t &schWptr, uint64_t &schSeq, const char *what) {
    auto mc = [this](uint64_t off) -> uint64_t { return fbMcBase_ + off; };
    vramZero(phxkb::kSchWb + 64u, 16u);
    const uint64_t statusVa = mc(phxkb::kSchWb + 64u);
    memcpy(static_cast<uint8_t *>(pkt) + apiStatusOff, &statusVa, 8);
    const uint64_t one = 1ull;
    memcpy(static_cast<uint8_t *>(pkt) + apiStatusOff + 8u, &one, 8);

    union MESAPI__QUERY_MES_STATUS q;
    bzero(&q, sizeof(q));
    q.header.type = MES_API_TYPE_SCHEDULER;
    q.header.opcode = MES_SCH_API_QUERY_SCHEDULER_STATUS;
    q.header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    schSeq++;
    q.api_status.api_completion_fence_addr = mc(phxkb::kSchWb + 32u);
    q.api_status.api_completion_fence_value = schSeq;

    vramCopy(phxkb::kSchRing + static_cast<uint64_t>(schWptr) * 4u, pkt, static_cast<uint32_t>(size));
    vramCopy(phxkb::kSchRing + static_cast<uint64_t>(schWptr + size / 4u) * 4u, &q, sizeof(q));
    schWptr += static_cast<uint32_t>((size + sizeof(q)) / 4u);
    vramWr32(phxkb::kSchWb + 16u, schWptr);
    vramWr32(phxkb::kSchWb + 20u, 0);
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();
    ringDoorbell(0x16u * 4u, schWptr);

    for (int t = 0; t < 400; t++) {
        if (vramRd32(phxkb::kSchWb + 32u) == static_cast<uint32_t>(schSeq))
            break;
        IOSleep(5);
    }
    const uint32_t f = vramRd32(phxkb::kSchWb + 32u);
    const uint32_t st = vramRd32(phxkb::kSchWb + 64u);
    if (f != static_cast<uint32_t>(schSeq) || !st) {
        IOLog("PhxGPU: MES %s TIMEOUT (fence=%u want=%llu st=%u)\n",
              what, f, (unsigned long long)schSeq, st);
        return false;
    }
    return true;
}

bool PhxGPUDevice::bringupMesQueues() {
    auto mc = [this](uint64_t off) -> uint64_t { return fbMcBase_ + off; };

    // Open doorbells & unhalt CP (full.sh)
    wrReg(0xDE0u, 1u);
    wrReg(0xA802u, 0u);
    wrReg(0xA803u, 0x01000000u);

    // 1. GFXHUB GART (32768 flat PTEs covering first 128 MiB of carve-out)
    volatile uint32_t *pt = reinterpret_cast<volatile uint32_t *>(fbVirt_ + phxkb::kGartPtOff);
    for (uint64_t i = 0; i < phxkb::kGartPages; i++) {
        const uint64_t pte = (fbPhys_ + i * 4096ull) | 0x71ull;
        pt[i * 2]     = static_cast<uint32_t>(pte);
        pt[i * 2 + 1] = static_cast<uint32_t>(pte >> 32);
    }
    __asm__ __volatile__("sfence" ::: "memory");

    wrReg(phxkb::kSeg0(0x1713u), static_cast<uint32_t>(phxkb::kGartVa >> 12));
    wrReg(phxkb::kSeg0(0x1714u), static_cast<uint32_t>(phxkb::kGartVa >> 44));
    const uint64_t gartEnd = phxkb::kGartVa + phxkb::kGartPages * 4096ull - 1ull;
    wrReg(phxkb::kSeg0(0x1733u), static_cast<uint32_t>(gartEnd >> 12));
    wrReg(phxkb::kSeg0(0x1734u), static_cast<uint32_t>(gartEnd >> 44));
    wrReg(phxkb::kSeg0(0x16f3u), static_cast<uint32_t>((fbPhys_ + phxkb::kGartPtOff) | 1ull));
    wrReg(phxkb::kSeg0(0x16f4u), static_cast<uint32_t>((fbPhys_ + phxkb::kGartPtOff) >> 32));

    wrReg(phxkb::kSeg0(0x167cu), 0);
    wrReg(phxkb::kSeg0(0x167bu), 0x00FFFFFFu);
    wrReg(phxkb::kSeg0(0x167au), 0);
    wrReg(phxkb::kSeg0(0x167du), static_cast<uint32_t>(fbMcBase_ >> 18));
    wrReg(phxkb::kSeg0(0x167eu), static_cast<uint32_t>((fbMcBase_ + fbSize_ - 1ull) >> 18));
    vramZero(phxkb::kDummyFaultPage, 4096u);
    const uint64_t dummyPa = fbPhys_ + phxkb::kDummyFaultPage;
    wrReg(phxkb::kSeg0(0x15a8u), static_cast<uint32_t>((fbPhys_ >> 12) + 0xF9Fu));
    wrReg(phxkb::kSeg0(0x15a9u), 0);
    wrReg(phxkb::kSeg0(0x15cbu), static_cast<uint32_t>(dummyPa >> 12));
    wrReg(phxkb::kSeg0(0x15ccu), static_cast<uint32_t>(dummyPa >> 44));
    // Enable default dummy-page fault redirection for all fault types (matching Linux
    // gfxhub_v3_0_set_fault_enable_default(true)), disable crash-on-fault and IH flood.
    wrReg(phxkb::kSeg0(0x15c5u), 0x00000000u);
    wrReg(phxkb::kSeg0(0x15c4u), 0x00001FFEu);
    wrReg(phxkb::kSeg0(0x15ceu), 0xFFFFFFFFu);
    wrReg(phxkb::kSeg0(0x15cfu), 0x0000000Fu);
    wrReg(phxkb::kSeg0(0x15d0u), 0);
    wrReg(phxkb::kSeg0(0x167fu), 0x1859u);
    wrReg(phxkb::kSeg0(0x15bcu), 0x00080E01u);
    wrReg(phxkb::kSeg0(0x15bdu), 0x00000003u);
    wrReg(phxkb::kSeg0(0x15beu), 0x80130009u);
    wrReg(phxkb::kSeg0(0x15d4u), 0x00000001u);
    wrReg(phxkb::kSeg0(0x15dau), 0x00003FE0u);
    wrReg(phxkb::kSeg0(0x1688u), 0x00555401u);
    for (uint32_t e = 0; e < 18u; e++) {
        wrReg(0x292fu + 2u * e, 0xFFFFFFFFu);
        wrReg(0x2930u + 2u * e, 0x0000001Fu);
    }
    for (uint32_t c = 1u; c < 16u; c++) {
        wrReg(0x28e8u + c, 0x01FFFE07u);
        wrReg(0x2973u + 2u * c, 0); wrReg(0x2974u + 2u * c, 0);
        wrReg(0x2993u + 2u * c, 0xFFFFFFFFu); wrReg(0x2994u + 2u * c, 0x0000000Fu);
    }
    for (uint32_t v = 0; v < 16u; v++) {
        wrReg(phxkb::kSeg1(0x900u), v << 4);
        wrReg(0xa9e4u, 0x0000C00Cu);
        if (v) wrReg(0xa9e3u, 0x00010002u);
    }
    wrReg(phxkb::kSeg1(0x900u), 0);
    wrReg(phxkb::kSeg0(0x1e1fu), rdReg(phxkb::kSeg0(0x1e1fu)) | 0x8000u);
    wrReg(phxkb::kSeg0(0x16abu + 17u), 0x00F80001u);
    IOSleep(2);

    // 2. Start MES pipe 0 & pipe 1
    const uint64_t uc = 0xFFFFFFFFF0005000ull >> 2;
    wrReg(phxkb::kSeg1(0x2807u), (1u << 16) | (1u << 17));
    for (uint32_t p = 0; p < 2u; p++) {
        grbmSelect(3, p, 0, 0);
        wrReg(phxkb::kSeg1(0x2800u), static_cast<uint32_t>(uc));
        wrReg(phxkb::kSeg1(0x289du), static_cast<uint32_t>(uc >> 32));
    }
    grbmSelect(0, 0, 0, 0);
    wrReg(phxkb::kSeg1(0x2807u), (1u << 26) | (1u << 27));
    IOSleep(2);

    // 3. KIQ HQD (me3/pipe1)
    uint32_t rlcSched = rdReg(phxkb::kSeg1(0x98au)) & 0xFFFFFF00u;
    rlcSched |= (3u << 5) | (1u << 3);
    wrReg(phxkb::kSeg1(0x98au), rlcSched);
    wrReg(phxkb::kSeg1(0x98au), rlcSched | 0x80u);
    buildComputeMqd(phxkb::kKiqMqd, phxkb::kKiqRing, phxkb::kKiqWb, phxkb::kKiqEop, 0x18u);
    vramZero(phxkb::kKiqRing, 4096u);
    vramZero(phxkb::kKiqWb, 128u);
    programHqd(3, 1, phxkb::kKiqMqd, phxkb::kKiqRing, phxkb::kKiqWb, 0xD8308011u, (0x18u << 2) | (1u << 30));

    // 4. MES Scheduler HQD (me3/pipe0)
    buildComputeMqd(phxkb::kSchMqd, phxkb::kSchRing, phxkb::kSchWb, phxkb::kSchEop, 0x16u);
    vramZero(phxkb::kSchRing, 4096u);
    vramZero(phxkb::kSchWb, 256u);
    uint32_t schPq = 0x00308509u;
    schPq = (schPq & ~0xFFu) | 9u;
    schPq = (schPq & ~(0x3Fu << 8)) | (9u << 8);
    schPq |= (1u << 28) | (1u << 30) | (1u << 31) | (1u << 27);
    schPq &= ~(1u << 29);
    programHqd(3, 0, phxkb::kSchMqd, phxkb::kSchRing, phxkb::kSchWb, schPq, (0x16u << 2) | (1u << 30));
    uint32_t schWptr = 0;
    uint64_t schSeq = 0;

    // SET_HW_RESOURCES
    union MESAPI_SET_HW_RESOURCES hw;
    bzero(&hw, sizeof(hw));
    hw.header.type = MES_API_TYPE_SCHEDULER;
    hw.header.opcode = MES_SCH_API_SET_HW_RSRC;
    hw.header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    hw.vmid_mask_mmhub = 0xFFFFC000u;
    hw.vmid_mask_gfxhub = 0xFFFFC000u;
    hw.gds_size = 0;
    hw.paging_vmid = 0;
    hw.g_sch_ctx_gpu_mc_ptr = mc(phxkb::kSchWb + 128u);
    hw.query_status_fence_gpu_mc_ptr = mc(phxkb::kSchWb + 136u);
    for (int i = 0; i < 4; i++) hw.compute_hqd_mask[i] = 0xCu;
    hw.gfx_hqd_mask[0] = 0xFFFFFFFEu;
    hw.sdma_hqd_mask[0] = 0xFCu;
    static const uint32_t kGcb[5] = { 0x1260u, 0xA000u, 0x2402C00u, 0, 0 };
    static const uint32_t kMmb[5] = { 0x13200u, 0x1A000u, 0x2408800u, 0, 0 };
    static const uint32_t kOsb[5] = { 0x10A0u, 0x240A000u, 0, 0, 0 };
    for (int i = 0; i < 5; i++) { hw.gc_base[i] = kGcb[i]; hw.mmhub_base[i] = kMmb[i]; hw.osssys_base[i] = kOsb[i]; }
    hw.disable_reset = 1;
    hw.disable_mes_log = 1;
    hw.use_different_vmid_compute = 1;
    hw.enable_reg_active_poll = 1;
    hw.enable_level_process_quantum_check = 1;
    hw.oversubscription_timer = 50;
    if (!mesSubmit(&hw, sizeof(hw), offsetof(union MESAPI_SET_HW_RESOURCES, api_status), schWptr, schSeq, "SET_HW_RESOURCES"))
        return false;

    union MESAPI__QUERY_MES_STATUS qs;
    bzero(&qs, sizeof(qs));
    qs.header.type = MES_API_TYPE_SCHEDULER;
    qs.header.opcode = MES_SCH_API_QUERY_SCHEDULER_STATUS;
    qs.header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    if (!mesSubmit(&qs, sizeof(qs), offsetof(union MESAPI__QUERY_MES_STATUS, api_status), schWptr, schSeq, "QUERY_SCHED_STATUS"))
        return false;

    // 5. Compute Queue (queue 0)
    vramZero(phxkb::kCmpRing, 4096u);
    vramZero(phxkb::kCmpWb, 128u);
    vramZero(phxkb::kTestBuf, 16u);
    buildComputeMqd(phxkb::kCmpMqd, phxkb::kCmpRing, phxkb::kCmpWb, phxkb::kCmpEop, 6u);
    union MESAPI__ADD_QUEUE add;
    bzero(&add, sizeof(add));
    add.header.type = MES_API_TYPE_SCHEDULER;
    add.header.opcode = MES_SCH_API_ADD_QUEUE;
    add.header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    add.pipe_id = 0; add.queue_id = 0;
    add.doorbell_offset = 6u;
    add.mqd_addr = mc(phxkb::kCmpMqd);
    add.wptr_addr = mc(phxkb::kCmpWb + 16u);
    add.queue_type = MES_QUEUE_TYPE_COMPUTE;
    add.map_legacy_kq = 1;
    if (!mesSubmit(&add, sizeof(add), offsetof(union MESAPI__ADD_QUEUE, api_status), schWptr, schSeq, "ADD_QUEUE(compute)"))
        return false;

    wrReg(phxkb::kSeg1(0x2040u), 0xCAFEDEADu);
    vramWr32(phxkb::kCmpRing + 0u,  0xC0017900u);
    vramWr32(phxkb::kCmpRing + 4u,  0x40u);
    vramWr32(phxkb::kCmpRing + 8u,  0xDEADBEEFu);
    vramWr32(phxkb::kCmpRing + 12u, 0xC0033700u);
    vramWr32(phxkb::kCmpRing + 16u, 0x00100500u);
    vramWr32(phxkb::kCmpRing + 20u, static_cast<uint32_t>(mc(phxkb::kTestBuf)));
    vramWr32(phxkb::kCmpRing + 24u, static_cast<uint32_t>(mc(phxkb::kTestBuf) >> 32));
    vramWr32(phxkb::kCmpRing + 28u, 0xFEEDF00Du);
    vramWr32(phxkb::kCmpWb + 16u, 8u);
    vramWr32(phxkb::kCmpWb + 20u, 0u);
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();
    ringDoorbell(6u * 4u, 8u);
    for (int i = 0; i < 50; i++) {
        if (rdReg(phxkb::kSeg1(0x2040u)) == 0xDEADBEEFu && vramRd32(phxkb::kTestBuf) == 0xFEEDF00Du)
            break;
        IOSleep(10);
    }
    if (rdReg(phxkb::kSeg1(0x2040u)) != 0xDEADBEEFu || vramRd32(phxkb::kTestBuf) != 0xFEEDF00Du) {
        IOLog("PhxGPU: compute self-test FAILED (scratch0=0x%x testbuf=0x%x)\n",
              rdReg(phxkb::kSeg1(0x2040u)), vramRd32(phxkb::kTestBuf));
        return false;
    }
    adoptHwRing(PHX_RING_COMPUTE, phxkb::kCmpRing, 1024u, phxkb::kCmpWb, phxkb::kCmpFence, 6u * 4u, 8u);

    // 6. GFX Queue (queue 1)
    vramZero(phxkb::kGfxRing, phxkb::kGfxRdw * 4u);
    vramZero(phxkb::kGfxWb, 128u);
    vramZero(phxkb::kGfxMqd, 512u * 4u);
    uint32_t *csbBuf = static_cast<uint32_t *>(IOMalloc(2048u * sizeof(uint32_t)));
    if (!csbBuf) return false;
    const uint32_t ncsb = buildGfx11Csb(csbBuf, 2048u);
    vramCopy(phxkb::kGfxCsb, csbBuf, ncsb * 4u);
    wrReg(phxkb::kSeg1(0x988u), static_cast<uint32_t>(mc(phxkb::kGfxCsb) >> 32));
    wrReg(phxkb::kSeg1(0x987u), static_cast<uint32_t>(mc(phxkb::kGfxCsb)) & 0xFFFFFFFCu);
    wrReg(phxkb::kSeg1(0x989u), ncsb);
    vramWr32(phxkb::kTestBuf + 0x40u, 0u);
    wrReg(phxkb::kSeg0(0x1dfau), phxkb::kGfxDb << 2);
    wrReg(phxkb::kSeg0(0x1dfbu), 0x7F8u);

    const uint64_t gRing = mc(phxkb::kGfxRing), gRb = gRing >> 8;
    const uint64_t gRptr = mc(phxkb::kGfxWb), gWpoll = mc(phxkb::kGfxWb + 16u), gMqd = mc(phxkb::kGfxMqd);
    struct MqdPair { uint32_t off, val; };
    const MqdPair gm[] = {
        { 128, static_cast<uint32_t>(gMqd) & 0xFFFFFFFCu }, { 129, static_cast<uint32_t>(gMqd >> 32) },
        { 162, 0x00000100u },
        { 131, 0u }, { 134, 0u }, { 135, 0x00000A01u },
        { 136, static_cast<uint32_t>(gRb) }, { 137, static_cast<uint32_t>(gRb >> 32) },
        { 139, static_cast<uint32_t>(gRptr) & 0xFFFFFFFCu }, { 140, static_cast<uint32_t>(gRptr >> 32) & 0xFFFFu },
        { 141, static_cast<uint32_t>(gWpoll) & 0xFFFFFFFCu }, { 142, static_cast<uint32_t>(gWpoll >> 32) & 0xFFFFu },
        { 145, 0x00A00000u | 10u | (8u << 8) | (1u << 29) },
        { 143, (phxkb::kGfxDb << 2) | (1u << 30) },
        { 138, 0u }, { 149, 0u }, { 150, 0u },
        { 130, 1u },
    };
    for (const MqdPair &p : gm) vramWr32(phxkb::kGfxMqd + p.off * 4u, p.val);
    __asm__ __volatile__("sfence" ::: "memory");

    bzero(&add, sizeof(add));
    add.header.type = MES_API_TYPE_SCHEDULER;
    add.header.opcode = MES_SCH_API_ADD_QUEUE;
    add.header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    add.pipe_id = 0; add.queue_id = 0;
    add.doorbell_offset = phxkb::kGfxDb;
    add.mqd_addr = gMqd;
    add.wptr_addr = gWpoll;
    add.queue_type = MES_QUEUE_TYPE_GFX;
    add.map_legacy_kq = 1;
    if (!mesSubmit(&add, sizeof(add), offsetof(union MESAPI__ADD_QUEUE, api_status), schWptr, schSeq, "ADD_QUEUE(gfx)"))
        return false;

    grbmSelect(0, 0, 0, 0);
    wrReg(phxkb::kSeg1(0x2041u), 0xCAFEDEADu);
    uint32_t gw = 0;
    for (uint32_t i = 0; i < ncsb; i++)
        vramWr32(phxkb::kGfxRing + (gw++) * 4u, csbBuf[i]);
    IOFree(csbBuf, 2048u * sizeof(uint32_t));
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0xC0017900u);
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0x41u);
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0xDEADBEEFu);
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0xC0033700u);
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0x00100500u);
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, static_cast<uint32_t>(mc(phxkb::kTestBuf + 0x40u)));
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, static_cast<uint32_t>(mc(phxkb::kTestBuf + 0x40u) >> 32));
    vramWr32(phxkb::kGfxRing + (gw++) * 4u, 0x6F7A6F7Au);
    vramWr32(phxkb::kGfxWb + 16u, gw);
    vramWr32(phxkb::kGfxWb + 20u, 0u);
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();
    ringDoorbell(phxkb::kGfxDb * 4u, gw);
    for (int i = 0; i < 50; i++) {
        if (rdReg(phxkb::kSeg1(0x2041u)) == 0xDEADBEEFu && vramRd32(phxkb::kTestBuf + 0x40u) == 0x6F7A6F7Au)
            break;
        IOSleep(10);
    }
    if (rdReg(phxkb::kSeg1(0x2041u)) != 0xDEADBEEFu || vramRd32(phxkb::kTestBuf + 0x40u) != 0x6F7A6F7Au) {
        IOLog("PhxGPU: gfx self-test FAILED (scratch1=0x%x testbuf=0x%x)\n",
              rdReg(phxkb::kSeg1(0x2041u)), vramRd32(phxkb::kTestBuf + 0x40u));
        return false;
    }
    adoptHwRing(PHX_RING_GFX, phxkb::kGfxRing, phxkb::kGfxRdw, phxkb::kGfxWb, phxkb::kGfxFence, phxkb::kGfxDb * 4u, gw);
    IOLog("PhxGPU: MES + Compute + GFX queues brought up and adopted in-kernel\n");
    return true;
}

// ---- Stage A3: DMCUB + 4-Lane eDP 120 Hz (phxedp120.c) ---------------------------------------------------
uint32_t PhxGPUDevice::measureOtgMilliHz(uint32_t ms) const {
    // Synchronize both start and end timestamps to exact OTG0_FRAME_COUNT edges
    // to eliminate +/-1 integer-frame quantization error (3.3 Hz jitter -> < 0.03 Hz).
    uint32_t fInit = rdReg(phxkb::kRegOtg0Frame) & 0xFFFFFFu;
    uint32_t f0 = fInit;
    for (int i = 0; i < 2500; i++) {
        f0 = rdReg(phxkb::kRegOtg0Frame) & 0xFFFFFFu;
        if (f0 != fInit) break;
        IODelay(10);
    }
    const uint64_t t0 = mach_absolute_time();
    IOSleep(ms);
    const uint32_t fMid = rdReg(phxkb::kRegOtg0Frame) & 0xFFFFFFu;
    uint32_t f1 = fMid;
    for (int i = 0; i < 2500; i++) {
        f1 = rdReg(phxkb::kRegOtg0Frame) & 0xFFFFFFu;
        if (f1 != fMid) break;
        IODelay(10);
    }
    const uint64_t t1 = mach_absolute_time();
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(t1 - t0, &ns);
    if (!ns) return 0;
    const uint32_t frames = (f1 - f0) & 0xFFFFFFu;
    return static_cast<uint32_t>((static_cast<uint64_t>(frames) * 1000000000000ull) / ns);
}

int PhxGPUDevice::dpcdXfer(int cmd, uint32_t addr, uint8_t *data, uint32_t len) const {
    auto auxPut  = [this](uint32_t i, uint8_t b) { wrReg(phxkb::kAux0 + phxkb::kAuxData, 0x80000000u | (i << 16) | (static_cast<uint32_t>(b) << 8)); };
    auto auxPick = [this](uint32_t i) -> uint8_t { wrReg(phxkb::kAux0 + phxkb::kAuxData, 0x80000000u | (i << 16) | 1u); __asm__ __volatile__("mfence" ::: "memory"); return static_cast<uint8_t>(rdReg(phxkb::kAux0 + phxkb::kAuxData) >> 8); };
    auto auxNext = [this]() -> uint8_t { return static_cast<uint8_t>(rdReg(phxkb::kAux0 + phxkb::kAuxData) >> 8); };

    for (int retry = 0; retry < 10; retry++) {
        wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 16));
        wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
        for (int i = 0; i < 100 && (rdReg(phxkb::kAux0 + phxkb::kAuxStatus) & 1u); i++) IODelay(100);
        uint8_t req[20];
        uint32_t n = 0;
        req[n++] = static_cast<uint8_t>((static_cast<uint32_t>(cmd) << 4) | ((addr >> 16) & 0xFu));
        req[n++] = static_cast<uint8_t>(addr >> 8);
        req[n++] = static_cast<uint8_t>(addr);
        req[n++] = static_cast<uint8_t>(len - 1u);
        if (cmd == 8) { memcpy(req + n, data, len); n += len; }
        wrReg(phxkb::kAux0 + phxkb::kAuxSwCtl, (rdReg(phxkb::kAux0 + phxkb::kAuxSwCtl) & ~((0x1Fu << 16) | (0xFu << 4))) | (n << 16));
        for (uint32_t i = 0; i < n; i++) auxPut(i, req[i]);
        wrReg(phxkb::kAux0 + phxkb::kAuxSwCtl, rdReg(phxkb::kAux0 + phxkb::kAuxSwCtl) | 1u);
        uint32_t st = 0;
        for (int i = 0; i < 500 && !((st = rdReg(phxkb::kAux0 + phxkb::kAuxStatus)) & 1u); i++) IODelay(100);
        int ret = -1;
        if ((st & 1u) && !(st & 0x80u) && !(st & 0x7F7F00u)) {
            const uint32_t got = (st >> 24) & 0x1Fu;
            const uint8_t rep = auxPick(0) >> 4;
            if (rep == 0) {
                ret = static_cast<int>(got) - 1;
                if (cmd == 9) {
                    for (int i = 0; i < ret; i++) data[i] = auxNext();
                }
            } else if (rep & 2u) {
                wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
                wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 17));
                IODelay(500);
                continue;
            }
        }
        wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
        wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 17));
        if (ret >= 0) return ret;
        IODelay(500);
    }
    return -1;
}

int PhxGPUDevice::auxI2cXfer(uint8_t cmd, uint32_t addr, uint8_t *data, uint32_t len) const {
    auto auxPut  = [this](uint32_t i, uint8_t b) { wrReg(phxkb::kAux0 + phxkb::kAuxData, 0x80000000u | (i << 16) | (static_cast<uint32_t>(b) << 8)); };
    auto auxPick = [this](uint32_t i) -> uint8_t { wrReg(phxkb::kAux0 + phxkb::kAuxData, 0x80000000u | (i << 16) | 1u); __asm__ __volatile__("mfence" ::: "memory"); return static_cast<uint8_t>(rdReg(phxkb::kAux0 + phxkb::kAuxData) >> 8); };
    auto auxNext = [this]() -> uint8_t { return static_cast<uint8_t>(rdReg(phxkb::kAux0 + phxkb::kAuxData) >> 8); };
    const bool isWrite = ((cmd & 0x3u) == 0u); // 0x0=I2C_WRITE, 0x4=I2C_WRITE|MOT
    if (len > 16u) return -1;

    // Ensure AUX0 engine is enabled before attempting I2C-over-AUX transactions
    const uint32_t auxCtl = rdReg(phxkb::kAux0);
    if (!(auxCtl & 1u)) wrReg(phxkb::kAux0, auxCtl | 1u);

    for (int retry = 0; retry < 24; retry++) {
        wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 16));
        wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
        for (int i = 0; i < 100 && (rdReg(phxkb::kAux0 + phxkb::kAuxStatus) & 1u); i++) IODelay(100);

        uint8_t req[20];
        uint32_t n = 0;
        req[n++] = static_cast<uint8_t>((static_cast<uint32_t>(cmd & 0xFu) << 4) | ((addr >> 16) & 0xFu));
        req[n++] = static_cast<uint8_t>((addr >> 8) & 0xFFu);
        req[n++] = static_cast<uint8_t>(addr & 0xFFu);
        if (len > 0u) {
            req[n++] = static_cast<uint8_t>(len - 1u);
            if (isWrite && data) { memcpy(req + n, data, len); n += len; }
        }
        wrReg(phxkb::kAux0 + phxkb::kAuxSwCtl, (rdReg(phxkb::kAux0 + phxkb::kAuxSwCtl) & ~((0x1Fu << 16) | (0xFu << 4))) | (n << 16));
        for (uint32_t i = 0; i < n; i++) auxPut(i, req[i]);
        wrReg(phxkb::kAux0 + phxkb::kAuxSwCtl, rdReg(phxkb::kAux0 + phxkb::kAuxSwCtl) | 1u);

        uint32_t st = 0;
        for (int i = 0; i < 500 && !((st = rdReg(phxkb::kAux0 + phxkb::kAuxStatus)) & 1u); i++) IODelay(100);
        int ret = -1;
        if ((st & 1u) && !(st & 0x80u) && !(st & 0x7F7F00u)) {
            const uint32_t got = (st >> 24) & 0x1Fu;
            const uint8_t rep = auxPick(0) >> 4;
            if (rep == 0) { // I2C_ACK
                ret = (got > 0u) ? static_cast<int>(got - 1u) : 0;
                if (!isWrite && data) {
                    const int copyN = (ret < static_cast<int>(len)) ? ret : static_cast<int>(len);
                    for (int i = 0; i < copyN; i++) data[i] = auxNext();
                }
            } else if ((rep & 0xCu) == 0x8u || (rep & 0x3u) == 0x2u) { // I2C_DEFER or AUX_DEFER
                wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
                wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 17));
                IODelay(800);
                continue;
            }
        }
        wrReg(phxkb::kAux0 + phxkb::kAuxIrq, rdReg(phxkb::kAux0 + phxkb::kAuxIrq) | 2u);
        wrReg(phxkb::kAux0 + phxkb::kAuxArb, rdReg(phxkb::kAux0 + phxkb::kAuxArb) | (1u << 17));
        if (ret >= 0) return ret;
        IODelay(500);
    }
    return -1;
}

bool PhxGPUDevice::dmubSend(const uint8_t cmd[64]) const {
    const uint32_t cap = rdReg(phxkb::kRegInbox1Size);
    const uint32_t wptr = rdReg(phxkb::kRegInbox1Wptr);
    if (!cap || wptr >= cap) return false;
    for (uint32_t i = 0; i < 64u; i += 4u)
        vramWr32(phxkb::kDmubVram + wptr + i, phxkb::le32(cmd + i));
    __asm__ __volatile__("sfence" ::: "memory");
    (void)vramRd32(phxkb::kDmubVram + wptr);
    const uint32_t next = (wptr + 64u) % cap;
    wrReg(phxkb::kRegInbox1Wptr, next);
    for (int i = 0; i < 100000; i++) {
        if (rdReg(phxkb::kRegInbox1Rptr) == next) return true;
        IODelay(10);
    }
    return false;
}

bool PhxGPUDevice::dmubTxCtrl(uint8_t action, uint8_t modeOrLaneset, uint8_t lanes, uint32_t symclkKhz, uint8_t connObj) const {
    uint8_t cmd[64];
    bzero(cmd, sizeof(cmd));
    phxkb::put32(cmd, 128u | (1u << 8) | (60u << 24));
    uint8_t *d = cmd + 4;
    d[0] = 0; d[1] = action; d[2] = modeOrLaneset; d[3] = lanes;
    phxkb::put32(d + 4, symclkKhz / 10u);
    d[8] = 1; d[9] = 0; d[10] = connObj; d[11] = static_cast<uint8_t>(0 - 12);
    return dmubSend(cmd);
}

uint32_t PhxGPUDevice::dalSmuSend(uint32_t msg, uint32_t arg, uint32_t *out) const {
    for (int i = 0; i < 200000; i++) { if (rdReg(phxkb::kRegDalSmuResp) != 0) break; IODelay(10); }
    wrReg(phxkb::kRegDalSmuResp, 0);
    wrReg(phxkb::kRegDalSmuArg, arg);
    wrReg(phxkb::kRegDalSmuMsg, msg);
    uint32_t r = 0;
    for (int i = 0; i < 200000; i++) { r = rdReg(phxkb::kRegDalSmuResp); if (r != 0) break; IODelay(10); }
    if (r == 0xFFu) wrReg(phxkb::kRegDalSmuResp, 1u);
    if (out) *out = rdReg(phxkb::kRegDalSmuArg);
    return r;
}

void PhxGPUDevice::dpBlank(bool blank) const {
    if (blank) {
        wrReg(phxkb::kRegDp0Stream, rdReg(phxkb::kRegDp0Stream) & ~1u);
        for (int i = 0; i < 1000 && (rdReg(phxkb::kRegDp0Stream) & 0x10000u); i++) IODelay(100);
        wrReg(phxkb::kRegDig0Fifo, rdReg(phxkb::kRegDig0Fifo) & ~1u);
    } else {
        const uint32_t sf = rdReg(phxkb::kRegDp0Steer);
        wrReg(phxkb::kRegDp0Steer, sf | 1u | 0x1040u); IODelay(20);
        wrReg(phxkb::kRegDp0Steer, (sf & ~1u) | 0x1040u);
        const uint32_t f = rdReg(phxkb::kRegDig0Fifo) & ~1u;
        wrReg(phxkb::kRegDig0Fifo, f | 2u);
        for (int i = 0; i < 1000 && !(rdReg(phxkb::kRegDig0Fifo) & (1u << 20)); i++) IODelay(10);
        wrReg(phxkb::kRegDig0Fifo, f);
        for (int i = 0; i < 1000 && (rdReg(phxkb::kRegDig0Fifo) & (1u << 20)); i++) IODelay(10);
        wrReg(phxkb::kRegDig0Fifo, f | 1u);
        wrReg(phxkb::kRegDp0Stream, rdReg(phxkb::kRegDp0Stream) | 1u);
        for (int i = 0; i < 1000 && !(rdReg(phxkb::kRegDp0Stream) & 0x10000u); i++) IODelay(100);
    }
}

int PhxGPUDevice::trainDpLink(uint8_t lanes, uint32_t symclkKhz, uint8_t rateSetIdx, uint8_t eqTps) const {
    auto dpcdWr = [this](uint32_t addr, const uint8_t *buf, uint32_t len) -> int {
        uint8_t t[16]; memcpy(t, buf, len); return dpcdXfer(8, addr, t, len);
    };
    auto dpcdWr1 = [&dpcdWr](uint32_t addr, uint8_t v) -> int { return dpcdWr(addr, &v, 1); };
    auto dpcdRd  = [this](uint32_t addr, uint8_t *buf, uint32_t len) -> int { return dpcdXfer(9, addr, buf, len); };
    auto setPat  = [this](uint32_t idx) {
        wrReg(phxkb::kRegDp0Tps, idx);
        wrReg(phxkb::kRegDp0Link, rdReg(phxkb::kRegDp0Link) & ~0x10u);
        wrReg(phxkb::kRegDp0Dphy, 0);
        wrReg(phxkb::kRegDp0Prbs, rdReg(phxkb::kRegDp0Prbs) & ~1u);
    };

    if (rdReg(phxkb::kRegDig0BeEn) & 1u) { if (!dmubTxCtrl(0, 0, 0, 0, 0x14)) return -1; }
    wrReg(phxkb::kRegDp0Tps, 0);
    wrReg(phxkb::kRegDp0Link, rdReg(phxkb::kRegDp0Link) & ~0x10u);
    wrReg(phxkb::kRegDp0Config, static_cast<uint32_t>(lanes - 1u));
    wrReg(phxkb::kRegDp0Scram, rdReg(phxkb::kRegDp0Scram) | 0x10u);
    if (!dmubTxCtrl(1, 0, lanes, symclkKhz, 0)) return -2;
    wrReg(phxkb::kRegDig0BeCtl, (rdReg(phxkb::kRegDig0BeCtl) & ~0x70000u) | 0x100u);

    dpcdWr1(0x0010au, 0x01);
    dpcdWr1(0x00100u, 0x00);
    dpcdWr1(0x00115u, rateSetIdx);
    dpcdWr1(0x00101u, 0x80u | lanes);
    dpcdWr1(0x00107u, 0x10);
    dpcdWr1(0x00108u, 0x01);

    uint8_t vs[4] = {}, pe[4] = {};
    setPat(0);
    bool crOk = false;
    for (int iter = 0; iter < 8; iter++) {
        uint8_t lset[4] = {};
        for (int l = 0; l < lanes; l++)
            lset[l] = static_cast<uint8_t>((vs[l] & 3) | (vs[l] >= 3 ? 4 : 0) | ((pe[l] & 3) << 3) | (pe[l] >= 3 ? 0x20 : 0));
        dmubTxCtrl(11, lset[0], lanes, symclkKhz, 0x14);
        if (iter == 0) { uint8_t b[5] = { 0x21, lset[0], lset[1], lset[2], lset[3] }; dpcdWr(0x00102u, b, 1u + lanes); }
        else dpcdWr(0x00103u, lset, lanes);
        IODelay(400);
        uint8_t st[6] = {}; dpcdRd(0x00202u, st, 6);
        const uint8_t need0 = 0x11, need1 = (lanes == 4) ? 0x11 : 0x00;
        if ((st[0] & need0) == need0 && (st[1] & need1) == need1) { crOk = true; break; }
        uint8_t mvs = 0, mpe = 0;
        for (int l = 0; l < lanes; l++) {
            const uint8_t adj = (l < 2) ? st[4] : st[5], sh = (l & 1) ? 4 : 0;
            if (((adj >> sh) & 3) > mvs) mvs = (adj >> sh) & 3;
            if (((adj >> (sh + 2)) & 3) > mpe) mpe = (adj >> (sh + 2)) & 3;
        }
        for (int l = 0; l < lanes; l++) { vs[l] = mvs; pe[l] = mpe; }
    }
    if (!crOk) return -3;

    setPat(eqTps == 4 ? 3u : 2u);
    const uint8_t eqDpcd = (eqTps == 4) ? 0x07 : 0x23;
    bool eqOk = false;
    for (int iter = 0; iter < 8; iter++) {
        uint8_t lset[4] = {};
        for (int l = 0; l < lanes; l++)
            lset[l] = static_cast<uint8_t>((vs[l] & 3) | (vs[l] >= 3 ? 4 : 0) | ((pe[l] & 3) << 3) | (pe[l] >= 3 ? 0x20 : 0));
        dmubTxCtrl(11, lset[0], lanes, symclkKhz, 0x14);
        if (iter == 0) { uint8_t b[5] = { eqDpcd, lset[0], lset[1], lset[2], lset[3] }; dpcdWr(0x00102u, b, 1u + lanes); }
        else dpcdWr(0x00103u, lset, lanes);
        IOSleep(4);
        uint8_t st[6] = {}; dpcdRd(0x00202u, st, 6);
        const uint8_t need0 = 0x77, need1 = (lanes == 4) ? 0x77 : 0x00;
        if ((st[0] & need0) == need0 && (st[1] & need1) == need1 && (st[2] & 0x01)) { eqOk = true; break; }
        uint8_t mvs = 0, mpe = 0;
        for (int l = 0; l < lanes; l++) {
            const uint8_t adj = (l < 2) ? st[4] : st[5], sh = (l & 1) ? 4 : 0;
            if (((adj >> sh) & 3) > mvs) mvs = (adj >> sh) & 3;
            if (((adj >> (sh + 2)) & 3) > mpe) mpe = (adj >> (sh + 2)) & 3;
        }
        for (int l = 0; l < lanes; l++) { vs[l] = mvs; pe[l] = mpe; }
    }
    if (!eqOk) return -4;

    wrReg(phxkb::kRegDp0IntCtl, 1u);
    wrReg(phxkb::kRegDp0Framing, 0x10102000u);
    wrReg(phxkb::kRegDp0Scram, 0x0101FF10u);
    wrReg(phxkb::kRegDp0Link, rdReg(phxkb::kRegDp0Link) | 0x10u);
    wrReg(phxkb::kRegDp0Dphy, 0);
    wrReg(phxkb::kRegDp0Prbs, rdReg(phxkb::kRegDp0Prbs) & ~1u);
    dpcdWr1(0x00102u, 0x00);
    return 0;
}

bool PhxGPUDevice::bringupEdp120() {
    const uint32_t curMhz = measureOtgMilliHz(200);
    if (curMhz >= 115000u) {
        display_.millihz = curMhz;
        display_.edp120Active = true;
        gPhxEdpMhz = static_cast<int>(curMhz);
        initBacklight();
        IOLog("PhxGPU: eDP already at %u.%03u Hz\n", curMhz / 1000u, curMhz % 1000u);
        return true;
    }

    // Generalization guard: only retrain 4-lane HBR3 eDP 120 Hz if panel supports >=100 Hz (or forced via phx_edp120=1)
    if (bootEdp120Mode_ == 0) {
        display_.millihz = curMhz;
        gPhxEdpMhz = static_cast<int>(curMhz);
        IOLog("PhxGPU: eDP120 skipped via phx_edp120=0 (keeping %u.%03u Hz)\n", curMhz / 1000u, curMhz % 1000u);
        return true;
    }
    const bool panelWants120 = (bootEdp120Mode_ == 1) ||
                               (display_.hasRealEdid ? (display_.maxHz >= 100u) : (display_.width == 2880u && display_.height == 1800u));
    if (!panelWants120) {
        display_.millihz = curMhz;
        gPhxEdpMhz = static_cast<int>(curMhz);
        IOLog("PhxGPU: panel %ux%u max=%uHz does not require eDP120 retrain (keeping %u.%03u Hz)\n",
              display_.width, display_.height, display_.maxHz, curMhz / 1000u, curMhz % 1000u);
        return true;
    }

    uint8_t caps[4] = {};
    if (dpcdXfer(9, 0x00000u, caps, 4) < 4 || (caps[2] & 0x1Fu) < 4 || caps[1] < 0x14) {
        IOLog("PhxGPU: eDP DPCD caps insufficient (%02x %02x %02x)\n", caps[0], caps[1], caps[2]);
        return false;
    }

    // Boot DMCUB if not already live
    if ((rdReg(phxkb::kRegScratch0) & 3u) != 3u || rdReg(phxkb::kRegInbox1Base) != 0x64000000u) {
        const PhxFwBlob &dm = fwCache_.get(kPhxFwDmcub);
        if (!dm.data || dm.size < 64u) return false;
        const uint32_t ucodeOff = phxkb::le32(dm.data + 24);
        const uint32_t instBytes = phxkb::le32(dm.data + 32);
        if (!stageAndLoadFw(kPhxFwDmcub, ucodeOff, instBytes, 51u, 0x900000u))
            return false;

        vramZero(phxkb::kDmubVram, 0x30000u);
        wrReg(phxkb::kRegDmubCntl2, rdReg(phxkb::kRegDmubCntl2) | 1u);
        wrReg(phxkb::kRegMmhubbubSrst, rdReg(phxkb::kRegMmhubbubSrst) | 0x100u);
        wrReg(phxkb::kRegDmubCntl, rdReg(phxkb::kRegDmubCntl) & ~(1u << 16));
        wrReg(phxkb::kRegInbox1Rptr, 0); wrReg(phxkb::kRegInbox1Wptr, 0);
        wrReg(phxkb::kRegOutbox1Rptr, 0); wrReg(phxkb::kRegOutbox1Wptr, 0);
        wrReg(phxkb::kRegOutbox0Rptr, 0); wrReg(phxkb::kRegOutbox0Wptr, 0);
        wrReg(phxkb::kRegScratch0, 0); wrReg(phxkb::kRegGpintDataIn1, 0);

        wrReg(phxkb::kRegCw3Base, 0x63000000u);
        wrReg(phxkb::kRegCw3Top, 0x80000000u | (0x63000000u + 0x20000u));

        const uint64_t mc4 = fbMcBase_ + phxkb::kDmubVram;
        wrReg(phxkb::kRegCw4Off, static_cast<uint32_t>(mc4));
        wrReg(phxkb::kRegCw4OffHi, static_cast<uint32_t>(mc4 >> 32));
        wrReg(phxkb::kRegCw4Base, 0x64000000u);
        wrReg(phxkb::kRegCw4Top, 0x80000000u | (0x64000000u + 0x4000u));

        const uint64_t mc5 = fbMcBase_ + phxkb::kDmubVram + 0x10000ull;
        wrReg(phxkb::kRegCw5Off, static_cast<uint32_t>(mc5));
        wrReg(phxkb::kRegCw5OffHi, static_cast<uint32_t>(mc5 >> 32));
        wrReg(phxkb::kRegCw5Base, 0x65000000u);
        wrReg(phxkb::kRegCw5Top, 0x80000000u | (0x65000000u + 0x10000u));
        wrReg(phxkb::kRegRegion5Off, static_cast<uint32_t>(mc5));
        wrReg(phxkb::kRegRegion5OffHi, static_cast<uint32_t>(mc5 >> 32));
        wrReg(phxkb::kRegRegion5Top, 0x80000000u | 0x0FFFFu);

        const uint64_t mc6 = fbMcBase_ + phxkb::kDmubVram + 0x20000ull;
        wrReg(phxkb::kRegCw6Off, static_cast<uint32_t>(mc6));
        wrReg(phxkb::kRegCw6OffHi, static_cast<uint32_t>(mc6 >> 32));
        wrReg(phxkb::kRegCw6Base, 0x66000000u);
        wrReg(phxkb::kRegCw6Top, 0x80000000u | (0x66000000u + 0x10000u));

        wrReg(phxkb::kRegOutbox0Base, 0xA0000010u); wrReg(phxkb::kRegOutbox0Size, 0x10000u - 0x10u);
        wrReg(phxkb::kRegInbox1Base, 0x64000000u);  wrReg(phxkb::kRegInbox1Size, 0x2000u);
        wrReg(phxkb::kRegOutbox1Base, 0x64002000u); wrReg(phxkb::kRegOutbox1Size, 0x2000u);

        wrReg(phxkb::kRegMmhubbubSrst, rdReg(phxkb::kRegMmhubbubSrst) & ~0x100u);
        wrReg(phxkb::kRegScratch15, 0);
        wrReg(phxkb::kRegDmubCntl, rdReg(phxkb::kRegDmubCntl) | (1u << 16) | (1u << 19));
        wrReg(phxkb::kRegDmubCntl2, rdReg(phxkb::kRegDmubCntl2) & ~1u);

        uint32_t s0 = 0;
        for (int i = 0; i < 100000; i++) {
            s0 = rdReg(phxkb::kRegScratch0);
            if ((s0 & 3u) == 3u) break;
            IODelay(10);
        }
        if ((s0 & 3u) != 3u) {
            IOLog("PhxGPU: DMCUB boot timeout SCRATCH0=0x%08x\n", s0);
            return false;
        }
    }

    const uint32_t oDiv = rdReg(phxkb::kRegPixDiv), oPh = rdReg(phxkb::kRegOtg0Phase);
    const uint32_t oPf = rdReg(phxkb::kRegDp0PixFmt), oVt = rdReg(phxkb::kRegDp0VidTim), oFf = rdReg(phxkb::kRegDig0Fifo);

    uint32_t dispMhz = 0, dppMhz = 0;
    dalSmuSend(0x4u, 750u, &dispMhz);
    dalSmuSend(0x6u, 750u, &dppMhz);
    const uint32_t dent = rdReg(phxkb::kRegDentist);
    wrReg(phxkb::kRegDentist, (dent & ~0x7Fu) | ((dent >> 8) & 0x7Fu));

    dpBlank(true);
    int tr = trainDpLink(4, 810000, 7, 4);
    if (tr != 0) tr = trainDpLink(4, 810000, 7, 3);
    if (tr != 0) tr = trainDpLink(4, 540000, 6, 3);
    if (tr != 0) {
        IOLog("PhxGPU: eDP 4-lane train failed (%d), restoring 2-lane 60Hz\n", tr);
        trainDpLink(2, 810000, 7, 3);
        dpBlank(false);
        return false;
    }

    wrReg(phxkb::kRegPixDiv, (oDiv & ~0x7u) | (1u << 1));
    wrReg(phxkb::kRegDp0PixFmt, oPf | (1u << 30));
    wrReg(phxkb::kRegDp0VidTim, (oVt & ~0xC00u) | (1u << 10));
    wrReg(phxkb::kRegDig0Fifo, (oFf & ~1u) | (1u << 8));
    dpBlank(false);
    IOSleep(200);

    uint8_t st[6] = {};
    dpcdXfer(9, 0x00202u, st, 6);
    const uint32_t mhz = measureOtgMilliHz(300);
    const uint32_t hubpUf = (rdReg(phxkb::kRegHubp0Cntl) >> 28) & 7u;
    const uint32_t optcUf = (rdReg(phxkb::kRegOptcGlb) >> 10) & 1u;
    const uint32_t fifoErr = (rdReg(phxkb::kRegDig0Fifo) >> 28) & 3u;
    const uint32_t steerOvf = (rdReg(phxkb::kRegDp0Steer) >> 4) & 1u;
    const bool ok = (mhz >= 115000u && st[0] == 0x77 && st[1] == 0x77 && (st[2] & 1u) &&
                     !hubpUf && !optcUf && !fifoErr && !steerOvf);

    IOLog("PhxGPU: eDP120 %u.%03u Hz disp=%uMHz dpcd=%02x/%02x/%02x uf=%u/%u fifo=%u steer=%u -> %s\n",
          mhz / 1000u, mhz % 1000u, dispMhz, st[0], st[1], st[2], hubpUf, optcUf, fifoErr, steerOvf,
          ok ? "OK" : "ROLLBACK");
    if (!ok) {
        dpBlank(true);
        wrReg(phxkb::kRegDp0PixFmt, oPf); wrReg(phxkb::kRegDp0VidTim, oVt);
        wrReg(phxkb::kRegPixDiv, oDiv);  wrReg(phxkb::kRegOtg0Phase, oPh);
        wrReg(phxkb::kRegDig0Fifo, oFf & ~1u);
        dpBlank(false);
        display_.millihz = measureOtgMilliHz(200);
        gPhxEdpMhz = static_cast<int>(display_.millihz);
        return false;
    }
    display_.millihz = mhz;
    display_.edp120Active = true;
    gPhxEdpMhz = static_cast<int>(mhz);
    initBacklight();
    return true;
}

// ---- Stage A4: MMHUB 3.0.1 + VCN 4.0.2 Unified Queue (phxvcn.c) ------------------------------------------
bool PhxGPUDevice::bringupVcn() {
    const PhxFwBlob &vfw = fwCache_.get(kPhxFwVcn);
    if (!vfw.data || vfw.size < 64u) return false;
    const uint32_t ucodeSz = phxkb::le32(vfw.data + 20);
    const uint32_t ucodeOff = phxkb::le32(vfw.data + 24);
    if (!ucodeSz || ucodeOff + ucodeSz > vfw.size) return false;

    uint64_t tmrAddr = 0;
    if (!stageAndLoadFw(kPhxFwVcn, ucodeOff, ucodeSz, 13u, 0x900000u, &tmrAddr)) {
        gPhxVcnReady = -1;
        return false;
    }

    // 0. Enable MMHUB 3.0.1 L2 cache & VMID 0 system domain
    wrReg(0x1A8F0u, 0); wrReg(0x1A8EFu, 0x00FFFFFFu); wrReg(0x1A8EEu, 0);
    wrReg(0x1A712u, 0xFFFFFFFFu); wrReg(0x1A713u, 0x0000000Fu); wrReg(0x1A714u, 0); wrReg(0x1A715u, 0);
    wrReg(0x1A8F3u, 0x00001859u);
    wrReg(0x1A700u, 0x00080E01u);
    wrReg(0x1A701u, 0x00000003u);
    wrReg(0x1A702u, 0x80130009u);
    wrReg(0x1A718u, 0x00000001u);
    wrReg(0x1A71Eu, 0x00003FE0u);
    wrReg(0x1A709u, 0x00060000u);
    wrReg(0x1A708u, 0x00000002u);
    wrReg(0x1A740u, 0x01FFFE01u);
    for (uint32_t e = 0; e < 18u; e++) {
        wrReg(0x1A787u + 2u * e, 0xFFFFFFFFu);
        wrReg(0x1A788u + 2u * e, 0x0000001Fu);
    }
    wrReg(0x1A774u, 0x00F80001u);
    IOSleep(1);

    // 1. Power-cycle VCN via SMU 13.0.4
    auto vr = [](uint32_t o) -> uint32_t { return phxkb::kVcnBase + o; };
    uint32_t smuResp = 0, smuAfter = 0;
    const uint32_t curPs = rdReg(vr(phxkb::kVcnPowerStatus));
    if (curPs != 0xFFFFFFFFu && (curPs & 0x104u)) {
        wrReg(vr(phxkb::kVcnDpgPause), 0);
        wrReg(vr(phxkb::kVcnPowerStatus), curPs & ~((1u << 2) | (1u << 8)));
        smuSend(phxhw::kPpsmcPowerDownVcn, 0, &smuResp, &smuAfter);
        IOSleep(5);
    }
    if (smuSend(phxhw::kPpsmcPowerUpVcn, 0, &smuResp, &smuAfter) != kIOReturnSuccess || smuResp != 1u) {
        gPhxVcnReady = -2;
        IOLog("PhxGPU: VCN PowerUpVcn failed resp=0x%x\n", smuResp);
        return false;
    }
    smuSend(phxhw::kPpsmcSetSoftMaxVcn, 0xFFFFFFFFu, &smuResp, &smuAfter);
    IOSleep(2);

    // 2. Prepare VRAM stack, fw_shared, fw_log, ring, fence
    vramZero(phxkb::kVcnStackOff, 4096u);
    vramZero(phxkb::kVcnFwShOff,  4096u);
    vramZero(phxkb::kVcnFwLogOff, 4096u);
    vramZero(phxkb::kVcnRingOff,  4096u);
    vramZero(phxkb::kVcnFenceOff, 4096u);

    vramWr32(phxkb::kVcnFwLogOff + 0u,  20u);
    vramWr32(phxkb::kVcnFwLogOff + 4u,  20u);
    vramWr32(phxkb::kVcnFwLogOff + 8u,  4096u);
    vramWr32(phxkb::kVcnFwLogOff + 12u, 20u);
    vramWr32(phxkb::kVcnFwLogOff + 16u, 0u);

    phxkb::Vcn4FwShared fwsh;
    bzero(&fwsh, sizeof(fwsh));
    fwsh.present_flag_0 = (1u << 2) | (1u << 4) | (1u << 10) | (1u << 11);
    fwsh.sq_is_enabled = 1;
    const uint64_t fwlogMc = fbMcBase_ + phxkb::kVcnFwLogOff;
    fwsh.fw_log_is_enabled = 1;
    fwsh.fw_log_addr_lo = static_cast<uint32_t>(fwlogMc);
    fwsh.fw_log_addr_hi = static_cast<uint32_t>(fwlogMc >> 32);
    fwsh.fw_log_size = 4096u;
    fwsh.smu_interface_type = 1;
    fwsh.drm_key_method = 2;
    vramCopy(phxkb::kVcnFwShOff, &fwsh, (sizeof(fwsh) + 3u) & ~3u);
    hdpFlush();

    wrReg(vr(phxkb::kVcnDpgPause), 0);
    wrReg(vr(phxkb::kVcnPowerStatus), (rdReg(vr(phxkb::kVcnPowerStatus)) & ~0x3u) | 1u);
    wrReg(vr(phxkb::kVcnPowerStatus), rdReg(vr(phxkb::kVcnPowerStatus)) | (1u << 2) | (1u << 8));

    // 3. Build indirect DPG SRAM table and submit via PSP VCN0_RAM(49)
    uint32_t sram[96];
    uint32_t sn = 0;
    auto emit = [&sram, &sn](uint32_t reg, uint32_t val) {
        sram[sn++] = phxkb::vcnDpgOff(reg);
        sram[sn++] = val;
    };
    emit(phxkb::kVcnVcpuCntl, (0xFFu << 20) | (1u << 9) | (1u << 28));
    emit(phxkb::kVcnMastIntEn, 0u);
    emit(phxkb::kVcnLmiCtrl, (1u << 8) | (1u << 9) | (1u << 14) | (1u << 12) | (1u << 13) | (1u << 21) | 8u | 0x00100000u);
    emit(phxkb::kVcnMpcCntl, 0x2u << 3);
    emit(phxkb::kVcnMpcSetMuxA0, (1u << 6) | (2u << 12) | (3u << 18) | (4u << 24));
    emit(phxkb::kVcnMpcSetMuxB0, (1u << 6) | (2u << 12) | (3u << 18) | (4u << 24));
    emit(phxkb::kVcnMpcSetMux,   (0u << 0) | (1u << 3)  | (2u << 6));

    emit(phxkb::kVcnLmiVcpuCache0Lo, 0u);
    emit(phxkb::kVcnLmiVcpuCache0Hi, 0u);
    emit(phxkb::kVcnVcpuCacheOff0, 0u);
    emit(phxkb::kVcnVcpuCacheSz0, 0u);
    emit(phxkb::kVcnLmiVcpuCache1Lo, 0u);
    emit(phxkb::kVcnLmiVcpuCache1Hi, 0u);
    emit(phxkb::kVcnVcpuCacheOff1, 0u);
    emit(phxkb::kVcnVcpuCacheSz1, phxkb::kVcnStackSz);

    const uint64_t ctxMc  = fbMcBase_ + phxkb::kVcnCtxOff;
    const uint64_t fwshMc = fbMcBase_ + phxkb::kVcnFwShOff;
    emit(phxkb::kVcnLmiVcpuCache2Lo, static_cast<uint32_t>(ctxMc));
    emit(phxkb::kVcnLmiVcpuCache2Hi, static_cast<uint32_t>(ctxMc >> 32));
    emit(phxkb::kVcnVcpuCacheOff2, 0u);
    emit(phxkb::kVcnVcpuCacheSz2, phxkb::kVcnCtxSz);
    emit(phxkb::kVcnLmiVcpuNc0Lo, static_cast<uint32_t>(fwshMc));
    emit(phxkb::kVcnLmiVcpuNc0Hi, static_cast<uint32_t>(fwshMc >> 32));
    emit(phxkb::kVcnVcpuNcOff0, 0u);
    emit(phxkb::kVcnVcpuNcSz0, 4096u);
    emit(phxkb::kVcnGfx10AddrConfig, phxhw::kGbAddrConfigPhoenix);
    emit(phxkb::kVcnVcpuCntl, (0xFFu << 20) | (1u << 9));
    emit(phxkb::kVcnLmiCtrl2, 0x1Fu << 17);
    emit(phxkb::kVcnMastIntEn, 0x2u);

    uint64_t lout[4] = {};
    if (pspStageFirmware(0x980000u, sram, sn * 4u) != kIOReturnSuccess ||
        pspLoadIpFw(49u, 0x980000u, sn * 4u, lout) != kIOReturnSuccess || lout[0] != 0) {
        gPhxVcnReady = -3;
        IOLog("PhxGPU: VCN0_RAM(49) indirect SRAM load failed status=0x%llx\n", (unsigned long long)lout[0]);
        return false;
    }

    // 4. Arm Unified Ring + NBIO BIF_VCN0_DOORBELL_RANGE
    const uint64_t ringMc = fbMcBase_ + phxkb::kVcnRingOff;
    wrReg(vr(phxkb::kVcnRbBaseLo), static_cast<uint32_t>(ringMc));
    wrReg(vr(phxkb::kVcnRbBaseHi), static_cast<uint32_t>(ringMc >> 32));
    wrReg(vr(phxkb::kVcnRbSize),   phxkb::kVcnRingDw);

    wrReg(vr(phxkb::kVcnRbEnable), rdReg(vr(phxkb::kVcnRbEnable)) & ~0x4u);
    vramWr32(phxkb::kVcnFwShOff + 16u, 0x00000101u);
    hdpFlush();
    wrReg(vr(phxkb::kVcnRbRptr), 0u);
    wrReg(vr(phxkb::kVcnRbWptr), 0u);
    uint32_t vwptr = rdReg(vr(phxkb::kVcnRbRptr));
    wrReg(vr(phxkb::kVcnRbWptr), vwptr);
    wrReg(vr(phxkb::kVcnRbEnable), rdReg(vr(phxkb::kVcnRbEnable)) | 0x4u);
    vramWr32(phxkb::kVcnFwShOff + 16u, 0x00000001u);
    hdpFlush();

    auto pciepRd = [this](uint32_t dw) -> uint32_t {
        wrReg(0x14u, dw * 4u); (void)rdReg(0x14u); return rdReg(0x15u);
    };
    auto pciepWr = [this](uint32_t dw, uint32_t val) {
        wrReg(0x14u, dw * 4u); (void)rdReg(0x14u); wrReg(0x15u, val); (void)rdReg(0x15u);
    };
    const uint32_t regBifDb = 0x10400u + 0x4F0AF3u;
    const uint32_t oldBif = pciepRd(regBifDb);
    pciepWr(regBifDb, (oldBif & ~(0x00000FFCu | 0x001F0000u)) | (((0x310u << 2) & 0xFFCu) | (8u << 16)));
    wrReg(vr(phxkb::kVcnRb1DbCtrl), (phxkb::kVcnDbIndex << 2) | (1u << 30));

    auto ringPush = [this, &vwptr](uint32_t v) {
        vramWr32(phxkb::kVcnRingOff + static_cast<uint64_t>(vwptr & (phxkb::kVcnRingDw - 1u)) * 4u, v);
        vwptr = (vwptr + 1u) & (phxkb::kVcnRingDw - 1u);
    };
    auto ringCommit = [this, &vwptr, &ringPush, &vr](bool writeMmioWptr) {
        while (vwptr & 0x3Fu) ringPush(0u);
        __asm__ __volatile__("sfence" ::: "memory");
        hdpFlush();
        ringDoorbell(static_cast<uint64_t>(phxkb::kVcnDbIndex) * 4ull, vwptr);
        if (writeMmioWptr) wrReg(vr(phxkb::kVcnRbWptr), vwptr);
    };
    auto waitFence = [this](uint32_t expect, int timeoutMs) -> bool {
        for (int i = 0; i < timeoutMs * 10; i++) {
            if (vramRd32(phxkb::kVcnFenceOff) == expect) return true;
            IODelay(100);
        }
        return false;
    };

    // TEST 1: RING_TEST
    const uint32_t rptr0 = rdReg(vr(phxkb::kVcnRbRptr));
    ringPush(1u); // VCN_ENC_CMD_END
    ringCommit(false);
    bool rOk = false;
    for (int i = 0; i < 3000; i++) {
        if (rdReg(vr(phxkb::kVcnRbRptr)) != rptr0) { rOk = true; break; }
        IODelay(100);
    }
    if (!rOk) {
        gPhxVcnReady = -4;
        IOLog("PhxGPU: VCN RING_TEST failed (rptr=%u status=0x%x)\n", rdReg(vr(phxkb::kVcnRbRptr)), rdReg(vr(phxkb::kVcnStatus)));
        return false;
    }

    // TEST 2: FENCE_TEST
    vramWr32(phxkb::kVcnFenceOff, 0u);
    hdpFlush();
    const uint64_t fenceMc = fbMcBase_ + phxkb::kVcnFenceOff;
    ringPush(3u); // VCN_ENC_CMD_FENCE
    ringPush(static_cast<uint32_t>(fenceMc));
    ringPush(static_cast<uint32_t>(fenceMc >> 32));
    ringPush(0xCAFEBABEu);
    ringPush(1u);
    ringCommit(true);
    if (!waitFence(0xCAFEBABEu, 500)) {
        gPhxVcnReady = -5;
        IOLog("PhxGPU: VCN FENCE_TEST failed\n");
        return false;
    }

    // TEST 3: DECODE CREATE + DESTROY IB_TEST
    auto submitDec = [this, &ringPush, &ringCommit, fenceMc](const uint32_t *msgDw, uint32_t ndw, uint32_t fval) {
        vramZero(phxkb::kVcnMsgOff, 4096u);
        vramCopy(phxkb::kVcnMsgOff, msgDw, ndw * 4u);
        uint32_t ib[48];
        bzero(ib, sizeof(ib));
        uint32_t n = 0;
        const uint32_t packDw = 33u + 4u + 2u;
        ib[n++] = 0x00000010u; ib[n++] = 0x30000002u;
        const uint32_t csIdx = n++;
        ib[n++] = packDw;
        ib[n++] = 0x00000010u; ib[n++] = 0x30000001u; ib[n++] = 0x00000003u; ib[n++] = packDw * 4u;
        ib[n++] = 33u * 4u + 8u; ib[n++] = 0x00000001u;
        const uint64_t msgMc = fbMcBase_ + phxkb::kVcnMsgOff;
        ib[n++] = 0x00000001u;
        ib[n++] = static_cast<uint32_t>(msgMc >> 32);
        ib[n++] = static_cast<uint32_t>(msgMc);
        uint32_t csum = 0;
        for (uint32_t i = 0; i < packDw; i++) csum += ib[csIdx + 2u + i];
        ib[csIdx] = csum;
        const uint32_t ibLenDw = 43u;
        vramCopy(phxkb::kVcnIbOff, ib, ibLenDw * 4u);
        hdpFlush();
        const uint64_t ibMc = fbMcBase_ + phxkb::kVcnIbOff;
        ringPush(2u); ringPush(0u);
        ringPush(static_cast<uint32_t>(ibMc)); ringPush(static_cast<uint32_t>(ibMc >> 32));
        ringPush(ibLenDw);
        ringPush(3u); ringPush(static_cast<uint32_t>(fenceMc)); ringPush(static_cast<uint32_t>(fenceMc >> 32));
        ringPush(fval);
        ringPush(1u);
        ringCommit(true);
    };
    static const uint32_t kCreateMsg[16] = {
        0x28u, 0x38u, 1u, 0u, 1u, 0u, 1u, 0x28u, 0x10u, 0u, 7u, 0u, 0x780u, 0x440u, 0u, 0u
    };
    static const uint32_t kDestroyMsg[8] = {
        0x28u, 0x18u, 0u, 2u, 1u, 0u, 0u, 0u
    };
    submitDec(kCreateMsg, 16u, 0x11223344u);
    if (!waitFence(0x11223344u, 1000)) {
        gPhxVcnReady = -6;
        IOLog("PhxGPU: VCN DECODE CREATE test failed\n");
        return false;
    }
    submitDec(kDestroyMsg, 8u, 0x55667788u);
    if (!waitFence(0x55667788u, 1000)) {
        gPhxVcnReady = -7;
        IOLog("PhxGPU: VCN DECODE DESTROY test failed\n");
        return false;
    }

    adoptHwRing(PHX_RING_VCN, phxkb::kVcnRingOff, phxkb::kVcnRingDw, phxkb::kVcnFenceOff,
                phxkb::kVcnFenceOff, static_cast<uint64_t>(phxkb::kVcnDbIndex) * 4ull, vwptr);
    gPhxVcnReady = 1;
    IOLog("PhxGPU: VCN 4.0.2 brought up, passed 3 HW tests, and adopted in-kernel (tmr=0x%llx)\n",
          (unsigned long long)tmrAddr);
    return true;
}

void PhxGPUDevice::setupDcnGart() {
    if (!mmioVirt_ || !fbVirt_ || !fbPhys_ || !fbMcBase_) return;

    const uint64_t gartStart   = phxkb::kGartVa;
    const uint64_t gartEnd     = phxkb::kGartVa + phxkb::kGartPages * 4096ull - 1ull;
    // On AMD Phoenix APU, GPU-internal VRAM physical base is MMMC_VM_FB_OFFSET << 24 (NOT PCIe BAR0 fbPhys_!)
    const uint32_t mmFbOffReg  = rdReg(phxhw::kRegMmmvmFbOffset);
    const uint64_t vramBaseOff = (mmFbOffReg != 0u && mmFbOffReg != 0xFFFFFFFFu)
                                 ? (static_cast<uint64_t>(mmFbOffReg) << 24)
                                 : fbPhys_;
    const uint64_t ptBase      = (vramBaseOff + phxkb::kGartPtOff) | 1ull;

    const uint32_t oldFbBase  = rdReg(phxhw::kRegDcnVmFbLocBase);
    const uint32_t oldFbTop   = rdReg(phxhw::kRegDcnVmFbLocTop);
    const uint32_t oldFbOff   = rdReg(phxhw::kRegDcnVmFbOffset);
    const uint32_t oldCtx0Lo  = rdReg(phxhw::kRegDcnVmCtx0PtBaseLo);
    const uint32_t oldL1Tlb   = rdReg(phxhw::kRegHubpreq0L1TlbCntl);
    const uint32_t oldSurfCfg = rdReg(phxhw::kRegHubp0SurfConfig);
    const uint32_t oldCnvcFmt = rdReg(phxhw::kRegCnvc0SurfPixFmt);

    // 1. Mirror the 128 MiB flat VMID 0 GART page table into MMHUB 3.0.1 using vramBaseOff
    wrReg(phxhw::kRegMmmvmSysAperLow,  static_cast<uint32_t>(fbMcBase_ >> 18));
    wrReg(phxhw::kRegMmmvmSysAperHigh, static_cast<uint32_t>((fbMcBase_ + fbSize_ - 1ull) >> 18));
    wrReg(phxhw::kRegMmvmCtx0PtStartLo, static_cast<uint32_t>(gartStart >> 12));
    wrReg(phxhw::kRegMmvmCtx0PtStartHi, static_cast<uint32_t>(gartStart >> 44));
    wrReg(phxhw::kRegMmvmCtx0PtEndLo,   static_cast<uint32_t>(gartEnd >> 12));
    wrReg(phxhw::kRegMmvmCtx0PtEndHi,   static_cast<uint32_t>(gartEnd >> 44));
    wrReg(phxhw::kRegMmvmCtx0PtBaseLo,  static_cast<uint32_t>(ptBase));
    wrReg(phxhw::kRegMmvmCtx0PtBaseHi,  static_cast<uint32_t>(ptBase >> 32));
    flushMmhubTlb(0u);

    // 2. Program DCN 3.1.4 DCHUBBUB VMID 0 and VMID 15 (dcn31_hubbub.c / dcn20_vmid.c)
    if (oldFbBase == 0) {
        wrReg(phxhw::kRegDcnVmFbLocBase, static_cast<uint32_t>(fbMcBase_ >> 24));
        wrReg(phxhw::kRegDcnVmFbLocTop,  static_cast<uint32_t>((fbMcBase_ + fbSize_ - 1ull) >> 24));
        wrReg(phxhw::kRegDcnVmFbOffset,  static_cast<uint32_t>(vramBaseOff >> 24));
        wrReg(phxhw::kRegDcnVmAgpBot,    0u);
        wrReg(phxhw::kRegDcnVmAgpTop,    0u);
        wrReg(phxhw::kRegDcnVmAgpBase,   0u);
    }

    auto programDcnVmid = [&](uint32_t rCntl, uint32_t rBaseHi, uint32_t rBaseLo,
                              uint32_t rStartHi, uint32_t rStartLo, uint32_t rEndHi, uint32_t rEndLo) -> bool {
        wrReg(rStartHi, static_cast<uint32_t>((gartStart >> 44) & 0xFu));
        wrReg(rStartLo, static_cast<uint32_t>(gartStart >> 12));
        wrReg(rEndHi,   static_cast<uint32_t>((gartEnd >> 44) & 0xFu));
        wrReg(rEndLo,   static_cast<uint32_t>(gartEnd >> 12));
        wrReg(rCntl,    0u); // depth=0 (flat 1-level PT), block_size=0
        wrReg(rBaseHi,  static_cast<uint32_t>(ptBase >> 32));
        // Per DCN hardware spec, PAGE_TABLE_BASE_ADDR_LO32 must be written last and polled for bit 0 == 1
        wrReg(rBaseLo,  static_cast<uint32_t>(ptBase));
        for (int i = 0; i < 10000; i++) {
            if (rdReg(rBaseLo) & 1u) return true;
            IODelay(5);
        }
        return false;
    };

    const bool ready0  = programDcnVmid(phxhw::kRegDcnVmCtx0Cntl,
                                        phxhw::kRegDcnVmCtx0PtBaseHi,  phxhw::kRegDcnVmCtx0PtBaseLo,
                                        phxhw::kRegDcnVmCtx0PtStartHi, phxhw::kRegDcnVmCtx0PtStartLo,
                                        phxhw::kRegDcnVmCtx0PtEndHi,   phxhw::kRegDcnVmCtx0PtEndLo);
    const bool ready15 = programDcnVmid(phxhw::kRegDcnVmCtx15Cntl,
                                        phxhw::kRegDcnVmCtx15PtBaseHi,  phxhw::kRegDcnVmCtx15PtBaseLo,
                                        phxhw::kRegDcnVmCtx15PtStartHi, phxhw::kRegDcnVmCtx15PtStartLo,
                                        phxhw::kRegDcnVmCtx15PtEndHi,   phxhw::kRegDcnVmCtx15PtEndLo);

    // Ensure HUBPREQ0 L1 TLB is enabled with SYSTEM_ACCESS_MODE=3 (dcn20_hubp.c)
    wrReg(phxhw::kRegHubpreq0SysAperLow,  static_cast<uint32_t>(fbMcBase_ >> 18));
    wrReg(phxhw::kRegHubpreq0SysAperHigh, static_cast<uint32_t>((fbMcBase_ + fbSize_ - 1ull) >> 18));
    const uint32_t newL1Tlb = (oldL1Tlb & ~0x19u) | 0x19u; // ENABLE_L1_TLB=1 | SYSTEM_ACCESS_MODE=3
    wrReg(phxhw::kRegHubpreq0L1TlbCntl, newL1Tlb);
    flushMmhubTlb(0u);

    curDcnPixFmt_ = oldSurfCfg & 0x7Fu;
    dcnGartReady_ = ready0;
    gPhxDcnGart   = static_cast<int>(mmFbOffReg);
    IOLog("PhxGPU: DCN/MMHUB GART %s/%s (mmFbOff=0x%x vramOff=0x%llx fb=0x%x..0x%x off=0x%x pt=0x%llx oldCtx0=0x%x l1=0x%x->0x%x surf=0x%x cnvc=0x%x)\n",
          ready0 ? "OK" : "TO", ready15 ? "OK" : "TO", mmFbOffReg, (unsigned long long)vramBaseOff,
          oldFbBase, oldFbTop, oldFbOff, (unsigned long long)ptBase, oldCtx0Lo,
          oldL1Tlb, newL1Tlb, oldSurfCfg, oldCnvcFmt);
}

bool PhxGPUDevice::bringupAll(bool isWake) {
    if (!fwCache_.isLoaded()) {
        IOLog("PhxGPU: bringupAll(%d) called without fwCache!\n", isWake ? 1 : 0);
        return false;
    }
    const uint64_t t0 = mach_absolute_time();
    if (!bringupPspSmu())    { gPhxStage = -2; return false; }
    gPhxStage = 4;
    if (!bringupMesQueues()) { gPhxStage = -3; return false; }
    gPhxStage = 5;
    if (bringupEdp120())       gPhxStage = 6;
    if (bringupVcn())          gPhxStage = 7;
    setupDcnGart();
    if (isWake) configureCpuCppc(static_cast<uint8_t>(gPhxCpuEpp));
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
    IOLog("PhxGPU: pure-kernel %s hardware bring-up finished in %llu ms\n",
          isWake ? "wake" : "boot", static_cast<unsigned long long>(ns / 1000000ull));
    return true;
}

#endif /* PHX_KERNEL_BRINGUP_H */
