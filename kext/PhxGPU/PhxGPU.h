// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room AMD Phoenix (RDNA3 / Radeon 780M) macOS Kernel GPU Driver.
// kext/PhxGPU/PhxGPU.h
//
#ifndef PHX_GPU_H
#define PHX_GPU_H

#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLocks.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <kern/thread_call.h>
#include <stdint.h>

#include "../../include/phx_gpu_abi.h"
#include "PhxAmdHwDefs.h"
#include "PhxKernelFw.h"
#include "PhxGpuVm.h"

class PhxGPUUserClient;

struct PhxHwRing {
    bool           ready{false};
    uint64_t       ringVramOff{0};
    uint32_t       ringDw{0};
    uint64_t       wbVramOff{0};
    uint64_t       fenceVramOff{0};
    uint64_t       doorbellByteOff{0};
    uint32_t       wptr{0};
    uint64_t       lastSeq{0};
    uint32_t       lastVmid{0};
    PhxGpuVmSpace *lastVm{nullptr};
};

struct PhxDisplayState {
    uint32_t width{2880};
    uint32_t height{1800};
    uint32_t bytesPerRow{2880 * 4};
    uint32_t millihz{120000};
    uint32_t maxHz{120};
    uint32_t hBlank{80};
    uint32_t hSyncOff{32};
    uint32_t hSyncWidth{32};
    uint32_t vBlank{44};
    uint32_t vSyncOff{3};
    uint32_t vSyncWidth{6};
    uint32_t physMmW{301};
    uint32_t physMmH{188};
    uint64_t scanoutGartVa{0};
    uint64_t scanoutVramOff{0};
    bool     edp120Active{false};
    bool     hasRealEdid{false};
    uint8_t  edid[128]{};
};

struct PhxDisplayInfoOut {
    uint32_t width;
    uint32_t height;
    uint32_t hBlank;
    uint32_t hSyncOff;
    uint32_t hSyncWidth;
    uint32_t vBlank;
    uint32_t vSyncOff;
    uint32_t vSyncWidth;
    uint32_t maxHz;
    uint32_t curHz;
    uint32_t physMmW;
    uint32_t physMmH;
    uint32_t numCu;
    uint32_t deviceId;
    uint32_t hasRealEdid;
    uint32_t reserved;
    char     modelName[64];
    uint8_t  edid[128];
};

struct PhxPerfStatsOut {
    uint32_t busyPct;
    uint32_t gfxclkMhz;
    uint64_t allocSysBytes;
    uint64_t inUseSysBytes;
    uint64_t vramUsedBytes;
    uint64_t vramTotalBytes;
    uint64_t submits;
};

struct PhxOtgPhaseOut {
    uint32_t vCount;
    uint32_t vTotal;
    uint32_t vBlankStart;
    uint32_t vBlankEnd;
    uint32_t frameCount;
    uint32_t exactMilliHz;
};

// Primary PCI GPU Driver (matches AMD Phoenix 1002:15bf / 15c8 / 164e / 1900)
class PhxGPUDevice : public IOService {
    OSDeclareDefaultStructors(PhxGPUDevice)

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) override;
    IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
                           OSDictionary *properties, IOUserClient **handler) override;
    IOReturn newUserClientForProvider(IOService *attachProvider, task_t owningTask,
                                      void *securityID, UInt32 type,
                                      OSDictionary *properties, IOUserClient **handler);
    IOReturn callPlatformFunction(const OSSymbol *functionName, bool waitForFunction,
                                  void *param1, void *param2, void *param3, void *param4) override;

    // Hardware register & memory accessors
    uint32_t rdReg(uint32_t dwOff) const;
    void     wrReg(uint32_t dwOff, uint32_t val) const;
    void     hdpFlush() const;
    void     ringDoorbell(uint64_t byteOff, uint32_t val) const;

    uint32_t vramRd32(uint64_t byteOff) const;
    void     vramWr32(uint64_t byteOff, uint32_t val) const;
    void     vramZero(uint64_t byteOff, uint32_t bytes) const;
    void     vramCopy(uint64_t byteOff, const void *src, uint32_t bytes) const;

    // GPUVM hardware helpers (called by PhxVmidPool under submitLock_)
    void programVmidContext(uint32_t vmid, uint64_t pdb2Phys);
    void flushVmidTlb(uint32_t vmid);
    void flushMmhubTlb(uint32_t vmid);
    void drainRingsFor(uint32_t ringId);
    void drainAllRings();
    void noteVmidEvict();

    // Kernel-internal API used by PhxGPUUserClient and PhxDisplay.kext
    void     getGpuInfo(PhxGpuInfo &out, uint32_t clientId) const;
    bool     isHardwareReady() const { return hwBooted_; }
    uint64_t fbMcBase() const { return fbMcBase_; }
    uint64_t fbPhysBase() const { return fbPhys_; }
    uint64_t fbSizeBytes() const { return fbSize_; }
    uint64_t fbApertureBytes() const { return fbAperLen_; }
    IODeviceMemory *fbApertureDescriptor() const;

    // VRAM bump/block allocator for user BOs (inside kVramUserPoolOff..kVramUserPoolEnd)
    bool allocVramBlock(uint64_t size, uint64_t align, uint64_t &vramOffOut);
    void freeVramBlock(uint64_t vramOff, uint64_t size);

    // Command submission & low-latency fence wait
    IOReturn submitIbs(PhxGpuVmSpace *vm, uint32_t ringId, const PhxIbDesc *ibs,
                       uint32_t numIbs, uint64_t &seqOut, uint32_t &vmidOut);
    IOReturn waitFence(uint32_t ringId, uint64_t seq, uint32_t timeoutUs,
                       uint64_t &completedOut, uint32_t &elapsedUsOut, bool &timedOut);
    uint64_t queryFence(uint32_t ringId) const;
    void     detachVmSpace(PhxGpuVmSpace *vm);

    // DCN 3.1.4 zero-copy primary surface scanout flip (also called by PhxDisplay.kext)
    IOReturn flipPrimarySurface(uint64_t mcAddr, uint32_t pitchPixels, uint32_t width,
                                uint32_t height, bool waitVsync, uint64_t *frameOut,
                                uint32_t dcnPixFmt = 8u);
    IOReturn mapGartScanoutSlot(uint32_t slot, const uint64_t *physPages, uint64_t numPages,
                                uint64_t *gartVaOut);
    IOReturn mapAndFlipPages(const uint64_t *physPages, uint64_t numPages,
                             uint32_t pitchPixels, uint32_t width, uint32_t height,
                             bool waitVsync, uint64_t *frameOut);
    void     getDisplayState(PhxDisplayState &out) const;
    uint32_t readOtgFrameCount() const;
    bool     readOtgPhase(PhxOtgPhaseOut &out) const;

    // DCN 3.1.4 eDP hardware backlight (PWM or DPCD AUX auto-detected) & Night Shift / ColorSync gamut matrix
    void     initBacklight();
    uint32_t getBrightness() const { return blLevel_; }
    IOReturn setBrightness(uint32_t level0To1024);
    IOReturn setGammaMatrix(uint16_t rS213, uint16_t gS213, uint16_t bS213);

    // DCN 3.1.4 HUBP0 + CNVC0 native hardware cursor (zero-latency, bypasses Metal composition)
    IOReturn setCursorImage(const uint32_t *argbPixels, uint32_t width, uint32_t height,
                            uint32_t srcStridePx, bool premultiplied);
    IOReturn setCursorState(int32_t x, int32_t y, bool visible);

    // AMD Zen 4 (Ryzen 7 7840HS) native hardware autonomous CPPC + P0/CPB boost
    void     configureCpuCppc(uint8_t epp);

    // Universal Phoenix/Hawk Point display/EDID probe, display sleep power, AC/battery adaptive profile & GPU perf stats
    void     probeDisplayHardware();
    bool     readAuxEdid(uint8_t edidOut[256], uint32_t &bytesOut) const;
    void     getDisplayInfo(PhxDisplayInfoOut &out) const;
    void     setDisplayPower(bool on);
    void     setPowerSource(bool onAc);
    void     getPerfStats(PhxPerfStatsOut &out);
    void     accountBoBytes(int64_t sysDelta, int64_t vramDelta);
    const char *gpuModelName() const;

    // SMU 13.0.4 Radeon 780M GFXCLK DPM telemetry & boost
    void     configureGfxClocks();
    uint32_t queryGfxclkMhz();
    IOReturn setGfxclkMinMhz(uint32_t mhz);
    IOReturn setGfxclkMaxMhz(uint32_t mhz);
    IOReturn setGfxclkHardMinMhz(uint32_t mhz);

    uint32_t allocClientId();

private:
    // PSP 13.0.4 & SMU 13.0.4 primitives
    IOReturn pspDestroyRing();
    IOReturn pspCreateRing(uint64_t ringVramOff);
    IOReturn pspStageFirmware(uint32_t fwBufOff, const void *data, uint32_t len);
    IOReturn pspSubmitRaw(uint32_t cmdId, const uint32_t payload[6], uint64_t out[4]);
    IOReturn pspLoadIpFw(uint32_t fwType, uint32_t fwBufOff, uint32_t len, uint64_t out[4]);
    IOReturn pspAutoloadRlc(uint64_t out[4]);
    IOReturn smuSend(uint32_t msg, uint32_t arg, uint32_t *respOut, uint32_t *argOut);

    // Pure in-kernel RDNA3 hardware bring-up (implemented in PhxKernelBringup.h)
    static void bringupThreadEntry(thread_call_param_t param0, thread_call_param_t param1);
    void runBringupWorker();
    void grbmSelect(uint32_t me, uint32_t pipe, uint32_t queue, uint32_t vmid) const;
    bool stageAndLoadFw(PhxFwId id, uint32_t fileOff, uint32_t len, uint32_t fwType,
                        uint32_t fwBufOff, uint64_t *tmrAddrOut = nullptr);
    void buildComputeMqd(uint64_t mqd, uint64_t ring, uint64_t wb, uint64_t eop, uint32_t dbIdx) const;
    void programHqd(uint32_t me, uint32_t pipe, uint64_t mqd, uint64_t ring,
                    uint64_t wb, uint32_t pq, uint32_t db) const;
    bool mesSubmit(void *pkt, size_t size, size_t apiStatusOff, uint32_t &schWptr,
                   uint64_t &schSeq, const char *what);
    uint32_t measureOtgMilliHz(uint32_t ms) const;
    int      dpcdXfer(int cmd, uint32_t addr, uint8_t *data, uint32_t len) const;
    int      auxI2cXfer(uint8_t cmd, uint32_t addr, uint8_t *data, uint32_t len) const;
    bool     dmubSend(const uint8_t cmd[64]) const;
    bool     dmubTxCtrl(uint8_t action, uint8_t modeOrLaneset, uint8_t lanes,
                        uint32_t symclkKhz, uint8_t connObj) const;
    uint32_t dalSmuSend(uint32_t msg, uint32_t arg, uint32_t *out) const;
    void     dpBlank(bool blank) const;
    int      trainDpLink(uint8_t lanes, uint32_t symclkKhz, uint8_t rateSetIdx, uint8_t eqTps) const;

    bool bringupPspSmu();
    bool bringupMesQueues();
    bool bringupEdp120();
    bool bringupVcn();
    void setupDcnGart();
    bool bringupAll(bool isWake);
    void adoptHwRing(uint32_t ringId, uint64_t ringOff, uint32_t ringDw,
                     uint64_t wbOff, uint64_t fenceOff, uint64_t dbByteOff, uint32_t initWptr);

    // PCI & BAR mappings
    IOPCIDevice  *pci_{nullptr};
    IOMemoryMap  *fbMap_{nullptr};
    IOMemoryMap  *dbMap_{nullptr};
    IOMemoryMap  *mmioMap_{nullptr};
    uint8_t      *fbVirt_{nullptr};
    uint8_t      *dbVirt_{nullptr};
    uint8_t      *mmioVirt_{nullptr};
    uint64_t      fbPhys_{0};
    uint64_t      fbAperLen_{0};
    uint64_t      fbMcBase_{0};
    uint64_t      fbSize_{0};
    uint32_t      vendorId_{0};
    uint32_t      deviceId_{0};
    uint32_t      revId_{0};

    // Locks & Synchronization
    IOLock       *submitLock_{nullptr};
    IOLock       *vramLock_{nullptr};
    IOLock       *flipLock_{nullptr};
    IOLock       *smuLock_{nullptr};
    thread_call_t bringupCall_{nullptr};

    // Hardware state
    PhxFwCache      fwCache_{};
    PhxHwRing       rings_[PHX_RING_COUNT]{};
    PhxVmidPool     vmidPool_{};
    PhxDisplayState display_{};
    uint32_t        pspRingWptr_{0};
    uint32_t        pspFenceSeq_{0};
    bool            smuPrimed_{false};
    volatile bool   hwBooted_{false};
    volatile bool   stopping_{false};
    unsigned long   powerState_{1};
    uint32_t        nextClientId_{1};

    // Simple VRAM free-block table for user VRAM allocations
    static constexpr uint32_t kMaxVramBlocks = 256u;
    struct VramBlock { uint64_t off; uint64_t size; bool used; };
    VramBlock       vramBlocks_[kMaxVramBlocks]{};
    uint64_t        vramCursor_{phxhw::kVramUserPoolOff};
    uint32_t        gartFlipSlot_{0}; // Ping-pong GART scanout slots (4 slots x 24 MiB)
    uint32_t        curDcnPixFmt_{0}; // Cached DCN HUBP0/CNVC0 pixel format (8=BGRA8, 10=ARGB2101010)
    bool            dcnGartReady_{false};
    // DCN 3.1.4 eDP backlight state (mode: 0=none, 1=PWRSEQ0_PWM, 2=DPCD_AUX)
    uint32_t        blMode_{0};
    uint32_t        blLevel_{768};    // 0..1024
    uint32_t        blPwmPeriod_{0xFFFFu};
    bool            blPwmFrac_{false};
    bool            blAux16Bit_{false};
    // DCN 3.1.4 native hardware cursor state (protected by flipLock_)
    uint32_t        curSlot_{0};
    uint32_t        curWidth_{0};
    uint32_t        curHeight_{0};
    uint32_t        curPitchPx_{64};
    uint32_t        curMode_{3};      // 2=PRE_MULTIPLIED_ALPHA, 3=UN_PRE_MULTIPLIED_ALPHA
    int32_t         curX_{0};
    int32_t         curY_{0};
    bool            curVisible_{false};
    bool            curLoaded_{false};

    // Generalized GPU identity, adaptive AC/battery power & live GPU perf accounting
    uint32_t        numCu_{12};
    uint32_t        acGfxMin_{1800};
    uint32_t        acGfxMax_{2700};
    bool            displayPowered_{true};
    bool            onAcPower_{true};
    int32_t         bootEdp120Mode_{-1}; // -1=auto, 0=disable, 1=force
    volatile SInt64 allocSysBytes_{0};
    volatile SInt64 allocVramBytes_{0};
    volatile SInt64 gpuBusyUsAccum_{0};
    uint64_t        lastPerfTsNs_{0};
    int64_t         lastPerfBusyUs_{0};
    int32_t         lastPerfSubmits_{0};
};

// Per-client Buffer Object entry
struct PhxClientBo {
    bool                inUse{false};
    uint32_t            handle{0};
    uint32_t            flags{0};
    uint64_t            gpuVa{0};
    uint64_t            size{0};
    uint64_t            vramOff{0};     // Non-zero for VRAM_LOCAL BOs
    IOMemoryDescriptor *memDesc{nullptr};
    bool                prepared{false};
    uint64_t           *physPages{nullptr};
    uint64_t            numPages{0};
};

class PhxGPUUserClient : public IOUserClient {
    OSDeclareDefaultStructors(PhxGPUUserClient)

public:
    void     setGpuDevice(PhxGPUDevice *dev) { dev_ = dev; }
    bool     initWithTask(task_t owningTask, void *securityID, UInt32 type, OSDictionary *properties) override;
    bool     start(IOService *provider) override;
    void     stop(IOService *provider) override;
    IOReturn clientClose() override;
    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                            IOExternalMethodDispatch *dispatch, OSObject *target, void *reference) override;
    IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) override;

private:
    IOReturn opGetInfo(IOExternalMethodArguments *args);
    IOReturn opAllocBo(IOExternalMethodArguments *args);
    IOReturn opFreeBo(IOExternalMethodArguments *args);
    IOReturn opImportUserptr(IOExternalMethodArguments *args);
    IOReturn opSubmit(IOExternalMethodArguments *args);
    IOReturn opWaitFence(IOExternalMethodArguments *args);
    IOReturn opQueryFence(IOExternalMethodArguments *args);
    IOReturn opFlipScanout(IOExternalMethodArguments *args);
    IOReturn opFlushTlb(IOExternalMethodArguments *args);

    void freeAllBos();
    void releaseBo(PhxClientBo &bo);
    PhxClientBo *findBo(uint32_t handle);

    static constexpr uint32_t kMaxClientBos = 16384u;

    PhxGPUDevice  *dev_{nullptr};
    task_t         task_{TASK_NULL};
    IOLock        *boLock_{nullptr};
    PhxGpuVmSpace  vm_{};
    PhxClientBo   *bos_{nullptr};
    uint32_t       nextHandle_{1};
    uint32_t       clientId_{0};
};

#endif // PHX_GPU_H
