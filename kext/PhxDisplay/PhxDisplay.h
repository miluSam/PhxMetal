// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room macOS Display, AGDC & Accelerator Kext (PhxDisplay.kext).
// Built exclusively on Apple's IOFramebuffer, IOAccelerator, IOSurface, and
// AppleGraphicsDeviceControl KPIs plus our PhxGPU.kext.
//
#ifndef PHX_DISPLAY_H
#define PHX_DISPLAY_H

#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/graphics/IOAccelerator.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <IOKit/hid/IOHIDEventService.h>
#include <IOKit/hid/IOHIDUsageTables.h>

// ---- Minimal ABI declarations for macOS system kexts (IOSurface & AppleGraphicsDeviceControl) ---

class IOSurface : public OSObject {
public:
    IOMemoryDescriptor *getMemoryDescriptor() const;
    uint32_t getBytesPerRow() const;
    uint32_t getWidth() const;
    uint32_t getHeight() const;
    size_t   getAllocSize() const;
    uint32_t getPixelFormat() const;
};

class IOSurfaceRoot : public IOService {
public:
    IOSurface *lookupSurface(uint32_t surfaceID, task_t task);
};

struct AGDCClientState_t;

class AppleGraphicsDeviceControl : public IOService {
    OSDeclareAbstractStructors(AppleGraphicsDeviceControl)

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    bool terminate(IOOptionBits options = 0) override;
    IOReturn message(UInt32 type, IOService *provider, void *argument = nullptr) override;
    IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
                           OSDictionary *properties, IOUserClient **handler) override;

    // Slot 268: pure virtual legacy hook in AppleGraphicsDeviceControl
    virtual IOReturn vendor_doDeviceAttribute_v1(uint32_t attribute,
                                                 unsigned long *inBuf, unsigned long inSize,
                                                 unsigned long *outBuf, unsigned long *outSize) = 0;
    // Slot 269 (vtable offset 0x858): primary AGDC attribute handler
    virtual IOReturn vendor_doDeviceAttribute(uint32_t attribute,
                                              unsigned long *inBuf, unsigned long inSize,
                                              unsigned long *outBuf, unsigned long *outSize,
                                              AGDCClientState_t *clientState);

    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 0);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 1);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 2);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 3);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 4);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 5);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 6);
    OSMetaClassDeclareReservedUnused(AppleGraphicsDeviceControl, 7);

protected:
    uint8_t _agdcPadding[0x110 - sizeof(IOService)];
};

static_assert(sizeof(AppleGraphicsDeviceControl) == 0x110,
              "AppleGraphicsDeviceControl ABI size mismatch");

// Shared cross-kext display info & GPU perf telemetry structs (matches PhxGPU.h)
struct PhxDispHwInfo {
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

struct PhxDispPerfStats {
    uint32_t busyPct;
    uint32_t gfxclkMhz;
    uint64_t allocSysBytes;
    uint64_t inUseSysBytes;
    uint64_t vramUsedBytes;
    uint64_t vramTotalBytes;
    uint64_t submits;
};

struct PhxDispOtgPhase {
    uint32_t vCount;
    uint32_t vTotal;
    uint32_t vBlankStart;
    uint32_t vBlankEnd;
    uint32_t frameCount;
    uint32_t exactMilliHz;
};

// ---- PhxAMDFramebuffer --------------------------------------------------------------------------
// Class name intentionally contains "AMD" so macOS CoreDisplay::GetGPUVendorForFramebufferService
// identifies our Radeon 780M framebuffer as an AMD GPU and enables IOPresentment + CompositorMetal.

class PhxAMDFramebuffer : public IOFramebuffer {
    OSDeclareDefaultStructors(PhxAMDFramebuffer)

public:
    bool initWithGpu(IOService *gpu);
    void stop(IOService *provider) override;

    // Copies an IOSurface rendered by SkyLight CompositorMetal into double-buffered DCN 3.1.4 VRAM scanout.
    IOReturn presentSurface(IOMemoryDescriptor *md, uint32_t width, uint32_t height,
                            uint32_t srcStride, uint32_t pixelFormat);
    IOReturn presentSurfaceMapped(const uint8_t *srcBase, IOByteCount srcLen, uint32_t width, uint32_t height,
                                  uint32_t srcStride, uint32_t pixelFormat);
    // Zero-copy DCN 3.1.4 GART hardware scanout flip directly from IOSurface system RAM pages.
    IOReturn mapScanoutSlot(uint32_t slot, IOMemoryDescriptor *md, uint64_t byteLen, uint64_t *gartVaOut);
    IOReturn presentSurfaceZeroCopy(uint64_t gartVa, uint32_t width, uint32_t height,
                                    uint32_t pitchPixels, uint32_t pixelFormat, uint32_t dcnPixFmt);
    void     getActiveModeDims(uint32_t &wOut, uint32_t &hOut) const;
    void     getActiveTiming(PhxDispHwInfo &out) const;
    void     getVblTiming(uint64_t &lastVblOut, uint64_t &nextVblOut, uint64_t &periodOut) const;
    void     setBacklightHandler(class PhxBacklightHandler *bl);
    void     setAccelerator(class PhxAccelerator *accel);
    void     handleLidState(bool lidOpen);

    IOReturn enableController() override;
    const char *getPixelFormats() override;
    IOItemCount getDisplayModeCount() override;
    IOReturn getDisplayModes(IODisplayModeID *allDisplayModes) override;
    IOReturn getInformationForDisplayMode(IODisplayModeID displayMode,
                                          IODisplayModeInformation *info) override;
    UInt64 getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
    IOReturn getPixelInformation(IODisplayModeID displayMode, IOIndex depth,
                                 IOPixelAperture aperture, IOPixelInformation *pixelInfo) override;
    IOReturn getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) override;
    IOReturn setDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
    IOReturn getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) override;
    IOReturn setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
    IOReturn getAttribute(IOSelect attribute, uintptr_t *value) override;
    IOReturn setAttribute(IOSelect attribute, uintptr_t value) override;
    IOReturn setCursorImage(void *cursorImage) override;
    IOReturn setCursorState(SInt32 x, SInt32 y, bool visible) override;
    IOReturn setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) override;
    IOReturn setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data, bool syncToVBL) override;
    IOReturn getTimingInfoForDisplayMode(IODisplayModeID displayMode,
                                         IOTimingInformation *info) override;
    IOReturn validateDetailedTiming(void *description, IOByteCount descripSize) override;
    IOReturn setDetailedTimings(OSArray *array) override;
    IODeviceMemory *getApertureRange(IOPixelAperture aperture) override;
    IODeviceMemory *getVRAMRange() override;
    bool isConsoleDevice() override;
    IOItemCount getConnectionCount() override;
    IOReturn connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) override;
    IOReturn getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) override;
    IOReturn setAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t value) override;
    bool hasDDCConnect(IOIndex connectIndex) override;
    IOReturn getDDCBlock(IOIndex connectIndex, UInt32 blockNumber, IOSelect blockType,
                         IOOptionBits options, UInt8 *data, IOByteCount *length) override;
    IOReturn registerForInterruptType(IOSelect interruptType, IOFBInterruptProc proc,
                                      OSObject *target, void *ref, void **interruptRef) override;
    IOReturn unregisterInterrupt(void *interruptRef) override;
    IOReturn setInterruptState(void *interruptRef, UInt32 state) override;

private:
    static void vblTimerFired(OSObject *owner, IOTimerEventSource *sender);
    void handleVblTick();
    void refreshDisplayInfo();
    void applyPowerState(bool on);

    static constexpr uint64_t kScanoutVramOff0 = 0x03000000ull; // 48 MiB..68 MiB (20 MiB slot 0)
    static constexpr uint64_t kScanoutVramOff1 = 0x04400000ull; // 68 MiB..88 MiB (20 MiB slot 1; strictly below VCN 0x05800000 & PSP TMR 0x08000000!)
    static constexpr uint64_t kScanoutSlotSize = 0x01400000ull; // 20 MiB per slot
    static constexpr size_t   kConvStripRows   = 16u;

    static constexpr uint32_t kMaxModes        = 64u;
    struct ActiveModeDesc {
        IODisplayModeID id;
        uint32_t        width;
        uint32_t        height;
        uint32_t        refreshHz;
        uint32_t        flags;
        bool            isScaled;
        uint32_t        scalerFlags;
        uint32_t        hInset;
        uint32_t        vInset;
    };

    static constexpr size_t   kMaxVblListeners = 8u;
    struct VblListener {
        IOFBInterruptProc proc{nullptr};
        OSObject         *target{nullptr};
        void             *ref{nullptr};
        bool              enabled{false};
    };

    IOService          *gpu_{nullptr};
    uint64_t            fbMcBase_{0};
    IODeviceMemory     *fbAperMem_{nullptr};
    IOMemoryDescriptor *scanDesc_[2]{nullptr, nullptr};
    IOMemoryMap        *scanMap_[2]{nullptr, nullptr};
    uint8_t            *scanVramPtr_[2]{nullptr, nullptr};
    uint8_t            *shadowBuf_[2]{nullptr, nullptr};
    size_t              shadowBytes_{0};
    uint32_t            shadowFmt_[2]{0, 0};
    uint32_t           *convBuf_{nullptr};
    size_t              convBufBytes_{0};
    uint32_t           *cursorBuf_{nullptr};
    uint32_t            frontSlot_{0};
    IOTimerEventSource *vblTimer_{nullptr};
    uint64_t            vblPeriodAbs_{0};
    uint64_t            lastVblAbs_{0};
    uint64_t            nextVblAbs_{0};
    int64_t             vblLeadNs_{300000};
    VblListener         vblListeners_[kMaxVblListeners]{};
    PhxDispHwInfo       dispInfo_{};
    ActiveModeDesc      modes_[kMaxModes]{};
    uint32_t            baseModeCount_{1};
    uint32_t            modeCount_{1};
    IODisplayModeID     currentMode_{1};
    IOIndex             currentDepth_{0};
    bool                powered_{true};
    bool                lidOpen_{true};
    uint32_t            lastOtgFrame_{0};
    uint64_t            presentCount_{0};
    class PhxBacklightHandler *blHandler_{nullptr};
    class PhxAccelerator      *accel_{nullptr};
};

// ---- PhxBacklightHandler (Native macOS Control Center / System Settings Brightness) -------------

class PhxBacklightHandler : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(PhxBacklightHandler)

public:
    bool initWithGpu(IOService *gpu);
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    bool setDisplay(IODisplay *display) override;
    bool doIntegerSet(OSDictionary *params, const OSSymbol *paramName, UInt32 value) override;
    bool doDataSet(const OSSymbol *paramName, OSData *value) override;
    bool doUpdate(void) override;
    void setPowerBlank(bool blank);

private:
    IOService  *gpu_{nullptr};
    IODisplay  *display_{nullptr};
    uint32_t    savedLevel_{768};
    bool        blanked_{false};
};

// ---- PhxHotkeyHID & PhxAcpiHotkeys (Clean-Room ACPI Brightness & Media Keys) --------------------

class PhxHotkeyHID : public IOHIDEventService {
    OSDeclareDefaultStructors(PhxHotkeyHID)

public:
    bool      handleStart(IOService *provider) override;
    void      handleStop(IOService *provider) override;
    OSString *getTransport() override;
    OSString *getProduct() override;
    UInt32    getVendorID() override;
    UInt32    getProductID() override;
    UInt32    getPrimaryUsagePage() override;
    UInt32    getPrimaryUsage() override;
    OSArray  *getDeviceUsagePairs() override;
    void      sendConsumerKey(uint32_t usage);
    void      sendLockScreenShortcut();
};

class PhxAcpiHotkeys : public IOService {
    OSDeclareDefaultStructors(PhxAcpiHotkeys)

public:
    bool     start(IOService *provider) override;
    void     stop(IOService *provider) override;
    IOReturn message(UInt32 type, IOService *provider, void *argument = nullptr) override;
    void     dispatchUsage(uint32_t usage);
    void     dispatchLockScreen();

private:
    static IOReturn lcdInterestCallback(void *target, void *refCon, UInt32 messageType,
                                        IOService *provider, void *messageArgument, vm_size_t argSize);
    uint32_t evalVpcr(uint32_t offset);

    IOACPIPlatformDevice *vpc_{nullptr};
    IOACPIPlatformDevice *lcd_{nullptr};
    IONotifier           *lcdNotifier_{nullptr};
    PhxHotkeyHID         *hid_{nullptr};
    uint32_t              logCount_{0};
};

// ---- PhxAGDC (AppleGraphicsDeviceControl for IOPresentment / AppleGPUWrangler) ------------------

class PhxAGDC : public AppleGraphicsDeviceControl {
    OSDeclareDefaultStructors(PhxAGDC)

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    void setFramebuffer(PhxAMDFramebuffer *fb);
    IOReturn vendor_doDeviceAttribute_v1(uint32_t attribute,
                                         unsigned long *inBuf, unsigned long inSize,
                                         unsigned long *outBuf, unsigned long *outSize) override;
    IOReturn vendor_doDeviceAttribute(uint32_t attribute,
                                      unsigned long *inBuf, unsigned long inSize,
                                      unsigned long *outBuf, unsigned long *outSize,
                                      AGDCClientState_t *clientState) override;

private:
    PhxAMDFramebuffer *fb_{nullptr};
    uint32_t           unknownLogCount_{0};
};

// ---- PhxDisplayPipeUserClient (IOAccelDisplayPipe type 4 user client for IOPresentment) ---------

class PhxDisplayPipeUserClient : public IOUserClient {
    OSDeclareDefaultStructors(PhxDisplayPipeUserClient)

public:
    bool initWithTaskAndFb(task_t owningTask, PhxAMDFramebuffer *fb);
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn clientClose() override;
    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *arguments,
                            IOExternalMethodDispatch *dispatch, OSObject *target,
                            void *reference) override;

private:
    IOSurfaceRoot *ensureSurfaceRoot();
    void clearSurfaceCache();

    static constexpr size_t kSurfCacheSize = 8u;
    struct CachedSurface {
        uint32_t            surfID{0};
        IOSurface          *surf{nullptr};
        IOMemoryDescriptor *md{nullptr};
        IOMemoryMap        *map{nullptr};
        const uint8_t      *base{nullptr};
        IOByteCount         len{0};
        uint64_t            lastUse{0};
        uint64_t            gartVa{0};
        int32_t             gartSlot{-1};
        bool                gartMapped{false};
        bool                gartFailed{false};
    };

    task_t             owningTask_{TASK_NULL};
    PhxAMDFramebuffer *fb_{nullptr};
    IOSurfaceRoot     *iosRoot_{nullptr};
    uint32_t           fbIndex_{0};
    uint32_t           nextTxId_{1};
    bool               hasNotify_{false};
    OSAsyncReference64 notifyRef_{};
    CachedSurface      surfCache_[kSurfCacheSize]{};
    uint64_t           surfUseSeq_{0};
    uint32_t           nextGartSlot_{0};
    int32_t            lastGartSlot_{-1};
    int32_t            prevGartSlot_{-1};
};

// ---- PhxAccelerator (Public IOAccelerator provider for Metal.framework + DisplayPipe) -----------

class PhxAccelerator : public IOAccelerator {
    OSDeclareDefaultStructors(PhxAccelerator)

public:
    bool initWithGpu(IOService *gpu);
    void setFramebuffer(PhxAMDFramebuffer *fb);
    void setPerfPollingActive(bool active);
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
                           OSDictionary *properties, IOUserClient **handler) override;

private:
    static void perfTimerFired(OSObject *owner, IOTimerEventSource *sender);
    void updatePerfStats();

    IOService          *gpu_{nullptr};
    PhxAMDFramebuffer  *fb_{nullptr};
    IOWorkLoop         *perfWl_{nullptr};
    IOTimerEventSource *perfTimer_{nullptr};
    bool                perfActive_{true};
};

// ---- PhxDisplayController (Provider Matcher on PhxGPUDevice) ------------------------------------

class PhxDisplayController : public IOService {
    OSDeclareDefaultStructors(PhxDisplayController)

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) override;
    void simulateLidState(bool lidOpen);

private:
    static IOReturn pmRootInterestCallback(void *target, void *refCon, UInt32 messageType,
                                           IOService *provider, void *messageArgument, vm_size_t argSize);
    static IOReturn lidInterestCallback(void *target, void *refCon, UInt32 messageType,
                                        IOService *provider, void *messageArgument, vm_size_t argSize);
    static IOReturn acInterestCallback(void *target, void *refCon, UInt32 messageType,
                                       IOService *provider, void *messageArgument, vm_size_t argSize);
    void attachAcpiPowerMonitors();
    void updateAcState();

    IOService            *gpu_{nullptr};
    PhxAGDC              *agdc_{nullptr};
    PhxAMDFramebuffer    *fb_{nullptr};
    PhxBacklightHandler  *blHandler_{nullptr};
    PhxAccelerator       *accel_{nullptr};
    IONotifier           *pmRootNotifier_{nullptr};
    IOACPIPlatformDevice *lidDev_{nullptr};
    IONotifier           *lidNotifier_{nullptr};
    IOACPIPlatformDevice *acDev_{nullptr};
    IONotifier           *acNotifier_{nullptr};
    PhxHotkeyHID         *fallbackHid_{nullptr};
};

#endif // PHX_DISPLAY_H
