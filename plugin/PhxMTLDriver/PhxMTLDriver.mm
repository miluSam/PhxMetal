// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room Open-Source macOS Metal Driver Bundle (PhxMTLDriver.bundle).
// Compiles Apple AIR bitcode -> Mesa NIR -> Mesa ACO -> RDNA3 GFX1103 ISA and emits raw GFX11 PM4
// directly to our clean-room PhxGPU.kext via phx_gpu_abi.h.
//
// 100% native clean-room RDNA3 Metal stack (AIR -> NIR -> ACO -> PM4 -> PhxGPU.kext).
//
#import "PhxMTLDriver.h"
#import "PhxMTLFormat.h"

#include "../../compiler/air2aco/air_compiler.h"
#include "../../include/phx_gpu_abi.h"

#include "amd/common/ac_cmdbuf.h"
#include "amd/common/ac_descriptors.h"
#include "amd/common/ac_formats.h"
#include "amd/common/ac_rgp.h"
#include "amd/common/ac_cmdbuf_cp.h"
#include "amd/common/ac_gpu_info.h"
#include "amd/common/ac_pm4.h"
#include "amd/common/amdgfxregs.h"
#include "amd/common/sid.h"

#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <os/log.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dispatch/dispatch.h>
#if defined(__x86_64__) && defined(__F16C__)
#include <immintrin.h>
#endif
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static uint64_t nowNs() {
    static mach_timebase_info_data_t tb = {};
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

static uint64_t fnv1a64(const void *data, size_t len, uint64_t seed = 14695981039346656037ull) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static thread_local bool gPhxOnExecQueue = false;

static inline const char *phxDumpDir() {
    static const char *sDir = std::getenv("PHX_DUMP_DIR");
    return (sDir && sDir[0]) ? sDir : nullptr;
}

struct PhxDiskIsaHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t key;
    uint32_t stage;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t numSgprs;
    uint32_t numVgprs;
    uint32_t ldsSize;
    uint32_t scratchBytesPerWave;
    uint32_t waveSize;
    uint32_t workgroupSize[3];
    uint32_t userSgprCount;
    uint32_t spiPsInputEna;
    uint32_t spiPsInputAddr;
    uint32_t spiShaderColFormat;
    uint32_t numParamExports;
    uint32_t numParamInputs;
    uint8_t  colorOutputMask;
    uint8_t  colorInputMask;
    uint8_t  flags;
    uint8_t  pad;
    uint32_t nameLen;
    uint32_t codeDwords;
};

static const std::string &phxIsaCacheDir() {
    static std::string sDir = []() -> std::string {
        char buf[PATH_MAX];
        std::string base;
        size_t n = confstr(_CS_DARWIN_USER_CACHE_DIR, buf, sizeof(buf));
        if (n > 1 && n < sizeof(buf)) {
            base = buf;
            while (!base.empty() && base.back() == '/') base.pop_back();
        } else {
            base = "/var/tmp";
        }
        std::string dir = base + "/PhxMetalISA_v3";
        ::mkdir(dir.c_str(), 0755);
        return dir;
    }();
    return sDir;
}

static bool phxLoadDiskIsa(uint64_t key, phx::CompiledShader &out) {
    const std::string &dir = phxIsaCacheDir();
    char path[PATH_MAX];
    std::snprintf(path, sizeof(path), "%s/%016llx.bin", dir.c_str(), (unsigned long long)key);
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(PhxDiskIsaHeader)) ||
        st.st_size > 16 * 1024 * 1024) {
        ::close(fd);
        return false;
    }
    PhxDiskIsaHeader hdr{};
    if (::read(fd, &hdr, sizeof(hdr)) != static_cast<ssize_t>(sizeof(hdr)) ||
        hdr.magic != 0x50485832u || hdr.version != 3u || hdr.key != key ||
        hdr.nameLen > 512u || hdr.codeDwords == 0u || hdr.codeDwords > 2000000u) {
        ::close(fd);
        return false;
    }
    const off_t expectSize = static_cast<off_t>(sizeof(hdr) + hdr.nameLen + static_cast<size_t>(hdr.codeDwords) * 4u);
    if (st.st_size != expectSize) {
        ::close(fd);
        return false;
    }
    std::string name(hdr.nameLen, '\0');
    if (hdr.nameLen > 0 && ::read(fd, &name[0], hdr.nameLen) != static_cast<ssize_t>(hdr.nameLen)) {
        ::close(fd);
        return false;
    }
    std::vector<uint32_t> code(hdr.codeDwords);
    const size_t codeBytes = static_cast<size_t>(hdr.codeDwords) * 4u;
    if (::read(fd, code.data(), codeBytes) != static_cast<ssize_t>(codeBytes)) {
        ::close(fd);
        return false;
    }
    ::close(fd);
    out = phx::CompiledShader{};
    out.entryName = std::move(name);
    out.stage = static_cast<air::Stage>(hdr.stage);
    out.code = std::move(code);
    out.rsrc1 = hdr.rsrc1;
    out.rsrc2 = hdr.rsrc2;
    out.rsrc3 = hdr.rsrc3;
    out.numSgprs = hdr.numSgprs;
    out.numVgprs = hdr.numVgprs;
    out.ldsSize = hdr.ldsSize;
    out.scratchBytesPerWave = hdr.scratchBytesPerWave;
    out.waveSize = hdr.waveSize;
    out.workgroupSize[0] = hdr.workgroupSize[0];
    out.workgroupSize[1] = hdr.workgroupSize[1];
    out.workgroupSize[2] = hdr.workgroupSize[2];
    out.userSgprCount = hdr.userSgprCount;
    out.spiPsInputEna = hdr.spiPsInputEna;
    out.spiPsInputAddr = hdr.spiPsInputAddr;
    out.spiShaderColFormat = hdr.spiShaderColFormat;
    out.numParamExports = hdr.numParamExports;
    out.numParamInputs = hdr.numParamInputs;
    out.colorOutputMask = hdr.colorOutputMask;
    out.colorInputMask = hdr.colorInputMask;
    out.hasPosExport = (hdr.flags & 1u) != 0;
    out.hasColorExport = (hdr.flags & 2u) != 0;
    out.usesDiscard = (hdr.flags & 4u) != 0;
    out.compileUs = 0;
    return true;
}

static void phxSaveDiskIsa(uint64_t key, const phx::CompiledShader &s) {
    if (s.code.empty() || s.entryName.size() > 512u) return;
    const std::string &dir = phxIsaCacheDir();
    char finalPath[PATH_MAX], tmpPath[PATH_MAX];
    static std::atomic<uint32_t> sTmpSeq{0};
    std::snprintf(finalPath, sizeof(finalPath), "%s/%016llx.bin", dir.c_str(), (unsigned long long)key);
    std::snprintf(tmpPath, sizeof(tmpPath), "%s/.tmp_%016llx_%d_%u", dir.c_str(),
                  (unsigned long long)key, (int)getpid(), sTmpSeq.fetch_add(1));
    int fd = ::open(tmpPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    PhxDiskIsaHeader hdr{};
    hdr.magic = 0x50485832u;
    hdr.version = 3u;
    hdr.key = key;
    hdr.stage = static_cast<uint32_t>(s.stage);
    hdr.rsrc1 = s.rsrc1;
    hdr.rsrc2 = s.rsrc2;
    hdr.rsrc3 = s.rsrc3;
    hdr.numSgprs = s.numSgprs;
    hdr.numVgprs = s.numVgprs;
    hdr.ldsSize = s.ldsSize;
    hdr.scratchBytesPerWave = s.scratchBytesPerWave;
    hdr.waveSize = s.waveSize;
    hdr.workgroupSize[0] = s.workgroupSize[0];
    hdr.workgroupSize[1] = s.workgroupSize[1];
    hdr.workgroupSize[2] = s.workgroupSize[2];
    hdr.userSgprCount = s.userSgprCount;
    hdr.spiPsInputEna = s.spiPsInputEna;
    hdr.spiPsInputAddr = s.spiPsInputAddr;
    hdr.spiShaderColFormat = s.spiShaderColFormat;
    hdr.numParamExports = s.numParamExports;
    hdr.numParamInputs = s.numParamInputs;
    hdr.colorOutputMask = s.colorOutputMask;
    hdr.colorInputMask = s.colorInputMask;
    hdr.flags = (s.hasPosExport ? 1u : 0u) | (s.hasColorExport ? 2u : 0u) | (s.usesDiscard ? 4u : 0u);
    hdr.nameLen = static_cast<uint32_t>(s.entryName.size());
    hdr.codeDwords = static_cast<uint32_t>(s.code.size());
    const size_t codeBytes = s.code.size() * 4u;
    bool ok = (::write(fd, &hdr, sizeof(hdr)) == static_cast<ssize_t>(sizeof(hdr))) &&
              (hdr.nameLen == 0 || ::write(fd, s.entryName.data(), hdr.nameLen) == static_cast<ssize_t>(hdr.nameLen)) &&
              (::write(fd, s.code.data(), codeBytes) == static_cast<ssize_t>(codeBytes));
    ::close(fd);
    if (ok) {
        if (::rename(tmpPath, finalPath) != 0) ::unlink(tmpPath);
    } else {
        ::unlink(tmpPath);
    }
}

static char kPhxFnHashAssocKey = 0;

static bool hashFunctionBitcode(id<MTLFunction> fn, uint64_t &hashOut) {
    if (!fn) return false;
    NSNumber *cached = objc_getAssociatedObject(fn, &kPhxFnHashAssocKey);
    if (cached) {
        hashOut = cached.unsignedLongLongValue;
        return true;
    }
    NSData *bcData = nil;
    if ([fn respondsToSelector:@selector(bitcodeData)]) {
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Warc-performSelector-leaks"
        bcData = [fn performSelector:@selector(bitcodeData)];
        #pragma clang diagnostic pop
    }
    if (!bcData || bcData.length < 4) return false;
    NSString *fnName = fn.name ?: @"";
    const char *nameStr = fnName.UTF8String ?: "";
    uint64_t h = fnv1a64(bcData.bytes, bcData.length);
    h = fnv1a64(nameStr, std::strlen(nameStr), h);
    uint32_t ftype = static_cast<uint32_t>(fn.functionType);
    h = fnv1a64(&ftype, sizeof(ftype), h);
    objc_setAssociatedObject(fn, &kPhxFnHashAssocKey, @(h), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    hashOut = h;
    return true;
}

// GFX11 Compute SH register byte offsets (SH base = 0xB000)
static constexpr uint32_t kShRegBase             = 0x0000B000u;
static constexpr uint32_t kRegComputeStartX      = 0x00B810u;
static constexpr uint32_t kRegComputeNumThreadX  = 0x00B81Cu;
static constexpr uint32_t kRegComputePgmLo       = 0x00B830u;
static constexpr uint32_t kRegComputePgmRsrc1    = 0x00B848u;
static constexpr uint32_t kRegComputeResourceLim = 0x00B854u;
static constexpr uint32_t kRegComputeStaticSe0   = 0x00B858u;
static constexpr uint32_t kRegComputeTmpringSz   = 0x00B860u;
static constexpr uint32_t kRegComputePgmRsrc3    = 0x00B8A0u;
static constexpr uint32_t kRegComputeUserData0   = 0x00B900u;

static constexpr uint32_t kPkt3SetShReg          = 0x76u;
static constexpr uint32_t kPkt3DispatchDirect    = 0x15u;
static constexpr uint32_t kPkt3AcquireMem        = 0x58u;
static constexpr uint32_t kPkt3EventWrite        = 0x46u;
static constexpr uint32_t kPkt3ShaderCompute     = (1u << 1);

static inline uint32_t pkt3Cs(uint32_t op, uint32_t count) {
    return (3u << 30) | ((count & 0x3FFFu) << 16) | ((op & 0xFFu) << 8) | kPkt3ShaderCompute;
}
static inline uint32_t pkt3Raw(uint32_t op, uint32_t count) {
    return (3u << 30) | ((count & 0x3FFFu) << 16) | ((op & 0xFFu) << 8);
}

static uint32_t mtlAddrModeToGfx11(MTLSamplerAddressMode m) {
    switch (m) {
        case MTLSamplerAddressModeRepeat:              return 0u; // WRAP
        case MTLSamplerAddressModeMirrorRepeat:        return 1u; // MIRROR
        case MTLSamplerAddressModeClampToEdge:         return 2u; // CLAMP_LAST_TEXEL
        case MTLSamplerAddressModeMirrorClampToEdge:   return 3u; // MIRROR_ONCE_LAST_TEXEL
        case MTLSamplerAddressModeClampToBorderColor:  return 6u; // CLAMP_BORDER
        case MTLSamplerAddressModeClampToZero:         return 6u;
        default:                                       return 2u;
    }
}

static uint32_t mtlBlendFactorToGfx11(MTLBlendFactor f) {
    switch (f) {
        case MTLBlendFactorZero:                     return V_028780_BLEND_ZERO;
        case MTLBlendFactorOne:                      return V_028780_BLEND_ONE;
        case MTLBlendFactorSourceColor:              return V_028780_BLEND_SRC_COLOR;
        case MTLBlendFactorOneMinusSourceColor:      return V_028780_BLEND_ONE_MINUS_SRC_COLOR;
        case MTLBlendFactorSourceAlpha:              return V_028780_BLEND_SRC_ALPHA;
        case MTLBlendFactorOneMinusSourceAlpha:      return V_028780_BLEND_ONE_MINUS_SRC_ALPHA;
        case MTLBlendFactorDestinationAlpha:         return V_028780_BLEND_DST_ALPHA;
        case MTLBlendFactorOneMinusDestinationAlpha: return V_028780_BLEND_ONE_MINUS_DST_ALPHA;
        case MTLBlendFactorDestinationColor:         return V_028780_BLEND_DST_COLOR;
        case MTLBlendFactorOneMinusDestinationColor: return V_028780_BLEND_ONE_MINUS_DST_COLOR;
        case MTLBlendFactorSourceAlphaSaturated:     return V_028780_BLEND_SRC_ALPHA_SATURATE;
        case MTLBlendFactorBlendColor:               return V_028780_BLEND_CONSTANT_COLOR_GFX11;
        case MTLBlendFactorOneMinusBlendColor:       return V_028780_BLEND_ONE_MINUS_CONSTANT_COLOR_GFX11;
        case MTLBlendFactorBlendAlpha:               return V_028780_BLEND_CONSTANT_ALPHA_GFX11;
        case MTLBlendFactorOneMinusBlendAlpha:       return V_028780_BLEND_ONE_MINUS_CONSTANT_ALPHA_GFX11;
        case MTLBlendFactorSource1Color:             return V_028780_BLEND_SRC1_COLOR_GFX11;
        case MTLBlendFactorOneMinusSource1Color:     return V_028780_BLEND_INV_SRC1_COLOR_GFX11;
        case MTLBlendFactorSource1Alpha:             return V_028780_BLEND_SRC1_ALPHA_GFX11;
        case MTLBlendFactorOneMinusSource1Alpha:     return V_028780_BLEND_INV_SRC1_ALPHA_GFX11;
        default:                                     return V_028780_BLEND_ONE;
    }
}

static inline uint32_t mtlWriteMaskToGfx11(MTLColorWriteMask m) {
    // Metal bit order: Red=0x8, Green=0x4, Blue=0x2, Alpha=0x1 (Unspecialized=0x10 -> All)
    // AMD CB_TARGET_MASK bit order: R=0x1, G=0x2, B=0x4, A=0x8
    if (m == static_cast<MTLColorWriteMask>(0x10)) return 0xFu;
    return ((m & MTLColorWriteMaskRed)   ? 0x1u : 0u) |
           ((m & MTLColorWriteMaskGreen) ? 0x2u : 0u) |
           ((m & MTLColorWriteMaskBlue)  ? 0x4u : 0u) |
           ((m & MTLColorWriteMaskAlpha) ? 0x8u : 0u);
}

static uint32_t mtlCompareToGfx11(MTLCompareFunction f) {
    switch (f) {
        case MTLCompareFunctionNever:        return 0u;
        case MTLCompareFunctionLess:         return 1u;
        case MTLCompareFunctionEqual:        return 2u;
        case MTLCompareFunctionLessEqual:    return 3u;
        case MTLCompareFunctionGreater:      return 4u;
        case MTLCompareFunctionNotEqual:     return 5u;
        case MTLCompareFunctionGreaterEqual: return 6u;
        case MTLCompareFunctionAlways:       return 7u;
        default:                             return 7u;
    }
}

static uint32_t mtlStencilOpToGfx11(MTLStencilOperation op) {
    switch (op) {
        case MTLStencilOperationKeep:           return V_02842C_STENCIL_KEEP;
        case MTLStencilOperationZero:           return V_02842C_STENCIL_ZERO;
        case MTLStencilOperationReplace:        return V_02842C_STENCIL_REPLACE_TEST;
        case MTLStencilOperationIncrementClamp: return V_02842C_STENCIL_ADD_CLAMP;
        case MTLStencilOperationDecrementClamp: return V_02842C_STENCIL_SUB_CLAMP;
        case MTLStencilOperationInvert:         return V_02842C_STENCIL_INVERT;
        case MTLStencilOperationIncrementWrap:  return V_02842C_STENCIL_ADD_WRAP;
        case MTLStencilOperationDecrementWrap:  return V_02842C_STENCIL_SUB_WRAP;
        default:                                return V_02842C_STENCIL_KEEP;
    }
}

static uint32_t mtlBlendOpToGfx11(MTLBlendOperation op) {
    switch (op) {
        case MTLBlendOperationAdd:             return V_028780_COMB_DST_PLUS_SRC;  // 0
        case MTLBlendOperationSubtract:        return V_028780_COMB_SRC_MINUS_DST; // 1
        case MTLBlendOperationReverseSubtract: return V_028780_COMB_DST_MINUS_SRC; // 4
        case MTLBlendOperationMin:             return V_028780_COMB_MIN_DST_SRC;   // 2
        case MTLBlendOperationMax:             return V_028780_COMB_MAX_DST_SRC;   // 3
        default:                               return V_028780_COMB_DST_PLUS_SRC;
    }
}

// Extract raw AIR bitcode (BC\xc0\xde or 0x0B17C0DE wrapper or MTLB) from an Apple _MTLFunction
static bool extractFunctionAirModule(id<MTLFunction> fn, air::AirModule &modOut,
                                     size_t &funcIdxOut, uint64_t &hashOut, std::string &errOut) {
    if (!fn) { errOut = "nil MTLFunction"; return false; }
    NSString *fnName = fn.name ?: @"";
    std::string wantName(fnName.UTF8String);

    NSData *bcData = nil;
    if ([fn respondsToSelector:@selector(bitcodeData)]) {
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Warc-performSelector-leaks"
        bcData = [fn performSelector:@selector(bitcodeData)];
        #pragma clang diagnostic pop
    }
    if (!bcData || bcData.length < 4) {
        errOut = "MTLFunction has no bitcodeData";
        return false;
    }

    const uint8_t *bytes = static_cast<const uint8_t *>(bcData.bytes);
    size_t len = bcData.length;
    hashOut = fnv1a64(bytes, len);
    hashOut = fnv1a64(wantName.data(), wantName.size(), hashOut);

    // Handle LLVM bitcode wrapper (0x0B17C0DE: offset at +8, size at +12), raw BC\xc0\xde, or MTLB
    if (len >= 4 && bytes[0] == 'M' && bytes[1] == 'T' && bytes[2] == 'L' && bytes[3] == 'B') {
        if (!air::parseMetallibFunction(bytes, len, wantName, modOut, errOut))
            return false;
    } else if (len >= 20 && bytes[0] == 0xDE && bytes[1] == 0xC0 && bytes[2] == 0x17 && bytes[3] == 0x0B) {
        uint32_t off = 0, sz = 0;
        std::memcpy(&off, bytes + 8, 4);
        std::memcpy(&sz, bytes + 12, 4);
        if (off + sz > len || sz < 4) { errOut = "invalid bitcode wrapper"; return false; }
        if (!air::parseAirBitcode(bytes + off, sz, modOut, errOut))
            return false;
    } else if (len >= 4 && bytes[0] == 'B' && bytes[1] == 'C' && bytes[2] == 0xC0 && bytes[3] == 0xDE) {
        if (!air::parseAirBitcode(bytes, len, modOut, errOut))
            return false;
    } else {
        errOut = "unrecognized bitcodeData header";
        return false;
    }

    if (modOut.functions.empty()) {
        errOut = "bitcode module contains no functions";
        return false;
    }
    for (size_t i = 0; i < modOut.functions.size(); i++) {
        if (modOut.functions[i].name == wantName) {
            funcIdxOut = i;
            break;
        }
    }
    if (funcIdxOut >= modOut.functions.size()) funcIdxOut = 0;
    switch (fn.functionType) {
        case MTLFunctionTypeVertex:   modOut.functions[funcIdxOut].stage = air::Stage::Vertex;   break;
        case MTLFunctionTypeFragment: modOut.functions[funcIdxOut].stage = air::Stage::Fragment; break;
        case MTLFunctionTypeKernel:   modOut.functions[funcIdxOut].stage = air::Stage::Compute;  break;
        default: break;
    }
    return true;
}

} // namespace

// ---- Forward Declarations of Plugin Implementation Classes --------------------------------------

@class PhxMTLPluginBuffer;
@class PhxMTLPluginTexture;
@class PhxMTLPluginSampler;
@class PhxMTLPluginDepthStencil;
@class PhxMTLPluginComputePipeline;
@class PhxMTLPluginRenderPipeline;
@class PhxMTLPluginCommandQueue;
@class PhxMTLPluginCommandBuffer;
@class PhxMTLPluginComputeEncoder;
@class PhxMTLPluginRenderEncoder;
@class PhxMTLPluginBlitEncoder;
@class PhxMTLPluginFence;
@class PhxMTLPluginEvent;

namespace {
struct CachedIsaEntry {
    phx::CompiledShader shader;
    PhxMTLPluginBuffer *codeBo;
};
struct PhxCompileFlight {
    std::condition_variable completed;
    bool done = false;
    bool succeeded = false;
    __strong NSError *error = nil;
};
struct PhxCompileFlightPublisher {
    std::mutex *mutex;
    std::unordered_map<uint64_t, std::shared_ptr<PhxCompileFlight>> *flights;
    uint64_t key;
    std::shared_ptr<PhxCompileFlight> flight;
    bool succeeded = false;
    __strong NSError *error = nil;

    PhxCompileFlightPublisher(std::mutex *cacheMutex,
                              std::unordered_map<uint64_t, std::shared_ptr<PhxCompileFlight>> *activeFlights,
                              uint64_t cacheKey, std::shared_ptr<PhxCompileFlight> state)
        : mutex(cacheMutex), flights(activeFlights), key(cacheKey), flight(std::move(state)) {}
    PhxCompileFlightPublisher(const PhxCompileFlightPublisher &) = delete;
    PhxCompileFlightPublisher &operator=(const PhxCompileFlightPublisher &) = delete;

    ~PhxCompileFlightPublisher() {
        {
            std::lock_guard<std::mutex> lock(*mutex);
            auto it = flights->find(key);
            if (it != flights->end() && it->second == flight) flights->erase(it);
            flight->succeeded = succeeded;
            flight->error = error;
            flight->done = true;
        }
        flight->completed.notify_all();
    }
};
struct PhxPooledBo {
    uint32_t handle;
    uint64_t gpuVa;
    void *cpuPtr;
    uint64_t size;
    bool executable;
};
} // namespace

@interface PhxMTLPluginDevice () {
@public
    io_service_t _accelPort;
    uint64_t _registryID;
    __weak id _accelService;
    __weak id _deviceWrapper;
    io_connect_t _conn;
    PhxGpuInfo   _gpuInfo;
    PhxMTLPluginBuffer *_attrRingBo;
    PhxMTLPluginBuffer *_dummyZeroBo;
    PhxMTLPluginBuffer *_hwScratchBo;
    uint32_t _hwScratchWaveBytes;
    uint32_t _dummyImgDesc[8];
    uint32_t _dummyArgTemplate[416];
    std::atomic<bool> _dummyReady;
    std::vector<uint32_t> _gfxPreamble;
    std::mutex _isaCacheMutex;
    std::unordered_map<uint64_t, CachedIsaEntry> _isaCache;
    std::unordered_map<uint64_t, std::shared_ptr<PhxCompileFlight>> _compileFlights;
    std::atomic<uint64_t> _isaLookupCount;
    std::atomic<uint64_t> _isaMemoryHitCount;
    std::atomic<uint64_t> _isaDiskHitCount;
    std::atomic<uint64_t> _isaCompileWaitCount;
    std::atomic<uint64_t> _isaCompileCount;
    std::mutex _boPoolMutex;
    std::vector<PhxPooledBo> _boPool;
    uint64_t _boPoolBytes;
    std::mutex _blitPsoMutex;
    id _blitCopy2DPso;
    bool _blitCopy2DTried;
    id _clearColorPso;
    bool _clearColorTried;
    id _mipDownPso;
    id _mipLinearSamp;
    bool _mipDownTried;
    dispatch_queue_t _execQueue;
    dispatch_queue_t _waitQueue;
    dispatch_queue_t _compileQueue;
    uint64_t _lastSubmittedSeq[PHX_RING_COUNT];
    std::atomic<uint32_t> _pendingExecCount;
}
- (dispatch_queue_t)phxExecQueue;
- (dispatch_queue_t)phxWaitQueue;
- (dispatch_queue_t)phxCompileQueue;
- (void)waitForExecIdle;
- (void)ensureDummyZeroBo;
- (id)blitCopy2DPipeline;
- (id)clearColorPipeline;
- (id)mipDownsamplePipeline:(id __strong *)sampOut;
- (uint64_t)ensureHwScratchBytesPerWave:(uint32_t)waveBytes waveBytesOut:(uint32_t *)outWaveBytes;
- (BOOL)allocBoSize:(uint64_t)size executable:(BOOL)exec
          handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut
          cpuPtrOut:(void **)ptrOut actualSizeOut:(uint64_t *)szOut;
- (BOOL)allocBoSize:(uint64_t)size executable:(BOOL)exec zero:(BOOL)zero
          handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut
          cpuPtrOut:(void **)ptrOut actualSizeOut:(uint64_t *)szOut;
- (BOOL)importUserptr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec
            handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut;
- (void)freeBoHandle:(uint32_t)handle mappedPtr:(void *)ptr;
- (void)recycleBoHandle:(uint32_t)handle gpuVa:(uint64_t)gpuVa cpuPtr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec;
- (BOOL)submitRing:(uint32_t)ring ibVa:(uint64_t)va ndw:(uint32_t)ndw seqOut:(uint64_t *)seqOut;
- (BOOL)submitRing:(uint32_t)ring ibs:(const PhxIbDesc *)ibs count:(uint32_t)count seqOut:(uint64_t *)seqOut;
- (BOOL)waitRing:(uint32_t)ring seq:(uint64_t)seq timeoutUs:(uint32_t)timeoutUs;
- (BOOL)compileFunction:(id<MTLFunction>)fn wgSize:(MTLSize)wg vertexDesc:(MTLVertexDescriptor *)vdesc
                 linked:(MTLLinkedFunctions *)linked
            compiledOut:(phx::CompiledShader &)out codeBoOut:(PhxMTLPluginBuffer * __strong *)boOut
                  error:(NSError **)error;
@end

// ---- Buffer -------------------------------------------------------------------------------------

@interface PhxMTLPluginBuffer : _MTLObjectWithLabel <MTLBuffer> {
@public
    __weak PhxMTLPluginDevice *_dev;
    uint32_t _handle;
    uint64_t _allocSize;
    NSUInteger _length;
    uint64_t _gpuAddress;
    uint64_t _parentGpuAddress;
    uint64_t _parentGpuSize;
    void *_cpuPtr;
    void *_origUserPtr;
    BOOL _isUserptr;
    BOOL _isExec;
    int _responsibleProcess;
    MTLResourceOptions _options;
    id<MTLHeap> _heap;
    NSUInteger _heapOffset;
    BOOL _aliasable;
    void (^_deallocator)(void *, NSUInteger);
}
@end

@implementation PhxMTLPluginBuffer
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)length { return _length; }
- (NSUInteger)allocatedSize { return static_cast<NSUInteger>(_allocSize); }
- (uint64_t)gpuAddress { return _gpuAddress; }
- (void *)contents { return _cpuPtr; }
- (MTLCPUCacheMode)cpuCacheMode { return static_cast<MTLCPUCacheMode>(_options & 0xF); }
- (MTLStorageMode)storageMode { return static_cast<MTLStorageMode>((_options >> 4) & 0xF); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLResourceOptions)unfilteredResourceOptions { return _options; }
- (NSUInteger)protectionOptions { return 0; }
- (uint64_t)allocationID { return static_cast<uint64_t>(_handle); }
- (uint64_t)resourceIndex { return static_cast<uint64_t>(_handle); }
- (int)responsibleProcess { return _responsibleProcess; }
- (void)setResponsibleProcess:(int)pid { _responsibleProcess = pid; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)identity { (void)identity; return 0; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {}
- (BOOL)isPurgeable { return NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource { return resource == self; }
- (BOOL)doesAliasAllResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) if (resources[i] != self) return NO;
    return count > 0;
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) if (resources[i] == self) return YES;
    return NO;
}
- (IOSurfaceRef)iosurface { return nullptr; }
- (IOSurfaceRef)_aneIOSurface { return nullptr; }
- (BOOL)detachBacking { return NO; }
- (uint64_t)parentGPUAddress { return _parentGpuAddress; }
- (void)setParentGPUAddress:(uint64_t)addr { _parentGpuAddress = addr; }
- (uint64_t)parentGPUSize { return _parentGpuSize; }
- (void)setParentGPUSize:(uint64_t)sz { _parentGpuSize = sz; }
- (BOOL)replaceBackingWithBytesNoCopy:(void *)bytes length:(NSUInteger)length deallocator:(void (^)(void *, NSUInteger))deallocator {
    (void)bytes; (void)length; (void)deallocator; return NO;
}
- (BOOL)replaceBackingWithRanges:(id)ranges readOnly:(BOOL)readOnly { (void)ranges; (void)readOnly; return NO; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (BOOL)isAliasable { return _aliasable; }
- (void)makeAliasable { _aliasable = YES; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (void)didModifyRange:(NSRange)range { (void)range; }
- (void)addDebugMarker:(NSString *)marker range:(NSRange)range { (void)marker; (void)range; }
- (void)removeAllDebugMarkers {}
- (void)dealloc {
    PhxMTLPluginDevice *d = _dev;
    if (d && _handle) {
        if (!_isUserptr && !_deallocator && _cpuPtr && _allocSize <= 64ull * 1024ull * 1024ull)
            [d recycleBoHandle:_handle gpuVa:_gpuAddress cpuPtr:_cpuPtr size:_allocSize executable:_isExec];
        else
            [d freeBoHandle:_handle mappedPtr:_isUserptr ? nullptr : _cpuPtr];
    }
    if (_deallocator) {
        void *orig = _origUserPtr ?: _cpuPtr;
        if (orig) _deallocator(orig, _length);
    }
}
@end

// ---- Texture ------------------------------------------------------------------------------------

@interface PhxMTLPluginTexture : _MTLObjectWithLabel <MTLTexture> {
@public
    __weak PhxMTLPluginDevice *_dev;
    PhxMTLPluginBuffer *_backing;
    PhxMTLPluginTexture *_parentTexture;
    BOOL _isBufferBacked;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    NSUInteger _bufferOffset;
    MTLTextureType _textureType;
    MTLPixelFormat _pixelFormat;
    MTLTextureSwizzleChannels _swizzle;
    PhxFormatInfo  _fmtInfo;
    NSUInteger _width;
    NSUInteger _height;
    NSUInteger _depth;
    NSUInteger _mipmapLevelCount;
    NSUInteger _sampleCount;
    NSUInteger _arrayLength;
    NSUInteger _pitchPixels;
    NSUInteger _bytesPerRow;
    NSUInteger _sliceBytes;
    NSUInteger _mipOffset[16];
    NSUInteger _mipWidth[16];
    NSUInteger _mipHeight[16];
    NSUInteger _mipBpr[16];
    NSUInteger _mipPitchPx[16];
    MTLTextureUsage _usage;
    MTLResourceOptions _options;
    id<MTLHeap> _heap;
    NSUInteger _heapOffset;
    BOOL _aliasable;
    int _responsibleProcess;
    uint32_t _imgDesc[8];
    PhxMTLPluginBuffer *_mipTableBo;
    // Persistent IOSurface-seed-cached 256B-aligned staging BO (eliminates redundant per-frame WindowServer memcpy)
    PhxMTLPluginBuffer *_cachedStageBo;
    uint32_t _cachedStageBpr;
    uint32_t _cachedStageSeed;
    uint32_t _cachedStageDesc[8];
    BOOL _cachedStageValid;
    std::atomic<uint32_t> _inFlightCount;
    // Lazily allocated 64 KiB-aligned GFX11 SW_64KB_Z_X tiled backing for hardware Z/Stencil
    PhxMTLPluginBuffer *_dbZBo;
    PhxMTLPluginBuffer *_dbStBo;
    uint64_t _dbZAlignedVa;
    uint64_t _dbStAlignedVa;
    void    *_dbZAlignedCpu;
    void    *_dbStAlignedCpu;
    uint32_t _dbPaddedW;
    uint32_t _dbPaddedH;
}
- (void *)baseCpuPtr;
- (uint64_t)baseGpuVa;
- (void)initMipLayout;
- (void)ensureMipTable;
- (BOOL)ensureDbBackingNeedsZ:(BOOL)needZ needsStencil:(BOOL)needSt;
@end

@implementation PhxMTLPluginTexture
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (MTLTextureType)textureType { return _textureType; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)depth { return _depth; }
- (NSUInteger)mipmapLevelCount { return _mipmapLevelCount; }
- (NSUInteger)sampleCount { return _sampleCount; }
- (NSUInteger)arrayLength { return _arrayLength; }
- (MTLTextureUsage)usage { return _usage; }
- (BOOL)isShareable { return _iosurface != nullptr; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)allowGPUOptimizedContents { return YES; }
- (MTLTextureSwizzleChannels)swizzle { return _swizzle; }
- (uint32_t)swizzleKey { return 0; }
- (id<MTLResource>)rootResource { return _backing; }
- (id<MTLTexture>)parentTexture { return _parentTexture; }
- (NSUInteger)parentRelativeLevel { return 0; }
- (NSUInteger)parentRelativeSlice { return 0; }
- (id<MTLBuffer>)buffer { return _backing; }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (NSUInteger)bufferBytesPerRow { return _bytesPerRow; }
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (NSUInteger)allocatedSize { return _backing ? _backing.allocatedSize : 0; }
- (MTLCPUCacheMode)cpuCacheMode { return static_cast<MTLCPUCacheMode>(_options & 0xF); }
- (MTLStorageMode)storageMode { return static_cast<MTLStorageMode>((_options >> 4) & 0xF); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLResourceOptions)unfilteredResourceOptions { return _options; }
- (NSUInteger)protectionOptions { return 0; }
- (uint64_t)allocationID { return _backing ? static_cast<uint64_t>(_backing->_handle) : reinterpret_cast<uintptr_t>(self); }
- (uint64_t)uniqueIdentifier { return [self allocationID]; }
- (uint64_t)gpuHandle { return [self baseGpuVa]; }
- (uint64_t)gpuAddress { return [self baseGpuVa]; }
- (uint64_t)resourceIndex { return [self allocationID]; }
- (int)responsibleProcess { return _responsibleProcess; }
- (void)setResponsibleProcess:(int)pid { _responsibleProcess = pid; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)identity { (void)identity; return 0; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {}
- (BOOL)isPurgeable { return NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource { return resource == self || resource == _backing; }
- (BOOL)doesAliasAllResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) if (![self doesAliasResource:resources[i]]) return NO;
    return count > 0;
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) if ([self doesAliasResource:resources[i]]) return YES;
    return NO;
}
- (NSUInteger)colorSpaceConversionMatrix { return 0; }
- (NSInteger)compressionFeedback { return 0; }
- (NSUInteger)compressionFootprint { return 0; }
- (void)didModifyData {}
- (BOOL)isCompressed { return NO; }
- (BOOL)isDrawable { return NO; }
- (NSUInteger)numFaces { return (_textureType == MTLTextureTypeCube || _textureType == MTLTextureTypeCubeArray) ? 6 : 1; }
- (NSUInteger)rotation { return 0; }
- (NSUInteger)sparseSurfaceDefaultValue { return 0; }
- (BOOL)canGenerateMipmapLevels { return NO; }
- (void)generateMipmapLevel:(NSUInteger)level slice:(NSUInteger)slice { (void)level; (void)slice; }
- (NSInteger)writeAccessPattern { return 0; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (BOOL)isAliasable { return _aliasable; }
- (void)makeAliasable { _aliasable = YES; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }

- (void *)baseCpuPtr {
    if (!_backing || !_backing->_cpuPtr) return nullptr;
    return static_cast<uint8_t *>(_backing->_cpuPtr) + _bufferOffset;
}
- (uint64_t)baseGpuVa {
    return _backing ? (_backing->_gpuAddress + _bufferOffset) : 0ull;
}

- (void)initMipLayout {
    const uint32_t bpp = _fmtInfo.bytesPerPixel ?: 4u;
    const NSUInteger lvls = std::min<NSUInteger>(_mipmapLevelCount ?: 1, 16);
    NSUInteger off = 0;
    for (NSUInteger l = 0; l < lvls; l++) {
        const NSUInteger lw = std::max<NSUInteger>(1, _width >> l);
        const NSUInteger lh = std::max<NSUInteger>(1, _height >> l);
        const NSUInteger bpr = (l == 0 && _bytesPerRow) ? _bytesPerRow : ((lw * bpp + 255u) & ~255u);
        _mipOffset[l] = off;
        _mipWidth[l] = lw;
        _mipHeight[l] = lh;
        _mipBpr[l] = bpr;
        _mipPitchPx[l] = bpr / bpp;
        off += (bpr * lh * (_depth ?: 1) + 255u) & ~255u;
    }
    _sliceBytes = off;
}

- (void)ensureMipTable {
    if (_textureType != MTLTextureType2D || _mipmapLevelCount <= 1 || !_dev || ![self baseGpuVa]) return;
    if (!_mipTableBo) {
        _mipTableBo = static_cast<PhxMTLPluginBuffer *>([_dev newBufferWithLength:512 options:MTLResourceStorageModeShared]);
        if (!_mipTableBo || !_mipTableBo->_cpuPtr) return;
    }
    const uint64_t baseVa = [self baseGpuVa];
    const NSUInteger maxL = std::min<NSUInteger>(_mipmapLevelCount, 16) - 1;
    uint32_t *dst = static_cast<uint32_t *>(_mipTableBo->_cpuPtr);
    for (NSUInteger l = 0; l < 16; l++) {
        const NSUInteger cl = std::min<NSUInteger>(l, maxL);
        phxFillLinearImgDesc(dst + l * 8u, baseVa + _mipOffset[cl],
                             static_cast<uint32_t>(_mipWidth[cl] ?: 1),
                             static_cast<uint32_t>(_mipHeight[cl] ?: 1),
                             static_cast<uint32_t>(_mipPitchPx[cl] ?: 1), _fmtInfo);
    }
    const uint64_t tva = _mipTableBo.gpuAddress;
    _imgDesc[6] = static_cast<uint32_t>(tva >> 8);
    _imgDesc[7] = (static_cast<uint32_t>(tva >> 40) & 0xFFFFu) |
                  ((static_cast<uint32_t>(maxL) & 0xFu) << 16) |
                  (0x5A0u << 20);
}

- (BOOL)ensureDbBackingNeedsZ:(BOOL)needZ needsStencil:(BOOL)needSt {
    if (!_dev) return NO;
    const uint32_t padW = static_cast<uint32_t>(((_width ?: 1) + 255u) & ~255u);
    const uint32_t padH = static_cast<uint32_t>(((_height ?: 1) + 255u) & ~255u);
    _dbPaddedW = padW;
    _dbPaddedH = padH;
    if (needZ && !_dbZBo) {
        const uint32_t bpp = (_pixelFormat == MTLPixelFormatDepth16Unorm) ? 2u : 4u;
        const uint64_t sz = static_cast<uint64_t>(padW) * padH * bpp;
        PhxMTLPluginBuffer *bo = static_cast<PhxMTLPluginBuffer *>([_dev newBufferWithLength:(sz + 65536ull) options:MTLResourceStorageModeShared]);
        if (!bo) return NO;
        const uint64_t alignedVa = (bo.gpuAddress + 65535ull) & ~65535ull;
        const uint64_t pad = alignedVa - bo.gpuAddress;
        _dbZBo = bo;
        _dbZAlignedVa = alignedVa;
        _dbZAlignedCpu = static_cast<uint8_t *>(bo.contents) + pad;
    }
    if (needSt && !_dbStBo) {
        const uint64_t sz = static_cast<uint64_t>(padW) * padH;
        PhxMTLPluginBuffer *bo = static_cast<PhxMTLPluginBuffer *>([_dev newBufferWithLength:(sz + 65536ull) options:MTLResourceStorageModeShared]);
        if (!bo) return NO;
        const uint64_t alignedVa = (bo.gpuAddress + 65535ull) & ~65535ull;
        const uint64_t pad = alignedVa - bo.gpuAddress;
        _dbStBo = bo;
        _dbStAlignedVa = alignedVa;
        _dbStAlignedCpu = static_cast<uint8_t *>(bo.contents) + pad;
    }
    return YES;
}

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (_inFlightCount.load(std::memory_order_acquire) > 0 && _dev)
        [_dev waitForExecIdle];
    _cachedStageValid = NO;
    uint8_t *base0 = static_cast<uint8_t *>([self baseCpuPtr]);
    if (!base0 || !pixelBytes || !_backing) return;
    const size_t availBytes = (_backing->_allocSize > _bufferOffset)
                                  ? static_cast<size_t>(_backing->_allocSize - _bufferOffset) : 0u;
    const NSUInteger l = std::min<NSUInteger>(level, std::min<NSUInteger>(_mipmapLevelCount ?: 1, 16) - 1);
    const uint32_t bpp = _fmtInfo.bytesPerPixel ?: 4u;
    const size_t rowCopy = region.size.width * bpp;
    const NSUInteger lbpr = _mipBpr[l] ?: _bytesPerRow;
    const NSUInteger lh = _mipHeight[l] ?: _height;
    const size_t sliceBytes = _sliceBytes ?: (_bytesPerRow * _height * _depth);
    const size_t baseOff = slice * sliceBytes + _mipOffset[l];
    if (baseOff >= availBytes) return;
    const NSUInteger dstPlaneStride = lbpr * lh;
    const NSUInteger srcPlaneStride = bytesPerImage ?: (bytesPerRow * region.size.height);
    const NSUInteger depthCnt = region.size.depth ?: 1;
    const uint8_t *src = static_cast<const uint8_t *>(pixelBytes);
    for (NSUInteger z = 0; z < depthCnt; z++) {
        const size_t zOff = baseOff + (region.origin.z + z) * dstPlaneStride;
        const uint8_t *srcZ = src + z * srcPlaneStride;
        for (NSUInteger y = 0; y < region.size.height; y++) {
            const size_t dstOff = zOff + (region.origin.y + y) * lbpr + region.origin.x * bpp;
            if (dstOff + rowCopy > availBytes) continue;
            std::memcpy(base0 + dstOff, srcZ + y * bytesPerRow, rowCopy);
        }
    }
}

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region mipmapLevel:level slice:0 withBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0];
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
    if (_dev) [_dev waitForExecIdle];
    const uint8_t *base0 = static_cast<const uint8_t *>([self baseCpuPtr]);
    if (!base0 || !pixelBytes || !_backing) return;
    const size_t availBytes = (_backing->_allocSize > _bufferOffset)
                                  ? static_cast<size_t>(_backing->_allocSize - _bufferOffset) : 0u;
    const NSUInteger l = std::min<NSUInteger>(level, std::min<NSUInteger>(_mipmapLevelCount ?: 1, 16) - 1);
    const uint32_t bpp = _fmtInfo.bytesPerPixel ?: 4u;
    const size_t rowCopy = region.size.width * bpp;
    const NSUInteger lbpr = _mipBpr[l] ?: _bytesPerRow;
    const NSUInteger lh = _mipHeight[l] ?: _height;
    const size_t sliceBytes = _sliceBytes ?: (_bytesPerRow * _height * _depth);
    const size_t baseOff = slice * sliceBytes + _mipOffset[l];
    if (baseOff >= availBytes) return;
    const NSUInteger srcPlaneStride = lbpr * lh;
    const NSUInteger dstPlaneStride = bytesPerImage ?: (bytesPerRow * region.size.height);
    const NSUInteger depthCnt = region.size.depth ?: 1;
    uint8_t *dst = static_cast<uint8_t *>(pixelBytes);
    for (NSUInteger z = 0; z < depthCnt; z++) {
        const size_t zOff = baseOff + (region.origin.z + z) * srcPlaneStride;
        uint8_t *dstZ = dst + z * dstPlaneStride;
        for (NSUInteger y = 0; y < region.size.height; y++) {
            const size_t srcOff = zOff + (region.origin.y + y) * lbpr + region.origin.x * bpp;
            if (srcOff + rowCopy > availBytes) continue;
            std::memcpy(dstZ + y * bytesPerRow, base0 + srcOff, rowCopy);
        }
    }
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0 fromRegion:region mipmapLevel:level slice:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    PhxMTLPluginTexture *v = [PhxMTLPluginTexture new];
    v->_dev = _dev;
    v->_backing = _backing;
    v->_parentTexture = self;
    v->_iosurface = _iosurface;
    if (v->_iosurface) CFRetain(v->_iosurface);
    v->_iosurfacePlane = _iosurfacePlane;
    v->_bufferOffset = _bufferOffset;
    v->_textureType = _textureType;
    v->_pixelFormat = pixelFormat;
    v->_swizzle = MTLTextureSwizzleChannelsDefault;
    v->_fmtInfo = phxLookupPixelFormat(pixelFormat);
    v->_width = _width;
    v->_height = _height;
    v->_depth = _depth;
    v->_mipmapLevelCount = _mipmapLevelCount;
    v->_sampleCount = _sampleCount;
    v->_arrayLength = _arrayLength;
    v->_pitchPixels = _pitchPixels;
    v->_bytesPerRow = _bytesPerRow;
    v->_usage = _usage;
    v->_options = _options;
    [v initMipLayout];
    if (v->_textureType == MTLTextureType3D) {
        phxFillLinear3DImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(_width),
                               static_cast<uint32_t>(_height), static_cast<uint32_t>(_depth),
                               static_cast<uint32_t>(_pitchPixels), v->_fmtInfo);
    } else {
        const uint32_t descH = static_cast<uint32_t>((_textureType == MTLTextureType1DArray) ? _arrayLength : _height);
        phxFillLinearImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(_width),
                             descH, static_cast<uint32_t>(_pitchPixels), v->_fmtInfo);
        [v ensureMipTable];
    }
    return v;
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange slices:(NSRange)sliceRange {
    PhxMTLPluginTexture *v = static_cast<PhxMTLPluginTexture *>([self newTextureViewWithPixelFormat:pixelFormat]);
    if (!v) return nil;
    v->_textureType = textureType;
    const NSUInteger maxL = std::min<NSUInteger>(_mipmapLevelCount ?: 1, 16) - 1;
    const NSUInteger baseL = std::min<NSUInteger>(levelRange.location, maxL);
    const NSUInteger baseS = sliceRange.location;
    const NSUInteger sliceBytes = _sliceBytes ?: (_bytesPerRow * _height * _depth);
    v->_bufferOffset = _bufferOffset + baseS * sliceBytes + _mipOffset[baseL];
    v->_width = _mipWidth[baseL] ?: std::max<NSUInteger>(1, _width >> baseL);
    v->_height = _mipHeight[baseL] ?: std::max<NSUInteger>(1, _height >> baseL);
    v->_bytesPerRow = _mipBpr[baseL] ?: _bytesPerRow;
    v->_pitchPixels = _mipPitchPx[baseL] ?: _pitchPixels;
    v->_mipmapLevelCount = levelRange.length ?: 1;
    v->_arrayLength = sliceRange.length ?: 1;
    [v initMipLayout];
    if (v->_textureType == MTLTextureType3D) {
        phxFillLinear3DImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(v->_width),
                               static_cast<uint32_t>(v->_height), static_cast<uint32_t>(v->_depth),
                               static_cast<uint32_t>(v->_pitchPixels), v->_fmtInfo);
    } else {
        const uint32_t descH = static_cast<uint32_t>((v->_textureType == MTLTextureType1DArray) ? v->_arrayLength : v->_height);
        phxFillLinearImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(v->_width),
                             descH, static_cast<uint32_t>(v->_pitchPixels), v->_fmtInfo);
        [v ensureMipTable];
    }
    return v;
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle {
    PhxMTLPluginTexture *v = static_cast<PhxMTLPluginTexture *>(
        [self newTextureViewWithPixelFormat:pixelFormat textureType:textureType levels:levelRange slices:sliceRange]);
    if (!v) return nil;
    v->_swizzle = swizzle;
    v->_fmtInfo = phxApplyTextureSwizzle(phxLookupPixelFormat(pixelFormat), swizzle);
    if (v->_textureType == MTLTextureType3D) {
        phxFillLinear3DImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(v->_width),
                               static_cast<uint32_t>(v->_height), static_cast<uint32_t>(v->_depth),
                               static_cast<uint32_t>(v->_pitchPixels), v->_fmtInfo);
    } else {
        const uint32_t descH = static_cast<uint32_t>((v->_textureType == MTLTextureType1DArray) ? v->_arrayLength : v->_height);
        phxFillLinearImgDesc(v->_imgDesc, [v baseGpuVa], static_cast<uint32_t>(v->_width),
                             descH, static_cast<uint32_t>(v->_pitchPixels), v->_fmtInfo);
        [v ensureMipTable];
    }
    return v;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange slices:(NSRange)sliceRange
                                  resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat textureType:textureType levels:levelRange slices:sliceRange];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle
                                  resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat textureType:textureType levels:levelRange slices:sliceRange swizzle:swizzle];
}
- (id<MTLTexture>)newCompressedTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType
                                                    level:(NSUInteger)level slice:(NSUInteger)slice {
    (void)textureType; (void)level; (void)slice;
    return [self newTextureViewWithPixelFormat:pixelFormat];
}

- (void)dealloc {
    if (_iosurface) CFRelease(_iosurface);
}
@end

@implementation PhxMTLPluginBuffer (TextureFromBuffer)
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    if (!desc) return nil;
    PhxFormatInfo fi = phxApplyTextureSwizzle(phxLookupPixelFormat(desc.pixelFormat), desc.swizzle);
    PhxMTLPluginTexture *t = [PhxMTLPluginTexture new];
    t->_dev = _dev;
    t->_backing = self;
    t->_isBufferBacked = YES;
    t->_bufferOffset = offset;
    t->_textureType = desc.textureType;
    t->_pixelFormat = desc.pixelFormat;
    t->_swizzle = desc.swizzle;
    t->_fmtInfo = fi;
    t->_width = desc.width ?: 1;
    t->_height = desc.height ?: 1;
    t->_depth = desc.depth ?: 1;
    t->_mipmapLevelCount = desc.mipmapLevelCount ?: 1;
    t->_sampleCount = desc.sampleCount ?: 1;
    t->_arrayLength = desc.arrayLength ?: 1;
    t->_bytesPerRow = bytesPerRow ?: (t->_width * fi.bytesPerPixel);
    t->_pitchPixels = t->_bytesPerRow / fi.bytesPerPixel;
    t->_usage = desc.usage;
    t->_options = _options;
    [t initMipLayout];
    if (t->_textureType == MTLTextureType3D) {
        phxFillLinear3DImgDesc(t->_imgDesc, [t baseGpuVa], static_cast<uint32_t>(t->_width),
                               static_cast<uint32_t>(t->_height), static_cast<uint32_t>(t->_depth),
                               static_cast<uint32_t>(t->_pitchPixels), fi);
    } else {
        const uint32_t descH = static_cast<uint32_t>((t->_textureType == MTLTextureType1DArray) ? t->_arrayLength : t->_height);
        phxFillLinearImgDesc(t->_imgDesc, [t baseGpuVa], static_cast<uint32_t>(t->_width),
                             descH, static_cast<uint32_t>(t->_pitchPixels), fi);
        [t ensureMipTable];
    }
    return t;
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    (void)bytesPerImage;
    return [self newTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset
                                    bytesPerRow:(NSUInteger)bytesPerRow {
    return [self newTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow];
}
@end

// ---- Sampler, DepthStencil, Fence, Event --------------------------------------------------------

@interface PhxMTLPluginSampler : _MTLObjectWithLabel <MTLSamplerState> {
@public
    __weak PhxMTLPluginDevice *_dev;
    NSString *_label;
    uint32_t _sampDesc[4];
}
@end

@implementation PhxMTLPluginSampler
- (id<MTLDevice>)device { return _dev; }
- (NSString *)label { return _label; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
@end

@interface PhxMTLPluginDepthStencil : _MTLObjectWithLabel <MTLDepthStencilState> {
@public
    __weak PhxMTLPluginDevice *_dev;
    NSString *_label;
    MTLCompareFunction _depthCompare;
    BOOL _depthWrite;
    BOOL _hasStencil;
    uint32_t _frontCompare;
    uint32_t _frontFail;
    uint32_t _frontDepthFail;
    uint32_t _frontPass;
    uint8_t  _frontReadMask;
    uint8_t  _frontWriteMask;
    uint32_t _backCompare;
    uint32_t _backFail;
    uint32_t _backDepthFail;
    uint32_t _backPass;
    uint8_t  _backReadMask;
    uint8_t  _backWriteMask;
}
@end

@implementation PhxMTLPluginDepthStencil
- (id<MTLDevice>)device { return _dev; }
- (NSString *)label { return _label; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
@end

@interface PhxMTLPluginFence : _MTLObjectWithLabel <MTLFence> {
@public
    __weak PhxMTLPluginDevice *_dev;
}
@end
@implementation PhxMTLPluginFence
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
@end

struct PhxEventListener {
    uint64_t targetValue;
    dispatch_queue_t queue;
    MTLSharedEventNotificationBlock block;
};

@interface PhxMTLPluginEvent : NSObject <MTLEvent> {
@public
    __weak PhxMTLPluginDevice *_dev;
    NSString *_label;
    std::mutex _mu;
    uint64_t _signaledValue;
    std::vector<PhxEventListener> _listeners;
}
- (void)signalValue:(uint64_t)val;
@end
@implementation PhxMTLPluginEvent
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (uint64_t)signaledValue {
    std::lock_guard<std::mutex> lk(_mu);
    return _signaledValue;
}
- (void)setSignaledValue:(uint64_t)val {
    [self signalValue:val];
}
- (void)signalValue:(uint64_t)val {
    std::vector<PhxEventListener> ready;
    uint64_t curVal = val;
    {
        std::lock_guard<std::mutex> lk(_mu);
        if (val > _signaledValue) _signaledValue = val;
        curVal = _signaledValue;
        auto it = _listeners.begin();
        while (it != _listeners.end()) {
            if (it->targetValue <= curVal) {
                ready.push_back(std::move(*it));
                it = _listeners.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto &l : ready) {
        dispatch_queue_t q = l.queue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
        MTLSharedEventNotificationBlock blk = l.block;
        uint64_t tv = curVal;
        if (blk) {
            dispatch_async(q, ^{ blk((id<MTLSharedEvent>)self, tv); });
        }
    }
}
- (void)notifyListener:(MTLSharedEventListener *)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block {
    if (!block) return;
    dispatch_queue_t q = listener.dispatchQueue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    MTLSharedEventNotificationBlock blk = [block copy];
    bool fireNow = false;
    uint64_t curVal = 0;
    {
        std::lock_guard<std::mutex> lk(_mu);
        if (_signaledValue >= value) {
            fireNow = true;
            curVal = _signaledValue;
        } else {
            _listeners.push_back({ value, q, blk });
        }
    }
    if (fireNow) {
        dispatch_async(q, ^{ blk((id<MTLSharedEvent>)self, curVal); });
    }
}
- (id)newSharedEventHandle { return nil; }
@end

@interface PhxMTLPluginHeap : _MTLObjectWithLabel <MTLHeap> {
@public
    __weak PhxMTLPluginDevice *_dev;
    NSUInteger _size;
    MTLStorageMode _storageMode;
    MTLCPUCacheMode _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLResourceOptions _resourceOptions;
    MTLHeapType _type;
}
@end

@implementation PhxMTLPluginHeap
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)size { return _size; }
- (NSUInteger)usedSize { return 0; }
- (NSUInteger)currentAllocatedSize { return _size; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment { (void)alignment; return _size; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (MTLHeapType)type { return _type; }
- (MTLResourceOptions)unfilteredResourceOptions { return _resourceOptions; }
- (NSUInteger)protectionOptions { return 0; }
- (uint64_t)gpuAddress { return 0; }
- (NSUInteger)memoryPoolId { return 0; }
- (BOOL)detachBacking { return NO; }
- (BOOL)replaceBackingWithRanges:(id)ranges readOnly:(BOOL)readOnly { (void)ranges; (void)readOnly; return NO; }
- (NSString *)formattedDescription:(NSUInteger)indent { (void)indent; return [self description]; }
- (id)newAccelerationStructureWithSize:(NSUInteger)size resourceIndex:(NSUInteger)idx { (void)size; (void)idx; return nil; }
- (id)newAccelerationStructureWithSize:(NSUInteger)size offset:(NSUInteger)offset resourceIndex:(NSUInteger)idx { (void)size; (void)offset; (void)idx; return nil; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>([_dev newBufferWithLength:length options:options]);
    if (b) { b->_heap = self; b->_heapOffset = 0; }
    return b;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>([_dev newBufferWithLength:length options:options]);
    if (b) { b->_heap = self; b->_heapOffset = offset; }
    return b;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>([_dev newTextureWithDescriptor:desc]);
    if (t) { t->_heap = self; t->_heapOffset = 0; }
    return t;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset {
    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>([_dev newTextureWithDescriptor:desc]);
    if (t) { t->_heap = self; t->_heapOffset = offset; }
    return t;
}
@end

// ---- Pipelines ----------------------------------------------------------------------------------

@interface PhxMTLPluginComputePipeline : _MTLObjectWithLabel <MTLComputePipelineState> {
@public
    __weak PhxMTLPluginDevice *_dev;
    id<MTLFunction> _fn;
    PhxMTLPluginBuffer *_codeBo;
    phx::CompiledShader _compiled;
}
@end

@implementation PhxMTLPluginComputePipeline
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    // GFX11 (RDNA3) WGP has 4 SIMD32 units x 1536 VGPRs each.
    // Cap at 512 threads (16 waves/WGP = 4 waves/SIMD) so even 256-VGPR shaders never deadlock SPI!
    const uint32_t vgprAligned = ((_compiled.numVgprs ? _compiled.numVgprs : 8u) + 7u) & ~7u;
    uint32_t wavesPerSimd = 1536u / vgprAligned;
    if (wavesPerSimd > 4u) wavesPerSimd = 4u;
    if (wavesPerSimd < 1u) wavesPerSimd = 1u;
    uint32_t maxThreads = wavesPerSimd * 4u * 32u;
    uint32_t p2 = 64u;
    while (p2 * 2u <= maxThreads && p2 * 2u <= 512u) p2 *= 2u;
    return p2;
}
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)staticThreadgroupMemoryLength { return _compiled.ldsSize; }
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (NSUInteger)uniqueIdentifier { return reinterpret_cast<uintptr_t>(self); }
@end

@interface PhxMTLPluginRenderPipeline : _MTLObjectWithLabel <MTLRenderPipelineState> {
@public
    __weak PhxMTLPluginDevice *_dev;
    id<MTLFunction> _vsFn;
    id<MTLFunction> _psFn;
    PhxMTLPluginBuffer *_vsCodeBo;
    PhxMTLPluginBuffer *_psCodeBo;
    phx::CompiledShader _vsCompiled;
    phx::CompiledShader _psCompiled;
    BOOL _hasColorAtt[4];
    BOOL _blendEnabled[4];
    BOOL _isaExportsValid;
    uint32_t _cbBlendControl[4];
    uint32_t _writeMask[4];
}
@end

@implementation PhxMTLPluginRenderPipeline
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (NSUInteger)imageblockSampleLength { return 0; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)uniqueIdentifier { return reinterpret_cast<uintptr_t>(self); }
@end

// ---- Command Buffer & Encoders ------------------------------------------------------------------

struct PhxPendingPass {
    uint32_t ring;
    PhxMTLPluginBuffer *ibBo;
    uint64_t ibVa;
    uint32_t ibDwords;
    uint32_t drawCount;
    std::string lastOp;
    std::vector<std::string> allOps;
    PhxMTLPluginRenderPipeline *lastRenderPso;
    std::vector<PhxMTLPluginRenderPipeline *> allPsos;
    std::vector<PhxMTLPluginComputePipeline *> allCsPsos;
    uint32_t *markerCpu;
    PhxMTLPluginTexture *colorTex;
    PhxMTLPluginTexture *colorTex1;
    PhxMTLPluginTexture *tex0;
};

struct PhxStagingCopyBack {
    PhxMTLPluginTexture *dstTex;
    PhxMTLPluginBuffer  *srcBo;
    uint32_t srcBpr;
};

struct PhxStagedTexEntry {
    PhxMTLPluginBuffer *stgBo;
    uint32_t stgBpr;
    uint32_t imgDesc[8];
    bool copyBackAdded;
};

struct PhxCmdOp {
    enum class Kind : uint8_t { GpuPass, CpuAction };
    Kind kind{Kind::GpuPass};
    PhxPendingPass pass{};
    std::function<void()> cpuFn;
    std::string cpuDesc;
};

@interface PhxMTLPluginCommandBuffer : _MTLObjectWithLabel <MTLCommandBuffer> {
@public
    __weak PhxMTLPluginDevice *_dev;
    __weak PhxMTLPluginCommandQueue *_queue;
    PhxMTLPluginBuffer *_activeIbBo;
    PhxMTLPluginBuffer *_scratchBo;
    uint32_t _activeRing;
    uint32_t _ibBaseDw;
    uint32_t _ibDwords;
    uint32_t _passDrawCount;
    std::string _passLastOp;
    std::vector<std::string> _passOps;
    PhxMTLPluginRenderPipeline *_passLastPso;
    std::vector<PhxMTLPluginRenderPipeline *> _passPsos;
    std::vector<PhxMTLPluginComputePipeline *> _passCsPsos;
    uint64_t _passMarkerVa;
    uint32_t *_passMarkerCpu;
    PhxMTLPluginTexture *_passColorTex;
    PhxMTLPluginTexture *_passColorTex1;
    PhxMTLPluginTexture *_passTex0;
    uint32_t _scratchOff;
    std::vector<PhxCmdOp> _ops;
    std::vector<PhxStagingCopyBack> _passStagingCopyBacks;
    std::unordered_map<void *, PhxStagedTexEntry> _stagedTextures;
    std::unordered_set<void *> _touchedBackings;
    std::unordered_set<void *> _writtenBackings;
    NSMutableArray *_retainedObjects;
    NSMutableArray<MTLCommandBufferHandler> *_scheduledHandlers;
    NSMutableArray<MTLCommandBufferHandler> *_completedHandlers;
    NSMutableArray<id<MTLDrawable>> *_drawables;
    NSMutableArray<NSNumber *> *_drawablePresentModes;
    NSMutableArray<NSNumber *> *_drawablePresentValues;
    std::vector<std::pair<PhxMTLPluginEvent *, uint64_t>> _signalEvents;
    dispatch_group_t _submitGroup;
    dispatch_group_t _execGroup;
    dispatch_group_t _completionGroup;
    std::atomic<bool> _inCompletion;
    std::atomic<MTLCommandBufferStatus> _statusAtomic;
    NSMutableDictionary *_userDictionary;
    id _privateData;
    NSUInteger _privateDataOffset;
    MTLCommandBufferStatus _status;
    NSError *_error;
    uint64_t _gpuStartNs;
    uint64_t _gpuEndNs;
    BOOL _hasActivePass;
    BOOL _ibGfxPreambleDone;
    uint32_t _ibLastGsOutPrim;
}
- (void)beginPassForRing:(uint32_t)ring;
- (void)finishActivePass;
- (void)appendCpuAction:(std::string)desc block:(std::function<void()>)fn;
- (void)emitDw:(uint32_t)v;
- (uint64_t)allocScratchBytes:(uint32_t)bytes align:(uint32_t)align cpuOut:(void **)cpuOut;
- (const uint32_t *)alignedImgDescForTexture:(PhxMTLPluginTexture *)tex writable:(BOOL)writable;
@end

@interface PhxMTLPluginComputeEncoder : _MTLObjectWithLabel <MTLComputeCommandEncoder> {
@public
    PhxMTLPluginCommandBuffer *_cb;
    PhxMTLPluginComputePipeline *_pso;
    uint64_t _bufBase[32];
    uint64_t _bufVa[32];
    uint32_t _bufSize[32];
    PhxMTLPluginTexture *_tex[32];
    PhxMTLPluginSampler *_samp[16];
    uint32_t _tgMemBytesByIndex[32];
    uint32_t _tgMemBytes;
    PhxMTLPluginComputePipeline *_emittedCsPso;
    uint32_t _emittedTgMem;
    uint32_t _emittedTgW;
    uint32_t _emittedTgH;
    uint32_t _emittedTgD;
}
@end

@interface PhxMTLPluginRenderEncoder : _MTLObjectWithLabel <MTLRenderCommandEncoder> {
@public
    PhxMTLPluginCommandBuffer *_cb;
    PhxMTLPluginTexture *_colorTarget[4];
    PhxMTLPluginTexture *_resolveTarget[4];
    NSUInteger _resolveLevel[4];
    NSUInteger _resolveSlice[4];
    NSUInteger _rtLevel[4];
    NSUInteger _rtSlice[4];
    uint32_t _rtWidth[4];
    uint32_t _rtHeight[4];
    uint32_t _rtPitchPx[4];
    uint32_t _rtBpr[4];
    uint64_t _rtGpuVa[4];
    void    *_rtCpuPtr[4];
    PhxMTLPluginBuffer  *_cbStagingBo[4];
    uint32_t _cbStagingPitchPx[4];
    uint32_t _cbStagingBpr[4];
    BOOL _cbStagingStore[4];
    PhxMTLPluginTexture *_depthTarget;
    PhxMTLPluginTexture *_stencilTarget;
    PhxMTLPluginDepthStencil *_depthStencil;
    uint8_t _stencilRefFront;
    uint8_t _stencilRefBack;
    PhxMTLPluginRenderPipeline *_pso;
    uint64_t _vsBufBase[32];
    uint64_t _vsBufVa[32];
    uint32_t _vsBufSize[32];
    PhxMTLPluginTexture *_vsTex[32];
    PhxMTLPluginSampler *_vsSamp[16];
    uint64_t _fsBufBase[32];
    uint64_t _fsBufVa[32];
    uint32_t _fsBufSize[32];
    PhxMTLPluginTexture *_fsTex[32];
    PhxMTLPluginSampler *_fsSamp[16];
    uint32_t _vsBufMask;
    uint32_t _vsTexMask;
    uint32_t _vsSampMask;
    uint32_t _fsBufMask;
    uint32_t _fsTexMask;
    uint32_t _fsSampMask;
    MTLViewport _viewport;
    MTLScissorRect _scissor;
    BOOL _hasViewport;
    BOOL _hasScissor;
    BOOL _cullFront;
    BOOL _cullBack;
    BOOL _ccwFront;
    BOOL _preambleEmitted;
    uint32_t _lastGsOutPrim;
    float _blendColor[4];
    // GFX11 render-pass dirty-state tracking (eliminates redundant context rolls & 3.2KB arg copies)
    BOOL _rtStateEmitted;
    BOOL _rtValid[4];
    uint32_t _rtCbInfoBase[4];
    uint32_t _rtCbAttrib[4];
    PhxMTLPluginRenderPipeline *_emittedPso;
    uint32_t _emittedScratchBytes;
    BOOL _vpDirty;
    BOOL _scDirty;
    BOOL _blendColDirty;
    BOOL _cullDirty;
    BOOL _dsDirty;
    BOOL _vsArgsDirty;
    BOOL _fsArgsDirty;
    uint32_t _lastIdxResetVal;
    uint32_t _lastPrim;
    uint32_t _lastIdxType;
    uint32_t _lastInstCount;
    uint64_t _lastVsArgVa;
    uint64_t _lastFsArgVa;
    uint32_t _lastVertexStart;
    uint32_t _lastBaseInstance;
    BOOL _lastVsUserDataValid;
    BOOL _lastFsUserDataValid;
    // Cross-PSO context-register value cache (eliminates GFX11 context rolls across shader switches)
    BOOL _psoCtxValid;
    uint32_t _psoCtxVal[24];
    uint32_t _psoPsInputCntlMask;
    uint32_t _psoPsInputCntl[32];
}
- (void)invalidateEmittedState;
@end

@interface PhxMTLPluginBlitEncoder : _MTLObjectWithLabel <MTLBlitCommandEncoder> {
@public
    PhxMTLPluginCommandBuffer *_cb;
}
@end

@interface PhxMTLPluginCommandQueue : _MTLCommandQueue <MTLCommandQueue> {
@public
    __weak PhxMTLPluginDevice *_dev;
    dispatch_queue_t _completionQueue;
    dispatch_queue_t _submissionQueue;
}
- (dispatch_queue_t)phxCompletionQueue;
@end

// ---- Compute Encoder Implementation -------------------------------------------------------------

@implementation PhxMTLPluginComputeEncoder
- (id<MTLDevice>)device { return _cb ? _cb->_dev : nil; }
- (MTLDispatchType)dispatchType { return MTLDispatchTypeSerial; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _pso = static_cast<PhxMTLPluginComputePipeline *>(state);
    if (_pso) [_cb->_retainedObjects addObject:_pso];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= 32) return;
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>(buffer);
    _bufBase[index] = b ? b.gpuAddress : 0ull;
    _bufVa[index] = b ? (b.gpuAddress + offset) : 0ull;
    _bufSize[index] = b ? static_cast<uint32_t>(b.length > offset ? b.length - offset : 0) : 0u;
    if (b) [_cb->_retainedObjects addObject:b];
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32 && _bufBase[index]) _bufVa[index] = _bufBase[index] + offset;
}
- (void)setBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 32 || !bytes || !length) return;
    void *cpu = nullptr;
    uint64_t va = [_cb allocScratchBytes:static_cast<uint32_t>(length) align:64 cpuOut:&cpu];
    if (cpu) std::memcpy(cpu, bytes, length);
    _bufBase[index] = va;
    _bufVa[index] = va;
    _bufSize[index] = static_cast<uint32_t>(length);
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < 32) {
        PhxMTLPluginTexture *pt = static_cast<PhxMTLPluginTexture *>(texture);
        _tex[index] = pt;
        if (pt) {
            [_cb->_retainedObjects addObject:pt];
            void *bk = (__bridge void *)(pt->_backing ? (id)pt->_backing : (id)pt);
            _cb->_touchedBackings.insert(bk);
            if (pt->_usage & MTLTextureUsageShaderWrite) {
                _cb->_writtenBackings.insert(bk);
                pt->_cachedStageValid = NO;
            }
        }
    }
}
- (void)setTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setTexture:textures[i] atIndex:range.location + i];
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        _samp[index] = static_cast<PhxMTLPluginSampler *>(sampler);
        if (sampler) [_cb->_retainedObjects addObject:sampler];
    }
}
- (void)setSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < 32u) _tgMemBytesByIndex[index] = static_cast<uint32_t>(length);
    uint32_t total = 0u;
    for (uint32_t i = 0; i < 32u; i++) total += _tgMemBytesByIndex[i];
    _tgMemBytes = total;
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    // L2-preserving GFX11 MEC compute-to-compute barrier:
    // Drain in-flight CS waves and invalidate L1/L0 vector+scalar caches while keeping the unified
    // 2 MiB GL2 cache AND shader I-cache hot (compute stores write through L0/L1 into GL2).
    [_cb emitDw:pkt3Raw(kPkt3EventWrite, 0)];
    [_cb emitDw:7u | (4u << 8)]; // EVENT_TYPE=CS_PARTIAL_FLUSH(7), EVENT_INDEX=4
    [_cb emitDw:pkt3Raw(kPkt3AcquireMem, 6)];
    [_cb emitDw:0u];             // MEC engine_flag = 0
    [_cb emitDw:0xFFFFFFFFu];    // CP_COHER_SIZE
    [_cb emitDw:0x000000FFu];    // CP_COHER_SIZE_HI
    [_cb emitDw:0u]; [_cb emitDw:0u];
    [_cb emitDw:0x0Au];          // POLL_INTERVAL
    [_cb emitDw:S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_GLK_INV(1)];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    (void)resources; (void)count;
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)updateFence:(id<MTLFence>)fence { (void)fence; [self memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)setThreadgroupDistributionMode:(NSInteger)mode { (void)mode; }
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)idx { (void)idx; }
- (void)setThreadgroupPackingDisabled:(BOOL)disabled { (void)disabled; }
- (void)setToolsDispatchBufferSPI:(uint64_t)addr atIndex:(NSUInteger)idx { (void)addr; (void)idx; }
- (id)newKernelDebugInfo { return nil; }
- (void)useResidencySet:(id)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id *)residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (void)useResourceGroup:(id)group usage:(MTLResourceUsage)usage { (void)group; (void)usage; }
- (void)enableNullBufferBinds:(BOOL)en { (void)en; }
- (void)insertCompressedTextureReinterpretationFlush {}
- (void)insertUncompressedToCompressedFlush {}
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)getType { return 1; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string { (void)string; }

- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)tg {
    if (!_pso || !_pso->_codeBo) return;
    if (!grid.width || !grid.height || !grid.depth || !tg.width || !tg.height || !tg.depth) return;
    PhxMTLPluginDevice *dev = _cb->_dev;
    // Dynamically specialize compute ISA for the actual runtime threadgroup dimensions (e.g. 32x32x1 vs 64x1x1)
    if (_pso->_fn &&
        (_pso->_compiled.workgroupSize[0] != tg.width ||
         _pso->_compiled.workgroupSize[1] != tg.height ||
         _pso->_compiled.workgroupSize[2] != tg.depth)) {
        phx::CompiledShader specCs;
        PhxMTLPluginBuffer *specBo = nil;
        if ([dev compileFunction:_pso->_fn wgSize:tg vertexDesc:nil linked:nil compiledOut:specCs codeBoOut:&specBo error:nil] && specBo) {
            _pso->_compiled = std::move(specCs);
            _pso->_codeBo = specBo;
        }
    }
    const auto &cs = _pso->_compiled;
    if (cs.code.empty()) return;
    const uint32_t tgThreads = static_cast<uint32_t>(tg.width * tg.height * tg.depth);
    const uint32_t wavesPerTgChk = (tgThreads + 31u) / 32u;
    const uint32_t vgprAlignChk = ((cs.numVgprs ? cs.numVgprs : 8u) + 7u) & ~7u;
    const uint32_t wavesPerSimdReq = (wavesPerTgChk + 3u) / 4u;
    if (phxDumpDir() && (cs.numVgprs > 128u || cs.scratchBytesPerWave > 0u || cs.code.size() > 512u)) {
        static std::atomic<uint32_t> sHeavyCsLog{0};
        if (sHeavyCsLog.fetch_add(1) < 8u) {
            os_log(OS_LOG_DEFAULT, "PhxMTL CS_HEAVY fn=%{public}s tg=%lux%lux%lu vgpr=%u sgpr=%u scr=%u lds=%u isa=%zuB r1=0x%x r2=0x%x",
                   cs.entryName.c_str(), (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth,
                   cs.numVgprs, cs.numSgprs, cs.scratchBytesPerWave, cs.ldsSize, cs.code.size() * 4u, cs.rsrc1, cs.rsrc2);
        }
    }
    if (wavesPerSimdReq * vgprAlignChk > 1536u || tgThreads > 1024u) {
        os_log(OS_LOG_DEFAULT, "PhxMTL SKIP_CS_OVERFLOW fn=%{public}s tg=%lux%lux%lu vgpr=%u wavesPerSimd=%u",
               cs.entryName.c_str(), (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth,
               cs.numVgprs, wavesPerSimdReq);
        return;
    }
    [dev ensureDummyZeroBo];

    static std::atomic<uint32_t> sCsLogCount{0};
    if (phxDumpDir() && sCsLogCount.fetch_add(1) < 8u) {
        const uint64_t t0va = _tex[0] ? [_tex[0] baseGpuVa] : 0ull;
        const uint64_t t0sz = (_tex[0] && _tex[0]->_backing) ? _tex[0]->_backing->_allocSize : 0ull;
        const unsigned long t0pf = _tex[0] ? (unsigned long)_tex[0]->_pixelFormat : 0ul;
        const unsigned long t0w = _tex[0] ? (unsigned long)_tex[0]->_width : 0ul;
        const unsigned long t0h = _tex[0] ? (unsigned long)_tex[0]->_height : 0ul;
        const unsigned long t0bpr = _tex[0] ? (unsigned long)_tex[0]->_bytesPerRow : 0ul;
        const uint32_t t0d1 = _tex[0] ? _tex[0]->_imgDesc[1] : 0u;
        const uint32_t t0d2 = _tex[0] ? _tex[0]->_imgDesc[2] : 0u;
        const uint32_t t0d4 = _tex[0] ? _tex[0]->_imgDesc[4] : 0u;
        os_log(OS_LOG_DEFAULT, "PhxMTL CS fn=%{public}s grid=%lux%lux%lu tg=%lux%lux%lu t0(pf=%lu %lux%lu bpr=%lu va=0x%llx bsz=%llu d1=0x%x d2=0x%x d4=0x%x) b0(va=0x%llx sz=%u)",
               cs.entryName.c_str(), (unsigned long)grid.width, (unsigned long)grid.height, (unsigned long)grid.depth,
               (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth,
               t0pf, t0w, t0h, t0bpr, (unsigned long long)t0va, (unsigned long long)t0sz, t0d1, t0d2, t0d4,
               (unsigned long long)_bufVa[0], _bufSize[0]);
    }

    // Exact air2aco argTable ABI: [0..255]=32x buffer VA, [256..1279]=32x 32B IMG desc, [1280..1535]=16x 16B SAMP desc
    void *argCpu = nullptr;
    uint64_t argVa = [_cb allocScratchBytes:1536 align:256 cpuOut:&argCpu];
    if (!argCpu) return;
    uint32_t *dw = static_cast<uint32_t *>(argCpu);
    std::memcpy(dw, dev->_dummyArgTemplate, 1536);
    for (uint32_t i = 0; i < 32; i++) {
        if (_bufVa[i]) {
            dw[i * 2 + 0] = static_cast<uint32_t>(_bufVa[i]);
            dw[i * 2 + 1] = static_cast<uint32_t>(_bufVa[i] >> 32);
        }
    }
    for (uint32_t i = 0; i < 32; i++) {
        if (_tex[i] && [_tex[i] baseGpuVa] && _tex[i]->_imgDesc[3] != 0) {
            const BOOL isWritable = (_tex[i]->_usage == 0 || (_tex[i]->_usage & MTLTextureUsageShaderWrite) != 0);
            const uint32_t *desc = [_cb alignedImgDescForTexture:_tex[i] writable:isWritable];
            if (desc) std::memcpy(dw + 64u + i * 8u, desc, 32);
        }
    }
    for (uint32_t i = 0; i < 16; i++) {
        if (_samp[i])
            std::memcpy(dw + 320u + i * 4u, _samp[i]->_sampDesc, 16);
    }

    auto emitSh = [&](uint32_t regByteOff, const uint32_t *vals, uint32_t n) {
        [_cb emitDw:pkt3Cs(kPkt3SetShReg, n)];
        [_cb emitDw:(regByteOff - kShRegBase) >> 2];
        for (uint32_t i = 0; i < n; i++) [_cb emitDw:vals[i]];
    };

    if (!_cb->_hasActivePass || _cb->_activeRing != PHX_RING_COMPUTE ||
        !_cb->_activeIbBo || (_cb->_ibBaseDw + _cb->_ibDwords + 160u) * 4u > _cb->_activeIbBo->_length) {
        [_cb beginPassForRing:PHX_RING_COMPUTE];
    }

    if (_cb->_passDrawCount == 0) {
        // Exact Mesa GFX11 Phoenix compute preamble (gfx10_init_compute_preamble_state)
        // + I-cache/K-cache/L1/L2 invalidation so freshly compiled ISA & CPU uploads are coherent.
        const uint32_t se01[2] = { 0x003F003Fu, 0u }; // Phoenix: 1 SE, 2 SA, 6 CU/SA
        const uint32_t z4[4]   = { 0u, 0u, 0u, 0u };
        const uint32_t startXyz[3] = { 0u, 0u, 0u };
        emitSh(R_00B858_COMPUTE_STATIC_THREAD_MGMT_SE0, se01, 2);
        emitSh(R_00B864_COMPUTE_STATIC_THREAD_MGMT_SE2, z4, 2);
        emitSh(R_00B890_COMPUTE_USER_ACCUM_0, z4, 4);
        emitSh(R_00B8AC_COMPUTE_STATIC_THREAD_MGMT_SE4, z4, 4);
        emitSh(R_00B8BC_COMPUTE_DISPATCH_INTERLEAVE, z4, 1);
        emitSh(R_00B9F4_COMPUTE_DISPATCH_TUNNEL, z4, 1);
        emitSh(kRegComputeStartX, startXyz, 3);
        [_cb emitDw:pkt3Raw(kPkt3AcquireMem, 6)];
        [_cb emitDw:0u];
        [_cb emitDw:0xFFFFFFFFu];
        [_cb emitDw:0x000000FFu];
        [_cb emitDw:0u]; [_cb emitDw:0u];
        [_cb emitDw:0x0Au];
        [_cb emitDw:S_587_GL2_INV(1) | S_587_GL1_INV(1) | S_587_GLV_INV(1) |
                    S_587_GLK_INV(1) | S_587_GLI_INV(V_587_GLI_ALL)];
        _emittedCsPso = nil;
        _emittedTgMem = 0xFFFFFFFFu;
        _emittedTgW = 0u; _emittedTgH = 0u; _emittedTgD = 0u;
    } else {
        // Serialize consecutive dispatches inside a compute encoder (e.g. CoreImage multi-pass blur)
        [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    const uint32_t tgW = static_cast<uint32_t>(tg.width);
    const uint32_t tgH = static_cast<uint32_t>(tg.height);
    const uint32_t tgD = static_cast<uint32_t>(tg.depth);
    if (_pso != _emittedCsPso || _tgMemBytes != _emittedTgMem) {
        const uint32_t zero = 0;
        if (cs.scratchBytesPerWave > 0) {
            uint32_t waveBytes = 0;
            const uint64_t scrVa = [dev ensureHwScratchBytesPerWave:cs.scratchBytesPerWave waveBytesOut:&waveBytes];
            if (scrVa && waveBytes) {
                const uint32_t scrBase[2] = { static_cast<uint32_t>(scrVa >> 8), static_cast<uint32_t>(scrVa >> 40) };
                emitSh(R_00B840_COMPUTE_DISPATCH_SCRATCH_BASE_LO, scrBase, 2);
                const uint32_t tmpring = S_00B860_WAVES(384u) | S_00B860_WAVESIZE(waveBytes >> 8);
                emitSh(kRegComputeTmpringSz, &tmpring, 1);
            } else {
                emitSh(kRegComputeTmpringSz, &zero, 1);
            }
        } else {
            emitSh(kRegComputeTmpringSz, &zero, 1);
        }

        const uint64_t codeAddr = _pso->_codeBo.gpuAddress >> 8;
        const uint32_t pgm[2] = { static_cast<uint32_t>(codeAddr), static_cast<uint32_t>(codeAddr >> 32) };
        emitSh(kRegComputePgmLo, pgm, 2);

        uint32_t rsrc2 = cs.rsrc2;
        const uint32_t ldsTotal = std::min<uint32_t>(std::max<uint32_t>(cs.ldsSize, _tgMemBytes), 65536u);
        if (ldsTotal > 0) {
            const uint32_t ldsBlocks = (ldsTotal + 511u) / 512u;
            rsrc2 = (rsrc2 & ~(0x1FFu << 15)) | ((ldsBlocks & 0x1FFu) << 15);
        }
        const uint32_t rsrcs[2] = { cs.rsrc1, rsrc2 };
        emitSh(kRegComputePgmRsrc1, rsrcs, 2);
        const uint32_t rsrc3 = cs.rsrc3;
        emitSh(kRegComputePgmRsrc3, &rsrc3, 1);
        _emittedCsPso = _pso;
        _emittedTgMem = _tgMemBytes;
    }

    if (tgW != _emittedTgW || tgH != _emittedTgH || tgD != _emittedTgD) {
        const uint32_t wavesPerTg = static_cast<uint32_t>((tg.width * tg.height * tg.depth + 31u) / 32u);
        const uint32_t resLim = S_00B854_SIMD_DEST_CNTL((wavesPerTg % 4u) == 0u ? 1u : 0u);
        emitSh(kRegComputeResourceLim, &resLim, 1);
        const uint32_t numThreads[3] = { tgW, tgH, tgD };
        emitSh(kRegComputeNumThreadX, numThreads, 3);
        _emittedTgW = tgW; _emittedTgH = tgH; _emittedTgD = tgD;
    }

    const uint32_t ud[2] = {
        static_cast<uint32_t>(argVa), static_cast<uint32_t>(argVa >> 32)
    };
    emitSh(kRegComputeUserData0, ud, 2);

    const uint32_t init = (1u << 0) | (1u << 2) | (1u << 6) | ((cs.waveSize == 32u ? 1u : 0u) << 15);
    [_cb emitDw:pkt3Cs(kPkt3DispatchDirect, 3)];
    [_cb emitDw:static_cast<uint32_t>(grid.width)];
    [_cb emitDw:static_cast<uint32_t>(grid.height)];
    [_cb emitDw:static_cast<uint32_t>(grid.depth)];
    [_cb emitDw:init];
    _cb->_passDrawCount++;
    _cb->_passLastOp = cs.entryName;
    _cb->_passTex0 = _tex[0];
    _cb->_passColorTex = _tex[1];
    if (phxDumpDir()) {
        char csBuf[192];
        std::snprintf(csBuf, sizeof(csBuf), "cs=%s grid=%lux%lux%lu tg=%lux%lux%lu vgpr=%u lds=%u",
                      cs.entryName.c_str(), (unsigned long)grid.width, (unsigned long)grid.height,
                      (unsigned long)grid.depth, (unsigned long)tg.width, (unsigned long)tg.height,
                      (unsigned long)tg.depth, cs.numVgprs, cs.ldsSize);
        if (_cb->_passOps.size() < 16u) {
            _cb->_passOps.push_back(csBuf);
            _cb->_passCsPsos.push_back(_pso);
        }
    }
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)tg {
    MTLSize groups = MTLSizeMake(
        (threadsPerGrid.width  + tg.width  - 1) / tg.width,
        (threadsPerGrid.height + tg.height - 1) / tg.height,
        (threadsPerGrid.depth  + tg.depth  - 1) / tg.depth);
    [self dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

- (void)endEncoding {
    if (!_cb) return;
    if (!_cb->_passStagingCopyBacks.empty()) {
        if (_cb->_passDrawCount > 0)
            [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [_cb finishActivePass];
    }
    // Otherwise keep the compute IB open so consecutive compute encoders coalesce into ONE IB
    // (next dispatchThreadgroups emits an in-IB CS_PARTIAL_FLUSH + ACQUIRE_MEM automatically!).
}
@end

// ---- Render Encoder Implementation (Verified GFX11 NGG Hardware Rasterization) ------------------

@implementation PhxMTLPluginRenderEncoder
- (instancetype)init {
    if ((self = [super init])) {
        [self invalidateEmittedState];
    }
    return self;
}
- (void)invalidateEmittedState {
    _rtStateEmitted = NO;
    _emittedPso = nil;
    _emittedScratchBytes = 0u;
    _vpDirty = YES;
    _scDirty = YES;
    _blendColDirty = YES;
    _cullDirty = YES;
    _dsDirty = YES;
    _vsArgsDirty = YES;
    _fsArgsDirty = YES;
    _lastIdxResetVal = 0u;
    _lastPrim = 0xFFFFFFFFu;
    _lastIdxType = 0xFFFFFFFFu;
    _lastInstCount = 0u;
    _lastVsArgVa = 0ull;
    _lastFsArgVa = 0ull;
    _lastVertexStart = 0u;
    _lastBaseInstance = 0u;
    _lastVsUserDataValid = NO;
    _lastFsUserDataValid = NO;
    _psoCtxValid = NO;
    _psoPsInputCntlMask = 0u;
}
- (id<MTLDevice>)device { return _cb ? _cb->_dev : nil; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)getType { return 0; }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    PhxMTLPluginRenderPipeline *next = static_cast<PhxMTLPluginRenderPipeline *>(pipelineState);
    const uint32_t prevColIn = _pso ? _pso->_psCompiled.colorInputMask : 0u;
    const uint32_t nextColIn = next ? next->_psCompiled.colorInputMask : 0u;
    if (nextColIn != 0u && nextColIn != prevColIn) _fsArgsDirty = YES;
    _pso = next;
    if (_pso) [_cb->_retainedObjects addObject:_pso];
}
- (void)setViewport:(MTLViewport)viewport { _viewport = viewport; _hasViewport = YES; _vpDirty = YES; }
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (count > 1) {
        static std::atomic<uint32_t> sMvLog{0};
        if (sMvLog.fetch_add(1) < 10u) os_log(OS_LOG_DEFAULT, "PhxMTL MULTI_VIEWPORT count=%lu", (unsigned long)count);
    }
    if (viewports && count > 0) [self setViewport:viewports[0]];
}
- (void)setScissorRect:(MTLScissorRect)rect { _scissor = rect; _hasScissor = YES; _scDirty = YES; }
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (count > 1) {
        static std::atomic<uint32_t> sMsLog{0};
        if (sMsLog.fetch_add(1) < 10u) os_log(OS_LOG_DEFAULT, "PhxMTL MULTI_SCISSOR count=%lu", (unsigned long)count);
    }
    if (scissorRects && count > 0) [self setScissorRect:scissorRects[0]];
}
- (void)setCullMode:(MTLCullMode)cullMode {
    const BOOL cf = (cullMode == MTLCullModeFront);
    const BOOL cb = (cullMode == MTLCullModeBack);
    if (cf != _cullFront || cb != _cullBack) { _cullFront = cf; _cullBack = cb; _cullDirty = YES; }
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    const BOOL ccw = (frontFacingWinding == MTLWindingCounterClockwise);
    if (ccw != _ccwFront) { _ccwFront = ccw; _cullDirty = YES; }
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { (void)fillMode; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    PhxMTLPluginDepthStencil *next = static_cast<PhxMTLPluginDepthStencil *>(depthStencilState);
    if (next != _depthStencil) { _depthStencil = next; _dsDirty = YES; }
    if (_depthStencil) [_cb->_retainedObjects addObject:_depthStencil];
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode { (void)depthClipMode; }
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp { (void)depthBias; (void)slopeScale; (void)clamp; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
    if (_blendColor[0] != r || _blendColor[1] != g || _blendColor[2] != b || _blendColor[3] != a) {
        _blendColor[0] = r; _blendColor[1] = g; _blendColor[2] = b; _blendColor[3] = a;
        _blendColDirty = YES;
    }
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    const uint8_t v = static_cast<uint8_t>(referenceValue & 0xFFu);
    if (_stencilRefFront != v || _stencilRefBack != v) {
        _stencilRefFront = v;
        _stencilRefBack  = v;
        _dsDirty = YES;
    }
}
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back {
    const uint8_t f = static_cast<uint8_t>(front & 0xFFu);
    const uint8_t b = static_cast<uint8_t>(back & 0xFFu);
    if (_stencilRefFront != f || _stencilRefBack != b) {
        _stencilRefFront = f;
        _stencilRefBack  = b;
        _dsDirty = YES;
    }
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset { (void)mode; (void)offset; }
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings { (void)count; (void)viewMappings; }
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (colorAttachmentIndex < 4u)
        _cbStagingStore[colorAttachmentIndex] = (storeAction != MTLStoreActionDontCare);
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex { (void)storeActionOptions; (void)colorAttachmentIndex; }
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < 32) {
        PhxMTLPluginTexture *pt = static_cast<PhxMTLPluginTexture *>(texture);
        if (_vsTex[index] != pt) _vsArgsDirty = YES;
        _vsTex[index] = pt;
        if (pt) {
            _vsTexMask |= (1u << index);
            [_cb->_retainedObjects addObject:pt];
            void *bk = (__bridge void *)(pt->_backing ? (id)pt->_backing : (id)pt);
            _cb->_touchedBackings.insert(bk);
        } else {
            _vsTexMask &= ~(1u << index);
        }
    }
}
- (void)setVertexTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setVertexTexture:textures[i] atIndex:range.location + i];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        PhxMTLPluginSampler *ps = static_cast<PhxMTLPluginSampler *>(sampler);
        if (_vsSamp[index] != ps) _vsArgsDirty = YES;
        _vsSamp[index] = ps;
        if (sampler) {
            _vsSampMask |= (1u << index);
            [_cb->_retainedObjects addObject:sampler];
        } else {
            _vsSampMask &= ~(1u << index);
        }
    }
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setVertexSamplerState:sampler atIndex:index];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setVertexSamplerStates:samplers withRange:range];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setFragmentSamplerState:sampler atIndex:index];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setFragmentSamplerStates:samplers withRange:range];
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atTextureIndex:(NSUInteger)index samplerState:(id<MTLSamplerState>)sampler atSamplerIndex:(NSUInteger)sidx {
    [self setFragmentTexture:texture atIndex:index];
    [self setFragmentSamplerState:sampler atIndex:sidx];
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= 32) return;
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>(buffer);
    const uint64_t newVa = b ? (b.gpuAddress + offset) : 0ull;
    if (_vsBufVa[index] != newVa) _vsArgsDirty = YES;
    _vsBufBase[index] = b ? b.gpuAddress : 0ull;
    _vsBufVa[index] = newVa;
    _vsBufSize[index] = b ? static_cast<uint32_t>(b.length > offset ? b.length - offset : 0) : 0u;
    if (b) { _vsBufMask |= (1u << index); [_cb->_retainedObjects addObject:b]; }
    else { _vsBufMask &= ~(1u << index); }
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32 && _vsBufBase[index]) {
        const uint64_t newVa = _vsBufBase[index] + offset;
        if (_vsBufVa[index] != newVa) { _vsBufVa[index] = newVa; _vsArgsDirty = YES; }
    }
}
- (void)setVertexBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 32 || !bytes || !length) return;
    void *cpu = nullptr;
    uint64_t va = [_cb allocScratchBytes:static_cast<uint32_t>(length) align:64 cpuOut:&cpu];
    if (cpu) std::memcpy(cpu, bytes, length);
    _vsBufBase[index] = va;
    _vsBufVa[index] = va;
    _vsBufSize[index] = static_cast<uint32_t>(length);
    if (va) _vsBufMask |= (1u << index);
    _vsArgsDirty = YES;
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= 32) return;
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>(buffer);
    const uint64_t newVa = b ? (b.gpuAddress + offset) : 0ull;
    if (_fsBufVa[index] != newVa) _fsArgsDirty = YES;
    _fsBufBase[index] = b ? b.gpuAddress : 0ull;
    _fsBufVa[index] = newVa;
    _fsBufSize[index] = b ? static_cast<uint32_t>(b.length > offset ? b.length - offset : 0) : 0u;
    if (b) { _fsBufMask |= (1u << index); [_cb->_retainedObjects addObject:b]; }
    else { _fsBufMask &= ~(1u << index); }
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32 && _fsBufBase[index]) {
        const uint64_t newVa = _fsBufBase[index] + offset;
        if (_fsBufVa[index] != newVa) { _fsBufVa[index] = newVa; _fsArgsDirty = YES; }
    }
}
- (void)setFragmentBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setFragmentBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 32 || !bytes || !length) return;
    void *cpu = nullptr;
    uint64_t va = [_cb allocScratchBytes:static_cast<uint32_t>(length) align:64 cpuOut:&cpu];
    if (cpu) std::memcpy(cpu, bytes, length);
    _fsBufBase[index] = va;
    _fsBufVa[index] = va;
    _fsBufSize[index] = static_cast<uint32_t>(length);
    if (va) _fsBufMask |= (1u << index);
    _fsArgsDirty = YES;
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < 32) {
        PhxMTLPluginTexture *pt = static_cast<PhxMTLPluginTexture *>(texture);
        if (_fsTex[index] != pt) _fsArgsDirty = YES;
        _fsTex[index] = pt;
        if (pt) {
            _fsTexMask |= (1u << index);
            [_cb->_retainedObjects addObject:pt];
            void *bk = (__bridge void *)(pt->_backing ? (id)pt->_backing : (id)pt);
            _cb->_touchedBackings.insert(bk);
        } else {
            _fsTexMask &= ~(1u << index);
        }
    }
}
- (void)setFragmentTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setFragmentTexture:textures[i] atIndex:range.location + i];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        PhxMTLPluginSampler *ps = static_cast<PhxMTLPluginSampler *>(sampler);
        if (_fsSamp[index] != ps) _fsArgsDirty = YES;
        _fsSamp[index] = ps;
        if (sampler) {
            _fsSampMask |= (1u << index);
            [_cb->_retainedObjects addObject:sampler];
        } else {
            _fsSampMask &= ~(1u << index);
        }
    }
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resource; (void)usage; (void)stages; }
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resources; (void)count; (void)usage; (void)stages; }
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages { (void)heap; (void)stages; }
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count stages:(MTLRenderStages)stages { (void)heaps; (void)count; (void)stages; }
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)scope; (void)after; (void)before;
    if (_preambleEmitted && _cb) {
        // L2-preserving GFX11 PWS render-target barrier (keeps 2 MiB GL2 cache hot!).
        uint32_t tmpBuf[64];
        struct ac_cmdbuf acCs{};
        acCs.buf = tmpBuf;
        acCs.max_dw = 64;
        const bool hasDb = (_depthTarget != nil || _stencilTarget != nil);
        const uint32_t ev = hasDb ? V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT : V_028A90_FLUSH_AND_INV_CB_DATA_TS;
        const uint32_t relGcr = S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_GLK_INV(1) | S_587_SEQ(V_587_SEQ_FORWARD);
        ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, ev, relGcr);
        ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, ev, V_581B_CP_ME, 0, 0u);
        for (unsigned i = 0; i < acCs.cdw; i++) [_cb emitDw:tmpBuf[i]];
    }
}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)resources; (void)count;
    [self memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:after beforeStages:before];
}
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
// MTLRenderCommandEncoderSPI
- (BOOL)isMemorylessRender { return NO; }
- (void)addSplitHandler:(void (^)(id, id))block { (void)block; }
- (void)setDepthClipModeSPI:(NSUInteger)mode { (void)mode; }
- (void)setLineWidth:(float)w { (void)w; }
- (void)setToolsDispatchBufferSPI:(uint64_t)addr atIndex:(NSUInteger)idx stages:(MTLRenderStages)st { (void)addr; (void)idx; (void)st; }
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)val { (void)mode; (void)val; }
- (void)useResidencySet:(id)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id *)residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (void)useResourceGroup:(id)group usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)group; (void)usage; (void)stages; }
- (void)setTriangleFrontFillMode:(MTLTriangleFillMode)f backFillMode:(MTLTriangleFillMode)b { (void)f; (void)b; }
- (void)setProvokingVertexMode:(NSUInteger)mode { (void)mode; }
- (void)setPrimitiveRestartEnabled:(BOOL)en { (void)en; }
- (void)setPrimitiveRestartEnabled:(BOOL)en index:(NSUInteger)idx { (void)en; (void)idx; }
- (void)setViewportTransformEnabled:(BOOL)en { (void)en; }
- (void)setPointSize:(float)sz { (void)sz; }
- (void)setAlphaTestReferenceValue:(float)v { (void)v; }
- (void)setDepthCleared {}
- (void)setStencilCleared {}
- (void)enableNullBufferBinds:(BOOL)en { (void)en; }
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx lodBias:(float)b atIndex:(NSUInteger)idx { (void)mn; (void)mx; (void)b; [self setFragmentSamplerState:s atIndex:idx]; }
- (void)setVertexSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx lodBias:(float)b atIndex:(NSUInteger)idx { (void)mn; (void)mx; (void)b; [self setVertexSamplerState:s atIndex:idx]; }
- (void)setObjectBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { (void)b; (void)o; (void)i; }
- (void)setObjectBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { (void)o; (void)i; }
- (void)setObjectBuffers:(const id<MTLBuffer> *)b offsets:(const NSUInteger *)o withRange:(NSRange)r { (void)b; (void)o; (void)r; }
- (void)setObjectBytes:(const void *)b length:(NSUInteger)l atIndex:(NSUInteger)i { (void)b; (void)l; (void)i; }
- (void)setObjectTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { (void)t; (void)i; }
- (void)setObjectTextures:(const id<MTLTexture> *)t withRange:(NSRange)r { (void)t; (void)r; }
- (void)setObjectSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { (void)s; (void)i; }
- (void)setObjectSamplerStates:(const id<MTLSamplerState> *)s withRange:(NSRange)r { (void)s; (void)r; }
- (void)setObjectSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx atIndex:(NSUInteger)i { (void)s; (void)mn; (void)mx; (void)i; }
- (void)setObjectSamplerStates:(const id<MTLSamplerState> *)s lodMinClamps:(const float *)mn lodMaxClamps:(const float *)mx withRange:(NSRange)r { (void)s; (void)mn; (void)mx; (void)r; }
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i { (void)l; (void)i; }
- (void)setObjectVisibleFunctionTable:(id)t atBufferIndex:(NSUInteger)i { (void)t; (void)i; }
- (void)setObjectVisibleFunctionTables:(const id *)t withBufferRange:(NSRange)r { (void)t; (void)r; }
- (void)setMeshBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { (void)b; (void)o; (void)i; }
- (void)setMeshBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { (void)o; (void)i; }
- (void)setMeshBuffers:(const id<MTLBuffer> *)b offsets:(const NSUInteger *)o withRange:(NSRange)r { (void)b; (void)o; (void)r; }
- (void)setMeshBytes:(const void *)b length:(NSUInteger)l atIndex:(NSUInteger)i { (void)b; (void)l; (void)i; }
- (void)setMeshTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { (void)t; (void)i; }
- (void)setMeshTextures:(const id<MTLTexture> *)t withRange:(NSRange)r { (void)t; (void)r; }
- (void)setMeshSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { (void)s; (void)i; }
- (void)setMeshSamplerStates:(const id<MTLSamplerState> *)s withRange:(NSRange)r { (void)s; (void)r; }
- (void)setMeshSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx atIndex:(NSUInteger)i { (void)s; (void)mn; (void)mx; (void)i; }
- (void)setMeshSamplerStates:(const id<MTLSamplerState> *)s lodMinClamps:(const float *)mn lodMaxClamps:(const float *)mx withRange:(NSRange)r { (void)s; (void)mn; (void)mx; (void)r; }
- (void)setMeshVisibleFunctionTable:(id)t atBufferIndex:(NSUInteger)i { (void)t; (void)i; }
- (void)setMeshVisibleFunctionTables:(const id *)t withBufferRange:(NSRange)r { (void)t; (void)r; }
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m { (void)g; (void)o; (void)m; }
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)off threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m { (void)b; (void)off; (void)o; (void)m; }
- (void)drawMeshThreads:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m { (void)g; (void)o; (void)m; }

- (void)emitDrawWithPrimitive:(MTLPrimitiveType)primType
                  vertexStart:(NSUInteger)vertexStart
                  vertexCount:(NSUInteger)vertexCount
                instanceCount:(NSUInteger)instanceCount
                 baseInstance:(NSUInteger)baseInstance
                  indexBuffer:(PhxMTLPluginBuffer *)indexBuf
                  indexOffset:(NSUInteger)indexOffset
                    indexType:(MTLIndexType)indexType {
    if (!_pso || !_pso->_vsCodeBo || !_pso->_psCodeBo) return;
    PhxMTLPluginTexture *primaryRt = _colorTarget[0] ?: (_colorTarget[1] ?: (_colorTarget[2] ?: _colorTarget[3]));
    if (!primaryRt && !_depthTarget && !_stencilTarget) return;
    if (vertexCount == 0 || instanceCount == 0 || _pso->_vsCompiled.code.empty() || _pso->_psCompiled.code.empty()) return;
    if (primType != MTLPrimitiveTypePoint &&
        primType != MTLPrimitiveTypeLine &&
        primType != MTLPrimitiveTypeLineStrip &&
        primType != MTLPrimitiveTypeTriangle &&
        primType != MTLPrimitiveTypeTriangleStrip) return;
    if (indexBuf) {
        const uint32_t idxBytesChk = (indexType == MTLIndexTypeUInt32) ? 4u : 2u;
        if (indexBuf.gpuAddress == 0 || indexOffset >= indexBuf.length || (indexOffset & (idxBytesChk - 1u)) != 0)
            return;
        [_cb->_retainedObjects addObject:indexBuf];
    }

    // Prevent PM4 IB overflow mid-packet by starting a fresh IB chunk when < 1024 dwords remain
    if (!_cb->_activeIbBo || !_cb->_hasActivePass || _cb->_activeRing != PHX_RING_GFX ||
        (_cb->_ibBaseDw + _cb->_ibDwords + 1024u) * 4u > _cb->_activeIbBo->_length) {
        if (_cb->_hasActivePass) [_cb finishActivePass];
        [_cb beginPassForRing:PHX_RING_GFX];
        _preambleEmitted = NO;
        [self invalidateEmittedState];
    }

    const auto &vs = _pso->_vsCompiled;
    const auto &ps = _pso->_psCompiled;
    // Strict GFX11 NGG + PS hardware safety invariants (prevents PA/SPI/CB hangs on incomplete shaders):
    static std::atomic<uint32_t> sSkipLog{0};
    if (!vs.hasPosExport || !ps.hasColorExport || ps.numParamInputs > vs.numParamExports) {
        if (sSkipLog.fetch_add(1) < 30u) {
            os_log(OS_LOG_DEFAULT, "PhxMTL SKIP_DRAW vs=%{public}s(pos=%d,out=%u) ps=%{public}s(col=%d,in=%u)",
                   vs.entryName.c_str(), vs.hasPosExport ? 1 : 0, vs.numParamExports,
                   ps.entryName.c_str(), ps.hasColorExport ? 1 : 0, ps.numParamInputs);
        }
        return;
    }
    if (!_pso->_isaExportsValid) {
        if (sSkipLog.fetch_add(1) < 30u) {
            os_log(OS_LOG_DEFAULT, "PhxMTL SKIP_DRAW_EXP vs=%{public}s ps=%{public}s",
                   vs.entryName.c_str(), ps.entryName.c_str());
        }
        return;
    }

    uint32_t W = 0, H = 0;
    for (uint32_t m = 0; m < 4u; m++) {
        if (_colorTarget[m]) {
            W = _rtWidth[m] ?: static_cast<uint32_t>(_colorTarget[m]->_width);
            H = _rtHeight[m] ?: static_cast<uint32_t>(_colorTarget[m]->_height);
            break;
        }
    }
    if (W == 0 && _depthTarget)   { W = static_cast<uint32_t>(_depthTarget->_width);   H = static_cast<uint32_t>(_depthTarget->_height); }
    if (W == 0 && _stencilTarget) { W = static_cast<uint32_t>(_stencilTarget->_width); H = static_cast<uint32_t>(_stencilTarget->_height); }
    if (W == 0 || H == 0 || W > 16384 || H > 16384) return;

    // Build VS + PS argument tables BEFORE taking the IB write pointer (alignedImgDescForTexture: may
    // flush the active pass if a deferred STAGE_UPLOAD_TEX is required for a previously-written texture).
    PhxMTLPluginDevice *dev = _cb->_dev;
    if (!dev->_dummyReady.load(std::memory_order_acquire))
        [dev ensureDummyZeroBo];

    static std::atomic<uint32_t> sDrawLogCount{0};
    if (sDrawLogCount.fetch_add(1) < 8u) {
        os_log(OS_LOG_DEFAULT, "PhxMTL DRAW vs=%{public}s(out=%u) ps=%{public}s(in=%u,ena=0x%x,colM=0x%x) vcnt=%lu idx=%d prim=%lu pf=%lu %ux%u",
               vs.entryName.c_str(), vs.numParamExports,
               ps.entryName.c_str(), ps.numParamInputs, ps.spiPsInputEna, ps.colorOutputMask,
               (unsigned long)vertexCount, indexBuf ? 1 : 0, (unsigned long)primType,
               primaryRt ? (unsigned long)primaryRt->_pixelFormat : 0ul, W, H);
    }

    uint64_t vsArgVa = _lastVsArgVa;
    if (_vsArgsDirty || !vsArgVa) {
        void *vsArgCpu = nullptr;
        vsArgVa = [_cb allocScratchBytes:1536 align:256 cpuOut:&vsArgCpu];
        if (!vsArgCpu) return;
        uint32_t *vdw = static_cast<uint32_t *>(vsArgCpu);
        std::memcpy(vdw, dev->_dummyArgTemplate, 1536);
        for (uint32_t bm = _vsBufMask; bm; bm &= bm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            const uint64_t bva = _vsBufVa[i];
            if (bva) {
                vdw[i * 2 + 0] = static_cast<uint32_t>(bva);
                vdw[i * 2 + 1] = static_cast<uint32_t>(bva >> 32);
            }
        }
        for (uint32_t tm = _vsTexMask; tm; tm &= tm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(tm));
            PhxMTLPluginTexture *vt = _vsTex[i];
            if (vt && [vt baseGpuVa] && vt->_imgDesc[3] != 0) {
                if (const uint32_t *desc = [_cb alignedImgDescForTexture:vt writable:NO])
                    std::memcpy(vdw + 64u + i * 8u, desc, 32);
            }
        }
        for (uint32_t sm = _vsSampMask; sm; sm &= sm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(sm));
            if (_vsSamp[i]) std::memcpy(vdw + 320u + i * 4u, _vsSamp[i]->_sampDesc, 16);
        }
        _lastVsArgVa = vsArgVa;
        _vsArgsDirty = NO;
        _lastVsUserDataValid = NO;
    }

    uint64_t fsArgVa = _lastFsArgVa;
    if (_fsArgsDirty || !fsArgVa) {
        void *fsArgCpu = nullptr;
        fsArgVa = [_cb allocScratchBytes:1664 align:256 cpuOut:&fsArgCpu];
        if (!fsArgCpu) return;
        uint32_t *fdw = static_cast<uint32_t *>(fsArgCpu);
        std::memcpy(fdw, dev->_dummyArgTemplate, 1664);
        for (uint32_t bm = _fsBufMask; bm; bm &= bm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            const uint64_t bva = _fsBufVa[i];
            if (bva) {
                fdw[i * 2 + 0] = static_cast<uint32_t>(bva);
                fdw[i * 2 + 1] = static_cast<uint32_t>(bva >> 32);
            }
        }
        for (uint32_t tm = _fsTexMask; tm; tm &= tm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(tm));
            PhxMTLPluginTexture *ft = _fsTex[i];
            if (ft && [ft baseGpuVa] && ft->_imgDesc[3] != 0) {
                bool usedActiveRtStage = false;
                for (uint32_t m = 0; m < 4u; m++) {
                    if (_colorTarget[m] && _cbStagingBo[m] && _rtLevel[m] == 0 && _rtSlice[m] == 0 &&
                        ft->_mipmapLevelCount <= 1 &&
                        (ft == _colorTarget[m] ||
                         ([ft baseGpuVa] == [_colorTarget[m] baseGpuVa] &&
                          ft->_width == _colorTarget[m]->_width &&
                          ft->_height == _colorTarget[m]->_height))) {
                        uint32_t stgDesc[8];
                        const uint32_t mW = _rtWidth[m] ?: static_cast<uint32_t>(_colorTarget[m]->_width);
                        const uint32_t mH = _rtHeight[m] ?: static_cast<uint32_t>(_colorTarget[m]->_height);
                        phxFillLinearImgDesc(stgDesc, _cbStagingBo[m].gpuAddress, mW, mH,
                                             _cbStagingPitchPx[m], ft->_fmtInfo);
                        std::memcpy(fdw + 64u + i * 8u, stgDesc, 32);
                        usedActiveRtStage = true;
                        break;
                    }
                }
                if (!usedActiveRtStage) {
                    if (const uint32_t *desc = [_cb alignedImgDescForTexture:ft writable:NO])
                        std::memcpy(fdw + 64u + i * 8u, desc, 32);
                }
            }
        }
        for (uint32_t sm = _fsSampMask; sm; sm &= sm - 1u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(sm));
            if (_fsSamp[i]) std::memcpy(fdw + 320u + i * 4u, _fsSamp[i]->_sampDesc, 16);
        }
        // Bind dedicated [[color(0..3)]] framebuffer fetch descriptors at byte offset 1536..1663 (fdw[384..415])
        if (ps.colorInputMask != 0u) {
            for (uint32_t m = 0; m < 4u; m++) {
                if (_colorTarget[m]) {
                    const uint32_t mW = _rtWidth[m] ?: static_cast<uint32_t>(_colorTarget[m]->_width);
                    const uint32_t mH = _rtHeight[m] ?: static_cast<uint32_t>(_colorTarget[m]->_height);
                    const uint32_t mPitch = _cbStagingBo[m] ? _cbStagingPitchPx[m]
                                                            : (_rtPitchPx[m] ?: static_cast<uint32_t>(_colorTarget[m]->_pitchPixels));
                    const uint64_t mVa = _cbStagingBo[m] ? _cbStagingBo[m].gpuAddress
                                                         : (_rtGpuVa[m] ?: [_colorTarget[m] baseGpuVa]);
                    if (mVa != 0 && mW > 0 && mH > 0) {
                        uint32_t fbDesc[8];
                        phxFillLinearImgDesc(fbDesc, mVa, mW, mH, mPitch, _colorTarget[m]->_fmtInfo);
                        std::memcpy(fdw + 384u + m * 8u, fbDesc, 32);
                    }
                }
            }
        }
        _lastFsArgVa = fsArgVa;
        _fsArgsDirty = NO;
        _lastFsUserDataValid = NO;
    }

    // Re-verify active GFX pass in case alignedImgDescForTexture: flushed before a deferred CPU upload
    if (!_cb->_hasActivePass || _cb->_activeRing != PHX_RING_GFX || !_cb->_activeIbBo ||
        (_cb->_ibBaseDw + _cb->_ibDwords + 1024u) * 4u > _cb->_activeIbBo->_length) {
        if (_cb->_hasActivePass) [_cb finishActivePass];
        [_cb beginPassForRing:PHX_RING_GFX];
        _preambleEmitted = NO;
        _rtStateEmitted = NO;
        _emittedPso = nil;
        _emittedScratchBytes = 0u;
        _vpDirty = YES;
        _scDirty = YES;
        _blendColDirty = YES;
        _cullDirty = YES;
        _dsDirty = YES;
        _lastIdxResetVal = 0u;
        _lastPrim = 0xFFFFFFFFu;
        _lastIdxType = 0xFFFFFFFFu;
        _lastInstCount = 0u;
        _lastVsUserDataValid = NO;
        _lastFsUserDataValid = NO;
        _psoCtxValid = NO;
        _psoPsInputCntlMask = 0u;
    } else if (_cb->_ibGfxPreambleDone && !_preambleEmitted) {
        _preambleEmitted = YES;
        _lastGsOutPrim = _cb->_ibLastGsOutPrim;
    }
    if (!_cb->_activeIbBo || !_cb->_activeIbBo->_cpuPtr) return;

    uint32_t *ibBase = static_cast<uint32_t *>(_cb->_activeIbBo->_cpuPtr) + _cb->_ibBaseDw;
    uint32_t *ib = ibBase + _cb->_ibDwords;
    auto emitDw = [&](uint32_t v) __attribute__((always_inline)) { *ib++ = v; };

    // GFX11 Same-Target Read-After-Write Hazard Barrier across all bound MRTs:
    if (_preambleEmitted && _cb->_passDrawCount > 0) {
        bool readsColorTarget = false;
        if (_fsTexMask != 0u) {
            for (uint32_t m = 0; m < 4u && !readsColorTarget; m++) {
                if (!_colorTarget[m]) continue;
                const uint64_t cbVaM = _cbStagingBo[m] ? _cbStagingBo[m].gpuAddress : (_rtGpuVa[m] ?: [_colorTarget[m] baseGpuVa]);
                const uint64_t rtBackingVa = _colorTarget[m]->_backing ? _colorTarget[m]->_backing.gpuAddress : 0ull;
                const uint32_t rtIosId = _colorTarget[m]->_iosurface ? IOSurfaceGetID(_colorTarget[m]->_iosurface) : 0u;
                const void *rtCpuBase = [_colorTarget[m] baseCpuPtr];
                uint32_t tm = _fsTexMask;
                while (tm) {
                    const uint32_t i = static_cast<uint32_t>(__builtin_ctz(tm));
                    tm &= tm - 1u;
                    PhxMTLPluginTexture *ft = _fsTex[i];
                    if (!ft) continue;
                    const uint32_t tIosId = ft->_iosurface ? IOSurfaceGetID(ft->_iosurface) : 0u;
                    const bool exactMatch = (ft == _colorTarget[m] ||
                                             ([ft baseGpuVa] == cbVaM) ||
                                             (rtBackingVa && ft->_backing && ft->_backing.gpuAddress == rtBackingVa));
                    const bool aliasMatch = !exactMatch && ((rtIosId != 0u && tIosId == rtIosId) ||
                                                            (rtCpuBase != nullptr && [ft baseCpuPtr] == rtCpuBase));
                    if (exactMatch || aliasMatch) {
                        readsColorTarget = true;
                        break;
                    }
                }
            }
        }
        if (readsColorTarget || ps.colorInputMask != 0u) {
            // Official Mesa GFX11 L2-preserving CB->TCP PWS barrier (ac_barrier.c):
            // Flush CB color cache into unified 2 MiB GL2 and invalidate L1/L0 texture caches
            // WITHOUT evicting GL2 to LPDDR5X (prevents 100+ full L2 flushes/frame in Liquid Glass!).
            uint32_t tmpBuf[64];
            struct ac_cmdbuf acCs{};
            acCs.buf = tmpBuf;
            acCs.max_dw = 64;
            const uint32_t relGcr = S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_SEQ(V_587_SEQ_FORWARD);
            ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_FLUSH_AND_INV_CB_DATA_TS, relGcr);
            ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_FLUSH_AND_INV_CB_DATA_TS, V_581B_CP_ME, 0, 0u);
            for (unsigned i = 0; i < acCs.cdw; i++) emitDw(tmpBuf[i]);
        }
    }

    auto emitCtx = [&](uint32_t reg, uint32_t val) __attribute__((always_inline)) {
        *ib++ = pkt3Raw(PKT3_SET_CONTEXT_REG, 1);
        *ib++ = (reg - SI_CONTEXT_REG_OFFSET) >> 2;
        *ib++ = val;
    };
    auto emitCtx2 = [&](uint32_t reg, uint32_t v0, uint32_t v1) __attribute__((always_inline)) {
        *ib++ = pkt3Raw(PKT3_SET_CONTEXT_REG, 2);
        *ib++ = (reg - SI_CONTEXT_REG_OFFSET) >> 2;
        *ib++ = v0;
        *ib++ = v1;
    };
    auto emitSh = [&](uint32_t reg, uint32_t val) __attribute__((always_inline)) {
        *ib++ = pkt3Raw(PKT3_SET_SH_REG, 1);
        *ib++ = (reg - SI_SH_REG_OFFSET) >> 2;
        *ib++ = val;
    };
    auto emitSh2 = [&](uint32_t reg, uint32_t v0, uint32_t v1) __attribute__((always_inline)) {
        *ib++ = pkt3Raw(PKT3_SET_SH_REG, 2);
        *ib++ = (reg - SI_SH_REG_OFFSET) >> 2;
        *ib++ = v0;
        *ib++ = v1;
    };
    auto emitUcfg = [&](uint32_t reg, uint32_t val) __attribute__((always_inline)) {
        *ib++ = pkt3Raw(PKT3_SET_UCONFIG_REG, 1);
        *ib++ = (reg - CIK_UCONFIG_REG_OFFSET) >> 2;
        *ib++ = val;
    };
    auto f2u = [](float f) __attribute__((always_inline)) { uint32_t u; std::memcpy(&u, &f, 4); return u; };

    if (!_preambleEmitted) {
        _preambleEmitted = YES;
        // Ensure VMID-local 2 MiB GFX11 SPI attribute ring BO (768 KiB Phoenix ring size, 64 KiB aligned!)
        if (!dev->_attrRingBo) {
            std::lock_guard<std::mutex> lk(dev->_isaCacheMutex);
            if (!dev->_attrRingBo)
                dev->_attrRingBo = static_cast<PhxMTLPluginBuffer *>([dev newBufferWithLength:(2u * 1024u * 1024u) options:MTLResourceStorageModeShared]);
        }
        const uint64_t attrRingVa = dev->_attrRingBo ? ((dev->_attrRingBo.gpuAddress + 65535ull) & ~65535ull) : 0ull;

        struct radeon_info rinfo{};
        rinfo.gfx_level = GFX11;
        rinfo.family = CHIP_PHOENIX;
        rinfo.num_se = 1;
        rinfo.max_se = 1;
        rinfo.max_sa_per_se = 2;
        rinfo.num_cu = 12;
        rinfo.min_good_cu_per_sa = 6;
        rinfo.max_good_cu_per_sa = 6;
        rinfo.cu_mask[0][0] = 0x3Fu;
        rinfo.cu_mask[0][1] = 0x3Fu;
        rinfo.num_rb = 4;
        rinfo.max_render_backends = 4;
        rinfo.pbb_max_alloc_count = 16;
        rinfo.pc_lines = 1024;
        rinfo.gb_addr_config = 0x00000242u;
        rinfo.has_clear_state = false;
        rinfo.has_set_context_pairs_packed = false;
        rinfo.compiler_info.gfx_level = GFX11;
        rinfo.attribute_ring_size_per_se = 768u * 1024u;
        rinfo.address32_hi = static_cast<uint32_t>(attrRingVa >> 32);

        // GFX11 requires PKT3_CONTEXT_CONTROL before any context/preamble writes!
        emitDw(pkt3Raw(PKT3_CONTEXT_CONTROL, 1));
        emitDw(S_281_UPDATE_LOAD_ENABLES(1));
        emitDw(S_282_UPDATE_SHADOW_ENABLES(1));
        if (dev->_gfxPreamble.empty()) {
            std::lock_guard<std::mutex> lk(dev->_isaCacheMutex);
            if (dev->_gfxPreamble.empty()) {
                struct ac_pm4_state *pm4 = ac_pm4_create_sized(&rinfo, false, 512, false);
                if (pm4) {
                    struct ac_preamble_state pstate{};
                    ac_init_graphics_preamble_state(&pstate, pm4);
                    ac_pm4_finalize(pm4);
                    dev->_gfxPreamble.assign(pm4->pm4, pm4->pm4 + pm4->ndw);
                    ac_pm4_free_state(pm4);
                }
            }
        }
        const size_t preN = dev->_gfxPreamble.size();
        if (preN) {
            std::memcpy(ib, dev->_gfxPreamble.data(), preN * sizeof(uint32_t));
            ib += preN;
        }

        emitCtx(R_028000_DB_RENDER_CONTROL,
                S_028000_DEPTH_COMPRESS_DISABLE(1) | S_028000_STENCIL_COMPRESS_DISABLE(1));
        emitCtx(R_028ABC_DB_HTILE_SURFACE, 0u);
        emitCtx(R_028014_DB_HTILE_DATA_BASE, 0u);
        emitCtx(R_028078_DB_HTILE_DATA_BASE_HI, 0u);
        emitCtx(R_028804_DB_EQAA, 0x00130000u);
        emitCtx(R_02800C_DB_RENDER_OVERRIDE, 0x00010000u);
        emitCtx(R_028010_DB_RENDER_OVERRIDE2, 0x08000000u);
        emitCtx(R_028B70_DB_ALPHA_TO_MASK, 0x00018700u);
        emitCtx(R_028710_SPI_SHADER_Z_FORMAT, 0u);
        emitCtx(R_028408_VGT_INDX_OFFSET, 0u);
        emitCtx(R_028230_PA_SC_EDGERULE, 0xAAAAAAAAu);
        emitCtx(R_028838_PA_CL_NGG_CNTL, S_028838_INDEX_BUF_EDGE_FLAG_ENA(0) | S_028838_VERTEX_REUSE_DEPTH(30));
        emitCtx(R_028BE4_PA_SU_VTX_CNTL, S_028BE4_PIX_CENTER(1) | S_028BE4_ROUND_MODE(V_028BE4_X_ROUND_TO_EVEN) |
                                         S_028BE4_QUANT_MODE(V_028BE4_X_16_8_FIXED_POINT_1_256TH));
        emitCtx(R_028BE8_PA_CL_GB_VERT_CLIP_ADJ, f2u(1.0f));
        emitCtx(R_028BEC_PA_CL_GB_VERT_DISC_ADJ, f2u(1.0f));
        emitCtx(R_028BF0_PA_CL_GB_HORZ_CLIP_ADJ, f2u(1.0f));
        emitCtx(R_028BF4_PA_CL_GB_HORZ_DISC_ADJ, f2u(1.0f));
        emitCtx2(R_028240_PA_SC_GENERIC_SCISSOR_TL, S_028240_WINDOW_OFFSET_DISABLE(1),
                 S_028244_BR_X(16384u) | S_028244_BR_Y(16384u));
        emitCtx(R_028200_PA_SC_WINDOW_OFFSET, 0u);
        emitCtx(R_02820C_PA_SC_CLIPRECT_RULE, 0x0000FFFFu);
        emitCtx(R_028234_PA_SU_HARDWARE_SCREEN_OFFSET, 0u);
        emitCtx(R_028818_PA_CL_VTE_CNTL, S_028818_VPORT_X_SCALE_ENA(1) | S_028818_VPORT_X_OFFSET_ENA(1) |
                                         S_028818_VPORT_Y_SCALE_ENA(1) | S_028818_VPORT_Y_OFFSET_ENA(1) |
                                         S_028818_VPORT_Z_SCALE_ENA(1) | S_028818_VPORT_Z_OFFSET_ENA(1) |
                                         S_028818_VTX_W0_FMT(1));
        emitCtx(R_028810_PA_CL_CLIP_CNTL, S_028810_DX_CLIP_SPACE_DEF(1) | S_028810_DX_RASTERIZATION_KILL(0) |
                                          S_028810_DX_LINEAR_ATTR_CLIP_ENA(1));
        emitCtx(R_028A00_PA_SU_POINT_SIZE, 0x00080008u);
        emitCtx(R_028BDC_PA_SC_LINE_CNTL, 0u);
        emitCtx(R_028BE0_PA_SC_AA_CONFIG, 0u);
        emitCtx2(R_028C38_PA_SC_AA_MASK_X0Y0_X1Y0, 0xFFFFFFFFu, 0xFFFFFFFFu);
        emitCtx(R_028A48_PA_SC_MODE_CNTL_0, 0x00000022u);
        emitCtx(R_028A4C_PA_SC_MODE_CNTL_1, 0x760201BCu);
        emitCtx(R_028A84_VGT_PRIMITIVEID_EN, 0u);
        emitCtx(R_028B90_VGT_GS_INSTANCE_CNT, S_028B90_CNT(1));
        emitCtx2(R_028708_SPI_SHADER_IDX_FORMAT, S_028708_IDX0_EXPORT_FORMAT(V_028708_SPI_SHADER_1COMP),
                                                 S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP));
        emitCtx(R_02881C_PA_CL_VS_OUT_CNTL, 0u);
        emitCtx(R_0287FC_GE_MAX_OUTPUT_PER_SUBGROUP, S_0287FC_MAX_VERTS_PER_SUBGROUP(128));
        emitCtx(R_028B4C_GE_NGG_SUBGRP_CNTL, S_028B4C_PRIM_AMP_FACTOR(1));
        emitCtx(R_028B54_VGT_SHADER_STAGES_EN, S_028B54_ES_EN(V_028B54_ES_STAGE_REAL) |
                                               S_028B54_PRIMGEN_EN(1) | S_028B54_PRIMGEN_PASSTHRU_EN(1) |
                                               S_028B54_GS_W32_EN(1) | S_028B54_MAX_PRIMGRP_IN_WAVE(2));
        emitCtx(R_0286E0_SPI_BARYC_CNTL, 0u);
        // Disable GFX11 PBB (Primitive Batch Binning) using exact Mesa RADV radv_get_disabled_binning_state.
        emitCtx(R_028C44_PA_SC_BINNER_CNTL_0,
                S_028C44_BINNING_MODE(V_028C44_BINNING_DISABLED) |
                S_028C44_BIN_SIZE_X(0) | S_028C44_BIN_SIZE_Y(0) |
                S_028C44_BIN_SIZE_X_EXTEND(2) | S_028C44_BIN_SIZE_Y_EXTEND(2) |
                S_028C44_DISABLE_START_OF_PRIM(1) | S_028C44_FLUSH_ON_BINNING_TRANSITION(1));
        emitCtx(R_028C4C_PA_SC_CONSERVATIVE_RASTERIZATION_CNTL, 0x00100000u);
        emitCtx(R_028424_CB_FDCC_CONTROL, S_028424_DISABLE_CONSTANT_ENCODE_SINGLE(1));
        emitCtx(R_0286D4_SPI_INTERP_CONTROL_0, S_0286D4_FLAT_SHADE_ENA(1) | S_0286D4_PNT_SPRITE_ENA(1));
        emitCtx(R_028830_PA_SU_SMALL_PRIM_FILTER_CNTL, S_028830_SMALL_PRIM_FILTER_ENABLE(1) |
                                                       S_028830_SC_1XMSAA_COMPATIBLE_DISABLE(1));
        emitCtx(R_028A98_VGT_DRAW_PAYLOAD_CNTL, 0u);
        emitCtx(R_028848_PA_CL_VRS_CNTL, 0u);
        emitCtx(R_0283D0_PA_SC_VRS_OVERRIDE_CNTL, 0u);
        emitCtx(R_028BD4_PA_SC_CENTROID_PRIORITY_0, 0u);
        emitCtx(R_028BD8_PA_SC_CENTROID_PRIORITY_1, 0u);
        emitCtx(R_028BF8_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, 0u);
        emitCtx(R_028C08_PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0, 0u);
        emitCtx(R_028C18_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0, 0u);
        emitCtx(R_028C28_PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0, 0u);

        // 2. Bind VMID-local GFX11 GE/SPI attribute ring guarded by PWS EOP (64 KiB aligned!)
        if (attrRingVa) {
            const uint64_t alignPad = attrRingVa - dev->_attrRingBo.gpuAddress;
            const uint64_t descOff  = 0x180000ull;
            uint32_t *descCpu = reinterpret_cast<uint32_t *>(
                static_cast<uint8_t *>(dev->_attrRingBo.contents) + alignPad + descOff);
            ac_build_attr_ring_descriptor(GFX11, false, attrRingVa, 768u * 1024u, 0, descCpu);
            const uint64_t ringDescVa = attrRingVa + descOff;

            uint32_t tmpBuf[64];
            struct ac_cmdbuf acCs{};
            acCs.buf = tmpBuf;
            acCs.max_dw = 64;
            const uint32_t relGcr = S_587_GL2_INV(1) | S_587_GL1_INV(1) | S_587_GLV_INV(1) |
                                    S_587_GLK_INV(1) | S_587_SEQ(V_587_SEQ_FORWARD);
            const uint32_t acqGcr = S_587_GLI_INV(V_587_GLI_ALL);
            ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT, relGcr);
            ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT, V_581B_CP_ME, 0, acqGcr);
            ac_emit_cp_gfx11_ge_rings(&acCs, &rinfo, attrRingVa, false);
            for (unsigned i = 0; i < acCs.cdw; i++) emitDw(tmpBuf[i]);
            emitSh2(R_00B220_SPI_SHADER_PGM_LO_GS, static_cast<uint32_t>(ringDescVa), static_cast<uint32_t>(ringDescVa >> 32));
        }

        emitSh(R_00B21C_SPI_SHADER_PGM_RSRC3_GS, S_00B21C_CU_EN(0x3Du) | S_00B21C_WAVE_LIMIT(0x3Fu));
        emitUcfg(R_03096C_GE_CNTL, S_03096C_PRIMS_PER_SUBGRP(128) | S_03096C_VERTS_PER_SUBGRP(128) |
                                   S_03096C_PRIM_GRP_SIZE_GFX11(252));
        emitUcfg(R_030980_GE_PC_ALLOC, S_030980_OVERSUB_EN(1u) | S_030980_NUM_PC_LINES(15u));
        emitUcfg(R_03098C_GE_VRS_RATE, 0u);
        emitUcfg(R_030998_VGT_GS_OUT_PRIM_TYPE, V_028A6C_TRISTRIP);
        _lastGsOutPrim = V_028A6C_TRISTRIP;
        _cb->_ibLastGsOutPrim = V_028A6C_TRISTRIP;
        _cb->_ibGfxPreambleDone = YES;
        emitUcfg(R_03092C_GE_MULTI_PRIM_IB_RESET_EN, S_03092C_RESET_EN(1) | S_03092C_DISABLE_FOR_AUTO_INDEX(1));
        emitCtx(R_028A08_PA_SU_LINE_CNTL, S_028A08_WIDTH(8u));
        // Disable unused MRT slots 4..7 once per IB
        for (uint32_t m = 4u; m < 8u; m++) {
            emitCtx(R_028C70_CB_COLOR0_INFO + m * 0x3Cu, 0u);
            emitCtx(R_028760_SX_MRT0_BLEND_OPT + m * 4u,
                    S_028760_COLOR_COMB_FCN(V_028760_OPT_COMB_BLEND_DISABLED) |
                    S_028760_ALPHA_COMB_FCN(V_028760_OPT_COMB_BLEND_DISABLED));
            emitCtx(R_028780_CB_BLEND0_CONTROL + m * 4u, 0u);
        }
    }

    // 3. Per-Render-Pass Target & Depth/Stencil Surface State (emitted ONCE per encoder / IB!)
    const bool hasZ = (_depthTarget != nil && _depthTarget->_dbZAlignedVa != 0);
    const bool hasS = (_stencilTarget != nil && _stencilTarget->_dbStAlignedVa != 0);
    if (!_rtStateEmitted) {
        for (uint32_t m = 0; m < 4u; m++) {
            _rtValid[m] = NO;
            _rtCbInfoBase[m] = 0u;
            _rtCbAttrib[m] = 0u;
            if (_colorTarget[m]) {
                const PhxFormatInfo &fi = _colorTarget[m]->_fmtInfo;
                const uint32_t mW = _rtWidth[m] ?: static_cast<uint32_t>(_colorTarget[m]->_width);
                const uint32_t mH = _rtHeight[m] ?: static_cast<uint32_t>(_colorTarget[m]->_height);
                const uint32_t pitch = _cbStagingBo[m] ? _cbStagingPitchPx[m]
                                                       : (_rtPitchPx[m] ?: static_cast<uint32_t>(_colorTarget[m]->_pitchPixels));
                const uint64_t cbVa  = _cbStagingBo[m] ? _cbStagingBo[m].gpuAddress
                                                       : (_rtGpuVa[m] ?: [_colorTarget[m] baseGpuVa]);
                if (mW > 0 && mH > 0 && pitch >= mW && fi.cbFormat != 0 && cbVa != 0 &&
                    (cbVa & 0xFFu) == 0 && ((pitch * fi.bytesPerPixel) & 0xFFu) == 0) {
                    const bool isNormOrSrgb = (fi.cbNumberType == V_028C70_NUMBER_UNORM ||
                                               fi.cbNumberType == V_028C70_NUMBER_SNORM ||
                                               fi.cbNumberType == V_028C70_NUMBER_SRGB);
                    const uint32_t cbInfoBase = S_028C70_FORMAT_GFX11(fi.cbFormat) |
                                                S_028C70_NUMBER_TYPE(fi.cbNumberType) |
                                                S_028C70_COMP_SWAP(fi.cbCompSwap) |
                                                S_028C70_BLEND_CLAMP(isNormOrSrgb ? 1u : 0u) |
                                                S_028C70_ROUND_MODE(isNormOrSrgb ? 0u : 1u) |
                                                S_028C70_SIMPLE_FLOAT(1);
                    const uint32_t cbAttrib = S_028C74_NUM_FRAGMENTS_GFX11(0);
                    const uint32_t baseOff = m * 0x3Cu;
                    emitCtx(R_028C60_CB_COLOR0_BASE + baseOff, static_cast<uint32_t>(cbVa >> 8));
                    emitCtx(R_028E40_CB_COLOR0_BASE_EXT + m * 4u, static_cast<uint32_t>(cbVa >> 40));
                    emitCtx(R_028C6C_CB_COLOR0_VIEW + baseOff, 0u);
                    emitCtx(R_028C74_CB_COLOR0_ATTRIB + baseOff, cbAttrib);
                    emitCtx(R_028C78_CB_COLOR0_DCC_CONTROL + baseOff, 0u);
                    emitCtx(R_028C94_CB_COLOR0_DCC_BASE + baseOff, 0u);
                    emitCtx(R_028EA0_CB_COLOR0_DCC_BASE_EXT + m * 4u, 0u);
                    emitCtx(R_028EC0_CB_COLOR0_ATTRIB2 + m * 4u,
                            S_028EC0_MIP0_WIDTH(pitch - 1u) | S_028EC0_MIP0_HEIGHT(mH - 1u) | S_028EC0_MAX_MIP(0));
                    emitCtx(R_028EE0_CB_COLOR0_ATTRIB3 + m * 4u,
                            S_028EE0_MIP0_DEPTH(0) | S_028EE0_RESOURCE_TYPE(1) |
                            S_028EE0_COLOR_SW_MODE(0) | S_028EE0_RESOURCE_LEVEL(1));
                    _rtValid[m] = YES;
                    _rtCbInfoBase[m] = cbInfoBase;
                    _rtCbAttrib[m] = cbAttrib;
                }
            }
        }
        if (hasZ || hasS) {
            const uint32_t dbW = hasZ ? _depthTarget->_dbPaddedW : _stencilTarget->_dbPaddedW;
            const uint32_t dbH = hasZ ? _depthTarget->_dbPaddedH : _stencilTarget->_dbPaddedH;
            emitCtx(R_028008_DB_DEPTH_VIEW, 0u);
            emitCtx(R_02801C_DB_DEPTH_SIZE_XY, S_02801C_X_MAX(dbW - 1u) | S_02801C_Y_MAX(dbH - 1u));
        }
        if (hasZ) {
            const uint32_t zFmt = (_depthTarget->_pixelFormat == MTLPixelFormatDepth16Unorm)
                                      ? V_028040_Z_16 : V_028040_Z_32_FLOAT;
            const uint64_t zVa = _depthTarget->_dbZAlignedVa;
            emitCtx(R_028040_DB_Z_INFO,
                    S_028040_FORMAT(zFmt) | S_028040_SW_MODE(24u) | S_028040_ITERATE_256(1) | S_028040_ZRANGE_PRECISION(1));
            emitCtx(R_028048_DB_Z_READ_BASE, static_cast<uint32_t>(zVa >> 8));
            emitCtx(R_028068_DB_Z_READ_BASE_HI, static_cast<uint32_t>(zVa >> 40));
            emitCtx(R_028050_DB_Z_WRITE_BASE, static_cast<uint32_t>(zVa >> 8));
            emitCtx(R_028070_DB_Z_WRITE_BASE_HI, static_cast<uint32_t>(zVa >> 40));
        } else {
            emitCtx(R_028040_DB_Z_INFO, 0u);
        }
        if (hasS) {
            const uint64_t sVa = _stencilTarget->_dbStAlignedVa;
            emitCtx(R_028044_DB_STENCIL_INFO,
                    S_028044_FORMAT(V_028044_STENCIL_8) | S_028044_SW_MODE(24u) | S_028044_ITERATE_256(1));
            emitCtx(R_02804C_DB_STENCIL_READ_BASE, static_cast<uint32_t>(sVa >> 8));
            emitCtx(R_02806C_DB_STENCIL_READ_BASE_HI, static_cast<uint32_t>(sVa >> 40));
            emitCtx(R_028054_DB_STENCIL_WRITE_BASE, static_cast<uint32_t>(sVa >> 8));
            emitCtx(R_028074_DB_STENCIL_WRITE_BASE_HI, static_cast<uint32_t>(sVa >> 40));
        } else {
            emitCtx(R_028044_DB_STENCIL_INFO, 0u);
        }
        emitCtx2(R_028030_PA_SC_SCREEN_SCISSOR_TL, 0u, S_028034_BR_X(W) | S_028034_BR_Y(H));
        emitCtx2(R_028204_PA_SC_WINDOW_SCISSOR_TL, 0u, S_028208_BR_X(W) | S_028208_BR_Y(H));
        _rtStateEmitted = YES;
        _emittedPso = nil;
    }

    // 4. Per-PSO State: Color Blend/Format + GFX11 NGG VS & PS Shaders (deduplicates unchanged
    // context regs across PSO switches -> ZERO GFX11 context rolls when switching compatible UI shaders!)
    if (_pso != _emittedPso) {
        auto emitPsoCtx = [&](uint32_t slot, uint32_t reg, uint32_t val) __attribute__((always_inline)) {
            if (!_psoCtxValid || _psoCtxVal[slot] != val) {
                emitCtx(reg, val);
                _psoCtxVal[slot] = val;
            }
        };
        const uint32_t spiColFmt = ps.spiShaderColFormat;
        uint32_t sxDown = 0u, sxEps = 0u, sxCtrl = 0u;
        uint32_t cbTargetMask = 0u;
        uint32_t cbShaderMask = 0u;
        for (uint32_t m = 0; m < 4u; m++) {
            if (_rtValid[m]) {
                const PhxFormatInfo &fi = _colorTarget[m]->_fmtInfo;
                const bool isInt = (fi.cbNumberType == V_028C70_NUMBER_UINT || fi.cbNumberType == V_028C70_NUMBER_SINT);
                const uint32_t cbInfo = _rtCbInfoBase[m] |
                                        S_028C70_BLEND_BYPASS((isInt || !_pso->_blendEnabled[m]) ? 1u : 0u);
                emitPsoCtx(m, R_028C70_CB_COLOR0_INFO + m * 0x3Cu, cbInfo);
                const uint32_t rawWm = _pso->_hasColorAtt[m] ? (_pso->_writeMask[m] & 0xFu) : 0xFu;
                if (ps.colorOutputMask & (1u << m)) {
                    cbShaderMask |= (0xFu << (m * 4u));
                    cbTargetMask |= (rawWm << (m * 4u));
                    ac_set_sx_downconvert_state_for_mrt(GFX11, false, cbInfo, _rtCbAttrib[m], spiColFmt,
                                                        cbTargetMask, m, &sxDown, &sxEps, &sxCtrl, &cbTargetMask);
                } else if (((spiColFmt >> (m * 4u)) & 0xFu) != 0u) {
                    cbShaderMask |= (0x1u << (m * 4u));
                    ac_set_sx_downconvert_state_for_mrt(GFX11, true, 0u, 0u, spiColFmt,
                                                        cbTargetMask, m, &sxDown, &sxEps, &sxCtrl, &cbTargetMask);
                }
            } else {
                emitPsoCtx(m, R_028C70_CB_COLOR0_INFO + m * 0x3Cu, 0u);
                if (((spiColFmt >> (m * 4u)) & 0xFu) != 0u) {
                    cbShaderMask |= (0x1u << (m * 4u));
                    ac_set_sx_downconvert_state_for_mrt(GFX11, true, 0u, 0u, spiColFmt,
                                                        cbTargetMask, m, &sxDown, &sxEps, &sxCtrl, &cbTargetMask);
                }
            }
        }
        emitPsoCtx(4, R_028754_SX_PS_DOWNCONVERT, sxDown);
        emitPsoCtx(5, R_028758_SX_BLEND_OPT_EPSILON, sxEps);
        emitPsoCtx(6, R_02875C_SX_BLEND_OPT_CONTROL, sxCtrl);
        bool anyBlendEn = false;
        for (uint32_t i = 0; i < 4; i++) {
            const bool blEn = (_pso->_blendEnabled[i] != NO);
            if (blEn) anyBlendEn = true;
            const uint32_t sxOpt = blEn
                ? (S_028760_COLOR_COMB_FCN(V_028760_OPT_COMB_NONE) | S_028760_ALPHA_COMB_FCN(V_028760_OPT_COMB_NONE))
                : (S_028760_COLOR_COMB_FCN(V_028760_OPT_COMB_BLEND_DISABLED) | S_028760_ALPHA_COMB_FCN(V_028760_OPT_COMB_BLEND_DISABLED));
            emitPsoCtx(7u + i, R_028760_SX_MRT0_BLEND_OPT + i * 4u, sxOpt);
            emitPsoCtx(11u + i, R_028780_CB_BLEND0_CONTROL + i * 4u, _pso->_cbBlendControl[i]);
        }
        emitPsoCtx(15, R_028808_CB_COLOR_CONTROL, S_028808_MODE(cbTargetMask ? V_028808_CB_NORMAL : V_028808_CB_DISABLE) |
                                                  S_028808_DISABLE_DUAL_QUAD(anyBlendEn ? 1u : 0u) |
                                                  S_028808_ROP3(0xCCu));
        emitPsoCtx(16, R_028238_CB_TARGET_MASK, cbTargetMask);
        emitPsoCtx(17, R_02823C_CB_SHADER_MASK, cbShaderMask ? cbShaderMask : 0xFu);

        const uint64_t vsVa = _pso->_vsCodeBo.gpuAddress;
        emitSh2(R_00B320_SPI_SHADER_PGM_LO_ES, static_cast<uint32_t>(vsVa >> 8), static_cast<uint32_t>(vsVa >> 40));
        emitSh2(R_00B228_SPI_SHADER_PGM_RSRC1_GS, vs.rsrc1, vs.rsrc2);
        emitSh(R_00B204_SPI_SHADER_PGM_RSRC4_GS, S_00B204_CU_EN_GFX11(0u) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(63u) |
                                                  S_00B204_INST_PREF_SIZE(vs.rsrc3 & 0xFu));

        const uint32_t nParams = vs.numParamExports;
        emitPsoCtx(18, R_0286C4_SPI_VS_OUT_CONFIG, S_0286C4_VS_EXPORT_COUNT(nParams ? nParams - 1u : 0u) |
                                                   S_0286C4_NO_PC_EXPORT(nParams == 0 ? 1u : 0u));

        const uint64_t psVa = _pso->_psCodeBo.gpuAddress;
        emitSh2(R_00B020_SPI_SHADER_PGM_LO_PS, static_cast<uint32_t>(psVa >> 8), static_cast<uint32_t>(psVa >> 40));
        emitSh2(R_00B028_SPI_SHADER_PGM_RSRC1_PS, ps.rsrc1, ps.rsrc2);
        emitSh(R_00B004_SPI_SHADER_PGM_RSRC4_PS, S_00B004_CU_EN(0u) | S_00B004_INST_PREF_SIZE((ps.rsrc3 >> 16) & 0xFu));

        const uint32_t needScratch = std::max(vs.scratchBytesPerWave, ps.scratchBytesPerWave);
        if (needScratch > _emittedScratchBytes) {
            uint32_t waveBytes = 0;
            const uint64_t scrVa = [dev ensureHwScratchBytesPerWave:needScratch waveBytesOut:&waveBytes];
            if (scrVa && waveBytes) {
                const uint32_t tmpring = S_0286E8_WAVES(384u) | S_0286E8_WAVESIZE(waveBytes >> 8);
                emitCtx(R_0286E8_SPI_TMPRING_SIZE, tmpring);
                emitCtx(R_0286E8_SPI_TMPRING_SIZE + 4u, static_cast<uint32_t>(scrVa >> 8));
                emitCtx(R_0286E8_SPI_TMPRING_SIZE + 8u, static_cast<uint32_t>(scrVa >> 40));
                _emittedScratchBytes = waveBytes;
            }
        }

        emitPsoCtx(19, R_028714_SPI_SHADER_COL_FORMAT, spiColFmt);
        emitPsoCtx(20, R_0286CC_SPI_PS_INPUT_ENA, ps.spiPsInputEna);
        emitPsoCtx(21, R_0286D0_SPI_PS_INPUT_ADDR, ps.spiPsInputAddr);
        const uint32_t psNumInterp = ps.numParamInputs;
        emitPsoCtx(22, R_0286D8_SPI_PS_IN_CONTROL, S_0286D8_NUM_INTERP(psNumInterp) | S_0286D8_PS_W32_EN(1));
        emitPsoCtx(23, R_02880C_DB_SHADER_CONTROL,
                   S_02880C_Z_ORDER(V_02880C_EARLY_Z_THEN_LATE_Z) |
                   S_02880C_KILL_ENABLE(ps.usesDiscard ? 1u : 0u));
        for (uint32_t i = 0; i < psNumInterp; i++) {
            const uint32_t cntl = (i < nParams) ? S_028644_OFFSET(i)
                                                : (S_028644_OFFSET(0x20u) | S_028644_DEFAULT_VAL(0u));
            if (!(_psoPsInputCntlMask & (1u << i)) || _psoPsInputCntl[i] != cntl) {
                emitCtx(R_028644_SPI_PS_INPUT_CNTL_0 + i * 4u, cntl);
                _psoPsInputCntl[i] = cntl;
                _psoPsInputCntlMask |= (1u << i);
            }
        }
        _psoCtxValid = YES;
        _emittedPso = _pso;
    }

    // 5. Dynamic Render State (emitted ONLY when dirty -> ZERO context rolls on repeated draws!)
    if (_blendColDirty) {
        emitCtx(R_028414_CB_BLEND_RED,   f2u(_blendColor[0]));
        emitCtx(R_028418_CB_BLEND_GREEN, f2u(_blendColor[1]));
        emitCtx(R_02841C_CB_BLEND_BLUE,  f2u(_blendColor[2]));
        emitCtx(R_028420_CB_BLEND_ALPHA, f2u(_blendColor[3]));
        _blendColDirty = NO;
    }
    if (_dsDirty) {
        const bool dssDepthTest  = hasZ && _depthStencil &&
                                   (_depthStencil->_depthWrite || _depthStencil->_depthCompare != MTLCompareFunctionAlways);
        const bool dssDepthWrite = hasZ && _depthStencil && _depthStencil->_depthWrite;
        const bool dssStencilEn  = hasS && _depthStencil && _depthStencil->_hasStencil;
        const uint32_t zFunc = dssDepthTest ? mtlCompareToGfx11(_depthStencil->_depthCompare) : 7u;
        const uint32_t sFuncF = dssStencilEn ? _depthStencil->_frontCompare : 7u;
        const uint32_t sFuncB = dssStencilEn ? _depthStencil->_backCompare : 7u;
        emitCtx(R_028800_DB_DEPTH_CONTROL,
                S_028800_STENCIL_ENABLE(dssStencilEn ? 1u : 0u) |
                S_028800_Z_ENABLE(dssDepthTest ? 1u : 0u) |
                S_028800_Z_WRITE_ENABLE(dssDepthWrite ? 1u : 0u) |
                ((zFunc & 7u) << 4) |
                (dssStencilEn ? (1u << 7) : 0u) |
                ((sFuncF & 7u) << 8) |
                ((sFuncB & 7u) << 20));
        if (dssStencilEn) {
            emitCtx(R_02842C_DB_STENCIL_CONTROL,
                    S_02842C_STENCILFAIL(_depthStencil->_frontFail) |
                    S_02842C_STENCILZPASS(_depthStencil->_frontPass) |
                    S_02842C_STENCILZFAIL(_depthStencil->_frontDepthFail) |
                    S_02842C_STENCILFAIL_BF(_depthStencil->_backFail) |
                    S_02842C_STENCILZPASS_BF(_depthStencil->_backPass) |
                    S_02842C_STENCILZFAIL_BF(_depthStencil->_backDepthFail));
            emitCtx(R_028430_DB_STENCILREFMASK,
                    S_028430_STENCILTESTVAL(_stencilRefFront) |
                    S_028430_STENCILMASK(_depthStencil->_frontReadMask) |
                    S_028430_STENCILWRITEMASK(_depthStencil->_frontWriteMask) |
                    S_028430_STENCILOPVAL(1u));
            emitCtx(R_028434_DB_STENCILREFMASK_BF,
                    S_028434_STENCILTESTVAL_BF(_stencilRefBack) |
                    S_028434_STENCILMASK_BF(_depthStencil->_backReadMask) |
                    S_028434_STENCILWRITEMASK_BF(_depthStencil->_backWriteMask) |
                    S_028434_STENCILOPVAL_BF(1u));
        } else {
            emitCtx(R_02842C_DB_STENCIL_CONTROL, 0u);
        }
        _dsDirty = NO;
    }
    if (_scDirty) {
        uint32_t scX0 = _hasScissor ? static_cast<uint32_t>(_scissor.x) : 0u;
        uint32_t scY0 = _hasScissor ? static_cast<uint32_t>(_scissor.y) : 0u;
        uint32_t scX1 = _hasScissor ? static_cast<uint32_t>(_scissor.x + _scissor.width)  : W;
        uint32_t scY1 = _hasScissor ? static_cast<uint32_t>(_scissor.y + _scissor.height) : H;
        if (scX0 > W) scX0 = W;
        if (scY0 > H) scY0 = H;
        if (scX1 > W) scX1 = W;
        if (scY1 > H) scY1 = H;
        if (scX1 < scX0) scX1 = scX0;
        if (scY1 < scY0) scY1 = scY0;
        emitCtx2(R_028250_PA_SC_VPORT_SCISSOR_0_TL,
                 (scX0 & 0x7FFFu) | ((scY0 & 0x7FFFu) << 16) | S_028250_WINDOW_OFFSET_DISABLE(1),
                 S_028254_BR_X(scX1) | S_028254_BR_Y(scY1));
        _scDirty = NO;
    }
    if (_vpDirty) {
        const double vpX = _hasViewport ? _viewport.originX : 0.0;
        const double vpY = _hasViewport ? _viewport.originY : 0.0;
        const double vpW = _hasViewport ? _viewport.width   : static_cast<double>(W);
        const double vpH = _hasViewport ? _viewport.height  : static_cast<double>(H);
        const double vpZNear = _hasViewport ? _viewport.znear : 0.0;
        const double vpZFar  = _hasViewport ? _viewport.zfar  : 1.0;
        const float zMin = static_cast<float>(std::min(vpZNear, vpZFar));
        const float zMax = static_cast<float>(std::max(vpZNear, vpZFar));
        emitCtx2(R_0282D0_PA_SC_VPORT_ZMIN_0, f2u(zMin), f2u(zMax));
        emitCtx(R_02843C_PA_CL_VPORT_XSCALE,  f2u(static_cast<float>(vpW * 0.5)));
        emitCtx(R_028440_PA_CL_VPORT_XOFFSET, f2u(static_cast<float>(vpX + vpW * 0.5)));
        emitCtx(R_028444_PA_CL_VPORT_YSCALE,  f2u(static_cast<float>(-0.5 * vpH)));
        emitCtx(R_028448_PA_CL_VPORT_YOFFSET, f2u(static_cast<float>(vpY + vpH * 0.5)));
        emitCtx(R_02844C_PA_CL_VPORT_ZSCALE,  f2u(static_cast<float>(vpZFar - vpZNear)));
        emitCtx(R_028450_PA_CL_VPORT_ZOFFSET, f2u(static_cast<float>(vpZNear)));
        _vpDirty = NO;
    }
    if (_cullDirty) {
        // Metal default frontFacingWinding is Clockwise (_ccwFront=NO).
        // On GFX11 PA_SU_SC_MODE_CNTL.FACE: 0 = CCW front, 1 = CW front (matches Metal visual winding directly!).
        emitCtx(R_028814_PA_SU_SC_MODE_CNTL,
                0x00000240u | S_028814_FACE(_ccwFront ? 0 : 1) |
                S_028814_CULL_FRONT(_cullFront ? 1 : 0) | S_028814_CULL_BACK(_cullBack ? 1 : 0));
        _cullDirty = NO;
    }

    // 6. Bind VS & PS user SGPR argument tables (skip unchanged SH writes)
    const uint32_t vStart32 = static_cast<uint32_t>(vertexStart);
    const uint32_t bInst32  = static_cast<uint32_t>(baseInstance);
    if (!_lastVsUserDataValid) {
        emitSh2(R_00B230_SPI_SHADER_USER_DATA_GS_0, static_cast<uint32_t>(vsArgVa), static_cast<uint32_t>(vsArgVa >> 32));
        emitSh(R_00B230_SPI_SHADER_USER_DATA_GS_0 + 8u,  vStart32);
        emitSh(R_00B230_SPI_SHADER_USER_DATA_GS_0 + 12u, bInst32);
        emitSh(R_00B230_SPI_SHADER_USER_DATA_GS_0 + 16u, 0u);
        _lastVertexStart = vStart32;
        _lastBaseInstance = bInst32;
        _lastVsUserDataValid = YES;
    } else {
        if (vStart32 != _lastVertexStart) {
            emitSh(R_00B230_SPI_SHADER_USER_DATA_GS_0 + 8u, vStart32);
            _lastVertexStart = vStart32;
        }
        if (bInst32 != _lastBaseInstance) {
            emitSh(R_00B230_SPI_SHADER_USER_DATA_GS_0 + 12u, bInst32);
            _lastBaseInstance = bInst32;
        }
    }
    if (!_lastFsUserDataValid) {
        emitSh2(R_00B030_SPI_SHADER_USER_DATA_PS_0, static_cast<uint32_t>(fsArgVa), static_cast<uint32_t>(fsArgVa >> 32));
        _lastFsUserDataValid = YES;
    }

    // 7. Primitive topology & DRAW (non-blocking periodic checkpoint marker — no WR_CONFIRM CP stall!)
    if (_cb->_passMarkerVa && (_cb->_passDrawCount & 15u) == 0u) {
        emitDw(pkt3Raw(PKT3_WRITE_DATA, 3));
        emitDw(5u << 8);
        emitDw(static_cast<uint32_t>(_cb->_passMarkerVa));
        emitDw(static_cast<uint32_t>(_cb->_passMarkerVa >> 32));
        emitDw(0x10000u | (_cb->_passDrawCount & 0xFFFFu));
    }
    uint32_t prim = V_008958_DI_PT_TRILIST;
    uint32_t gsOutPrim = V_028A6C_TRISTRIP;
    switch (primType) {
        case MTLPrimitiveTypePoint:
            prim = V_008958_DI_PT_POINTLIST;
            gsOutPrim = V_028A6C_POINTLIST;
            break;
        case MTLPrimitiveTypeLine:
            prim = V_008958_DI_PT_LINELIST;
            gsOutPrim = V_028A6C_LINESTRIP;
            break;
        case MTLPrimitiveTypeLineStrip:
            prim = V_008958_DI_PT_LINESTRIP;
            gsOutPrim = V_028A6C_LINESTRIP;
            break;
        case MTLPrimitiveTypeTriangle:
            prim = V_008958_DI_PT_TRILIST;
            gsOutPrim = V_028A6C_TRISTRIP;
            break;
        case MTLPrimitiveTypeTriangleStrip:
            prim = V_008958_DI_PT_TRISTRIP;
            gsOutPrim = V_028A6C_TRISTRIP;
            break;
        default:
            prim = V_008958_DI_PT_TRILIST;
            gsOutPrim = V_028A6C_TRISTRIP;
            break;
    }
    if (gsOutPrim != _lastGsOutPrim) {
        emitUcfg(R_030998_VGT_GS_OUT_PRIM_TYPE, gsOutPrim);
        _lastGsOutPrim = gsOutPrim;
        _cb->_ibLastGsOutPrim = gsOutPrim;
    }
    if (prim != _lastPrim) {
        emitDw(pkt3Raw(PKT3_SET_UCONFIG_REG_INDEX, 1));
        emitDw(((R_030908_VGT_PRIMITIVE_TYPE - CIK_UCONFIG_REG_OFFSET) >> 2) | (1u << 28));
        emitDw(prim);
        _lastPrim = prim;
    }
    const uint32_t inst32 = static_cast<uint32_t>(instanceCount);
    if (inst32 != _lastInstCount) {
        emitDw(pkt3Raw(PKT3_NUM_INSTANCES, 0));
        emitDw(inst32);
        _lastInstCount = inst32;
    }
    if (indexBuf) {
        const uint64_t ibAddr = indexBuf.gpuAddress + indexOffset;
        const uint32_t idxBytes = (indexType == MTLIndexTypeUInt32) ? 4u : 2u;
        const uint32_t maxIdx = (indexBuf.length > indexOffset)
                                    ? static_cast<uint32_t>((indexBuf.length - indexOffset) / idxBytes)
                                    : static_cast<uint32_t>(vertexCount);
        const uint32_t idxType = (indexType == MTLIndexTypeUInt32) ? V_028A7C_VGT_INDEX_32 : V_028A7C_VGT_INDEX_16;
        const uint32_t idxReset = (indexType == MTLIndexTypeUInt32) ? 0xFFFFFFFFu : 0xFFFFu;
        if (idxReset != _lastIdxResetVal) {
            emitCtx(R_02840C_VGT_MULTI_PRIM_IB_RESET_INDX, idxReset);
            _lastIdxResetVal = idxReset;
        }
        if (idxType != _lastIdxType) {
            emitDw(pkt3Raw(PKT3_SET_UCONFIG_REG_INDEX, 1));
            emitDw(((R_03090C_VGT_INDEX_TYPE - CIK_UCONFIG_REG_OFFSET) >> 2) | (2u << 28));
            emitDw(idxType);
            _lastIdxType = idxType;
        }
        emitDw(pkt3Raw(PKT3_DRAW_INDEX_2, 4));
        emitDw(maxIdx);
        emitDw(static_cast<uint32_t>(ibAddr));
        emitDw(static_cast<uint32_t>(ibAddr >> 32));
        emitDw(static_cast<uint32_t>(vertexCount));
        emitDw(V_0287F0_DI_SRC_SEL_DMA);
    } else {
        emitDw(pkt3Raw(PKT3_DRAW_INDEX_AUTO, 1));
        emitDw(static_cast<uint32_t>(vertexCount));
        emitDw(V_0287F0_DI_SRC_SEL_AUTO_INDEX);
    }
    _cb->_ibDwords = static_cast<uint32_t>(ib - ibBase);
    _cb->_passDrawCount++;
    _cb->_passLastOp = ps.entryName;
    if (const char *dumpDir = phxDumpDir()) {
        char opBuf[420];
        const double dVpX = _hasViewport ? _viewport.originX : 0.0;
        const double dVpY = _hasViewport ? _viewport.originY : 0.0;
        const double dVpW = _hasViewport ? _viewport.width   : static_cast<double>(W);
        const double dVpH = _hasViewport ? _viewport.height  : static_cast<double>(H);
        const uint32_t dScX0 = _hasScissor ? static_cast<uint32_t>(_scissor.x) : 0u;
        const uint32_t dScY0 = _hasScissor ? static_cast<uint32_t>(_scissor.y) : 0u;
        const uint32_t dScW  = _hasScissor ? static_cast<uint32_t>(_scissor.width) : W;
        const uint32_t dScH  = _hasScissor ? static_cast<uint32_t>(_scissor.height) : H;
        const uint32_t t0w = _fsTex[0] ? static_cast<uint32_t>(_fsTex[0]->_width) : 0u;
        const uint32_t t0h = _fsTex[0] ? static_cast<uint32_t>(_fsTex[0]->_height) : 0u;
        const uint32_t t3w = _fsTex[3] ? static_cast<uint32_t>(_fsTex[3]->_width) : 0u;
        const uint32_t t3h = _fsTex[3] ? static_cast<uint32_t>(_fsTex[3]->_height) : 0u;
        const uint32_t t3m = _fsTex[3] ? static_cast<uint32_t>(_fsTex[3]->_mipmapLevelCount) : 0u;
        const uint32_t rtIos = (primaryRt && primaryRt->_iosurface) ? IOSurfaceGetID(primaryRt->_iosurface) : 0u;
        const uint32_t s0w0 = _fsSamp[0] ? _fsSamp[0]->_sampDesc[0] : 0u;
        std::snprintf(opBuf, sizeof(opBuf), "vs=%s ps=%s pt=%lu pf=%lu %ux%u(ios=%u,L=%lu,s=%d) sc=%u,%u+%u,%u vp=%.0f,%.0f+%.0f,%.0f v=%lu bld=0x%x wm=%x t0=%ux%u t3=%ux%u(m=%u) s0=0x%x",
                      vs.entryName.c_str(), ps.entryName.c_str(), (unsigned long)primType,
                      primaryRt ? (unsigned long)primaryRt->_pixelFormat : 0ul, W, H, rtIos, (unsigned long)_rtLevel[0], _cbStagingBo[0] ? 1 : 0,
                      dScX0, dScY0, dScW, dScH, dVpX, dVpY, dVpW, dVpH, (unsigned long)vertexCount,
                      _pso->_cbBlendControl[0], _pso->_writeMask[0], t0w, t0h, t3w, t3h, t3m, s0w0);
        std::string p = std::string(dumpDir) + "/draws.txt";
        if (FILE *fp = std::fopen(p.c_str(), "a")) {
            std::fprintf(fp, "%s\n", opBuf);
            std::fclose(fp);
        }
    }
    _cb->_passLastPso = _pso;
    _cb->_passColorTex = primaryRt;
    _cb->_passColorTex1 = _colorTarget[1];
    _cb->_passTex0 = _fsTex[0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self emitDrawWithPrimitive:primitiveType vertexStart:vertexStart vertexCount:vertexCount
                  instanceCount:1 baseInstance:0
                    indexBuffer:nil indexOffset:0 indexType:MTLIndexTypeUInt16];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    [self emitDrawWithPrimitive:primitiveType vertexStart:vertexStart vertexCount:vertexCount
                  instanceCount:instanceCount baseInstance:0
                    indexBuffer:nil indexOffset:0 indexType:MTLIndexTypeUInt16];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    [self emitDrawWithPrimitive:primitiveType vertexStart:vertexStart vertexCount:vertexCount
                  instanceCount:instanceCount baseInstance:baseInstance
                    indexBuffer:nil indexOffset:0 indexType:MTLIndexTypeUInt16];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)primitiveType; (void)indirectBuffer; (void)indirectBufferOffset;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self emitDrawWithPrimitive:primitiveType vertexStart:0 vertexCount:indexCount
                  instanceCount:1 baseInstance:0
                    indexBuffer:static_cast<PhxMTLPluginBuffer *>(indexBuffer)
                    indexOffset:indexBufferOffset indexType:indexType];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    [self emitDrawWithPrimitive:primitiveType vertexStart:0 vertexCount:indexCount
                  instanceCount:instanceCount baseInstance:0
                    indexBuffer:static_cast<PhxMTLPluginBuffer *>(indexBuffer)
                    indexOffset:indexBufferOffset indexType:indexType];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    [self emitDrawWithPrimitive:primitiveType vertexStart:static_cast<NSUInteger>(baseVertex) vertexCount:indexCount
                  instanceCount:instanceCount baseInstance:baseInstance
                    indexBuffer:static_cast<PhxMTLPluginBuffer *>(indexBuffer)
                    indexOffset:indexBufferOffset indexType:indexType];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)primitiveType; (void)indexType; (void)indexBuffer; (void)indexBufferOffset;
    (void)indirectBuffer; (void)indirectBufferOffset;
}

- (void)endEncoding {
    if (_preambleEmitted && _cb) {
        // Official Mesa GFX11 L2-preserving CB->TCP PWS barrier (ac_barrier.c):
        // Flush CB (or CB+DB when depth/stencil attached) into L2 and invalidate L0/L1 texture caches
        // WITHOUT evicting the 2 MiB L2 cache to DDR5! Final IB RELEASE_MEM writes L2 back to RAM.
        uint32_t tmpBuf[64];
        struct ac_cmdbuf acCs{};
        acCs.buf = tmpBuf;
        acCs.max_dw = 64;
        const bool hasDb = (_depthTarget != nil || _stencilTarget != nil);
        const uint32_t ev = hasDb ? V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT : V_028A90_FLUSH_AND_INV_CB_DATA_TS;
        const uint32_t relGcr = S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_SEQ(V_587_SEQ_FORWARD);
        ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, ev, relGcr);
        ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, ev, V_581B_CP_ME, 0, 0u);
        if (_cb->_activeIbBo && _cb->_activeIbBo->_cpuPtr &&
            (_cb->_ibBaseDw + _cb->_ibDwords + acCs.cdw + 8u) * 4u <= _cb->_activeIbBo->_length) {
            uint32_t *ib = static_cast<uint32_t *>(_cb->_activeIbBo->_cpuPtr) + _cb->_ibBaseDw + _cb->_ibDwords;
            std::memcpy(ib, tmpBuf, acCs.cdw * sizeof(uint32_t));
            ib += acCs.cdw;
            _cb->_ibDwords += acCs.cdw;
            if (_cb->_passMarkerVa) {
                *ib++ = pkt3Raw(PKT3_WRITE_DATA, 3);
                *ib++ = (5u << 8) | (1u << 20);
                *ib++ = static_cast<uint32_t>(_cb->_passMarkerVa);
                *ib++ = static_cast<uint32_t>(_cb->_passMarkerVa >> 32);
                *ib++ = 0x20000u | (_cb->_passDrawCount & 0xFFFFu);
                _cb->_ibDwords += 5u;
            }
        }
    }
    bool needPostPassFlush = (_cb && !_cb->_passStagingCopyBacks.empty());
    for (uint32_t m = 0; m < 4u && !needPostPassFlush; m++) {
        if ((_cbStagingBo[m] && _cbStagingStore[m] && _colorTarget[m]) ||
            (_resolveTarget[m] && _colorTarget[m]))
            needPostPassFlush = true;
    }
    if (!needPostPassFlush) return;

    [_cb finishActivePass];
    for (uint32_t m = 0; m < 4u; m++) {
        if (_cbStagingBo[m] && _cbStagingStore[m] && _colorTarget[m] && _cb) {
            PhxMTLPluginTexture *dstTex = _colorTarget[m];
            PhxMTLPluginBuffer *srcBo = _cbStagingBo[m];
            const uint32_t srcBpr = _cbStagingBpr[m];
            void *dstPtr = _rtCpuPtr[m];
            const uint32_t dstW = _rtWidth[m] ?: static_cast<uint32_t>(dstTex->_width);
            const uint32_t dstH = _rtHeight[m] ?: static_cast<uint32_t>(dstTex->_height);
            const uint32_t dstBpr = _rtBpr[m] ?: static_cast<uint32_t>(dstTex->_bytesPerRow);
            [_cb appendCpuAction:"STAGE_COPYBACK_RT" block:[dstTex, srcBo, srcBpr, dstPtr, dstW, dstH, dstBpr]() {
                if (dstPtr && srcBo->_cpuPtr && dstTex && dstTex->_backing) {
                    IOSurfaceRef surf = dstTex->_iosurface;
                    if (surf) IOSurfaceLock(surf, 0, nullptr);
                    const size_t rowCopy = std::min<size_t>(static_cast<size_t>(dstW) * dstTex->_fmtInfo.bytesPerPixel, dstBpr);
                    const uint8_t *src = static_cast<const uint8_t *>(srcBo->_cpuPtr);
                    uint8_t *dst = static_cast<uint8_t *>(dstPtr);
                    const uint8_t *bkEnd = static_cast<const uint8_t *>(dstTex->_backing->_cpuPtr) + dstTex->_backing->_allocSize;
                    if (rowCopy * dstH >= 256u * 1024u && dstH >= 64u) {
                        const size_t stripes = 8u;
                        dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                            const uint32_t y0 = static_cast<uint32_t>((dstH * s) / stripes);
                            const uint32_t y1 = static_cast<uint32_t>((dstH * (s + 1u)) / stripes);
                            for (uint32_t y = y0; y < y1; y++) {
                                uint8_t *rowDst = dst + y * dstBpr;
                                if (rowDst + rowCopy <= bkEnd)
                                    std::memcpy(rowDst, src + y * srcBpr, rowCopy);
                            }
                        });
                    } else {
                        for (uint32_t y = 0; y < dstH; y++) {
                            uint8_t *rowDst = dst + y * dstBpr;
                            if (rowDst + rowCopy <= bkEnd)
                                std::memcpy(rowDst, src + y * srcBpr, rowCopy);
                        }
                    }
                    if (surf) IOSurfaceUnlock(surf, 0, nullptr);
                }
            }];
        }
        if (_resolveTarget[m] && _colorTarget[m] && _cb) {
            PhxMTLPluginTexture *srcTex = _colorTarget[m];
            PhxMTLPluginTexture *dstTex = _resolveTarget[m];
            void *srcPtr = _rtCpuPtr[m];
            const uint32_t srcW = _rtWidth[m] ?: static_cast<uint32_t>(srcTex->_width);
            const uint32_t srcH = _rtHeight[m] ?: static_cast<uint32_t>(srcTex->_height);
            const uint32_t srcBpr = _rtBpr[m] ?: static_cast<uint32_t>(srcTex->_bytesPerRow);
            const NSUInteger dMaxL = std::min<NSUInteger>(dstTex->_mipmapLevelCount ?: 1, 16) - 1;
            const NSUInteger dLvl = std::min<NSUInteger>(_resolveLevel[m], dMaxL);
            const NSUInteger dSlc = _resolveSlice[m];
            const size_t dSliceBytes = dstTex->_sliceBytes ?: (dstTex->_bytesPerRow * dstTex->_height * dstTex->_depth);
            const uint32_t dstBpr = static_cast<uint32_t>(dstTex->_mipBpr[dLvl] ?: dstTex->_bytesPerRow);
            const uint32_t dstW = static_cast<uint32_t>(dstTex->_mipWidth[dLvl] ?: std::max<NSUInteger>(1, dstTex->_width >> dLvl));
            const uint32_t dstH = static_cast<uint32_t>(dstTex->_mipHeight[dLvl] ?: std::max<NSUInteger>(1, dstTex->_height >> dLvl));
            const size_t dstOff = dSlc * dSliceBytes + dstTex->_mipOffset[dLvl];
            [_cb appendCpuAction:"RESOLVE_RT" block:[srcTex, dstTex, srcPtr, srcW, srcH, srcBpr, dstW, dstH, dstBpr, dstOff]() {
                uint8_t *dBase = [dstTex baseCpuPtr] ? (static_cast<uint8_t *>([dstTex baseCpuPtr]) + dstOff) : nullptr;
                if (!srcPtr || !dBase) return;
                const uint32_t bpp = dstTex->_fmtInfo.bytesPerPixel ?: 4u;
                const uint32_t cw = std::min(srcW, dstW);
                const uint32_t ch = std::min(srcH, dstH);
                const size_t rowCopy = static_cast<size_t>(cw) * bpp;
                const uint8_t *s = static_cast<const uint8_t *>(srcPtr);
                for (uint32_t y = 0; y < ch; y++)
                    std::memcpy(dBase + y * dstBpr, s + y * srcBpr, rowCopy);
            }];
        }
    }
}
@end

// ---- Blit Encoder Implementation ----------------------------------------------------------------

@implementation PhxMTLPluginBlitEncoder
- (id<MTLDevice>)device { return _cb ? _cb->_dev : nil; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)getType { return 2; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string { (void)string; }

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    PhxMTLPluginBuffer *src = static_cast<PhxMTLPluginBuffer *>(sourceBuffer);
    PhxMTLPluginBuffer *dst = static_cast<PhxMTLPluginBuffer *>(destinationBuffer);
    if (!src || !dst || !size || !_cb) return;
    [_cb->_retainedObjects addObject:src];
    [_cb->_retainedObjects addObject:dst];
    char d[96];
    std::snprintf(d, sizeof(d), "BLIT_B2B sz=%lu", (unsigned long)size);
    [_cb appendCpuAction:d block:[src, dst, sourceOffset, destinationOffset, size]() {
        if (src->_cpuPtr && dst->_cpuPtr)
            std::memcpy(static_cast<uint8_t *>(dst->_cpuPtr) + destinationOffset,
                        static_cast<const uint8_t *>(src->_cpuPtr) + sourceOffset, size);
    }];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>(buffer);
    if (!b || !range.length || !_cb) return;
    [_cb->_retainedObjects addObject:b];
    char d[96];
    std::snprintf(d, sizeof(d), "BLIT_FILLB sz=%lu v=%u", (unsigned long)range.length, value);
    [_cb appendCpuAction:d block:[b, range, value]() {
        if (b->_cpuPtr)
            std::memset(static_cast<uint8_t *>(b->_cpuPtr) + range.location, value, range.length);
    }];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    PhxMTLPluginTexture *src = static_cast<PhxMTLPluginTexture *>(sourceTexture);
    PhxMTLPluginTexture *dst = static_cast<PhxMTLPluginTexture *>(destinationTexture);
    if (!src || !dst || !_cb) return;
    [_cb->_retainedObjects addObject:src];
    [_cb->_retainedObjects addObject:dst];
    void *srcBk = (__bridge void *)(src->_backing ? (id)src->_backing : (id)src);
    void *dstBk = (__bridge void *)(dst->_backing ? (id)dst->_backing : (id)dst);
    _cb->_touchedBackings.insert(srcBk);
    _cb->_touchedBackings.insert(dstBk);
    _cb->_writtenBackings.insert(dstBk);
    dst->_cachedStageValid = NO;

    const uint32_t bpp = src->_fmtInfo.bytesPerPixel;
    const NSUInteger sL = std::min<NSUInteger>(sourceLevel, std::min<NSUInteger>(src->_mipmapLevelCount ?: 1, 16) - 1);
    const NSUInteger dL = std::min<NSUInteger>(destinationLevel, std::min<NSUInteger>(dst->_mipmapLevelCount ?: 1, 16) - 1);
    const size_t sSliceBytes = src->_sliceBytes ?: (src->_bytesPerRow * src->_height * src->_depth);
    const size_t dSliceBytes = dst->_sliceBytes ?: (dst->_bytesPerRow * dst->_height * dst->_depth);
    const NSUInteger sBpr = src->_mipBpr[sL] ?: src->_bytesPerRow;
    const NSUInteger dBpr = dst->_mipBpr[dL] ?: dst->_bytesPerRow;
    const size_t rowBytes = sourceSize.width * bpp;
    const size_t totalBytes = rowBytes * sourceSize.height;
    const size_t srcByteOff = src->_bufferOffset + sourceSlice * sSliceBytes + src->_mipOffset[sL] +
                              sourceOrigin.y * sBpr + sourceOrigin.x * bpp;
    const size_t dstByteOff = dst->_bufferOffset + destinationSlice * dSliceBytes + dst->_mipOffset[dL] +
                              destinationOrigin.y * dBpr + destinationOrigin.x * bpp;

    // GPU-accelerated 2D blit on Radeon 780M compute ring (zero CPU memmove, works for ANY 4B-aligned pitch!)
    if (totalBytes >= 64u * 1024u && sourceSize.height > 0 && rowBytes > 0 &&
        src->_backing && dst->_backing && src->_backing != dst->_backing &&
        src->_backing->_gpuAddress != 0 && dst->_backing->_gpuAddress != 0 &&
        (rowBytes & 3u) == 0 && (sBpr & 3u) == 0 && (dBpr & 3u) == 0 &&
        (srcByteOff & 3u) == 0 && (dstByteOff & 3u) == 0 &&
        srcByteOff + sourceSize.height * sBpr <= src->_backing->_allocSize &&
        dstByteOff + sourceSize.height * dBpr <= dst->_backing->_allocSize) {
        PhxMTLPluginComputePipeline *blitPso = static_cast<PhxMTLPluginComputePipeline *>([_cb->_dev blitCopy2DPipeline]);
        if (blitPso) {
            struct { uint32_t rowDw, height, srcPitchDw, dstPitchDw; } params = {
                static_cast<uint32_t>(rowBytes >> 2),
                static_cast<uint32_t>(sourceSize.height),
                static_cast<uint32_t>(sBpr >> 2),
                static_cast<uint32_t>(dBpr >> 2),
            };
            id<MTLComputeCommandEncoder> ce = [_cb computeCommandEncoder];
            [ce setComputePipelineState:blitPso];
            [ce setBuffer:src->_backing offset:srcByteOff atIndex:0];
            [ce setBuffer:dst->_backing offset:dstByteOff atIndex:1];
            [ce setBytes:&params length:sizeof(params) atIndex:2];
            const MTLSize tg = MTLSizeMake(16, 16, 1);
            const MTLSize grid = MTLSizeMake((params.rowDw + 15u) / 16u, (params.height + 15u) / 16u, 1);
            [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [ce endEncoding];
            return;
        }
    }

    char d[128];
    std::snprintf(d, sizeof(d), "BLIT_T2T %lux%lu (%lu,%lu)->(%lu,%lu)",
                  (unsigned long)sourceSize.width, (unsigned long)sourceSize.height,
                  (unsigned long)sourceOrigin.x, (unsigned long)sourceOrigin.y,
                  (unsigned long)destinationOrigin.x, (unsigned long)destinationOrigin.y);
    [_cb appendCpuAction:d block:[src, dst, sourceSlice, sourceLevel, sourceOrigin, sourceSize,
                                  destinationSlice, destinationLevel, destinationOrigin]() {
        uint8_t *sBase = static_cast<uint8_t *>([src baseCpuPtr]);
        uint8_t *dBase = static_cast<uint8_t *>([dst baseCpuPtr]);
        if (!sBase || !dBase) return;
        const uint32_t bpp = src->_fmtInfo.bytesPerPixel;
        const NSUInteger sL = std::min<NSUInteger>(sourceLevel, std::min<NSUInteger>(src->_mipmapLevelCount ?: 1, 16) - 1);
        const NSUInteger dL = std::min<NSUInteger>(destinationLevel, std::min<NSUInteger>(dst->_mipmapLevelCount ?: 1, 16) - 1);
        const size_t sSliceBytes = src->_sliceBytes ?: (src->_bytesPerRow * src->_height * src->_depth);
        const size_t dSliceBytes = dst->_sliceBytes ?: (dst->_bytesPerRow * dst->_height * dst->_depth);
        const NSUInteger sBpr = src->_mipBpr[sL] ?: src->_bytesPerRow;
        const NSUInteger dBpr = dst->_mipBpr[dL] ?: dst->_bytesPerRow;
        sBase += sourceSlice * sSliceBytes + src->_mipOffset[sL];
        dBase += destinationSlice * dSliceBytes + dst->_mipOffset[dL];
        const size_t rowBytes = sourceSize.width * bpp;
        const size_t totalBytes = rowBytes * sourceSize.height;
        const bool contig = (sBpr == dBpr && sourceOrigin.x == 0 && destinationOrigin.x == 0 && rowBytes == sBpr);
        if (totalBytes >= 512u * 1024u && sourceSize.height >= 128u) {
            const size_t stripes = 8u;
            const NSUInteger h = sourceSize.height;
            dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                const NSUInteger y0 = (h * s) / stripes;
                const NSUInteger y1 = (h * (s + 1u)) / stripes;
                if (y0 >= y1) return;
                if (contig) {
                    std::memcpy(dBase + (destinationOrigin.y + y0) * dBpr,
                                sBase + (sourceOrigin.y + y0) * sBpr,
                                (y1 - y0) * dBpr);
                } else {
                    for (NSUInteger y = y0; y < y1; y++) {
                        std::memcpy(dBase + (destinationOrigin.y + y) * dBpr + destinationOrigin.x * bpp,
                                    sBase + (sourceOrigin.y + y) * sBpr + sourceOrigin.x * bpp,
                                    rowBytes);
                    }
                }
            });
        } else if (contig) {
            std::memcpy(dBase + destinationOrigin.y * dBpr,
                        sBase + sourceOrigin.y * sBpr,
                        sourceSize.height * dBpr);
        } else {
            for (NSUInteger y = 0; y < sourceSize.height; y++) {
                std::memcpy(dBase + (destinationOrigin.y + y) * dBpr + destinationOrigin.x * bpp,
                            sBase + (sourceOrigin.y + y) * sBpr + sourceOrigin.x * bpp,
                            rowBytes);
            }
        }
    }];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    PhxMTLPluginBuffer *src = static_cast<PhxMTLPluginBuffer *>(sourceBuffer);
    PhxMTLPluginTexture *dst = static_cast<PhxMTLPluginTexture *>(destinationTexture);
    if (!src || !dst || !_cb) return;
    [_cb->_retainedObjects addObject:src];
    [_cb->_retainedObjects addObject:dst];
    void *dstBk = (__bridge void *)(dst->_backing ? (id)dst->_backing : (id)dst);
    _cb->_touchedBackings.insert(dstBk);
    _cb->_writtenBackings.insert(dstBk);
    dst->_cachedStageValid = NO;
    char d[96];
    std::snprintf(d, sizeof(d), "BLIT_B2T %lux%lu", (unsigned long)sourceSize.width, (unsigned long)sourceSize.height);
    [_cb appendCpuAction:d block:[src, destinationTexture, sourceOffset, sourceBytesPerRow, sourceBytesPerImage,
                                  sourceSize, destinationSlice, destinationLevel, destinationOrigin]() {
        if (!src->_cpuPtr) return;
        [destinationTexture replaceRegion:MTLRegionMake3D(destinationOrigin.x, destinationOrigin.y, destinationOrigin.z,
                                                          sourceSize.width, sourceSize.height, sourceSize.depth)
                              mipmapLevel:destinationLevel slice:destinationSlice
                                withBytes:static_cast<const uint8_t *>(src->_cpuPtr) + sourceOffset
                              bytesPerRow:sourceBytesPerRow bytesPerImage:sourceBytesPerImage];
    }];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
  destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    PhxMTLPluginBuffer *dst = static_cast<PhxMTLPluginBuffer *>(destinationBuffer);
    if (!sourceTexture || !dst || !_cb) return;
    [_cb->_retainedObjects addObject:sourceTexture];
    [_cb->_retainedObjects addObject:dst];
    char d[96];
    std::snprintf(d, sizeof(d), "BLIT_T2B %lux%lu", (unsigned long)sourceSize.width, (unsigned long)sourceSize.height);
    [_cb appendCpuAction:d block:[sourceTexture, dst, sourceSlice, sourceLevel, sourceOrigin, sourceSize,
                                  destinationOffset, destinationBytesPerRow, destinationBytesPerImage]() {
        if (!dst->_cpuPtr) return;
        [sourceTexture getBytes:static_cast<uint8_t *>(dst->_cpuPtr) + destinationOffset
                    bytesPerRow:destinationBytesPerRow bytesPerImage:destinationBytesPerImage
                     fromRegion:MTLRegionMake3D(sourceOrigin.x, sourceOrigin.y, sourceOrigin.z,
                                                sourceSize.width, sourceSize.height, sourceSize.depth)
                    mipmapLevel:sourceLevel slice:sourceSlice];
    }];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    (void)options;
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
       sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage
              sourceSize:sourceSize toTexture:destinationTexture
        destinationSlice:destinationSlice destinationLevel:destinationLevel
       destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
  destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer
        destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow
 destinationBytesPerImage:destinationBytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount {
    for (NSUInteger s = 0; s < sliceCount; s++) {
        for (NSUInteger l = 0; l < levelCount; l++) {
            const NSUInteger w = std::max<NSUInteger>(1, sourceTexture.width >> (sourceLevel + l));
            const NSUInteger h = std::max<NSUInteger>(1, sourceTexture.height >> (sourceLevel + l));
            const NSUInteger d = std::max<NSUInteger>(1, sourceTexture.depth >> (sourceLevel + l));
            [self copyFromTexture:sourceTexture sourceSlice:sourceSlice + s sourceLevel:sourceLevel + l
                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
                        toTexture:destinationTexture destinationSlice:destinationSlice + s
                 destinationLevel:destinationLevel + l destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    const NSUInteger slices = std::min(sourceTexture.arrayLength, destinationTexture.arrayLength);
    const NSUInteger levels = std::min(sourceTexture.mipmapLevelCount, destinationTexture.mipmapLevelCount);
    [self copyFromTexture:sourceTexture sourceSlice:0 sourceLevel:0
                toTexture:destinationTexture destinationSlice:0 destinationLevel:0
               sliceCount:std::max<NSUInteger>(1, slices) levelCount:std::max<NSUInteger>(1, levels)];
}

- (void)synchronizeResource:(id<MTLResource>)resource { (void)resource; }
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>(texture);
    if (!t || !_cb || t->_mipmapLevelCount <= 1 || t->_textureType != MTLTextureType2D) return;
    [_cb->_retainedObjects addObject:t];
    void *tbk = (__bridge void *)(t->_backing ? (id)t->_backing : (id)t);
    _cb->_touchedBackings.insert(tbk);
    _cb->_writtenBackings.insert(tbk);
    t->_cachedStageValid = NO;

    // Fast GPU hardware bilinear mipmap chain on Radeon 780M (eliminates 8-15 ms CPU GEN_MIPS stalls
    // during macOS Tahoe Liquid Glass animations & window opens!)
    const PhxFormatInfo &fi = t->_fmtInfo;
    const bool gpuCapable = (t->_width >= 32 && t->_height >= 32 &&
                             fi.cbFormat != 0 &&
                             fi.cbNumberType != V_028C70_NUMBER_UINT &&
                             fi.cbNumberType != V_028C70_NUMBER_SINT &&
                             ([t baseGpuVa] & 255ull) == 0 &&
                             (t->_bytesPerRow & 255u) == 0 &&
                             t->_arrayLength <= 1);
    if (gpuCapable) {
        id<MTLSamplerState> linSamp = nil;
        id<MTLRenderPipelineState> mipPso = [_cb->_dev mipDownsamplePipeline:&linSamp];
        if (mipPso && linSamp) {
            const NSUInteger lvls = std::min<NSUInteger>(t->_mipmapLevelCount, 16);
            for (NSUInteger l = 1; l < lvls; l++) {
                id<MTLTexture> srcView = [t newTextureViewWithPixelFormat:t->_pixelFormat
                                                              textureType:MTLTextureType2D
                                                                   levels:NSMakeRange(l - 1, 1)
                                                                   slices:NSMakeRange(0, 1)];
                if (!srcView) break;
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.colorAttachments[0].texture = t;
                rpd.colorAttachments[0].level = l;
                rpd.colorAttachments[0].slice = 0;
                rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> renc = [_cb renderCommandEncoderWithDescriptor:rpd];
                [renc setRenderPipelineState:mipPso];
                [renc setFragmentTexture:srcView atIndex:0];
                [renc setFragmentSamplerState:linSamp atIndex:0];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [renc endEncoding];
            }
            return;
        }
    }

    [_cb appendCpuAction:"GEN_MIPS" block:[t]() {
        uint8_t *base = static_cast<uint8_t *>([t baseCpuPtr]);
        if (!base) return;
        const NSUInteger lvls = std::min<NSUInteger>(t->_mipmapLevelCount, 16);
        const PhxFormatInfo &fi = t->_fmtInfo;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        for (NSUInteger l = 1; l < lvls; l++) {
            const NSUInteger sw = t->_mipWidth[l - 1], sh = t->_mipHeight[l - 1], sbpr = t->_mipBpr[l - 1];
            const NSUInteger dw = t->_mipWidth[l], dh = t->_mipHeight[l], dbpr = t->_mipBpr[l];
            const uint8_t *src = base + t->_mipOffset[l - 1];
            uint8_t *dst = base + t->_mipOffset[l];
            const size_t stripes = (dh >= 64u && dw * dh >= 32768u) ? 8u : 1u;

            auto runRows = [&](void (^work)(NSUInteger y0, NSUInteger y1)) {
                if (stripes > 1u) {
                    dispatch_apply(stripes, q, ^(size_t s) {
                        const NSUInteger y0 = (dh * s) / stripes;
                        const NSUInteger y1 = (dh * (s + 1u)) / stripes;
                        if (y0 < y1) work(y0, y1);
                    });
                } else {
                    work(0, dh);
                }
            };

            if (fi.bytesPerPixel == 4 && fi.cbFormat == V_028C70_COLOR_8_8_8_8) {
                runRows(^(NSUInteger y0, NSUInteger y1) {
#if defined(__x86_64__) && defined(__AVX2__)
                    const __m256i kTwo16 = _mm256_set1_epi16(2);
                    const __m256i kOddMask = _mm256_setr_epi8(
                        0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15,
                        0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15);
#endif
                    for (NSUInteger y = y0; y < y1; y++) {
                        const NSUInteger sy0 = (y * 2 < sh) ? (y * 2) : (sh - 1);
                        const NSUInteger sy1 = (y * 2 + 1 < sh) ? (y * 2 + 1) : (sh - 1);
                        const uint32_t *r0 = reinterpret_cast<const uint32_t *>(src + sy0 * sbpr);
                        const uint32_t *r1 = reinterpret_cast<const uint32_t *>(src + sy1 * sbpr);
                        uint32_t *dr = reinterpret_cast<uint32_t *>(dst + y * dbpr);
                        const NSUInteger fastW = (sw >= 2) ? std::min<NSUInteger>(dw, sw / 2) : 0;
                        NSUInteger x = 0;
#if defined(__x86_64__) && defined(__AVX2__)
                        for (; x + 4u <= fastW; x += 4u) {
                            // Load 8 pixels (32B) from each source row; shuffle to group even/odd pixels per 128b lane
                            __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + x * 2)), kOddMask);
                            __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(r1 + x * 2)), kOddMask);
                            // Low 64b of each 128b lane = even pixels (0,2 | 4,6); high 64b = odd pixels (1,3 | 5,7)
                            __m128i e0 = _mm_unpacklo_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
                            __m128i o0 = _mm_unpackhi_epi64(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
                            __m128i e1 = _mm_unpacklo_epi64(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
                            __m128i o1 = _mm_unpackhi_epi64(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
                            __m256i s = _mm256_add_epi16(
                                _mm256_add_epi16(_mm256_cvtepu8_epi16(e0), _mm256_cvtepu8_epi16(o0)),
                                _mm256_add_epi16(_mm256_cvtepu8_epi16(e1), _mm256_cvtepu8_epi16(o1)));
                            __m256i avg16 = _mm256_srli_epi16(_mm256_add_epi16(s, kTwo16), 2);
                            __m128i lo = _mm256_castsi256_si128(avg16);
                            __m128i hi = _mm256_extracti128_si256(avg16, 1);
                            _mm_storeu_si128(reinterpret_cast<__m128i *>(dr + x), _mm_packus_epi16(lo, hi));
                        }
#endif
                        for (; x < fastW; x++) {
                            const uint32_t p00 = r0[x * 2], p01 = r0[x * 2 + 1];
                            const uint32_t p10 = r1[x * 2], p11 = r1[x * 2 + 1];
                            const uint32_t rb = ((p00 & 0x00FF00FFu) + (p01 & 0x00FF00FFu) +
                                                 (p10 & 0x00FF00FFu) + (p11 & 0x00FF00FFu) + 0x00020002u) >> 2;
                            const uint32_t ag = (((p00 >> 8) & 0x00FF00FFu) + ((p01 >> 8) & 0x00FF00FFu) +
                                                 ((p10 >> 8) & 0x00FF00FFu) + ((p11 >> 8) & 0x00FF00FFu) + 0x00020002u) >> 2;
                            dr[x] = (rb & 0x00FF00FFu) | ((ag & 0x00FF00FFu) << 8);
                        }
                        for (NSUInteger x2 = fastW; x2 < dw; x2++) {
                            const NSUInteger sx0 = std::min(x2 * 2, sw - 1), sx1 = std::min(x2 * 2 + 1, sw - 1);
                            const uint32_t p00 = r0[sx0], p01 = r0[sx1], p10 = r1[sx0], p11 = r1[sx1];
                            const uint32_t rb = ((p00 & 0x00FF00FFu) + (p01 & 0x00FF00FFu) +
                                                 (p10 & 0x00FF00FFu) + (p11 & 0x00FF00FFu) + 0x00020002u) >> 2;
                            const uint32_t ag = (((p00 >> 8) & 0x00FF00FFu) + ((p01 >> 8) & 0x00FF00FFu) +
                                                 ((p10 >> 8) & 0x00FF00FFu) + ((p11 >> 8) & 0x00FF00FFu) + 0x00020002u) >> 2;
                            dr[x2] = (rb & 0x00FF00FFu) | ((ag & 0x00FF00FFu) << 8);
                        }
                    }
                });
            } else if (fi.bytesPerPixel == 4 && fi.cbFormat == V_028C70_COLOR_2_10_10_10) {
                runRows(^(NSUInteger y0, NSUInteger y1) {
                    for (NSUInteger y = y0; y < y1; y++) {
                        const NSUInteger sy0 = (y * 2 < sh) ? (y * 2) : (sh - 1);
                        const NSUInteger sy1 = (y * 2 + 1 < sh) ? (y * 2 + 1) : (sh - 1);
                        const uint32_t *r0 = reinterpret_cast<const uint32_t *>(src + sy0 * sbpr);
                        const uint32_t *r1 = reinterpret_cast<const uint32_t *>(src + sy1 * sbpr);
                        uint32_t *dr = reinterpret_cast<uint32_t *>(dst + y * dbpr);
                        for (NSUInteger x = 0; x < dw; x++) {
                            const NSUInteger sx0 = (x * 2 < sw) ? (x * 2) : (sw - 1);
                            const NSUInteger sx1 = (x * 2 + 1 < sw) ? (x * 2 + 1) : (sw - 1);
                            const uint32_t p00 = r0[sx0], p01 = r0[sx1], p10 = r1[sx0], p11 = r1[sx1];
                            const uint32_t c0 = ((p00 & 0x3FFu) + (p01 & 0x3FFu) + (p10 & 0x3FFu) + (p11 & 0x3FFu) + 2u) >> 2;
                            const uint32_t c1 = (((p00 >> 10) & 0x3FFu) + ((p01 >> 10) & 0x3FFu) +
                                                 ((p10 >> 10) & 0x3FFu) + ((p11 >> 10) & 0x3FFu) + 2u) >> 2;
                            const uint32_t c2 = (((p00 >> 20) & 0x3FFu) + ((p01 >> 20) & 0x3FFu) +
                                                 ((p10 >> 20) & 0x3FFu) + ((p11 >> 20) & 0x3FFu) + 2u) >> 2;
                            const uint32_t a  = (((p00 >> 30) & 0x3u) + ((p01 >> 30) & 0x3u) +
                                                 ((p10 >> 30) & 0x3u) + ((p11 >> 30) & 0x3u) + 2u) >> 2;
                            dr[x] = (c0 & 0x3FFu) | ((c1 & 0x3FFu) << 10) | ((c2 & 0x3FFu) << 20) | ((a & 0x3u) << 30);
                        }
                    }
                });
            } else if (fi.bytesPerPixel == 8 && fi.cbFormat == V_028C70_COLOR_16_16_16_16) {
                const bool isF16 = (fi.cbNumberType == V_028C70_NUMBER_FLOAT);
                runRows(^(NSUInteger y0, NSUInteger y1) {
#if defined(__x86_64__) && defined(__F16C__)
                    const __m128 kQuarter = _mm_set1_ps(0.25f);
#endif
                    for (NSUInteger y = y0; y < y1; y++) {
                        const NSUInteger sy0 = (y * 2 < sh) ? (y * 2) : (sh - 1);
                        const NSUInteger sy1 = (y * 2 + 1 < sh) ? (y * 2 + 1) : (sh - 1);
                        const uint64_t *r0 = reinterpret_cast<const uint64_t *>(src + sy0 * sbpr);
                        const uint64_t *r1 = reinterpret_cast<const uint64_t *>(src + sy1 * sbpr);
                        uint64_t *dr = reinterpret_cast<uint64_t *>(dst + y * dbpr);
                        if (isF16) {
                            for (NSUInteger x = 0; x < dw; x++) {
                                const NSUInteger sx0 = (x * 2 < sw) ? (x * 2) : (sw - 1);
                                const NSUInteger sx1 = (x * 2 + 1 < sw) ? (x * 2 + 1) : (sw - 1);
#if defined(__x86_64__) && defined(__F16C__)
                                __m128 f00 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(r0[sx0])));
                                __m128 f01 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(r0[sx1])));
                                __m128 f10 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(r1[sx0])));
                                __m128 f11 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(r1[sx1])));
                                __m128 avg = _mm_mul_ps(_mm_add_ps(_mm_add_ps(f00, f01), _mm_add_ps(f10, f11)), kQuarter);
                                dr[x] = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_cvtps_ph(avg, _MM_FROUND_TO_NEAREST_INT)));
#else
                                const __fp16 *p00 = reinterpret_cast<const __fp16 *>(&r0[sx0]);
                                const __fp16 *p01 = reinterpret_cast<const __fp16 *>(&r0[sx1]);
                                const __fp16 *p10 = reinterpret_cast<const __fp16 *>(&r1[sx0]);
                                const __fp16 *p11 = reinterpret_cast<const __fp16 *>(&r1[sx1]);
                                __fp16 *dp = reinterpret_cast<__fp16 *>(&dr[x]);
                                for (int c = 0; c < 4; c++)
                                    dp[c] = static_cast<__fp16>((float(p00[c]) + float(p01[c]) + float(p10[c]) + float(p11[c])) * 0.25f);
#endif
                            }
                        } else {
                            for (NSUInteger x = 0; x < dw; x++) {
                                const NSUInteger sx0 = (x * 2 < sw) ? (x * 2) : (sw - 1);
                                const NSUInteger sx1 = (x * 2 + 1 < sw) ? (x * 2 + 1) : (sw - 1);
                                const uint16_t *p00 = reinterpret_cast<const uint16_t *>(&r0[sx0]);
                                const uint16_t *p01 = reinterpret_cast<const uint16_t *>(&r0[sx1]);
                                const uint16_t *p10 = reinterpret_cast<const uint16_t *>(&r1[sx0]);
                                const uint16_t *p11 = reinterpret_cast<const uint16_t *>(&r1[sx1]);
                                uint16_t *dp = reinterpret_cast<uint16_t *>(&dr[x]);
                                for (int c = 0; c < 4; c++)
                                    dp[c] = static_cast<uint16_t>((uint32_t(p00[c]) + p01[c] + p10[c] + p11[c] + 2u) >> 2);
                            }
                        }
                    }
                });
            } else {
                const uint32_t bpp = fi.bytesPerPixel ?: 4u;
                runRows(^(NSUInteger y0, NSUInteger y1) {
                    for (NSUInteger y = y0; y < y1; y++) {
                        const uint8_t *r0 = src + ((y * 2 < sh) ? (y * 2) : (sh - 1)) * sbpr;
                        uint8_t *dr = dst + y * dbpr;
                        if (bpp == 4) {
                            const uint32_t *s32 = reinterpret_cast<const uint32_t *>(r0);
                            uint32_t *d32 = reinterpret_cast<uint32_t *>(dr);
                            for (NSUInteger x = 0; x < dw; x++) d32[x] = s32[(x * 2 < sw) ? (x * 2) : (sw - 1)];
                        } else if (bpp == 2) {
                            const uint16_t *s16 = reinterpret_cast<const uint16_t *>(r0);
                            uint16_t *d16 = reinterpret_cast<uint16_t *>(dr);
                            for (NSUInteger x = 0; x < dw; x++) d16[x] = s16[(x * 2 < sw) ? (x * 2) : (sw - 1)];
                        } else if (bpp == 1) {
                            for (NSUInteger x = 0; x < dw; x++) dr[x] = r0[(x * 2 < sw) ? (x * 2) : (sw - 1)];
                        } else if (bpp == 8) {
                            const uint64_t *s64 = reinterpret_cast<const uint64_t *>(r0);
                            uint64_t *d64 = reinterpret_cast<uint64_t *>(dr);
                            for (NSUInteger x = 0; x < dw; x++) d64[x] = s64[(x * 2 < sw) ? (x * 2) : (sw - 1)];
                        } else {
                            for (NSUInteger x = 0; x < dw; x++)
                                std::memcpy(dr + x * bpp, r0 + ((x * 2 < sw) ? (x * 2) : (sw - 1)) * bpp, bpp);
                        }
                    }
                });
            }
        }
    }];
}
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
// MTLBlitCommandEncoderSPI
- (void)copyFromTexture:(id<MTLTexture>)src sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
           sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)sz
              toTexture:(id<MTLTexture>)dst destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
      destinationOrigin:(MTLOrigin)doOrig options:(NSUInteger)opts {
    (void)opts;
    [self copyFromTexture:src sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:sz
                toTexture:dst destinationSlice:ds destinationLevel:dl destinationOrigin:doOrig];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern {
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>(buffer);
    if (!b || !range.length || !_cb) return;
    [_cb->_retainedObjects addObject:b];
    [_cb appendCpuAction:"BLIT_FILLB4" block:[b, range, pattern]() {
        if (!b->_cpuPtr) return;
        uint32_t *dst = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(b->_cpuPtr) + range.location);
        const NSUInteger n = range.length / 4;
        for (NSUInteger i = 0; i < n; i++) dst[i] = pattern;
    }];
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice
             region:(MTLRegion)region bytes:(const void *)bytes length:(NSUInteger)length {
    (void)level; (void)slice;
    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>(texture);
    if (!t || !bytes || !length || !_cb) return;
    const uint32_t bpp = t->_fmtInfo.bytesPerPixel;
    if (length < bpp || bpp > 16) return;
    uint8_t pat[16]{};
    std::memcpy(pat, bytes, bpp);
    [_cb->_retainedObjects addObject:t];
    [_cb appendCpuAction:"BLIT_FILLT" block:[t, region, pat, bpp]() {
        uint8_t *base = static_cast<uint8_t *>([t baseCpuPtr]);
        if (!base) return;
        for (NSUInteger y = 0; y < region.size.height; y++) {
            uint8_t *row = base + (region.origin.y + y) * t->_bytesPerRow + region.origin.x * bpp;
            for (NSUInteger x = 0; x < region.size.width; x++)
                std::memcpy(row + x * bpp, pat, bpp);
        }
    }];
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice
             region:(MTLRegion)region color:(MTLClearColor)cc {
    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>(texture);
    if (!t) return;
    auto clamp8 = [](double v) -> uint8_t { return v <= 0.0 ? 0 : (v >= 1.0 ? 255 : static_cast<uint8_t>(v * 255.0 + 0.5)); };
    const uint8_t r = clamp8(cc.red), g = clamp8(cc.green), b = clamp8(cc.blue), a = clamp8(cc.alpha);
    const bool bgra = (t->_fmtInfo.cbCompSwap == 1u);
    const uint32_t px = bgra
        ? (uint32_t(b) | (uint32_t(g) << 8) | (uint32_t(r) << 16) | (uint32_t(a) << 24))
        : (uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (uint32_t(a) << 24));
    [self fillTexture:texture level:level slice:slice region:region bytes:&px length:sizeof(px)];
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice
             region:(MTLRegion)region color:(MTLClearColor)cc pixelFormat:(MTLPixelFormat)pf {
    (void)pf;
    [self fillTexture:texture level:level slice:slice region:region color:cc];
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)t { (void)t; }
- (void)invalidateCompressedTexture:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
- (void)optimizeContentsForTexture:(id<MTLTexture>)t readAccessPattern:(NSInteger)p readAccessor:(NSInteger)a { (void)t; (void)p; (void)a; }
- (void)optimizeContentsForTexture:(id<MTLTexture>)t readAccessPattern:(NSInteger)p readAccessor:(NSInteger)a slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)p; (void)a; (void)s; (void)l; }
- (void)endEncoding {}
@end

// ---- Command Buffer & Queue Implementation ------------------------------------------------------

@implementation PhxMTLPluginCommandBuffer
- (id<MTLDevice>)device { return _dev; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (BOOL)retainedReferences { return YES; }
- (MTLCommandBufferStatus)status { return _statusAtomic.load(std::memory_order_acquire); }
- (NSError *)error { return _error; }
- (CFTimeInterval)kernelStartTime { return static_cast<double>(_gpuStartNs) * 1e-9; }
- (CFTimeInterval)kernelEndTime   { return static_cast<double>(_gpuEndNs)   * 1e-9; }
- (CFTimeInterval)GPUStartTime    { return static_cast<double>(_gpuStartNs) * 1e-9; }
- (CFTimeInterval)GPUEndTime      { return static_cast<double>(_gpuEndNs)   * 1e-9; }

- (void)appendCpuAction:(std::string)desc block:(std::function<void()>)fn {
    PhxCmdOp op;
    op.kind = PhxCmdOp::Kind::CpuAction;
    op.cpuFn = std::move(fn);
    op.cpuDesc = std::move(desc);
    _ops.push_back(std::move(op));
}

- (void)beginPassForRing:(uint32_t)ring {
    if (_hasActivePass) [self finishActivePass];
    // Sub-allocate passes sequentially from a pooled 2 MiB IB arena (eliminates per-pass kernel BO alloc + bzero!)
    const uint32_t alignBase = (_ibBaseDw + _ibDwords + 63u) & ~63u;
    if (!_activeIbBo || (alignBase + 65536u) * 4u > _activeIbBo->_length) {
        PhxMTLPluginBuffer *ib = [PhxMTLPluginBuffer new];
        ib->_dev = _dev;
        ib->_length = 2097152; // 2 MiB IB arena (524288 dwords)
        ib->_isExec = YES;
        if (![_dev allocBoSize:2097152 executable:YES zero:NO handleOut:&ib->_handle gpuVaOut:&ib->_gpuAddress
                     cpuPtrOut:&ib->_cpuPtr actualSizeOut:&ib->_allocSize])
            return;
        _activeIbBo = ib;
        [_retainedObjects addObject:ib];
        _ibBaseDw = 0;
    } else {
        _ibBaseDw = alignBase;
    }
    _activeRing = ring;
    _ibDwords = 0;
    _passDrawCount = 0;
    _passLastOp.clear();
    _passOps.clear();
    _passPsos.clear();
    _passCsPsos.clear();
    _passStagingCopyBacks.clear();
    _passLastPso = nil;
    void *mCpu = nullptr;
    _passMarkerVa = [self allocScratchBytes:16 align:16 cpuOut:&mCpu];
    _passMarkerCpu = static_cast<uint32_t *>(mCpu);
    if (_passMarkerCpu) *_passMarkerCpu = 0xBAD00000u;
    _passColorTex = nil;
    _passColorTex1 = nil;
    _passTex0 = nil;
    _hasActivePass = YES;
    _ibGfxPreambleDone = NO;
    _ibLastGsOutPrim = V_028A6C_TRISTRIP;
}

- (void)finishActivePass {
    if (!_hasActivePass || !_activeIbBo) return;
    if (_ibDwords > 0) {
        while (_activeRing == PHX_RING_GFX && (_ibDwords & 7u))
            [self emitDw:0xFFFF1000u];
        const uint64_t passVa = _activeIbBo.gpuAddress + static_cast<uint64_t>(_ibBaseDw) * 4ull;
        PhxCmdOp op;
        op.kind = PhxCmdOp::Kind::GpuPass;
        op.pass = { _activeRing, _activeIbBo, passVa, _ibDwords, _passDrawCount, _passLastOp,
                    std::move(_passOps), _passLastPso, std::move(_passPsos), std::move(_passCsPsos),
                    _passMarkerCpu, _passColorTex, _passColorTex1, _passTex0 };
        _ops.push_back(std::move(op));
    }
    for (const auto &cbk : _passStagingCopyBacks) {
        PhxMTLPluginTexture *dstTex = cbk.dstTex;
        PhxMTLPluginBuffer *srcBo = cbk.srcBo;
        const uint32_t srcBpr = cbk.srcBpr;
        [self appendCpuAction:"STAGE_COPYBACK_TEX" block:[dstTex, srcBo, srcBpr]() {
            if (dstTex && [dstTex baseCpuPtr] && dstTex->_backing && srcBo && srcBo->_cpuPtr) {
                IOSurfaceRef surf = dstTex->_iosurface;
                if (surf) IOSurfaceLock(surf, 0, nullptr);
                const NSUInteger totalH = (dstTex->_textureType == MTLTextureType3D)
                                              ? (dstTex->_height * (dstTex->_depth ?: 1))
                                              : ((dstTex->_textureType == MTLTextureType2DArray)
                                                     ? (dstTex->_height * (dstTex->_arrayLength ?: 1))
                                                     : dstTex->_height);
                const size_t avail = (dstTex->_backing->_allocSize > dstTex->_bufferOffset)
                                         ? static_cast<size_t>(dstTex->_backing->_allocSize - dstTex->_bufferOffset) : 0u;
                const size_t rowCopy = std::min<size_t>(dstTex->_width * (dstTex->_fmtInfo.bytesPerPixel ?: 4u), dstTex->_bytesPerRow);
                const uint8_t *src = static_cast<const uint8_t *>(srcBo->_cpuPtr);
                uint8_t *dst = static_cast<uint8_t *>([dstTex baseCpuPtr]);
                const size_t dstBpr = dstTex->_bytesPerRow;
                NSUInteger safeH = 0;
                if (dstBpr > 0 && avail >= rowCopy)
                    safeH = std::min<NSUInteger>(totalH, (avail - rowCopy) / dstBpr + 1u);
                const bool contig = (srcBpr == dstBpr && rowCopy == srcBpr);
                if (rowCopy * safeH >= 512u * 1024u && safeH >= 128u) {
                    const size_t stripes = 8u;
                    dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                        const NSUInteger y0 = (safeH * s) / stripes;
                        const NSUInteger y1 = (safeH * (s + 1u)) / stripes;
                        if (y0 >= y1) return;
                        if (contig) {
                            std::memcpy(dst + y0 * dstBpr, src + y0 * srcBpr, (y1 - y0) * srcBpr);
                        } else {
                            for (NSUInteger y = y0; y < y1; y++)
                                std::memcpy(dst + y * dstBpr, src + y * srcBpr, rowCopy);
                        }
                    });
                } else if (contig && safeH > 0) {
                    std::memcpy(dst, src, safeH * srcBpr);
                } else {
                    for (NSUInteger y = 0; y < safeH; y++)
                        std::memcpy(dst + y * dstBpr, src + y * srcBpr, rowCopy);
                }
                if (surf) IOSurfaceUnlock(surf, 0, nullptr);
            }
        }];
    }
    _passStagingCopyBacks.clear();
    _stagedTextures.clear();
    _ibBaseDw += _ibDwords;
    _ibDwords = 0;
    _passDrawCount = 0;
    _passLastOp.clear();
    _passOps.clear();
    _passPsos.clear();
    _passCsPsos.clear();
    _passLastPso = nil;
    _passMarkerVa = 0;
    _passMarkerCpu = nullptr;
    _passColorTex = nil;
    _passColorTex1 = nil;
    _passTex0 = nil;
    _hasActivePass = NO;
    _ibGfxPreambleDone = NO;
}

- (void)emitDw:(uint32_t)v {
    if (!_activeIbBo || !_activeIbBo->_cpuPtr) return;
    const uint32_t pos = _ibBaseDw + _ibDwords;
    if (static_cast<uint64_t>(pos) * 4ull + 4ull > _activeIbBo->_length) return;
    static_cast<uint32_t *>(_activeIbBo->_cpuPtr)[pos] = v;
    _ibDwords++;
}

- (uint64_t)allocScratchBytes:(uint32_t)bytes align:(uint32_t)align cpuOut:(void **)cpuOut {
    uint32_t off = (_scratchOff + align - 1u) & ~(align - 1u);
    if (!_scratchBo || off + bytes > _scratchBo->_length) {
        const NSUInteger newLen = (bytes + 4095u > 524288u) ? ((bytes + 4095u) & ~4095u) : 524288u;
        PhxMTLPluginBuffer *b = [PhxMTLPluginBuffer new];
        b->_dev = _dev;
        b->_length = newLen;
        b->_options = MTLResourceStorageModeShared;
        if ([_dev allocBoSize:newLen executable:NO zero:NO handleOut:&b->_handle gpuVaOut:&b->_gpuAddress
                    cpuPtrOut:&b->_cpuPtr actualSizeOut:&b->_allocSize]) {
            _scratchBo = b;
            [_retainedObjects addObject:b];
        } else {
            _scratchBo = nil;
        }
        _scratchOff = 0;
        off = 0;
    }
    if (!_scratchBo || off + bytes > _scratchBo->_length) {
        if (cpuOut) *cpuOut = nullptr;
        return 0;
    }
    _scratchOff = off + bytes;
    if (cpuOut) *cpuOut = static_cast<uint8_t *>(_scratchBo->_cpuPtr) + off;
    return _scratchBo->_gpuAddress + off;
}

// AMD GFX11 hardware requires ALL SW_LINEAR image descriptors (SQ_IMG_RSRC) to have
// 256-byte aligned base VA and 256-byte aligned row pitch (bytesPerRow % 256 == 0),
// and backing allocation >= bytesPerRow * height. macOS IOSurface & CoreImage frequently
// pass 64-byte aligned rows (e.g. 88x88 RGBA16F -> bpr=704), which causes GFX11 TCP to
// round stride up to 768B and overflow past the BO into the unmapped guard page!
- (const uint32_t *)alignedImgDescForTexture:(PhxMTLPluginTexture *)tex writable:(BOOL)writable {
    if (!tex) return nullptr;
    void *bk = (__bridge void *)(tex->_backing ? (id)tex->_backing : (id)tex);
    _touchedBackings.insert(bk);
    if (writable) {
        _writtenBackings.insert(bk);
        tex->_cachedStageValid = NO;
    }
    const uint64_t va = [tex baseGpuVa];
    if (!va || !tex->_width || !tex->_height) return nullptr;
    const NSUInteger totalH = (tex->_textureType == MTLTextureType3D)
                                  ? (tex->_height * (tex->_depth ?: 1))
                                  : ((tex->_textureType == MTLTextureType2DArray)
                                         ? (tex->_height * (tex->_arrayLength ?: 1))
                                         : tex->_height);
    const uint64_t rowBytes = static_cast<uint64_t>(tex->_width) * (tex->_fmtInfo.bytesPerPixel ?: 4u);
    const uint64_t needBytes = (totalH > 0)
                                   ? (static_cast<uint64_t>(tex->_bytesPerRow) * (totalH - 1u) + rowBytes)
                                   : 0ull;
    const uint64_t availBytes = (tex->_backing && tex->_backing->_allocSize > tex->_bufferOffset)
                                    ? (tex->_backing->_allocSize - tex->_bufferOffset) : 0ull;
    if (((tex->_bytesPerRow & 255u) == 0) && ((va & 255ull) == 0) && availBytes >= needBytes)
        return tex->_imgDesc;

    void *key = (__bridge void *)tex;
    auto it = _stagedTextures.find(key);
    if (it != _stagedTextures.end()) {
        if (writable && !it->second.copyBackAdded) {
            it->second.copyBackAdded = true;
            _passStagingCopyBacks.push_back({ tex, it->second.stgBo, it->second.stgBpr });
        }
        return it->second.imgDesc;
    }

    const uint32_t bpp = tex->_fmtInfo.bytesPerPixel ?: 4u;
    const uint32_t stgBpr = static_cast<uint32_t>((tex->_width * bpp + 255u) & ~255u);
    const uint32_t stgPitchPx = stgBpr / bpp;
    const size_t stgBytes = static_cast<size_t>(stgBpr) * totalH;

    // Reuse persistent per-texture staging BO for all 2D textures <= 64 MiB
    // (eliminates per-frame BO alloc/free & GPUVM TLB flush churn).
    PhxMTLPluginBuffer *stg = nil;
    if (tex->_textureType == MTLTextureType2D && stgBytes <= 64u * 1024u * 1024u) {
        if (!tex->_cachedStageBo || tex->_cachedStageBo->_length < stgBytes) {
            PhxMTLPluginBuffer *cbo = [PhxMTLPluginBuffer new];
            cbo->_dev = _dev;
            cbo->_length = stgBytes;
            cbo->_options = MTLResourceStorageModeShared;
            if (![_dev allocBoSize:stgBytes executable:NO zero:NO handleOut:&cbo->_handle gpuVaOut:&cbo->_gpuAddress
                         cpuPtrOut:&cbo->_cpuPtr actualSizeOut:&cbo->_allocSize])
                return nullptr;
            tex->_cachedStageBo = cbo;
            tex->_cachedStageValid = NO;
        }
        stg = tex->_cachedStageBo;
    } else {
        stg = [PhxMTLPluginBuffer new];
        stg->_dev = _dev;
        stg->_length = stgBytes;
        stg->_options = MTLResourceStorageModeShared;
        if (![_dev allocBoSize:stgBytes executable:NO zero:NO handleOut:&stg->_handle gpuVaOut:&stg->_gpuAddress
                     cpuPtrOut:&stg->_cpuPtr actualSizeOut:&stg->_allocSize])
            return nullptr;
    }
    [_retainedObjects addObject:stg];
    [_retainedObjects addObject:tex];
    // 1. For huge read-only CPU-decoded YCbCr video planes (pf=20/60, >= 2 MiB), skip redundant
    //    CPU memcpy when IOSurfaceGetSeed is unchanged (CVPixelBufferUnlockBaseAddress bumps seed).
    // 2. For standalone read-only non-IOSurface, non-buffer-backed 2D textures (UI icons, SF Symbols,
    //    glyph atlases, CoreImage LUTs), skip redundant per-frame CPU memcpy whenever replaceRegion:
    //    and GPU writes have not invalidated _cachedStageValid!
    const bool isLargeYcbcr = (!writable && tex->_iosurface && tex->_textureType == MTLTextureType2D &&
                               stgBytes >= 2u * 1024u * 1024u &&
                               (tex->_pixelFormat == MTLPixelFormatR16Unorm ||
                                tex->_pixelFormat == MTLPixelFormatRG16Unorm));
    const bool isStaticCpuTex = (!writable && !tex->_iosurface && !tex->_isBufferBacked &&
                                 !tex->_parentTexture && !tex->_heap &&
                                 tex->_textureType == MTLTextureType2D && stgBytes <= 64u * 1024u * 1024u);
    const uint32_t curSeed = isLargeYcbcr ? IOSurfaceGetSeed(tex->_iosurface) : 0u;
    const bool stageCacheHit = (tex->_cachedStageValid && tex->_cachedStageBo == stg &&
                                _writtenBackings.find(bk) == _writtenBackings.end() &&
                                ((isLargeYcbcr && tex->_cachedStageSeed == curSeed) || isStaticCpuTex));
    const BOOL skipInitialUpload = stageCacheHit ||
                                   (writable && (tex->_usage & MTLTextureUsageShaderWrite) != 0 &&
                                    (tex->_usage & (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget)) == 0);
    if (!skipInitialUpload) {
        if (isLargeYcbcr) {
            tex->_cachedStageSeed = curSeed;
            tex->_cachedStageValid = YES;
        } else if (isStaticCpuTex) {
            tex->_cachedStageValid = YES;
        }
        auto doStageCopy = [tex, stg, stgBpr, bpp, totalH]() {
            if (!stg || !stg->_cpuPtr) return;
            IOSurfaceRef surf = tex->_iosurface;
            if (surf) IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr);
            void *srcBase = [tex baseCpuPtr];
            if (srcBase && tex->_backing) {
                const size_t avail = (tex->_backing->_allocSize > tex->_bufferOffset)
                                         ? static_cast<size_t>(tex->_backing->_allocSize - tex->_bufferOffset) : 0u;
                const size_t rowCopy = std::min<size_t>(tex->_width * bpp, tex->_bytesPerRow);
                const size_t srcBpr = tex->_bytesPerRow;
                NSUInteger safeH = 0;
                if (srcBpr > 0 && avail >= rowCopy) {
                    safeH = std::min<NSUInteger>(totalH, (avail - rowCopy) / srcBpr + 1u);
                }
                const uint8_t *src = static_cast<const uint8_t *>(srcBase);
                uint8_t *dst = static_cast<uint8_t *>(stg->_cpuPtr);
                const bool contig = (stgBpr == srcBpr && rowCopy == stgBpr);
                if (rowCopy * safeH >= 512u * 1024u && safeH >= 128u) {
                    const size_t stripes = 8u;
                    dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                        const NSUInteger y0 = (safeH * s) / stripes;
                        const NSUInteger y1 = (safeH * (s + 1u)) / stripes;
                        if (y0 >= y1) return;
                        if (contig) {
                            std::memcpy(dst + y0 * stgBpr, src + y0 * srcBpr, (y1 - y0) * stgBpr);
                        } else {
                            for (NSUInteger y = y0; y < y1; y++)
                                std::memcpy(dst + y * stgBpr, src + y * srcBpr, rowCopy);
                        }
                    });
                } else if (contig && safeH > 0) {
                    std::memcpy(dst, src, safeH * stgBpr);
                } else {
                    for (NSUInteger y = 0; y < safeH; y++)
                        std::memcpy(dst + y * stgBpr, src + y * srcBpr, rowCopy);
                }
            }
            if (surf) IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
        };
        // If tex was NOT written by an earlier pass in this CB and has no in-flight GPU writes,
        // copy immediately while the caller's IOSurface/bytesNoCopy mapping is guaranteed live!
        if (_writtenBackings.find(bk) == _writtenBackings.end() &&
            tex->_inFlightCount.load(std::memory_order_acquire) == 0u) {
            doStageCopy();
        } else {
            if (_hasActivePass && _ibDwords > 0) [self finishActivePass];
            [self appendCpuAction:"STAGE_UPLOAD_TEX" block:std::move(doStageCopy)];
        }
    }

    PhxStagedTexEntry entry{};
    entry.stgBo = stg;
    entry.stgBpr = stgBpr;
    if (tex->_textureType == MTLTextureType3D) {
        phxFillLinear3DImgDesc(entry.imgDesc, stg.gpuAddress, static_cast<uint32_t>(tex->_width),
                               static_cast<uint32_t>(tex->_height), static_cast<uint32_t>(tex->_depth ?: 1),
                               stgPitchPx, tex->_fmtInfo);
    } else {
        phxFillLinearImgDesc(entry.imgDesc, stg.gpuAddress, static_cast<uint32_t>(tex->_width),
                             static_cast<uint32_t>(tex->_height), stgPitchPx, tex->_fmtInfo);
    }
    entry.copyBackAdded = (writable != NO);
    if (writable)
        _passStagingCopyBacks.push_back({ tex, stg, stgBpr });
    auto [insIt, _] = _stagedTextures.emplace(key, entry);
    return insIt->second.imgDesc;
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    if (!_hasActivePass || _activeRing != PHX_RING_COMPUTE ||
        !_activeIbBo || (_ibBaseDw + _ibDwords + 4096u) * 4u > _activeIbBo->_length) {
        [self beginPassForRing:PHX_RING_COMPUTE];
    }
    PhxMTLPluginComputeEncoder *enc = [PhxMTLPluginComputeEncoder new];
    enc->_cb = self;
    return enc;
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    (void)dispatchType;
    return [self computeCommandEncoder];
}

- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc {
    PhxMTLPluginRenderEncoder *enc = [PhxMTLPluginRenderEncoder new];
    enc->_cb = self;
    uint32_t gpuClearMask = 0u;
    float gpuClearColors[4][4] = {};
    // Only break the active GFX IB if switching rings, nearing IB end, or needing an intervening CPU op
    bool mustFlushBefore = (_hasActivePass && (_activeRing != PHX_RING_GFX || !_activeIbBo ||
                                               (_ibBaseDw + _ibDwords + 8192u) * 4u > _activeIbBo->_length));
    auto ensurePreCpuFlushed = [&]() {
        if (_hasActivePass) [self finishActivePass];
        mustFlushBefore = false;
    };
    if (mustFlushBefore) ensurePreCpuFlushed();

    for (uint32_t m = 0; m < 4u; m++) {
        MTLRenderPassColorAttachmentDescriptor *att = desc.colorAttachments[m];
        PhxMTLPluginTexture *rt = att ? static_cast<PhxMTLPluginTexture *>(att.texture) : nil;
        PhxMTLPluginTexture *resTex = (att && att.resolveTexture &&
            (att.storeAction == MTLStoreActionMultisampleResolve ||
             att.storeAction == MTLStoreActionStoreAndMultisampleResolve))
            ? static_cast<PhxMTLPluginTexture *>(att.resolveTexture) : nil;
        NSUInteger reqLvl = att ? att.level : 0;
        NSUInteger reqSlc = att ? att.slice : 0;
        if (rt && resTex) {
            if (att.loadAction != MTLLoadActionLoad && att.storeAction == MTLStoreActionMultisampleResolve) {
                rt = resTex;
                reqLvl = att.resolveLevel;
                reqSlc = att.resolveSlice;
                resTex = nil;
            } else {
                enc->_resolveTarget[m] = resTex;
                enc->_resolveLevel[m] = att.resolveLevel;
                enc->_resolveSlice[m] = att.resolveSlice;
                [_retainedObjects addObject:resTex];
            }
        }
        enc->_colorTarget[m] = rt;
        if (!rt) continue;

        [_retainedObjects addObject:rt];
        const NSUInteger maxL = std::min<NSUInteger>(rt->_mipmapLevelCount ?: 1, 16) - 1;
        const NSUInteger lvl = std::min<NSUInteger>(reqLvl, maxL);
        const NSUInteger slc = reqSlc;
        const NSUInteger sliceBytes = rt->_sliceBytes ?: (rt->_bytesPerRow * rt->_height * rt->_depth);
        const NSUInteger subOff = slc * sliceBytes + rt->_mipOffset[lvl];
        const uint32_t rtW = static_cast<uint32_t>(rt->_mipWidth[lvl] ?: std::max<NSUInteger>(1, rt->_width >> lvl));
        const uint32_t rtH = static_cast<uint32_t>(rt->_mipHeight[lvl] ?: std::max<NSUInteger>(1, rt->_height >> lvl));
        const uint32_t rtBpr = static_cast<uint32_t>(rt->_mipBpr[lvl] ?: rt->_bytesPerRow);
        const uint32_t rtPitchPx = static_cast<uint32_t>(rt->_mipPitchPx[lvl] ?: rt->_pitchPixels);
        const uint64_t rtVa = [rt baseGpuVa] + subOff;
        uint8_t *rtCpu = [rt baseCpuPtr] ? (static_cast<uint8_t *>([rt baseCpuPtr]) + subOff) : nullptr;
        enc->_rtLevel[m] = lvl;
        enc->_rtSlice[m] = slc;
        enc->_rtWidth[m] = rtW;
        enc->_rtHeight[m] = rtH;
        enc->_rtBpr[m] = rtBpr;
        enc->_rtPitchPx[m] = rtPitchPx;
        enc->_rtGpuVa[m] = rtVa;
        enc->_rtCpuPtr[m] = rtCpu;

        const uint64_t rtRowBytes = static_cast<uint64_t>(rtW) * (rt->_fmtInfo.bytesPerPixel ?: 4u);
        const uint64_t rtNeed = (rtH > 0) ? (static_cast<uint64_t>(rtBpr) * (rtH - 1u) + rtRowBytes) : 0ull;
        const uint64_t rtAvail = (rt->_backing && rt->_backing->_allocSize > (rt->_bufferOffset + subOff))
                                     ? (rt->_backing->_allocSize - (rt->_bufferOffset + subOff)) : 0ull;
        const bool needStage = ((((rtBpr & 255u) != 0) || ((rtVa & 255ull) != 0) || (rtAvail < rtNeed)) &&
                                rtW > 0 && rtH > 0);
        const bool doClear = (att.loadAction == MTLLoadActionClear);
        const MTLClearColor cc = att.clearColor;
        const bool canGpuClear = doClear && rtW > 0 && rtH > 0 && rt->_fmtInfo.cbFormat != 0 &&
                                 rt->_fmtInfo.cbNumberType != V_028C70_NUMBER_UINT &&
                                 rt->_fmtInfo.cbNumberType != V_028C70_NUMBER_SINT;
        auto fillTarget = [cc](uint8_t *base, NSUInteger width, NSUInteger height, NSUInteger bpr, const PhxFormatInfo &fi) {
            if (!base) return;
            auto clamp8 = [](double v) -> uint8_t {
                if (v <= 0.0) return 0;
                if (v >= 1.0) return 255;
                return static_cast<uint8_t>(v * 255.0 + 0.5);
            };
            const uint8_t r = clamp8(cc.red), g = clamp8(cc.green), b = clamp8(cc.blue), a = clamp8(cc.alpha);
            if (fi.bytesPerPixel == 4 && fi.cbFormat == V_028C70_COLOR_8_8_8_8) {
                const bool bgra = (fi.cbCompSwap == V_028C70_SWAP_ALT);
                const uint32_t px = bgra
                    ? (uint32_t(b) | (uint32_t(g) << 8) | (uint32_t(r) << 16) | (uint32_t(a) << 24))
                    : (uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (uint32_t(a) << 24));
                for (NSUInteger y = 0; y < height; y++) {
                    uint32_t *row = reinterpret_cast<uint32_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = px;
                }
            } else if (fi.bytesPerPixel == 4 && fi.cbFormat == V_028C70_COLOR_2_10_10_10) {
                auto clamp10 = [](double v) -> uint32_t {
                    if (v <= 0.0) return 0u;
                    if (v >= 1.0) return 1023u;
                    return static_cast<uint32_t>(v * 1023.0 + 0.5);
                };
                auto clamp2 = [](double v) -> uint32_t {
                    if (v <= 0.0) return 0u;
                    if (v >= 1.0) return 3u;
                    return static_cast<uint32_t>(v * 3.0 + 0.5);
                };
                const uint32_t r10 = clamp10(cc.red), g10 = clamp10(cc.green), b10 = clamp10(cc.blue), a2 = clamp2(cc.alpha);
                const bool bgra = (fi.cbCompSwap == V_028C70_SWAP_ALT);
                const uint32_t px = bgra
                    ? (b10 | (g10 << 10) | (r10 << 20) | (a2 << 30))
                    : (r10 | (g10 << 10) | (b10 << 20) | (a2 << 30));
                for (NSUInteger y = 0; y < height; y++) {
                    uint32_t *row = reinterpret_cast<uint32_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = px;
                }
            } else if (fi.bytesPerPixel == 2 && fi.cbFormat == V_028C70_COLOR_16 && fi.cbNumberType == V_028C70_NUMBER_FLOAT && cc.red != 0.0) {
                const __fp16 hr = static_cast<__fp16>(cc.red);
                uint16_t h16 = 0; std::memcpy(&h16, &hr, 2);
                for (NSUInteger y = 0; y < height; y++) {
                    uint16_t *row = reinterpret_cast<uint16_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = h16;
                }
            } else if (fi.bytesPerPixel == 4 && fi.cbFormat == V_028C70_COLOR_16_16 && fi.cbNumberType == V_028C70_NUMBER_FLOAT && (cc.red != 0.0 || cc.green != 0.0)) {
                const __fp16 hr = static_cast<__fp16>(cc.red), hg = static_cast<__fp16>(cc.green);
                uint16_t r16 = 0, g16 = 0; std::memcpy(&r16, &hr, 2); std::memcpy(&g16, &hg, 2);
                const uint32_t px = uint32_t(r16) | (uint32_t(g16) << 16);
                for (NSUInteger y = 0; y < height; y++) {
                    uint32_t *row = reinterpret_cast<uint32_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = px;
                }
            } else if (fi.bytesPerPixel == 8 && fi.cbFormat == V_028C70_COLOR_16_16_16_16 && fi.cbNumberType == V_028C70_NUMBER_FLOAT &&
                       (cc.red != 0.0 || cc.green != 0.0 || cc.blue != 0.0 || cc.alpha != 0.0)) {
                const __fp16 hr = static_cast<__fp16>(cc.red), hg = static_cast<__fp16>(cc.green),
                             hb = static_cast<__fp16>(cc.blue), ha = static_cast<__fp16>(cc.alpha);
                uint16_t px[4];
                std::memcpy(&px[0], &hr, 2); std::memcpy(&px[1], &hg, 2);
                std::memcpy(&px[2], &hb, 2); std::memcpy(&px[3], &ha, 2);
                uint64_t px64 = 0; std::memcpy(&px64, px, 8);
                for (NSUInteger y = 0; y < height; y++) {
                    uint64_t *row = reinterpret_cast<uint64_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = px64;
                }
            } else if (fi.bytesPerPixel == 8 && fi.cbFormat == V_028C70_COLOR_16_16_16_16 && fi.cbNumberType == V_028C70_NUMBER_UNORM &&
                       (cc.red != 0.0 || cc.green != 0.0 || cc.blue != 0.0 || cc.alpha != 0.0)) {
                auto clamp16 = [](double v) -> uint16_t {
                    if (v <= 0.0) return 0u;
                    if (v >= 1.0) return 65535u;
                    return static_cast<uint16_t>(v * 65535.0 + 0.5);
                };
                uint16_t px[4] = { clamp16(cc.red), clamp16(cc.green), clamp16(cc.blue), clamp16(cc.alpha) };
                uint64_t px64 = 0; std::memcpy(&px64, px, 8);
                for (NSUInteger y = 0; y < height; y++) {
                    uint64_t *row = reinterpret_cast<uint64_t *>(base + y * bpr);
                    for (NSUInteger x = 0; x < width; x++) row[x] = px64;
                }
            } else {
                const size_t total = bpr * height;
                if (total >= 1024u * 1024u) {
                    const size_t stripes = 8u;
                    dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                        const size_t o0 = (total * s) / stripes;
                        const size_t o1 = (total * (s + 1u)) / stripes;
                        if (o0 < o1) std::memset(base + o0, 0, o1 - o0);
                    });
                } else {
                    std::memset(base, 0, total);
                }
            }
        };

        void *rtBk = (__bridge void *)(rt->_backing ? (id)rt->_backing : (id)rt);
        _touchedBackings.insert(rtBk);
        _writtenBackings.insert(rtBk);
        rt->_cachedStageValid = NO;

        if (needStage) {
            const uint32_t bpp = rt->_fmtInfo.bytesPerPixel ?: 4u;
            const uint32_t stgBpr = static_cast<uint32_t>((rtW * bpp + 255u) & ~255u);
            const size_t stgBytes = static_cast<size_t>(stgBpr) * rtH;
            PhxMTLPluginBuffer *stg = nil;
            BOOL stgOk = NO;
            if (rt->_textureType == MTLTextureType2D && lvl == 0 && stgBytes <= 64u * 1024u * 1024u) {
                if (!rt->_cachedStageBo || rt->_cachedStageBo->_length < stgBytes) {
                    PhxMTLPluginBuffer *cbo = [PhxMTLPluginBuffer new];
                    cbo->_dev = _dev;
                    cbo->_length = stgBytes;
                    cbo->_options = MTLResourceStorageModeShared;
                    if ([_dev allocBoSize:stgBytes executable:NO zero:NO handleOut:&cbo->_handle gpuVaOut:&cbo->_gpuAddress
                                cpuPtrOut:&cbo->_cpuPtr actualSizeOut:&cbo->_allocSize]) {
                        rt->_cachedStageBo = cbo;
                    }
                }
                stg = rt->_cachedStageBo;
                stgOk = (stg != nil);
            } else {
                stg = [PhxMTLPluginBuffer new];
                stg->_dev = _dev;
                stg->_length = stgBytes;
                stg->_options = MTLResourceStorageModeShared;
                stgOk = [_dev allocBoSize:stgBytes executable:NO zero:NO handleOut:&stg->_handle gpuVaOut:&stg->_gpuAddress
                                cpuPtrOut:&stg->_cpuPtr actualSizeOut:&stg->_allocSize];
            }
            if (stgOk) {
                enc->_cbStagingBo[m] = stg;
                enc->_cbStagingBpr[m] = stgBpr;
                enc->_cbStagingPitchPx[m] = stgBpr / bpp;
                enc->_cbStagingStore[m] = (att.storeAction != MTLStoreActionDontCare);
                [_retainedObjects addObject:stg];
                if (doClear) {
                    if (canGpuClear) {
                        gpuClearMask |= (1u << m);
                        gpuClearColors[m][0] = static_cast<float>(cc.red);
                        gpuClearColors[m][1] = static_cast<float>(cc.green);
                        gpuClearColors[m][2] = static_cast<float>(cc.blue);
                        gpuClearColors[m][3] = static_cast<float>(cc.alpha);
                    } else {
                        ensurePreCpuFlushed();
                        char d[96];
                        std::snprintf(d, sizeof(d), "CLEAR_STG[%u] %ux%u L%lu pf=%lu", m, rtW, rtH, (unsigned long)lvl, (unsigned long)rt->_pixelFormat);
                        [self appendCpuAction:d block:[rt, stg, stgBpr, rtW, rtH, fillTarget]() {
                            fillTarget(static_cast<uint8_t *>(stg->_cpuPtr), rtW, rtH, stgBpr, rt->_fmtInfo);
                        }];
                    }
                } else {
                    ensurePreCpuFlushed();
                    [self appendCpuAction:"STAGE_LOAD_RT" block:[rt, stg, stgBpr, bpp, rtCpu, rtW, rtH, rtBpr]() {
                        if (rtCpu && stg->_cpuPtr && rt && rt->_backing) {
                            IOSurfaceRef surf = rt->_iosurface;
                            if (surf) IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr);
                            const size_t rowCopy = std::min<size_t>(static_cast<size_t>(rtW) * bpp, rtBpr);
                            const uint8_t *src = rtCpu;
                            const uint8_t *bkEnd = static_cast<const uint8_t *>(rt->_backing->_cpuPtr) + rt->_backing->_allocSize;
                            uint8_t *dst = static_cast<uint8_t *>(stg->_cpuPtr);
                            if (rowCopy * rtH >= 256u * 1024u && rtH >= 64u) {
                                const size_t stripes = 8u;
                                dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                                    const uint32_t y0 = static_cast<uint32_t>((rtH * s) / stripes);
                                    const uint32_t y1 = static_cast<uint32_t>((rtH * (s + 1u)) / stripes);
                                    for (uint32_t y = y0; y < y1; y++) {
                                        const uint8_t *rowSrc = src + y * rtBpr;
                                        if (rowSrc + rowCopy <= bkEnd)
                                            std::memcpy(dst + y * stgBpr, rowSrc, rowCopy);
                                    }
                                });
                            } else {
                                for (uint32_t y = 0; y < rtH; y++) {
                                    const uint8_t *rowSrc = src + y * rtBpr;
                                    if (rowSrc + rowCopy <= bkEnd)
                                        std::memcpy(dst + y * stgBpr, rowSrc, rowCopy);
                                }
                            }
                            if (surf) IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
                        }
                    }];
                }
                if (lvl == 0 && slc == 0) {
                    PhxStagedTexEntry entry{};
                    entry.stgBo = stg;
                    entry.stgBpr = stgBpr;
                    phxFillLinearImgDesc(entry.imgDesc, stg.gpuAddress, rtW, rtH, enc->_cbStagingPitchPx[m], rt->_fmtInfo);
                    entry.copyBackAdded = enc->_cbStagingStore[m] != NO;
                    _stagedTextures[(__bridge void *)rt] = entry;
                }
            }
        } else if (doClear) {
            if (canGpuClear) {
                gpuClearMask |= (1u << m);
                gpuClearColors[m][0] = static_cast<float>(cc.red);
                gpuClearColors[m][1] = static_cast<float>(cc.green);
                gpuClearColors[m][2] = static_cast<float>(cc.blue);
                gpuClearColors[m][3] = static_cast<float>(cc.alpha);
            } else {
                ensurePreCpuFlushed();
                char d[96];
                std::snprintf(d, sizeof(d), "CLEAR[%u] %ux%u L%lu pf=%lu", m, rtW, rtH, (unsigned long)lvl, (unsigned long)rt->_pixelFormat);
                [self appendCpuAction:d block:[rt, rtCpu, rtW, rtH, rtBpr, fillTarget]() {
                    fillTarget(rtCpu, rtW, rtH, rtBpr, rt->_fmtInfo);
                }];
            }
        }
    }

    // Hardware Depth & Stencil attachments (SW_64KB_Z_X)
    MTLRenderPassDepthAttachmentDescriptor *dAtt = desc.depthAttachment;
    if (dAtt && dAtt.texture) {
        PhxMTLPluginTexture *dt = static_cast<PhxMTLPluginTexture *>(dAtt.texture);
        if ([dt ensureDbBackingNeedsZ:YES needsStencil:NO]) {
            enc->_depthTarget = dt;
            [_retainedObjects addObject:dt];
            if (dAtt.loadAction == MTLLoadActionClear) {
                ensurePreCpuFlushed();
                const float clearZ = static_cast<float>(dAtt.clearDepth);
                const bool is16 = (dt->_pixelFormat == MTLPixelFormatDepth16Unorm);
                [self appendCpuAction:"CLEAR_Z" block:[dt, clearZ, is16]() {
                    if (!dt->_dbZAlignedCpu) return;
                    const size_t n = static_cast<size_t>(dt->_dbPaddedW) * dt->_dbPaddedH;
                    if (is16) {
                        uint16_t v = static_cast<uint16_t>(std::min(std::max(clearZ, 0.0f), 1.0f) * 65535.0f + 0.5f);
                        uint32_t pat = uint32_t(v) | (uint32_t(v) << 16);
                        uint8_t *p = static_cast<uint8_t *>(dt->_dbZAlignedCpu);
                        const size_t bytes = n * 2u;
                        if (v == 0) {
                            std::memset(p, 0, bytes);
                        } else if (bytes >= 512u * 1024u) {
                            const size_t stripes = 8u;
                            dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                                const size_t o0 = ((bytes * s) / stripes) & ~3ull;
                                const size_t o1 = (s + 1u == stripes) ? bytes : (((bytes * (s + 1u)) / stripes) & ~3ull);
                                if (o0 < o1) memset_pattern4(p + o0, &pat, o1 - o0);
                            });
                        } else {
                            memset_pattern4(p, &pat, bytes);
                        }
                    } else {
                        uint32_t u = 0; std::memcpy(&u, &clearZ, 4);
                        uint8_t *p = static_cast<uint8_t *>(dt->_dbZAlignedCpu);
                        const size_t bytes = n * 4u;
                        if (u == 0) {
                            std::memset(p, 0, bytes);
                        } else if (bytes >= 512u * 1024u) {
                            const size_t stripes = 8u;
                            dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                                const size_t o0 = ((bytes * s) / stripes) & ~3ull;
                                const size_t o1 = (s + 1u == stripes) ? bytes : (((bytes * (s + 1u)) / stripes) & ~3ull);
                                if (o0 < o1) memset_pattern4(p + o0, &u, o1 - o0);
                            });
                        } else {
                            memset_pattern4(p, &u, bytes);
                        }
                    }
                }];
            }
        }
    }
    MTLRenderPassStencilAttachmentDescriptor *sAtt = desc.stencilAttachment;
    if (sAtt && sAtt.texture) {
        PhxMTLPluginTexture *st = static_cast<PhxMTLPluginTexture *>(sAtt.texture);
        if ([st ensureDbBackingNeedsZ:NO needsStencil:YES]) {
            enc->_stencilTarget = st;
            [_retainedObjects addObject:st];
            if (sAtt.loadAction == MTLLoadActionClear) {
                ensurePreCpuFlushed();
                const uint8_t clearS = static_cast<uint8_t>(sAtt.clearStencil & 0xFFu);
                [self appendCpuAction:"CLEAR_STENCIL" block:[st, clearS]() {
                    if (!st->_dbStAlignedCpu) return;
                    std::memset(st->_dbStAlignedCpu, clearS, static_cast<size_t>(st->_dbPaddedW) * st->_dbPaddedH);
                }];
            }
        }
    }

    if (!_hasActivePass || _activeRing != PHX_RING_GFX) {
        [self beginPassForRing:PHX_RING_GFX];
    } else {
        enc->_preambleEmitted = _ibGfxPreambleDone;
        enc->_lastGsOutPrim = _ibLastGsOutPrim;
    }

    // Hardware GFX 1-triangle clear inside the same PHX_RING_GFX IB (zero CPU memset, zero ring stalls!)
    if (gpuClearMask != 0u) {
        PhxMTLPluginRenderPipeline *cPso = static_cast<PhxMTLPluginRenderPipeline *>([_dev clearColorPipeline]);
        if (cPso) {
            PhxMTLPluginTexture *svCt[4];
            PhxMTLPluginBuffer *svStg[4];
            uint32_t svW[4], svH[4], svPitch[4], svBpr[4], svStgPitch[4], svStgBpr[4];
            uint64_t svVa[4];
            for (uint32_t k = 0; k < 4u; k++) {
                svCt[k] = enc->_colorTarget[k];
                svStg[k] = enc->_cbStagingBo[k];
                svW[k] = enc->_rtWidth[k];
                svH[k] = enc->_rtHeight[k];
                svPitch[k] = enc->_rtPitchPx[k];
                svBpr[k] = enc->_rtBpr[k];
                svVa[k] = enc->_rtGpuVa[k];
                svStgPitch[k] = enc->_cbStagingPitchPx[k];
                svStgBpr[k] = enc->_cbStagingBpr[k];
            }
            PhxMTLPluginTexture *svDepth = enc->_depthTarget;
            PhxMTLPluginTexture *svStencil = enc->_stencilTarget;
            enc->_depthTarget = nil;
            enc->_stencilTarget = nil;
            for (uint32_t m = 0; m < 4u; m++) {
                if (!(gpuClearMask & (1u << m)) || !svCt[m]) continue;
                for (uint32_t k = 0; k < 4u; k++) {
                    enc->_colorTarget[k] = nil;
                    enc->_cbStagingBo[k] = nil;
                }
                enc->_colorTarget[0] = svCt[m];
                enc->_cbStagingBo[0] = svStg[m];
                enc->_rtWidth[0] = svW[m];
                enc->_rtHeight[0] = svH[m];
                enc->_rtPitchPx[0] = svPitch[m];
                enc->_rtBpr[0] = svBpr[m];
                enc->_rtGpuVa[0] = svVa[m];
                enc->_cbStagingPitchPx[0] = svStgPitch[m];
                enc->_cbStagingBpr[0] = svStgBpr[m];
                enc->_pso = cPso;
                [enc invalidateEmittedState];
                [enc setFragmentBytes:gpuClearColors[m] length:16 atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            for (uint32_t k = 0; k < 4u; k++) {
                enc->_colorTarget[k] = svCt[k];
                enc->_cbStagingBo[k] = svStg[k];
                enc->_rtWidth[k] = svW[k];
                enc->_rtHeight[k] = svH[k];
                enc->_rtPitchPx[k] = svPitch[k];
                enc->_rtBpr[k] = svBpr[k];
                enc->_rtGpuVa[k] = svVa[k];
                enc->_cbStagingPitchPx[k] = svStgPitch[k];
                enc->_cbStagingBpr[k] = svStgBpr[k];
            }
            enc->_depthTarget = svDepth;
            enc->_stencilTarget = svStencil;
            enc->_pso = nil;
            enc->_fsBufBase[0] = 0;
            enc->_fsBufVa[0] = 0;
            enc->_fsBufSize[0] = 0;
            enc->_fsBufMask &= ~1u;
            [enc invalidateEmittedState];
        }
    }
    return enc;
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    if (_hasActivePass) [self finishActivePass];
    PhxMTLPluginBlitEncoder *enc = [PhxMTLPluginBlitEncoder new];
    enc->_cb = self;
    return enc;
}

- (void)enqueue {
    MTLCommandBufferStatus cur = _statusAtomic.load(std::memory_order_acquire);
    if (cur < MTLCommandBufferStatusEnqueued) {
        _status = MTLCommandBufferStatusEnqueued;
        _statusAtomic.store(MTLCommandBufferStatusEnqueued, std::memory_order_release);
    }
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (block) [_scheduledHandlers addObject:[block copy]];
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (block) [_completedHandlers addObject:[block copy]];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    [_drawables addObject:drawable];
    [_drawablePresentModes addObject:@0u];
    [_drawablePresentValues addObject:@0.0];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    if (!drawable) return;
    [_drawables addObject:drawable];
    [_drawablePresentModes addObject:@1u];
    [_drawablePresentValues addObject:@(presentationTime)];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    if (!drawable) return;
    [_drawables addObject:drawable];
    [_drawablePresentModes addObject:@2u];
    [_drawablePresentValues addObject:@(duration)];
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if ([event isKindOfClass:[PhxMTLPluginEvent class]]) {
        PhxMTLPluginEvent *ev = static_cast<PhxMTLPluginEvent *>(event);
        _signalEvents.push_back({ ev, value });
        [_retainedObjects addObject:ev];
    }
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value { (void)event; (void)value; }

- (void)commit {
    if (_hasActivePass) [self finishActivePass];
    _status = MTLCommandBufferStatusCommitted;
    _statusAtomic.store(MTLCommandBufferStatusCommitted, std::memory_order_release);
    _gpuStartNs = nowNs();

    NSArray<MTLCommandBufferHandler> *schedHandlers = [_scheduledHandlers copy];
    [_scheduledHandlers removeAllObjects];

    // Track in-flight textures so replaceRegion: / staging synchronizes only if touching an active texture
    std::vector<PhxMTLPluginTexture *> inFlightTex;
    inFlightTex.reserve(16);
    for (id obj in _retainedObjects) {
        if ([obj isKindOfClass:[PhxMTLPluginTexture class]]) {
            PhxMTLPluginTexture *pt = static_cast<PhxMTLPluginTexture *>(obj);
            pt->_inFlightCount.fetch_add(1, std::memory_order_acq_rel);
            inFlightTex.push_back(pt);
        }
    }

    PhxMTLPluginDevice *dev = _dev;
    PhxMTLPluginCommandQueue *queue = _queue;
    if (!_submitGroup) _submitGroup = dispatch_group_create();
    if (!_execGroup) _execGroup = dispatch_group_create();
    if (!_completionGroup) _completionGroup = dispatch_group_create();
    dispatch_queue_t submitQ = dev ? [dev phxExecQueue]
                                   : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_queue_t waitQ   = dev ? [dev phxWaitQueue]
                                   : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    if (dev) dev->_pendingExecCount.fetch_add(1, std::memory_order_acq_rel);

    auto inFlightVec = std::make_shared<std::vector<PhxMTLPluginTexture *>>(std::move(inFlightTex));

    dispatch_group_enter(_submitGroup);
    dispatch_group_enter(_execGroup);
    dispatch_async(submitQ, ^{
        struct ExecGuard {
            bool prev;
            ExecGuard() : prev(gPhxOnExecQueue) { gPhxOnExecQueue = true; }
            ~ExecGuard() { gPhxOnExecQueue = prev; }
        } execGuard;
        static std::atomic<uint32_t> sPassDoneLog{0};
        static std::atomic<uint32_t> sSlowCbLog{0};
        const uint64_t tCb0 = nowNs();
        uint64_t cpuTotalNs = 0, syncGpuNs = 0;
        uint32_t nCpu = 0, nSubmits = 0, totalDraws = 0, totalDwords = 0;
        std::string firstCpu, lastPassName;
        const size_t totalOps = _ops.size();

        uint64_t unwaitedSeq[PHX_RING_COUNT] = { 0, 0, 0 };
        size_t lastUnwaitedBatch = 0;
        uint32_t *lastUnwaitedMarker = nullptr;
        std::string lastUnwaitedFirstOp, lastUnwaitedLastOp;
        uint64_t tAsyncSub0 = 0;

        auto drainPriorDeviceGpu = [&]() {
            if (!dev) return;
            const uint64_t tw0 = nowNs();
            for (uint32_t r = 0; r < 2u; r++) {
                const uint64_t seq = std::max(unwaitedSeq[r], dev->_lastSubmittedSeq[r]);
                if (seq > 0) {
                    [dev waitRing:r seq:seq timeoutUs:2000000u];
                    dev->_lastSubmittedSeq[r] = 0;
                    unwaitedSeq[r] = 0;
                }
            }
            syncGpuNs += (nowNs() - tw0);
        };

        size_t i = 0;
        while (i < totalOps) {
            if (_ops[i].kind == PhxCmdOp::Kind::CpuAction) {
                drainPriorDeviceGpu();
                const uint64_t tc0 = nowNs();
                if (_ops[i].cpuFn) _ops[i].cpuFn();
                cpuTotalNs += (nowNs() - tc0);
                if (!nCpu) firstCpu = _ops[i].cpuDesc;
                nCpu++;
                i++;
                continue;
            }
            const uint32_t ring = _ops[i].pass.ring;
            size_t j = i;
            while (j < totalOps && _ops[j].kind == PhxCmdOp::Kind::GpuPass && _ops[j].pass.ring == ring) {
                totalDraws += _ops[j].pass.drawCount;
                totalDwords += _ops[j].pass.ibDwords;
                j++;
            }
            lastPassName = _ops[j - 1].pass.lastOp;
            const bool isTrailingPureGpu = (j == totalOps);

            // Cross-ring dependency (e.g. Compute -> GFX within same CB or across CBs): wait on the other ring first
            const uint32_t otherRing = (ring == PHX_RING_GFX) ? PHX_RING_COMPUTE : PHX_RING_GFX;
            if (dev && (unwaitedSeq[otherRing] > 0 || dev->_lastSubmittedSeq[otherRing] > 0)) {
                const uint64_t tw0 = nowNs();
                const uint64_t seq = std::max(unwaitedSeq[otherRing], dev->_lastSubmittedSeq[otherRing]);
                [dev waitRing:otherRing seq:seq timeoutUs:2000000u];
                dev->_lastSubmittedSeq[otherRing] = 0;
                unwaitedSeq[otherRing] = 0;
                syncGpuNs += (nowNs() - tw0);
            }

            const uint64_t tSub0 = nowNs();
            uint64_t lastSeq = 0;
            bool submitted = false;
            BOOL ok = YES;
            size_t failChunkStart = i, failChunkEnd = j;
            for (size_t k = i; k < j; ) {
                const size_t cStart = k;
                PhxIbDesc batch[PHX_MAX_SUBMIT_IBS];
                uint32_t cnt = 0;
                while (k < j && cnt < PHX_MAX_SUBMIT_IBS) {
                    batch[cnt].gpu_va = _ops[k].pass.ibVa;
                    batch[cnt].ndw    = _ops[k].pass.ibDwords;
                    batch[cnt].flags  = 0u;
                    cnt++;
                    k++;
                }
                const bool isLastChunk = (k >= j);
                nSubmits++;
                if ([dev submitRing:ring ibs:batch count:cnt seqOut:&lastSeq]) {
                    submitted = true;
                    if (dev && ring < PHX_RING_COUNT) dev->_lastSubmittedSeq[ring] = lastSeq;
                    if (isTrailingPureGpu && isLastChunk) {
                        // Pipelined fast path: IBs are queued on hardware FIFO ring -> unblock submitter NOW,
                        // and let waitQ asynchronously wait for lastSeq while CPU encodes the next CB!
                        unwaitedSeq[ring] = lastSeq;
                        lastUnwaitedBatch = j - i;
                        lastUnwaitedMarker = _ops[j - 1].pass.markerCpu;
                        lastUnwaitedFirstOp = _ops[i].pass.lastOp;
                        lastUnwaitedLastOp = _ops[j - 1].pass.lastOp;
                        tAsyncSub0 = tSub0;
                    } else {
                        if (![dev waitRing:ring seq:lastSeq timeoutUs:2000000u]) {
                            failChunkStart = cStart;
                            failChunkEnd = k;
                            ok = NO;
                            break;
                        }
                        if (dev && ring < PHX_RING_COUNT && dev->_lastSubmittedSeq[ring] == lastSeq)
                            dev->_lastSubmittedSeq[ring] = 0;
                    }
                } else {
                    failChunkStart = cStart;
                    failChunkEnd = k;
                    ok = NO;
                    break;
                }
            }
            if (!isTrailingPureGpu || !submitted) {
                if (!submitted) ok = NO;
                const uint64_t dtNs = nowNs() - tSub0;
                syncGpuNs += dtNs;
                if (!ok && submitted) {
                    const auto &fp = _ops[failChunkStart].pass;
                    const auto &lp = _ops[failChunkEnd - 1].pass;
                    const uint32_t mk = lp.markerCpu ? *lp.markerCpu : 0xDEADu;
                    os_log(OS_LOG_DEFAULT, "PhxMTL HANG_PASS ring=%u seq=%llu chunk=[%zu..%zu]/%zu mk=0x%x first=[%{public}s] last=[%{public}s]",
                           ring, (unsigned long long)lastSeq, failChunkStart - i, failChunkEnd - 1 - i, j - i,
                           mk, fp.lastOp.c_str(), lp.lastOp.c_str());
                } else if (ok && sPassDoneLog.fetch_add(1) < 5u) {
                    os_log(OS_LOG_DEFAULT, "PhxMTL PASS_DONE ring=%u seq=%llu batch=%zu dt=%lluus ok=1",
                           ring, (unsigned long long)lastSeq, j - i, (unsigned long long)(dtNs / 1000ull));
                }
            }
            i = j;
        }

        // Presentation requests are issued only after the command queue has submitted
        // this command buffer's work, preserving drawable/command-buffer ordering.
        for (NSUInteger drawableIndex = 0; drawableIndex < _drawables.count; drawableIndex++) {
            id<MTLDrawable> d = _drawables[drawableIndex];
            const NSUInteger mode = [_drawablePresentModes[drawableIndex] unsignedIntegerValue];
            const CFTimeInterval value = [_drawablePresentValues[drawableIndex] doubleValue];
            if (mode == 1u) [d presentAtTime:value];
            else if (mode == 2u) [d presentAfterMinimumDuration:value];
            else [d present];
        }
        [_drawables removeAllObjects];
        [_drawablePresentModes removeAllObjects];
        [_drawablePresentValues removeAllObjects];

        // Unblock commitAndWaitUntilSubmitted NOW — all IBs are queued in FIFO order on hardware ring
        // (and any post-GPU CPU copybacks like STAGE_COPYBACK_RT have already completed above!).
        dispatch_group_leave(_submitGroup);
        _status = MTLCommandBufferStatusScheduled;
        _statusAtomic.store(MTLCommandBufferStatusScheduled, std::memory_order_release);
        if (schedHandlers.count > 0) {
            dispatch_queue_t q = queue ? [queue phxCompletionQueue]
                                       : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_async(q, ^{
                for (MTLCommandBufferHandler h in schedHandlers) h(self);
            });
        }

        const uint64_t wSeq0 = unwaitedSeq[0];
        const uint64_t wSeq1 = unwaitedSeq[1];
        const uint64_t wSeq2 = unwaitedSeq[2];
        dispatch_async(waitQ, ^{
            struct WaitGuard {
                bool prev;
                WaitGuard() : prev(gPhxOnExecQueue) { gPhxOnExecQueue = true; }
                ~WaitGuard() { gPhxOnExecQueue = prev; }
            } waitGuard;
            uint64_t asyncGpuNs = 0;
            const uint64_t seqs[3] = { wSeq0, wSeq1, wSeq2 };
            for (uint32_t r = 0; r < 3u; r++) {
                if (seqs[r] > 0) {
                    const uint64_t tw0 = tAsyncSub0 ? tAsyncSub0 : nowNs();
                    if (![dev waitRing:r seq:seqs[r] timeoutUs:2000000u]) {
                        const uint32_t mk = lastUnwaitedMarker ? *lastUnwaitedMarker : 0xDEADu;
                        os_log(OS_LOG_DEFAULT, "PhxMTL HANG_PASS ring=%u seq=%llu batch=%zu mk=0x%x first=[%{public}s] last=[%{public}s]",
                               r, (unsigned long long)seqs[r], lastUnwaitedBatch, mk,
                               lastUnwaitedFirstOp.c_str(), lastUnwaitedLastOp.c_str());
                    } else {
                        const uint64_t dtNs = nowNs() - tw0;
                        asyncGpuNs += dtNs;
                        if (sPassDoneLog.fetch_add(1) < 5u) {
                            os_log(OS_LOG_DEFAULT, "PhxMTL PASS_DONE ring=%u seq=%llu batch=%zu dt=%lluus ok=1",
                                   r, (unsigned long long)seqs[r], lastUnwaitedBatch, (unsigned long long)(dtNs / 1000ull));
                        }
                    }
                }
            }
            const uint64_t cbUs = (nowNs() - tCb0) / 1000ull;
            if (cbUs >= 10000ull && sSlowCbLog.fetch_add(1) < 100u) {
                os_log(OS_LOG_DEFAULT, "PhxMTL SLOW_CB dt=%lluus cpu=%lluus(%u:%{public}s) gpu=%lluus(sub=%u) ops=%zu drw=%u dw=%u last=%{public}s",
                       (unsigned long long)cbUs, (unsigned long long)(cpuTotalNs / 1000ull), nCpu, firstCpu.c_str(),
                       (unsigned long long)((syncGpuNs + asyncGpuNs) / 1000ull), nSubmits, totalOps,
                       totalDraws, totalDwords, lastPassName.c_str());
            }

            _stagedTextures.clear();
            _ops.clear();

            auto sigs = std::move(_signalEvents);
            _signalEvents.clear();
            for (const auto &s : sigs) {
                if (s.first) [s.first signalValue:s.second];
            }

            for (PhxMTLPluginTexture *pt : *inFlightVec)
                pt->_inFlightCount.fetch_sub(1, std::memory_order_acq_rel);
            inFlightVec->clear();

            _gpuEndNs = nowNs();
            _status = MTLCommandBufferStatusCompleted;
            _statusAtomic.store(MTLCommandBufferStatusCompleted, std::memory_order_release);

            NSArray<MTLCommandBufferHandler> *doneHandlers = [_completedHandlers copy];
            [_completedHandlers removeAllObjects];
            [_retainedObjects removeAllObjects];
            _activeIbBo = nil;
            _scratchBo = nil;

            dispatch_group_leave(_execGroup);

            if (doneHandlers.count > 0) {
                dispatch_queue_t q = queue ? [queue phxCompletionQueue]
                                           : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                dispatch_group_async(_completionGroup, q, ^{
                    _inCompletion.store(true, std::memory_order_release);
                    for (MTLCommandBufferHandler h in doneHandlers) h(self);
                    _inCompletion.store(false, std::memory_order_release);
                });
            }
            if (dev) dev->_pendingExecCount.fetch_sub(1, std::memory_order_acq_rel);
        });
    });
}

- (void)waitUntilScheduled {
    if (_inCompletion.load(std::memory_order_acquire) || gPhxOnExecQueue) return;
    if (_submitGroup) dispatch_group_wait(_submitGroup, DISPATCH_TIME_FOREVER);
}
- (void)waitUntilCompleted {
    if (_inCompletion.load(std::memory_order_acquire) || gPhxOnExecQueue) return;
    if (_execGroup) dispatch_group_wait(_execGroup, DISPATCH_TIME_FOREVER);
    if (_completionGroup) dispatch_group_wait(_completionGroup, DISPATCH_TIME_FOREVER);
}
// MTLCommandBufferSPI
- (id)deadlineProfile { return nil; }
- (void)__waitUntilCompletedAsync:(void (^)(void))block {
    if (!block) return;
    if (_execGroup) {
        dispatch_queue_t q = _queue ? [_queue phxCompletionQueue]
                                    : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_group_notify(_execGroup, q, block);
    } else {
        block();
    }
}
- (void)__waitUntilScheduledAsync:(void (^)(void))block {
    if (!block) return;
    if (_submitGroup) {
        dispatch_queue_t q = _queue ? [_queue phxCompletionQueue]
                                    : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_group_notify(_submitGroup, q, block);
    } else {
        block();
    }
}
- (void)addPurgedHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)addPurgedResource:(id<MTLResource>)resource { (void)resource; }
- (BOOL)commitAndWaitUntilSubmitted {
    [self commit];
    if (!_inCompletion.load(std::memory_order_acquire) && !gPhxOnExecQueue && _submitGroup)
        dispatch_group_wait(_submitGroup, DISPATCH_TIME_FOREVER);
    return YES;
}
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    (void)deadline;
    return [self commitAndWaitUntilSubmitted];
}
- (void)commitWithDeadline:(uint64_t)deadline { (void)deadline; [self commit]; }
- (void)commitAndHold { [self commit]; }
- (void)encodeConditionalAbortEvent:(id)event { (void)event; }
- (void)encodeDashboardFinalizeForResourceGroup:(id)rg dashboard:(NSUInteger)d value:(uint64_t)v forIndex:(NSUInteger)i { (void)rg; (void)d; (void)v; (void)i; }
- (void)encodeDashboardFinalizeForResourceGroup:(id)rg dashboard:(NSUInteger)d values:(const uint64_t *)v indices:(const NSUInteger *)i count:(NSUInteger)c { (void)rg; (void)d; (void)v; (void)i; (void)c; }
- (void)encodeDashboardTagForResourceGroup:(id)rg { (void)rg; }
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)mask {
    (void)mask;
    [self encodeSignalEvent:event value:value];
}
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value {
    [self encodeSignalEvent:event value:value];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)timeout { (void)event; (void)value; (void)timeout; }
- (BOOL)isProfilingEnabled { return NO; }
- (void)setProfilingEnabled:(BOOL)en { (void)en; }
- (NSDictionary *)profilingResults { return @{}; }
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(NSDictionary *)options { (void)options; [self presentDrawable:drawable]; }
- (void)setLogs:(id)logs { (void)logs; }
- (void)setResponsibleTaskIDs:(const uint32_t *)ids count:(uint32_t)count { (void)ids; (void)count; }
- (void)setSharedIndirectionTable:(BOOL)en { (void)en; }
- (BOOL)sharedIndirectionTable { return NO; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDictionary) _userDictionary = [NSMutableDictionary dictionary];
    return _userDictionary;
}
- (NSUInteger)getListIndex { return 0; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts { (void)opts; }
- (id)privateData { return _privateData; }
- (void)setPrivateData:(id)d { _privateData = d; }
- (NSUInteger)privateDataOffset { return _privateDataOffset; }
- (void)setPrivateDataOffset:(NSUInteger)off { _privateDataOffset = off; }
- (id)privateLoggingBuffer { return nil; }
- (void)setPrivateLoggingBuffer:(id)b { (void)b; }
- (void)dropResourceGroups:(const id *)groups count:(NSUInteger)count { (void)groups; (void)count; }
- (void)setResourceGroups:(const id *)groups count:(NSUInteger)count { (void)groups; (void)count; }
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count { (void)tag; (void)groups; (void)count; }
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count { (void)tag; (void)groups; (void)count; }
@end

@implementation PhxMTLPluginCommandQueue
- (id<MTLDevice>)device { return _dev; }
- (uint64_t)globalTraceObjectID { return reinterpret_cast<uintptr_t>(self); }
- (id<MTLCommandBuffer>)commandBuffer {
    PhxMTLPluginCommandBuffer *cb = [PhxMTLPluginCommandBuffer new];
    cb->_dev = _dev;
    cb->_queue = self;
    cb->_retainedObjects = [NSMutableArray array];
    cb->_scheduledHandlers = [NSMutableArray array];
    cb->_completedHandlers = [NSMutableArray array];
    cb->_drawables = [NSMutableArray array];
    cb->_drawablePresentModes = [NSMutableArray array];
    cb->_drawablePresentValues = [NSMutableArray array];
    cb->_userDictionary = [NSMutableDictionary dictionary];
    cb->_status = MTLCommandBufferStatusNotEnqueued;
    cb->_statusAtomic.store(MTLCommandBufferStatusNotEnqueued, std::memory_order_release);
    return cb;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    (void)descriptor;
    return [self commandBuffer];
}
- (void)insertDebugCaptureBoundary {}
- (BOOL)setGPUPriority:(NSUInteger)prio { (void)prio; return YES; }
- (BOOL)setGPUPriority:(NSUInteger)prio offset:(uint16_t)off { (void)prio; (void)off; return YES; }
- (NSUInteger)getGPUPriority { return 2; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)prio { (void)prio; return YES; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)prio offset:(uint16_t)off { (void)prio; (void)off; return YES; }
- (NSUInteger)getBackgroundGPUPriority { return 2; }
- (dispatch_queue_t)phxCompletionQueue {
    if (!_completionQueue) {
        _completionQueue = dispatch_queue_create("com.phxmetal.completion", DISPATCH_QUEUE_SERIAL);
    }
    return _completionQueue;
}
- (void)setSubmissionQueue:(dispatch_queue_t)q { _submissionQueue = q; }
- (void)setCompletionQueue:(dispatch_queue_t)q { _completionQueue = q; }
- (void)setExecutionEnabled:(BOOL)en { (void)en; }
- (BOOL)executionEnabled { return YES; }
- (void)setSkipRender:(BOOL)skip { (void)skip; }
- (BOOL)skipRender { return NO; }
- (void)setIsOpenGLQueue:(BOOL)gl { (void)gl; }
- (BOOL)isOpenGLQueue { return NO; }
- (void)finish {
    if (_dev) [_dev waitForExecIdle];
}
@end

// ---- PhxMTLPluginDevice Implementation ----------------------------------------------------------

@implementation PhxMTLPluginDevice

+ (void)load {
    if (Protocol *p = objc_getProtocol("MTLDeviceSPI")) class_addProtocol(self, p);
    if (Protocol *p = objc_getProtocol("MTLBufferSPI")) class_addProtocol([PhxMTLPluginBuffer class], p);
    if (Protocol *p = objc_getProtocol("MTLTextureSPI")) class_addProtocol([PhxMTLPluginTexture class], p);
    if (Protocol *p = objc_getProtocol("MTLCommandQueueSPI")) class_addProtocol([PhxMTLPluginCommandQueue class], p);
    if (Protocol *p = objc_getProtocol("MTLCommandBufferSPI")) class_addProtocol([PhxMTLPluginCommandBuffer class], p);
    if (Protocol *p = objc_getProtocol("MTLComputeCommandEncoderSPI")) class_addProtocol([PhxMTLPluginComputeEncoder class], p);
    if (Protocol *p = objc_getProtocol("MTLRenderCommandEncoderSPI")) class_addProtocol([PhxMTLPluginRenderEncoder class], p);
    if (Protocol *p = objc_getProtocol("MTLBlitCommandEncoderSPI")) class_addProtocol([PhxMTLPluginBlitEncoder class], p);
    if (Protocol *p = objc_getProtocol("MTLHeapSPI")) class_addProtocol([PhxMTLPluginHeap class], p);
}

+ (nullable instancetype)createStandaloneDevice {
    return [[PhxMTLPluginDevice alloc] initWithAcceleratorPort:0];
}

- (nullable instancetype)initWithAcceleratorPort:(io_service_t)port {
    self = [super init];
    if (!self) return nil;
    _accelPort = port;
    _registryID = 0x5048583738304Dull;
    if (_accelPort) {
        IOObjectRetain(_accelPort);
        uint64_t rid = 0;
        if (IORegistryEntryGetRegistryEntryID(_accelPort, &rid) == KERN_SUCCESS && rid != 0)
            _registryID = rid;
    }

    auto tryOpen = [&](io_service_t svc) -> BOOL {
        if (!svc) return NO;
        io_connect_t conn = 0;
        if (IOServiceOpen(svc, mach_task_self(), 0, &conn) == KERN_SUCCESS) {
            PhxGpuInfo info{};
            size_t osz = sizeof(info);
            if (IOConnectCallStructMethod(conn, PHX_UC_GET_INFO, nullptr, 0, &info, &osz) == KERN_SUCCESS &&
                info.abi_version == PHX_GPU_ABI_VERSION) {
                _conn = conn;
                _gpuInfo = info;
                return YES;
            }
            IOServiceClose(conn);
        }
        return NO;
    };

    // 1. Prefer opening on _accelPort (IOAccelerator) — permitted in macOS Sandbox (WindowServer & apps)
    if (!(_accelPort && tryOpen(_accelPort))) {
        // 2. Fallback to PhxGPUDevice directly for standalone CLI tools
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(PHX_GPU_SERVICE_NAME));
        if (svc) {
            (void)tryOpen(svc);
            IOObjectRelease(svc);
        }
    }
    dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    _execQueue = dispatch_queue_create("com.phxmetal.submit", qattr);
    _waitQueue = dispatch_queue_create("com.phxmetal.wait", qattr);
    dispatch_queue_attr_t cattr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0);
    _compileQueue = dispatch_queue_create("com.phxmetal.compile", cattr);
    for (uint32_t r = 0; r < PHX_RING_COUNT; r++) _lastSubmittedSeq[r] = 0;
    _pendingExecCount.store(0, std::memory_order_release);
    _isaLookupCount.store(0, std::memory_order_relaxed);
    _isaMemoryHitCount.store(0, std::memory_order_relaxed);
    _isaDiskHitCount.store(0, std::memory_order_relaxed);
    _isaCompileWaitCount.store(0, std::memory_order_relaxed);
    _isaCompileCount.store(0, std::memory_order_relaxed);
    return self;
}

- (dispatch_queue_t)phxExecQueue { return _execQueue; }
- (dispatch_queue_t)phxWaitQueue { return _waitQueue; }
- (dispatch_queue_t)phxCompileQueue { return _compileQueue; }
- (void)waitForExecIdle {
    if (gPhxOnExecQueue) return;
    if (_execQueue && _pendingExecCount.load(std::memory_order_acquire) > 0) {
        dispatch_sync(_execQueue, ^{});
        if (_waitQueue) dispatch_sync(_waitQueue, ^{});
    }
}

- (void)dealloc {
    if (_compileQueue) dispatch_barrier_sync(_compileQueue, ^{});
    if (_execQueue) dispatch_sync(_execQueue, ^{});
    if (_waitQueue) dispatch_sync(_waitQueue, ^{});
    if (_conn) IOServiceClose(_conn);
    if (_accelPort) IOObjectRelease(_accelPort);
}

// ---- Device Identity & Capabilities ----
- (NSString *)name { return @"AMD Radeon 780M (PhxMetal Native RDNA3)"; }
- (uint64_t)registryID { return _registryID; }
- (io_service_t)acceleratorPort { return _accelPort; }
- (void)_setAcceleratorService:(id)svc { _accelService = svc; }
- (id)_acceleratorService { return _accelService; }
- (void)_setDeviceWrapper:(id)w { _deviceWrapper = w; }
- (id)_deviceWrapper { return _deviceWrapper ?: self; }
- (void)_purgeDevice {}
- (BOOL)supportPriorityBand { return NO; }
- (BOOL)supportsPriorityBand { return NO; }
- (BOOL)supportsBufferWithIOSurface { return YES; }
- (BOOL)supportsDeviceCoherency { return YES; }
- (BOOL)supportsTextureWriteRoundingMode:(NSUInteger)mode { (void)mode; return YES; }
- (BOOL)supportsTextureWriteFPRoundingMode:(NSUInteger)mode { (void)mode; return YES; }
- (uint64_t)dedicatedMemorySize { return 512ull << 20; }
- (uint64_t)sharedMemorySize { return 8ull << 30; }
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (BOOL)isQuadDataSharingSupported { return NO; }
- (BOOL)isFloat32FilteringSupported { return YES; }
- (BOOL)isMsaa32bSupported { return YES; }
- (BOOL)isBCTextureCompressionSupported { return YES; }
- (BOOL)isCustomBorderColorSupported { return YES; }
- (BOOL)isClampToHalfBorderSupported { return YES; }
- (BOOL)isLargeMRTSupported { return YES; }
- (BOOL)isAnisoSampleFixSupported { return YES; }
- (BOOL)isFixedLinePointFillDepthGradientSupported { return YES; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)areGPUAssertionsEnabled { return NO; }
- (void)setGPUAssertionsEnabled:(BOOL)en { (void)en; }
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)desc {
    MTLCommandQueueDescriptor *d = desc ?: [MTLCommandQueueDescriptor new];
    PhxMTLPluginCommandQueue *q = [[PhxMTLPluginCommandQueue alloc] initWithDevice:self descriptor:d];
    if (q) q->_dev = self;
    return q;
}
- (id<MTLSharedEvent>)newSharedEvent {
    PhxMTLPluginEvent *e = [PhxMTLPluginEvent new];
    e->_dev = self;
    return (id<MTLSharedEvent>)e;
}
- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle *)handle {
    (void)handle;
    return [self newSharedEvent];
}
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port {
    (void)port;
    return [self newSharedEvent];
}
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface {
    if (!iosurface) return nil;
    void *base = IOSurfaceGetBaseAddress(iosurface);
    size_t total = IOSurfaceGetAllocSize(iosurface);
    if (!base || !total) return nil;
    return [self newBufferWithBytesNoCopy:base length:total options:MTLResourceStorageModeShared deallocator:nil];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane slice:(NSUInteger)slice {
    (void)slice;
    return [self newTextureWithDescriptor:desc iosurface:iosurface plane:plane];
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)desc {
    PhxMTLPluginHeap *h = [PhxMTLPluginHeap new];
    h->_dev = self;
    h->_size = desc.size ?: (16u * 1024u * 1024u);
    h->_storageMode = desc.storageMode;
    h->_cpuCacheMode = desc.cpuCacheMode;
    h->_hazardTrackingMode = desc.hazardTrackingMode;
    h->_resourceOptions = desc.resourceOptions;
    h->_type = desc.type;
    return h;
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    return { (length + 255u) & ~255u, 256u };
}
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    PhxFormatInfo fi = phxLookupPixelFormat(desc ? desc.pixelFormat : MTLPixelFormatBGRA8Unorm);
    NSUInteger w = desc.width ?: 1, h = desc.height ?: 1, d = desc.depth ?: 1;
    NSUInteger bpr = (w * fi.bytesPerPixel + 255u) & ~255u;
    return { bpr * h * d, 256u };
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor error:(NSError **)error {
    (void)descriptor;
    if (error) *error = nil;
    return nil;
}
- (NSUInteger)featureProfile { return 10002; } // macOS GPUFamily2
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return YES; }
- (uint64_t)recommendedMaxWorkingSetSize { return 8ull << 30; }
- (NSUInteger)maxBufferLength { return 1ull << 30; }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 1024); }
- (NSUInteger)maxArgumentBufferSamplerCount { return 128; }
- (NSUInteger)currentAllocatedSize { return 0; }
- (MTLDeviceLocation)location { return MTLDeviceLocationBuiltIn; }
- (NSUInteger)locationNumber { return 0; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 0; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)areProgrammableSamplePositionsSupported { return NO; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)supportsPullModelInterpolation { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsRaytracing { return NO; }
- (BOOL)supportsDynamicLibraries { return NO; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount { return sampleCount == 1 || sampleCount == 4; }
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount { return sampleCount == 1 || sampleCount == 4; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1; }
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint { (void)samplingPoint; return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supportsRenderDynamicLibraries { return NO; }
- (BOOL)supportsFunctionPointersFromRender { return NO; }
- (BOOL)supportsRaytracingFromRender { return NO; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (NSUInteger)singleFPConfig { return 0x7Fu; }
- (NSUInteger)halfFPConfig { return 0x7Fu; }
- (NSUInteger)doubleFPConfig { return 0u; }
- (BOOL)metalAssertionsEnabled { return NO; }
- (void)setMetalAssertionsEnabled:(BOOL)en { (void)en; }
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType pixelFormat:(MTLPixelFormat)pixelFormat sampleCount:(NSUInteger)sampleCount {
    (void)textureType; (void)pixelFormat; (void)sampleCount;
    return MTLSizeMake(64, 64, 1);
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType pixelFormat:(MTLPixelFormat)pixelFormat sampleCount:(NSUInteger)sampleCount sparsePageSize:(MTLSparsePageSize)sparsePageSize {
    (void)textureType; (void)pixelFormat; (void)sampleCount; (void)sparsePageSize;
    return MTLSizeMake(64, 64, 1);
}
- (MTLSize)tileSizeWithSparsePageSize:(NSInteger)sparsePageSize textureType:(MTLTextureType)textureType pixelFormat:(MTLPixelFormat)pixelFormat sampleCount:(NSUInteger)sampleCount {
    (void)sparsePageSize; (void)textureType; (void)pixelFormat; (void)sampleCount;
    return MTLSizeMake(64, 64, 1);
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor *)descriptor maxCommandCount:(NSUInteger)maxCount options:(MTLResourceOptions)options {
    (void)descriptor; (void)maxCount; (void)options;
    return nil;
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor *)descriptor maxCount:(NSUInteger)maxCount options:(MTLResourceOptions)options {
    (void)descriptor; (void)maxCount; (void)options;
    return nil;
}
- (id)newIndirectArgumentBufferLayoutWithStructType:(id)structType { (void)structType; return nil; }
- (id)newIndirectComputeCommandEncoderWithBuffer:(id)buf { (void)buf; return nil; }
- (id)newIndirectRenderCommandEncoderWithBuffer:(id)buf { (void)buf; return nil; }
- (id)newVisibleFunctionTableWithDescriptor:(id)desc { (void)desc; return nil; }
- (id)newIntersectionFunctionTableWithDescriptor:(id)desc { (void)desc; return nil; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options gpuAddress:(uint64_t)gpuAddr {
    (void)gpuAddr;
    return [self newBufferWithLength:length options:options];
}
- (id<MTLBuffer>)newBufferWithBytes:(const void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options gpuAddress:(uint64_t)gpuAddr {
    (void)gpuAddr;
    return [self newBufferWithBytes:ptr length:length options:options];
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options gpuAddress:(uint64_t)gpuAddr deallocator:(void (^)(void *, NSUInteger))deallocator {
    (void)gpuAddr;
    return [self newBufferWithBytesNoCopy:ptr length:length options:options deallocator:deallocator];
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)ptr length:(NSUInteger)length deallocator:(void (^)(void *, NSUInteger))deallocator descriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr {
    id<MTLBuffer> buf = [self newBufferWithBytesNoCopy:ptr length:length options:MTLResourceStorageModeShared deallocator:deallocator];
    return buf ? [buf newTextureWithDescriptor:desc offset:offset bytesPerRow:bpr] : nil;
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)ptr length:(NSUInteger)length descriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr {
    return [self newTiledTextureWithBytesNoCopy:ptr length:length deallocator:nil descriptor:desc offset:offset bytesPerRow:bpr];
}
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void *)ptr length:(NSUInteger)length descriptor:(MTLTextureDescriptor *)desc deallocator:(void (^)(void *, NSUInteger))deallocator {
    PhxFormatInfo fi = phxLookupPixelFormat(desc ? desc.pixelFormat : MTLPixelFormatBGRA8Unorm);
    NSUInteger bpr = (desc.width ?: 1) * fi.bytesPerPixel;
    return [self newTiledTextureWithBytesNoCopy:ptr length:length deallocator:deallocator descriptor:desc offset:0 bytesPerRow:bpr];
}
- (BOOL)supportsMemorylessRenderTargets { return NO; }
// IOSurfaces created by macOS apps/SkyLight have 16B/64B row alignment — reporting 256 for
// iosurface*TextureAlignmentBytes causes QuartzCore to refuse binding non-256B-aligned IOSurfaces
// (rendering minimized Dock thumbnails & arbitrary-width windows transparent!). Keep IOSurface
// alignment at 16 (staged cleanly by alignedImgDescForTexture:), while keeping linear Metal texture
// alignment at 256 so newly allocated QuartzCore/CoreImage/AppKit scratch surfaces match GFX11 HW!
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16; }
- (NSUInteger)linearTextureAlignmentBytes { return 256; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 256; }
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { (void)format; return 256; }
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format { (void)format; return 256; }

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    switch (gpuFamily) {
        case MTLGPUFamilyCommon1:
        case MTLGPUFamilyCommon2:
        case MTLGPUFamilyCommon3:
        case MTLGPUFamilyMac2:
        case MTLGPUFamilyMetal3:
            return YES;
        default:
            return NO;
    }
}

- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    (void)featureSet;
    return YES;
}

// ---- Kernel Transport Helpers ----
- (void)ensureDummyZeroBo {
    if (_dummyReady.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(_isaCacheMutex);
    if (_dummyReady.load(std::memory_order_relaxed)) return;
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>([self newBufferWithLength:65536 options:MTLResourceStorageModeShared]);
    if (b) {
        PhxFormatInfo fi = phxLookupPixelFormat(MTLPixelFormatBGRA8Unorm);
        phxFillLinearImgDesc(_dummyImgDesc, b.gpuAddress, 1u, 1u, 64u, fi);
        std::memset(_dummyArgTemplate, 0, sizeof(_dummyArgTemplate));
        const uint64_t dummyVa = b.gpuAddress;
        for (uint32_t i = 0; i < 32; i++) {
            _dummyArgTemplate[i * 2 + 0] = static_cast<uint32_t>(dummyVa);
            _dummyArgTemplate[i * 2 + 1] = static_cast<uint32_t>(dummyVa >> 32);
            std::memcpy(_dummyArgTemplate + 64u + i * 8u, _dummyImgDesc, 32);
        }
        for (uint32_t i = 0; i < 16; i++)
            _dummyArgTemplate[320u + i * 4u + 0] = (2u << 0) | (2u << 3) | (2u << 6) | (1u << 28);
        for (uint32_t m = 0; m < 4; m++)
            std::memcpy(_dummyArgTemplate + 384u + m * 8u, _dummyImgDesc, 32);
        _dummyZeroBo = b;
        _dummyReady.store(true, std::memory_order_release);
    }
}

- (uint64_t)ensureHwScratchBytesPerWave:(uint32_t)waveBytes waveBytesOut:(uint32_t *)outWaveBytes {
    if (waveBytes == 0) return 0ull;
    const uint32_t alignedWave = (waveBytes + 255u) & ~255u;
    std::lock_guard<std::mutex> lk(_isaCacheMutex);
    if (_hwScratchBo && _hwScratchWaveBytes >= alignedWave) {
        if (outWaveBytes) *outWaveBytes = _hwScratchWaveBytes;
        return _hwScratchBo.gpuAddress;
    }
    const uint32_t targetWave = std::max<uint32_t>(alignedWave, 16384u);
    const uint64_t totalBytes = (static_cast<uint64_t>(targetWave) * 384ull + 65535ull) & ~65535ull;
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>([self newBufferWithLength:static_cast<NSUInteger>(totalBytes)
                                                                                options:MTLResourceStorageModeShared]);
    if (!b) return 0ull;
    _hwScratchBo = b;
    _hwScratchWaveBytes = targetWave;
    if (outWaveBytes) *outWaveBytes = _hwScratchWaveBytes;
    os_log(OS_LOG_DEFAULT, "PhxMTL HW_SCRATCH alloc=%lluB waveBytes=%u va=0x%llx",
           (unsigned long long)totalBytes, targetWave, (unsigned long long)b.gpuAddress);
    return b.gpuAddress;
}

- (BOOL)allocBoSize:(uint64_t)size executable:(BOOL)exec
          handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut
          cpuPtrOut:(void **)ptrOut actualSizeOut:(uint64_t *)szOut {
    return [self allocBoSize:size executable:exec zero:YES
                   handleOut:hOut gpuVaOut:vaOut cpuPtrOut:ptrOut actualSizeOut:szOut];
}

- (BOOL)allocBoSize:(uint64_t)size executable:(BOOL)exec zero:(BOOL)zero
          handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut
          cpuPtrOut:(void **)ptrOut actualSizeOut:(uint64_t *)szOut {
    const uint64_t aligned = ((size ? size : 4096ull) + 4095ull) & ~4095ull;
    if (!_conn) {
        // Offline / compile-only host fallback when PhxGPU.kext is not loaded yet
        void *p = nullptr;
        if (posix_memalign(&p, 4096, aligned) != 0) return NO;
        if (zero) std::memset(p, 0, aligned);
        *hOut = 0; *vaOut = reinterpret_cast<uint64_t>(p); *ptrOut = p; *szOut = aligned;
        return YES;
    }
    if (aligned <= 64ull * 1024ull * 1024ull) {
        const bool wantExec = (exec != NO);
        std::lock_guard<std::mutex> lk(_boPoolMutex);
        for (size_t i = 0; i < _boPool.size(); i++) {
            if (_boPool[i].executable == wantExec && _boPool[i].size >= aligned && _boPool[i].size <= aligned * 2ull) {
                PhxPooledBo b = _boPool[i];
                _boPool[i] = _boPool.back();
                _boPool.pop_back();
                if (_boPoolBytes >= b.size) _boPoolBytes -= b.size;
                else _boPoolBytes = 0;
                if (zero && b.cpuPtr) {
                    if (aligned >= 512ull * 1024ull) {
                        uint8_t *zp = static_cast<uint8_t *>(b.cpuPtr);
                        const size_t stripes = 8u;
                        dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
                            const size_t o0 = (aligned * s) / stripes;
                            const size_t o1 = (aligned * (s + 1u)) / stripes;
                            if (o0 < o1) std::memset(zp + o0, 0, o1 - o0);
                        });
                    } else {
                        std::memset(b.cpuPtr, 0, aligned);
                    }
                }
                *hOut = b.handle; *vaOut = b.gpuVa; *ptrOut = b.cpuPtr; *szOut = b.size;
                return YES;
            }
        }
    }
    PhxAllocBoIn in{};
    in.size = aligned;
    in.align = 4096ull;
    in.flags = PHX_BO_HOST_COHERENT | (exec ? PHX_BO_EXECUTABLE : 0u);
    PhxAllocBoOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_ALLOC_BO, &in, sizeof(in), &out, &osz) != KERN_SUCCESS)
        return NO;
    mach_vm_address_t addr = 0;
    mach_vm_size_t msize = 0;
    if (IOConnectMapMemory64(_conn, out.mmap_type, mach_task_self(), &addr, &msize, kIOMapAnywhere) != KERN_SUCCESS) {
        uint64_t h = out.bo_handle;
        IOConnectCallScalarMethod(_conn, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
        return NO;
    }
    // PhxGPU.kext opAllocBo already zeroes every newly allocated BO via bzero(md->getBytesNoCopy(), alignedSize).
    *hOut = out.bo_handle; *vaOut = out.gpu_va; *ptrOut = reinterpret_cast<void *>(addr); *szOut = out.size;
    return YES;
}

- (id)blitCopy2DPipeline {
    std::lock_guard<std::mutex> lk(_blitPsoMutex);
    if (_blitCopy2DTried) return _blitCopy2DPso;
    _blitCopy2DTried = true;
    static const char *kBlitCopy2DAir = R"(
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64_v28-apple-macosx26.7.0"

%struct.BlitParams = type { i32, i32, i32, i32 }

define void @phx_blit_copy_2d(<2 x i32> noundef %0, ptr addrspace(1) readonly %1, ptr addrspace(1) %2, ptr addrspace(2) readonly %3) {
  %x = extractelement <2 x i32> %0, i32 0
  %y = extractelement <2 x i32> %0, i32 1
  %p0 = getelementptr inbounds %struct.BlitParams, ptr addrspace(2) %3, i64 0, i32 0
  %rowDw = load i32, ptr addrspace(2) %p0, align 4
  %p1 = getelementptr inbounds %struct.BlitParams, ptr addrspace(2) %3, i64 0, i32 1
  %height = load i32, ptr addrspace(2) %p1, align 4
  %cx = icmp ult i32 %x, %rowDw
  %cy = icmp ult i32 %y, %height
  %ok = and i1 %cx, %cy
  br i1 %ok, label %do_copy, label %done

do_copy:
  %p2 = getelementptr inbounds %struct.BlitParams, ptr addrspace(2) %3, i64 0, i32 2
  %sPitch = load i32, ptr addrspace(2) %p2, align 4
  %p3 = getelementptr inbounds %struct.BlitParams, ptr addrspace(2) %3, i64 0, i32 3
  %dPitch = load i32, ptr addrspace(2) %p3, align 4
  %sy = mul i32 %y, %sPitch
  %si32 = add i32 %sy, %x
  %si = zext i32 %si32 to i64
  %dy = mul i32 %y, %dPitch
  %di32 = add i32 %dy, %x
  %di = zext i32 %di32 to i64
  %sp = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %si
  %v = load i32, ptr addrspace(1) %sp, align 4
  %dp = getelementptr inbounds i32, ptr addrspace(1) %2, i64 %di
  store i32 %v, ptr addrspace(1) %dp, align 4
  br label %done

done:
  ret void
}

!air.version = !{!0}
!air.kernel = !{!1}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{ptr @phx_blit_copy_2d, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7}
!4 = !{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!7 = !{i32 3, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2}
)";
    phx::CompiledShader cs;
    static constexpr uint64_t kBlitCopyKey = 0x504858424C495432ull;
    if (!phxLoadDiskIsa(kBlitCopyKey, cs)) {
        air::AirModule mod;
        std::string err;
        if (!air::parseAirTextIR(kBlitCopy2DAir, mod, err) || mod.functions.empty())
            return nil;
        phx::CompileOptions opts;
        opts.workgroupSize[0] = 16; opts.workgroupSize[1] = 16; opts.workgroupSize[2] = 1;
        if (!phx::compileAirToAco(mod.functions[0], opts, cs, err) || cs.code.empty())
            return nil;
        phxSaveDiskIsa(kBlitCopyKey, cs);
    }
    const size_t codeBytes = cs.code.size() * sizeof(uint32_t);
    PhxMTLPluginBuffer *codeBo = [PhxMTLPluginBuffer new];
    codeBo->_dev = self;
    codeBo->_length = codeBytes;
    codeBo->_isExec = YES;
    codeBo->_options = MTLResourceStorageModeShared;
    if (![self allocBoSize:codeBytes executable:YES zero:NO handleOut:&codeBo->_handle gpuVaOut:&codeBo->_gpuAddress
                 cpuPtrOut:&codeBo->_cpuPtr actualSizeOut:&codeBo->_allocSize])
        return nil;
    std::memcpy(codeBo->_cpuPtr, cs.code.data(), codeBytes);
    PhxMTLPluginComputePipeline *pso = [PhxMTLPluginComputePipeline new];
    pso->_dev = self;
    pso->_compiled = std::move(cs);
    pso->_codeBo = codeBo;
    _blitCopy2DPso = pso;
    return pso;
}

- (id)clearColorPipeline {
    std::lock_guard<std::mutex> lk(_blitPsoMutex);
    if (_clearColorTried) return _clearColorPso;
    _clearColorTried = true;
    static const char *kClearAir = R"(
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64_v28-apple-macosx26.7.0"

define <4 x float> @phx_clear_vs(i32 %0) {
  %b0 = and i32 %0, 1
  %b1 = lshr i32 %0, 1
  %x0 = shl i32 %b0, 2
  %y0 = shl i32 %b1, 2
  %xf = uitofp i32 %x0 to float
  %yf = uitofp i32 %y0 to float
  %x = fsub float %xf, 1.0
  %y = fsub float %yf, 1.0
  %v0 = insertelement <4 x float> undef, float %x, i32 0
  %v1 = insertelement <4 x float> %v0, float %y, i32 1
  %v2 = insertelement <4 x float> %v1, float 0.0, i32 2
  %v3 = insertelement <4 x float> %v2, float 1.0, i32 3
  ret <4 x float> %v3
}

define <4 x float> @phx_clear_fs(ptr addrspace(2) readonly %0) {
  %c = load <4 x float>, ptr addrspace(2) %0, align 16
  ret <4 x float> %c
}

!air.version = !{!0}
!air.vertex = !{!1}
!air.fragment = !{!5}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{ptr @phx_clear_vs, !2, !3}
!2 = !{!4}
!3 = !{!9}
!4 = !{!"air.position", !"air.arg_type_name", !"float4"}
!9 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!5 = !{ptr @phx_clear_fs, !6, !7}
!6 = !{!8}
!7 = !{!10}
!8 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
)";
    phx::CompiledShader vsC, psC;
    static constexpr uint64_t kClearVsKey = 0x504858434C525653ull;
    static constexpr uint64_t kClearPsKey = 0x504858434C525053ull;
    if (!phxLoadDiskIsa(kClearVsKey, vsC) || !phxLoadDiskIsa(kClearPsKey, psC)) {
        air::AirModule mod;
        std::string err;
        if (!air::parseAirTextIR(kClearAir, mod, err) || mod.functions.size() < 2u) {
            os_log(OS_LOG_DEFAULT, "PhxMTL clearColorPipeline parse FAIL: %{public}s", err.c_str());
            return nil;
        }
        phx::CompileOptions opts;
        opts.module = &mod;
        if (!phx::compileAirToAco(mod.functions[0], opts, vsC, err) || vsC.code.empty()) {
            os_log(OS_LOG_DEFAULT, "PhxMTL clearColorPipeline VS FAIL: %{public}s", err.c_str());
            return nil;
        }
        if (!phx::compileAirToAco(mod.functions[1], opts, psC, err) || psC.code.empty()) {
            os_log(OS_LOG_DEFAULT, "PhxMTL clearColorPipeline PS FAIL: %{public}s", err.c_str());
            return nil;
        }
        phxSaveDiskIsa(kClearVsKey, vsC);
        phxSaveDiskIsa(kClearPsKey, psC);
    }
    auto makeCodeBo = [&](const phx::CompiledShader &s) -> PhxMTLPluginBuffer * {
        const size_t bytes = s.code.size() * sizeof(uint32_t);
        PhxMTLPluginBuffer *bo = [PhxMTLPluginBuffer new];
        bo->_dev = self;
        bo->_length = bytes;
        bo->_isExec = YES;
        bo->_options = MTLResourceStorageModeShared;
        if (![self allocBoSize:bytes + 4096u executable:YES zero:NO handleOut:&bo->_handle gpuVaOut:&bo->_gpuAddress
                     cpuPtrOut:&bo->_cpuPtr actualSizeOut:&bo->_allocSize])
            return nil;
        std::memcpy(bo->_cpuPtr, s.code.data(), bytes);
        return bo;
    };
    PhxMTLPluginBuffer *vsBo = makeCodeBo(vsC);
    PhxMTLPluginBuffer *psBo = makeCodeBo(psC);
    if (!vsBo || !psBo) return nil;
    PhxMTLPluginRenderPipeline *pso = [PhxMTLPluginRenderPipeline new];
    pso->_dev = self;
    pso->_vsCompiled = std::move(vsC);
    pso->_psCompiled = std::move(psC);
    pso->_vsCodeBo = vsBo;
    pso->_psCodeBo = psBo;
    pso->_isaExportsValid = YES;
    for (uint32_t m = 0; m < 4u; m++) {
        pso->_hasColorAtt[m] = (m == 0u);
        pso->_blendEnabled[m] = NO;
        pso->_cbBlendControl[m] = 0u;
        pso->_writeMask[m] = 0xFu;
    }
    _clearColorPso = pso;
    return pso;
}

- (id)mipDownsamplePipeline:(id __strong *)sampOut {
    std::lock_guard<std::mutex> lk(_blitPsoMutex);
    if (_mipDownTried) {
        if (sampOut) *sampOut = _mipLinearSamp;
        return _mipDownPso;
    }
    _mipDownTried = true;
    static const char *kMipAir = R"(
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64_v28-apple-macosx26.7.0"

%struct.MipOut = type { <4 x float>, <2 x float> }

declare <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

define %struct.MipOut @phx_mip_vs(i32 %0) {
  %b0 = and i32 %0, 1
  %b1 = lshr i32 %0, 1
  %x0 = shl i32 %b0, 2
  %y0 = shl i32 %b1, 2
  %xf = uitofp i32 %x0 to float
  %yf = uitofp i32 %y0 to float
  %x = fsub float %xf, 1.0
  %y = fsub float %yf, 1.0
  %p0 = insertelement <4 x float> undef, float %x, i32 0
  %p1 = insertelement <4 x float> %p0, float %y, i32 1
  %p2 = insertelement <4 x float> %p1, float 0.0, i32 2
  %p3 = insertelement <4 x float> %p2, float 1.0, i32 3
  %u = fmul float %xf, 0.5
  %v0 = fmul float %yf, 0.5
  %v = fsub float 1.0, %v0
  %uv0 = insertelement <2 x float> undef, float %u, i32 0
  %uv1 = insertelement <2 x float> %uv0, float %v, i32 1
  %o0 = insertvalue %struct.MipOut undef, <4 x float> %p3, 0
  %o1 = insertvalue %struct.MipOut %o0, <2 x float> %uv1, 1
  ret %struct.MipOut %o1
}

define <4 x float> @phx_mip_fs(<2 x float> %0, ptr addrspace(1) %1, ptr addrspace(2) %2) {
  %c = call <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1) %1, ptr addrspace(2) %2, <2 x float> %0, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  ret <4 x float> %c
}

!air.version = !{!0}
!air.vertex = !{!1}
!air.fragment = !{!5}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{ptr @phx_mip_vs, !2, !3}
!2 = !{!4, !11}
!3 = !{!9}
!4 = !{!"air.position", !"air.arg_type_name", !"float4"}
!11 = !{!"air.vertex_output", !"uv", !"air.arg_type_name", !"float2"}
!9 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!5 = !{ptr @phx_mip_fs, !6, !7}
!6 = !{!8}
!7 = !{!12, !13, !14}
!8 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{i32 0, !"air.fragment_input", !"uv", !"air.arg_type_name", !"float2"}
!13 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float>"}
!14 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
)";
    phx::CompiledShader vsC, psC;
    static constexpr uint64_t kMipVsKey = 0x5048584D49505653ull;
    static constexpr uint64_t kMipPsKey = 0x5048584D49505053ull;
    if (!phxLoadDiskIsa(kMipVsKey, vsC) || !phxLoadDiskIsa(kMipPsKey, psC)) {
        air::AirModule mod;
        std::string err;
        if (!air::parseAirTextIR(kMipAir, mod, err) || mod.functions.size() < 2u) {
            os_log(OS_LOG_DEFAULT, "PhxMTL mipDownsamplePipeline parse FAIL: %{public}s", err.c_str());
            return nil;
        }
        phx::CompileOptions opts;
        opts.module = &mod;
        if (!phx::compileAirToAco(mod.functions[0], opts, vsC, err) || vsC.code.empty() ||
            !phx::compileAirToAco(mod.functions[1], opts, psC, err) || psC.code.empty()) {
            os_log(OS_LOG_DEFAULT, "PhxMTL mipDownsamplePipeline compile FAIL: %{public}s", err.c_str());
            return nil;
        }
        phxSaveDiskIsa(kMipVsKey, vsC);
        phxSaveDiskIsa(kMipPsKey, psC);
    }
    auto makeCodeBo = [&](const phx::CompiledShader &s) -> PhxMTLPluginBuffer * {
        const size_t bytes = s.code.size() * sizeof(uint32_t);
        PhxMTLPluginBuffer *bo = [PhxMTLPluginBuffer new];
        bo->_dev = self;
        bo->_length = bytes;
        bo->_isExec = YES;
        bo->_options = MTLResourceStorageModeShared;
        if (![self allocBoSize:bytes + 4096u executable:YES zero:NO handleOut:&bo->_handle gpuVaOut:&bo->_gpuAddress
                     cpuPtrOut:&bo->_cpuPtr actualSizeOut:&bo->_allocSize])
            return nil;
        std::memcpy(bo->_cpuPtr, s.code.data(), bytes);
        return bo;
    };
    PhxMTLPluginBuffer *vsBo = makeCodeBo(vsC);
    PhxMTLPluginBuffer *psBo = makeCodeBo(psC);
    if (!vsBo || !psBo) return nil;
    PhxMTLPluginRenderPipeline *pso = [PhxMTLPluginRenderPipeline new];
    pso->_dev = self;
    pso->_vsCompiled = std::move(vsC);
    pso->_psCompiled = std::move(psC);
    pso->_vsCodeBo = vsBo;
    pso->_psCodeBo = psBo;
    pso->_isaExportsValid = YES;
    for (uint32_t m = 0; m < 4u; m++) {
        pso->_hasColorAtt[m] = (m == 0u);
        pso->_blendEnabled[m] = NO;
        pso->_cbBlendControl[m] = 0u;
        pso->_writeMask[m] = 0xFu;
    }
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.normalizedCoordinates = YES;
    _mipLinearSamp = [self newSamplerStateWithDescriptor:sd];
    _mipDownPso = pso;
    if (sampOut) *sampOut = _mipLinearSamp;
    return pso;
}

- (BOOL)importUserptr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec
            handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut {
    if (!ptr || !size) return NO;
    if (!_conn) {
        *hOut = 0; *vaOut = reinterpret_cast<uint64_t>(ptr);
        return YES;
    }
    PhxImportUserptrIn in{};
    in.user_va = reinterpret_cast<uint64_t>(ptr);
    in.size = size;
    in.flags = exec ? PHX_BO_EXECUTABLE : 0u;
    PhxImportUserptrOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_IMPORT_USERPTR, &in, sizeof(in), &out, &osz) != KERN_SUCCESS)
        return NO;
    *hOut = out.bo_handle;
    *vaOut = out.gpu_va;
    return YES;
}

- (void)freeBoHandle:(uint32_t)handle mappedPtr:(void *)ptr {
    if (!_conn) {
        if (ptr) free(ptr);
        return;
    }
    if (ptr)
        IOConnectUnmapMemory64(_conn, handle, mach_task_self(), reinterpret_cast<mach_vm_address_t>(ptr));
    uint64_t h = handle;
    IOConnectCallScalarMethod(_conn, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
}

- (void)recycleBoHandle:(uint32_t)handle gpuVa:(uint64_t)gpuVa cpuPtr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec {
    if (!_conn || !handle || !ptr) {
        [self freeBoHandle:handle mappedPtr:ptr];
        return;
    }
    {
        std::lock_guard<std::mutex> lk(_boPoolMutex);
        if (_boPool.size() < 192u && (_boPoolBytes + size) <= 512ull * 1024ull * 1024ull) {
            _boPool.push_back({ handle, gpuVa, ptr, size, exec != NO });
            _boPoolBytes += size;
            return;
        }
    }
    [self freeBoHandle:handle mappedPtr:ptr];
}

- (BOOL)submitRing:(uint32_t)ring ibs:(const PhxIbDesc *)ibs count:(uint32_t)count seqOut:(uint64_t *)seqOut {
    if (!_conn || !ibs || !count || count > PHX_MAX_SUBMIT_IBS) return NO;
    PhxSubmitIn in{};
    in.ring = ring;
    in.num_ibs = count;
    for (uint32_t i = 0; i < count; i++) in.ibs[i] = ibs[i];
    PhxSubmitOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_SUBMIT, &in, sizeof(in), &out, &osz) != KERN_SUCCESS)
        return NO;
    if (seqOut) *seqOut = out.fence_seq;
    return YES;
}

- (BOOL)submitRing:(uint32_t)ring ibVa:(uint64_t)va ndw:(uint32_t)ndw seqOut:(uint64_t *)seqOut {
    PhxIbDesc d{ va, ndw, 0u };
    return [self submitRing:ring ibs:&d count:1u seqOut:seqOut];
}

- (BOOL)waitRing:(uint32_t)ring seq:(uint64_t)seq timeoutUs:(uint32_t)timeoutUs {
    if (!_conn) return NO;
    PhxWaitFenceIn in{};
    in.ring = ring;
    in.timeout_us = timeoutUs;
    in.fence_seq = seq;
    PhxWaitFenceOut out{};
    size_t osz = sizeof(out);
    return IOConnectCallStructMethod(_conn, PHX_UC_WAIT_FENCE, &in, sizeof(in), &out, &osz) == KERN_SUCCESS &&
           out.timed_out == 0;
}

// ---- Resource Creation ----
- (id<MTLCommandQueue>)newCommandQueue {
    MTLCommandQueueDescriptor *desc = [MTLCommandQueueDescriptor new];
    return [self newCommandQueueWithDescriptor:desc];
}

- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    MTLCommandQueueDescriptor *desc = [MTLCommandQueueDescriptor new];
    desc.maxCommandBufferCount = maxCommandBufferCount;
    return [self newCommandQueueWithDescriptor:desc];
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    PhxMTLPluginBuffer *b = [PhxMTLPluginBuffer new];
    b->_dev = self;
    b->_length = length;
    b->_options = options;
    if (![self allocBoSize:length executable:NO handleOut:&b->_handle gpuVaOut:&b->_gpuAddress
                 cpuPtrOut:&b->_cpuPtr actualSizeOut:&b->_allocSize])
        return nil;
    return b;
}

- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    PhxMTLPluginBuffer *b = static_cast<PhxMTLPluginBuffer *>([self newBufferWithLength:length options:options]);
    if (b && pointer && length) std::memcpy(b->_cpuPtr, pointer, length);
    return b;
}

- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options
                              deallocator:(void (^)(void *, NSUInteger))deallocator {
    PhxMTLPluginBuffer *b = [PhxMTLPluginBuffer new];
    b->_dev = self;
    b->_length = length;
    b->_allocSize = length;
    b->_cpuPtr = pointer;
    b->_origUserPtr = pointer;
    b->_isUserptr = YES;
    b->_options = options;
    b->_deallocator = [deallocator copy];
    if (![self importUserptr:pointer size:length executable:NO handleOut:&b->_handle gpuVaOut:&b->_gpuAddress]) {
        // Fallback for read-only / non-wireable host pages (e.g., QuartzCore mmap'd glyphs/bitmaps):
        // allocate a shared GPU BO and copy bytes so caller never gets nil.
        b->_isUserptr = NO;
        b->_cpuPtr = nullptr;
        if (![self allocBoSize:length executable:NO handleOut:&b->_handle gpuVaOut:&b->_gpuAddress
                     cpuPtrOut:&b->_cpuPtr actualSizeOut:&b->_allocSize])
            return nil;
        if (pointer && length && b->_cpuPtr)
            std::memcpy(b->_cpuPtr, pointer, length);
    }
    return b;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return nil;
    PhxFormatInfo fi = phxLookupPixelFormat(desc.pixelFormat);
    const NSUInteger w = desc.width ?: 1;
    const NSUInteger h = desc.height ?: 1;
    const NSUInteger d = desc.depth ?: 1;
    const NSUInteger lvls = std::min<NSUInteger>(desc.mipmapLevelCount ?: 1, 16);
    const NSUInteger bpr0 = (w * fi.bytesPerPixel + 255u) & ~255u;
    NSUInteger sliceBytes = 0;
    for (NSUInteger l = 0; l < lvls; l++) {
        const NSUInteger lw = std::max<NSUInteger>(1, w >> l);
        const NSUInteger lh = std::max<NSUInteger>(1, h >> l);
        const NSUInteger lbpr = (lw * fi.bytesPerPixel + 255u) & ~255u;
        sliceBytes += (lbpr * lh * d + 255u) & ~255u;
    }
    const NSUInteger numFaces = (desc.textureType == MTLTextureTypeCube || desc.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    const NSUInteger totalBytes = sliceBytes * (desc.arrayLength ?: 1) * numFaces;

    PhxMTLPluginBuffer *backing = static_cast<PhxMTLPluginBuffer *>([self newBufferWithLength:totalBytes options:desc.resourceOptions]);
    if (!backing) return nil;
    return [backing newTextureWithDescriptor:desc offset:0 bytesPerRow:bpr0];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane {
    if (!desc || !iosurface) return nil;
    void *surfBase = IOSurfaceGetBaseAddress(iosurface);
    void *base = IOSurfaceGetBaseAddressOfPlane(iosurface, plane);
    if (!base) base = surfBase;
    if (!base) return nil;
    const size_t bpr = IOSurfaceGetBytesPerRowOfPlane(iosurface, plane) ?: IOSurfaceGetBytesPerRow(iosurface);
    const size_t planeH = IOSurfaceGetHeightOfPlane(iosurface, plane) ?: (desc.height ?: 1);
    const size_t allocTotal = IOSurfaceGetAllocSize(iosurface);
    const size_t planeOff = (surfBase && base >= surfBase)
                                ? static_cast<size_t>(static_cast<uint8_t *>(base) - static_cast<uint8_t *>(surfBase))
                                : 0u;
    const size_t avail = (allocTotal > planeOff) ? (allocTotal - planeOff) : (bpr * planeH);
    const size_t total = (bpr * planeH > 0 && bpr * planeH <= avail) ? avail : (bpr * planeH);

    PhxMTLPluginBuffer *backing = [PhxMTLPluginBuffer new];
    backing->_dev = self;
    backing->_length = total;
    backing->_allocSize = total;
    backing->_cpuPtr = base;
    backing->_isUserptr = YES;
    backing->_options = MTLResourceStorageModeShared;
    if (![self importUserptr:base size:total executable:NO handleOut:&backing->_handle gpuVaOut:&backing->_gpuAddress])
        return nil;

    PhxMTLPluginTexture *t = static_cast<PhxMTLPluginTexture *>([backing newTextureWithDescriptor:desc offset:0 bytesPerRow:bpr]);
    if (!t) return nil;
    t->_iosurface = iosurface;
    CFRetain(iosurface);
    t->_iosurfacePlane = plane;
    return t;
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)desc {
    PhxMTLPluginSampler *s = [PhxMTLPluginSampler new];
    s->_dev = self;
    s->_label = [desc.label copy];
    const uint32_t sx = mtlAddrModeToGfx11(desc.sAddressMode);
    const uint32_t sy = mtlAddrModeToGfx11(desc.tAddressMode);
    const uint32_t sz = mtlAddrModeToGfx11(desc.rAddressMode);
    const uint32_t mag = (desc.magFilter == MTLSamplerMinMagFilterLinear) ? 1u : 0u;
    const uint32_t min = (desc.minFilter == MTLSamplerMinMagFilterLinear) ? 1u : 0u;
    const uint32_t mip = (desc.mipFilter == MTLSamplerMipFilterLinear) ? 2u :
                         (desc.mipFilter == MTLSamplerMipFilterNearest) ? 1u : 0u;
    const uint32_t unnorm = desc.normalizedCoordinates ? 0u : 1u;
    s->_sampDesc[0] = (sx << 0) | (sy << 3) | (sz << 6) | (unnorm << 15) | (1u << 28);
    s->_sampDesc[1] = 0u;
    s->_sampDesc[2] = (mag << 20) | (min << 22) | (mip << 26); // S_008F38_MIP_FILTER is bits [27:26], NOT [25:24] (Z_FILTER)!
    s->_sampDesc[3] = 0u;
    return s;
}

- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)desc {
    PhxMTLPluginDepthStencil *ds = [PhxMTLPluginDepthStencil new];
    ds->_dev = self;
    ds->_label = [desc.label copy];
    ds->_depthCompare = desc ? desc.depthCompareFunction : MTLCompareFunctionAlways;
    ds->_depthWrite = desc ? desc.depthWriteEnabled : NO;
    MTLStencilDescriptor *f = desc ? desc.frontFaceStencil : nil;
    MTLStencilDescriptor *b = desc ? desc.backFaceStencil : nil;
    auto isActiveStencil = [](MTLStencilDescriptor *sd) -> BOOL {
        if (!sd) return NO;
        return sd.stencilCompareFunction != MTLCompareFunctionAlways ||
               sd.stencilFailureOperation != MTLStencilOperationKeep ||
               sd.depthFailureOperation != MTLStencilOperationKeep ||
               sd.depthStencilPassOperation != MTLStencilOperationKeep;
    };
    ds->_hasStencil = isActiveStencil(f) || isActiveStencil(b);
    ds->_frontCompare   = f ? mtlCompareToGfx11(f.stencilCompareFunction) : 7u;
    ds->_frontFail      = f ? mtlStencilOpToGfx11(f.stencilFailureOperation) : V_02842C_STENCIL_KEEP;
    ds->_frontDepthFail = f ? mtlStencilOpToGfx11(f.depthFailureOperation) : V_02842C_STENCIL_KEEP;
    ds->_frontPass      = f ? mtlStencilOpToGfx11(f.depthStencilPassOperation) : V_02842C_STENCIL_KEEP;
    ds->_frontReadMask  = f ? static_cast<uint8_t>(f.readMask & 0xFFu) : 0xFFu;
    ds->_frontWriteMask = f ? static_cast<uint8_t>(f.writeMask & 0xFFu) : 0xFFu;
    ds->_backCompare    = b ? mtlCompareToGfx11(b.stencilCompareFunction) : ds->_frontCompare;
    ds->_backFail       = b ? mtlStencilOpToGfx11(b.stencilFailureOperation) : ds->_frontFail;
    ds->_backDepthFail  = b ? mtlStencilOpToGfx11(b.depthFailureOperation) : ds->_frontDepthFail;
    ds->_backPass       = b ? mtlStencilOpToGfx11(b.depthStencilPassOperation) : ds->_frontPass;
    ds->_backReadMask   = b ? static_cast<uint8_t>(b.readMask & 0xFFu) : ds->_frontReadMask;
    ds->_backWriteMask  = b ? static_cast<uint8_t>(b.writeMask & 0xFFu) : ds->_frontWriteMask;
    return ds;
}

- (id<MTLFence>)newFence {
    PhxMTLPluginFence *f = [PhxMTLPluginFence new];
    f->_dev = self;
    return f;
}

- (id<MTLEvent>)newEvent {
    PhxMTLPluginEvent *e = [PhxMTLPluginEvent new];
    e->_dev = self;
    return e;
}

static phx::VertexFormat mtlVertexFormatToPhx(MTLVertexFormat f) {
    switch (f) {
        case MTLVertexFormatFloat:  return phx::VertexFormat::Float;
        case MTLVertexFormatFloat2: return phx::VertexFormat::Float2;
        case MTLVertexFormatFloat3: return phx::VertexFormat::Float3;
        case MTLVertexFormatFloat4: return phx::VertexFormat::Float4;
        case MTLVertexFormatHalf:   return phx::VertexFormat::Half;
        case MTLVertexFormatHalf2:  return phx::VertexFormat::Half2;
        case MTLVertexFormatHalf3:  return phx::VertexFormat::Half3;
        case MTLVertexFormatHalf4:  return phx::VertexFormat::Half4;
        case MTLVertexFormatInt:    return phx::VertexFormat::Int;
        case MTLVertexFormatInt2:   return phx::VertexFormat::Int2;
        case MTLVertexFormatInt3:   return phx::VertexFormat::Int3;
        case MTLVertexFormatInt4:   return phx::VertexFormat::Int4;
        case MTLVertexFormatUInt:   return phx::VertexFormat::UInt;
        case MTLVertexFormatUInt2:  return phx::VertexFormat::UInt2;
        case MTLVertexFormatUInt3:  return phx::VertexFormat::UInt3;
        case MTLVertexFormatUInt4:  return phx::VertexFormat::UInt4;
        case MTLVertexFormatShort:            return phx::VertexFormat::Short;
        case MTLVertexFormatShort2:           return phx::VertexFormat::Short2;
        case MTLVertexFormatShort3:           return phx::VertexFormat::Short3;
        case MTLVertexFormatShort4:           return phx::VertexFormat::Short4;
        case MTLVertexFormatUShort:           return phx::VertexFormat::UShort;
        case MTLVertexFormatUShort2:          return phx::VertexFormat::UShort2;
        case MTLVertexFormatUShort3:          return phx::VertexFormat::UShort3;
        case MTLVertexFormatUShort4:          return phx::VertexFormat::UShort4;
        case MTLVertexFormatShortNormalized:  return phx::VertexFormat::ShortNorm;
        case MTLVertexFormatShort2Normalized: return phx::VertexFormat::Short2Norm;
        case MTLVertexFormatShort3Normalized: return phx::VertexFormat::Short3Norm;
        case MTLVertexFormatShort4Normalized: return phx::VertexFormat::Short4Norm;
        case MTLVertexFormatUShortNormalized:  return phx::VertexFormat::UShortNorm;
        case MTLVertexFormatUShort2Normalized: return phx::VertexFormat::UShort2Norm;
        case MTLVertexFormatUShort3Normalized: return phx::VertexFormat::UShort3Norm;
        case MTLVertexFormatUShort4Normalized: return phx::VertexFormat::UShort4Norm;
        case MTLVertexFormatChar:             return phx::VertexFormat::Char;
        case MTLVertexFormatChar2:            return phx::VertexFormat::Char2;
        case MTLVertexFormatChar3:            return phx::VertexFormat::Char3;
        case MTLVertexFormatChar4:            return phx::VertexFormat::Char4;
        case MTLVertexFormatUChar:            return phx::VertexFormat::UChar;
        case MTLVertexFormatUChar2:           return phx::VertexFormat::UChar2;
        case MTLVertexFormatUChar3:           return phx::VertexFormat::UChar3;
        case MTLVertexFormatUChar4:           return phx::VertexFormat::UChar4;
        case MTLVertexFormatCharNormalized:   return phx::VertexFormat::CharNorm;
        case MTLVertexFormatChar2Normalized:  return phx::VertexFormat::Char2Norm;
        case MTLVertexFormatChar3Normalized:  return phx::VertexFormat::Char3Norm;
        case MTLVertexFormatChar4Normalized:  return phx::VertexFormat::Char4Norm;
        case MTLVertexFormatUCharNormalized:  return phx::VertexFormat::UCharNorm;
        case MTLVertexFormatUChar2Normalized: return phx::VertexFormat::UChar2Norm;
        case MTLVertexFormatUChar3Normalized: return phx::VertexFormat::UChar3Norm;
        case MTLVertexFormatUChar4Normalized: return phx::VertexFormat::UChar4Norm;
        case MTLVertexFormatUChar4Normalized_BGRA: return phx::VertexFormat::UChar4NormBGRA;
        default: return phx::VertexFormat::Invalid;
    }
}

// ---- AIR -> NIR -> ACO -> RDNA3 ISA Pipeline Compilation ----
- (BOOL)compileFunction:(id<MTLFunction>)fn wgSize:(MTLSize)wg vertexDesc:(MTLVertexDescriptor *)vdesc
                 linked:(MTLLinkedFunctions *)linked
            compiledOut:(phx::CompiledShader &)out codeBoOut:(PhxMTLPluginBuffer * __strong *)boOut
                  error:(NSError **)error {
    if (error) *error = nil;
    const uint64_t lookupNo = _isaLookupCount.fetch_add(1, std::memory_order_relaxed) + 1u;
    if ((lookupNo & 255u) == 0u) {
        os_log_info(OS_LOG_DEFAULT,
                    "PhxMTL ISA cache lookups=%llu memHits=%llu diskHits=%llu waits=%llu compiles=%llu",
                    (unsigned long long)lookupNo,
                    (unsigned long long)_isaMemoryHitCount.load(std::memory_order_relaxed),
                    (unsigned long long)_isaDiskHitCount.load(std::memory_order_relaxed),
                    (unsigned long long)_isaCompileWaitCount.load(std::memory_order_relaxed),
                    (unsigned long long)_isaCompileCount.load(std::memory_order_relaxed));
    }
    uint64_t key = 0;
    if (!hashFunctionBitcode(fn, key)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTLDriver" code:10
                                            userInfo:@{NSLocalizedDescriptionKey: @"MTLFunction has no bitcodeData"}];
        return NO;
    }
    key ^= (static_cast<uint64_t>(wg.width) << 1) ^ (static_cast<uint64_t>(wg.height) << 17) ^
           (static_cast<uint64_t>(wg.depth) << 33);

    if (linked) {
        auto hashFnList = [&](NSArray<id<MTLFunction>> *list, const std::string &tag) {
            if (!list) return;
            for (id<MTLFunction> lf in list) {
                uint64_t lh = 0;
                if (hashFunctionBitcode(lf, lh)) {
                    if (!tag.empty()) lh = fnv1a64(tag.data(), tag.size(), lh);
                    key = (key ^ lh) * 1099511628211ull;
                }
            }
        };
        hashFnList(linked.functions, "");
        hashFnList(linked.privateFunctions, "");
        hashFnList(linked.binaryFunctions, "");
        if ([linked respondsToSelector:@selector(groups)] && linked.groups) {
            for (NSString *gname in linked.groups) {
                hashFnList(linked.groups[gname], gname ? std::string(gname.UTF8String) : "");
            }
        }
    }

    phx::CompileOptions opts;
    opts.workgroupSize[0] = static_cast<uint32_t>(wg.width ?: 64);
    opts.workgroupSize[1] = static_cast<uint32_t>(wg.height ?: 1);
    opts.workgroupSize[2] = static_cast<uint32_t>(wg.depth ?: 1);
    if (vdesc) {
        for (NSUInteger i = 0; i < 31; i++) {
            MTLVertexAttributeDescriptor *ad = vdesc.attributes[i];
            if (!ad || ad.format == MTLVertexFormatInvalid) continue;
            MTLVertexBufferLayoutDescriptor *ld = vdesc.layouts[ad.bufferIndex];
            auto &va = opts.vertexAttrs[i];
            va.valid = true;
            va.bufferIndex = static_cast<uint8_t>(ad.bufferIndex & 31u);
            va.format = mtlVertexFormatToPhx(ad.format);
            va.offset = static_cast<uint32_t>(ad.offset);
            va.stride = ld ? static_cast<uint32_t>(ld.stride) : 0u;
            if (ld) {
                if (ld.stepFunction == MTLVertexStepFunctionConstant) va.stepMode = 0;
                else if (ld.stepFunction == MTLVertexStepFunctionPerInstance) va.stepMode = 2;
                else va.stepMode = 1;
                va.stepRate = static_cast<uint32_t>(ld.stepRate ?: 1);
            }
            // Mix fields independently so wider stride/offset values cannot overlap
            // adjacent packed fields, and include every input that affects lowering.
            key = (key ^ static_cast<uint64_t>(i)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.bufferIndex)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.format)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.stepMode)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.stride)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.offset)) * 1099511628211ull;
            key = (key ^ static_cast<uint64_t>(va.stepRate)) * 1099511628211ull;
        }
    }

    // 1. In-memory ISA cache and per-key compile de-duplication. Compilation stays
    // parallel across distinct keys while callers for one key share its cache fill.
    std::shared_ptr<PhxCompileFlight> compileFlight;
    for (;;) {
        std::unique_lock<std::mutex> lock(_isaCacheMutex);
        auto cached = _isaCache.find(key);
        if (cached != _isaCache.end() && cached->second.codeBo) {
            _isaMemoryHitCount.fetch_add(1, std::memory_order_relaxed);
            out = cached->second.shader;
            *boOut = cached->second.codeBo;
            return YES;
        }
        auto active = _compileFlights.find(key);
        if (active != _compileFlights.end()) {
            _isaCompileWaitCount.fetch_add(1, std::memory_order_relaxed);
            compileFlight = active->second;
            compileFlight->completed.wait(lock, [&] { return compileFlight->done; });
            if (!compileFlight->succeeded) {
                if (error) {
                    *error = compileFlight->error ?: [NSError errorWithDomain:@"PhxMTLDriver" code:13
                        userInfo:@{NSLocalizedDescriptionKey: @"Concurrent shader compilation failed"}];
                }
                return NO;
            }
            compileFlight.reset();
            continue;
        }
        compileFlight = std::make_shared<PhxCompileFlight>();
        _compileFlights.emplace(key, compileFlight);
        break;
    }
    PhxCompileFlightPublisher publishCompileCompletion{
        &_isaCacheMutex, &_compileFlights, key, compileFlight
    };

    // 2. Persistent on-disk ISA cache (<0.1 ms, skips LLVM bitcode parsing + NIR + ACO!)
    const char *dumpDir = phxDumpDir();
    if (!dumpDir && phxLoadDiskIsa(key, out)) {
        _isaDiskHitCount.fetch_add(1, std::memory_order_relaxed);
        PhxMTLPluginBuffer *codeBo = [PhxMTLPluginBuffer new];
        codeBo->_dev = self;
        codeBo->_length = out.code.size() * 4u;
        codeBo->_isExec = YES;
        if ([self allocBoSize:codeBo->_length + 4096u executable:YES zero:NO
                    handleOut:&codeBo->_handle gpuVaOut:&codeBo->_gpuAddress
                    cpuPtrOut:&codeBo->_cpuPtr actualSizeOut:&codeBo->_allocSize]) {
            std::memcpy(codeBo->_cpuPtr, out.code.data(), out.code.size() * 4u);
            {
                std::lock_guard<std::mutex> g(_isaCacheMutex);
                _isaCache[key] = CachedIsaEntry{ out, codeBo };
            }
            *boOut = codeBo;
            publishCompileCompletion.succeeded = true;
            return YES;
        }
    }

    // 3. Cache miss: parse AIR bitcode, merge linked functions, and compile AIR -> NIR -> ACO -> RDNA3 ISA
    air::AirModule mod;
    size_t funcIdx = 0;
    uint64_t dummyKey = 0;
    std::string err;
    if (!extractFunctionAirModule(fn, mod, funcIdx, dummyKey, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTLDriver" code:10
                                            userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        publishCompileCompletion.error = error ? *error : nil;
        return NO;
    }

    if (linked) {
        auto mergeOneFn = [&](id<MTLFunction> lf, const std::string &extraAlias) {
            if (!lf) return;
            air::AirModule lmod;
            size_t lIdx = 0;
            uint64_t lHash = 0;
            std::string lErr;
            if (!extractFunctionAirModule(lf, lmod, lIdx, lHash, lErr)) return;
            for (const auto &f : lmod.functions) {
                if (f.blocks.empty()) continue;
                bool exists = false;
                for (const auto &ef : mod.functions) if (ef.name == f.name && !ef.blocks.empty()) { exists = true; break; }
                if (!exists) mod.functions.push_back(f);
            }
            auto addAlias = [&](const std::string &alias) {
                if (alias.empty() || lIdx >= lmod.functions.size() || lmod.functions[lIdx].blocks.empty()) return;
                for (const auto &ef : mod.functions) if (ef.name == alias && !ef.blocks.empty()) return;
                air::AirFunction copy = lmod.functions[lIdx];
                copy.name = alias;
                mod.functions.push_back(std::move(copy));
            };
            if (lf.name) addAlias(std::string(lf.name.UTF8String));
            if (!extraAlias.empty()) addAlias(extraAlias);
        };
        auto mergeFnList = [&](NSArray<id<MTLFunction>> *list, const std::string &extraAlias) {
            if (!list) return;
            for (id<MTLFunction> lf in list) mergeOneFn(lf, extraAlias);
        };
        mergeFnList(linked.functions, "");
        mergeFnList(linked.privateFunctions, "");
        mergeFnList(linked.binaryFunctions, "");
        if ([linked respondsToSelector:@selector(groups)] && linked.groups) {
            for (NSString *gname in linked.groups) {
                NSArray<id<MTLFunction>> *glist = linked.groups[gname];
                mergeFnList(glist, gname ? std::string(gname.UTF8String) : "");
            }
        }
        const size_t nOrig = mod.functions.size();
        if (funcIdx < nOrig) {
            std::vector<id<MTLFunction>> allLinked;
            if (linked.functions) for (id<MTLFunction> f in linked.functions) allLinked.push_back(f);
            if (linked.privateFunctions) for (id<MTLFunction> f in linked.privateFunctions) allLinked.push_back(f);
            if (linked.binaryFunctions) for (id<MTLFunction> f in linked.binaryFunctions) allLinked.push_back(f);
            if (allLinked.size() == 1u) {
                const std::string visSuffix = ".MTL_VISIBLE_FN_REF";
                for (const auto &bl : mod.functions[funcIdx].blocks) {
                    for (const auto &in : bl.insts) {
                        if (in.opcode == "call" && in.callee.size() > visSuffix.size() &&
                            in.callee.compare(in.callee.size() - visSuffix.size(), visSuffix.size(), visSuffix) == 0) {
                            std::string clean = in.callee.substr(0, in.callee.size() - visSuffix.size());
                            mergeOneFn(allLinked[0], clean);
                        }
                    }
                }
            }
        }
    }

    opts.module = &mod;
    if (!phx::compileAirToAco(mod.functions[funcIdx], opts, out, err)) {
        os_log(OS_LOG_DEFAULT, "PhxMTL compile FAIL fn=%{public}s err=%{public}s",
               mod.functions[funcIdx].name.c_str(), err.c_str());
        if (error) *error = [NSError errorWithDomain:@"PhxMTLDriver" code:11
                                            userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        publishCompileCompletion.error = error ? *error : nil;
        return NO;
    }
    _isaCompileCount.fetch_add(1, std::memory_order_relaxed);
    os_log_info(OS_LOG_DEFAULT, "PhxMTL compile OK fn=%{public}s st=%d isa=%zuB vgpr=%u scr=%uB dt=%lluus",
                mod.functions[funcIdx].name.c_str(), (int)mod.functions[funcIdx].stage, out.code.size() * 4u,
                out.numVgprs, out.scratchBytesPerWave, (unsigned long long)out.compileUs);
    if (dumpDir) {
        if ([fn respondsToSelector:@selector(bitcodeData)]) {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Warc-performSelector-leaks"
            NSData *d = [fn performSelector:@selector(bitcodeData)];
            #pragma clang diagnostic pop
            if (d) {
                std::string p = std::string(dumpDir) + "/" + mod.functions[funcIdx].name + ".bc";
                FILE *fp = std::fopen(p.c_str(), "wb");
                if (fp) { std::fwrite(d.bytes, 1, d.length, fp); std::fclose(fp); }
            }
        }
    } else {
        phxSaveDiskIsa(key, out);
    }

    PhxMTLPluginBuffer *codeBo = [PhxMTLPluginBuffer new];
    codeBo->_dev = self;
    codeBo->_length = out.code.size() * 4u;
    codeBo->_isExec = YES;
    if (![self allocBoSize:codeBo->_length + 4096u executable:YES zero:NO
                 handleOut:&codeBo->_handle gpuVaOut:&codeBo->_gpuAddress
                 cpuPtrOut:&codeBo->_cpuPtr actualSizeOut:&codeBo->_allocSize]) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTLDriver" code:12
                                            userInfo:@{NSLocalizedDescriptionKey: @"Failed to allocate shader ISA BO"}];
        publishCompileCompletion.error = error ? *error : nil;
        return NO;
    }
    std::memcpy(codeBo->_cpuPtr, out.code.data(), out.code.size() * 4u);
    {
        std::lock_guard<std::mutex> g(_isaCacheMutex);
        _isaCache[key] = CachedIsaEntry{ out, codeBo };
    }
    *boOut = codeBo;
    publishCompileCompletion.succeeded = true;
    return YES;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction error:(NSError **)error {
    if (error) *error = nil;
    PhxMTLPluginBuffer *codeBo = nil;
    phx::CompiledShader cs;
    if (![self compileFunction:computeFunction wgSize:MTLSizeMake(64, 1, 1) vertexDesc:nil linked:nil compiledOut:cs codeBoOut:&codeBo error:error])
        return nil;
    PhxMTLPluginComputePipeline *pso = [PhxMTLPluginComputePipeline new];
    pso->_dev = self;
    pso->_fn = computeFunction;
    pso->_codeBo = codeBo;
    pso->_compiled = std::move(cs);
    return pso;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                                             error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                             options:(MTLPipelineOption)options
                                                          reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                                               error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    if (error) *error = nil;
    PhxMTLPluginBuffer *codeBo = nil;
    phx::CompiledShader cs;
    if (![self compileFunction:descriptor.computeFunction wgSize:MTLSizeMake(64, 1, 1) vertexDesc:nil
                        linked:descriptor.linkedFunctions compiledOut:cs codeBoOut:&codeBo error:error])
        return nil;
    PhxMTLPluginComputePipeline *pso = [PhxMTLPluginComputePipeline new];
    pso->_dev = self;
    pso->_fn = descriptor.computeFunction;
    pso->_codeBo = codeBo;
    pso->_compiled = std::move(cs);
    return pso;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                               error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        MTLAutoreleasedComputePipelineReflection refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        MTLAutoreleasedComputePipelineReflection refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)desc error:(NSError **)error {
    if (error) *error = nil;
    if (!desc || !desc.vertexFunction) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTLDriver" code:20
                                            userInfo:@{NSLocalizedDescriptionKey: @"Missing vertexFunction"}];
        return nil;
    }
    PhxMTLPluginBuffer *vsBo = nil, *psBo = nil;
    phx::CompiledShader vsCs, psCs;
    if (![self compileFunction:desc.vertexFunction wgSize:MTLSizeMake(1, 1, 1) vertexDesc:desc.vertexDescriptor
                        linked:desc.vertexLinkedFunctions compiledOut:vsCs codeBoOut:&vsBo error:error])
        return nil;
    if (desc.fragmentFunction) {
        if (![self compileFunction:desc.fragmentFunction wgSize:MTLSizeMake(1, 1, 1) vertexDesc:nil
                            linked:desc.fragmentLinkedFunctions compiledOut:psCs codeBoOut:&psBo error:error])
            return nil;
    }

    PhxMTLPluginRenderPipeline *pso = [PhxMTLPluginRenderPipeline new];
    pso->_dev = self;
    pso->_vsFn = desc.vertexFunction;
    pso->_psFn = desc.fragmentFunction;
    pso->_vsCodeBo = vsBo;
    pso->_psCodeBo = psBo;
    pso->_vsCompiled = std::move(vsCs);
    pso->_psCompiled = std::move(psCs);
    bool hasVsExp = false, hasPsDoneExp = false;
    for (uint32_t ins : pso->_vsCompiled.code) {
        if ((ins & 0xFC000000u) == 0xF8000000u) { hasVsExp = true; break; }
    }
    for (uint32_t ins : pso->_psCompiled.code) {
        if ((ins & 0xFC000800u) == 0xF8000800u) { hasPsDoneExp = true; break; }
    }
    pso->_isaExportsValid = (hasVsExp && hasPsDoneExp);

    for (uint32_t m = 0; m < 4u; m++) {
        MTLRenderPipelineColorAttachmentDescriptor *att = desc.colorAttachments[m];
        if (att && att.pixelFormat != MTLPixelFormatInvalid) {
            pso->_hasColorAtt[m] = YES;
            pso->_writeMask[m] = mtlWriteMaskToGfx11(att.writeMask);
            if (att.blendingEnabled) {
                pso->_blendEnabled[m] = YES;
                pso->_cbBlendControl[m] =
                    S_028780_COLOR_SRCBLEND(mtlBlendFactorToGfx11(att.sourceRGBBlendFactor)) |
                    S_028780_COLOR_COMB_FCN(mtlBlendOpToGfx11(att.rgbBlendOperation)) |
                    S_028780_COLOR_DESTBLEND(mtlBlendFactorToGfx11(att.destinationRGBBlendFactor)) |
                    S_028780_ALPHA_SRCBLEND(mtlBlendFactorToGfx11(att.sourceAlphaBlendFactor)) |
                    S_028780_ALPHA_COMB_FCN(mtlBlendOpToGfx11(att.alphaBlendOperation)) |
                    S_028780_ALPHA_DESTBLEND(mtlBlendFactorToGfx11(att.destinationAlphaBlendFactor)) |
                    S_028780_SEPARATE_ALPHA_BLEND(1) |
                    S_028780_ENABLE(1);
            } else {
                pso->_blendEnabled[m] = NO;
                pso->_cbBlendControl[m] = 0u;
            }
        } else {
            pso->_hasColorAtt[m] = NO;
            pso->_writeMask[m] = 0xFu;
            pso->_blendEnabled[m] = NO;
            pso->_cbBlendControl[m] = 0u;
        }
    }
    return pso;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                             error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_queue_t cq = _compileQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_async(cq, ^{
        NSError *err = nil;
        MTLAutoreleasedRenderPipelineReflection refl = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

@end
