//
//  PhxMTLRuntime.mm — Open-Source Direct-PM4 Native Metal Runtime for Radeon 780M (GFX1103).
//  Compiles AIR -> Mesa NIR -> Mesa ACO -> RDNA3 ISA and emits raw GFX11 PM4 directly to PhxGPU.kext.
//
#import "PhxMTLRuntime.h"
#include "../../compiler/air2aco/air_compiler.h"
#include "../../include/phx_gpu_abi.h"
#include "amd/common/ac_cmdbuf.h"
#include "amd/common/ac_descriptors.h"
#include "amd/common/ac_rgp.h"
#include "amd/common/ac_cmdbuf_cp.h"
#include "amd/common/ac_debug.h"
#include "amd/common/ac_gpu_info.h"
#include "amd/common/ac_pm4.h"
#include "amd/common/amdgfxregs.h"
#include "amd/common/sid.h"

#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <cstring>
#include <memory>
#include <vector>

namespace {

static uint64_t nowUs() {
    static mach_timebase_info_data_t tb = {};
    if (!tb.denom) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer / tb.denom) / 1000ull;
}

// GFX11 (RDNA3) Compute SH registers & PM4 opcodes (byte offsets, SH base = 0xB000)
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

} // namespace

// ---- Internal Interfaces ---------------------------------------------------------------------------------

@interface PhxMTLDevice () {
@public
    io_connect_t _conn;
    PhxGpuInfo _info;
    PhxMTLBuffer *_attrRingBo;
}
- (BOOL)allocBoWithSize:(uint64_t)size executable:(BOOL)exec
              handleOut:(uint32_t *)hOut
               gpuVaOut:(uint64_t *)vaOut
              cpuPtrOut:(void **)ptrOut
          actualSizeOut:(uint64_t *)szOut;
- (BOOL)importUserptr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec
            handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut;
- (void)freeBoHandle:(uint32_t)handle gpuVa:(uint64_t)va cpuPtr:(void *)ptr size:(uint64_t)size;
- (BOOL)submitIbVa:(uint64_t)ibVa bytes:(uint32_t)bytes ring:(uint32_t)ring seqOut:(uint64_t *)seqOut;
- (BOOL)waitRing:(uint32_t)ring seq:(uint64_t)seq timeoutUs:(uint32_t)timeoutUs;
@end

@interface PhxMTLBuffer () {
@public
    __weak PhxMTLDevice *_dev;
    uint32_t _handle;
    uint64_t _allocSize;
    NSUInteger _length;
    uint64_t _gpuAddress;
    void *_cpuPtr;
}
@end

@implementation PhxMTLBuffer
- (NSUInteger)length { return _length; }
- (uint64_t)gpuAddress { return _gpuAddress; }
- (void *)contents { return _cpuPtr; }
- (void)dealloc {
    PhxMTLDevice *d = _dev;
    if (d && _handle)
        [d freeBoHandle:_handle gpuVa:_gpuAddress cpuPtr:_cpuPtr size:_allocSize];
}
@end

@interface PhxMTLTexture () {
@public
    PhxMTLBuffer *_backing;
    NSUInteger _width;
    NSUInteger _height;
    NSUInteger _pitchPixels;
    NSUInteger _bytesPerRow;
    MTLPixelFormat _pixelFormat;
    uint32_t _imgDesc[8]; // GFX11 SQ_IMG_RSRC_WORD0..7
}
@end

@implementation PhxMTLTexture
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)bytesPerRow { return _bytesPerRow; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
- (uint64_t)gpuAddress { return _backing ? _backing.gpuAddress : 0ull; }
- (void *)contents { return _backing ? _backing.contents : nullptr; }
@end

@interface PhxMTLSamplerState () {
@public
    BOOL _linearFilter;
    uint32_t _sampDesc[4]; // GFX11 SQ_IMG_SAMP_WORD0..3
}
@end

@implementation PhxMTLSamplerState
- (BOOL)linearFilter { return _linearFilter; }
@end

@interface PhxMTLFunction () {
@public
    std::shared_ptr<air::AirModule> _module;
    size_t _funcIndex;
    NSString *_name;
    MTLFunctionType _functionType;
}
@end

@implementation PhxMTLFunction
- (NSString *)name { return _name; }
- (MTLFunctionType)functionType { return _functionType; }
@end

@interface PhxMTLLibrary () {
@public
    std::shared_ptr<air::AirModule> _module;
    NSArray<NSString *> *_functionNames;
}
@end

@implementation PhxMTLLibrary
- (NSArray<NSString *> *)functionNames { return _functionNames; }
- (nullable PhxMTLFunction *)newFunctionWithName:(NSString *)name {
    if (!_module || !name) return nil;
    std::string target(name.UTF8String);
    for (size_t i = 0; i < _module->functions.size(); i++) {
        if (_module->functions[i].name == target) {
            PhxMTLFunction *fn = [PhxMTLFunction new];
            fn->_module = _module;
            fn->_funcIndex = i;
            fn->_name = [name copy];
            switch (_module->functions[i].stage) {
            case air::Stage::Vertex:   fn->_functionType = MTLFunctionTypeVertex; break;
            case air::Stage::Fragment: fn->_functionType = MTLFunctionTypeFragment; break;
            default:                   fn->_functionType = MTLFunctionTypeKernel; break;
            }
            return fn;
        }
    }
    return nil;
}
@end

@interface PhxMTLComputePipelineState () {
@public
    PhxMTLBuffer *_codeBo;
    phx::CompiledShader _compiled;
}
@end

@implementation PhxMTLComputePipelineState
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth { return _compiled.waveSize; }
- (uint64_t)compileMicroseconds { return _compiled.compileUs; }
- (NSUInteger)isaByteLength { return _compiled.code.size() * 4u; }
- (NSUInteger)sgprCount { return _compiled.numSgprs; }
- (NSUInteger)vgprCount { return _compiled.numVgprs; }
@end

@interface PhxMTLRenderPipelineState () {
@public
    PhxMTLBuffer *_vsCodeBo;
    PhxMTLBuffer *_psCodeBo;
    phx::CompiledShader _vsCompiled;
    phx::CompiledShader _psCompiled;
}
@end

@implementation PhxMTLRenderPipelineState
- (uint64_t)vertexCompileMicroseconds { return _vsCompiled.compileUs; }
- (uint64_t)fragmentCompileMicroseconds { return _psCompiled.compileUs; }
- (NSUInteger)vertexIsaByteLength { return _vsCompiled.code.size() * 4u; }
- (NSUInteger)fragmentIsaByteLength { return _psCompiled.code.size() * 4u; }
@end

@interface PhxMTLCommandBuffer () {
@public
    PhxMTLDevice *_dev;
    PhxMTLBuffer *_ibBo;
    PhxMTLBuffer *_scratchBo; // Holds per-dispatch arg tables & inline setBytes data
    uint32_t _ibDwords;
    uint32_t _scratchOff;
    uint64_t _submitSeq;
    uint64_t _commitStartUs;
    uint64_t _gpuMicroseconds;
    uint32_t _ipType;
    BOOL _committed;
    BOOL _preambleEmitted;
}
- (void)emitDw:(uint32_t)dw;
- (void)emitSh:(uint32_t)reg val:(uint32_t)v;
- (void)emitSh2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1;
- (void)emitSh3:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1 v2:(uint32_t)v2;
- (void)emitGfxSh:(uint32_t)reg val:(uint32_t)v;
- (void)emitGfxSh2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1;
- (void)emitCtx:(uint32_t)reg val:(uint32_t)v;
- (void)emitCtx2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1;
- (void)emitUcfg:(uint32_t)reg val:(uint32_t)v;
- (uint64_t)allocScratch:(uint32_t)bytes align:(uint32_t)align cpuOut:(void **)cpuOut;
@end

@interface PhxMTLComputeCommandEncoder () {
@public
    PhxMTLCommandBuffer *_cb;
    PhxMTLComputePipelineState *_pso;
    uint64_t _bufVas[32];
    uint32_t _texDescs[32][8];
    uint32_t _sampDescs[16][4];
    uint32_t _dispatchCount;
}
@end

@implementation PhxMTLComputeCommandEncoder
- (void)setComputePipelineState:(PhxMTLComputePipelineState *)state {
    _pso = state;
    if (!state || !_cb) return;
    if (!_cb->_preambleEmitted) {
        [_cb emitSh3:kRegComputeStartX v0:0 v1:0 v2:0];
        [_cb emitSh2:kRegComputeStaticSe0 v0:0xFFFFFFFFu v1:0xFFFFFFFFu];
        [_cb emitSh:kRegComputeTmpringSz val:0];
        _cb->_preambleEmitted = YES;
    }
    const uint64_t va = state->_codeBo.gpuAddress;
    [_cb emitSh2:kRegComputePgmLo v0:static_cast<uint32_t>(va >> 8) v1:static_cast<uint32_t>(va >> 40)];
    [_cb emitSh2:kRegComputePgmRsrc1 v0:state->_compiled.rsrc1 v1:state->_compiled.rsrc2];
    [_cb emitSh:kRegComputePgmRsrc3 val:state->_compiled.rsrc3];
    [_cb emitSh:kRegComputeResourceLim val:0u];
}

- (void)setBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32)
        _bufVas[index] = buffer ? (buffer.gpuAddress + offset) : 0ull;
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || !length || index >= 32 || !_cb) return;
    void *dst = nullptr;
    uint64_t va = [_cb allocScratch:static_cast<uint32_t>(length) align:16u cpuOut:&dst];
    if (dst) {
        std::memcpy(dst, bytes, length);
        _bufVas[index] = va;
    }
}

- (void)setTexture:(nullable PhxMTLTexture *)texture atIndex:(NSUInteger)index {
    if (index >= 32) return;
    if (texture) std::memcpy(_texDescs[index], texture->_imgDesc, sizeof(_texDescs[index]));
    else std::memset(_texDescs[index], 0, sizeof(_texDescs[index]));
}

- (void)setSamplerState:(nullable PhxMTLSamplerState *)sampler atIndex:(NSUInteger)index {
    if (index >= 16) return;
    if (sampler) std::memcpy(_sampDescs[index], sampler->_sampDesc, sizeof(_sampDescs[index]));
    else std::memset(_sampDescs[index], 0, sizeof(_sampDescs[index]));
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (!_cb) return;
    // Wait for prior compute waves (CS_PARTIAL_FLUSH = 7, EVENT_INDEX = 4) + GFX11 MEC cache flush
    [_cb emitDw:pkt3Raw(kPkt3EventWrite, 0)];
    [_cb emitDw:7u | (4u << 8)]; // EVENT_TYPE=CS_PARTIAL_FLUSH(7), EVENT_INDEX=4
    [_cb emitDw:pkt3Raw(kPkt3AcquireMem, 6)];
    [_cb emitDw:0u];             // MEC engine_flag = 0
    [_cb emitDw:0xFFFFFFFFu];    // CP_COHER_SIZE
    [_cb emitDw:0x000000FFu];    // CP_COHER_SIZE_HI (0xFF on GFX11 MEC!)
    [_cb emitDw:0u];             // CP_COHER_BASE
    [_cb emitDw:0u];             // CP_COHER_BASE_HI
    [_cb emitDw:0x0Au];          // POLL_INTERVAL
    // GCR_CNTL: GL2_WB(15) | GL2_INV(14) | GL1_INV(9) | GLV_INV(8) | GLK_INV(7) | GLI_INV(0)
    [_cb emitDw:0x0000C381u];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_cb || !_pso) return;
    if (_dispatchCount > 0) {
        // Automatic compute coherence between chained dispatches inside one command buffer
        [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    // Arg table layout matching air_to_nir_aco.cpp:
    //   [0..255]:    uint64_t bufVas[32]
    //   [256..1279]: uint32_t texDescs[32][8]  (SQ_IMG_RSRC)
    //   [1280..1535]:uint32_t sampDescs[16][4] (SQ_IMG_SAMP)
    void *argCpu = nullptr;
    const uint64_t argVa = [_cb allocScratch:1536u align:64u cpuOut:&argCpu];
    if (!argCpu) return;
    uint8_t *p = static_cast<uint8_t *>(argCpu);
    std::memcpy(p + 0,    _bufVas,   sizeof(_bufVas));
    std::memcpy(p + 256,  _texDescs, sizeof(_texDescs));
    std::memcpy(p + 1280, _sampDescs, sizeof(_sampDescs));

    const uint32_t tx = threadsPerThreadgroup.width ? static_cast<uint32_t>(threadsPerThreadgroup.width) : _pso->_compiled.workgroupSize[0];
    const uint32_t ty = threadsPerThreadgroup.height ? static_cast<uint32_t>(threadsPerThreadgroup.height) : _pso->_compiled.workgroupSize[1];
    const uint32_t tz = threadsPerThreadgroup.depth ? static_cast<uint32_t>(threadsPerThreadgroup.depth) : _pso->_compiled.workgroupSize[2];
    [_cb emitSh3:kRegComputeNumThreadX v0:tx v1:ty v2:tz];
    [_cb emitSh2:kRegComputeUserData0 v0:static_cast<uint32_t>(argVa) v1:static_cast<uint32_t>(argVa >> 32)];

    const uint32_t init = (1u << 0) | (1u << 2) | (1u << 6) | ((_pso->_compiled.waveSize == 32u ? 1u : 0u) << 15);
    [_cb emitDw:pkt3Cs(kPkt3DispatchDirect, 3)];
    [_cb emitDw:static_cast<uint32_t>(threadgroupsPerGrid.width)];
    [_cb emitDw:static_cast<uint32_t>(threadgroupsPerGrid.height)];
    [_cb emitDw:static_cast<uint32_t>(threadgroupsPerGrid.depth)];
    [_cb emitDw:init];
    _dispatchCount++;
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    MTLSize groups = MTLSizeMake(
        (threadsPerGrid.width + threadsPerThreadgroup.width - 1) / threadsPerThreadgroup.width,
        (threadsPerGrid.height + threadsPerThreadgroup.height - 1) / threadsPerThreadgroup.height,
        (threadsPerGrid.depth + threadsPerThreadgroup.depth - 1) / threadsPerThreadgroup.depth);
    [self dispatchThreadgroups:groups threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)endEncoding {}
@end

// ---- GFX11 Hardware Graphics Render Command Encoder (PHX_AMDGPU_HW_IP_GFX) -------------------------------

@interface PhxMTLRenderCommandEncoder () {
@public
    PhxMTLCommandBuffer *_cb;
    PhxMTLTexture *_colorTarget;
    PhxMTLRenderPipelineState *_pso;
    uint64_t _vsBufVas[32];
    uint64_t _psBufVas[32];
    uint32_t _psTexDescs[32][8];
    uint32_t _psSampDescs[16][4];
    BOOL _targetEmitted;
}
@end

static inline uint32_t f32Bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

@implementation PhxMTLRenderCommandEncoder

- (void)emitRenderTargetAndState {
    if (_targetEmitted || !_cb || !_colorTarget) return;
    _targetEmitted = YES;
    const uint32_t w = static_cast<uint32_t>(_colorTarget.width);
    const uint32_t h = static_cast<uint32_t>(_colorTarget.height);
    const uint32_t pitch = static_cast<uint32_t>(_colorTarget->_pitchPixels);
    const uint64_t va = _colorTarget.gpuAddress;
    const bool isBgra = (_colorTarget.pixelFormat == MTLPixelFormatBGRA8Unorm ||
                         _colorTarget.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB);

    // Emit GFX1103 hardware graphics preamble (note: GFX11 does NOT use PKT3_CLEAR_STATE!)
    [_cb emitDw:pkt3Raw(PKT3_CONTEXT_CONTROL, 1)];
    [_cb emitDw:S_281_UPDATE_LOAD_ENABLES(1)];
    [_cb emitDw:S_282_UPDATE_SHADOW_ENABLES(1)];

    struct radeon_info rinfo;
    std::memset(&rinfo, 0, sizeof(rinfo));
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
    rinfo.pc_lines = 64;
    rinfo.gb_addr_config = 0x00000242u;
    rinfo.has_clear_state = false;
    rinfo.has_set_context_pairs_packed = false;
    rinfo.compiler_info.gfx_level = GFX11;
    struct ac_pm4_state *pm4 = ac_pm4_create_sized(&rinfo, false, 512, false);
    if (pm4) {
        struct ac_preamble_state pstate{};
        ac_init_graphics_preamble_state(&pstate, pm4);
        ac_pm4_finalize(pm4);
        for (unsigned i = 0; i < pm4->ndw; i++)
            [_cb emitDw:pm4->pm4[i]];
        ac_pm4_free_state(pm4);
    }

    [_cb emitCtx:R_028000_DB_RENDER_CONTROL val:0u];
    [_cb emitCtx:R_028408_VGT_INDX_OFFSET val:0u];
    [_cb emitCtx:R_028230_PA_SC_EDGERULE val:0xAAAAAAAAu];
    [_cb emitCtx:R_028838_PA_CL_NGG_CNTL val:S_028838_INDEX_BUF_EDGE_FLAG_ENA(0) | S_028838_VERTEX_REUSE_DEPTH(30)];
    [_cb emitCtx:R_028BE4_PA_SU_VTX_CNTL val:S_028BE4_PIX_CENTER(1) | S_028BE4_ROUND_MODE(V_028BE4_X_ROUND_TO_EVEN) |
                                             S_028BE4_QUANT_MODE(V_028BE4_X_16_8_FIXED_POINT_1_256TH)];
    [_cb emitCtx:R_028BE8_PA_CL_GB_VERT_CLIP_ADJ val:f32Bits(1.0f)];
    [_cb emitCtx:R_028BEC_PA_CL_GB_VERT_DISC_ADJ val:f32Bits(1.0f)];
    [_cb emitCtx:R_028BF0_PA_CL_GB_HORZ_CLIP_ADJ val:f32Bits(1.0f)];
    [_cb emitCtx:R_028BF4_PA_CL_GB_HORZ_DISC_ADJ val:f32Bits(1.0f)];
    [_cb emitCtx2:R_028240_PA_SC_GENERIC_SCISSOR_TL v0:S_028240_WINDOW_OFFSET_DISABLE(1) v1:S_028244_BR_X(w) | S_028244_BR_Y(h)];
    [_cb emitCtx:R_028200_PA_SC_WINDOW_OFFSET val:0u];
    [_cb emitCtx:R_02820C_PA_SC_CLIPRECT_RULE val:0x0000FFFFu];
    [_cb emitCtx:R_028234_PA_SU_HARDWARE_SCREEN_OFFSET val:0x00020002u];
    [_cb emitCtx:R_028C44_PA_SC_BINNER_CNTL_0 val:0x19FC0120u];
    [_cb emitCtx:R_028C4C_PA_SC_CONSERVATIVE_RASTERIZATION_CNTL val:0x00100000u];
    [_cb emitCtx:R_028424_CB_FDCC_CONTROL val:S_028424_DISABLE_CONSTANT_ENCODE_SINGLE(1)];
    [_cb emitCtx:R_0286D4_SPI_INTERP_CONTROL_0 val:S_0286D4_FLAT_SHADE_ENA(1) | S_0286D4_PNT_SPRITE_ENA(1)];
    [_cb emitCtx:R_028830_PA_SU_SMALL_PRIM_FILTER_CNTL val:S_028830_SMALL_PRIM_FILTER_ENABLE(1) |
                                                           S_028830_SC_1XMSAA_COMPATIBLE_DISABLE(1)];
    [_cb emitCtx:R_028A98_VGT_DRAW_PAYLOAD_CNTL val:0x00000040u];
    [_cb emitCtx:R_028848_PA_CL_VRS_CNTL val:0u];
    [_cb emitCtx:R_0283D0_PA_SC_VRS_OVERRIDE_CNTL val:0x00000051u];
    [_cb emitCtx:R_028BD4_PA_SC_CENTROID_PRIORITY_0 val:0u];
    [_cb emitCtx:R_028BD8_PA_SC_CENTROID_PRIORITY_1 val:0u];
    [_cb emitCtx:R_028BF8_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0 val:0u];
    [_cb emitCtx:R_028C08_PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0 val:0u];
    [_cb emitCtx:R_028C18_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0 val:0u];
    [_cb emitCtx:R_028C28_PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0 val:0u];

    // GFX11 Geometry Engine / SPI attribute ring MUST be mapped in this client's isolated VMID
    // (RADV's WindowServer re-emits its own ge_rings on every preamble, and PWS EOP idles the pipe first!)
    if (!_cb->_dev->_attrRingBo) {
        _cb->_dev->_attrRingBo = [_cb->_dev newBufferWithLength:2u * 1024u * 1024u options:MTLResourceStorageModeShared];
    }
    if (_cb->_dev->_attrRingBo) {
        const uint64_t attrRingVa = (_cb->_dev->_attrRingBo.gpuAddress + 65535ull) & ~65535ull;
        const uint64_t alignPad   = attrRingVa - _cb->_dev->_attrRingBo.gpuAddress;
        const uint64_t descOff    = 0x180000ull;
        uint32_t *descCpu = reinterpret_cast<uint32_t *>(
            static_cast<uint8_t *>(_cb->_dev->_attrRingBo.contents) + alignPad + descOff);
        ac_build_attr_ring_descriptor(GFX11, false, attrRingVa, 768u * 1024u, 0, descCpu);
        const uint64_t ringDescVa = attrRingVa + descOff;

        rinfo.attribute_ring_size_per_se = 768u * 1024u;
        rinfo.address32_hi = static_cast<uint32_t>(attrRingVa >> 32);
        uint32_t tmpBuf[64];
        struct ac_cmdbuf acCs{};
        acCs.buf = tmpBuf;
        acCs.max_dw = 64;
        ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_BOTTOM_OF_PIPE_TS, 0);
        ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_BOTTOM_OF_PIPE_TS, V_581B_CP_ME, 0, 0);
        ac_emit_cp_gfx11_ge_rings(&acCs, &rinfo, attrRingVa, false);
        for (unsigned i = 0; i < acCs.cdw; i++)
            [_cb emitDw:tmpBuf[i]];
        // Set GFX11 GS ring_offsets pointer (s[0:1] = R_00B220_SPI_SHADER_PGM_LO_GS) to RING_PS_ATTR descriptor!
        [_cb emitGfxSh2:R_00B220_SPI_SHADER_PGM_LO_GS v0:static_cast<uint32_t>(ringDescVa) v1:static_cast<uint32_t>(ringDescVa >> 32)];
    }

    // Clear render target on CPU before GPU draw (clean known background) & program GFX11 CB_COLOR0
    const uint32_t swap = isBgra ? V_028C70_SWAP_STD_REV : V_028C70_SWAP_STD;
    const uint32_t cbInfo = S_028C70_FORMAT_GFX11(V_028C70_COLOR_8_8_8_8) |
                            S_028C70_NUMBER_TYPE(V_028C70_NUMBER_UNORM) |
                            S_028C70_COMP_SWAP(swap) |
                            S_028C70_BLEND_CLAMP(1) |
                            S_028C70_SIMPLE_FLOAT(1);
    const uint32_t cbAttrib = S_028C74_NUM_FRAGMENTS_GFX11(0);
    const uint32_t cbAttrib2 = S_028EC0_MIP0_WIDTH(pitch - 1u) | S_028EC0_MIP0_HEIGHT(h - 1u) | S_028EC0_MAX_MIP(0);
    const uint32_t cbAttrib3 = S_028EE0_MIP0_DEPTH(0) | S_028EE0_RESOURCE_TYPE(1) | S_028EE0_COLOR_SW_MODE(0); // 2D, SW_LINEAR

    [_cb emitCtx:R_028C60_CB_COLOR0_BASE val:static_cast<uint32_t>(va >> 8)];
    [_cb emitCtx:R_028E40_CB_COLOR0_BASE_EXT val:static_cast<uint32_t>(va >> 40)];
    [_cb emitCtx:R_028C6C_CB_COLOR0_VIEW val:0u];
    [_cb emitCtx:R_028C70_CB_COLOR0_INFO val:cbInfo];
    [_cb emitCtx:R_028C74_CB_COLOR0_ATTRIB val:cbAttrib];
    [_cb emitCtx:R_028C78_CB_COLOR0_DCC_CONTROL val:0x00000438u];
    [_cb emitCtx:R_028C94_CB_COLOR0_DCC_BASE val:0u];
    [_cb emitCtx:R_028EA0_CB_COLOR0_DCC_BASE_EXT val:0u];
    [_cb emitCtx:R_028EC0_CB_COLOR0_ATTRIB2 val:cbAttrib2];
    [_cb emitCtx:R_028EE0_CB_COLOR0_ATTRIB3 val:cbAttrib3];
    // Disable MRT 1..7
    for (uint32_t i = 1; i < 8; i++)
        [_cb emitCtx:R_028C70_CB_COLOR0_INFO + i * 0x3Cu val:0u];

    // Color buffer control, masks, blend off, depth/stencil off (exact Phoenix GFX11 values)
    [_cb emitCtx:R_028754_SX_PS_DOWNCONVERT val:V_028754_SX_RT_EXPORT_8_8_8_8];
    [_cb emitCtx:R_028758_SX_BLEND_OPT_EPSILON val:V_028758_8BIT_FORMAT_0_5];
    [_cb emitCtx:R_02875C_SX_BLEND_OPT_CONTROL val:0u];
    for (uint32_t i = 0; i < 8; i++) {
        [_cb emitCtx:R_028760_SX_MRT0_BLEND_OPT + i * 4u val:0x06000600u];
        [_cb emitCtx:R_028780_CB_BLEND0_CONTROL + i * 4u val:0u];
    }
    [_cb emitCtx:R_028808_CB_COLOR_CONTROL val:S_028808_MODE(V_028808_CB_NORMAL) | S_028808_ROP3(0xCCu)];
    [_cb emitCtx:R_028238_CB_TARGET_MASK val:0x0000000Fu];
    [_cb emitCtx:R_02823C_CB_SHADER_MASK val:0x0000000Fu];
    [_cb emitCtx:R_028800_DB_DEPTH_CONTROL val:0x00700770u];
    [_cb emitCtx:R_028804_DB_EQAA val:0x00130000u];
    [_cb emitCtx:R_02800C_DB_RENDER_OVERRIDE val:0x00010000u];
    [_cb emitCtx:R_028010_DB_RENDER_OVERRIDE2 val:0x08000000u];
    [_cb emitCtx:R_02842C_DB_STENCIL_CONTROL val:0u];
    [_cb emitCtx:R_028B70_DB_ALPHA_TO_MASK val:0x00018700u];
    [_cb emitCtx:R_028040_DB_Z_INFO val:0u];
    [_cb emitCtx:R_028044_DB_STENCIL_INFO val:0u];
    [_cb emitCtx:R_028710_SPI_SHADER_Z_FORMAT val:0u];

    // Scissors, viewport (Metal clip space -> [0..w] x [0..h]), rasterizer (no culling)
    [_cb emitCtx2:R_028030_PA_SC_SCREEN_SCISSOR_TL v0:0u v1:S_028034_BR_X(w) | S_028034_BR_Y(h)];
    [_cb emitCtx2:R_028204_PA_SC_WINDOW_SCISSOR_TL v0:0u v1:S_028208_BR_X(w) | S_028208_BR_Y(h)];
    [_cb emitCtx2:R_028250_PA_SC_VPORT_SCISSOR_0_TL v0:S_028250_WINDOW_OFFSET_DISABLE(1) v1:S_028254_BR_X(w) | S_028254_BR_Y(h)];
    [_cb emitCtx2:R_0282D0_PA_SC_VPORT_ZMIN_0 v0:f32Bits(0.0f) v1:f32Bits(1.0f)];

    [_cb emitCtx:R_02843C_PA_CL_VPORT_XSCALE  val:f32Bits(w * 0.5f)];
    [_cb emitCtx:R_028440_PA_CL_VPORT_XOFFSET val:f32Bits(w * 0.5f)];
    [_cb emitCtx:R_028444_PA_CL_VPORT_YSCALE  val:f32Bits(-0.5f * h)];
    [_cb emitCtx:R_028448_PA_CL_VPORT_YOFFSET val:f32Bits(h * 0.5f)];
    [_cb emitCtx:R_02844C_PA_CL_VPORT_ZSCALE  val:f32Bits(1.0f)];
    [_cb emitCtx:R_028450_PA_CL_VPORT_ZOFFSET val:f32Bits(0.0f)];
    [_cb emitCtx:R_028818_PA_CL_VTE_CNTL val:S_028818_VPORT_X_SCALE_ENA(1) | S_028818_VPORT_X_OFFSET_ENA(1) |
                                             S_028818_VPORT_Y_SCALE_ENA(1) | S_028818_VPORT_Y_OFFSET_ENA(1) |
                                             S_028818_VPORT_Z_SCALE_ENA(1) | S_028818_VPORT_Z_OFFSET_ENA(1) |
                                             S_028818_VTX_W0_FMT(1)];
    [_cb emitCtx:R_028810_PA_CL_CLIP_CNTL val:S_028810_DX_CLIP_SPACE_DEF(1) | S_028810_DX_RASTERIZATION_KILL(0) |
                                              S_028810_DX_LINEAR_ATTR_CLIP_ENA(1)];
    [_cb emitCtx:R_028814_PA_SU_SC_MODE_CNTL val:0x00000244u];
    [_cb emitCtx:R_028A00_PA_SU_POINT_SIZE val:0x00080008u];
    [_cb emitCtx:R_028BDC_PA_SC_LINE_CNTL val:0u];
    [_cb emitCtx:R_028BE0_PA_SC_AA_CONFIG val:0u];
    [_cb emitCtx2:R_028C38_PA_SC_AA_MASK_X0Y0_X1Y0 v0:0xFFFFFFFFu v1:0xFFFFFFFFu];
    [_cb emitCtx:R_028A48_PA_SC_MODE_CNTL_0 val:0x00000022u];
    [_cb emitCtx:R_028A4C_PA_SC_MODE_CNTL_1 val:0x760201BCu];
    [_cb emitCtx:R_028A84_VGT_PRIMITIVEID_EN val:0u];
    [_cb emitCtx:R_028B90_VGT_GS_INSTANCE_CNT val:S_028B90_CNT(1)];
}

- (void)setRenderPipelineState:(PhxMTLRenderPipelineState *)state {
    _pso = state;
    if (!state || !_cb) return;
    [self emitRenderTargetAndState];

    // 1. Bind GFX11 NGG Vertex Shader (HW ES/GS stage)
    const uint64_t vsVa = state->_vsCodeBo.gpuAddress;
    [_cb emitGfxSh2:R_00B320_SPI_SHADER_PGM_LO_ES v0:static_cast<uint32_t>(vsVa >> 8) v1:static_cast<uint32_t>(vsVa >> 40)];
    [_cb emitGfxSh2:R_00B228_SPI_SHADER_PGM_RSRC1_GS v0:state->_vsCompiled.rsrc1 v1:state->_vsCompiled.rsrc2];
    [_cb emitGfxSh:R_00B21C_SPI_SHADER_PGM_RSRC3_GS val:0x003FFFFDu]; // CU_EN=0xfffd (reserves 1 CU for PS), WAVE_LIMIT=63
    [_cb emitGfxSh:R_00B204_SPI_SHADER_PGM_RSRC4_GS val:S_00B204_CU_EN_GFX11(1) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(63) |
                                                        S_00B204_INST_PREF_SIZE(state->_vsCompiled.rsrc3 & 0xFu)];

    const uint32_t nParams = state->_vsCompiled.numParamExports;
    [_cb emitCtx:R_0286C4_SPI_VS_OUT_CONFIG val:S_0286C4_VS_EXPORT_COUNT(nParams ? nParams - 1u : 0u) |
                                                S_0286C4_NO_PC_EXPORT(nParams == 0 ? 1u : 0u)];
    [_cb emitCtx2:R_028708_SPI_SHADER_IDX_FORMAT v0:S_028708_IDX0_EXPORT_FORMAT(V_028708_SPI_SHADER_1COMP)
                                                 v1:S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP)];
    [_cb emitCtx:R_02881C_PA_CL_VS_OUT_CNTL val:0u];
    [_cb emitCtx:R_0287FC_GE_MAX_OUTPUT_PER_SUBGROUP val:S_0287FC_MAX_VERTS_PER_SUBGROUP(128)];
    [_cb emitCtx:R_028B4C_GE_NGG_SUBGRP_CNTL val:S_028B4C_PRIM_AMP_FACTOR(1) | S_028B4C_THDS_PER_SUBGRP(0)];
    [_cb emitCtx:R_028B54_VGT_SHADER_STAGES_EN val:S_028B54_ES_EN(V_028B54_ES_STAGE_REAL) |
                                                   S_028B54_PRIMGEN_EN(1) |
                                                   S_028B54_PRIMGEN_PASSTHRU_EN(1) | S_028B54_GS_W32_EN(1) |
                                                   S_028B54_MAX_PRIMGRP_IN_WAVE(2)];
    [_cb emitUcfg:R_03096C_GE_CNTL val:S_03096C_PRIMS_PER_SUBGRP(128) |
                                       S_03096C_VERTS_PER_SUBGRP(128) |
                                       S_03096C_PRIM_GRP_SIZE_GFX11(252)];
    [_cb emitUcfg:R_030980_GE_PC_ALLOC val:S_030980_OVERSUB_EN(1) | S_030980_NUM_PC_LINES(15u)];

    // 2. Bind GFX11 Pixel Shader (HW PS stage)
    const uint64_t psVa = state->_psCodeBo.gpuAddress;
    [_cb emitGfxSh2:R_00B020_SPI_SHADER_PGM_LO_PS v0:static_cast<uint32_t>(psVa >> 8) v1:static_cast<uint32_t>(psVa >> 40)];
    [_cb emitGfxSh2:R_00B028_SPI_SHADER_PGM_RSRC1_PS v0:state->_psCompiled.rsrc1 v1:state->_psCompiled.rsrc2];
    [_cb emitGfxSh:R_00B01C_SPI_SHADER_PGM_RSRC3_PS val:S_00B01C_CU_EN(0x3Fu) | S_00B01C_WAVE_LIMIT_GFX7(0x3Fu) |
                                                        S_00B01C_LDS_GROUP_SIZE_GFX11(1)];
    [_cb emitGfxSh:R_00B004_SPI_SHADER_PGM_RSRC4_PS val:S_00B004_CU_EN(0u) | S_00B004_INST_PREF_SIZE(2)];

    [_cb emitCtx:R_028714_SPI_SHADER_COL_FORMAT val:S_028714_COL0_EXPORT_FORMAT(state->_psCompiled.spiShaderColFormat)];
    [_cb emitCtx:R_0286CC_SPI_PS_INPUT_ENA val:state->_psCompiled.spiPsInputEna];
    [_cb emitCtx:R_0286D0_SPI_PS_INPUT_ADDR val:state->_psCompiled.spiPsInputAddr];
    [_cb emitCtx:R_0286D8_SPI_PS_IN_CONTROL val:S_0286D8_NUM_INTERP(nParams) | S_0286D8_PS_W32_EN(1)];
    [_cb emitCtx:R_0286E0_SPI_BARYC_CNTL val:0u];
    [_cb emitCtx:R_02880C_DB_SHADER_CONTROL val:S_02880C_Z_ORDER(V_02880C_EARLY_Z_THEN_LATE_Z)];
    for (uint32_t i = 0; i < nParams; i++)
        [_cb emitCtx:R_028644_SPI_PS_INPUT_CNTL_0 + i * 4u val:S_028644_OFFSET(i)];
}

- (void)setVertexBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _vsBufVas[index] = buffer ? (buffer.gpuAddress + offset) : 0ull;
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || !length || index >= 32 || !_cb) return;
    void *dst = nullptr;
    uint64_t va = [_cb allocScratch:static_cast<uint32_t>(length) align:16u cpuOut:&dst];
    if (dst) { std::memcpy(dst, bytes, length); _vsBufVas[index] = va; }
}
- (void)setFragmentBuffer:(nullable PhxMTLBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _psBufVas[index] = buffer ? (buffer.gpuAddress + offset) : 0ull;
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || !length || index >= 32 || !_cb) return;
    void *dst = nullptr;
    uint64_t va = [_cb allocScratch:static_cast<uint32_t>(length) align:16u cpuOut:&dst];
    if (dst) { std::memcpy(dst, bytes, length); _psBufVas[index] = va; }
}
- (void)setFragmentTexture:(nullable PhxMTLTexture *)texture atIndex:(NSUInteger)index {
    if (index >= 32) return;
    if (texture) std::memcpy(_psTexDescs[index], texture->_imgDesc, sizeof(_psTexDescs[index]));
    else std::memset(_psTexDescs[index], 0, sizeof(_psTexDescs[index]));
}
- (void)setFragmentSamplerState:(nullable PhxMTLSamplerState *)sampler atIndex:(NSUInteger)index {
    if (index >= 16) return;
    if (sampler) std::memcpy(_psSampDescs[index], sampler->_sampDesc, sizeof(_psSampDescs[index]));
    else std::memset(_psSampDescs[index], 0, sizeof(_psSampDescs[index]));
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    if (!_cb || !_pso || !vertexCount) return;
    // Upload VS and PS descriptor/arg tables into scratch BO
    void *vsArgCpu = nullptr, *psArgCpu = nullptr;
    const uint64_t vsArgVa = [_cb allocScratch:256u align:64u cpuOut:&vsArgCpu];
    const uint64_t psArgVa = [_cb allocScratch:1536u align:64u cpuOut:&psArgCpu];
    if (!vsArgCpu || !psArgCpu) return;
    std::memcpy(vsArgCpu, _vsBufVas, sizeof(_vsBufVas));
    uint8_t *pp = static_cast<uint8_t *>(psArgCpu);
    std::memcpy(pp + 0,    _psBufVas,    sizeof(_psBufVas));
    std::memcpy(pp + 256,  _psTexDescs,  sizeof(_psTexDescs));
    std::memcpy(pp + 1280, _psSampDescs, sizeof(_psSampDescs));

    // Bind GS(VS) user SGPRs: s[6:7]=argTable, s[8]=baseVtx, s[9]=startInst, s[10]=drawId
    [_cb emitGfxSh2:R_00B230_SPI_SHADER_USER_DATA_GS_0 v0:static_cast<uint32_t>(vsArgVa) v1:static_cast<uint32_t>(vsArgVa >> 32)];
    [_cb emitGfxSh:R_00B230_SPI_SHADER_USER_DATA_GS_0 + 8u  val:static_cast<uint32_t>(vertexStart)];
    [_cb emitGfxSh:R_00B230_SPI_SHADER_USER_DATA_GS_0 + 12u val:0u];
    [_cb emitGfxSh:R_00B230_SPI_SHADER_USER_DATA_GS_0 + 16u val:0u];
    // Bind PS user SGPRs: s[0:1]=argTable
    [_cb emitGfxSh2:R_00B030_SPI_SHADER_USER_DATA_PS_0 v0:static_cast<uint32_t>(psArgVa) v1:static_cast<uint32_t>(psArgVa >> 32)];

    uint32_t vgtPrim = V_008958_DI_PT_TRILIST;
    uint32_t vgtGsOutPrim = V_028A6C_TRISTRIP;
    if (primitiveType == MTLPrimitiveTypeTriangleStrip) { vgtPrim = V_008958_DI_PT_TRISTRIP; vgtGsOutPrim = V_028A6C_TRISTRIP; }
    else if (primitiveType == MTLPrimitiveTypeLine) { vgtPrim = V_008958_DI_PT_LINELIST; vgtGsOutPrim = V_028A6C_LINESTRIP; }
    else if (primitiveType == MTLPrimitiveTypePoint) { vgtPrim = V_008958_DI_PT_POINTLIST; vgtGsOutPrim = V_028A6C_POINTLIST; }

    // GFX11 requires PKT3_SET_UCONFIG_REG_INDEX (index=1) for VGT_PRIMITIVE_TYPE + R_030998_VGT_GS_OUT_PRIM_TYPE!
    [_cb emitDw:pkt3Raw(PKT3_SET_UCONFIG_REG_INDEX, 1)];
    [_cb emitDw:((R_030908_VGT_PRIMITIVE_TYPE - CIK_UCONFIG_REG_OFFSET) >> 2) | (1u << 28)];
    [_cb emitDw:vgtPrim];
    [_cb emitUcfg:R_030998_VGT_GS_OUT_PRIM_TYPE val:vgtGsOutPrim];
    [_cb emitDw:pkt3Raw(PKT3_NUM_INSTANCES, 0)];
    [_cb emitDw:1u];
    [_cb emitDw:pkt3Raw(PKT3_DRAW_INDEX_AUTO, 1)];
    [_cb emitDw:static_cast<uint32_t>(vertexCount)];
    [_cb emitDw:V_0287F0_DI_SRC_SEL_AUTO_INDEX];
}

- (void)endEncoding {
    if (!_cb) return;
    // Wait for CB/PS writeback via GFX11 PWS EOP + flush GL2 to host-coherent GTT RAM (ac_barrier.c exact sequence)
    uint32_t tmpBuf[64];
    struct ac_cmdbuf acCs{};
    acCs.buf = tmpBuf;
    acCs.max_dw = 64;
    const uint32_t gcr = S_587_GL2_WB(1) | S_587_GL2_INV(1) | S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_SEQ(V_587_SEQ_FORWARD);
    ac_emit_cp_release_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT, gcr);
    ac_emit_cp_acquire_mem_pws(&acCs, GFX11, AMD_IP_GFX, V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT, V_581B_CP_ME, 0, 0);
    for (unsigned i = 0; i < acCs.cdw; i++)
        [_cb emitDw:tmpBuf[i]];
}
@end

@implementation PhxMTLCommandBuffer
- (uint64_t)gpuMicroseconds { return _gpuMicroseconds; }
- (void)emitDw:(uint32_t)dw {
    if (!_ibBo || (_ibDwords + 1u) * 4u > _ibBo.length) return;
    static_cast<uint32_t *>(_ibBo.contents)[_ibDwords++] = dw;
}
- (void)emitSh:(uint32_t)reg val:(uint32_t)v {
    [self emitDw:pkt3Cs(kPkt3SetShReg, 1)];
    [self emitDw:(reg - kShRegBase) >> 2];
    [self emitDw:v];
}
- (void)emitSh2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1 {
    [self emitDw:pkt3Cs(kPkt3SetShReg, 2)];
    [self emitDw:(reg - kShRegBase) >> 2];
    [self emitDw:v0];
    [self emitDw:v1];
}
- (void)emitSh3:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1 v2:(uint32_t)v2 {
    [self emitDw:pkt3Cs(kPkt3SetShReg, 3)];
    [self emitDw:(reg - kShRegBase) >> 2];
    [self emitDw:v0];
    [self emitDw:v1];
    [self emitDw:v2];
}
- (void)emitGfxSh:(uint32_t)reg val:(uint32_t)v {
    [self emitDw:pkt3Raw(PKT3_SET_SH_REG, 1)];
    [self emitDw:(reg - SI_SH_REG_OFFSET) >> 2];
    [self emitDw:v];
}
- (void)emitGfxSh2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1 {
    [self emitDw:pkt3Raw(PKT3_SET_SH_REG, 2)];
    [self emitDw:(reg - SI_SH_REG_OFFSET) >> 2];
    [self emitDw:v0];
    [self emitDw:v1];
}
- (void)emitCtx:(uint32_t)reg val:(uint32_t)v {
    [self emitDw:pkt3Raw(PKT3_SET_CONTEXT_REG, 1)];
    [self emitDw:(reg - SI_CONTEXT_REG_OFFSET) >> 2];
    [self emitDw:v];
}
- (void)emitCtx2:(uint32_t)reg v0:(uint32_t)v0 v1:(uint32_t)v1 {
    [self emitDw:pkt3Raw(PKT3_SET_CONTEXT_REG, 2)];
    [self emitDw:(reg - SI_CONTEXT_REG_OFFSET) >> 2];
    [self emitDw:v0];
    [self emitDw:v1];
}
- (void)emitUcfg:(uint32_t)reg val:(uint32_t)v {
    [self emitDw:pkt3Raw(PKT3_SET_UCONFIG_REG, 1)];
    [self emitDw:(reg - CIK_UCONFIG_REG_OFFSET) >> 2];
    [self emitDw:v];
}
- (uint64_t)allocScratch:(uint32_t)bytes align:(uint32_t)align cpuOut:(void **)cpuOut {
    if (!_scratchBo) return 0;
    uint32_t off = (_scratchOff + align - 1u) & ~(align - 1u);
    if (off + bytes > _scratchBo.length) { if (cpuOut) *cpuOut = nullptr; return 0; }
    _scratchOff = off + bytes;
    if (cpuOut) *cpuOut = static_cast<uint8_t *>(_scratchBo.contents) + off;
    return _scratchBo.gpuAddress + off;
}
- (nullable PhxMTLComputeCommandEncoder *)computeCommandEncoder {
    _ipType = PHX_RING_COMPUTE;
    PhxMTLComputeCommandEncoder *enc = [PhxMTLComputeCommandEncoder new];
    enc->_cb = self;
    return enc;
}
- (nullable PhxMTLRenderCommandEncoder *)renderCommandEncoderWithColorTarget:(PhxMTLTexture *)colorTarget {
    if (!colorTarget) return nil;
    _ipType = PHX_RING_GFX;
    PhxMTLRenderCommandEncoder *enc = [PhxMTLRenderCommandEncoder new];
    enc->_cb = self;
    enc->_colorTarget = colorTarget;
    return enc;
}
- (void)dumpIb {
    if (!_ibBo || !_ibDwords) return;
    struct ac_ib_parser parser{};
    parser.f = stdout;
    parser.ib = static_cast<uint32_t *>(_ibBo.contents);
    parser.num_dw = _ibDwords;
    parser.gfx_level = GFX11;
    parser.family = CHIP_PHOENIX;
    parser.ip_type = (_ipType == PHX_RING_GFX) ? AMD_IP_GFX : AMD_IP_COMPUTE;
    ac_parse_ib(&parser, "PhxMTL_IB");
    std::fflush(stdout);
}
- (void)commit {
    if (_committed || !_ibDwords) return;
    while (_ipType == PHX_RING_GFX && (_ibDwords & 7u))
        [self emitDw:0xFFFF1000u]; // PKT3_NOP_PAD to 8-dword GFX IB alignment
    _committed = YES;
    _commitStartUs = nowUs();
    BOOL ok = [_dev submitIbVa:_ibBo.gpuAddress bytes:_ibDwords * 4u ring:_ipType seqOut:&_submitSeq];
    if (!ok) std::fprintf(stderr, "PhxMTL: submitIbVa failed (ring=%u ibDwords=%u)\n", _ipType, _ibDwords);
}
- (void)waitUntilCompleted {
    if (!_committed || !_submitSeq) return;
    BOOL ok = [_dev waitRing:_ipType seq:_submitSeq timeoutUs:2000000u];
    if (!ok) std::fprintf(stderr, "PhxMTL: waitRing %llu timed out (ring=%u ibDwords=%u)\n",
                          static_cast<unsigned long long>(_submitSeq), _ipType, _ibDwords);
    _gpuMicroseconds = nowUs() - _commitStartUs;
}
@end

@interface PhxMTLCommandQueue () {
@public
    PhxMTLDevice *_dev;
}
@end

@implementation PhxMTLCommandQueue
- (nullable PhxMTLCommandBuffer *)commandBuffer {
    PhxMTLCommandBuffer *cb = [PhxMTLCommandBuffer new];
    cb->_dev = _dev;
    // Executable IB BO (64 KiB = 16K dwords) + Scratch BO (64 KiB)
    PhxMTLBuffer *ib = [PhxMTLBuffer new];
    ib->_dev = _dev; ib->_length = 65536;
    if (![_dev allocBoWithSize:65536 executable:YES handleOut:&ib->_handle gpuVaOut:&ib->_gpuAddress
                     cpuPtrOut:&ib->_cpuPtr actualSizeOut:&ib->_allocSize])
        return nil;
    cb->_ibBo = ib;
    cb->_scratchBo = [_dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    if (!cb->_scratchBo) return nil;
    return cb;
}
@end

@implementation PhxMTLDevice
- (NSString *)name { return @"AMD Radeon 780M (PhxMTL Native AIR->NIR->ACO->PM4)"; }

+ (nullable instancetype)createSystemDevice {
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(PHX_GPU_SERVICE_NAME));
    if (!svc) return nil;
    io_connect_t conn = 0;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr) return nil;

    PhxGpuInfo info{};
    size_t osz = sizeof(info);
    if (IOConnectCallStructMethod(conn, PHX_UC_GET_INFO, nullptr, 0, &info, &osz) != 0 ||
        info.abi_version != PHX_GPU_ABI_VERSION) {
        IOServiceClose(conn);
        return nil;
    }
    PhxMTLDevice *dev = [PhxMTLDevice new];
    dev->_conn = conn;
    dev->_info = info;
    return dev;
}

- (void)dealloc {
    if (_conn)
        IOServiceClose(_conn);
}

- (BOOL)allocBoWithSize:(uint64_t)size executable:(BOOL)exec
              handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut
              cpuPtrOut:(void **)ptrOut actualSizeOut:(uint64_t *)szOut {
    PhxAllocBoIn in{};
    in.size = (size + 4095ull) & ~4095ull;
    in.align = 4096ull;
    in.flags = PHX_BO_HOST_COHERENT | (exec ? PHX_BO_EXECUTABLE : 0u);
    PhxAllocBoOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_ALLOC_BO, &in, sizeof(in), &out, &osz) != 0)
        return NO;

    mach_vm_address_t addr = 0;
    mach_vm_size_t msize = 0;
    if (IOConnectMapMemory64(_conn, out.mmap_type, mach_task_self(), &addr, &msize, kIOMapAnywhere) != 0) {
        uint64_t h = out.bo_handle;
        IOConnectCallScalarMethod(_conn, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
        return NO;
    }
    std::memset(reinterpret_cast<void *>(addr), 0, out.size);
    *hOut = out.bo_handle; *vaOut = out.gpu_va; *ptrOut = reinterpret_cast<void *>(addr); *szOut = out.size;
    return YES;
}

- (BOOL)importUserptr:(void *)ptr size:(uint64_t)size executable:(BOOL)exec
            handleOut:(uint32_t *)hOut gpuVaOut:(uint64_t *)vaOut {
    PhxImportUserptrIn in{};
    in.user_va = reinterpret_cast<uint64_t>(ptr);
    in.size = size;
    in.flags = exec ? PHX_BO_EXECUTABLE : 0u;
    PhxImportUserptrOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_IMPORT_USERPTR, &in, sizeof(in), &out, &osz) != 0)
        return NO;
    *hOut = out.bo_handle;
    *vaOut = out.gpu_va;
    return YES;
}

- (void)freeBoHandle:(uint32_t)handle gpuVa:(uint64_t)va cpuPtr:(void *)ptr size:(uint64_t)size {
    (void)va; (void)size;
    if (ptr)
        IOConnectUnmapMemory64(_conn, handle, mach_task_self(), reinterpret_cast<mach_vm_address_t>(ptr));
    uint64_t h = handle;
    IOConnectCallScalarMethod(_conn, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
}

- (BOOL)submitIbVa:(uint64_t)ibVa bytes:(uint32_t)bytes ring:(uint32_t)ring seqOut:(uint64_t *)seqOut {
    PhxSubmitIn in{};
    in.ring = ring;
    in.num_ibs = 1;
    in.ibs[0].gpu_va = ibVa;
    in.ibs[0].ndw = bytes / 4u;
    PhxSubmitOut out{};
    size_t osz = sizeof(out);
    if (IOConnectCallStructMethod(_conn, PHX_UC_SUBMIT, &in, sizeof(in), &out, &osz) != 0)
        return NO;
    if (seqOut) *seqOut = out.fence_seq;
    return YES;
}

- (BOOL)waitRing:(uint32_t)ring seq:(uint64_t)seq timeoutUs:(uint32_t)timeoutUs {
    PhxWaitFenceIn in{};
    in.ring = ring;
    in.timeout_us = timeoutUs;
    in.fence_seq = seq;
    PhxWaitFenceOut out{};
    size_t osz = sizeof(out);
    return IOConnectCallStructMethod(_conn, PHX_UC_WAIT_FENCE, &in, sizeof(in), &out, &osz) == 0 && out.timed_out == 0;
}

- (nullable PhxMTLBuffer *)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    PhxMTLBuffer *b = [PhxMTLBuffer new];
    b->_dev = self;
    b->_length = length;
    if (![self allocBoWithSize:length ? length : 4096 executable:NO
                     handleOut:&b->_handle gpuVaOut:&b->_gpuAddress
                     cpuPtrOut:&b->_cpuPtr actualSizeOut:&b->_allocSize])
        return nil;
    return b;
}

- (nullable PhxMTLBuffer *)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    PhxMTLBuffer *b = [self newBufferWithLength:length options:options];
    if (b && pointer && length) std::memcpy(b.contents, pointer, length);
    return b;
}

- (nullable PhxMTLTexture *)newTexture2DWithWidth:(NSUInteger)width
                                           height:(NSUInteger)height
                                      pixelFormat:(MTLPixelFormat)pixelFormat {
    if (!width || !height) return nil;
    // GFX11 linear 2D image requires 256-byte row alignment (64 pixels for 4 Bpp RGBA8/BGRA8)
    const NSUInteger pitchPixels = (width + 63u) & ~63u;
    const NSUInteger bytesPerRow = pitchPixels * 4u;
    const NSUInteger totalBytes = bytesPerRow * height;
    PhxMTLBuffer *backing = [self newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
    if (!backing) return nil;

    PhxMTLTexture *tex = [PhxMTLTexture new];
    tex->_backing = backing;
    tex->_width = width;
    tex->_height = height;
    tex->_pitchPixels = pitchPixels;
    tex->_bytesPerRow = bytesPerRow;
    tex->_pixelFormat = pixelFormat;

    const uint64_t va = backing.gpuAddress;
    const uint32_t w = static_cast<uint32_t>(width);
    const uint32_t h = static_cast<uint32_t>(height);
    const uint32_t pitch = static_cast<uint32_t>(pitchPixels);
    const bool isBgra = (pixelFormat == MTLPixelFormatBGRA8Unorm || pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB);
    // GFX11 V_008F0C_GFX11_FORMAT_8_8_8_8_UNORM = 42, SQ_RSRC_IMG_2D = 9, SW_LINEAR = 0
    const uint32_t selX = isBgra ? 6u : 4u; // Z(B) or X(R)
    const uint32_t selY = 5u;               // Y(G)
    const uint32_t selZ = isBgra ? 4u : 6u; // X(R) or Z(B)
    const uint32_t selW = 7u;               // W(A)
    tex->_imgDesc[0] = static_cast<uint32_t>(va >> 8);
    tex->_imgDesc[1] = (static_cast<uint32_t>(va >> 40) & 0xFFu) |
                       (42u << 20) | (((w - 1u) & 0x3u) << 30);
    tex->_imgDesc[2] = (((w - 1u) >> 2) & 0x3FFFu) | (((h - 1u) & 0xFFFFu) << 14);
    tex->_imgDesc[3] = (selX << 0) | (selY << 3) | (selZ << 6) | (selW << 9) |
                       (0u << 20) | (9u << 28);
    tex->_imgDesc[4] = ((pitch - 1u) & 0x1FFFu) | ((((pitch - 1u) >> 13) & 1u) << 13);
    tex->_imgDesc[5] = 0u;
    tex->_imgDesc[6] = 0u;
    tex->_imgDesc[7] = 0u;
    return tex;
}

- (PhxMTLSamplerState *)newSamplerStateWithLinearFilter:(BOOL)linearFilter {
    PhxMTLSamplerState *s = [PhxMTLSamplerState new];
    s->_linearFilter = linearFilter;
    const uint32_t filt = linearFilter ? 1u : 0u; // 0=POINT, 1=BILINEAR
    s->_sampDesc[0] = (2u << 0) | (2u << 3) | (2u << 6) | (1u << 28); // CLAMP_LAST_TEXEL + DISABLE_CUBE_WRAP
    s->_sampDesc[1] = 0u;
    s->_sampDesc[2] = (filt << 20) | (filt << 22);
    s->_sampDesc[3] = 0u;
    return s;
}

- (nullable PhxMTLLibrary *)newLibraryWithAirIR:(NSString *)airText error:(NSError **)error {
    auto mod = std::make_shared<air::AirModule>();
    std::string err;
    if (!air::parseAirTextIR(airText.UTF8String, *mod, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTL" code:1 userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        return nil;
    }
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    for (const auto &f : mod->functions) [names addObject:@(f.name.c_str())];
    PhxMTLLibrary *lib = [PhxMTLLibrary new];
    lib->_module = mod;
    lib->_functionNames = [names copy];
    return lib;
}

- (nullable PhxMTLLibrary *)newLibraryWithMetallibData:(NSData *)data error:(NSError **)error {
    auto mod = std::make_shared<air::AirModule>();
    std::string err;
    if (!air::parseMetallibFunction(static_cast<const uint8_t *>(data.bytes), data.length, "", *mod, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTL" code:2 userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        return nil;
    }
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    for (const auto &f : mod->functions) [names addObject:@(f.name.c_str())];
    PhxMTLLibrary *lib = [PhxMTLLibrary new];
    lib->_module = mod;
    lib->_functionNames = [names copy];
    return lib;
}

- (nullable PhxMTLComputePipelineState *)newComputePipelineStateWithFunction:(PhxMTLFunction *)function
                                                        workgroupSize:(MTLSize)wgSize
                                                                error:(NSError **)error {
    if (!function || !function->_module || function->_funcIndex >= function->_module->functions.size())
        return nil;
    phx::CompileOptions opts;
    opts.workgroupSize[0] = static_cast<uint32_t>(wgSize.width);
    opts.workgroupSize[1] = static_cast<uint32_t>(wgSize.height);
    opts.workgroupSize[2] = static_cast<uint32_t>(wgSize.depth);
    phx::CompiledShader cs;
    std::string err;
    if (!phx::compileAirToAco(function->_module->functions[function->_funcIndex], opts, cs, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTL" code:3 userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        return nil;
    }
    PhxMTLBuffer *codeBo = [PhxMTLBuffer new];
    codeBo->_dev = self;
    codeBo->_length = cs.code.size() * 4u;
    if (![self allocBoWithSize:codeBo->_length + 4096u executable:YES
                     handleOut:&codeBo->_handle gpuVaOut:&codeBo->_gpuAddress
                     cpuPtrOut:&codeBo->_cpuPtr actualSizeOut:&codeBo->_allocSize])
        return nil;
    std::memcpy(codeBo.contents, cs.code.data(), cs.code.size() * 4u);

    PhxMTLComputePipelineState *pso = [PhxMTLComputePipelineState new];
    pso->_codeBo = codeBo;
    pso->_compiled = std::move(cs);
    return pso;
}

- (nullable PhxMTLComputePipelineState *)newComputePipelineStateWithFunction:(PhxMTLFunction *)function
                                                                       error:(NSError **)error {
    return [self newComputePipelineStateWithFunction:function workgroupSize:MTLSizeMake(64, 1, 1) error:error];
}

- (nullable PhxMTLRenderPipelineState *)newRenderPipelineStateWithVertexFunction:(PhxMTLFunction *)vertexFunction
                                                                fragmentFunction:(PhxMTLFunction *)fragmentFunction
                                                                           error:(NSError **)error {
    if (!vertexFunction || !fragmentFunction) return nil;
    phx::CompileOptions opts;
    phx::CompiledShader vsCs, psCs;
    std::string err;
    if (!phx::compileAirToAco(vertexFunction->_module->functions[vertexFunction->_funcIndex], opts, vsCs, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTL" code:4 userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        return nil;
    }
    if (!phx::compileAirToAco(fragmentFunction->_module->functions[fragmentFunction->_funcIndex], opts, psCs, err)) {
        if (error) *error = [NSError errorWithDomain:@"PhxMTL" code:5 userInfo:@{NSLocalizedDescriptionKey: @(err.c_str())}];
        return nil;
    }
    PhxMTLBuffer *vsBo = [PhxMTLBuffer new];
    vsBo->_dev = self; vsBo->_length = vsCs.code.size() * 4u;
    if (![self allocBoWithSize:vsBo->_length + 4096u executable:YES
                     handleOut:&vsBo->_handle gpuVaOut:&vsBo->_gpuAddress
                     cpuPtrOut:&vsBo->_cpuPtr actualSizeOut:&vsBo->_allocSize]) return nil;
    std::memcpy(vsBo.contents, vsCs.code.data(), vsCs.code.size() * 4u);

    PhxMTLBuffer *psBo = [PhxMTLBuffer new];
    psBo->_dev = self; psBo->_length = psCs.code.size() * 4u;
    if (![self allocBoWithSize:psBo->_length + 4096u executable:YES
                     handleOut:&psBo->_handle gpuVaOut:&psBo->_gpuAddress
                     cpuPtrOut:&psBo->_cpuPtr actualSizeOut:&psBo->_allocSize]) return nil;
    std::memcpy(psBo.contents, psCs.code.data(), psCs.code.size() * 4u);

    PhxMTLRenderPipelineState *pso = [PhxMTLRenderPipelineState new];
    pso->_vsCodeBo = vsBo;
    pso->_psCodeBo = psBo;
    pso->_vsCompiled = std::move(vsCs);
    pso->_psCompiled = std::move(psCs);
    return pso;
}

- (nullable PhxMTLCommandQueue *)newCommandQueue {
    PhxMTLCommandQueue *q = [PhxMTLCommandQueue new];
    q->_dev = self;
    return q;
}
@end
