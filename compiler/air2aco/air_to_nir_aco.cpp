//
//  air_to_nir_aco.cpp — Open-source Apple AIR -> Mesa NIR -> Mesa ACO (RDNA3 gfx1103) compiler.
//  Directly links Mesa libnir.a + libaco.a + libamd_common.a + libmesa_util.a.
//  Direct native AIR -> NIR -> ACO -> RDNA3 ISA compilation pipeline.
//
#include "air_compiler.h"

#include <mach/mach_time.h>
#include <os/log.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "amd/common/ac_binary.h"
#include "amd/common/ac_gpu_info.h"
#include "amd/common/nir/ac_nir.h"
#include "amd/common/ac_shader_args.h"
#include "amd/common/amdgfxregs.h"
#include "amd/common/sid.h"
#include "amd/compiler/aco_interface.h"
#include "amd/compiler/aco_shader_info.h"
#include "util/ralloc.h"

namespace phx {

namespace {

static uint64_t nowUs() {
    static mach_timebase_info_data_t tb = {};
    static std::once_flag tbOnce;
    std::call_once(tbOnce, []() { mach_timebase_info(&tb); });
    return (mach_absolute_time() * tb.numer / tb.denom) / 1000ull;
}

static uint32_t nirBitSize(const std::shared_ptr<air::AirType> &ty) {
    if (!ty) return 32;
    switch (ty->kind) {
    case air::TypeKind::Int:
    case air::TypeKind::Float: {
        uint32_t w = ty->bitWidth;
        if (w == 1 || w == 8 || w == 16 || w == 32 || w == 64) return w;
        if (w == 0) return 32;
        if (w < 8) return 8;
        if (w < 16) return 16;
        if (w < 32) return 32;
        return 64;
    }
    case air::TypeKind::Ptr:
        return 64;
    case air::TypeKind::Vector:
        return nirBitSize(ty->elem);
    default:
        return 32;
    }
}

static uint32_t nirNumComps(const std::shared_ptr<air::AirType> &ty) {
    if (!ty) return 1;
    if (ty->kind == air::TypeKind::Vector) {
        if (ty->numElems == 0) return 1;
        return ty->numElems > 16 ? 16 : ty->numElems;
    }
    return 1;
}

class AirToNirLowerer {
public:
    nir_builder b{};
    const air::AirFunction &fn;
    const CompileOptions &opts;
    const struct ac_shader_args &args;
    struct AllocaRef {
        std::shared_ptr<std::vector<nir_variable *>> dwords;
        uint32_t byteOff{0};
        nir_variable *dynOffVar{nullptr};
    };
    std::unordered_map<std::string, nir_def *> values;
    std::unordered_map<std::string, std::vector<nir_def *>> structValues;
    std::unordered_map<std::string, AllocaRef> allocaRefs;
    std::unordered_map<uint8_t, nir_variable *> outVars;
    std::unordered_map<uint8_t, uint32_t> outComps;
    std::unordered_map<std::string, const air::AirBlock *> blockMap;
    std::unordered_set<std::string> emittedBlocks;
    nir_def *argTablePtr{nullptr};
    nir_def *globalInvId{nullptr};
    nir_def *localInvId{nullptr};
    nir_def *workgroupId{nullptr};
    uint32_t ldsOffset{0};
    uint32_t spiPsInputEna{0};
    uint32_t numParamExports{0};
    uint8_t  colorInputMask{0};
    bool inliningHelper{false};
    uint32_t inlineDepth{0};
    bool usedDiscard{false};
    nir_variable *inlineRetVar{nullptr};
    nir_def *inlineRetRaw{nullptr};
    std::vector<nir_variable *> inlineRetStructVars;
    std::vector<nir_def *> inlineRetRawFields;
    std::string err;

    AirToNirLowerer(nir_function_impl *impl, const air::AirFunction &f,
                    const CompileOptions &o, const struct ac_shader_args &a)
        : fn(f), opts(o), args(a) {
        b = nir_builder_at(nir_before_impl(impl));
        for (const auto &blk : fn.blocks)
            blockMap[blk.label] = &blk;
    }

    nir_def *loadArgTablePtr() {
        if (!argTablePtr) {
            nir_def *lo_hi = nir_load_scalar_arg_amd(&b, 2, .base = args.push_constants.arg_index);
            argTablePtr = nir_pack_64_2x32(&b, lo_hi);
        }
        return argTablePtr;
    }

    nir_def *getWorkgroupId() {
        if (!workgroupId) {
            nir_def *gx = nir_load_scalar_arg_amd(&b, 1, .base = args.workgroup_ids[0].arg_index);
            nir_def *gy = nir_load_scalar_arg_amd(&b, 1, .base = args.workgroup_ids[1].arg_index);
            nir_def *gz = nir_load_scalar_arg_amd(&b, 1, .base = args.workgroup_ids[2].arg_index);
            workgroupId = nir_vec3(&b, gx, gy, gz);
        }
        return workgroupId;
    }

    nir_def *getLocalInvId() {
        if (!localInvId) {
            nir_def *packed = nir_load_vector_arg_amd(&b, 1, .base = args.local_invocation_ids_packed.arg_index);
            nir_def *lx = nir_ubfe_imm(&b, packed, 0, 10);
            nir_def *ly = nir_ubfe_imm(&b, packed, 10, 10);
            nir_def *lz = nir_ubfe_imm(&b, packed, 20, 10);
            localInvId = nir_vec3(&b, lx, ly, lz);
        }
        return localInvId;
    }

    nir_def *getGlobalInvId() {
        if (!globalInvId) {
            nir_def *wg = getWorkgroupId();
            nir_def *lid = getLocalInvId();
            nir_def *wgsz = nir_imm_ivec3(&b, opts.workgroupSize[0], opts.workgroupSize[1], opts.workgroupSize[2]);
            globalInvId = nir_iadd(&b, nir_imul(&b, wg, wgsz), lid);
        }
        return globalInvId;
    }

    nir_def *castVectorToType(nir_def *v3, const std::shared_ptr<air::AirType> &ty) {
        const uint32_t comps = nirNumComps(ty);
        const uint32_t bits = nirBitSize(ty);
        nir_def *sub = (comps == 1) ? nir_channel(&b, v3, 0) : nir_trim_vector(&b, v3, comps);
        if (bits < 32) sub = nir_u2uN(&b, sub, bits);
        else if (bits > 32) sub = nir_u2uN(&b, sub, bits);
        return sub;
    }

    nir_def *loadTextureDesc(uint32_t locIdx) {
        // 8-dword (256-bit) SQ_IMG_RSRC descriptor loaded via SMEM (guaranteed uniform s8!)
        nir_def *table = loadArgTablePtr();
        uint64_t baseOff = 256ull + static_cast<uint64_t>(locIdx) * 32ull;
        nir_def *lo4 = ac_nir_load_smem(&b, 4, table, nir_imm_int(&b, static_cast<int>(baseOff)), 16, ACCESS_NON_WRITEABLE);
        nir_def *hi4 = ac_nir_load_smem(&b, 4, table, nir_imm_int(&b, static_cast<int>(baseOff + 16ull)), 16, ACCESS_NON_WRITEABLE);
        nir_def *c[8] = {
            nir_channel(&b, lo4, 0), nir_channel(&b, lo4, 1), nir_channel(&b, lo4, 2), nir_channel(&b, lo4, 3),
            nir_channel(&b, hi4, 0), nir_channel(&b, hi4, 1), nir_channel(&b, hi4, 2), nir_channel(&b, hi4, 3)
        };
        return nir_vec(&b, c, 8);
    }

    nir_def *loadSamplerDesc(uint32_t locIdx) {
        // 4-dword (128-bit) SQ_IMG_SAMP descriptor loaded via SMEM (guaranteed uniform s4!)
        nir_def *table = loadArgTablePtr();
        uint64_t baseOff = 1280ull + static_cast<uint64_t>(locIdx) * 16ull;
        return ac_nir_load_smem(&b, 4, table, nir_imm_int(&b, static_cast<int>(baseOff)), 16, ACCESS_NON_WRITEABLE);
    }

    nir_def *loadFbFetchDesc(uint32_t rtIdx) {
        // Dedicated 8-dword SQ_IMG_RSRC descriptors for [[color(0..3)]] framebuffer fetch at offset 1536..1663
        nir_def *table = loadArgTablePtr();
        uint64_t baseOff = 1536ull + static_cast<uint64_t>(rtIdx & 3u) * 32ull;
        nir_def *lo4 = ac_nir_load_smem(&b, 4, table, nir_imm_int(&b, static_cast<int>(baseOff)), 16, ACCESS_NON_WRITEABLE);
        nir_def *hi4 = ac_nir_load_smem(&b, 4, table, nir_imm_int(&b, static_cast<int>(baseOff + 16ull)), 16, ACCESS_NON_WRITEABLE);
        nir_def *c[8] = {
            nir_channel(&b, lo4, 0), nir_channel(&b, lo4, 1), nir_channel(&b, lo4, 2), nir_channel(&b, lo4, 3),
            nir_channel(&b, hi4, 0), nir_channel(&b, hi4, 1), nir_channel(&b, hi4, 2), nir_channel(&b, hi4, 3)
        };
        return nir_vec(&b, c, 8);
    }

    bool bindParams() {
        // Materialize argTablePtr at entry block b0 BEFORE any params or control flow so it always dominates!
        (void)loadArgTablePtr();
        for (const auto &p : fn.params) {
            if (p.semantic == air::ParamSemantic::ThreadPositionInGrid) {
                values[p.name] = castVectorToType(getGlobalInvId(), p.type);
            } else if (p.semantic == air::ParamSemantic::ThreadPositionInThreadgroup) {
                values[p.name] = castVectorToType(getLocalInvId(), p.type);
            } else if (p.semantic == air::ParamSemantic::ThreadgroupPositionInGrid) {
                values[p.name] = castVectorToType(getWorkgroupId(), p.type);
            } else if (p.semantic == air::ParamSemantic::ThreadsPerThreadgroup) {
                nir_def *sz = nir_imm_ivec3(&b, opts.workgroupSize[0], opts.workgroupSize[1], opts.workgroupSize[2]);
                values[p.name] = castVectorToType(sz, p.type);
            } else if (p.semantic == air::ParamSemantic::ThreadIndexInThreadgroup) {
                nir_def *lid = getLocalInvId();
                nir_def *idx = nir_iadd(&b, nir_channel(&b, lid, 0),
                                        nir_imul_imm(&b, nir_channel(&b, lid, 1), opts.workgroupSize[0]));
                values[p.name] = castVectorToType(nir_vec3(&b, idx, nir_imm_int(&b, 0), nir_imm_int(&b, 0)), p.type);
            } else if (p.semantic == air::ParamSemantic::VertexId) {
                nir_def *vid = nir_iadd(&b, nir_load_vertex_id_zero_base(&b),
                                        nir_load_scalar_arg_amd(&b, 1, .base = args.base_vertex.arg_index));
                values[p.name] = (nirBitSize(p.type) == 32) ? vid : nir_u2uN(&b, vid, nirBitSize(p.type));
            } else if (p.semantic == air::ParamSemantic::InstanceId) {
                nir_def *iid = nir_iadd(&b, nir_load_instance_id(&b),
                                        nir_load_scalar_arg_amd(&b, 1, .base = args.start_instance.arg_index));
                values[p.name] = (nirBitSize(p.type) == 32) ? iid : nir_u2uN(&b, iid, nirBitSize(p.type));
            } else if (p.semantic == air::ParamSemantic::VertexInput) {
                const uint32_t loc = p.locationIndex & 31u;
                const VertexAttrLayout &va = opts.vertexAttrs[loc];
                nir_def *table = loadArgTablePtr();
                const uint32_t dstComps = nirNumComps(p.type);
                const uint32_t dstBits = nirBitSize(p.type);
                const bool dstFloat = p.type && (p.type->kind == air::TypeKind::Float ||
                    (p.type->kind == air::TypeKind::Vector && p.type->elem && p.type->elem->kind == air::TypeKind::Float));

                if (va.valid) {
                    const uint64_t slotOff = static_cast<uint64_t>(va.bufferIndex & 31u) * 8ull;
                    nir_def *vbVa = nir_build_load_global(&b, 1, 64, nir_iadd_imm(&b, table, slotOff),
                                                          .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
                    nir_def *elemIdx = nullptr;
                    if (va.stepMode == 0) {
                        elemIdx = nir_imm_int(&b, 0);
                    } else if (va.stepMode == 2) {
                        elemIdx = nir_iadd(&b, nir_load_instance_id(&b),
                                           nir_load_scalar_arg_amd(&b, 1, .base = args.start_instance.arg_index));
                        if (va.stepRate > 1) elemIdx = nir_udiv_imm(&b, elemIdx, va.stepRate);
                    } else {
                        elemIdx = nir_iadd(&b, nir_load_vertex_id_zero_base(&b),
                                           nir_load_scalar_arg_amd(&b, 1, .base = args.base_vertex.arg_index));
                    }
                    nir_def *vaddr = nir_iadd(&b, vbVa,
                        nir_iadd_imm(&b, nir_imul_imm(&b, nir_u2u64(&b, elemIdx), va.stride), va.offset));

                    // Decode vertex format into 32-bit float or int components
                    uint32_t srcComps = 1, srcBits = 32;
                    bool srcFloat = true, srcSigned = false, srcNorm = false, srcBgra = false;
                    switch (va.format) {
                        case VertexFormat::Float:  srcComps = 1; srcBits = 32; srcFloat = true; break;
                        case VertexFormat::Float2: srcComps = 2; srcBits = 32; srcFloat = true; break;
                        case VertexFormat::Float3: srcComps = 3; srcBits = 32; srcFloat = true; break;
                        case VertexFormat::Float4: srcComps = 4; srcBits = 32; srcFloat = true; break;
                        case VertexFormat::Half:   srcComps = 1; srcBits = 16; srcFloat = true; break;
                        case VertexFormat::Half2:  srcComps = 2; srcBits = 16; srcFloat = true; break;
                        case VertexFormat::Half3:  srcComps = 3; srcBits = 16; srcFloat = true; break;
                        case VertexFormat::Half4:  srcComps = 4; srcBits = 16; srcFloat = true; break;
                        case VertexFormat::Int:    srcComps = 1; srcBits = 32; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Int2:   srcComps = 2; srcBits = 32; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Int3:   srcComps = 3; srcBits = 32; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Int4:   srcComps = 4; srcBits = 32; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::UInt:   srcComps = 1; srcBits = 32; srcFloat = false; break;
                        case VertexFormat::UInt2:  srcComps = 2; srcBits = 32; srcFloat = false; break;
                        case VertexFormat::UInt3:  srcComps = 3; srcBits = 32; srcFloat = false; break;
                        case VertexFormat::UInt4:  srcComps = 4; srcBits = 32; srcFloat = false; break;
                        case VertexFormat::Short:      srcComps = 1; srcBits = 16; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Short2:     srcComps = 2; srcBits = 16; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Short3:     srcComps = 3; srcBits = 16; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Short4:     srcComps = 4; srcBits = 16; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::UShort:     srcComps = 1; srcBits = 16; srcFloat = false; break;
                        case VertexFormat::UShort2:    srcComps = 2; srcBits = 16; srcFloat = false; break;
                        case VertexFormat::UShort3:    srcComps = 3; srcBits = 16; srcFloat = false; break;
                        case VertexFormat::UShort4:    srcComps = 4; srcBits = 16; srcFloat = false; break;
                        case VertexFormat::ShortNorm:  srcComps = 1; srcBits = 16; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Short2Norm: srcComps = 2; srcBits = 16; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Short3Norm: srcComps = 3; srcBits = 16; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Short4Norm: srcComps = 4; srcBits = 16; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::UShortNorm:  srcComps = 1; srcBits = 16; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UShort2Norm: srcComps = 2; srcBits = 16; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UShort3Norm: srcComps = 3; srcBits = 16; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UShort4Norm: srcComps = 4; srcBits = 16; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::Char:      srcComps = 1; srcBits = 8; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Char2:     srcComps = 2; srcBits = 8; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Char3:     srcComps = 3; srcBits = 8; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::Char4:     srcComps = 4; srcBits = 8; srcFloat = false; srcSigned = true; break;
                        case VertexFormat::UChar:     srcComps = 1; srcBits = 8; srcFloat = false; break;
                        case VertexFormat::UChar2:    srcComps = 2; srcBits = 8; srcFloat = false; break;
                        case VertexFormat::UChar3:    srcComps = 3; srcBits = 8; srcFloat = false; break;
                        case VertexFormat::UChar4:    srcComps = 4; srcBits = 8; srcFloat = false; break;
                        case VertexFormat::CharNorm:  srcComps = 1; srcBits = 8; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Char2Norm: srcComps = 2; srcBits = 8; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Char3Norm: srcComps = 3; srcBits = 8; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::Char4Norm: srcComps = 4; srcBits = 8; srcFloat = false; srcSigned = true; srcNorm = true; break;
                        case VertexFormat::UCharNorm:  srcComps = 1; srcBits = 8; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UChar2Norm: srcComps = 2; srcBits = 8; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UChar3Norm: srcComps = 3; srcBits = 8; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UChar4Norm: srcComps = 4; srcBits = 8; srcFloat = false; srcNorm = true; break;
                        case VertexFormat::UChar4NormBGRA: srcComps = 4; srcBits = 8; srcFloat = false; srcNorm = true; srcBgra = true; break;
                        default: srcComps = dstComps; srcBits = dstBits; srcFloat = dstFloat; break;
                    }

                    const uint32_t elemBytes = srcBits / 8u;
                    nir_def *ch[4] = {};
                    for (uint32_t ci = 0; ci < srcComps; ci++) {
                        nir_def *caddr = nir_iadd_imm(&b, vaddr, static_cast<uint64_t>(ci) * elemBytes);
                        nir_def *v = nir_build_load_global(&b, 1, srcBits, caddr,
                                                           .align_mul = elemBytes, .access = ACCESS_NON_WRITEABLE);
                        if (dstFloat) {
                            if (srcFloat) {
                                v = (srcBits == 16) ? nir_f2f32(&b, v) : v;
                            } else {
                                v = srcSigned ? nir_i2f32(&b, nir_i2i32(&b, v)) : nir_u2f32(&b, nir_u2u32(&b, v));
                                if (srcNorm) {
                                    float scale = 1.0f;
                                    if (srcBits == 8) scale = srcSigned ? (1.0f / 127.0f) : (1.0f / 255.0f);
                                    else if (srcBits == 16) scale = srcSigned ? (1.0f / 32767.0f) : (1.0f / 65535.0f);
                                    v = nir_fmul_imm(&b, v, scale);
                                    if (srcSigned) v = nir_fmax(&b, v, nir_imm_float(&b, -1.0f));
                                }
                            }
                            if (dstBits == 16) v = nir_f2f16(&b, v);
                        } else {
                            if (srcFloat) {
                                nir_def *f32 = (srcBits == 16) ? nir_f2f32(&b, v) : v;
                                v = nir_f2iN(&b, f32, dstBits);
                            } else if (srcBits != dstBits) {
                                v = srcSigned ? nir_i2iN(&b, v, dstBits) : nir_u2uN(&b, v, dstBits);
                            }
                        }
                        ch[ci] = v;
                    }
                    if (srcBgra && srcComps == 4) {
                        nir_def *tmp = ch[0]; ch[0] = ch[2]; ch[2] = tmp;
                    }
                    for (uint32_t ci = srcComps; ci < dstComps && ci < 4; ci++) {
                        if (dstFloat) {
                            float defVal = (ci == 3) ? 1.0f : 0.0f;
                            ch[ci] = (dstBits == 16) ? nir_imm_float16(&b, defVal) : nir_imm_float(&b, defVal);
                        } else {
                            ch[ci] = nir_imm_intN_t(&b, (ci == 3) ? 1 : 0, dstBits);
                        }
                    }
                    values[p.name] = (dstComps == 1) ? ch[0] : nir_vec(&b, ch, dstComps);
                } else {
                    // Fallback without vertex descriptor: argTable[24 + loc]
                    uint64_t slotOff = static_cast<uint64_t>(24u + (p.locationIndex & 7u)) * 8ull;
                    nir_def *vbVa = nir_build_load_global(&b, 1, 64, nir_iadd_imm(&b, table, slotOff),
                                                          .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
                    const uint32_t stride = p.type ? p.type->byteSize() : 16u;
                    nir_def *vid = nir_iadd(&b, nir_load_vertex_id_zero_base(&b),
                                            nir_load_scalar_arg_amd(&b, 1, .base = args.base_vertex.arg_index));
                    nir_def *vaddr = nir_iadd(&b, vbVa, nir_imul_imm(&b, nir_u2u64(&b, vid), stride ? stride : 16u));
                    values[p.name] = nir_build_load_global(&b, dstComps, dstBits, vaddr,
                                                           .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
                }
            } else if (p.semantic == air::ParamSemantic::FragmentInput) {
                const uint32_t comps = nirNumComps(p.type);
                const uint32_t bits = nirBitSize(p.type);
                spiPsInputEna |= S_0286CC_PERSP_CENTER_ENA(1);
                nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
                nir_def *primMask = nir_load_scalar_arg_amd(&b, 1, .base = args.prim_mask.arg_index);
                nir_def *ch[4] = {};
                const uint32_t n = comps < 4 ? comps : 4;
                for (uint32_t ci = 0; ci < n; ci++) {
                    nir_intrinsic_instr *ii = nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_interpolated_input_amd);
                    ii->src[0] = nir_src_for_ssa(bary);
                    ii->src[1] = nir_src_for_ssa(primMask);
                    nir_ps_input_info_amd info{};
                    info.slot = p.locationIndex & 0x1Fu;
                    info.component = ci & 3u;
                    nir_intrinsic_set_ps_input_info_amd(ii, info);
                    nir_def_init(&ii->instr, &ii->def, 1, 32);
                    nir_builder_instr_insert(&b, &ii->instr);
                    ch[ci] = (bits == 16) ? nir_f2f16(&b, &ii->def) : &ii->def;
                }
                b.shader->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + p.locationIndex);
                values[p.name] = (n == 1) ? ch[0] : nir_vec(&b, ch, n);
            } else if (p.semantic == air::ParamSemantic::FrontFacing) {
                spiPsInputEna |= S_0286CC_FRONT_FACE_ENA(1);
                nir_def *ff = nir_load_vector_arg_amd(&b, 1, .base = args.front_face.arg_index);
                // GFX11 SPI passes front_face as float sign (+1.0f = front, -1.0f = back) when
                // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS=0 (matches Mesa ac_nir_lower_intrinsics_to_args).
                values[p.name] = nir_fgt_imm(&b, ff, 0.0);
            } else if (p.semantic == air::ParamSemantic::FragCoord) {
                spiPsInputEna |= S_0286CC_POS_X_FLOAT_ENA(1) | S_0286CC_POS_Y_FLOAT_ENA(1) |
                                 S_0286CC_POS_Z_FLOAT_ENA(1) | S_0286CC_POS_W_FLOAT_ENA(1);
                nir_def *fx = nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[0].arg_index);
                nir_def *fy = nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[1].arg_index);
                nir_def *fz = nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[2].arg_index);
                nir_def *fw = nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[3].arg_index);
                values[p.name] = nir_vec4(&b, fx, fy, fz, fw);
            } else if (p.semantic == air::ParamSemantic::ColorInput) {
                const uint32_t rtIdx = p.locationIndex & 3u;
                colorInputMask |= static_cast<uint8_t>(1u << rtIdx);
                spiPsInputEna |= S_0286CC_POS_X_FLOAT_ENA(1) | S_0286CC_POS_Y_FLOAT_ENA(1);
                nir_def *fx = nir_f2u32(&b, nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[0].arg_index));
                nir_def *fy = nir_f2u32(&b, nir_load_vector_arg_amd(&b, 1, .base = args.frag_pos[1].arg_index));
                nir_def *coord4 = nir_vec4(&b, fx, fy, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
                nir_def *rtDesc = loadFbFetchDesc(rtIdx);
                const bool isInt = (p.type && ((p.type->kind == air::TypeKind::Int) ||
                                               (p.type->kind == air::TypeKind::Vector && p.type->elem && p.type->elem->kind == air::TypeKind::Int)));
                nir_def *px = nir_bindless_image_load(&b, 4, 32, rtDesc, coord4,
                                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                                      .image_dim = GLSL_SAMPLER_DIM_2D,
                                                      .image_array = false,
                                                      .dest_type = isInt ? nir_type_uint32 : nir_type_float32);
                const uint32_t comps = nirNumComps(p.type);
                const uint32_t bits = nirBitSize(p.type);
                const uint32_t n = comps < 4 ? comps : 4;
                nir_def *v = (n == 1) ? nir_channel(&b, px, 0) : nir_trim_vector(&b, px, n);
                if (isInt) {
                    if (bits != 32) v = nir_u2uN(&b, v, bits);
                } else if (bits == 16) {
                    v = nir_f2f16(&b, v);
                }
                values[p.name] = v;
            } else if (p.semantic == air::ParamSemantic::Texture) {
                values[p.name] = loadTextureDesc(p.locationIndex);
            } else if (p.semantic == air::ParamSemantic::Sampler) {
                values[p.name] = loadSamplerDesc(p.locationIndex);
            } else if (p.semantic == air::ParamSemantic::Buffer || (p.type && p.type->kind == air::TypeKind::Ptr)) {
                if (p.addressSpace == 3u || (p.type && p.type->addrSpace == 3u)) {
                    // Threadgroup memory (addrspace 3) -> 64-bit LDS offset (matches 64-bit GEP math!)
                    values[p.name] = nir_imm_int64(&b, static_cast<int64_t>(ldsOffset));
                    ldsOffset += p.bufferSize ? ((p.bufferSize + 15u) & ~15u) : 4096u;
                    b.shader->info.shared_size = ldsOffset;
                } else {
                    // Device (1) / Constant (2) buffer -> 64-bit GPU VA from argTable[locationIndex]
                    nir_def *table = loadArgTablePtr();
                    nir_def *slotAddr = nir_iadd_imm(&b, table, static_cast<uint64_t>(p.locationIndex) * 8ull);
                    nir_def *baseVa = nir_build_load_global(&b, 1, 64, slotAddr, .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
                    values[p.name] = baseVa;
                }
            } else {
                values[p.name] = nir_imm_zero(&b, nirNumComps(p.type), nirBitSize(p.type));
            }
        }
        return true;
    }

    nir_def *evalOperand(const air::AirOperand &op) {
        const uint32_t comps = nirNumComps(op.type);
        const uint32_t bits = nirBitSize(op.type);
        if (op.kind == air::AirOperand::Kind::Reg) {
            auto tv = crossBlockTexVars.find(op.name);
            if (tv != crossBlockTexVars.end()) return loadTexPair(tv->second.first, tv->second.second);
            auto cv = crossBlockVars.find(op.name);
            if (cv != crossBlockVars.end()) return nir_load_var(&b, cv->second);
            auto it = values.find(op.name);
            if (it != values.end()) return it->second;
            return nir_imm_zero(&b, comps, bits);
        }
        if (op.kind == air::AirOperand::Kind::ZeroInit) {
            return nir_imm_zero(&b, comps, bits);
        }
        if (op.kind == air::AirOperand::Kind::Undef) {
            return nir_imm_zero(&b, comps, bits);
        }
        if (op.kind == air::AirOperand::Kind::IntConst) {
            if (!op.constVecVals.empty() && comps > 1) {
                nir_def *c[16] = {};
                uint32_t n = comps < 16 ? comps : 16;
                for (uint32_t i = 0; i < n; i++) {
                    int64_t v = i < op.constVecVals.size() ? static_cast<int64_t>(op.constVecVals[i]) : op.intVal;
                    c[i] = nir_imm_intN_t(&b, v, bits);
                }
                return nir_vec(&b, c, n);
            }
            nir_def *s = nir_imm_intN_t(&b, op.intVal, bits);
            if (comps > 1) {
                nir_def *c[16] = {};
                uint32_t n = comps < 16 ? comps : 16;
                for (uint32_t i = 0; i < n; i++) c[i] = s;
                return nir_vec(&b, c, n);
            }
            return s;
        }
        if (op.kind == air::AirOperand::Kind::FloatConst) {
            if (!op.constVecVals.empty() && comps > 1) {
                nir_def *c[16] = {};
                uint32_t n = comps < 16 ? comps : 16;
                for (uint32_t i = 0; i < n; i++) {
                    double v = i < op.constVecVals.size() ? op.constVecVals[i] : op.floatVal;
                    c[i] = nir_imm_floatN_t(&b, v, bits);
                }
                return nir_vec(&b, c, n);
            }
            nir_def *s = nir_imm_floatN_t(&b, op.floatVal, bits);
            if (comps > 1) {
                nir_def *c[16] = {};
                uint32_t n = comps < 16 ? comps : 16;
                for (uint32_t i = 0; i < n; i++) c[i] = s;
                return nir_vec(&b, c, n);
            }
            return s;
        }
        return nir_imm_zero(&b, comps, bits);
    }

    nir_def *lowerCall(const air::AirInst &inst) {
        const std::string &c = inst.callee;
        auto arg = [&](size_t i) -> nir_def * {
            return i < inst.operands.size() ? evalOperand(inst.operands[i]) : nir_imm_int(&b, 0);
        };
        if (c.rfind("air.wg.barrier", 0) == 0 || c.rfind("air.threadgroup_barrier", 0) == 0) {
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL),
                        .memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
            return nullptr;
        }
        if (c.rfind("air.simdgroup_barrier", 0) == 0) {
            nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                        .memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL),
                        .memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
            return nullptr;
        }
        if (c.rfind("air.discard_fragment", 0) == 0) {
            if (fn.stage == air::Stage::Fragment || inliningHelper) {
                nir_demote(&b);
                usedDiscard = true;
            }
            return nullptr;
        }
        if (c.rfind("llvm.lifetime.", 0) == 0 || c.rfind("llvm.dbg.", 0) == 0 ||
            c.rfind("llvm.assume", 0) == 0 || c.rfind("air.assume", 0) == 0)
            return nullptr;
        if (c.rfind("llvm.memcpy.", 0) == 0 && inst.operands.size() >= 3) {
            uint32_t nBytes = 0;
            if (inst.operands[2].kind == air::AirOperand::Kind::IntConst && inst.operands[2].intVal > 0)
                nBytes = static_cast<uint32_t>(inst.operands[2].intVal);
            if (nBytes > 1024u) nBytes = 1024u;
            const uint32_t nDw = (nBytes + 3u) / 4u;
            auto dstA = (inst.operands[0].kind == air::AirOperand::Kind::Reg) ? allocaRefs.find(inst.operands[0].name) : allocaRefs.end();
            auto srcA = (inst.operands[1].kind == air::AirOperand::Kind::Reg) ? allocaRefs.find(inst.operands[1].name) : allocaRefs.end();
            const bool dstIsAlloca = (dstA != allocaRefs.end() && dstA->second.dwords && !dstA->second.dwords->empty());
            const bool srcIsAlloca = (srcA != allocaRefs.end() && srcA->second.dwords && !srcA->second.dwords->empty());
            nir_def *dstPtr = dstIsAlloca ? nullptr : evalOperand(inst.operands[0]);
            nir_def *srcPtr = srcIsAlloca ? nullptr : evalOperand(inst.operands[1]);
            for (uint32_t k = 0; k < nDw; k++) {
                nir_def *dw = nullptr;
                if (srcIsAlloca) {
                    const uint32_t si = (srcA->second.byteOff >> 2) + k;
                    dw = (si < srcA->second.dwords->size()) ? nir_load_var(&b, (*srcA->second.dwords)[si]) : nir_imm_int(&b, 0);
                } else {
                    dw = nir_build_load_global(&b, 1, 32, nir_iadd_imm(&b, srcPtr, static_cast<uint64_t>(k) * 4ull), .align_mul = 4);
                }
                if (dstIsAlloca) {
                    const uint32_t di = (dstA->second.byteOff >> 2) + k;
                    if (di < dstA->second.dwords->size()) nir_store_var(&b, (*dstA->second.dwords)[di], dw, 1);
                } else {
                    nir_build_store_global(&b, dw, nir_iadd_imm(&b, dstPtr, static_cast<uint64_t>(k) * 4ull), .write_mask = 1, .align_mul = 4);
                }
            }
            return nullptr;
        }
        if (c.rfind("llvm.memset.", 0) == 0 && inst.operands.size() >= 3) {
            uint32_t nBytes = 0;
            if (inst.operands[2].kind == air::AirOperand::Kind::IntConst && inst.operands[2].intVal > 0)
                nBytes = static_cast<uint32_t>(inst.operands[2].intVal);
            if (nBytes > 1024u) nBytes = 1024u;
            const uint32_t nDw = (nBytes + 3u) / 4u;
            nir_def *bv = nir_iand_imm(&b, nir_u2u32(&b, arg(1)), 0xFFu);
            nir_def *dw = nir_imul_imm(&b, bv, 0x01010101u);
            auto dstA = (inst.operands[0].kind == air::AirOperand::Kind::Reg) ? allocaRefs.find(inst.operands[0].name) : allocaRefs.end();
            if (dstA != allocaRefs.end() && dstA->second.dwords && !dstA->second.dwords->empty()) {
                for (uint32_t k = 0; k < nDw; k++) {
                    const uint32_t di = (dstA->second.byteOff >> 2) + k;
                    if (di < dstA->second.dwords->size()) nir_store_var(&b, (*dstA->second.dwords)[di], dw, 1);
                }
            }
            return nullptr;
        }
        if (c.rfind("air.is_function_constant_defined", 0) == 0 ||
            c.rfind("air.normalize_function_constant_predicate", 0) == 0)
            return nir_imm_false(&b);
        if (c.rfind("air.get_read_sampler", 0) == 0) {
            // Emit right after argTablePtr in entry block b0 so s4 sampler dominates all blocks!
            nir_def *table = loadArgTablePtr();
            nir_builder eb = nir_builder_at(nir_after_instr(nir_def_instr(table)));
            return ac_nir_load_smem(&eb, 4, table, nir_imm_int(&eb, 1280), 16, ACCESS_NON_WRITEABLE);
        }
        if (c.rfind("air.get_null_texture_", 0) == 0) {
            // All-zero 8-dword SQ_IMG_RSRC (DATA_FORMAT=INVALID -> hardware returns 0 without faulting)
            nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
            return nir_imm_zero(&eb, 8, 32);
        }
        if (c.rfind("air.fma.", 0) == 0 || c.rfind("llvm.fma.", 0) == 0 || c.rfind("llvm.fmuladd.", 0) == 0)
            return nir_ffma(&b, arg(0), arg(1), arg(2));
        if (c.rfind("air.dot.", 0) == 0) {
            nir_def *a = arg(0), *v = arg(1);
            nir_def *prod = nir_fmul(&b, a, v);
            nir_def *acc = nir_channel(&b, prod, 0);
            for (uint32_t i = 1; i < prod->num_components; i++)
                acc = nir_fadd(&b, acc, nir_channel(&b, prod, i));
            return acc;
        }
        if (c.rfind("air.mix.", 0) == 0 || c.rfind("air.fast_mix.", 0) == 0) {
            nir_def *x = arg(0), *y = arg(1), *a = arg(2);
            return nir_ffma(&b, nir_fsub(&b, y, x), a, x);
        }
        if (c.rfind("air.sign.", 0) == 0)
            return nir_fsign(&b, arg(0));
        if (c.rfind("air.any.", 0) == 0) {
            nir_def *v = arg(0);
            if (!v) return nir_imm_false(&b);
            nir_def *acc = nir_ine_imm(&b, nir_channel(&b, v, 0), 0);
            for (uint32_t i = 1; i < v->num_components; i++)
                acc = nir_ior(&b, acc, nir_ine_imm(&b, nir_channel(&b, v, i), 0));
            return acc;
        }
        if (c.rfind("air.all.", 0) == 0) {
            nir_def *v = arg(0);
            if (!v) return nir_imm_true(&b);
            nir_def *acc = nir_ine_imm(&b, nir_channel(&b, v, 0), 0);
            for (uint32_t i = 1; i < v->num_components; i++)
                acc = nir_iand(&b, acc, nir_ine_imm(&b, nir_channel(&b, v, i), 0));
            return acc;
        }
        if (c.rfind("air.saturate.", 0) == 0 || c.rfind("air.fast_saturate.", 0) == 0)
            return nir_fsat(&b, arg(0));
        if (c.rfind("air.sqrt.", 0) == 0 || c.rfind("air.fast_sqrt.", 0) == 0 || c.rfind("llvm.sqrt.", 0) == 0)
            return nir_fsqrt(&b, arg(0));
        if (c.rfind("air.rsqrt.", 0) == 0 || c.rfind("air.fast_rsqrt.", 0) == 0)
            return nir_frsq(&b, arg(0));
        auto emitSin = [&](nir_def *x) -> nir_def * {
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = nir_fsin_normalized_2_pi(&b, nir_fmul_imm(&b, xf, 0.15915494309189535f));
            return is16 ? nir_f2f16(&b, r) : r;
        };
        auto emitCos = [&](nir_def *x) -> nir_def * {
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = nir_fcos_normalized_2_pi(&b, nir_fmul_imm(&b, xf, 0.15915494309189535f));
            return is16 ? nir_f2f16(&b, r) : r;
        };
        if (c.rfind("air.sincos.", 0) == 0 || c.rfind("air.fast_sincos.", 0) == 0) {
            nir_def *x = arg(0);
            nir_def *sv = emitSin(x);
            nir_def *cv = emitCos(x);
            if (inst.operands.size() > 1) {
                bool storedAlloca = false;
                if (inst.operands[1].kind == air::AirOperand::Kind::Reg) {
                    auto ait = allocaRefs.find(inst.operands[1].name);
                    if (ait != allocaRefs.end() && ait->second.dwords && !ait->second.dwords->empty()) {
                        storedAlloca = true;
                        const AllocaRef &ar = ait->second;
                        const auto &dws = *ar.dwords;
                        const uint32_t numDw = static_cast<uint32_t>(dws.size());
                        nir_def *byteOff = ar.dynOffVar
                            ? nir_iadd_imm(&b, nir_load_var(&b, ar.dynOffVar), ar.byteOff)
                            : nullptr;
                        nir_def *dwOff = byteOff ? nir_ushr_imm(&b, byteOff, 2) : nullptr;
                        auto storeDw = [&](nir_def *dynIdx, uint32_t constIdx, nir_def *v32) {
                            if (!dynIdx) {
                                if (constIdx < numDw) nir_store_var(&b, dws[constIdx], v32, 1);
                                return;
                            }
                            for (uint32_t i = 0; i < numDw; i++) {
                                nir_def *oldV = nir_load_var(&b, dws[i]);
                                nir_store_var(&b, dws[i], nir_bcsel(&b, nir_ieq_imm(&b, dynIdx, static_cast<int>(i)), v32, oldV), 1);
                            }
                        };
                        if (cv->bit_size == 32) {
                            for (uint32_t k = 0; k < cv->num_components; k++)
                                storeDw(dwOff ? nir_iadd_imm(&b, dwOff, k) : nullptr, (ar.byteOff >> 2) + k, nir_channel(&b, cv, k));
                        } else if (cv->bit_size == 16) {
                            for (uint32_t k = 0; k < cv->num_components; k++) {
                                const uint32_t cbo = ar.byteOff + k * 2u;
                                nir_def *bo = byteOff ? nir_iadd_imm(&b, byteOff, k * 2u) : nullptr;
                                nir_def *dIdx = bo ? nir_ushr_imm(&b, bo, 2) : nullptr;
                                nir_def *oldDw = dIdx ? nir_load_var(&b, dws[0]) : nir_load_var(&b, dws[(cbo >> 2) < numDw ? (cbo >> 2) : (numDw - 1u)]);
                                if (dIdx) {
                                    for (uint32_t i = 1; i < numDw; i++)
                                        oldDw = nir_bcsel(&b, nir_ieq_imm(&b, dIdx, static_cast<int>(i)), nir_load_var(&b, dws[i]), oldDw);
                                }
                                nir_def *sh = bo ? nir_ishl_imm(&b, nir_iand_imm(&b, bo, 2), 3) : nir_imm_int(&b, (cbo & 2u) * 8u);
                                nir_def *mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 0xFFFFu), sh));
                                nir_def *nv = nir_ior(&b, nir_iand(&b, oldDw, mask),
                                                      nir_ishl(&b, nir_u2u32(&b, nir_channel(&b, cv, k)), sh));
                                storeDw(dIdx, cbo >> 2, nv);
                            }
                        }
                    }
                }
                if (!storedAlloca) {
                    nir_def *addr = evalOperand(inst.operands[1]);
                    const uint32_t wmask = (1u << cv->num_components) - 1u;
                    const uint32_t align = cv->bit_size / 8u ? (cv->bit_size / 8u) : 4u;
                    nir_build_store_global(&b, cv, addr, .write_mask = wmask, .align_mul = align);
                }
            }
            return sv;
        }
        if (c.rfind("air.sinpi.", 0) == 0 || c.rfind("air.fast_sinpi.", 0) == 0) {
            nir_def *x = arg(0);
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = nir_fsin_normalized_2_pi(&b, nir_fmul_imm(&b, xf, 0.5f));
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.cospi.", 0) == 0 || c.rfind("air.fast_cospi.", 0) == 0) {
            nir_def *x = arg(0);
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = nir_fcos_normalized_2_pi(&b, nir_fmul_imm(&b, xf, 0.5f));
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.sin.", 0) == 0 || c.rfind("air.fast_sin.", 0) == 0 || c.rfind("llvm.sin.", 0) == 0)
            return emitSin(arg(0));
        if (c.rfind("air.cos.", 0) == 0 || c.rfind("air.fast_cos.", 0) == 0 || c.rfind("llvm.cos.", 0) == 0)
            return emitCos(arg(0));
        if (c.rfind("air.tan.", 0) == 0 || c.rfind("air.fast_tan.", 0) == 0) {
            nir_def *x = arg(0);
            nir_def *xf = x->bit_size == 16 ? nir_f2f32(&b, x) : x;
            nir_def *r = nir_fdiv(&b, emitSin(xf), emitCos(xf));
            return x->bit_size == 16 ? nir_f2f16(&b, r) : r;
        }
        auto emitAtan2F32 = [&](nir_def *y, nir_def *x) -> nir_def * {
            // Accurate branchless GPU atan2(y, x) (max error < 5e-5 rad)
            nir_def *ax = nir_fabs(&b, x);
            nir_def *ay = nir_fabs(&b, y);
            nir_def *mn = nir_fmin(&b, ax, ay);
            nir_def *mx = nir_fmax(&b, ax, ay);
            nir_def *a = nir_fdiv(&b, mn, nir_fmax(&b, mx, nir_imm_float(&b, 1e-30f)));
            nir_def *s = nir_fmul(&b, a, a);
            nir_def *r = nir_ffma(&b, nir_imm_float(&b, -0.0464964749f), s, nir_imm_float(&b, 0.15931422f));
            r = nir_ffma(&b, r, s, nir_imm_float(&b, -0.327622764f));
            r = nir_ffma(&b, nir_fmul(&b, r, s), a, a);
            r = nir_bcsel(&b, nir_flt(&b, ax, ay), nir_fsub(&b, nir_imm_float(&b, 1.57079637f), r), r);
            r = nir_bcsel(&b, nir_flt(&b, x, nir_imm_float(&b, 0.0f)), nir_fsub(&b, nir_imm_float(&b, 3.14159274f), r), r);
            return nir_bcsel(&b, nir_flt(&b, y, nir_imm_float(&b, 0.0f)), nir_fneg(&b, r), r);
        };
        if (c.rfind("air.atan2.", 0) == 0 || c.rfind("air.fast_atan2.", 0) == 0) {
            nir_def *y = arg(0), *x = arg(1);
            const bool is16 = (y->bit_size == 16);
            nir_def *yf = is16 ? nir_f2f32(&b, y) : y;
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = emitAtan2F32(yf, xf);
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.atan.", 0) == 0 || c.rfind("air.fast_atan.", 0) == 0) {
            nir_def *x = arg(0);
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = is16 ? nir_f2f32(&b, x) : x;
            nir_def *r = emitAtan2F32(xf, nir_imm_float(&b, 1.0f));
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.asin.", 0) == 0 || c.rfind("air.fast_asin.", 0) == 0) {
            nir_def *x = arg(0);
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = nir_fclamp(&b, is16 ? nir_f2f32(&b, x) : x, nir_imm_float(&b, -1.0f), nir_imm_float(&b, 1.0f));
            nir_def *r = emitAtan2F32(xf, nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fmul(&b, xf, xf)), nir_imm_float(&b, 0.0f))));
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.acos.", 0) == 0 || c.rfind("air.fast_acos.", 0) == 0) {
            nir_def *x = arg(0);
            const bool is16 = (x->bit_size == 16);
            nir_def *xf = nir_fclamp(&b, is16 ? nir_f2f32(&b, x) : x, nir_imm_float(&b, -1.0f), nir_imm_float(&b, 1.0f));
            nir_def *r = emitAtan2F32(nir_fsqrt(&b, nir_fmax(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fmul(&b, xf, xf)), nir_imm_float(&b, 0.0f))), xf);
            return is16 ? nir_f2f16(&b, r) : r;
        }
        if (c.rfind("air.exp2.", 0) == 0 || c.rfind("air.fast_exp2.", 0) == 0 || c.rfind("llvm.exp2.", 0) == 0)
            return nir_fexp2(&b, arg(0));
        if (c.rfind("air.exp.", 0) == 0 || c.rfind("air.fast_exp.", 0) == 0 || c.rfind("llvm.exp.", 0) == 0) {
            nir_def *x = arg(0);
            return nir_fexp2(&b, nir_fmul(&b, x, nir_imm_floatN_t(&b, 1.4426950408889634, x->bit_size)));
        }
        if (c.rfind("air.log2.", 0) == 0 || c.rfind("air.fast_log2.", 0) == 0 || c.rfind("llvm.log2.", 0) == 0)
            return nir_flog2(&b, arg(0));
        if (c.rfind("air.log.", 0) == 0 || c.rfind("air.fast_log.", 0) == 0 || c.rfind("llvm.log.", 0) == 0) {
            nir_def *x = arg(0);
            return nir_fmul(&b, nir_flog2(&b, x), nir_imm_floatN_t(&b, 0.6931471805599453, x->bit_size));
        }
        if (c.rfind("air.pow.", 0) == 0 || c.rfind("air.fast_pow.", 0) == 0 ||
            c.rfind("air.powr.", 0) == 0 || c.rfind("air.fast_powr.", 0) == 0 || c.rfind("llvm.pow.", 0) == 0) {
            nir_def *x = arg(0), *y = arg(1);
            return nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, nir_fabs(&b, x)), y));
        }
        if (c.rfind("air.fabs.", 0) == 0 || c.rfind("air.fast_fabs.", 0) == 0 || c.rfind("llvm.fabs.", 0) == 0)
            return nir_fabs(&b, arg(0));
        if (c.rfind("air.fmin3.", 0) == 0 || c.rfind("air.fast_fmin3.", 0) == 0)
            return nir_fmin(&b, arg(0), nir_fmin(&b, arg(1), arg(2)));
        if (c.rfind("air.fmax3.", 0) == 0 || c.rfind("air.fast_fmax3.", 0) == 0)
            return nir_fmax(&b, arg(0), nir_fmax(&b, arg(1), arg(2)));
        if (c.rfind("air.fmin.", 0) == 0 || c.rfind("air.fast_fmin.", 0) == 0 || c.rfind("llvm.minnum.", 0) == 0)
            return nir_fmin(&b, arg(0), arg(1));
        if (c.rfind("air.fmax.", 0) == 0 || c.rfind("air.fast_fmax.", 0) == 0 || c.rfind("llvm.maxnum.", 0) == 0)
            return nir_fmax(&b, arg(0), arg(1));
        if (c.rfind("air.clamp.u.", 0) == 0)
            return nir_umin(&b, nir_umax(&b, arg(0), arg(1)), arg(2));
        if (c.rfind("air.clamp.s.", 0) == 0)
            return nir_imin(&b, nir_imax(&b, arg(0), arg(1)), arg(2));
        if (c.rfind("air.clamp.", 0) == 0 || c.rfind("air.fast_clamp.", 0) == 0 || c.rfind("air.fclamp.", 0) == 0)
            return nir_fclamp(&b, arg(0), arg(1), arg(2));
        if (c.rfind("air.floor.", 0) == 0 || c.rfind("air.fast_floor.", 0) == 0 || c.rfind("llvm.floor.", 0) == 0)
            return nir_ffloor(&b, arg(0));
        if (c.rfind("air.ceil.", 0) == 0 || c.rfind("air.fast_ceil.", 0) == 0 || c.rfind("llvm.ceil.", 0) == 0)
            return nir_fceil(&b, arg(0));
        if (c.rfind("air.fract.", 0) == 0 || c.rfind("air.fast_fract.", 0) == 0)
            return nir_ffract(&b, arg(0));
        if (c.rfind("air.trunc.", 0) == 0 || c.rfind("air.fast_trunc.", 0) == 0 || c.rfind("llvm.trunc.", 0) == 0)
            return nir_ftrunc(&b, arg(0));
        if (c.rfind("air.rint.", 0) == 0 || c.rfind("air.round.", 0) == 0 || c.rfind("air.fast_round.", 0) == 0 ||
            c.rfind("llvm.rint.", 0) == 0 || c.rfind("llvm.round.", 0) == 0)
            return nir_fround_even(&b, arg(0));
        auto scalarizeUnary = [&](nir_def *x, auto fnOp) -> nir_def * {
            if (!x || x->num_components == 1) return fnOp(x);
            nir_def *ch[16] = {};
            uint32_t n = x->num_components < 16 ? x->num_components : 16;
            for (uint32_t i = 0; i < n; i++) ch[i] = fnOp(nir_channel(&b, x, i));
            return nir_vec(&b, ch, n);
        };
        if (c.rfind("air.dfdx.", 0) == 0)
            return scalarizeUnary(arg(0), [&](nir_def *s) { return nir_ddx(&b, s); });
        if (c.rfind("air.dfdy.", 0) == 0)
            return scalarizeUnary(arg(0), [&](nir_def *s) { return nir_ddy(&b, s); });
        if (c.rfind("air.fwidth.", 0) == 0)
            return scalarizeUnary(arg(0), [&](nir_def *s) {
                return nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, s)), nir_fabs(&b, nir_ddy(&b, s)));
            });
        if (c.rfind("air.min.s.", 0) == 0 || c.rfind("llvm.smin.", 0) == 0) return nir_imin(&b, arg(0), arg(1));
        if (c.rfind("air.min.u.", 0) == 0 || c.rfind("llvm.umin.", 0) == 0) return nir_umin(&b, arg(0), arg(1));
        if (c.rfind("air.max.s.", 0) == 0 || c.rfind("llvm.smax.", 0) == 0) return nir_imax(&b, arg(0), arg(1));
        if (c.rfind("air.max.u.", 0) == 0 || c.rfind("llvm.umax.", 0) == 0) return nir_umax(&b, arg(0), arg(1));
        if (c.rfind("air.abs.s.", 0) == 0 || c.rfind("llvm.abs.", 0) == 0)  return nir_iabs(&b, arg(0));
        if (c.rfind("air.unpack.unorm4x8.", 0) == 0) {
            nir_def *u = arg(0);
            if (u->bit_size != 32) u = nir_u2u32(&b, u);
            nir_def *ch[4];
            for (uint32_t i = 0; i < 4; i++)
                ch[i] = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, i * 8u, 8u)), 1.0f / 255.0f);
            nir_def *v = nir_vec4(&b, ch[0], ch[1], ch[2], ch[3]);
            return (c.find("f16") != std::string::npos) ? nir_f2f16(&b, v) : v;
        }
        if (c.rfind("air.unpack.snorm4x8.", 0) == 0) {
            nir_def *u = arg(0);
            if (u->bit_size != 32) u = nir_u2u32(&b, u);
            nir_def *ch[4];
            for (uint32_t i = 0; i < 4; i++)
                ch[i] = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, u, i * 8u, 8u)), 1.0f / 127.0f), nir_imm_float(&b, -1.0f));
            nir_def *v = nir_vec4(&b, ch[0], ch[1], ch[2], ch[3]);
            return (c.find("f16") != std::string::npos) ? nir_f2f16(&b, v) : v;
        }
        if (c.rfind("air.unpack.unorm2x16.", 0) == 0) {
            nir_def *u = arg(0);
            if (u->bit_size != 32) u = nir_u2u32(&b, u);
            nir_def *c0 = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 0u, 16u)), 1.0f / 65535.0f);
            nir_def *c1 = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 16u, 16u)), 1.0f / 65535.0f);
            nir_def *v = nir_vec2(&b, c0, c1);
            return (c.find("f16") != std::string::npos) ? nir_f2f16(&b, v) : v;
        }
        if (c.rfind("air.unpack.snorm2x16.", 0) == 0) {
            nir_def *u = arg(0);
            if (u->bit_size != 32) u = nir_u2u32(&b, u);
            nir_def *c0 = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, u, 0u, 16u)), 1.0f / 32767.0f), nir_imm_float(&b, -1.0f));
            nir_def *c1 = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, u, 16u, 16u)), 1.0f / 32767.0f), nir_imm_float(&b, -1.0f));
            nir_def *v = nir_vec2(&b, c0, c1);
            return (c.find("f16") != std::string::npos) ? nir_f2f16(&b, v) : v;
        }
        if (c.rfind("air.unpack.unorm.rgb10a2.", 0) == 0) {
            nir_def *u = arg(0);
            if (u->bit_size != 32) u = nir_u2u32(&b, u);
            nir_def *r = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 0u, 10u)), 1.0f / 1023.0f);
            nir_def *g = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 10u, 10u)), 1.0f / 1023.0f);
            nir_def *bl = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 20u, 10u)), 1.0f / 1023.0f);
            nir_def *a = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, u, 30u, 2u)), 1.0f / 3.0f);
            nir_def *v = nir_vec4(&b, r, g, bl, a);
            return (c.find("f16") != std::string::npos) ? nir_f2f16(&b, v) : v;
        }
        if (c.rfind("air.pack.unorm4x8.", 0) == 0 || c.rfind("air.pack.unorm.rgba8.", 0) == 0) {
            nir_def *v = arg(0);
            if (v->bit_size != 32) v = nir_f2f32(&b, v);
            nir_def *acc = nir_imm_int(&b, 0);
            for (uint32_t i = 0; i < 4 && i < v->num_components; i++) {
                nir_def *b8 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, i)), 255.0f)));
                acc = nir_ior(&b, acc, nir_ishl_imm(&b, nir_iand_imm(&b, b8, 0xFFu), i * 8u));
            }
            return acc;
        }
        if (c.rfind("air.pack.unorm2x16.", 0) == 0) {
            nir_def *v = arg(0);
            if (v->bit_size != 32) v = nir_f2f32(&b, v);
            nir_def *c0 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 0)), 65535.0f)));
            nir_def *c1 = (v->num_components > 1)
                              ? nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 1)), 65535.0f)))
                              : nir_imm_int(&b, 0);
            return nir_ior(&b, nir_iand_imm(&b, c0, 0xFFFFu), nir_ishl_imm(&b, nir_iand_imm(&b, c1, 0xFFFFu), 16u));
        }
        if (c.rfind("air.pack.unorm.rgb10a2.", 0) == 0) {
            nir_def *v = arg(0);
            if (v->bit_size != 32) v = nir_f2f32(&b, v);
            nir_def *r10 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 0)), 1023.0f)));
            nir_def *g10 = (v->num_components > 1)
                               ? nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 1)), 1023.0f)))
                               : nir_imm_int(&b, 0);
            nir_def *b10 = (v->num_components > 2)
                               ? nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 2)), 1023.0f)))
                               : nir_imm_int(&b, 0);
            nir_def *a2  = (v->num_components > 3)
                               ? nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 3)), 3.0f)))
                               : nir_imm_int(&b, 3);
            nir_def *p = nir_ior(&b, nir_iand_imm(&b, r10, 0x3FFu), nir_ishl_imm(&b, nir_iand_imm(&b, g10, 0x3FFu), 10u));
            p = nir_ior(&b, p, nir_ishl_imm(&b, nir_iand_imm(&b, b10, 0x3FFu), 20u));
            return nir_ior(&b, p, nir_ishl_imm(&b, nir_iand_imm(&b, a2, 0x3u), 30u));
        }
        if (c.rfind("llvm.bswap.", 0) == 0) {
            nir_def *v = arg(0);
            if (v->bit_size == 16) {
                nir_def *u = nir_u2u32(&b, v);
                nir_def *sw = nir_ior(&b, nir_ishl_imm(&b, nir_iand_imm(&b, u, 0xFFu), 8u), nir_ushr_imm(&b, u, 8u));
                return nir_u2u16(&b, sw);
            }
            if (v->bit_size == 32) {
                nir_def *b0 = nir_ishl_imm(&b, nir_iand_imm(&b, v, 0x000000FFu), 24u);
                nir_def *b1 = nir_ishl_imm(&b, nir_iand_imm(&b, v, 0x0000FF00u), 8u);
                nir_def *b2 = nir_ushr_imm(&b, nir_iand_imm(&b, v, 0x00FF0000u), 8u);
                nir_def *b3 = nir_ushr_imm(&b, v, 24u);
                return nir_ior(&b, nir_ior(&b, b0, b1), nir_ior(&b, b2, b3));
            }
            return v;
        }
        if (c.rfind("air.pack.unorm.rgb565.", 0) == 0) {
            nir_def *v = arg(0);
            if (v->bit_size != 32) v = nir_f2f32(&b, v);
            nir_def *r5 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 0)), 31.0f)));
            nir_def *g6 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 1)), 63.0f)));
            nir_def *b5 = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, v, 2)), 31.0f)));
            nir_def *p = nir_ior(&b, nir_ior(&b, nir_iand_imm(&b, r5, 31u), nir_ishl_imm(&b, nir_iand_imm(&b, g6, 63u), 5u)),
                                 nir_ishl_imm(&b, nir_iand_imm(&b, b5, 31u), 11u));
            return (nirBitSize(inst.resultType) == 16) ? nir_u2u16(&b, p) : p;
        }
        if (c.rfind("air.get_simdgroup_size", 0) == 0)
            return nir_imm_intN_t(&b, 32, nirBitSize(inst.resultType));
        if (c.rfind("air.quad_shuffle_xor.", 0) == 0) {
            nir_def *v = arg(0);
            if (inst.operands.size() > 1 && inst.operands[1].kind == air::AirOperand::Kind::IntConst) {
                uint32_t m = static_cast<uint32_t>(inst.operands[1].intVal) & 3u;
                if (m == 0u) return v;
                return scalarizeUnary(v, [&](nir_def *s) {
                    if (m == 1u) return nir_quad_swap_horizontal(&b, s);
                    if (m == 2u) return nir_quad_swap_vertical(&b, s);
                    return nir_quad_swap_diagonal(&b, s);
                });
            }
            nir_def *m = nir_iand_imm(&b, nir_u2u32(&b, arg(1)), 3u);
            return scalarizeUnary(v, [&](nir_def *s) {
                nir_def *h = nir_quad_swap_horizontal(&b, s);
                nir_def *vt = nir_quad_swap_vertical(&b, s);
                nir_def *dg = nir_quad_swap_diagonal(&b, s);
                nir_def *r01 = nir_bcsel(&b, nir_ieq_imm(&b, m, 1), h, s);
                nir_def *r23 = nir_bcsel(&b, nir_ieq_imm(&b, m, 3), dg, vt);
                return nir_bcsel(&b, nir_uge_imm(&b, m, 2), r23, r01);
            });
        }
        if (c.rfind("air.simd_sum.", 0) == 0) {
            nir_def *v = arg(0);
            const bool isFloat = (c.find("f32") != std::string::npos || c.find("f16") != std::string::npos);
            return scalarizeUnary(v, [&](nir_def *s) {
                return nir_reduce(&b, s, .reduction_op = isFloat ? nir_op_fadd : nir_op_iadd);
            });
        }
        if (c.rfind("air.is_uniform.", 0) == 0)
            return arg(0);
        if (c.rfind("air.convert.f.", 0) == 0) {
            uint32_t dstBits = nirBitSize(inst.resultType);
            nir_def *sv = arg(0);
            if (sv->bit_size == 1) sv = nir_b2i32(&b, sv);
            if (c.find(".u.") != std::string::npos) return nir_u2fN(&b, sv, dstBits);
            if (c.find(".s.") != std::string::npos) return nir_i2fN(&b, sv, dstBits);
            return nir_f2fN(&b, sv, dstBits);
        }
        if (c.rfind("air.convert.u.", 0) == 0) {
            uint32_t dstBits = nirBitSize(inst.resultType);
            nir_def *sv = arg(0);
            if (dstBits == 1) return (c.find(".f.") != std::string::npos)
                ? nir_fneu(&b, sv, nir_imm_floatN_t(&b, 0.0, sv->bit_size))
                : ((sv->bit_size == 1) ? sv : nir_ine_imm(&b, sv, 0));
            if (sv->bit_size == 1) return nir_b2iN(&b, sv, dstBits);
            if (c.find(".f.") != std::string::npos) return nir_f2uN(&b, sv, dstBits);
            if (c.find(".s.") != std::string::npos) return nir_i2iN(&b, sv, dstBits);
            return nir_u2uN(&b, sv, dstBits);
        }
        if (c.rfind("air.convert.s.", 0) == 0) {
            uint32_t dstBits = nirBitSize(inst.resultType);
            nir_def *sv = arg(0);
            if (dstBits == 1) return (c.find(".f.") != std::string::npos)
                ? nir_fneu(&b, sv, nir_imm_floatN_t(&b, 0.0, sv->bit_size))
                : ((sv->bit_size == 1) ? sv : nir_ine_imm(&b, sv, 0));
            if (sv->bit_size == 1) return nir_ineg(&b, nir_b2iN(&b, sv, dstBits));
            if (c.find(".f.") != std::string::npos) return nir_f2iN(&b, sv, dstBits);
            if (c.find(".u.") != std::string::npos) return nir_u2uN(&b, sv, dstBits);
            return nir_i2iN(&b, sv, dstBits);
        }
        // Decode Apple AIR 64-bit inline constexpr sampler bitfield into GFX11 SQ_IMG_SAMP_WORD0..3:
        //   [2:0] s_addr, [5:3] t_addr, [8:6] r_addr (0=clamp_to_zero, 1=clamp_to_edge, 2=repeat, 3=mirrored_repeat, 4=clamp_to_border)
        //   [10:9] mag_filter (0=nearest, 1=linear), [12:11] min_filter (0=nearest, 1=linear), [14:13] mip_filter (0=none, 1=nearest, 2=linear)
        //   [15] coord (0=normalized, 1=pixel/unnormalized)
        auto decodeAirInlineSampler = [&](uint64_t sb, bool &isPixelOut) -> nir_def * {
            auto airAddrToGfx11 = [](uint32_t a) -> uint32_t {
                switch (a & 7u) {
                    case 0: return 6u; // clamp_to_zero -> CLAMP_BORDER (transparent black)
                    case 1: return 2u; // clamp_to_edge -> CLAMP_LAST_TEXEL
                    case 2: return 0u; // repeat -> WRAP
                    case 3: return 1u; // mirrored_repeat -> MIRROR
                    case 4: return 6u; // clamp_to_border -> CLAMP_BORDER
                    default: return 2u;
                }
            };
            const uint32_t sx = airAddrToGfx11(static_cast<uint32_t>(sb & 7u));
            const uint32_t sy = airAddrToGfx11(static_cast<uint32_t>((sb >> 3) & 7u));
            const uint32_t sz = airAddrToGfx11(static_cast<uint32_t>((sb >> 6) & 7u));
            const uint32_t mag = ((sb >> 9) & 3u) ? 1u : 0u;
            const uint32_t min = ((sb >> 11) & 3u) ? 1u : 0u;
            const uint32_t mip = static_cast<uint32_t>((sb >> 13) & 3u);
            isPixelOut = ((sb >> 15) & 1ull) != 0;
            const uint32_t w0 = (sx << 0) | (sy << 3) | (sz << 6) | ((isPixelOut ? 1u : 0u) << 15) | (1u << 28);
            const uint32_t w2 = (mag << 20) | (min << 22) | ((mip > 2u ? 2u : mip) << 26);
            nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
            return nir_imm_ivec4(&eb, static_cast<int>(w0), 0, static_cast<int>(w2), 0);
        };
        // ---- Hardware RDNA3 Texture & Image Intrinsics ----
        if (c.rfind("air.sample_texture_1d_array", 0) == 0 || c.rfind("air.sample_texture_1d", 0) == 0) {
            const bool isArray = (c.rfind("air.sample_texture_1d_array", 0) == 0);
            nir_def *texDesc = arg(0);
            nir_def *sampDesc = arg(1);
            nir_def *coordX = arg(2);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            bool isPixel = false;
            if (inst.operands.size() > 1 && inst.operands[1].kind == air::AirOperand::Kind::IntConst && inst.operands[1].intVal != 0) {
                sampDesc = decodeAirInlineSampler(static_cast<uint64_t>(inst.operands[1].intVal), isPixel);
            } else if (!sampDesc || sampDesc->num_components != 4 || sampDesc->bit_size != 32) {
                // Fallback inline constexpr sampler (e.g. CoreDisplay combinedLUT): normalized, linear, clamp-to-edge
                sampDesc = nir_imm_ivec4(&b, 0x10000092, 0, 0x00500000, 0);
            }
            if (!coordX) coordX = nir_imm_float(&b, 0.0f);
            if (coordX->bit_size != 32) coordX = nir_f2f32(&b, coordX);
            if (coordX->num_components > 1) coordX = nir_channel(&b, coordX, 0);

            nir_def *coordY = nir_imm_float(&b, 0.5f);
            if (isArray) {
                nir_def *sliceIdx = arg(3);
                if (!sliceIdx) sliceIdx = nir_imm_int(&b, 0);
                if (sliceIdx->num_components > 1) sliceIdx = nir_channel(&b, sliceIdx, 0);
                if (sliceIdx->bit_size != 32) sliceIdx = nir_u2u32(&b, sliceIdx);
                // PhxMTLDriver packs 1DArray slices as rows (height = arrayLength in SQ_IMG_RSRC word 2 [27:14])
                nir_def *w2 = nir_channel(&b, texDesc, 2);
                nir_def *arrLen = nir_iadd_imm(&b, nir_iand_imm(&b, nir_ushr_imm(&b, w2, 14), 0x3FFFu), 1);
                nir_def *yPix = nir_fadd_imm(&b, nir_u2f32(&b, sliceIdx), 0.5f);
                nir_def *yNorm = nir_fdiv(&b, yPix, nir_u2f32(&b, arrLen));
                nir_def *isUnnorm = nir_ine_imm(&b, nir_iand_imm(&b, nir_channel(&b, sampDesc, 0), 1u << 15), 0);
                coordY = nir_bcsel(&b, isUnnorm, yPix, yNorm);
            }
            nir_def *uv = nir_vec2(&b, coordX, coordY);
            const bool isF16 = (c.find("f16") != std::string::npos);
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->op = nir_texop_txl;
            tex->coord_components = 2;
            tex->dest_type = nir_type_float32;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texDesc);
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampDesc);
            tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
            tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_def *res = isF16 ? nir_f2f16(&b, &tex->def) : &tex->def;
            if (!inst.result.empty())
                structValues[inst.result] = { res, nir_imm_intN_t(&b, 1, 8) };
            return res;
        }
        if (c.rfind("air.sample_texture_2d", 0) == 0) {
            nir_def *texDesc = arg(0);
            nir_def *sampDesc = arg(1);
            nir_def *uv = arg(2);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            bool isPixel = false;
            if (inst.operands.size() > 1 && inst.operands[1].kind == air::AirOperand::Kind::IntConst && inst.operands[1].intVal != 0) {
                sampDesc = decodeAirInlineSampler(static_cast<uint64_t>(inst.operands[1].intVal), isPixel);
            } else if (!sampDesc || sampDesc->num_components != 4 || sampDesc->bit_size != 32) {
                sampDesc = loadSamplerDesc(0);
            }
            if (!uv) {
                uv = nir_vec2(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f));
            } else {
                if (uv->bit_size != 32) uv = nir_f2f32(&b, uv);
                if (uv->num_components != 2) {
                    nir_def *u0 = nir_channel(&b, uv, 0);
                    nir_def *u1 = uv->num_components > 1 ? nir_channel(&b, uv, 1) : nir_imm_float(&b, 0.0f);
                    uv = nir_vec2(&b, u0, u1);
                }
            }
            const bool isF16 = (c.find("f16") != std::string::npos);
            const bool hasExplicitLod = (inst.operands.size() > 6 &&
                                         inst.operands[5].kind == air::AirOperand::Kind::IntConst &&
                                         inst.operands[5].intVal != 0 &&
                                         inst.operands[6].kind != air::AirOperand::Kind::ZeroInit &&
                                         !(inst.operands[6].kind == air::AirOperand::Kind::FloatConst && inst.operands[6].floatVal == 0.0));
            nir_def *texDescClean = nir_vector_insert_imm(&b, nir_vector_insert_imm(&b, texDesc, nir_imm_int(&b, 0), 6),
                                                          nir_imm_int(&b, 0), 7);
            auto emitRawSample2D = [&](nir_def *desc, bool forceLod0) -> nir_def * {
                const bool useTxl = forceLod0 || (fn.stage != air::Stage::Fragment) || isPixel;
                nir_tex_instr *tex = nir_tex_instr_create(b.shader, useTxl ? 4 : 3);
                tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
                tex->op = useTxl ? nir_texop_txl : nir_texop_tex;
                tex->coord_components = 2;
                tex->dest_type = nir_type_float32;
                tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, desc);
                tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampDesc);
                tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
                if (useTxl)
                    tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
                nir_def_init(&tex->instr, &tex->def, 4, 32);
                nir_builder_instr_insert(&b, &tex->instr);
                return &tex->def;
            };

            nir_def *sampled = nullptr;
            if (hasExplicitLod) {
                // Linear mipmap pyramid support: PhxMTLDriver encodes 16x32B per-mip SQ_IMG_RSRC table VA
                // in words 6..7 with magic 0x5A0 in w7[31:20] and maxLevel in w7[19:16].
                // Each level's descriptor is loaded via uniform SMEM (8 SGPRs) inside a binary-tree switch.
                nir_def *w6 = nir_channel(&b, texDesc, 6);
                nir_def *w7 = nir_channel(&b, texDesc, 7);
                nir_def *hasMip = nir_ieq_imm(&b, nir_ushr_imm(&b, w7, 20), 0x5A0u);
                nir_variable *resVar = nir_local_variable_create(b.impl, glsl_vec4_type(), "phx_mip_res");
                nir_push_if(&b, hasMip);
                {
                    nir_def *maxLvl = nir_umin(&b, nir_iand_imm(&b, nir_ushr_imm(&b, w7, 16), 0xFu), nir_imm_int(&b, 7));
                    nir_def *tableVa = nir_ior(&b,
                        nir_ishl_imm(&b, nir_u2u64(&b, w6), 8),
                        nir_ishl_imm(&b, nir_u2u64(&b, nir_iand_imm(&b, w7, 0xFFFFu)), 40));
                    nir_def *lod = arg(6);
                    if (!lod) lod = nir_imm_float(&b, 0.0f);
                    if (lod->num_components > 1) lod = nir_channel(&b, lod, 0);
                    if (lod->bit_size != 32) lod = nir_f2f32(&b, lod);
                    lod = nir_fclamp(&b, lod, nir_imm_float(&b, 0.0f), nir_u2f32(&b, maxLvl));
                    nir_def *l0f = nir_ffloor(&b, lod);
                    nir_def *l0 = nir_f2u32(&b, l0f);
                    nir_def *l1 = nir_umin(&b, nir_iadd_imm(&b, l0, 1), maxLvl);
                    nir_def *frac = nir_fsub(&b, lod, l0f);
                    auto sampleMipIdx = [&](nir_def *lvlIdx, nir_variable *dstVar) {
                        auto emitTree = [&](uint32_t lo, uint32_t hi, auto &self) -> void {
                            if (lo == hi) {
                                nir_def *d = ac_nir_load_smem(&b, 8, tableVa, nir_imm_int(&b, lo * 32u), 32, ACCESS_NON_WRITEABLE);
                                nir_store_var(&b, dstVar, emitRawSample2D(d, true), 0xFu);
                                return;
                            }
                            uint32_t mid = (lo + hi) / 2u;
                            nir_push_if(&b, nir_ule_imm(&b, lvlIdx, mid));
                            self(lo, mid, self);
                            nir_push_else(&b, nullptr);
                            self(mid + 1u, hi, self);
                            nir_pop_if(&b, nullptr);
                        };
                        emitTree(0u, 7u, emitTree);
                    };
                    nir_variable *c0Var = nir_local_variable_create(b.impl, glsl_vec4_type(), "phx_mip_c0");
                    sampleMipIdx(l0, c0Var);
                    nir_def *c0 = nir_load_var(&b, c0Var);
                    nir_def *mipFilt = nir_iand_imm(&b, nir_ushr_imm(&b, nir_channel(&b, sampDesc, 2), 26), 3u);
                    nir_def *doTrilin = nir_iand(&b, nir_ieq_imm(&b, mipFilt, 2u),
                                                 nir_iand(&b, nir_ine(&b, l1, l0), nir_fgt_imm(&b, frac, 0.0)));
                    nir_variable *c1Var = nir_local_variable_create(b.impl, glsl_vec4_type(), "phx_mip_c1");
                    nir_store_var(&b, c1Var, c0, 0xFu);
                    nir_push_if(&b, doTrilin);
                    sampleMipIdx(l1, c1Var);
                    nir_pop_if(&b, nullptr);
                    nir_def *c1 = nir_load_var(&b, c1Var);
                    nir_store_var(&b, resVar, nir_fadd(&b, c0, nir_fmul(&b, nir_fsub(&b, c1, c0), frac)), 0xFu);
                }
                nir_push_else(&b, nullptr);
                {
                    nir_store_var(&b, resVar, emitRawSample2D(texDescClean, true), 0xFu);
                }
                nir_pop_if(&b, nullptr);
                sampled = nir_load_var(&b, resVar);
            } else {
                sampled = emitRawSample2D(texDescClean, false);
            }
            nir_def *res = isF16 ? nir_f2f16(&b, sampled) : sampled;
            if (!inst.result.empty())
                structValues[inst.result] = { res, nir_imm_intN_t(&b, 1, 8) };
            return res;
        }
        if (c.rfind("air.sample_texture_3d", 0) == 0) {
            nir_def *texDesc = arg(0);
            nir_def *sampDesc = arg(1);
            nir_def *uvw = arg(2);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            bool isPixel = false;
            if (inst.operands.size() > 1 && inst.operands[1].kind == air::AirOperand::Kind::IntConst && inst.operands[1].intVal != 0) {
                sampDesc = decodeAirInlineSampler(static_cast<uint64_t>(inst.operands[1].intVal), isPixel);
            } else if (!sampDesc || sampDesc->num_components != 4 || sampDesc->bit_size != 32) {
                sampDesc = loadSamplerDesc(0);
            }
            if (!uvw) {
                uvw = nir_vec3(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f));
            } else if (uvw->bit_size != 32) {
                uvw = nir_f2f32(&b, uvw);
            }
            nir_def *cu = nir_channel(&b, uvw, 0);
            nir_def *cv = uvw->num_components > 1 ? nir_channel(&b, uvw, 1) : nir_imm_float(&b, 0.0f);
            nir_def *cw = uvw->num_components > 2 ? nir_channel(&b, uvw, 2) : nir_imm_float(&b, 0.0f);
            // PhxMTLDriver stores linear 3D textures as D stacked 2D slices (H*D total height),
            // with (depth | (height << 16)) packed in descriptor word 7 (zeroed before HW MIMG).
            nir_def *w7 = nir_channel(&b, texDesc, 7);
            nir_def *texDescClean = nir_vector_insert_imm(&b, texDesc, nir_imm_int(&b, 0), 7);
            nir_def *dInt = nir_umax(&b, nir_iand_imm(&b, w7, 0xFFFFu), nir_imm_int(&b, 1));
            nir_def *hInt = nir_umax(&b, nir_ushr_imm(&b, w7, 16), nir_imm_int(&b, 1));
            nir_def *Df = nir_u2f32(&b, dInt);
            nir_def *Hf = nir_u2f32(&b, hInt);
            nir_def *maxZ = nir_fsub(&b, Df, nir_imm_float(&b, 1.0f));
            nir_def *halfY = nir_fdiv(&b, nir_imm_float(&b, 0.5f), Hf);
            nir_def *vClamped = nir_fclamp(&b, cv, halfY, nir_fsub(&b, nir_imm_float(&b, 1.0f), halfY));
            nir_def *zf = nir_fclamp(&b, nir_fsub(&b, nir_fmul(&b, cw, Df), nir_imm_float(&b, 0.5f)),
                                     nir_imm_float(&b, 0.0f), maxZ);
            nir_def *z0 = nir_ffloor(&b, zf);
            nir_def *z1 = nir_fmin(&b, nir_fadd(&b, z0, nir_imm_float(&b, 1.0f)), maxZ);
            nir_def *frac = nir_fsub(&b, zf, z0);
            nir_def *v0 = nir_fdiv(&b, nir_fadd(&b, z0, vClamped), Df);
            nir_def *v1 = nir_fdiv(&b, nir_fadd(&b, z1, vClamped), Df);

            auto sampleSlice = [&](nir_def *vCoord) -> nir_def * {
                nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
                t->sampler_dim = GLSL_SAMPLER_DIM_2D;
                t->op = nir_texop_txl;
                t->coord_components = 2;
                t->dest_type = nir_type_float32;
                t->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texDescClean);
                t->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampDesc);
                t->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, cu, vCoord));
                t->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
                nir_def_init(&t->instr, &t->def, 4, 32);
                nir_builder_instr_insert(&b, &t->instr);
                return &t->def;
            };
            nir_def *c0 = sampleSlice(v0);
            nir_def *c1 = sampleSlice(v1);
            nir_def *frac4 = nir_vec4(&b, frac, frac, frac, frac);
            nir_def *res32 = nir_ffma(&b, nir_fsub(&b, c1, c0), frac4, c0);
            const bool isF16 = (c.find("f16") != std::string::npos);
            nir_def *res = isF16 ? nir_f2f16(&b, res32) : res32;
            if (!inst.result.empty())
                structValues[inst.result] = { res, nir_imm_intN_t(&b, 1, 8) };
            return res;
        }
        if (c.rfind("air.read_texture_2d", 0) == 0) {
            nir_def *texDesc = arg(0);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            // Operand 1 may be a sampler ptr (Tahoe), a <2 x iN> coord vector, or scalar (x, y) coords (e.g. .i16.v4f16)
            const bool hasSampArg = inst.operands.size() > 2 && inst.operands[1].type &&
                                    inst.operands[1].type->kind == air::TypeKind::Ptr;
            const size_t coordIdx = hasSampArg ? 2 : 1;
            nir_def *coord = nir_u2u32(&b, arg(coordIdx));
            nir_def *cx = nir_channel(&b, coord, 0);
            nir_def *cy = (coord->num_components > 1)
                              ? nir_channel(&b, coord, 1)
                              : (inst.operands.size() > coordIdx + 1 ? nir_u2u32(&b, arg(coordIdx + 1)) : nir_imm_int(&b, 0));
            if (cy->num_components > 1) cy = nir_channel(&b, cy, 0);
            const bool isUint = (c.find(".u.") != std::string::npos);
            const bool isSint = (c.find(".s.") != std::string::npos);
            const bool isF16  = (c.find("f16") != std::string::npos);
            const bool isI16  = (!isF16 && c.find("v4i16") != std::string::npos);
            nir_alu_type dstTy = isUint ? nir_type_uint32 : (isSint ? nir_type_int32 : nir_type_float32);
            nir_def *texDescClean = nir_vector_insert_imm(&b, nir_vector_insert_imm(&b, texDesc, nir_imm_int(&b, 0), 6),
                                                          nir_imm_int(&b, 0), 7);
            nir_def *coord4 = nir_vec4(&b, cx, cy, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(&b, 4, 32, texDescClean, coord4,
                                                  nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                                  .image_array = false,
                                                  .dest_type = dstTy);
            nir_def *res = isF16 ? nir_f2f16(&b, px) : (isI16 ? nir_u2u16(&b, px) : px);
            if (!inst.result.empty())
                structValues[inst.result] = { res, nir_imm_intN_t(&b, 1, 8) };
            return res;
        }
        if (c.rfind("air.write_texture_2d", 0) == 0) {
            nir_def *texDesc = arg(0);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            nir_def *coord = nir_u2u32(&b, arg(1));
            const bool scalarXY = (coord->num_components == 1 && inst.operands.size() >= 4);
            nir_def *cx = nir_channel(&b, coord, 0);
            nir_def *cy = scalarXY ? nir_u2u32(&b, arg(2))
                                   : (coord->num_components > 1 ? nir_channel(&b, coord, 1) : nir_imm_int(&b, 0));
            if (cy->num_components > 1) cy = nir_channel(&b, cy, 0);
            nir_def *val = arg(scalarXY ? 3 : 2);
            const bool isUint = (c.find(".u.") != std::string::npos);
            const bool isSint = (c.find(".s.") != std::string::npos);
            nir_alu_type srcTy = isUint ? nir_type_uint32 : (isSint ? nir_type_int32 : nir_type_float32);
            if (!val) val = nir_imm_zero(&b, 4, 32);
            if (val->bit_size == 16)
                val = isUint ? nir_u2u32(&b, val) : (isSint ? nir_i2i32(&b, val) : nir_f2f32(&b, val));
            else if (val->bit_size == 8)
                val = isSint ? nir_i2i32(&b, val) : nir_u2u32(&b, val);
            if (val->num_components != 4) {
                nir_def *c0 = nir_channel(&b, val, 0);
                nir_def *c1 = val->num_components > 1 ? nir_channel(&b, val, 1) : c0;
                nir_def *c2 = val->num_components > 2 ? nir_channel(&b, val, 2) : c0;
                nir_def *c3 = val->num_components > 3 ? nir_channel(&b, val, 3) : (isUint || isSint ? nir_imm_int(&b, 0) : nir_imm_float(&b, 1.0f));
                val = nir_vec4(&b, c0, c1, c2, c3);
            }
            nir_def *texDescClean = nir_vector_insert_imm(&b, nir_vector_insert_imm(&b, texDesc, nir_imm_int(&b, 0), 6),
                                                          nir_imm_int(&b, 0), 7);
            nir_def *coord4 = nir_vec4(&b, cx, cy, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_bindless_image_store(&b, texDescClean, coord4, nir_imm_int(&b, 0), val, nir_imm_int(&b, 0),
                                     .image_dim = GLSL_SAMPLER_DIM_2D,
                                     .image_array = false,
                                     .src_type = srcTy);
            return nullptr;
        }
        if (c.rfind("air.get_width_texture_2d", 0) == 0 || c.rfind("air.get_height_texture_2d", 0) == 0) {
            nir_def *texDesc = arg(0);
            if (!texDesc || texDesc->num_components != 8 || texDesc->bit_size != 32) texDesc = loadTextureDesc(0);
            // Extract width/height directly from GFX11 SQ_IMG_RSRC words 1..2 (avoids nir_texop_txs emit_mimg bug & faster!)
            nir_def *w1 = nir_channel(&b, texDesc, 1);
            nir_def *w2 = nir_channel(&b, texDesc, 2);
            if (c.find("height") != std::string::npos) {
                return nir_iadd_imm(&b, nir_iand_imm(&b, nir_ushr_imm(&b, w2, 14), 0xFFFFu), 1);
            } else {
                nir_def *lo = nir_ushr_imm(&b, w1, 30);
                nir_def *hi = nir_ishl_imm(&b, nir_iand_imm(&b, w2, 0x3FFFu), 2);
                return nir_iadd_imm(&b, nir_ior(&b, lo, hi), 1);
            }
        }
        // Inline module-local & MTLLinkedFunctions helper functions (e.g. Liquid Glass *_base & RenderBox custom_fn.MTL_VISIBLE_FN_REF!)
        if (opts.module && inlineDepth < 8u && c.rfind("air.", 0) != 0 && c.rfind("llvm.", 0) != 0) {
            std::string cleanCallee = c;
            const std::string visSuffix = ".MTL_VISIBLE_FN_REF";
            if (cleanCallee.size() > visSuffix.size() &&
                cleanCallee.compare(cleanCallee.size() - visSuffix.size(), visSuffix.size(), visSuffix) == 0) {
                cleanCallee.resize(cleanCallee.size() - visSuffix.size());
            }
            for (const auto &hf : opts.module->functions) {
                if ((hf.name != c && hf.name != cleanCallee) || hf.blocks.empty()) continue;
                AirToNirLowerer sub(b.impl, hf, opts, args);
                sub.argTablePtr = argTablePtr;
                sub.ldsOffset = ldsOffset;
                sub.inliningHelper = true;
                sub.inlineDepth = inlineDepth + 1u;

                for (size_t pi = 0; pi < hf.params.size() && pi < inst.operands.size(); pi++) {
                    const auto &hp = hf.params[pi];
                    const auto &op = inst.operands[pi];
                    if (op.kind == air::AirOperand::Kind::Reg) {
                        auto ait = allocaRefs.find(op.name);
                        if (ait != allocaRefs.end()) {
                            sub.allocaRefs[hp.name] = ait->second;
                            sub.values[hp.name] = nir_imm_int64(&b, 0);
                            continue;
                        }
                        std::vector<nir_def *> sf;
                        if (getStructFields(op.name, sf)) {
                            sub.structValues[hp.name] = sf;
                            if (!sf.empty()) sub.values[hp.name] = sf[0];
                            continue;
                        }
                    }
                    sub.values[hp.name] = evalOperand(op);
                }

                nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
                if (inst.resultType && inst.resultType->kind == air::TypeKind::Struct) {
                    for (const auto &ft : inst.resultType->fields) {
                        const glsl_type *gt = airToGlslType(ft);
                        nir_variable *rv = nir_local_variable_create(b.impl, gt, "phx_inl_s");
                        const uint32_t comps = glsl_get_vector_elements(gt);
                        nir_store_var(&eb, rv, nir_imm_zero(&eb, comps, glsl_get_bit_size(gt)), (1u << comps) - 1u);
                        sub.inlineRetStructVars.push_back(rv);
                    }
                } else if (inst.resultType && inst.resultType->kind != air::TypeKind::Void) {
                    const glsl_type *gt = airToGlslType(inst.resultType);
                    sub.inlineRetVar = nir_local_variable_create(b.impl, gt, "phx_inl_r");
                    const uint32_t comps = glsl_get_vector_elements(gt);
                    nir_store_var(&eb, sub.inlineRetVar, nir_imm_zero(&eb, comps, glsl_get_bit_size(gt)), (1u << comps) - 1u);
                }

                // Set sub's insertion cursor AFTER evaluating all call arguments into `b`,
                // otherwise any instructions emitted by evalOperand()/getStructFields() (e.g.
                // cross-block variable loads) land AFTER the inlined body, breaking SSA dominance!
                sub.b.cursor = b.cursor;
                sub.lowerEntry(hf.blocks[0].label);
                b.cursor = sub.b.cursor;
                spiPsInputEna |= sub.spiPsInputEna;
                ldsOffset = sub.ldsOffset;
                usedDiscard |= sub.usedDiscard;

                if (!sub.inlineRetStructVars.empty()) {
                    std::vector<nir_def *> flds;
                    for (size_t ri = 0; ri < sub.inlineRetStructVars.size(); ri++) {
                        if (ri < sub.inlineRetRawFields.size() && sub.inlineRetRawFields[ri])
                            flds.push_back(sub.inlineRetRawFields[ri]);
                        else
                            flds.push_back(nir_load_var(&b, sub.inlineRetStructVars[ri]));
                    }
                    if (!inst.result.empty()) structValues[inst.result] = flds;
                    return flds.empty() ? nullptr : flds[0];
                }
                if (sub.inlineRetRaw)
                    return sub.inlineRetRaw;
                if (sub.inlineRetVar)
                    return nir_load_var(&b, sub.inlineRetVar);
                return nullptr;
            }
        }
        if (inst.resultType && inst.resultType->kind == air::TypeKind::Void)
            return nullptr;
        if (inst.resultType && inst.resultType->kind == air::TypeKind::Struct) {
            std::vector<nir_def *> flds;
            for (const auto &ft : inst.resultType->fields)
                flds.push_back(nir_imm_zero(&b, nirNumComps(ft), nirBitSize(ft)));
            if (!inst.result.empty()) structValues[inst.result] = flds;
            return flds.empty() ? nullptr : flds[0];
        }
        return nir_imm_zero(&b, nirNumComps(inst.resultType), nirBitSize(inst.resultType));
    }

    bool lowerInst(const air::AirInst &inst) {
        const std::string &op = inst.opcode;
        nir_def *res = nullptr;

        if (op == "add")       res = nir_iadd(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "sub")  res = nir_isub(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "mul")  res = nir_imul(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "udiv") res = nir_udiv(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "sdiv") res = nir_idiv(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "urem") res = nir_umod(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "srem") res = nir_irem(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "and")  res = nir_iand(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "or")   res = nir_ior(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "xor")  res = nir_ixor(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "shl")  res = nir_ishl(&b, evalOperand(inst.operands[0]), nir_u2u32(&b, evalOperand(inst.operands[1])));
        else if (op == "lshr") res = nir_ushr(&b, evalOperand(inst.operands[0]), nir_u2u32(&b, evalOperand(inst.operands[1])));
        else if (op == "ashr") res = nir_ishr(&b, evalOperand(inst.operands[0]), nir_u2u32(&b, evalOperand(inst.operands[1])));
        else if (op == "fadd") res = nir_fadd(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "fsub") res = nir_fsub(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "fmul") res = nir_fmul(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "fdiv") res = nir_fdiv(&b, evalOperand(inst.operands[0]), evalOperand(inst.operands[1]));
        else if (op == "fneg") res = nir_fneg(&b, evalOperand(inst.operands[0]));
        else if (op == "icmp") {
            nir_def *a = evalOperand(inst.operands[0]), *c2 = evalOperand(inst.operands[1]);
            const std::string &p = inst.predicate;
            if (a->bit_size != c2->bit_size) {
                if (a->bit_size == 1) a = nir_b2iN(&b, a, c2->bit_size);
                else if (c2->bit_size == 1) c2 = nir_b2iN(&b, c2, a->bit_size);
                else c2 = nir_u2uN(&b, c2, a->bit_size);
            }
            if (a->bit_size == 1) {
                if (p == "eq") res = nir_inot(&b, nir_ixor(&b, a, c2));
                else if (p == "ne") res = nir_ixor(&b, a, c2);
                else res = nir_ieq(&b, nir_b2i32(&b, a), nir_b2i32(&b, c2));
            } else if (p == "eq") res = nir_ieq(&b, a, c2);
            else if (p == "ne") res = nir_ine(&b, a, c2);
            else if (p == "ult") res = nir_ult(&b, a, c2);
            else if (p == "ule") res = nir_uge(&b, c2, a);
            else if (p == "ugt") res = nir_ult(&b, c2, a);
            else if (p == "uge") res = nir_uge(&b, a, c2);
            else if (p == "slt") res = nir_ilt(&b, a, c2);
            else if (p == "sle") res = nir_ige(&b, c2, a);
            else if (p == "sgt") res = nir_ilt(&b, c2, a);
            else if (p == "sge") res = nir_ige(&b, a, c2);
            else res = nir_imm_false(&b);
        } else if (op == "fcmp") {
            nir_def *a = evalOperand(inst.operands[0]), *c2 = evalOperand(inst.operands[1]);
            const std::string &p = inst.predicate;
            if (p == "oeq" || p == "ueq") res = nir_feq(&b, a, c2);
            else if (p == "one" || p == "une") res = nir_fneu(&b, a, c2);
            else if (p == "olt" || p == "ult") res = nir_flt(&b, a, c2);
            else if (p == "ole" || p == "ule") res = nir_fge(&b, c2, a);
            else if (p == "ogt" || p == "ugt") res = nir_flt(&b, c2, a);
            else if (p == "oge" || p == "uge") res = nir_fge(&b, a, c2);
            else res = nir_imm_false(&b);
        } else if (op == "select") {
            nir_def *cond = evalOperand(inst.operands[0]);
            if (cond->bit_size != 1) cond = nir_ine_imm(&b, cond, 0);
            nir_def *tv = evalOperand(inst.operands[1]);
            nir_def *fv = evalOperand(inst.operands[2]);
            if (tv->num_components != fv->num_components) {
                if (tv->num_components == 8 || tv->num_components == 4)
                    fv = nir_imm_zero(&b, tv->num_components, tv->bit_size);
                else if (fv->num_components == 8 || fv->num_components == 4)
                    tv = nir_imm_zero(&b, fv->num_components, fv->bit_size);
            }
            if (tv->bit_size != fv->bit_size) {
                if (tv->bit_size == 1) fv = nir_ine_imm(&b, fv, 0);
                else if (fv->bit_size == 1) fv = nir_b2iN(&b, fv, tv->bit_size);
                else fv = nir_u2uN(&b, fv, tv->bit_size);
            }
            res = nir_bcsel(&b, cond, tv, fv);
        } else if (op == "zext") {
            nir_def *sv = evalOperand(inst.operands[0]);
            const uint32_t db = nirBitSize(inst.resultType);
            res = (sv->bit_size == 1) ? nir_b2iN(&b, sv, db) : nir_u2uN(&b, sv, db);
        } else if (op == "sext") {
            nir_def *sv = evalOperand(inst.operands[0]);
            const uint32_t db = nirBitSize(inst.resultType);
            res = (sv->bit_size == 1) ? nir_ineg(&b, nir_b2iN(&b, sv, db)) : nir_i2iN(&b, sv, db);
        } else if (op == "trunc") {
            uint32_t db = nirBitSize(inst.resultType);
            nir_def *sv = evalOperand(inst.operands[0]);
            res = (db == 1) ? ((sv->bit_size == 1) ? sv : nir_ine_imm(&b, nir_iand_imm(&b, sv, 1), 0))
                            : ((sv->bit_size == 1) ? nir_b2iN(&b, sv, db) : nir_u2uN(&b, sv, db));
        } else if (op == "sitofp") {
            nir_def *sv = evalOperand(inst.operands[0]);
            if (sv->bit_size == 1) sv = nir_ineg(&b, nir_b2i32(&b, sv));
            res = nir_i2fN(&b, sv, nirBitSize(inst.resultType));
        } else if (op == "uitofp") {
            nir_def *sv = evalOperand(inst.operands[0]);
            if (sv->bit_size == 1) sv = nir_b2i32(&b, sv);
            res = nir_u2fN(&b, sv, nirBitSize(inst.resultType));
        } else if (op == "fptosi") {
            uint32_t db = nirBitSize(inst.resultType);
            nir_def *sv = evalOperand(inst.operands[0]);
            res = (db == 1) ? nir_fneu(&b, sv, nir_imm_floatN_t(&b, 0.0, sv->bit_size)) : nir_f2iN(&b, sv, db);
        } else if (op == "fptoui") {
            uint32_t db = nirBitSize(inst.resultType);
            nir_def *sv = evalOperand(inst.operands[0]);
            res = (db == 1) ? nir_fneu(&b, sv, nir_imm_floatN_t(&b, 0.0, sv->bit_size)) : nir_f2uN(&b, sv, db);
        } else if (op == "fpext" || op == "fptrunc") {
            res = nir_f2fN(&b, evalOperand(inst.operands[0]), nirBitSize(inst.resultType));
        } else if (op == "bitcast") {
            nir_def *src = evalOperand(inst.operands[0]);
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                auto ait = allocaRefs.find(inst.operands[0].name);
                if (ait != allocaRefs.end() && !inst.result.empty())
                    allocaRefs[inst.result] = ait->second;
            }
            uint32_t dstBits = nirBitSize(inst.resultType);
            uint32_t dstComps = nirNumComps(inst.resultType);
            if (src->bit_size == dstBits && src->num_components == dstComps) res = src;
            else if (src->bit_size * src->num_components == dstBits * dstComps && src->bit_size >= 8 && dstBits >= 8)
                res = nir_bitcast_vector(&b, src, dstBits);
            else
                res = nir_imm_zero(&b, dstComps, dstBits);
        } else if (op == "getelementptr") {
            bool isAlloca = false;
            AllocaRef aRef{};
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                auto ait = allocaRefs.find(inst.operands[0].name);
                if (ait != allocaRefs.end()) { isAlloca = true; aRef = ait->second; }
            }
            nir_def *ptr = evalOperand(inst.operands[0]);
            nir_def *dynDelta = nullptr;
            std::shared_ptr<air::AirType> curTy = inst.gepBaseType;
            for (size_t idx = 1; idx < inst.operands.size(); idx++) {
                const air::AirOperand &iop = inst.operands[idx];
                if (idx == 1) {
                    const uint32_t stride = curTy ? curTy->byteSize() : 4u;
                    if (iop.kind == air::AirOperand::Kind::IntConst) {
                        if (iop.intVal != 0) {
                            const uint64_t d = static_cast<uint64_t>(iop.intVal) * stride;
                            ptr = nir_iadd_imm(&b, ptr, d);
                            if (isAlloca) aRef.byteOff += static_cast<uint32_t>(d);
                        }
                    } else if (iop.kind != air::AirOperand::Kind::ZeroInit) {
                        nir_def *idxVal = evalOperand(iop);
                        nir_def *i64 = nir_i2i64(&b, idxVal);
                        ptr = nir_iadd(&b, ptr, nir_imul_imm(&b, i64, stride));
                        if (isAlloca) {
                            nir_def *d32 = nir_imul_imm(&b, nir_i2i32(&b, idxVal), stride);
                            dynDelta = dynDelta ? nir_iadd(&b, dynDelta, d32) : d32;
                        }
                    }
                } else if (curTy && curTy->kind == air::TypeKind::Struct) {
                    const uint32_t fieldIdx = static_cast<uint32_t>(iop.intVal);
                    const uint32_t foff = curTy->fieldOffset(fieldIdx);
                    if (foff) {
                        ptr = nir_iadd_imm(&b, ptr, foff);
                        if (isAlloca) aRef.byteOff += foff;
                    }
                    if (fieldIdx < curTy->fields.size()) curTy = curTy->fields[fieldIdx];
                } else if (curTy && (curTy->kind == air::TypeKind::Array || curTy->kind == air::TypeKind::Vector)) {
                    curTy = curTy->elem;
                    const uint32_t stride = curTy ? curTy->byteSize() : 4u;
                    if (iop.kind == air::AirOperand::Kind::IntConst) {
                        if (iop.intVal != 0) {
                            const uint64_t d = static_cast<uint64_t>(iop.intVal) * stride;
                            ptr = nir_iadd_imm(&b, ptr, d);
                            if (isAlloca) aRef.byteOff += static_cast<uint32_t>(d);
                        }
                    } else if (iop.kind != air::AirOperand::Kind::ZeroInit) {
                        nir_def *idxVal = evalOperand(iop);
                        nir_def *i64 = nir_i2i64(&b, idxVal);
                        ptr = nir_iadd(&b, ptr, nir_imul_imm(&b, i64, stride));
                        if (isAlloca) {
                            nir_def *d32 = nir_imul_imm(&b, nir_i2i32(&b, idxVal), stride);
                            dynDelta = dynDelta ? nir_iadd(&b, dynDelta, d32) : d32;
                        }
                    }
                }
            }
            if (isAlloca && dynDelta) {
                if (aRef.dynOffVar)
                    dynDelta = nir_iadd(&b, nir_load_var(&b, aRef.dynOffVar), dynDelta);
                nir_variable *nv = nir_local_variable_create(b.impl, glsl_uint_type(), "phx_gep_off");
                nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
                nir_store_var(&eb, nv, nir_imm_int(&eb, 0), 1);
                nir_store_var(&b, nv, dynDelta, 1);
                aRef.dynOffVar = nv;
            }
            if (isAlloca && !inst.result.empty())
                allocaRefs[inst.result] = std::move(aRef);
            res = ptr;
        } else if (op == "alloca") {
            uint32_t allocBytes = inst.gepBaseType ? inst.gepBaseType->byteSize() : 64u;
            if (allocBytes < 4u) allocBytes = 4u;
            if (allocBytes > 1024u) allocBytes = 1024u;
            const uint32_t numDwords = (allocBytes + 3u) / 4u;
            AllocaRef aRef;
            aRef.dwords = std::make_shared<std::vector<nir_variable *>>();
            aRef.dwords->reserve(numDwords);
            aRef.byteOff = 0u;
            aRef.dynOffVar = nullptr;
            nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
            nir_def *z0 = nir_imm_int(&eb, 0);
            for (uint32_t di = 0; di < numDwords; di++) {
                nir_variable *dv = nir_local_variable_create(b.impl, glsl_uint_type(), "phx_al");
                nir_store_var(&eb, dv, z0, 1);
                aRef.dwords->push_back(dv);
            }
            if (!inst.result.empty()) allocaRefs[inst.result] = std::move(aRef);
            res = nir_imm_int64(&b, 0);
        } else if (op == "addrspacecast" || op == "freeze") {
            res = evalOperand(inst.operands[0]);
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                auto ait = allocaRefs.find(inst.operands[0].name);
                if (ait != allocaRefs.end() && !inst.result.empty())
                    allocaRefs[inst.result] = ait->second;
            }
        } else if (op == "ptrtoint") {
            res = nir_u2uN(&b, evalOperand(inst.operands[0]), nirBitSize(inst.resultType));
        } else if (op == "inttoptr") {
            res = nir_u2u64(&b, evalOperand(inst.operands[0]));
        } else if (op == "frem") {
            nir_def *a = evalOperand(inst.operands[0]), *c2 = evalOperand(inst.operands[1]);
            res = nir_fsub(&b, a, nir_fmul(&b, c2, nir_ftrunc(&b, nir_fdiv(&b, a, c2))));
        } else if (op == "insertvalue") {
            std::vector<nir_def *> flds;
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                getStructFields(inst.operands[0].name, flds);
            }
            uint32_t idx = inst.indices.empty() ? 0u : inst.indices[0];
            if (flds.size() <= idx) flds.resize(idx + 1, nullptr);
            flds[idx] = evalOperand(inst.operands[1]);
            if (!inst.result.empty()) setStructFields(inst.result, flds);
            return true;
        } else if (op == "extractvalue") {
            uint32_t idx = inst.indices.empty() ? 0u : inst.indices[0];
            std::vector<nir_def *> sf;
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg && getStructFields(inst.operands[0].name, sf) &&
                idx < sf.size() && sf[idx]) {
                res = sf[idx];
            } else {
                res = (idx == 0) ? evalOperand(inst.operands[0]) : nir_imm_zero(&b, nirNumComps(inst.resultType), nirBitSize(inst.resultType));
            }
        } else if (op == "load") {
            if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                auto ait = allocaRefs.find(inst.operands[0].name);
                if (ait != allocaRefs.end() && ait->second.dwords && !ait->second.dwords->empty()) {
                    const AllocaRef &ar = ait->second;
                    const auto &dws = *ar.dwords;
                    const uint32_t numDw = static_cast<uint32_t>(dws.size());
                    const uint32_t comps = nirNumComps(inst.resultType);
                    const uint32_t bits = nirBitSize(inst.resultType);
                    nir_def *byteOff = ar.dynOffVar
                        ? nir_iadd_imm(&b, nir_load_var(&b, ar.dynOffVar), ar.byteOff)
                        : nullptr;
                    auto loadDwAt = [&](nir_def *dynIdx, uint32_t constIdx) -> nir_def * {
                        if (!dynIdx) {
                            const uint32_t ci = constIdx < numDw ? constIdx : (numDw - 1u);
                            return nir_load_var(&b, dws[ci]);
                        }
                        nir_def *cur = nir_load_var(&b, dws[0]);
                        for (uint32_t i = 1; i < numDw; i++)
                            cur = nir_bcsel(&b, nir_ieq_imm(&b, dynIdx, static_cast<int>(i)),
                                            nir_load_var(&b, dws[i]), cur);
                        return cur;
                    };
                    nir_def *dwOff = byteOff ? nir_ushr_imm(&b, byteOff, 2) : nullptr;
                    nir_def *ch[16] = {};
                    const uint32_t n = comps < 16 ? comps : 16;
                    if (bits == 32) {
                        for (uint32_t k = 0; k < n; k++)
                            ch[k] = loadDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k) : nullptr, (ar.byteOff >> 2) + k);
                    } else if (bits == 64) {
                        for (uint32_t k = 0; k < n; k++) {
                            nir_def *lo = loadDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k * 2u) : nullptr, (ar.byteOff >> 2) + k * 2u);
                            nir_def *hi = loadDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k * 2u + 1u) : nullptr, (ar.byteOff >> 2) + k * 2u + 1u);
                            ch[k] = nir_pack_64_2x32_split(&b, lo, hi);
                        }
                    } else if (bits == 16) {
                        for (uint32_t k = 0; k < n; k++) {
                            const uint32_t cbo = ar.byteOff + k * 2u;
                            nir_def *bo = byteOff ? nir_iadd_imm(&b, byteOff, k * 2u) : nullptr;
                            nir_def *dw = loadDwAt(bo ? nir_ushr_imm(&b, bo, 2) : nullptr, cbo >> 2);
                            nir_def *sh = bo ? nir_ishl_imm(&b, nir_iand_imm(&b, bo, 2), 3) : nir_imm_int(&b, (cbo & 2u) * 8u);
                            ch[k] = nir_u2u16(&b, nir_ushr(&b, dw, sh));
                        }
                    } else if (bits == 8) {
                        for (uint32_t k = 0; k < n; k++) {
                            const uint32_t cbo = ar.byteOff + k;
                            nir_def *bo = byteOff ? nir_iadd_imm(&b, byteOff, k) : nullptr;
                            nir_def *dw = loadDwAt(bo ? nir_ushr_imm(&b, bo, 2) : nullptr, cbo >> 2);
                            nir_def *sh = bo ? nir_ishl_imm(&b, nir_iand_imm(&b, bo, 3), 3) : nir_imm_int(&b, (cbo & 3u) * 8u);
                            ch[k] = nir_u2u8(&b, nir_ushr(&b, dw, sh));
                        }
                    } else {
                        for (uint32_t k = 0; k < n; k++)
                            ch[k] = nir_ine_imm(&b, loadDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k) : nullptr, (ar.byteOff >> 2) + k), 0);
                    }
                    res = (n == 1) ? ch[0] : nir_vec(&b, ch, n);
                    if (!inst.result.empty() && res) setReg(inst.result, res);
                    return true;
                }
            }
            nir_def *addr = evalOperand(inst.operands[0]);
            const uint32_t comps = nirNumComps(inst.resultType);
            const uint32_t bits = nirBitSize(inst.resultType);
            const uint32_t align = bits / 8u ? (bits / 8u) : 4u;
            const bool isLds = inst.operands[0].type && inst.operands[0].type->kind == air::TypeKind::Ptr &&
                               inst.operands[0].type->addrSpace == 3u;
            if (isLds)
                res = nir_load_shared(&b, comps, bits, nir_u2u32(&b, addr), .align_mul = align);
            else
                res = nir_build_load_global(&b, comps, bits, addr, .align_mul = align);
        } else if (op == "store") {
            nir_def *val = evalOperand(inst.operands[0]);
            if (inst.operands[1].kind == air::AirOperand::Kind::Reg) {
                auto ait = allocaRefs.find(inst.operands[1].name);
                if (ait != allocaRefs.end() && ait->second.dwords && !ait->second.dwords->empty()) {
                    const AllocaRef &ar = ait->second;
                    const auto &dws = *ar.dwords;
                    const uint32_t numDw = static_cast<uint32_t>(dws.size());
                    nir_def *byteOff = ar.dynOffVar
                        ? nir_iadd_imm(&b, nir_load_var(&b, ar.dynOffVar), ar.byteOff)
                        : nullptr;
                    nir_def *dwOff = byteOff ? nir_ushr_imm(&b, byteOff, 2) : nullptr;
                    auto storeDwAt = [&](nir_def *dynIdx, uint32_t constIdx, nir_def *v32) {
                        if (!dynIdx) {
                            if (constIdx < numDw) nir_store_var(&b, dws[constIdx], v32, 1);
                            return;
                        }
                        for (uint32_t i = 0; i < numDw; i++) {
                            nir_def *oldV = nir_load_var(&b, dws[i]);
                            nir_store_var(&b, dws[i], nir_bcsel(&b, nir_ieq_imm(&b, dynIdx, static_cast<int>(i)), v32, oldV), 1);
                        }
                    };
                    auto loadDwAt = [&](nir_def *dynIdx, uint32_t constIdx) -> nir_def * {
                        if (!dynIdx) return nir_load_var(&b, dws[constIdx < numDw ? constIdx : (numDw - 1u)]);
                        nir_def *cur = nir_load_var(&b, dws[0]);
                        for (uint32_t i = 1; i < numDw; i++)
                            cur = nir_bcsel(&b, nir_ieq_imm(&b, dynIdx, static_cast<int>(i)), nir_load_var(&b, dws[i]), cur);
                        return cur;
                    };
                    if (val->bit_size == 32) {
                        for (uint32_t k = 0; k < val->num_components; k++)
                            storeDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k) : nullptr, (ar.byteOff >> 2) + k, nir_channel(&b, val, k));
                    } else if (val->bit_size == 64) {
                        for (uint32_t k = 0; k < val->num_components; k++) {
                            nir_def *c64 = nir_channel(&b, val, k);
                            storeDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k * 2u) : nullptr, (ar.byteOff >> 2) + k * 2u, nir_unpack_64_2x32_split_x(&b, c64));
                            storeDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k * 2u + 1u) : nullptr, (ar.byteOff >> 2) + k * 2u + 1u, nir_unpack_64_2x32_split_y(&b, c64));
                        }
                    } else if (val->bit_size == 16) {
                        for (uint32_t k = 0; k < val->num_components; k++) {
                            const uint32_t cbo = ar.byteOff + k * 2u;
                            nir_def *bo = byteOff ? nir_iadd_imm(&b, byteOff, k * 2u) : nullptr;
                            nir_def *dIdx = bo ? nir_ushr_imm(&b, bo, 2) : nullptr;
                            nir_def *oldDw = loadDwAt(dIdx, cbo >> 2);
                            nir_def *sh = bo ? nir_ishl_imm(&b, nir_iand_imm(&b, bo, 2), 3) : nir_imm_int(&b, (cbo & 2u) * 8u);
                            nir_def *mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 0xFFFFu), sh));
                            nir_def *nv = nir_ior(&b, nir_iand(&b, oldDw, mask),
                                                  nir_ishl(&b, nir_u2u32(&b, nir_channel(&b, val, k)), sh));
                            storeDwAt(dIdx, cbo >> 2, nv);
                        }
                    } else if (val->bit_size == 8) {
                        for (uint32_t k = 0; k < val->num_components; k++) {
                            const uint32_t cbo = ar.byteOff + k;
                            nir_def *bo = byteOff ? nir_iadd_imm(&b, byteOff, k) : nullptr;
                            nir_def *dIdx = bo ? nir_ushr_imm(&b, bo, 2) : nullptr;
                            nir_def *oldDw = loadDwAt(dIdx, cbo >> 2);
                            nir_def *sh = bo ? nir_ishl_imm(&b, nir_iand_imm(&b, bo, 3), 3) : nir_imm_int(&b, (cbo & 3u) * 8u);
                            nir_def *mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 0xFFu), sh));
                            nir_def *nv = nir_ior(&b, nir_iand(&b, oldDw, mask),
                                                  nir_ishl(&b, nir_u2u32(&b, nir_channel(&b, val, k)), sh));
                            storeDwAt(dIdx, cbo >> 2, nv);
                        }
                    } else {
                        for (uint32_t k = 0; k < val->num_components; k++)
                            storeDwAt(dwOff ? nir_iadd_imm(&b, dwOff, k) : nullptr, (ar.byteOff >> 2) + k, nir_b2i32(&b, nir_channel(&b, val, k)));
                    }
                    return true;
                }
            }
            nir_def *addr = evalOperand(inst.operands[1]);
            const uint32_t align = val->bit_size / 8u ? (val->bit_size / 8u) : 4u;
            const uint32_t wmask = (1u << val->num_components) - 1u;
            const bool isLds = inst.operands[1].type && inst.operands[1].type->kind == air::TypeKind::Ptr &&
                               inst.operands[1].type->addrSpace == 3u;
            if (isLds)
                nir_store_shared(&b, val, nir_u2u32(&b, addr), .write_mask = wmask, .align_mul = align);
            else
                nir_build_store_global(&b, val, addr, .write_mask = wmask, .align_mul = align);
        } else if (op == "extractelement") {
            nir_def *vec = evalOperand(inst.operands[0]);
            const auto &idxOp = inst.operands[1];
            if (idxOp.kind == air::AirOperand::Kind::IntConst || idxOp.kind == air::AirOperand::Kind::ZeroInit) {
                uint32_t lane = (idxOp.kind == air::AirOperand::Kind::ZeroInit) ? 0u : static_cast<uint32_t>(idxOp.intVal);
                if (lane >= vec->num_components) lane = 0;
                res = nir_channel(&b, vec, lane);
            } else {
                nir_def *idx = evalOperand(idxOp);
                if (idx->num_components > 1) idx = nir_channel(&b, idx, 0);
                if (idx->bit_size != 32) idx = nir_u2u32(&b, idx);
                nir_def *cur = nir_channel(&b, vec, 0);
                for (uint32_t i = 1; i < vec->num_components; i++)
                    cur = nir_bcsel(&b, nir_ieq_imm(&b, idx, static_cast<int>(i)), nir_channel(&b, vec, i), cur);
                res = cur;
            }
        } else if (op == "insertelement") {
            nir_def *vec = evalOperand(inst.operands[0]);
            nir_def *val = evalOperand(inst.operands[1]);
            if (val->bit_size != vec->bit_size) val = nir_u2uN(&b, val, vec->bit_size);
            if (val->num_components > 1) val = nir_channel(&b, val, 0);
            const auto &idxOp = inst.operands[2];
            nir_def *c[16] = {};
            uint32_t n = vec->num_components < 16 ? vec->num_components : 16;
            if (idxOp.kind == air::AirOperand::Kind::IntConst || idxOp.kind == air::AirOperand::Kind::ZeroInit) {
                uint32_t lane = (idxOp.kind == air::AirOperand::Kind::ZeroInit) ? 0u : static_cast<uint32_t>(idxOp.intVal);
                for (uint32_t i = 0; i < n; i++)
                    c[i] = (i == lane) ? val : nir_channel(&b, vec, i);
            } else {
                nir_def *idx = evalOperand(idxOp);
                if (idx->num_components > 1) idx = nir_channel(&b, idx, 0);
                if (idx->bit_size != 32) idx = nir_u2u32(&b, idx);
                for (uint32_t i = 0; i < n; i++)
                    c[i] = nir_bcsel(&b, nir_ieq_imm(&b, idx, static_cast<int>(i)), val, nir_channel(&b, vec, i));
            }
            res = nir_vec(&b, c, n);
        } else if (op == "shufflevector") {
            nir_def *v1 = evalOperand(inst.operands[0]);
            nir_def *v2 = evalOperand(inst.operands[1]);
            if (v2->bit_size != v1->bit_size) v2 = nir_u2uN(&b, v2, v1->bit_size);
            nir_def *c[16] = {};
            uint32_t n = static_cast<uint32_t>(inst.shuffleMask.size());
            if (n == 0) n = 1;
            if (n > 16) n = 16;
            for (uint32_t i = 0; i < n; i++) {
                int32_t m = inst.shuffleMask[i];
                if (m < 0) c[i] = nir_imm_zero(&b, 1, v1->bit_size);
                else if (static_cast<uint32_t>(m) < v1->num_components) c[i] = nir_channel(&b, v1, static_cast<uint32_t>(m));
                else if (static_cast<uint32_t>(m) - v1->num_components < v2->num_components)
                    c[i] = nir_channel(&b, v2, static_cast<uint32_t>(m) - v1->num_components);
                else c[i] = nir_imm_zero(&b, 1, v1->bit_size);
            }
            res = (n == 1) ? c[0] : nir_vec(&b, c, n);
        } else if (op == "call") {
            res = lowerCall(inst);
        }

        if (!inst.result.empty()) {
            auto sit = structValues.find(inst.result);
            if (sit != structValues.end() && crossBlockStructVars.count(inst.result))
                setStructFields(inst.result, sit->second);
            if (res) setReg(inst.result, res);
        }
        return true;
    }

    bool getStructFields(const std::string &name, std::vector<nir_def *> &out) {
        auto cs = crossBlockStructVars.find(name);
        if (cs != crossBlockStructVars.end()) {
            out.clear();
            out.reserve(cs->second.size());
            for (nir_variable *v : cs->second)
                out.push_back(v ? nir_load_var(&b, v) : nullptr);
            return true;
        }
        auto sit = structValues.find(name);
        if (sit != structValues.end()) {
            out = sit->second;
            return true;
        }
        return false;
    }

    void setStructFields(const std::string &name, const std::vector<nir_def *> &flds) {
        structValues[name] = flds;
        auto cs = crossBlockStructVars.find(name);
        if (cs != crossBlockStructVars.end() && !nir_block_ends_in_jump(nir_cursor_current_block(b.cursor))) {
            for (size_t fi = 0; fi < cs->second.size() && fi < flds.size(); fi++) {
                if (!cs->second[fi] || !flds[fi]) continue;
                const uint32_t comps = glsl_get_vector_elements(cs->second[fi]->type);
                nir_store_var(&b, cs->second[fi], coerceForVar(flds[fi], cs->second[fi]->type), (1u << comps) - 1u);
            }
        }
    }

    nir_def *loadTexPair(nir_variable *v0, nir_variable *v1) {
        nir_def *lo = nir_load_var(&b, v0);
        nir_def *hi = nir_load_var(&b, v1);
        nir_def *c[8] = {
            nir_channel(&b, lo, 0), nir_channel(&b, lo, 1), nir_channel(&b, lo, 2), nir_channel(&b, lo, 3),
            nir_channel(&b, hi, 0), nir_channel(&b, hi, 1), nir_channel(&b, hi, 2), nir_channel(&b, hi, 3)
        };
        return nir_vec(&b, c, 8);
    }

    void storeTexPair(nir_variable *v0, nir_variable *v1, nir_def *v) {
        nir_def *lo = (v && v->num_components == 8 && v->bit_size == 32)
            ? nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), nir_channel(&b, v, 2), nir_channel(&b, v, 3))
            : nir_imm_zero(&b, 4, 32);
        nir_def *hi = (v && v->num_components == 8 && v->bit_size == 32)
            ? nir_vec4(&b, nir_channel(&b, v, 4), nir_channel(&b, v, 5), nir_channel(&b, v, 6), nir_channel(&b, v, 7))
            : nir_imm_zero(&b, 4, 32);
        nir_store_var(&b, v0, lo, 0xFu);
        nir_store_var(&b, v1, hi, 0xFu);
    }

    void setReg(const std::string &name, nir_def *v) {
        values[name] = v;
        if (v && !nir_block_ends_in_jump(nir_cursor_current_block(b.cursor))) {
            auto tv = crossBlockTexVars.find(name);
            if (tv != crossBlockTexVars.end()) {
                storeTexPair(tv->second.first, tv->second.second, v);
                return;
            }
            auto it = crossBlockVars.find(name);
            if (it != crossBlockVars.end()) {
                const uint32_t comps = glsl_get_vector_elements(it->second->type);
                nir_store_var(&b, it->second, coerceForVar(v, it->second->type), (1u << comps) - 1u);
            }
        }
    }

    // Structured CFG lowerer: exact Dominators + Post-Dominators (ipdom) + Natural Loops + Parallel PHI vars.
    // Guarantees O(V) structured lowering with zero exponential diamond blowup and exact SSA/PHI semantics.
    struct BitSet {
        std::vector<uint64_t> w;
        BitSet() = default;
        explicit BitSet(size_t n, bool fill = false) : w((n + 63) / 64, fill ? ~0ull : 0ull) {
            if (fill && (n & 63)) w.back() = (1ull << (n & 63)) - 1ull;
        }
        bool test(size_t i) const { return (i >> 6) < w.size() && ((w[i >> 6] >> (i & 63)) & 1ull); }
        void set(size_t i) { if ((i >> 6) < w.size()) w[i >> 6] |= (1ull << (i & 63)); }
        bool intersectWith(const BitSet &o) {
            bool changed = false;
            for (size_t i = 0; i < w.size(); i++) {
                uint64_t nv = w[i] & o.w[i];
                if (nv != w[i]) { w[i] = nv; changed = true; }
            }
            return changed;
        }
        uint32_t count() const {
            uint32_t c = 0;
            for (uint64_t x : w) c += static_cast<uint32_t>(__builtin_popcountll(x));
            return c;
        }
    };

    struct PhiSlot {
        const air::AirInst *inst;
        nir_variable *var;
        nir_variable *var2{nullptr}; // Non-null for 8-dword texture descriptor PHIs (lo4 + hi4)
    };

    std::vector<std::string> blkLabels;
    std::vector<const air::AirBlock *> blkPtrs;
    std::unordered_map<std::string, int> blkId;
    std::vector<std::vector<int>> succs, preds;
    std::vector<BitSet> dom, pdom, loopBody;
    std::vector<int> ipdom;
    std::vector<bool> isLoopHdr;
    std::vector<std::vector<int>> loopExits;
    std::vector<std::vector<PhiSlot>> blockPhis;
    std::unordered_map<std::string, nir_variable *> crossBlockVars;
    std::unordered_map<std::string, std::pair<nir_variable *, nir_variable *>> crossBlockTexVars;
    std::unordered_map<std::string, std::vector<nir_variable *>> crossBlockStructVars;
    int numBlks{0};
    int exitId{0};
    uint32_t cfgDepth{0};
    uint32_t blocksLowered{0};

    static const glsl_type *airToGlslType(const std::shared_ptr<air::AirType> &ty) {
        const uint32_t comps = nirNumComps(ty);
        const uint32_t bits = nirBitSize(ty);
        if (ty && (ty->kind == air::TypeKind::Float || (ty->kind == air::TypeKind::Vector && ty->elem && ty->elem->kind == air::TypeKind::Float))) {
            if (bits == 16) return glsl_vector_type(GLSL_TYPE_FLOAT16, comps);
            if (bits == 64) return glsl_vector_type(GLSL_TYPE_DOUBLE, comps);
            return glsl_vector_type(GLSL_TYPE_FLOAT, comps);
        }
        if (bits == 1)  return glsl_vector_type(GLSL_TYPE_BOOL, comps);
        if (bits == 8)  return glsl_vector_type(GLSL_TYPE_UINT8, comps);
        if (bits == 16) return glsl_vector_type(GLSL_TYPE_UINT16, comps);
        if (bits == 64) return glsl_vector_type(GLSL_TYPE_UINT64, comps);
        return glsl_vector_type(GLSL_TYPE_UINT, comps);
    }

    nir_def *coerceForVar(nir_def *v, const glsl_type *ty) {
        const uint32_t dstBits = glsl_get_bit_size(ty);
        const uint32_t dstComps = glsl_get_vector_elements(ty);
        if (!v) return nir_imm_zero(&b, dstComps, dstBits);
        if (v->bit_size != dstBits) {
            if (dstBits == 1) v = nir_ine_imm(&b, v, 0);
            else if (v->bit_size == 1) v = nir_b2iN(&b, v, dstBits);
            else v = nir_u2uN(&b, v, dstBits);
        }
        if (v->num_components != dstComps) {
            if (dstComps == 1) {
                v = nir_channel(&b, v, 0);
            } else {
                nir_def *c[16] = {};
                const uint32_t n = dstComps < 16 ? dstComps : 16;
                for (uint32_t k = 0; k < n; k++)
                    c[k] = (k < v->num_components) ? nir_channel(&b, v, k) : nir_imm_zero(&b, 1, dstBits);
                v = nir_vec(&b, c, n);
            }
        }
        return v;
    }

    void buildCfg(const std::string &entryLabel) {
        blkLabels.clear(); blkPtrs.clear(); blkId.clear();
        auto addBlk = [&](const std::string &lbl) -> int {
            auto it = blkId.find(lbl);
            if (it != blkId.end()) return it->second;
            auto bit = blockMap.find(lbl);
            if (bit == blockMap.end()) return -1;
            int id = static_cast<int>(blkLabels.size());
            blkId[lbl] = id;
            blkLabels.push_back(lbl);
            blkPtrs.push_back(bit->second);
            return id;
        };
        if (addBlk(entryLabel) < 0) return;
        for (size_t qi = 0; qi < blkPtrs.size(); qi++) {
            const air::AirBlock &blk = *blkPtrs[qi];
            for (const auto &inst : blk.insts) {
                if (inst.opcode == "br") {
                    if (!inst.trueLabel.empty()) addBlk(inst.trueLabel);
                    if (!inst.falseLabel.empty()) addBlk(inst.falseLabel);
                    break;
                }
                if (inst.opcode == "switch") {
                    if (!inst.trueLabel.empty()) addBlk(inst.trueLabel);
                    for (const auto &sc : inst.switchCases)
                        if (!sc.label.empty()) addBlk(sc.label);
                    break;
                }
                if (inst.opcode == "ret" || inst.opcode == "unreachable") break;
            }
        }
        numBlks = static_cast<int>(blkPtrs.size());
        exitId = numBlks;
        succs.assign(numBlks + 1, {});
        preds.assign(numBlks + 1, {});
        auto addEdge = [&](int u, int v) {
            if (v < 0) v = exitId;
            for (int x : succs[u]) if (x == v) return;
            succs[u].push_back(v);
            preds[v].push_back(u);
        };
        for (int u = 0; u < numBlks; u++) {
            bool hasTerm = false;
            for (const auto &inst : blkPtrs[u]->insts) {
                if (inst.opcode == "br") {
                    hasTerm = true;
                    if (inst.operands.empty()) {
                        addEdge(u, blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : exitId);
                    } else {
                        addEdge(u, blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : exitId);
                        addEdge(u, blkId.count(inst.falseLabel) ? blkId[inst.falseLabel] : exitId);
                    }
                    break;
                }
                if (inst.opcode == "switch") {
                    hasTerm = true;
                    addEdge(u, blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : exitId);
                    for (const auto &sc : inst.switchCases)
                        addEdge(u, blkId.count(sc.label) ? blkId[sc.label] : exitId);
                    break;
                }
                if (inst.opcode == "ret" || inst.opcode == "unreachable") {
                    hasTerm = true;
                    addEdge(u, exitId);
                    break;
                }
            }
            if (!hasTerm) addEdge(u, exitId);
        }

        // 1. Exact Dominators over [0..numBlks-1]
        dom.assign(numBlks, BitSet(numBlks, true));
        dom[0] = BitSet(numBlks, false);
        dom[0].set(0);
        for (bool changed = true; changed; ) {
            changed = false;
            for (int u = 1; u < numBlks; u++) {
                if (preds[u].empty()) continue;
                BitSet nd(numBlks, true);
                for (int p : preds[u]) nd.intersectWith(dom[p]);
                nd.set(u);
                if (nd.w != dom[u].w) { dom[u] = std::move(nd); changed = true; }
            }
        }

        // 2. Natural Loops (h dominates latching pred p)
        isLoopHdr.assign(numBlks, false);
        loopBody.assign(numBlks, BitSet(numBlks, false));
        loopExits.assign(numBlks, {});
        for (int h = 0; h < numBlks; h++) {
            std::vector<int> latches;
            for (int p : preds[h]) {
                if (p < numBlks && dom[p].test(h)) latches.push_back(p);
            }
            if (latches.empty()) continue;
            isLoopHdr[h] = true;
            loopBody[h].set(h);
            std::vector<int> stk;
            for (int p : latches) {
                if (!loopBody[h].test(p)) { loopBody[h].set(p); stk.push_back(p); }
            }
            while (!stk.empty()) {
                int x = stk.back(); stk.pop_back();
                for (int p : preds[x]) {
                    if (p < numBlks && !loopBody[h].test(p)) { loopBody[h].set(p); stk.push_back(p); }
                }
            }
            for (int u = 0; u < numBlks; u++) {
                if (!loopBody[h].test(u)) continue;
                for (int s : succs[u]) {
                    if (s < numBlks && !loopBody[h].test(s)) {
                        bool dup = false;
                        for (int ex : loopExits[h]) if (ex == s) { dup = true; break; }
                        if (!dup) loopExits[h].push_back(s);
                    }
                }
            }
        }

        // 3. Exact Post-Dominators over [0..exitId] (exclude unreachable blocks from pdom edges so
        //    switch default:unreachable does not destroy reconvergence merge points!)
        std::vector<bool> isUnreach(numBlks, false);
        for (int u = 0; u < numBlks; u++) {
            for (const auto &inst : blkPtrs[u]->insts) {
                if (inst.opcode == "unreachable") { isUnreach[u] = true; break; }
            }
        }
        std::vector<std::vector<int>> pSuccs(numBlks + 1);
        for (int u = 0; u < numBlks; u++) {
            for (int s : succs[u]) {
                if (s < numBlks && isUnreach[s]) continue;
                pSuccs[u].push_back(s);
            }
            if (pSuccs[u].empty()) pSuccs[u].push_back(exitId);
        }
        for (int h = 0; h < numBlks; h++) {
            if (isLoopHdr[h] && loopExits[h].empty()) pSuccs[h].push_back(exitId);
        }
        pdom.assign(numBlks + 1, BitSet(numBlks + 1, true));
        pdom[exitId] = BitSet(numBlks + 1, false);
        pdom[exitId].set(exitId);
        for (bool changed = true; changed; ) {
            changed = false;
            for (int u = numBlks - 1; u >= 0; u--) {
                if (pSuccs[u].empty()) continue;
                BitSet np(numBlks + 1, true);
                for (int s : pSuccs[u]) np.intersectWith(pdom[s]);
                np.set(u);
                if (np.w != pdom[u].w) { pdom[u] = std::move(np); changed = true; }
            }
        }
        ipdom.assign(numBlks, exitId);
        for (int u = 0; u < numBlks; u++) {
            const uint32_t targetCnt = pdom[u].count() > 0 ? (pdom[u].count() - 1u) : 0u;
            for (int m = 0; m <= numBlks; m++) {
                if (m != u && pdom[u].test(m) && pdom[m].count() == targetCnt) {
                    ipdom[u] = m;
                    break;
                }
            }
        }

        // 4. Pre-allocate NIR local variables for every PHI in every reachable block (zero-initialized at entry)
        blockPhis.assign(numBlks, {});
        crossBlockVars.clear();
        crossBlockTexVars.clear();
        crossBlockStructVars.clear();
        nir_builder eb = nir_builder_at(nir_before_impl(b.impl));

        // Identify texture (vec8) & sampler (vec4) descriptor SSA registers (including across phi/select/cast)
        std::unordered_set<std::string> texRegs, sampRegs;
        for (const auto &p : fn.params) {
            if (p.semantic == air::ParamSemantic::Texture) texRegs.insert(p.name);
            else if (p.semantic == air::ParamSemantic::Sampler) sampRegs.insert(p.name);
            else if (values.count(p.name) && values[p.name]) {
                if (values[p.name]->num_components == 8 && values[p.name]->bit_size == 32) texRegs.insert(p.name);
                else if (values[p.name]->num_components == 4 && values[p.name]->bit_size == 32 &&
                         p.type && p.type->kind == air::TypeKind::Ptr) sampRegs.insert(p.name);
            }
        }
        for (int u = 0; u < numBlks; u++) {
            for (const auto &inst : blkPtrs[u]->insts) {
                if (inst.result.empty()) continue;
                if (inst.opcode == "call") {
                    if (inst.callee.rfind("air.get_null_texture_", 0) == 0) texRegs.insert(inst.result);
                    else if (inst.callee.rfind("air.get_read_sampler", 0) == 0) sampRegs.insert(inst.result);
                }
            }
        }
        for (bool changed = true; changed; ) {
            changed = false;
            for (int u = 0; u < numBlks; u++) {
                for (const auto &inst : blkPtrs[u]->insts) {
                    if (inst.result.empty()) continue;
                    bool isTex = false, isSamp = false;
                    if (inst.opcode == "phi") {
                        for (const auto &inc : inst.phiIncomings) {
                            if (inc.val.kind == air::AirOperand::Kind::Reg) {
                                if (texRegs.count(inc.val.name)) isTex = true;
                                if (sampRegs.count(inc.val.name)) isSamp = true;
                            }
                        }
                    } else if (inst.opcode == "select" && inst.operands.size() >= 3) {
                        for (size_t k = 1; k <= 2; k++) {
                            if (inst.operands[k].kind == air::AirOperand::Kind::Reg) {
                                if (texRegs.count(inst.operands[k].name)) isTex = true;
                                if (sampRegs.count(inst.operands[k].name)) isSamp = true;
                            }
                        }
                    } else if ((inst.opcode == "bitcast" || inst.opcode == "addrspacecast" || inst.opcode == "freeze") &&
                               !inst.operands.empty() && inst.operands[0].kind == air::AirOperand::Kind::Reg) {
                        if (texRegs.count(inst.operands[0].name)) isTex = true;
                        if (sampRegs.count(inst.operands[0].name)) isSamp = true;
                    }
                    if (isTex && texRegs.insert(inst.result).second) changed = true;
                    if (isSamp && sampRegs.insert(inst.result).second) changed = true;
                }
            }
        }

        std::unordered_map<std::string, int> defBlk;
        std::unordered_map<std::string, std::shared_ptr<air::AirType>> defTy;
        std::unordered_set<std::string> ptrOrAggDef;
        for (int u = 0; u < numBlks; u++) {
            for (const auto &inst : blkPtrs[u]->insts) {
                if (!inst.result.empty()) {
                    defBlk[inst.result] = u;
                    defTy[inst.result] = inst.resultType;
                    if (inst.opcode == "alloca" ||
                        (inst.opcode == "call" && inst.callee.rfind("air.get_read_sampler", 0) == 0) ||
                        (inst.opcode == "call" && inst.callee.rfind("air.get_null_texture_", 0) == 0) ||
                        (inst.resultType && (inst.resultType->kind == air::TypeKind::Struct ||
                                             inst.resultType->kind == air::TypeKind::Array))) {
                        ptrOrAggDef.insert(inst.result);
                    }
                }
                if (inst.opcode == "phi") {
                    if (texRegs.count(inst.result)) {
                        const glsl_type *u4 = glsl_vector_type(GLSL_TYPE_UINT, 4);
                        nir_variable *v0 = nir_local_variable_create(b.impl, u4, "phx_tex_phi0");
                        nir_variable *v1 = nir_local_variable_create(b.impl, u4, "phx_tex_phi1");
                        nir_store_var(&eb, v0, nir_imm_zero(&eb, 4, 32), 0xFu);
                        nir_store_var(&eb, v1, nir_imm_zero(&eb, 4, 32), 0xFu);
                        blockPhis[u].push_back({ &inst, v0, v1 });
                    } else if (sampRegs.count(inst.result)) {
                        const glsl_type *u4 = glsl_vector_type(GLSL_TYPE_UINT, 4);
                        nir_variable *v = nir_local_variable_create(b.impl, u4, "phx_samp_phi");
                        nir_store_var(&eb, v, nir_imm_zero(&eb, 4, 32), 0xFu);
                        blockPhis[u].push_back({ &inst, v, nullptr });
                    } else {
                        const glsl_type *gt = airToGlslType(inst.resultType);
                        nir_variable *v = nir_local_variable_create(b.impl, gt, inst.result.c_str());
                        const uint32_t comps = glsl_get_vector_elements(gt);
                        nir_store_var(&eb, v, nir_imm_zero(&eb, comps, glsl_get_bit_size(gt)), (1u << comps) - 1u);
                        blockPhis[u].push_back({ &inst, v, nullptr });
                    }
                }
            }
        }
        // 5. Promote cross-block scalar/vector/bool/ptr/tex/samp SSA values to nir_variables.
        //    When using flat RPO lowering (numBlks > 64) and b0 has back-edges, promote b0 defs too.
        const bool useFlatRpo = (numBlks > 64) && !preds[0].empty();
        auto markUse = [&](const air::AirOperand &op, int useBlk) {
            if (op.kind != air::AirOperand::Kind::Reg) return;
            auto dit = defBlk.find(op.name);
            if (dit == defBlk.end() || (!useFlatRpo && dit->second <= 0) || dit->second == useBlk) return;
            if (texRegs.count(op.name)) {
                if (crossBlockTexVars.count(op.name)) return;
                const glsl_type *u4 = glsl_vector_type(GLSL_TYPE_UINT, 4);
                nir_variable *v0 = nir_local_variable_create(b.impl, u4, "phx_xbt0");
                nir_variable *v1 = nir_local_variable_create(b.impl, u4, "phx_xbt1");
                nir_store_var(&eb, v0, nir_imm_zero(&eb, 4, 32), 0xFu);
                nir_store_var(&eb, v1, nir_imm_zero(&eb, 4, 32), 0xFu);
                crossBlockTexVars[op.name] = { v0, v1 };
                return;
            }
            if (sampRegs.count(op.name)) {
                if (crossBlockVars.count(op.name) || ptrOrAggDef.count(op.name)) return;
                const glsl_type *u4 = glsl_vector_type(GLSL_TYPE_UINT, 4);
                nir_variable *v = nir_local_variable_create(b.impl, u4, "phx_xbsamp");
                nir_store_var(&eb, v, nir_imm_zero(&eb, 4, 32), 0xFu);
                crossBlockVars[op.name] = v;
                return;
            }
            auto ty = defTy[op.name];
            if (!ty) return;
            if (ty->kind == air::TypeKind::Struct && !ty->fields.empty()) {
                if (crossBlockStructVars.count(op.name)) return;
                std::vector<nir_variable *> fvars;
                for (const auto &ft : ty->fields) {
                    if (nirNumComps(ft) > 4) { fvars.push_back(nullptr); continue; }
                    const glsl_type *gt = airToGlslType(ft);
                    nir_variable *v = nir_local_variable_create(b.impl, gt, "phx_xbs");
                    const uint32_t comps = glsl_get_vector_elements(gt);
                    nir_store_var(&eb, v, nir_imm_zero(&eb, comps, glsl_get_bit_size(gt)), (1u << comps) - 1u);
                    fvars.push_back(v);
                }
                crossBlockStructVars[op.name] = std::move(fvars);
                return;
            }
            if (crossBlockVars.count(op.name) || ptrOrAggDef.count(op.name)) return;
            if (nirNumComps(ty) > 4) return;
            const glsl_type *gt = airToGlslType(ty);
            nir_variable *v = nir_local_variable_create(b.impl, gt, "phx_xb");
            const uint32_t comps = glsl_get_vector_elements(gt);
            nir_store_var(&eb, v, nir_imm_zero(&eb, comps, glsl_get_bit_size(gt)), (1u << comps) - 1u);
            crossBlockVars[op.name] = v;
        };
        for (int u = 0; u < numBlks; u++) {
            for (const auto &inst : blkPtrs[u]->insts) {
                for (const auto &op : inst.operands) markUse(op, u);
                for (const auto &inc : inst.phiIncomings) {
                    int predU = blkId.count(inc.label) ? blkId[inc.label] : u;
                    markUse(inc.val, predU);
                }
            }
        }
    }

    void emitPhiCopies(int predId, int targetId) {
        if (predId < 0 || predId >= numBlks || targetId < 0 || targetId >= numBlks) return;
        const auto &phis = blockPhis[targetId];
        if (phis.empty()) return;
        const std::string &predLbl = blkLabels[predId];
        // Parallel copy: evaluate ALL incoming values before storing any PHI variable
        struct PhiCopy { nir_variable *v0; nir_variable *v1; nir_def *val; };
        std::vector<PhiCopy> copies;
        copies.reserve(phis.size());
        for (const auto &ps : phis) {
            for (const auto &inc : ps.inst->phiIncomings) {
                if (inc.label == predLbl) {
                    nir_def *ev = evalOperand(inc.val);
                    copies.push_back({ ps.var, ps.var2, ps.var2 ? ev : coerceForVar(ev, ps.var->type) });
                    break;
                }
            }
        }
        for (const auto &cp : copies) {
            if (cp.v1) {
                storeTexPair(cp.v0, cp.v1, cp.val);
            } else {
                const uint32_t comps = glsl_get_vector_elements(cp.v0->type);
                nir_store_var(&b, cp.v0, cp.val, (1u << comps) - 1u);
            }
        }
    }

    void loadBlockPhis(int u) {
        if (u < 0 || u >= numBlks) return;
        for (const auto &ps : blockPhis[u])
            setReg(ps.inst->result, ps.var2 ? loadTexPair(ps.var, ps.var2) : nir_load_var(&b, ps.var));
    }

    void storeStageSlot(uint8_t slot, nir_def *v) {
        if (!v) return;
        const uint32_t comps = v->num_components < 4 ? v->num_components : 4;
        nir_variable *&var = outVars[slot];
        if (!var) {
            var = nir_local_variable_create(b.impl, glsl_vector_type(GLSL_TYPE_FLOAT, comps), "phx_out");
            outComps[slot] = comps;
            nir_builder eb = nir_builder_at(nir_before_impl(b.impl));
            nir_store_var(&eb, var, nir_imm_zero(&eb, comps, 32), (1u << comps) - 1u);
        }
        if (v->num_components != outComps[slot]) {
            nir_def *c[4] = {};
            for (uint32_t k = 0; k < outComps[slot]; k++)
                c[k] = (k < v->num_components) ? nir_channel(&b, v, k) : nir_imm_float(&b, 0.0f);
            v = (outComps[slot] == 1) ? c[0] : nir_vec(&b, c, outComps[slot]);
        }
        nir_store_var(&b, var, v, (1u << outComps[slot]) - 1u);
        b.shader->info.outputs_written |= BITFIELD64_BIT(slot);
    }

    void emitFinalOutputs() {
        b.cursor = nir_after_impl(b.impl);
        for (const auto &kv : outVars) {
            const uint8_t slot = kv.first;
            nir_def *v = nir_load_var(&b, kv.second);
            nir_store_output(&b, v, nir_imm_int(&b, 0),
                             .write_mask = (1u << v->num_components) - 1u,
                             .src_type = nir_type_float32,
                             .io_semantics = { .location = slot, .num_slots = 1 });
        }
    }

    void emitStageReturn(const air::AirInst &inst) {
        if (inst.operands.empty()) return;
        std::vector<nir_def *> flds;
        if (inst.operands[0].kind == air::AirOperand::Kind::Reg) {
            if (!getStructFields(inst.operands[0].name, flds))
                flds.push_back(evalOperand(inst.operands[0]));
        } else {
            flds.push_back(evalOperand(inst.operands[0]));
        }

        if (inliningHelper) {
            if (!inlineRetStructVars.empty()) {
                if (inlineRetRawFields.size() < inlineRetStructVars.size())
                    inlineRetRawFields.resize(inlineRetStructVars.size(), nullptr);
                for (size_t i = 0; i < inlineRetStructVars.size() && i < flds.size(); i++) {
                    if (!flds[i]) continue;
                    nir_variable *rv = inlineRetStructVars[i];
                    const uint32_t rvComps = glsl_get_vector_elements(rv->type);
                    const uint32_t rvBits = glsl_get_bit_size(rv->type);
                    // Preserve 8x32 SQ_IMG_RSRC texture descriptors & 4x32 SQ_IMG_SAMP sampler descriptors
                    // returned inside helper structs (e.g. CoreImage airstitcher._ci_sampler_builder!).
                    if ((flds[i]->num_components == 8 && flds[i]->bit_size == 32) ||
                        (flds[i]->num_components == 4 && flds[i]->bit_size == 32 && rvComps == 1 && rvBits == 64)) {
                        inlineRetRawFields[i] = flds[i];
                        continue;
                    }
                    nir_store_var(&b, rv, coerceForVar(flds[i], rv->type), (1u << rvComps) - 1u);
                }
            } else if (inlineRetVar && !flds.empty() && flds[0]) {
                const uint32_t rvComps = glsl_get_vector_elements(inlineRetVar->type);
                const uint32_t rvBits = glsl_get_bit_size(inlineRetVar->type);
                if ((flds[0]->num_components == 8 && flds[0]->bit_size == 32) ||
                    (flds[0]->num_components == 4 && flds[0]->bit_size == 32 && rvComps == 1 && rvBits == 64)) {
                    inlineRetRaw = flds[0];
                } else {
                    nir_store_var(&b, inlineRetVar, coerceForVar(flds[0], inlineRetVar->type), (1u << rvComps) - 1u);
                }
            }
            return;
        }

        if (fn.stage == air::Stage::Vertex) {
            uint32_t nextLoc = 0;
            for (size_t i = 0; i < flds.size(); i++) {
                nir_def *v = flds[i];
                if (!v) continue;
                air::OutputSemantic sem = (i < fn.outputs.size()) ? fn.outputs[i].semantic :
                                          (i == 0 ? air::OutputSemantic::Position : air::OutputSemantic::VertexOutput);
                uint32_t loc = (i < fn.outputs.size()) ? fn.outputs[i].locationIndex : nextLoc++;
                uint8_t slot = VARYING_SLOT_POS;
                if (sem == air::OutputSemantic::Position) {
                    slot = VARYING_SLOT_POS;
                    if (v->bit_size != 32) v = nir_f2f32(&b, v);
                    if (v->num_components < 4) {
                        nir_def *c[4] = {
                            nir_channel(&b, v, 0),
                            v->num_components > 1 ? nir_channel(&b, v, 1) : nir_imm_float(&b, 0.0f),
                            v->num_components > 2 ? nir_channel(&b, v, 2) : nir_imm_float(&b, 0.0f),
                            nir_imm_float(&b, 1.0f)
                        };
                        v = nir_vec4(&b, c[0], c[1], c[2], c[3]);
                    }
                } else if (sem == air::OutputSemantic::PointSize) {
                    slot = VARYING_SLOT_PSIZ;
                    if (v->bit_size != 32) v = nir_f2f32(&b, v);
                } else {
                    slot = static_cast<uint8_t>(VARYING_SLOT_VAR0 + loc);
                    if (loc + 1 > numParamExports) numParamExports = loc + 1;
                    if (v->bit_size != 32) v = nir_f2f32(&b, v);
                }
                storeStageSlot(slot, v);
            }
        } else if (fn.stage == air::Stage::Fragment) {
            for (size_t i = 0; i < flds.size(); i++) {
                nir_def *v = flds[i];
                if (!v) continue;
                air::OutputSemantic sem = (i < fn.outputs.size()) ? fn.outputs[i].semantic : air::OutputSemantic::RenderTarget;
                uint32_t rt = (i < fn.outputs.size()) ? fn.outputs[i].locationIndex : static_cast<uint32_t>(i);
                uint8_t slot = (sem == air::OutputSemantic::Depth) ? FRAG_RESULT_DEPTH : static_cast<uint8_t>(FRAG_RESULT_DATA0 + rt);
                if (v->bit_size != 32) v = nir_f2f32(&b, v);
                if (slot != FRAG_RESULT_DEPTH && v->num_components < 4) {
                    nir_def *c[4] = {
                        nir_channel(&b, v, 0),
                        v->num_components > 1 ? nir_channel(&b, v, 1) : nir_imm_float(&b, 0.0f),
                        v->num_components > 2 ? nir_channel(&b, v, 2) : nir_imm_float(&b, 0.0f),
                        nir_imm_float(&b, 1.0f)
                    };
                    v = nir_vec4(&b, c[0], c[1], c[2], c[3]);
                }
                storeStageSlot(slot, v);
            }
        }
    }

    void emitLoopBreakTo(int targetId, const std::vector<int> *activeExits, nir_variable *exitSel) {
        if (exitSel && activeExits) {
            int k = -1;
            for (size_t i = 0; i < activeExits->size(); i++) {
                if ((*activeExits)[i] == targetId) { k = static_cast<int>(i); break; }
            }
            nir_store_var(&b, exitSel, nir_imm_int(&b, k), 1);
        }
        if (!nir_block_ends_in_jump(nir_cursor_current_block(b.cursor)))
            nir_jump(&b, nir_jump_break);
    }

    bool lowerBlockBody(int cur, int stopId, int activeLoopHdr,
                        const BitSet *activeLoopBody,
                        const std::vector<int> *activeLoopExits,
                        nir_variable *activeExitSel,
                        int &nextOut) {
        nextOut = -1;
        loadBlockPhis(cur);
        const air::AirBlock &blk = *blkPtrs[cur];
        for (const auto &inst : blk.insts) {
            if (inst.opcode == "phi") continue;
            if (inst.opcode == "ret") {
                emitStageReturn(inst);
                if (activeLoopHdr >= 0) {
                    if (activeExitSel) nir_store_var(&b, activeExitSel, nir_imm_int(&b, -1), 1);
                    if (!nir_block_ends_in_jump(nir_cursor_current_block(b.cursor)))
                        nir_jump(&b, nir_jump_break);
                }
                return true;
            }
            if (inst.opcode == "unreachable") {
                if (activeLoopHdr >= 0) {
                    if (activeExitSel) nir_store_var(&b, activeExitSel, nir_imm_int(&b, -1), 1);
                    if (!nir_block_ends_in_jump(nir_cursor_current_block(b.cursor)))
                        nir_jump(&b, nir_jump_break);
                }
                return true;
            }
            if (inst.opcode == "switch") {
                int defId = blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : -1;
                if (inst.switchCases.empty() || inst.operands.empty()) {
                    if (defId >= 0) {
                        emitPhiCopies(cur, defId);
                        nextOut = defId;
                    }
                    return true;
                }
                nir_def *cond = evalOperand(inst.operands[0]);
                if (cond->num_components > 1) cond = nir_channel(&b, cond, 0);
                if (cond->bit_size == 1) cond = nir_b2i32(&b, cond);
                // Group cases sharing the same target block to keep NIR compact
                struct SwitchArm { int targetId; std::vector<int64_t> vals; };
                std::vector<SwitchArm> arms;
                for (const auto &sc : inst.switchCases) {
                    int tid = blkId.count(sc.label) ? blkId[sc.label] : -1;
                    if (tid < 0 || tid == defId) continue;
                    bool merged = false;
                    for (auto &a : arms) {
                        if (a.targetId == tid) { a.vals.push_back(sc.val); merged = true; break; }
                    }
                    if (!merged) arms.push_back({ tid, { sc.val } });
                }
                auto findBestMerge = [&](const std::vector<int> &targets) -> int {
                    int m = ipdom[cur];
                    if (m >= 0 && m < numBlks && m != cur && m != stopId && m != activeLoopHdr &&
                        (!activeLoopBody || activeLoopBody->test(m)))
                        return m;
                    // Fallback: intersect pdom of targets that don't immediately exit, picking the closest post-dominator
                    BitSet common(numBlks + 1, true);
                    int used = 0;
                    for (int tid : targets) {
                        if (tid < 0 || tid >= numBlks || tid == stopId || tid == activeLoopHdr) continue;
                        if (pdom[tid].count() <= 2u) continue; // immediate ret/unreachable block
                        common.intersectWith(pdom[tid]);
                        used++;
                    }
                    if (used < 2) return -1;
                    int bestM = -1;
                    uint32_t bestCnt = 0;
                    for (int cand = 0; cand < numBlks; cand++) {
                        if (cand == cur || cand == stopId || cand == activeLoopHdr) continue;
                        if (!common.test(cand)) continue;
                        if (activeLoopBody && !activeLoopBody->test(cand)) continue;
                        uint32_t cnt = pdom[cand].count();
                        if (cnt > bestCnt) { bestCnt = cnt; bestM = cand; }
                    }
                    return bestM;
                };
                std::vector<int> swTargets;
                for (const auto &a : arms) swTargets.push_back(a.targetId);
                if (defId >= 0) swTargets.push_back(defId);
                int m = findBestMerge(swTargets);
                const bool hasLocalMerge = (m >= 0);
                const int armStop = hasLocalMerge ? m : stopId;
                // Flat O(1)-depth dispatch (avoids deep nested if/else stack overflow in ACO!)
                nir_variable *swTaken = nir_local_variable_create(b.impl, glsl_bool_type(), "phx_sw");
                nir_store_var(&b, swTaken, nir_imm_false(&b), 1);
                for (const auto &a : arms) {
                    nir_def *match = nir_ieq(&b, cond, nir_imm_intN_t(&b, a.vals[0], cond->bit_size));
                    for (size_t vi = 1; vi < a.vals.size(); vi++)
                        match = nir_ior(&b, match, nir_ieq(&b, cond, nir_imm_intN_t(&b, a.vals[vi], cond->bit_size)));
                    nir_def *runArm = nir_iand(&b, nir_inot(&b, nir_load_var(&b, swTaken)), match);
                    nir_push_if(&b, runArm);
                    nir_store_var(&b, swTaken, nir_imm_true(&b), 1);
                    emitPhiCopies(cur, a.targetId);
                    if (a.targetId != armStop) {
                        if (!lowerRegion(a.targetId, armStop, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel))
                            return false;
                    }
                    nir_pop_if(&b, nullptr);
                }
                if (defId >= 0) {
                    nir_push_if(&b, nir_inot(&b, nir_load_var(&b, swTaken)));
                    emitPhiCopies(cur, defId);
                    if (defId != armStop) {
                        if (!lowerRegion(defId, armStop, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel))
                            return false;
                    }
                    nir_pop_if(&b, nullptr);
                }
                if (hasLocalMerge) nextOut = m;
                return true;
            }
            if (inst.opcode == "br") {
                if (inst.operands.empty()) {
                    auto it = blkId.find(inst.trueLabel);
                    if (it != blkId.end()) {
                        emitPhiCopies(cur, it->second);
                        nextOut = it->second;
                    }
                    return true;
                }
                nir_def *cond = evalOperand(inst.operands[0]);
                if (cond->num_components > 1) cond = nir_channel(&b, cond, 0);
                if (cond->bit_size != 1) cond = nir_ine_imm(&b, cond, 0);
                int tId = blkId.count(inst.trueLabel)  ? blkId[inst.trueLabel]  : -1;
                int fId = blkId.count(inst.falseLabel) ? blkId[inst.falseLabel] : -1;

                // Flat loop-exit check: if one arm exits the active loop and the other stays inside,
                // emit a flat `if (exitCond) { break; }` and continue linearly with the in-loop arm!
                if (activeLoopBody) {
                    const bool tIn = (tId >= 0 && tId < numBlks && activeLoopBody->test(tId));
                    const bool fIn = (fId >= 0 && fId < numBlks && activeLoopBody->test(fId));
                    if (!tIn && fIn) {
                        nir_push_if(&b, cond);
                        if (tId >= 0) emitPhiCopies(cur, tId);
                        emitLoopBreakTo(tId, activeLoopExits, activeExitSel);
                        nir_pop_if(&b, nullptr);
                        emitPhiCopies(cur, fId);
                        nextOut = fId;
                        return true;
                    }
                    if (!fIn && tIn) {
                        nir_push_if(&b, nir_inot(&b, cond));
                        if (fId >= 0) emitPhiCopies(cur, fId);
                        emitLoopBreakTo(fId, activeLoopExits, activeExitSel);
                        nir_pop_if(&b, nullptr);
                        emitPhiCopies(cur, tId);
                        nextOut = tId;
                        return true;
                    }
                }

                // Exact ipdom reconvergence point inside the current region (eliminates 2^N diamond blowup!)
                auto findBestMerge = [&](const std::vector<int> &targets) -> int {
                    int m = ipdom[cur];
                    if (m >= 0 && m < numBlks && m != cur && m != stopId && m != activeLoopHdr &&
                        (!activeLoopBody || activeLoopBody->test(m)))
                        return m;
                    // Fallback: intersect pdom of targets that don't immediately exit, picking the closest post-dominator
                    BitSet common(numBlks + 1, true);
                    int used = 0;
                    for (int tid : targets) {
                        if (tid < 0 || tid >= numBlks || tid == stopId || tid == activeLoopHdr) continue;
                        if (pdom[tid].count() <= 2u) continue; // immediate ret/unreachable block
                        common.intersectWith(pdom[tid]);
                        used++;
                    }
                    if (used < 2) return -1;
                    int bestM = -1;
                    uint32_t bestCnt = 0;
                    for (int cand = 0; cand < numBlks; cand++) {
                        if (cand == cur || cand == stopId || cand == activeLoopHdr) continue;
                        if (!common.test(cand)) continue;
                        if (activeLoopBody && !activeLoopBody->test(cand)) continue;
                        uint32_t cnt = pdom[cand].count();
                        if (cnt > bestCnt) { bestCnt = cnt; bestM = cand; }
                    }
                    return bestM;
                };
                std::vector<int> brTargets = { tId, fId };
                int m = findBestMerge(brTargets);
                const bool hasLocalMerge = (m >= 0);
                const int armStop = hasLocalMerge ? m : stopId;

                nir_push_if(&b, cond);
                if (tId >= 0) {
                    emitPhiCopies(cur, tId);
                    if (tId != armStop) {
                        if (!lowerRegion(tId, armStop, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel))
                            return false;
                    }
                }
                nir_push_else(&b, nullptr);
                if (fId >= 0) {
                    emitPhiCopies(cur, fId);
                    if (fId != armStop) {
                        if (!lowerRegion(fId, armStop, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel))
                            return false;
                    }
                }
                nir_pop_if(&b, nullptr);

                if (hasLocalMerge) nextOut = m;
                return true;
            }
            if (!lowerInst(inst)) return false;
        }
        return true;
    }

    bool lowerRegion(int cur, int stopId, int activeLoopHdr,
                     const BitSet *activeLoopBody,
                     const std::vector<int> *activeLoopExits,
                     nir_variable *activeExitSel) {
        if (cfgDepth > 128u || blocksLowered > 8192u) return true;
        struct DepthGuard { uint32_t &d; DepthGuard(uint32_t &x) : d(x) { d++; } ~DepthGuard() { d--; } } dg(cfgDepth);

        while (cur >= 0 && cur < numBlks) {
            if (cur == stopId) return true;
            if (cur == activeLoopHdr) return true; // Back-edge: PHI copies already emitted, fall through to nir_pop_loop
            if (activeLoopBody && !activeLoopBody->test(cur)) {
                emitLoopBreakTo(cur, activeLoopExits, activeExitSel);
                return true;
            }
            if (++blocksLowered > 8192u) return true;

            // Natural loop header (strictly dominated latch exists)
            if (cur != activeLoopHdr && isLoopHdr[cur]) {
                const auto &exits = loopExits[cur];
                nir_variable *exitSel = nullptr;
                if (exits.size() > 1) {
                    exitSel = nir_local_variable_create(b.impl, glsl_int_type(), "phx_exitsel");
                    nir_store_var(&b, exitSel, nir_imm_int(&b, -1), 1);
                }
                const uint32_t maxIter = (activeLoopHdr >= 0) ? 512u : 4096u;
                nir_variable *loopGuardVar = nir_local_variable_create(b.impl, glsl_uint_type(), "phx_lguard");
                nir_store_var(&b, loopGuardVar, nir_imm_int(&b, 0), 1);

                nir_push_loop(&b);
                {
                    nir_def *cnt = nir_load_var(&b, loopGuardVar);
                    nir_push_if(&b, nir_uge_imm(&b, cnt, maxIter));
                    nir_jump(&b, nir_jump_break);
                    nir_pop_if(&b, nullptr);
                    nir_store_var(&b, loopGuardVar, nir_iadd_imm(&b, cnt, 1u), 1);

                    int nextInLoop = -1;
                    if (!lowerBlockBody(cur, -1, cur, &loopBody[cur], &exits, exitSel, nextInLoop))
                        return false;
                    if (nextInLoop >= 0) {
                        if (!lowerRegion(nextInLoop, -1, cur, &loopBody[cur], &exits, exitSel))
                            return false;
                    }
                    if (exits.empty() && !nir_block_ends_in_jump(nir_cursor_current_block(b.cursor)))
                        nir_jump(&b, nir_jump_break);
                }
                nir_pop_loop(&b, nullptr);

                if (exits.empty()) return true;
                if (exits.size() == 1) {
                    cur = exits[0];
                    continue;
                }
                // Multi-exit loop: dispatch to whichever exit was selected, stopping at ipdom[cur] if valid
                int postMerge = ipdom[cur];
                const bool hasPostMerge = (postMerge >= 0 && postMerge < numBlks &&
                                           !loopBody[cur].test(postMerge) &&
                                           postMerge != stopId && postMerge != activeLoopHdr &&
                                           (!activeLoopBody || activeLoopBody->test(postMerge)));
                const int exitStop = hasPostMerge ? postMerge : stopId;
                nir_def *sel = nir_load_var(&b, exitSel);
                for (size_t k = 0; k < exits.size(); k++) {
                    nir_push_if(&b, nir_ieq_imm(&b, sel, static_cast<int>(k)));
                    if (exits[k] != exitStop) {
                        if (!lowerRegion(exits[k], exitStop, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel))
                            return false;
                    }
                    nir_pop_if(&b, nullptr);
                }
                if (hasPostMerge) {
                    cur = postMerge;
                    continue;
                }
                return true;
            }

            // Standard non-loop basic block
            int nextCur = -1;
            if (!lowerBlockBody(cur, stopId, activeLoopHdr, activeLoopBody, activeLoopExits, activeExitSel, nextCur))
                return false;
            cur = nextCur;
        }
        return true;
    }

    // Exact O(N) RPO-ordered flat CFG lowering for large multi-switch shaders (e.g. 500-block Liquid Glass Xgc).
    // Emits every basic block EXACTLY ONCE (zero exponential duplication, O(1) nesting depth!).
    bool lowerFlatRpo() {
        std::vector<uint8_t> vis(numBlks, 0);
        std::vector<int> rpo;
        rpo.reserve(numBlks);
        std::vector<std::pair<int, size_t>> stk;
        stk.push_back({ 0, 0 });
        vis[0] = 1;
        while (!stk.empty()) {
            auto &top = stk.back();
            int u = top.first;
            if (top.second < succs[u].size()) {
                int v = succs[u][top.second++];
                if (v >= 0 && v < numBlks && !vis[v]) {
                    vis[v] = 1;
                    stk.push_back({ v, 0 });
                }
            } else {
                rpo.push_back(u);
                stk.pop_back();
            }
        }
        std::reverse(rpo.begin(), rpo.end());
        std::vector<int> rpoPos(numBlks, -1);
        for (int i = 0; i < static_cast<int>(rpo.size()); i++) rpoPos[rpo[i]] = i;

        // Collect disjoint RPO intervals that actually contain a back-edge (rpoPos[v] <= rpoPos[u]).
        // Acyclic blocks stay OUTSIDE any loop so live ranges remain tiny & ACO compiles in milliseconds!
        std::vector<std::pair<int, int>> intervals;
        for (int u : rpo) {
            int pu = rpoPos[u];
            for (int v : succs[u]) {
                if (v >= 0 && v < numBlks && rpoPos[v] >= 0 && rpoPos[v] <= pu)
                    intervals.push_back({ rpoPos[v], pu });
            }
        }
        std::sort(intervals.begin(), intervals.end());
        std::vector<std::pair<int, int>> merged;
        for (const auto &iv : intervals) {
            if (merged.empty() || iv.first > merged.back().second) merged.push_back(iv);
            else if (iv.second > merged.back().second) merged.back().second = iv.second;
        }

        nir_variable *pcVar = nir_local_variable_create(b.impl, glsl_int_type(), "phx_pc");
        nir_store_var(&b, pcVar, nir_imm_int(&b, 0), 1);

        auto emitOneRpoBlock = [&](int u, bool unconditional) -> bool {
            if (!unconditional)
                nir_push_if(&b, nir_ieq_imm(&b, nir_load_var(&b, pcVar), u));
            loadBlockPhis(u);
            const air::AirBlock &blk = *blkPtrs[u];
            bool terminated = false;
            for (const auto &inst : blk.insts) {
                if (inst.opcode == "phi") continue;
                if (inst.opcode == "ret") {
                    emitStageReturn(inst);
                    nir_store_var(&b, pcVar, nir_imm_int(&b, -1), 1);
                    terminated = true;
                    break;
                }
                if (inst.opcode == "unreachable") {
                    nir_store_var(&b, pcVar, nir_imm_int(&b, -1), 1);
                    terminated = true;
                    break;
                }
                if (inst.opcode == "br") {
                    if (inst.operands.empty()) {
                        int tid = blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : -1;
                        if (tid >= 0) emitPhiCopies(u, tid);
                        nir_store_var(&b, pcVar, nir_imm_int(&b, tid), 1);
                    } else {
                        nir_def *cond = evalOperand(inst.operands[0]);
                        if (cond->num_components > 1) cond = nir_channel(&b, cond, 0);
                        if (cond->bit_size != 1) cond = nir_ine_imm(&b, cond, 0);
                        int tId = blkId.count(inst.trueLabel)  ? blkId[inst.trueLabel]  : -1;
                        int fId = blkId.count(inst.falseLabel) ? blkId[inst.falseLabel] : -1;
                        nir_push_if(&b, cond);
                        if (tId >= 0) emitPhiCopies(u, tId);
                        nir_store_var(&b, pcVar, nir_imm_int(&b, tId), 1);
                        nir_push_else(&b, nullptr);
                        if (fId >= 0) emitPhiCopies(u, fId);
                        nir_store_var(&b, pcVar, nir_imm_int(&b, fId), 1);
                        nir_pop_if(&b, nullptr);
                    }
                    terminated = true;
                    break;
                }
                if (inst.opcode == "switch") {
                    int defId = blkId.count(inst.trueLabel) ? blkId[inst.trueLabel] : -1;
                    if (inst.switchCases.empty() || inst.operands.empty()) {
                        if (defId >= 0) emitPhiCopies(u, defId);
                        nir_store_var(&b, pcVar, nir_imm_int(&b, defId), 1);
                    } else {
                        nir_def *cond = evalOperand(inst.operands[0]);
                        if (cond->num_components > 1) cond = nir_channel(&b, cond, 0);
                        if (cond->bit_size == 1) cond = nir_b2i32(&b, cond);
                        struct SwArm { int tid; std::vector<int64_t> vals; };
                        std::vector<SwArm> arms;
                        for (const auto &sc : inst.switchCases) {
                            int tid = blkId.count(sc.label) ? blkId[sc.label] : -1;
                            if (tid < 0 || tid == defId) continue;
                            bool found = false;
                            for (auto &a : arms) if (a.tid == tid) { a.vals.push_back(sc.val); found = true; break; }
                            if (!found) arms.push_back({ tid, { sc.val } });
                        }
                        nir_variable *taken = nir_local_variable_create(b.impl, glsl_bool_type(), "phx_sw");
                        nir_store_var(&b, taken, nir_imm_false(&b), 1);
                        for (const auto &a : arms) {
                            nir_def *m = nir_ieq(&b, cond, nir_imm_intN_t(&b, a.vals[0], cond->bit_size));
                            for (size_t vi = 1; vi < a.vals.size(); vi++)
                                m = nir_ior(&b, m, nir_ieq(&b, cond, nir_imm_intN_t(&b, a.vals[vi], cond->bit_size)));
                            nir_push_if(&b, nir_iand(&b, nir_inot(&b, nir_load_var(&b, taken)), m));
                            nir_store_var(&b, taken, nir_imm_true(&b), 1);
                            emitPhiCopies(u, a.tid);
                            nir_store_var(&b, pcVar, nir_imm_int(&b, a.tid), 1);
                            nir_pop_if(&b, nullptr);
                        }
                        nir_push_if(&b, nir_inot(&b, nir_load_var(&b, taken)));
                        if (defId >= 0) emitPhiCopies(u, defId);
                        nir_store_var(&b, pcVar, nir_imm_int(&b, defId), 1);
                        nir_pop_if(&b, nullptr);
                    }
                    terminated = true;
                    break;
                }
                if (!lowerInst(inst)) return false;
            }
            if (!terminated) nir_store_var(&b, pcVar, nir_imm_int(&b, -1), 1);
            if (!unconditional) nir_pop_if(&b, nullptr);
            return true;
        };

        size_t mi = 0;
        for (int i = 0; i < static_cast<int>(rpo.size()); ) {
            if (mi < merged.size() && i == merged[mi].first) {
                const int lo = merged[mi].first;
                const int hi = merged[mi].second;
                mi++;
                nir_variable *guardVar = nir_local_variable_create(b.impl, glsl_uint_type(), "phx_guard");
                nir_store_var(&b, guardVar, nir_imm_int(&b, 0), 1);
                nir_push_loop(&b);
                {
                    nir_def *g = nir_load_var(&b, guardVar);
                    nir_push_if(&b, nir_uge_imm(&b, g, 1024u));
                    nir_jump(&b, nir_jump_break);
                    nir_pop_if(&b, nullptr);
                    nir_store_var(&b, guardVar, nir_iadd_imm(&b, g, 1u), 1);
                    for (int j = lo; j <= hi; j++) {
                        if (!emitOneRpoBlock(rpo[j], false)) return false;
                    }
                    // Continue looping ONLY if pc jumped back inside [lo..hi]
                    nir_def *pcNow = nir_load_var(&b, pcVar);
                    nir_def *stayIn = nir_imm_false(&b);
                    for (int j = lo; j <= hi; j++)
                        stayIn = nir_ior(&b, stayIn, nir_ieq_imm(&b, pcNow, rpo[j]));
                    nir_push_if(&b, nir_inot(&b, stayIn));
                    nir_jump(&b, nir_jump_break);
                    nir_pop_if(&b, nullptr);
                }
                nir_pop_loop(&b, nullptr);
                i = hi + 1;
            } else {
                const bool uncond = (i == 0 && rpo[0] == 0 && preds[0].empty());
                if (!emitOneRpoBlock(rpo[i], uncond)) return false;
                i++;
            }
        }
        return true;
    }

    bool lowerEntry(const std::string &entryLabel) {
        buildCfg(entryLabel);
        if (numBlks == 0) return true;
        if (numBlks > 64) return lowerFlatRpo();
        return lowerRegion(0, -1, -1, nullptr, nullptr, nullptr);
    }
};

struct AcoResultBox {
    std::vector<uint32_t> code;
    struct ac_shader_config config{};
    uint32_t waveSize{32};
    uint32_t execSize{0};
    std::string asmText;
};

static void acoCollectBinary(void **privPtr, const aco_callback_params *p) {
    AcoResultBox *box = static_cast<AcoResultBox *>(*privPtr);
    box->config = p->config;
    box->waveSize = p->wave_size;
    box->execSize = p->exec_size;
    box->code.assign(p->code, p->code + p->code_dw);
    if (p->disasm_str && p->disasm_size)
        box->asmText.assign(p->disasm_str, p->disasm_size);
}

static void initPhoenixRadeonInfo(struct radeon_info &info) {
    std::memset(&info, 0, sizeof(info));
    info.family = CHIP_PHOENIX;
    info.gfx_level = GFX11;
    info.max_se = 1;
    info.max_sa_per_se = 2;
    info.num_cu = 12;
    info.min_good_cu_per_sa = 6;
    info.max_good_cu_per_sa = 6;
    info.tcc_cache_line_size = 128;
    info.gb_addr_config = 0x00000242u;
    info.compiler_info.gfx_level = GFX11;
    info.compiler_info.max_waves_per_simd = 16;
    // Exact Mesa ac_gpu_info.c GFX1103 (Phoenix) register limits:
    // 108 SGPRs/wave (s[0..105] + VCC s[106..107] — MUST NOT be 128 or ACO allocates ttmp/m0/exec_lo!),
    // 512 wave64 VGPRs (= 1024 wave32 VGPRs) per SIMD32.
    info.compiler_info.num_physical_sgprs_per_simd = 108 * 16;
    info.compiler_info.num_physical_wave64_vgprs_per_simd = 512;
    info.compiler_info.num_simd_per_compute_unit = 2;
    info.compiler_info.min_sgpr_alloc = 108;
    info.compiler_info.max_sgpr_alloc = 108;
    info.compiler_info.sgpr_alloc_granularity = 108;
    info.compiler_info.min_wave64_vgpr_alloc = 4;
    info.compiler_info.max_vgpr_alloc = 256;
    info.compiler_info.wave64_vgpr_alloc_granularity = 4;
    info.compiler_info.wave64_vgpr_encode_granularity = 4;
    info.compiler_info.lds_size_per_workgroup = 65536;
    info.compiler_info.has_lds_bank_count_16 = 0;
    info.compiler_info.has_point_sample_accel = 1;
    info.compiler_info.has_fast_fma32 = 1;
    info.compiler_info.has_fma_mix = 1;
    info.compiler_info.has_packed_math_16bit = 1;
    info.compiler_info.has_accelerated_dot_product = 1;
    info.compiler_info.has_image_load_dcc_bug = 0;
    info.compiler_info.conformant_trunc_coord = 1;
    info.compiler_info.has_attr_ring = 1;
    info.compiler_info.has_attr_ring_wait_bug = 1;
}

} // namespace

bool compileAirToAco(const air::AirFunction &fn,
                     const CompileOptions &opts,
                     CompiledShader &out,
                     std::string &errOut) {
    // One-time thread-safe Mesa GLSL/NIR type table init; after this NIR + ACO compile
    // completely in parallel across all CPU cores with zero global lock contention!
    static std::once_flag sMesaInitOnce;
    std::call_once(sMesaInitOnce, []() { glsl_type_singleton_init_or_ref(); });
    const uint64_t t0 = nowUs();

    // 1. Setup GFX1103 (Phoenix / Radeon 780M) target info
    struct radeon_info rinfo;
    initPhoenixRadeonInfo(rinfo);

    // 2. Setup Mesa stage & GFX11 ACO shader args
    mesa_shader_stage glStage = MESA_SHADER_COMPUTE;
    if (fn.stage == air::Stage::Vertex) glStage = MESA_SHADER_VERTEX;
    else if (fn.stage == air::Stage::Fragment) glStage = MESA_SHADER_FRAGMENT;

    struct ac_shader_args acArgs;
    std::memset(&acArgs, 0, sizeof(acArgs));
    if (glStage == MESA_SHADER_COMPUTE) {
        ac_add_arg(&acArgs, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &acArgs.push_constants);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.workgroup_ids[0]);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.workgroup_ids[1]);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.workgroup_ids[2]);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.local_invocation_ids_packed);
    } else if (glStage == MESA_SHADER_VERTEX) {
        // GFX11 NGG merged ES/GS ABI (exact RADV radv_shader_args.c layout):
        //   s[0:1] = ring_offsets (R_00B220_SPI_SHADER_PGM_LO_GS)
        //   s[2..7] = 6 system SGPRs (gs_tg_info, merged_wave_info, tess_offchip_offset, gs_attr_offset, null, null)
        //   s[8:9] = R_00B230_SPI_SHADER_USER_DATA_GS_0..1 (push_constants = argTable)
        //   s[10..12] = USER_DATA_GS_2..4 (base_vertex, start_instance, draw_id)
        ac_add_arg(&acArgs, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &acArgs.ring_offsets);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.gs_tg_info);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.merged_wave_info);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.tess_offchip_offset);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.gs_attr_offset);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &acArgs.push_constants);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.base_vertex);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.start_instance);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.draw_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.gs_vtx_offset[0]);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.gs_vtx_offset[1]);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.gs_prim_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.gs_invocation_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.gs_vtx_offset[2]);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.vertex_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.vs_rel_patch_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.vs_prim_id);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.instance_id);
    } else {
        // GFX11 Pixel Shader: s[0:1] = argTable, s[2] = prim_mask, system VGPRs compacted after lowering
        ac_add_arg(&acArgs, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &acArgs.push_constants);
        ac_add_arg(&acArgs, AC_ARG_SGPR, 1, AC_ARG_VALUE, &acArgs.prim_mask);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.persp_sample);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.persp_center);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.persp_centroid);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 3, AC_ARG_VALUE, &acArgs.pull_model);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.linear_sample);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.linear_center);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 2, AC_ARG_VALUE, &acArgs.linear_centroid);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.line_stipple_tex_ena);
        for (int i = 0; i < 4; i++)
            ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.frag_pos[i]);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.front_face);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.ancillary);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.sample_coverage);
        ac_add_arg(&acArgs, AC_ARG_VGPR, 1, AC_ARG_VALUE, &acArgs.pos_fixed_pt);
    }

    // 3. Create Mesa NIR shader
    nir_shader_compiler_options nirOpts;
    std::memset(&nirOpts, 0, sizeof(nirOpts));
    nirOpts.lower_fdiv = true;
    nirOpts.lower_fmod = true;
    nirOpts.lower_ineg = true;
    nirOpts.lower_flrp16 = true;
    nirOpts.lower_flrp32 = true;
    nirOpts.lower_flrp64 = true;
    nirOpts.lower_fpow = true;
    nirOpts.lower_int64_options = static_cast<nir_lower_int64_options>(
        nir_lower_imul64 | nir_lower_imul_high64 | nir_lower_imul_2x32_64 |
        nir_lower_divmod64 | nir_lower_minmax64 | nir_lower_iabs64 |
        nir_lower_iadd_sat64 | nir_lower_conv64);
    nirOpts.lower_doubles_options = static_cast<nir_lower_doubles_options>(
        nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_ddiv);
    nirOpts.has_fsub = true;
    nirOpts.has_isub = true;
    nirOpts.has_fmulz = true;
    nirOpts.has_bfe = true;
    nirOpts.has_bfm = true;
    nirOpts.has_bitfield_select = true;
    nirOpts.has_sdot_4x8 = true;
    nirOpts.has_udot_4x8 = true;
    nirOpts.max_unroll_iterations = 32;

    nir_shader *nir = nir_shader_create(nullptr, glStage, &nirOpts);
    if (!nir) { errOut = "nir_shader_create failed"; return false; }
    nir->info.name = ralloc_strdup(nir, fn.name.c_str());
    if (glStage == MESA_SHADER_COMPUTE) {
        nir->info.workgroup_size[0] = opts.workgroupSize[0];
        nir->info.workgroup_size[1] = opts.workgroupSize[1];
        nir->info.workgroup_size[2] = opts.workgroupSize[2];
    }
    nir->info.api_subgroup_size = 32;
    nir->info.max_subgroup_size = 32;
    nir->info.min_subgroup_size = 32;

    nir_function *nf = nir_function_create(nir, "main");
    nf->is_entrypoint = true;
    nir_function_impl *impl = nir_function_impl_create(nf);

    // 4. Lower AIR -> NIR
    AirToNirLowerer lowerer(impl, fn, opts, acArgs);
    if (!lowerer.bindParams()) {
        errOut = lowerer.err;
        ralloc_free(nir);
        return false;
    }
    if (!fn.blocks.empty()) {
        if (!lowerer.lowerEntry(fn.blocks[0].label)) {
            errOut = lowerer.err;
            ralloc_free(nir);
            return false;
        }
    }
    lowerer.emitFinalOutputs();

    // 5. Run Mesa NIR optimization & stage-specific GFX11 lowering passes for ACO
    NIR_PASS(_, nir, nir_repair_ssa);
    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    NIR_PASS(_, nir, nir_repair_ssa);
    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    nir_validate_shader(nir, "air2aco pre-opt");
    if (opts.optimize) {
        bool progress;
        do {
            progress = false;
            NIR_PASS(progress, nir, nir_opt_copy_prop);
            NIR_PASS(progress, nir, nir_opt_dce);
            NIR_PASS(progress, nir, nir_opt_constant_folding);
            NIR_PASS(progress, nir, nir_opt_algebraic);
            NIR_PASS(progress, nir, nir_opt_cse);
            NIR_PASS(progress, nir, nir_opt_dead_cf);
        } while (progress);
    }

    uint32_t nggLdsVtx = 0;
    uint8_t nggLdsScratch = 0;
    uint8_t vsOutputParamOff[VARYING_SLOT_MAX];
    std::memset(vsOutputParamOff, AC_EXP_PARAM_UNDEFINED, sizeof(vsOutputParamOff));
    uint32_t spiPsInputEna = lowerer.spiPsInputEna;
    uint32_t spiShaderColFmt = 0;
    uint8_t colorOutputMask = 0;
    bool hasPosExport = false;
    bool hasColorExport = false;
    uint32_t numParamInputs = 0;

    if (glStage == MESA_SHADER_VERTEX) {
        hasPosExport = (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_POS)) != 0;
        for (uint32_t i = 0; i < lowerer.numParamExports && (VARYING_SLOT_VAR0 + i) < VARYING_SLOT_MAX; i++)
            vsOutputParamOff[VARYING_SLOT_VAR0 + i] = static_cast<uint8_t>(i);
        ac_nir_lower_ngg_options nggOpts{};
        nggOpts.compiler_info = &rinfo.compiler_info;
        nggOpts.max_workgroup_size = 128;
        nggOpts.wave_size = 32;
        nggOpts.vs_output_param_offset = vsOutputParamOff;
        nggOpts.has_param_exports = lowerer.numParamExports > 0;
        nggOpts.num_vertices_per_primitive = 3;
        nggOpts.early_prim_export = true;
        nggOpts.passthrough = true;
        nggOpts.disable_streamout = true;
        NIR_PASS(_, nir, ac_nir_lower_ngg_nogs, &nggOpts, &nggLdsVtx, &nggLdsScratch);

        // GFX11 mandatory attribute ring ABI: lower nir_intrinsic_load_ring_attr_amd
        // by loading the 4-dword buffer descriptor from s[0:1] (acArgs.ring_offsets)
        // and patching STRIDE = 16 * max(1, numParamExports) into dword 1.
        nir_foreach_function_impl(fimpl, nir) {
            nir_builder rb = nir_builder_create(fimpl);
            nir_foreach_block(blk, fimpl) {
                nir_foreach_instr_safe(instr, blk) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
                    if (ii->intrinsic == nir_intrinsic_load_ring_attr_amd) {
                        rb.cursor = nir_before_instr(instr);
                        nir_def *ringPtr = nir_pack_64_2x32(&rb, nir_load_scalar_arg_amd(&rb, 2, .base = acArgs.ring_offsets.arg_index));
                        nir_def *desc = ac_nir_load_smem(&rb, 4, ringPtr, nir_imm_int(&rb, 0), 16, ACCESS_NON_WRITEABLE);
                        const unsigned totalParams = lowerer.numParamExports ? lowerer.numParamExports : 1u;
                        nir_def *dw1 = nir_ior_imm(&rb, nir_channel(&rb, desc, 1), S_008F04_STRIDE(16u * totalParams));
                        desc = nir_vector_insert_imm(&rb, desc, dw1, 1);
                        nir_def_rewrite_uses(&ii->def, desc);
                        nir_instr_remove(instr);
                    }
                }
            }
        }
    } else if (glStage == MESA_SHADER_FRAGMENT) {
        if (lowerer.usedDiscard)
            nir->info.fs.uses_discard = true;
        uint32_t maxRt = 0;
        for (uint32_t rt = 0; rt < 8u; rt++) {
            if (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt)) {
                colorOutputMask |= static_cast<uint8_t>(1u << rt);
                maxRt = rt + 1u;
            }
        }
        // AMD GFX11 hardware does not allow holes in SPI_SHADER_COL_FORMAT between color outputs.
        // Without this, ac_nir_lower_ps_late compacts MRT1-only shaders (e.g. Apple RenderBox
        // path_distance/path_exterior/mask passes with colorOutputMask=0x2) onto exp mrt0, dropping MRT1!
        nir_builder holeB = nir_builder_at(nir_after_impl(impl));
        for (uint32_t rt = 0; rt < maxRt; rt++) {
            if (colorOutputMask & (1u << rt)) {
                spiShaderColFmt |= (V_028714_SPI_SHADER_FP16_ABGR << (rt * 4u));
            } else {
                spiShaderColFmt |= (V_028714_SPI_SHADER_32_R << (rt * 4u));
                const uint8_t holeSlot = static_cast<uint8_t>(FRAG_RESULT_DATA0 + rt);
                nir_store_output(&holeB, nir_imm_float(&holeB, 0.0f), nir_imm_int(&holeB, 0),
                                 .write_mask = 0x1u,
                                 .src_type = nir_type_float32,
                                 .io_semantics = { .location = holeSlot, .num_slots = 1 });
                nir->info.outputs_written |= BITFIELD64_BIT(holeSlot);
            }
        }
        hasColorExport = (colorOutputMask != 0u);
        uint64_t varMask = nir->info.inputs_read >> VARYING_SLOT_VAR0;
        while (varMask) {
            uint32_t slot = static_cast<uint32_t>(__builtin_ctzll(varMask));
            if (slot + 1u > numParamInputs) numParamInputs = slot + 1u;
            varMask &= varMask - 1ull;
        }
        // AMD GFX11 SPI hardware invariants (exact radv_compute_spi_ps_input rules):
        // 1. POS_W_FLOAT_ENA requires at least one perspective barycentric coordinate enabled.
        if (G_0286CC_POS_W_FLOAT_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_SAMPLE_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_CENTER_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_CENTROID_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_PULL_MODEL_ENA(spiPsInputEna)) {
            spiPsInputEna |= S_0286CC_PERSP_CENTER_ENA(1);
        }
        // 2. At least one of PERSP_*, LINEAR_*, or LINE_STIPPLE_TEX_ENA must be enabled,
        //    otherwise GFX11 SPI/PA/SC deadlocks (e.g. FRONT_FACE_ENA=0x1000 alone)!
        if (!G_0286CC_PERSP_SAMPLE_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_CENTER_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_CENTROID_ENA(spiPsInputEna) &&
            !G_0286CC_PERSP_PULL_MODEL_ENA(spiPsInputEna) &&
            !G_0286CC_LINEAR_SAMPLE_ENA(spiPsInputEna) &&
            !G_0286CC_LINEAR_CENTER_ENA(spiPsInputEna) &&
            !G_0286CC_LINEAR_CENTROID_ENA(spiPsInputEna) &&
            !G_0286CC_LINE_STIPPLE_TEX_ENA(spiPsInputEna)) {
            spiPsInputEna |= S_0286CC_LINE_STIPPLE_TEX_ENA(1);
        }
        ac_compact_ps_vgpr_args(&acArgs, spiPsInputEna);
        if (!spiShaderColFmt) spiShaderColFmt = V_028714_SPI_SHADER_FP16_ABGR;
        ac_nir_lower_ps_late_options psOpts{};
        psOpts.gfx_level = GFX11;
        psOpts.use_aco = true;
        psOpts.spi_shader_col_format = spiShaderColFmt;
        NIR_PASS(_, nir, ac_nir_lower_ps_late, &psOpts);
    }

    const enum ac_hw_stage hwStage =
        (glStage == MESA_SHADER_COMPUTE) ? AC_HW_COMPUTE_SHADER :
        (glStage == MESA_SHADER_VERTEX)  ? AC_HW_NEXT_GEN_GEOMETRY_SHADER :
                                           AC_HW_PIXEL_SHADER;
    const ac_nir_lower_intrinsics_to_args_options i2aOpts = {
        .gfx_level = GFX11,
        .has_ls_vgpr_init_bug = false,
        .hw_stage = hwStage,
        .wave_size = 32,
        .workgroup_size = (glStage == MESA_SHADER_COMPUTE)
                              ? (opts.workgroupSize[0] * opts.workgroupSize[1] * opts.workgroupSize[2])
                              : 128u,
        .use_llvm = false,
        .load_grid_size_from_user_sgpr = false,
    };
    NIR_PASS(_, nir, ac_nir_lower_intrinsics_to_args, &acArgs, &i2aOpts);

    NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
    NIR_PASS(_, nir, nir_lower_phis_to_scalar, nullptr, nullptr);
    NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
    NIR_PASS(_, nir, nir_lower_pack);
    NIR_PASS(_, nir, nir_lower_int64);
    const nir_lower_idiv_options idivOpts = { .allow_fp16 = false };
    NIR_PASS(_, nir, nir_lower_idiv, &idivOpts);
    // Eliminate any global_load/store whose 64-bit address is NULL-derived (const < 64 KiB, or
    // 32-bit zero-extended offset from an unresolved NULL/alloca base with upper 32 bits == 0).
    NIR_PASS(_, nir, nir_opt_constant_folding);
    auto isNullDerivedAddr = [](nir_def *def, auto &self, int depth) -> bool {
        if (!def || depth > 8) return false;
        nir_instr *in = nir_def_instr(def);
        if (in->type == nir_instr_type_load_const) {
            return nir_instr_as_load_const(in)->value[0].u64 < 0x10000ull;
        }
        if (in->type == nir_instr_type_undef) return true;
        if (in->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(in);
            if (a->op == nir_op_pack_64_2x32_split) {
                return nir_src_is_const(a->src[1].src) && nir_src_as_uint(a->src[1].src) == 0u;
            }
            if (a->op == nir_op_u2u64 || a->op == nir_op_i2i64) return true;
            if (a->op == nir_op_ishl || a->op == nir_op_imul || a->op == nir_op_iadd) {
                if (a->op == nir_op_iadd)
                    return self(a->src[0].src.ssa, self, depth + 1) && self(a->src[1].src.ssa, self, depth + 1);
                return self(a->src[0].src.ssa, self, depth + 1);
            }
        }
        return false;
    };
    nir_foreach_function_impl(fimpl, nir) {
        nir_builder sb = nir_builder_create(fimpl);
        nir_foreach_block(blk, fimpl) {
            nir_foreach_instr_safe(instr, blk) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
                if (ii->intrinsic == nir_intrinsic_load_global ||
                    ii->intrinsic == nir_intrinsic_load_global_constant) {
                    if (isNullDerivedAddr(ii->src[0].ssa, isNullDerivedAddr, 0)) {
                        sb.cursor = nir_before_instr(instr);
                        nir_def *z = nir_imm_zero(&sb, ii->def.num_components, ii->def.bit_size);
                        nir_def_rewrite_uses(&ii->def, z);
                        nir_instr_remove(instr);
                    }
                } else if (ii->intrinsic == nir_intrinsic_store_global) {
                    if (isNullDerivedAddr(ii->src[1].ssa, isNullDerivedAddr, 0)) {
                        nir_instr_remove(instr);
                    }
                }
            }
        }
        nir_progress(true, fimpl, nir_metadata_none);
    }
    NIR_PASS(_, nir, ac_nir_lower_global_access, GFX11);
    nir_divergence_analysis(nir);
    if (ac_nir_might_lower_bit_size(nir)) {
        enum amd_gfx_level gfxLevel = GFX11;
        NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfxLevel);
    }
    NIR_PASS(_, nir, nir_opt_algebraic_late);
    NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
    NIR_PASS(_, nir, nir_lower_phis_to_scalar, nullptr, nullptr);
    NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_dce);
    // Guarantee ZERO multi-component 1-bit (<N x i1>) SSA sources reach ACO's get_alu_src
    // (ACO computes elem_size = bit_size/8 which divides by 0 for vector bools in extract_8_16_bit_sgpr_element!)
    nir_foreach_function_impl(fimpl, nir) {
        nir_builder sb = nir_builder_create(fimpl);
        nir_foreach_block(blk, fimpl) {
            nir_foreach_instr_safe(instr, blk) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                for (unsigned si = 0; si < nsrc; si++) {
                    nir_def *sdef = alu->src[si].src.ssa;
                    if (!sdef || sdef->bit_size != 1 || sdef->num_components <= 1) continue;
                    unsigned lane = alu->src[si].swizzle[0];
                    if (lane >= sdef->num_components) lane = 0;
                    sb.cursor = nir_before_instr(instr);
                    nir_def *repl = nullptr;
                    nir_instr *pinstr = nir_def_instr(sdef);
                    if (pinstr->type == nir_instr_type_load_const) {
                        nir_load_const_instr *lc = nir_instr_as_load_const(pinstr);
                        repl = nir_imm_bool(&sb, lc->value[lane].b);
                    } else if (pinstr->type == nir_instr_type_undef) {
                        repl = nir_imm_false(&sb);
                    } else if (pinstr->type == nir_instr_type_alu) {
                        nir_alu_instr *palu = nir_instr_as_alu(pinstr);
                        if (nir_op_is_vec(palu->op) && lane < nir_op_infos[palu->op].num_inputs &&
                            palu->src[lane].src.ssa->num_components == 1) {
                            repl = palu->src[lane].src.ssa;
                        }
                    }
                    if (!repl) repl = nir_imm_false(&sb);
                    nir_src_rewrite(&alu->src[si].src, repl);
                    for (unsigned k = 0; k < NIR_MAX_VEC_COMPONENTS; k++) alu->src[si].swizzle[k] = 0;
                }
            }
        }
        nir_progress(true, fimpl, nir_metadata_none);
    }
    NIR_PASS(_, nir, nir_opt_undef);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_lower_continue_constructs);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_opt_shrink_vectors, true);
    NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
    enum amd_gfx_level gfxLevel = GFX11;
    if (ac_nir_might_lower_bit_size(nir)) {
        nir_divergence_analysis(nir);
        NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfxLevel);
    }
    NIR_PASS(_, nir, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfxLevel);
    NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
    NIR_PASS(_, nir, nir_lower_phis_to_scalar, nullptr, nullptr);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_lower_convert_alu_types, nullptr);
    NIR_PASS(_, nir, nir_repair_ssa);
    nir_divergence_analysis(nir);
    // Hardware safety guard for RDNA3 GFX11: s_barrier inside a divergent branch, inside any
    // loop with a divergent break/continue, or after a divergent early exit causes a permanent
    // CU/WGP hardware deadlock if waves diverge. Downgrade such workgroup execution barriers to
    // memory-only fences (preserving s_waitcnt lgkmcnt(0)/vmcnt(0)) while keeping uniform barriers intact.
    if (glStage == MESA_SHADER_COMPUTE) {
        nir_foreach_function_impl(fimpl, nir) {
            auto hasDivergentJumpInList = [&](struct exec_list *list, bool curDiv, bool stopAtNestedLoop, auto &self) -> bool {
                foreach_list_typed(nir_cf_node, node, node, list) {
                    if (node->type == nir_cf_node_block) {
                        nir_block *blk = nir_cf_node_as_block(node);
                        if (!curDiv && !blk->divergent) continue;
                        nir_foreach_instr(instr, blk) {
                            if (instr->type == nir_instr_type_jump) {
                                nir_jump_type jt = nir_instr_as_jump(instr)->type;
                                if (jt == nir_jump_return) return true;
                                if (!stopAtNestedLoop && (jt == nir_jump_break || jt == nir_jump_continue)) return true;
                            }
                        }
                    } else if (node->type == nir_cf_node_if) {
                        nir_if *nif = nir_cf_node_as_if(node);
                        const bool cDiv = curDiv || nir_src_is_divergent(&nif->condition);
                        if (self(&nif->then_list, cDiv, stopAtNestedLoop, self)) return true;
                        if (self(&nif->else_list, cDiv, stopAtNestedLoop, self)) return true;
                    } else if (node->type == nir_cf_node_loop) {
                        nir_loop *nl = nir_cf_node_as_loop(node);
                        if (self(&nl->body, curDiv, true, self)) return true;
                        if (nir_loop_has_continue_construct(nl) && self(&nl->continue_list, curDiv, true, self)) return true;
                    }
                }
                return false;
            };
            auto sanitizeCfList = [&](struct exec_list *list, bool inDiv, auto &self) -> void {
                bool curDiv = inDiv;
                foreach_list_typed(nir_cf_node, node, node, list) {
                    if (node->type == nir_cf_node_block) {
                        nir_block *blk = nir_cf_node_as_block(node);
                        if (!curDiv && !blk->divergent) continue;
                        nir_foreach_instr(instr, blk) {
                            if (instr->type != nir_instr_type_intrinsic) continue;
                            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
                            if (ii->intrinsic == nir_intrinsic_barrier &&
                                nir_intrinsic_execution_scope(ii) == SCOPE_WORKGROUP) {
                                nir_intrinsic_set_execution_scope(ii, SCOPE_NONE);
                            }
                        }
                    } else if (node->type == nir_cf_node_if) {
                        nir_if *nif = nir_cf_node_as_if(node);
                        const bool childDiv = curDiv || nir_src_is_divergent(&nif->condition);
                        self(&nif->then_list, childDiv, self);
                        self(&nif->else_list, childDiv, self);
                        if (childDiv && (hasDivergentJumpInList(&nif->then_list, true, false, hasDivergentJumpInList) ||
                                         hasDivergentJumpInList(&nif->else_list, true, false, hasDivergentJumpInList))) {
                            curDiv = true;
                        }
                    } else if (node->type == nir_cf_node_loop) {
                        nir_loop *nl = nir_cf_node_as_loop(node);
                        const bool loopDiv = curDiv ||
                            hasDivergentJumpInList(&nl->body, curDiv, false, hasDivergentJumpInList) ||
                            (nir_loop_has_continue_construct(nl) &&
                             hasDivergentJumpInList(&nl->continue_list, curDiv, false, hasDivergentJumpInList));
                        self(&nl->body, loopDiv, self);
                        if (nir_loop_has_continue_construct(nl))
                            self(&nl->continue_list, loopDiv, self);
                        if (loopDiv && hasDivergentJumpInList(&nl->body, true, true, hasDivergentJumpInList))
                            curDiv = true;
                    }
                }
            };
            sanitizeCfList(&fimpl->body, false, sanitizeCfList);
            nir_progress(true, fimpl, nir_metadata_control_flow);
        }
    }
    NIR_PASS(_, nir, nir_opt_uniform_atomics, false);
    nir_validate_shader(nir, "air2aco post-opt");

    if (opts.dumpNir) {
        char *txt = nir_shader_as_str(nir, nullptr);
        if (txt) { out.nirText = txt; ralloc_free(txt); }
    }

    // 6. Compile NIR -> RDNA3 (gfx1103) machine code via Mesa ACO!
    struct aco_compiler_options acOpts;
    std::memset(&acOpts, 0, sizeof(acOpts));
    acOpts.compiler_info = &rinfo.compiler_info;
    acOpts.record_asm = opts.dumpAsm;
    acOpts.wgp_mode = (glStage != MESA_SHADER_FRAGMENT);
    acOpts.family = CHIP_PHOENIX;
    acOpts.gfx_level = GFX11;

    struct aco_shader_info acInfo;
    std::memset(&acInfo, 0, sizeof(acInfo));
    acInfo.wave_size = 32;
    if (glStage == MESA_SHADER_COMPUTE) {
        acInfo.hw_stage = AC_HW_COMPUTE_SHADER;
        acInfo.workgroup_size = opts.workgroupSize[0] * opts.workgroupSize[1] * opts.workgroupSize[2];
        acInfo.lds_size = nir->info.shared_size;
        acInfo.cs.uses_full_subgroups = true;
    } else if (glStage == MESA_SHADER_VERTEX) {
        acInfo.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
        acInfo.workgroup_size = 128;
        acInfo.lds_size = nggLdsVtx + nggLdsScratch;
        acInfo.schedule_ngg_pos_exports = true;
    } else {
        acInfo.hw_stage = AC_HW_PIXEL_SHADER;
        acInfo.workgroup_size = 32;
        acInfo.ps.spi_ps_input_ena = spiPsInputEna;
        acInfo.ps.spi_ps_input_addr = spiPsInputEna;
        acInfo.ps.num_inputs = numParamInputs;
    }

    AcoResultBox box;
    void *priv = &box;
    aco_compile_shader(&acOpts, &acInfo, 1, &nir, &acArgs, &acoCollectBinary, &priv);
    ralloc_free(nir);

    if (box.code.empty()) {
        errOut = "aco_compile_shader produced empty binary";
        return false;
    }

    // 7. Encode GFX11 PGM_RSRC1 / RSRC2 / RSRC3 for Compute, NGG Vertex, or Pixel stage
    const uint32_t numVgprs = box.config.num_vgprs > acArgs.num_vgprs_used ? box.config.num_vgprs : acArgs.num_vgprs_used;
    const uint32_t numSgprs = box.config.num_sgprs > (acArgs.num_sgprs_used + 5u) ? box.config.num_sgprs : (acArgs.num_sgprs_used + 5u);
    const uint32_t sharedVgprBlocks = box.config.num_shared_vgprs / 8u;
    const uint32_t ldsAlloc = (box.config.lds_size + 511u) / 512u;
    const uint32_t scratchBytesPerWave = (box.config.scratch_bytes_per_wave + 255u) & ~255u;
    const uint32_t hasScratch = scratchBytesPerWave > 0 ? 1u : 0u;
    const uint32_t prefSize = ((box.execSize + 127u) / 128u);
    const uint32_t prefClamped = prefSize > 15u ? 15u : prefSize;

    uint32_t rsrc1 = 0, rsrc2 = 0, rsrc3 = 0;
    if (glStage == MESA_SHADER_COMPUTE) {
        rsrc1 = S_00B848_VGPRS((numVgprs > 0 ? numVgprs - 1u : 0u) / 8u) |
                S_00B848_DX10_CLAMP(1) |
                S_00B848_FLOAT_MODE(box.config.float_mode) |
                S_00B848_MEM_ORDERED(box.config.mem_ordered) |
                S_00B848_WGP_MODE(box.config.wgp_mode);
        rsrc2 = S_00B84C_SCRATCH_EN(hasScratch) |
                S_00B84C_USER_SGPR(2) |
                S_00B84C_TGID_X_EN(1) |
                S_00B84C_TGID_Y_EN(1) |
                S_00B84C_TGID_Z_EN(1) |
                S_00B84C_TIDIG_COMP_CNT(2) |
                S_00B84C_LDS_SIZE(ldsAlloc);
        rsrc3 = S_00B8A0_SHARED_VGPR_CNT(sharedVgprBlocks) |
                S_00B8A0_INST_PREF_SIZE_GFX11(prefClamped);
    } else if (glStage == MESA_SHADER_VERTEX) {
        rsrc1 = S_00B228_VGPRS((numVgprs > 0 ? numVgprs - 1u : 0u) / 8u) |
                S_00B228_DX10_CLAMP(1) |
                S_00B228_FLOAT_MODE(box.config.float_mode) |
                S_00B228_MEM_ORDERED(box.config.mem_ordered) |
                S_00B228_WGP_MODE(box.config.wgp_mode) |
                S_00B228_GS_VGPR_COMP_CNT(0);
        rsrc2 = S_00B22C_SCRATCH_EN(hasScratch) |
                S_00B22C_USER_SGPR(5) |
                S_00B22C_ES_VGPR_COMP_CNT(3) |
                S_00B22C_LDS_SIZE(ldsAlloc) |
                S_00B22C_SHARED_VGPR_CNT(sharedVgprBlocks);
        rsrc3 = prefClamped;
    } else {
        rsrc1 = S_00B028_VGPRS((numVgprs > 0 ? numVgprs - 1u : 0u) / 8u) |
                S_00B028_DX10_CLAMP(1) |
                S_00B028_FLOAT_MODE(box.config.float_mode) |
                S_00B028_MEM_ORDERED(box.config.mem_ordered);
        rsrc2 = S_00B02C_SCRATCH_EN(hasScratch) |
                S_00B02C_USER_SGPR(2) |
                S_00B02C_SHARED_VGPR_CNT(sharedVgprBlocks);
        rsrc3 = S_00B01C_INST_PREF_SIZE(prefClamped);
    }

    out.entryName = fn.name;
    out.stage = fn.stage;
    out.code = std::move(box.code);
    out.rsrc1 = rsrc1;
    out.rsrc2 = rsrc2;
    out.rsrc3 = rsrc3;
    out.numSgprs = numSgprs;
    out.numVgprs = numVgprs;
    out.ldsSize = box.config.lds_size;
    out.scratchBytesPerWave = scratchBytesPerWave;
    out.waveSize = box.waveSize;
    out.workgroupSize[0] = opts.workgroupSize[0];
    out.workgroupSize[1] = opts.workgroupSize[1];
    out.workgroupSize[2] = opts.workgroupSize[2];
    out.userSgprCount = (glStage == MESA_SHADER_VERTEX) ? 5u : 2u;
    out.spiPsInputEna = spiPsInputEna;
    out.spiPsInputAddr = spiPsInputEna;
    out.spiShaderColFormat = spiShaderColFmt;
    out.numParamExports = lowerer.numParamExports;
    out.numParamInputs = numParamInputs;
    out.colorOutputMask = colorOutputMask;
    out.colorInputMask = lowerer.colorInputMask;
    out.hasPosExport = hasPosExport;
    out.hasColorExport = hasColorExport;
    out.usesDiscard = lowerer.usedDiscard;
    out.compileUs = nowUs() - t0;
    out.asmText = std::move(box.asmText);
    return true;
}

} // namespace phx
