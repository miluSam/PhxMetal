// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room AMD VCN 4.0.2 (Phoenix / Radeon 780M) Hardware Video Decoder.
// video/phx_vcn_dec.cpp
//
#include "phx_vcn_dec.h"
#include "phx_gpu_abi.h"

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace phx {
namespace {

// ---- Public AMD VCN 4.0 Unified-Queue Decode ABI (MIT, Mesa ac_vcn.h / ac_vcn_dec.h) ----

static constexpr uint32_t kVcnEngineInfo             = 0x30000001u;
static constexpr uint32_t kVcnSignature              = 0x30000002u;
static constexpr uint32_t kVcnEngineTypeDecode       = 0x00000003u;
static constexpr uint32_t kVcnEngineInfoSize         = 0x00000010u;
static constexpr uint32_t kVcnSignatureSize          = 0x00000010u;

static constexpr uint32_t kRdecodeIbParamDecodeBuf   = 0x00000001u;

static constexpr uint32_t kRdecodeFlagMsgBuf         = 0x00000001u;
static constexpr uint32_t kRdecodeFlagDpbBuf         = 0x00000002u;
static constexpr uint32_t kRdecodeFlagBitstreamBuf   = 0x00000004u;
static constexpr uint32_t kRdecodeFlagTargetBuf      = 0x00000008u;
static constexpr uint32_t kRdecodeFlagItScalingBuf   = 0x00000200u;
static constexpr uint32_t kRdecodeFlagContextBuf     = 0x00000800u;
static constexpr uint32_t kRdecodeFlagSessionCtxBuf  = 0x00100000u;

static constexpr uint32_t kRdecodeMsgCreate          = 0x00000000u;
static constexpr uint32_t kRdecodeMsgDecode          = 0x00000001u;
static constexpr uint32_t kRdecodeMsgDestroy         = 0x00000002u;

static constexpr uint32_t kRdecodeMessageCreate      = 0x00000001u;
static constexpr uint32_t kRdecodeMessageDecode      = 0x00000002u;
static constexpr uint32_t kRdecodeMessageAvc         = 0x00000006u;

static constexpr uint32_t kRdecodeCodecH264Perf      = 0x00000007u;
static constexpr uint32_t kRdecodeCodecH265          = 0x00000010u;

static constexpr uint32_t kRdecodeAddrlibSelGfx11    = 0x00000003u;
static constexpr uint32_t kRdecodeSessionCtxSize     = 128u * 1024u;
static constexpr uint32_t kEmbeddedItOffset          = 8192u;

struct RvcnDecodeBuffer {
    uint32_t valid_buf_flag;
    uint32_t msg_buffer_address_hi;
    uint32_t msg_buffer_address_lo;
    uint32_t dpb_buffer_address_hi;
    uint32_t dpb_buffer_address_lo;
    uint32_t target_buffer_address_hi;
    uint32_t target_buffer_address_lo;
    uint32_t session_context_buffer_address_hi;
    uint32_t session_context_buffer_address_lo;
    uint32_t bitstream_buffer_address_hi;
    uint32_t bitstream_buffer_address_lo;
    uint32_t context_buffer_address_hi;
    uint32_t context_buffer_address_lo;
    uint32_t feedback_buffer_address_hi;
    uint32_t feedback_buffer_address_lo;
    uint32_t luma_hist_buffer_address_hi;
    uint32_t luma_hist_buffer_address_lo;
    uint32_t prob_tbl_buffer_address_hi;
    uint32_t prob_tbl_buffer_address_lo;
    uint32_t sclr_coeff_buffer_address_hi;
    uint32_t sclr_coeff_buffer_address_lo;
    uint32_t it_sclr_table_buffer_address_hi;
    uint32_t it_sclr_table_buffer_address_lo;
    uint32_t sclr_target_buffer_address_hi;
    uint32_t sclr_target_buffer_address_lo;
    uint32_t subsample_hi;
    uint32_t subsample_lo;
    uint32_t mpeg2_pic_param_buffer_address_hi;
    uint32_t mpeg2_pic_param_buffer_address_lo;
    uint32_t mpeg2_mb_control_buffer_address_hi;
    uint32_t mpeg2_mb_control_buffer_address_lo;
    uint32_t mpeg2_idct_coeff_buffer_address_hi;
    uint32_t mpeg2_idct_coeff_buffer_address_lo;
};
static_assert(sizeof(RvcnDecodeBuffer) == 33u * 4u, "RvcnDecodeBuffer must be 33 dwords");

struct RvcnDecMessageIndex {
    uint32_t message_id;
    uint32_t offset;
    uint32_t size;
    uint32_t filled;
};

struct RvcnDecMessageHeader {
    uint32_t header_size;
    uint32_t total_size;
    uint32_t num_buffers;
    uint32_t msg_type;
    uint32_t stream_handle;
    uint32_t status_report_feedback_number;
    RvcnDecMessageIndex index[1];
};
static_assert(sizeof(RvcnDecMessageHeader) == 0x28u, "RvcnDecMessageHeader must be 40 bytes");

struct RvcnDecMessageCreate {
    uint32_t stream_type;
    uint32_t session_flags;
    uint32_t width_in_samples;
    uint32_t height_in_samples;
};

struct RvcnDecMessageDecode {
    uint32_t stream_type;
    uint32_t decode_flags;
    uint32_t width_in_samples;
    uint32_t height_in_samples;

    uint32_t bsd_size;
    uint32_t dpb_size;
    uint32_t dt_size;
    uint32_t sct_size;
    uint32_t sc_coeff_size;
    uint32_t hw_ctxt_size;
    uint32_t sw_ctxt_size;
    uint32_t pic_param_size;
    uint32_t mb_cntl_size;
    uint32_t reserved0[4];
    uint32_t decode_buffer_flags;

    uint32_t db_pitch;
    uint32_t db_aligned_height;
    uint32_t db_tiling_mode;
    uint32_t db_swizzle_mode;
    uint32_t db_array_mode;
    uint32_t db_field_mode;
    uint32_t db_surf_tile_config;

    uint32_t dt_pitch;
    uint32_t dt_uv_pitch;
    uint32_t dt_tiling_mode;
    uint32_t dt_swizzle_mode;
    uint32_t dt_array_mode;
    uint32_t dt_field_mode;
    uint32_t dt_out_format;
    uint32_t dt_surf_tile_config;
    uint32_t dt_uv_surf_tile_config;
    uint32_t dt_luma_top_offset;
    uint32_t dt_luma_bottom_offset;
    uint32_t dt_chroma_top_offset;
    uint32_t dt_chroma_bottom_offset;
    uint32_t dt_chromaV_top_offset;
    uint32_t dt_chromaV_bottom_offset;

    uint32_t mif_wrc_en;
    uint32_t db_pitch_uv;

    uint8_t reserved1[20];
};

struct RadeonMvcElement {
    uint16_t viewOrderIndex;
    uint16_t viewId;
    uint16_t numOfAnchorRefsInL0;
    uint16_t viewIdOfAnchorRefsInL0[15];
    uint16_t numOfAnchorRefsInL1;
    uint16_t viewIdOfAnchorRefsInL1[15];
    uint16_t numOfNonAnchorRefsInL0;
    uint16_t viewIdOfNonAnchorRefsInL0[15];
    uint16_t numOfNonAnchorRefsInL1;
    uint16_t viewIdOfNonAnchorRefsInL1[15];
};

struct RvcnDecMessageAvc {
    uint32_t profile;
    uint32_t level;
    uint32_t sps_info_flags;
    uint32_t pps_info_flags;
    uint8_t chroma_format;
    uint8_t bit_depth_luma_minus8;
    uint8_t bit_depth_chroma_minus8;
    uint8_t log2_max_frame_num_minus4;

    uint8_t pic_order_cnt_type;
    uint8_t log2_max_pic_order_cnt_lsb_minus4;
    uint8_t num_ref_frames;
    uint8_t reserved_8bit;

    int8_t pic_init_qp_minus26;
    int8_t pic_init_qs_minus26;
    int8_t chroma_qp_index_offset;
    int8_t second_chroma_qp_index_offset;

    uint8_t num_slice_groups_minus1;
    uint8_t slice_group_map_type;
    uint8_t num_ref_idx_l0_active_minus1;
    uint8_t num_ref_idx_l1_active_minus1;

    uint16_t slice_group_change_rate_minus1;
    uint16_t reserved_16bit_1;

    uint8_t scaling_list_4x4[6][16];
    uint8_t scaling_list_8x8[2][64];

    uint32_t frame_num;
    uint32_t frame_num_list[16];
    int32_t curr_field_order_cnt_list[2];
    int32_t field_order_cnt_list[16][2];

    uint32_t decoded_pic_idx;
    uint32_t curr_pic_ref_frame_num;
    uint8_t ref_frame_list[16];

    uint32_t reserved[122];

    struct {
        uint32_t numViews;
        uint32_t viewId0;
        RadeonMvcElement mvcElements[1];
    } mvc;

    uint16_t non_existing_frame_flags;
    uint32_t used_for_reference_flags;
};

struct RvcnDecAvcIts {
    uint8_t scaling_list_4x4[6][16];
    uint8_t scaling_list_8x8[2][64];
};

struct RvcnDecFeatureIndex {
    uint32_t feature_id;
    uint32_t offset;
    uint32_t size;
    uint32_t filled;
};

struct RvcnDecFeedbackHeader {
    uint32_t header_size;
    uint32_t total_size;
    uint32_t num_buffers;
    uint32_t status_report_feedback_number;
    uint32_t status;
    uint32_t value;
    uint32_t errorBits;
    RvcnDecFeatureIndex index[1];
};

static inline uint32_t alignUp(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

static uint64_t nowUs() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer / tb.denom) / 1000ull;
}

// ---- Lightweight H.264 EBSP -> RBSP + Exp-Golomb Bit Reader ----

static std::vector<uint8_t> nalToRbsp(const uint8_t *nal, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(len);
    size_t i = 0;
    while (i < len) {
        if (i + 2 < len && nal[i] == 0x00 && nal[i + 1] == 0x00 && nal[i + 2] == 0x03) {
            out.push_back(0x00);
            out.push_back(0x00);
            i += 3;
        } else {
            out.push_back(nal[i++]);
        }
    }
    return out;
}

struct BitReader {
    const uint8_t *data{nullptr};
    size_t sizeBytes{0};
    size_t bitPos{0};

    bool eof() const { return bitPos >= sizeBytes * 8u; }
    uint32_t readBits(uint32_t n) {
        uint32_t v = 0;
        for (uint32_t i = 0; i < n; i++) {
            v <<= 1;
            if (bitPos < sizeBytes * 8u) {
                v |= (data[bitPos >> 3] >> (7u - (bitPos & 7u))) & 1u;
                bitPos++;
            }
        }
        return v;
    }
    uint32_t readUe() {
        uint32_t zeros = 0;
        while (!eof() && readBits(1) == 0 && zeros < 31u) zeros++;
        if (zeros == 0) return 0;
        return ((1u << zeros) - 1u) + readBits(zeros);
    }
    int32_t readSe() {
        const uint32_t u = readUe();
        return (u & 1u) ? static_cast<int32_t>((u + 1u) >> 1) : -static_cast<int32_t>(u >> 1);
    }
};

static void skipScalingList(BitReader &br, uint32_t sizeOfList) {
    int32_t lastScale = 8, nextScale = 8;
    for (uint32_t j = 0; j < sizeOfList; j++) {
        if (nextScale != 0) {
            int32_t delta = br.readSe();
            nextScale = (lastScale + delta + 256) % 256;
        }
        lastScale = (nextScale == 0) ? lastScale : nextScale;
    }
}

static bool parseSpsNal(const uint8_t *nal, size_t len, VcnH264Sps &out) {
    if (!nal || len < 4) return false;
    auto rbsp = nalToRbsp(nal + 1, len - 1);
    BitReader br{rbsp.data(), rbsp.size(), 0};
    VcnH264Sps s{};
    s.profileIdc = static_cast<uint8_t>(br.readBits(8));
    (void)br.readBits(8); // constraint flags
    s.levelIdc = static_cast<uint8_t>(br.readBits(8));
    (void)br.readUe(); // seq_parameter_set_id

    s.chromaFormatIdc = 1;
    if (s.profileIdc == 100 || s.profileIdc == 110 || s.profileIdc == 122 || s.profileIdc == 244 ||
        s.profileIdc == 44 || s.profileIdc == 83 || s.profileIdc == 86 || s.profileIdc == 118 || s.profileIdc == 128) {
        s.chromaFormatIdc = static_cast<uint8_t>(br.readUe());
        if (s.chromaFormatIdc == 3) (void)br.readBits(1);
        s.bitDepthLumaMinus8 = static_cast<uint8_t>(br.readUe());
        s.bitDepthChromaMinus8 = static_cast<uint8_t>(br.readUe());
        (void)br.readBits(1); // qpprime_y_zero_transform_bypass_flag
        if (br.readBits(1)) { // seq_scaling_matrix_present_flag
            const uint32_t nLists = (s.chromaFormatIdc != 3) ? 8u : 12u;
            for (uint32_t i = 0; i < nLists; i++) {
                if (br.readBits(1)) skipScalingList(br, (i < 6u) ? 16u : 64u);
            }
        }
    }

    s.log2MaxFrameNumMinus4 = static_cast<uint8_t>(br.readUe());
    s.picOrderCntType = static_cast<uint8_t>(br.readUe());
    if (s.picOrderCntType == 0) {
        s.log2MaxPicOrderCntLsbMinus4 = static_cast<uint8_t>(br.readUe());
    } else if (s.picOrderCntType == 1) {
        s.deltaPicOrderAlwaysZeroFlag = static_cast<uint8_t>(br.readBits(1));
        (void)br.readSe();
        (void)br.readSe();
        const uint32_t nRef = br.readUe();
        for (uint32_t i = 0; i < nRef && i < 256u; i++) (void)br.readSe();
    }
    s.maxNumRefFrames = static_cast<uint8_t>(br.readUe());
    s.gapsInFrameNumValueAllowedFlag = static_cast<uint8_t>(br.readBits(1));
    const uint32_t picWInMbsM1 = br.readUe();
    const uint32_t picHInMapUnitsM1 = br.readUe();
    s.frameMbsOnlyFlag = static_cast<uint8_t>(br.readBits(1));
    if (!s.frameMbsOnlyFlag) s.mbAdaptiveFrameFieldFlag = static_cast<uint8_t>(br.readBits(1));
    s.direct8x8InferenceFlag = static_cast<uint8_t>(br.readBits(1));

    uint32_t cropL = 0, cropR = 0, cropT = 0, cropB = 0;
    if (br.readBits(1)) {
        cropL = br.readUe();
        cropR = br.readUe();
        cropT = br.readUe();
        cropB = br.readUe();
    }
    const uint32_t rawW = (picWInMbsM1 + 1u) * 16u;
    const uint32_t rawH = (2u - s.frameMbsOnlyFlag) * (picHInMapUnitsM1 + 1u) * 16u;
    const uint32_t subX = (s.chromaFormatIdc == 1 || s.chromaFormatIdc == 2) ? 2u : 1u;
    const uint32_t subY = (s.chromaFormatIdc == 1) ? 2u : 1u;
    const uint32_t cropUnitX = subX;
    const uint32_t cropUnitY = subY * (2u - s.frameMbsOnlyFlag);
    s.width = (rawW > (cropL + cropR) * cropUnitX) ? (rawW - (cropL + cropR) * cropUnitX) : rawW;
    s.height = (rawH > (cropT + cropB) * cropUnitY) ? (rawH - (cropT + cropB) * cropUnitY) : rawH;
    s.valid = (s.width > 0 && s.height > 0);
    out = s;
    return s.valid;
}

static bool parsePpsNal(const uint8_t *nal, size_t len, VcnH264Pps &out) {
    if (!nal || len < 2) return false;
    auto rbsp = nalToRbsp(nal + 1, len - 1);
    BitReader br{rbsp.data(), rbsp.size(), 0};
    VcnH264Pps p{};
    (void)br.readUe(); // pps_id
    (void)br.readUe(); // sps_id
    p.entropyCodingModeFlag = static_cast<uint8_t>(br.readBits(1));
    p.bottomFieldPicOrderInFramePresentFlag = static_cast<uint8_t>(br.readBits(1));
    p.numSliceGroupsMinus1 = static_cast<uint8_t>(br.readUe());
    if (p.numSliceGroupsMinus1 > 0) {
        p.sliceGroupMapType = static_cast<uint8_t>(br.readUe());
    }
    p.numRefIdxL0DefaultActiveMinus1 = static_cast<uint8_t>(br.readUe());
    p.numRefIdxL1DefaultActiveMinus1 = static_cast<uint8_t>(br.readUe());
    p.weightedPredFlag = static_cast<uint8_t>(br.readBits(1));
    p.weightedBipredIdc = static_cast<uint8_t>(br.readBits(2));
    p.picInitQpMinus26 = static_cast<int8_t>(br.readSe());
    p.picInitQsMinus26 = static_cast<int8_t>(br.readSe());
    p.chromaQpIndexOffset = static_cast<int8_t>(br.readSe());
    p.deblockingFilterControlPresentFlag = static_cast<uint8_t>(br.readBits(1));
    p.constrainedIntraPredFlag = static_cast<uint8_t>(br.readBits(1));
    p.redundantPicCntPresentFlag = static_cast<uint8_t>(br.readBits(1));
    // Check if more_rbsp_data (High profile transform_8x8_mode_flag + second_chroma_qp_index_offset)
    if (br.bitPos + 8u < br.sizeBytes * 8u) {
        p.transform8x8ModeFlag = static_cast<uint8_t>(br.readBits(1));
        if (br.readBits(1)) { // pic_scaling_matrix_present_flag
            const uint32_t nLists = 6u + (p.transform8x8ModeFlag ? 2u : 0u);
            for (uint32_t i = 0; i < nLists; i++) {
                if (br.readBits(1)) skipScalingList(br, (i < 6u) ? 16u : 64u);
            }
        }
        p.secondChromaQpIndexOffset = static_cast<int8_t>(br.readSe());
    } else {
        p.secondChromaQpIndexOffset = p.chromaQpIndexOffset;
    }
    p.valid = true;
    out = p;
    return true;
}

struct ParsedSliceInfo {
    bool valid{false};
    bool isIdr{false};
    bool isRef{false};
    uint32_t sliceType{0};
    uint32_t frameNum{0};
    int32_t poc{0};
};

static bool parseSliceHeader(const uint8_t *nal, size_t len, const VcnH264Sps &sps, const VcnH264Pps &pps, ParsedSliceInfo &out) {
    if (!nal || len < 2 || !sps.valid || !pps.valid) return false;
    const uint8_t nalHeader = nal[0];
    const uint8_t nalRefIdc = (nalHeader >> 5) & 3u;
    const uint8_t nalType = nalHeader & 0x1Fu;
    if (nalType != 1 && nalType != 5) return false;
    auto rbsp = nalToRbsp(nal + 1, std::min<size_t>(len - 1, 64));
    BitReader br{rbsp.data(), rbsp.size(), 0};
    (void)br.readUe(); // first_mb_in_slice
    const uint32_t st = br.readUe() % 5u;
    (void)br.readUe(); // pps_id
    const uint32_t frameNum = br.readBits(sps.log2MaxFrameNumMinus4 + 4u);
    if (!sps.frameMbsOnlyFlag) {
        if (br.readBits(1)) (void)br.readBits(1);
    }
    if (nalType == 5) (void)br.readUe(); // idr_pic_id
    int32_t poc = static_cast<int32_t>(frameNum * 2u);
    if (sps.picOrderCntType == 0) {
        poc = static_cast<int32_t>(br.readBits(sps.log2MaxPicOrderCntLsbMinus4 + 4u));
    }
    out.valid = true;
    out.isIdr = (nalType == 5);
    out.isRef = (nalRefIdc != 0);
    out.sliceType = st;
    out.frameNum = frameNum;
    out.poc = poc;
    return true;
}

static uint32_t buildVcn4DecodeIb(uint32_t *ib, const RvcnDecodeBuffer &db) {
    // Exact VCN 4.0.2 unified queue packet layout (verified in PhxKernelBringup.h):
    // [0..3]:   RADEON_VCN_SIGNATURE (size=16, type=0x30000002, checksum, payload_dw)
    // [4..7]:   RADEON_VCN_ENGINE_INFO (size=16, type=0x30000001, engine=DECODE(3), total_bytes)
    // [8..9]:   rvcn_decode_ib_package_t (size=140, type=RDECODE_IB_PARAM_DECODE_BUFFER(1))
    // [10..42]: RvcnDecodeBuffer (33 dwords)
    const uint32_t packDw = 4u + 2u + 33u; // 39 dwords
    ib[0] = kVcnSignatureSize;
    ib[1] = kVcnSignature;
    ib[2] = 0u; // checksum patched below
    ib[3] = packDw;

    ib[4] = kVcnEngineInfoSize;
    ib[5] = kVcnEngineInfo;
    ib[6] = kVcnEngineTypeDecode;
    ib[7] = packDw * 4u;

    ib[8] = sizeof(RvcnDecodeBuffer) + 8u;
    ib[9] = kRdecodeIbParamDecodeBuf;
    std::memcpy(ib + 10u, &db, sizeof(RvcnDecodeBuffer));

    uint32_t csum = 0;
    for (uint32_t i = 0; i < packDw; i++) csum += ib[4u + i];
    ib[2] = csum;
    return 4u + packDw; // 43 dwords
}

} // namespace

PhxVcnDecoder::PhxVcnDecoder() = default;
PhxVcnDecoder::~PhxVcnDecoder() { shutdown(); }

bool PhxVcnDecoder::allocBo(uint64_t size, uint32_t flags, Bo &out, std::string &errOut) {
    PhxAllocBoIn in{};
    in.size = (size + 4095ull) & ~4095ull;
    in.align = 4096ull;
    in.flags = flags;
    PhxAllocBoOut boOut{};
    size_t osz = sizeof(boOut);
    kern_return_t kr = IOConnectCallStructMethod(conn_, PHX_UC_ALLOC_BO, &in, sizeof(in), &boOut, &osz);
    if (kr != KERN_SUCCESS) {
        errOut = "PHX_UC_ALLOC_BO failed";
        return false;
    }
    mach_vm_address_t addr = 0;
    mach_vm_size_t msize = 0;
    kr = IOConnectMapMemory64(conn_, boOut.mmap_type, mach_task_self(), &addr, &msize, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) {
        uint64_t h = boOut.bo_handle;
        IOConnectCallScalarMethod(conn_, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
        errOut = "IOConnectMapMemory64 failed";
        return false;
    }
    out.handle = boOut.bo_handle;
    out.gpuVa  = boOut.gpu_va;
    out.cpuPtr = reinterpret_cast<void *>(addr);
    out.size   = boOut.size;
    return true;
}

void PhxVcnDecoder::freeBo(Bo &bo) {
    if (!bo.handle) return;
    if (bo.cpuPtr && conn_)
        IOConnectUnmapMemory64(conn_, bo.handle, mach_task_self(), reinterpret_cast<mach_vm_address_t>(bo.cpuPtr));
    if (conn_) {
        uint64_t h = bo.handle;
        IOConnectCallScalarMethod(conn_, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
    }
    bo = {};
}

bool PhxVcnDecoder::submitVcnIb(uint64_t ibVa, uint32_t ndw, uint32_t timeoutUs, std::string &errOut) {
    PhxSubmitIn sin{};
    sin.ring = PHX_RING_VCN;
    sin.num_ibs = 1;
    sin.ibs[0].gpu_va = ibVa;
    sin.ibs[0].ndw = ndw;
    PhxSubmitOut sout{};
    size_t sosz = sizeof(sout);
    if (IOConnectCallStructMethod(conn_, PHX_UC_SUBMIT, &sin, sizeof(sin), &sout, &sosz) != KERN_SUCCESS) {
        errOut = "PHX_UC_SUBMIT(PHX_RING_VCN) failed";
        return false;
    }
    PhxWaitFenceIn win{};
    win.ring = PHX_RING_VCN;
    win.timeout_us = timeoutUs;
    win.fence_seq = sout.fence_seq;
    PhxWaitFenceOut wout{};
    size_t wosz = sizeof(wout);
    kern_return_t kr = IOConnectCallStructMethod(conn_, PHX_UC_WAIT_FENCE, &win, sizeof(win), &wout, &wosz);
    if (kr != KERN_SUCCESS || wout.timed_out != 0) {
        errOut = "PHX_UC_WAIT_FENCE(PHX_RING_VCN) timed out";
        return false;
    }
    return true;
}

bool PhxVcnDecoder::sendCreateDestroy(bool isCreate, std::string &errOut) {
    uint8_t *emb = static_cast<uint8_t *>(embeddedBo_.cpuPtr);
    std::memset(emb, 0, 4096u);
    auto *hdr = reinterpret_cast<RvcnDecMessageHeader *>(emb);
    hdr->header_size = sizeof(RvcnDecMessageHeader);
    hdr->stream_handle = streamHandle_;
    hdr->status_report_feedback_number = 0;

    if (isCreate) {
        hdr->total_size = sizeof(RvcnDecMessageHeader) + sizeof(RvcnDecMessageCreate);
        hdr->num_buffers = 1;
        hdr->msg_type = kRdecodeMsgCreate;
        hdr->index[0].message_id = kRdecodeMessageCreate;
        hdr->index[0].offset = sizeof(RvcnDecMessageHeader);
        hdr->index[0].size = sizeof(RvcnDecMessageCreate);
        hdr->index[0].filled = 0;
        auto *cr = reinterpret_cast<RvcnDecMessageCreate *>(emb + sizeof(RvcnDecMessageHeader));
        cr->stream_type = (codec_ == VcnCodec::HEVC) ? kRdecodeCodecH265 : kRdecodeCodecH264Perf;
        cr->session_flags = 0;
        cr->width_in_samples = maxWidth_;
        cr->height_in_samples = maxHeight_;
    } else {
        hdr->total_size = sizeof(RvcnDecMessageHeader);
        hdr->num_buffers = 0;
        hdr->msg_type = kRdecodeMsgDestroy;
    }

    RvcnDecodeBuffer db{};
    db.valid_buf_flag = kRdecodeFlagMsgBuf | kRdecodeFlagSessionCtxBuf;
    db.msg_buffer_address_hi = static_cast<uint32_t>(embeddedBo_.gpuVa >> 32);
    db.msg_buffer_address_lo = static_cast<uint32_t>(embeddedBo_.gpuVa);
    db.session_context_buffer_address_hi = static_cast<uint32_t>(sessionBo_.gpuVa >> 32);
    db.session_context_buffer_address_lo = static_cast<uint32_t>(sessionBo_.gpuVa);

    const uint32_t ndw = buildVcn4DecodeIb(static_cast<uint32_t *>(ibBo_.cpuPtr), db);
    return submitVcnIb(ibBo_.gpuVa, ndw, 2000000u, errOut);
}

bool PhxVcnDecoder::init(VcnCodec codec, uint32_t maxWidth, uint32_t maxHeight, uint32_t maxRefs, std::string &errOut) {
    shutdown();
    codec_ = codec;
    maxWidth_ = alignUp(std::max<uint32_t>(maxWidth, 64u), 16u);
    maxHeight_ = alignUp(std::max<uint32_t>(maxHeight, 64u), 16u);
    maxRefs_ = std::clamp<uint32_t>(maxRefs, 2u, 16u);

    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(PHX_GPU_SERVICE_NAME));
    if (!svc) { errOut = "PhxGPUDevice service not found"; return false; }
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn_);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS || !conn_) { errOut = "IOServiceOpen(PhxGPUDevice) failed"; return false; }

    PhxGpuInfo info{};
    size_t isz = sizeof(info);
    if (IOConnectCallStructMethod(conn_, PHX_UC_GET_INFO, nullptr, 0, &info, &isz) != KERN_SUCCESS ||
        (info.ring_mask & PHX_RING_MASK_VCN) == 0) {
        errOut = "PHX_RING_VCN is not ready on PhxGPUDevice";
        shutdown();
        return false;
    }

    // Linear NV12 target + TIER0 DPB + AVC HW context sizing (VCN 4.0.2, Mesa ac_vcn_dec.c)
    yPitch_ = alignUp(maxWidth_, 256u);
    alignedH_ = alignUp(maxHeight_, 64u);
    dtSize_ = yPitch_ * alignedH_ + yPitch_ * (alignedH_ / 2u);
    const uint32_t dpbAlign = 32u;
    const uint32_t dpbImg = alignUp(alignUp(maxWidth_, dpbAlign) * alignUp(maxHeight_, dpbAlign) * 3u / 2u, 1024u);
    dpbSize_ = dpbImg * (maxRefs_ + 2u);
    const uint32_t widthInMb  = alignUp(maxWidth_, 16u) / 16u;
    const uint32_t heightInMb = alignUp(alignUp(maxHeight_, 16u) / 16u, 2u);
    hwCtxSize_ = (maxRefs_ + 2u) * alignUp(widthInMb * heightInMb * 192u, 256u);

    const uint32_t kFlags = PHX_BO_HOST_COHERENT | PHX_BO_UNCACHED;
    if (!allocBo(4096u, kFlags, ibBo_, errOut) ||
        !allocBo(kRdecodeSessionCtxSize + hwCtxSize_, kFlags, sessionBo_, errOut) ||
        !allocBo(16384u, kFlags, embeddedBo_, errOut) ||
        !allocBo(dpbSize_, kFlags, dpbBo_, errOut) ||
        !allocBo(dtSize_, kFlags, targetBo_, errOut) ||
        !allocBo(4u * 1024u * 1024u, kFlags, bitstreamBo_, errOut)) {
        shutdown();
        return false;
    }
    std::memset(sessionBo_.cpuPtr, 0, kRdecodeSessionCtxSize + hwCtxSize_);

    if (!sendCreateDestroy(true, errOut)) {
        shutdown();
        return false;
    }
    dpbSlots_.clear();
    nextDpbIdx_ = 0;
    initialized_ = true;
    return true;
}

void PhxVcnDecoder::shutdown() {
    if (initialized_ && conn_) {
        std::string ignored;
        (void)sendCreateDestroy(false, ignored);
    }
    initialized_ = false;
    freeBo(bitstreamBo_);
    freeBo(targetBo_);
    freeBo(dpbBo_);
    freeBo(embeddedBo_);
    freeBo(sessionBo_);
    freeBo(ibBo_);
    if (conn_) {
        IOServiceClose(conn_);
        conn_ = 0;
    }
}

bool PhxVcnDecoder::setH264Sps(const uint8_t *nal, size_t len, std::string &errOut) {
    if (!parseSpsNal(nal, len, sps_)) { errOut = "Failed to parse H.264 SPS"; return false; }
    return true;
}

bool PhxVcnDecoder::setH264Pps(const uint8_t *nal, size_t len, std::string &errOut) {
    if (!parsePpsNal(nal, len, pps_)) { errOut = "Failed to parse H.264 PPS"; return false; }
    return true;
}

bool PhxVcnDecoder::decodeH264Avcc(const uint8_t *avcc, size_t len, uint32_t nalLengthSize,
                                   VcnDecodedFrame &outFrame, std::string &errOut) {
    if (!avcc || len < nalLengthSize || (nalLengthSize != 1 && nalLengthSize != 2 && nalLengthSize != 4)) {
        errOut = "Invalid AVCC buffer";
        return false;
    }
    std::vector<uint8_t> annexB;
    annexB.reserve(len + 64u);
    size_t pos = 0;
    while (pos + nalLengthSize <= len) {
        uint32_t nlen = 0;
        for (uint32_t i = 0; i < nalLengthSize; i++) nlen = (nlen << 8) | avcc[pos + i];
        pos += nalLengthSize;
        if (nlen == 0 || pos + nlen > len) break;
        annexB.push_back(0x00); annexB.push_back(0x00); annexB.push_back(0x00); annexB.push_back(0x01);
        annexB.insert(annexB.end(), avcc + pos, avcc + pos + nlen);
        pos += nlen;
    }
    return decodeH264AccessUnit(annexB.data(), annexB.size(), outFrame, errOut);
}

bool PhxVcnDecoder::decodeH264AccessUnit(const uint8_t *annexB, size_t len, VcnDecodedFrame &outFrame, std::string &errOut) {
    if (!initialized_ || !annexB || len < 5) {
        errOut = "Decoder not initialized or empty bitstream";
        return false;
    }
    if (len + 16u > bitstreamBo_.size) {
        errOut = "Bitstream exceeds 4 MiB buffer";
        return false;
    }

    // Scan Annex-B NALUs for SPS/PPS updates and first VCL slice header
    ParsedSliceInfo sl{};
    auto findStart = [&](size_t from, size_t &scLen) -> size_t {
        for (size_t i = from; i + 3 <= len; i++) {
            if (annexB[i] == 0 && annexB[i + 1] == 0) {
                if (annexB[i + 2] == 1) { scLen = 3; return i; }
                if (i + 3 < len && annexB[i + 2] == 0 && annexB[i + 3] == 1) { scLen = 4; return i; }
            }
        }
        scLen = 0;
        return len;
    };

    size_t scLen = 0;
    size_t p = findStart(0, scLen);
    while (p < len) {
        const size_t nalStart = p + scLen;
        size_t nextScLen = 0;
        const size_t nextP = findStart(nalStart, nextScLen);
        if (nalStart < nextP) {
            const uint8_t nalType = annexB[nalStart] & 0x1Fu;
            if (nalType == 7) parseSpsNal(annexB + nalStart, nextP - nalStart, sps_);
            else if (nalType == 8) parsePpsNal(annexB + nalStart, nextP - nalStart, pps_);
            else if ((nalType == 1 || nalType == 5) && !sl.valid)
                parseSliceHeader(annexB + nalStart, nextP - nalStart, sps_, pps_, sl);
        }
        p = nextP;
        scLen = nextScLen;
    }

    if (!sps_.valid || !pps_.valid || !sl.valid) {
        errOut = "Missing valid H.264 SPS/PPS or VCL slice";
        return false;
    }

    if (sl.isIdr) {
        dpbSlots_.clear();
        nextDpbIdx_ = 0;
    }

    const uint8_t curDpbIdx = static_cast<uint8_t>(nextDpbIdx_ % maxRefs_);
    nextDpbIdx_ = static_cast<uint8_t>((curDpbIdx + 1u) % maxRefs_);

    // Copy Annex-B bitstream + 16 zero padding bytes (required by VCN bitstream DMA)
    std::memcpy(bitstreamBo_.cpuPtr, annexB, len);
    std::memset(static_cast<uint8_t *>(bitstreamBo_.cpuPtr) + len, 0, 16u);

    // Build VCN 4.0.2 decode message inside embeddedBo_
    uint8_t *emb = static_cast<uint8_t *>(embeddedBo_.cpuPtr);
    const uint32_t offDecode = sizeof(RvcnDecMessageHeader) + sizeof(RvcnDecMessageIndex);
    const uint32_t offCodec  = offDecode + sizeof(RvcnDecMessageDecode);
    const uint32_t totalMsg  = offCodec + sizeof(RvcnDecMessageAvc);
    std::memset(emb, 0, totalMsg);

    auto *hdr = reinterpret_cast<RvcnDecMessageHeader *>(emb);
    auto *idxCodec = reinterpret_cast<RvcnDecMessageIndex *>(emb + sizeof(RvcnDecMessageHeader));
    auto *dec = reinterpret_cast<RvcnDecMessageDecode *>(emb + offDecode);
    auto *avc = reinterpret_cast<RvcnDecMessageAvc *>(emb + offCodec);

    hdr->header_size = sizeof(RvcnDecMessageHeader);
    hdr->total_size = totalMsg;
    hdr->num_buffers = 2;
    hdr->msg_type = kRdecodeMsgDecode;
    hdr->stream_handle = streamHandle_;
    hdr->status_report_feedback_number = ++feedbackSeq_;
    hdr->index[0].message_id = kRdecodeMessageDecode;
    hdr->index[0].offset = offDecode;
    hdr->index[0].size = sizeof(RvcnDecMessageDecode);
    idxCodec->message_id = kRdecodeMessageAvc;
    idxCodec->offset = offCodec;
    idxCodec->size = sizeof(RvcnDecMessageAvc);

    const uint32_t w = sps_.width;
    const uint32_t h = sps_.height;
    const uint32_t yOff = 0u;
    const uint32_t uvOff = yPitch_ * alignedH_;

    dec->stream_type = kRdecodeCodecH264Perf;
    dec->decode_flags = 0u;
    dec->width_in_samples = w;
    dec->height_in_samples = h;
    dec->bsd_size = static_cast<uint32_t>(len);
    dec->dpb_size = dpbSize_;
    dec->dt_size = dtSize_;
    dec->hw_ctxt_size = hwCtxSize_;
    dec->sw_ctxt_size = kRdecodeSessionCtxSize;
    dec->db_pitch = alignUp(w, 32u);
    dec->db_pitch_uv = alignUp(w / 2u, 32u);
    dec->db_aligned_height = alignUp(h, 64u);
    dec->db_array_mode = kRdecodeAddrlibSelGfx11;
    dec->dt_pitch = yPitch_;
    dec->dt_uv_pitch = yPitch_ / 2u; // UV plane pitch in 2-byte (U,V) pixel elements
    dec->dt_tiling_mode = 0u;
    dec->dt_swizzle_mode = 0u; // SW_LINEAR NV12!
    dec->dt_array_mode = kRdecodeAddrlibSelGfx11;
    dec->dt_out_format = 0u;   // NV12
    dec->dt_luma_top_offset = yOff;
    dec->dt_chroma_top_offset = uvOff;
    dec->mif_wrc_en = 1u;

    // Fill AVC codec message (exact Mesa ac_vcn_dec.c build_avc_msg bit definitions)
    avc->profile = (sps_.profileIdc == 66) ? 0u : ((sps_.profileIdc == 77) ? 1u : 2u);
    avc->level = sps_.levelIdc;
    avc->sps_info_flags = (static_cast<uint32_t>(sps_.direct8x8InferenceFlag) << 0) |
                          (static_cast<uint32_t>(sps_.mbAdaptiveFrameFieldFlag) << 1) |
                          (static_cast<uint32_t>(sps_.frameMbsOnlyFlag) << 2) |
                          (static_cast<uint32_t>(sps_.deltaPicOrderAlwaysZeroFlag) << 3) |
                          (static_cast<uint32_t>(sps_.gapsInFrameNumValueAllowedFlag) << 5) |
                          (1u << 7); // EXTENSION_SUPPORT_FLAG
    avc->pps_info_flags = (static_cast<uint32_t>(pps_.transform8x8ModeFlag) << 0) |
                          (static_cast<uint32_t>(pps_.redundantPicCntPresentFlag) << 1) |
                          (static_cast<uint32_t>(pps_.constrainedIntraPredFlag) << 2) |
                          (static_cast<uint32_t>(pps_.deblockingFilterControlPresentFlag) << 3) |
                          (static_cast<uint32_t>(pps_.weightedBipredIdc & 3u) << 4) |
                          (static_cast<uint32_t>(pps_.weightedPredFlag) << 6) |
                          (static_cast<uint32_t>(pps_.bottomFieldPicOrderInFramePresentFlag) << 7) |
                          (static_cast<uint32_t>(pps_.entropyCodingModeFlag) << 8);
    avc->chroma_format = sps_.chromaFormatIdc;
    avc->bit_depth_luma_minus8 = sps_.bitDepthLumaMinus8;
    avc->bit_depth_chroma_minus8 = sps_.bitDepthChromaMinus8;
    avc->log2_max_frame_num_minus4 = sps_.log2MaxFrameNumMinus4;
    avc->pic_order_cnt_type = sps_.picOrderCntType;
    avc->log2_max_pic_order_cnt_lsb_minus4 = sps_.log2MaxPicOrderCntLsbMinus4;
    avc->num_ref_frames = std::max<uint8_t>(sps_.maxNumRefFrames, 1u);
    avc->pic_init_qp_minus26 = pps_.picInitQpMinus26;
    avc->pic_init_qs_minus26 = pps_.picInitQsMinus26;
    avc->chroma_qp_index_offset = pps_.chromaQpIndexOffset;
    avc->second_chroma_qp_index_offset = pps_.secondChromaQpIndexOffset;
    avc->num_slice_groups_minus1 = pps_.numSliceGroupsMinus1;
    avc->slice_group_map_type = pps_.sliceGroupMapType;
    avc->num_ref_idx_l0_active_minus1 = pps_.numRefIdxL0DefaultActiveMinus1;
    avc->num_ref_idx_l1_active_minus1 = pps_.numRefIdxL1DefaultActiveMinus1;
    avc->slice_group_change_rate_minus1 = pps_.sliceGroupChangeRateMinus1;

    // Default flat 16 scaling lists (standard H.264 default when scaling matrices are absent)
    std::memset(avc->scaling_list_4x4, 16, sizeof(avc->scaling_list_4x4));
    std::memset(avc->scaling_list_8x8, 16, sizeof(avc->scaling_list_8x8));
    auto *its = reinterpret_cast<RvcnDecAvcIts *>(emb + kEmbeddedItOffset);
    std::memset(its->scaling_list_4x4, 16, sizeof(its->scaling_list_4x4));
    std::memset(its->scaling_list_8x8, 16, sizeof(its->scaling_list_8x8));

    avc->frame_num = sl.frameNum;
    avc->curr_field_order_cnt_list[0] = sl.poc;
    avc->curr_field_order_cnt_list[1] = sl.poc;
    avc->decoded_pic_idx = curDpbIdx;
    avc->curr_pic_ref_frame_num = static_cast<uint32_t>(dpbSlots_.size());
    std::memset(avc->ref_frame_list, 0xFF, sizeof(avc->ref_frame_list));
    uint32_t refMask = 0u;
    for (size_t i = 0; i < dpbSlots_.size() && i < 16u; i++) {
        avc->frame_num_list[i] = dpbSlots_[i].frameNum;
        avc->field_order_cnt_list[i][0] = dpbSlots_[i].poc;
        avc->field_order_cnt_list[i][1] = dpbSlots_[i].poc;
        avc->ref_frame_list[i] = dpbSlots_[i].dpbIdx;
        refMask |= (3u << (i * 2u)); // both fields used as short-term reference
    }
    avc->used_for_reference_flags = refMask;

    // Populate VCN 4.0.2 decode buffer pointers (VCN >= 4.0 omits FEEDBACK_BUFFER and requires CONTEXT_BUFFER)
    const uint64_t itVa  = embeddedBo_.gpuVa + kEmbeddedItOffset;
    const uint64_t ctxVa = sessionBo_.gpuVa + kRdecodeSessionCtxSize;
    RvcnDecodeBuffer db{};
    db.valid_buf_flag = kRdecodeFlagSessionCtxBuf | kRdecodeFlagMsgBuf | kRdecodeFlagDpbBuf |
                        kRdecodeFlagContextBuf | kRdecodeFlagItScalingBuf |
                        kRdecodeFlagBitstreamBuf | kRdecodeFlagTargetBuf;
    db.session_context_buffer_address_hi = static_cast<uint32_t>(sessionBo_.gpuVa >> 32);
    db.session_context_buffer_address_lo = static_cast<uint32_t>(sessionBo_.gpuVa);
    db.msg_buffer_address_hi = static_cast<uint32_t>(embeddedBo_.gpuVa >> 32);
    db.msg_buffer_address_lo = static_cast<uint32_t>(embeddedBo_.gpuVa);
    db.dpb_buffer_address_hi = static_cast<uint32_t>(dpbBo_.gpuVa >> 32);
    db.dpb_buffer_address_lo = static_cast<uint32_t>(dpbBo_.gpuVa);
    db.context_buffer_address_hi = static_cast<uint32_t>(ctxVa >> 32);
    db.context_buffer_address_lo = static_cast<uint32_t>(ctxVa);
    db.it_sclr_table_buffer_address_hi = static_cast<uint32_t>(itVa >> 32);
    db.it_sclr_table_buffer_address_lo = static_cast<uint32_t>(itVa);
    db.bitstream_buffer_address_hi = static_cast<uint32_t>(bitstreamBo_.gpuVa >> 32);
    db.bitstream_buffer_address_lo = static_cast<uint32_t>(bitstreamBo_.gpuVa);
    db.target_buffer_address_hi = static_cast<uint32_t>(targetBo_.gpuVa >> 32);
    db.target_buffer_address_lo = static_cast<uint32_t>(targetBo_.gpuVa);

    dec->decode_buffer_flags = db.valid_buf_flag & ~kRdecodeFlagSessionCtxBuf;
    const uint32_t ndw = buildVcn4DecodeIb(static_cast<uint32_t *>(ibBo_.cpuPtr), db);

    const uint64_t t0 = nowUs();
    if (!submitVcnIb(ibBo_.gpuVa, ndw, 2000000u, errOut))
        return false;
    const uint64_t dtUs = nowUs() - t0;

    // Update DPB reference slots if this frame is a reference picture
    if (sl.isRef) {
        dpbSlots_.erase(std::remove_if(dpbSlots_.begin(), dpbSlots_.end(),
                                       [curDpbIdx](const RefSlot &r) { return r.dpbIdx == curDpbIdx; }),
                        dpbSlots_.end());
        dpbSlots_.push_back(RefSlot{true, sl.frameNum, sl.poc, curDpbIdx});
        while (dpbSlots_.size() > std::max<uint32_t>(sps_.maxNumRefFrames, 1u))
            dpbSlots_.erase(dpbSlots_.begin());
    }

    // Copy decoded linear NV12 frame out
    outFrame.width = w;
    outFrame.height = h;
    outFrame.yPitch = yPitch_;
    outFrame.uvPitch = yPitch_;
    outFrame.feedbackStatus = 0;
    outFrame.feedbackErrorBits = 0;
    outFrame.decodeUs = dtUs;

    const size_t yBytes = static_cast<size_t>(yPitch_) * h;
    const size_t uvBytes = static_cast<size_t>(yPitch_) * (h / 2u);
    outFrame.nv12.resize(yBytes + uvBytes);
    const uint8_t *tBase = static_cast<const uint8_t *>(targetBo_.cpuPtr);
    std::memcpy(outFrame.nv12.data(), tBase + yOff, yBytes);
    std::memcpy(outFrame.nv12.data() + yBytes, tBase + uvOff, uvBytes);
    return true;
}

} // namespace phx
