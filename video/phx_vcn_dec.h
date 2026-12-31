// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room AMD VCN 4.0.2 (Phoenix / Radeon 780M) Hardware Video Decoder.
// video/phx_vcn_dec.h
//
// Interfaces directly with PhxGPU.kext (PHX_RING_VCN unified queue, MMHUB 3.0.1 VMID 1..15)
// using public MIT-licensed AMD VCN 4.0 unified-queue decode firmware message definitions.
//
#ifndef PHX_VCN_DEC_H
#define PHX_VCN_DEC_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace phx {

enum class VcnCodec : uint32_t {
    H264 = 0,
    HEVC = 1,
};

struct VcnDecodedFrame {
    uint32_t width{0};
    uint32_t height{0};
    uint32_t yPitch{0};
    uint32_t uvPitch{0};
    uint32_t feedbackStatus{0};
    uint32_t feedbackErrorBits{0};
    uint64_t decodeUs{0};
    std::vector<uint8_t> nv12; // yPitch * height Y plane + uvPitch * (height/2) interleaved UV plane
};

struct VcnH264Sps {
    bool valid{false};
    uint8_t profileIdc{66};
    uint8_t levelIdc{31};
    uint8_t chromaFormatIdc{1};
    uint8_t bitDepthLumaMinus8{0};
    uint8_t bitDepthChromaMinus8{0};
    uint8_t log2MaxFrameNumMinus4{0};
    uint8_t picOrderCntType{0};
    uint8_t log2MaxPicOrderCntLsbMinus4{0};
    uint8_t deltaPicOrderAlwaysZeroFlag{0};
    uint8_t maxNumRefFrames{1};
    uint8_t gapsInFrameNumValueAllowedFlag{0};
    uint8_t frameMbsOnlyFlag{1};
    uint8_t mbAdaptiveFrameFieldFlag{0};
    uint8_t direct8x8InferenceFlag{1};
    uint32_t width{0};
    uint32_t height{0};
};

struct VcnH264Pps {
    bool valid{false};
    uint8_t entropyCodingModeFlag{0};
    uint8_t bottomFieldPicOrderInFramePresentFlag{0};
    uint8_t numSliceGroupsMinus1{0};
    uint8_t sliceGroupMapType{0};
    uint16_t sliceGroupChangeRateMinus1{0};
    uint8_t numRefIdxL0DefaultActiveMinus1{0};
    uint8_t numRefIdxL1DefaultActiveMinus1{0};
    uint8_t weightedPredFlag{0};
    uint8_t weightedBipredIdc{0};
    int8_t picInitQpMinus26{0};
    int8_t picInitQsMinus26{0};
    int8_t chromaQpIndexOffset{0};
    uint8_t deblockingFilterControlPresentFlag{1};
    uint8_t constrainedIntraPredFlag{0};
    uint8_t redundantPicCntPresentFlag{0};
    uint8_t transform8x8ModeFlag{0};
    int8_t secondChromaQpIndexOffset{0};
};

class PhxVcnDecoder {
public:
    PhxVcnDecoder();
    ~PhxVcnDecoder();

    PhxVcnDecoder(const PhxVcnDecoder &) = delete;
    PhxVcnDecoder &operator=(const PhxVcnDecoder &) = delete;

    // Open PhxGPUDevice, verify PHX_RING_VCN is active, allocate session/DPB/target BOs, and send VCN CREATE.
    bool init(VcnCodec codec, uint32_t maxWidth, uint32_t maxHeight, uint32_t maxRefs, std::string &errOut);
    void shutdown();

    // Parse raw H.264 SPS / PPS NAL units (without start code).
    bool setH264Sps(const uint8_t *nal, size_t len, std::string &errOut);
    bool setH264Pps(const uint8_t *nal, size_t len, std::string &errOut);

    // Decode one H.264 access unit (Annex-B with 00 00 00 01 start codes) into linear NV12 on VCN 4.0.2 hardware.
    // Automatically parses embedded SPS/PPS NALUs if present.
    bool decodeH264AccessUnit(const uint8_t *annexB, size_t len, VcnDecodedFrame &outFrame, std::string &errOut);

    // Decode one H.264 access unit in AVCC (4-byte big-endian length-prefixed NALUs) format.
    bool decodeH264Avcc(const uint8_t *avcc, size_t len, uint32_t nalLengthSize, VcnDecodedFrame &outFrame, std::string &errOut);

    uint32_t width() const { return maxWidth_; }
    uint32_t height() const { return maxHeight_; }
    bool isInitialized() const { return initialized_; }

private:
    struct Bo {
        uint32_t handle{0};
        uint64_t gpuVa{0};
        void    *cpuPtr{nullptr};
        uint64_t size{0};
    };

    bool allocBo(uint64_t size, uint32_t flags, Bo &out, std::string &errOut);
    void freeBo(Bo &bo);
    bool submitVcnIb(uint64_t ibVa, uint32_t ndw, uint32_t timeoutUs, std::string &errOut);
    bool sendCreateDestroy(bool isCreate, std::string &errOut);

    struct RefSlot {
        bool valid{false};
        uint32_t frameNum{0};
        int32_t poc{0};
        uint8_t dpbIdx{0};
    };

    uint32_t conn_{0};
    bool initialized_{false};
    VcnCodec codec_{VcnCodec::H264};
    uint32_t maxWidth_{0};
    uint32_t maxHeight_{0};
    uint32_t maxRefs_{4};
    uint32_t streamHandle_{0x1001u};
    uint32_t feedbackSeq_{0};
    uint32_t yPitch_{0};
    uint32_t alignedH_{0};
    uint32_t hwCtxSize_{0};
    uint32_t dpbSize_{0};
    uint32_t dtSize_{0};

    Bo ibBo_{};
    Bo sessionBo_{};
    Bo embeddedBo_{};
    Bo dpbBo_{};
    Bo targetBo_{};
    Bo bitstreamBo_{};

    VcnH264Sps sps_{};
    VcnH264Pps pps_{};
    std::vector<RefSlot> dpbSlots_;
    uint8_t nextDpbIdx_{0};
};

} // namespace phx

#endif // PHX_VCN_DEC_H
