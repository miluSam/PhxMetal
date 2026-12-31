// SPDX-License-Identifier: MIT
//
// PhxMetal — Standalone Radeon 780M VCN 4.0.2 Hardware H.264 Video Decode Verification Test.
// video/phx_vcn_test.mm
//
// Encodes a real 10-frame 1280x720 H.264 Baseline color-bar stream via macOS VideoToolbox
// (CPU encoder), then decodes every frame on AMD Radeon 780M VCN 4.0.2 hardware via
// PHX_RING_VCN and verifies pixel-accurate NV12 luma/chroma + decode latency.
//
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>

#include "phx_vcn_dec.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct EncodedAu {
    std::vector<uint8_t> annexB;
    bool isKey{false};
};

struct EncCtx {
    std::vector<EncodedAu> frames;
};

static void encCallback(void *refCon, void *, OSStatus status, VTEncodeInfoFlags, CMSampleBufferRef sbuf) {
    if (status != noErr || !sbuf) return;
    auto *ctx = static_cast<EncCtx *>(refCon);
    EncodedAu au{};

    CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sbuf);
    size_t psCount = 0;
    int nalLenSize = 4;
    if (fmt && CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, 0, nullptr, nullptr, &psCount, &nalLenSize) == noErr) {
        for (size_t i = 0; i < psCount; i++) {
            const uint8_t *psPtr = nullptr;
            size_t psLen = 0;
            if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, i, &psPtr, &psLen, nullptr, nullptr) == noErr && psPtr && psLen) {
                const uint8_t sc[4] = {0, 0, 0, 1};
                au.annexB.insert(au.annexB.end(), sc, sc + 4);
                au.annexB.insert(au.annexB.end(), psPtr, psPtr + psLen);
            }
        }
    }

    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sbuf);
    if (!bb) return;
    size_t totalLen = 0;
    char *dataPtr = nullptr;
    if (CMBlockBufferGetDataPointer(bb, 0, nullptr, &totalLen, &dataPtr) != noErr || !dataPtr) return;
    size_t pos = 0;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(dataPtr);
    while (pos + static_cast<size_t>(nalLenSize) <= totalLen) {
        uint32_t nlen = 0;
        for (int i = 0; i < nalLenSize; i++) nlen = (nlen << 8) | p[pos + i];
        pos += static_cast<size_t>(nalLenSize);
        if (nlen == 0 || pos + nlen > totalLen) break;
        const uint8_t nalType = p[pos] & 0x1Fu;
        if (nalType == 5) au.isKey = true;
        const uint8_t sc[4] = {0, 0, 0, 1};
        au.annexB.insert(au.annexB.end(), sc, sc + 4);
        au.annexB.insert(au.annexB.end(), p + pos, p + pos + nlen);
        pos += nlen;
    }
    ctx->frames.push_back(std::move(au));
}

int main() {
    @autoreleasepool {
        const uint32_t W = 1280, H = 720, kNumFrames = 10;
        // 4 vertical NV12 color bars (BT.709 limited range): White, Red, Green, Blue
        const uint8_t barY[4] = { 235,  63, 173,  32 };
        const uint8_t barU[4] = { 128, 102,  42, 240 };
        const uint8_t barV[4] = { 128, 240,  26, 118 };

        EncCtx encCtx{};
        VTCompressionSessionRef comp = nullptr;
        OSStatus st = VTCompressionSessionCreate(nullptr, W, H, kCMVideoCodecType_H264, nullptr, nullptr, nullptr,
                                                 encCallback, &encCtx, &comp);
        if (st != noErr || !comp) {
            std::fprintf(stderr, "VTCompressionSessionCreate failed: %d\n", (int)st);
            return 1;
        }
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_Baseline_AutoLevel);
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
        VTSessionSetProperty(comp, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
        VTCompressionSessionPrepareToEncodeFrames(comp);

        for (uint32_t f = 0; f < kNumFrames; f++) {
            CVPixelBufferRef pb = nullptr;
            CVPixelBufferCreate(nullptr, W, H, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, nullptr, &pb);
            CVPixelBufferLockBaseAddress(pb, 0);
            uint8_t *yDst = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
            uint8_t *uvDst = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
            const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
            const size_t uvStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    const uint32_t b = ((x / (W / 4)) + f) & 3u;
                    yDst[y * yStride + x] = barY[b];
                }
            }
            for (uint32_t y = 0; y < H / 2; y++) {
                for (uint32_t x = 0; x < W / 2; x++) {
                    const uint32_t b = (((x * 2) / (W / 4)) + f) & 3u;
                    uvDst[y * uvStride + x * 2 + 0] = barU[b];
                    uvDst[y * uvStride + x * 2 + 1] = barV[b];
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, 0);
            CMTime pts = CMTimeMake(f, 60);
            VTCompressionSessionEncodeFrame(comp, pb, pts, kCMTimeInvalid, nullptr, nullptr, nullptr);
            CVPixelBufferRelease(pb);
        }
        VTCompressionSessionCompleteFrames(comp, kCMTimeInvalid);
        VTCompressionSessionInvalidate(comp);
        CFRelease(comp);

        std::printf("Encoded %zu H.264 1280x720 frames (%zu bytes frame 0)\n",
                    encCtx.frames.size(), encCtx.frames.empty() ? 0 : encCtx.frames[0].annexB.size());

        phx::PhxVcnDecoder dec;
        std::string err;
        if (!dec.init(phx::VcnCodec::H264, W, H, 4, err)) {
            std::fprintf(stderr, "PhxVcnDecoder::init FAILED: %s\n", err.c_str());
            return 2;
        }

        uint64_t totalUs = 0;
        uint32_t passed = 0;
        for (size_t f = 0; f < encCtx.frames.size(); f++) {
            phx::VcnDecodedFrame out{};
            if (!dec.decodeH264AccessUnit(encCtx.frames[f].annexB.data(), encCtx.frames[f].annexB.size(), out, err)) {
                std::fprintf(stderr, "Frame %zu DECODE FAILED: %s\n", f, err.c_str());
                return 3;
            }
            totalUs += out.decodeUs;
            const uint8_t *yP = out.nv12.data();
            const uint8_t *uvP = out.nv12.data() + static_cast<size_t>(out.yPitch) * out.height;
            int maxDiff = 0;
            for (uint32_t b = 0; b < 4; b++) {
                const uint32_t sx = b * (W / 4) + (W / 8);
                const uint32_t sy = H / 2;
                const uint32_t expectBar = (b + static_cast<uint32_t>(f)) & 3u;
                const int gotY = yP[sy * out.yPitch + sx];
                const int gotU = uvP[(sy / 2) * out.uvPitch + (sx / 2) * 2 + 0];
                const int gotV = uvP[(sy / 2) * out.uvPitch + (sx / 2) * 2 + 1];
                maxDiff = std::max(maxDiff, std::abs(gotY - int(barY[expectBar])));
                maxDiff = std::max(maxDiff, std::abs(gotU - int(barU[expectBar])));
                maxDiff = std::max(maxDiff, std::abs(gotV - int(barV[expectBar])));
            }
            const bool ok = (out.feedbackStatus == 0 && out.feedbackErrorBits == 0 && maxDiff <= 8);
            if (ok) passed++;
            std::printf("  VCN4 HW frame %zu (%s, %zu B): status=%u err=0x%x maxYUVDiff=%d dt=%lluus [%s]\n",
                        f, encCtx.frames[f].isKey ? "IDR" : "P", encCtx.frames[f].annexB.size(),
                        out.feedbackStatus, out.feedbackErrorBits, maxDiff,
                        (unsigned long long)out.decodeUs, ok ? "PASS" : "FAIL");
        }
        const double avgUs = encCtx.frames.empty() ? 0.0 : (double(totalUs) / double(encCtx.frames.size()));
        std::printf("VCN 4.0.2 HW Decode Summary: %u/%zu passed, avg=%.1f us/frame (%.1f FPS @ 720p)\n",
                    passed, encCtx.frames.size(), avgUs, avgUs > 0.0 ? (1e6 / avgUs) : 0.0);
        return (passed == encCtx.frames.size() && passed > 0) ? 0 : 4;
    }
}
