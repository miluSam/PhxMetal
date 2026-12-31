// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room GFX11 (RDNA3) Texture & Color Buffer Pixel Format Table.
// Maps Metal MTLPixelFormat to AMD GFX11 IMG_FORMAT / CB_COLOR_INFO fields using exact
// Mesa amdgfxregs.h symbolic constants.
//
#ifndef PHX_MTL_FORMAT_H
#define PHX_MTL_FORMAT_H

#import <Metal/Metal.h>
#include "amd/common/amdgfxregs.h"
#include <stdint.h>

struct PhxFormatInfo {
    uint32_t bytesPerPixel;
    uint32_t imgFormat;     // GFX11 SQ_IMG_RSRC_WORD1.FORMAT (V_008F0C_GFX11_FORMAT_*)
    uint32_t cbFormat;      // GFX11 CB_COLOR_INFO.FORMAT (V_028C70_COLOR_*)
    uint32_t cbNumberType;  // V_028C70_NUMBER_*
    uint32_t cbCompSwap;    // V_028C70_SWAP_* (STD=RGBA, ALT=BGRA, STD_REV=ABGR, ALT_REV=ARGB/___X)
    uint8_t  swizzle[4];    // 0=0, 1=1, 4=X(R), 5=Y(G), 6=Z(B), 7=W(A)
    bool     isDepth;
    bool     isSrgb;
};

static inline PhxFormatInfo phxLookupPixelFormat(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatBGRA8Unorm:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_UNORM, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_ALT, {6, 5, 4, 7}, false, false };
        case MTLPixelFormatBGRA8Unorm_sRGB:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_SRGB, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_SRGB, V_028C70_SWAP_ALT, {6, 5, 4, 7}, false, true };
        case MTLPixelFormatRGBA8Unorm:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_UNORM, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA8Unorm_sRGB:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_SRGB, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_SRGB, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, true };
        case MTLPixelFormatRGBA8Snorm:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_SNORM, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_SNORM, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA8Uint:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_UINT, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA8Sint:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_SINT, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_SINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatBGR10A2Unorm: {
            const bool bgr = (fmt == MTLPixelFormatBGR10A2Unorm);
            return { 4, V_008F0C_GFX11_FORMAT_2_10_10_10_UNORM, V_028C70_COLOR_2_10_10_10,
                     V_028C70_NUMBER_UNORM, static_cast<uint32_t>(bgr ? V_028C70_SWAP_ALT : V_028C70_SWAP_STD),
                     { static_cast<uint8_t>(bgr ? 6 : 4), 5, static_cast<uint8_t>(bgr ? 4 : 6), 7 },
                     false, false };
        }
        case MTLPixelFormatRGBA16Float:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_FLOAT, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA16Unorm:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_UNORM, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA16Snorm:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_SNORM, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_SNORM, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatBGRA10_XR:
        case MTLPixelFormatBGRA10_XR_sRGB:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_UNORM, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_ALT, {6, 5, 4, 7}, false, fmt == MTLPixelFormatBGRA10_XR_sRGB };
        case MTLPixelFormatBGR10_XR:
        case MTLPixelFormatBGR10_XR_sRGB:
            return { 4, V_008F0C_GFX11_FORMAT_2_10_10_10_UNORM, V_028C70_COLOR_2_10_10_10,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_ALT, {6, 5, 4, 1}, false, fmt == MTLPixelFormatBGR10_XR_sRGB };
        case MTLPixelFormatRGBA32Float:
            return { 16, V_008F0C_GFX11_FORMAT_32_32_32_32_FLOAT, V_028C70_COLOR_32_32_32_32,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA32Uint:
            return { 16, V_008F0C_GFX11_FORMAT_32_32_32_32_UINT, V_028C70_COLOR_32_32_32_32,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA32Sint:
            return { 16, V_008F0C_GFX11_FORMAT_32_32_32_32_SINT, V_028C70_COLOR_32_32_32_32,
                     V_028C70_NUMBER_SINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA16Uint:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_UINT, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatRGBA16Sint:
            return { 8, V_008F0C_GFX11_FORMAT_16_16_16_16_SINT, V_028C70_COLOR_16_16_16_16,
                     V_028C70_NUMBER_SINT, V_028C70_SWAP_STD, {4, 5, 6, 7}, false, false };
        case MTLPixelFormatR8Unorm:
            return { 1, V_008F0C_GFX11_FORMAT_8_UNORM, V_028C70_COLOR_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatR8Uint:
            return { 1, V_008F0C_GFX11_FORMAT_8_UINT, V_028C70_COLOR_8,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatA8Unorm:
            return { 1, V_008F0C_GFX11_FORMAT_8_UNORM, V_028C70_COLOR_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_ALT_REV, {0, 0, 0, 4}, false, false };
        case MTLPixelFormatRG8Unorm:
            return { 2, V_008F0C_GFX11_FORMAT_8_8_UNORM, V_028C70_COLOR_8_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatRG8Uint:
            return { 2, V_008F0C_GFX11_FORMAT_8_8_UINT, V_028C70_COLOR_8_8,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatR16Unorm:
            return { 2, V_008F0C_GFX11_FORMAT_16_UNORM, V_028C70_COLOR_16,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatR16Uint:
            return { 2, V_008F0C_GFX11_FORMAT_16_UINT, V_028C70_COLOR_16,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatR16Float:
            return { 2, V_008F0C_GFX11_FORMAT_16_FLOAT, V_028C70_COLOR_16,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatRG16Unorm:
            return { 4, V_008F0C_GFX11_FORMAT_16_16_UNORM, V_028C70_COLOR_16_16,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatRG16Uint:
            return { 4, V_008F0C_GFX11_FORMAT_16_16_UINT, V_028C70_COLOR_16_16,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatRG16Float:
            return { 4, V_008F0C_GFX11_FORMAT_16_16_FLOAT, V_028C70_COLOR_16_16,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatR32Float:
            return { 4, V_008F0C_GFX11_FORMAT_32_FLOAT, V_028C70_COLOR_32,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatR32Uint:
            return { 4, V_008F0C_GFX11_FORMAT_32_UINT, V_028C70_COLOR_32,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatR32Sint:
            return { 4, V_008F0C_GFX11_FORMAT_32_SINT, V_028C70_COLOR_32,
                     V_028C70_NUMBER_SINT, V_028C70_SWAP_STD, {4, 0, 0, 1}, false, false };
        case MTLPixelFormatRG32Float:
            return { 8, V_008F0C_GFX11_FORMAT_32_32_FLOAT, V_028C70_COLOR_32_32,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatRG32Uint:
            return { 8, V_008F0C_GFX11_FORMAT_32_32_UINT, V_028C70_COLOR_32_32,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 5, 0, 1}, false, false };
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth32Float_Stencil8:
            return { 4, V_008F0C_GFX11_FORMAT_32_FLOAT, V_028C70_COLOR_32,
                     V_028C70_NUMBER_FLOAT, V_028C70_SWAP_STD, {4, 0, 0, 1}, true, false };
        case MTLPixelFormatDepth16Unorm:
            return { 2, V_008F0C_GFX11_FORMAT_16_UNORM, V_028C70_COLOR_16,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_STD, {4, 0, 0, 1}, true, false };
        case MTLPixelFormatStencil8:
        case MTLPixelFormatX32_Stencil8:
            return { 1, V_008F0C_GFX11_FORMAT_8_UINT, V_028C70_COLOR_8,
                     V_028C70_NUMBER_UINT, V_028C70_SWAP_STD, {4, 0, 0, 1}, true, false };
        default:
            return { 4, V_008F0C_GFX11_FORMAT_8_8_8_8_UNORM, V_028C70_COLOR_8_8_8_8,
                     V_028C70_NUMBER_UNORM, V_028C70_SWAP_ALT, {6, 5, 4, 7}, false, false };
    }
}

static inline PhxFormatInfo phxApplyTextureSwizzle(PhxFormatInfo fi, MTLTextureSwizzleChannels sw) {
    auto mapCh = [&](MTLTextureSwizzle s) -> uint8_t {
        switch (s) {
            case MTLTextureSwizzleZero:  return 0u;
            case MTLTextureSwizzleOne:   return 1u;
            case MTLTextureSwizzleRed:   return fi.swizzle[0];
            case MTLTextureSwizzleGreen: return fi.swizzle[1];
            case MTLTextureSwizzleBlue:  return fi.swizzle[2];
            case MTLTextureSwizzleAlpha: return fi.swizzle[3];
            default:                     return 0u;
        }
    };
    const uint8_t r = mapCh(sw.red), g = mapCh(sw.green), b = mapCh(sw.blue), a = mapCh(sw.alpha);
    fi.swizzle[0] = r; fi.swizzle[1] = g; fi.swizzle[2] = b; fi.swizzle[3] = a;
    return fi;
}

static inline void phxFillLinearImgDesc(uint32_t out[8], uint64_t gpuVa,
                                        uint32_t width, uint32_t height,
                                        uint32_t pitchPixels, const PhxFormatInfo &fi) {
    if (width == 0u) width = 1u;
    if (height == 0u) height = 1u;
    if (pitchPixels < width) pitchPixels = width;
    out[0] = static_cast<uint32_t>(gpuVa >> 8);
    out[1] = (static_cast<uint32_t>(gpuVa >> 40) & 0xFFu) |
             ((fi.imgFormat & 0x1FFu) << 20) |
             (((width - 1u) & 0x3u) << 30);
    out[2] = (((width - 1u) >> 2) & 0x3FFFu) |
             (((height - 1u) & 0xFFFFu) << 14);
    out[3] = (static_cast<uint32_t>(fi.swizzle[0]) << 0) |
             (static_cast<uint32_t>(fi.swizzle[1]) << 3) |
             (static_cast<uint32_t>(fi.swizzle[2]) << 6) |
             (static_cast<uint32_t>(fi.swizzle[3]) << 9) |
             (0u << 20) | // SW_LINEAR
             (9u << 28);  // SQ_RSRC_IMG_2D
    out[4] = ((pitchPixels - 1u) & 0x1FFFu) |
             ((((pitchPixels - 1u) >> 13) & 1u) << 13);
    out[5] = 0u;
    out[6] = 0u;
    out[7] = 0u;
}

// 3D linear texture packed as D stacked 2D slices of size W x H (total 2D height = H * D).
// Encodes (H, D) in word 7 (zeroed by air2aco before hardware texture instruction) for exact trilinear sampling.
static inline void phxFillLinear3DImgDesc(uint32_t out[8], uint64_t gpuVa,
                                          uint32_t width, uint32_t height, uint32_t depth,
                                          uint32_t pitchPixels, const PhxFormatInfo &fi) {
    if (height == 0u) height = 1u;
    if (depth == 0u) depth = 1u;
    phxFillLinearImgDesc(out, gpuVa, width, height * depth, pitchPixels, fi);
    out[7] = (depth & 0xFFFFu) | ((height & 0xFFFFu) << 16);
}

#endif // PHX_MTL_FORMAT_H
