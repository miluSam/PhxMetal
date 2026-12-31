//
//  air_compiler.h — Public interface for air2aco (Apple AIR -> Mesa NIR -> Mesa ACO -> RDNA3 ISA)
//  and direct GFX11 PM4 execution on PhxGPU.kext (pure native AIR -> NIR -> ACO).
//
#ifndef PHX_AIR_COMPILER_H
#define PHX_AIR_COMPILER_H

#include "air_ir.h"
#include <cstdint>
#include <string>
#include <vector>

namespace phx {

enum class VertexFormat : uint8_t {
    Invalid = 0,
    Float, Float2, Float3, Float4,
    Half, Half2, Half3, Half4,
    Int, Int2, Int3, Int4,
    UInt, UInt2, UInt3, UInt4,
    Short, Short2, Short3, Short4,
    UShort, UShort2, UShort3, UShort4,
    ShortNorm, Short2Norm, Short3Norm, Short4Norm,
    UShortNorm, UShort2Norm, UShort3Norm, UShort4Norm,
    Char, Char2, Char3, Char4,
    UChar, UChar2, UChar3, UChar4,
    CharNorm, Char2Norm, Char3Norm, Char4Norm,
    UCharNorm, UChar2Norm, UChar3Norm, UChar4Norm,
    UChar4NormBGRA,
};

struct VertexAttrLayout {
    bool valid{false};
    uint8_t bufferIndex{0};
    uint8_t stepMode{1};     // 0=Constant, 1=PerVertex, 2=PerInstance
    VertexFormat format{VertexFormat::Invalid};
    uint32_t offset{0};
    uint32_t stride{0};
    uint32_t stepRate{1};
};

struct CompileOptions {
    uint32_t workgroupSize[3] = { 64, 1, 1 };
    VertexAttrLayout vertexAttrs[32];
    const air::AirModule *module{nullptr}; // Optional owning module for inlining helper functions
    bool dumpNir{false};
    bool dumpAsm{false};
    bool optimize{true};
};

struct CompiledShader {
    std::string entryName;
    air::Stage stage{air::Stage::Compute};
    std::vector<uint32_t> code;   // Raw RDNA3 (gfx1103) ISA machine code dwords
    uint32_t rsrc1{0};
    uint32_t rsrc2{0};
    uint32_t rsrc3{0};
    uint32_t numSgprs{0};
    uint32_t numVgprs{0};
    uint32_t ldsSize{0};
    uint32_t scratchBytesPerWave{0};
    uint32_t waveSize{32};
    uint32_t workgroupSize[3] = { 64, 1, 1 };
    uint32_t userSgprCount{2};    // s[0:1] = 64-bit buffer/texture/sampler arg table pointer
    uint32_t spiPsInputEna{0};    // GFX11 SPI_PS_INPUT_ENA (Fragment)
    uint32_t spiPsInputAddr{0};   // GFX11 SPI_PS_INPUT_ADDR (Fragment)
    uint32_t spiShaderColFormat{0}; // GFX11 SPI_SHADER_COL_FORMAT (packed MRT0..7 4-bit fields)
    uint32_t numParamExports{0};  // GFX11 NGG param export count (Vertex)
    uint32_t numParamInputs{0};   // GFX11 PS max interpolated param slot count (Fragment)
    uint8_t  colorOutputMask{0};  // Bitmask of FRAG_RESULT_DATA0..7 written by Fragment shader
    uint8_t  colorInputMask{0};   // Bitmask of [[color(0..7)]] framebuffer fetch inputs read by Fragment shader
    bool hasPosExport{false};     // Vertex shader writes VARYING_SLOT_POS
    bool hasColorExport{false};   // Fragment shader writes at least one FRAG_RESULT_DATA0..7
    bool usesDiscard{false};      // Fragment shader calls air.discard_fragment (DB_SHADER_CONTROL.KILL_ENABLE)
    uint64_t compileUs{0};        // Total AIR -> NIR -> ACO compile time in microseconds
    std::string nirText;
    std::string asmText;
};

// Compile an AIR function directly to RDNA3 (gfx1103) machine code via Mesa NIR + ACO.
bool compileAirToAco(const air::AirFunction &fn,
                     const CompileOptions &opts,
                     CompiledShader &out,
                     std::string &errOut);

// Execute a compiled compute shader directly on Radeon 780M via PhxGPU.kext (raw GFX11 PM4, NO Vulkan!).
// Allocates buffers A, B, C, runs C[i] = kernel(A[i], B[i], params), and returns elapsed GPU us.
bool runDirectComputeVerify(const CompiledShader &shader,
                            uint32_t count,
                            std::string &reportOut);

} // namespace phx

#endif /* PHX_AIR_COMPILER_H */
