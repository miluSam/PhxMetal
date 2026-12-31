//
//  air_ir.h — Open-source Apple AIR (LLVM IR) AST for air2aco (AIR -> NIR -> ACO).
//  Supports macOS Tahoe air64_v28 opaque-pointer IR, !air.kernel / !air.vertex / !air.fragment
//  metadata, vector/struct layouts, and air.* intrinsics.
//
#ifndef PHX_AIR_IR_H
#define PHX_AIR_IR_H

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace air {

enum class Stage {
    Unknown,
    Compute,
    Vertex,
    Fragment,
};

enum class TypeKind {
    Void,
    Int,      // bitWidth = 1, 8, 16, 32, 64
    Float,    // bitWidth = 16 (half), 32 (float), 64 (double)
    Ptr,      // addrSpace = 0 (thread), 1 (device), 2 (constant), 3 (threadgroup)
    Vector,   // elem + numElems (2, 3, 4, ...)
    Array,    // elem + numElems
    Struct,   // structName + fields
};

struct AirType {
    TypeKind kind{TypeKind::Void};
    uint32_t bitWidth{0};
    uint32_t numElems{1};
    uint32_t addrSpace{0};
    std::string structName;
    std::shared_ptr<AirType> elem;
    std::vector<std::shared_ptr<AirType>> fields;

    uint32_t byteSize() const {
        switch (kind) {
        case TypeKind::Void: return 0;
        case TypeKind::Int:
        case TypeKind::Float: return (bitWidth + 7u) / 8u;
        case TypeKind::Ptr: return 8u;
        case TypeKind::Vector: {
            const uint32_t es = elem ? elem->byteSize() : 4u;
            const uint32_t n = (numElems == 3u) ? 4u : numElems; // Metal vec3 aligns to 4 elements
            return es * n;
        }
        case TypeKind::Array: return (elem ? elem->byteSize() : 0u) * numElems;
        case TypeKind::Struct: {
            uint32_t off = 0, maxAlign = 1;
            for (const auto &f : fields) {
                uint32_t a = f->byteAlign();
                if (a > maxAlign) maxAlign = a;
                off = (off + a - 1u) & ~(a - 1u);
                off += f->byteSize();
            }
            return (off + maxAlign - 1u) & ~(maxAlign - 1u);
        }
        }
        return 0;
    }

    uint32_t byteAlign() const {
        switch (kind) {
        case TypeKind::Void: return 1;
        case TypeKind::Int:
        case TypeKind::Float: return (bitWidth + 7u) / 8u;
        case TypeKind::Ptr: return 8u;
        case TypeKind::Vector: return byteSize();
        case TypeKind::Array: return elem ? elem->byteAlign() : 1u;
        case TypeKind::Struct: {
            uint32_t maxAlign = 1;
            for (const auto &f : fields) {
                uint32_t a = f->byteAlign();
                if (a > maxAlign) maxAlign = a;
            }
            return maxAlign;
        }
        }
        return 1;
    }

    uint32_t fieldOffset(uint32_t idx) const {
        if (kind != TypeKind::Struct) return 0;
        uint32_t off = 0;
        for (uint32_t i = 0; i < idx && i < fields.size(); i++) {
            uint32_t a = fields[i]->byteAlign();
            off = (off + a - 1u) & ~(a - 1u);
            off += fields[i]->byteSize();
        }
        if (idx < fields.size()) {
            uint32_t a = fields[idx]->byteAlign();
            off = (off + a - 1u) & ~(a - 1u);
        }
        return off;
    }
};

enum class ParamSemantic {
    Unknown,
    Buffer,
    Texture,
    Sampler,
    ThreadPositionInGrid,
    ThreadPositionInThreadgroup,
    ThreadgroupPositionInGrid,
    ThreadsPerThreadgroup,
    ThreadgroupsPerGrid,
    ThreadIndexInThreadgroup,
    VertexInput,
    FragmentInput,
    VertexId,
    InstanceId,
    FrontFacing,
    FragCoord,
    ColorInput,
};

enum class OutputSemantic {
    Unknown,
    Position,
    PointSize,
    VertexOutput,
    RenderTarget,
    Depth,
};

struct AirOutput {
    OutputSemantic semantic{OutputSemantic::Unknown};
    uint32_t locationIndex{0};
    std::string userName;
};

struct AirParam {
    std::string name; // e.g. "%0"
    std::shared_ptr<AirType> type;
    ParamSemantic semantic{ParamSemantic::Unknown};
    uint32_t locationIndex{0};
    uint32_t addressSpace{0};
    uint32_t bufferSize{0};
    bool readOnly{false};
    std::string rawMd;
};

struct AirOperand {
    enum class Kind { Reg, IntConst, FloatConst, ZeroInit, Undef, Label, Global } kind{Kind::Undef};
    std::shared_ptr<AirType> type;
    std::string name;      // "%0", "%15", "@foo"
    int64_t intVal{0};
    double floatVal{0.0};
    std::vector<double> constVecVals;
    bool isSplat{false};
};

struct AirPhiIncoming {
    AirOperand val;
    std::string label;
};

struct AirSwitchCase {
    int64_t val{0};
    std::string label;
};

struct AirInst {
    std::string result; // "%9" or empty for store/br/ret/void call
    std::string opcode; // "add", "fadd", "fmul", "load", "store", "getelementptr", "icmp", "fcmp", "select", "br", "ret", "call", ...
    std::string predicate; // icmp/fcmp pred ("slt", "ult", "eq", "oeq", "ogt", ...)
    std::string callee;    // for call ("air.fma.f32", ...)
    std::shared_ptr<AirType> resultType;
    std::shared_ptr<AirType> gepBaseType; // source element type of GEP
    std::vector<AirOperand> operands;
    std::vector<int32_t> shuffleMask;
    std::vector<uint32_t> indices; // extractvalue / insertvalue
    std::vector<AirPhiIncoming> phiIncomings;
    std::vector<AirSwitchCase> switchCases;
    std::string trueLabel, falseLabel; // for br / switch default
    bool isFastMath{false};
};

struct AirBlock {
    std::string label; // "entry", "15", "20", ...
    std::vector<AirInst> insts;
};

struct AirFunction {
    std::string name;
    Stage stage{Stage::Compute};
    std::shared_ptr<AirType> retType;
    std::vector<AirParam> params;
    std::vector<AirOutput> outputs;
    std::vector<AirBlock> blocks;
};

struct AirModule {
    std::string targetTriple;
    std::unordered_map<std::string, std::shared_ptr<AirType>> structTypes;
    std::vector<AirFunction> functions;
    // Parsed !N metadata tuples (raw tokens for flexible inspection)
    std::unordered_map<uint32_t, std::vector<std::string>> metadata;
    std::unordered_map<std::string, std::vector<uint32_t>> namedMetadata;
};

// Parse LLVM / Apple AIR text IR (.ll) into AirModule.
bool parseAirTextIR(const std::string &source, AirModule &out, std::string &errOut);

// Parse raw LLVM Bitcode (BC\xc0\xde or 0x0B17C0DE wrapper) into AirModule.
bool parseAirBitcode(const uint8_t *data, size_t size, AirModule &out, std::string &errOut);

struct MetallibEntry {
    std::string name;
    Stage stage{Stage::Unknown};
    uint64_t bitcodeOffset{0};
    uint64_t bitcodeSize{0};
};

// Parse Apple .metallib (MTLB) container directory and optionally decode all/selected functions.
bool parseMetallibContainer(const uint8_t *data, size_t size,
                            std::vector<MetallibEntry> &entriesOut,
                            std::string &errOut);
bool parseMetallibFunction(const uint8_t *data, size_t size,
                           const std::string &funcName,
                           AirModule &out, std::string &errOut);

} // namespace air

#endif /* PHX_AIR_IR_H */
