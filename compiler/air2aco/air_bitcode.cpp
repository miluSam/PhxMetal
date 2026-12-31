//
//  air_bitcode.cpp — Zero-dependency clean-room Apple .metallib (MTLB) container &
//  LLVM Bitstream (BC\xc0\xde / 0x0B17C0DE wrapper) decoder -> air::AirModule.
//  Decodes STRTAB, TYPE_BLOCK_ID_NEW, CONSTANTS_BLOCK, VALUE_SYMTAB_BLOCK,
//  METADATA_BLOCK (!air.kernel / !air.vertex / !air.fragment), and FUNCTION_BLOCK
//  instructions directly into air::AirModule (zero external libLLVM!).
//
#include "air_ir.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>

namespace air {

namespace {

static inline uint16_t rd16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
static inline uint32_t rd32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
static inline uint64_t rd64(const uint8_t *p) {
    return static_cast<uint64_t>(rd32(p)) | (static_cast<uint64_t>(rd32(p + 4)) << 32);
}

static std::shared_ptr<AirType> makeScalarTy(TypeKind k, uint32_t bits) {
    auto t = std::make_shared<AirType>();
    t->kind = k;
    t->bitWidth = bits;
    return t;
}

// ---- LLVM Bitstream Reader -------------------------------------------------------------------------------

class BitReader {
public:
    BitReader(const uint8_t *buf, size_t len) : data(buf), size(len) {}

    bool eof() const { return bitPos >= size * 8ull; }
    uint64_t tellBits() const { return bitPos; }
    void seekBits(uint64_t pos) { bitPos = pos; }
    void align32() {
        uint64_t rem = bitPos & 31ull;
        if (rem) bitPos += (32ull - rem);
    }
    uint64_t readBits(uint32_t n) {
        if (n == 0) return 0;
        uint64_t val = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint64_t byteIdx = bitPos >> 3;
            const uint32_t bitIdx = static_cast<uint32_t>(bitPos & 7ull);
            uint64_t b = (byteIdx < size) ? ((data[byteIdx] >> bitIdx) & 1ull) : 0ull;
            val |= (b << i);
            bitPos++;
        }
        return val;
    }
    uint64_t readVbr(uint32_t width) {
        if (width < 2) return readBits(width);
        uint64_t result = 0;
        uint32_t shift = 0;
        const uint64_t contMask = 1ull << (width - 1u);
        const uint64_t valMask = contMask - 1ull;
        for (int iter = 0; iter < 16; iter++) {
            uint64_t chunk = readBits(width);
            result |= (chunk & valMask) << shift;
            if ((chunk & contMask) == 0) break;
            shift += (width - 1u);
        }
        return result;
    }
    static int64_t decodeSignRotated(uint64_t v) {
        if ((v & 1ull) == 0) return static_cast<int64_t>(v >> 1);
        if (v != 1ull) return -static_cast<int64_t>(v >> 1);
        return static_cast<int64_t>(1ull << 63);
    }
    static char decodeChar6(uint32_t v) {
        static const char kTab[65] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
        return kTab[v & 63u];
    }
    void skipBytes(uint64_t bytes) { bitPos += bytes * 8ull; }
    const uint8_t *curBytePtr() const {
        const uint64_t off = bitPos >> 3;
        return (off <= size) ? (data + off) : (data + size);
    }
    size_t remainingBytes() const {
        const uint64_t off = bitPos >> 3;
        return (off < size) ? (size - static_cast<size_t>(off)) : 0;
    }

private:
    const uint8_t *data;
    size_t size;
    uint64_t bitPos{0};
};

struct AbbrevOp {
    bool isLiteral{false};
    uint64_t literalVal{0};
    uint32_t encoding{0}; // 1=Fixed, 2=VBR, 3=Array, 4=Char6, 5=Blob
    uint64_t encData{0};
};

struct Abbrev {
    std::vector<AbbrevOp> ops;
};

struct BitRecord {
    uint32_t code{0};
    std::vector<uint64_t> ops;
    const uint8_t *blobPtr{nullptr};
    size_t blobLen{0};
};

// Standard LLVM Bitcode Block IDs
enum : uint32_t {
    kBlkBlockInfo   = 0,
    kBlkModule      = 8,
    kBlkParamAttr   = 9,
    kBlkConstants   = 11,
    kBlkFunction    = 12,
    kBlkValueSymtab = 14,
    kBlkMetadata    = 15,
    kBlkTypeNew     = 17,
    kBlkStrtab      = 23,
};

// TYPE_BLOCK_ID_NEW codes
enum : uint32_t {
    kTypeCodeNumEntry    = 1,
    kTypeCodeVoid        = 2,
    kTypeCodeFloat       = 3,
    kTypeCodeDouble      = 4,
    kTypeCodeLabel       = 5,
    kTypeCodeOpaque      = 6,
    kTypeCodeInteger     = 7,
    kTypeCodePointer     = 8,
    kTypeCodeHalf        = 10,
    kTypeCodeArray       = 11,
    kTypeCodeVector      = 12,
    kTypeCodeMetadata    = 16,
    kTypeCodeStructAnon  = 18,
    kTypeCodeStructName  = 19,
    kTypeCodeStructNamed = 20,
    kTypeCodeFunction    = 21,
    kTypeCodeOpaquePtr   = 25,
};

// MODULE_BLOCK codes
enum : uint32_t {
    kModCodeTriple    = 2,
    kModCodeGlobalVar = 7,
    kModCodeFunction  = 8,
};

// CONSTANTS_BLOCK codes
enum : uint32_t {
    kCstCodeSetType   = 1,
    kCstCodeNull      = 2,
    kCstCodeUndef     = 3,
    kCstCodeInteger   = 4,
    kCstCodeWideInt   = 5,
    kCstCodeFloat     = 6,
    kCstCodeAggregate = 7,
    kCstCodeCeBinop   = 10,
    kCstCodeCeCast    = 11,
    kCstCodeData      = 22,
    kCstCodePoison    = 26,
};

// METADATA_BLOCK codes (llvm/Bitcode/LLVMBitCodes.h)
enum : uint32_t {
    kMdStringOld             = 1,
    kMdValue                 = 2,
    kMdNode                  = 3,
    kMdName                  = 4,
    kMdDistinctNode          = 5,
    kMdKind                  = 6,
    kMdNamedNode             = 10,
    kMdAttachment            = 11,
    kMdStrings               = 35,
    kMdIndexOffset           = 38,
    kMdIndex                 = 39,
    kMdGlobalDeclAttachment  = 40,
};

// FUNCTION_BLOCK instruction codes (llvm/Bitcode/LLVMBitCodes.h)
enum : uint32_t {
    kBcInstDeclareBlocks = 1,
    kBcInstBinop         = 2,
    kBcInstCast          = 3,
    kBcInstSelect        = 5,
    kBcInstExtractElt    = 6,
    kBcInstInsertElt     = 7,
    kBcInstShuffleVec    = 8,
    kBcInstRet           = 10,
    kBcInstBr            = 11,
    kBcInstSwitch        = 12,
    kBcInstUnreachable   = 15,
    kBcInstPhi           = 16,
    kBcInstAlloca        = 19,
    kBcInstLoad          = 20,
    kBcInstStoreOld      = 24,
    kBcInstExtractVal    = 26,
    kBcInstInsertVal     = 27,
    kBcInstCmp2          = 28,
    kBcInstVSelect       = 29,
    kBcInstCall          = 34,
    kBcInstGep           = 43,
    kBcInstStore         = 44,
    kBcInstUnop          = 56,
    kBcInstFreeze        = 58,
};

static std::string decodeBinopName(uint64_t code, bool isFloat) {
    switch (code) {
    case 0:  return isFloat ? "fadd" : "add";
    case 1:  return isFloat ? "fsub" : "sub";
    case 2:  return isFloat ? "fmul" : "mul";
    case 3:  return "udiv";
    case 4:  return isFloat ? "fdiv" : "sdiv";
    case 5:  return "urem";
    case 6:  return isFloat ? "frem" : "srem";
    case 7:  return "shl";
    case 8:  return "lshr";
    case 9:  return "ashr";
    case 10: return "and";
    case 11: return "or";
    case 12: return "xor";
    default: return "add";
    }
}

static std::string decodeCastName(uint64_t code) {
    switch (code) {
    case 0:  return "trunc";
    case 1:  return "zext";
    case 2:  return "sext";
    case 3:  return "fptoui";
    case 4:  return "fptosi";
    case 5:  return "uitofp";
    case 6:  return "sitofp";
    case 7:  return "fptrunc";
    case 8:  return "fpext";
    case 9:  return "ptrtoint";
    case 10: return "inttoptr";
    case 11: return "bitcast";
    default: return "bitcast";
    }
}

static std::string decodeCmpPred(uint64_t pred, bool &isFcmp) {
    if (pred >= 32) {
        isFcmp = false;
        switch (pred) {
        case 32: return "eq";
        case 33: return "ne";
        case 34: return "ugt";
        case 35: return "uge";
        case 36: return "ult";
        case 37: return "ule";
        case 38: return "sgt";
        case 39: return "sge";
        case 40: return "slt";
        case 41: return "sle";
        default: return "eq";
        }
    }
    isFcmp = true;
    switch (pred) {
    case 1:  return "oeq";
    case 2:  return "ogt";
    case 3:  return "oge";
    case 4:  return "olt";
    case 5:  return "ole";
    case 6:  return "one";
    case 9:  return "ueq";
    case 10: return "ugt";
    case 11: return "uge";
    case 12: return "ult";
    case 13: return "ule";
    case 14: return "une";
    default: return "oeq";
    }
}

struct BcDecoder {
    BitReader br;
    AirModule &mod;
    std::string err;

    std::unordered_map<uint32_t, std::vector<Abbrev>> blockInfoAbbrevs;
    std::string strtab;
    std::vector<std::shared_ptr<AirType>> types;
    std::string pendingStructName;

    struct ValueEntry {
        std::string name;
        std::shared_ptr<AirType> type;
        bool isConst{false};
        AirOperand constOp;
        int32_t funcIndex{-1}; // index into mod.functions if defined
        uint32_t initValId{0}; // 1-based initializer value ID for global variables (e.g. __air_sampler_state)
    };
    std::vector<ValueEntry> globalVals;
    std::vector<uint32_t> definedFuncIndices;
    uint32_t nextDefinedFunc{0};

    // Decoded METADATA_BLOCK table (1-based in LLVM bitcode: 0 = null, id = index + 1)
    struct MdEntry {
        enum class Kind { Null, String, Value, Node } kind{Kind::Null};
        std::string str;
        int64_t intVal{0};
        bool isIntVal{false};
        int32_t funcRef{-1};
        std::vector<uint32_t> nodeOps; // 1-based MD indices
    };
    std::vector<MdEntry> mdTable;
    std::string pendingMdName;

    BcDecoder(const uint8_t *data, size_t size, AirModule &m) : br(data, size), mod(m) {}

    std::shared_ptr<AirType> getTy(uint64_t idx) const {
        return (idx < types.size()) ? types[static_cast<size_t>(idx)] : makeScalarTy(TypeKind::Int, 32);
    }

    bool readAbbrevDef(Abbrev &ab) {
        uint64_t nops = br.readVbr(5);
        ab.ops.reserve(static_cast<size_t>(nops));
        for (uint64_t i = 0; i < nops; i++) {
            AbbrevOp op;
            op.isLiteral = br.readBits(1) != 0;
            if (op.isLiteral) {
                op.literalVal = br.readVbr(8);
            } else {
                op.encoding = static_cast<uint32_t>(br.readBits(3));
                if (op.encoding == 1 || op.encoding == 2)
                    op.encData = br.readVbr(5);
            }
            ab.ops.push_back(op);
        }
        return true;
    }

    uint64_t readAbbrevScalar(const AbbrevOp &op) {
        if (op.isLiteral) return op.literalVal;
        switch (op.encoding) {
        case 1: return br.readBits(static_cast<uint32_t>(op.encData));
        case 2: return br.readVbr(static_cast<uint32_t>(op.encData));
        case 4: return static_cast<uint64_t>(BitReader::decodeChar6(static_cast<uint32_t>(br.readBits(6))));
        default: return 0;
        }
    }

    bool readAbbrevRecord(const Abbrev &ab, BitRecord &rec) {
        rec.ops.clear();
        rec.blobPtr = nullptr;
        rec.blobLen = 0;
        bool haveCode = false;
        for (size_t i = 0; i < ab.ops.size(); i++) {
            const AbbrevOp &op = ab.ops[i];
            if (!op.isLiteral && op.encoding == 3) {
                uint64_t n = br.readVbr(6);
                if (i + 1 >= ab.ops.size()) break;
                const AbbrevOp &elem = ab.ops[++i];
                for (uint64_t k = 0; k < n; k++) {
                    uint64_t v = readAbbrevScalar(elem);
                    if (!haveCode) { rec.code = static_cast<uint32_t>(v); haveCode = true; }
                    else rec.ops.push_back(v);
                }
            } else if (!op.isLiteral && op.encoding == 5) {
                uint64_t n = br.readVbr(6);
                br.align32();
                rec.blobPtr = br.curBytePtr();
                rec.blobLen = static_cast<size_t>(std::min<uint64_t>(n, br.remainingBytes()));
                br.skipBytes(n);
                br.align32();
            } else {
                uint64_t v = readAbbrevScalar(op);
                if (!haveCode) { rec.code = static_cast<uint32_t>(v); haveCode = true; }
                else rec.ops.push_back(v);
            }
        }
        return true;
    }

    bool readUnabbrevRecord(BitRecord &rec) {
        rec.ops.clear();
        rec.blobPtr = nullptr;
        rec.blobLen = 0;
        rec.code = static_cast<uint32_t>(br.readVbr(6));
        uint64_t nops = br.readVbr(6);
        rec.ops.reserve(static_cast<size_t>(nops));
        for (uint64_t i = 0; i < nops; i++)
            rec.ops.push_back(br.readVbr(6));
        return true;
    }

    bool parseBlockInfo(uint32_t abbrevWidth) {
        uint32_t curSetBid = 0;
        while (!br.eof()) {
            uint64_t abId = br.readBits(abbrevWidth);
            if (abId == 0) { br.align32(); return true; }
            if (abId == 1) {
                br.readVbr(8);
                br.readVbr(4);
                br.align32();
                uint64_t numWords = br.readBits(32);
                br.skipBytes(numWords * 4ull);
            } else if (abId == 2) {
                Abbrev ab;
                readAbbrevDef(ab);
                blockInfoAbbrevs[curSetBid].push_back(std::move(ab));
            } else if (abId == 3) {
                BitRecord rec;
                readUnabbrevRecord(rec);
                if (rec.code == 1 && !rec.ops.empty())
                    curSetBid = static_cast<uint32_t>(rec.ops[0]);
            }
        }
        return true;
    }

    template <typename Fn>
    bool walkBlock(uint32_t blockId, uint32_t abbrevWidth, Fn onRecord,
                   std::function<bool(uint32_t subId, uint32_t subAbbrevW)> onSubblock) {
        std::vector<Abbrev> abbrevs;
        auto it = blockInfoAbbrevs.find(blockId);
        if (it != blockInfoAbbrevs.end()) abbrevs = it->second;

        while (!br.eof()) {
            uint64_t abId = br.readBits(abbrevWidth);
            if (abId == 0) { br.align32(); return true; }
            if (abId == 1) {
                uint32_t subId = static_cast<uint32_t>(br.readVbr(8));
                uint32_t subW = static_cast<uint32_t>(br.readVbr(4));
                br.align32();
                uint64_t numWords = br.readBits(32);
                uint64_t endBit = br.tellBits() + numWords * 32ull;
                if (subId == kBlkBlockInfo) {
                    parseBlockInfo(subW);
                } else if (!onSubblock || !onSubblock(subId, subW)) {
                    br.seekBits(endBit);
                }
                if (br.tellBits() < endBit)
                    br.seekBits(endBit);
            } else if (abId == 2) {
                Abbrev ab;
                readAbbrevDef(ab);
                abbrevs.push_back(std::move(ab));
            } else if (abId == 3) {
                BitRecord rec;
                readUnabbrevRecord(rec);
                onRecord(rec);
            } else {
                size_t idx = static_cast<size_t>(abId - 4);
                if (idx >= abbrevs.size()) {
                    err = "invalid abbrev id in bitcode";
                    return false;
                }
                BitRecord rec;
                readAbbrevRecord(abbrevs[idx], rec);
                onRecord(rec);
            }
        }
        return true;
    }

    void handleTypeRecord(const BitRecord &rec) {
        switch (rec.code) {
        case kTypeCodeNumEntry:
            if (!rec.ops.empty()) types.reserve(static_cast<size_t>(rec.ops[0]));
            break;
        case kTypeCodeVoid:
        case kTypeCodeLabel:
        case kTypeCodeMetadata:
        case kTypeCodeOpaque:
            types.push_back(makeScalarTy(TypeKind::Void, 0));
            break;
        case kTypeCodeHalf:   types.push_back(makeScalarTy(TypeKind::Float, 16)); break;
        case kTypeCodeFloat:  types.push_back(makeScalarTy(TypeKind::Float, 32)); break;
        case kTypeCodeDouble: types.push_back(makeScalarTy(TypeKind::Float, 64)); break;
        case kTypeCodeInteger:
            types.push_back(makeScalarTy(TypeKind::Int, rec.ops.empty() ? 32u : static_cast<uint32_t>(rec.ops[0])));
            break;
        case kTypeCodePointer: {
            auto p = makeScalarTy(TypeKind::Ptr, 64);
            if (rec.ops.size() >= 2) p->addrSpace = static_cast<uint32_t>(rec.ops[1]);
            types.push_back(p);
            break;
        }
        case kTypeCodeOpaquePtr: {
            auto p = makeScalarTy(TypeKind::Ptr, 64);
            if (!rec.ops.empty()) p->addrSpace = static_cast<uint32_t>(rec.ops[0]);
            types.push_back(p);
            break;
        }
        case kTypeCodeVector: {
            auto v = std::make_shared<AirType>();
            v->kind = TypeKind::Vector;
            v->numElems = rec.ops.empty() ? 1u : static_cast<uint32_t>(rec.ops[0]);
            v->elem = (rec.ops.size() >= 2) ? getTy(rec.ops[1]) : makeScalarTy(TypeKind::Int, 32);
            types.push_back(v);
            break;
        }
        case kTypeCodeArray: {
            auto a = std::make_shared<AirType>();
            a->kind = TypeKind::Array;
            a->numElems = rec.ops.empty() ? 1u : static_cast<uint32_t>(rec.ops[0]);
            a->elem = (rec.ops.size() >= 2) ? getTy(rec.ops[1]) : makeScalarTy(TypeKind::Int, 32);
            types.push_back(a);
            break;
        }
        case kTypeCodeStructName:
            pendingStructName.clear();
            for (uint64_t ch : rec.ops) pendingStructName.push_back(static_cast<char>(ch));
            break;
        case kTypeCodeStructAnon:
        case kTypeCodeStructNamed: {
            auto st = std::make_shared<AirType>();
            st->kind = TypeKind::Struct;
            if (rec.code == kTypeCodeStructNamed && !pendingStructName.empty()) {
                st->structName = "%" + pendingStructName;
                pendingStructName.clear();
            }
            for (size_t i = 1; i < rec.ops.size(); i++)
                st->fields.push_back(getTy(rec.ops[i]));
            if (!st->structName.empty()) mod.structTypes[st->structName] = st;
            types.push_back(st);
            break;
        }
        case kTypeCodeFunction: {
            auto ft = std::make_shared<AirType>();
            ft->kind = TypeKind::Struct;
            ft->structName = "__fn__";
            for (size_t i = 1; i < rec.ops.size(); i++)
                ft->fields.push_back(getTy(rec.ops[i]));
            types.push_back(ft);
            break;
        }
        default:
            types.push_back(makeScalarTy(TypeKind::Void, 0));
            break;
        }
    }

    void parseConstantsBlock(uint32_t abW, std::vector<ValueEntry> &valTab) {
        std::shared_ptr<AirType> curTy = makeScalarTy(TypeKind::Int, 32);
        std::vector<std::pair<size_t, size_t>> pendingCeCasts;
        walkBlock(kBlkConstants, abW, [&](const BitRecord &rec) {
            if (rec.code == kCstCodeSetType) {
                if (!rec.ops.empty()) curTy = getTy(rec.ops[0]);
                return;
            }
            ValueEntry ve;
            ve.type = curTy;
            ve.isConst = true;
            ve.constOp.type = curTy;
            if (rec.code == kCstCodeNull) {
                ve.constOp.kind = AirOperand::Kind::ZeroInit;
            } else if (rec.code == kCstCodeUndef || rec.code == kCstCodePoison) {
                ve.constOp.kind = AirOperand::Kind::Undef;
            } else if (rec.code == kCstCodeInteger && !rec.ops.empty()) {
                ve.constOp.kind = AirOperand::Kind::IntConst;
                ve.constOp.intVal = BitReader::decodeSignRotated(rec.ops[0]);
            } else if (rec.code == kCstCodeCeCast && rec.ops.size() >= 3) {
                // ConstantExpr cast (e.g. inttoptr i64 <constexpr_sampler_bits> to ptr addrspace(2))
                ve.constOp.kind = AirOperand::Kind::ZeroInit;
                pendingCeCasts.push_back({ valTab.size(), static_cast<size_t>(rec.ops[2]) });
            } else if (rec.code == kCstCodeFloat && !rec.ops.empty()) {
                ve.constOp.kind = AirOperand::Kind::FloatConst;
                if (curTy->bitWidth == 32) {
                    uint32_t bits = static_cast<uint32_t>(rec.ops[0]);
                    float f = 0.0f; std::memcpy(&f, &bits, 4);
                    ve.constOp.floatVal = f;
                } else if (curTy->bitWidth == 64) {
                    uint64_t bits = rec.ops[0];
                    double d = 0.0; std::memcpy(&d, &bits, 8);
                    ve.constOp.floatVal = d;
                } else if (curTy->bitWidth == 16) {
                    uint16_t h = static_cast<uint16_t>(rec.ops[0]);
                    uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
                    uint32_t fb = (e == 0) ? (s << 31) : (e == 31 ? ((s << 31) | 0x7F800000u | (m << 13))
                                                                  : ((s << 31) | ((e + 112u) << 23) | (m << 13)));
                    float f = 0.0f; std::memcpy(&f, &fb, 4);
                    ve.constOp.floatVal = f;
                }
            } else if (rec.code == kCstCodeData && !rec.ops.empty()) {
                const auto &et = (curTy && curTy->elem) ? curTy->elem : curTy;
                const bool isFp = et && et->kind == TypeKind::Float;
                const uint32_t bw = et ? et->bitWidth : 32u;
                ve.constOp.kind = isFp ? AirOperand::Kind::FloatConst : AirOperand::Kind::IntConst;
                for (uint64_t raw : rec.ops) {
                    if (isFp) {
                        double dv = 0.0;
                        if (bw == 32) {
                            uint32_t bits = static_cast<uint32_t>(raw);
                            float f = 0.0f; std::memcpy(&f, &bits, 4); dv = f;
                        } else if (bw == 64) {
                            double d = 0.0; std::memcpy(&d, &raw, 8); dv = d;
                        } else if (bw == 16) {
                            uint16_t h = static_cast<uint16_t>(raw);
                            uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
                            uint32_t fb = (e == 0) ? (s << 31) : (e == 31 ? ((s << 31) | 0x7F800000u | (m << 13))
                                                                          : ((s << 31) | ((e + 112u) << 23) | (m << 13)));
                            float f = 0.0f; std::memcpy(&f, &fb, 4); dv = f;
                        }
                        ve.constOp.constVecVals.push_back(dv);
                    } else {
                        ve.constOp.constVecVals.push_back(static_cast<double>(static_cast<int64_t>(raw)));
                    }
                }
                if (!ve.constOp.constVecVals.empty()) {
                    if (isFp) ve.constOp.floatVal = ve.constOp.constVecVals[0];
                    else ve.constOp.intVal = static_cast<int64_t>(rec.ops[0]);
                }
            } else if (rec.code == kCstCodeAggregate && !rec.ops.empty() && curTy && curTy->kind == TypeKind::Vector) {
                const auto &et = curTy->elem;
                const bool isFp = et && et->kind == TypeKind::Float;
                ve.constOp.kind = isFp ? AirOperand::Kind::FloatConst : AirOperand::Kind::IntConst;
                for (uint64_t vid : rec.ops) {
                    double dv = 0.0;
                    if (vid < valTab.size() && valTab[static_cast<size_t>(vid)].isConst) {
                        const auto &cop = valTab[static_cast<size_t>(vid)].constOp;
                        if (cop.kind == AirOperand::Kind::FloatConst) dv = cop.floatVal;
                        else if (cop.kind == AirOperand::Kind::IntConst) dv = static_cast<double>(cop.intVal);
                        else if (cop.kind == AirOperand::Kind::Undef) dv = isFp ? 0.0 : -1.0;
                    }
                    ve.constOp.constVecVals.push_back(dv);
                }
                if (!ve.constOp.constVecVals.empty()) {
                    if (isFp) ve.constOp.floatVal = ve.constOp.constVecVals[0];
                    else ve.constOp.intVal = static_cast<int64_t>(ve.constOp.constVecVals[0]);
                }
            } else {
                ve.constOp.kind = AirOperand::Kind::ZeroInit;
            }
            valTab.push_back(std::move(ve));
        }, nullptr);
        // Resolve __air_sampler_state global initializers (64-bit Apple AIR inline constexpr sampler bitfield)
        for (auto &gv : valTab) {
            if (gv.name.rfind("__air_sampler_state", 0) == 0 && gv.initValId > 0 && gv.initValId <= valTab.size()) {
                const auto &initV = valTab[gv.initValId - 1];
                if (initV.isConst && initV.constOp.kind == AirOperand::Kind::IntConst && initV.constOp.intVal != 0) {
                    gv.isConst = true;
                    gv.constOp.kind = AirOperand::Kind::IntConst;
                    gv.constOp.intVal = initV.constOp.intVal;
                }
            }
        }
        // Resolve ConstantExpr casts (which may reference globals or later constants in the same block!)
        for (const auto &pc : pendingCeCasts) {
            if (pc.first < valTab.size() && pc.second < valTab.size() && valTab[pc.second].isConst) {
                const auto &src = valTab[pc.second].constOp;
                if (src.kind == AirOperand::Kind::IntConst) {
                    valTab[pc.first].constOp.kind = AirOperand::Kind::IntConst;
                    valTab[pc.first].constOp.intVal = src.intVal;
                } else if (src.kind == AirOperand::Kind::FloatConst) {
                    valTab[pc.first].constOp.kind = AirOperand::Kind::FloatConst;
                    valTab[pc.first].constOp.floatVal = src.floatVal;
                }
            }
        }
    }

    void parseMetadataBlock(uint32_t abW) {
        walkBlock(kBlkMetadata, abW, [&](const BitRecord &rec) {
            if (rec.code == kMdStrings && rec.ops.size() >= 2 && rec.blobPtr) {
                uint64_t count = rec.ops[0];
                uint64_t strBlobOff = rec.ops[1];
                BitReader sbr(rec.blobPtr, rec.blobLen);
                std::vector<uint64_t> lens;
                lens.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; i++) lens.push_back(sbr.readVbr(6));
                size_t pos = static_cast<size_t>(strBlobOff);
                for (uint64_t len : lens) {
                    MdEntry e;
                    e.kind = MdEntry::Kind::String;
                    if (pos + len <= rec.blobLen)
                        e.str.assign(reinterpret_cast<const char *>(rec.blobPtr + pos), static_cast<size_t>(len));
                    pos += static_cast<size_t>(len);
                    mdTable.push_back(std::move(e));
                }
            } else if (rec.code == kMdStringOld) {
                MdEntry e;
                e.kind = MdEntry::Kind::String;
                for (uint64_t ch : rec.ops) e.str.push_back(static_cast<char>(ch));
                mdTable.push_back(std::move(e));
            } else if (rec.code == kMdValue && rec.ops.size() >= 2) {
                MdEntry e;
                e.kind = MdEntry::Kind::Value;
                uint64_t vid = rec.ops[1];
                if (vid < globalVals.size()) {
                    const auto &gv = globalVals[static_cast<size_t>(vid)];
                    e.funcRef = gv.funcIndex;
                    if (gv.isConst && gv.constOp.kind == AirOperand::Kind::IntConst) {
                        e.isIntVal = true;
                        e.intVal = gv.constOp.intVal;
                    } else if (gv.isConst && gv.constOp.kind == AirOperand::Kind::ZeroInit) {
                        e.isIntVal = true;
                        e.intVal = 0;
                    }
                }
                mdTable.push_back(std::move(e));
            } else if (rec.code == kMdNode || rec.code == kMdDistinctNode) {
                MdEntry e;
                e.kind = MdEntry::Kind::Node;
                for (uint64_t op : rec.ops) e.nodeOps.push_back(static_cast<uint32_t>(op));
                mdTable.push_back(std::move(e));
            } else if (rec.code == kMdName) {
                pendingMdName.clear();
                for (uint64_t ch : rec.ops) pendingMdName.push_back(static_cast<char>(ch));
            } else if (rec.code == kMdNamedNode) {
                std::vector<uint32_t> ids;
                for (uint64_t op : rec.ops) ids.push_back(static_cast<uint32_t>(op));
                mod.namedMetadata["!" + pendingMdName] = std::move(ids);
            } else if (rec.code == kMdKind || rec.code == kMdAttachment ||
                       rec.code == kMdIndexOffset || rec.code == kMdIndex ||
                       rec.code == kMdGlobalDeclAttachment) {
                // Non-node metadata records do NOT occupy an entry in mdTable!
            } else {
                mdTable.push_back(MdEntry{});
            }
        }, nullptr);
    }

    void applyBitcodeAirMetadata() {
        auto mdAt = [&](uint32_t id1) -> const MdEntry * {
            return (id1 > 0 && id1 <= mdTable.size()) ? &mdTable[id1 - 1] : nullptr;
        };
        auto applyStage = [&](const char *key, Stage st) {
            auto it = mod.namedMetadata.find(key);
            if (it == mod.namedMetadata.end()) return;
            for (uint32_t idx0 : it->second) {
                const MdEntry *root = mdAt(idx0 + 1);
                if (!root || root->kind != MdEntry::Kind::Node || root->nodeOps.empty()) continue;
                const MdEntry *fnMd = mdAt(root->nodeOps[0]);
                if (!fnMd || fnMd->funcRef < 0 || static_cast<size_t>(fnMd->funcRef) >= mod.functions.size()) continue;
                AirFunction &fn = mod.functions[static_cast<size_t>(fnMd->funcRef)];
                fn.stage = st;
                // Output metadata list (root->nodeOps[1]) for !air.vertex and !air.fragment
                if (root->nodeOps.size() >= 2 && root->nodeOps[1] != 0) {
                    const MdEntry *outList = mdAt(root->nodeOps[1]);
                    if (outList && outList->kind == MdEntry::Kind::Node) {
                        uint32_t nextVoutLoc = 0;
                        uint32_t nextRtLoc = 0;
                        for (uint32_t oMdId : outList->nodeOps) {
                            const MdEntry *oNode = mdAt(oMdId);
                            if (!oNode || oNode->kind != MdEntry::Kind::Node) continue;
                            AirOutput ao;
                            bool hasLoc = false;
                            for (size_t k = 0; k < oNode->nodeOps.size(); k++) {
                                const MdEntry *tok = mdAt(oNode->nodeOps[k]);
                                if (!tok || tok->kind != MdEntry::Kind::String) continue;
                                if (tok->str == "air.position") ao.semantic = OutputSemantic::Position;
                                else if (tok->str == "air.point_size") ao.semantic = OutputSemantic::PointSize;
                                else if (tok->str == "air.vertex_output") ao.semantic = OutputSemantic::VertexOutput;
                                else if (tok->str == "air.render_target") {
                                    ao.semantic = OutputSemantic::RenderTarget;
                                    // Apple AIR encodes !{!"air.render_target", i32 <color_idx>, i32 <blend_idx>, ...}
                                    if (k + 1 < oNode->nodeOps.size()) {
                                        const MdEntry *v = mdAt(oNode->nodeOps[k + 1]);
                                        if (v && v->isIntVal) {
                                            ao.locationIndex = static_cast<uint32_t>(v->intVal);
                                            hasLoc = true;
                                            k++;
                                            if (k + 1 < oNode->nodeOps.size()) {
                                                const MdEntry *v2 = mdAt(oNode->nodeOps[k + 1]);
                                                if (v2 && v2->isIntVal) k++;
                                            }
                                        }
                                    }
                                }
                                else if (tok->str == "air.depth") ao.semantic = OutputSemantic::Depth;
                                else if (tok->str == "air.location_index" && k + 1 < oNode->nodeOps.size()) {
                                    const MdEntry *v = mdAt(oNode->nodeOps[++k]);
                                    if (v && v->isIntVal) { ao.locationIndex = static_cast<uint32_t>(v->intVal); hasLoc = true; }
                                } else if (tok->str == "air.arg_name" && k + 1 < oNode->nodeOps.size()) {
                                    const MdEntry *v = mdAt(oNode->nodeOps[++k]);
                                    if (v && v->kind == MdEntry::Kind::String) ao.userName = v->str;
                                }
                            }
                            if (!hasLoc) {
                                if (ao.semantic == OutputSemantic::VertexOutput) ao.locationIndex = nextVoutLoc++;
                                else if (ao.semantic == OutputSemantic::RenderTarget) ao.locationIndex = nextRtLoc++;
                            }
                            fn.outputs.push_back(std::move(ao));
                        }
                    }
                }
                if (root->nodeOps.size() < 3) continue;
                const MdEntry *argList = mdAt(root->nodeOps[2]);
                if (!argList || argList->kind != MdEntry::Kind::Node) continue;
                uint32_t nextFragInLoc = 0;
                uint32_t nextVertInLoc = 0;
                for (uint32_t pMdId : argList->nodeOps) {
                    const MdEntry *pNode = mdAt(pMdId);
                    if (!pNode || pNode->kind != MdEntry::Kind::Node || pNode->nodeOps.empty()) continue;
                    const MdEntry *idxMd = mdAt(pNode->nodeOps[0]);
                    if (!idxMd || !idxMd->isIntVal) continue;
                    uint32_t pidx = static_cast<uint32_t>(idxMd->intVal);
                    if (pidx >= fn.params.size()) continue;
                    AirParam &p = fn.params[pidx];
                    bool hasLoc = false;
                    for (size_t k = 1; k < pNode->nodeOps.size(); k++) {
                        const MdEntry *tok = mdAt(pNode->nodeOps[k]);
                        if (!tok) continue;
                        if (tok->kind == MdEntry::Kind::String) {
                            if (!p.rawMd.empty()) p.rawMd += ",";
                            p.rawMd += tok->str;
                        } else if (tok->isIntVal) {
                            p.rawMd += "(" + std::to_string(tok->intVal) + ")";
                        }
                        if (tok->kind != MdEntry::Kind::String) continue;
                        if (tok->str == "air.buffer") p.semantic = ParamSemantic::Buffer;
                        else if (tok->str == "air.texture") p.semantic = ParamSemantic::Texture;
                        else if (tok->str == "air.sampler") p.semantic = ParamSemantic::Sampler;
                        else if (tok->str == "air.thread_position_in_grid") p.semantic = ParamSemantic::ThreadPositionInGrid;
                        else if (tok->str == "air.thread_position_in_threadgroup") p.semantic = ParamSemantic::ThreadPositionInThreadgroup;
                        else if (tok->str == "air.threadgroup_position_in_grid") p.semantic = ParamSemantic::ThreadgroupPositionInGrid;
                        else if (tok->str == "air.threads_per_threadgroup") p.semantic = ParamSemantic::ThreadsPerThreadgroup;
                        else if (tok->str == "air.threadgroups_per_grid") p.semantic = ParamSemantic::ThreadgroupsPerGrid;
                        else if (tok->str == "air.thread_index_in_threadgroup") p.semantic = ParamSemantic::ThreadIndexInThreadgroup;
                        else if (tok->str == "air.vertex_id") p.semantic = ParamSemantic::VertexId;
                        else if (tok->str == "air.instance_id") p.semantic = ParamSemantic::InstanceId;
                        else if (tok->str == "air.vertex_input") p.semantic = ParamSemantic::VertexInput;
                        else if (tok->str == "air.fragment_input") p.semantic = ParamSemantic::FragmentInput;
                        else if (tok->str == "air.render_target" || tok->str == "air.color") {
                            p.semantic = ParamSemantic::ColorInput;
                            if (k + 1 < pNode->nodeOps.size()) {
                                const MdEntry *v = mdAt(pNode->nodeOps[k + 1]);
                                if (v && v->isIntVal) { p.locationIndex = static_cast<uint32_t>(v->intVal); hasLoc = true; k++; }
                            }
                        }
                        else if (tok->str == "air.position") p.semantic = ParamSemantic::FragCoord;
                        else if (tok->str == "air.front_facing") p.semantic = ParamSemantic::FrontFacing;
                        else if (tok->str == "air.location_index" && k + 1 < pNode->nodeOps.size()) {
                            const MdEntry *v = mdAt(pNode->nodeOps[++k]);
                            if (v && v->isIntVal) { p.locationIndex = static_cast<uint32_t>(v->intVal); hasLoc = true; }
                        } else if (tok->str == "air.address_space" && k + 1 < pNode->nodeOps.size()) {
                            const MdEntry *v = mdAt(pNode->nodeOps[++k]);
                            if (v && v->isIntVal) p.addressSpace = static_cast<uint32_t>(v->intVal);
                        } else if (tok->str == "air.buffer_size" && k + 1 < pNode->nodeOps.size()) {
                            const MdEntry *v = mdAt(pNode->nodeOps[++k]);
                            if (v && v->isIntVal) p.bufferSize = static_cast<uint32_t>(v->intVal);
                        } else if (tok->str == "air.read") {
                            p.readOnly = true;
                        }
                    }
                    if (!hasLoc) {
                        if (p.semantic == ParamSemantic::FragmentInput) p.locationIndex = nextFragInLoc++;
                        else if (p.semantic == ParamSemantic::VertexInput) p.locationIndex = nextVertInLoc++;
                    }
                }
            }
        };
        applyStage("!air.kernel", Stage::Compute);
        applyStage("!air.vertex", Stage::Vertex);
        applyStage("!air.fragment", Stage::Fragment);
    }

    void parseFunctionBlock(uint32_t abW) {
        if (nextDefinedFunc >= definedFuncIndices.size()) return;
        AirFunction &fn = mod.functions[definedFuncIndices[nextDefinedFunc++]];
        std::vector<ValueEntry> valTab = globalVals;
        for (const auto &p : fn.params) {
            ValueEntry ve;
            ve.name = p.name;
            ve.type = p.type;
            valTab.push_back(std::move(ve));
        }

        uint32_t curBlockIdx = 0;
        auto ensureBlock = [&](uint32_t idx) -> AirBlock & {
            while (fn.blocks.size() <= idx) {
                AirBlock blk;
                blk.label = "bb" + std::to_string(fn.blocks.size());
                fn.blocks.push_back(std::move(blk));
            }
            return fn.blocks[idx];
        };
        auto resolveAbsVal = [&](size_t absId, const std::shared_ptr<AirType> &fwdTy) -> AirOperand {
            AirOperand op;
            if (absId < valTab.size()) {
                const auto &ve = valTab[absId];
                if (ve.isConst) return ve.constOp;
                op.kind = AirOperand::Kind::Reg;
                op.type = ve.type;
                op.name = ve.name.empty() ? ("%" + std::to_string(absId)) : ve.name;
                return op;
            }
            op.kind = AirOperand::Kind::Reg;
            op.type = fwdTy ? fwdTy : makeScalarTy(TypeKind::Float, 32);
            op.name = "%v" + std::to_string(absId);
            return op;
        };
        // LLVM BitcodeReader getValue (type already known; no trailing TypeID on forward ref)
        auto resolveRelVal = [&](uint64_t relId, const std::shared_ptr<AirType> &knownTy = nullptr) -> AirOperand {
            const size_t curId = valTab.size();
            const size_t absId = (relId <= curId)
                                     ? (curId - static_cast<size_t>(relId))
                                     : static_cast<size_t>(static_cast<uint32_t>(curId) - static_cast<uint32_t>(relId));
            return resolveAbsVal(absId, knownTy);
        };
        // LLVM BitcodeReader getValueTypePair (forward ref relId > curId is followed by explicit TypeID!)
        auto resolveValTypePair = [&](const std::vector<uint64_t> &ops, size_t &idx) -> AirOperand {
            if (idx >= ops.size()) return AirOperand{};
            const size_t curId = valTab.size();
            const uint64_t relId = ops[idx++];
            if (relId <= curId)
                return resolveAbsVal(curId - static_cast<size_t>(relId), nullptr);
            const size_t absId = static_cast<size_t>(static_cast<uint32_t>(curId) - static_cast<uint32_t>(relId));
            std::shared_ptr<AirType> ty = (idx < ops.size()) ? getTy(ops[idx++]) : makeScalarTy(TypeKind::Float, 32);
            return resolveAbsVal(absId, ty);
        };
        auto pushResult = [&](const std::shared_ptr<AirType> &ty) -> std::string {
            std::string nm = "%v" + std::to_string(valTab.size());
            ValueEntry ve;
            ve.name = nm;
            ve.type = ty;
            valTab.push_back(std::move(ve));
            return nm;
        };

        walkBlock(
            kBlkFunction, abW,
            [&](const BitRecord &rec) {
                if (rec.code == kBcInstDeclareBlocks && !rec.ops.empty()) {
                    uint32_t n = static_cast<uint32_t>(rec.ops[0]);
                    fn.blocks.resize(n);
                    for (uint32_t i = 0; i < n; i++) fn.blocks[i].label = "bb" + std::to_string(i);
                    curBlockIdx = 0;
                    return;
                }
                AirBlock &blk = ensureBlock(curBlockIdx);
                AirInst inst;
                bool terminated = false;
                if (rec.code == kBcInstBinop && rec.ops.size() >= 3) {
                    size_t oi = 0;
                    AirOperand lhs = resolveValTypePair(rec.ops, oi);
                    AirOperand rhs = (oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], lhs.type) : AirOperand{};
                    uint64_t opc = (oi < rec.ops.size()) ? rec.ops[oi++] : 0;
                    bool isFp = lhs.type && (lhs.type->kind == TypeKind::Float || (lhs.type->kind == TypeKind::Vector && lhs.type->elem && lhs.type->elem->kind == TypeKind::Float));
                    inst.opcode = decodeBinopName(opc, isFp);
                    inst.resultType = lhs.type;
                    inst.operands = { lhs, rhs };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstCast && rec.ops.size() >= 3) {
                    size_t oi = 0;
                    AirOperand src = resolveValTypePair(rec.ops, oi);
                    inst.resultType = (oi < rec.ops.size()) ? getTy(rec.ops[oi++]) : makeScalarTy(TypeKind::Int, 32);
                    uint64_t opc = (oi < rec.ops.size()) ? rec.ops[oi++] : 0;
                    inst.opcode = decodeCastName(opc);
                    inst.operands = { src };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstCmp2 && rec.ops.size() >= 3) {
                    size_t oi = 0;
                    AirOperand a = resolveValTypePair(rec.ops, oi);
                    AirOperand b = (oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], a.type) : AirOperand{};
                    uint64_t pred = (oi < rec.ops.size()) ? rec.ops[oi++] : 0;
                    bool isFp = false;
                    inst.predicate = decodeCmpPred(pred, isFp);
                    inst.opcode = isFp ? "fcmp" : "icmp";
                    if (a.type && a.type->kind == TypeKind::Vector && a.type->numElems > 1) {
                        auto vt = std::make_shared<AirType>();
                        vt->kind = TypeKind::Vector;
                        vt->numElems = a.type->numElems;
                        vt->elem = makeScalarTy(TypeKind::Int, 1);
                        inst.resultType = vt;
                    } else {
                        inst.resultType = makeScalarTy(TypeKind::Int, 1);
                    }
                    inst.operands = { a, b };
                    inst.result = pushResult(inst.resultType);
                } else if ((rec.code == kBcInstVSelect || rec.code == kBcInstSelect) && rec.ops.size() >= 3) {
                    size_t oi = 0;
                    AirOperand tv = resolveValTypePair(rec.ops, oi);
                    AirOperand fv = (oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], tv.type) : AirOperand{};
                    AirOperand cond = (rec.code == kBcInstVSelect)
                                          ? resolveValTypePair(rec.ops, oi)
                                          : ((oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], makeScalarTy(TypeKind::Int, 1)) : AirOperand{});
                    inst.opcode = "select";
                    inst.resultType = tv.type;
                    inst.operands = { cond, tv, fv };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstAlloca && rec.ops.size() >= 3) {
                    inst.opcode = "alloca";
                    inst.gepBaseType = getTy(rec.ops[0]);
                    auto ptrTy = makeScalarTy(TypeKind::Ptr, 64);
                    if (rec.ops.size() >= 4 && (rec.ops[3] & (1ull << 7)))
                        ptrTy->addrSpace = static_cast<uint32_t>((rec.ops[3] >> 8) & 0xFFFFFFu);
                    inst.resultType = ptrTy;
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstGep && rec.ops.size() >= 3) {
                    inst.opcode = "getelementptr";
                    inst.gepBaseType = getTy(rec.ops[1]);
                    size_t oi = 2;
                    AirOperand base = resolveValTypePair(rec.ops, oi);
                    inst.resultType = base.type ? base.type : makeScalarTy(TypeKind::Ptr, 64);
                    inst.operands.push_back(base);
                    while (oi < rec.ops.size())
                        inst.operands.push_back(resolveValTypePair(rec.ops, oi));
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstLoad && rec.ops.size() >= 2) {
                    inst.opcode = "load";
                    size_t oi = 0;
                    AirOperand ptr = resolveValTypePair(rec.ops, oi);
                    inst.resultType = (oi < rec.ops.size()) ? getTy(rec.ops[oi++]) : makeScalarTy(TypeKind::Float, 32);
                    inst.operands = { ptr };
                    inst.result = pushResult(inst.resultType);
                } else if ((rec.code == kBcInstStore || rec.code == kBcInstStoreOld) && rec.ops.size() >= 2) {
                    inst.opcode = "store";
                    size_t oi = 0;
                    AirOperand ptr = resolveValTypePair(rec.ops, oi);
                    AirOperand val = resolveValTypePair(rec.ops, oi);
                    inst.operands = { val, ptr };
                } else if (rec.code == kBcInstExtractElt && rec.ops.size() >= 2) {
                    inst.opcode = "extractelement";
                    size_t oi = 0;
                    AirOperand vec = resolveValTypePair(rec.ops, oi);
                    AirOperand idx = resolveValTypePair(rec.ops, oi);
                    inst.resultType = (vec.type && vec.type->elem) ? vec.type->elem : makeScalarTy(TypeKind::Int, 32);
                    inst.operands = { vec, idx };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstInsertElt && rec.ops.size() >= 3) {
                    inst.opcode = "insertelement";
                    size_t oi = 0;
                    AirOperand vec = resolveValTypePair(rec.ops, oi);
                    AirOperand val = (oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], (vec.type && vec.type->elem) ? vec.type->elem : nullptr) : AirOperand{};
                    AirOperand idx = resolveValTypePair(rec.ops, oi);
                    inst.resultType = vec.type;
                    inst.operands = { vec, val, idx };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstShuffleVec && rec.ops.size() >= 3) {
                    inst.opcode = "shufflevector";
                    size_t oi = 0;
                    AirOperand v1 = resolveValTypePair(rec.ops, oi);
                    AirOperand v2 = (oi < rec.ops.size()) ? resolveRelVal(rec.ops[oi++], v1.type) : AirOperand{};
                    AirOperand mask = resolveValTypePair(rec.ops, oi);
                    uint32_t outN = (mask.type && mask.type->kind == TypeKind::Vector && mask.type->numElems)
                                        ? mask.type->numElems
                                        : (mask.constVecVals.empty() ? 1u : static_cast<uint32_t>(mask.constVecVals.size()));
                    auto resTy = std::make_shared<AirType>();
                    resTy->kind = TypeKind::Vector;
                    resTy->numElems = outN;
                    resTy->elem = (v1.type && v1.type->elem) ? v1.type->elem : makeScalarTy(TypeKind::Float, 32);
                    inst.resultType = resTy;
                    inst.operands = { v1, v2 };
                    if (mask.kind == AirOperand::Kind::ZeroInit) {
                        inst.shuffleMask.assign(outN, 0);
                    } else if (mask.kind == AirOperand::Kind::Undef) {
                        inst.shuffleMask.assign(outN, -1);
                    } else if (!mask.constVecVals.empty()) {
                        for (uint32_t i = 0; i < outN; i++)
                            inst.shuffleMask.push_back(i < mask.constVecVals.size() ? static_cast<int32_t>(mask.constVecVals[i]) : 0);
                    } else {
                        inst.shuffleMask.assign(outN, static_cast<int32_t>(mask.intVal));
                    }
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstExtractVal && rec.ops.size() >= 2) {
                    inst.opcode = "extractvalue";
                    size_t oi = 0;
                    AirOperand agg = resolveValTypePair(rec.ops, oi);
                    auto curTy = agg.type;
                    for (; oi < rec.ops.size(); oi++) {
                        uint32_t fidx = static_cast<uint32_t>(rec.ops[oi]);
                        inst.indices.push_back(fidx);
                        if (curTy && curTy->kind == TypeKind::Struct && fidx < curTy->fields.size())
                            curTy = curTy->fields[fidx];
                        else if (curTy && (curTy->kind == TypeKind::Array || curTy->kind == TypeKind::Vector) && curTy->elem)
                            curTy = curTy->elem;
                    }
                    inst.resultType = curTy ? curTy : makeScalarTy(TypeKind::Float, 32);
                    inst.operands = { agg };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstInsertVal && rec.ops.size() >= 3) {
                    inst.opcode = "insertvalue";
                    size_t oi = 0;
                    AirOperand agg = resolveValTypePair(rec.ops, oi);
                    AirOperand val = resolveValTypePair(rec.ops, oi);
                    for (; oi < rec.ops.size(); oi++)
                        inst.indices.push_back(static_cast<uint32_t>(rec.ops[oi]));
                    inst.resultType = agg.type;
                    inst.operands = { agg, val };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstUnop && rec.ops.size() >= 2) {
                    inst.opcode = "fneg";
                    size_t oi = 0;
                    AirOperand src = resolveValTypePair(rec.ops, oi);
                    inst.resultType = src.type;
                    inst.operands = { src };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstFreeze && rec.ops.size() >= 1) {
                    inst.opcode = "freeze";
                    size_t oi = 0;
                    AirOperand src = resolveValTypePair(rec.ops, oi);
                    inst.resultType = src.type;
                    inst.operands = { src };
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstPhi && rec.ops.size() >= 3) {
                    inst.opcode = "phi";
                    inst.resultType = getTy(rec.ops[0]);
                    const int64_t curId = static_cast<int64_t>(valTab.size());
                    for (size_t i = 1; i + 1 < rec.ops.size(); i += 2) {
                        AirPhiIncoming inc;
                        const int64_t rel = BitReader::decodeSignRotated(rec.ops[i]);
                        const int64_t absSigned = curId - rel;
                        if (absSigned >= 0) {
                            const size_t absId = static_cast<size_t>(absSigned);
                            if (absId < valTab.size()) {
                                inc.val = valTab[absId].isConst
                                              ? valTab[absId].constOp
                                              : AirOperand{AirOperand::Kind::Reg, valTab[absId].type, valTab[absId].name, 0, 0.0, {}, false};
                            } else {
                                // Forward reference to a value defined later in the loop body!
                                inc.val = AirOperand{AirOperand::Kind::Reg, inst.resultType, "%v" + std::to_string(absId), 0, 0.0, {}, false};
                            }
                        }
                        inc.label = "bb" + std::to_string(rec.ops[i + 1]);
                        inst.phiIncomings.push_back(std::move(inc));
                    }
                    inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstCall && rec.ops.size() >= 3) {
                    inst.opcode = "call";
                    uint64_t ccInfo = rec.ops[1];
                    size_t idx = 2;
                    if (ccInfo & (1ull << 17)) { // HasFMF (fast-math flags word precedes explicit type)
                        if (idx < rec.ops.size()) idx++;
                    }
                    std::shared_ptr<AirType> fnTy;
                    if (ccInfo & (1ull << 15)) { // Explicit function type
                        if (idx < rec.ops.size()) fnTy = getTy(rec.ops[idx++]);
                    }
                    if (idx < rec.ops.size()) {
                        size_t curId = valTab.size();
                        uint64_t rel = rec.ops[idx++];
                        size_t absId = (rel <= curId) ? (curId - static_cast<size_t>(rel)) : 0;
                        if (absId < valTab.size()) {
                            inst.callee = valTab[absId].name;
                            if (!fnTy) fnTy = valTab[absId].type;
                        }
                    }
                    size_t argIdx = 0;
                    while (idx < rec.ops.size()) {
                        std::shared_ptr<AirType> pty;
                        if (fnTy && fnTy->kind == TypeKind::Struct && (argIdx + 1u) < fnTy->fields.size())
                            pty = fnTy->fields[argIdx + 1u];
                        inst.operands.push_back(resolveRelVal(rec.ops[idx++], pty));
                        argIdx++;
                    }
                    inst.resultType = (fnTy && fnTy->kind == TypeKind::Struct && !fnTy->fields.empty())
                                          ? fnTy->fields[0]
                                          : makeScalarTy(TypeKind::Void, 0);
                    if (inst.resultType->kind != TypeKind::Void)
                        inst.result = pushResult(inst.resultType);
                } else if (rec.code == kBcInstBr) {
                    inst.opcode = "br";
                    if (rec.ops.size() == 1) {
                        inst.trueLabel = "bb" + std::to_string(rec.ops[0]);
                    } else if (rec.ops.size() >= 3) {
                        inst.trueLabel = "bb" + std::to_string(rec.ops[0]);
                        inst.falseLabel = "bb" + std::to_string(rec.ops[1]);
                        inst.operands.push_back(resolveRelVal(rec.ops[2]));
                    }
                    terminated = true;
                } else if (rec.code == kBcInstSwitch && rec.ops.size() >= 3) {
                    // LLVM FUNC_CODE_INST_SWITCH uses ABSOLUTE value IDs (BitcodeWriter never converted switch to relative IDs)
                    auto resolveAbsVal = [&](uint64_t absId) -> AirOperand {
                        AirOperand op;
                        if (absId < valTab.size()) {
                            const auto &ve = valTab[absId];
                            if (ve.isConst) return ve.constOp;
                            op.kind = AirOperand::Kind::Reg;
                            op.type = ve.type;
                            op.name = ve.name.empty() ? ("%" + std::to_string(absId)) : ve.name;
                        }
                        return op;
                    };
                    if ((rec.ops[0] >> 16) == 0x4B5u && rec.ops.size() >= 5) {
                        inst.opcode = "switch";
                        inst.operands.push_back(resolveAbsVal(rec.ops[2]));
                        inst.trueLabel = "bb" + std::to_string(rec.ops[3]);
                    } else {
                        inst.opcode = "switch";
                        // LLVM BitcodeReader FUNC_CODE_INST_SWITCH (UseRelativeIDs=true):
                        //   ops[0]=opty, ops[1]=cond (RELATIVE!), ops[2]=defaultBB,
                        //   ops[3+2k]=caseVal (ABSOLUTE ConstantInt), ops[4+2k]=caseBB
                        inst.operands.push_back(resolveRelVal(rec.ops[1]));
                        inst.trueLabel = "bb" + std::to_string(rec.ops[2]);
                        for (size_t i = 3; i + 1 < rec.ops.size(); i += 2) {
                            AirOperand cv = resolveAbsVal(rec.ops[i]);
                            AirSwitchCase sc;
                            sc.val = cv.intVal;
                            sc.label = "bb" + std::to_string(rec.ops[i + 1]);
                            inst.switchCases.push_back(std::move(sc));
                        }
                    }
                    terminated = true;
                } else if (rec.code == kBcInstUnreachable) {
                    inst.opcode = "unreachable";
                    terminated = true;
                } else if (rec.code == kBcInstRet) {
                    inst.opcode = "ret";
                    if (!rec.ops.empty()) {
                        size_t oi = 0;
                        inst.operands.push_back(resolveValTypePair(rec.ops, oi));
                    }
                    terminated = true;
                } else {
                    return;
                }
                blk.insts.push_back(std::move(inst));
                if (terminated) curBlockIdx++;
            },
            [&](uint32_t subId, uint32_t subW) -> bool {
                if (subId == kBlkConstants) {
                    parseConstantsBlock(subW, valTab);
                    return true;
                }
                return false;
            });
    }

    bool parseModule(uint32_t abbrevWidth) {
        bool ok = walkBlock(
            kBlkModule, abbrevWidth,
            [&](const BitRecord &rec) {
                if (rec.code == kModCodeTriple) {
                    mod.targetTriple.clear();
                    for (uint64_t c : rec.ops) mod.targetTriple.push_back(static_cast<char>(c));
                } else if (rec.code == kModCodeGlobalVar) {
                    ValueEntry gv;
                    if (!strtab.empty() && rec.ops.size() >= 3) {
                        if (rec.ops[0] + rec.ops[1] <= strtab.size())
                            gv.name = strtab.substr(static_cast<size_t>(rec.ops[0]), static_cast<size_t>(rec.ops[1]));
                        gv.type = getTy(rec.ops[2]);
                        if (rec.ops.size() >= 5) gv.initValId = static_cast<uint32_t>(rec.ops[4]);
                    } else if (rec.ops.size() >= 3) {
                        gv.type = getTy(rec.ops[0]);
                        gv.initValId = static_cast<uint32_t>(rec.ops[2]);
                    }
                    globalVals.push_back(std::move(gv));
                } else if (rec.code == kModCodeFunction && rec.ops.size() >= 3) {
                    uint64_t tyIdx = rec.ops[0];
                    bool isProto = false;
                    std::string fname;
                    if (!strtab.empty() && rec.ops.size() >= 6) {
                        if (rec.ops[0] + rec.ops[1] <= strtab.size())
                            fname = strtab.substr(static_cast<size_t>(rec.ops[0]), static_cast<size_t>(rec.ops[1]));
                        tyIdx = rec.ops[2];
                        isProto = rec.ops[4] != 0;
                    } else {
                        isProto = rec.ops[2] != 0;
                    }
                    ValueEntry gv;
                    gv.name = fname;
                    gv.type = getTy(tyIdx);
                    if (!isProto) {
                        AirFunction fn;
                        fn.name = fname;
                        if (gv.type && gv.type->kind == TypeKind::Struct && !gv.type->fields.empty()) {
                            fn.retType = gv.type->fields[0];
                            for (size_t i = 1; i < gv.type->fields.size(); i++) {
                                AirParam p;
                                p.name = "%" + std::to_string(i - 1);
                                p.type = gv.type->fields[i];
                                if (p.type && p.type->kind == TypeKind::Ptr) p.addressSpace = p.type->addrSpace;
                                fn.params.push_back(std::move(p));
                            }
                        }
                        gv.funcIndex = static_cast<int32_t>(mod.functions.size());
                        definedFuncIndices.push_back(static_cast<uint32_t>(mod.functions.size()));
                        mod.functions.push_back(std::move(fn));
                    }
                    globalVals.push_back(std::move(gv));
                }
            },
            [&](uint32_t subId, uint32_t subW) -> bool {
                if (subId == kBlkTypeNew) {
                    return walkBlock(subId, subW, [&](const BitRecord &r) { handleTypeRecord(r); }, nullptr);
                }
                if (subId == kBlkConstants) {
                    parseConstantsBlock(subW, globalVals);
                    return true;
                }
                if (subId == kBlkMetadata) {
                    parseMetadataBlock(subW);
                    return true;
                }
                if (subId == kBlkFunction) {
                    parseFunctionBlock(subW);
                    return true;
                }
                if (subId == kBlkValueSymtab) {
                    return walkBlock(subId, subW, [&](const BitRecord &r) {
                        if (r.code == 1 && r.ops.size() >= 2) {
                            uint64_t vid = r.ops[0];
                            std::string nm;
                            for (size_t i = 1; i < r.ops.size(); i++) nm.push_back(static_cast<char>(r.ops[i]));
                            if (vid < globalVals.size()) {
                                globalVals[static_cast<size_t>(vid)].name = nm;
                                int32_t fi = globalVals[static_cast<size_t>(vid)].funcIndex;
                                if (fi >= 0 && static_cast<size_t>(fi) < mod.functions.size())
                                    mod.functions[static_cast<size_t>(fi)].name = nm;
                            }
                        }
                    }, nullptr);
                }
                return false;
            });
        applyBitcodeAirMetadata();
        return ok;
    }

    bool decodeTop() {
        if (br.readBits(32) != 0xDEC04342u) {
            err = "not LLVM bitcode (expected BC\\xc0\\xde)";
            return false;
        }
        uint64_t modBitStart = 0;
        uint32_t modAbbrevW = 2;
        bool foundMod = false;
        while (!br.eof()) {
            uint64_t abId = br.readBits(2);
            if (abId != 1) break;
            uint32_t blkId = static_cast<uint32_t>(br.readVbr(8));
            uint32_t abW = static_cast<uint32_t>(br.readVbr(4));
            br.align32();
            uint64_t numWords = br.readBits(32);
            uint64_t blkStart = br.tellBits();
            uint64_t blkEnd = blkStart + numWords * 32ull;
            if (blkId == kBlkStrtab) {
                walkBlock(blkId, abW, [&](const BitRecord &rec) {
                    if (rec.code == 1 && rec.blobPtr && rec.blobLen)
                        strtab.assign(reinterpret_cast<const char *>(rec.blobPtr), rec.blobLen);
                }, nullptr);
            } else if (blkId == kBlkModule) {
                modBitStart = blkStart;
                modAbbrevW = abW;
                foundMod = true;
            }
            br.seekBits(blkEnd);
        }
        if (!foundMod) { err = "no MODULE_BLOCK found in bitcode"; return false; }
        br.seekBits(modBitStart);
        return parseModule(modAbbrevW);
    }
};

} // namespace

bool parseMetallibContainer(const uint8_t *data, size_t size,
                            std::vector<MetallibEntry> &entriesOut,
                            std::string &errOut) {
    entriesOut.clear();
    if (!data || size < 0x58 || std::memcmp(data, "MTLB", 4) != 0) {
        errOut = "not a valid Apple MTLB metallib container";
        return false;
    }
    const uint64_t fnListOff = rd64(data + 0x18);
    const uint64_t bcSecOff  = rd64(data + 0x48);
    const uint64_t bcSecSize = rd64(data + 0x50);
    if (fnListOff + 4 > size || bcSecOff > size) {
        errOut = "corrupt MTLB section offsets";
        return false;
    }
    const uint32_t count = rd32(data + fnListOff);
    size_t pos = static_cast<size_t>(fnListOff) + 4;
    for (uint32_t k = 0; k < count && pos + 4 <= size; k++) {
        const uint32_t entrySz = rd32(data + pos);
        if (entrySz < 4 || pos + entrySz > size) break;
        size_t q = pos + 4, end = pos + entrySz;
        MetallibEntry e;
        uint64_t bcRelOff = 0;
        while (q + 4 <= end) {
            const uint8_t *tag = data + q; q += 4;
            if (std::memcmp(tag, "ENDT", 4) == 0) break;
            if (q + 2 > end) break;
            const uint16_t len = rd16(data + q); q += 2;
            if (q + len > end) break;
            if (std::memcmp(tag, "NAME", 4) == 0 && len > 0) {
                size_t slen = strnlen(reinterpret_cast<const char *>(data + q), len);
                e.name.assign(reinterpret_cast<const char *>(data + q), slen);
            } else if (std::memcmp(tag, "TYPE", 4) == 0 && len >= 1) {
                uint8_t t = data[q];
                if (t == 0) e.stage = Stage::Vertex;
                else if (t == 1) e.stage = Stage::Fragment;
                else if (t == 2) e.stage = Stage::Compute;
            } else if (std::memcmp(tag, "OFFT", 4) == 0 && len >= 24) {
                bcRelOff = rd64(data + q + 16);
            } else if (std::memcmp(tag, "MDSZ", 4) == 0 && len >= 8) {
                e.bitcodeSize = rd64(data + q);
            }
            q += len;
        }
        e.bitcodeOffset = bcSecOff + bcRelOff;
        if (!e.bitcodeSize && bcSecSize > bcRelOff) e.bitcodeSize = bcSecSize - bcRelOff;
        if (!e.name.empty()) entriesOut.push_back(std::move(e));
        pos = end;
    }
    return !entriesOut.empty();
}

bool parseAirBitcode(const uint8_t *data, size_t size, AirModule &out, std::string &errOut) {
    if (!data || size < 16) { errOut = "bitcode buffer too small"; return false; }
    if (rd32(data) == 0x0B17C0DEu && size >= 20) {
        uint32_t off = rd32(data + 8);
        uint32_t sz = rd32(data + 12);
        if (off < size) {
            data += off;
            size = std::min<size_t>(size - off, sz ? sz : (size - off));
        }
    }
    BcDecoder dec(data, size, out);
    if (!dec.decodeTop()) {
        errOut = dec.err;
        return false;
    }
    return true;
}

bool parseMetallibFunction(const uint8_t *data, size_t size,
                           const std::string &funcName,
                           AirModule &out, std::string &errOut) {
    std::vector<MetallibEntry> entries;
    if (!parseMetallibContainer(data, size, entries, errOut)) return false;
    for (const auto &e : entries) {
        if (funcName.empty() || e.name == funcName) {
            if (e.bitcodeOffset >= size) continue;
            size_t avail = std::min<size_t>(static_cast<size_t>(e.bitcodeSize), size - static_cast<size_t>(e.bitcodeOffset));
            return parseAirBitcode(data + e.bitcodeOffset, avail, out, errOut);
        }
    }
    errOut = "function not found in MTLB container: " + funcName;
    return false;
}

} // namespace air
