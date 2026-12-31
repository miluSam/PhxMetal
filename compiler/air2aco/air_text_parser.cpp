//
//  air_text_parser.cpp — Clean, self-contained LLVM/AIR 2.8 (.ll) text IR parser.
//  Zero external LLVM dependency; parses real macOS Tahoe air64_v28 shaders into air::AirModule.
//
#include "air_ir.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace air {

namespace {

static std::string trim(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
    return s.substr(a, b - a);
}

static std::string stripComment(const std::string &line) {
    bool inStr = false;
    for (size_t i = 0; i < line.size(); i++) {
        if (line[i] == '"' && (i == 0 || line[i - 1] != '\\')) inStr = !inStr;
        if (!inStr && line[i] == ';') return line.substr(0, i);
    }
    return line;
}

class Cursor {
public:
    explicit Cursor(std::string s) : str(std::move(s)), pos(0) {}
    void skipWs() {
        while (pos < str.size() && std::isspace(static_cast<unsigned char>(str[pos]))) pos++;
    }
    bool eof() { skipWs(); return pos >= str.size(); }
    char peek() { skipWs(); return pos < str.size() ? str[pos] : '\0'; }
    bool consume(char c) {
        skipWs();
        if (pos < str.size() && str[pos] == c) { pos++; return true; }
        return false;
    }
    bool consumeWord(const char *w) {
        skipWs();
        size_t n = std::strlen(w);
        if (pos + n <= str.size() && str.compare(pos, n, w) == 0) {
            if (pos + n == str.size() || !isIdentChar(str[pos + n])) {
                pos += n;
                return true;
            }
        }
        return false;
    }
    static bool isIdentChar(char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-' || c == '+' || c == '$';
    }
    std::string readIdent() {
        skipWs();
        if (pos >= str.size()) return "";
        if (str[pos] == '"') {
            pos++;
            std::string out;
            while (pos < str.size() && str[pos] != '"') {
                out.push_back(str[pos++]);
            }
            if (pos < str.size() && str[pos] == '"') pos++;
            return out;
        }
        size_t start = pos;
        if (str[pos] == '%' || str[pos] == '@' || str[pos] == '!' || str[pos] == '#') {
            pos++;
            if (pos < str.size() && str[pos] == '"') {
                pos++;
                std::string out(1, str[start]);
                while (pos < str.size() && str[pos] != '"') out.push_back(str[pos++]);
                if (pos < str.size() && str[pos] == '"') pos++;
                return out;
            }
        }
        while (pos < str.size() && isIdentChar(str[pos])) pos++;
        return str.substr(start, pos - start);
    }
    std::string readQuoted() {
        skipWs();
        if (pos >= str.size() || str[pos] != '"') return "";
        pos++;
        std::string out;
        while (pos < str.size() && str[pos] != '"') out.push_back(str[pos++]);
        if (pos < str.size() && str[pos] == '"') pos++;
        return out;
    }
    std::string rest() { skipWs(); return str.substr(pos); }
    size_t tell() const { return pos; }
    void seek(size_t p) { pos = p; }
    std::string str;
    size_t pos;
};

static std::shared_ptr<AirType> makeScalar(TypeKind k, uint32_t bits) {
    auto t = std::make_shared<AirType>();
    t->kind = k;
    t->bitWidth = bits;
    return t;
}

static std::shared_ptr<AirType> parseType(Cursor &c, const AirModule &mod) {
    c.skipWs();
    if (c.peek() == '<' && c.pos + 1 < c.str.size() && c.str[c.pos + 1] == '{') {
        // Packed struct: <{ T0, T1, ... }>
        c.pos += 2;
        auto st = std::make_shared<AirType>();
        st->kind = TypeKind::Struct;
        while (!c.eof() && !(c.peek() == '}' && c.pos + 1 < c.str.size() && c.str[c.pos + 1] == '>')) {
            size_t before = c.tell();
            st->fields.push_back(parseType(c, mod));
            c.consume(',');
            if (c.tell() == before) { c.pos++; break; }
        }
        c.consume('}');
        c.consume('>');
        return st;
    }
    if (c.consume('<')) {
        // Vector: <N x T>
        std::string numStr = c.readIdent();
        uint32_t n = static_cast<uint32_t>(std::strtoul(numStr.c_str(), nullptr, 10));
        c.consumeWord("x");
        auto elem = parseType(c, mod);
        c.consume('>');
        auto v = std::make_shared<AirType>();
        v->kind = TypeKind::Vector;
        v->numElems = n;
        v->elem = elem;
        return v;
    }
    if (c.consume('[')) {
        std::string numStr = c.readIdent();
        uint32_t n = static_cast<uint32_t>(std::strtoul(numStr.c_str(), nullptr, 10));
        c.consumeWord("x");
        auto elem = parseType(c, mod);
        c.consume(']');
        auto a = std::make_shared<AirType>();
        a->kind = TypeKind::Array;
        a->numElems = n;
        a->elem = elem;
        return a;
    }
    if (c.consume('{')) {
        auto st = std::make_shared<AirType>();
        st->kind = TypeKind::Struct;
        while (!c.eof() && c.peek() != '}') {
            size_t before = c.tell();
            st->fields.push_back(parseType(c, mod));
            c.consume(',');
            if (c.tell() == before) { c.pos++; break; }
        }
        c.consume('}');
        return st;
    }
    std::string tok = c.readIdent();
    if (tok == "void") return makeScalar(TypeKind::Void, 0);
    if (tok == "half") return makeScalar(TypeKind::Float, 16);
    if (tok == "float") return makeScalar(TypeKind::Float, 32);
    if (tok == "double") return makeScalar(TypeKind::Float, 64);
    if (tok.size() >= 2 && tok[0] == 'i' && std::isdigit(static_cast<unsigned char>(tok[1]))) {
        uint32_t bits = static_cast<uint32_t>(std::strtoul(tok.c_str() + 1, nullptr, 10));
        return makeScalar(TypeKind::Int, bits);
    }
    if (tok == "ptr") {
        auto p = std::make_shared<AirType>();
        p->kind = TypeKind::Ptr;
        p->bitWidth = 64;
        if (c.consumeWord("addrspace")) {
            c.consume('(');
            std::string as = c.readIdent();
            p->addrSpace = static_cast<uint32_t>(std::strtoul(as.c_str(), nullptr, 10));
            c.consume(')');
        }
        return p;
    }
    if (!tok.empty() && tok[0] == '%') {
        auto it = mod.structTypes.find(tok);
        if (it != mod.structTypes.end()) return it->second;
        auto st = std::make_shared<AirType>();
        st->kind = TypeKind::Struct;
        st->structName = tok;
        return st;
    }
    return makeScalar(TypeKind::Int, 32);
}

static void skipParamAttrs(Cursor &c) {
    while (!c.eof()) {
        size_t save = c.tell();
        if (c.peek() == '"') {
            c.readQuoted();
            continue;
        }
        std::string w = c.readIdent();
        if (w == "noundef" || w == "readonly" || w == "writeonly" || w == "nocapture" ||
            w == "noalias" || w == "nonnull" || w == "signext" || w == "zeroext" ||
            w == "returned" || w == "inreg" || w == "immarg") {
            continue;
        }
        if (w == "align") {
            c.readIdent(); // number
            continue;
        }
        if (w == "dereferenceable" || w == "captures" || w == "range" || w == "byval" || w == "sret") {
            if (c.consume('(')) {
                int depth = 1;
                while (!c.eof() && depth > 0) {
                    char ch = c.str[c.pos++];
                    if (ch == '(') depth++;
                    else if (ch == ')') depth--;
                }
            }
            continue;
        }
        c.seek(save);
        break;
    }
}

static double parseFloatLiteral(const std::string &tok) {
    // Handle LLVM hex floats: 0x... (double bits) or 0xH... (half bits)
    if (tok.size() > 3 && tok[0] == '0' && tok[1] == 'x' && tok[2] == 'H') {
        uint16_t h = static_cast<uint16_t>(std::strtoul(tok.c_str() + 3, nullptr, 16));
        uint32_t sign = (h >> 15) & 1u;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t frac = h & 0x3FFu;
        uint32_t fbits = 0;
        if (exp == 0) fbits = (sign << 31);
        else if (exp == 31) fbits = (sign << 31) | 0x7F800000u | (frac << 13);
        else fbits = (sign << 31) | ((exp + 112u) << 23) | (frac << 13);
        float f = 0.0f;
        std::memcpy(&f, &fbits, sizeof(f));
        return static_cast<double>(f);
    }
    if (tok.size() > 2 && tok[0] == '0' && tok[1] == 'x') {
        uint64_t bits = std::strtoull(tok.c_str() + 2, nullptr, 16);
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        return d;
    }
    return std::strtod(tok.c_str(), nullptr);
}

static AirOperand parseOperand(Cursor &c, const std::shared_ptr<AirType> &ty, const AirModule &mod) {
    AirOperand op;
    op.type = ty;
    c.skipWs();
    if (c.consumeWord("splat")) {
        c.consume('(');
        auto ety = parseType(c, mod);
        op = parseOperand(c, ety, mod);
        op.type = ty;
        op.isSplat = true;
        c.consume(')');
        return op;
    }
    if (c.consumeWord("zeroinitializer")) {
        op.kind = AirOperand::Kind::ZeroInit;
        return op;
    }
    if (c.consumeWord("undef") || c.consumeWord("poison")) {
        op.kind = AirOperand::Kind::Undef;
        return op;
    }
    if (c.consumeWord("true")) {
        op.kind = AirOperand::Kind::IntConst;
        op.intVal = 1;
        return op;
    }
    if (c.consumeWord("false")) {
        op.kind = AirOperand::Kind::IntConst;
        op.intVal = 0;
        return op;
    }
    if (c.consumeWord("null")) {
        op.kind = AirOperand::Kind::IntConst;
        op.intVal = 0;
        return op;
    }
    if (c.peek() == '<') {
        // Constant vector <float 1.0, float 2.0, ...> — preserve every lane!
        c.consume('<');
        bool isFloat = (ty && ty->elem && ty->elem->kind == TypeKind::Float);
        op.kind = isFloat ? AirOperand::Kind::FloatConst : AirOperand::Kind::IntConst;
        while (!c.eof() && c.peek() != '>') {
            size_t before = c.tell();
            auto ety = parseType(c, mod);
            AirOperand lane = parseOperand(c, ety, mod);
            double v = 0.0;
            if (lane.kind == AirOperand::Kind::FloatConst) v = lane.floatVal;
            else if (lane.kind == AirOperand::Kind::IntConst) v = static_cast<double>(lane.intVal);
            op.constVecVals.push_back(v);
            c.consume(',');
            if (c.tell() == before) { c.pos++; break; }
        }
        c.consume('>');
        if (!op.constVecVals.empty()) {
            op.floatVal = op.constVecVals[0];
            op.intVal = static_cast<int64_t>(op.constVecVals[0]);
        }
        return op;
    }
    std::string tok = c.readIdent();
    if (!tok.empty() && tok[0] == '%') {
        op.kind = AirOperand::Kind::Reg;
        op.name = tok;
        return op;
    }
    if (!tok.empty() && tok[0] == '@') {
        op.kind = AirOperand::Kind::Global;
        op.name = tok;
        return op;
    }
    bool isFloat = (ty && (ty->kind == TypeKind::Float || (ty->kind == TypeKind::Vector && ty->elem && ty->elem->kind == TypeKind::Float)));
    if (isFloat) {
        op.kind = AirOperand::Kind::FloatConst;
        op.floatVal = parseFloatLiteral(tok);
    } else {
        op.kind = AirOperand::Kind::IntConst;
        op.intVal = std::strtoll(tok.c_str(), nullptr, 0);
    }
    return op;
}

static bool parseMetadataTuple(const std::string &rhs, std::vector<std::string> &tokens) {
    size_t l = rhs.find('{');
    size_t r = rhs.rfind('}');
    if (l == std::string::npos || r == std::string::npos || r <= l) return false;
    std::string inner = rhs.substr(l + 1, r - l - 1);
    Cursor c(inner);
    while (!c.eof()) {
        c.skipWs();
        size_t before = c.tell();
        if (c.peek() == '!') {
            size_t save = c.tell();
            c.pos++;
            if (c.pos < c.str.size() && c.str[c.pos] == '"') {
                std::string s = c.readQuoted();
                tokens.push_back("\"" + s + "\"");
            } else {
                c.seek(save);
                tokens.push_back(c.readIdent());
            }
        } else if (c.peek() == '[' || c.peek() == '{') {
            char open = c.str[c.pos++], close = (open == '[') ? ']' : '}';
            int depth = 1;
            while (!c.eof() && depth > 0) {
                char ch = c.str[c.pos++];
                if (ch == open) depth++;
                else if (ch == close) depth--;
            }
        } else {
            // Skip optional type prefix like "i32", "ptr"
            std::string w = c.readIdent();
            if (w == "i32" || w == "i64" || w == "i8" || w == "i1" || w == "ptr") {
                if (c.consumeWord("addrspace")) {
                    c.consume('('); c.readIdent(); c.consume(')');
                }
                if (!c.eof() && c.peek() != ',') {
                    std::string v = c.readIdent();
                    tokens.push_back(v);
                }
            } else if (!w.empty()) {
                tokens.push_back(w);
            }
        }
        c.consume(',');
        if (c.tell() == before) c.pos++;
    }
    return true;
}

static uint32_t parseUserLocIndex(const std::string &tok, uint32_t fallback) {
    // Handles "\"user(locn3)\"" or "\"locn3\""
    size_t p = tok.find("locn");
    if (p != std::string::npos)
        return static_cast<uint32_t>(std::strtoul(tok.c_str() + p + 4, nullptr, 10));
    return fallback;
}

static void applyAirMetadata(AirModule &mod) {
    auto applyStage = [&](const char *mdKey, Stage st) {
        auto it = mod.namedMetadata.find(mdKey);
        if (it == mod.namedMetadata.end()) return;
        for (uint32_t rootId : it->second) {
            auto mit = mod.metadata.find(rootId);
            if (mit == mod.metadata.end() || mit->second.empty()) continue;
            std::string fnName = mit->second[0];
            if (!fnName.empty() && fnName[0] == '@') fnName = fnName.substr(1);
            AirFunction *fn = nullptr;
            for (auto &f : mod.functions) {
                if (f.name == fnName) { fn = &f; break; }
            }
            if (!fn) continue;
            fn->stage = st;
            // Output semantics list (mit->second[1]) for vertex/fragment stages
            if (mit->second.size() >= 2 && !mit->second[1].empty() && mit->second[1][0] == '!') {
                uint32_t outListId = static_cast<uint32_t>(std::strtoul(mit->second[1].c_str() + 1, nullptr, 10));
                auto oit = mod.metadata.find(outListId);
                if (oit != mod.metadata.end()) {
                    uint32_t nextUserLoc = 0;
                    for (const std::string &ref : oit->second) {
                        if (ref.empty() || ref[0] != '!') continue;
                        uint32_t oid = static_cast<uint32_t>(std::strtoul(ref.c_str() + 1, nullptr, 10));
                        auto opit = mod.metadata.find(oid);
                        if (opit == mod.metadata.end() || opit->second.empty()) continue;
                        const auto &toks = opit->second;
                        AirOutput ao;
                        for (size_t k = 0; k < toks.size(); k++) {
                            const std::string &t = toks[k];
                            if (t == "\"air.position\"") ao.semantic = OutputSemantic::Position;
                            else if (t == "\"air.point_size\"") ao.semantic = OutputSemantic::PointSize;
                            else if (t == "\"air.vertex_output\"") {
                                ao.semantic = OutputSemantic::VertexOutput;
                                if (k + 1 < toks.size()) {
                                    ao.userName = toks[k + 1];
                                    ao.locationIndex = parseUserLocIndex(toks[k + 1], nextUserLoc++);
                                } else {
                                    ao.locationIndex = nextUserLoc++;
                                }
                            } else if (t == "\"air.render_target\"") {
                                ao.semantic = OutputSemantic::RenderTarget;
                                if (k + 1 < toks.size())
                                    ao.locationIndex = static_cast<uint32_t>(std::strtoul(toks[k + 1].c_str(), nullptr, 10));
                            } else if (t == "\"air.depth\"") {
                                ao.semantic = OutputSemantic::Depth;
                            }
                        }
                        fn->outputs.push_back(std::move(ao));
                    }
                }
            }
            if (mit->second.size() >= 3 && !mit->second[2].empty() && mit->second[2][0] == '!') {
                uint32_t argListId = static_cast<uint32_t>(std::strtoul(mit->second[2].c_str() + 1, nullptr, 10));
                auto ait = mod.metadata.find(argListId);
                if (ait == mod.metadata.end()) continue;
                uint32_t nextInLoc = 0;
                for (const std::string &ref : ait->second) {
                    if (ref.empty() || ref[0] != '!') continue;
                    uint32_t pid = static_cast<uint32_t>(std::strtoul(ref.c_str() + 1, nullptr, 10));
                    auto pit = mod.metadata.find(pid);
                    if (pit == mod.metadata.end() || pit->second.empty()) continue;
                    const auto &toks = pit->second;
                    uint32_t idx = static_cast<uint32_t>(std::strtoul(toks[0].c_str(), nullptr, 10));
                    if (idx >= fn->params.size()) continue;
                    AirParam &p = fn->params[idx];
                    for (size_t k = 1; k < toks.size(); k++) {
                        const std::string &t = toks[k];
                        if (t == "\"air.buffer\"") p.semantic = ParamSemantic::Buffer;
                        else if (t == "\"air.texture\"") p.semantic = ParamSemantic::Texture;
                        else if (t == "\"air.sampler\"") p.semantic = ParamSemantic::Sampler;
                        else if (t == "\"air.thread_position_in_grid\"") p.semantic = ParamSemantic::ThreadPositionInGrid;
                        else if (t == "\"air.thread_position_in_threadgroup\"") p.semantic = ParamSemantic::ThreadPositionInThreadgroup;
                        else if (t == "\"air.threadgroup_position_in_grid\"") p.semantic = ParamSemantic::ThreadgroupPositionInGrid;
                        else if (t == "\"air.threads_per_threadgroup\"") p.semantic = ParamSemantic::ThreadsPerThreadgroup;
                        else if (t == "\"air.threadgroups_per_grid\"") p.semantic = ParamSemantic::ThreadgroupsPerGrid;
                        else if (t == "\"air.thread_index_in_threadgroup\"") p.semantic = ParamSemantic::ThreadIndexInThreadgroup;
                        else if (t == "\"air.vertex_input\"") p.semantic = ParamSemantic::VertexInput;
                        else if (t == "\"air.fragment_input\"") {
                            p.semantic = ParamSemantic::FragmentInput;
                            if (k + 1 < toks.size() && toks[k + 1].find("user(") != std::string::npos)
                                p.locationIndex = parseUserLocIndex(toks[k + 1], nextInLoc++);
                            else
                                p.locationIndex = nextInLoc++;
                        } else if (t == "\"air.vertex_id\"") p.semantic = ParamSemantic::VertexId;
                        else if (t == "\"air.instance_id\"") p.semantic = ParamSemantic::InstanceId;
                        else if (t == "\"air.front_facing\"") p.semantic = ParamSemantic::FrontFacing;
                        else if (t == "\"air.position\"") p.semantic = ParamSemantic::FragCoord;
                        else if (t == "\"air.location_index\"" && k + 1 < toks.size()) {
                            p.locationIndex = static_cast<uint32_t>(std::strtoul(toks[++k].c_str(), nullptr, 10));
                        } else if (t == "\"air.address_space\"" && k + 1 < toks.size()) {
                            p.addressSpace = static_cast<uint32_t>(std::strtoul(toks[++k].c_str(), nullptr, 10));
                        } else if (t == "\"air.buffer_size\"" && k + 1 < toks.size()) {
                            p.bufferSize = static_cast<uint32_t>(std::strtoul(toks[++k].c_str(), nullptr, 10));
                        } else if (t == "\"air.read\"") {
                            p.readOnly = true;
                        }
                    }
                }
            }
        }
    };
    applyStage("!air.kernel", Stage::Compute);
    applyStage("!air.vertex", Stage::Vertex);
    applyStage("!air.fragment", Stage::Fragment);
}

} // namespace

bool parseAirTextIR(const std::string &source, AirModule &out, std::string &errOut) {
    std::istringstream iss(source);
    std::string rawLine;
    bool inFunc = false;
    AirFunction curFn;
    AirBlock curBlk;
    bool hasBlk = false;

    auto flushBlock = [&]() {
        if (hasBlk) {
            curFn.blocks.push_back(std::move(curBlk));
            curBlk = AirBlock{};
            hasBlk = false;
        }
    };

    while (std::getline(iss, rawLine)) {
        std::string line = trim(stripComment(rawLine));
        if (line.empty()) continue;

        if (!inFunc) {
            if (line.rfind("target triple", 0) == 0) {
                size_t q1 = line.find('"'), q2 = line.rfind('"');
                if (q1 != std::string::npos && q2 > q1)
                    out.targetTriple = line.substr(q1 + 1, q2 - q1 - 1);
                continue;
            }
            if (line[0] == '%' && line.find("= type") != std::string::npos) {
                size_t eq = line.find("= type");
                std::string sname = trim(line.substr(0, eq));
                Cursor c(line.substr(eq + 6));
                auto st = parseType(c, out);
                st->structName = sname;
                out.structTypes[sname] = st;
                continue;
            }
            if (line[0] == '!' && line.find('=') != std::string::npos) {
                size_t eq = line.find('=');
                std::string lhs = trim(line.substr(0, eq));
                std::string rhs = trim(line.substr(eq + 1));
                std::vector<std::string> toks;
                if (parseMetadataTuple(rhs, toks)) {
                    if (lhs.size() >= 2 && std::isdigit(static_cast<unsigned char>(lhs[1]))) {
                        uint32_t id = static_cast<uint32_t>(std::strtoul(lhs.c_str() + 1, nullptr, 10));
                        out.metadata[id] = std::move(toks);
                    } else {
                        std::vector<uint32_t> ids;
                        for (const auto &t : toks) {
                            if (t.size() >= 2 && t[0] == '!' && std::isdigit(static_cast<unsigned char>(t[1])))
                                ids.push_back(static_cast<uint32_t>(std::strtoul(t.c_str() + 1, nullptr, 10)));
                        }
                        out.namedMetadata[lhs] = std::move(ids);
                    }
                }
                continue;
            }
            if (line.rfind("define ", 0) == 0) {
                curFn = AirFunction{};
                Cursor c(line.substr(7));
                // Skip linkage/visibility/calling-conv qualifiers until return type
                while (!c.eof()) {
                    size_t sv = c.tell();
                    std::string w = c.readIdent();
                    if (w == "internal" || w == "private" || w == "external" || w == "linkonce_odr" ||
                        w == "weak_odr" || w == "dso_local" || w == "hidden" || w == "spir_kernel" ||
                        w == "local_unnamed_addr" || w == "unnamed_addr" || w == "noundef")
                        continue;
                    c.seek(sv);
                    break;
                }
                curFn.retType = parseType(c, out);
                std::string fname = c.readIdent();
                if (!fname.empty() && fname[0] == '@') fname = fname.substr(1);
                curFn.name = fname;
                if (c.consume('(')) {
                    uint32_t argIdx = 0;
                    while (!c.eof() && c.peek() != ')') {
                        size_t before = c.tell();
                        AirParam p;
                        p.type = parseType(c, out);
                        skipParamAttrs(c);
                        if (c.peek() == '%') {
                            p.name = c.readIdent();
                        } else {
                            p.name = "%" + std::to_string(argIdx);
                        }
                        if (p.type && p.type->kind == TypeKind::Ptr)
                            p.addressSpace = p.type->addrSpace;
                        curFn.params.push_back(std::move(p));
                        argIdx++;
                        c.consume(',');
                        if (c.tell() == before) { c.pos++; break; }
                    }
                    c.consume(')');
                }
                inFunc = true;
                curBlk = AirBlock{};
                curBlk.label = "entry";
                hasBlk = true;
                continue;
            }
            continue;
        }

        // Inside function body
        if (line == "}") {
            flushBlock();
            out.functions.push_back(std::move(curFn));
            inFunc = false;
            continue;
        }

        // Basic block label (e.g. "15:" or "loop.body:")
        if (line.back() == ':' && line.find('=') == std::string::npos && line.find(' ') == std::string::npos) {
            if (hasBlk && !curBlk.insts.empty()) flushBlock();
            curBlk.label = line.substr(0, line.size() - 1);
            hasBlk = true;
            continue;
        }

        // Parse instruction
        AirInst inst;
        Cursor c(line);
        // Check for "%res = ..."
        if (c.peek() == '%') {
            size_t sv = c.tell();
            std::string lhs = c.readIdent();
            if (c.consume('=')) {
                inst.result = lhs;
            } else {
                c.seek(sv);
            }
        }
        // Optional "tail" / "musttail"
        c.consumeWord("tail");
        c.consumeWord("musttail");
        inst.opcode = c.readIdent();

        // Skip fast-math / nuw / nsw / exact / inbounds flags
        auto skipOpFlags = [&]() {
            while (!c.eof()) {
                size_t sv = c.tell();
                std::string w = c.readIdent();
                if (w == "fast" || w == "nnan" || w == "ninf" || w == "nsz" || w == "arcp" ||
                    w == "contract" || w == "afn" || w == "reassoc") {
                    inst.isFastMath = true;
                    continue;
                }
                if (w == "nsw" || w == "nuw" || w == "exact" || w == "inbounds" || w == "disjoint" ||
                    w == "nneg" || w == "volatile" || w == "atomic") {
                    continue;
                }
                c.seek(sv);
                break;
            }
        };
        skipOpFlags();

        if (inst.opcode == "ret") {
            if (!c.consumeWord("void")) {
                auto ty = parseType(c, out);
                inst.resultType = ty;
                inst.operands.push_back(parseOperand(c, ty, out));
            }
        } else if (inst.opcode == "br") {
            if (c.consumeWord("label")) {
                std::string lbl = c.readIdent();
                if (!lbl.empty() && lbl[0] == '%') lbl = lbl.substr(1);
                inst.trueLabel = lbl;
            } else {
                auto cty = parseType(c, out);
                inst.operands.push_back(parseOperand(c, cty, out));
                c.consume(',');
                c.consumeWord("label");
                std::string t = c.readIdent();
                if (!t.empty() && t[0] == '%') t = t.substr(1);
                c.consume(',');
                c.consumeWord("label");
                std::string f = c.readIdent();
                if (!f.empty() && f[0] == '%') f = f.substr(1);
                inst.trueLabel = t;
                inst.falseLabel = f;
            }
        } else if (inst.opcode == "add" || inst.opcode == "sub" || inst.opcode == "mul" ||
                   inst.opcode == "udiv" || inst.opcode == "sdiv" || inst.opcode == "urem" || inst.opcode == "srem" ||
                   inst.opcode == "shl" || inst.opcode == "lshr" || inst.opcode == "ashr" ||
                   inst.opcode == "and" || inst.opcode == "or" || inst.opcode == "xor" ||
                   inst.opcode == "fadd" || inst.opcode == "fsub" || inst.opcode == "fmul" || inst.opcode == "fdiv" || inst.opcode == "frem") {
            auto ty = parseType(c, out);
            inst.resultType = ty;
            inst.operands.push_back(parseOperand(c, ty, out));
            c.consume(',');
            inst.operands.push_back(parseOperand(c, ty, out));
        } else if (inst.opcode == "fneg") {
            auto ty = parseType(c, out);
            inst.resultType = ty;
            inst.operands.push_back(parseOperand(c, ty, out));
        } else if (inst.opcode == "icmp" || inst.opcode == "fcmp") {
            inst.predicate = c.readIdent();
            auto ty = parseType(c, out);
            auto resTy = makeScalar(TypeKind::Int, 1);
            if (ty->kind == TypeKind::Vector) {
                auto vt = std::make_shared<AirType>();
                vt->kind = TypeKind::Vector;
                vt->numElems = ty->numElems;
                vt->elem = resTy;
                resTy = vt;
            }
            inst.resultType = resTy;
            inst.operands.push_back(parseOperand(c, ty, out));
            c.consume(',');
            inst.operands.push_back(parseOperand(c, ty, out));
        } else if (inst.opcode == "select") {
            auto cty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, cty, out));
            c.consume(',');
            auto vty = parseType(c, out);
            inst.resultType = vty;
            inst.operands.push_back(parseOperand(c, vty, out));
            c.consume(',');
            auto vty2 = parseType(c, out);
            inst.operands.push_back(parseOperand(c, vty2, out));
        } else if (inst.opcode == "zext" || inst.opcode == "sext" || inst.opcode == "trunc" ||
                   inst.opcode == "bitcast" || inst.opcode == "sitofp" || inst.opcode == "uitofp" ||
                   inst.opcode == "fptosi" || inst.opcode == "fptoui" || inst.opcode == "fpext" ||
                   inst.opcode == "fptrunc" || inst.opcode == "ptrtoint" || inst.opcode == "inttoptr" ||
                   inst.opcode == "addrspacecast") {
            auto sty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, sty, out));
            c.consumeWord("to");
            inst.resultType = parseType(c, out);
        } else if (inst.opcode == "freeze") {
            auto ty = parseType(c, out);
            inst.resultType = ty;
            inst.operands.push_back(parseOperand(c, ty, out));
        } else if (inst.opcode == "alloca") {
            auto ety = parseType(c, out);
            inst.gepBaseType = ety;
            auto p = std::make_shared<AirType>();
            p->kind = TypeKind::Ptr;
            p->bitWidth = 64;
            p->addrSpace = 0;
            inst.resultType = p;
        } else if (inst.opcode == "switch") {
            auto ty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, ty, out));
            c.consume(',');
            c.consumeWord("label");
            std::string defLbl = c.readIdent();
            if (!defLbl.empty() && defLbl[0] == '%') defLbl = defLbl.substr(1);
            inst.trueLabel = defLbl;
        } else if (inst.opcode == "insertvalue") {
            auto aty = parseType(c, out);
            inst.resultType = aty;
            inst.operands.push_back(parseOperand(c, aty, out));
            c.consume(',');
            auto vty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, vty, out));
            while (c.consume(',')) {
                uint32_t idx = static_cast<uint32_t>(std::strtoul(c.readIdent().c_str(), nullptr, 10));
                inst.indices.push_back(idx);
            }
        } else if (inst.opcode == "load") {
            auto ty = parseType(c, out);
            inst.resultType = ty;
            c.consume(',');
            auto pty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, pty, out));
        } else if (inst.opcode == "store") {
            auto vty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, vty, out));
            c.consume(',');
            auto pty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, pty, out));
        } else if (inst.opcode == "getelementptr") {
            inst.gepBaseType = parseType(c, out);
            c.consume(',');
            auto pty = parseType(c, out);
            inst.resultType = pty;
            inst.operands.push_back(parseOperand(c, pty, out));
            while (c.consume(',')) {
                auto ity = parseType(c, out);
                inst.operands.push_back(parseOperand(c, ity, out));
            }
        } else if (inst.opcode == "extractelement") {
            auto vty = parseType(c, out);
            inst.resultType = vty->elem ? vty->elem : makeScalar(TypeKind::Int, 32);
            inst.operands.push_back(parseOperand(c, vty, out));
            c.consume(',');
            auto ity = parseType(c, out);
            inst.operands.push_back(parseOperand(c, ity, out));
        } else if (inst.opcode == "insertelement") {
            auto vty = parseType(c, out);
            inst.resultType = vty;
            inst.operands.push_back(parseOperand(c, vty, out));
            c.consume(',');
            auto ety = parseType(c, out);
            inst.operands.push_back(parseOperand(c, ety, out));
            c.consume(',');
            auto ity = parseType(c, out);
            inst.operands.push_back(parseOperand(c, ity, out));
        } else if (inst.opcode == "shufflevector") {
            auto vty1 = parseType(c, out);
            inst.operands.push_back(parseOperand(c, vty1, out));
            c.consume(',');
            auto vty2 = parseType(c, out);
            inst.operands.push_back(parseOperand(c, vty2, out));
            c.consume(',');
            auto mty = parseType(c, out);
            auto resTy = std::make_shared<AirType>();
            resTy->kind = TypeKind::Vector;
            resTy->elem = vty1->elem;
            resTy->numElems = mty->numElems;
            inst.resultType = resTy;
            if (c.consumeWord("zeroinitializer")) {
                inst.shuffleMask.assign(mty->numElems, 0);
            } else if (c.consume('<')) {
                while (!c.eof() && c.peek() != '>') {
                    (void)parseType(c, out);
                    std::string m = c.readIdent();
                    if (m == "undef" || m == "poison") inst.shuffleMask.push_back(-1);
                    else inst.shuffleMask.push_back(std::atoi(m.c_str()));
                    c.consume(',');
                }
                c.consume('>');
            }
        } else if (inst.opcode == "extractvalue") {
            auto aty = parseType(c, out);
            inst.operands.push_back(parseOperand(c, aty, out));
            std::shared_ptr<AirType> cur = aty;
            while (c.consume(',')) {
                uint32_t idx = static_cast<uint32_t>(std::strtoul(c.readIdent().c_str(), nullptr, 10));
                inst.indices.push_back(idx);
                if (cur && cur->kind == TypeKind::Struct && idx < cur->fields.size()) cur = cur->fields[idx];
                else if (cur && cur->elem) cur = cur->elem;
            }
            inst.resultType = cur;
        } else if (inst.opcode == "phi") {
            auto ty = parseType(c, out);
            inst.resultType = ty;
            while (c.consume('[')) {
                AirPhiIncoming inc;
                inc.val = parseOperand(c, ty, out);
                c.consume(',');
                std::string lbl = c.readIdent();
                if (!lbl.empty() && lbl[0] == '%') lbl = lbl.substr(1);
                inc.label = lbl;
                c.consume(']');
                inst.phiIncomings.push_back(std::move(inc));
                c.consume(',');
            }
        } else if (inst.opcode == "call") {
            skipParamAttrs(c);
            inst.resultType = parseType(c, out);
            std::string cname = c.readIdent();
            if (!cname.empty() && cname[0] == '@') cname = cname.substr(1);
            inst.callee = cname;
            if (c.consume('(')) {
                while (!c.eof() && c.peek() != ')') {
                    size_t before = c.tell();
                    auto aty = parseType(c, out);
                    skipParamAttrs(c);
                    inst.operands.push_back(parseOperand(c, aty, out));
                    c.consume(',');
                    if (c.tell() == before) { c.pos++; break; }
                }
                c.consume(')');
            }
        }

        curBlk.insts.push_back(std::move(inst));
    }

    applyAirMetadata(out);
    if (out.functions.empty()) {
        errOut = "no functions found in AIR IR";
        return false;
    }
    return true;
}

} // namespace air
