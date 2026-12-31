//
//  air2aco_main.cpp — Standalone CLI for air2aco (Open-Source Apple AIR -> NIR -> ACO -> RDNA3 ISA).
//  Usage: air2aco <input.ll> [--dump-nir] [--dump-asm] [--out <isa.bin>] [--run-test [N]]
//
#include "air_compiler.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: air2aco <input.ll|input.metallib> [--func <name>] [--wg X,Y,Z] [--dump-nir] [--dump-asm] [--out <isa.bin>] [--run-test [N]]\n");
        return 2;
    }
    const char *inPath = argv[1];
    const char *outPath = nullptr;
    const char *funcName = nullptr;
    phx::CompileOptions opts;
    bool runTest = false;
    bool dumpAir = false;
    uint32_t testCount = 4096;

    for (int i = 2; i < argc; i++) {
        if (!std::strcmp(argv[i], "--dump-nir")) opts.dumpNir = true;
        else if (!std::strcmp(argv[i], "--dump-asm")) opts.dumpAsm = true;
        else if (!std::strcmp(argv[i], "--dump-air")) dumpAir = true;
        else if (!std::strcmp(argv[i], "--no-opt")) opts.optimize = false;
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) outPath = argv[++i];
        else if (!std::strcmp(argv[i], "--func") && i + 1 < argc) funcName = argv[++i];
        else if (!std::strcmp(argv[i], "--wg") && i + 1 < argc) {
            unsigned wx = 64, wy = 1, wz = 1;
            if (std::sscanf(argv[++i], "%u,%u,%u", &wx, &wy, &wz) >= 1) {
                opts.workgroupSize[0] = wx ? wx : 1;
                opts.workgroupSize[1] = wy ? wy : 1;
                opts.workgroupSize[2] = wz ? wz : 1;
            }
        } else if (!std::strcmp(argv[i], "--run-test")) {
            runTest = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                testCount = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    std::ifstream ifs(inPath, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "air2aco: cannot open %s\n", inPath);
        return 1;
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    air::AirModule mod;
    std::string err;
    bool parsed = false;
    if (raw.size() >= 4 && !std::memcmp(raw.data(), "MTLB", 4)) {
        parsed = air::parseMetallibFunction(reinterpret_cast<const uint8_t *>(raw.data()), raw.size(),
                                            funcName ? funcName : "", mod, err);
    } else if (raw.size() >= 4 && ((static_cast<uint8_t>(raw[0]) == 0x42 && static_cast<uint8_t>(raw[1]) == 0x43) ||
                                   (static_cast<uint8_t>(raw[0]) == 0xDE && static_cast<uint8_t>(raw[1]) == 0xC0))) {
        parsed = air::parseAirBitcode(reinterpret_cast<const uint8_t *>(raw.data()), raw.size(), mod, err);
    } else {
        parsed = air::parseAirTextIR(raw, mod, err);
    }
    if (!parsed) {
        std::fprintf(stderr, "air2aco: parse error: %s\n", err.c_str());
        return 1;
    }

    if (dumpAir) {
        for (const auto &f : mod.functions) {
            if (f.blocks.empty()) continue;
            if (funcName && f.name != funcName) continue;
            std::printf("DEFINE @%s (stage=%d params=%zu blocks=%zu)\n", f.name.c_str(), (int)f.stage, f.params.size(), f.blocks.size());
            for (size_t pi = 0; pi < f.params.size(); pi++) {
                const auto &p = f.params[pi];
                std::printf("  param[%zu] %s sem=%d loc=%u as=%u kind=%d bw=%u ne=%u\n",
                            pi, p.name.c_str(), (int)p.semantic, p.locationIndex, p.addressSpace,
                            p.type ? (int)p.type->kind : -1, p.type ? p.type->bitWidth : 0, p.type ? p.type->numElems : 0);
            }
            for (const auto &bl : f.blocks) {
                std::printf(" %s:\n", bl.label.c_str());
                for (const auto &in : bl.insts) {
                    std::printf("   %s%s%s", in.result.empty() ? "" : in.result.c_str(),
                                in.result.empty() ? "" : " = ", in.opcode.c_str());
                    if (!in.predicate.empty()) std::printf(" %s", in.predicate.c_str());
                    if (!in.callee.empty()) std::printf(" @%s", in.callee.c_str());
                    std::printf("(");
                    for (size_t oi = 0; oi < in.operands.size(); oi++) {
                        if (oi) std::printf(", ");
                        const auto &o = in.operands[oi];
                        if (o.kind == air::AirOperand::Kind::Reg) std::printf("%s", o.name.c_str());
                        else if (o.kind == air::AirOperand::Kind::IntConst) std::printf("%lld", (long long)o.intVal);
                        else if (o.kind == air::AirOperand::Kind::FloatConst) std::printf("%g", o.floatVal);
                        else if (o.kind == air::AirOperand::Kind::Global) std::printf("@%s", o.name.c_str());
                        else if (o.kind == air::AirOperand::Kind::ZeroInit) std::printf("zero");
                        else std::printf("undef");
                    }
                    std::printf(")");
                    if (!in.trueLabel.empty()) std::printf(" -> %s", in.trueLabel.c_str());
                    if (!in.falseLabel.empty()) std::printf(" / %s", in.falseLabel.c_str());
                    std::printf("\n");
                }
            }
        }
        return 0;
    }

    // Pick requested function, else first compute kernel with a body (or first function with a body)
    const air::AirFunction *target = &mod.functions[0];
    for (const auto &f : mod.functions) {
        if (funcName && f.name == funcName && !f.blocks.empty()) { target = &f; break; }
    }
    if (!funcName || target->name != funcName) {
        for (const auto &f : mod.functions) {
            if (f.stage == air::Stage::Compute && !f.blocks.empty()) { target = &f; break; }
        }
        if (target->blocks.empty()) {
            for (const auto &f : mod.functions) {
                if (!f.blocks.empty()) { target = &f; break; }
            }
        }
    }

    opts.module = &mod;
    phx::CompiledShader cs;
    if (!phx::compileAirToAco(*target, opts, cs, err)) {
        std::fprintf(stderr, "air2aco: compile error: %s\n", err.c_str());
        return 1;
    }

    std::printf("air2aco: compiled @%s -> RDNA3 gfx1103 (%zu bytes, %u dw) in %llu us "
                "(SGPRs=%u VGPRs=%u LDS=%u wave=%u rsrc1=0x%08x rsrc2=0x%08x rsrc3=0x%08x)\n",
                cs.entryName.c_str(), cs.code.size() * 4u, static_cast<unsigned>(cs.code.size()),
                static_cast<unsigned long long>(cs.compileUs),
                cs.numSgprs, cs.numVgprs, cs.ldsSize, cs.waveSize,
                cs.rsrc1, cs.rsrc2, cs.rsrc3);

    if (opts.dumpNir && !cs.nirText.empty()) {
        std::printf("\n=== NIR ===\n%s\n", cs.nirText.c_str());
    }
    if (opts.dumpAsm && !cs.asmText.empty()) {
        std::printf("\n=== RDNA3 (gfx1103) ISA ===\n%s\n", cs.asmText.c_str());
    }
    if (outPath) {
        std::ofstream ofs(outPath, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(cs.code.data()), static_cast<std::streamsize>(cs.code.size() * 4u));
        std::printf("air2aco: wrote %zu bytes to %s\n", cs.code.size() * 4u, outPath);
    }

    if (runTest) {
        std::string report;
        bool ok = phx::runDirectComputeVerify(cs, testCount, report);
        std::printf("\n=== 780M DIRECT HARDWARE RUN ===\n%s\n", report.c_str());
        return ok ? 0 : 1;
    }
    return 0;
}
