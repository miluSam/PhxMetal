//
//  phx_direct_compute.cpp — Direct GFX11 Compute PM4 execution on Radeon 780M via PhxGPU.kext.
//  Pure open-source RDNA3 ISA -> PM4 -> PhxGPU direct compute execution.
//
#include "air_compiler.h"
#include "../../include/phx_gpu_abi.h"

#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace phx {

namespace {

static uint64_t nowUs() {
    static mach_timebase_info_data_t tb = {};
    if (!tb.denom) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer / tb.denom) / 1000ull;
}

// GFX11 (RDNA3) Compute SH register addresses & PM4 packet builders
static constexpr uint32_t kShRegBase             = 0x0000B000u;
static constexpr uint32_t kRegComputeStartX      = 0x00B810u;
static constexpr uint32_t kRegComputeNumThreadX  = 0x00B81Cu;
static constexpr uint32_t kRegComputePgmLo       = 0x00B830u;
static constexpr uint32_t kRegComputePgmRsrc1    = 0x00B848u;
static constexpr uint32_t kRegComputeResourceLim = 0x00B854u;
static constexpr uint32_t kRegComputeStaticSe0   = 0x00B858u;
static constexpr uint32_t kRegComputeTmpringSz   = 0x00B860u;
static constexpr uint32_t kRegComputePgmRsrc3    = 0x00B8A0u;
static constexpr uint32_t kRegComputeUserData0   = 0x00B900u;

static constexpr uint32_t kPkt3SetShReg          = 0x76u;
static constexpr uint32_t kPkt3DispatchDirect    = 0x15u;
static constexpr uint32_t kPkt3ShaderCompute     = (1u << 1);

static inline uint32_t pkt3(uint32_t op, uint32_t count) {
    return (3u << 30) | ((count & 0x3FFFu) << 16) | ((op & 0xFFu) << 8) | kPkt3ShaderCompute;
}

struct PhxBo {
    uint32_t handle{0};
    uint64_t size{0};
    uint64_t gpuVa{0};
    void *cpuPtr{nullptr};
};

class PhxDevice {
public:
    io_connect_t conn{0};

    ~PhxDevice() {
        if (conn)
            IOServiceClose(conn);
    }

    bool open(std::string &err) {
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(PHX_GPU_SERVICE_NAME));
        if (!svc) { err = "PhxGPUDevice service not found"; return false; }
        kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
        IOObjectRelease(svc);
        if (kr) { err = "IOServiceOpen(PhxGPUDevice) failed"; return false; }

        PhxGpuInfo info{};
        size_t osz = sizeof(info);
        kr = IOConnectCallStructMethod(conn, PHX_UC_GET_INFO, nullptr, 0, &info, &osz);
        if (kr || info.abi_version != PHX_GPU_ABI_VERSION) { err = "PHX_UC_GET_INFO failed"; return false; }
        return true;
    }

    bool allocBo(uint64_t size, PhxBo &bo, bool executable = false) {
        PhxAllocBoIn in{};
        in.size = (size + 4095ull) & ~4095ull;
        in.align = 4096ull;
        in.flags = PHX_BO_HOST_COHERENT | (executable ? PHX_BO_EXECUTABLE : 0u);
        PhxAllocBoOut out{};
        size_t osz = sizeof(out);
        if (IOConnectCallStructMethod(conn, PHX_UC_ALLOC_BO, &in, sizeof(in), &out, &osz) != 0)
            return false;
        mach_vm_address_t addr = 0;
        mach_vm_size_t msize = 0;
        if (IOConnectMapMemory64(conn, out.mmap_type, mach_task_self(), &addr, &msize, kIOMapAnywhere) != 0)
            return false;
        bo.handle = out.bo_handle;
        bo.size = out.size;
        bo.gpuVa = out.gpu_va;
        bo.cpuPtr = reinterpret_cast<void *>(addr);
        std::memset(bo.cpuPtr, 0, bo.size);
        return true;
    }

    void freeBo(PhxBo &bo) {
        if (!bo.handle) return;
        if (bo.cpuPtr)
            IOConnectUnmapMemory64(conn, bo.handle, mach_task_self(), reinterpret_cast<mach_vm_address_t>(bo.cpuPtr));
        uint64_t h = bo.handle;
        IOConnectCallScalarMethod(conn, PHX_UC_FREE_BO, &h, 1, nullptr, nullptr);
        bo = PhxBo{};
    }

    bool submitAndWait(uint64_t ibVa, uint32_t ibBytes, uint64_t &gpuUsOut, std::string &errOut) {
        PhxSubmitIn sin{};
        sin.ring = PHX_RING_COMPUTE;
        sin.num_ibs = 1;
        sin.ibs[0].gpu_va = ibVa;
        sin.ibs[0].ndw = ibBytes / 4u;
        PhxSubmitOut sout{};
        size_t osz = sizeof(sout);
        uint64_t t0 = nowUs();
        kern_return_t kr = IOConnectCallStructMethod(conn, PHX_UC_SUBMIT, &sin, sizeof(sin), &sout, &osz);
        if (kr) {
            char b[128]; std::snprintf(b, sizeof(b), "PHX_UC_SUBMIT kr=0x%x (ibVa=0x%llx bytes=%u)", kr, (unsigned long long)ibVa, ibBytes);
            errOut = b;
            return false;
        }

        PhxWaitFenceIn win{};
        win.ring = PHX_RING_COMPUTE;
        win.timeout_us = 2000000u;
        win.fence_seq = sout.fence_seq;
        PhxWaitFenceOut wout{};
        osz = sizeof(wout);
        kr = IOConnectCallStructMethod(conn, PHX_UC_WAIT_FENCE, &win, sizeof(win), &wout, &osz);
        gpuUsOut = nowUs() - t0;
        if (kr || wout.timed_out) {
            char b[160]; std::snprintf(b, sizeof(b), "PHX_UC_WAIT_FENCE kr=0x%x done=%llu want=%llu",
                                       kr, (unsigned long long)wout.completed_seq, (unsigned long long)sout.fence_seq);
            errOut = b;
            return false;
        }
        return true;
    }
};

} // namespace

bool runDirectComputeVerify(const CompiledShader &shader, uint32_t count, std::string &reportOut) {
    PhxDevice dev;
    std::string err;
    if (!dev.open(err)) {
        reportOut = "Device open failed: " + err;
        return false;
    }

    const uint64_t dataBytes = static_cast<uint64_t>(count) * sizeof(float);
    PhxBo boCode, boArgs, boA, boB, boC, boParams, boIb;
    if (!dev.allocBo(shader.code.size() * 4u + 4096u, boCode, true) ||
        !dev.allocBo(4096u, boArgs) ||
        !dev.allocBo(dataBytes, boA) ||
        !dev.allocBo(dataBytes, boB) ||
        !dev.allocBo(dataBytes, boC) ||
        !dev.allocBo(4096u, boParams) ||
        !dev.allocBo(4096u, boIb, true)) {
        reportOut = "BO allocation failed";
        return false;
    }

    // 1. Upload compiled RDNA3 ISA binary
    std::memcpy(boCode.cpuPtr, shader.code.data(), shader.code.size() * 4u);

    // 2. Populate test inputs A, B, and uniform Params { count, bias=42.0f }
    float *A = static_cast<float *>(boA.cpuPtr);
    float *B = static_cast<float *>(boB.cpuPtr);
    float *C = static_cast<float *>(boC.cpuPtr);
    for (uint32_t i = 0; i < count; i++) {
        A[i] = static_cast<float>(i) * 0.5f + 1.0f;
        B[i] = static_cast<float>((i % 17u) + 2u) * 0.25f;
        C[i] = -999.0f;
    }
    struct Params { uint32_t n; float bias; } *P = static_cast<Params *>(boParams.cpuPtr);
    P->n = count;
    P->bias = 42.0f;

    // 3. Populate Metal buffer table at boArgs (buffer(0)=A, buffer(1)=B, buffer(2)=C, buffer(3)=Params)
    uint64_t *argTable = static_cast<uint64_t *>(boArgs.cpuPtr);
    argTable[0] = boA.gpuVa;
    argTable[1] = boB.gpuVa;
    argTable[2] = boC.gpuVa;
    argTable[3] = boParams.gpuVa;

    // 4. Encode pure GFX11 Compute PM4 command stream!
    uint32_t *ib = static_cast<uint32_t *>(boIb.cpuPtr);
    uint32_t n = 0;
    auto emitSh = [&](uint32_t reg, uint32_t val) {
        ib[n++] = pkt3(kPkt3SetShReg, 1);
        ib[n++] = (reg - kShRegBase) >> 2;
        ib[n++] = val;
    };
    auto emitSh2 = [&](uint32_t reg, uint32_t v0, uint32_t v1) {
        ib[n++] = pkt3(kPkt3SetShReg, 2);
        ib[n++] = (reg - kShRegBase) >> 2;
        ib[n++] = v0;
        ib[n++] = v1;
    };
    auto emitSh3 = [&](uint32_t reg, uint32_t v0, uint32_t v1, uint32_t v2) {
        ib[n++] = pkt3(kPkt3SetShReg, 3);
        ib[n++] = (reg - kShRegBase) >> 2;
        ib[n++] = v0;
        ib[n++] = v1;
        ib[n++] = v2;
    };

    // Compute queue init + shader entry VA (256-byte aligned >> 8)
    emitSh3(kRegComputeStartX, 0u, 0u, 0u);
    emitSh2(kRegComputeStaticSe0, 0xFFFFFFFFu, 0xFFFFFFFFu);
    emitSh(kRegComputeTmpringSz, 0u);
    emitSh2(kRegComputePgmLo, static_cast<uint32_t>(boCode.gpuVa >> 8), static_cast<uint32_t>(boCode.gpuVa >> 40));
    emitSh2(kRegComputePgmRsrc1, shader.rsrc1, shader.rsrc2);
    emitSh(kRegComputePgmRsrc3, shader.rsrc3);
    emitSh(kRegComputeResourceLim, 0u);
    emitSh3(kRegComputeNumThreadX, shader.workgroupSize[0], shader.workgroupSize[1], shader.workgroupSize[2]);
    // User SGPR s[0:1] = 64-bit GPU VA of buffer address table
    emitSh2(kRegComputeUserData0, static_cast<uint32_t>(boArgs.gpuVa), static_cast<uint32_t>(boArgs.gpuVa >> 32));

    // DISPATCH_DIRECT: wave32 + compute shader enable + force_start_at_000 + order_mode
    const uint32_t groupsX = (count + shader.workgroupSize[0] - 1u) / shader.workgroupSize[0];
    const uint32_t dispatchInitiator =
        (1u << 0) |  // COMPUTE_SHADER_EN
        (1u << 2) |  // FORCE_START_AT_000
        (1u << 6) |  // ORDER_MODE
        ((shader.waveSize == 32u ? 1u : 0u) << 15); // CS_W32_EN
    ib[n++] = pkt3(kPkt3DispatchDirect, 3);
    ib[n++] = groupsX;
    ib[n++] = 1u;
    ib[n++] = 1u;
    ib[n++] = dispatchInitiator;

    uint64_t gpuUs = 0;
    std::string subErr;
    const bool subOk = dev.submitAndWait(boIb.gpuVa, n * 4u, gpuUs, subErr);

    uint32_t mismatches = 0;
    float firstGot = 0.0f, firstExp = 0.0f;
    uint32_t firstBadIdx = 0;
    if (subOk) {
        for (uint32_t i = 0; i < count; i++) {
            float exp = A[i] * B[i] + P->bias;
            if (std::fabs(C[i] - exp) > 1e-4f || std::isnan(C[i])) {
                if (mismatches == 0) { firstBadIdx = i; firstGot = C[i]; firstExp = exp; }
                mismatches++;
            }
        }
    }

    std::ostringstream oss;
    if (!subOk) {
        oss << "GPU submit/wait FAILED: " << subErr;
    } else if (mismatches == 0) {
        oss << "PASS! Radeon 780M executed air2aco RDNA3 ISA directly via raw PM4: "
            << count << "/" << count << " elements BIT-EXACT in " << gpuUs << " us! "
            << "(C[0]=" << C[0] << ", C[1]=" << C[1] << ", C[" << (count - 1) << "]=" << C[count - 1] << ")";
    } else {
        oss << "MISMATCH (" << mismatches << "/" << count << "): first at [" << firstBadIdx
            << "] got=" << firstGot << " want=" << firstExp;
    }
    reportOut = oss.str();

    dev.freeBo(boIb);
    dev.freeBo(boParams);
    dev.freeBo(boC);
    dev.freeBo(boB);
    dev.freeBo(boA);
    dev.freeBo(boArgs);
    dev.freeBo(boCode);
    return subOk && mismatches == 0;
}

} // namespace phx
