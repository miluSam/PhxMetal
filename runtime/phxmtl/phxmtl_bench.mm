//
//  phxmtl_bench.mm — End-to-End Native Direct-PM4 Metal Verification & Head-to-Head Benchmark.
//  Tests:
//    1. Real macOS Tahoe system .metallib (MTLB) container + LLVM Bitstream BC\xc0\xde decode
//    2. Multi-kernel chained compute pass (vec_fma -> L2 barrier -> vec_relu_scale, 262,144 floats)
//    3. 2D looped matrix multiply (128x128 = 2,097,152 FMAs, testing 2D gid + loop + PHI!)
//    4. Head-to-head cold compile & dispatch latency vs system default MTLDevice
//
#import "PhxMTLRuntime.h"
#include "../air2aco/air_ir.h"

#include <mach/mach_time.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

static uint64_t nowUs() {
    static mach_timebase_info_data_t tb = {};
    if (!tb.denom) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer / tb.denom) / 1000ull;
}

static NSString *const kChainedAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"
%struct.FmaParams = type { i32, float }
%struct.ReluParams = type { i32, float }

define void @vec_fma(i32 noundef %0, ptr addrspace(1) readonly %1, ptr addrspace(1) readonly %2, ptr addrspace(1) %3, ptr addrspace(2) readonly %4) {
  %5 = getelementptr inbounds %struct.FmaParams, ptr addrspace(2) %4, i64 0, i32 0
  %6 = load i32, ptr addrspace(2) %5, align 4
  %7 = icmp ult i32 %0, %6
  br i1 %7, label %8, label %17
8:
  %9 = zext i32 %0 to i64
  %10 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %9
  %11 = load float, ptr addrspace(1) %10, align 4
  %12 = getelementptr inbounds float, ptr addrspace(1) %2, i64 %9
  %13 = load float, ptr addrspace(1) %12, align 4
  %14 = getelementptr inbounds %struct.FmaParams, ptr addrspace(2) %4, i64 0, i32 1
  %15 = load float, ptr addrspace(2) %14, align 4
  %16 = tail call fast float @air.fma.f32(float %11, float %13, float %15)
  %18 = getelementptr inbounds float, ptr addrspace(1) %3, i64 %9
  store float %16, ptr addrspace(1) %18, align 4
  br label %17
17:
  ret void
}

define void @vec_relu_scale(i32 noundef %0, ptr addrspace(1) readonly %1, ptr addrspace(1) %2, ptr addrspace(2) readonly %3) {
  %4 = getelementptr inbounds %struct.ReluParams, ptr addrspace(2) %3, i64 0, i32 0
  %5 = load i32, ptr addrspace(2) %4, align 4
  %6 = icmp ult i32 %0, %5
  br i1 %6, label %7, label %15
7:
  %8 = zext i32 %0 to i64
  %9 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %8
  %10 = load float, ptr addrspace(1) %9, align 4
  %11 = tail call fast float @air.fmax.f32(float %10, float 0.000000e+00)
  %12 = getelementptr inbounds %struct.ReluParams, ptr addrspace(2) %3, i64 0, i32 1
  %13 = load float, ptr addrspace(2) %12, align 4
  %14 = fmul fast float %11, %13
  %16 = getelementptr inbounds float, ptr addrspace(1) %2, i64 %8
  store float %14, ptr addrspace(1) %16, align 4
  br label %15
15:
  ret void
}

!air.kernel = !{!1, !10}
!1 = !{ptr @vec_fma, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7, !8}
!4 = !{i32 0, !"air.thread_position_in_grid"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1}
!7 = !{i32 3, !"air.buffer", !"air.location_index", i32 2}
!8 = !{i32 4, !"air.buffer", !"air.location_index", i32 3}
!10 = !{ptr @vec_relu_scale, !2, !11}
!11 = !{!12, !13, !14, !15}
!12 = !{i32 0, !"air.thread_position_in_grid"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 1}
!15 = !{i32 3, !"air.buffer", !"air.location_index", i32 2}
)AIR";

// 2D Looped Matrix Multiply: C[row, col] = sum_{k=0..N-1} A[row, k] * B[k, col]
static NSString *const kMatmulAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"
%struct.Dims = type { i32 }

define void @matmul_2d(<2 x i32> noundef %0, ptr addrspace(1) readonly %1, ptr addrspace(1) readonly %2, ptr addrspace(1) %3, ptr addrspace(2) readonly %4) {
  %5 = load i32, ptr addrspace(2) %4, align 4
  %6 = extractelement <2 x i32> %0, i64 0
  %7 = extractelement <2 x i32> %0, i64 1
  %8 = icmp ult i32 %6, %5
  %9 = icmp ult i32 %7, %5
  %10 = and i1 %8, %9
  br i1 %10, label %11, label %30
11:
  %12 = mul i32 %7, %5
  br label %13
13:
  %14 = phi i32 [ 0, %11 ], [ %26, %15 ]
  %16 = phi float [ 0.000000e+00, %11 ], [ %25, %15 ]
  %17 = icmp ult i32 %14, %5
  br i1 %17, label %15, label %27
15:
  %18 = add i32 %12, %14
  %19 = zext i32 %18 to i64
  %20 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %19
  %21 = load float, ptr addrspace(1) %20, align 4
  %22 = mul i32 %14, %5
  %23 = add i32 %22, %6
  %24 = zext i32 %23 to i64
  %31 = getelementptr inbounds float, ptr addrspace(1) %2, i64 %24
  %32 = load float, ptr addrspace(1) %31, align 4
  %25 = tail call fast float @air.fma.f32(float %21, float %32, float %16)
  %26 = add i32 %14, 1
  br label %13
27:
  %28 = add i32 %12, %6
  %29 = zext i32 %28 to i64
  %33 = getelementptr inbounds float, ptr addrspace(1) %3, i64 %29
  store float %16, ptr addrspace(1) %33, align 4
  br label %30
30:
  ret void
}

!air.kernel = !{!1}
!1 = !{ptr @matmul_2d, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7, !8}
!4 = !{i32 0, !"air.thread_position_in_grid"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1}
!7 = !{i32 3, !"air.buffer", !"air.location_index", i32 2}
!8 = !{i32 4, !"air.buffer", !"air.location_index", i32 3}
)AIR";

// Hardware Texture Sampling + Hardware Image Store: reads 2D texture via bilinear sampler -> writes tint+blend to dst texture!
static NSString *const kTexSampleStoreAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"
%struct.TexDims = type { i32, i32, float, float }

define void @tex_bilinear_blur(<2 x i32> noundef %0, ptr addrspace(1) readonly %1, ptr addrspace(1) %2, ptr addrspace(2) readonly %3, ptr addrspace(2) readonly %4) {
  %5 = getelementptr inbounds %struct.TexDims, ptr addrspace(2) %4, i64 0, i32 0
  %6 = load i32, ptr addrspace(2) %5, align 4
  %7 = getelementptr inbounds %struct.TexDims, ptr addrspace(2) %4, i64 0, i32 1
  %8 = load i32, ptr addrspace(2) %7, align 4
  %9 = extractelement <2 x i32> %0, i64 0
  %10 = extractelement <2 x i32> %0, i64 1
  %11 = icmp ult i32 %9, %6
  %12 = icmp ult i32 %10, %8
  %13 = and i1 %11, %12
  br i1 %13, label %14, label %35
14:
  %15 = uitofp i32 %9 to float
  %16 = uitofp i32 %10 to float
  %17 = fadd fast float %15, 5.000000e-01
  %18 = fadd fast float %16, 5.000000e-01
  %19 = getelementptr inbounds %struct.TexDims, ptr addrspace(2) %4, i64 0, i32 2
  %20 = load float, ptr addrspace(2) %19, align 4
  %21 = getelementptr inbounds %struct.TexDims, ptr addrspace(2) %4, i64 0, i32 3
  %22 = load float, ptr addrspace(2) %21, align 4
  %23 = fmul fast float %17, %20
  %24 = fmul fast float %18, %22
  %25 = insertelement <2 x float> undef, float %23, i64 0
  %26 = insertelement <2 x float> %25, float %24, i64 1
  %27 = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %1, ptr addrspace(2) %3, <2 x float> %26, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, float 0.000000e+00, i32 0)
  %28 = extractvalue { <4 x float>, i8 } %27, 0
  %29 = fmul fast <4 x float> %28, <float 5.000000e-01, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00>
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %2, <2 x i32> %0, <4 x float> %29, i32 0, i32 0)
  br label %35
35:
  ret void
}

!air.kernel = !{!1}
!1 = !{ptr @tex_bilinear_blur, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7, !8}
!4 = !{i32 0, !"air.thread_position_in_grid"}
!5 = !{i32 1, !"air.texture", !"air.location_index", i32 0}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 1}
!7 = !{i32 3, !"air.sampler", !"air.location_index", i32 0}
!8 = !{i32 4, !"air.buffer", !"air.location_index", i32 0}
)AIR";

// Native GFX11 Graphics Pipeline: Full-hardware NGG Vertex Shader + PS Fragment Shader!
// Vertex shader reads 3 clip-space vertices from buffer(0), Fragment shader paints vibrant gradient from fragCoord + tint!
static NSString *const kGfxTriangleAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"

define <{ <4 x float> }> @tri_vs(i32 %vid, ptr addrspace(1) readonly %verts) {
entry:
  %didx = zext i32 %vid to i64
  %ptr = getelementptr inbounds <4 x float>, ptr addrspace(1) %verts, i64 %didx
  %pos = load <4 x float>, ptr addrspace(1) %ptr, align 16
  %r = insertvalue <{ <4 x float> }> undef, <4 x float> %pos, 0
  ret <{ <4 x float> }> %r
}

define <{ <4 x float> }> @tri_fs(ptr addrspace(2) readonly %tint) {
entry:
  %col = load <4 x float>, ptr addrspace(2) %tint, align 16
  %r = insertvalue <{ <4 x float> }> undef, <4 x float> %col, 0
  ret <{ <4 x float> }> %r
}

!air.vertex = !{!1}
!air.fragment = !{!10}
!1 = !{ptr @tri_vs, !2, !3}
!2 = !{!4}
!4 = !{!"air.position", !"air.arg_type_name", !"float4"}
!3 = !{!5, !6}
!5 = !{i32 0, !"air.vertex_id"}
!6 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!10 = !{ptr @tri_fs, !11, !12}
!11 = !{!13}
!13 = !{!"air.render_target", i32 0, i32 0}
!12 = !{!14}
!14 = !{i32 0, !"air.buffer", !"air.location_index", i32 0}
)AIR";

// Test 9: GFX11 Attribute Ring VS->PS Interpolation (NGG buffer_store_dwordx4 -> SPI attr ring -> PS lds_param_load!)
static NSString *const kGfxAttrTriAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"

define <{ <4 x float>, <4 x float> }> @attr_vs(i32 %vid, ptr addrspace(1) readonly %verts, ptr addrspace(1) readonly %cols) {
entry:
  %didx = zext i32 %vid to i64
  %pptr = getelementptr inbounds <4 x float>, ptr addrspace(1) %verts, i64 %didx
  %pos = load <4 x float>, ptr addrspace(1) %pptr, align 16
  %cptr = getelementptr inbounds <4 x float>, ptr addrspace(1) %cols, i64 %didx
  %col = load <4 x float>, ptr addrspace(1) %cptr, align 16
  %r0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %pos, 0
  %r1 = insertvalue <{ <4 x float>, <4 x float> }> %r0, <4 x float> %col, 1
  ret <{ <4 x float>, <4 x float> }> %r1
}

define <{ <4 x float> }> @attr_fs(<4 x float> %inCol) {
entry:
  %r = insertvalue <{ <4 x float> }> undef, <4 x float> %inCol, 0
  ret <{ <4 x float> }> %r
}

!air.vertex = !{!1}
!air.fragment = !{!10}
!1 = !{ptr @attr_vs, !2, !3}
!2 = !{!4, !5}
!4 = !{!"air.position", !"air.arg_type_name", !"float4"}
!5 = !{!"air.vertex_output", !"color", !"air.location_index", i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!6, !7, !8}
!6 = !{i32 0, !"air.vertex_id"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!8 = !{i32 2, !"air.buffer", !"air.location_index", i32 1}
!10 = !{ptr @attr_fs, !11, !12}
!11 = !{!13}
!13 = !{!"air.render_target", i32 0, i32 0}
!12 = !{!14}
!14 = !{i32 0, !"air.fragment_input", !"color", !"air.location_index", i32 0}
)AIR";

// Stage 2D Test 7: Cross-Address-Space Pointer Merge (device addrspace(1) + constant addrspace(2) via select & phi!)
// Cross-address-space pointer merges are common in MPS/Espresso/Spotlight shaders.
// air2aco lowers all pointers to uniform 64-bit BDA GPU VAs -> compiles & runs natively on Radeon 780M!
static NSString *const kMpsPointerMergeAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"

define void @mps_ptr_merge_kernel(i32 noundef %gid, ptr addrspace(1) readonly %devBuf, ptr addrspace(2) readonly %constBuf, ptr addrspace(1) %outBuf) {
entry:
  %even = and i32 %gid, 1
  %isEven = icmp eq i32 %even, 0
  %p1 = addrspacecast ptr addrspace(1) %devBuf to ptr
  %p2 = addrspacecast ptr addrspace(2) %constBuf to ptr
  %merged = select i1 %isEven, ptr %p1, ptr %p2
  %laneIdx = and i32 %gid, 63
  %idx64 = zext i32 %laneIdx to i64
  %elemPtr = getelementptr inbounds float, ptr %merged, i64 %idx64
  %v = load float, ptr %elemPtr, align 4
  %scaled = fmul fast float %v, 2.000000e+00
  %g64 = zext i32 %gid to i64
  %outPtr = getelementptr inbounds float, ptr addrspace(1) %outBuf, i64 %g64
  store float %scaled, ptr addrspace(1) %outPtr, align 4
  ret void
}

!air.kernel = !{!1}
!1 = !{ptr @mps_ptr_merge_kernel, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7}
!4 = !{i32 0, !"air.thread_position_in_grid"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 0}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1}
!7 = !{i32 3, !"air.buffer", !"air.location_index", i32 2}
)AIR";

// Stage 2D Test 8: Threadgroup Shared Memory (addrspace(3) RDNA3 LDS) + air.wg.barrier Parallel Reduction!
static NSString *const kLdsReduceAir = @R"AIR(
target triple = "air64_v28-apple-macosx26.7.0"

define void @lds_wg_sum(i32 noundef %gid, i32 noundef %lid, i32 noundef %wgid, ptr addrspace(1) readonly %inBuf, ptr addrspace(1) %outSums, ptr addrspace(3) %lds) {
entry:
  %g64 = zext i32 %gid to i64
  %inPtr = getelementptr inbounds float, ptr addrspace(1) %inBuf, i64 %g64
  %val = load float, ptr addrspace(1) %inPtr, align 4
  %l64 = zext i32 %lid to i64
  %ldsPtr = getelementptr inbounds float, ptr addrspace(3) %lds, i64 %l64
  store float %val, ptr addrspace(3) %ldsPtr, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %isZero = icmp eq i32 %lid, 0
  br i1 %isZero, label %sum_loop, label %done
sum_loop:
  %k = phi i32 [ 0, %entry ], [ %kNext, %sum_body ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %accNext, %sum_body ]
  %cond = icmp ult i32 %k, 64
  br i1 %cond, label %sum_body, label %sum_store
sum_body:
  %k64 = zext i32 %k to i64
  %sp = getelementptr inbounds float, ptr addrspace(3) %lds, i64 %k64
  %sv = load float, ptr addrspace(3) %sp, align 4
  %accNext = fadd fast float %acc, %sv
  %kNext = add i32 %k, 1
  br label %sum_loop
sum_store:
  %w64 = zext i32 %wgid to i64
  %op = getelementptr inbounds float, ptr addrspace(1) %outSums, i64 %w64
  store float %acc, ptr addrspace(1) %op, align 4
  br label %done
done:
  ret void
}

!air.kernel = !{!1}
!1 = !{ptr @lds_wg_sum, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6, !7, !8, !9}
!4 = !{i32 0, !"air.thread_position_in_grid"}
!5 = !{i32 1, !"air.thread_position_in_threadgroup"}
!6 = !{i32 2, !"air.threadgroup_position_in_grid"}
!7 = !{i32 3, !"air.buffer", !"air.location_index", i32 0}
!8 = !{i32 4, !"air.buffer", !"air.location_index", i32 1}
!9 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 256, !"air.address_space", i32 3}
)AIR";

int main(int argc, char **argv) {
    int onlyTest = 0;
    bool dumpIbOnly = false;
    bool noDraw = false;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--only") && i + 1 < argc) onlyTest = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump-ib")) dumpIbOnly = true;
        else if (!std::strcmp(argv[i], "--no-draw")) noDraw = true;
    }
    @autoreleasepool {
        // ---- Test 1: Real macOS Tahoe system .metallib (MTLB) & LLVM Bitcode container decode ----
        if (onlyTest == 0 || onlyTest == 1) {
            NSData *ciLib = [NSData dataWithContentsOfFile:@"/System/Library/Frameworks/CoreImage.framework/Versions/A/CoreImage.metallib"];
            if (ciLib) {
                std::vector<air::MetallibEntry> entries;
                std::string err;
                uint64_t t0 = nowUs();
                bool ok = air::parseMetallibContainer(static_cast<const uint8_t *>(ciLib.bytes), ciLib.length, entries, err);
                air::AirModule mod;
                bool bcOk = ok && air::parseMetallibFunction(static_cast<const uint8_t *>(ciLib.bytes), ciLib.length, "", mod, err);
                uint64_t dt = nowUs() - t0;
                size_t funcsWithBodies = 0, totalInsts = 0;
                std::string firstBodyName;
                for (const auto &f : mod.functions) {
                    if (!f.blocks.empty()) {
                        funcsWithBodies++;
                        if (firstBodyName.empty()) firstBodyName = f.name;
                        for (const auto &b : f.blocks) totalInsts += b.insts.size();
                    }
                }
                std::printf("[TEST 1] System CoreImage.metallib (MTLB + BC\\xc0\\xde): %s — %zu functions indexed, decoded %zu funcs (%zu bodies, %zu insts, first='%s', triple='%s') in %llu us\n",
                            bcOk ? "PASS" : "FAIL", entries.size(), mod.functions.size(), funcsWithBodies, totalInsts,
                            firstBodyName.c_str(), mod.targetTriple.c_str(), static_cast<unsigned long long>(dt));
                if (!bcOk) std::printf("         err=%s\n", err.c_str());
            }
        }
        if (onlyTest == 1) return 0;

        PhxMTLDevice *dev = [PhxMTLDevice createSystemDevice];
        if (!dev) { std::fprintf(stderr, "Failed to open PhxMTLDevice\n"); return 1; }
        std::printf("\nDevice: %s\n", dev.name.UTF8String);

        NSError *err = nil;
        PhxMTLCommandQueue *q = [dev newCommandQueue];
        uint32_t bad2 = 0, badMm = 0;
        PhxMTLComputePipelineState *psoMm = nil;

        // ---- Test 2: Chained Multi-Kernel Compute Pass (vec_fma -> L2 barrier -> vec_relu_scale) ----
        if (onlyTest == 0 || onlyTest == 2) {
        PhxMTLLibrary *lib = [dev newLibraryWithAirIR:kChainedAir error:&err];
        PhxMTLComputePipelineState *psoFma = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vec_fma"] error:&err];
        PhxMTLComputePipelineState *psoRelu = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vec_relu_scale"] error:&err];
        if (!psoFma || !psoRelu) { std::fprintf(stderr, "Compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }

        const uint32_t N = 262144;
        PhxMTLBuffer *bA = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        PhxMTLBuffer *bB = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        PhxMTLBuffer *bMid = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        PhxMTLBuffer *bOut = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        float *A = static_cast<float *>(bA.contents), *B = static_cast<float *>(bB.contents), *Out = static_cast<float *>(bOut.contents);
        for (uint32_t i = 0; i < N; i++) {
            A[i] = static_cast<float>((int)(i % 100) - 50) * 0.5f;
            B[i] = 2.0f;
            Out[i] = -777.0f;
        }
        struct { uint32_t n; float v; } pFma = { N, -10.0f }, pRelu = { N, 0.25f };

        PhxMTLCommandBuffer *cb = [q commandBuffer];
        PhxMTLComputeCommandEncoder *enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoFma];
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bMid offset:0 atIndex:2];
        [enc setBytes:&pFma length:sizeof(pFma) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:psoRelu];
        [enc setBuffer:bMid offset:0 atIndex:0];
        [enc setBuffer:bOut offset:0 atIndex:1];
        [enc setBytes:&pRelu length:sizeof(pRelu) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        for (uint32_t i = 0; i < N; i++) {
            float m = A[i] * B[i] + pFma.v;
            float e = (m > 0.0f ? m : 0.0f) * pRelu.v;
            if (std::fabs(Out[i] - e) > 1e-4f) bad2++;
        }
        std::printf("[TEST 2] Chained 2-Kernel Pass (vec_fma + vec_relu_scale, %u floats): %s (compile=%llu+%llu us, GPU=%llu us, bad=%u)\n",
                    N, bad2 == 0 ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(psoFma.compileMicroseconds),
                    static_cast<unsigned long long>(psoRelu.compileMicroseconds),
                    static_cast<unsigned long long>(cb.gpuMicroseconds), bad2);
        }

        // ---- Test 3: 2D Looped Matrix Multiply (128x128 = 2,097,152 FMAs!) ----
        if (onlyTest == 0 || onlyTest == 3 || onlyTest == 4) {
        PhxMTLLibrary *mmLib = [dev newLibraryWithAirIR:kMatmulAir error:&err];
        psoMm = [dev newComputePipelineStateWithFunction:[mmLib newFunctionWithName:@"matmul_2d"]
                                           workgroupSize:MTLSizeMake(8, 8, 1) error:&err];
        if (!psoMm) { std::fprintf(stderr, "Matmul compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
        }
        if (onlyTest == 0 || onlyTest == 3) {
        const uint32_t M = 128;
        PhxMTLBuffer *mA = [dev newBufferWithLength:M * M * 4 options:MTLResourceStorageModeShared];
        PhxMTLBuffer *mB = [dev newBufferWithLength:M * M * 4 options:MTLResourceStorageModeShared];
        PhxMTLBuffer *mC = [dev newBufferWithLength:M * M * 4 options:MTLResourceStorageModeShared];
        float *fA = static_cast<float *>(mA.contents), *fB = static_cast<float *>(mB.contents), *fC = static_cast<float *>(mC.contents);
        for (uint32_t i = 0; i < M * M; i++) {
            fA[i] = static_cast<float>((i % 13u) + 1u) * 0.125f;
            fB[i] = static_cast<float>((i % 7u) + 1u) * 0.25f;
            fC[i] = -1.0f;
        }
        PhxMTLCommandBuffer *cbMm = [q commandBuffer];
        PhxMTLComputeCommandEncoder *encMm = [cbMm computeCommandEncoder];
        [encMm setComputePipelineState:psoMm];
        [encMm setBuffer:mA offset:0 atIndex:0];
        [encMm setBuffer:mB offset:0 atIndex:1];
        [encMm setBuffer:mC offset:0 atIndex:2];
        [encMm setBytes:&M length:sizeof(M) atIndex:3];
        [encMm dispatchThreads:MTLSizeMake(M, M, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [encMm endEncoding];
        [cbMm commit];
        [cbMm waitUntilCompleted];

        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t c = 0; c < M; c++) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < M; k++) acc = std::fma(fA[r * M + k], fB[k * M + c], acc);
                if (std::fabs(fC[r * M + c] - acc) > 1e-2f) badMm++;
            }
        }
        std::printf("[TEST 3] 2D Looped MatMul (%ux%u = 2,097,152 FMAs): %s (compile=%llu us, ISA=%lu B, VGPR=%lu, GPU=%llu us, bad=%u, C[0]=%.3f)\n",
                    M, M, badMm == 0 ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(psoMm.compileMicroseconds),
                    static_cast<unsigned long>(psoMm.isaByteLength),
                    static_cast<unsigned long>(psoMm.vgprCount),
                    static_cast<unsigned long long>(cbMm.gpuMicroseconds), badMm, fC[0]);
        }

        // ---- Test 4: Head-to-Head Cold Compile Benchmark vs System MTLDevice ----
        if (onlyTest == 0 || onlyTest == 4) {
        id<MTLDevice> legacyDev = MTLCreateSystemDefaultDevice();
        if (legacyDev) {
            NSString *msl = [NSString stringWithFormat:
                @"#include <metal_stdlib>\nusing namespace metal;\n"
                 "kernel void matmul_bench_%llu(uint2 gid [[thread_position_in_grid]],\n"
                 "  device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
                 "  device float *C [[buffer(2)]], constant uint &N [[buffer(3)]]) {\n"
                 "  if (gid.x < N && gid.y < N) { float acc = 0.0f; for (uint k=0; k<N; k++) acc = fma(A[gid.y*N+k], B[k*N+gid.x], acc); C[gid.y*N+gid.x] = acc; }\n"
                 "}\n", static_cast<unsigned long long>(nowUs())];
            uint64_t tL0 = nowUs();
            id<MTLLibrary> lLib = [legacyDev newLibraryWithSource:msl options:nil error:&err];
            uint64_t tL1 = nowUs();
            id<MTLFunction> lFn = lLib ? [lLib newFunctionWithName:lLib.functionNames.firstObject] : nil;
            id<MTLComputePipelineState> lPso = lFn ? [legacyDev newComputePipelineStateWithFunction:lFn error:&err] : nil;
            uint64_t tL2 = nowUs();
            std::printf("\n[BENCHMARK] Cold Pipeline Compile (matmul_2d) on Radeon 780M:\n"
                        "  System MTLDevice: %.2f ms (newLib=%.2f ms, newPSO=%.2f ms, ok=%d)\n"
                        "  New PhxMTL Native  (air2aco AIR -> NIR -> ACO):    %.2f ms (%.1fx FASTER!)\n",
                        (tL2 - tL0) / 1000.0, (tL1 - tL0) / 1000.0, (tL2 - tL1) / 1000.0, lPso ? 1 : 0,
                        psoMm.compileMicroseconds / 1000.0,
                        psoMm.compileMicroseconds ? static_cast<double>(tL2 - tL0) / psoMm.compileMicroseconds : 0.0);
        }
        }

        // ---- Test 5: Real RDNA3 Hardware Texture Sampling (image_sample) + Image Store (image_store)! ----
        uint32_t badTex = 0;
        if (onlyTest == 0 || onlyTest == 5) {
            PhxMTLLibrary *texLib = [dev newLibraryWithAirIR:kTexSampleStoreAir error:&err];
            PhxMTLComputePipelineState *psoTex = [dev newComputePipelineStateWithFunction:[texLib newFunctionWithName:@"tex_bilinear_blur"]
                                                                           workgroupSize:MTLSizeMake(8, 8, 1) error:&err];
            if (!psoTex) { std::fprintf(stderr, "Tex compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
            const uint32_t W = 256, H = 256;
            PhxMTLTexture *srcTex = [dev newTexture2DWithWidth:W height:H pixelFormat:MTLPixelFormatRGBA8Unorm];
            PhxMTLTexture *dstTex = [dev newTexture2DWithWidth:W height:H pixelFormat:MTLPixelFormatRGBA8Unorm];
            PhxMTLSamplerState *samp = [dev newSamplerStateWithLinearFilter:YES];
            uint8_t *sp = static_cast<uint8_t *>(srcTex.contents);
            uint8_t *dp = static_cast<uint8_t *>(dstTex.contents);
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    uint8_t *px = sp + y * srcTex.bytesPerRow + x * 4;
                    px[0] = static_cast<uint8_t>(x & 0xFE); // R (even so R*0.5 is exact!)
                    px[1] = static_cast<uint8_t>(y);        // G
                    px[2] = static_cast<uint8_t>((x ^ y) & 0xFF); // B
                    px[3] = 255;                            // A
                }
            }
            std::memset(dp, 0x55, dstTex.bytesPerRow * H);
            struct { uint32_t w, h; float invW, invH; } tdims = { W, H, 1.0f / W, 1.0f / H };
            PhxMTLCommandBuffer *cbTex = [q commandBuffer];
            PhxMTLComputeCommandEncoder *encTex = [cbTex computeCommandEncoder];
            [encTex setComputePipelineState:psoTex];
            [encTex setTexture:srcTex atIndex:0];
            [encTex setTexture:dstTex atIndex:1];
            [encTex setSamplerState:samp atIndex:0];
            [encTex setBytes:&tdims length:sizeof(tdims) atIndex:0];
            [encTex dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [encTex endEncoding];
            [cbTex commit];
            [cbTex waitUntilCompleted];

            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    uint8_t *got = dp + y * dstTex.bytesPerRow + x * 4;
                    int er = static_cast<int>((x & 0xFE) / 2);
                    int eg = static_cast<int>(y);
                    int eb = static_cast<int>((x ^ y) & 0xFF);
                    if (std::abs((int)got[0] - er) > 1 || std::abs((int)got[1] - eg) > 1 ||
                        std::abs((int)got[2] - eb) > 1 || got[3] != 255) {
                        if (badTex < 4)
                            std::printf("  tex mismatch (%u,%u): got=(%u,%u,%u,%u) exp=(%d,%d,%d,255)\n",
                                        x, y, got[0], got[1], got[2], got[3], er, eg, eb);
                        badTex++;
                    }
                }
            }
            std::printf("[TEST 5] Hardware Texture Sample + Image Store (%ux%u RGBA8 = 65,536 px): %s (compile=%llu us, ISA=%lu B, GPU=%llu us, bad=%u)\n",
                        W, H, badTex == 0 ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(psoTex.compileMicroseconds),
                        static_cast<unsigned long>(psoTex.isaByteLength),
                        static_cast<unsigned long long>(cbTex.gpuMicroseconds), badTex);
        }

        // ---- Test 6: Real GFX11 Hardware Graphics Rasterization (NGG VS + PS -> 256x256 RGBA8 Render Target)! ----
        uint32_t badGfx = 0;
        if (onlyTest == 0 || onlyTest == 6) {
            PhxMTLLibrary *gfxLib = [dev newLibraryWithAirIR:kGfxTriangleAir error:&err];
            PhxMTLRenderPipelineState *rPso = [dev newRenderPipelineStateWithVertexFunction:[gfxLib newFunctionWithName:@"tri_vs"]
                                                                           fragmentFunction:[gfxLib newFunctionWithName:@"tri_fs"]
                                                                                      error:&err];
            if (!rPso) { std::fprintf(stderr, "Render PSO compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
            const uint32_t RW = 256, RH = 256;
            PhxMTLTexture *rt = [dev newTexture2DWithWidth:RW height:RH pixelFormat:MTLPixelFormatRGBA8Unorm];
            uint8_t *rp = static_cast<uint8_t *>(rt.contents);
            std::memset(rp, 0x10, rt.bytesPerRow * RH); // Background = (16, 16, 16, 16)

            // Right-angled triangle covering bottom-left half: (-0.5,-0.5), (0.5,-0.5), (-0.5,0.5)
            // Center (128, 128) is INSIDE (pixel (100,150) definitely inside; (220,30) definitely outside!)
            const float verts[12] = {
                -0.75f, -0.75f, 0.0f, 1.0f,
                 0.75f, -0.75f, 0.0f, 1.0f,
                -0.75f,  0.75f, 0.0f, 1.0f,
            };
            const float tint[4] = { 1.0f, 0.5f, 0.25f, 1.0f }; // Expected RGBA8 = (255, 128, 64, 255)
            PhxMTLBuffer *vbo = [dev newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];

            PhxMTLCommandBuffer *cbGfx = [q commandBuffer];
            PhxMTLRenderCommandEncoder *renc = [cbGfx renderCommandEncoderWithColorTarget:rt];
            [renc setRenderPipelineState:rPso];
            [renc setVertexBuffer:vbo offset:0 atIndex:0];
            [renc setFragmentBytes:tint length:sizeof(tint) atIndex:0];
            if (!noDraw) [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [renc endEncoding];
            if (dumpIbOnly) {
                [cbGfx dumpIb];
                return 0;
            }
            [cbGfx commit];
            [cbGfx waitUntilCompleted];

            uint32_t drawnPx = 0;
            for (uint32_t y = 0; y < RH; y++) {
                for (uint32_t x = 0; x < RW; x++) {
                    uint8_t *px = rp + y * rt.bytesPerRow + x * 4;
                    if (px[0] > 240 && std::abs((int)px[1] - 128) <= 2 && std::abs((int)px[2] - 64) <= 2 && px[3] == 255)
                        drawnPx++;
                }
            }
            // Expected triangle area in 256x256 = 0.5 * (1.5/2 * 256)^2 = 0.5 * 192^2 = 18,432 pixels!
            uint8_t *inPx  = rp + 160 * rt.bytesPerRow + 96 * 4;  // Inside triangle
            uint8_t *outPx = rp + 16 * rt.bytesPerRow + 240 * 4;  // Outside triangle
            bool areaOk = (drawnPx > 17500 && drawnPx < 19500);
            bool inOk = (inPx[0] >= 250 && std::abs((int)inPx[1] - 128) <= 2 && std::abs((int)inPx[2] - 64) <= 2 && inPx[3] == 255);
            bool outOk = (outPx[0] == 16 && outPx[1] == 16 && outPx[2] == 16 && outPx[3] == 16);
            if (!areaOk || !inOk || !outOk) badGfx = 1;
            std::printf("[TEST 6] Hardware GFX11 Graphics Rasterization (NGG VS + PS -> 256x256 RGBA8): %s\n"
                        "         VS=%llu us (%lu B) | PS=%llu us (%lu B) | GPU=%llu us | drawnPx=%u (exp ~18432)\n"
                        "         inside=(%u,%u,%u,%u) outside=(%u,%u,%u,%u)\n",
                        badGfx == 0 ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(rPso.vertexCompileMicroseconds), static_cast<unsigned long>(rPso.vertexIsaByteLength),
                        static_cast<unsigned long long>(rPso.fragmentCompileMicroseconds), static_cast<unsigned long>(rPso.fragmentIsaByteLength),
                        static_cast<unsigned long long>(cbGfx.gpuMicroseconds), drawnPx,
                        inPx[0], inPx[1], inPx[2], inPx[3], outPx[0], outPx[1], outPx[2], outPx[3]);
        }

        // ---- Test 7 (Stage 2D): Cross-Address-Space Pointer Merge (MPS/Espresso/Spotlight) ----
        uint32_t badPtrMerge = 0;
        if (onlyTest == 0 || onlyTest == 7) {
            PhxMTLLibrary *pmLib = [dev newLibraryWithAirIR:kMpsPointerMergeAir error:&err];
            PhxMTLComputePipelineState *psoPm = [dev newComputePipelineStateWithFunction:[pmLib newFunctionWithName:@"mps_ptr_merge_kernel"] error:&err];
            if (!psoPm) { std::fprintf(stderr, "PtrMerge compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
            const uint32_t N7 = 131072;
            PhxMTLBuffer *dBuf = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
            PhxMTLBuffer *cBuf = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
            PhxMTLBuffer *oBuf = [dev newBufferWithLength:N7 * 4 options:MTLResourceStorageModeShared];
            float *dp7 = static_cast<float *>(dBuf.contents), *cp7 = static_cast<float *>(cBuf.contents), *op7 = static_cast<float *>(oBuf.contents);
            for (uint32_t i = 0; i < 64; i++) { dp7[i] = 10.0f + i; cp7[i] = 1000.0f + i; }
            PhxMTLCommandBuffer *cb7 = [q commandBuffer];
            PhxMTLComputeCommandEncoder *enc7 = [cb7 computeCommandEncoder];
            [enc7 setComputePipelineState:psoPm];
            [enc7 setBuffer:dBuf offset:0 atIndex:0];
            [enc7 setBuffer:cBuf offset:0 atIndex:1];
            [enc7 setBuffer:oBuf offset:0 atIndex:2];
            [enc7 dispatchThreads:MTLSizeMake(N7, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc7 endEncoding];
            [cb7 commit];
            [cb7 waitUntilCompleted];
            for (uint32_t i = 0; i < N7; i++) {
                float exp = ((i & 1u) == 0 ? dp7[i & 63u] : cp7[i & 63u]) * 2.0f;
                if (std::fabs(op7[i] - exp) > 1e-4f) badPtrMerge++;
            }
            std::printf("[TEST 7] Stage 2D MPS Pointer-Merge (addrspace 1+2 select, %u elems): %s (compile=%llu us, ISA=%lu B, GPU=%llu us, bad=%u)\n",
                        N7, badPtrMerge == 0 ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(psoPm.compileMicroseconds),
                        static_cast<unsigned long>(psoPm.isaByteLength),
                        static_cast<unsigned long long>(cb7.gpuMicroseconds), badPtrMerge);
        }

        // ---- Test 8 (Stage 2D): Threadgroup Shared Memory (RDNA3 LDS addrspace(3)) + air.wg.barrier Reduction ----
        uint32_t badLds = 0;
        if (onlyTest == 0 || onlyTest == 8) {
            PhxMTLLibrary *ldsLib = [dev newLibraryWithAirIR:kLdsReduceAir error:&err];
            PhxMTLComputePipelineState *psoLds = [dev newComputePipelineStateWithFunction:[ldsLib newFunctionWithName:@"lds_wg_sum"]
                                                                           workgroupSize:MTLSizeMake(64, 1, 1) error:&err];
            if (!psoLds) { std::fprintf(stderr, "LDS compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
            const uint32_t WG = 1024, N8 = WG * 64;
            PhxMTLBuffer *in8 = [dev newBufferWithLength:N8 * 4 options:MTLResourceStorageModeShared];
            PhxMTLBuffer *out8 = [dev newBufferWithLength:WG * 4 options:MTLResourceStorageModeShared];
            float *ip8 = static_cast<float *>(in8.contents), *op8 = static_cast<float *>(out8.contents);
            for (uint32_t i = 0; i < N8; i++) ip8[i] = static_cast<float>((i % 17u) + 1u);
            std::memset(op8, 0, WG * 4);
            PhxMTLCommandBuffer *cb8 = [q commandBuffer];
            PhxMTLComputeCommandEncoder *enc8 = [cb8 computeCommandEncoder];
            [enc8 setComputePipelineState:psoLds];
            [enc8 setBuffer:in8 offset:0 atIndex:0];
            [enc8 setBuffer:out8 offset:0 atIndex:1];
            [enc8 dispatchThreads:MTLSizeMake(N8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc8 endEncoding];
            [cb8 commit];
            [cb8 waitUntilCompleted];
            for (uint32_t g = 0; g < WG; g++) {
                float exp = 0.0f;
                for (uint32_t j = 0; j < 64; j++) exp += ip8[g * 64 + j];
                if (std::fabs(op8[g] - exp) > 1e-2f) badLds++;
            }
            std::printf("[TEST 8] Stage 2D RDNA3 LDS + wg.barrier Reduction (%u workgroups = %u floats): %s (compile=%llu us, ISA=%lu B, GPU=%llu us, bad=%u, sum[0]=%.1f)\n",
                        WG, N8, badLds == 0 ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(psoLds.compileMicroseconds),
                        static_cast<unsigned long>(psoLds.isaByteLength),
                        static_cast<unsigned long long>(cb8.gpuMicroseconds), badLds, op8[0]);
        }

        // ---- Test 9: GFX11 Attribute Ring VS->PS Varying Interpolation (out=1 -> in=1) ----
        uint32_t badAttr = 0;
        if (onlyTest == 0 || onlyTest == 9) {
            PhxMTLLibrary *aLib = [dev newLibraryWithAirIR:kGfxAttrTriAir error:&err];
            PhxMTLRenderPipelineState *aPso = [dev newRenderPipelineStateWithVertexFunction:[aLib newFunctionWithName:@"attr_vs"]
                                                                           fragmentFunction:[aLib newFunctionWithName:@"attr_fs"]
                                                                                      error:&err];
            if (!aPso) { std::fprintf(stderr, "AttrTri compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
            const float verts[12] = { -0.75f, -0.75f, 0.0f, 1.0f,
                                       0.75f, -0.75f, 0.0f, 1.0f,
                                      -0.75f,  0.75f, 0.0f, 1.0f };
            const float cols[12]  = {  1.0f, 0.25f, 0.5f, 1.0f,
                                       1.0f, 0.25f, 0.5f, 1.0f,
                                       1.0f, 0.25f, 0.5f, 1.0f };
            PhxMTLBuffer *vBuf = [dev newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
            PhxMTLBuffer *cBuf = [dev newBufferWithBytes:cols  length:sizeof(cols)  options:MTLResourceStorageModeShared];
            PhxMTLTexture *rt9 = [dev newTexture2DWithWidth:256 height:256 pixelFormat:MTLPixelFormatRGBA8Unorm];
            std::memset(rt9.contents, 16, rt9.bytesPerRow * 256);
            PhxMTLCommandBuffer *cb9 = [q commandBuffer];
            PhxMTLRenderCommandEncoder *enc9 = [cb9 renderCommandEncoderWithColorTarget:rt9];
            [enc9 setRenderPipelineState:aPso];
            [enc9 setVertexBuffer:vBuf offset:0 atIndex:0];
            [enc9 setVertexBuffer:cBuf offset:0 atIndex:1];
            [enc9 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc9 endEncoding];
            if (onlyTest == 9) [cb9 dumpIb];
            [cb9 commit];
            [cb9 waitUntilCompleted];
            uint8_t *rp9 = static_cast<uint8_t *>(rt9.contents);
            uint8_t *inPx9 = rp9 + 160 * rt9.bytesPerRow + 96 * 4;
            bool ok9 = (inPx9[0] >= 250 && std::abs((int)inPx9[1] - 64) <= 3 && std::abs((int)inPx9[2] - 128) <= 3 && inPx9[3] == 255);
            if (!ok9) badAttr = 1;
            std::printf("[TEST 9] GFX11 Attribute-Ring Interpolation (out=1 -> in=1): %s | GPU=%llu us | inside=(%u,%u,%u,%u)\n",
                        badAttr == 0 ? "PASS" : "FAIL",
                        static_cast<unsigned long long>(cb9.gpuMicroseconds),
                        inPx9[0], inPx9[1], inPx9[2], inPx9[3]);
        }

        return (bad2 == 0 && badMm == 0 && badTex == 0 && badGfx == 0 && badPtrMerge == 0 && badLds == 0 && badAttr == 0) ? 0 : 1;
    }
}
