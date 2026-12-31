// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room Open-Source AMD RDNA3 (Phoenix / Radeon 780M) Stack for macOS
// include/phx_gpu_abi.h — Versioned kernel <-> userspace IOKit UserClient ABI.
//
// Copyright (c) 2026 PhxMetal Contributors
//
#ifndef PHX_GPU_ABI_H
#define PHX_GPU_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PHX_GPU_SERVICE_NAME  "PhxGPUDevice"
#define PHX_GPU_ABI_VERSION   0x00010000u

// Hardware ring identifiers
enum PhxRingId : uint32_t {
    PHX_RING_COMPUTE = 0,
    PHX_RING_GFX     = 1,
    PHX_RING_VCN     = 2,
    PHX_RING_COUNT   = 3,
};

// Buffer Object allocation flags
enum PhxBoFlags : uint32_t {
    PHX_BO_HOST_COHERENT = (1u << 0), // Wired cache-coherent host RAM (PTE_SYSTEM | PTE_SNOOPED)
    PHX_BO_VRAM_LOCAL    = (1u << 1), // Carve-out VRAM inside BAR0 aperture
    PHX_BO_EXECUTABLE    = (1u << 2), // Map with PTE_EXECUTABLE (shader ISA / IBs)
    PHX_BO_FIXED_VA      = (1u << 3), // Place at caller-specified gpu_va
    PHX_BO_UNCACHED      = (1u << 4), // Map with MTYPE_UC (e.g. fence/cross-engine coherent)
};

// UserClient IOConnectCallMethod selectors
enum PhxUcSelector : uint32_t {
    PHX_UC_GET_INFO         = 0,
    PHX_UC_ALLOC_BO         = 1,
    PHX_UC_FREE_BO          = 2,
    PHX_UC_IMPORT_USERPTR   = 3, // Zero-copy wire user VA (IOSurface or MTLStorageModeShared)
    PHX_UC_SUBMIT           = 4,
    PHX_UC_WAIT_FENCE       = 5,
    PHX_UC_QUERY_FENCE      = 6,
    PHX_UC_FLIP_SCANOUT     = 7,
    PHX_UC_FLUSH_TLB        = 8,
    PHX_UC_COUNT            = 9,
};

// Ring availability bitmask in PhxGpuInfo::ring_mask
#define PHX_RING_MASK_COMPUTE (1u << PHX_RING_COMPUTE)
#define PHX_RING_MASK_GFX     (1u << PHX_RING_GFX)
#define PHX_RING_MASK_VCN     (1u << PHX_RING_VCN)

// PHX_UC_GET_INFO output struct
struct PhxGpuInfo {
    uint32_t abi_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t rev_id;
    uint32_t ring_mask;
    uint32_t client_id;
    uint32_t edp_width;
    uint32_t edp_height;
    uint32_t edp_millihz;
    uint32_t num_cu;
    uint64_t fb_mc_base;
    uint64_t fb_size;
    uint64_t gart_va;
    uint64_t va_start;
    uint64_t va_end;
    uint64_t reserved[2];
};

// PHX_UC_ALLOC_BO input/output structs
struct PhxAllocBoIn {
    uint64_t size;
    uint64_t align;
    uint64_t fixed_gpu_va;
    uint32_t flags;
    uint32_t reserved;
};

struct PhxAllocBoOut {
    uint32_t bo_handle;
    uint32_t mmap_type;   // Pass to IOConnectMapMemory64(conn, mmap_type, ...)
    uint64_t gpu_va;
    uint64_t size;
};

// PHX_UC_IMPORT_USERPTR input/output structs
struct PhxImportUserptrIn {
    uint64_t user_va;
    uint64_t size;
    uint32_t flags;
    uint32_t reserved;
};

struct PhxImportUserptrOut {
    uint32_t bo_handle;
    uint32_t reserved;
    uint64_t gpu_va;
    uint64_t size;
};

// PHX_UC_SUBMIT input/output structs (up to 32 IBs per atomic submission)
#define PHX_MAX_SUBMIT_IBS 32u

struct PhxIbDesc {
    uint64_t gpu_va;
    uint32_t ndw;
    uint32_t flags;
};

struct PhxSubmitIn {
    uint32_t ring;
    uint32_t num_ibs;
    uint32_t flags;
    uint32_t reserved;
    struct PhxIbDesc ibs[PHX_MAX_SUBMIT_IBS];
};

struct PhxSubmitOut {
    uint64_t fence_seq;
    uint32_t vmid_used;
    uint32_t reserved;
};

// PHX_UC_WAIT_FENCE input/output structs
struct PhxWaitFenceIn {
    uint32_t ring;
    uint32_t timeout_us;
    uint64_t fence_seq;
};

struct PhxWaitFenceOut {
    uint64_t completed_seq;
    uint32_t elapsed_us;
    uint32_t timed_out;
};

// PHX_UC_FLIP_SCANOUT input/output structs
struct PhxFlipScanoutIn {
    uint32_t bo_handle;      // 0 if flipping by iosurface_id directly
    uint32_t iosurface_id;
    uint32_t width;
    uint32_t height;
    uint32_t bytes_per_row;
    uint32_t pixel_format;
    uint32_t wait_vsync;
    uint32_t reserved;
};

struct PhxFlipScanoutOut {
    uint64_t frame_count;
    uint32_t status;
    uint32_t reserved;
};

#ifdef __cplusplus
}
#endif

#endif // PHX_GPU_ABI_H
