// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room GFX11 4-Level GPUVM Page Table & Dynamic VMID Manager.
// Supports unlimited concurrent clients multiplexed across hardware VMIDs 8..15.
//
#ifndef PHX_GPU_VM_H
#define PHX_GPU_VM_H

#include <IOKit/IOLib.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <stdint.h>

class PhxGPUDevice;

struct PhxPtPage {
    IOBufferMemoryDescriptor *mem{nullptr};
    uint64_t                 *cpu{nullptr};
    uint64_t                  phys{0};
};

// A 512-entry page table node (4 KiB, 9 VA bits per level: PDB2 -> PDB1 -> PDB0 -> PTB)
struct PhxPtNode {
    PhxPtPage   page;
    PhxPtNode **children{nullptr}; // 512 child pointers (null for leaf PTB)
};

// Per-client isolated GPU virtual address space (48-bit VA, 4 KiB pages)
class PhxGpuVmSpace {
public:
    static constexpr uint64_t kVaStart = 0x0000000100000000ull; // 4 GiB
    static constexpr uint64_t kVaEnd   = 0x00007F0000000000ull; // Below GART at 0x7FFF00000000

    PhxGpuVmSpace() = default;
    ~PhxGpuVmSpace();

    bool init();
    void destroy();

    uint64_t rootPhys() const { return root_ ? root_->page.phys : 0; }
    bool     isTlbDirty() const { return tlbDirty_; }
    bool     isUnmapDirty() const { return unmapDirty_; }
    void     clearTlbDirty() { tlbDirty_ = false; unmapDirty_ = false; }

    // Allocate a free GPU virtual address range (4 KiB aligned)
    uint64_t allocVa(uint64_t size, uint64_t align);

    // Map an array of physical 4 KiB pages at [gpuVa, gpuVa + numPages*4096)
    bool mapPages(uint64_t gpuVa, const uint64_t *physPages, uint64_t numPages, uint64_t pteFlags);

    // Map a contiguous physical range (e.g., VRAM MC address) at gpuVa
    bool mapContiguous(uint64_t gpuVa, uint64_t physBase, uint64_t numPages, uint64_t pteFlags);

    // Unmap [gpuVa, gpuVa + numPages*4096)
    void unmapPages(uint64_t gpuVa, uint64_t numPages);

    // Diagnostic software walk of PDB2 -> PDB1 -> PDB0 -> PTB for a given GPU VA
    void debugWalk(uint64_t va, uint64_t entriesOut[4]) const;

private:
    static bool allocPage(PhxPtPage &out);
    static void freePage(PhxPtPage &p);
    static PhxPtNode *allocNode(bool isLeaf);
    static void freeNode(PhxPtNode *n, int level);

    PhxPtNode *ensurePtb(uint64_t va);

    PhxPtNode *root_{nullptr}; // Level 3 (PDB2)
    uint64_t   nextVa_{kVaStart};
    bool       tlbDirty_{true};
    bool       unmapDirty_{false};
};

// Hardware VMID 1..13 dynamic multiplexer (kernel-owned VMIDs, matching MES vmid_mask_gfxhub=0xFFFFC000)
class PhxVmidPool {
public:
    static constexpr uint32_t kFirstVmid = 1u;
    static constexpr uint32_t kNumVmids  = 13u; // VMIDs 1..13 (leaves 14..15 for MES)

    void reset();
    void detachSpace(PhxGpuVmSpace *space);

    // Acquire a hardware VMID for `space`, programming GCVM_CONTEXT[vmid] and reporting whether
    // an in-ring PT-base/TLB flush is required before IB execution.
    uint32_t bindSpace(PhxGPUDevice *dev, PhxGpuVmSpace *space, uint32_t ringId, bool &needsFlushOut);
    void     recordSubmit(uint32_t vmid, uint32_t ringId, uint64_t seq);

private:
    struct Slot {
        PhxGpuVmSpace *owner{nullptr};
        uint64_t       lastUse{0};
        uint64_t       lastSeq[3]{0, 0, 0};
    };
    Slot     slots_[kNumVmids]{};
    uint64_t useCounter_{0};
};

#endif // PHX_GPU_VM_H
