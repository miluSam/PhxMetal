// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room GFX11 4-Level GPUVM Page Table & Dynamic VMID Manager.
//
#include "PhxGpuVm.h"
#include "PhxAmdHwDefs.h"
#include "PhxGPU.h"

#include <string.h>

static inline void flushCacheRange(const void *ptr, size_t bytes) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(ptr) & ~63ull);
    const uint8_t *end = reinterpret_cast<const uint8_t *>(ptr) + bytes;
    for (; p < end; p += 64)
        __asm__ __volatile__("clflush (%0)" :: "r"(p) : "memory");
    __asm__ __volatile__("mfence" ::: "memory");
}

PhxGpuVmSpace::~PhxGpuVmSpace() {
    destroy();
}

bool PhxGpuVmSpace::allocPage(PhxPtPage &out) {
    IOBufferMemoryDescriptor *md = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
        kernel_task,
        kIODirectionInOut | kIOMemoryPhysicallyContiguous | kIOMemoryKernelUserShared,
        4096u,
        0x0000FFFFFFFFF000ull);
    if (!md) return false;
    if (md->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        md->release();
        return false;
    }
    void *va = md->getBytesNoCopy();
    if (!va) {
        md->complete(kIODirectionInOut);
        md->release();
        return false;
    }
    IOByteCount segLen = 0;
    IOPhysicalAddress pa = md->getPhysicalSegment(0, &segLen, kIOMemoryMapperNone);
    if (!pa || segLen < 4096u) {
        md->complete(kIODirectionInOut);
        md->release();
        return false;
    }
    bzero(va, 4096u);
    flushCacheRange(va, 4096u);
    out.mem  = md;
    out.cpu  = static_cast<uint64_t *>(va);
    out.phys = static_cast<uint64_t>(pa);
    return true;
}

void PhxGpuVmSpace::freePage(PhxPtPage &p) {
    if (p.mem) {
        p.mem->complete(kIODirectionInOut);
        p.mem->release();
        p.mem = nullptr;
    }
    p.cpu  = nullptr;
    p.phys = 0;
}

PhxPtNode *PhxGpuVmSpace::allocNode(bool isLeaf) {
    PhxPtNode *n = static_cast<PhxPtNode *>(IOMalloc(sizeof(PhxPtNode)));
    if (!n) return nullptr;
    bzero(n, sizeof(PhxPtNode));
    if (!allocPage(n->page)) {
        IOFree(n, sizeof(PhxPtNode));
        return nullptr;
    }
    if (!isLeaf) {
        n->children = static_cast<PhxPtNode **>(IOMalloc(512u * sizeof(PhxPtNode *)));
        if (!n->children) {
            freePage(n->page);
            IOFree(n, sizeof(PhxPtNode));
            return nullptr;
        }
        bzero(n->children, 512u * sizeof(PhxPtNode *));
    }
    return n;
}

void PhxGpuVmSpace::freeNode(PhxPtNode *n, int level) {
    if (!n) return;
    if (n->children) {
        for (uint32_t i = 0; i < 512u; i++) {
            if (n->children[i])
                freeNode(n->children[i], level - 1);
        }
        IOFree(n->children, 512u * sizeof(PhxPtNode *));
        n->children = nullptr;
    }
    freePage(n->page);
    IOFree(n, sizeof(PhxPtNode));
}

bool PhxGpuVmSpace::init() {
    if (root_) return true;
    root_ = allocNode(false); // PDB2 (level 3)
    nextVa_ = kVaStart;
    tlbDirty_ = true;
    unmapDirty_ = false;
    return root_ != nullptr;
}

void PhxGpuVmSpace::destroy() {
    if (root_) {
        freeNode(root_, 3);
        root_ = nullptr;
    }
}

uint64_t PhxGpuVmSpace::allocVa(uint64_t size, uint64_t align) {
    if (align < 4096ull) align = 4096ull;
    // Ensure power-of-two alignment
    if (align & (align - 1ull)) {
        uint64_t p = 4096ull;
        while (p < align && p < (1ull << 30)) p <<= 1;
        align = p;
    }
    const uint64_t alignedSize = (size + 4095ull) & ~4095ull;
    uint64_t va = (nextVa_ + align - 1ull) & ~(align - 1ull);
    if (va < kVaStart || va + alignedSize > kVaEnd)
        return 0;
    nextVa_ = va + alignedSize + 4096ull; // 4 KiB guard page between allocations
    return va;
}

PhxPtNode *PhxGpuVmSpace::ensurePtb(uint64_t va) {
    if (!root_) return nullptr;
    const uint32_t idx2 = static_cast<uint32_t>((va >> 39) & 0x1FFu);
    const uint32_t idx1 = static_cast<uint32_t>((va >> 30) & 0x1FFu);
    const uint32_t idx0 = static_cast<uint32_t>((va >> 21) & 0x1FFu);

    PhxPtNode *pdb1 = root_->children[idx2];
    if (!pdb1) {
        pdb1 = allocNode(false);
        if (!pdb1) return nullptr;
        root_->children[idx2] = pdb1;
        root_->page.cpu[idx2] = (pdb1->page.phys & ~0xFFFull) | phxhw::kPdeValidSys;
        flushCacheRange(&root_->page.cpu[idx2], 8u);
    }
    PhxPtNode *pdb0 = pdb1->children[idx1];
    if (!pdb0) {
        pdb0 = allocNode(false);
        if (!pdb0) return nullptr;
        pdb1->children[idx1] = pdb0;
        pdb1->page.cpu[idx1] = (pdb0->page.phys & ~0xFFFull) | phxhw::kPdeValidSys;
        flushCacheRange(&pdb1->page.cpu[idx1], 8u);
    }
    PhxPtNode *ptb = pdb0->children[idx0];
    if (!ptb) {
        ptb = allocNode(true);
        if (!ptb) return nullptr;
        pdb0->children[idx0] = ptb;
        pdb0->page.cpu[idx0] = (ptb->page.phys & ~0xFFFull) | phxhw::kPdeValidSys;
        flushCacheRange(&pdb0->page.cpu[idx0], 8u);
    }
    return ptb;
}

bool PhxGpuVmSpace::mapPages(uint64_t gpuVa, const uint64_t *physPages, uint64_t numPages, uint64_t pteFlags) {
    if (!root_ || !physPages || !numPages) return false;
    uint64_t va = gpuVa & ~0xFFFull;
    uint64_t i = 0;
    while (i < numPages) {
        PhxPtNode *ptb = ensurePtb(va);
        if (!ptb) return false;
        const uint32_t pteStart = static_cast<uint32_t>((va >> 12) & 0x1FFu);
        uint32_t run = 512u - pteStart;
        if (run > numPages - i) run = static_cast<uint32_t>(numPages - i);
        for (uint32_t k = 0; k < run; k++) {
            ptb->page.cpu[pteStart + k] = (physPages[i + k] & 0x0000FFFFFFFFF000ull) | pteFlags;
        }
        flushCacheRange(&ptb->page.cpu[pteStart], static_cast<size_t>(run) * sizeof(uint64_t));
        i += run;
        va += static_cast<uint64_t>(run) * 4096ull;
    }
    __asm__ __volatile__("mfence" ::: "memory");
    tlbDirty_ = true;
    return true;
}

bool PhxGpuVmSpace::mapContiguous(uint64_t gpuVa, uint64_t physBase, uint64_t numPages, uint64_t pteFlags) {
    if (!root_ || !numPages) return false;
    uint64_t va = gpuVa & ~0xFFFull;
    uint64_t pa = physBase & 0x0000FFFFFFFFF000ull;
    uint64_t i = 0;
    while (i < numPages) {
        PhxPtNode *ptb = ensurePtb(va);
        if (!ptb) return false;
        const uint32_t pteStart = static_cast<uint32_t>((va >> 12) & 0x1FFu);
        uint32_t run = 512u - pteStart;
        if (run > numPages - i) run = static_cast<uint32_t>(numPages - i);
        for (uint32_t k = 0; k < run; k++, pa += 4096ull) {
            ptb->page.cpu[pteStart + k] = pa | pteFlags;
        }
        flushCacheRange(&ptb->page.cpu[pteStart], static_cast<size_t>(run) * sizeof(uint64_t));
        i += run;
        va += static_cast<uint64_t>(run) * 4096ull;
    }
    __asm__ __volatile__("mfence" ::: "memory");
    tlbDirty_ = true;
    return true;
}

void PhxGpuVmSpace::unmapPages(uint64_t gpuVa, uint64_t numPages) {
    if (!root_ || !numPages) return;
    uint64_t va = gpuVa & ~0xFFFull;
    uint64_t i = 0;
    while (i < numPages) {
        const uint32_t idx2 = static_cast<uint32_t>((va >> 39) & 0x1FFu);
        const uint32_t idx1 = static_cast<uint32_t>((va >> 30) & 0x1FFu);
        const uint32_t idx0 = static_cast<uint32_t>((va >> 21) & 0x1FFu);
        const uint32_t pteStart = static_cast<uint32_t>((va >> 12) & 0x1FFu);
        uint32_t run = 512u - pteStart;
        if (run > numPages - i) run = static_cast<uint32_t>(numPages - i);
        PhxPtNode *pdb1 = root_->children[idx2];
        PhxPtNode *pdb0 = pdb1 ? pdb1->children[idx1] : nullptr;
        PhxPtNode *ptb  = pdb0 ? pdb0->children[idx0] : nullptr;
        if (ptb) {
            for (uint32_t k = 0; k < run; k++)
                ptb->page.cpu[pteStart + k] = 0;
            flushCacheRange(&ptb->page.cpu[pteStart], static_cast<size_t>(run) * sizeof(uint64_t));
        }
        i += run;
        va += static_cast<uint64_t>(run) * 4096ull;
    }
    __asm__ __volatile__("mfence" ::: "memory");
    tlbDirty_ = true;
    unmapDirty_ = true;
}

void PhxGpuVmSpace::debugWalk(uint64_t va, uint64_t e[4]) const {
    e[0] = e[1] = e[2] = e[3] = 0;
    if (!root_) return;
    const uint32_t idx2 = static_cast<uint32_t>((va >> 39) & 0x1FFu);
    const uint32_t idx1 = static_cast<uint32_t>((va >> 30) & 0x1FFu);
    const uint32_t idx0 = static_cast<uint32_t>((va >> 21) & 0x1FFu);
    const uint32_t pteIdx = static_cast<uint32_t>((va >> 12) & 0x1FFu);
    e[0] = root_->page.cpu[idx2];
    PhxPtNode *pdb1 = root_->children[idx2];
    if (!pdb1) return;
    e[1] = pdb1->page.cpu[idx1];
    PhxPtNode *pdb0 = pdb1->children[idx1];
    if (!pdb0) return;
    e[2] = pdb0->page.cpu[idx0];
    PhxPtNode *ptb = pdb0->children[idx0];
    if (!ptb) return;
    e[3] = ptb->page.cpu[pteIdx];
}

// ---- PhxVmidPool --------------------------------------------------------------------------------

void PhxVmidPool::reset() {
    for (uint32_t i = 0; i < kNumVmids; i++) {
        slots_[i].owner = nullptr;
        slots_[i].lastUse = 0;
        slots_[i].lastSeq[0] = slots_[i].lastSeq[1] = slots_[i].lastSeq[2] = 0;
    }
    useCounter_ = 0;
}

void PhxVmidPool::detachSpace(PhxGpuVmSpace *space) {
    for (uint32_t i = 0; i < kNumVmids; i++) {
        if (slots_[i].owner == space) {
            slots_[i].owner = nullptr;
            slots_[i].lastUse = 0;
            slots_[i].lastSeq[0] = slots_[i].lastSeq[1] = slots_[i].lastSeq[2] = 0;
        }
    }
}

void PhxVmidPool::recordSubmit(uint32_t vmid, uint32_t ringId, uint64_t seq) {
    if (vmid < kFirstVmid || vmid >= kFirstVmid + kNumVmids || ringId >= 3u) return;
    slots_[vmid - kFirstVmid].lastSeq[ringId] = seq;
}

uint32_t PhxVmidPool::bindSpace(PhxGPUDevice *dev, PhxGpuVmSpace *space, uint32_t ringId, bool &needsFlushOut) {
    needsFlushOut = false;
    auto waitSlotIdle = [&](const Slot &sl, uint32_t reqRing) {
        if (reqRing == PHX_RING_VCN) {
            if (sl.lastSeq[PHX_RING_VCN] && dev->queryFence(PHX_RING_VCN) < sl.lastSeq[PHX_RING_VCN]) {
                uint64_t d = 0; uint32_t u = 0; bool to = false;
                dev->waitFence(PHX_RING_VCN, sl.lastSeq[PHX_RING_VCN], 500000u, d, u, to);
            }
            return;
        }
        for (uint32_t r = 0; r < 2u; r++) {
            if (sl.lastSeq[r] && dev->queryFence(r) < sl.lastSeq[r]) {
                uint64_t d = 0; uint32_t u = 0; bool to = false;
                dev->waitFence(r, sl.lastSeq[r], 500000u, d, u, to);
            }
        }
    };

    // 1. Reuse existing slot if already bound.
    // Pure mapPages() only needs an atomic per-VMID hardware UTCL2 invalidation (zero ring drain!).
    // unmapPages() waits ONLY for this same slot's own in-flight fence (never stalls other clients!).
    for (uint32_t i = 0; i < kNumVmids; i++) {
        if (slots_[i].owner == space) {
            slots_[i].lastUse = ++useCounter_;
            const uint32_t vmid = kFirstVmid + i;
            if (space->isTlbDirty()) {
                if (space->isUnmapDirty())
                    waitSlotIdle(slots_[i], ringId);
                dev->flushVmidTlb(vmid);
                space->clearTlbDirty();
                needsFlushOut = true;
            }
            return vmid;
        }
    }
    // 2. Pick a free slot, else LRU slot
    uint32_t pick = 0;
    uint64_t bestAge = ~0ull;
    for (uint32_t i = 0; i < kNumVmids; i++) {
        if (!slots_[i].owner) { pick = i; break; }
        if (slots_[i].lastUse < bestAge) {
            bestAge = slots_[i].lastUse;
            pick = i;
        }
    }
    const uint32_t vmid = kFirstVmid + pick;
    // Wait ONLY for the evicted slot's own last fence (typically already completed -> zero stall!)
    if (slots_[pick].owner != nullptr) {
        waitSlotIdle(slots_[pick], ringId);
        dev->noteVmidEvict();
    }

    slots_[pick].owner = space;
    slots_[pick].lastUse = ++useCounter_;
    slots_[pick].lastSeq[0] = slots_[pick].lastSeq[1] = slots_[pick].lastSeq[2] = 0;
    dev->programVmidContext(vmid, space->rootPhys());
    dev->flushVmidTlb(vmid);
    space->clearTlbDirty();
    needsFlushOut = true;
    return vmid;
}
