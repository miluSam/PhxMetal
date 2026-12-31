//
//  PhxKernelFw.h — Pure in-kernel XNU vnode firmware loader & wired RAM cache.
//  Loads all 11 Phoenix RDNA3 firmware blobs (~2.3 MB total) once after IOBSD root mounts,
//  caching them in kernel RAM so cold boot and S3/S4/lid-close wake require zero userspace tools.
//
#ifndef PHX_KERNEL_FW_H
#define PHX_KERNEL_FW_H

#include <IOKit/IOLib.h>
#include <sys/vnode.h>
#include <sys/fcntl.h>
#include <sys/uio.h>

enum PhxFwId : uint32_t {
    kPhxFwToc = 0,
    kPhxFwPfp,
    kPhxFwMe,
    kPhxFwMec,
    kPhxFwSdma,
    kPhxFwMes2,
    kPhxFwMes1,
    kPhxFwImu,
    kPhxFwRlc,
    kPhxFwDmcub,
    kPhxFwVcn,
    kPhxFwCount
};

struct PhxFwBlob {
    uint8_t *data{nullptr};
    uint32_t size{0};
};

class PhxFwCache {
public:
    static constexpr uint32_t kMaxBlobSize = 512u * 1024u;
    static constexpr const char *kFwDir = "/Users/Shared/gpu/fw";

    static const char *blobName(PhxFwId id) {
        static const char *const kNames[kPhxFwCount] = {
            "psp_13_0_4_toc.bin",
            "gc_11_0_1_pfp.bin",
            "gc_11_0_1_me.bin",
            "gc_11_0_1_mec.bin",
            "sdma_6_0_1.bin",
            "gc_11_0_1_mes_2.bin",
            "gc_11_0_1_mes1.bin",
            "gc_11_0_1_imu.bin",
            "gc_11_0_1_rlc.bin",
            "dcn_3_1_4_dmcub.bin",
            "vcn_4_0_2.bin",
        };
        return (id < kPhxFwCount) ? kNames[id] : nullptr;
    }

    static bool fileExists(const char *path) {
        vfs_context_t ctx = vfs_context_create(nullptr);
        if (!ctx) return false;
        vnode_t vp = NULLVP;
        errno_t err = vnode_open(path, FREAD, 0, 0, &vp, ctx);
        if (err == 0 && vp != NULLVP)
            vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return err == 0;
    }

    bool loadAll() {
        if (loaded) return true;
        uint8_t *scratch = static_cast<uint8_t *>(IOMalloc(kMaxBlobSize));
        if (!scratch) {
            IOLog("PhxGPU: fwCache scratch alloc failed\n");
            return false;
        }
        vfs_context_t ctx = vfs_context_create(nullptr);
        if (!ctx) {
            IOFree(scratch, kMaxBlobSize);
            return false;
        }
        kauth_cred_t cred = vfs_context_ucred(ctx);
        proc_t proc = vfs_context_proc(ctx);

        uint32_t totalBytes = 0;
        bool ok = true;
        for (uint32_t i = 0; i < kPhxFwCount; i++) {
            const char *name = blobName(static_cast<PhxFwId>(i));
            char path[160];
            snprintf(path, sizeof(path), "%s/%s", kFwDir, name);
            vnode_t vp = NULLVP;
            errno_t err = vnode_open(path, FREAD, 0, 0, &vp, ctx);
            if (err != 0 || vp == NULLVP) {
                IOLog("PhxGPU: fwCache failed to open %s (err=%d)\n", path, err);
                ok = false;
                break;
            }
            int resid = 0;
            err = vn_rdwr(UIO_READ, vp, reinterpret_cast<caddr_t>(scratch),
                          static_cast<int>(kMaxBlobSize), 0, UIO_SYSSPACE, 0, cred, &resid, proc);
            vnode_close(vp, FREAD, ctx);
            if (err != 0 || resid < 0 || static_cast<uint32_t>(resid) >= kMaxBlobSize) {
                IOLog("PhxGPU: fwCache failed to read %s (err=%d resid=%d)\n", path, err, resid);
                ok = false;
                break;
            }
            const uint32_t got = kMaxBlobSize - static_cast<uint32_t>(resid);
            if (got < 256u) {
                IOLog("PhxGPU: fwCache %s too small (%u B)\n", path, got);
                ok = false;
                break;
            }
            uint8_t *copy = static_cast<uint8_t *>(IOMalloc(got));
            if (!copy) {
                IOLog("PhxGPU: fwCache OOM for %s (%u B)\n", path, got);
                ok = false;
                break;
            }
            memcpy(copy, scratch, got);
            blobs[i].data = copy;
            blobs[i].size = got;
            totalBytes += got;
        }

        vfs_context_rele(ctx);
        IOFree(scratch, kMaxBlobSize);
        if (!ok) {
            releaseAll();
            return false;
        }
        loaded = true;
        IOLog("PhxGPU: fwCache loaded all %u blobs (%u KiB) into wired kernel RAM\n",
              kPhxFwCount, totalBytes >> 10);
        return true;
    }

    void releaseAll() {
        for (uint32_t i = 0; i < kPhxFwCount; i++) {
            if (blobs[i].data) {
                IOFree(blobs[i].data, blobs[i].size);
                blobs[i].data = nullptr;
                blobs[i].size = 0;
            }
        }
        loaded = false;
    }

    bool isLoaded() const { return loaded; }
    const PhxFwBlob &get(PhxFwId id) const { return blobs[id]; }

private:
    PhxFwBlob blobs[kPhxFwCount]{};
    bool loaded{false};
};

#endif /* PHX_KERNEL_FW_H */
