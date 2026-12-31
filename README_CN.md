<h1 align="center">PhxMetal</h1>

<p align="center">
  <b>100% 洁净室原生 AMD Phoenix / Hawk Point（RDNA3 / Radeon 780M / 740M）macOS 显卡、显示、Metal、VCN 与平台驱动栈</b><br>
  AIR → NIR → ACO → GFX11 PM4 · DCN 3.1.4 120Hz 零拷贝与硬件光标 · VCN 4.0.2 硬解 · Zen 4 CPPC · AMD 原生 USB4 补丁
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="LICENSE">MIT 开源协议</a>
</p>

---

## 项目简介

**PhxMetal** 是一套面向 **AMD Ryzen 7040（Phoenix）/ 8040（Hawk Point）RDNA3 核显（`gfx1103`）** 的完全洁净室、开源原生 macOS 图形与显示驱动栈。

与通过 Vulkan / SPIR-V 转译的方案不同，PhxMetal 直接将 Apple Metal **AIR 字节码**经由开源 **Mesa NIR + Mesa ACO** 编译为原生 **RDNA3（GFX11）机器码**，并通过自研内核驱动 `PhxGPU.kext` 直接下发 **PM4 硬件指令包**至 GPU 队列，全程无任何闭源图形组件依赖。

### 整体架构

```
macOS 应用 / SkyLight WindowServer / CoreImage / AppKit / Safari
                           │
                           ▼
        PhxMTLDriver.bundle  （原生 Metal 驱动插件）
          ├── compiler/air2aco  （Apple AIR → Mesa NIR → Mesa ACO → GFX11 ISA）
          ├── video/            （VCN 4.0.2 HEVC/H.264/AV1/VP9 硬件视频解码）
          └── 原生 GFX11 PM4 命令提交与零拷贝 IOSurface 渲染
                           │  IOConnectCallMethod (phx_gpu_abi.h)
                           ▼
         PhxGPU.kext (com.phxmetal.PhxGPU)
          ├── PSP 13.0.4 固件加载 & SMU 13.0.4 功耗/频率调度
          ├── GFX11 4 级 GPUVM（进程级 VMID LRU + UTCL2 TLB）与 PM4 硬件队列
          ├── DCN 3.1.4 零拷贝 GART 扫描输出、120Hz eDP 链路训练与原生硬件光标
          ├── DCN 3.1.4 PWM / DPCD AUX 背光调节、夜览 3×3 色彩矩阵
          ├── VCN 4.0.2 Unified Queue 与 MMHUB 3.0.1 初始化
          └── AMD Zen 4 原生硬件自主 CPPC + CPB 睿频解锁（4.5+ GHz）
                           │
                           ▼
       PhxDisplay.kext (com.phxmetal.PhxDisplay)
          ├── PhxAMDFramebuffer（120Hz / 60Hz 双刷新率切换、HiDPI 视网膜缩放）
          ├── PhxAccelerator & PhxAGDC（IOPresentment、CompositorMetal、活动监视器 GPU 历史）
          ├── PhxBacklightHandler & PhxAcpiHotkeys（Fn 亮度/多媒体快捷键，兼容 Lenovo VPC0 及通用机型）
          └── 原生合盖硬断背光睡眠、自动锁屏与 34ms 瞬时唤醒
```

---

## 实机已验证功能

已在 **联想小新 Pro 14 2024**（AMD Ryzen 7 7840HS / Radeon 780M `1002:15bf` rev `0xc7`，2880×1800 @ 120Hz eDP，macOS Tahoe 26.7.5）完成全链路实机验证，并面向 AMD Phoenix / Hawk Point 平台完成多机型泛化：

| 模块 | 状态 | 核心特性 |
| --- | --- | --- |
| **原生 Metal 3D 与计算** | ✅ 已实机验证 | `PhxMTLDriver.bundle` + `air2aco`（AIR → NIR → ACO → GFX11 ISA → PM4），完整支持 SkyLight 液态玻璃、毛玻璃模糊、CoreImage、SF 符号与动态壁纸 |
| **DCN 3.1.4 零拷贝显示** | ✅ 已实机验证 | IOSurface 零拷贝 GART 扫描输出；自动读取 256B 真实 EDID（CEA-861 + DisplayID 1.3/2.0）并内置通用 `OTG0`/`HUBP0` 时序兜底；支持 **120Hz / 60Hz** 原生双刷切换与 Retina HiDPI |
| **DCN 3.1.4 原生硬件光标** | ✅ 已实机验证 | 双缓冲 `HUBP0` + `CNVC0` 硬件光标，完全绕过 Metal 合成，高负载下指针依然保持零延迟 120Hz 跟手 |
| **VCN 4.0.2 视频硬解** | ✅ 已实机验证 | 内核级 VCN 4.0.2 硬件队列初始化与 `video/` 解码库 |
| **Zen 4 原生 CPPC 睿频** | ✅ 已实机验证 | 通过 `mp_rendezvous_no_intrs` 全核解锁 Zen 4 P0 + CPB + 硬件自主 CPPC（解除 UEFI 1.39 GHz 锁频至 4.5+ GHz），支持 AC/电池自适应功耗档位 |
| **原生合盖睡眠与自动锁屏** | ✅ 已实机验证 | 监听 `IOPMrootDomain` 合盖事件，硬切断 `PWRSEQ0_PANEL_PWRSEQ_CNTL[PANEL_BLON]` 实现彻底灭屏，自动降频至低功耗并发送原生 `Ctrl+Cmd+Q` 锁屏，开盖 ~34ms 瞬时亮屏且无损保留 HiDPI 120Hz |
| **亮度、夜览与 GPU 监控** | ✅ 已实机验证 | 自动识别 PWM / DPCD AUX 背光调节、原生夜览（Night Shift）3×3 色域矩阵、活动监视器实时 GPU 历史曲线 |
| **AMD 原生 USB4 / 雷电 40G 补丁** | ✅ 已实机验证 | `patches/openusb4_amd_phoenix.patch` 为 [OpenUSB4](https://github.com/yuanshuai2017/OpenUSB4) 补齐 AMD Pink Sardine (`1022:1668`/`1669`) 与 Rembrandt (`1022:162e`/`162f`) 原生 SW CM 支持（40 Gb/s、`GP11` `1022:14ef` PCIe 隧道根端口配对、系统信息原生雷雳展示与雷电网络） |

### 支持的 GPU PCI ID（`PhxGPU.kext`）

| PCI ID | APU / 核显型号 | 计算单元 |
| --- | --- | --- |
| `1002:15bf` | AMD Radeon 780M (Phoenix) | 12 CU |
| `1002:1900` | AMD Radeon 780M (Hawk Point) | 12 CU |
| `1002:15c8` | AMD Radeon 740M (Phoenix2) | 4 CU |
| `1002:164e` | AMD Radeon Graphics (Raphael / Phoenix) | 2 CU |

---

## 目录结构

```
PhxMetal/
├── include/
│   └── phx_gpu_abi.h              # 内核态与用户态共享 IOUserClient ABI
├── kext/
│   ├── PhxGPU/                    # 主 PCI GPU、GPUVM、PM4、DCN 3.1.4、VCN 4.0.2 与 Zen 4 CPPC 驱动
│   └── PhxDisplay/                # IOFramebuffer、IOAccelerator、AGDC、背光、快捷键与合盖睡眠驱动
├── compiler/
│   └── air2aco/                   # Apple AIR → Mesa NIR → Mesa ACO → RDNA3 ISA 编译器
├── plugin/
│   └── PhxMTLDriver/              # macOS Metal 驱动插件（PhxMTLDriver.bundle）
├── runtime/
│   └── phxmtl/                    # 独立 Metal 运行时与基准测试套件
├── video/                         # VCN 4.0.2 硬件解码库与测试工具
├── patches/
│   ├── mesa_aco_optimizer.patch   # 上游 Mesa ACO `parent_instr` 空指针保护补丁（MIT）
│   └── openusb4_amd_phoenix.patch # OpenUSB4 的 AMD Phoenix/Rembrandt USB4 原生补丁（BSD-3-Clause）
├── scripts/
│   └── install_hidpi.sh           # macOS DisplayVendorID Retina HiDPI 缩放配置助手
├── LICENSE
├── README.md
└── README_CN.md
```

---

## 编译与安装

### 环境准备（macOS x86_64）
1. **Xcode Command Line Tools**（`clang`、`clang++`、`kmutil`）。
2. **[MacKernelSDK](https://github.com/acidanthera/MacKernelSDK)**（默认路径 `$HOME/MacKernelSDK`，或通过环境变量 `MAC_KERNEL_SDK` / 参数 `$1` 指定）。
3. **Mesa（MIT）源码**：应用 `patches/mesa_aco_optimizer.patch` 后编译静态库（`libaco.a`、`libnir.a`、`libamd_common.a`、`libaddrlib.a`、`libmesa_util.a`），默认路径 `$HOME/mesa-src`（可通过 `MESA_SRC` 指定）。
4. **AMD Phoenix 固件**：从 `linux-firmware/amdgpu/` 获取 `psp_13_0_4_toc.bin`、`gc_11_0_1_*.bin`、`sdma_6_0_1.bin`、`dcn_3_1_4_dmcub.bin`、`vcn_4_0_2.bin`，放入 `/Users/Shared/gpu/fw/`。

### 编译命令

```bash
# 1. 编译 PhxGPU.kext（放入 OpenCore EFI/OC/Kexts 并在 config.plist 启用）
./kext/PhxGPU/build.sh /path/to/MacKernelSDK

# 2. 编译 PhxDisplay.kext（安装至 /Library/Extensions 并用 kmutil 重建 AuxiliaryKernelExtensions.kc）
./kext/PhxDisplay/build.sh /path/to/MacKernelSDK

# 3. 编译 PhxMTLDriver.bundle（安装至 /Library/GPUBundles/PhxMTLDriver.bundle）
./plugin/PhxMTLDriver/build.sh /path/to/mesa-src /path/to/mesa-src/build

# 4. （可选）编译独立 air2aco 编译器与 VCN 解码库
./compiler/air2aco/build.sh /path/to/mesa-src /path/to/mesa-src/build
./video/build.sh

# 5. （可选）安装 Retina HiDPI 缩放配置
./scripts/install_hidpi.sh 2880 1800
```

### AMD 原生 USB4 / 雷电 40G（可选配套）

```bash
git clone https://github.com/yuanshuai2017/OpenUSB4.git
cd OpenUSB4
git apply /path/to/PhxMetal/patches/openusb4_amd_phoenix.patch
make
# 将生成的 build/OpenUSB4.kext 放入 OpenCore EFI/OC/Kexts 并在 config.plist 中启用
```

---

## 启动参数与实时调试（Boot-Args & Sysctl）

### 启动参数（`boot-args`）
- `phx_edp120=0|1` — 强制关闭（`0`）或强制开启（`1`）120Hz eDP 链路重训（默认按 EDID 自动判断）。
- `phx_hwcursor=0|1` — 开关 DCN 3.1.4 原生硬件光标（默认 `1`）。
- `phx_zerocopy=0|1` — 开关零拷贝 IOSurface GART 扫描输出（默认 `1`）。
- `phx_epp=0..255` — 插电模式下初始 Zen 4 CPPC 性能偏好值（默认 `32` = `0x20`）。
- `phx_gfxmin=400..2700` — 插电模式下初始 SMU 核显软下限频率（默认 `1800` MHz）。
- `phx_lid_action=0|1|2` — 合盖动作：`0` 关闭、`1` 硬断背光+低功耗待机、`2` 硬断背光+低功耗待机+自动锁屏（默认 `2`）。

### 实时遥测（`sysctl debug.phx*`）
- `debug.phxgpu_booted`、`debug.phxgpu_hangs`、`debug.phxgpu_gfxclk`、`debug.phxgpu_edp_mhz`、`debug.phxgpu_vcn_ready`
- `debug.phxgpu_cpu_cppc`、`debug.phxgpu_cpu_epp`（可写）、`debug.phxgpu_bl_level`（可写）
- `debug.phxdisp_hwcursor`、`debug.phxdisp_zerocopy`、`debug.phxdisp_lid_action`（可写）、`debug.phxdisp_ac_power`

---

## 后续规划
- DCN 3.1.4 第二显示管线（Pipe 1）外接 HDMI 2.1 / USB-C DP 热插拔多屏输出与 `HDAU` 数字音频 ELD 联动。
- 适配更多 RDNA3 / RDNA3.5 移动平台（Strix Point / Krackan Point）。

## 开源协议

PhxMetal 采用 **MIT License** 开源，详见 [LICENSE](LICENSE) 及第三方声明。
