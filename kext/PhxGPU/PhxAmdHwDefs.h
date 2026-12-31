// SPDX-License-Identifier: MIT
//
// PhxMetal — Clean-Room AMD Phoenix (GC 11.0.1 / MMHUB 3.0.1 / MP 13.0.4 / DCN 3.1.4 / VCN 4.0.2)
// Hardware register offsets and PM4 packet definitions derived exclusively from
// public AMD Linux amdgpu MIT-licensed hardware specifications.
//
#ifndef PHX_AMD_HW_DEFS_H
#define PHX_AMD_HW_DEFS_H

#include <stdint.h>

namespace phxhw {

// IP Discovery segment bases for AMD Phoenix (Device IDs 0x15BF / 0x15C8 / 0x164E / 0x1900)
static constexpr uint32_t kGcSeg0   = 0x01260u;
static constexpr uint32_t kGcSeg1   = 0x0A000u;
static constexpr uint32_t kNbioSeg2 = 0x00D20u;
static constexpr uint32_t kDcnSeg2  = 0x034C0u;
static constexpr uint32_t kVcnBase  = 0x07E00u;
static constexpr uint32_t kMpBase   = 0x16000u;

// GC 11.0.1 key registers (dword offsets in MMIO BAR5)
static constexpr uint32_t kRegGrbmStatus         = 0x2004u;
static constexpr uint32_t kRegCpStat             = 0x21A0u;
static constexpr uint32_t kRegGbAddrConfig       = 0x263Eu;
static constexpr uint32_t kGbAddrConfigPhoenix   = 0x00000242u;

static constexpr uint32_t kRegGcmcVmFbLocBase    = kGcSeg0 + 0x1678u; // 0x28D8 (GC)
static constexpr uint32_t kRegGcmcVmFbLocTop     = kGcSeg0 + 0x1679u; // 0x28D9 (GC)
static constexpr uint32_t kRegMmmcVmFbLocBase    = 0x1A000u + 0x08ECu; // 0x1A8EC (MMHUB, always on at cold boot)
static constexpr uint32_t kRegMmmcVmFbLocTop     = 0x1A000u + 0x08EDu; // 0x1A8ED (MMHUB)

// GCVM Context registers (VMID 0..15)
static constexpr uint32_t kRegGcvmCtx0Cntl       = kGcSeg0 + 0x1688u; // + vmid
static constexpr uint32_t kRegGcvmCtx0PtBaseLo   = kGcSeg0 + 0x16F3u; // + 2*vmid
static constexpr uint32_t kRegGcvmCtx0PtBaseHi   = kGcSeg0 + 0x16F4u; // + 2*vmid
static constexpr uint32_t kRegGcvmCtx0PtStartLo  = kGcSeg0 + 0x1713u; // + 2*vmid
static constexpr uint32_t kRegGcvmCtx0PtStartHi  = kGcSeg0 + 0x1714u; // + 2*vmid
static constexpr uint32_t kRegGcvmCtx0PtEndLo    = kGcSeg0 + 0x1733u; // + 2*vmid
static constexpr uint32_t kRegGcvmCtx0PtEndHi    = kGcSeg0 + 0x1734u; // + 2*vmid

static constexpr uint32_t kRegGcvmInvEng0Req     = kGcSeg0 + 0x16ABu;
static constexpr uint32_t kRegGcvmInvEng0Ack     = kGcSeg0 + 0x16BDu;
static constexpr uint32_t kRegGcvmInvEng17Req    = kGcSeg0 + 0x16BCu;
static constexpr uint32_t kRegGcvmInvEng17Ack    = kGcSeg0 + 0x16CEu;
static constexpr uint32_t kRegGcvmFaultStatus    = kGcSeg0 + 0x15C8u;
static constexpr uint32_t kRegGcvmFaultAddrLo    = kGcSeg0 + 0x15C9u;
static constexpr uint32_t kRegGcvmFaultAddrHi    = kGcSeg0 + 0x15CAu;
static constexpr uint32_t kRegGcvmFaultCntl      = kGcSeg0 + 0x15C4u;

// NBIO 7.7 HDP flush
static constexpr uint32_t kRegHdpMemCoherencyFlush = kNbioSeg2 + 0x00F7u; // 0x0E17

// MP0 (PSP 13.0.4) C2PMSG registers
static constexpr uint32_t kRegMp0C2p64 = kMpBase + 0x0080u; // 0x16080 (cmd / ready / resp)
static constexpr uint32_t kRegMp0C2p67 = kMpBase + 0x0083u; // 0x16083 (ring wptr in dwords)
static constexpr uint32_t kRegMp0C2p68 = kMpBase + 0x0084u; // 0x16084
static constexpr uint32_t kRegMp0C2p69 = kMpBase + 0x0085u; // 0x16085 (ring addr lo)
static constexpr uint32_t kRegMp0C2p70 = kMpBase + 0x0086u; // 0x16086 (ring addr hi)
static constexpr uint32_t kRegMp0C2p71 = kMpBase + 0x0087u; // 0x16087 (ring size bytes)

// MP1 (SMU 13.0.4) PMFW mailbox registers
static constexpr uint32_t kRegSmuMsg   = kMpBase + 0x0282u; // 0x16282 (C2PMSG_66)
static constexpr uint32_t kRegSmuArg   = kMpBase + 0x0292u; // 0x16292 (C2PMSG_82)
static constexpr uint32_t kRegSmuResp  = kMpBase + 0x029Au; // 0x1629A (C2PMSG_90)

// Official AMD SMU 13.0.4 (Phoenix) PPSMC message IDs (smu_v13_0_4_ppsmc.h)
static constexpr uint32_t kPpsmcPowerDownVcn     = 0x06u;
static constexpr uint32_t kPpsmcPowerUpVcn       = 0x07u;
static constexpr uint32_t kPpsmcSetSoftMinGfxclk = 0x09u;
static constexpr uint32_t kPpsmcGetGfxclkFreq    = 0x17u;
static constexpr uint32_t kPpsmcAllowGfxOff      = 0x19u;
static constexpr uint32_t kPpsmcDisallowGfxOff   = 0x1Au;
static constexpr uint32_t kPpsmcSetSoftMaxGfxClk = 0x1Bu;
static constexpr uint32_t kPpsmcSetHardMinGfxClk = 0x1Cu;
static constexpr uint32_t kPpsmcSetSoftMaxVcn    = 0x1Fu;

// MMHUB 3.0.1 VMID 0 GART & TLB invalidation registers (mmhub_3_0_1_offset.h, base 0x1A000)
static constexpr uint32_t kRegMmvmL2BankSelCid2    = 0x1A71Bu;
static constexpr uint32_t kRegMmvmCtx0Cntl         = 0x1A740u;
static constexpr uint32_t kRegMmvmInvEng17Req      = 0x1A774u;
static constexpr uint32_t kRegMmvmInvEng17Ack      = 0x1A786u;
static constexpr uint32_t kRegMmvmCtx0PtBaseLo     = 0x1A7ABu;
static constexpr uint32_t kRegMmvmCtx0PtBaseHi     = 0x1A7ACu;
static constexpr uint32_t kRegMmvmCtx0PtStartLo    = 0x1A7CBu;
static constexpr uint32_t kRegMmvmCtx0PtStartHi    = 0x1A7CCu;
static constexpr uint32_t kRegMmvmCtx0PtEndLo      = 0x1A7EBu;
static constexpr uint32_t kRegMmvmCtx0PtEndHi      = 0x1A7ECu;
static constexpr uint32_t kRegMmmvmFbOffset        = 0x1A8D7u;
static constexpr uint32_t kRegMmmvmSysAperLow      = 0x1A8F1u;
static constexpr uint32_t kRegMmmvmSysAperHigh     = 0x1A8F2u;

// DCN 3.1.4 DCHUBBUB VM, HUBPREQ0, CNVC0 & OTG0 primary surface scanout registers (dcn_3_1_4_offset.h)
static constexpr uint32_t kRegDcnVmFbLocBase       = kDcnSeg2 + 0x0475u; // 0x3935
static constexpr uint32_t kRegDcnVmFbLocTop        = kDcnSeg2 + 0x0476u; // 0x3936
static constexpr uint32_t kRegDcnVmFbOffset        = kDcnSeg2 + 0x0477u; // 0x3937
static constexpr uint32_t kRegDcnVmAgpBot          = kDcnSeg2 + 0x0478u; // 0x3938
static constexpr uint32_t kRegDcnVmAgpTop          = kDcnSeg2 + 0x0479u; // 0x3939
static constexpr uint32_t kRegDcnVmAgpBase         = kDcnSeg2 + 0x047Au; // 0x393A
static constexpr uint32_t kRegDcnVmCtx0Cntl        = kDcnSeg2 + 0x0559u; // 0x3A19
static constexpr uint32_t kRegDcnVmCtx0PtBaseHi    = kDcnSeg2 + 0x055Au; // 0x3A1A
static constexpr uint32_t kRegDcnVmCtx0PtBaseLo    = kDcnSeg2 + 0x055Bu; // 0x3A1B
static constexpr uint32_t kRegDcnVmCtx0PtStartHi   = kDcnSeg2 + 0x055Cu; // 0x3A1C
static constexpr uint32_t kRegDcnVmCtx0PtStartLo   = kDcnSeg2 + 0x055Du; // 0x3A1D
static constexpr uint32_t kRegDcnVmCtx0PtEndHi     = kDcnSeg2 + 0x055Eu; // 0x3A1E
static constexpr uint32_t kRegDcnVmCtx0PtEndLo     = kDcnSeg2 + 0x055Fu; // 0x3A1F
static constexpr uint32_t kRegDcnVmCtx15Cntl       = kDcnSeg2 + 0x05C2u; // 0x3A82
static constexpr uint32_t kRegDcnVmCtx15PtBaseHi   = kDcnSeg2 + 0x05C3u; // 0x3A83
static constexpr uint32_t kRegDcnVmCtx15PtBaseLo   = kDcnSeg2 + 0x05C4u; // 0x3A84
static constexpr uint32_t kRegDcnVmCtx15PtStartHi  = kDcnSeg2 + 0x05C5u; // 0x3A85
static constexpr uint32_t kRegDcnVmCtx15PtStartLo  = kDcnSeg2 + 0x05C6u; // 0x3A86
static constexpr uint32_t kRegDcnVmCtx15PtEndHi    = kDcnSeg2 + 0x05C7u; // 0x3A87
static constexpr uint32_t kRegDcnVmCtx15PtEndLo    = kDcnSeg2 + 0x05C8u; // 0x3A88
static constexpr uint32_t kRegHubp0Cntl            = kDcnSeg2 + 0x05F3u; // 0x3AB3
static constexpr uint32_t kRegHubp0SurfConfig      = kDcnSeg2 + 0x05E5u; // 0x3AA5
static constexpr uint32_t kRegHubp0PriViewportDim  = kDcnSeg2 + 0x05EAu; // 0x3AAA ([13:0]=W, [29:16]=H)
static constexpr uint32_t kRegHubpreq0SurfPitch    = kDcnSeg2 + 0x0607u; // 0x3AC7
static constexpr uint32_t kRegHubpreq0PrimAddrLo   = kDcnSeg2 + 0x060Au; // 0x3ACA
static constexpr uint32_t kRegHubpreq0PrimAddrHi   = kDcnSeg2 + 0x060Bu; // 0x3ACB
static constexpr uint32_t kRegHubpreq0FlipControl  = kDcnSeg2 + 0x061Bu; // 0x3ADB
static constexpr uint32_t kRegHubpreq0InuseLo      = kDcnSeg2 + 0x0625u; // 0x3AE5
static constexpr uint32_t kRegHubpreq0InuseHi      = kDcnSeg2 + 0x0626u; // 0x3AE6
static constexpr uint32_t kRegHubpreq0SysAperLow   = kDcnSeg2 + 0x0635u; // 0x3AF5
static constexpr uint32_t kRegHubpreq0SysAperHigh  = kDcnSeg2 + 0x0636u; // 0x3AF6
static constexpr uint32_t kRegHubpreq0L1TlbCntl    = kDcnSeg2 + 0x0643u; // 0x3B03
static constexpr uint32_t kRegCnvc0SurfPixFmt      = kDcnSeg2 + 0x0CCFu; // 0x418F
static constexpr uint32_t kRegCm0GamutRemapControl = kDcnSeg2 + 0x0D2Eu; // 0x41EE
static constexpr uint32_t kRegCm0GamutRemapC11C12  = kDcnSeg2 + 0x0D2Fu; // 0x41EF (Set A: C11..C34 = +0..+5)
static constexpr uint32_t kRegCm0GamutRemapBC11C12 = kDcnSeg2 + 0x0D35u; // 0x41F5 (Set B: C11..C34 = +0..+5)
static constexpr uint32_t kRegOtg0HTotal           = kDcnSeg2 + 0x1B2Au; // 0x4FEA ([14:0]=H_TOTAL-1)
static constexpr uint32_t kRegOtg0HBlankStartEnd   = kDcnSeg2 + 0x1B2Bu; // 0x4FEB ([14:0]=START, [30:16]=END)
static constexpr uint32_t kRegOtg0HSyncA           = kDcnSeg2 + 0x1B2Cu; // 0x4FEC
static constexpr uint32_t kRegOtg0VTotal           = kDcnSeg2 + 0x1B2Fu; // 0x4FEF ([14:0]=V_TOTAL-1)
static constexpr uint32_t kRegOtg0VBlankStartEnd   = kDcnSeg2 + 0x1B36u; // 0x4FF6 ([14:0]=START, [30:16]=END)
static constexpr uint32_t kRegOtg0VSyncA           = kDcnSeg2 + 0x1B37u; // 0x4FF7
static constexpr uint32_t kRegOtg0StatusPosition   = kDcnSeg2 + 0x1B4Au; // 0x500A ([14:0]=VERT_COUNT, [30:16]=HORZ_COUNT)
static constexpr uint32_t kRegOtg0FrameCount       = kDcnSeg2 + 0x1B4Cu; // 0x500C
static constexpr uint32_t kRegOtg0MasterUpdateLock = kDcnSeg2 + 0x1B8Au; // 0x504A
// DCN 3.1.4 PWRSEQ0 eDP Panel Power Sequencer & Backlight PWM registers (dcn_3_1_4_offset.h, BASE_IDX=2)
static constexpr uint32_t kRegPwrseq0PanelCntl     = kDcnSeg2 + 0x2F14u; // 0x63D4 ([24]=PANEL_BLON, [25]=PANEL_BLON_OVRD)
static constexpr uint32_t kRegPwrseq0BlPwmCntl     = kDcnSeg2 + 0x2F19u; // 0x63D9 ([15:0]=ACTIVE, [30]=FRAC_EN, [31]=EN)
static constexpr uint32_t kRegPwrseq0BlPwmCntl2    = kDcnSeg2 + 0x2F1Au; // 0x63DA
static constexpr uint32_t kRegPwrseq0BlPwmPeriod   = kDcnSeg2 + 0x2F1Bu; // 0x63DB ([15:0]=PERIOD, [19:16]=BITCNT)
static constexpr uint32_t kRegPwrseq0BlPwmLock     = kDcnSeg2 + 0x2F1Cu; // 0x63DC ([0]=LOCK, [16]=UPDATE_AT_FRAME_START)

// DCN 3.1.4 HUBP0 + CNVC0 Native Hardware Cursor registers (dcn_3_1_4_offset.h, BASE_IDX=2)
static constexpr uint32_t kRegHubpreq0CursorSettings = kDcnSeg2 + 0x065Cu; // 0x3B1C
static constexpr uint32_t kRegCursor0Control         = kDcnSeg2 + 0x0678u; // 0x3B38
static constexpr uint32_t kRegCursor0SurfAddrLo      = kDcnSeg2 + 0x0679u; // 0x3B39
static constexpr uint32_t kRegCursor0SurfAddrHi      = kDcnSeg2 + 0x067Au; // 0x3B3A
static constexpr uint32_t kRegCursor0Size            = kDcnSeg2 + 0x067Bu; // 0x3B3B
static constexpr uint32_t kRegCursor0Position        = kDcnSeg2 + 0x067Cu; // 0x3B3C
static constexpr uint32_t kRegCursor0HotSpot         = kDcnSeg2 + 0x067Du; // 0x3B3D
static constexpr uint32_t kRegCursor0DstOffset       = kDcnSeg2 + 0x067Fu; // 0x3B3F
static constexpr uint32_t kRegCnvcCur0Control        = kDcnSeg2 + 0x0CF1u; // 0x41B1
static constexpr uint32_t kRegCnvcCur0Color0         = kDcnSeg2 + 0x0CF2u; // 0x41B2
static constexpr uint32_t kRegCnvcCur0Color1         = kDcnSeg2 + 0x0CF3u; // 0x41B3

// AMD Zen 4 (Family 19h Model 74h Phoenix) architectural P-state & CPPC MSRs
static constexpr uint32_t kMsrAmdHwcr         = 0xC0010015u; // bit 25 = CPB_DIS (0 = boost enabled)
static constexpr uint32_t kMsrAmdPstateCtl    = 0xC0010062u; // [2:0] = PstateCmd (0 = P0 nominal + CPB)
static constexpr uint32_t kMsrAmdPstateStatus = 0xC0010063u; // [2:0] = CurPstate
static constexpr uint32_t kMsrAmdCppcCap1     = 0xC00102B0u; // [31:24]=HIGHEST [23:16]=NOMINAL [15:8]=LOWNONLIN [7:0]=LOWEST
static constexpr uint32_t kMsrAmdCppcEnable   = 0xC00102B1u; // bit 0 = CPPC_EN
static constexpr uint32_t kMsrAmdCppcReq      = 0xC00102B3u; // [31:24]=EPP [23:16]=DES(0=auto) [15:8]=MIN [7:0]=MAX

// GFX11 Page Table Entry flags (amdgpu_vm.h)
static constexpr uint64_t kPteValid      = (1ULL << 0);
static constexpr uint64_t kPteSystem     = (1ULL << 1);
static constexpr uint64_t kPteSnooped    = (1ULL << 2);
static constexpr uint64_t kPteExecutable = (1ULL << 4);
static constexpr uint64_t kPteReadable   = (1ULL << 5);
static constexpr uint64_t kPteWriteable  = (1ULL << 6);
static constexpr uint64_t kPteMtypeNc    = (0ULL << 48); // GFX11 MTYPE_NC
static constexpr uint64_t kPteMtypeUc    = (3ULL << 48); // GFX11 MTYPE_UC
static constexpr uint64_t kPdeValidSys   = kPteValid | kPteSystem | kPteSnooped;

// VRAM carve-out fixed layout (within 256 MiB BAR0)
// Placed at 112..127 MiB so 0..20 MiB UEFI Apple boot-logo framebuffer is NEVER touched!
static constexpr uint64_t kVramCursorOff0  = 0x05E00000ull; // 94.00 MiB: DCN 3.1.4 HW cursor slot 0 (256x256x4 = 256 KiB)
static constexpr uint64_t kVramCursorOff1  = 0x05E40000ull; // 94.25 MiB: DCN 3.1.4 HW cursor slot 1 (256x256x4 = 256 KiB)
static constexpr uint64_t kVramPspRingOff  = 0x07000000ull; // 112 MiB: PSP RB (4 KiB) + cmd buf + fence
static constexpr uint64_t kVramPspCmdOff   = 0x07002000ull;
static constexpr uint64_t kVramPspFenceOff = 0x07004000ull;
static constexpr uint64_t kVramFwBufOff    = 0x07100000ull; // 113 MiB..127 MiB: PSP firmware staging
static constexpr uint64_t kVramFwBufSize   = 0x00E00000ull; // 14 MiB
static constexpr uint64_t kVramUserPoolOff = 0x0C000000ull; // 192 MiB..252 MiB: 60 MiB user VRAM pool
static constexpr uint64_t kVramUserPoolEnd = 0x0FC00000ull;

// PM4 Type-3 packet helpers (GFX11)
static inline uint32_t pkt3(uint32_t op, uint32_t countMinus1) {
    return (3u << 30) | ((countMinus1 & 0x3FFFu) << 16) | ((op & 0xFFu) << 8);
}

static constexpr uint32_t kPkt3Nop              = 0x10u;
static constexpr uint32_t kPkt3NopPad           = 0xFFFF1000u;
static constexpr uint32_t kPkt3ClearState       = 0x12u;
static constexpr uint32_t kPkt3PreambleCntl     = 0x4Au;
static constexpr uint32_t kPkt3ContextControl   = 0x28u;
static constexpr uint32_t kPkt3WriteData        = 0x37u;
static constexpr uint32_t kPkt3WaitRegMem       = 0x3Cu;
static constexpr uint32_t kPkt3IndirectBuffer   = 0x3Fu;
static constexpr uint32_t kPkt3PfpSyncMe        = 0x42u;
static constexpr uint32_t kPkt3ReleaseMem       = 0x49u;
static constexpr uint32_t kPkt3AcquireMem       = 0x58u;
static constexpr uint32_t kPkt3SetContextReg    = 0x69u;
static constexpr uint32_t kPkt3SetUconfigReg    = 0x79u;

static constexpr uint32_t kPkt3SetContextRegStart = 0x0000A000u;
static constexpr uint32_t kPreambleBeginClearState = (2u << 28);
static constexpr uint32_t kPreambleEndClearState   = (3u << 28);

} // namespace phxhw

#endif // PHX_AMD_HW_DEFS_H
