#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O compiler for smartmeter-silicon.

Emits `dist/smartmeter_arm64` directly from raw 32-bit AArch64+NEON machine-code words
with inline SHA-256 LC_CODE_SIGNATURE:
  - ZERO clang, ZERO as, ZERO ld, ZERO codesign, ZERO libc/libm imports
  - Direct macOS XNU kernel traps (`svc #0x80`)
  - Private-copy input read (no mutable mmap TOCTOU)
  - Zero-TOCTOU output writer (open WITHOUT O_TRUNC + fstat64 alias check + ftruncate)
  - Strict 0x7FF IEEE-754 finiteness guards on ALL inputs AND ALL 368 FP64 outputs
  - Live CNTFRQ_EL0 + overflow-safe ns conversion
  - 128-bit NEON `.2d` FP64 vectorization across:
      Stage 1: Streaming Pass 1 (2-wide NEON validation, 2-wide exact FP64 natural log, S_i/R_t)
      Stage 2: Exact Run-MAP Two-Way Fixed Effects (4x NEON `.2d` per 8-column row) + O(T+R) P_QQ Gram
      Stage 3: Zero-Spill Streaming Pass 2 (13 pinned NEON `.2d` accumulators, v8..v28 resident)
      Stage 4: Exact 5x5 Gauss-Jordan OLS + Liang-Zeger CR1 Sandwich SEs + 48-slot diurnal SEs
      Stage 5: Exact FWL-projected Rademacher Restricted Wild Cluster Bootstrap (B draws, SplitMix64, NEON `.2d`)
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_read_file_private_subroutine,
    emit_write_file_no_toctou_subroutine,
    emit_write_literal,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_BIN = REPO_ROOT / "dist" / "smartmeter_arm64"

SMTR_MAGIC = 0x52544D53
SMTO_MAGIC = 0x4F544D53

# S_BASE (x20) state struct offsets (all < 4096, 8-byte aligned)
S_RAW_PTR = 0
S_FILE_SIZE = 8
S_IN_DEV = 16
S_IN_INO = 24
S_OUT_PATH = 32
S_G = 40
S_T = 48
S_R = 56
S_B = 64
S_N = 72
S_SEED = 80
S_LOG_C = 88
S_MAX_MAP = 96
S_T_S = 104
S_G_S = 112
S_T_ACTIVE = 120
S_G_TOU = 128
S_ZERO_CNT = 136
S_TOT_KWH = 144
S_TOT_YLOG = 152
S_MAP_MAXDA = 160
S_DOF_M1 = 168
S_DOF_M2 = 176
S_T_START = 184
S_CNTFRQ = 192
S_TICKS = 200
S_ELAPSED_NS = 208

# Input buffer slices
S_IS_TOU = 216
S_T_CODE = 224
S_T_HOD = 232
S_T_DLNP = 240
S_RUNS = 248
S_KWH = 256

# Arena pointers
S_Y_LOG = 264
S_Z_T = 272
S_N_I = 280
S_INV_N = 288
S_DIFF_CNT = 296
S_DIFF_TOU = 304
S_M_T = 312
S_INV_M = 320
S_S_I = 328
S_R_T = 336
S_R_YLOG = 344
S_R_YKWH = 352
S_A = 360
S_B_FE = 368
S_DIFF_T = 376
S_PB = 384
S_A_B = 392
S_B_Y_SOA = 400
S_Q_G = 408
S_P_Q = 416
S_P_QQ = 424
S_SUM_Q_I = 432
S_G_ALL = 440
S_H_LOG_ALL = 448
S_H_KWH_ALL = 456
S_XX_P_ALL = 464
S_XYL_P_ALL = 472
S_XYK_P_ALL = 480
S_DIURNAL_XX = 488
S_DIURNAL_XL = 496
S_DIURNAL_XK = 504
S_W_BUF = 512
S_S0_SOA = 520
S_U_SOA = 528
S_A_WCB = 536
S_U_M2 = 544
S_HH_SEEN = 552
S_OUT_BUF = 560
S_IN_FD = 568

# Inline fixed scratchpad buffers inside first 4 KiB of S_BASE (x20)
OFF_SUM_HOD = 1024    # 48 * 8 = 384 B
OFF_CNT_HOD = 1408    # 48 * 8 = 384 B
OFF_XTX = 1792        # 25 * 8 = 200 B
OFF_XTX_INV = 2000    # 25 * 8 = 200 B
OFF_XTY_LOG = 2208    # 5 * 8 = 40 B
OFF_XTY_KWH = 2248    # 5 * 8 = 40 B
OFF_MGJ = 2288        # 50 * 8 = 400 B (5x10 Gauss-Jordan)
OFF_MEAT = 2688       # 25 * 8 = 200 B
OFF_TMP25 = 2888      # 25 * 8 = 200 B
OFF_SHIFT = 3088      # 8 * 8 = 64 B
OFF_TOBS_ABS = 3152   # 10 * 8 = 80 B
OFF_EXCEED = 3232     # 10 * 8 = 80 B
OFF_XX_P = 3312       # 8 B
OFF_XYL_P = 3320      # 8 B
OFF_XYK_P = 3328      # 8 B
OFF_SC5 = 3336        # 40 B
OFF_Q5 = 3376         # 40 B
OFF_BETA0 = 3416      # 40 B
OFF_DS5 = 3456        # 40 B
OFF_DB5 = 3496        # 40 B
OFF_QV5 = 3536        # 40 B
S_BASE_HEADER_BYTES = 4096

# Output buffer layout offsets (relative to p_out_buf, total 3,008 B)
OUT_SUMM = 64
OUT_BETA_LOG = 128
OUT_SE_LOG = 168
OUT_T_LOG = 208
OUT_V_LOG = 248
OUT_C_LOG = 448
OUT_CSE_LOG = 480
OUT_CT_LOG = 512
OUT_WCB_LOG = 544
OUT_BETA_KWH = 576
OUT_SE_KWH = 616
OUT_T_KWH = 656
OUT_V_KWH = 696
OUT_C_KWH = 896
OUT_CSE_KWH = 928
OUT_CT_KWH = 960
OUT_WCB_KWH = 992
OUT_M2 = 1024         # 8 doubles: eta_log, se, t, wcb, eta_kwh, se, t, wcb
OUT_D_ETA_LOG = 1088  # 48 * 8
OUT_D_SE_LOG = 1472   # 48 * 8
OUT_D_ETA_KWH = 1856  # 48 * 8
OUT_D_SE_KWH = 2240   # 48 * 8
OUT_D_MEAN_KWH = 2624 # 48 * 8
OUT_TOTAL_BYTES = 3008

SYM5_J = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
SYM5_K = [0, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 3, 4, 4]
SYM5_IDX_FLAT = [
    0, 1, 2, 3, 4,
    1, 5, 6, 7, 8,
    2, 6, 9, 10, 11,
    3, 7, 10, 12, 13,
    4, 8, 11, 13, 14,
]


def add_rodata_constants(asm: Arm64Asm) -> None:
    """Register all 128-bit NEON and scalar FP64 constants in rodata."""
    asm.add_rodata("k_exp_mask_2d", struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000), align=16)
    asm.add_rodata("k_mant_mask_2d", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16)
    asm.add_rodata("k_one_exp_2d", struct.pack("<QQ", 0x3FF0000000000000, 0x3FF0000000000000), align=16)
    asm.add_rodata("k_bias_2d", struct.pack("<qq", 1023, 1023), align=16)
    asm.add_rodata("k_sub54_i_2d", struct.pack("<qq", 54, 54), align=16)
    asm.add_f64x2_const("k_sqrt2_2d", 1.41421356237309504880)
    asm.add_f64x2_const("k_half_2d", 0.5)
    asm.add_f64x2_const("k_one_2d", 1.0)
    asm.add_f64x2_const("k_two54_2d", 18014398509481984.0)  # 2^54 subnormal scaling
    asm.add_f64x2_const("k_ln2_2d", 0.69314718055994530942)
    for k in (17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64x2_const(f"k_inv{k}_2d", 1.0 / float(k))
    asm.add_f64_const("k_piv_eps", 1e-12)
    asm.add_f64_const("k_one_f64", 1.0)
    asm.add_f64_const("k_neg_one_f64", -1.0)
    # 4 x 5 contrast table (160 B)
    contrasts = [
        1.0, -1.0, 0.0, 0.0, 0.0,
        0.0, -1.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 1.0,
    ]
    asm.add_rodata("k_contrasts", struct.pack("<20d", *contrasts), align=8)
    asm.add_rodata("k_sym5_idx", bytes(SYM5_IDX_FLAT), align=8)
    asm.add_rodata("k_sym5_j", bytes(SYM5_J), align=8)
    asm.add_rodata("k_sym5_k", bytes(SYM5_K), align=8)


def emit_load_log_constants(asm: Arm64Asm) -> None:
    """Load all NEON log + validation constants into v8..v27 (zero loads inside Pass 1!)."""
    # v8..v15 = 1/17, 1/15, 1/13, 1/11, 1/9, 1/7, 1/5, 1/3
    for idx, k in enumerate((17, 15, 13, 11, 9, 7, 5, 3)):
        asm.ldr_q_lit(8 + idx, f"k_inv{k}_2d")
    asm.ldr_q_lit(16, "k_exp_mask_2d")
    asm.ldr_q_lit(17, "k_mant_mask_2d")
    asm.ldr_q_lit(18, "k_one_exp_2d")
    asm.ldr_q_lit(19, "k_bias_2d")
    asm.ldr_q_lit(20, "k_sub54_i_2d")
    asm.ldr_q_lit(21, "k_sqrt2_2d")
    asm.ldr_q_lit(22, "k_half_2d")
    asm.ldr_q_lit(23, "k_one_2d")
    asm.ldr_q_lit(24, "k_two54_2d")
    asm.ldr_q_lit(25, "k_ln2_2d")
    asm.ldr_d(26, 20, S_LOG_C)
    asm.dup_2d_elem0(26, 26)
    asm.eor_v16b(27, 27, 27)  # v27 = 0.0


def emit_neon_log_v1_from_v0(asm: Arm64Asm) -> None:
    """Compute v1.2d = ln(v0.2d + v26.2d) with branchless 2^54 subnormal scaling & Estrin tree.

    Clobbers v1..v7, v30, v31. Preserves v0 (kwh), v8..v29.
    Evaluates the degree-17 odd-power series 2u * sum_{k=0..8} u^(2k)/(2k+1) in 4 dependent FMA stages.
    Subnormal-safe across all positive finite IEEE-754 FP64 inputs down to 2^-1074.
    """
    # v1 = x = v0 + c
    asm.fadd_2d(1, 0, 26)
    # Branchless 2^54 subnormal scaling: is_sub (v4) = ((x & exp_mask) == 0)
    asm.and_v16b(2, 1, 16)
    asm.cmeq_2d(4, 2, 27)
    asm.fmul_2d(5, 1, 24)      # x * 2^54
    asm.orr_v16b(6, 4, 4)
    asm.bsl_16b(6, 5, 1)       # v6 = x_norm (guaranteed normalized)
    # e (v2) = (x_norm >> 52) - 1023 - (is_sub & 54)
    asm.ushr_2d_imm(2, 6, 52)
    asm.sub_2d(2, 2, 19)
    asm.and_v16b(4, 4, 20)
    asm.sub_2d(2, 2, 4)
    # m (v3) = (x_norm & mant_mask) | one_exp
    asm.and_v16b(3, 6, 17)
    asm.orr_v16b(3, 3, 18)
    # gt (v4) = (m > sqrt2); m_adj = gt ? m*0.5 : m; e_adj = e - gt (gt is -1 or 0)
    asm.fcmgt_2d(4, 3, 21)
    asm.fmul_2d(5, 3, 22)
    asm.sub_2d(2, 2, 4)        # v2 = e_adj (int64x2)
    asm.bsl_16b(4, 5, 3)       # v4 = m_adj
    # u (v3) = (m_adj - 1) / (m_adj + 1)
    asm.fsub_2d(5, 4, 23)
    asm.fadd_2d(7, 4, 23)
    asm.fdiv_2d(3, 5, 7)
    # Powers: u2 (v5), u4 (v2), u8 (v1); scvtf e_adj in parallel with u2
    asm.scvtf_2d(4, 2)         # v4 = (double)e_adj
    asm.fmul_2d(5, 3, 3)       # u2
    asm.fmul_2d(2, 5, 5)       # u4
    # Estrin stage 1 (4 independent FMAs in parallel):
    asm.orr_v16b(30, 23, 23)   # 1
    asm.orr_v16b(31, 14, 14)   # 1/5
    asm.orr_v16b(6, 12, 12)    # 1/9
    asm.orr_v16b(7, 10, 10)    # 1/13
    asm.fmla_2d(30, 15, 5)     # 1 + (1/3)*u2
    asm.fmla_2d(31, 13, 5)     # 1/5 + (1/7)*u2
    asm.fmla_2d(6, 11, 5)      # 1/9 + (1/11)*u2
    asm.fmla_2d(7, 9, 5)       # 1/13 + (1/15)*u2
    asm.fmul_2d(1, 2, 2)       # u8
    # Estrin stage 2 (2 independent FMAs in parallel):
    asm.fmla_2d(30, 31, 2)     # q0
    asm.fmla_2d(6, 7, 2)       # q1
    # Estrin stages 3 & 4: q1 += u8*(1/17), p = q0 + u8*q1
    asm.fmla_2d(6, 8, 1)
    asm.fadd_2d(7, 3, 3)       # 2 * u = u + u
    asm.fmla_2d(30, 6, 1)      # p
    # ln(x) = (2*u)*p + e_adj * ln2
    asm.fmul_2d(1, 7, 30)
    asm.fmla_2d(1, 4, 25)


def emit_check_f64_finite_reg(asm: Arm64Asm, x_bits: int, x_tmp: int, fail_lbl: str) -> None:
    """Jump to fail_lbl if 64-bit IEEE-754 bit pattern in x_bits is NaN or ±Inf (exp == 0x7FF)."""
    asm.mov_imm64(x_tmp, 0x7FF0000000000000)
    asm.and_reg(x_bits, x_bits, x_tmp)
    asm.cmp(x_bits, x_tmp)
    asm.b_cond("eq", fail_lbl)


def emit_zero_mem_subroutine(asm: Arm64Asm) -> None:
    """_zero_mem(x0=ptr, x1=n_bytes) — 64-byte NEON zeroing loop + 8-byte tail."""
    asm.label("_zero_mem")
    asm.eor_v16b(0, 0, 0)
    asm.label("_zm_loop64")
    asm.cmp_imm(1, 64)
    asm.b_cond("lo", "_zm_tail8")
    asm.stp_q_post(0, 0, 0, 32)
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 64)
    asm.b("_zm_loop64")
    asm.label("_zm_tail8")
    asm.cmp_imm(1, 8)
    asm.b_cond("lo", "_zm_done")
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 8)
    asm.b("_zm_tail8")
    asm.label("_zm_done")
    asm.ret()


def emit_invert_5x5_subroutine(asm: Arm64Asm) -> None:
    """_invert_5x5(): inverts [x20+OFF_XTX] (5x5) into [x20+OFF_XTX_INV]. Exits 3 if singular."""
    asm.label("_invert_5x5")
    asm.stp_pre(FP, LR, SP, -16)

    # Copy A into M[5][10] at x20 + OFF_MGJ and set identity on right half
    asm.add_imm(9, 20, OFF_XTX)
    asm.add_imm(10, 20, OFF_MGJ)
    asm.ldr_d_lit(3, "k_one_f64")
    asm.eor_v16b(4, 4, 4)  # d4 = 0.0

    asm.movz(0, 0)  # row i = 0..4
    asm.label("_inv_cp_i")
    asm.movz(1, 0)  # col j = 0..4
    asm.label("_inv_cp_j")
    # idxA = i*5 + j
    asm.movz(2, 5)
    asm.madd(3, 0, 2, 1)
    asm.ldr_d_reg_lsl3(0, 9, 3)
    # idxM = i*10 + j
    asm.movz(2, 10)
    asm.madd(4, 0, 2, 1)
    asm.str_d_reg_lsl3(0, 10, 4)
    # right half M[i][5+j] = (i == j) ? 1.0 : 0.0
    asm.add_imm(4, 4, 5)
    asm.cmp(0, 1)
    asm.fcsel_d(1, 3, 4, "eq")
    asm.str_d_reg_lsl3(1, 10, 4)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_inv_cp_j")
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_inv_cp_i")

    # Gauss-Jordan elimination over col = 0..4
    asm.ldr_d_lit(5, "k_piv_eps")
    asm.movz(0, 0)  # x0 = col
    asm.label("_inv_col")
    # Find pivot row piv (x1) with max |M[r][col]| for r in col..4
    asm.mov(1, 0)  # piv = col
    asm.movz(2, 10)
    asm.madd(3, 0, 2, 0)
    asm.ldr_d_reg_lsl3(0, 10, 3)
    asm.fabs_d(0, 0)  # d0 = best
    asm.add_imm(4, 0, 1)  # r = col + 1
    asm.label("_inv_piv_r")
    asm.cmp_imm(4, 5)
    asm.b_cond("hs", "_inv_piv_done")
    asm.madd(3, 4, 2, 0)
    asm.ldr_d_reg_lsl3(1, 10, 3)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", "_inv_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(1, 4)
    asm.label("_inv_piv_next")
    asm.add_imm(4, 4, 1)
    asm.b("_inv_piv_r")

    asm.label("_inv_piv_done")
    # Reject if best <= 1e-12 or non-finite
    asm.fmov_x_d(6, 0)
    emit_check_f64_finite_reg(asm, 6, 7, "_inv_sing")
    asm.fcmp_d(0, 5)
    asm.b_cond("gt", "_inv_piv_ok")
    asm.label("_inv_sing")
    emit_exit(asm, 3)

    asm.label("_inv_piv_ok")
    # Swap rows col and piv if piv != col
    asm.cmp(1, 0)
    asm.b_cond("eq", "_inv_no_swap")
    asm.movz(2, 10)
    asm.mul(3, 0, 2)  # col*10
    asm.mul(4, 1, 2)  # piv*10
    asm.movz(5, 0)
    asm.label("_inv_sw_j")
    asm.add(6, 3, 5)
    asm.add(7, 4, 5)
    asm.ldr_d_reg_lsl3(0, 10, 6)
    asm.ldr_d_reg_lsl3(1, 10, 7)
    asm.str_d_reg_lsl3(1, 10, 6)
    asm.str_d_reg_lsl3(0, 10, 7)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 10)
    asm.b_cond("lo", "_inv_sw_j")

    asm.label("_inv_no_swap")
    # Scale pivot row by diag = 1.0 / M[col][col]
    asm.movz(2, 10)
    asm.mul(3, 0, 2)       # col*10
    asm.add(4, 3, 0)       # col*10 + col
    asm.ldr_d_reg_lsl3(0, 10, 4)
    asm.ldr_d_lit(1, "k_one_f64")
    asm.fdiv_d(0, 1, 0)    # d0 = diag
    asm.movz(5, 0)
    asm.label("_inv_sc_j")
    asm.add(6, 3, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 10, 6)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 10)
    asm.b_cond("lo", "_inv_sc_j")

    # Eliminate all other rows r != col
    asm.movz(4, 0)  # r = 0..4
    asm.label("_inv_el_r")
    asm.cmp(4, 0)
    asm.b_cond("eq", "_inv_el_r_next")
    asm.movz(2, 10)
    asm.mul(6, 4, 2)       # r*10
    asm.add(7, 6, 0)       # r*10 + col
    asm.ldr_d_reg_lsl3(0, 10, 7)  # d0 = f = M[r][col]
    asm.movz(5, 0)
    asm.label("_inv_el_j")
    asm.add(7, 6, 5)       # r*10 + j
    asm.add(8, 3, 5)       # col*10 + j
    asm.ldr_d_reg_lsl3(1, 10, 7)
    asm.ldr_d_reg_lsl3(2, 10, 8)
    asm.fmsub_d(1, 0, 2, 1)  # d1 = d1 - d0 * d2
    asm.str_d_reg_lsl3(1, 10, 7)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 10)
    asm.b_cond("lo", "_inv_el_j")
    asm.label("_inv_el_r_next")
    asm.add_imm(4, 4, 1)
    asm.cmp_imm(4, 5)
    asm.b_cond("lo", "_inv_el_r")

    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_inv_col")

    # Copy right half M[i][5+j] into [x20 + OFF_XTX_INV] and check finiteness
    asm.add_imm(9, 20, OFF_XTX_INV)
    asm.movz(0, 0)
    asm.label("_inv_out_i")
    asm.movz(1, 0)
    asm.label("_inv_out_j")
    asm.movz(2, 10)
    asm.madd(3, 0, 2, 1)
    asm.add_imm(3, 3, 5)
    asm.ldr_d_reg_lsl3(0, 10, 3)
    asm.fmov_x_d(6, 0)
    emit_check_f64_finite_reg(asm, 6, 7, "_inv_sing")
    asm.movz(2, 5)
    asm.madd(4, 0, 2, 1)
    asm.str_d_reg_lsl3(0, 9, 4)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_inv_out_j")
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_inv_out_i")

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_model1_subroutine(asm: Arm64Asm) -> None:
    """_solve_m1(x0=Xty_ptr, x1=h_all_ptr, x2=out_beta_base_ptr).

    Writes beta[5] (+0), se[5] (+40), t[5] (+80), V[25] (+120),
    contrasts[4] (+320), cse[4] (+352), ct[4] (+384).
    """
    asm.label("_solve_m1")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(21, 0)  # Xty
    asm.mov(22, 1)  # h_all
    asm.mov(23, 2)  # out_beta_base

    # 1. beta = XtX_inv * Xty
    asm.add_imm(9, 20, OFF_XTX_INV)
    asm.movz(0, 0)  # j = 0..4
    asm.label("_m1_b_j")
    asm.eor_v16b(0, 0, 0)
    asm.movz(1, 0)  # k = 0..4
    asm.movz(2, 5)
    asm.mul(3, 0, 2)
    asm.label("_m1_b_k")
    asm.add(4, 3, 1)
    asm.ldr_d_reg_lsl3(1, 9, 4)
    asm.ldr_d_reg_lsl3(2, 21, 1)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_m1_b_k")
    asm.str_d_reg_lsl3(0, 23, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_m1_b_j")

    # 2. Zero meat[25] at x20 + OFF_MEAT
    asm.add_imm(0, 20, OFF_MEAT)
    asm.movz(1, 200)
    asm.bl("_zero_mem")

    # 3. Accumulate meat += sc_i * sc_i^T over i = 0..G-1
    asm.ldr(24, 20, S_G)
    asm.ldr(11, 20, S_G_ALL)
    asm.adr(12, "k_sym5_idx")
    asm.add_imm(13, 20, OFF_SC5)
    asm.add_imm(14, 20, OFF_MEAT)
    asm.movz(0, 0)  # i = 0..G-1
    asm.label("_m1_meat_i")
    # Gi = G_all + i*15*8, hi = h_all + i*5*8
    asm.movz(1, 120)
    asm.madd(15, 0, 1, 11)  # Gi
    asm.movz(1, 40)
    asm.madd(16, 0, 1, 22)  # hi

    # sc[j] = hi[j] - sum_k Gi[sym(j,k)] * beta[k]
    asm.movz(2, 0)  # j
    asm.label("_m1_sc_j")
    asm.ldr_d_reg_lsl3(0, 16, 2)  # d0 = hi[j]
    asm.movz(3, 5)
    asm.mul(4, 2, 3)  # j*5
    asm.movz(5, 0)  # k
    asm.label("_m1_sc_k")
    asm.add(6, 4, 5)
    asm.ldrb_reg(7, 12, 6)       # sym5_idx[j*5+k]
    asm.ldr_d_reg_lsl3(1, 15, 7) # Gi[...]
    asm.ldr_d_reg_lsl3(2, 23, 5) # beta[k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 5)
    asm.b_cond("lo", "_m1_sc_k")
    asm.str_d_reg_lsl3(0, 13, 2)
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 5)
    asm.b_cond("lo", "_m1_sc_j")

    # meat[j*5+k] += sc[j] * sc[k]
    asm.movz(2, 0)
    asm.label("_m1_m_j")
    asm.ldr_d_reg_lsl3(0, 13, 2)
    asm.movz(3, 5)
    asm.mul(4, 2, 3)
    asm.movz(5, 0)
    asm.label("_m1_m_k")
    asm.add(6, 4, 5)
    asm.ldr_d_reg_lsl3(1, 13, 5)
    asm.ldr_d_reg_lsl3(2, 14, 6)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 14, 6)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 5)
    asm.b_cond("lo", "_m1_m_k")
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 5)
    asm.b_cond("lo", "_m1_m_j")

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 24)
    asm.b_cond("lo", "_m1_meat_i")

    # 4. tmp25 = XtX_inv * meat
    asm.add_imm(9, 20, OFF_XTX_INV)
    asm.add_imm(14, 20, OFF_MEAT)
    asm.add_imm(15, 20, OFF_TMP25)
    asm.movz(0, 0)
    asm.label("_m1_t_j")
    asm.movz(1, 0)
    asm.label("_m1_t_k")
    asm.eor_v16b(0, 0, 0)
    asm.movz(2, 0)  # l
    asm.movz(3, 5)
    asm.mul(4, 0, 3)  # j*5
    asm.label("_m1_t_l")
    asm.add(5, 4, 2)  # j*5+l
    asm.madd(6, 2, 3, 1)  # l*5+k
    asm.ldr_d_reg_lsl3(1, 9, 5)
    asm.ldr_d_reg_lsl3(2, 14, 6)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 5)
    asm.b_cond("lo", "_m1_t_l")
    asm.add(5, 4, 1)
    asm.str_d_reg_lsl3(0, 15, 5)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_m1_t_k")
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_m1_t_j")

    # 5. V = dof_m1 * tmp25 * XtX_inv -> store at out_beta_base + 120
    asm.ldr_d(5, 20, S_DOF_M1)
    asm.add_imm(16, 23, 120)  # V_ptr
    asm.movz(0, 0)
    asm.label("_m1_v_j")
    asm.movz(1, 0)
    asm.label("_m1_v_k")
    asm.eor_v16b(0, 0, 0)
    asm.movz(2, 0)
    asm.movz(3, 5)
    asm.mul(4, 0, 3)
    asm.label("_m1_v_l")
    asm.add(5, 4, 2)
    asm.madd(6, 2, 3, 1)
    asm.ldr_d_reg_lsl3(1, 15, 5)
    asm.ldr_d_reg_lsl3(2, 9, 6)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 5)
    asm.b_cond("lo", "_m1_v_l")
    asm.fmul_d(0, 0, 5)
    asm.add(5, 4, 1)
    asm.str_d_reg_lsl3(0, 16, 5)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_m1_v_k")
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_m1_v_j")

    # 6. se[j] = sqrt(V[j*5+j]) (+40), t[j] = beta[j]/se[j] (+80)
    asm.add_imm(11, 23, 40)
    asm.add_imm(12, 23, 80)
    asm.movz(0, 0)
    asm.label("_m1_se_j")
    asm.movz(1, 6)
    asm.mul(2, 0, 1)  # j*6 = j*5+j
    asm.ldr_d_reg_lsl3(0, 16, 2)
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 11, 0)
    asm.ldr_d_reg_lsl3(1, 23, 0)
    asm.fdiv_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 12, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_m1_se_j")

    # 7. Contrasts m = 0..3 -> c (+320), cse (+352), ct (+384)
    asm.adr(9, "k_contrasts")
    asm.add_imm(11, 23, 320)
    asm.add_imm(12, 23, 352)
    asm.add_imm(13, 23, 384)
    asm.movz(0, 0)  # m = 0..3
    asm.label("_m1_c_m")
    asm.movz(1, 40)
    asm.madd(14, 0, 1, 9)  # c_vec = k_contrasts + m*40
    asm.eor_v16b(0, 0, 0)  # est
    asm.eor_v16b(1, 1, 1)  # var
    asm.movz(2, 0)  # j = 0..4
    asm.label("_m1_c_j")
    asm.ldr_d_reg_lsl3(2, 14, 2)  # cj
    asm.ldr_d_reg_lsl3(3, 23, 2)  # betaj
    asm.fmadd_d(0, 2, 3, 0)
    asm.movz(3, 5)
    asm.mul(4, 2, 3)  # j*5
    asm.movz(5, 0)  # k = 0..4
    asm.label("_m1_c_k")
    asm.add(6, 4, 5)
    asm.ldr_d_reg_lsl3(3, 16, 6)  # V[j,k]
    asm.ldr_d_reg_lsl3(4, 14, 5)  # ck
    asm.fmul_d(3, 3, 4)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(5, 5, 1)
    asm.cmp_imm(5, 5)
    asm.b_cond("lo", "_m1_c_k")
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 5)
    asm.b_cond("lo", "_m1_c_j")
    asm.fsqrt_d(1, 1)
    asm.fdiv_d(2, 0, 1)
    asm.str_d_reg_lsl3(0, 11, 0)
    asm.str_d_reg_lsl3(1, 12, 0)
    asm.str_d_reg_lsl3(2, 13, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 4)
    asm.b_cond("lo", "_m1_c_m")

    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_stage1_pass1(asm: Arm64Asm) -> None:
    """Emit Stage 1: Z_t, counts, S_i/R_t for regressors, and NEON .2d Pass 1 over N kWh."""
    # 1a. Build Z_t[6][T_s]
    asm.ldr(19, 20, S_T)
    asm.ldr(21, 20, S_T_S)
    asm.lsl_imm(22, 21, 3)        # T_s * 8 (row stride in bytes)
    asm.ldr(9, 20, S_T_CODE)
    asm.ldr(10, 20, S_T_DLNP)
    asm.ldr(11, 20, S_Z_T)
    asm.ldr_d_lit(1, "k_one_f64")
    asm.eor_v16b(2, 2, 2)

    asm.movz(0, 0)  # t = 0..T-1
    asm.label("_s1_zt")
    asm.ldrb_reg(1, 9, 0)  # tc = t_code[t]
    asm.lsl_imm(2, 0, 3)   # t * 8
    asm.add(3, 11, 2)      # &Z_t[0][t]
    for col, code in ((0, 2), (1, 1), (2, 3), (3, 4), (4, 5)):
        asm.cmp_imm(1, code)
        asm.fcsel_d(0, 1, 2, "eq")
        asm.str_d(0, 3, 0)
        asm.add(3, 3, 22)
    asm.ldr_d_reg_lsl3(0, 10, 0)
    asm.str_d(0, 3, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_zt")

    # 1b. Counts n_i, diff_cnt, diff_tou from runs[R]
    asm.ldr(19, 20, S_R)
    asm.ldr(9, 20, S_RUNS)
    asm.ldr(10, 20, S_IS_TOU)
    asm.ldr(11, 20, S_N_I)
    asm.ldr(12, 20, S_DIFF_CNT)
    asm.ldr(13, 20, S_DIFF_TOU)
    asm.movz(0, 0)
    asm.label("_s1_cnt_r")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 9, 1)       # &runs[r]
    asm.ldr_w(3, 2, 0)     # hh
    asm.ldrh(4, 2, 4)      # ts
    asm.ldrh(5, 2, 6)      # tl
    asm.add(6, 4, 5)       # te = ts + tl
    # n_i[hh] += (double)tl
    asm.ucvtf_d_x(0, 5)
    asm.ldr_d_reg_lsl3(1, 11, 3)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 3)
    # diff_cnt[ts]++, diff_cnt[te]--
    asm.ldr_reg_lsl3(7, 12, 4)
    asm.add_imm(7, 7, 1)
    asm.str_reg_lsl3(7, 12, 4)
    asm.ldr_reg_lsl3(7, 12, 6)
    asm.sub_imm(7, 7, 1)
    asm.str_reg_lsl3(7, 12, 6)
    # if is_tou[hh]: diff_tou[ts]++, diff_tou[te]--
    asm.ldrb_reg(7, 10, 3)
    asm.cbz(7, "_s1_cnt_next")
    asm.ldr_reg_lsl3(7, 13, 4)
    asm.add_imm(7, 7, 1)
    asm.str_reg_lsl3(7, 13, 4)
    asm.ldr_reg_lsl3(7, 13, 6)
    asm.sub_imm(7, 7, 1)
    asm.str_reg_lsl3(7, 13, 6)
    asm.label("_s1_cnt_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_cnt_r")

    # 1c. Prefix sums for m_t, inv_m, T_active, R_t[:, 2..7]
    asm.ldr(19, 20, S_T)
    asm.ldr(21, 20, S_T_S)
    asm.lsl_imm(22, 21, 3)  # T_s * 8
    asm.ldr(10, 20, S_M_T)
    asm.ldr(11, 20, S_INV_M)
    asm.ldr(14, 20, S_R_T)
    asm.ldr(15, 20, S_Z_T)
    asm.ldr_d_lit(3, "k_one_f64")
    asm.movz(1, 0)  # acc_cnt
    asm.movz(2, 0)  # acc_tou
    asm.movz(3, 0)  # T_active
    asm.movz(0, 0)  # t = 0..T-1
    asm.label("_s1_mt")
    asm.ldr_reg_lsl3(4, 12, 0)
    asm.add(1, 1, 4)
    asm.ldr_reg_lsl3(4, 13, 0)
    asm.add(2, 2, 4)
    asm.scvtf_d_x(0, 1)  # m_t[t]
    asm.str_d_reg_lsl3(0, 10, 0)
    asm.cbz(1, "_s1_mt_zero")
    asm.fdiv_d(1, 3, 0)
    asm.str_d_reg_lsl3(1, 11, 0)
    asm.add_imm(3, 3, 1)
    asm.label("_s1_mt_zero")
    asm.scvtf_d_x(2, 2)  # mt_tou
    asm.lsl_imm(5, 0, 6)  # t * 64
    asm.add(6, 14, 5)     # &R_t[t][0]
    asm.lsl_imm(7, 0, 3)  # t * 8
    asm.add(8, 15, 7)     # &Z_t[0][t]
    for k in range(6):
        asm.ldr_d(4, 8, 0)
        asm.fmul_d(4, 4, 2)
        asm.str_d(4, 6, 16 + k * 8)
        asm.add(8, 8, 22)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_mt")
    asm.str(3, 20, S_T_ACTIVE)

    # inv_n[i] = 1.0 / n_i[i]
    asm.ldr(19, 20, S_G)
    asm.ldr(10, 20, S_N_I)
    asm.ldr(11, 20, S_INV_N)
    asm.movz(0, 0)
    asm.label("_s1_invn")
    asm.ldr_d_reg_lsl3(0, 10, 0)
    asm.fdiv_d(0, 3, 0)
    asm.str_d_reg_lsl3(0, 11, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_invn")

    # 1d. Prefix sum of Z_t into Pb[0..T][2..7] and O(R) S_i[:, 2..7]
    asm.ldr(19, 20, S_T)
    asm.ldr(14, 20, S_PB)
    asm.ldr(15, 20, S_Z_T)
    asm.movz(0, 0)
    asm.label("_s1_pz")
    asm.lsl_imm(5, 0, 6)
    asm.add(6, 14, 5)     # Pb[t]
    asm.add_imm(7, 6, 64) # Pb[t+1]
    asm.lsl_imm(8, 0, 3)
    asm.add(8, 15, 8)     # Z_t[0][t]
    for k in range(6):
        asm.ldr_d(0, 6, 16 + k * 8)
        asm.ldr_d(1, 8, 0)
        asm.fadd_d(0, 0, 1)
        asm.str_d(0, 7, 16 + k * 8)
        asm.add(8, 8, 22)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_pz")

    asm.ldr(19, 20, S_R)
    asm.ldr(9, 20, S_RUNS)
    asm.ldr(10, 20, S_IS_TOU)
    asm.ldr(11, 20, S_S_I)
    asm.movz(0, 0)
    asm.label("_s1_si_x")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 9, 1)
    asm.ldr_w(3, 2, 0)   # hh
    asm.ldrb_reg(4, 10, 3)
    asm.cbz(4, "_s1_si_x_next")
    asm.ldrh(4, 2, 4)    # ts
    asm.ldrh(5, 2, 6)    # tl
    asm.add(6, 4, 5)     # te
    asm.lsl_imm(3, 3, 6)
    asm.add(3, 11, 3)    # &S_i[hh][0]
    asm.lsl_imm(4, 4, 6)
    asm.add(4, 14, 4)    # &Pb[ts][0]
    asm.lsl_imm(6, 6, 6)
    asm.add(6, 14, 6)    # &Pb[te][0]
    for k in range(0, 6, 2):
        off = 16 + k * 8
        asm.ldr_q(0, 6, off)
        asm.ldr_q(1, 4, off)
        asm.fsub_2d(0, 0, 1)
        asm.ldr_q(2, 3, off)
        asm.fadd_2d(2, 2, 0)
        asm.str_q(2, 3, off)
    asm.label("_s1_si_x_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_si_x")

    # 1e. NEON .2d Streaming Pass 1 over all R runs (4-wide dual-interleaved LDP/STP hot loop)
    emit_load_log_constants(asm)  # v8..v27 permanently resident!
    asm.ldr(19, 20, S_R)          # R
    asm.ldr(21, 20, S_RUNS)       # runs
    asm.ldr(22, 20, S_KWH)        # kwh
    asm.ldr(23, 20, S_Y_LOG)      # y_log
    asm.ldr(24, 20, S_R_YLOG)     # R_y_log
    asm.ldr(25, 20, S_R_YKWH)     # R_y_kwh
    asm.ldr(27, 20, S_S_I)        # S_i
    asm.movz(28, 0)               # zero_cnt

    asm.movz(0, 0)  # r = 0..R-1
    asm.label("_p1_run")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 21, 1)       # &runs[r]
    asm.ldr_w(3, 2, 0)      # hh
    asm.ldrh(4, 2, 4)       # ts
    asm.ldrh(5, 2, 6)       # tl
    asm.ldr(6, 2, 8)        # obs_offset

    asm.lsl_imm(7, 6, 3)
    asm.add(8, 22, 7)       # kp = kwh + obs_offset
    asm.add(9, 23, 7)       # yp = y_log + obs_offset
    asm.lsl_imm(7, 4, 3)
    asm.add(10, 24, 7)      # ryl = R_y_log + ts
    asm.add(11, 25, 7)      # ryk = R_y_kwh + ts

    asm.eor_v16b(28, 28, 28)  # acc_log
    asm.eor_v16b(29, 29, 29)  # acc_kwh

    # 4-wide paired LDP/STP vector loop (2 interleaved subnormal-safe Estrin logs!)
    asm.label("_p1_vec4")
    asm.cmp_imm(5, 4)
    asm.b_cond("lo", "_p1_vec2")
    asm.ldp_q_post(0, 1, 8, 32)  # v0 = kwh_A, v1 = kwh_B

    # Validate finite & >= 0 across ALL 4 lanes with 1 combined branch!
    asm.and_v16b(2, 0, 16)
    asm.cmeq_2d(2, 2, 16)
    asm.fcmge_2d(3, 0, 27)
    asm.bic_v16b(3, 3, 2)
    asm.and_v16b(4, 1, 16)
    asm.cmeq_2d(4, 4, 16)
    asm.fcmge_2d(5, 1, 27)
    asm.bic_v16b(5, 5, 4)
    asm.and_v16b(3, 3, 5)
    asm.fmov_x_d(13, 3)
    asm.umov_x_d1(14, 3)
    asm.and_reg(13, 13, 14)
    asm.cmn_imm(13, 1)
    asm.b_cond("eq", "_p1_v4ok")
    emit_exit(asm, 7)
    asm.label("_p1_v4ok")

    # Count exact zeros across all 4 lanes (fcmeq yields 0 or -1 -> sum negated)
    asm.fcmeq_2d(2, 0, 27)
    asm.fcmeq_2d(4, 1, 27)
    asm.add_2d(2, 2, 4)
    asm.fmov_x_d(13, 2)
    asm.umov_x_d1(14, 2)
    asm.add(13, 13, 14)
    asm.sub(28, 28, 13)

    # Fold kwh_A & kwh_B into acc_kwh and R_y_kwh[t..t+3] now (freeing v0, v1!)
    asm.fadd_2d(29, 29, 0)
    asm.fadd_2d(29, 29, 1)
    asm.ldp_q(2, 3, 11, 0)
    asm.fadd_2d(2, 2, 0)
    asm.fadd_2d(3, 3, 1)
    asm.stp_q_post(2, 3, 11, 32)

    # x_A = kwh_A + c, x_B = kwh_B + c
    asm.fadd_2d(0, 0, 26)
    asm.fadd_2d(1, 1, 26)

    # Branchless 2^54 subnormal scaling for A & B
    asm.and_v16b(2, 0, 16)
    asm.cmeq_2d(2, 2, 27)      # v2 = is_sub_A
    asm.fmul_2d(4, 0, 24)
    asm.orr_v16b(6, 2, 2)
    asm.bsl_16b(6, 4, 0)       # v6 = xA_norm
    asm.and_v16b(3, 1, 16)
    asm.cmeq_2d(3, 3, 27)      # v3 = is_sub_B
    asm.fmul_2d(5, 1, 24)
    asm.orr_v16b(7, 3, 3)
    asm.bsl_16b(7, 5, 1)       # v7 = xB_norm

    # Extract eA, eB, mA, mB
    asm.ushr_2d_imm(0, 6, 52)
    asm.sub_2d(0, 0, 19)
    asm.and_v16b(2, 2, 20)
    asm.sub_2d(0, 0, 2)        # v0 = eA
    asm.ushr_2d_imm(1, 7, 52)
    asm.sub_2d(1, 1, 19)
    asm.and_v16b(3, 3, 20)
    asm.sub_2d(1, 1, 3)        # v1 = eB
    asm.and_v16b(6, 6, 17)
    asm.orr_v16b(6, 6, 18)     # v6 = mA
    asm.and_v16b(7, 7, 17)
    asm.orr_v16b(7, 7, 18)     # v7 = mB

    # m > sqrt2 adjustment for A & B
    asm.fcmgt_2d(2, 6, 21)
    asm.fmul_2d(4, 6, 22)
    asm.sub_2d(0, 0, 2)        # v0 = eA_adj
    asm.bsl_16b(2, 4, 6)       # v2 = mA_adj
    asm.fcmgt_2d(3, 7, 21)
    asm.fmul_2d(5, 7, 22)
    asm.sub_2d(1, 1, 3)        # v1 = eB_adj
    asm.bsl_16b(3, 5, 7)       # v3 = mB_adj

    # Back-to-back parallel fdiv_2d + overlapped scvtf_2d!
    asm.fsub_2d(4, 2, 23)
    asm.fadd_2d(6, 2, 23)
    asm.fsub_2d(5, 3, 23)
    asm.fadd_2d(7, 3, 23)
    asm.fdiv_2d(2, 4, 6)       # v2 = uA
    asm.fdiv_2d(3, 5, 7)       # v3 = uB
    asm.scvtf_2d(0, 0)         # v0 = (double)eA_adj
    asm.scvtf_2d(1, 1)         # v1 = (double)eB_adj

    # Estrin A (v2=uA, v0=eA_f -> v2=ln(xA))
    asm.fmul_2d(4, 2, 2)
    asm.fmul_2d(5, 4, 4)
    asm.orr_v16b(30, 23, 23)
    asm.orr_v16b(31, 14, 14)
    asm.orr_v16b(6, 12, 12)
    asm.orr_v16b(7, 10, 10)
    asm.fmla_2d(30, 15, 4)
    asm.fmla_2d(31, 13, 4)
    asm.fmla_2d(6, 11, 4)
    asm.fmla_2d(7, 9, 4)
    asm.fmul_2d(4, 5, 5)
    asm.fmla_2d(30, 31, 5)
    asm.fmla_2d(6, 7, 5)
    asm.fmla_2d(6, 8, 4)
    asm.fadd_2d(7, 2, 2)
    asm.fmla_2d(30, 6, 4)
    asm.fmul_2d(2, 7, 30)
    asm.fmla_2d(2, 0, 25)      # v2 = ln(xA)

    # Estrin B (v3=uB, v1=eB_f -> v3=ln(xB))
    asm.fmul_2d(4, 3, 3)
    asm.fmul_2d(5, 4, 4)
    asm.orr_v16b(30, 23, 23)
    asm.orr_v16b(31, 14, 14)
    asm.orr_v16b(6, 12, 12)
    asm.orr_v16b(7, 10, 10)
    asm.fmla_2d(30, 15, 4)
    asm.fmla_2d(31, 13, 4)
    asm.fmla_2d(6, 11, 4)
    asm.fmla_2d(7, 9, 4)
    asm.fmul_2d(4, 5, 5)
    asm.fmla_2d(30, 31, 5)
    asm.fmla_2d(6, 7, 5)
    asm.fmla_2d(6, 8, 4)
    asm.fadd_2d(7, 3, 3)
    asm.fmla_2d(30, 6, 4)
    asm.fmul_2d(3, 7, 30)
    asm.fmla_2d(3, 1, 25)      # v3 = ln(xB)

    # Store y_log[k..k+3], update acc_log & R_y_log[t..t+3]
    asm.stp_q_post(2, 3, 9, 32)
    asm.fadd_2d(28, 28, 2)
    asm.fadd_2d(28, 28, 3)
    asm.ldp_q(4, 5, 10, 0)
    asm.fadd_2d(4, 4, 2)
    asm.fadd_2d(5, 5, 3)
    asm.stp_q_post(4, 5, 10, 32)

    asm.sub_imm(5, 5, 4)
    asm.b("_p1_vec4")

    # 2-wide vector tail (0 or 1 pair)
    asm.label("_p1_vec2")
    asm.cmp_imm(5, 2)
    asm.b_cond("lo", "_p1_tail")
    asm.ldr_q_post(0, 8, 16)
    asm.and_v16b(1, 0, 16)
    asm.cmeq_2d(1, 1, 16)
    asm.fcmge_2d(2, 0, 27)
    asm.bic_v16b(2, 2, 1)
    asm.fmov_x_d(13, 2)
    asm.umov_x_d1(14, 2)
    asm.and_reg(13, 13, 14)
    asm.cmn_imm(13, 1)
    asm.b_cond("eq", "_p1_vok")
    emit_exit(asm, 7)
    asm.label("_p1_vok")

    asm.fcmeq_2d(1, 0, 27)
    asm.fmov_x_d(13, 1)
    asm.umov_x_d1(14, 1)
    asm.lsr_imm(13, 13, 63)
    asm.lsr_imm(14, 14, 63)
    asm.add(28, 28, 13)
    asm.add(28, 28, 14)

    emit_neon_log_v1_from_v0(asm)
    asm.str_q_post(1, 9, 16)
    asm.fadd_2d(28, 28, 1)
    asm.fadd_2d(29, 29, 0)
    asm.ldr_q(2, 10, 0)
    asm.fadd_2d(2, 2, 1)
    asm.str_q_post(2, 10, 16)
    asm.ldr_q(2, 11, 0)
    asm.fadd_2d(2, 2, 0)
    asm.str_q_post(2, 11, 16)
    asm.sub_imm(5, 5, 2)

    # Horizontal fold BEFORE scalar tail so scalar fadd_d never clobbers lane 1!
    asm.label("_p1_tail")
    asm.faddp_d(28, 28)
    asm.faddp_d(29, 29)
    asm.cbz(5, "_p1_run_fold")
    asm.ldr_d(0, 8, 0)
    asm.dup_2d_elem0(0, 0)
    asm.and_v16b(1, 0, 16)
    asm.cmeq_2d(1, 1, 16)
    asm.fcmge_2d(2, 0, 27)
    asm.bic_v16b(2, 2, 1)
    asm.fmov_x_d(13, 2)
    asm.cmn_imm(13, 1)
    asm.b_cond("eq", "_p1_tok")
    emit_exit(asm, 7)
    asm.label("_p1_tok")
    asm.fcmeq_2d(1, 0, 27)
    asm.fmov_x_d(13, 1)
    asm.lsr_imm(13, 13, 63)
    asm.add(28, 28, 13)
    emit_neon_log_v1_from_v0(asm)
    asm.str_d(1, 9, 0)
    asm.fadd_d(28, 28, 1)
    asm.fadd_d(29, 29, 0)
    asm.ldr_d(2, 10, 0)
    asm.fadd_d(2, 2, 1)
    asm.str_d(2, 10, 0)
    asm.ldr_d(2, 11, 0)
    asm.fadd_d(2, 2, 0)
    asm.str_d(2, 11, 0)

    # Fold run accumulators into S_i[hh][0..1] and global totals
    asm.label("_p1_run_fold")
    asm.lsl_imm(7, 3, 6)
    asm.add(7, 27, 7)     # &S_i[hh][0]
    asm.ldr_d(0, 7, 0)
    asm.ldr_d(1, 7, 8)
    asm.fadd_d(0, 0, 28)
    asm.fadd_d(1, 1, 29)
    asm.str_d(0, 7, 0)
    asm.str_d(1, 7, 8)
    asm.ldr_d(0, 20, S_TOT_YLOG)
    asm.ldr_d(1, 20, S_TOT_KWH)
    asm.fadd_d(0, 0, 28)
    asm.fadd_d(1, 1, 29)
    asm.str_d(0, 20, S_TOT_YLOG)
    asm.str_d(1, 20, S_TOT_KWH)

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_p1_run")

    asm.str(28, 20, S_ZERO_CNT)

    # Copy R_y_log & R_y_kwh into R_t[t][0..1] and accumulate O(T) sum_kwh_hod & cnt_hod!
    asm.ldr(19, 20, S_T)
    asm.ldr(14, 20, S_R_T)
    asm.ldr(15, 20, S_T_HOD)
    asm.ldr(16, 20, S_M_T)
    asm.add_imm(17, 20, OFF_SUM_HOD)
    asm.add_imm(26, 20, OFF_CNT_HOD)
    asm.movz(0, 0)
    asm.label("_p1_rt_cp")
    asm.ldr_d_reg_lsl3(0, 24, 0)
    asm.ldr_d_reg_lsl3(1, 25, 0)
    asm.lsl_imm(1, 0, 6)
    asm.add(2, 14, 1)
    asm.str_d(0, 2, 0)
    asm.str_d(1, 2, 8)
    asm.ldrb_reg(3, 15, 0)     # h = t_hod[t]
    asm.ldr_d_reg_lsl3(2, 17, 3)
    asm.fadd_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 17, 3)
    asm.ldr_d_reg_lsl3(3, 16, 0)  # m_t[t]
    asm.fcvtzs_x_d(4, 3)
    asm.ldr_reg_lsl3(5, 26, 3)
    asm.add(5, 5, 4)
    asm.str_reg_lsl3(5, 26, 3)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_p1_rt_cp")


def emit_stage2_run_map_and_gram(asm: Arm64Asm) -> None:
    """Emit Stage 2: 4x NEON .2d Run-MAP (C=8 columns) + Q_g + exact O(T+R) P_QQ Gram G_all."""
    asm.ldr(19, 20, S_MAX_MAP)
    asm.ldr(21, 20, S_R)
    asm.ldr(22, 20, S_T)
    asm.ldr(23, 20, S_G)
    asm.ldr(24, 20, S_RUNS)
    asm.ldr(25, 20, S_A)
    asm.ldr(26, 20, S_DIFF_T)
    asm.ldr(27, 20, S_PB)

    asm.movz(28, 0)  # it = 0..max_map-1
    asm.label("_map_iter")

    # 2a. Zero diff_t[T+1][8]
    asm.mov(0, 26)
    asm.add_imm(1, 22, 1)
    asm.lsl_imm(1, 1, 6)  # (T+1)*64
    asm.bl("_zero_mem")

    # 2b. diff_t[ts] += a[hh], diff_t[te] -= a[hh] (4x NEON .2d)
    asm.movz(0, 0)
    asm.label("_map_diff_r")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 24, 1)
    asm.ldr_w(3, 2, 0)
    asm.ldrh(4, 2, 4)
    asm.ldrh(5, 2, 6)
    asm.add(6, 4, 5)
    asm.lsl_imm(3, 3, 6)
    asm.add(3, 25, 3)  # ah
    asm.lsl_imm(4, 4, 6)
    asm.add(4, 26, 4)  # ds
    asm.lsl_imm(6, 6, 6)
    asm.add(6, 26, 6)  # de
    for off in (0, 16, 32, 48):
        asm.ldr_q(0, 3, off)
        asm.ldr_q(1, 4, off)
        asm.fadd_2d(1, 1, 0)
        asm.str_q(1, 4, off)
        asm.ldr_q(2, 6, off)
        asm.fsub_2d(2, 2, 0)
        asm.str_q(2, 6, off)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lo", "_map_diff_r")

    # 2c. Prefix sum acc += diff_t[t], b[t] = inv_m[t]*(R_t[t]-acc), Pb[t+1] = Pb[t]+b[t] (paired LDP/STP)
    asm.ldr(9, 20, S_INV_M)
    asm.ldr(10, 20, S_R_T)
    asm.ldr(11, 20, S_B_FE)
    for r in (8, 9, 10, 11, 12, 13, 14, 15):
        asm.eor_v16b(r, r, r)  # acc0..3 in v8..v11, pb0..3 in v12..v15
    asm.stp_q(12, 13, 27, 0)
    asm.stp_q(14, 15, 27, 32)
    asm.mov(12, 26)  # dt ptr
    asm.mov(13, 10)  # rt ptr
    asm.mov(14, 11)  # bt ptr
    asm.add_imm(15, 27, 64)  # pn ptr = Pb[1]
    asm.movz(0, 0)
    asm.label("_map_bt")
    asm.ldr_d_reg_lsl3(7, 9, 0)
    asm.dup_2d_elem0(7, 7)  # vim
    asm.ldp_q_post(0, 1, 12, 32)
    asm.ldp_q_post(2, 3, 12, 32)
    asm.fadd_2d(8, 8, 0)
    asm.fadd_2d(9, 9, 1)
    asm.fadd_2d(10, 10, 2)
    asm.fadd_2d(11, 11, 3)
    asm.ldp_q_post(0, 1, 13, 32)
    asm.ldp_q_post(2, 3, 13, 32)
    asm.fsub_2d(0, 0, 8)
    asm.fsub_2d(1, 1, 9)
    asm.fsub_2d(2, 2, 10)
    asm.fsub_2d(3, 3, 11)
    asm.fmul_2d(0, 7, 0)
    asm.fmul_2d(1, 7, 1)
    asm.fmul_2d(2, 7, 2)
    asm.fmul_2d(3, 7, 3)
    asm.stp_q_post(0, 1, 14, 32)
    asm.stp_q_post(2, 3, 14, 32)
    asm.fadd_2d(12, 12, 0)
    asm.fadd_2d(13, 13, 1)
    asm.fadd_2d(14, 14, 2)
    asm.fadd_2d(15, 15, 3)
    asm.stp_q_post(12, 13, 15, 32)
    asm.stp_q_post(14, 15, 15, 32)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 22)
    asm.b_cond("lo", "_map_bt")

    # 2d. Zero A_b[G][8] and accumulate A_b[hh] += Pb[te] - Pb[ts]
    asm.ldr(12, 20, S_A_B)
    asm.mov(0, 12)
    asm.lsl_imm(1, 23, 6)
    asm.bl("_zero_mem")

    asm.movz(0, 0)
    asm.label("_map_ab_r")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 24, 1)
    asm.ldr_w(3, 2, 0)
    asm.ldrh(4, 2, 4)
    asm.ldrh(5, 2, 6)
    asm.add(6, 4, 5)
    asm.lsl_imm(3, 3, 6)
    asm.add(3, 12, 3)  # A_b[hh]
    asm.lsl_imm(4, 4, 6)
    asm.add(4, 27, 4)  # Pb[ts]
    asm.lsl_imm(6, 6, 6)
    asm.add(6, 27, 6)  # Pb[te]
    for off in (0, 16, 32, 48):
        asm.ldr_q(0, 6, off)
        asm.ldr_q(1, 4, off)
        asm.fsub_2d(0, 0, 1)
        asm.ldr_q(2, 3, off)
        asm.fadd_2d(2, 2, 0)
        asm.str_q(2, 3, off)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lo", "_map_ab_r")

    # 2e. shift = inv_n[0]*(S_i[0] - A_b[0]); update a[i] & track max_da
    asm.ldr(9, 20, S_INV_N)
    asm.ldr(10, 20, S_S_I)
    asm.ldr_d(7, 9, 0)
    asm.dup_2d_elem0(7, 7)
    for k in range(4):
        off = k * 16
        asm.ldr_q(0, 10, off)
        asm.ldr_q(1, 12, off)
        asm.fsub_2d(0, 0, 1)
        asm.fmul_2d(16 + k, 7, 0)  # v16..v19 = shift[0..7]

    asm.eor_v16b(20, 20, 20)  # v20 = max_da (2 lanes)
    asm.mov(13, 25)  # a ptr
    asm.mov(14, 10)  # S_i ptr
    asm.mov(15, 12)  # A_b ptr
    asm.movz(0, 0)
    asm.label("_map_ai")
    asm.ldr_d_reg_lsl3(7, 9, 0)
    asm.dup_2d_elem0(7, 7)
    for k in range(4):
        off = k * 16
        asm.ldr_q(0, 14, off)
        asm.ldr_q(1, 15, off)
        asm.fsub_2d(0, 0, 1)
        asm.fmul_2d(0, 7, 0)
        asm.fsub_2d(0, 0, 16 + k)  # nv
        asm.ldr_q(2, 13, off)      # old ai
        asm.fsub_2d(3, 0, 2)
        asm.fabs_2d(3, 3)
        asm.fmax_2d(20, 20, 3)
        asm.str_q(0, 13, off)
    asm.add_imm(13, 13, 64)
    asm.add_imm(14, 14, 64)
    asm.add_imm(15, 15, 64)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 23)
    asm.b_cond("lo", "_map_ai")

    asm.fmaxp_d(20, 20)
    asm.str_d(20, 20, S_MAP_MAXDA)

    asm.add_imm(28, 28, 1)
    asm.cmp(28, 19)
    asm.b_cond("lo", "_map_iter")

    # 2f. Add final iteration shift (v16..v19) to b[t] once where m_t[t] > 0
    asm.ldr(9, 20, S_M_T)
    asm.ldr(11, 20, S_B_FE)
    asm.movz(0, 0)
    asm.label("_map_sh_b")
    asm.ldr_d_reg_lsl3(0, 9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ls", "_map_sh_next")
    asm.ldp_q(1, 2, 11, 0)
    asm.ldp_q(3, 4, 11, 32)
    asm.fadd_2d(1, 1, 16)
    asm.fadd_2d(2, 2, 17)
    asm.fadd_2d(3, 3, 18)
    asm.fadd_2d(4, 4, 19)
    asm.stp_q(1, 2, 11, 0)
    asm.stp_q(3, 4, 11, 32)
    asm.label("_map_sh_next")
    asm.add_imm(11, 11, 64)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 22)
    asm.b_cond("lo", "_map_sh_b")

    # 2g. Build b_y_soa[2][T_s] and Q_g[2][6][T_s]
    asm.ldr(19, 20, S_T)
    asm.ldr(21, 20, S_T_S)
    asm.lsl_imm(22, 21, 3)  # T_s * 8
    asm.ldr(9, 20, S_B_FE)
    asm.ldr(10, 20, S_Z_T)
    asm.ldr(11, 20, S_B_Y_SOA)
    asm.ldr(12, 20, S_Q_G)
    asm.movz(1, 6)
    asm.mul(23, 22, 1)      # 6 * T_s * 8 (stride between g=0 and g=1 in Q_g)
    asm.movz(0, 0)
    asm.label("_s2_qg")
    asm.lsl_imm(1, 0, 6)
    asm.add(2, 9, 1)        # &b[t][0]
    asm.lsl_imm(3, 0, 3)    # t * 8
    asm.ldr_d(0, 2, 0)
    asm.ldr_d(1, 2, 8)
    asm.add(4, 11, 3)
    asm.str_d(0, 4, 0)
    asm.add(4, 4, 22)
    asm.str_d(1, 4, 0)
    asm.add(4, 10, 3)       # &Z_t[0][t]
    asm.add(5, 12, 3)       # &Q_g[0][0][t]
    asm.add(6, 5, 23)       # &Q_g[1][0][t]
    for k in range(6):
        asm.ldr_d(0, 2, 16 + k * 8)  # bk
        asm.fneg_d(1, 0)
        asm.str_d(1, 5, 0)           # Q_g[0][k][t] = -bk
        asm.ldr_d(2, 4, 0)           # Z_t[k][t]
        asm.fsub_d(2, 2, 0)
        asm.str_d(2, 6, 0)           # Q_g[1][k][t] = Z_t - bk
        asm.add(4, 4, 22)
        asm.add(5, 5, 22)
        asm.add(6, 6, 22)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s2_qg")

    # 2h. Exact O(T + R) household Gram matrices G_all[G][15] via 5-way parallel P_Q & P_QQ streams
    asm.ldr(19, 20, S_T)
    asm.add_imm(24, 19, 1)  # Tp1 = T + 1
    asm.lsl_imm(25, 24, 3)  # Tp1 * 8
    asm.ldr(13, 20, S_P_Q)
    asm.ldr(14, 20, S_P_QQ)

    asm.movz(26, 0)  # g = 0, 1
    asm.label("_s2_pq_g")
    # 5-way parallel P_Q[(g*5 + 0..4)*Tp1 + 0..T] (zero FADD dependency stall!)
    asm.movz(1, 6)
    asm.mul(2, 26, 1)
    asm.mul(2, 2, 22)
    asm.add(2, 12, 2)       # x2 = q0 = &Q_g[(g*6+0)*T_s]
    asm.add(3, 2, 22)       # x3 = q1
    asm.add(4, 3, 22)       # x4 = q2
    asm.add(5, 4, 22)       # x5 = q3
    asm.add(6, 5, 22)       # x6 = q4

    asm.movz(1, 5)
    asm.mul(7, 26, 1)
    asm.mul(7, 7, 25)
    asm.add(7, 13, 7)       # x7 = pq0
    asm.add(8, 7, 25)       # x8 = pq1
    asm.add(9, 8, 25)       # x9 = pq2
    asm.add(10, 9, 25)      # x10 = pq3
    asm.add(11, 10, 25)     # x11 = pq4

    for r in range(5):
        asm.eor_v16b(r, r, r)
    for dst in (7, 8, 9, 10, 11):
        asm.str_d_post(0, dst, 8)

    asm.mov(0, 19)  # rem = T
    asm.label("_s2_pq_t")
    for idx, (src, dst) in enumerate(((2, 7), (3, 8), (4, 9), (5, 10), (6, 11))):
        asm.ldr_d_post(5 + idx, src, 8)
    for idx, dst in enumerate((7, 8, 9, 10, 11)):
        asm.fadd_d(idx, idx, 5 + idx)
        asm.str_d_post(idx, dst, 8)
    asm.sub_imm(0, 0, 1)
    asm.cbnz(0, "_s2_pq_t")

    # 15-way parallel P_QQ[(g*15 + 0..14)*Tp1 + 0..T] in 3 groups of 5 independent accumulators!
    asm.movz(1, 15)
    asm.mul(15, 26, 1)
    asm.mul(15, 15, 25)
    asm.add(15, 14, 15)     # x15 = &P_QQ[(g*15+0)*Tp1]
    for grp_idx, pairs in enumerate((
        ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
        ((1, 1), (1, 2), (1, 3), (1, 4), (2, 2)),
        ((2, 3), (2, 4), (3, 3), (3, 4), (4, 4)),
    )):
        # Recompute q0..q4 bases in x2..x6
        asm.movz(1, 6)
        asm.mul(2, 26, 1)
        asm.mul(2, 2, 22)
        asm.add(2, 12, 2)
        asm.add(3, 2, 22)
        asm.add(4, 3, 22)
        asm.add(5, 4, 22)
        asm.add(6, 5, 22)
        # Destination pointers for this group of 5 in x7..x11
        asm.mov(7, 15)
        for _ in range(grp_idx * 5):
            asm.add(7, 7, 25)
        asm.add(8, 7, 25)
        asm.add(9, 8, 25)
        asm.add(10, 9, 25)
        asm.add(11, 10, 25)
        for r in range(5):
            asm.eor_v16b(r, r, r)
        for dst in (7, 8, 9, 10, 11):
            asm.str_d_post(0, dst, 8)
        lbl = f"_s2_pqq_g{grp_idx}"
        asm.mov(0, 19)
        asm.label(lbl)
        # Load all 5 q values for t into d5..d9
        for q_i, q_ptr in enumerate((2, 3, 4, 5, 6)):
            asm.ldr_d_post(5 + q_i, q_ptr, 8)
        for p_i, (ja, kb) in enumerate(pairs):
            asm.fmadd_d(p_i, 5 + ja, 5 + kb, p_i)
            asm.str_d_post(p_i, 7 + p_i, 8)
        asm.sub_imm(0, 0, 1)
        asm.cbnz(0, lbl)

    asm.add_imm(26, 26, 1)
    asm.cmp_imm(26, 2)
    asm.b_cond("lo", "_s2_pq_g")
    asm.adr(16, "k_sym5_j")
    asm.adr(17, "k_sym5_k")

    # Accumulate sum_Q_i and raw sum_QQ into G_all over runs r = 0..R-1
    asm.ldr(19, 20, S_R)
    asm.ldr(9, 20, S_RUNS)
    asm.ldr(10, 20, S_IS_TOU)
    asm.ldr(11, 20, S_G_ALL)
    asm.ldr(12, 20, S_SUM_Q_I)
    asm.movz(0, 0)
    asm.label("_s2_gr_r")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 9, 1)
    asm.ldr_w(3, 2, 0)   # hh
    asm.ldrh(4, 2, 4)    # ts
    asm.ldrh(5, 2, 6)    # tl
    asm.add(6, 4, 5)     # te
    asm.ldrb_reg(7, 10, 3)  # g
    asm.movz(1, 40)
    asm.madd(8, 3, 1, 12)   # sqi = sum_Q_i + hh*40
    asm.movz(1, 120)
    asm.madd(15, 3, 1, 11)  # Gi = G_all + hh*120

    asm.movz(1, 0)  # j = 0..4
    asm.label("_s2_gr_j")
    asm.movz(2, 5)
    asm.madd(5, 7, 2, 1)    # g*5 + j
    asm.mul(5, 5, 24)       # (g*5+j)*Tp1
    asm.add(2, 5, 6)        # + te
    asm.add(5, 5, 4)        # + ts
    asm.ldr_d_reg_lsl3(0, 13, 2)
    asm.ldr_d_reg_lsl3(1, 13, 5)
    asm.fsub_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 8, 1)
    asm.fadd_d(2, 2, 0)
    asm.str_d_reg_lsl3(2, 8, 1)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 5)
    asm.b_cond("lo", "_s2_gr_j")

    asm.movz(1, 0)  # p = 0..14
    asm.label("_s2_gr_p")
    asm.movz(2, 15)
    asm.madd(5, 7, 2, 1)
    asm.mul(5, 5, 24)
    asm.add(2, 5, 6)
    asm.add(5, 5, 4)
    asm.ldr_d_reg_lsl3(0, 14, 2)
    asm.ldr_d_reg_lsl3(1, 14, 5)
    asm.fsub_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 15, 1)
    asm.fadd_d(2, 2, 0)
    asm.str_d_reg_lsl3(2, 15, 1)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 15)
    asm.b_cond("lo", "_s2_gr_p")

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s2_gr_r")

    # Finalize G_i[p] = sum_QQ - a_j*sq_k - a_k*sq_j + n_i*a_j*a_k
    asm.ldr(19, 20, S_G)
    asm.ldr(13, 20, S_A)
    asm.ldr(14, 20, S_N_I)
    asm.movz(0, 0)  # i = 0..G-1
    asm.label("_s2_gf_i")
    asm.movz(1, 120)
    asm.madd(2, 0, 1, 11)   # Gi
    asm.movz(1, 40)
    asm.madd(3, 0, 1, 12)   # sqi
    asm.lsl_imm(4, 0, 6)
    asm.add(4, 13, 4)
    asm.add_imm(4, 4, 16)   # ai = &a[i][2]
    asm.ldr_d_reg_lsl3(5, 14, 0)  # d5 = ni
    asm.movz(1, 0)  # p = 0..14
    asm.label("_s2_gf_p")
    asm.ldrb_reg(5, 16, 1)  # j
    asm.ldrb_reg(6, 17, 1)  # k
    asm.ldr_d_reg_lsl3(0, 2, 1)  # sum_QQ
    asm.ldr_d_reg_lsl3(1, 4, 5)  # aj
    asm.ldr_d_reg_lsl3(2, 4, 6)  # ak
    asm.ldr_d_reg_lsl3(3, 3, 6)  # sqk
    asm.ldr_d_reg_lsl3(4, 3, 5)  # sqj
    asm.fmsub_d(0, 1, 3, 0)      # - aj*sqk
    asm.fmsub_d(0, 2, 4, 0)      # - ak*sqj
    asm.fmul_d(6, 1, 2)
    asm.fmadd_d(0, 5, 6, 0)      # + ni*aj*ak
    asm.str_d_reg_lsl3(0, 2, 1)
    asm.add_imm(1, 1, 1)
    asm.cmp_imm(1, 15)
    asm.b_cond("lo", "_s2_gf_p")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s2_gf_i")


def emit_stage3_pass2(asm: Arm64Asm) -> None:
    """Emit Stage 3: Zero-Spill Streaming Pass 2 (13 pinned NEON .2d accumulators v16..v28)."""
    asm.ldr(19, 20, S_R)
    asm.ldr(21, 20, S_T_S)
    asm.lsl_imm(22, 21, 3)  # T_s * 8
    asm.movz(28, 0)         # r = 0..R-1
    asm.label("_p2_run")
    asm.ldr(9, 20, S_RUNS)
    asm.lsl_imm(1, 28, 4)
    asm.add(2, 9, 1)
    asm.ldr_w(23, 2, 0)     # x23 = hh
    asm.ldrh(24, 2, 4)      # x24 = ts
    asm.ldrh(25, 2, 6)      # x25 = tl
    asm.ldr(26, 2, 8)       # x26 = obs_offset

    # Load household shifts a[hh][0..7] broadcast into v8..v15
    asm.ldr(9, 20, S_A)
    asm.lsl_imm(1, 23, 6)
    asm.add(9, 9, 1)
    for k in range(8):
        asm.ldr_d(8 + k, 9, k * 8)
        asm.dup_2d_elem0(8 + k, 8 + k)

    # Zero 13 pinned NEON .2d accumulators v16..v28!
    for r in range(16, 29):
        asm.eor_v16b(r, r, r)

    # Compute advancing stream pointers for this run:
    # x0 = yp, x1 = kp, x2 = by0, x3 = by1, x4..x9 = q0..q5, x10 = hodp
    # x11 = dxx, x12 = dxl, x13 = dxk
    asm.lsl_imm(14, 26, 3)
    asm.ldr(0, 20, S_Y_LOG)
    asm.add(0, 0, 14)       # x0 = yp
    asm.ldr(1, 20, S_KWH)
    asm.add(1, 1, 14)       # x1 = kp

    asm.lsl_imm(14, 24, 3)  # ts * 8
    asm.ldr(2, 20, S_B_Y_SOA)
    asm.add(2, 2, 14)       # x2 = by0 + ts
    asm.add(3, 2, 22)       # x3 = by1 + ts

    asm.ldr(15, 20, S_IS_TOU)
    asm.ldrb_reg(15, 15, 23)  # g = is_tou[hh]
    asm.movz(16, 6)
    asm.mul(16, 15, 16)
    asm.mul(16, 16, 22)     # g * 6 * T_s * 8
    asm.ldr(4, 20, S_Q_G)
    asm.add(4, 4, 16)
    asm.add(4, 4, 14)       # x4 = q0 + ts
    asm.add(5, 4, 22)       # x5 = q1 + ts
    asm.add(6, 5, 22)       # x6 = q2 + ts
    asm.add(7, 6, 22)       # x7 = q3 + ts
    asm.add(8, 7, 22)       # x8 = q4 + ts
    asm.add(9, 8, 22)       # x9 = q5 + ts

    asm.ldr(10, 20, S_T_HOD)
    asm.add(10, 10, 24)     # x10 = t_hod + ts

    asm.movz(14, 384)       # 48 * 8
    asm.mul(14, 23, 14)     # hh * 384
    asm.ldr(11, 20, S_DIURNAL_XX)
    asm.add(11, 11, 14)     # x11 = dxx
    asm.ldr(12, 20, S_DIURNAL_XL)
    asm.add(12, 12, 14)     # x12 = dxl
    asm.ldr(13, 20, S_DIURNAL_XK)
    asm.add(13, 13, 14)     # x13 = dxk

    # 4-wide ZERO-SPILL NEON .2d paired LDP Vector Loop: 4 observations per iter!
    asm.label("_p2_vec4")
    asm.cmp_imm(25, 4)
    asm.b_cond("lo", "_p2_vec")

    # ytl_a (v0), ytl_b (v1) = yp - va0 - by0
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(4, 5, 2, 32)
    asm.fsub_2d(0, 0, 8)
    asm.fsub_2d(1, 1, 8)
    asm.fsub_2d(0, 0, 4)
    asm.fsub_2d(1, 1, 5)

    # ytk_a (v2), ytk_b (v3) = kp - va1 - by1
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(4, 5, 3, 32)
    asm.fsub_2d(2, 2, 9)
    asm.fsub_2d(3, 3, 9)
    asm.fsub_2d(2, 2, 4)
    asm.fsub_2d(3, 3, 5)

    # Stream q0..q4 with 256-bit paired ldp_q_post
    for idx, qreg in enumerate((4, 5, 6, 7, 8)):
        asm.ldp_q_post(4, 5, qreg, 32)
        asm.fsub_2d(4, 4, 10 + idx)
        asm.fsub_2d(5, 5, 10 + idx)
        asm.fmla_2d(16 + idx, 4, 0)
        asm.fmla_2d(16 + idx, 5, 1)
        asm.fmla_2d(21 + idx, 4, 2)
        asm.fmla_2d(21 + idx, 5, 3)

    # Stream q5 (xp_a in v4, xp_b in v5) -> pair A (v6, v7, v29) & pair B (v30, v31, v5)
    asm.ldp_q_post(4, 5, 9, 32)
    asm.fsub_2d(4, 4, 15)
    asm.fsub_2d(5, 5, 15)
    asm.fmul_2d(6, 4, 4)      # px_a
    asm.fmul_2d(7, 4, 0)      # pl_a
    asm.fmul_2d(29, 4, 2)     # pk_a
    asm.fmul_2d(30, 5, 5)     # px_b
    asm.fmul_2d(31, 5, 1)     # pl_b
    asm.fmul_2d(5, 5, 3)      # pk_b
    asm.fadd_2d(26, 26, 6)
    asm.fadd_2d(27, 27, 7)
    asm.fadd_2d(28, 28, 29)
    asm.fadd_2d(26, 26, 30)
    asm.fadd_2d(27, 27, 31)
    asm.fadd_2d(28, 28, 5)

    # Load 4 consecutive t_hod bytes in one 32-bit load & update 48-slot diurnal arrays
    asm.ldr_w_post(14, 10, 4)
    for lane_idx, (bit_off, rx, rl, rk, do_ext) in enumerate((
        (0, 6, 7, 29, False),
        (8, 6, 7, 29, True),
        (16, 30, 31, 5, False),
        (24, 30, 31, 5, True),
    )):
        if do_ext:
            asm.ext_v16b(rx, rx, rx, 8)
            asm.ext_v16b(rl, rl, rl, 8)
            asm.ext_v16b(rk, rk, rk, 8)
        asm.ubfx(15, 14, bit_off, 8)
        asm.ldr_d_reg_lsl3(0, 11, 15)
        asm.ldr_d_reg_lsl3(1, 12, 15)
        asm.ldr_d_reg_lsl3(2, 13, 15)
        asm.fadd_d(0, 0, rx)
        asm.fadd_d(1, 1, rl)
        asm.fadd_d(2, 2, rk)
        asm.str_d_reg_lsl3(0, 11, 15)
        asm.str_d_reg_lsl3(1, 12, 15)
        asm.str_d_reg_lsl3(2, 13, 15)

    asm.sub_imm(25, 25, 4)
    asm.b("_p2_vec4")

    # 2-wide tail (0 or 1 pair)
    asm.label("_p2_vec")
    asm.cmp_imm(25, 2)
    asm.b_cond("lo", "_p2_tail")

    # ytl (v0) = yp - va0 - by0; ytk (v1) = kp - va1 - by1
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fsub_2d(0, 0, 8)
    asm.fsub_2d(0, 0, 2)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(3, 3, 16)
    asm.fsub_2d(1, 1, 9)
    asm.fsub_2d(1, 1, 3)

    # x0..x4 into independent v2..v6 + xp into v7 for maximum M5 OoO ILP!
    asm.ldr_q_post(2, 4, 16)
    asm.ldr_q_post(3, 5, 16)
    asm.ldr_q_post(4, 6, 16)
    asm.ldr_q_post(5, 7, 16)
    asm.ldr_q_post(6, 8, 16)
    asm.ldr_q_post(7, 9, 16)

    asm.fsub_2d(2, 2, 10)
    asm.fsub_2d(3, 3, 11)
    asm.fsub_2d(4, 4, 12)
    asm.fsub_2d(5, 5, 13)
    asm.fsub_2d(6, 6, 14)
    asm.fsub_2d(7, 7, 15)

    asm.fmla_2d(16, 2, 0)
    asm.fmla_2d(17, 3, 0)
    asm.fmla_2d(18, 4, 0)
    asm.fmla_2d(19, 5, 0)
    asm.fmla_2d(20, 6, 0)
    asm.fmla_2d(21, 2, 1)
    asm.fmla_2d(22, 3, 1)
    asm.fmla_2d(23, 4, 1)
    asm.fmla_2d(24, 5, 1)
    asm.fmla_2d(25, 6, 1)

    # xp (v7) -> px (v29), pl (v30), pk (v31)
    asm.fmul_2d(29, 7, 7)     # px
    asm.fmul_2d(30, 7, 0)     # pl
    asm.fmul_2d(31, 7, 1)     # pk
    asm.fadd_2d(26, 26, 29)
    asm.fadd_2d(27, 27, 30)
    asm.fadd_2d(28, 28, 31)

    # Update 48-slot diurnal arrays for lane 0 & lane 1
    asm.ldrb_post(14, 10, 1)  # h0
    asm.ldrb_post(15, 10, 1)  # h1
    asm.ldr_d_reg_lsl3(2, 11, 14)
    asm.ldr_d_reg_lsl3(3, 12, 14)
    asm.ldr_d_reg_lsl3(4, 13, 14)
    asm.fadd_d(2, 2, 29)
    asm.fadd_d(3, 3, 30)
    asm.fadd_d(4, 4, 31)
    asm.str_d_reg_lsl3(2, 11, 14)
    asm.str_d_reg_lsl3(3, 12, 14)
    asm.str_d_reg_lsl3(4, 13, 14)

    asm.ext_v16b(29, 29, 29, 8)
    asm.ext_v16b(30, 30, 30, 8)
    asm.ext_v16b(31, 31, 31, 8)
    asm.ldr_d_reg_lsl3(2, 11, 15)
    asm.ldr_d_reg_lsl3(3, 12, 15)
    asm.ldr_d_reg_lsl3(4, 13, 15)
    asm.fadd_d(2, 2, 29)
    asm.fadd_d(3, 3, 30)
    asm.fadd_d(4, 4, 31)
    asm.str_d_reg_lsl3(2, 11, 15)
    asm.str_d_reg_lsl3(3, 12, 15)
    asm.str_d_reg_lsl3(4, 13, 15)

    asm.sub_imm(25, 25, 2)
    asm.b("_p2_vec")

    # Scalar tail (0 or 1 obs)
    asm.label("_p2_tail")
    asm.cbz(25, "_p2_fold")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 2, 0)
    asm.fsub_d(0, 0, 8)
    asm.fsub_d(0, 0, 2)
    asm.ldr_d(1, 1, 0)
    asm.ldr_d(3, 3, 0)
    asm.fsub_d(1, 1, 9)
    asm.fsub_d(1, 1, 3)
    for idx, qreg in enumerate((4, 5, 6, 7, 8)):
        asm.ldr_d(2, qreg, 0)
        asm.fsub_d(2, 2, 10 + idx)
        # Scalar fmadd into lane 0? Caution: scalar fmadd zeroes lane 1! Use NEON fmla with zeroed lane 1!
        asm.eor_v16b(3, 3, 3)
        asm.ins_d_from_d0(3, 0, 2)
        asm.eor_v16b(4, 4, 4)
        asm.ins_d_from_d0(4, 0, 0)
        asm.fmla_2d(16 + idx, 3, 4)
        asm.ins_d_from_d0(4, 0, 1)
        asm.fmla_2d(21 + idx, 3, 4)
    asm.ldr_d(2, 9, 0)
    asm.fsub_d(2, 2, 15)
    asm.fmul_d(3, 2, 2)
    asm.fmul_d(4, 2, 0)
    asm.fmul_d(5, 2, 1)
    asm.eor_v16b(6, 6, 6)
    asm.ins_d_from_d0(6, 0, 3)
    asm.fadd_2d(26, 26, 6)
    asm.ins_d_from_d0(6, 0, 4)
    asm.fadd_2d(27, 27, 6)
    asm.ins_d_from_d0(6, 0, 5)
    asm.fadd_2d(28, 28, 6)
    asm.ldrb(14, 10, 0)
    asm.ldr_d_reg_lsl3(6, 11, 14)
    asm.fadd_d(6, 6, 3)
    asm.str_d_reg_lsl3(6, 11, 14)
    asm.ldr_d_reg_lsl3(6, 12, 14)
    asm.fadd_d(6, 6, 4)
    asm.str_d_reg_lsl3(6, 12, 14)
    asm.ldr_d_reg_lsl3(6, 13, 14)
    asm.fadd_d(6, 6, 5)
    asm.str_d_reg_lsl3(6, 13, 14)

    # Fold horizontal sums of v16..v28 into household hh arrays
    asm.label("_p2_fold")
    asm.movz(14, 40)
    asm.mul(14, 23, 14)
    asm.ldr(15, 20, S_H_LOG_ALL)
    asm.add(15, 15, 14)
    asm.ldr(16, 20, S_H_KWH_ALL)
    asm.add(16, 16, 14)
    for idx in range(5):
        asm.faddp_d(0, 16 + idx)
        asm.ldr_d(1, 15, idx * 8)
        asm.fadd_d(1, 1, 0)
        asm.str_d(1, 15, idx * 8)
        asm.faddp_d(0, 21 + idx)
        asm.ldr_d(1, 16, idx * 8)
        asm.fadd_d(1, 1, 0)
        asm.str_d(1, 16, idx * 8)
    for s_off, vreg in ((S_XX_P_ALL, 26), (S_XYL_P_ALL, 27), (S_XYK_P_ALL, 28)):
        asm.faddp_d(0, vreg)
        asm.ldr(15, 20, s_off)
        asm.ldr_d_reg_lsl3(1, 15, 23)
        asm.fadd_d(1, 1, 0)
        asm.str_d_reg_lsl3(1, 15, 23)

    asm.add_imm(28, 28, 1)
    asm.cmp(28, 19)
    asm.b_cond("lo", "_p2_run")


def emit_stage4_ols_cr1_diurnal(asm: Arm64Asm) -> None:
    """Emit Stage 4: Global XtX/Xty, 5x5 invert, Model 1a & 1b CR1 SEs, Model 2, Model 3 48-slot."""
    # Aggregate XtX[25], Xty_log[5], Xty_kwh[5], XX_p, XY_log_p, XY_kwh_p
    asm.ldr(19, 20, S_G)
    asm.ldr(9, 20, S_G_ALL)
    asm.ldr(10, 20, S_H_LOG_ALL)
    asm.ldr(11, 20, S_H_KWH_ALL)
    asm.ldr(12, 20, S_XX_P_ALL)
    asm.ldr(13, 20, S_XYL_P_ALL)
    asm.ldr(14, 20, S_XYK_P_ALL)
    asm.adr(15, "k_sym5_idx")
    asm.add_imm(21, 20, OFF_XTX)
    asm.add_imm(22, 20, OFF_XTY_LOG)
    asm.add_imm(23, 20, OFF_XTY_KWH)

    asm.eor_v16b(8, 8, 8)    # XX_p
    asm.eor_v16b(9, 9, 9)    # XY_log_p
    asm.eor_v16b(10, 10, 10) # XY_kwh_p

    asm.movz(0, 0)  # i = 0..G-1
    asm.label("_s4_agg_i")
    asm.movz(1, 120)
    asm.madd(16, 0, 1, 9)   # Gi
    asm.movz(1, 40)
    asm.madd(17, 0, 1, 10)  # hli
    asm.madd(24, 0, 1, 11)  # hki
    for j in range(5):
        asm.ldr_d(0, 17, j * 8)
        asm.ldr_d(1, 22, j * 8)
        asm.fadd_d(1, 1, 0)
        asm.str_d(1, 22, j * 8)
        asm.ldr_d(0, 24, j * 8)
        asm.ldr_d(1, 23, j * 8)
        asm.fadd_d(1, 1, 0)
        asm.str_d(1, 23, j * 8)
    asm.movz(2, 0)  # idx = 0..24
    asm.label("_s4_agg_25")
    asm.ldrb_reg(3, 15, 2)
    asm.ldr_d_reg_lsl3(0, 16, 3)
    asm.ldr_d_reg_lsl3(1, 21, 2)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 21, 2)
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 25)
    asm.b_cond("lo", "_s4_agg_25")

    asm.ldr_d_reg_lsl3(0, 12, 0)
    asm.fadd_d(8, 8, 0)
    asm.ldr_d_reg_lsl3(0, 13, 0)
    asm.fadd_d(9, 9, 0)
    asm.ldr_d_reg_lsl3(0, 14, 0)
    asm.fadd_d(10, 10, 0)

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s4_agg_i")

    asm.str_d(8, 20, OFF_XX_P)
    asm.str_d(9, 20, OFF_XYL_P)
    asm.str_d(10, 20, OFF_XYK_P)

    # Check XX_p > 1e-12 and N > G + T_active + 4
    asm.ldr_d_lit(0, "k_piv_eps")
    asm.fcmp_d(8, 0)
    asm.b_cond("gt", "_s4_xxp_ok")
    emit_exit(asm, 3)
    asm.label("_s4_xxp_ok")
    asm.ldr(1, 20, S_N)
    asm.ldr(2, 20, S_T_ACTIVE)
    asm.add(3, 19, 2)
    asm.add_imm(4, 3, 4)
    asm.cmp(1, 4)
    asm.b_cond("hi", "_s4_dof_ok")
    emit_exit(asm, 3)
    asm.label("_s4_dof_ok")

    # Compute dof_m1 & dof_m2
    asm.ucvtf_d_x(0, 19)        # G
    asm.sub_imm(5, 19, 1)
    asm.ucvtf_d_x(1, 5)         # G - 1
    asm.fdiv_d(0, 0, 1)         # G / (G - 1)
    asm.sub_imm(5, 1, 1)
    asm.ucvtf_d_x(1, 5)         # N - 1
    asm.sub(5, 1, 4)            # N - G - T_active - 4
    asm.ucvtf_d_x(2, 5)
    asm.fdiv_d(2, 1, 2)
    asm.fmul_d(2, 0, 2)
    asm.str_d(2, 20, S_DOF_M1)
    asm.sub(5, 1, 3)            # N - G - T_active
    asm.ucvtf_d_x(2, 5)
    asm.fdiv_d(2, 1, 2)
    asm.fmul_d(2, 0, 2)
    asm.str_d(2, 20, S_DOF_M2)

    # Invert 5x5 XtX -> XtX_inv
    asm.bl("_invert_5x5")

    # Solve Model 1a (log) & Model 1b (kwh) directly into out_buf
    asm.ldr(24, 20, S_OUT_BUF)
    asm.add_imm(0, 20, OFF_XTY_LOG)
    asm.ldr(1, 20, S_H_LOG_ALL)
    asm.add_imm(2, 24, OUT_BETA_LOG)
    asm.bl("_solve_m1")

    asm.add_imm(0, 20, OFF_XTY_KWH)
    asm.ldr(1, 20, S_H_KWH_ALL)
    asm.add_imm(2, 24, OUT_BETA_KWH)
    asm.bl("_solve_m1")

    # Model 2: Continuous ln(P) elasticity + CR1 SEs -> out_buf + OUT_M2
    asm.ldr_d(8, 20, OFF_XX_P)
    asm.ldr_d(9, 20, OFF_XYL_P)
    asm.ldr_d(10, 20, OFF_XYK_P)
    asm.fdiv_d(11, 9, 8)   # eta_log
    asm.fdiv_d(12, 10, 8)  # eta_kwh
    asm.eor_v16b(13, 13, 13)  # meat_log
    asm.eor_v16b(14, 14, 14)  # meat_kwh
    asm.ldr(19, 20, S_G)
    asm.ldr(12, 20, S_XX_P_ALL)
    asm.ldr(13, 20, S_XYL_P_ALL)
    asm.ldr(14, 20, S_XYK_P_ALL)
    asm.movz(0, 0)
    asm.label("_s4_m2_i")
    asm.ldr_d_reg_lsl3(0, 12, 0)
    asm.ldr_d_reg_lsl3(1, 13, 0)
    asm.ldr_d_reg_lsl3(2, 14, 0)
    asm.fmsub_d(1, 0, 11, 1)
    asm.fmsub_d(2, 0, 12, 2)
    asm.fmadd_d(13, 1, 1, 13)
    asm.fmadd_d(14, 2, 2, 14)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s4_m2_i")

    asm.fmul_d(0, 8, 8)         # XX_p^2
    asm.ldr_d(1, 20, S_DOF_M2)
    asm.fdiv_d(1, 1, 0)         # dof_m2 / XX_p^2
    asm.fmul_d(13, 13, 1)
    asm.fsqrt_d(13, 13)         # se_eta_log
    asm.fdiv_d(15, 11, 13)      # t_eta_log
    asm.fmul_d(14, 14, 1)
    asm.fsqrt_d(14, 14)         # se_eta_kwh
    asm.fdiv_d(16, 12, 14)      # t_eta_kwh

    asm.add_imm(25, 24, OUT_M2)
    asm.str_d(11, 25, 0)
    asm.str_d(13, 25, 8)
    asm.str_d(15, 25, 16)
    asm.str_d(12, 25, 32)
    asm.str_d(14, 25, 40)
    asm.str_d(16, 25, 48)

    # Model 3: 48-slot Diurnal Profile + CR1 SEs
    asm.ucvtf_d_x(0, 19)
    asm.sub_imm(1, 19, 1)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(15, 0, 1)        # d15 = dof_h = G / (G - 1)
    asm.ldr(11, 20, S_DIURNAL_XX)
    asm.ldr(12, 20, S_DIURNAL_XL)
    asm.ldr(13, 20, S_DIURNAL_XK)
    asm.add_imm(14, 20, OFF_SUM_HOD)
    asm.add_imm(15, 20, OFF_CNT_HOD)

    asm.movz(21, 0)  # h = 0..47
    asm.label("_s4_d_h")
    asm.eor_v16b(8, 8, 8)    # sxx
    asm.eor_v16b(9, 9, 9)    # sxl
    asm.eor_v16b(10, 10, 10) # sxk
    asm.movz(0, 0)   # i = 0..G-1
    asm.label("_s4_d_sum")
    asm.movz(1, 48)
    asm.madd(2, 0, 1, 21)
    asm.ldr_d_reg_lsl3(0, 11, 2)
    asm.ldr_d_reg_lsl3(1, 12, 2)
    asm.ldr_d_reg_lsl3(2, 13, 2)
    asm.fadd_d(8, 8, 0)
    asm.fadd_d(9, 9, 1)
    asm.fadd_d(10, 10, 2)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s4_d_sum")

    # diurnal_mean_kwh[h]
    asm.ldr_reg_lsl3(3, 15, 21)
    asm.eor_v16b(0, 0, 0)
    asm.cbz(3, "_s4_d_m0")
    asm.ldr_d_reg_lsl3(1, 14, 21)
    asm.ucvtf_d_x(2, 3)
    asm.fdiv_d(0, 1, 2)
    asm.label("_s4_d_m0")
    asm.add_imm(16, 24, OUT_D_MEAN_KWH)
    asm.str_d_reg_lsl3(0, 16, 21)

    asm.fcmp_d_zero(8)
    asm.b_cond("gt", "_s4_d_pos")
    asm.eor_v16b(11, 11, 11)
    asm.eor_v16b(12, 12, 12)
    asm.eor_v16b(13, 13, 13)
    asm.eor_v16b(14, 14, 14)
    asm.b("_s4_d_store")

    asm.label("_s4_d_pos")
    asm.fdiv_d(11, 9, 8)     # el
    asm.fdiv_d(12, 10, 8)    # ek
    asm.eor_v16b(13, 13, 13) # ml
    asm.eor_v16b(14, 14, 14) # mk
    asm.movz(0, 0)
    asm.label("_s4_d_se")
    asm.movz(1, 48)
    asm.madd(2, 0, 1, 21)
    asm.ldr_d_reg_lsl3(0, 11, 2)
    asm.ldr_d_reg_lsl3(1, 12, 2)
    asm.ldr_d_reg_lsl3(2, 13, 2)
    asm.fmsub_d(1, 0, 11, 1)
    asm.fmsub_d(2, 0, 12, 2)
    asm.fmadd_d(13, 1, 1, 13)
    asm.fmadd_d(14, 2, 2, 14)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s4_d_se")
    asm.fmul_d(0, 8, 8)
    asm.fdiv_d(1, 15, 0)
    asm.fmul_d(13, 13, 1)
    asm.fsqrt_d(13, 13)
    asm.fmul_d(14, 14, 1)
    asm.fsqrt_d(14, 14)

    asm.label("_s4_d_store")
    asm.add_imm(16, 24, OUT_D_ETA_LOG)
    asm.str_d_reg_lsl3(11, 16, 21)
    asm.add_imm(16, 24, OUT_D_SE_LOG)
    asm.str_d_reg_lsl3(13, 16, 21)
    asm.add_imm(16, 24, OUT_D_ETA_KWH)
    asm.str_d_reg_lsl3(12, 16, 21)
    asm.add_imm(16, 24, OUT_D_SE_KWH)
    asm.str_d_reg_lsl3(14, 16, 21)

    asm.add_imm(21, 21, 1)
    asm.cmp_imm(21, 48)
    asm.b_cond("lo", "_s4_d_h")


def emit_stage5_wcb(asm: Arm64Asm) -> None:
    """Emit Stage 5: Exact FWL-projected Rademacher Restricted WCB (B draws, SplitMix64, NEON .2d)."""
    asm.ldr(19, 20, S_G)
    asm.ldr(21, 20, S_G_S)
    asm.lsl_imm(22, 21, 3)    # G_s * 8
    asm.ldr(24, 20, S_OUT_BUF)

    # 5a. Precompute restricted scores s0_soa, u_soa, a_wcb, and |t_obs| for m = 0..7
    asm.adr(9, "k_contrasts")
    asm.add_imm(10, 20, OFF_XTX_INV)
    asm.add_imm(11, 20, OFF_TOBS_ABS)
    asm.add_imm(12, 20, OFF_Q5)
    asm.add_imm(13, 20, OFF_BETA0)
    asm.adr(14, "k_sym5_idx")

    asm.movz(23, 0)  # m = 0..7
    asm.label("_wcb_prep_m")
    asm.movz(0, 3)
    asm.and_reg(25, 23, 0)     # ci = m & 3
    asm.movz(0, 40)
    asm.madd(26, 25, 0, 9)     # c_vec = k_contrasts + ci*40

    # Pick beta, h_all, ct_val for log (m < 4) vs kwh (m >= 4)
    asm.cmp_imm(23, 4)
    asm.b_cond("hs", "_wcb_prep_kwh")
    asm.add_imm(27, 24, OUT_BETA_LOG)
    asm.ldr(28, 20, S_H_LOG_ALL)
    asm.add_imm(0, 24, OUT_CT_LOG)
    asm.b("_wcb_prep_picked")
    asm.label("_wcb_prep_kwh")
    asm.add_imm(27, 24, OUT_BETA_KWH)
    asm.ldr(28, 20, S_H_KWH_ALL)
    asm.add_imm(0, 24, OUT_CT_KWH)
    asm.label("_wcb_prep_picked")
    asm.ldr_d_reg_lsl3(0, 0, 25)
    asm.fabs_d(0, 0)
    asm.str_d_reg_lsl3(0, 11, 23)  # t_obs_abs[m]

    # q = XtX_inv * c_vec, denom = c^T q, cb = c^T beta
    asm.eor_v16b(8, 8, 8)  # denom
    asm.eor_v16b(9, 9, 9)  # cb
    asm.movz(0, 0)  # j = 0..4
    asm.label("_wcb_q_j")
    asm.eor_v16b(0, 0, 0)
    asm.movz(1, 5)
    asm.mul(2, 0, 1)
    asm.movz(3, 0)  # k
    asm.label("_wcb_q_k")
    asm.add(4, 2, 3)
    asm.ldr_d_reg_lsl3(1, 10, 4)
    asm.ldr_d_reg_lsl3(2, 26, 3)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(3, 3, 1)
    asm.cmp_imm(3, 5)
    asm.b_cond("lo", "_wcb_q_k")
    asm.str_d_reg_lsl3(0, 12, 0)
    asm.ldr_d_reg_lsl3(1, 26, 0)
    asm.fmadd_d(8, 1, 0, 8)
    asm.ldr_d_reg_lsl3(2, 27, 0)
    asm.fmadd_d(9, 1, 2, 9)
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_wcb_q_j")

    # beta0[j] = beta[j] - q[j] * (cb / denom)
    asm.fdiv_d(8, 9, 8)  # scale
    for j in range(5):
        asm.ldr_d(0, 27, j * 8)
        asm.ldr_d(1, 12, j * 8)
        asm.fmsub_d(0, 1, 8, 0)
        asm.str_d(0, 13, j * 8)

    # Loop i = 0..G-1: fill s0_soa[(m*5+j)*G_s + i], u_soa[(m*5+j)*G_s + i], a_wcb[m*G_s + i]
    asm.ldr(15, 20, S_G_ALL)
    asm.ldr(16, 20, S_S0_SOA)
    asm.ldr(17, 20, S_U_SOA)
    asm.movz(0, 5)
    asm.mul(1, 23, 0)       # m * 5
    asm.mul(1, 1, 22)       # m * 5 * G_s * 8
    asm.add(16, 16, 1)      # s0_m base
    asm.add(17, 17, 1)      # u_m base
    asm.ldr(0, 20, S_A_WCB)
    asm.madd(25, 23, 22, 0)  # a_m base

    asm.movz(0, 0)  # i = 0..G-1
    asm.label("_wcb_prep_i")
    asm.movz(1, 120)
    asm.madd(2, 0, 1, 15)  # Gi
    asm.movz(1, 40)
    asm.madd(3, 0, 1, 28)  # hi
    asm.eor_v16b(8, 8, 8)  # av
    asm.movz(4, 0)  # j = 0..4
    asm.label("_wcb_prep_j")
    asm.eor_v16b(0, 0, 0)  # gb
    asm.eor_v16b(1, 1, 1)  # gq
    asm.movz(5, 5)
    asm.mul(6, 4, 5)  # j*5
    asm.movz(7, 0)  # k
    asm.label("_wcb_prep_k")
    asm.add(8, 6, 7)
    asm.ldrb_reg(8, 14, 8)
    asm.ldr_d_reg_lsl3(2, 2, 8)   # gjk
    asm.ldr_d_reg_lsl3(3, 13, 7)  # beta0[k]
    asm.ldr_d_reg_lsl3(4, 12, 7)  # q[k]
    asm.fmadd_d(0, 2, 3, 0)
    asm.fmadd_d(1, 2, 4, 1)
    asm.add_imm(7, 7, 1)
    asm.cmp_imm(7, 5)
    asm.b_cond("lo", "_wcb_prep_k")
    asm.ldr_d_reg_lsl3(2, 3, 4)   # hi[j]
    asm.fsub_d(2, 2, 0)           # s0j
    asm.madd(6, 4, 21, 0)         # j * G_s + i
    asm.str_d_reg_lsl3(2, 16, 6)  # s0_soa
    asm.str_d_reg_lsl3(1, 17, 6)  # u_soa
    asm.ldr_d_reg_lsl3(3, 12, 4)  # q[j]
    asm.fmadd_d(8, 2, 3, 8)
    asm.add_imm(4, 4, 1)
    asm.cmp_imm(4, 5)
    asm.b_cond("lo", "_wcb_prep_j")
    asm.str_d_reg_lsl3(8, 25, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_wcb_prep_i")

    asm.add_imm(23, 23, 1)
    asm.cmp_imm(23, 8)
    asm.b_cond("lo", "_wcb_prep_m")

    # 5b. Prepare Model 2 (m = 8, 9): a8, a9, u_m2, t_obs_abs[8..9]
    asm.add_imm(0, 24, OUT_M2)
    asm.ldr_d(0, 0, 16)  # t_eta_log
    asm.fabs_d(0, 0)
    asm.str_d(0, 11, 64)
    asm.ldr_d(0, 0, 48)  # t_eta_kwh
    asm.fabs_d(0, 0)
    asm.str_d(0, 11, 72)

    asm.ldr_d_lit(0, "k_one_f64")
    asm.ldr_d(1, 20, OFF_XX_P)
    asm.fdiv_d(8, 0, 1)  # inv_XX_p
    asm.ldr(12, 20, S_XYL_P_ALL)
    asm.ldr(13, 20, S_XYK_P_ALL)
    asm.ldr(14, 20, S_XX_P_ALL)
    asm.ldr(15, 20, S_A_WCB)
    asm.movz(1, 8)
    asm.madd(16, 1, 22, 15)  # a8
    asm.add(17, 16, 22)      # a9
    asm.ldr(15, 20, S_U_M2)  # u_m2
    asm.movz(0, 0)
    asm.label("_wcb_m2_p")
    asm.ldr_d_reg_lsl3(0, 12, 0)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 16, 0)
    asm.ldr_d_reg_lsl3(0, 13, 0)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 17, 0)
    asm.ldr_d_reg_lsl3(0, 14, 0)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 15, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_wcb_m2_p")

    # 5c. Main Rademacher Bootstrap Loop: b = 0..B-1
    asm.ldr(23, 20, S_B)     # B
    asm.ldr(24, 20, S_SEED)  # x24 = SplitMix64 rng state
    asm.movz(25, 0)          # b_idx = 0..B-1
    asm.mov_imm64(26, 0x9E3779B97F4A7C15)
    asm.mov_imm64(27, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(28, 0x94D049BB133111EB)

    asm.label("_wcb_b_loop")
    # Fill w_buf[0..G-1] with +1.0 / -1.0 via SplitMix64
    asm.ldr(9, 20, S_W_BUF)
    asm.ldr_d_lit(6, "k_one_f64")
    asm.ldr_d_lit(7, "k_neg_one_f64")
    asm.movz(0, 0)
    asm.label("_wcb_rng")
    asm.add(24, 24, 26)
    asm.eor_reg_lsr(1, 24, 24, 30)
    asm.mul(1, 1, 27)
    asm.eor_reg_lsr(1, 1, 1, 27)
    asm.mul(1, 1, 28)
    asm.eor_reg_lsr(1, 1, 1, 31)
    asm.movz(2, 1)
    asm.and_reg(1, 1, 2)
    asm.cmp_imm(1, 0)
    asm.fcsel_d(0, 6, 7, "ne")
    asm.str_d_reg_lsl3(0, 9, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_wcb_rng")

    # Evaluate hypotheses m = 0..7 in NEON .2d
    asm.movz(10, 0)  # m = 0..7
    asm.label("_wcb_m_loop")
    asm.ldr(11, 20, S_S0_SOA)
    asm.movz(0, 5)
    asm.mul(1, 10, 0)
    asm.mul(1, 1, 22)
    asm.add(11, 11, 1)  # s0_0
    asm.add(12, 11, 22) # s0_1
    asm.add(13, 12, 22) # s0_2
    asm.add(14, 13, 22) # s0_3
    asm.add(15, 14, 22) # s0_4

    # Pass 1 of WCB draw: ds[0..4] = sum_i w[i] * s0[j][i] (4-wide paired LDP + 2x accumulators)
    for r in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14):
        asm.eor_v16b(r, r, r)
    asm.mov(0, 9)   # w ptr
    asm.mov(1, 21)  # rem = G_s (even!)
    asm.label("_wcb_ds_vec4")
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_wcb_ds_vec2")
    asm.ldp_q_post(5, 6, 0, 32)
    for idx, sreg in enumerate((11, 12, 13, 14, 15)):
        asm.ldp_q_post(7, 8, sreg, 32)
        asm.fmla_2d(idx, 5, 7)
        asm.fmla_2d(10 + idx, 6, 8)
    asm.sub_imm(1, 1, 4)
    asm.b("_wcb_ds_vec4")
    asm.label("_wcb_ds_vec2")
    asm.cbz(1, "_wcb_ds_fold")
    asm.ldr_q_post(5, 0, 16)
    for idx, sreg in enumerate((11, 12, 13, 14, 15)):
        asm.ldr_q_post(6, sreg, 16)
        asm.fmla_2d(idx, 5, 6)
    asm.label("_wcb_ds_fold")
    for idx in range(5):
        asm.fadd_2d(idx, idx, 10 + idx)

    asm.add_imm(16, 20, OFF_DS5)
    for idx in range(5):
        asm.faddp_d(idx, idx)
        asm.str_d(idx, 16, idx * 8)

    # db = XtX_inv * ds; num = c^T db
    asm.add_imm(11, 20, OFF_XTX_INV)
    asm.add_imm(12, 20, OFF_DB5)
    asm.movz(0, 0)
    asm.label("_wcb_db_j")
    asm.eor_v16b(0, 0, 0)
    asm.movz(1, 5)
    asm.mul(2, 0, 1)
    for k in range(5):
        asm.add_imm(3, 2, k)
        asm.ldr_d_reg_lsl3(1, 11, 3)
        asm.ldr_d(2, 16, k * 8)
        asm.fmadd_d(0, 1, 2, 0)
    asm.str_d_reg_lsl3(0, 12, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 5)
    asm.b_cond("lo", "_wcb_db_j")

    for j in range(5):
        asm.ldr_d(8 + j, 12, j * 8)
        asm.dup_2d_elem0(8 + j, 8 + j)

    # num = c_vec . db
    asm.movz(0, 3)
    asm.and_reg(0, 10, 0)
    asm.movz(1, 40)
    asm.adr(2, "k_contrasts")
    asm.madd(2, 0, 1, 2)
    asm.eor_v16b(15, 15, 15)  # d15 = num
    for j in range(5):
        asm.ldr_d(0, 2, j * 8)
        asm.fmadd_d(15, 0, 8 + j, 15)

    # Pass 2 of WCB draw: sum_sq = sum_i (w*a - u0*db0 - ... - u4*db4)^2 in NEON .2d
    asm.ldr(11, 20, S_U_SOA)
    asm.movz(0, 5)
    asm.mul(1, 10, 0)
    asm.mul(1, 1, 22)
    asm.add(11, 11, 1)   # u0
    asm.add(12, 11, 22)  # u1
    asm.add(13, 12, 22)  # u2
    asm.add(14, 13, 22)  # u3
    asm.add(15, 14, 22)  # u4
    asm.ldr(16, 20, S_A_WCB)
    asm.madd(16, 10, 22, 16)  # a_m

    asm.eor_v16b(14, 14, 14)  # vsq_a
    asm.eor_v16b(13, 13, 13)  # vsq_b
    asm.mov(0, 9)   # w ptr
    asm.mov(1, 21)  # rem = G_s
    asm.label("_wcb_sq_vec4")
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_wcb_sq_vec2")
    asm.ldp_q_post(0, 1, 0, 32)    # w_a, w_b
    asm.ldp_q_post(2, 3, 16, 32)   # a_a, a_b
    asm.fmul_2d(0, 0, 2)           # qsi_a
    asm.fmul_2d(1, 1, 3)           # qsi_b
    for idx, ureg in enumerate((11, 12, 13, 14, 15)):
        asm.ldp_q_post(4, 5, ureg, 32)
        asm.fmls_2d(0, 4, 8 + idx)
        asm.fmls_2d(1, 5, 8 + idx)
    asm.fmla_2d(14, 0, 0)
    asm.fmla_2d(13, 1, 1)
    asm.sub_imm(1, 1, 4)
    asm.b("_wcb_sq_vec4")
    asm.label("_wcb_sq_vec2")
    asm.cbz(1, "_wcb_sq_fold")
    asm.ldr_q_post(0, 0, 16)   # w
    asm.ldr_q_post(1, 16, 16)  # a
    asm.fmul_2d(0, 0, 1)       # qsi = w * a
    for idx, ureg in enumerate((11, 12, 13, 14, 15)):
        asm.ldr_q_post(2, ureg, 16)
        asm.fmls_2d(0, 2, 8 + idx)
    asm.fmla_2d(14, 0, 0)
    asm.label("_wcb_sq_fold")
    asm.fadd_2d(14, 14, 13)

    asm.faddp_d(14, 14)
    asm.ldr_d(0, 20, S_DOF_M1)
    asm.fmul_d(14, 14, 0)  # v_star
    asm.fcmp_d_zero(14)
    asm.b_cond("ls", "_wcb_m_next")
    asm.fsqrt_d(14, 14)
    asm.fabs_d(15, 15)
    asm.fdiv_d(15, 15, 14)
    asm.add_imm(0, 20, OFF_TOBS_ABS)
    asm.ldr_d_reg_lsl3(1, 0, 10)
    asm.fcmp_d(15, 1)
    asm.b_cond("mi", "_wcb_m_next")
    asm.add_imm(0, 20, OFF_EXCEED)
    asm.ldr_reg_lsl3(1, 0, 10)
    asm.add_imm(1, 1, 1)
    asm.str_reg_lsl3(1, 0, 10)

    asm.label("_wcb_m_next")
    asm.add_imm(10, 10, 1)
    asm.cmp_imm(10, 8)
    asm.b_cond("lo", "_wcb_m_loop")

    # Model 2 (m = 8, 9) fused NEON .2d
    asm.ldr(11, 20, S_A_WCB)
    asm.movz(0, 8)
    asm.madd(11, 0, 22, 11)  # a8
    asm.add(12, 11, 22)      # a9
    asm.ldr(13, 20, S_U_M2)  # u_m2
    asm.eor_v16b(8, 8, 8)    # vd8
    asm.eor_v16b(9, 9, 9)    # vd9
    asm.mov(0, 9)
    asm.mov(1, 11)
    asm.mov(2, 12)
    asm.mov(3, 21)
    asm.label("_wcb_m2_d")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fmla_2d(8, 0, 1)
    asm.fmla_2d(9, 0, 2)
    asm.sub_imm(3, 3, 2)
    asm.cbnz(3, "_wcb_m2_d")

    asm.faddp_d(8, 8)
    asm.faddp_d(9, 9)
    asm.dup_2d_elem0(10, 8)
    asm.dup_2d_elem0(11, 9)
    asm.eor_v16b(12, 12, 12)  # vsq8
    asm.eor_v16b(13, 13, 13)  # vsq9
    asm.mov(0, 9)
    asm.mov(1, 11)
    asm.mov(2, 12)
    asm.mov(4, 13)
    asm.mov(3, 21)
    asm.label("_wcb_m2_sq")
    asm.ldr_q_post(0, 0, 16)   # w
    asm.ldr_q_post(1, 1, 16)   # a8
    asm.ldr_q_post(2, 2, 16)   # a9
    asm.ldr_q_post(3, 4, 16)   # u_m2
    asm.fmul_2d(1, 0, 1)
    asm.fmls_2d(1, 3, 10)
    asm.fmla_2d(12, 1, 1)
    asm.fmul_2d(2, 0, 2)
    asm.fmls_2d(2, 3, 11)
    asm.fmla_2d(13, 2, 2)
    asm.sub_imm(3, 3, 2)
    asm.cbnz(3, "_wcb_m2_sq")

    asm.ldr_d(5, 20, S_DOF_M2)
    asm.add_imm(6, 20, OFF_TOBS_ABS)
    asm.add_imm(7, 20, OFF_EXCEED)
    for idx, dreg, sqreg in ((8, 8, 12), (9, 9, 13)):
        skip_lbl = f"_wcb_m2_sk_{idx}"
        asm.faddp_d(sqreg, sqreg)
        asm.fmul_d(sqreg, sqreg, 5)
        asm.fcmp_d_zero(sqreg)
        asm.b_cond("ls", skip_lbl)
        asm.fsqrt_d(sqreg, sqreg)
        asm.fabs_d(dreg, dreg)
        asm.fdiv_d(dreg, dreg, sqreg)
        asm.ldr_d(0, 6, idx * 8)
        asm.fcmp_d(dreg, 0)
        asm.b_cond("mi", skip_lbl)
        asm.ldr(1, 7, idx * 8)
        asm.add_imm(1, 1, 1)
        asm.str(1, 7, idx * 8)
        asm.label(skip_lbl)

    asm.add_imm(25, 25, 1)
    asm.cmp(25, 23)
    asm.b_cond("lo", "_wcb_b_loop")

    # Store WCB p-values exceed[m] / B into out_buf
    asm.ldr(24, 20, S_OUT_BUF)
    asm.ucvtf_d_x(5, 23)  # (double)B
    asm.add_imm(7, 20, OFF_EXCEED)
    for m in range(4):
        asm.ldr(0, 7, m * 8)
        asm.ucvtf_d_x(0, 0)
        asm.fdiv_d(0, 0, 5)
        asm.str_d(0, 24, OUT_WCB_LOG + m * 8)
        asm.ldr(0, 7, (m + 4) * 8)
        asm.ucvtf_d_x(0, 0)
        asm.fdiv_d(0, 0, 5)
        asm.str_d(0, 24, OUT_WCB_KWH + m * 8)
    asm.ldr(0, 7, 64)
    asm.ucvtf_d_x(0, 0)
    asm.fdiv_d(0, 0, 5)
    asm.str_d(0, 24, OUT_M2 + 24)
    asm.ldr(0, 7, 72)
    asm.ucvtf_d_x(0, 0)
    asm.fdiv_d(0, 0, 5)
    asm.str_d(0, 24, OUT_M2 + 56)


def build_smartmeter_binary(out_path: pathlib.Path = OUT_BIN) -> dict:
    asm = Arm64Asm()
    add_rodata_constants(asm)

    # ---------------- Entry Point (_main): x0 = argc, x1 = argv ----------------
    asm.label("_main")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(21, 1, 8)   # x21 = argv[1] (in_path)
    asm.ldr(22, 1, 16)  # x22 = argv[2] (out_path)

    # 1. Private input copy (no mutable mmap TOCTOU): open + fstat64 + anon mmap + read loop
    asm.mov(0, 21)
    asm.movz(1, 64)
    asm.bl("_read_file_private")
    # Returns: x0=raw_ptr, x1=file_size, x2=in_dev, x3=in_ino, x4=in_fd (kept open!)
    asm.mov(23, 0)  # raw_ptr
    asm.mov(24, 1)  # file_size
    asm.mov(25, 2)  # in_dev
    asm.mov(26, 3)  # in_ino
    asm.mov(27, 4)  # in_fd (kept open until after output alias check & write!)

    # 2. Validate SMTR header
    asm.ldr_w(0, 23, 0)
    asm.mov_imm64(1, SMTR_MAGIC)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_bad_hdr")
    asm.ldr_w(0, 23, 4)
    asm.cmp_imm(0, 1)
    asm.b_cond("ne", "_bad_hdr")

    asm.ldr_w(9, 23, 8)    # G
    asm.ldr_w(10, 23, 12)  # T
    asm.ldr_w(11, 23, 16)  # R
    asm.ldr_w(12, 23, 20)  # B
    asm.ldr(13, 23, 24)    # N
    asm.ldr(14, 23, 32)    # seed
    asm.ldr(15, 23, 40)    # log_offset_c bits
    asm.ldr_w(16, 23, 48)  # max_map_iters

    # Check bounds on G, T, R, B, max_map_iters, N
    asm.cmp_imm(9, 4)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(0, 16384)
    asm.cmp(9, 0)
    asm.b_cond("hi", "_bad_hdr")

    asm.cmp_imm(10, 48)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(0, 65536)
    asm.cmp(10, 0)
    asm.b_cond("hi", "_bad_hdr")

    asm.cmp(11, 9)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(0, 2000000)
    asm.cmp(11, 0)
    asm.b_cond("hi", "_bad_hdr")

    asm.cmp_imm(12, 1)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(0, 10000)
    asm.cmp(12, 0)
    asm.b_cond("hi", "_bad_hdr")

    asm.cmp_imm(16, 1)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(16, 200)
    asm.b_cond("hi", "_bad_hdr")

    asm.add(0, 9, 10)
    asm.add_imm(0, 0, 16)
    asm.cmp(13, 0)
    asm.b_cond("lo", "_bad_hdr")

    # Check log_offset_c finite & > 0 (exit 7!)
    asm.mov(0, 15)
    emit_check_f64_finite_reg(asm, 0, 1, "_bad_domain")
    asm.fmov_d_x(0, 15)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_c_ok")
    asm.label("_bad_domain")
    emit_exit(asm, 7)

    asm.label("_bad_hdr")
    emit_exit(asm, 3)

    # Check exact file size: 64 + g_pad + 2*t_pad + 8*T + 16*R + 8*N == file_size
    asm.label("_c_ok")
    asm.add_imm(0, 9, 7)
    asm.movn(1, 7)
    asm.and_reg(0, 0, 1)   # g_pad
    asm.add_imm(2, 10, 7)
    asm.and_reg(2, 2, 1)   # t_pad
    asm.movz(3, 64)
    asm.add(3, 3, 0)       # + g_pad
    asm.add(3, 3, 2, 1)    # + 2*t_pad
    asm.add(3, 3, 10, 3)   # + 8*T
    asm.add(3, 3, 11, 4)   # + 16*R
    asm.add(3, 3, 13, 3)   # + 8*N
    asm.cmp(3, 24)
    asm.b_cond("ne", "_bad_hdr")

    # 3. Compute single-arena scratchpad size & allocate via SYS_mmap (zero-filled by XNU!)
    # T_s = (T+1)&~1, G_s = (G+1)&~1
    asm.add_imm(4, 10, 1)
    asm.movn(5, 1)
    asm.and_reg(4, 4, 5)   # x4 = T_s
    asm.add_imm(6, 9, 1)
    asm.and_reg(6, 6, 5)   # x6 = G_s

    # Build total arena size in x7 (generous 64-byte alignment per block)
    # Blocks: S_BASE(4096) + y_log((N+2)*8) + T-sized + G-sized + out_buf(4096)
    asm.movz(7, S_BASE_HEADER_BYTES)
    asm.add_imm(5, 13, 4)
    asm.add(7, 7, 5, 3)       # y_log
    # T-dependent: ~128 * (T_s + 2) * 8 bytes (exact: 6+2+2+1+1+8+1+1+8+8+8+2+12+10+30 = 100 doubles/T -> 128 safe)
    asm.add_imm(5, 4, 4)
    asm.lsl_imm(5, 5, 10)     # * 1024 bytes (= 128 doubles/T)
    asm.add(7, 7, 5)
    # G-dependent: ~320 * (G_s + 2) * 8 bytes (exact: 2+24+5+15+10+3+144+1+40+40+10+1+1 = 296 doubles/G -> 384 safe)
    asm.add_imm(5, 6, 4)
    asm.movz(8, 3072)         # 384 * 8 B
    asm.madd(7, 5, 8, 7)
    asm.add_imm(7, 7, 2, shift12=True)  # +8192 slack + out_buf

    # Save header regs across mmap
    asm.stp_pre(9, 10, SP, -16)
    asm.stp_pre(11, 12, SP, -16)
    asm.stp_pre(13, 14, SP, -16)
    asm.stp_pre(15, 16, SP, -16)
    asm.stp_pre(0, 2, SP, -16)  # g_pad, t_pad
    asm.stp_pre(4, 6, SP, -16)  # T_s, G_s
    emit_mmap_anon(asm, 7, 20, err_code=6)  # x20 = S_BASE!
    # Pre-touch entire arena at 4 KiB stride symmetrically outside the hardware timer
    asm.mov(1, 20)
    asm.add(3, 20, 7)
    asm.label("_pretouch_arena")
    asm.str(31, 1, 0)  # XZR = 0
    asm.add_imm(1, 1, 1, shift12=True)
    asm.cmp(1, 3)
    asm.b_cond("lo", "_pretouch_arena")
    asm.ldp_post(4, 6, SP, 16)
    asm.ldp_post(0, 2, SP, 16)
    asm.ldp_post(15, 16, SP, 16)
    asm.ldp_post(13, 14, SP, 16)
    asm.ldp_post(11, 12, SP, 16)
    asm.ldp_post(9, 10, SP, 16)

    # Store basic metadata in S_BASE
    asm.str(23, 20, S_RAW_PTR)
    asm.str(24, 20, S_FILE_SIZE)
    asm.str(25, 20, S_IN_DEV)
    asm.str(26, 20, S_IN_INO)
    asm.str(27, 20, S_IN_FD)
    asm.str(22, 20, S_OUT_PATH)
    asm.str(9, 20, S_G)
    asm.str(10, 20, S_T)
    asm.str(11, 20, S_R)
    asm.str(12, 20, S_B)
    asm.str(13, 20, S_N)
    asm.str(14, 20, S_SEED)
    asm.str(15, 20, S_LOG_C)
    asm.str(16, 20, S_MAX_MAP)
    asm.str(4, 20, S_T_S)
    asm.str(6, 20, S_G_S)

    # Compute input slice pointers
    asm.add_imm(1, 23, 64)
    asm.str(1, 20, S_IS_TOU)
    asm.add(1, 1, 0)       # + g_pad
    asm.str(1, 20, S_T_CODE)
    asm.add(1, 1, 2)       # + t_pad
    asm.str(1, 20, S_T_HOD)
    asm.add(1, 1, 2)       # + t_pad
    asm.str(1, 20, S_T_DLNP)
    asm.add(1, 1, 10, 3)   # + 8*T
    asm.str(1, 20, S_RUNS)
    asm.add(1, 1, 11, 4)   # + 16*R
    asm.str(1, 20, S_KWH)

    # Carve 64-byte-aligned arena pointers starting at x20 + 4096
    asm.add_imm(1, 20, 1, shift12=True)  # x1 = cursor (+4096)
    asm.movn(5, 63)           # align mask ~63

    def carve(state_off: int, size_reg: int) -> None:
        asm.str(1, 20, state_off)
        asm.add(1, 1, size_reg)
        asm.add_imm(1, 1, 63)
        asm.and_reg(1, 1, 5)

    # y_log: (N+2)*8
    asm.add_imm(2, 13, 2)
    asm.lsl_imm(2, 2, 3)
    carve(S_Y_LOG, 2)
    # T_s*8 in x2, Tp1*8 in x3, G*8 in x7, G_s*8 in x8
    asm.lsl_imm(2, 4, 3)      # T_s * 8
    asm.add_imm(3, 10, 1)
    asm.lsl_imm(3, 3, 3)      # (T+1) * 8
    asm.lsl_imm(7, 9, 3)      # G * 8
    asm.lsl_imm(8, 6, 3)      # G_s * 8

    for soff, base_r, mult in (
        (S_Z_T, 2, 6),
        (S_N_I, 7, 1),
        (S_INV_N, 7, 1),
        (S_DIFF_CNT, 3, 1),
        (S_DIFF_TOU, 3, 1),
        (S_M_T, 2, 1),
        (S_INV_M, 2, 1),
        (S_S_I, 7, 8),
        (S_R_T, 3, 8),
        (S_R_YLOG, 2, 1),
        (S_R_YKWH, 2, 1),
        (S_A, 7, 8),
        (S_B_FE, 3, 8),
        (S_DIFF_T, 3, 8),
        (S_PB, 3, 8),
        (S_A_B, 7, 8),
        (S_B_Y_SOA, 2, 2),
        (S_Q_G, 2, 12),
        (S_P_Q, 3, 10),
        (S_P_QQ, 3, 30),
        (S_SUM_Q_I, 7, 5),
        (S_G_ALL, 7, 15),
        (S_H_LOG_ALL, 7, 5),
        (S_H_KWH_ALL, 7, 5),
        (S_XX_P_ALL, 7, 1),
        (S_XYL_P_ALL, 7, 1),
        (S_XYK_P_ALL, 7, 1),
        (S_DIURNAL_XX, 7, 48),
        (S_DIURNAL_XL, 7, 48),
        (S_DIURNAL_XK, 7, 48),
        (S_W_BUF, 8, 1),
        (S_S0_SOA, 8, 40),
        (S_U_SOA, 8, 40),
        (S_A_WCB, 8, 10),
        (S_U_M2, 8, 1),
        (S_HH_SEEN, 7, 1),
    ):
        asm.movz(17, mult)
        asm.mul(17, base_r, 17)
        carve(soff, 17)

    asm.mov_imm64(17, OUT_TOTAL_BYTES)
    carve(S_OUT_BUF, 17)

    # 4. Validate payload enums, finiteness of t_dlnp, and runs monotonicity/coverage
    asm.ldr(19, 20, S_G)
    asm.ldr(9, 20, S_IS_TOU)
    asm.movz(1, 0)  # g_tou
    asm.movz(2, 0)  # g_std
    asm.movz(0, 0)
    asm.label("_val_tou")
    asm.ldrb_reg(3, 9, 0)
    asm.cmp_imm(3, 1)
    asm.b_cond("hi", "_bad_hdr")
    asm.add(1, 1, 3)
    asm.movz(4, 1)
    asm.sub(4, 4, 3)
    asm.add(2, 2, 4)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_val_tou")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.str(1, 20, S_G_TOU)

    asm.ldr(19, 20, S_T)
    asm.ldr(9, 20, S_T_CODE)
    asm.ldr(10, 20, S_T_HOD)
    asm.ldr(11, 20, S_T_DLNP)
    asm.movz(0, 0)
    asm.label("_val_t")
    asm.ldrb_reg(1, 9, 0)
    asm.cmp_imm(1, 5)
    asm.b_cond("hi", "_bad_hdr")
    asm.ldrb_reg(1, 10, 0)
    asm.cmp_imm(1, 48)
    asm.b_cond("hs", "_bad_hdr")
    asm.ldr_reg_lsl3(1, 11, 0)
    emit_check_f64_finite_reg(asm, 1, 2, "_bad_domain")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_val_t")

    # Validate runs[R]
    asm.ldr(19, 20, S_R)
    asm.ldr(9, 20, S_RUNS)
    asm.ldr(10, 20, S_G)
    asm.ldr(11, 20, S_T)
    asm.ldr(12, 20, S_HH_SEEN)
    asm.movz(13, 0)  # obs_cursor
    asm.movz(14, 0)  # prev_hh
    asm.movz(15, 0)  # prev_end
    asm.movz(0, 0)
    asm.label("_val_runs")
    asm.lsl_imm(1, 0, 4)
    asm.add(2, 9, 1)
    asm.ldr_w(3, 2, 0)   # hh
    asm.ldrh(4, 2, 4)    # ts
    asm.ldrh(5, 2, 6)    # tl
    asm.ldr(6, 2, 8)     # obs_offset
    asm.cmp(3, 10)
    asm.b_cond("hs", "_bad_hdr")
    asm.cbz(5, "_bad_hdr")
    asm.add(7, 4, 5)     # te
    asm.cmp(7, 11)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp(6, 13)
    asm.b_cond("ne", "_bad_hdr")
    asm.cbz(0, "_val_r_first")
    asm.cmp(3, 14)
    asm.b_cond("lo", "_bad_hdr")
    asm.b_cond("hi", "_val_r_first")
    asm.cmp(4, 15)
    asm.b_cond("lo", "_bad_hdr")
    asm.label("_val_r_first")
    asm.movz(8, 1)
    asm.str_w_reg_lsl2(8, 12, 3)
    asm.mov(14, 3)
    asm.mov(15, 7)
    asm.add(13, 13, 5)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_val_runs")

    asm.ldr(1, 20, S_N)
    asm.cmp(13, 1)
    asm.b_cond("ne", "_bad_hdr")
    asm.movz(0, 0)
    asm.label("_val_seen")
    asm.ldr_w_reg_lsl2(1, 12, 0)
    asm.cbz(1, "_bad_hdr")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 10)
    asm.b_cond("lo", "_val_seen")

    # ---------------- Start Hardware Timer (ISB + CNTVCT_EL0 + CNTFRQ_EL0) ----------------
    asm.isb()
    asm.mrs_cntvct(0)
    asm.mrs_cntfrq(1)
    asm.str(0, 20, S_T_START)
    asm.str(1, 20, S_CNTFRQ)

    # Execute Stages 1..5
    emit_stage1_pass1(asm)
    emit_stage2_run_map_and_gram(asm)
    emit_stage3_pass2(asm)
    emit_stage4_ols_cr1_diurnal(asm)
    emit_stage5_wcb(asm)

    # ---------------- Stop Hardware Timer + Overflow-Safe ns Conversion ----------------
    asm.isb()
    asm.mrs_cntvct(0)
    asm.ldr(1, 20, S_T_START)
    asm.sub(0, 0, 1)          # elapsed_ticks
    asm.str(0, 20, S_TICKS)
    asm.ldr(2, 20, S_CNTFRQ)  # freq
    asm.movz(3, 0)
    asm.cbz(2, "_ns_done")
    asm.udiv(4, 0, 2)         # sec = ticks / freq
    asm.msub(5, 4, 2, 0)      # rem = ticks % freq
    asm.mov_imm64(6, 1_000_000_000)
    asm.mul(3, 4, 6)          # sec * 1e9
    asm.mul(5, 5, 6)          # rem * 1e9
    asm.udiv(5, 5, 2)         # (rem * 1e9) / freq
    asm.add(3, 3, 5)
    asm.label("_ns_done")
    asm.str(3, 20, S_ELAPSED_NS)

    # ---------------- Stage 6: Pack Header + Summary + Output Finiteness Check + Zero-TOCTOU Write ----------------
    asm.ldr(24, 20, S_OUT_BUF)
    asm.mov_imm64(0, SMTO_MAGIC)
    asm.str_w(0, 24, 0)
    asm.movz(0, 1)
    asm.str_w(0, 24, 4)
    asm.ldr(0, 20, S_G)
    asm.str_w(0, 24, 8)
    asm.ldr(0, 20, S_T)
    asm.str_w(0, 24, 12)
    asm.ldr(0, 20, S_R)
    asm.str_w(0, 24, 16)
    asm.ldr(0, 20, S_B)
    asm.str_w(0, 24, 20)
    asm.ldr(0, 20, S_N)
    asm.str(0, 24, 24)
    asm.ldr(0, 20, S_TICKS)
    asm.str(0, 24, 32)
    asm.ldr(0, 20, S_CNTFRQ)
    asm.str(0, 24, 40)
    asm.ldr(0, 20, S_ELAPSED_NS)
    asm.str(0, 24, 48)
    asm.ldr(0, 20, S_MAX_MAP)
    asm.str_w(0, 24, 56)
    asm.str_w(31, 24, 60)  # WZR = 0

    # Summary doubles at out_buf + 64
    asm.ldr(0, 20, S_N)
    asm.ucvtf_d_x(5, 0)    # (double)N
    asm.ldr_d(0, 20, S_TOT_KWH)
    asm.fdiv_d(0, 0, 5)
    asm.str_d(0, 24, 64)
    asm.ldr_d(0, 20, S_TOT_YLOG)
    asm.fdiv_d(0, 0, 5)
    asm.str_d(0, 24, 72)
    asm.ldr(0, 20, S_ZERO_CNT)
    asm.ucvtf_d_x(0, 0)
    asm.fdiv_d(0, 0, 5)
    asm.str_d(0, 24, 80)
    asm.ldr(0, 20, S_G_TOU)
    asm.ucvtf_d_x(0, 0)
    asm.ldr(1, 20, S_G)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 24, 88)
    asm.ldr_d(0, 20, S_MAP_MAXDA)
    asm.str_d(0, 24, 96)
    asm.ldr_d(0, 20, S_DOF_M1)
    asm.str_d(0, 24, 104)
    asm.ldr_d(0, 20, S_DOF_M2)
    asm.str_d(0, 24, 112)
    asm.eor_v16b(0, 0, 0)
    asm.str_d(0, 24, 120)

    # Verify ALL 368 FP64 output words are finite (0x7FF mask -> exit 7 on NaN/Inf!)
    asm.add_imm(9, 24, 64)
    asm.movz(0, 0)
    asm.label("_val_out_f64")
    asm.ldr_reg_lsl3(1, 9, 0)
    emit_check_f64_finite_reg(asm, 1, 2, "_bad_domain")
    asm.add_imm(0, 0, 1)
    asm.cmp_imm(0, 368)
    asm.b_cond("lo", "_val_out_f64")

    # Zero-TOCTOU output write: open WITHOUT O_TRUNC + fstat64 alias check + ftruncate + write + checked close
    asm.ldr(0, 20, S_OUT_PATH)
    asm.mov(1, 24)
    asm.mov_imm64(2, OUT_TOTAL_BYTES)
    asm.ldr(3, 20, S_IN_DEV)
    asm.ldr(4, 20, S_IN_INO)
    asm.ldr(5, 20, S_IN_FD)
    asm.bl("_write_file_safe")

    # Print clean telemetry to stdout
    emit_write_literal(asm, "str_t0", b"elapsed_ticks=")
    asm.ldr(0, 20, S_TICKS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "str_t1", b" cntfrq_hz=")
    asm.ldr(0, 20, S_CNTFRQ)
    asm.bl("_print_u64")
    emit_write_literal(asm, "str_t2", b" elapsed_ns=")
    asm.ldr(0, 20, S_ELAPSED_NS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "str_t3", b" eta_kwh=")
    asm.ldr_d(0, 24, OUT_M2 + 32)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_t4", b" eta_log=")
    asm.ldr_d(0, 24, OUT_M2 + 0)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_nl", b"\n")
    emit_exit(asm, 0)

    # ---------------- Subroutines ----------------
    emit_zero_mem_subroutine(asm)
    emit_invert_5x5_subroutine(asm)
    emit_solve_model1_subroutine(asm)
    emit_read_file_private_subroutine(asm)
    emit_write_file_no_toctou_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="smartmeter_arm64")
    return info


if __name__ == "__main__":
    meta = build_smartmeter_binary()
    print(
        f"Built {meta['binary']}: {meta['total_bytes']:,} B "
        f"(code={meta['code_bytes']:,} B / {meta['instruction_count']:,} insns, "
        f"rodata={meta['rodata_bytes']:,} B, sha256={meta['sha256'][:16]}...)"
    )
