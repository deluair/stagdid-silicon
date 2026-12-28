"""Pure raw ARM64 + 128-bit NEON FP64 SIMD Staggered DiD machine-code kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements:
  - Callaway & Sant'Anna (2021) group-time ATT(g,t) + exact Influence Functions:
      * mode 0: Unconditional (never-treated / +4 not-yet-treated)
      * mode 1: Regression adjustment (`reg`, never-treated / +4 not-yet-treated)
      * mode 2: Sant'Anna & Zhao (2020) Improved Doubly-Robust (`drimp`: IPT + WLS)
      * Simple overall aggregation (`estat simple`) + Dynamic Event-Study (`estat event`)
      * 4x4 register-blocked 128-bit NEON FP64 Multiplier Bootstrap (Rademacher or Mammen)
        for simultaneous 95% uniform confidence bands (`CBAND_CRIT_ES`)
  - Borusyak, Jaravel & Spiess (2024) Imputation DiD (`mode 3`):
      * Untreated TWFE via alternating projections -> impute Y(0) -> average treated residuals
      * Exact BJS Theorem 3 conservative unit-clustered SEs for overall & horizon e >= 0
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_MUNMAP,
    SYS_WRITE,
    emit_exit,
    emit_exp_f64_subroutine,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_parse_u64_subroutine,
    emit_print_f64_17_subroutine,
    emit_print_i64_subroutine,
    emit_print_u64_subroutine,
)

MAGIC_U64 = struct.unpack("<Q", b"C2SDID01")[0]
# Exact 64-bit threshold for Mammen two-point probability p = (1 + 1/sqrt(5)) / 2:
# round(p * 2^64) = 13348189408090370667 = 0xB93E4B8B7FDBB26B (err = 1.14e-20)
MAMMEN_THRESH = 0xB93E4B8B7FDBB26B
MAMMEN_LO = -0.61803398874989484820
MAMMEN_HI = 1.61803398874989484820
MAX_K_COVS = 15
MAX_N_UNITS = 1_000_000
MAX_T_PERIODS = 10_000
MAX_N_COHORTS = 1_000
MAX_B_BOOT = 10_000_000

# Immutable control-block offsets anchored at X28 (allocated as sp + 16; NEVER mov x28, sp!)
STATE = 28
STATE_FRAME = 528

S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_T = 24
S_K = 32
S_NCOH = 40
S_BBOOT = 48
S_SEED = 56
S_FLAGS = 64

S_EST = 72
S_NOTYET = 80
S_BOOTTYPE = 88
S_PDIM = 96
S_M = 104
S_NPAD = 112
S_NES = 120

S_TVALS = 128
S_COHVALS = 136
S_GUNIT = 144
S_Y = 152
S_X = 160

S_WS_PTR = 168
S_WS_SIZE = 176

# Contiguous workspace slots (relocated by adding S_WS_PTR)
S_ATT_GT = 184
S_SE_GT = 192
S_INF_GT = 200
S_CELL_G = 208
S_CELL_T = 216
S_COH_P = 224
S_DY = 232
S_M0 = 240
S_WIPT = 248
S_GIND = 256
S_CIND = 264
S_IF_SIMPLE = 272
S_ES_VALS = 280
S_ATT_ES = 288
S_SE_ES = 296
S_PSI_ES = 304
S_WBUF = 312
S_SUPT = 320
S_MAT = 328

# BJS workspace slots
S_UNT = 336
S_CNTI = 344
S_CNTT = 352
S_ALPHA = 360
S_LAM = 368
S_TAU = 376
S_EPS = 384
S_WMAT = 392
S_RHSI = 400
S_RHST = 408
S_AW = 416
S_BW = 424
WS_FIRST = S_ATT_GT
WS_LAST = S_BW

# Computed scalars & timers
S_INVN = 432
S_ATT_SIMPLE = 440
S_SE_SIMPLE = 448
S_CBAND = 456
S_T0_TICKS = 464
S_COMPUTE_MS = 472
S_BJS_NTREAT = 480
S_CELL_IDX = 488
S_MAX_ES = 496

# Sub-offsets inside the 16 KiB S_MAT scratchpad (each aligned to 8 bytes)
M_A = 0  # 16x16 = 256 doubles (2048 B)
M_B = 2048  # 16 doubles (128 B)
M_SOL = 2176  # 16 doubles (128 B)
M_AUG = 2304  # 16x32 = 512 doubles (4096 B)
M_M1 = 6400  # 16 doubles (128 B)
M_EXX = 6528  # 16x16 = 256 doubles (2048 B)
M_EXXINV = 8576  # 16x16 = 256 doubles (2048 B)
M_PROJ = 10624  # 16 doubles (128 B)
M_GAMMA = 10752  # 16 doubles (128 B)
M_GRAD = 10880  # 16 doubles (128 B)
M_H = 11008  # 16x16 = 256 doubles (2048 B)
M_STEP = 13056  # 16 doubles (128 B)
M_XI = 13184  # 16 doubles (128 B)
M_TOTAL_BYTES = 16384


def _ld(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_d(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_d(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _mat_addr(asm: Arm64Asm, dst: int, sub_off: int) -> None:
    """Load address (S_MAT + sub_off) into dst without clobbering any other register."""
    _ld(asm, dst, S_MAT)
    hi = sub_off >> 12
    lo = sub_off & 0xFFF
    if hi:
        asm.add_imm(dst, dst, hi, shift12=True)
    if lo:
        asm.add_imm(dst, dst, lo)


def _zero_bytes(asm: Arm64Asm, ptr_reg: int, n_qwords: int, tag: str) -> None:
    """Zero n_qwords 64-bit words starting at ptr_reg. Clobbers x14, x15."""
    asm.mov(14, ptr_reg)
    asm.mov_imm64(15, n_qwords)
    loop = f"_z_{tag}"
    asm.label(loop)
    asm.movz(17, 0)
    asm.str(17, 14, 0)
    asm.add_imm(14, 14, 8)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", loop)


def _zero_dyn_qwords(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    """Zero count_reg 64-bit words starting at ptr_reg. Clobbers x14, x15, x17."""
    done = f"_zd_done_{tag}"
    loop = f"_zd_loop_{tag}"
    asm.cbz(count_reg, done)
    asm.mov(14, ptr_reg)
    asm.mov(15, count_reg)
    asm.movz(17, 0)
    asm.label(loop)
    asm.str(17, 14, 0)
    asm.add_imm(14, 14, 8)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", loop)
    asm.label(done)


def _emit_print_str(asm: Arm64Asm, label: str, text: bytes) -> None:
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def _emit_solve_linear_subroutine(asm: Arm64Asm) -> None:
    """Partial-pivot Gauss-Jordan solver for A x = b (P <= 16).

    Inputs: x0 = P, x1 = A_ptr (P*P f64), x2 = b_ptr (P f64), x3 = out_x_ptr (P f64).
    Uses M_AUG inside S_MAT. Returns x0 = 0 on success, 1 on singular.
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_solve_linear")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    asm.mov(19, 0)  # x19 = P
    asm.add_imm(20, 19, 1)  # x20 = cols = P + 1
    asm.mov(21, 3)  # x21 = out_x_ptr
    _mat_addr(asm, 22, M_AUG)  # x22 = aug_base

    # Copy A and b into aug[r * cols + c]
    asm.movz(9, 0)  # r = 0
    asm.label("_sl_copy_r")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_sl_copy_done")
    asm.mul(10, 9, 20)  # r * cols
    asm.mul(11, 9, 19)  # r * P
    asm.movz(12, 0)  # c = 0
    asm.label("_sl_copy_c")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_sl_copy_b")
    asm.add(13, 11, 12)
    asm.ldr_d_reg_lsl3(0, 1, 13)
    asm.add(14, 10, 12)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_sl_copy_c")
    asm.label("_sl_copy_b")
    asm.ldr_d_reg_lsl3(0, 2, 9)
    asm.add(14, 10, 19)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(9, 9, 1)
    asm.b("_sl_copy_r")
    asm.label("_sl_copy_done")

    # Gauss-Jordan elimination over col = x23 in 0..P-1
    asm.movz(23, 0)
    asm.label("_sl_col_loop")
    asm.cmp(23, 19)
    asm.b_cond("ge", "_sl_extract")

    # Find pivot row x24 with max |aug[r * cols + col]|
    asm.mov(24, 23)
    asm.mul(10, 23, 20)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(0, 22, 10)
    asm.fabs_d(0, 0)  # d0 = maxv
    asm.add_imm(9, 23, 1)
    asm.label("_sl_piv_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_sl_piv_done")
    asm.mul(10, 9, 20)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_sl_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(24, 9)
    asm.label("_sl_piv_next")
    asm.add_imm(9, 9, 1)
    asm.b("_sl_piv_loop")
    asm.label("_sl_piv_done")

    # Singularity check: maxv < 1e-18
    asm.ldr_d_lit(1, "c_eps18")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_sl_not_sing")
    asm.movz(0, 1)
    asm.b("_sl_ret")
    asm.label("_sl_not_sing")

    # Swap row col (x23) and row piv (x24) if different
    asm.cmp(24, 23)
    asm.b_cond("eq", "_sl_noswap")
    asm.mul(10, 23, 20)
    asm.mul(11, 24, 20)
    asm.mov(12, 23)
    asm.label("_sl_swap_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_sl_noswap")
    asm.add(13, 10, 12)
    asm.add(14, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_sl_swap_loop")
    asm.label("_sl_noswap")

    # Scale pivot row by inv = 1.0 / aug[col, col]
    asm.mul(10, 23, 20)
    asm.add(13, 10, 23)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 0)  # d2 = inv
    asm.mov(12, 23)
    asm.label("_sl_scale_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_sl_elim_init")
    asm.add(13, 10, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.fmul_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 22, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_sl_scale_loop")

    # Eliminate column col from all other rows r != col
    asm.label("_sl_elim_init")
    asm.movz(9, 0)
    asm.label("_sl_elim_r")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_sl_col_next")
    asm.cmp(9, 23)
    asm.b_cond("eq", "_sl_elim_r_next")
    asm.mul(11, 9, 20)  # row r offset
    asm.add(14, 11, 23)
    asm.ldr_d_reg_lsl3(2, 22, 14)  # d2 = factor f = aug[r, col]
    asm.mov(12, 23)
    asm.label("_sl_elim_c")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_sl_elim_r_next")
    asm.add(13, 10, 12)  # [col, j]
    asm.add(14, 11, 12)  # [r, j]
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.fmsub_d(1, 2, 0, 1)  # aug[r,j] - f * aug[col,j]
    asm.str_d_reg_lsl3(1, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_sl_elim_c")
    asm.label("_sl_elim_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_sl_elim_r")

    asm.label("_sl_col_next")
    asm.add_imm(23, 23, 1)
    asm.b("_sl_col_loop")

    # Extract x[r] = aug[r * cols + P]
    asm.label("_sl_extract")
    asm.movz(9, 0)
    asm.label("_sl_ext_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_sl_ok")
    asm.mul(10, 9, 20)
    asm.add(10, 10, 19)
    asm.ldr_d_reg_lsl3(0, 22, 10)
    asm.str_d_reg_lsl3(0, 21, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_sl_ext_loop")

    asm.label("_sl_ok")
    asm.movz(0, 0)
    asm.label("_sl_ret")
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_invert_matrix_subroutine(asm: Arm64Asm) -> None:
    """Partial-pivot Gauss-Jordan matrix inversion A^{-1} (P <= 16).

    Inputs: x0 = P, x1 = A_ptr (P*P), x2 = Ainv_ptr (P*P).
    """
    asm.label("_invert_matrix")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)  # P
    asm.lsl_imm(20, 19, 1)  # cols = 2*P
    asm.mov(21, 2)  # Ainv_ptr
    _mat_addr(asm, 22, M_AUG)

    asm.movz(9, 0)
    asm.label("_im_copy_r")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_im_copy_done")
    asm.mul(10, 9, 20)
    asm.mul(11, 9, 19)
    asm.movz(12, 0)
    asm.label("_im_copy_c")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_im_copy_r_next")
    asm.add(13, 11, 12)
    asm.ldr_d_reg_lsl3(0, 1, 13)
    asm.add(14, 10, 12)
    asm.str_d_reg_lsl3(0, 22, 14)
    # Identity right half
    asm.ldr_d_lit(1, "c_zero")
    asm.cmp(9, 12)
    asm.b_cond("ne", "_im_id_zero")
    asm.ldr_d_lit(1, "c_one")
    asm.label("_im_id_zero")
    asm.add(14, 14, 19)
    asm.str_d_reg_lsl3(1, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_im_copy_c")
    asm.label("_im_copy_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_im_copy_r")
    asm.label("_im_copy_done")

    asm.movz(23, 0)
    asm.label("_im_col_loop")
    asm.cmp(23, 19)
    asm.b_cond("ge", "_im_extract")

    asm.mov(24, 23)
    asm.mul(10, 23, 20)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(0, 22, 10)
    asm.fabs_d(0, 0)
    asm.add_imm(9, 23, 1)
    asm.label("_im_piv_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_im_piv_done")
    asm.mul(10, 9, 20)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_im_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(24, 9)
    asm.label("_im_piv_next")
    asm.add_imm(9, 9, 1)
    asm.b("_im_piv_loop")
    asm.label("_im_piv_done")

    # Singularity check: maxv < 1e-18 -> return x0 = 1
    asm.ldr_d_lit(1, "c_eps18")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_im_not_sing")
    asm.movz(0, 1)
    asm.b("_im_ret")
    asm.label("_im_not_sing")

    asm.cmp(24, 23)
    asm.b_cond("eq", "_im_noswap")
    asm.mul(10, 23, 20)
    asm.mul(11, 24, 20)
    asm.movz(12, 0)
    asm.label("_im_swap_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_im_noswap")
    asm.add(13, 10, 12)
    asm.add(14, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_im_swap_loop")
    asm.label("_im_noswap")

    asm.mul(10, 23, 20)
    asm.add(13, 10, 23)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 0)
    asm.movz(12, 0)
    asm.label("_im_scale_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_im_elim_init")
    asm.add(13, 10, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.fmul_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 22, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_im_scale_loop")

    asm.label("_im_elim_init")
    asm.movz(9, 0)
    asm.label("_im_elim_r")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_im_col_next")
    asm.cmp(9, 23)
    asm.b_cond("eq", "_im_elim_r_next")
    asm.mul(11, 9, 20)
    asm.add(14, 11, 23)
    asm.ldr_d_reg_lsl3(2, 22, 14)
    asm.movz(12, 0)
    asm.label("_im_elim_c")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_im_elim_r_next")
    asm.add(13, 10, 12)
    asm.add(14, 11, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.fmsub_d(1, 2, 0, 1)
    asm.str_d_reg_lsl3(1, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_im_elim_c")
    asm.label("_im_elim_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_im_elim_r")

    asm.label("_im_col_next")
    asm.add_imm(23, 23, 1)
    asm.b("_im_col_loop")

    asm.label("_im_extract")
    asm.movz(9, 0)
    asm.label("_im_ext_r")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_im_ok")
    asm.mul(10, 9, 20)
    asm.mul(11, 9, 19)
    asm.movz(12, 0)
    asm.label("_im_ext_c")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_im_ext_r_next")
    asm.add(13, 10, 12)
    asm.add(13, 13, 19)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.add(14, 11, 12)
    asm.str_d_reg_lsl3(0, 21, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_im_ext_c")
    asm.label("_im_ext_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_im_ext_r")

    asm.label("_im_ok")
    asm.movz(0, 0)
    asm.label("_im_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_splitmix64_fast(
    asm: Arm64Asm,
    state_reg: int,
    out_reg: int,
    c_inc: int,
    c_mul1: int,
    c_mul2: int,
) -> None:
    """Inline 64-bit SplitMix64 step using hoisted constants (7 instrs vs 19)."""
    asm.add(state_reg, state_reg, c_inc)
    asm.mov(out_reg, state_reg)
    asm.eor_reg_lsr(out_reg, out_reg, out_reg, 30)
    asm.mul(out_reg, out_reg, c_mul1)
    asm.eor_reg_lsr(out_reg, out_reg, out_reg, 27)
    asm.mul(out_reg, out_reg, c_mul2)
    asm.eor_reg_lsr(out_reg, out_reg, out_reg, 31)


def _emit_heapsort_f64_subroutine(asm: Arm64Asm) -> None:
    """In-place iterative max-heapsort for FP64 array (x0=ptr, x1=n). O(n log n) worst-case."""
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 1)
    asm.b_cond("le", "_hs_done")

    # Build max heap: start = (n >> 1) - 1 down to 0
    asm.lsr_imm(2, 1, 1)
    asm.label("_hs_build_loop")
    asm.cbz(2, "_hs_sort_init")
    asm.sub_imm(2, 2, 1)
    # Sift down root = x2 in [0..n-1]
    asm.mov(3, 2)  # root
    asm.label("_hs_b_sift")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # left = 2*root + 1
    asm.cmp(4, 1)
    asm.b_cond("ge", "_hs_build_loop")
    asm.mov(5, 3)  # swap_idx = root
    asm.ldr_d_reg_lsl3(0, 0, 5)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_b_chk_r")
    asm.mov(5, 4)
    asm.fmov_d(0, 1)
    asm.label("_hs_b_chk_r")
    asm.add_imm(6, 4, 1)  # right = left + 1
    asm.cmp(6, 1)
    asm.b_cond("ge", "_hs_b_do_swap")
    asm.ldr_d_reg_lsl3(1, 0, 6)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_b_do_swap")
    asm.mov(5, 6)
    asm.label("_hs_b_do_swap")
    asm.cmp(5, 3)
    asm.b_cond("eq", "_hs_build_loop")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    asm.ldr_d_reg_lsl3(1, 0, 5)
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.str_d_reg_lsl3(0, 0, 5)
    asm.mov(3, 5)
    asm.b("_hs_b_sift")

    # Sort phase: end = n - 1 down to 1
    asm.label("_hs_sort_init")
    asm.sub_imm(7, 1, 1)  # end
    asm.label("_hs_sort_loop")
    asm.cbz(7, "_hs_done")
    # Swap arr[0] and arr[end]
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 7)
    # Sift down root = 0 in [0..end-1]
    asm.movz(3, 0)
    asm.label("_hs_s_sift")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 7)
    asm.b_cond("ge", "_hs_sort_next")
    asm.mov(5, 3)
    asm.ldr_d_reg_lsl3(0, 0, 5)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s_chk_r")
    asm.mov(5, 4)
    asm.fmov_d(0, 1)
    asm.label("_hs_s_chk_r")
    asm.add_imm(6, 4, 1)
    asm.cmp(6, 7)
    asm.b_cond("ge", "_hs_s_do_swap")
    asm.ldr_d_reg_lsl3(1, 0, 6)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s_do_swap")
    asm.mov(5, 6)
    asm.label("_hs_s_do_swap")
    asm.cmp(5, 3)
    asm.b_cond("eq", "_hs_sort_next")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    asm.ldr_d_reg_lsl3(1, 0, 5)
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.str_d_reg_lsl3(0, 0, 5)
    asm.mov(3, 5)
    asm.b("_hs_s_sift")
    asm.label("_hs_sort_next")
    asm.sub_imm(7, 7, 1)
    asm.b("_hs_sort_loop")

    asm.label("_hs_done")
    asm.ret()


def _emit_bjs_section(asm: Arm64Asm) -> None:
    """Emit Borusyak-Jaravel-Spiess (2024) Imputation DiD + Theorem 3 conservative SEs."""
    asm.label("_run_bjs")
    _ld(asm, 19, S_N)
    _ld(asm, 20, S_T)
    _ld(asm, 21, S_TVALS)
    _ld(asm, 22, S_GUNIT)
    _ld(asm, 23, S_Y)
    _ld(asm, 24, S_UNT)
    _ld(asm, 25, S_CNTI)
    _ld(asm, 26, S_CNTT)

    # Zero cnt_i, cnt_t, alpha, lam
    _zero_dyn_qwords(asm, 25, 19, "bjs_cnti")
    _zero_dyn_qwords(asm, 26, 20, "bjs_cntt")
    _ld(asm, 0, S_ALPHA)
    _zero_dyn_qwords(asm, 0, 19, "bjs_alpha")
    _ld(asm, 0, S_LAM)
    _zero_dyn_qwords(asm, 0, 20, "bjs_lam")

    # Mark untreated Omega_0 (G_i == 0 or t < G_i), count cnt_i, cnt_t, n_treated, max_e
    asm.movz(12, 0)  # n_treated
    asm.movn(13, 0)  # max_e = -1
    asm.movz(9, 0)  # t = 0
    asm.label("_bjs_m_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_m_done")
    asm.ldr_reg_lsl3(10, 21, 9)  # tv = t_vals[t]
    asm.mul(11, 9, 19)  # t * N
    asm.movz(14, 0)  # i = 0
    asm.label("_bjs_m_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_m_t_next")
    asm.ldr_reg_lsl3(15, 22, 14)  # gi = g_unit[i]
    asm.add(16, 11, 14)  # idx = t*N + i
    asm.cbz(15, "_bjs_is_unt")
    asm.cmp(10, 15)
    asm.b_cond("lt", "_bjs_is_unt")
    # Treated
    asm.movz(17, 0)
    asm.strb_reg(17, 24, 16)
    asm.add_imm(12, 12, 1)
    asm.sub(17, 10, 15)  # e = tv - gi
    asm.cmp(17, 13)
    asm.csel(13, 17, 13, "gt")
    asm.b("_bjs_m_i_next")
    asm.label("_bjs_is_unt")
    asm.movz(17, 1)
    asm.strb_reg(17, 24, 16)
    asm.ldr_reg_lsl3(17, 25, 14)
    asm.add_imm(17, 17, 1)
    asm.str_reg_lsl3(17, 25, 14)
    asm.ldr_reg_lsl3(17, 26, 9)
    asm.add_imm(17, 17, 1)
    asm.str_reg_lsl3(17, 26, 9)
    asm.label("_bjs_m_i_next")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_m_i")
    asm.label("_bjs_m_t_next")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_m_t")
    asm.label("_bjs_m_done")

    # Guard: must have at least 1 treated observation
    asm.cbnz(12, "_bjs_has_tr")
    emit_exit(asm, 6)
    asm.label("_bjs_has_tr")

    # Guard: every unit must have at least 1 untreated observation so alpha_i is identified
    asm.movz(14, 0)
    asm.label("_bjs_chk_cnti")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_cnti_ok")
    asm.ldr_reg_lsl3(15, 25, 14)
    asm.cbnz(15, "_bjs_cnti_next")
    emit_exit(asm, 6)
    asm.label("_bjs_cnti_next")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_chk_cnti")
    asm.label("_bjs_cnti_ok")

    _st(asm, 12, S_BJS_NTREAT)
    # Bounds guard: require 0 <= max_e < max_es (unsigned comparison catches negative overflow too)
    _ld(asm, 0, S_MAX_ES)
    asm.cmp(13, 0)
    asm.b_cond("lo", "_bjs_nes_ok")
    emit_exit(asm, 5)
    asm.label("_bjs_nes_ok")
    asm.add_imm(13, 13, 1)  # n_es = max_e + 1
    _st(asm, 13, S_NES)

    # MAP TWFE on Omega_0: 500 iters, tol = 1e-14
    _ld(asm, 27, S_ALPHA)
    # Use x8 for lam pointer (reloaded as needed)
    asm.mov_imm64(7, 500)
    asm.label("_bjs_map_iter")
    asm.ldr_d_lit(6, "c_zero")  # d6 = max_diff
    _ld(asm, 8, S_LAM)

    # Update alpha[i]
    asm.movz(14, 0)
    asm.label("_bjs_a_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_l_init")
    asm.ldr_reg_lsl3(15, 25, 14)  # cnt_i[i]
    asm.cbz(15, "_bjs_a_next")
    asm.ldr_d_lit(0, "c_zero")  # sum
    asm.movz(9, 0)
    asm.label("_bjs_a_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_a_upd")
    asm.mul(16, 9, 19)
    asm.add(16, 16, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_a_t_next")
    asm.ldr_d_reg_lsl3(1, 23, 16)  # Y[t*N+i]
    asm.ldr_d_reg_lsl3(2, 8, 9)  # lam[t]
    asm.fsub_d(1, 1, 2)
    asm.fadd_d(0, 0, 1)
    asm.label("_bjs_a_t_next")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_a_t")
    asm.label("_bjs_a_upd")
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(0, 0, 1)  # na
    asm.ldr_d_reg_lsl3(2, 27, 14)
    asm.fsub_d(3, 0, 2)
    asm.fabs_d(3, 3)
    asm.fmax_d(6, 6, 3)
    asm.str_d_reg_lsl3(0, 27, 14)
    asm.label("_bjs_a_next")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_a_i")

    # Update lam[t]
    asm.label("_bjs_l_init")
    asm.movz(9, 0)
    asm.label("_bjs_l_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_shift")
    asm.ldr_reg_lsl3(15, 26, 9)  # cnt_t[t]
    asm.cbz(15, "_bjs_l_next")
    asm.ldr_d_lit(0, "c_zero")
    asm.mul(11, 9, 19)
    asm.movz(14, 0)
    asm.label("_bjs_l_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_l_upd")
    asm.add(16, 11, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_l_i_next")
    asm.ldr_d_reg_lsl3(1, 23, 16)
    asm.ldr_d_reg_lsl3(2, 27, 14)
    asm.fsub_d(1, 1, 2)
    asm.fadd_d(0, 0, 1)
    asm.label("_bjs_l_i_next")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_l_i")
    asm.label("_bjs_l_upd")
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 8, 9)
    asm.fsub_d(3, 0, 2)
    asm.fabs_d(3, 3)
    asm.fmax_d(6, 6, 3)
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.label("_bjs_l_next")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_l_t")

    # Anchor lam[0] = 0
    asm.label("_bjs_shift")
    asm.ldr_d(5, 8, 0)
    asm.movz(9, 0)
    asm.label("_bjs_sh_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_sh_i_init")
    asm.ldr_d_reg_lsl3(0, 8, 9)
    asm.fsub_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_sh_t")
    asm.label("_bjs_sh_i_init")
    asm.movz(14, 0)
    asm.label("_bjs_sh_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_chk_conv")
    asm.ldr_d_reg_lsl3(0, 27, 14)
    asm.fadd_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 27, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_sh_i")

    asm.label("_bjs_chk_conv")
    asm.ldr_d_lit(5, "c_tol14")
    asm.fcmp_d(6, 5)
    asm.b_cond("mi", "_bjs_map_done")
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_bjs_map_iter")
    # Exhausted 500 MAP iterations: reject if residual max_diff is NaN or >= 1e-10
    asm.ldr_d_lit(5, "c_tol10")
    asm.fcmp_d(6, 5)
    asm.b_cond("mi", "_bjs_map_done")
    emit_exit(asm, 7)
    asm.label("_bjs_map_done")

    # Compute tau[t*N+i] = Y - (alpha[i] + lam[t]), eps = tau on Omega_0, sum_all on Omega_1
    _ld(asm, 6, S_TAU)
    _ld(asm, 7, S_EPS)
    _ld(asm, 8, S_LAM)
    asm.ldr_d_lit(5, "c_zero")  # sum_all
    asm.movz(9, 0)
    asm.label("_bjs_tau_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_tau_done")
    asm.ldr_d_reg_lsl3(2, 8, 9)  # lam[t]
    asm.mul(11, 9, 19)
    asm.movz(14, 0)
    asm.label("_bjs_tau_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_tau_t_next")
    asm.add(16, 11, 14)
    asm.ldr_d_reg_lsl3(0, 23, 16)
    asm.ldr_d_reg_lsl3(1, 27, 14)
    asm.fadd_d(1, 1, 2)
    asm.fsub_d(0, 0, 1)  # r = Y - (alpha + lam)
    asm.str_d_reg_lsl3(0, 6, 16)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_tau_tr")
    asm.str_d_reg_lsl3(0, 7, 16)
    asm.b("_bjs_tau_i_next")
    asm.label("_bjs_tau_tr")
    asm.fadd_d(5, 5, 0)
    asm.ldr_d_lit(1, "c_zero")
    asm.str_d_reg_lsl3(1, 7, 16)
    asm.label("_bjs_tau_i_next")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_tau_i")
    asm.label("_bjs_tau_t_next")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_tau_t")
    asm.label("_bjs_tau_done")

    _ld(asm, 12, S_BJS_NTREAT)
    asm.ucvtf_d_x(0, 12)
    asm.fdiv_d(5, 5, 0)
    _st_d(asm, 5, S_ATT_SIMPLE)

    # Cohort-time demeaned treated residuals for eps on Omega_1 (BJS Theorem 3)
    _ld(asm, 10, S_COHVALS)
    _ld(asm, 11, S_NCOH)
    asm.movz(12, 0)  # c = 0
    asm.label("_bjs_ct_c")
    asm.cmp(12, 11)
    asm.b_cond("ge", "_bjs_ct_done")
    asm.ldr_reg_lsl3(13, 10, 12)  # g = cohort_vals[c]
    asm.movz(9, 0)  # t = 0
    asm.label("_bjs_ct_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_ct_c_next")
    asm.ldr_reg_lsl3(15, 21, 9)  # tv
    asm.cmp(15, 13)
    asm.b_cond("lt", "_bjs_ct_t_next")
    asm.mul(16, 9, 19)  # t*N
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(17, 0)  # count
    asm.movz(14, 0)
    asm.label("_bjs_ct_sum")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_ct_sub_init")
    asm.ldr_reg_lsl3(5, 22, 14)
    asm.cmp(5, 13)
    asm.b_cond("ne", "_bjs_ct_sum_n")
    asm.add(4, 16, 14)
    asm.ldr_d_reg_lsl3(1, 6, 4)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(17, 17, 1)
    asm.label("_bjs_ct_sum_n")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_ct_sum")
    asm.label("_bjs_ct_sub_init")
    asm.cbz(17, "_bjs_ct_t_next")
    asm.ucvtf_d_x(1, 17)
    asm.fdiv_d(0, 0, 1)  # mu
    asm.movz(14, 0)
    asm.label("_bjs_ct_sub")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_ct_t_next")
    asm.ldr_reg_lsl3(5, 22, 14)
    asm.cmp(5, 13)
    asm.b_cond("ne", "_bjs_ct_sub_n")
    asm.add(4, 16, 14)
    asm.ldr_d_reg_lsl3(1, 6, 4)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 7, 4)
    asm.label("_bjs_ct_sub_n")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_ct_sub")
    asm.label("_bjs_ct_t_next")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_ct_t")
    asm.label("_bjs_ct_c_next")
    asm.add_imm(12, 12, 1)
    asm.b("_bjs_ct_c")
    asm.label("_bjs_ct_done")

    # Loop over target = 0 (overall), 1..n_es (horizons e = target - 1)
    asm.movz(27, 0)  # x27 = target
    asm.label("_bjs_tgt_loop")
    _ld(asm, 0, S_NES)
    asm.cmp(27, 0)
    asm.b_cond("gt", "_bjs_all_done")

    # Zero w_mat (T*N), rhs_i (N), rhs_t (T), a_w (N), b_w (T)
    asm.mul(1, 19, 20)
    _ld(asm, 0, S_WMAT)
    _zero_dyn_qwords(asm, 0, 1, "bjs_wm")
    _ld(asm, 0, S_RHSI)
    _zero_dyn_qwords(asm, 0, 19, "bjs_ri")
    _ld(asm, 0, S_RHST)
    _zero_dyn_qwords(asm, 0, 20, "bjs_rt")
    _ld(asm, 0, S_AW)
    _zero_dyn_qwords(asm, 0, 19, "bjs_aw")
    _ld(asm, 0, S_BW)
    _zero_dyn_qwords(asm, 0, 20, "bjs_bw")

    # Count matching treated obs and sum tau
    _ld(asm, 6, S_TAU)
    asm.movz(12, 0)  # cnt_tr
    asm.ldr_d_lit(5, "c_zero")  # s_tau
    asm.sub_imm(13, 27, 1)  # target_e = target - 1
    asm.movz(9, 0)
    asm.label("_bjs_w1_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_w1_done")
    asm.ldr_reg_lsl3(10, 21, 9)  # tv
    asm.mul(11, 9, 19)
    asm.movz(14, 0)
    asm.label("_bjs_w1_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_w1_t_n")
    asm.add(16, 11, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbnz(17, "_bjs_w1_i_n")
    asm.cbz(27, "_bjs_w1_hit")
    asm.ldr_reg_lsl3(15, 22, 14)
    asm.sub(15, 10, 15)
    asm.cmp(15, 13)
    asm.b_cond("ne", "_bjs_w1_i_n")
    asm.label("_bjs_w1_hit")
    asm.add_imm(12, 12, 1)
    asm.ldr_d_reg_lsl3(0, 6, 16)
    asm.fadd_d(5, 5, 0)
    asm.label("_bjs_w1_i_n")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_w1_i")
    asm.label("_bjs_w1_t_n")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_w1_t")
    asm.label("_bjs_w1_done")

    asm.cbz(27, "_bjs_w1_chk_cnt")
    _ld(asm, 3, S_ES_VALS)
    asm.str_reg_lsl3(13, 3, 13)
    asm.label("_bjs_w1_chk_cnt")
    asm.cbz(12, "_bjs_tgt_next")
    asm.ucvtf_d_x(0, 12)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(4, 1, 0)  # d4 = wv = 1 / cnt_tr
    asm.cbz(27, "_bjs_w2_fill")
    asm.fmul_d(5, 5, 4)
    _ld(asm, 3, S_ATT_ES)
    asm.str_d_reg_lsl3(5, 3, 13)

    # Populate w_mat, rhs_i, rhs_t
    asm.label("_bjs_w2_fill")
    _ld(asm, 6, S_WMAT)
    _ld(asm, 7, S_RHSI)
    _ld(asm, 8, S_RHST)
    asm.movz(9, 0)
    asm.label("_bjs_w2_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_w2_done")
    asm.ldr_reg_lsl3(10, 21, 9)
    asm.mul(11, 9, 19)
    asm.movz(14, 0)
    asm.label("_bjs_w2_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_w2_t_n")
    asm.add(16, 11, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbnz(17, "_bjs_w2_i_n")
    asm.cbz(27, "_bjs_w2_hit")
    asm.ldr_reg_lsl3(15, 22, 14)
    asm.sub(15, 10, 15)
    asm.cmp(15, 13)
    asm.b_cond("ne", "_bjs_w2_i_n")
    asm.label("_bjs_w2_hit")
    asm.str_d_reg_lsl3(4, 6, 16)
    asm.ldr_d_reg_lsl3(0, 7, 14)
    asm.fsub_d(0, 0, 4)
    asm.str_d_reg_lsl3(0, 7, 14)
    asm.ldr_d_reg_lsl3(0, 8, 9)
    asm.fsub_d(0, 0, 4)
    asm.str_d_reg_lsl3(0, 8, 9)
    asm.label("_bjs_w2_i_n")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_w2_i")
    asm.label("_bjs_w2_t_n")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_w2_t")
    asm.label("_bjs_w2_done")

    # Solve for (a_w, b_w) on Omega_0 via MAP
    _ld(asm, 4, S_AW)
    _ld(asm, 5, S_BW)
    asm.mov_imm64(3, 500)
    asm.label("_bjs_ws_iter")
    asm.ldr_d_lit(6, "c_zero")  # md

    asm.movz(14, 0)
    asm.label("_bjs_wa_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_wb_init")
    asm.ldr_reg_lsl3(15, 25, 14)
    asm.cbz(15, "_bjs_wa_n")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(9, 0)
    asm.label("_bjs_wa_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_wa_u")
    asm.mul(16, 9, 19)
    asm.add(16, 16, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_wa_tn")
    asm.ldr_d_reg_lsl3(1, 5, 9)
    asm.fadd_d(0, 0, 1)
    asm.label("_bjs_wa_tn")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_wa_t")
    asm.label("_bjs_wa_u")
    asm.ldr_d_reg_lsl3(1, 7, 14)  # rhs_i[i]
    asm.fsub_d(0, 1, 0)
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 4, 14)
    asm.fsub_d(2, 0, 2)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.str_d_reg_lsl3(0, 4, 14)
    asm.label("_bjs_wa_n")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_wa_i")

    asm.label("_bjs_wb_init")
    asm.movz(9, 0)
    asm.label("_bjs_wb_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_wsh")
    asm.ldr_reg_lsl3(15, 26, 9)
    asm.cbz(15, "_bjs_wb_n")
    asm.ldr_d_lit(0, "c_zero")
    asm.mul(11, 9, 19)
    asm.movz(14, 0)
    asm.label("_bjs_wb_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_wb_u")
    asm.add(16, 11, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_wb_in")
    asm.ldr_d_reg_lsl3(1, 4, 14)
    asm.fadd_d(0, 0, 1)
    asm.label("_bjs_wb_in")
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_wb_i")
    asm.label("_bjs_wb_u")
    asm.ldr_d_reg_lsl3(1, 8, 9)  # rhs_t[t]
    asm.fsub_d(0, 1, 0)
    asm.ucvtf_d_x(1, 15)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 5, 9)
    asm.fsub_d(2, 0, 2)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.str_d_reg_lsl3(0, 5, 9)
    asm.label("_bjs_wb_n")
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_wb_t")

    asm.label("_bjs_wsh")
    asm.ldr_d(2, 5, 0)
    asm.movz(9, 0)
    asm.label("_bjs_wsh_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_wsh_i0")
    asm.ldr_d_reg_lsl3(0, 5, 9)
    asm.fsub_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 5, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_wsh_t")
    asm.label("_bjs_wsh_i0")
    asm.movz(14, 0)
    asm.label("_bjs_wsh_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_wchk")
    asm.ldr_d_reg_lsl3(0, 4, 14)
    asm.fadd_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 4, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_wsh_i")

    asm.label("_bjs_wchk")
    asm.ldr_d_lit(2, "c_tol14")
    asm.fcmp_d(6, 2)
    asm.b_cond("mi", "_bjs_ws_done")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_bjs_ws_iter")
    asm.ldr_d_lit(2, "c_tol10")
    asm.fcmp_d(6, 2)
    asm.b_cond("mi", "_bjs_ws_done")
    emit_exit(asm, 7)
    asm.label("_bjs_ws_done")

    # var_sum = sum_i (sum_t v_{it} * eps_{it})^2
    _ld(asm, 7, S_EPS)
    asm.ldr_d_lit(5, "c_zero")  # var_sum
    asm.movz(14, 0)
    asm.label("_bjs_var_i")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_bjs_var_done")
    asm.ldr_d_lit(0, "c_zero")  # sc
    asm.ldr_d_reg_lsl3(3, 4, 14)  # a_w[i]
    asm.movz(9, 0)
    asm.label("_bjs_var_t")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bjs_var_i_add")
    asm.mul(16, 9, 19)
    asm.add(16, 16, 14)
    asm.ldrb_reg(17, 24, 16)
    asm.cbz(17, "_bjs_var_tr")
    asm.ldr_d_reg_lsl3(1, 5, 9)  # b_w[t]
    asm.fadd_d(1, 1, 3)  # v = a_w[i] + b_w[t]
    asm.b("_bjs_var_mul")
    asm.label("_bjs_var_tr")
    asm.ldr_d_reg_lsl3(1, 6, 16)  # w_mat[t*N+i]
    asm.label("_bjs_var_mul")
    asm.ldr_d_reg_lsl3(2, 7, 16)  # eps[t*N+i]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_bjs_var_t")
    asm.label("_bjs_var_i_add")
    asm.fmadd_d(5, 0, 0, 5)
    asm.add_imm(14, 14, 1)
    asm.b("_bjs_var_i")
    asm.label("_bjs_var_done")

    asm.fsqrt_d(5, 5)
    asm.cbnz(27, "_bjs_store_es_se")
    _st_d(asm, 5, S_SE_SIMPLE)
    asm.b("_bjs_tgt_next")
    asm.label("_bjs_store_es_se")
    _ld(asm, 3, S_SE_ES)
    asm.str_d_reg_lsl3(5, 3, 13)

    asm.label("_bjs_tgt_next")
    asm.add_imm(27, 27, 1)
    asm.b("_bjs_tgt_loop")

    asm.label("_bjs_all_done")
    asm.movz(0, 0)
    _st(asm, 0, S_M)
    _st(asm, 0, S_BBOOT)
    asm.ldr_d_lit(0, "c_zero")
    _st_d(asm, 0, S_CBAND)
    asm.b("_finish_and_print")


def build_stagdid_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # FP64 constants in rodata
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_neg_one", -1.0)
    asm.add_f64_const("c_eps18", 1e-18)
    asm.add_f64_const("c_tol10", 1e-10)
    asm.add_f64_const("c_tol13", 1e-13)
    asm.add_f64_const("c_tol14", 1e-14)
    asm.add_f64_const("c_q95", 0.95)
    asm.add_f64_const("c_1000", 1000.0)
    asm.add_f64_const("c_clamp_lo", -30.0)
    asm.add_f64_const("c_clamp_hi", 30.0)
    asm.add_f64_const("c_mammen_lo", MAMMEN_LO)
    asm.add_f64_const("c_mammen_hi", MAMMEN_HI)

    # ======================== ENTRY POINT ========================
    asm.label("_start")
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    # Allocate stack state frame without ever emitting `mov x*, sp`
    asm.sub_imm(SP, SP, STATE_FRAME)
    asm.add_imm(STATE, SP, 16)

    asm.mov(25, 0)  # save argc
    asm.mov(26, 1)  # save argv

    # Open & mmap argv[1]
    asm.ldr(0, 26, 8)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    _st(asm, 0, S_FILE_PTR)
    _st(asm, 1, S_FILE_SIZE)
    asm.mov(19, 0)  # x19 = header ptr

    # Validate magic "C2SDID01"
    asm.ldr(2, 19, 0)
    asm.mov_imm64(3, MAGIC_U64)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)
    asm.label("_magic_ok")

    # Load header fields
    asm.ldr(2, 19, 8)
    _st(asm, 2, S_N)
    asm.ldr(3, 19, 16)
    _st(asm, 3, S_T)
    asm.ldr(4, 19, 24)
    _st(asm, 4, S_K)
    asm.ldr(5, 19, 32)
    _st(asm, 5, S_NCOH)
    asm.ldr(6, 19, 40)
    _st(asm, 6, S_BBOOT)
    asm.ldr(7, 19, 48)
    _st(asm, 7, S_SEED)
    asm.ldr(8, 19, 56)
    _st(asm, 8, S_FLAGS)

    # Optional CLI overrides: argv[2] = flags, argv[3] = B_boot
    asm.cmp_imm(25, 3)
    asm.b_cond("lt", "_no_cli_flags")
    asm.ldr(0, 26, 16)
    asm.bl("_parse_u64")
    _st(asm, 0, S_FLAGS)
    asm.label("_no_cli_flags")

    asm.cmp_imm(25, 4)
    asm.b_cond("lt", "_no_cli_boot")
    asm.ldr(0, 26, 24)
    asm.bl("_parse_u64")
    _st(asm, 0, S_BBOOT)
    asm.label("_no_cli_boot")

    # Decode flags bits: est = flags & 3, notyet = (flags >> 2) & 1, boot_type = (flags >> 3) & 1
    _ld(asm, 8, S_FLAGS)
    asm.ubfx(9, 8, 0, 2)
    _st(asm, 9, S_EST)
    asm.ubfx(10, 8, 2, 1)
    _st(asm, 10, S_NOTYET)
    asm.ubfx(11, 8, 3, 1)
    _st(asm, 11, S_BOOTTYPE)

    # Derived dimensions + strict header & payload-length validation
    _ld(asm, 2, S_N)
    _ld(asm, 3, S_T)
    _ld(asm, 4, S_K)
    _ld(asm, 5, S_NCOH)
    _ld(asm, 6, S_BBOOT)

    # Require: 1 <= N <= MAX_N_UNITS, 2 <= T <= MAX_T_PERIODS, K <= 15,
    #          1 <= n_cohorts <= MAX_N_COHORTS, B_boot <= MAX_B_BOOT
    asm.cbz(2, "_hdr_bad")
    asm.mov_imm64(13, MAX_N_UNITS)
    asm.cmp(2, 13)
    asm.b_cond("hi", "_hdr_bad")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_hdr_bad")
    asm.mov_imm64(13, MAX_T_PERIODS)
    asm.cmp(3, 13)
    asm.b_cond("hi", "_hdr_bad")
    asm.cmp_imm(4, MAX_K_COVS)
    asm.b_cond("hi", "_hdr_bad")
    asm.cbz(5, "_hdr_bad")
    asm.mov_imm64(13, MAX_N_COHORTS)
    asm.cmp(5, 13)
    asm.b_cond("hi", "_hdr_bad")
    asm.mov_imm64(13, MAX_B_BOOT)
    asm.cmp(6, 13)
    asm.b_cond("hi", "_hdr_bad")

    # Exact payload byte check: expected = 64 + 8 * (T + n_cohorts + N + T*N + K*N)
    # Safe from uint64 overflow under the strict bounds above.
    asm.add(13, 3, 5)  # T + n_cohorts
    asm.add(13, 13, 2)  # + N
    asm.mul(14, 3, 2)  # T * N
    asm.add(13, 13, 14)
    asm.mul(14, 4, 2)  # K * N
    asm.add(13, 13, 14)
    asm.lsl_imm(13, 13, 3)  # * 8
    asm.add_imm(13, 13, 64)  # + 64 header bytes
    _ld(asm, 14, S_FILE_SIZE)
    asm.cmp(14, 13)
    asm.b_cond("hs", "_hdr_ok")
    asm.label("_hdr_bad")
    emit_exit(asm, 5)
    asm.label("_hdr_ok")

    # P_dim = (est == 0) ? 1 : (K + 1)
    asm.add_imm(12, 4, 1)
    asm.movz(13, 1)
    asm.cmp_imm(9, 0)
    asm.csel(12, 13, 12, "eq")
    _st(asm, 12, S_PDIM)

    # M = n_cohorts * (T - 1)
    asm.sub_imm(13, 3, 1)
    asm.mul(14, 5, 13)
    _st(asm, 14, S_M)

    # N_pad = (N + 1) & ~1
    asm.add_imm(15, 2, 1)
    asm.movn(16, 1)  # ~1
    asm.and_reg(15, 15, 16)
    _st(asm, 15, S_NPAD)

    # max_es = 2 * T + 4
    asm.lsl_imm(16, 3, 1)
    asm.add_imm(16, 16, 4)
    _st(asm, 16, S_MAX_ES)

    # invN = 1.0 / float(N)
    asm.ucvtf_d_x(0, 2)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    _st_d(asm, 0, S_INVN)

    # Set input pointers inside mmap'd file
    asm.add_imm(10, 19, 64)
    _st(asm, 10, S_TVALS)
    asm.add(10, 10, 3, shift_lsl=3)
    _st(asm, 10, S_COHVALS)
    asm.add(10, 10, 5, shift_lsl=3)
    _st(asm, 10, S_GUNIT)
    asm.add(10, 10, 2, shift_lsl=3)
    _st(asm, 10, S_Y)
    asm.mul(11, 3, 2)
    asm.add(10, 10, 11, shift_lsl=3)
    _st(asm, 10, S_X)

    # Reject any non-finite (NaN / +/-Inf) entries in contiguous Y (T*N) + X (K*N) with exit 6.
    # Preserves x2=N, x3=T, x5=n_cohorts, x14=M, x15=N_pad, x16=max_es.
    _ld(asm, 9, S_Y)
    _ld(asm, 10, S_K)
    asm.add(10, 3, 10)  # T + K
    asm.mul(10, 10, 2)  # (T + K) * N >= 2
    asm.mov_imm64(11, 0xFFE0000000000000)
    asm.label("_fin_chk")
    asm.ldr(12, 9, 0)
    asm.lsl_imm(12, 12, 1)
    asm.cmp(12, 11)
    asm.b_cond("lo", "_fin_ok")
    emit_exit(asm, 6)
    asm.label("_fin_ok")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_fin_chk")

    # ======================== DYNAMIC WORKSPACE LAYOUT ========================
    # Compute byte offset cursor in x10 (all 16-byte aligned)
    asm.movz(10, 0)

    def _alloc_slot(slot_off: int, bytes_reg: int) -> None:
        _st(asm, 10, slot_off)
        asm.add(10, 10, bytes_reg)
        asm.add_imm(10, 10, 15)
        asm.movn(17, 15)
        asm.and_reg(10, 10, 17)

    # x2=N, x3=T, x5=n_cohorts, x14=M, x15=N_pad, x16=max_es
    asm.lsl_imm(11, 14, 3)  # M * 8
    _alloc_slot(S_ATT_GT, 11)
    _alloc_slot(S_SE_GT, 11)
    asm.mul(12, 14, 15)
    asm.lsl_imm(12, 12, 3)  # M * N_pad * 8
    _alloc_slot(S_INF_GT, 12)
    _alloc_slot(S_CELL_G, 11)
    _alloc_slot(S_CELL_T, 11)
    asm.lsl_imm(12, 5, 3)  # n_cohorts * 8
    _alloc_slot(S_COH_P, 12)
    asm.lsl_imm(12, 15, 3)  # N_pad * 8
    _alloc_slot(S_DY, 12)
    _alloc_slot(S_M0, 12)
    _alloc_slot(S_WIPT, 12)
    _alloc_slot(S_GIND, 12)
    _alloc_slot(S_CIND, 12)
    _alloc_slot(S_IF_SIMPLE, 12)
    asm.lsl_imm(12, 16, 3)  # max_es * 8
    _alloc_slot(S_ES_VALS, 12)
    _alloc_slot(S_ATT_ES, 12)
    _alloc_slot(S_SE_ES, 12)
    asm.mul(12, 16, 15)
    asm.lsl_imm(12, 12, 3)  # max_es * N_pad * 8
    _alloc_slot(S_PSI_ES, 12)
    asm.lsl_imm(12, 15, 5)  # 4 * N_pad * 8
    _alloc_slot(S_WBUF, 12)
    _ld(asm, 12, S_BBOOT)
    asm.add_imm(12, 12, 4)
    asm.lsl_imm(12, 12, 3)  # (B_boot + 4) * 8
    _alloc_slot(S_SUPT, 12)
    asm.mov_imm64(12, M_TOTAL_BYTES)
    _alloc_slot(S_MAT, 12)

    # BJS arrays (T*N bytes + T*N*8 x3 + N*8 x4 + T*8 x4)
    asm.mul(11, 3, 2)  # T * N
    _alloc_slot(S_UNT, 11)
    asm.lsl_imm(12, 2, 3)  # N * 8
    _alloc_slot(S_CNTI, 12)
    asm.lsl_imm(13, 3, 3)  # T * 8
    _alloc_slot(S_CNTT, 13)
    _alloc_slot(S_ALPHA, 12)
    _alloc_slot(S_LAM, 13)
    asm.lsl_imm(11, 11, 3)  # T * N * 8
    _alloc_slot(S_TAU, 11)
    _alloc_slot(S_EPS, 11)
    _alloc_slot(S_WMAT, 11)
    _alloc_slot(S_RHSI, 12)
    _alloc_slot(S_RHST, 13)
    _alloc_slot(S_AW, 12)
    _alloc_slot(S_BW, 13)

    # Page-align workspace size up to 16 KiB
    asm.mov_imm64(11, 0x3FFF)
    asm.add(10, 10, 11)
    asm.movn(11, 0x3FFF)
    asm.and_reg(10, 10, 11)
    _st(asm, 10, S_WS_SIZE)
    emit_mmap_anon(asm, 10, 11)
    _st(asm, 11, S_WS_PTR)

    # Relocate all workspace pointers
    for off in range(WS_FIRST, WS_LAST + 1, 8):
        _ld(asm, 12, off)
        asm.add(12, 12, 11)
        _st(asm, 12, off)

    # ======================== START COMPUTE TIMER ========================
    asm.mrs_cntvct(9)
    _st(asm, 9, S_T0_TICKS)

    # Dispatch BJS mode if est == 3
    _ld(asm, 9, S_EST)
    asm.cmp_imm(9, 3)
    asm.b_cond("eq", "_run_bjs")

    # ======================== CS21: COHORT PROBABILITIES ========================
    _ld(asm, 19, S_N)
    _ld(asm, 20, S_T)
    _ld(asm, 21, S_NCOH)
    _ld(asm, 22, S_COHVALS)
    _ld(asm, 23, S_GUNIT)
    _ld(asm, 24, S_COH_P)
    _ld_d(asm, 8, S_INVN)  # d8 = 1/N (kept across CS21 loops!)

    asm.movz(9, 0)  # c = 0
    asm.label("_cp_c")
    asm.cmp(9, 21)
    asm.b_cond("ge", "_cp_done")
    asm.ldr_reg_lsl3(10, 22, 9)  # g
    asm.movz(11, 0)  # cnt
    asm.movz(12, 0)  # i
    asm.label("_cp_i")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_cp_store")
    asm.ldr_reg_lsl3(13, 23, 12)
    asm.cmp(13, 10)
    asm.b_cond("ne", "_cp_in")
    asm.add_imm(11, 11, 1)
    asm.label("_cp_in")
    asm.add_imm(12, 12, 1)
    asm.b("_cp_i")
    asm.label("_cp_store")
    # Guard against empty cohort (prevents division by zero in 1 / pG)
    asm.cbnz(11, "_cp_nonempty")
    emit_exit(asm, 6)
    asm.label("_cp_nonempty")
    asm.ucvtf_d_x(0, 11)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_cp_c")
    asm.label("_cp_done")

    # ======================== CS21: CELL LOOP (g, t) ========================
    asm.movz(0, 0)
    _st(asm, 0, S_CELL_IDX)
    asm.movz(25, 0)  # x25 = c (cohort index)
    asm.label("_cs_c_loop")
    _ld(asm, 21, S_NCOH)
    asm.cmp(25, 21)
    asm.b_cond("ge", "_cs_cells_done")

    _ld(asm, 22, S_COHVALS)
    asm.ldr_reg_lsl3(26, 22, 25)  # x26 = g
    _ld(asm, 24, S_COH_P)
    asm.ldr_d_reg_lsl3(9, 24, 25)  # d9 = pG
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(10, 0, 9)  # d10 = inv_pG

    # Fill G_ind[0..N-1]
    _ld(asm, 23, S_GUNIT)
    _ld(asm, 10, S_GIND)
    asm.movz(12, 0)
    asm.label("_gi_loop")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_gi_done")
    asm.ldr_reg_lsl3(13, 23, 12)
    asm.cmp(13, 26)
    asm.cset(14, "eq")
    asm.strb_reg(14, 10, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_gi_loop")
    asm.label("_gi_done")

    # Find g_base_ti where t_vals[ti] == g - 1 -> x27 (fail with code 6 if absent)
    asm.sub_imm(11, 26, 1)
    _ld(asm, 10, S_TVALS)
    asm.movn(27, 0)  # sentinel = -1 (not found)
    asm.movz(12, 0)
    asm.label("_gb_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_gb_done")
    asm.ldr_reg_lsl3(13, 10, 12)
    asm.cmp(13, 11)
    asm.b_cond("ne", "_gb_next")
    asm.mov(27, 12)
    asm.b("_gb_done")
    asm.label("_gb_next")
    asm.add_imm(12, 12, 1)
    asm.b("_gb_loop")
    asm.label("_gb_done")
    asm.cmn_imm(27, 1)
    asm.b_cond("ne", "_gb_ok")
    emit_exit(asm, 6)
    asm.label("_gb_ok")

    # Inner time loop ti = 1..T-1 (stored in x21 during inner loop)
    asm.movz(21, 1)
    asm.label("_cs_t_loop")
    asm.cmp(21, 20)
    asm.b_cond("ge", "_cs_c_next")

    _ld(asm, 10, S_TVALS)
    asm.ldr_reg_lsl3(11, 10, 21)  # x11 = tv = t_vals[ti]
    asm.sub_imm(12, 21, 1)  # ti - 1
    asm.cmp(11, 26)
    asm.csel(12, 27, 12, "ge")  # x12 = bi = (tv >= g) ? g_base_ti : (ti - 1)

    _ld(asm, 13, S_CELL_IDX)
    _ld(asm, 14, S_CELL_G)
    asm.str_reg_lsl3(26, 14, 13)
    _ld(asm, 14, S_CELL_T)
    asm.str_reg_lsl3(11, 14, 13)

    # dY[i] = Y[ti*N + i] - Y[bi*N + i]
    _ld(asm, 14, S_Y)
    asm.mul(15, 21, 19)
    asm.add(15, 14, 15, shift_lsl=3)  # Yt
    asm.mul(16, 12, 19)
    asm.add(16, 14, 16, shift_lsl=3)  # Yb
    _ld(asm, 17, S_DY)
    asm.movz(9, 0)
    asm.label("_dy_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_dy_done")
    asm.ldr_d_reg_lsl3(0, 15, 9)
    asm.ldr_d_reg_lsl3(1, 16, 9)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 17, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_dy_loop")
    asm.label("_dy_done")

    # Control mask C_ind[0..N-1] and count nC in x15
    asm.cmp(11, 26)
    asm.csel(11, 11, 26, "gt")  # x11 = cutoff = max(tv, g)
    _ld(asm, 12, S_NOTYET)
    _ld(asm, 14, S_CIND)
    _ld(asm, 23, S_GUNIT)
    asm.movz(15, 0)  # nC
    asm.movz(9, 0)
    asm.label("_ci_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_ci_done")
    asm.ldr_reg_lsl3(16, 23, 9)
    asm.cbz(16, "_ci_yes")
    asm.cbz(12, "_ci_no")
    asm.cmp(16, 11)
    asm.b_cond("gt", "_ci_yes")
    asm.label("_ci_no")
    asm.movz(17, 0)
    asm.b("_ci_st")
    asm.label("_ci_yes")
    asm.movz(17, 1)
    asm.add_imm(15, 15, 1)
    asm.label("_ci_st")
    asm.strb_reg(17, 14, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_ci_loop")
    asm.label("_ci_done")

    # Guard empty control group (prevents division by zero in 1 / pC)
    asm.cbnz(15, "_ci_nonempty")
    emit_exit(asm, 6)
    asm.label("_ci_nonempty")

    # d11 = pC = nC / N, d12 = inv_pC = 1 / pC
    asm.ucvtf_d_x(11, 15)
    asm.fmul_d(11, 11, 8)
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(12, 0, 11)

    # inf_m ptr -> x22 = S_INF_GT + cell_idx * N_pad * 8
    _ld(asm, 13, S_CELL_IDX)
    _ld(asm, 14, S_NPAD)
    asm.mul(16, 13, 14)
    _ld(asm, 22, S_INF_GT)
    asm.add(22, 22, 16, shift_lsl=3)

    # Dispatch estimator: 0 (or K==0) -> uncond, 1 -> reg, 2 -> drimp
    _ld(asm, 9, S_EST)
    _ld(asm, 10, S_K)
    asm.cbz(9, "_est_uncond")
    asm.cbz(10, "_est_uncond")
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_est_reg")
    asm.b("_est_drimp")

    # -------------------- ESTIMATOR 0: UNCONDITIONAL --------------------
    asm.label("_est_uncond")
    _ld(asm, 10, S_GIND)
    _ld(asm, 14, S_CIND)
    _ld(asm, 17, S_DY)
    asm.ldr_d_lit(0, "c_zero")  # sG
    asm.ldr_d_lit(1, "c_zero")  # sC
    asm.movz(9, 0)
    asm.label("_u_s1")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_u_s1_done")
    asm.ldr_d_reg_lsl3(2, 17, 9)
    asm.ldrb_reg(16, 10, 9)
    asm.cbz(16, "_u_s1_c")
    asm.fadd_d(0, 0, 2)
    asm.label("_u_s1_c")
    asm.ldrb_reg(16, 14, 9)
    asm.cbz(16, "_u_s1_n")
    asm.fadd_d(1, 1, 2)
    asm.label("_u_s1_n")
    asm.add_imm(9, 9, 1)
    asm.b("_u_s1")
    asm.label("_u_s1_done")

    # muG = sG * invN * inv_pG, muC = sC * invN * inv_pC
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 10)  # d0 = muG
    asm.fmul_d(1, 1, 8)
    asm.fmul_d(1, 1, 12)  # d1 = muC
    asm.fsub_d(2, 0, 1)  # d2 = att
    _ld(asm, 13, S_CELL_IDX)
    _ld(asm, 16, S_ATT_GT)
    asm.str_d_reg_lsl3(2, 16, 13)

    asm.ldr_d_lit(5, "c_zero")  # ss
    asm.movz(9, 0)
    asm.label("_u_if")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_u_if_done")
    asm.ldr_d_lit(3, "c_zero")  # v
    asm.ldr_d_reg_lsl3(4, 17, 9)  # dY[i]
    asm.ldrb_reg(16, 10, 9)
    asm.cbz(16, "_u_if_c")
    asm.fsub_d(6, 4, 0)
    asm.fmadd_d(3, 10, 6, 3)
    asm.label("_u_if_c")
    asm.ldrb_reg(16, 14, 9)
    asm.cbz(16, "_u_if_st")
    asm.fsub_d(6, 4, 1)
    asm.fmsub_d(3, 12, 6, 3)
    asm.label("_u_if_st")
    asm.str_d_reg_lsl3(3, 22, 9)
    asm.fmadd_d(5, 3, 3, 5)
    asm.add_imm(9, 9, 1)
    asm.b("_u_if")
    asm.label("_u_if_done")
    asm.fmul_d(5, 5, 8)
    asm.fmul_d(5, 5, 8)
    asm.fsqrt_d(5, 5)
    _ld(asm, 16, S_SE_GT)
    asm.str_d_reg_lsl3(5, 16, 13)
    asm.b("_cs_t_next")

    # -------------------- ESTIMATOR 1: REGRESSION ADJUSTMENT --------------------
    asm.label("_est_reg")
    _mat_addr(asm, 0, M_A)
    _zero_bytes(asm, 0, 256, "reg_xtx")
    _mat_addr(asm, 0, M_B)
    _zero_bytes(asm, 0, 16, "reg_xty")
    _mat_addr(asm, 0, M_M1)
    _zero_bytes(asm, 0, 16, "reg_m1")

    _ld(asm, 24, S_PDIM)  # x24 = P_dim
    asm.movz(9, 0)  # i = 0
    asm.label("_reg_acc_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_reg_acc_done")
    _ld(asm, 10, S_GIND)
    _ld(asm, 14, S_CIND)
    asm.ldrb_reg(11, 10, 9)  # gi
    asm.ldrb_reg(12, 14, 9)  # ci
    asm.orr_reg(13, 11, 12)
    asm.cbz(13, "_reg_acc_in")

    # Build xi[0..P_dim-1] in M_XI
    _mat_addr(asm, 15, M_XI)
    asm.ldr_d_lit(0, "c_one")
    asm.str_d(0, 15, 0)
    _ld(asm, 16, S_X)
    asm.movz(17, 1)  # a = 1..P_dim-1
    asm.label("_reg_xi")
    asm.cmp(17, 24)
    asm.b_cond("ge", "_reg_xi_done")
    asm.sub_imm(6, 17, 1)
    asm.mul(6, 6, 19)
    asm.add(6, 6, 9)
    asm.ldr_d_reg_lsl3(0, 16, 6)
    asm.str_d_reg_lsl3(0, 15, 17)
    asm.add_imm(17, 17, 1)
    asm.b("_reg_xi")
    asm.label("_reg_xi_done")

    asm.cbz(12, "_reg_chk_g")
    _ld(asm, 17, S_DY)
    asm.ldr_d_reg_lsl3(2, 17, 9)  # dY[i]
    _mat_addr(asm, 6, M_A)
    _mat_addr(asm, 7, M_B)
    asm.movz(4, 0)  # a
    asm.label("_reg_ca")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_chk_g")
    asm.ldr_d_reg_lsl3(0, 15, 4)  # xi[a]
    asm.ldr_d_reg_lsl3(1, 7, 4)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 7, 4)
    asm.mul(3, 4, 24)
    asm.movz(5, 0)  # b
    asm.label("_reg_cb")
    asm.cmp(5, 24)
    asm.b_cond("ge", "_reg_ca_n")
    asm.ldr_d_reg_lsl3(1, 15, 5)
    asm.add(2, 3, 5)
    asm.ldr_d_reg_lsl3(3, 6, 2)
    asm.fmadd_d(3, 0, 1, 3)
    asm.str_d_reg_lsl3(3, 6, 2)
    asm.add_imm(5, 5, 1)
    asm.b("_reg_cb")
    asm.label("_reg_ca_n")
    asm.add_imm(4, 4, 1)
    asm.b("_reg_ca")

    asm.label("_reg_chk_g")
    asm.cbz(11, "_reg_acc_in")
    _mat_addr(asm, 7, M_M1)
    asm.movz(4, 0)
    asm.label("_reg_ga")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_acc_in")
    asm.ldr_d_reg_lsl3(0, 15, 4)
    asm.ldr_d_reg_lsl3(1, 7, 4)
    asm.fmadd_d(1, 10, 0, 1)  # M1[a] += inv_pG * xi[a]
    asm.str_d_reg_lsl3(1, 7, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_reg_ga")

    asm.label("_reg_acc_in")
    asm.add_imm(9, 9, 1)
    asm.b("_reg_acc_i")
    asm.label("_reg_acc_done")

    # Scale M1 *= invN and EXX = XtX * invN
    _mat_addr(asm, 6, M_A)
    _mat_addr(asm, 7, M_EXX)
    _mat_addr(asm, 15, M_M1)
    asm.movz(4, 0)
    asm.label("_reg_sc_a")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_sc_done")
    asm.ldr_d_reg_lsl3(0, 15, 4)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 15, 4)
    asm.mul(3, 4, 24)
    asm.movz(5, 0)
    asm.label("_reg_sc_b")
    asm.cmp(5, 24)
    asm.b_cond("ge", "_reg_sc_an")
    asm.add(2, 3, 5)
    asm.ldr_d_reg_lsl3(0, 6, 2)
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 7, 2)
    asm.add_imm(5, 5, 1)
    asm.b("_reg_sc_b")
    asm.label("_reg_sc_an")
    asm.add_imm(4, 4, 1)
    asm.b("_reg_sc_a")
    asm.label("_reg_sc_done")

    # beta = solve_linear(P_dim, M_A, M_B, M_SOL)
    asm.mov(0, 24)
    _mat_addr(asm, 1, M_A)
    _mat_addr(asm, 2, M_B)
    _mat_addr(asm, 3, M_SOL)
    asm.bl("_solve_linear")
    asm.cbz(0, "_reg_sl_ok")
    emit_exit(asm, 6)
    asm.label("_reg_sl_ok")

    # EXX_inv = invert_matrix(P_dim, M_EXX, M_EXXINV)
    asm.mov(0, 24)
    _mat_addr(asm, 1, M_EXX)
    _mat_addr(asm, 2, M_EXXINV)
    asm.bl("_invert_matrix")
    asm.cbz(0, "_reg_im_ok")
    emit_exit(asm, 6)
    asm.label("_reg_im_ok")

    # proj = EXX_inv * M1
    _mat_addr(asm, 6, M_EXXINV)
    _mat_addr(asm, 7, M_M1)
    _mat_addr(asm, 15, M_PROJ)
    asm.movz(4, 0)
    asm.label("_reg_pa")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_p_done")
    asm.ldr_d_lit(0, "c_zero")
    asm.mul(3, 4, 24)
    asm.movz(5, 0)
    asm.label("_reg_pb")
    asm.cmp(5, 24)
    asm.b_cond("ge", "_reg_pa_st")
    asm.add(2, 3, 5)
    asm.ldr_d_reg_lsl3(1, 6, 2)
    asm.ldr_d_reg_lsl3(2, 7, 5)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_reg_pb")
    asm.label("_reg_pa_st")
    asm.str_d_reg_lsl3(0, 15, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_reg_pa")
    asm.label("_reg_p_done")

    # Compute m0[i] and att_sum
    _mat_addr(asm, 6, M_SOL)
    _ld(asm, 16, S_X)
    _ld(asm, 17, S_DY)
    _ld(asm, 7, S_M0)
    _ld(asm, 10, S_GIND)
    asm.ldr_d_lit(5, "c_zero")  # att_sum
    asm.movz(9, 0)
    asm.label("_reg_m0_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_reg_m0_done")
    asm.ldr_d(0, 6, 0)  # beta[0]
    asm.movz(4, 1)
    asm.label("_reg_m0_k")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_m0_st")
    asm.sub_imm(3, 4, 1)
    asm.mul(3, 3, 19)
    asm.add(3, 3, 9)
    asm.ldr_d_reg_lsl3(1, 16, 3)
    asm.ldr_d_reg_lsl3(2, 6, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(4, 4, 1)
    asm.b("_reg_m0_k")
    asm.label("_reg_m0_st")
    asm.str_d_reg_lsl3(0, 7, 9)
    asm.ldrb_reg(11, 10, 9)
    asm.cbz(11, "_reg_m0_in")
    asm.ldr_d_reg_lsl3(1, 17, 9)
    asm.fsub_d(1, 1, 0)
    asm.fmadd_d(5, 10, 1, 5)
    asm.label("_reg_m0_in")
    asm.add_imm(9, 9, 1)
    asm.b("_reg_m0_i")
    asm.label("_reg_m0_done")

    asm.fmul_d(5, 5, 8)  # d5 = att
    _ld(asm, 13, S_CELL_IDX)
    _ld(asm, 11, S_ATT_GT)
    asm.str_d_reg_lsl3(5, 11, 13)

    # Compute REG influence function + SE
    _mat_addr(asm, 15, M_PROJ)
    _ld(asm, 14, S_CIND)
    asm.ldr_d_lit(6, "c_zero")  # ss
    asm.movz(9, 0)
    asm.label("_reg_if_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_reg_if_done")
    asm.ldr_d_lit(3, "c_zero")  # v
    asm.ldr_d_reg_lsl3(0, 17, 9)
    asm.ldr_d_reg_lsl3(1, 7, 9)
    asm.fsub_d(4, 0, 1)  # d4 = res = dY - m0
    asm.ldrb_reg(11, 10, 9)
    asm.cbz(11, "_reg_if_c")
    asm.fsub_d(0, 4, 5)
    asm.fmadd_d(3, 10, 0, 3)
    asm.label("_reg_if_c")
    asm.ldrb_reg(12, 14, 9)
    asm.cbz(12, "_reg_if_st")
    asm.ldr_d(0, 15, 0)  # proj[0]
    asm.movz(4, 1)
    asm.label("_reg_if_k")
    asm.cmp(4, 24)
    asm.b_cond("ge", "_reg_if_sub")
    asm.sub_imm(2, 4, 1)
    asm.mul(2, 2, 19)
    asm.add(2, 2, 9)
    asm.ldr_d_reg_lsl3(1, 16, 2)
    asm.ldr_d_reg_lsl3(2, 15, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(4, 4, 1)
    asm.b("_reg_if_k")
    asm.label("_reg_if_sub")
    asm.fmsub_d(3, 4, 0, 3)
    asm.label("_reg_if_st")
    asm.str_d_reg_lsl3(3, 22, 9)
    asm.fmadd_d(6, 3, 3, 6)
    asm.add_imm(9, 9, 1)
    asm.b("_reg_if_i")
    asm.label("_reg_if_done")
    asm.fmul_d(6, 6, 8)
    asm.fmul_d(6, 6, 8)
    asm.fsqrt_d(6, 6)
    _ld(asm, 11, S_SE_GT)
    asm.str_d_reg_lsl3(6, 11, 13)
    asm.b("_cs_t_next")

    # -------------------- ESTIMATOR 2: DRIMP (IPT + WLS) --------------------
    asm.label("_est_drimp")
    _ld(asm, 24, S_PDIM)
    _mat_addr(asm, 0, M_GAMMA)
    _zero_dyn_qwords(asm, 0, 24, "dr_g0")

    # Hoist loop-invariant pointers and constants across all NR iterations
    _ld(asm, 10, S_GIND)
    _ld(asm, 14, S_CIND)
    _ld(asm, 16, S_X)
    _mat_addr(asm, 15, M_XI)
    _mat_addr(asm, 8, M_GAMMA)
    _mat_addr(asm, 7, M_GRAD)
    _mat_addr(asm, 6, M_H)
    asm.ldr_d_lit(15, "c_one")  # d15 = 1.0 (preserved across _exp_f64)
    asm.str_d(15, 15, 0)  # xi[0] = 1.0 (constant across all units & iters)

    # Newton-Raphson IPT loop (up to 50 iterations)
    asm.movz(23, 50)
    asm.label("_dr_nr_iter")
    # Zero only P_dim grad entries and P_dim*P_dim H entries (uses x14/x15/x17 -> save/restore or inline)
    asm.mov(0, 7)
    asm.mov(1, 24)
    asm.movz(2, 0)
    asm.label("_dr_zgrad")
    asm.str(2, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_dr_zgrad")

    asm.mov(0, 6)
    asm.mul(1, 24, 24)
    asm.label("_dr_zh")
    asm.str(2, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_dr_zh")

    asm.ldr_d(14, 8, 0)  # d14 = gamma[0] (hoisted for this NR iter)
    asm.movz(9, 0)  # i = 0
    asm.label("_dr_nr_i")
    asm.ldrb_reg(11, 10, 9)
    asm.ldrb_reg(12, 14, 9)
    asm.orr_reg(13, 11, 12)
    asm.cbz(13, "_dr_nr_in")

    # Build xi[1..P-1] & eta = gamma[0] + sum_{k=1}^{P-1} x_{k,i} * gamma[k]
    asm.fmov_d(0, 14)  # d0 = eta = gamma[0]
    asm.movz(4, 1)
    asm.mov(2, 9)  # x2 = (a - 1) * N + i, starts at i
    asm.label("_dr_xi")
    asm.ldr_d_reg_lsl3(1, 16, 2)
    asm.str_d_reg_lsl3(1, 15, 4)
    asm.ldr_d_reg_lsl3(2, 8, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(2, 2, 19)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_xi")

    asm.cbz(11, "_dr_nr_ctrl")
    # Treated: grad[a] += xi[a]
    asm.movz(4, 0)
    asm.label("_dr_ga")
    asm.ldr_d_reg_lsl3(1, 15, 4)
    asm.ldr_d_reg_lsl3(2, 7, 4)
    asm.fadd_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 7, 4)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_ga")
    asm.b("_dr_nr_in")

    # Control: ee = exp(eta); grad -= ee*xi; H += ee*xi*xi'
    # _exp_f64 preserves x0-x16 and d8-d15 (only clobbers x17, d0-d7) -> ZERO stack spills!
    asm.label("_dr_nr_ctrl")
    asm.bl("_exp_f64")
    asm.fmov_d(4, 0)  # d4 = ee
    asm.movz(4, 0)
    asm.movz(3, 0)  # x3 = a * P_dim
    asm.label("_dr_ha")
    asm.ldr_d_reg_lsl3(0, 15, 4)
    asm.fmul_d(5, 4, 0)  # d5 = ee * xi[a]
    asm.ldr_d_reg_lsl3(1, 7, 4)
    asm.fsub_d(1, 1, 5)
    asm.str_d_reg_lsl3(1, 7, 4)
    asm.movz(5, 0)
    asm.label("_dr_hb")
    asm.ldr_d_reg_lsl3(1, 15, 5)
    asm.add(2, 3, 5)
    asm.ldr_d_reg_lsl3(2, 6, 2)
    asm.fmadd_d(2, 5, 1, 2)
    asm.str_d_reg_lsl3(2, 6, 2)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 24)
    asm.b_cond("lt", "_dr_hb")
    asm.add(3, 3, 24)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_ha")

    asm.label("_dr_nr_in")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 19)
    asm.b_cond("lt", "_dr_nr_i")

    asm.mov(0, 24)
    asm.mov(1, 6)  # M_H
    asm.mov(2, 7)  # M_GRAD
    _mat_addr(asm, 3, M_STEP)
    asm.bl("_solve_linear")
    asm.cbz(0, "_dr_nr_sl_ok")
    emit_exit(asm, 6)
    asm.label("_dr_nr_sl_ok")

    # gamma += step; check max |step| < 1e-13 (reload hoisted ptrs after _solve_linear)
    _mat_addr(asm, 8, M_GAMMA)
    _mat_addr(asm, 3, M_STEP)
    asm.ldr_d_lit(5, "c_zero")
    asm.movz(4, 0)
    asm.label("_dr_upd")
    asm.ldr_d_reg_lsl3(0, 8, 4)
    asm.ldr_d_reg_lsl3(1, 3, 4)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 8, 4)
    asm.fabs_d(1, 1)
    asm.fmax_d(5, 5, 1)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_upd")
    asm.ldr_d_lit(1, "c_tol13")
    asm.fcmp_d(5, 1)
    asm.b_cond("mi", "_dr_nr_done")
    asm.subs_imm(23, 23, 1)
    asm.b_cond("eq", "_dr_nr_exhausted")
    # Restore hoisted pointers before next NR iter (_solve_linear clobbers x0-x14)
    _ld(asm, 10, S_GIND)
    _ld(asm, 14, S_CIND)
    _ld(asm, 16, S_X)
    _mat_addr(asm, 15, M_XI)
    _mat_addr(asm, 7, M_GRAD)
    _mat_addr(asm, 6, M_H)
    asm.b("_dr_nr_iter")
    asm.label("_dr_nr_exhausted")
    # Exhausted 50 IPT Newton iterations without converging: exit code 7
    asm.ldr_d_lit(1, "c_tol10")
    asm.fcmp_d(5, 1)
    asm.b_cond("mi", "_dr_nr_done")
    emit_exit(asm, 7)
    asm.label("_dr_nr_done")

    # WLS on controls using w_ipt[i] = exp(X_i . gamma)
    _mat_addr(asm, 6, M_A)
    asm.mul(1, 24, 24)
    _zero_dyn_qwords(asm, 6, 1, "dr_xtwx")
    _mat_addr(asm, 7, M_B)
    _zero_dyn_qwords(asm, 7, 24, "dr_xtwy")

    # Hoist all WLS loop pointers (preserved across _exp_f64 which only clobbers x17, d0-d7)
    _ld(asm, 14, S_CIND)
    _ld(asm, 13, S_WIPT)
    _ld(asm, 16, S_X)
    _ld(asm, 11, S_DY)
    _mat_addr(asm, 15, M_XI)
    _mat_addr(asm, 8, M_GAMMA)
    asm.ldr_d(14, 8, 0)  # d14 = gamma[0]
    asm.ldr_d_lit(13, "c_zero")  # d13 = sum_wC
    asm.ldr_d_lit(15, "c_zero")  # d15 = 0.0
    asm.movz(9, 0)
    asm.label("_dr_wls_i")
    asm.ldrb_reg(12, 14, 9)
    asm.cbnz(12, "_dr_wls_c")
    asm.str_d_reg_lsl3(15, 13, 9)
    asm.b("_dr_wls_in")
    asm.label("_dr_wls_c")
    asm.fmov_d(0, 14)  # eta = gamma[0]
    asm.movz(4, 1)
    asm.mov(2, 9)
    asm.label("_dr_wxi")
    asm.ldr_d_reg_lsl3(1, 16, 2)
    asm.str_d_reg_lsl3(1, 15, 4)
    asm.ldr_d_reg_lsl3(2, 8, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(2, 2, 19)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_wxi")
    asm.bl("_exp_f64")
    asm.str_d_reg_lsl3(0, 13, 9)  # w_ipt[i] = wi
    asm.fadd_d(13, 13, 0)  # sum_wC += wi
    asm.fmov_d(4, 0)  # d4 = wi
    asm.ldr_d_reg_lsl3(5, 11, 9)  # d5 = dY[i]
    asm.fmul_d(5, 5, 4)  # d5 = wi * dY[i]
    asm.movz(4, 0)
    asm.movz(3, 0)
    asm.label("_dr_wa")
    asm.ldr_d_reg_lsl3(0, 15, 4)
    asm.ldr_d_reg_lsl3(1, 7, 4)
    asm.fmadd_d(1, 0, 5, 1)
    asm.str_d_reg_lsl3(1, 7, 4)
    asm.fmul_d(6, 4, 0)  # wi * xi[a]
    asm.movz(5, 0)
    asm.label("_dr_wb")
    asm.ldr_d_reg_lsl3(1, 15, 5)
    asm.add(2, 3, 5)
    asm.ldr_d_reg_lsl3(2, 6, 2)
    asm.fmadd_d(2, 6, 1, 2)
    asm.str_d_reg_lsl3(2, 6, 2)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 24)
    asm.b_cond("lt", "_dr_wb")
    asm.add(3, 3, 24)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_wa")
    asm.label("_dr_wls_in")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 19)
    asm.b_cond("lt", "_dr_wls_i")

    asm.fcmp_d_zero(13)
    asm.b_cond("gt", "_dr_wc_ok")
    emit_exit(asm, 6)
    asm.label("_dr_wc_ok")
    asm.mov(0, 24)
    _mat_addr(asm, 1, M_A)
    _mat_addr(asm, 2, M_B)
    _mat_addr(asm, 3, M_SOL)
    asm.bl("_solve_linear")
    asm.cbz(0, "_dr_wls_ok")
    emit_exit(asm, 6)
    asm.label("_dr_wls_ok")

    # inv_mean_wC = N / sum_wC -> d13
    asm.ucvtf_d_x(0, 19)
    asm.fdiv_d(13, 0, 13)

    # Compute m0[i], mean_eta_t (d14), mean_eta_c (d15)
    _mat_addr(asm, 6, M_SOL)
    _ld(asm, 16, S_X)
    _ld(asm, 17, S_DY)
    _ld(asm, 7, S_M0)
    _ld(asm, 10, S_GIND)
    _ld(asm, 14, S_CIND)
    _ld(asm, 15, S_WIPT)
    asm.ldr_d(3, 6, 0)  # d3 = beta[0] hoisted!
    asm.ldr_d_lit(14, "c_zero")
    asm.ldr_d_lit(15, "c_zero")
    asm.movz(9, 0)
    asm.label("_dr_m0_i")
    asm.fmov_d(0, 3)
    asm.movz(4, 1)
    asm.mov(2, 9)
    asm.label("_dr_m0_k")
    asm.ldr_d_reg_lsl3(1, 16, 2)
    asm.ldr_d_reg_lsl3(2, 6, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(2, 2, 19)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 24)
    asm.b_cond("lt", "_dr_m0_k")
    asm.str_d_reg_lsl3(0, 7, 9)
    asm.ldr_d_reg_lsl3(1, 17, 9)
    asm.fsub_d(1, 1, 0)  # res
    asm.ldrb_reg(11, 10, 9)
    asm.cbz(11, "_dr_m0_c")
    asm.fmadd_d(14, 10, 1, 14)
    asm.label("_dr_m0_c")
    asm.ldrb_reg(12, 14, 9)
    asm.cbz(12, "_dr_m0_in")
    asm.ldr_d_reg_lsl3(2, 15, 9)
    asm.fmul_d(2, 2, 13)
    asm.fmadd_d(15, 2, 1, 15)
    asm.label("_dr_m0_in")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 19)
    asm.b_cond("lt", "_dr_m0_i")

    asm.fmul_d(14, 14, 8)  # mean_eta_t
    asm.fmul_d(15, 15, 8)  # mean_eta_c
    asm.fsub_d(0, 14, 15)  # att
    _ld(asm, 13, S_CELL_IDX)
    _ld(asm, 11, S_ATT_GT)
    asm.str_d_reg_lsl3(0, 11, 13)

    # Influence function + SE (hoist c_zero in d7, bottom-tested loop)
    asm.ldr_d_lit(7, "c_zero")
    asm.fmov_d(6, 7)  # ss = 0.0
    asm.movz(9, 0)
    asm.label("_dr_if_i")
    asm.ldr_d_reg_lsl3(0, 17, 9)
    asm.ldr_d_reg_lsl3(1, 7, 9)
    asm.fsub_d(4, 0, 1)  # res
    asm.fmov_d(3, 7)  # v = 0.0
    asm.ldrb_reg(11, 10, 9)
    asm.cbz(11, "_dr_if_c")
    asm.fsub_d(0, 4, 14)
    asm.fmadd_d(3, 10, 0, 3)
    asm.label("_dr_if_c")
    asm.ldrb_reg(12, 14, 9)
    asm.cbz(12, "_dr_if_st")
    asm.ldr_d_reg_lsl3(2, 15, 9)
    asm.fmul_d(2, 2, 13)
    asm.fsub_d(0, 4, 15)
    asm.fmsub_d(3, 2, 0, 3)
    asm.label("_dr_if_st")
    asm.str_d_reg_lsl3(3, 22, 9)
    asm.fmadd_d(6, 3, 3, 6)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 19)
    asm.b_cond("lt", "_dr_if_i")
    asm.fmul_d(6, 6, 8)
    asm.fmul_d(6, 6, 8)
    asm.fsqrt_d(6, 6)
    _ld(asm, 11, S_SE_GT)
    asm.str_d_reg_lsl3(6, 11, 13)

    asm.label("_cs_t_next")
    _ld(asm, 13, S_CELL_IDX)
    asm.add_imm(13, 13, 1)
    _st(asm, 13, S_CELL_IDX)
    asm.add_imm(21, 21, 1)
    asm.b("_cs_t_loop")

    asm.label("_cs_c_next")
    asm.add_imm(25, 25, 1)
    asm.b("_cs_c_loop")
    asm.label("_cs_cells_done")

    # ======================== CS21: SIMPLE AGGREGATION ========================
    _ld(asm, 19, S_N)
    _ld(asm, 20, S_T)
    asm.sub_imm(21, 20, 1)  # T - 1
    _ld(asm, 22, S_M)
    _ld(asm, 23, S_CELL_G)
    _ld(asm, 24, S_CELL_T)
    _ld(asm, 25, S_COH_P)
    _ld(asm, 26, S_ATT_GT)
    _ld_d(asm, 8, S_INVN)

    # S_pg_simple (d9) and weighted sum (d10)
    asm.ldr_d_lit(9, "c_zero")
    asm.ldr_d_lit(10, "c_zero")
    asm.movz(9, 0)
    asm.label("_simp_s1")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_simp_s1_d")
    asm.ldr_reg_lsl3(10, 23, 9)  # g
    asm.ldr_reg_lsl3(11, 24, 9)  # t
    asm.cmp(11, 10)
    asm.b_cond("lt", "_simp_s1_n")
    asm.udiv(12, 9, 21)  # c = m / (T-1)
    asm.ldr_d_reg_lsl3(0, 25, 12)  # pg
    asm.ldr_d_reg_lsl3(1, 26, 9)  # att_gt[m]
    asm.fadd_d(9, 9, 0)
    asm.fmadd_d(10, 0, 1, 10)
    asm.label("_simp_s1_n")
    asm.add_imm(9, 9, 1)
    asm.b("_simp_s1")
    asm.label("_simp_s1_d")
    asm.fcmp_d_zero(9)
    asm.b_cond("gt", "_simp_spg_ok")
    emit_exit(asm, 6)
    asm.label("_simp_spg_ok")
    asm.fdiv_d(10, 10, 9)  # d10 = att_simple
    _st_d(asm, 10, S_ATT_SIMPLE)

    # Zero if_simple[0..N-1]
    _ld(asm, 27, S_IF_SIMPLE)
    _zero_dyn_qwords(asm, 27, 19, "if_simp")

    # Accumulate if_simple
    _ld(asm, 15, S_INF_GT)
    _ld(asm, 16, S_NPAD)
    _ld(asm, 7, S_GUNIT)
    asm.movz(9, 0)
    asm.label("_simp_m")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_simp_se")
    asm.ldr_reg_lsl3(10, 23, 9)  # g
    asm.ldr_reg_lsl3(11, 24, 9)  # t
    asm.cmp(11, 10)
    asm.b_cond("lt", "_simp_m_n")
    asm.udiv(12, 9, 21)
    asm.ldr_d_reg_lsl3(0, 25, 12)  # d0 = pg
    asm.fdiv_d(1, 0, 9)  # d1 = wm = pg / S_pg
    asm.ldr_d_reg_lsl3(2, 26, 9)
    asm.fsub_d(2, 2, 10)
    asm.fdiv_d(2, 2, 9)  # d2 = dm = (att_gt[m] - att_simple) / S_pg
    asm.mul(13, 9, 16)
    asm.add(13, 15, 13, shift_lsl=3)  # inf_m
    asm.ldr_d_lit(7, "c_zero")
    asm.ldr_d_lit(6, "c_one")
    asm.movz(14, 0)
    asm.label("_simp_i")
    asm.ldr_d_reg_lsl3(3, 13, 14)  # inf_m[i]
    asm.ldr_d_reg_lsl3(4, 27, 14)  # if_simple[i]
    asm.fmadd_d(4, 1, 3, 4)
    asm.ldr_reg_lsl3(6, 7, 14)
    asm.cmp(6, 10)
    asm.fcsel_d(5, 6, 7, "eq")
    asm.fsub_d(5, 5, 0)
    asm.fmadd_d(4, 2, 5, 4)
    asm.str_d_reg_lsl3(4, 27, 14)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 19)
    asm.b_cond("lt", "_simp_i")
    asm.label("_simp_m_n")
    asm.add_imm(9, 9, 1)
    asm.b("_simp_m")

    asm.label("_simp_se")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)
    asm.label("_simp_ss")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_simp_ss_d")
    asm.ldr_d_reg_lsl3(1, 27, 14)
    asm.fmadd_d(0, 1, 1, 0)
    asm.add_imm(14, 14, 1)
    asm.b("_simp_ss")
    asm.label("_simp_ss_d")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 8)
    asm.fsqrt_d(0, 0)
    _st_d(asm, 0, S_SE_SIMPLE)

    # ======================== CS21: DYNAMIC EVENT STUDY ========================
    # Collect unique e = cell_t[m] - cell_g[m] in S_ES_VALS and sort ascending
    _ld(asm, 27, S_ES_VALS)
    asm.movz(12, 0)  # n_es
    asm.movz(9, 0)
    asm.label("_es_u_m")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_es_u_sort")
    asm.ldr_reg_lsl3(10, 23, 9)
    asm.ldr_reg_lsl3(11, 24, 9)
    asm.sub(11, 11, 10)  # e = t - g
    asm.movz(13, 0)
    asm.label("_es_u_chk")
    asm.cmp(13, 12)
    asm.b_cond("ge", "_es_u_add")
    asm.ldr_reg_lsl3(14, 27, 13)
    asm.cmp(14, 11)
    asm.b_cond("eq", "_es_u_mn")
    asm.add_imm(13, 13, 1)
    asm.b("_es_u_chk")
    asm.label("_es_u_add")
    _ld(asm, 14, S_MAX_ES)
    asm.cmp(12, 14)
    asm.b_cond("lo", "_es_u_cap_ok")
    emit_exit(asm, 5)
    asm.label("_es_u_cap_ok")
    asm.str_reg_lsl3(11, 27, 12)
    asm.add_imm(12, 12, 1)
    asm.label("_es_u_mn")
    asm.add_imm(9, 9, 1)
    asm.b("_es_u_m")

    # Insertion/bubble sort es_vals[0..n_es-1]
    asm.label("_es_u_sort")
    _st(asm, 12, S_NES)
    asm.movz(9, 0)
    asm.label("_es_s_i")
    asm.cmp(9, 12)
    asm.b_cond("ge", "_es_s_done")
    asm.add_imm(10, 9, 1)
    asm.label("_es_s_j")
    asm.cmp(10, 12)
    asm.b_cond("ge", "_es_s_in")
    asm.ldr_reg_lsl3(13, 27, 9)
    asm.ldr_reg_lsl3(14, 27, 10)
    asm.cmp(14, 13)
    asm.b_cond("ge", "_es_s_jn")
    asm.str_reg_lsl3(14, 27, 9)
    asm.str_reg_lsl3(13, 27, 10)
    asm.label("_es_s_jn")
    asm.add_imm(10, 10, 1)
    asm.b("_es_s_j")
    asm.label("_es_s_in")
    asm.add_imm(9, 9, 1)
    asm.b("_es_s_i")
    asm.label("_es_s_done")

    # Compute ATT_ES[j], SE_ES[j], and scaled Psi_tilde[j * N_pad + i]
    asm.movz(6, 0)  # x6 = j
    asm.label("_es_j_loop")
    _ld(asm, 12, S_NES)
    asm.cmp(6, 12)
    asm.b_cond("ge", "_es_done")
    asm.ldr_reg_lsl3(5, 27, 6)  # x5 = e

    # S_e (d9), val (d10)
    asm.ldr_d_lit(9, "c_zero")
    asm.ldr_d_lit(10, "c_zero")
    asm.movz(9, 0)
    asm.label("_es_s1")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_es_s1_d")
    asm.ldr_reg_lsl3(10, 23, 9)
    asm.ldr_reg_lsl3(11, 24, 9)
    asm.sub(11, 11, 10)
    asm.cmp(11, 5)
    asm.b_cond("ne", "_es_s1_n")
    asm.udiv(13, 9, 21)
    asm.ldr_d_reg_lsl3(0, 25, 13)
    asm.ldr_d_reg_lsl3(1, 26, 9)
    asm.fadd_d(9, 9, 0)
    asm.fmadd_d(10, 0, 1, 10)
    asm.label("_es_s1_n")
    asm.add_imm(9, 9, 1)
    asm.b("_es_s1")
    asm.label("_es_s1_d")
    asm.fdiv_d(10, 10, 9)  # d10 = att_es[j]
    _ld(asm, 13, S_ATT_ES)
    asm.str_d_reg_lsl3(10, 13, 6)

    # row_j = S_PSI_ES + j * N_pad * 8 (zero N_pad qwords so pad lane is 0.0!)
    _ld(asm, 16, S_NPAD)
    asm.mul(4, 6, 16)
    _ld(asm, 3, S_PSI_ES)
    asm.add(3, 3, 4, shift_lsl=3)  # x3 = row_j
    _zero_dyn_qwords(asm, 3, 16, "es_row")

    _ld(asm, 15, S_INF_GT)
    _ld(asm, 7, S_GUNIT)
    asm.movz(9, 0)
    asm.label("_es_m")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_es_row_se")
    asm.ldr_reg_lsl3(10, 23, 9)  # g
    asm.ldr_reg_lsl3(11, 24, 9)  # t
    asm.sub(11, 11, 10)
    asm.cmp(11, 5)
    asm.b_cond("ne", "_es_m_n")
    asm.udiv(13, 9, 21)
    asm.ldr_d_reg_lsl3(0, 25, 13)  # pg
    asm.fdiv_d(1, 0, 9)  # wm
    asm.ldr_d_reg_lsl3(2, 26, 9)
    asm.fsub_d(2, 2, 10)
    asm.fdiv_d(2, 2, 9)  # dm
    asm.mul(13, 9, 16)
    asm.add(13, 15, 13, shift_lsl=3)  # inf_m
    asm.ldr_d_lit(7, "c_zero")
    asm.ldr_d_lit(6, "c_one")
    asm.movz(14, 0)
    asm.label("_es_i")
    asm.ldr_d_reg_lsl3(3, 13, 14)
    asm.ldr_d_reg_lsl3(4, 3, 14)
    asm.fmadd_d(4, 1, 3, 4)
    asm.ldr_reg_lsl3(4, 7, 14)
    asm.cmp(4, 10)
    asm.fcsel_d(5, 6, 7, "eq")
    asm.fsub_d(5, 5, 0)
    asm.fmadd_d(4, 2, 5, 4)
    asm.str_d_reg_lsl3(4, 3, 14)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 19)
    asm.b_cond("lt", "_es_i")
    asm.label("_es_m_n")
    asm.add_imm(9, 9, 1)
    asm.b("_es_m")

    # se_es[j] & pre-scale row_j *= invN / se_es[j]
    asm.label("_es_row_se")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)
    asm.label("_es_ss")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_es_ss_d")
    asm.ldr_d_reg_lsl3(1, 3, 14)
    asm.fmadd_d(0, 1, 1, 0)
    asm.add_imm(14, 14, 1)
    asm.b("_es_ss")
    asm.label("_es_ss_d")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 8)
    asm.fsqrt_d(0, 0)  # d0 = se_j
    _ld(asm, 13, S_SE_ES)
    asm.str_d_reg_lsl3(0, 13, 6)

    asm.ldr_d_lit(1, "c_zero")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_es_scale_go")
    asm.fdiv_d(1, 8, 0)  # scale = invN / se_j
    asm.label("_es_scale_go")
    asm.movz(14, 0)
    asm.label("_es_sc")
    asm.cmp(14, 19)
    asm.b_cond("ge", "_es_j_next")
    asm.ldr_d_reg_lsl3(2, 3, 14)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 3, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_es_sc")

    asm.label("_es_j_next")
    asm.add_imm(6, 6, 1)
    asm.b("_es_j_loop")
    asm.label("_es_done")

    # ======================== 4x4 NEON MULTIPLIER BOOTSTRAP ========================
    asm.ldr_d_lit(0, "c_zero")
    _st_d(asm, 0, S_CBAND)
    _ld(asm, 19, S_N)
    _ld(asm, 20, S_NPAD)
    _ld(asm, 21, S_NES)
    _ld(asm, 22, S_BBOOT)
    asm.cbz(22, "_finish_and_print")
    asm.cbz(21, "_finish_and_print")

    _ld(asm, 23, S_SEED)  # x23 = rng state (SplitMix64)
    _ld(asm, 24, S_WBUF)  # x24 = WBUF (4 * N_pad doubles)
    _ld(asm, 25, S_PSI_ES)  # x25 = Psi_tilde (n_es * N_pad doubles)
    _ld(asm, 26, S_SUPT)  # x26 = sup_t[B_boot]
    _ld(asm, 27, S_BOOTTYPE)  # x27 = 0 Rademacher, 1 Mammen

    # Zero all 4*N_pad words of WBUF once so odd padding lanes stay 0.0
    asm.lsl_imm(0, 20, 2)
    _zero_dyn_qwords(asm, 24, 0, "wbuf_init")

    asm.movz(12, 0)  # x12 = b (replication index)
    asm.label("_bt_loop")
    asm.cmp(12, 22)
    asm.b_cond("ge", "_bt_quantile")

    # chunk = min(4, B_boot - b) -> x13
    asm.sub(13, 22, 12)
    asm.movz(14, 4)
    asm.cmp(13, 14)
    asm.csel(13, 14, 13, "gt")

    # Fill WBUF[k][0..N-1] for k = 0..chunk-1 with hoisted SplitMix64 constants
    asm.mov_imm64(0, 0x9E3779B97F4A7C15)  # x0 = C_INC
    asm.mov_imm64(1, 0xBF58476D1CE4E5B9)  # x1 = C_MUL1
    asm.mov_imm64(2, 0x94D049BB133111EB)  # x2 = C_MUL2
    asm.movz(9, 0)  # k
    asm.label("_bt_fill_k")
    asm.cmp(9, 13)
    asm.b_cond("ge", "_bt_gemm")
    asm.mul(10, 9, 20)
    asm.add(10, 24, 10, shift_lsl=3)  # wk ptr

    asm.cbnz(27, "_bt_mammen")
    # Rademacher: 64 draws per SplitMix64 call, 4-wide bit unpack + stp d, d (bottom-tested)
    asm.ldr_d_lit(0, "c_one")
    asm.ldr_d_lit(1, "c_neg_one")
    asm.mov(11, 19)  # rem = N
    asm.label("_bt_rad64")
    asm.cmp_imm(11, 64)
    asm.b_cond("lt", "_bt_rad_tail")
    _emit_splitmix64_fast(asm, 23, 16, 0, 1, 2)  # x16 = 64 random bits
    asm.movz(15, 16)  # 16 * 4 = 64 elements
    asm.label("_bt_rad64_in")
    asm.tst_bit(16, 0)
    asm.fcsel_d(2, 0, 1, "ne")
    asm.tst_bit(16, 1)
    asm.fcsel_d(3, 0, 1, "ne")
    asm.tst_bit(16, 2)
    asm.fcsel_d(4, 0, 1, "ne")
    asm.tst_bit(16, 3)
    asm.fcsel_d(5, 0, 1, "ne")
    asm.lsr_imm(16, 16, 4)
    asm.stp_d_post(2, 3, 10, 16)
    asm.stp_d_post(4, 5, 10, 16)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_bt_rad64_in")
    asm.sub_imm(11, 11, 64)
    asm.b("_bt_rad64")

    asm.label("_bt_rad_tail")
    asm.cbz(11, "_bt_fill_kn")
    _emit_splitmix64_fast(asm, 23, 16, 0, 1, 2)
    asm.label("_bt_rad_t4")
    asm.cmp_imm(11, 4)
    asm.b_cond("lt", "_bt_rad_t1")
    asm.tst_bit(16, 0)
    asm.fcsel_d(2, 0, 1, "ne")
    asm.tst_bit(16, 1)
    asm.fcsel_d(3, 0, 1, "ne")
    asm.tst_bit(16, 2)
    asm.fcsel_d(4, 0, 1, "ne")
    asm.tst_bit(16, 3)
    asm.fcsel_d(5, 0, 1, "ne")
    asm.lsr_imm(16, 16, 4)
    asm.stp_d_post(2, 3, 10, 16)
    asm.stp_d_post(4, 5, 10, 16)
    asm.sub_imm(11, 11, 4)
    asm.b("_bt_rad_t4")
    asm.label("_bt_rad_t1")
    asm.cbz(11, "_bt_fill_kn")
    asm.label("_bt_rad_t1_loop")
    asm.tst_bit(16, 0)
    asm.fcsel_d(2, 0, 1, "ne")
    asm.lsr_imm(16, 16, 1)
    asm.str_d_post(2, 10, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_bt_rad_t1_loop")
    asm.b("_bt_fill_kn")

    # Mammen two-point weights: 4-wide parallel SplitMix64 (4 independent +4*C_INC lanes, bottom-tested)
    asm.label("_bt_mammen")
    asm.ldr_d_lit(0, "c_mammen_lo")
    asm.ldr_d_lit(1, "c_mammen_hi")
    asm.mov_imm64(14, MAMMEN_THRESH)
    asm.lsr_imm(15, 19, 2)  # x15 = N // 4 quads
    asm.cbz(15, "_bt_mam1")
    asm.lsl_imm(17, 0, 2)  # x17 = 4 * C_INC (mod 2^64)
    asm.add(7, 23, 0)  # s0 = rng + 1*C_INC
    asm.add(8, 7, 0)  # s1 = rng + 2*C_INC
    asm.add(16, 8, 0)  # s2 = rng + 3*C_INC
    asm.add(23, 16, 0)  # s3 = rng + 4*C_INC
    asm.label("_bt_mam4_loop")
    asm.eor_reg_lsr(3, 7, 7, 30)
    asm.eor_reg_lsr(4, 8, 8, 30)
    asm.eor_reg_lsr(5, 16, 16, 30)
    asm.eor_reg_lsr(6, 23, 23, 30)
    asm.add(7, 7, 17)
    asm.add(8, 8, 17)
    asm.add(16, 16, 17)
    asm.add(23, 23, 17)
    asm.mul(3, 3, 1)
    asm.mul(4, 4, 1)
    asm.mul(5, 5, 1)
    asm.mul(6, 6, 1)
    asm.eor_reg_lsr(3, 3, 3, 27)
    asm.eor_reg_lsr(4, 4, 4, 27)
    asm.eor_reg_lsr(5, 5, 5, 27)
    asm.eor_reg_lsr(6, 6, 6, 27)
    asm.mul(3, 3, 2)
    asm.mul(4, 4, 2)
    asm.mul(5, 5, 2)
    asm.mul(6, 6, 2)
    asm.eor_reg_lsr(3, 3, 3, 31)
    asm.eor_reg_lsr(4, 4, 4, 31)
    asm.eor_reg_lsr(5, 5, 5, 31)
    asm.eor_reg_lsr(6, 6, 6, 31)
    asm.cmp(3, 14)
    asm.fcsel_d(2, 0, 1, "lo")
    asm.cmp(4, 14)
    asm.fcsel_d(3, 0, 1, "lo")
    asm.cmp(5, 14)
    asm.fcsel_d(4, 0, 1, "lo")
    asm.cmp(6, 14)
    asm.fcsel_d(5, 0, 1, "lo")
    asm.stp_d_post(2, 3, 10, 16)
    asm.stp_d_post(4, 5, 10, 16)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_bt_mam4_loop")
    asm.sub(23, 23, 17)  # undo extra +4*C_INC step so x23 == rng0 + 4*quads*C_INC
    asm.label("_bt_mam1")
    asm.ubfx(11, 19, 0, 2)  # N % 4 tail
    asm.cbz(11, "_bt_fill_kn")
    asm.label("_bt_mam1_loop")
    _emit_splitmix64_fast(asm, 23, 16, 0, 1, 2)
    asm.cmp(16, 14)
    asm.fcsel_d(2, 0, 1, "lo")
    asm.str_d_post(2, 10, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_bt_mam1_loop")

    asm.label("_bt_fill_kn")
    asm.add_imm(9, 9, 1)
    asm.b("_bt_fill_k")

    # ---- 4x4 REGISTER-BLOCKED 128-BIT NEON FP64 GEMM (16 accumulators v16..v31) ----
    asm.label("_bt_gemm")
    # d8, d9, d10, d11 = mx[0..3] initialized via Apple Silicon movi.2d zero-idiom
    asm.movi_2d_zero(8)
    asm.movi_2d_zero(9)
    asm.movi_2d_zero(10)
    asm.movi_2d_zero(11)

    asm.lsl_imm(15, 20, 3)  # x15 = row_bytes = N_pad * 8 (always >= 16, multiple of 16)
    asm.neg(16, 15)  # x16 = -row_bytes (negative byte offset counting up to 0)
    # Precompute row-end pointers w0_end..w3_end in x4..x7 once across all j tiles
    asm.add(4, 24, 15)  # w0_end
    asm.add(5, 4, 15)  # w1_end
    asm.add(6, 5, 15)  # w2_end
    asm.add(7, 6, 15)  # w3_end

    asm.movz(9, 0)  # x9 = j (horizon index)
    asm.label("_bt_j4")
    asm.add_imm(10, 9, 4)
    asm.cmp(10, 21)
    asm.b_cond("gt", "_bt_j1")

    # Row-end pointers p0_end..p3_end = Psi[j..j+3, N_pad]
    asm.mul(0, 9, 15)
    asm.add(0, 25, 0)
    asm.add(0, 0, 15)  # p0_end
    asm.add(1, 0, 15)  # p1_end
    asm.add(2, 1, 15)  # p2_end
    asm.add(3, 2, 15)  # p3_end

    # Zero 16 NEON accumulators v16..v31 via movi.2d #0 (breaks register dependency chains cleanly!)
    for vr in range(16, 32):
        asm.movi_2d_zero(vr)

    asm.mov(11, 16)  # x11 = -row_bytes
    asm.label("_bt_inner4")
    asm.ldr_q_reg(0, 0, 11)
    asm.ldr_q_reg(1, 1, 11)
    asm.ldr_q_reg(2, 2, 11)
    asm.ldr_q_reg(3, 3, 11)
    asm.ldr_q_reg(4, 4, 11)
    asm.ldr_q_reg(5, 5, 11)
    asm.ldr_q_reg(6, 6, 11)
    asm.ldr_q_reg(7, 7, 11)
    # 16 NEON 2xFP64 FMAs = 32 FMAs = 64 FLOPs per 8 indexed vector loads (zero writeback uops!)
    for r_i in range(4):
        for c_i in range(4):
            asm.fmla_2d(16 + r_i * 4 + c_i, r_i, 4 + c_i)
    asm.adds_imm(11, 11, 16)
    asm.b_cond("ne", "_bt_inner4")

    # Parallel horizontal sum + fabs + update mx[0..3] in d8..d11 (independent d0..d3)
    for r_i in range(4):
        for c_i in range(4):
            asm.faddp_d(c_i, 16 + r_i * 4 + c_i)
        for c_i in range(4):
            asm.fabs_d(c_i, c_i)
        for c_i in range(4):
            mx_reg = 8 + c_i
            asm.fcmp_d(c_i, mx_reg)
            asm.fcsel_d(mx_reg, c_i, mx_reg, "gt")

    asm.add_imm(9, 9, 4)
    asm.b("_bt_j4")

    # Tail horizons (n_es % 4) with 1x4 NEON (w0_end..w3_end already in x4..x7!)
    asm.label("_bt_j1")
    asm.cmp(9, 21)
    asm.b_cond("ge", "_bt_store_mx")
    asm.mul(0, 9, 15)
    asm.add(0, 25, 0)
    asm.add(0, 0, 15)  # p0_end
    for vr in range(16, 20):
        asm.movi_2d_zero(vr)
    asm.mov(11, 16)  # x11 = -row_bytes
    asm.label("_bt_inner1")
    asm.ldr_q_reg(0, 0, 11)
    asm.ldr_q_reg(4, 4, 11)
    asm.ldr_q_reg(5, 5, 11)
    asm.ldr_q_reg(6, 6, 11)
    asm.ldr_q_reg(7, 7, 11)
    for c_i in range(4):
        asm.fmla_2d(16 + c_i, 0, 4 + c_i)
    asm.adds_imm(11, 11, 16)
    asm.b_cond("ne", "_bt_inner1")
    for c_i in range(4):
        asm.faddp_d(c_i, 16 + c_i)
    for c_i in range(4):
        asm.fabs_d(c_i, c_i)
    for c_i in range(4):
        mx_reg = 8 + c_i
        asm.fcmp_d(c_i, mx_reg)
        asm.fcsel_d(mx_reg, c_i, mx_reg, "gt")
    asm.add_imm(9, 9, 1)
    asm.b("_bt_j1")

    # Store mx[0..chunk-1] into sup_t[b..b+chunk-1]
    asm.label("_bt_store_mx")
    asm.add(10, 26, 12, shift_lsl=3)
    asm.str_d(8, 10, 0)
    asm.cmp_imm(13, 2)
    asm.b_cond("lt", "_bt_next")
    asm.str_d(9, 10, 8)
    asm.cmp_imm(13, 3)
    asm.b_cond("lt", "_bt_next")
    asm.str_d(10, 10, 16)
    asm.cmp_imm(13, 4)
    asm.b_cond("lt", "_bt_next")
    asm.str_d(11, 10, 24)

    asm.label("_bt_next")
    asm.add(12, 12, 13)
    asm.b("_bt_loop")

    # Sort sup_t[0..B_boot-1] via in-place Heapsort and extract type-7 0.95 quantile
    asm.label("_bt_quantile")
    asm.mov(0, 26)
    asm.mov(1, 22)
    asm.bl("_heapsort_f64")

    asm.sub_imm(9, 22, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d_lit(1, "c_q95")
    asm.fmul_d(0, 0, 1)  # d0 = pos = 0.95 * (B - 1)
    asm.fcvtms_x_d(10, 0)  # x10 = lo = floor(pos)
    asm.add_imm(11, 10, 1)
    asm.cmp(11, 22)
    asm.csel(11, 11, 10, "lt")  # x11 = hi
    asm.scvtf_d_x(1, 10)
    asm.fsub_d(2, 0, 1)  # d2 = frac
    asm.ldr_d_reg_lsl3(3, 26, 10)  # sup_t[lo]
    asm.ldr_d_reg_lsl3(4, 26, 11)  # sup_t[hi]
    asm.fsub_d(4, 4, 3)
    asm.fmadd_d(3, 2, 4, 3)
    _st_d(asm, 3, S_CBAND)

    # ======================== STOP TIMER & PRINT 17-DIGIT OUTPUT ========================
    asm.label("_finish_and_print")
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    _ld(asm, 11, S_T0_TICKS)
    asm.sub(9, 9, 11)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(2, "c_1000")
    asm.fmul_d(0, 0, 2)
    _st_d(asm, 0, S_COMPUTE_MS)

    def _p_u64(lbl: str, text: bytes, slot: int) -> None:
        _emit_print_str(asm, lbl, text)
        _ld(asm, 0, slot)
        asm.bl("_print_u64")
        _emit_print_str(asm, f"{lbl}_nl", b"\n")

    def _p_f64(lbl: str, text: bytes, slot: int) -> None:
        _emit_print_str(asm, lbl, text)
        _ld_d(asm, 0, slot)
        asm.bl("_print_f64_17")
        _emit_print_str(asm, f"{lbl}_nl", b"\n")

    _p_u64("k_est", b"ESTIMATOR=", S_EST)
    _p_u64("k_ctrl", b"CONTROL=", S_NOTYET)
    _p_u64("k_bt", b"BOOT_TYPE=", S_BOOTTYPE)
    _p_u64("k_nu", b"N_UNITS=", S_N)
    _p_u64("k_tp", b"T_PERIODS=", S_T)
    _p_u64("k_nc", b"N_COHORTS=", S_NCOH)
    _p_u64("k_nm", b"N_CELLS=", S_M)
    _p_u64("k_nes", b"N_ES=", S_NES)
    _p_u64("k_bb", b"B_BOOT=", S_BBOOT)
    _p_f64("k_as", b"ATT_SIMPLE=", S_ATT_SIMPLE)
    _p_f64("k_ss", b"SE_SIMPLE=", S_SE_SIMPLE)
    _p_f64("k_cb", b"CBAND_CRIT_ES=", S_CBAND)
    _p_f64("k_ms", b"COMPUTE_MS=", S_COMPUTE_MS)

    # Print ATT_GT_m & SE_GT_m
    asm.add_rodata("s_att_gt", b"ATT_GT_", align=4)
    asm.add_rodata("s_se_gt", b"SE_GT_", align=4)
    asm.add_rodata("s_eq", b"=", align=4)
    asm.add_rodata("s_nl", b"\n", align=4)
    asm.add_rodata("s_es_e", b"ES_E_", align=4)
    asm.add_rodata("s_att_es", b"ATT_ES_", align=4)
    asm.add_rodata("s_se_es", b"SE_ES_", align=4)

    def _wr(lbl: str, nbytes: int) -> None:
        asm.movz(0, 1)
        asm.adr(1, lbl)
        asm.movz(2, nbytes)
        asm.movz(16, SYS_WRITE)
        asm.svc(0x80)

    _ld(asm, 19, S_M)
    _ld(asm, 20, S_ATT_GT)
    _ld(asm, 21, S_SE_GT)
    asm.movz(22, 0)
    asm.label("_pr_gt_loop")
    asm.cmp(22, 19)
    asm.b_cond("ge", "_pr_es_init")
    _wr("s_att_gt", 7)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _wr("s_eq", 1)
    asm.ldr_d_reg_lsl3(0, 20, 22)
    asm.bl("_print_f64_17")
    _wr("s_nl", 1)
    _wr("s_se_gt", 6)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _wr("s_eq", 1)
    asm.ldr_d_reg_lsl3(0, 21, 22)
    asm.bl("_print_f64_17")
    _wr("s_nl", 1)
    asm.add_imm(22, 22, 1)
    asm.b("_pr_gt_loop")

    asm.label("_pr_es_init")
    _ld(asm, 19, S_NES)
    _ld(asm, 20, S_ES_VALS)
    _ld(asm, 21, S_ATT_ES)
    _ld(asm, 23, S_SE_ES)
    asm.movz(22, 0)
    asm.label("_pr_es_loop")
    asm.cmp(22, 19)
    asm.b_cond("ge", "_cleanup_exit")
    _wr("s_es_e", 5)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _wr("s_eq", 1)
    asm.ldr_reg_lsl3(0, 20, 22)
    asm.bl("_print_i64")
    _wr("s_nl", 1)
    _wr("s_att_es", 7)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _wr("s_eq", 1)
    asm.ldr_d_reg_lsl3(0, 21, 22)
    asm.bl("_print_f64_17")
    _wr("s_nl", 1)
    _wr("s_se_es", 6)
    asm.mov(0, 22)
    asm.bl("_print_u64")
    _wr("s_eq", 1)
    asm.ldr_d_reg_lsl3(0, 23, 22)
    asm.bl("_print_f64_17")
    _wr("s_nl", 1)
    asm.add_imm(22, 22, 1)
    asm.b("_pr_es_loop")

    asm.label("_cleanup_exit")
    _ld(asm, 0, S_WS_PTR)
    _ld(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    _ld(asm, 0, S_FILE_PTR)
    _ld(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)

    # ======================== BJS SECTION & SUBROUTINES ========================
    _emit_bjs_section(asm)
    _emit_solve_linear_subroutine(asm)
    _emit_invert_matrix_subroutine(asm)
    _emit_heapsort_f64_subroutine(asm)
    emit_exp_f64_subroutine(asm, "_exp_f64")
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_parse_u64_subroutine(asm, "_parse_u64")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_i64_subroutine(asm, "_print_i64")
    emit_print_f64_17_subroutine(asm, "_print_f64_17")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_stagdid")


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out = repo_root / "build" / "silicon_stagdid"
    meta = build_stagdid_binary(out)
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']} bytes "
        f"({meta['instruction_count']} ARM64+NEON instructions, {meta['rodata_bytes']} B rodata), "
        f"sha256={meta['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
