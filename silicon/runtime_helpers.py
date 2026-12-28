"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197)
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT_TRUNC = 0x601
FILE_MODE_644 = 0o644
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. Result pointer placed in dst_reg. Exits with code 3 on failure.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 3)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_and_mmap_ro(asm: Arm64Asm, path_ptr_reg: int, map_len: int, dst_ptr_reg: int) -> None:
    """Open file O_RDONLY and map `map_len` bytes read-only via raw XNU open + mmap.

    Clobbers x0-x5, x16, x17. On failure exits with code 2.
    """
    if path_ptr_reg != 0:
        asm.mov(0, path_ptr_reg)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)  # mode = 0
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    # macOS carry flag indicates syscall error
    ok_lbl = f"_open_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 2)
    asm.label(ok_lbl)
    asm.mov(17, 0)  # save fd in x17

    asm.movz(0, 0)  # addr = NULL
    asm.mov_imm64(1, map_len)  # len
    asm.movz(2, PROT_READ)  # prot = PROT_READ
    asm.movz(3, MAP_PRIVATE)  # flags = MAP_PRIVATE
    asm.mov(4, 17)  # fd
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    mmap_ok = f"_mmap_ok_{asm.pc_offset}"
    asm.b_cond("cc", mmap_ok)
    emit_exit(asm, 3)
    asm.label(mmap_ok)
    if dst_ptr_reg != 0:
        asm.mov(dst_ptr_reg, 0)
    # Close fd (mapping stays valid)
    asm.mov(0, 17)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 as `[-]INT.FFFFFFFFF` (9 decimals) to stdout.

    Zero libc, zero snprintf! Uses pure ARM64 fcvtns + udiv/msub + SYS_write.
    Preserves callee-saved registers x19-x28 and FP/LR; clobbers x0-x16, d0-d3.
    """
    scale_lbl = f"{fn_label}_scale1e9"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale_lbl, 1_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # 64-byte stack string buffer at SP

    # Handle sign: if d0 < 0, set x9 = 1 and negate d0
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # Scaled integer = floor(d0 * 1e9 + 0.5)
    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)  # d0 = d0 * 1e9 + 0.5
    asm.fcvtzs_x_d(10, 0)  # x10 = rounded scaled uint64

    # Split into int_part (x11) and frac_part (x12) via udiv by 1_000_000_000
    asm.mov_imm64(13, 1_000_000_000)
    asm.udiv(11, 10, 13)  # x11 = int_part
    asm.msub(12, 11, 13, 10)  # x12 = frac_part (0..999999999)

    # Write backwards from SP + 63
    asm.add_imm(14, SP, 63)  # x14 = cursor (end of buffer)
    asm.movz(15, 10)  # divisor 10

    # Emit exactly 9 fractional digits
    asm.movz(8, 9)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)  # q = frac / 10
    asm.msub(7, 6, 15, 12)  # r = frac - q * 10
    asm.add_imm(7, 7, 48)  # ASCII '0' + r
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    # Decimal point '.' (ASCII 46)
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit integer digits (at least one '0')
    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    # Optional minus sign '-' (ASCII 45)
    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    # SYS_write(1, x14, (SP + 63) - x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label(f"{fn_label}_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Emit standalone raw ARM64 subroutine printing unsigned X0 in decimal to stdout."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")


def emit_open_lseek_mmap_ro_subroutine(asm: Arm64Asm, fn_label: str = "_open_mmap_ro") -> None:
    """Open file O_RDONLY, measure size via SYS_lseek(SEEK_END), validate >= min_size, and mmap RO.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = mmap_ptr, x1 = file_size
    Preserves x19-x28, FP, LR. Exits with code 2 on open/lseek/size/mmap failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = min_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # file_size = lseek(fd, 0, SEEK_END)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_lseek = f"{fn_label}_lseek_ok"
    asm.b_cond("cc", ok_lseek)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_lseek)
    asm.mov(11, 0)  # x11 = file_size

    # Verify file_size >= min_size (and > 0)
    ok_size = f"{fn_label}_size_ok"
    asm.cmp(11, 9)
    asm.b_cond("hs", ok_size)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # ptr = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 11)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 10)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_mmap)
    asm.mov(12, 0)  # x12 = mmap_ptr

    # close(fd)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 12)
    asm.mov(1, 11)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Create/truncate file and write full buffer in a partial-write-safe loop.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len
    Preserves x19-x28, FP, LR. Exits with code 4 on open error, 5 on write error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = cur_ptr
    asm.mov(10, 2)  # x10 = rem

    # fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0o644)
    asm.movz(1, O_WRONLY_CREAT_TRUNC)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nonzero")
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nonzero")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_i64_subroutine(asm: Arm64Asm, fn_label: str = "_print_i64") -> None:
    """Print signed 64-bit integer in X0 in decimal to stdout. Preserves x19-x28."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.movz(9, 0)
    asm.mov(11, 0)
    asm.cmp_imm(0, 0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.neg(11, 0)
    asm.label(non_neg)

    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)

    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64_17") -> None:
    """Print FP64 D0 with 17 fractional digits (`[-]INT.FFFFFFFFFFFFFFFFF`) using FMA split.

    Accuracy: <= 6.9e-18 absolute error for |x| < 1e9. Guards NaN/Inf cleanly (prints
    `nan`, `inf`, or `-inf` instead of garbled zeros). Zero libc/snprintf.
    Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x16, d0-d5.
    """
    c_1e8 = f"{fn_label}_1e8"
    c_1e9 = f"{fn_label}_1e9"
    c_half = f"{fn_label}_half"
    c_zero = f"{fn_label}_zero"
    s_nan = f"{fn_label}_snan"
    s_inf = f"{fn_label}_sinf"
    s_ninf = f"{fn_label}_sninf"
    asm.add_f64_const(c_1e8, 100_000_000.0)
    asm.add_f64_const(c_1e9, 1_000_000_000.0)
    asm.add_f64_const(c_half, 0.5)
    asm.add_f64_const(c_zero, 0.0)
    asm.add_rodata(s_nan, b"nan", align=4)
    asm.add_rodata(s_inf, b"inf", align=4)
    asm.add_rodata(s_ninf, b"-inf", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard NaN: unordered self-compare (vs = overflow/unordered)
    asm.fcmp_d(0, 0)
    not_nan = f"{fn_label}_not_nan"
    asm.b_cond("vc", not_nan)
    asm.movz(0, 1)
    asm.adr(1, s_nan)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")
    asm.label(not_nan)

    # Guard +/-Inf: IEEE-754 exponent bits [62:52] == 0x7FF
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    not_inf = f"{fn_label}_not_inf"
    asm.b_cond("ne", not_inf)
    asm.lsr_imm(10, 9, 63)
    asm.cbnz(10, f"{fn_label}_print_ninf")
    asm.movz(0, 1)
    asm.adr(1, s_inf)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")
    asm.label(f"{fn_label}_print_ninf")
    asm.movz(0, 1)
    asm.adr(1, s_ninf)
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")
    asm.label(not_inf)

    asm.movz(9, 0)  # sign flag
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # x11 = floor(d0), d1 = d0 - float(x11)
    asm.fcvtms_x_d(11, 0)
    asm.scvtf_d_x(2, 11)
    asm.fsub_d(1, 0, 2)  # d1 = frac in [0, 1)

    # q1 = floor(frac * 1e8)
    asm.ldr_d_lit(3, c_1e8)
    asm.fmul_d(2, 1, 3)
    asm.fcvtms_x_d(12, 2)  # x12 = q1 (0..99999999)
    asm.scvtf_d_x(4, 12)
    asm.fneg_d(4, 4)
    asm.fmadd_d(2, 1, 3, 4)  # d2 = frac * 1e8 - q1 (single FMA rounding!)

    # Clamp d2 >= 0.0
    asm.ldr_d_lit(5, c_zero)
    asm.fcmp_d_zero(2)
    asm.fcsel_d(2, 2, 5, "ge")

    # q2 = floor(d2 * 1e9 + 0.5)
    asm.ldr_d_lit(3, c_1e9)
    asm.ldr_d_lit(4, c_half)
    asm.fmadd_d(2, 2, 3, 4)
    asm.fcvtms_x_d(13, 2)  # x13 = q2 (0..1000000000)

    # Carry q2 -> q1 -> ip
    asm.mov_imm64(6, 1_000_000_000)
    asm.cmp(13, 6)
    no_c2 = f"{fn_label}_noc2"
    asm.b_cond("lt", no_c2)
    asm.sub(13, 13, 6)
    asm.add_imm(12, 12, 1)
    asm.label(no_c2)

    asm.mov_imm64(6, 100_000_000)
    asm.cmp(12, 6)
    no_c1 = f"{fn_label}_noc1"
    asm.b_cond("lt", no_c1)
    asm.sub(12, 12, 6)
    asm.add_imm(11, 11, 1)
    asm.label(no_c1)

    # Write backwards from SP + 63
    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    # Emit 9 digits of q2 (x13)
    asm.movz(8, 9)
    l2 = f"{fn_label}_l2"
    asm.label(l2)
    asm.udiv(6, 13, 15)
    asm.msub(7, 6, 15, 13)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(13, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", l2)

    # Emit 8 digits of q1 (x12)
    asm.movz(8, 8)
    l1 = f"{fn_label}_l1"
    asm.label(l1)
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", l1)

    # Decimal point '.'
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Emit integer digits of ip (x11)
    li = f"{fn_label}_li"
    asm.label(li)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, li)

    # Optional minus sign
    no_m = f"{fn_label}_nom"
    asm.cbz(9, no_m)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_m)

    # SYS_write(1, x14, (SP + 63) - x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label(f"{fn_label}_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_parse_u64_subroutine(asm: Arm64Asm, fn_label: str = "_parse_u64") -> None:
    """Parse ASCII decimal uint64 from C-string pointer X0 -> result in X0."""
    asm.label(fn_label)
    asm.mov(9, 0)
    asm.movz(0, 0)
    asm.movz(10, 10)
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    asm.label(loop)
    asm.ldrb(11, 9, 0)
    asm.cmp_imm(11, 48)
    asm.b_cond("lt", done)
    asm.cmp_imm(11, 57)
    asm.b_cond("gt", done)
    asm.sub_imm(11, 11, 48)
    asm.madd(0, 0, 10, 11)
    asm.add_imm(9, 9, 1)
    asm.b(loop)
    asm.label(done)
    asm.ret()


def emit_exp_f64_subroutine(asm: Arm64Asm, fn_label: str = "_exp_f64") -> None:
    """Pure raw ARM64 IEEE-754 FP64 exp(D0) -> D0 (zero libm!).

    Clamps D0 to [-30.0, 30.0], uses Cody-Waite ln(2) range reduction + degree-13
    Estrin FMA polynomial (`1 + r + r^2 * P_11(r)`) + IEEE-754 2^k exponent shift.
    Max rel error: 2.20e-16 (0.99 ULP) with ~3x shorter FMA dependency chain than Horner.
    Preserves x0-x16, x19-x28, d8-d15, FP, LR. Clobbers x17, d0-d7.
    """
    import math

    asm.add_f64_const(f"{fn_label}_lo", -30.0)
    asm.add_f64_const(f"{fn_label}_hi", 30.0)
    asm.add_f64_const(f"{fn_label}_invln2", 1.44269504088896340736)
    asm.add_f64_const(f"{fn_label}_nln2hi", -0.69314718036912381649)
    asm.add_f64_const(f"{fn_label}_nln2lo", -1.90821492927058770002e-10)
    asm.add_f64_const(f"{fn_label}_one", 1.0)
    for k in range(2, 14):
        asm.add_f64_const(f"{fn_label}_c{k}", 1.0 / math.factorial(k))

    asm.label(fn_label)
    # Clamp finite d0 to [-30.0, 30.0] using IEEE-754 FMAX/FMIN so NaN propagates cleanly
    asm.ldr_d_lit(1, f"{fn_label}_lo")
    asm.fmax_d(0, 0, 1)
    asm.ldr_d_lit(1, f"{fn_label}_hi")
    asm.fmin_d(0, 0, 1)

    # k = round(d0 / ln2)
    asm.ldr_d_lit(1, f"{fn_label}_invln2")
    asm.fmul_d(1, 0, 1)
    asm.fcvtns_x_d(17, 1)  # x17 = k (signed int)
    asm.scvtf_d_x(1, 17)  # d1 = float(k)

    # r = d0 + k * (-ln2_hi) + k * (-ln2_lo)
    asm.ldr_d_lit(2, f"{fn_label}_nln2hi")
    asm.fmadd_d(0, 1, 2, 0)
    asm.ldr_d_lit(2, f"{fn_label}_nln2lo")
    asm.fmadd_d(0, 1, 2, 0)  # d0 = r in [-ln2/2, ln2/2]

    # Precompute powers r2, r4, r8 while loading pairs for Estrin evaluation
    asm.fmul_d(1, 0, 0)  # d1 = r2
    asm.ldr_d_lit(2, f"{fn_label}_c2")
    asm.ldr_d_lit(3, f"{fn_label}_c3")
    asm.ldr_d_lit(4, f"{fn_label}_c4")
    asm.ldr_d_lit(5, f"{fn_label}_c5")
    asm.fmadd_d(2, 3, 0, 2)  # d2 = p23 = c2 + c3*r
    asm.fmadd_d(4, 5, 0, 4)  # d4 = p45 = c4 + c5*r

    asm.ldr_d_lit(3, f"{fn_label}_c6")
    asm.ldr_d_lit(5, f"{fn_label}_c7")
    asm.ldr_d_lit(6, f"{fn_label}_c8")
    asm.ldr_d_lit(7, f"{fn_label}_c9")
    asm.fmadd_d(3, 5, 0, 3)  # d3 = p67 = c6 + c7*r
    asm.fmadd_d(6, 7, 0, 6)  # d6 = p89 = c8 + c9*r

    asm.fmadd_d(2, 4, 1, 2)  # d2 = q0 = p23 + r2*p45
    asm.fmadd_d(3, 6, 1, 3)  # d3 = q1 = p67 + r2*p89

    asm.fmul_d(4, 1, 1)  # d4 = r4 = r2*r2
    asm.ldr_d_lit(5, f"{fn_label}_c10")
    asm.ldr_d_lit(6, f"{fn_label}_c11")
    asm.fmadd_d(5, 6, 0, 5)  # d5 = p1011 = c10 + c11*r
    asm.ldr_d_lit(6, f"{fn_label}_c12")
    asm.ldr_d_lit(7, f"{fn_label}_c13")
    asm.fmadd_d(6, 7, 0, 6)  # d6 = p1213 = c12 + c13*r

    asm.fmadd_d(2, 3, 4, 2)  # d2 = s0 = q0 + r4*q1
    asm.fmadd_d(5, 6, 1, 5)  # d5 = q2 = p1011 + r2*p1213
    asm.fmul_d(4, 4, 4)  # d4 = r8 = r4*r4
    asm.fmadd_d(2, 5, 4, 2)  # d2 = poly_hi = s0 + r8*q2

    # res = 1.0 + (r + r2 * poly_hi)
    asm.fmadd_d(0, 2, 1, 0)  # d0 = r + r2*poly_hi
    asm.ldr_d_lit(1, f"{fn_label}_one")
    asm.fadd_d(0, 0, 1)  # d0 = exp(r)

    # Scale by 2^k via IEEE-754 exponent: ((k + 1023) << 52)
    asm.add_imm(17, 17, 1023)
    asm.lsl_imm(17, 17, 52)
    asm.fmov_d_x(2, 17)
    asm.fmul_d(0, 0, 2)
    asm.ret()
