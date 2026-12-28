"""Verify raw ARM64 & NEON 128-bit FP64 instruction encodings against Apple's otool -tv."""

from __future__ import annotations

import pathlib
import re
import subprocess

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64

INVALID_PATTERNS = (
    re.compile(r"\.long\b"),
    re.compile(r"\.word\b"),
    re.compile(r"<unknown>", re.IGNORECASE),
    re.compile(r"\budf\b", re.IGNORECASE),
    re.compile(r"\bunimplemented\b", re.IGNORECASE),
    re.compile(r"\?\?\?"),
)


def _build_isa_sample(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    asm.add_f64_const("c_pi", 3.141592653589793)
    asm.add_f64x2_const("c_vec", 1.5, 2.5)
    asm.add_u64_const("c_mask", 0x9E3779B97F4A7C15)

    asm.label("_start")
    asm.movz(0, 0x1234, 0)
    asm.movk(0, 0x5678, 16)
    asm.movn(1, 0x00FF, 0)
    asm.mov_imm64(2, 0xBF58476D1CE4E5B9)
    asm.mov(3, 2)
    asm.add_imm(4, 3, 16)
    asm.sub_imm(5, 4, 8)
    asm.subs_imm(6, 5, 1)
    asm.cmp_imm(6, 0)
    asm.add(7, 4, 5, shift_lsl=2)
    asm.sub(8, 7, 5, shift_lsl=1)
    asm.mul(10, 4, 5)
    asm.madd(11, 4, 5, 6)
    asm.msub(12, 4, 5, 6)
    asm.udiv(13, 11, 4)
    asm.sdiv(14, 12, 5)
    asm.and_reg(15, 13, 14)
    asm.tst_bit(15, 2)
    asm.orr_reg(19, 13, 14)
    asm.eor_reg(20, 19, 15, shift_lsl=3)
    asm.eor_reg_lsr(20, 20, 20, 30)
    asm.lsl_imm(21, 20, 4)
    asm.lsr_imm(22, 21, 4)
    asm.ubfx(23, 22, 2, 2)
    asm.neg(24, 23)
    asm.cset(25, "eq")
    asm.csel(26, 24, 25, "gt")

    # System timers
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)

    # Memory ops
    asm.ldr(0, 19, 8)
    asm.str(0, 19, 16)
    asm.ldr_reg_lsl3(1, 19, 20)
    asm.str_reg_lsl3(1, 19, 20)
    asm.ldrb_reg(5, 19, 20)
    asm.strb_reg(5, 19, 20)
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldp_post(FP, LR, SP, 16)

    # FP64 scalar & conditional select
    asm.ldr_d(0, 19, 8)
    asm.str_d(0, 19, 16)
    asm.ldr_d_reg_lsl3(2, 19, 20)
    asm.str_d_reg_lsl3(2, 19, 20)
    asm.ldr_d_lit(3, "c_pi")
    asm.fmov_d_x(4, 0)
    asm.fmov_x_d(6, 4)
    asm.scvtf_d_x(6, 6)
    asm.ucvtf_d_x(7, 7)
    asm.fcvtns_x_d(8, 6)
    asm.fcvtms_x_d(9, 7)
    asm.fadd_d(0, 1, 2)
    asm.fsub_d(1, 2, 3)
    asm.fmul_d(2, 3, 4)
    asm.fdiv_d(3, 4, 5)
    asm.fmadd_d(4, 0, 1, 2)
    asm.fmsub_d(5, 0, 1, 2)
    asm.fsqrt_d(6, 4)
    asm.fabs_d(7, 5)
    asm.fneg_d(8, 6)
    asm.fmax_d(9, 7, 8)
    asm.fmin_d(10, 7, 8)
    asm.fcmp_d(7, 8)
    asm.fcsel_d(9, 7, 8, "gt")

    # NEON 128-bit FP64 SIMD
    asm.ldr_q_post(0, 19, 16)
    asm.ldr_q_reg(1, 19, 20)
    asm.str_q_post(0, 19, 16)
    asm.ldr_q_lit(2, "c_vec")
    asm.movi_2d_zero(3)
    asm.fmla_2d(3, 0, 2)
    asm.faddp_d(10, 3)

    # Control flow & direct XNU syscall
    asm.adr(11, "c_mask")
    asm.cbz(10, "_target")
    asm.cbnz(10, "_target")
    asm.b_cond("eq", "_target")
    asm.bl("_helper")
    asm.b("_target")

    asm.label("_helper")
    asm.nop()
    asm.ret()

    asm.label("_target")
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    code, code_len = asm.assemble()
    return emit_macho_arm64(code, code_len, out_path, identifier="arm64_stagdid_isa_test")


def _disassemble(binary: pathlib.Path) -> list[str]:
    proc = subprocess.run(["otool", "-tv", str(binary)], capture_output=True, text=True, check=True)
    return [
        line.split("\t", 1)[1]
        for line in proc.stdout.splitlines()
        if re.match(r"^[0-9a-fA-F]{16}\t", line)
    ]


def test_arm64_encoder_disassembles_cleanly(tmp_path: pathlib.Path) -> None:
    binary = tmp_path / "arm64_stagdid_isa_test"
    meta = _build_isa_sample(binary)
    insns = _disassemble(binary)
    assert len(insns) == meta["instruction_count"]

    bad = [line for line in insns if any(pat.search(line) for pat in INVALID_PATTERNS)]
    assert bad == [], f"Invalid/unknown ARM64 instructions emitted: {bad}"

    text = "\n".join(insns)
    for name, pattern in {
        "eor_lsr": r"^eor\tx20, x20, x20, lsr #30",
        "cntvct": r"^mrs\tx9, CNTVCT_EL0",
        "cntfrq": r"^mrs\tx10, CNTFRQ_EL0",
        "fmax_d": r"^fmax\td9, d7, d8",
        "fmin_d": r"^fmin\td10, d7, d8",
        "fcsel": r"^fcsel\td9, d7, d8, gt",
        "tst_bit": r"^tst\tx15, #0x4",
        "ldr_q_reg": r"^ldr\tq1, \[x19, x20\]",
        "movi_2d_zero": r"^movi\.2d\tv3, #0000000000000000",
        "fmla_2d": r"^fmla\.2d\tv3, v0, v2",
        "faddp_d": r"^faddp\.2d\td10, v3",
        "svc_0x80": r"^svc\t#0x80$",
    }.items():
        assert re.search(pattern, text, re.MULTILINE), f"Missing mnemonic '{name}' ({pattern!r})"
