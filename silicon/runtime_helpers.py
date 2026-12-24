"""Hardened raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197), SYS_ftruncate (201), SYS_fstat64 (339).

Security guarantees:
  - Private input copy: input file is read into private anonymous RAM (`MAP_PRIVATE | MAP_ANON`)
    rather than directly mmapped, eliminating concurrent-writer TOCTOU on validated buffers.
  - Zero-TOCTOU output aliasing guard: input fd stays open until AFTER output path is opened with
    `O_WRONLY | O_CREAT` (WITHOUT `O_TRUNC`), verified via `fstat64` `(st_dev, st_ino)` against
    the live input `(st_dev, st_ino)` (exiting 4 without modifying input if aliased), truncated,
    written, and closed with checked `close()` return codes on both output (exit 5) and input (exit 2).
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
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# mmap & open flags on macOS arm64 (verified from MacOSX.sdk sys/fcntl.h)
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_RDONLY = 0x0000
O_WRONLY_CREAT = 0x0201  # O_WRONLY (0x1) | O_CREAT (0x200) — NO O_TRUNC!
FILE_MODE_644 = 0o644

# struct stat64 offsets on macOS arm64 (sizeof = 144)
STAT_OFF_DEV = 0     # int32_t st_dev (4 B)
STAT_OFF_MODE = 4    # uint16_t st_mode (2 B)
STAT_OFF_INO = 8     # uint64_t st_ino (8 B)
STAT_OFF_SIZE = 96   # int64_t st_size (8 B)
S_IFMT = 0xF000
S_IFREG = 0x8000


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


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. On XNU syscall error (carry flag set), exits with `err_code`.
    Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_read_file_private_subroutine(
    asm: Arm64Asm,
    fn_label: str = "_read_file_private",
    max_file_bytes: int = 2 * 1024 * 1024 * 1024,
) -> None:
    """Open regular file O_RDONLY, fstat64, allocate private anon RAM, and read entire file.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = private_buf_ptr, x1 = file_size, x2 = st_dev (u32 zero-ext), x3 = st_ino (u64),
            x4 = in_fd (kept open until after output alias check & write!)
    Preserves x19-x28, FP, LR.
    Exits with code 2 on open/fstat/non-regular/size/read error, code 6 on anon mmap error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 192)  # [SP+0..31] saved metadata, [SP+32..175] struct stat64 (144 B)
    asm.str(1, SP, 24)  # min_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, O_RDONLY)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # fstat64(fd, SP + 32)
    asm.mov(0, 10)
    asm.add_imm(1, SP, 32)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)

    # Check regular file: (st_mode & S_IFMT) == S_IFREG
    asm.ldrh(12, SP, 32 + STAT_OFF_MODE)
    asm.movz(13, S_IFMT)
    asm.and_r(12, 12, 13)
    asm.movz(13, S_IFREG)
    asm.cmp(12, 13)
    ok_reg = f"{fn_label}_reg_ok"
    asm.b_cond("eq", ok_reg)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_reg)

    # Load st_dev, st_ino, st_size
    asm.ldr_w(13, SP, 32 + STAT_OFF_DEV)
    asm.ldr(14, SP, 32 + STAT_OFF_INO)
    asm.ldr(11, SP, 32 + STAT_OFF_SIZE)  # x11 = file_size
    asm.str(13, SP, 0)   # st_dev
    asm.str(14, SP, 8)   # st_ino
    asm.str(11, SP, 16)  # file_size

    # Verify min_size <= file_size <= max_file_bytes
    asm.ldr(9, SP, 24)
    asm.cmp(11, 9)
    bad_size = f"{fn_label}_bad_size"
    asm.b_cond("lo", bad_size)
    asm.mov_imm64(9, max_file_bytes)
    asm.cmp(11, 9)
    ok_size = f"{fn_label}_size_ok"
    asm.b_cond("ls", ok_size)
    asm.label(bad_size)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # Allocate private anonymous RAM buffer of size file_size + 64 (guard slack)
    asm.add_imm(1, 11, 64)
    emit_mmap_anon(asm, 1, 12, err_code=6)  # x12 = private_buf_ptr
    asm.str(12, SP, 24)  # save private_buf_ptr

    # Read full file into private buffer in partial-read-safe loop (chunked <= 1 GiB per XNU read)
    asm.mov(9, 12)   # x9 = cur_ptr
    asm.mov(13, 11)  # x13 = rem
    read_loop = f"{fn_label}_read_loop"
    read_done = f"{fn_label}_read_done"
    read_err = f"{fn_label}_read_err"
    asm.label(read_loop)
    asm.cbz(13, read_done)
    asm.mov(0, 10)
    asm.mov(1, 9)
    # Clamp single XNU read count to 0x40000000 (1 GiB) to stay safe with macOS read() limit
    asm.mov_imm64(14, 0x40000000)
    asm.cmp(13, 14)
    asm.csel(2, 13, 14, "ls")
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cs", read_err)
    asm.cbz(0, read_err)  # unexpected EOF (file shrank concurrently)
    asm.add(9, 9, 0)
    asm.sub(13, 13, 0)
    asm.b(read_loop)

    asm.label(read_err)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)

    asm.label(read_done)
    # Keep input fd open (returned in x4) until AFTER output fstat64 alias check + write!
    asm.ldr(0, SP, 24)  # private_buf_ptr
    asm.ldr(1, SP, 16)  # file_size
    asm.ldr(2, SP, 0)   # st_dev
    asm.ldr(3, SP, 8)   # st_ino
    asm.mov(4, 10)      # in_fd (live)
    asm.add_imm(SP, SP, 192)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_no_toctou_subroutine(asm: Arm64Asm, fn_label: str = "_write_file_safe") -> None:
    """Zero-TOCTOU output writer: open WITHOUT O_TRUNC, fstat64 alias check, ftruncate, write, checked close.

    Input:  x0 = out_path_ptr, x1 = buf_ptr, x2 = total_len,
            x3 = in_dev (u32 zero-ext), x4 = in_ino (u64), x5 = in_fd (still open!)
    Preserves x19-x28, FP, LR.
    Exits with code 4 on open error or input==output alias (without truncating!),
    code 5 on ftruncate/write/close(out_fd) error, code 2 on close(in_fd) error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 208)  # [SP+0..39] locals, [SP+48..191] struct stat64 (144 B)
    asm.str(1, SP, 0)   # buf_ptr
    asm.str(2, SP, 8)   # total_len
    asm.str(3, SP, 16)  # in_dev
    asm.str(4, SP, 24)  # in_ino
    asm.str(5, SP, 32)  # in_fd

    # 1. fd = open(out_path, O_WRONLY | O_CREAT, 0o644) — NO O_TRUNC!
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = out_fd

    # 2. fstat64(out_fd, SP + 48) and verify (out_dev, out_ino) != (in_dev, in_ino) while in_fd is open
    asm.mov(0, 11)
    asm.add_imm(1, SP, 48)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)
    asm.label(ok_fstat)

    asm.ldr_w(9, SP, 48 + STAT_OFF_DEV)
    asm.ldr(10, SP, 48 + STAT_OFF_INO)
    asm.ldr(12, SP, 16)  # in_dev
    asm.ldr(13, SP, 24)  # in_ino
    not_same = f"{fn_label}_not_same"
    asm.cmp(9, 12)
    asm.b_cond("ne", not_same)
    asm.cmp(10, 13)
    asm.b_cond("ne", not_same)
    # Aliasing detected! Close out_fd and in_fd WITHOUT truncating and exit 4!
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)

    # 3. Safe to truncate now: ftruncate(out_fd, 0)
    asm.label(not_same)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    ok_trunc = f"{fn_label}_trunc_ok"
    asm.b_cond("cc", ok_trunc)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_trunc)

    # 4. Partial-write-safe write loop
    asm.ldr(9, SP, 0)   # cur_ptr
    asm.ldr(10, SP, 8)  # rem
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    write_err = f"{fn_label}_w_err"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b_cond("cs", write_err)
    asm.cbz(0, write_err)
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(write_err)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    # 5. Checked close(out_fd) -> exit 5 on error
    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    close_out_ok = f"{fn_label}_close_out_ok"
    asm.b_cond("cc", close_out_ok)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    # 6. Checked close(in_fd) -> exit 2 on error
    asm.label(close_out_ok)
    asm.ldr(0, SP, 32)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    close_in_ok = f"{fn_label}_close_in_ok"
    asm.b_cond("cc", close_in_ok)
    emit_exit(asm, 2)

    asm.label(close_in_ok)
    asm.add_imm(SP, SP, 208)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Emit standalone raw ARM64 subroutine printing D0 as `[-]INT.FFFFFFFFF` (9 decimals) to stdout."""
    scale_lbl = f"{fn_label}_scale1e9"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale_lbl, 1_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(10, 0)

    asm.mov_imm64(13, 1_000_000_000)
    asm.udiv(11, 10, 13)
    asm.msub(12, 11, 13, 10)

    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    asm.movz(8, 9)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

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
