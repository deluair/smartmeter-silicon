"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "smartmeter_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/smartmeter_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", (
        f"Undefined symbols found (rc={nm.returncode}): stdout={nm.stdout!r} stderr={nm.stderr!r}"
    )

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    instr_lines = [ln for ln in otool.stdout.splitlines() if ln.startswith("0000")]
    assert len(instr_lines) > 1000, f"Unexpectedly small instruction stream: {len(instr_lines)}"

    # Zero undecodable / illegal instructions
    bad_enc = [ln for ln in instr_lines if ".long" in ln or "\tudf" in ln]
    assert not bad_enc, "Undecodable / UDF instructions found:\n" + "\n".join(bad_enc[:10])

    # Genuine 128-bit NEON FP64 vector opcodes
    neon_2d = [ln for ln in instr_lines if ".2d" in ln]
    assert len(neon_2d) >= 150, f"Expected >= 150 NEON .2d opcodes, got {len(neon_2d)}"

    # Forbidden NaN-swallowing or unordered FP branch instructions
    forbidden_fp = re.compile(r"\b(fmaxnm|fminnm|b\.lt|b\.le)\b")
    bad_fp = [ln for ln in instr_lines if forbidden_fp.search(ln)]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Forbidden macOS reserved platform register x18/w18
    x18_re = re.compile(r"\b[xw]18\b")
    bad_x18 = [ln for ln in instr_lines if x18_re.search(ln)]
    assert not bad_x18, "Platform register x18/w18 misuse found:\n" + "\n".join(bad_x18[:10])

    # Reg-31 / SP / XZR / WZR hazard scan across entire disassembly
    reg31_bad = re.compile(
        r"\b(mov\s+[xw]\d+,\s*sp|orr\s+[^,]+,\s*[^,]+,\s*sp|sub\s+[xw]\d+,\s*[xw]\d+,\s*sp|"
        r"add\s+[xw]\d+,\s*[xw]\d+,\s*sp)\b"
    )
    bad_r31 = [ln for ln in instr_lines if reg31_bad.search(ln)]
    assert not bad_r31, "Reg-31 / SP hazards found:\n" + "\n".join(bad_r31[:10])

    # Hardware timer instructions present
    cntvct = [ln for ln in instr_lines if "CNTVCT_EL0" in ln]
    cntfrq = [ln for ln in instr_lines if "CNTFRQ_EL0" in ln]
    assert len(cntvct) >= 2, f"Expected >= 2 CNTVCT_EL0 reads, got {len(cntvct)}"
    assert len(cntfrq) >= 1, f"Expected >= 1 CNTFRQ_EL0 read, got {len(cntfrq)}"


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    for req in ("data/tariffs_2013.csv", "data/lcl_sample.bin"):
        assert req in files, f"Missing required pinned entry: {req}"
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        if not p.exists():
            assert not meta.get("committed", True), f"Missing committed file: {rel}"
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected {meta['sha256']} ({meta['bytes']} B), "
            f"got {actual_sha} ({actual_bytes} B)"
        )


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    leak_re = re.compile(
        r"/" + r"Users/[A-Za-z0-9_.-]+|"
        + r"/" + r"Volumes/[A-Za-z0-9_.-]+|"
        + r"@gmail\.com|"
        + r"\b(dulalm5|dulalm4|agentbox|agentbox2|agentbox3|macmini)\b|"
        + r"(\$HOME|~)/dotfiles"
    )
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(
            part in {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache"}
            for part in p.parts
        ):
            continue
        if p.name == "test_binary_hygiene.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{p.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, email, machine name, or dotfiles leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
