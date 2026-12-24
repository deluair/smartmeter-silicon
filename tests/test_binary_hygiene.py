"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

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

    # Zero undecodable / illegal / UDF instructions
    udf_re = re.compile(r"\budf\b")
    bad_enc = [ln for ln in instr_lines if ".long" in ln or udf_re.search(ln)]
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

    # Comprehensive Reg-31 / SP / XZR / WZR hazard scan across entire disassembly:
    # - SP misused in general register ALU/move/compare/indexed-offset forms
    # - XZR/WZR misused as base address, indexed offset, or non-flag-setting load/ALU dest
    reg31_bad = re.compile(
        r"\b("
        r"mov\s+[xw]\d+,\s*sp|"
        r"(?:orr|and|eor|bic|mul|udiv|sdiv|cmp|cmn|lsl|lsr|asr)\s+[^#\n]*\bsp\b|"
        r"(?:add|sub)\s+[xw]\d+,\s*[xw]\d+,\s*sp\b|"
        r"\[(?:[^]\n]*,\s*sp|xzr|wzr|[^]\n]*,\s*[xw]zr)\b|"
        r"(?:ldr[bhw]?|ldrs[hw]|add|sub|orr|and|eor|mov|mul)\s+[xw]zr\s*,"
        r")"
    )
    bad_r31 = [ln for ln in instr_lines if reg31_bad.search(ln)]
    assert not bad_r31, "Reg-31 / SP / XZR / WZR hazards found:\n" + "\n".join(bad_r31[:10])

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
    expected_keys = {"data/tariffs_2013.csv", "data/lcl_sample.bin", "data/lcl_panel_full.bin"}
    assert set(files.keys()) == expected_keys, f"Unexpected manifest file set: {sorted(files.keys())}"

    for req in ("data/tariffs_2013.csv", "data/lcl_sample.bin"):
        assert files[req].get("committed") is True, f"{req} must be marked committed=true"
        assert (REPO_ROOT / req).exists(), f"Missing committed file: {req}"
    assert files["data/lcl_panel_full.bin"].get("committed") is False

    for rel, meta in files.items():
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected {meta['sha256']} ({meta['bytes']} B), "
            f"got {actual_sha} ({actual_bytes} B)"
        )

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"fetch_data.py --verify failed: {proc.stderr}"


def test_manifest_verifier_fails_closed_on_tampering(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Verify exact-set manifest verifier rejects missing committed files marked optional and extra entries."""
    import scripts.fetch_data as fd

    orig = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    # Case 1: required sample marked committed=false -> must fail closed
    tampered1 = json.loads(json.dumps(orig))
    tampered1["files"]["data/lcl_sample.bin"]["committed"] = False
    m1 = tmp_path / "m1.json"
    m1.write_text(json.dumps(tampered1), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", m1)
    assert fd.verify_manifest() == 1

    # Case 2: unexpected extra manifest entry -> must fail closed
    tampered2 = json.loads(json.dumps(orig))
    tampered2["files"]["data/extra.bin"] = {"committed": False, "bytes": 1, "sha256": "0" * 64}
    m2 = tmp_path / "m2.json"
    m2.write_text(json.dumps(tampered2), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", m2)
    assert fd.verify_manifest() == 1

    # Case 3: missing full-panel entry -> must fail closed
    tampered3 = json.loads(json.dumps(orig))
    del tampered3["files"]["data/lcl_panel_full.bin"]
    m3 = tmp_path / "m3.json"
    m3.write_text(json.dumps(tampered3), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", m3)
    assert fd.verify_manifest() == 1


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"
    assert not (REPO_ROOT / ".venv").exists(), ".venv must not exist inside the clean checkout"

    # Generic character-class leak patterns (no literal hostnames; scans ALL tracked files including itself)
    patterns = [
        r"/" + r"Users/[A-Za-z0-9_.-]+",
        r"/" + r"Volumes/[A-Za-z0-9_.-]+",
        r"/" + r"home/[A-Za-z0-9_.-]+",
        r"@" + r"gmail\.com",
        r"\.ts\.net\b",
        r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b",
        r"\b[a-z]{5,6}m[45]\b",
        r"\b[a-z]{5}box[0-9]?\b",
        r"\bmac" + r"m[a-z]{3}\b",
        r"(\$HOME|~)/" + r"dotfiles",
    ]
    extra = os.environ.get("HYGIENE_EXTRA_DENYLIST", "").strip()
    if extra:
        patterns.extend(re.escape(tok.strip()) for tok in extra.split(",") if tok.strip())
    leak_re = re.compile("|".join(patterns))

    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"], text=True, timeout=10
    ).splitlines()
    assert not any(f.startswith(".venv/") for f in tracked), ".venv files must never be tracked"

    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
    leaks: list[str] = []
    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix not in exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{rel}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, email, host, or dotfiles leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
