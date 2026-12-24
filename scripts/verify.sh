#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import pytest, numpy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(.venv/bin/python)
elif python3 -c "import pytest, numpy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --with pytest --with numpy --with matplotlib python3)
else
    echo "ERROR: Python environment missing pytest/numpy/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
"${PY_RUN[@]}" scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. "${PY_RUN[@]}" silicon/build_smartmeter.py
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/smartmeter_c.c -o build/smartmeter_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/smartmeter_c_simd.c -o build/smartmeter_c_simd
nm -u dist/smartmeter_arm64
codesign -vvv dist/smartmeter_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity, Planted Truth & Adversarial Exact-Exit Safety Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if [ -x ".venv/bin/ruff" ]; then
    .venv/bin/ruff check .
elif command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, Binary Receipt & Visual Consistency Check ==="
"${PY_RUN[@]}" - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
arm_bin = pathlib.Path("dist/smartmeter_arm64")
actual_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
actual_sz = arm_bin.stat().st_size
assert b["binary"]["sha256"] == actual_sha, (
    f"benchmark_results.json binary sha256 mismatch: {b['binary']['sha256']} != {actual_sha}"
)
assert b["binary"]["total_bytes"] == actual_sz, (
    f"benchmark_results.json binary size mismatch: {b['binary']['total_bytes']} != {actual_sz}"
)
assert actual_sz <= 65536, f"Binary size {actual_sz} exceeds 65,536 B"

png = pathlib.Path("assets/smartmeter_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

jpg = pathlib.Path("assets/header.jpg")
assert jpg.exists() and jpg.stat().st_size > 10000, "Missing or tiny header JPG"
assert jpg.read_bytes()[:3] == b"\xff\xd8\xff", "Invalid JPEG magic"

for pk in ("full_32m", "sample_971k"):
    p = b["panels"][pk]
    for rk in ("arm64_vs_oracle", "c_neon_vs_oracle", "c_scalar_vs_oracle"):
        pa = p["parity"][rk]
        assert pa["parity_class"] == "A", f"{pk} {rk} parity class is {pa['parity_class']}, expected A"
        assert pa["max_abs_err"] < 1e-11
    assert "wall_speedups" in p and p["wall_speedups"]["vs_c_neon"] > 0
    assert p["timings"]["arm64_neon"]["cntfrq_hz"] > 0
    assert p["timings"]["c_neon"]["cntfrq_hz"] > 0

# README-vs-JSON consistency checks
readme = pathlib.Path("README.md").read_text(encoding="utf-8")
full = b["panels"]["full_32m"]
samp = b["panels"]["sample_971k"]
expected_tokens = [
    f"{actual_sz:,}",
    actual_sha,
    f"{b['binary']['neon_2d_opcode_count']}",
    f"{full['timings']['arm64_neon']['median_ms']:.2f} ms",
    f"{full['timings']['c_neon']['median_ms']:.2f} ms",
    f"{full['timings']['c_scalar']['median_ms']:.2f} ms",
    f"{full['timings']['arm64_neon']['median_wall_ms']:.2f} ms",
    f"{full['speedups']['vs_c_neon']:.2f}×",
    f"{full['wall_speedups']['vs_c_neon']:.2f}×",
    f"{samp['timings']['arm64_neon']['median_ms']:.2f} ms",
    f"{samp['timings']['c_neon']['median_ms']:.2f} ms",
    f"{full['economics']['model1_kwh']['contrasts'][0]:+.5f}",
    f"{full['economics']['model1_kwh']['contrasts'][1]:+.5f}",
    f"{full['economics']['model1_kwh']['beta'][1]:+.5f}",
    f"{full['economics']['model2_continuous']['eta_kwh']:+.5f}",
    "<0.001",
]
for tok in expected_tokens:
    assert tok in readme, f"README.md missing JSON-verified receipt token: {tok!r}"
assert "0.000" not in readme or "0.000 kWh" in readme, "Unexpected 0.000 p-value in README.md"

print(
    f"  OK binary={actual_sz:,} B sha256={actual_sha[:12]}... ({b['binary']['neon_2d_opcode_count']} NEON .2d) | "
    f"{png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"32.8M rows={full['timings']['arm64_neon']['median_ms']:.2f}ms "
    f"({full['timings']['arm64_neon']['throughput_m_obs_s']:.1f}M obs/s, {full['speedups']['vs_c_neon']:.2f}x vs NEON-C, Class A) | "
    f"README-vs-JSON OK"
)
PY

echo "=== ALL 6 GATES PASSED ==="
