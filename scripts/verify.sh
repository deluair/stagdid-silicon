#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/6] Emitting build/silicon_stagdid..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_stagdid.py

echo "[3/6] Compiling matched clang -O3 baselines (1x4 scalar-tiled, 4x4 NEON 1c, 4x4 NEON multi-core)..."
clang -O3 -mcpu=native -lm baselines/c/stagdid.c -o build/c_stagdid
clang -O3 -mcpu=native -lm baselines/c/stagdid_simd.c -o build/c_stagdid_simd
clang -O3 -mcpu=native -lm -lpthread baselines/c/stagdid_mt.c -o build/c_stagdid_mt

echo "[4/6] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/6] Running pytest (encoder, hygiene, guards, Mammen moments, Class A/C parity)..."
PYTHONPATH=. uv run --with numpy,pytest pytest -q

echo "[6/6] Verifying data/manifest.json SHA-256 receipts..."
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        print(f"ERROR: Missing manifest file {path}", file=sys.stderr)
        sys.exit(1)
    if path.stat().st_size != entry["size_bytes"]:
        print(f"ERROR: Size mismatch for {path}", file=sys.stderr)
        sys.exit(1)
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        print(f"ERROR: SHA-256 mismatch for {path}", file=sys.stderr)
        sys.exit(1)
print(f"Verified {len(manifest['files'])} dataset manifest SHA-256 receipts.")
EOF

echo "ALL CHECKS PASSED."
