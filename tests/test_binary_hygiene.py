"""Binary size, signature, zero-symbol, disassembly, CI-local, path-leak, and manifest tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_stagdid"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 65536  # 64 KiB budget
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"
HOME_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/")


def test_binary_size_within_64kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} bytes > {MAX_BINARY_BYTES}"


def test_binary_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_nm_undefined_empty() -> None:
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert proc.stdout.strip() == "", f"Undefined external symbols found: {proc.stdout!r}"


def test_binary_zero_third_party_libraries() -> None:
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_binary_zero_mov_sp_bugs() -> None:
    proc = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    bad = [line for line in proc.stdout.splitlines() if re.search(r"\bmov\s+x\d+,\s*sp\b", line)]
    assert bad == [], f"Forbidden `mov x*, sp` instructions found: {bad[:5]}"


def test_no_github_workflows_directory() -> None:
    assert not (REPO_ROOT / ".github" / "workflows").exists()


def test_no_personal_home_paths_in_tracked_sources() -> None:
    roots = ["silicon", "baselines", "benchmarks", "scripts", "tests"]
    leaks: list[str] = []
    for sub in roots:
        for path in (REPO_ROOT / sub).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".c", ".sh", ".md", ".json"}:
                txt = path.read_text(encoding="utf-8", errors="ignore")
                if HOME_PATH_RE.search(txt):
                    leaks.append(str(path.relative_to(REPO_ROOT)))
    readme = REPO_ROOT / "README.md"
    if readme.is_file() and HOME_PATH_RE.search(readme.read_text(encoding="utf-8")):
        leaks.append("README.md")
    assert leaks == [], f"Personal path leak found in: {leaks}"


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 4
    for entry in files:
        target = REPO_ROOT / entry["file"]
        assert target.is_file(), f"Missing manifest file: {target}"
        assert target.stat().st_size == entry["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]
