"""Binary size, signature, zero-symbol, disassembly, CI-local, privacy, and manifest tests."""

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
HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAIL_SUFFIX = "@users.noreply.github.com"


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


def test_binary_zero_mov_sp_or_xzr_reg31_bugs() -> None:
    """Verify no accidental reg-31 SP/XZR aliasing (`mov x*, sp` or `mov x*, xzr`)."""
    proc = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    bad = [
        line
        for line in proc.stdout.splitlines()
        if re.search(r"\bmov\s+x\d+,\s*(?:sp|xzr)\b", line)
    ]
    assert bad == [], f"Forbidden `mov x*, sp/xzr` instructions found: {bad[:5]}"


def test_no_github_workflows_directory() -> None:
    assert not (REPO_ROOT / ".github" / "workflows").exists()


def _tracked_text_files() -> list[pathlib.Path]:
    exts = {".py", ".c", ".sh", ".md", ".json", ".toml", ".do", ".txt"}
    roots = ["silicon", "baselines", "benchmarks", "scripts", "tests"]
    files: list[pathlib.Path] = []
    for sub in roots:
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir():
            for path in sub_dir.rglob("*"):
                if path.is_file() and path.suffix in exts:
                    files.append(path)
    for top in ("README.md", "pyproject.toml"):
        p = REPO_ROOT / top
        if p.is_file():
            files.append(p)
    return files


def test_no_personal_home_paths_or_emails_in_tracked_sources() -> None:
    path_leaks: list[str] = []
    email_leaks: list[str] = []
    for path in _tracked_text_files():
        txt = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(REPO_ROOT))
        if HOME_PATH_RE.search(txt):
            path_leaks.append(rel)
        for m in EMAIL_RE.findall(txt):
            if not m.endswith(ALLOWED_EMAIL_SUFFIX):
                email_leaks.append(f"{rel}:{m}")
    assert path_leaks == [], f"Personal path leak found in: {path_leaks}"
    assert email_leaks == [], f"Personal email leak found in: {email_leaks}"


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 4
    for entry in files:
        target = REPO_ROOT / entry["file"]
        assert target.is_file(), f"Missing manifest file: {target}"
        assert target.stat().st_size == entry["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]
