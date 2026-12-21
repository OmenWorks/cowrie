#!/usr/bin/env python3
"""Mechanically enforced repository invariants for OmenWorks/cowrie.

Replaces prose rules in docs with executable CI assertions:
  1. Zero third-party Rust dependencies in root Cargo.lock.
  2. Version parity across Cargo.toml, pyproject.toml, wasm/package.json, python/cowrie/__init__.py.
  3. Canonical wire magics, domain-separation tags, and TTL/alignment constants in Rust core.
  4. Zero broken relative markdown links and zero internal/private leaks in public docs.
  5. Zero tracked build artifacts (target/, dist/, *.egg-info) in git.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_zero_external_rust_crates() -> None:
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    names = {pkg["name"] for pkg in lock.get("package", [])}
    assert names == {"cowrie-core", "cowrie-lease", "cowrie-cli"}, (
        f"Root Cargo.lock must remain zero-dependency ({{cowrie-core, cowrie-lease, cowrie-cli}}), got: {sorted(names)}"
    )


def test_version_parity() -> None:
    cargo_ver = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    pyproj_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    wasm_ver = json.loads((ROOT / "wasm/package.json").read_text(encoding="utf-8"))["version"]
    init_txt = (ROOT / "python/cowrie/__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', init_txt, re.M)
    assert m, "Missing __version__ in python/cowrie/__init__.py"
    py_ver = m.group(1)
    assert cargo_ver == pyproj_ver == wasm_ver == py_ver, (
        f"Version drift: Cargo={cargo_ver}, pyproject={pyproj_ver}, wasm={wasm_ver}, python={py_ver}"
    )


def test_wire_magics_and_security_domains() -> None:
    crates_dir = ROOT / "crates"
    expected = {
        "cowrie-core/src/canonical.rs": ['b"COWR"'],
        "cowrie-core/src/shard.rs": ['b"CWRF"', 'b"CWSP"', "16384"],
        "cowrie-core/src/wal.rs": ['b"CWAL"', 'b"CWLR"'],
        "cowrie-core/src/ed25519.rs": [
            'b"COWRIE_CAP_V2\\0"',
            'b"COWRIE_TAINT_SET_V1\\0"',
            'b"CWNL0002"',
            "DEFAULT_MAX_CAP_TTL_SECS: u64 = 300",
        ],
        "cowrie-core/src/evidence.rs": [
            'b"COWRIE_TRUST_BUNDLE_V1\\0"',
            'b"COWRIE_EVIDENCE_BUNDLE_V1\\0"',
            'b"COWRIE_EVIDENCE_SEAL_V1\\0"',
        ],
        "cowrie-lease/src/lib.rs": [
            '"COWRIE_LEASE_V1"',
            'b"COWRIE_LEASE_V1\\0"',
            'b"COWRIE_LEASE_V1_HIGH_RISK\\0"',
            'b"COWRIE_LEASE_REVOKE_V1\\0"',
        ],
    }
    for rel_path, tokens in expected.items():
        txt = (crates_dir / rel_path).read_text(encoding="utf-8")
        for tok in tokens:
            assert tok in txt, f"Missing wire/domain constant {tok!r} in crates/{rel_path}"


def test_public_docs_links_and_hygiene() -> None:
    forbidden = ["/home/omen", "bendweb-live", "npx cowrie-ai", "Wire Firewall"]
    md_files = []
    for rel in (
        "README.md",
        "README.pypi.md",
        "SPEC.md",
        "CHANGELOG.md",
    ):
        p = ROOT / rel
        if p.exists():
            md_files.append(p)
    for folder in ("docs", "adapters", "formal", "harness", "fuzz"):
        d = ROOT / folder
        if d.exists():
            for p in d.rglob("*.md"):
                if "archive" in p.parts:
                    continue
                md_files.append(p)

    broken: list[str] = []
    leaks: list[str] = []
    for p in sorted(set(md_files)):
        txt = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(ROOT).as_posix()
        for bad in forbidden:
            if bad in txt and rel != "CHANGELOG.md":
                leaks.append(f"{rel}: contains {bad!r}")
        for target in re.findall(r'(?:href="|srcset="|src="|\]\()([^)"#\s]+)', txt):
            if target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            resolved = (p.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{rel} -> {target}")

    assert not broken, "Broken relative markdown links:\n  " + "\n  ".join(broken)
    assert not leaks, "Internal/private string leaks in public docs:\n  " + "\n  ".join(leaks)


def test_readme_pypi_absolute_urls() -> None:
    p = ROOT / "README.pypi.md"
    if not p.exists():
        return
    txt = p.read_text(encoding="utf-8")
    assert 'src="docs/assets/' not in txt
    assert 'href="SPEC.md"' not in txt
    assert "(docs/" not in txt
    assert "https://raw.githubusercontent.com/OmenWorks/cowrie/" in txt


def test_no_tracked_build_artifacts() -> None:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    tracked = out.splitlines()
    bad = [
        line for line in tracked
        if any(seg in line.split("/") for seg in ("target", "dist", "__pycache__"))
        or line.endswith((".so", ".dylib", ".dll", ".pyc"))
        or ".egg-info/" in line
    ]
    assert not bad, f"Build artifacts must not be tracked in git: {bad[:10]}"


def test_no_internal_doc_bloat_and_manifest_parity() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    forbidden_prefixes = ("reports/", "docs/archive/")
    forbidden_exact = {"RETRACTION.md", "ROADMAP.md", "docs/laws-plain-english.md", "formal/AUDIT.md", "receipts/RUN-INDEX.md"}
    leaked_docs = [
        f for f in tracked
        if f.startswith(forbidden_prefixes) or f in forbidden_exact
    ]
    assert not leaked_docs, f"Internal/pruned doc bloat must not be tracked in git: {leaked_docs[:10]}"

    # Every explicit `include` target in MANIFEST.in must exist on disk
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    missing = []
    for line in manifest.splitlines():
        if line.startswith("include "):
            for tok in line.split()[1:]:
                if not (ROOT / tok).exists():
                    missing.append(tok)
    assert not missing, f"MANIFEST.in references missing files: {missing}"


def main() -> int:
    tests = [
        test_zero_external_rust_crates,
        test_version_parity,
        test_wire_magics_and_security_domains,
        test_public_docs_links_and_hygiene,
        test_readme_pypi_absolute_urls,
        test_no_tracked_build_artifacts,
        test_no_internal_doc_bloat_and_manifest_parity,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} COWRIE INVARIANT LINTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
