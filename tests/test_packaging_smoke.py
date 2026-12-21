#!/usr/bin/env python3
"""Packaging & Clean-Venv Install Smoke Test for `cowrie-ai` v2.0.0.

Verifies:
  1. Built `sdist` (.tar.gz) and platform `.whl` exist in `WHEEL_DIR` (default `/tmp/cowrie-dist`)
     with ZERO build artifacts (`target/`, `build/`, `dist/`, `*.egg-info`) inside the source tree.
  2. Wheel bundles native `cowrie/libcowrie_core.so`, `cowrie/_bin/cowrie`, `cowrie/profiles.py`,
     and `cowrie_vllm_adapters/_plugin.py`, and wheel `METADATA` uses absolute PyPI-safe URLs.
  3. Sdist bundles Rust sources (`Cargo.toml`, `Cargo.lock`, `crates/`), Python sources, `README.md`,
     `README.pypi.md`, `CHANGELOG.md`, `SPEC.md`, and `docs/SECURITY.md`.
  4. Fresh isolated venv in `/tmp` installs ONLY from the `.whl` (with `COWRIE_LIB`/`COWRIE_BIN`/
     `CARGO_TARGET_DIR` unset so bundled binaries inside `site-packages` MUST be used):
     - `cowrie --help`, `cowrie lease --help`, `cowrie lease issue --help`, `cowrie verify-bundle --help`,
       `cowrie mcp-proxy --help`, and `cowrie --version` (`cowrie 2.0.0`)
     - `python -c "import cowrie; print(cowrie.__version__)"` (`2.0.0`)
     - `vllm.general_plugins` entry point visible via `importlib.metadata`
     - End-to-end `COWR` encode/verify/decode roundtrip + `S3` taint + Capability V2 + Profile E/C.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
WHEEL_DIR = Path(os.environ.get("WHEEL_DIR", "/tmp/cowrie-dist"))
EXPECTED_VERSION = "2.0.0"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # 1. Verify source worktree has ZERO build artifacts
    for forbidden in ("target", "build", "dist", "cowrie_ai.egg-info"):
        fp = REPO_ROOT / forbidden
        assert not fp.exists(), f"Forbidden build artifact inside source worktree: {fp}"

    wheels = sorted(WHEEL_DIR.glob(f"cowrie_ai-{EXPECTED_VERSION}-*.whl"))
    sdists = sorted(WHEEL_DIR.glob(f"cowrie_ai-{EXPECTED_VERSION}.tar.gz"))
    assert len(wheels) == 1, f"Expected 1 wheel in {WHEEL_DIR}, found {wheels}"
    assert len(sdists) == 1, f"Expected 1 sdist in {WHEEL_DIR}, found {sdists}"
    whl_path = wheels[0]
    sdist_path = sdists[0]

    # 2. Inspect wheel contents
    with zipfile.ZipFile(whl_path) as zf:
        names = set(zf.namelist())
        for req in (
            "cowrie/__init__.py",
            "cowrie/_cli.py",
            "cowrie/profiles.py",
            "cowrie/libcowrie_core.so",
            "cowrie/libcowrie_lease.so",
            "cowrie/_bin/cowrie",
            "cowrie_vllm_adapters/_plugin.py",
            "cowrie_vllm_adapters/cowrie_kv_connector.py",
            f"cowrie_ai-{EXPECTED_VERSION}.dist-info/entry_points.txt",
        ):
            assert req in names, f"Missing required wheel member: {req}"
        ep_txt = zf.read(f"cowrie_ai-{EXPECTED_VERSION}.dist-info/entry_points.txt").decode("utf-8")
        assert "[vllm.general_plugins]" in ep_txt and "cowrie_kv_connector" in ep_txt
        meta_txt = zf.read(f"cowrie_ai-{EXPECTED_VERSION}.dist-info/METADATA").decode("utf-8")
        assert f"https://raw.githubusercontent.com/OmenWorks/cowrie/v{EXPECTED_VERSION}/docs/assets/cowrie-banner-dark.svg" in meta_txt
        assert 'src="docs/assets/' not in meta_txt and 'href="SPEC.md"' not in meta_txt and "(docs/" not in meta_txt

    # 3. Inspect sdist contents
    with tarfile.open(sdist_path, "r:gz") as tf:
        tnames = set(tf.getnames())
        prefix = f"cowrie_ai-{EXPECTED_VERSION}/"
        for req in (
            "Cargo.toml",
            "Cargo.lock",
            "pyproject.toml",
            "setup.py",
            "README.md",
            "README.pypi.md",
            "CHANGELOG.md",
            "SPEC.md",
            "LICENSE",
            "docs/SECURITY.md",
            "crates/cowrie-core/src/lib.rs",
            "crates/cowrie-lease/src/lib.rs",
            "crates/cowrie-cli/src/main.rs",
            "python/cowrie/__init__.py",
            "python/cowrie/profiles.py",
            "adapters/vllm/_plugin.py",
        ):
            assert (prefix + req) in tnames, f"Missing required sdist member: {req}"

    # 4. Clean isolated venv install proof (outside repo, stripped env so ONLY wheel artifacts can load!)
    with tempfile.TemporaryDirectory(prefix="cowrie_clean_venv_") as td:
        venv_dir = Path(td) / "venv"
        venv.create(venv_dir, with_pip=True)
        py_bin = venv_dir / "bin" / "python"
        pip_bin = venv_dir / "bin" / "pip"
        cowrie_bin = venv_dir / "bin" / "cowrie"

        clean_env = {
            "PATH": f"{venv_dir / 'bin'}:/usr/bin:/bin",
            "HOME": td,
            "LANG": "C.UTF-8",
            # Point CARGO_TARGET_DIR to a non-existent path so bundled wheel binaries MUST be used!
            "CARGO_TARGET_DIR": str(Path(td) / "nonexistent_cargo_target"),
        }

        subprocess.run(
            [str(pip_bin), "install", "--no-deps", "--no-index", str(whl_path)],
            cwd=td,
            env=clean_env,
            check=True,
        )

        # 4a. `cowrie --help`, subcommand `--help`, & `cowrie --version`
        help_out = subprocess.run([str(cowrie_bin), "--help"], cwd=td, env=clean_env, capture_output=True, text=True, check=True)
        combined_help = help_out.stdout + help_out.stderr
        assert f"cowrie {EXPECTED_VERSION}" in combined_help and "mcp-proxy" in combined_help
        for sub_args in (
            ["lease", "--help"],
            ["lease", "issue", "--help"],
            ["lease", "digest", "--help"],
            ["lease", "rollback", "--help"],
            ["verify-bundle", "--help"],
            ["mcp-proxy", "--help"],
        ):
            subprocess.run([str(cowrie_bin), *sub_args], cwd=td, env=clean_env, capture_output=True, text=True, check=True)
        ver_out = subprocess.run([str(cowrie_bin), "--version"], cwd=td, env=clean_env, capture_output=True, text=True, check=True)
        assert ver_out.stdout.strip() == f"cowrie {EXPECTED_VERSION}"

        # 4b. `python -c "import cowrie; print(cowrie.__version__)"` + vLLM entry point + COWR/S3/CapV2/Profile roundtrip
        smoke_code = (
            "import importlib.metadata as md, json, os, time, cowrie\n"
            "print('VERSION=' + cowrie.__version__)\n"
            f"assert cowrie.__version__ == '{EXPECTED_VERSION}'\n"
            "lib_path = cowrie._find_lib()\n"
            "print('BUNDLED_LIB=' + lib_path)\n"
            "assert 'site-packages' in lib_path and lib_path.endswith('libcowrie_core.so')\n"
            "eps = [f'{ep.name}={ep.value}' for ep in md.entry_points(group='vllm.general_plugins') if 'cowrie' in ep.name]\n"
            "print('VLLM_PLUGINS=' + json.dumps(eps))\n"
            "assert eps == ['cowrie_kv_connector=cowrie_vllm_adapters._plugin:register_vllm_plugin']\n"
            "# End-to-end COWR encode/verify/decode roundtrip\n"
            "f1 = cowrie.encode_json({'b': 2, 'a': [1, 2, 3]}, authority=cowrie.AUTH_VERIFIED_TOOL)\n"
            "f2 = cowrie.encode_json({'a': [1, 2, 3], 'b': 2}, authority=cowrie.AUTH_VERIFIED_TOOL)\n"
            "assert f1 == f2\n"
            "ver = cowrie.verify_frame(f1)\n"
            "dec = json.loads(cowrie.decode_to_json(f1))\n"
            "assert dec == {'a': [1, 2, 3], 'b': 2}\n"
            "# S3 capsule taint preservation + Capability V2 + Profiles\n"
            "ext = cowrie.encode_json({'x': 'untrusted'}, authority=cowrie.AUTH_UNTRUSTED_EXT)\n"
            "cap = cowrie.encode_s3_capsule({'k': 'v'}, source_frames=[ext], authority=cowrie.AUTH_SYS_POLICY)\n"
            "assert cowrie.decode_s3_capsule(cap)['tainted'] is True\n"
            "seed = os.urandom(32); pk = cowrie.ed25519_pubkey(seed); now = int(time.time())\n"
            "cid = cowrie.verify_frame(ext)['cid']\n"
            "tok = cowrie.sign_capability_v2(seed, cid, 'shell_exec', 'run_shell', {'cmd': 'ok'}, 'local', 's1', now, now + 60)\n"
            "assert cowrie.verify_capability_v2(pk, tok, expected_target_cid_34=cid, expected_action='shell_exec', expected_tool_name='run_shell', expected_args={'cmd': 'ok'}, expected_destination='local', expected_session_id='s1', now_unix=now + 1)\n"
            "assert cowrie.PROFILE_C.min_statepage_ctx_tokens == 32768 and cowrie.PROFILE_C.refuse_overlayfs is True\n"
            "print('ROUNDTRIP_CID=' + ver['cid'].hex())\n"
            "print('CLEAN_VENV_PROOF=PASS')\n"
        )
        run_py = subprocess.run([str(py_bin), "-c", smoke_code], cwd=td, env=clean_env, capture_output=True, text=True, check=True)
        print(run_py.stdout.strip())
        assert "CLEAN_VENV_PROOF=PASS" in run_py.stdout

    print(f"ARTIFACT_SDIST={sdist_path} size={sdist_path.stat().st_size} sha256={_sha256_file(sdist_path)}")
    print(f"ARTIFACT_WHEEL={whl_path} size={whl_path.stat().st_size} sha256={_sha256_file(whl_path)}")
    print("PACKAGING SMOKE SUITE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
