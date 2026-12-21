#!/usr/bin/env python3
"""Promote a libFuzzer crash artifact (`fuzz/artifacts/<target>/crash-*`) into a permanent text
regression case in `harness/cases/10_fuzz_regressions.jsonl` with `provenance: "fuzz-crash"`.

Usage:
  python3 fuzz/promote_crash.py <target: frame|shard|statepage> <artifact_path> <expected_code> <note>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "harness" / "cases" / "10_fuzz_regressions.jsonl"

TARGET_TO_CONTAINER = {
    "frame": ("cowr", ["rust", "py", "wasm"]),
    "shard": ("cwrf", ["rust", "wasm"]),
    "statepage": ("cwsp", ["rust", "wasm"]),
}


def main() -> int:
    if len(sys.argv) < 5:
        print(
            "Usage: python3 fuzz/promote_crash.py <frame|shard|statepage> <artifact_path> <expect_code> <note>",
            file=sys.stderr,
        )
        return 2

    target = sys.argv[1]
    artifact = Path(sys.argv[2])
    expect_code = sys.argv[3]
    note = sys.argv[4]

    if target not in TARGET_TO_CONTAINER:
        print(f"Unknown target '{target}'", file=sys.stderr)
        return 2
    raw = artifact.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    container, oracles = TARGET_TO_CONTAINER[target]
    case_id = f"FC_{target}_{sha[:12]}"

    rec = {
        "id": case_id,
        "cls": "fuzz_regression",
        "seed_hex": raw.hex(),
        "ops": [],
        "expect": {"code": expect_code},
        "oracles": oracles,
        "max_allocs": None,
        "container": container,
        "provenance": "fuzz-crash",
        "note": f"fuzz-crash target={target} artifact={artifact.name} sha256={sha}: {note}",
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    print(f"promoted {case_id} ({len(raw)}B) -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
