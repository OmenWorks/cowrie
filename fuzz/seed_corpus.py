#!/usr/bin/env python3
"""Materialize the committed text seed corpus (`harness/cases/*.jsonl` + `fuzz/seeds/*.jsonl`)
into the gitignored `fuzz/corpus/{frame,shard,statepage}/` directories for `cargo-fuzz`.

Enforces Step 6 corpus discipline:
  - Committed seed sources are 100% text (hex + ops), <= 10 MB total, <= 1,000 inputs.
  - Every materialized seed file obeys `-max_len=65536` (inputs > 65536B are skipped with a counter).
  - Deduplicated by SHA-256 per target.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "harness" / "cases"
FUZZ_DIR = ROOT / "fuzz"
SEEDS_DIR = FUZZ_DIR / "seeds"
CORPUS_DIR = FUZZ_DIR / "corpus"

MAX_TEXT_BYTES = 10 * 1024 * 1024  # 10 MB ceiling
MAX_INPUTS = 1000
MAX_LEN = 65536

sys.path.insert(0, str(ROOT / "harness"))
from gen_phase1_cases import apply_ops_py  # noqa: E402


def classify_target(rec: dict, payload: bytes) -> str | None:
    explicit = rec.get("target")
    if explicit in ("frame", "shard", "statepage"):
        return explicit
    container = rec.get("container")
    if container == "cowr":
        return "frame"
    if container == "cwrf":
        return "shard"
    if container == "cwsp":
        return "statepage"
    if container == "cwal":
        return None
    # Auto-sniff Phase 1 cases without explicit container
    if len(payload) >= 68 and (payload[:4] == b"CWRF" or payload[-4:] == b"CWRF") and payload[64:68] == b"CWSP":
        return "statepage"
    if payload[:4] == b"CWRF" or (len(payload) >= 76 and payload[:4] != b"COWR" and payload[-4:] == b"CWRF"):
        return "shard"
    return "frame"


def main() -> int:
    source_files = sorted(CASES_DIR.glob("*.jsonl")) + sorted(SEEDS_DIR.glob("*.jsonl"))
    total_text_bytes = sum(p.stat().st_size for p in source_files)
    assert total_text_bytes <= MAX_TEXT_BYTES, (
        f"Committed text seed corpus {total_text_bytes}B exceeds 10 MB limit ({MAX_TEXT_BYTES}B)"
    )

    counts = {"frame": 0, "shard": 0, "statepage": 0}
    seen: dict[str, set[str]] = {k: set() for k in counts}
    skipped_oversize = 0
    total_inputs = 0

    for target in counts:
        (CORPUS_DIR / target).mkdir(parents=True, exist_ok=True)

    for src in source_files:
        for raw_line in src.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            total_inputs += 1
            rec = json.loads(line)
            payload = apply_ops_py(rec["seed_hex"], rec.get("ops") or [])
            target = classify_target(rec, payload)
            if target is None:
                continue
            if len(payload) > MAX_LEN:
                skipped_oversize += 1
                continue
            digest = hashlib.sha256(payload).hexdigest()
            if digest in seen[target]:
                continue
            seen[target].add(digest)
            out_path = CORPUS_DIR / target / f"{digest[:16]}.seed"
            if not out_path.exists():
                out_path.write_bytes(payload)
            counts[target] += 1

    assert total_inputs <= MAX_INPUTS, (
        f"Committed seed count {total_inputs} exceeds ceiling {MAX_INPUTS}"
    )

    print(
        f"SEED CORPUS READY: text={total_text_bytes}B ({total_inputs} inputs <= {MAX_INPUTS}, <= 10MB) | "
        f"materialized: frame={counts['frame']} shard={counts['shard']} "
        f"statepage={counts['statepage']} | "
        f"skipped_gt_{MAX_LEN}={skipped_oversize}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
