#!/usr/bin/env python3
"""Generate Phase 2 Step 4 adversarial manifests under `harness/cases/`:
  - 05_step4_prefix_sweep.jsonl      (8 new diverse Plane A seeds, every cut 0..=N -> 11 total seeds w/ Phase 1)
  - 06_step4_byteset_sweep.jsonl     (curated byte-set sweeps at documented structural offsets: Plane A + CWRF)
  - 07_step4_tag_boundaries.jsonl    (all 256 tag bytes 0x00..=0xFF: valid, inline FIXINT, and reserved)
  - 08_step4_length_depth_keys.jsonl (length-lie family, depth ladder 63/64/65/66/500, 255/256/257 key escape)

Zero external dependencies. Does not touch Phase 1 manifests (`00_..04_*.jsonl`) or existing expectations.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "harness" / "cases"
VECTORS_PATH = ROOT / "tests" / "vectors.json"

sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "harness"))

from independent_cowr_oracle import OracleError, verify_and_decode_cowr  # noqa: E402
from gen_phase1_cases import apply_ops_py  # noqa: E402


HDR_V1 = bytes.fromhex("434f575201020100")  # COWR v1 auth=0x02(VERIFIED_TOOL) epi=0x01(OBSERVED) flags=0x00


def enc_uvarint(n: int) -> bytes:
    assert n >= 0
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def enc_zigzag(v: int) -> int:
    if v >= 0:
        return v << 1
    return ((-v) << 1) - 1


def make_frame(dict_keys: list[bytes], body: bytes, hdr: bytes = HDR_V1) -> bytes:
    out = bytearray(hdr)
    out += enc_uvarint(len(dict_keys))
    for k in dict_keys:
        out += enc_uvarint(len(k))
        out += k
    out += body
    return bytes(out)


def cid_hex(buf: bytes) -> str:
    return (b"\x12\x20" + hashlib.sha256(buf).digest()).hex()


def oracle_expect_plane_a(buf: bytes) -> tuple[dict, str | None]:
    """Ask the untouched pure-Python reference oracle for the Plane A disposition."""
    try:
        res = verify_and_decode_cowr(buf)
        ch = res["cid"].hex()
        return {"code": "OK", "cid": ch}, ch
    except OracleError as e:
        return {"code": e.code}, None


def case_rec(
    case_id: str,
    cls: str,
    seed_hex: str,
    ops: list[dict],
    expect: dict,
    oracles: list[str],
    note: str,
    max_allocs: int | None = 0,
    min_allocs: int | None = None,
    container: str | None = None,
) -> dict:
    rec: dict = {
        "id": case_id,
        "cls": cls,
        "seed_hex": seed_hex,
        "ops": ops,
        "expect": expect,
        "oracles": oracles,
        "max_allocs": max_allocs,
        "note": note,
    }
    if min_allocs is not None:
        rec["min_allocs"] = min_allocs
    if container is not None:
        rec["container"] = container
    return rec


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------------
# 1. Full prefix sweep over 8 new diverse seeds (11 total seeds w/ Phase 1)
# ---------------------------------------------------------------------------
def build_prefix_sweep() -> list[dict]:
    cls = "prefix_truncation_sweep"
    records: list[dict] = []

    # 8 diverse canonical seeds spanning every Plane A tag and multi-byte construct:
    # S1: array of null/bool/fixint boundaries
    s1 = make_frame([], bytes.fromhex("070500010240bf"))
    # S2: negative int -1000 (TAG_INT with multi-byte zigzag varint 1999 = cf 0f)
    s2 = make_frame([], b"\x03" + enc_uvarint(enc_zigzag(-1000)))
    # S3: u64::MAX (TAG_UINT with maximal 10-byte varint)
    s3 = make_frame([], b"\x09" + enc_uvarint((1 << 64) - 1))
    # S4: TAG_BYTES binary blob [0x00, 0xde, 0xad, 0xbe, 0xef]
    s4 = make_frame([], b"\x06\x05\x00\xde\xad\xbe\xef")
    # S5: TAG_STR containing 4-byte UTF-8 sequence ("a🚀" = 61 f0 9f 9a 80)
    s5 = make_frame([], b"\x05\x05" + "a🚀".encode("utf-8"))
    # S6: nested map {"a": {"b": -1}} (2 dict keys + nested TAG_MAP + negative TAG_INT)
    s6 = make_frame([b"a", b"b"], bytes.fromhex("0801000801010301"))
    # S7: TAG_TENSOR_REF (arena_idx=128 [2B varint], dtype=f16(1), ndim=2, dims=[2, 256], space="kv")
    s7 = make_frame(
        [],
        b"\x0a"
        + enc_uvarint(128)
        + bytes([1, 2])
        + enc_uvarint(2)
        + enc_uvarint(256)
        + enc_uvarint(2)
        + b"kv",
    )
    # S8: empty key "" and NUL-bearing key "\0" in sorted dict: {"": 0, "\0": true}
    s8 = make_frame([b"", b"\x00"], bytes.fromhex("080200400102"))

    seeds = [
        ("S1_arr_scalars", s1, "array [null, false, true, 0, 127]"),
        ("S2_neg_int", s2, "TAG_INT -1000 (2-byte zigzag varint)"),
        ("S3_uint_max", s3, "TAG_UINT u64::MAX (10-byte varint)"),
        ("S4_bytes", s4, "TAG_BYTES 5-byte binary blob"),
        ("S5_utf8_emoji", s5, "TAG_STR 4-byte UTF-8 emoji 'a\\U0001f680'"),
        ("S6_nested_map", s6, "nested map {'a':{'b':-1}} with 2 dict keys"),
        ("S7_tensor_ref", s7, "TAG_TENSOR_REF arena=128 f16 [2,256] 'kv'"),
        ("S8_empty_nul_key", s8, "map with empty key '' and NUL key '\\x00'"),
    ]

    for tag, raw, desc in seeds:
        # Assert seed itself is strictly valid canonical COWR
        full_exp, _ = oracle_expect_plane_a(raw)
        assert full_exp.get("code") == "OK", f"Seed {tag} not valid: {full_exp}"
        seed_hex = raw.hex()
        n = len(raw)
        for cut in range(n + 1):
            ops = [] if cut == n else [{"op": "truncate", "off": 0, "len": cut}]
            derived = apply_ops_py(seed_hex, ops)
            assert derived == raw[:cut]
            exp, _ = oracle_expect_plane_a(derived)
            # Class 7 invariant: outcome set MUST be subset of {ERR_TRUNCATED, OK}
            assert exp["code"] in ("ERR_TRUNCATED", "OK"), (
                f"Prefix sweep violation on {tag} cut {cut}/{n}: got {exp['code']}"
            )
            records.append(
                case_rec(
                    f"P4_{tag}_cut_{cut:02d}",
                    cls,
                    seed_hex,
                    ops,
                    exp,
                    ["rust", "py", "wasm"],
                    f"Step 4 prefix sweep cut {cut}/{n} of {desc}",
                    max_allocs=0,
                )
            )

    return records


# ---------------------------------------------------------------------------
# 2. Byte-set sweep at documented structural offsets (Plane A + CWRF)
# ---------------------------------------------------------------------------
def build_byteset_sweep(vectors: dict) -> list[dict]:
    cls = "structural_bitflip"
    records: list[dict] = []

    # Plane A structured frame `M_struct`: {"a": [1, 2], "b": "hi"} (25 bytes)
    # Exact structural offset table (documented for auditability):
    #   off=8  : dict length (`nkeys` uvarint, orig=0x02) -> tests dict under/over-count & varint continuation
    #   off=13 : root tag byte (`TAG_MAP`, orig=0x08) -> tests scalar/container tag confusion & reserved tags
    #   off=14 : map entry count (`cnt`, orig=0x02) -> tests map under/over-count & varint continuation
    #   off=17 : nested array count (`cnt`, orig=0x02) -> tests inner container count mutation
    #   off=18 : first element value (`FIXINT 1`, orig=0x41) -> tests valid delta-CID accept + tag corruption
    #   off=24 : last value byte (`'i'` in `"hi"`, orig=0x69) -> tests valid UTF-8 delta-CID + invalid UTF-8
    m_struct = make_frame([b"a", b"b"], bytes.fromhex("080200070241420105026869"))
    assert len(m_struct) == 25
    seed_exp, seed_cid = oracle_expect_plane_a(m_struct)
    assert seed_exp["code"] == "OK" and seed_cid is not None
    m_hex = m_struct.hex()

    plane_a_offsets: list[tuple[str, int, list[int], str]] = [
        ("dict_len", 8, [0x00, 0x01, 0x03, 0x7F, 0x80, 0xFF], "dict nkeys varint byte"),
        ("root_tag", 13, [0x00, 0x07, 0x0B, 0x40, 0x80, 0xFF], "root value tag byte (TAG_MAP)"),
        ("map_cnt", 14, [0x00, 0x01, 0x03, 0x7F, 0x80, 0xFF], "root TAG_MAP count byte"),
        ("arr_cnt", 17, [0x00, 0x01, 0x03, 0x7F, 0x80, 0xFF], "nested TAG_ARRAY count byte"),
        ("first_val", 18, [0x00, 0x03, 0x04, 0x0B, 0x40, 0xBF, 0xFF], "first array element value byte"),
        ("last_val", 24, [0x00, 0x41, 0x7F, 0x80, 0xC0, 0xFF], "last string payload byte ('i' in 'hi')"),
    ]

    for label, off, byte_set, desc in plane_a_offsets:
        orig = m_struct[off]
        for bval in byte_set:
            if bval == orig:
                continue
            ops = [{"op": "set", "off": off, "len": 1, "val": f"{bval:02x}"}]
            derived = apply_ops_py(m_hex, ops)
            exp, got_cid = oracle_expect_plane_a(derived)
            if got_cid is not None:
                assert got_cid != seed_cid, f"CID collision on {label}@{off}=0x{bval:02x}!"
                delta_note = " (valid mutation: MUST change CID)"
            else:
                delta_note = ""
            records.append(
                case_rec(
                    f"BS_cowr_{label}_off{off:02d}_v{bval:02x}",
                    cls,
                    m_hex,
                    ops,
                    exp,
                    ["rust", "py", "wasm"],
                    f"Step 4 byte-set sweep: {desc} (off={off}, 0x{orig:02x}->0x{bval:02x}){delta_note}",
                    max_allocs=0,
                )
            )

    # CWRF shard footer entry + EOF trailer structural offsets (reusing compact clean_shard seed)
    clean_shard = bytes.fromhex(vectors["clean_shard_hex"])
    head_a = clean_shard[:351]
    tensor_cycle = clean_shard[16384 : 16384 + 256]
    footer = clean_shard[32768:]
    shard_seed_hex = (head_a + footer).hex()
    shard_base_ops = [
        {"op": "repeat", "off": 351, "len": 16384 - 351, "val": "00"},
        {"op": "repeat", "off": 16384, "len": 16, "val": tensor_cycle.hex()},
        {"op": "repeat", "off": 20480, "len": 32768 - 20480, "val": "00"},
    ]
    assert apply_ops_py(shard_seed_hex, shard_base_ops) == clean_shard

    # Parse CWRF 64-byte header dynamically to derive exact footer entry & trailer offsets
    frame_cnt, tensor_cnt = struct.unpack_from("<II", clean_shard, 8)
    footer_off = struct.unpack_from("<Q", clean_shard, 48)[0]
    tensor_dir_off = footer_off + frame_cnt * 44
    root_off = tensor_dir_off + tensor_cnt * 48
    trailer_foff_off = len(clean_shard) - 12
    eof_magic_off = len(clean_shard) - 4
    assert root_off + 34 == trailer_foff_off

    # Documented CWRF structural offsets:
    #   footer_off + 0        : frame[0].offset LSB (must equal expected_cur=64 -> ERR_INVALID_CONTRACT)
    #   footer_off + 8        : frame[0].len LSB (corrupts frame boundary/hash -> ERR_INVALID_CONTRACT or ERR_TRUNCATED)
    #   footer_off + 12       : frame[0].leaf_sha256[0] (Merkle leaf mismatch -> ERR_ROOT_MISMATCH)
    #   tensor_dir_off + 0    : tensor[0].offset LSB (breaks 16KB alignment -> ERR_UNALIGNED_ARENA)
    #   tensor_dir_off + 8    : tensor[0].len LSB (padding/merkle mismatch -> ERR_NON_ZERO_PAD or ERR_ROOT_MISMATCH)
    #   tensor_dir_off + 16   : tensor[0].merkle_4m[0] (tensor Merkle mismatch -> ERR_ROOT_MISMATCH)
    #   root_off + 2          : stored shard Merkle root byte 0 -> ERR_ROOT_MISMATCH
    #   trailer_foff_off + 0  : EOF trailer footer_off LSB -> ERR_CORRUPT_TRAILER
    #   trailer_foff_off + 7  : EOF trailer footer_off MSB -> ERR_CORRUPT_TRAILER
    #   eof_magic_off + 0     : EOF magic byte 0 ('C') -> ERR_CORRUPT_TRAILER
    #   eof_magic_off + 3     : EOF magic byte 3 ('F') -> ERR_CORRUPT_TRAILER
    cwrf_specs: list[tuple[str, int, list[tuple[int, str]], str]] = [
        (
            "f0_off",
            footer_off,
            [(0x00, "ERR_INVALID_CONTRACT"), (0x41, "ERR_INVALID_CONTRACT"), (0xFF, "ERR_INVALID_CONTRACT")],
            "CWRF footer frame[0].offset LSB",
        ),
        (
            "f0_len",
            footer_off + 8,
            [(0x00, "ERR_INVALID_CONTRACT"), (0xFF, "ERR_INVALID_CONTRACT")],
            "CWRF footer frame[0].len LSB",
        ),
        (
            "f0_leaf",
            footer_off + 12,
            [(0x00, "ERR_ROOT_MISMATCH"), (0x80, "ERR_ROOT_MISMATCH"), (0xFF, "ERR_ROOT_MISMATCH")],
            "CWRF footer frame[0].leaf_sha256[0]",
        ),
        (
            "t0_off",
            tensor_dir_off,
            [(0x01, "ERR_UNALIGNED_ARENA"), (0x80, "ERR_UNALIGNED_ARENA"), (0xFF, "ERR_UNALIGNED_ARENA")],
            "CWRF footer tensor[0].offset LSB",
        ),
        (
            "t0_merkle",
            tensor_dir_off + 16,
            [(0x00, "ERR_ROOT_MISMATCH"), (0x80, "ERR_ROOT_MISMATCH"), (0xFF, "ERR_ROOT_MISMATCH")],
            "CWRF footer tensor[0].merkle_4m[0]",
        ),
        (
            "root_b0",
            root_off + 2,
            [(0x00, "ERR_ROOT_MISMATCH"), (0x80, "ERR_ROOT_MISMATCH"), (0xFF, "ERR_ROOT_MISMATCH")],
            "CWRF Plane D stored Merkle root byte 0",
        ),
        (
            "trailer_foff_lo",
            trailer_foff_off,
            [(0x01, "ERR_CORRUPT_TRAILER"), (0x80, "ERR_CORRUPT_TRAILER"), (0xFF, "ERR_CORRUPT_TRAILER")],
            "CWRF EOF trailer footer_off LSB",
        ),
        (
            "trailer_foff_hi",
            trailer_foff_off + 7,
            [(0x01, "ERR_CORRUPT_TRAILER"), (0x80, "ERR_CORRUPT_TRAILER"), (0xFF, "ERR_CORRUPT_TRAILER")],
            "CWRF EOF trailer footer_off MSB",
        ),
        (
            "eof_magic_b0",
            eof_magic_off,
            [(0x00, "ERR_CORRUPT_TRAILER"), (0x58, "ERR_CORRUPT_TRAILER"), (0xFF, "ERR_CORRUPT_TRAILER")],
            "CWRF EOF trailer magic byte 0 ('C')",
        ),
        (
            "eof_magic_b3",
            eof_magic_off + 3,
            [(0x00, "ERR_CORRUPT_TRAILER"), (0x45, "ERR_CORRUPT_TRAILER"), (0xFF, "ERR_CORRUPT_TRAILER")],
            "CWRF EOF trailer magic byte 3 ('F')",
        ),
    ]

    for label, off, pairs, desc in cwrf_specs:
        orig = clean_shard[off]
        for bval, exp_code in pairs:
            if bval == orig:
                continue
            ops = shard_base_ops + [{"op": "set", "off": off, "len": 1, "val": f"{bval:02x}"}]
            records.append(
                case_rec(
                    f"BS_cwrf_{label}_v{bval:02x}",
                    cls,
                    shard_seed_hex,
                    ops,
                    {"code": exp_code},
                    ["rust", "wasm"],
                    f"Step 4 byte-set sweep: {desc} (off={off}, 0x{orig:02x}->0x{bval:02x})",
                    max_allocs=None,
                    container="cwrf",
                )
            )

    return records


# ---------------------------------------------------------------------------
# 3. Per-tag boundary set: ALL 256 tag bytes (0x00..=0xFF)
# ---------------------------------------------------------------------------
def build_all_256_tags() -> list[dict]:
    cls = "header_meta_padding_reserved"
    base_null = "434f5752010201000000"  # COWR v1 auth=2 epi=1 flags=0 nkeys=0 TAG_NULL
    records: list[dict] = []

    # Minimal canonical bodies for structured/variable-width valid tags 0x00..=0x0A
    valid_payloads: dict[int, tuple[bytes, str]] = {
        0x00: (b"\x00", "TAG_NULL"),
        0x01: (b"\x01", "TAG_FALSE"),
        0x02: (b"\x02", "TAG_TRUE"),
        0x03: (b"\x03\x01", "TAG_INT (-1)"),
        0x04: (b"\x04" + bytes(8), "TAG_FLOAT64 (+0.0)"),
        0x05: (b"\x05\x00", "TAG_STR (empty)"),
        0x06: (b"\x06\x00", "TAG_BYTES (empty)"),
        0x07: (b"\x07\x00", "TAG_ARRAY (empty)"),
        0x08: (b"\x08\x00", "TAG_MAP (empty)"),
        0x09: (b"\x09" + enc_uvarint(1 << 63), "TAG_UINT (2^63)"),
        0x0A: (b"\x0a\x00\x00\x01\x01\x01a", "TAG_TENSOR_REF (arena=0 f32 [1] 'a')"),
    }

    for tag in range(256):
        if tag in valid_payloads:
            body, desc = valid_payloads[tag]
            ops = [] if tag == 0x00 else [{"op": "splice", "off": 9, "len": 1, "val": body.hex()}]
            derived = apply_ops_py(base_null, ops)
            exp, _ = oracle_expect_plane_a(derived)
            assert exp["code"] == "OK", f"Valid tag 0x{tag:02x} failed: {exp}"
            oracles = ["rust", "py", "wasm"]
            note = f"Step 4 all-256-tags valid tag 0x{tag:02x} ({desc})"
        elif 0x40 <= tag <= 0xBF:
            ops = [{"op": "set", "off": 9, "len": 1, "val": f"{tag:02x}"}]
            derived = apply_ops_py(base_null, ops)
            exp, _ = oracle_expect_plane_a(derived)
            assert exp["code"] == "OK", f"FIXINT tag 0x{tag:02x} failed: {exp}"
            oracles = ["rust", "py", "wasm"]
            note = f"Step 4 all-256-tags inline FIXINT 0x{tag:02x} (value={tag - 0x40})"
        else:
            ops = [{"op": "set", "off": 9, "len": 1, "val": f"{tag:02x}"}]
            derived = apply_ops_py(base_null, ops)
            exp, _ = oracle_expect_plane_a(derived)
            assert exp["code"] == "ERR_RESERVED_TAG", f"Reserved tag 0x{tag:02x} got {exp}"
            oracles = ["rust", "py", "wasm"]
            note = f"Step 4 all-256-tags reserved tag 0x{tag:02x} -> ERR_RESERVED_TAG"

        records.append(
            case_rec(
                f"TAG_{tag:02x}",
                cls,
                base_null,
                ops,
                exp,
                oracles,
                note,
                max_allocs=0,
            )
        )

    assert len(records) == 256
    return records


# ---------------------------------------------------------------------------
# 4. Length-lie family + Depth ladder + 255/256/257 Key-count escape
# ---------------------------------------------------------------------------
def build_length_depth_keys() -> list[dict]:
    records: list[dict] = []
    base_fix0 = "434f5752010201000040"
    base_null = "434f5752010201000000"
    base_map1_null = make_frame([b"a"], b"\x00").hex()  # dict=["a"], body=null (we repeat 080100 before null)
    base_tref = make_frame([], b"\x0a\x00\x00\x01\x04\x03emb").hex()

    # --- 4A. Length-lie family (Class 6) ---
    uvar_2p61 = enc_uvarint(1 << 61).hex()
    uvar_2p60 = enc_uvarint(1 << 60).hex()
    uvar_2p63 = enc_uvarint(1 << 63).hex()
    uvar_2p20 = enc_uvarint(1 << 20).hex()
    uvar_u32_max = enc_uvarint(0xFFFF_FFFF).hex()
    uvar_2p32 = enc_uvarint(1 << 32).hex()
    uvar_65537 = enc_uvarint(65537).hex()
    uvar_256 = enc_uvarint(256).hex()
    uvar_257 = enc_uvarint(257).hex()

    length_specs: list[tuple[str, str, list[dict], str, str]] = [
        (
            "LL01_nkeys_2p61_eof",
            base_fix0,
            [{"op": "splice", "off": 8, "len": 2, "val": uvar_2p61}],
            "ERR_ALLOC_LIMIT",
            "nkeys=2^61 with 0 bytes left -> ERR_ALLOC_LIMIT (zero allocs)",
        ),
        (
            "LL02_nkeys_2p61_trailing",
            base_fix0,
            [{"op": "splice", "off": 8, "len": 1, "val": uvar_2p61}, {"op": "insert", "off": 17, "val": "01610162"}],
            "ERR_ALLOC_LIMIT",
            "nkeys=2^61 with trailing bytes -> ERR_ALLOC_LIMIT (zero allocs)",
        ),
        (
            "LL03_arr_cnt_2p60_3bytes",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "07" + uvar_2p60 + "404142"}],
            "ERR_ALLOC_LIMIT",
            "TAG_ARRAY count=2^60 with 3 bytes remaining -> ERR_ALLOC_LIMIT (zero allocs)",
        ),
        (
            "LL04_map_cnt_2x_gt_rem_trunc",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "080a" + "00" * 10}],
            "ERR_TRUNCATED",
            "TAG_MAP count=10 (within 64MiB budget) with 10 bytes left (map_cnt*2=20 > 10) -> ERR_TRUNCATED",
        ),
        (
            "LL05_map_cnt_2x_gt_rem_oom",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "08" + uvar_2p20 + "00" * 10}],
            "ERR_ALLOC_LIMIT",
            "TAG_MAP count=2^20 (2^20*64 + 32 > 64MiB) with 10 bytes left -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL06_map_cnt_2p63_overflow",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "08" + uvar_2p63 + "0040"}],
            "ERR_ALLOC_LIMIT",
            "TAG_MAP count=2^63 (map_cnt*2 u64 overflow) -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL07_str_len_u32_max",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "05" + uvar_u32_max + "616263"}],
            "ERR_TRUNCATED",
            "TAG_STR len=0xFFFFFFFF with 3 bytes remaining -> ERR_TRUNCATED (zero allocs)",
        ),
        (
            "LL08_bytes_len_u32_max",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "06" + uvar_u32_max + "deadbeef"}],
            "ERR_TRUNCATED",
            "TAG_BYTES len=0xFFFFFFFF with 4 bytes remaining -> ERR_TRUNCATED (zero allocs)",
        ),
        (
            "LL09_dict_klen_u32_max",
            base_fix0,
            [{"op": "splice", "off": 8, "len": 2, "val": "01" + uvar_u32_max + "6162"}],
            "ERR_TRUNCATED",
            "dict key len=0xFFFFFFFF with 2 bytes remaining -> ERR_TRUNCATED (zero allocs)",
        ),
        (
            "LL10_dict_klen_65537",
            base_fix0,
            [
                {"op": "splice", "off": 8, "len": 2, "val": "01" + uvar_65537},
                {"op": "repeat", "off": 12, "len": 65537, "val": "61"},
                {"op": "insert", "off": 12 + 65537, "val": "08010040"},
            ],
            "ERR_ALLOC_LIMIT",
            "dict key len=65537 (> MAX_KEY_LEN=65536) with full bytes present -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL11_tensor_ndim_9",
            base_tref,
            [{"op": "splice", "off": 12, "len": 2, "val": "09" + "01" * 9}],
            "ERR_ALLOC_LIMIT",
            "TAG_TENSOR_REF ndim=9 (> MAX 8) -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL12_tensor_dims_prod_overflow",
            base_tref,
            [
                {
                    "op": "splice",
                    "off": 12,
                    "len": 2,
                    "val": "02" + enc_uvarint(1 << 33).hex() + enc_uvarint(1 << 32).hex(),
                }
            ],
            "ERR_ALLOC_LIMIT",
            "TAG_TENSOR_REF dims=[2^33, 2^32] product overflows u64 -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL13_tensor_f64_bytes_overflow",
            base_tref,
            [
                {"op": "set", "off": 11, "len": 1, "val": "08"},  # DTYPE_F64 (8B/elem)
                {"op": "splice", "off": 13, "len": 1, "val": enc_uvarint(1 << 62).hex()},
            ],
            "ERR_ALLOC_LIMIT",
            "TAG_TENSOR_REF f64 dims=[2^62] (elems*8 overflows u64) -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL14_tensor_q4_blocks_overflow",
            base_tref,
            [
                {"op": "set", "off": 11, "len": 1, "val": "05"},  # DTYPE_Q4_0
                {"op": "splice", "off": 13, "len": 1, "val": enc_uvarint((1 << 64) - 1).hex()},
            ],
            "ERR_ALLOC_LIMIT",
            "TAG_TENSOR_REF q4_0 dims=[u64::MAX] (elems+31 overflows u64) -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL15_tensor_q8_bytes_overflow",
            base_tref,
            [
                {"op": "set", "off": 11, "len": 1, "val": "06"},  # DTYPE_Q8_0
                {
                    "op": "splice",
                    "off": 12,
                    "len": 2,
                    "val": "02" + enc_uvarint(1 << 32).hex() + enc_uvarint((1 << 32) - 1).hex(),
                },
            ],
            "ERR_ALLOC_LIMIT",
            "TAG_TENSOR_REF q8_0 dims=[2^32, 2^32-1] (elems+31 fits u64, blocks*34 overflows u64) -> ERR_ALLOC_LIMIT",
        ),
        (
            "LL16_tensor_space_len_0",
            base_tref,
            [{"op": "splice", "off": 14, "len": 4, "val": "00"}],
            "ERR_INVALID_CONTRACT",
            "TAG_TENSOR_REF space_len=0 -> ERR_INVALID_CONTRACT",
        ),
        (
            "LL17_tensor_space_len_257",
            base_tref,
            [
                {"op": "splice", "off": 14, "len": 4, "val": uvar_257},
                {"op": "repeat", "off": 16, "len": 257, "val": "73"},
            ],
            "ERR_INVALID_CONTRACT",
            "TAG_TENSOR_REF space_len=257 (>256) with full bytes -> ERR_INVALID_CONTRACT",
        ),
        (
            "LL18_tensor_space_len_256_ok",
            base_tref,
            [
                {"op": "splice", "off": 14, "len": 4, "val": uvar_256},
                {"op": "repeat", "off": 16, "len": 256, "val": "73"},
            ],
            "OK",
            "TAG_TENSOR_REF space_len=256 (exact max boundary) -> OK",
        ),
        (
            "LL19_tensor_arena_idx_2p32",
            base_tref,
            [{"op": "splice", "off": 10, "len": 1, "val": uvar_2p32}],
            "ERR_INVALID_CONTRACT",
            "TAG_TENSOR_REF arena_idx=2^32 (> u32::MAX) -> ERR_INVALID_CONTRACT",
        ),
        (
            "LL20_tensor_arena_idx_u32_max_ok",
            base_tref,
            [{"op": "splice", "off": 10, "len": 1, "val": uvar_u32_max}],
            "OK",
            "TAG_TENSOR_REF arena_idx=u32::MAX (exact max boundary) -> OK",
        ),
    ]

    for cid, sh, ops, exp_code, note in length_specs:
        derived = apply_ops_py(sh, ops)
        exp, _ = oracle_expect_plane_a(derived)
        assert exp["code"] == exp_code, f"{cid}: oracle returned {exp}, expected {exp_code}"
        records.append(
            case_rec(cid, "length_field_lies", sh, ops, exp, ["rust", "py", "wasm"], note, max_allocs=0)
        )

    # --- 4B. Depth ladder: 63 / 64 / 65 / 66 / 500 for arrays, maps, and alternating ---
    for depth in (63, 64, 65, 66, 500):
        # Nested arrays: `depth` copies of `07 01` wrapping `00` (null at recursion level `depth`)
        ops_arr = [{"op": "repeat", "off": 9, "len": depth, "val": "0701"}]
        derived_arr = apply_ops_py(base_null, ops_arr)
        exp_arr, _ = oracle_expect_plane_a(derived_arr)
        want = "OK" if depth <= 64 else "ERR_MAX_DEPTH"
        assert exp_arr["code"] == want, f"Array depth {depth}: got {exp_arr}, want {want}"
        records.append(
            case_rec(
                f"DL_arr_depth_{depth:03d}",
                "depth_boundary",
                base_null,
                ops_arr,
                exp_arr,
                ["rust", "py", "wasm"],
                f"Step 4 depth ladder: {depth} nested arrays wrapping null -> {want}",
                max_allocs=0,
            )
        )

        # Nested maps: dict=["a"], `depth` copies of `08 01 00` wrapping `00` (null at level `depth`)
        # Header(8) + nkeys=1(1) + len=1(1) + 'a'(1) = offset 11
        ops_map = [{"op": "repeat", "off": 11, "len": depth, "val": "080100"}]
        derived_map = apply_ops_py(base_map1_null, ops_map)
        exp_map, _ = oracle_expect_plane_a(derived_map)
        assert exp_map["code"] == want, f"Map depth {depth}: got {exp_map}, want {want}"
        records.append(
            case_rec(
                f"DL_map_depth_{depth:03d}",
                "depth_boundary",
                base_map1_null,
                ops_map,
                exp_map,
                ["rust", "py", "wasm"],
                f"Step 4 depth ladder: {depth} nested maps wrapping null -> {want}",
                max_allocs=0,
            )
        )

    # Alternating array/map ladder at exact boundary 63, 64, 65, 66
    for depth in (63, 64, 65, 66):
        pairs = depth // 2
        rem = depth % 2
        ops_alt = [{"op": "repeat", "off": 11, "len": pairs, "val": "0701080100"}]
        if rem == 1:
            ops_alt.append({"op": "insert", "off": 11 + pairs * 5, "val": "0701"})
        derived_alt = apply_ops_py(base_map1_null, ops_alt)
        exp_alt, _ = oracle_expect_plane_a(derived_alt)
        want = "OK" if depth <= 64 else "ERR_MAX_DEPTH"
        assert exp_alt["code"] == want, f"Alt depth {depth}: got {exp_alt}, want {want}"
        records.append(
            case_rec(
                f"DL_alt_depth_{depth:03d}",
                "depth_boundary",
                base_map1_null,
                ops_alt,
                exp_alt,
                ["rust", "py", "wasm"],
                f"Step 4 depth ladder: {depth} alternating array/map levels wrapping null -> {want}",
                max_allocs=0,
            )
        )

    # --- 4C. Key-count escape: 255 / 256 / 257 keys (zero-alloc <=256, heap path opens at 257) ---
    def build_nkey_map(nkeys: int, omit_last: bool = False) -> bytes:
        keys = [f"k{i:03d}".encode("ascii") for i in range(nkeys)]
        used_n = nkeys - 1 if omit_last else nkeys
        body = bytearray(b"\x08")
        body += enc_uvarint(used_n)
        for i in range(used_n):
            body += enc_uvarint(i)
            body.append(0x40)  # FIXINT 0
        return make_frame(keys, bytes(body))

    for nkeys, omit_last, cid_name, min_a, max_a, desc in [
        (255, False, "KE_keys_255_zero_alloc", 0, 0, "255 dict keys: inline stack bitset/len store (0 heap allocs)"),
        (256, False, "KE_keys_256_zero_alloc", 0, 0, "256 dict keys: exact inline zero-alloc boundary (0 heap allocs)"),
        (257, False, "KE_keys_257_heap_escape", 1, 4, "257 dict keys: heap escape path opens (1..=4 allocs; actual=2)"),
        (255, True, "KE_keys_255_unused_zero_alloc", 0, 0, "255 dict keys with last key unused -> ERR_UNUSED_DICT_KEY (0 allocs)"),
        (256, True, "KE_keys_256_unused_zero_alloc", 0, 0, "256 dict keys with last key unused (word4 boundary) -> ERR_UNUSED_DICT_KEY (0 allocs)"),
        (257, True, "KE_keys_257_unused_heap_escape", 1, 4, "257 dict keys with key 256 unused (word5 heap bitset) -> ERR_UNUSED_DICT_KEY (heap path opens)"),
    ]:
        raw = build_nkey_map(nkeys, omit_last=omit_last)
        exp, _ = oracle_expect_plane_a(raw)
        want = "ERR_UNUSED_DICT_KEY" if omit_last else "OK"
        assert exp["code"] == want, f"{cid_name}: got {exp}, want {want}"
        records.append(
            case_rec(
                cid_name,
                "time_and_dos_bounds",
                raw.hex(),
                [],
                exp,
                ["rust", "py", "wasm"],
                f"Step 4 key-count escape: {desc}",
                max_allocs=max_a,
                min_allocs=min_a,
            )
        )

    return records


def main() -> int:
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

    # Verify zero ID collision with Phase 1 manifests
    existing_ids: set[str] = set()
    for p in sorted(CASES_DIR.glob("0[0-4]_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                existing_ids.add(json.loads(line)["id"])

    files = {
        "05_step4_prefix_sweep.jsonl": build_prefix_sweep(),
        "06_step4_byteset_sweep.jsonl": build_byteset_sweep(vectors),
        "07_step4_tag_boundaries.jsonl": build_all_256_tags(),
        "08_step4_length_depth_keys.jsonl": build_length_depth_keys(),
    }

    seen = set(existing_ids)
    added = 0
    for fname, recs in files.items():
        for r in recs:
            assert r["id"] not in seen, f"Duplicate case id: {r['id']}"
            seen.add(r["id"])
        write_jsonl(CASES_DIR / fname, recs)
        print(f"wrote harness/cases/{fname}: {len(recs)} cases")
        added += len(recs)

    print(f"STEP 4 GENERATED: {added} new cases | TOTAL WITH PHASE 1: {len(existing_ids) + added} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
