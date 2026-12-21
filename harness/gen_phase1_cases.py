#!/usr/bin/env python3
"""Generate Phase 1 Step 3 JSONL case manifests under `harness/cases/`:
  - 00_ported_vectors.jsonl  (34 cases: 12 negatives, 8 DoS, 10 shard bitflips, 4 tensor bitflips — exact IDs preserved)
  - 01_varint_aliasing.jsonl (18 cases: class 1 varint_and_integer_aliasing)
  - 02_float_canonicality.jsonl (14 cases: class 2 float_canonicality)
  - 03_prefix_truncation.jsonl (50 cases: class 7 prefix_truncation_sweep over 3 small seeds)
  - 04_header_meta_and_abi.jsonl (28 cases: class 4 header_meta_padding_reserved + uncovered wire error codes)

Payloads are never committed as binaries: every case is a small hex seed + mutation ops.
Verifies byte-for-byte equivalence with `tests/vectors.json` for every ported case.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VECTORS_PATH = ROOT / "tests" / "vectors.json"
CASES_DIR = ROOT / "harness" / "cases"


def apply_ops_py(seed_hex: str, ops: list[dict]) -> bytes:
    """Reference Python copy of `cowrie-harness/src/ops.rs` used only to assert byte-for-byte vector parity."""
    buf = bytearray(bytes.fromhex(seed_hex))
    for op in ops:
        kind = op["op"]
        off = op.get("off")
        length = op.get("len")
        val = bytes.fromhex(op["val"]) if op.get("val") else None
        if kind == "flip":
            mask = val if val else b"\xff"
            cnt = length if length is not None else len(mask)
            for i in range(cnt):
                buf[off + i] ^= mask[i % len(mask)]
        elif kind == "set":
            assert val is not None
            cnt = length if length is not None else len(val)
            for i in range(cnt):
                buf[off + i] = val[i % len(val)]
        elif kind == "insert":
            assert val is not None
            pos = len(buf) if off is None else off
            buf[pos:pos] = val
        elif kind == "delete":
            del buf[off : off + length]
        elif kind == "truncate":
            new_len = (off or 0) + (length or 0)
            del buf[new_len:]
        elif kind == "splice":
            buf[off : off + (length or 0)] = val or b""
        elif kind == "repeat":
            pos = len(buf) if off is None else off
            if val:
                buf[pos:pos] = val * length
            else:
                chunk = bytes(buf[pos : pos + length])
                buf[pos + length : pos + length] = chunk
        elif kind == "permute":
            s = off or 0
            ln = (len(buf) - s) if length is None else length
            sub = bytes(buf[s : s + ln])
            if not val:
                buf[s : s + ln] = sub[::-1]
            else:
                k = len(val)
                chunk = ln // k
                out = bytearray()
                for p in val:
                    out.extend(sub[p * chunk : (p + 1) * chunk])
                buf[s : s + ln] = out
        else:
            raise ValueError(f"unknown op {kind}")
    return bytes(buf)


def case_rec(
    cid: str,
    cls: str,
    seed_hex: str,
    ops: list[dict],
    expect: dict,
    oracles: list[str],
    note: str,
    max_allocs: int | None = None,
) -> dict:
    return {
        "id": cid,
        "cls": cls,
        "seed_hex": seed_hex,
        "ops": ops,
        "expect": expect,
        "oracles": oracles,
        "max_allocs": max_allocs,
        "note": note,
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def make_minimal_statepage_parts(ctx_tokens: int = 64, payload_byte: int = 0x22) -> tuple[str, list[dict], bytes]:
    """Build compact seed_hex (434B) + 3 repeat ops for a valid 32,862-byte unsigned CWSP StatePage."""
    page = 16384
    payload = bytes([payload_byte]) * 64
    leaf = hashlib.sha256(b"\x00" + payload).digest()
    state_sha = hashlib.sha256(b"\x02\x01" + leaf).digest()
    state_sha_hex = state_sha.hex()
    tl = hashlib.sha256(b"\x03" + bytes([64]) + state_sha).digest()
    empty_tree = hashlib.sha256(b"").digest()
    mr = hashlib.sha256(b"\x04\x00" + empty_tree + b"\x01" + tl).digest()

    hdr = bytearray(340)
    hdr[0:4] = b"CWRF"
    hdr[4] = 1
    hdr[5] = 14
    struct.pack_into("<H", hdr, 6, 1)  # FLAG_STATEPAGE
    struct.pack_into("<II", hdr, 8, 0, 1)  # frame_count=0, tensor_count=1
    struct.pack_into("<QQQQQ", hdr, 16, 64, 276, page, page, 2 * page)

    hdr[64:68] = b"CWSP"
    struct.pack_into("<I", hdr, 68, ctx_tokens)
    hdr[72] = 1  # kv_quant
    hdr[73] = 2  # ssm_dtype
    hdr[74] = 1  # HASH_MODE_PARALLEL_MERKLE_4M
    hdr[75] = 0  # hmac_flag=0
    struct.pack_into("<QQ", hdr, 80, page, len(payload))
    hdr[96:160] = b"a" * 64
    hdr[160:224] = b"b" * 64
    hdr[224:288] = state_sha_hex.encode("ascii")
    hdr[288:295] = b"wasm-v1"
    struct.pack_into("<H", hdr, 304, 1)

    footer = bytearray(94)
    struct.pack_into("<QQ", footer, 0, page, len(payload))
    footer[16:48] = state_sha
    footer[48:50] = b"\x12\x20"
    footer[50:82] = mr
    struct.pack_into("<Q", footer, 82, 2 * page)
    footer[90:94] = b"CWRF"

    seed_hex = (bytes(hdr) + bytes(footer)).hex()
    base_ops = [
        {"op": "repeat", "off": 340, "len": page - 340, "val": "00"},
        {"op": "repeat", "off": page, "len": 64, "val": f"{payload_byte:02x}"},
        {"op": "repeat", "off": page + 64, "len": page - 64, "val": "00"},
    ]
    full = apply_ops_py(seed_hex, base_ops)
    assert len(full) == 2 * page + 94
    return seed_hex, base_ops, full


def build_ported(vectors: dict) -> list[dict]:
    records: list[dict] = []

    base_fix0 = "434f5752010201000040"
    base_map2 = "434f5752010201000201610162080200410142"
    base_fix5 = "434f5752010201000045"

    neg_specs: dict[str, tuple[str, str, list[dict], list[str]]] = {
        "N01_bad_magic": (
            "header_meta_padding_reserved",
            base_fix0,
            [{"op": "set", "off": 0, "len": 4, "val": "4e4f5045"}],
            ["rust", "py", "wasm"],
        ),
        "N02_bad_version": (
            "header_meta_padding_reserved",
            base_fix0,
            [{"op": "set", "off": 4, "len": 1, "val": "99"}],
            ["rust", "py", "wasm"],
        ),
        "N03_nonzero_flags": (
            "header_meta_padding_reserved",
            base_fix0,
            [{"op": "set", "off": 7, "len": 1, "val": "01"}],
            ["rust", "py", "wasm"],
        ),
        "N04_noncanon_fixint": (
            "varint_and_integer_aliasing",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "030a"}],
            ["rust", "py", "wasm"],
        ),
        "N05_noncanon_uint": (
            "varint_and_integer_aliasing",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "0905"}],
            ["rust", "py", "wasm"],
        ),
        "N06_nonminimal_varint": (
            "varint_and_integer_aliasing",
            base_fix0,
            [{"op": "splice", "off": 8, "len": 1, "val": "8000"}],
            ["rust", "py", "wasm"],
        ),
        "N07_neg_zero_float": (
            "float_canonicality",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "040000000000000080"}],
            ["rust", "py", "wasm"],
        ),
        "N08_noncanon_nan": (
            "float_canonicality",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "04010000000000f87f"}],
            ["rust", "py", "wasm"],
        ),
        "N09_unsorted_dict": (
            "dict_and_map_ordering",
            base_map2,
            [{"op": "permute", "off": 9, "len": 4, "val": "0100"}],
            ["rust", "py", "wasm"],
        ),
        "N10_unsorted_map_keys": (
            "dict_and_map_ordering",
            base_map2,
            [
                {"op": "set", "off": 15, "len": 1, "val": "01"},
                {"op": "set", "off": 17, "len": 1, "val": "00"},
            ],
            ["rust", "py", "wasm"],
        ),
        "N11_reserved_tag": (
            "header_meta_padding_reserved",
            base_fix0,
            [{"op": "set", "off": 9, "len": 1, "val": "2f"}],
            ["rust", "py", "wasm"],
        ),
        "N12_trailing_bytes": (
            "structural_bitflip",
            base_fix5,
            [{"op": "insert", "off": 10, "val": "00"}],
            ["rust", "py", "wasm"],
        ),
    }

    for neg in vectors["negatives"]:
        nid = neg["id"]
        cls, seed_hex, ops, oracles = neg_specs[nid]
        derived = apply_ops_py(seed_hex, ops)
        expected_bytes = bytes.fromhex(neg["wire_hex"])
        assert derived == expected_bytes, f"Mismatch deriving {nid}: {derived.hex()} != {expected_bytes.hex()}"
        records.append(
            case_rec(
                nid,
                cls,
                seed_hex,
                ops,
                {"code": neg["expected_err"]},
                oracles,
                f"ported from tests/vectors.json negatives ({nid})",
                max_allocs=0,
            )
        )

    base_null = "434f5752010201000000"
    dos_specs: dict[str, tuple[str, str, list[dict]]] = {
        "D01_depth_500_bomb": (
            "depth_boundary",
            base_null,
            [{"op": "repeat", "off": 9, "len": 500, "val": "0701"}],
        ),
        "D02_depth_65_edge": (
            "depth_boundary",
            base_null,
            [{"op": "repeat", "off": 9, "len": 65, "val": "0701"}],
        ),
        "D03_arr_oom_1B": (
            "length_field_lies",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "078094ebdc03"}],
        ),
        "D04_map_oom_500M": (
            "length_field_lies",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "0880cab5ee01"}],
        ),
        "D05_dict_oom_1B": (
            "length_field_lies",
            base_fix0,
            [{"op": "splice", "off": 8, "len": 2, "val": "8094ebdc03"}],
        ),
        "D06_overlong_utf8": (
            "dict_and_map_ordering",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "0502c0af"}],
        ),
        "D07_surrogate_utf8": (
            "dict_and_map_ordering",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "0503eda080"}],
        ),
        "D08_varint_overflow": (
            "varint_and_integer_aliasing",
            base_fix0,
            [{"op": "splice", "off": 9, "len": 1, "val": "038181818181818181818101"}],
        ),
    }

    for dos in vectors["dos_cases"]:
        did = dos["id"]
        cls, seed_hex, ops = dos_specs[did]
        derived = apply_ops_py(seed_hex, ops)
        expected_bytes = bytes.fromhex(dos["wire_hex"])
        assert derived == expected_bytes, f"Mismatch deriving {did}"
        records.append(
            case_rec(
                did,
                cls,
                seed_hex,
                ops,
                {"code": dos["expected_err"]},
                ["rust", "py", "wasm"],
                f"ported from tests/vectors.json dos_cases ({did})",
                max_allocs=0,
            )
        )

    # Compact seed + repeat ops for `clean_shard_hex` (10 frame bitflips + 4 tensor bitflips)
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

    for ct in vectors["corrupt_tests"]:
        off = ct["flip_byte_offset"]
        ops = shard_base_ops + [{"op": "flip", "off": off, "len": 1, "val": "01"}]
        derived = apply_ops_py(shard_seed_hex, ops)
        exp_buf = bytearray(clean_shard)
        exp_buf[off] ^= 0x01
        assert derived == bytes(exp_buf), f"Mismatch deriving {ct['id']}"
        records.append(
            case_rec(
                ct["id"],
                "structural_bitflip",
                shard_seed_hex,
                ops,
                {"code": "ERR_ROOT_MISMATCH"},
                ["rust", "wasm"],
                f"ported shard frame bitflip {ct['id']} (frame={ct['target_frame']}, off={off})",
            )
        )

    for tt in vectors["corrupt_tensor_tests"]:
        off = tt["flip_byte_offset"]
        ops = shard_base_ops + [{"op": "flip", "off": off, "len": 1, "val": "01"}]
        derived = apply_ops_py(shard_seed_hex, ops)
        exp_buf = bytearray(clean_shard)
        exp_buf[off] ^= 0x01
        assert derived == bytes(exp_buf), f"Mismatch deriving {tt['id']}"
        records.append(
            case_rec(
                tt["id"],
                "structural_bitflip",
                shard_seed_hex,
                ops,
                {"code": "ERR_ROOT_MISMATCH"},
                ["rust", "wasm"],
                f"ported shard tensor bitflip {tt['id']} (tensor={tt['target_tensor']}, off={off})",
            )
        )

    return records


def build_varint_aliasing() -> list[dict]:
    base = "434f5752010201000040"
    cls = "varint_and_integer_aliasing"
    cases = [
        (
            "V01_varint_11_cont_bytes",
            [{"op": "splice", "off": 9, "len": 1, "val": "03" + "81" * 10 + "01"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "11-byte varint with 10 continuation bytes overflows 64-bit shift",
        ),
        (
            "V02_varint_10th_byte_02",
            [{"op": "splice", "off": 9, "len": 1, "val": "03" + "80" * 9 + "02"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "10th varint byte 0x02 (>0x01) overflows u64",
        ),
        (
            "V03_varint_10th_byte_7f",
            [{"op": "splice", "off": 9, "len": 1, "val": "03" + "ff" * 9 + "7f"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "10th varint byte 0x7f overflows u64",
        ),
        (
            "V04_varint_10th_byte_82_eof",
            [{"op": "splice", "off": 9, "len": 1, "val": "03" + "80" * 9 + "82"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "10th byte 0x82 ((b&0x7f)==2 > 1) rejected before EOF",
        ),
        (
            "V05_varint_2byte_trailing_zero",
            [{"op": "splice", "off": 9, "len": 1, "val": "038100"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "non-minimal 2-byte varint ending with 0x00 in TAG_INT",
        ),
        (
            "V06_varint_3byte_nkeys_trailing_zero",
            [{"op": "splice", "off": 8, "len": 1, "val": "808000"}],
            {"code": "ERR_NON_CANONICAL_VARINT"},
            ["rust", "py", "wasm"],
            "non-minimal 3-byte varint ending with 0x00 in nkeys",
        ),
        (
            "V07_varint_cont_at_eof",
            [{"op": "splice", "off": 9, "len": 1, "val": "0380"}],
            {"code": "ERR_TRUNCATED"},
            ["rust", "py", "wasm"],
            "varint continuation byte 0x80 immediately at EOF",
        ),
        (
            "V08_varint_10_cont_80_eof",
            [{"op": "splice", "off": 9, "len": 1, "val": "03" + "80" * 10}],
            {"code": "ERR_TRUNCATED"},
            ["rust", "py", "wasm"],
            "10 continuation bytes 0x80 (10th byte low7=0<=1) hit EOF on byte 11",
        ),
        (
            "V09_tag_int_zero",
            [{"op": "splice", "off": 9, "len": 1, "val": "0300"}],
            {"code": "ERR_NON_CANONICAL_INT"},
            ["rust", "py", "wasm"],
            "TAG_INT encoding 0 (must use FIXINT 0x40)",
        ),
        (
            "V10_tag_int_127",
            [{"op": "splice", "off": 9, "len": 1, "val": "03fe01"}],
            {"code": "ERR_NON_CANONICAL_INT"},
            ["rust", "py", "wasm"],
            "TAG_INT encoding 127 (zigzag 254; must use FIXINT 0xbf)",
        ),
        (
            "V11_tag_uint_zero",
            [{"op": "splice", "off": 9, "len": 1, "val": "0900"}],
            {"code": "ERR_NON_CANONICAL_UINT"},
            ["rust", "py", "wasm"],
            "TAG_UINT encoding 0 (must use FIXINT 0x40)",
        ),
        (
            "V12_tag_uint_127",
            [{"op": "splice", "off": 9, "len": 1, "val": "097f"}],
            {"code": "ERR_NON_CANONICAL_UINT"},
            ["rust", "py", "wasm"],
            "TAG_UINT encoding 127 (must use FIXINT 0xbf)",
        ),
        (
            "V13_tag_uint_i64_max",
            [{"op": "splice", "off": 9, "len": 1, "val": "09ffffffffffffffff7f"}],
            {"code": "ERR_NON_CANONICAL_UINT"},
            ["rust", "py", "wasm"],
            "TAG_UINT encoding i64::MAX (must use TAG_INT)",
        ),
        (
            "V14_valid_tag_int_128",
            [{"op": "splice", "off": 9, "len": 1, "val": "038002"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "valid TAG_INT lower positive boundary 128 (zigzag 256)",
        ),
        (
            "V15_valid_tag_int_neg1",
            [{"op": "splice", "off": 9, "len": 1, "val": "0301"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "valid TAG_INT -1 (zigzag 1)",
        ),
        (
            "V16_valid_tag_int_i64_min",
            [{"op": "splice", "off": 9, "len": 1, "val": "03ffffffffffffffffff01"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "valid TAG_INT i64::MIN (zigzag u64::MAX)",
        ),
        (
            "V17_valid_tag_uint_i64_max_plus_1",
            [{"op": "splice", "off": 9, "len": 1, "val": "0980808080808080808001"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "valid TAG_UINT lower boundary 2^63 (i64::MAX + 1)",
        ),
        (
            "V18_valid_tag_uint_u64_max",
            [{"op": "splice", "off": 9, "len": 1, "val": "09ffffffffffffffffff01"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "valid TAG_UINT u64::MAX (10th byte == 0x01)",
        ),
    ]
    return [
        case_rec(cid, cls, base, ops, exp, oracles, note, max_allocs=0)
        for cid, ops, exp, oracles, note in cases
    ]


def build_float_canonicality() -> list[dict]:
    # Base seed is valid Float64(+0.0): COWR v1 auth=2 epi=1 flags=0 nkeys=0 TAG_FLOAT64 + 8 zero bytes
    base = "434f57520102010000040000000000000000"
    cls = "float_canonicality"
    cases = [
        (
            "F01_neg_zero",
            [{"op": "set", "off": 10, "len": 8, "val": "0000000000000080"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "IEEE-754 -0.0 (0x8000000000000000) forbidden",
        ),
        (
            "F02_snan_pos_min",
            [{"op": "set", "off": 10, "len": 8, "val": "010000000000f07f"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "positive signaling NaN (0x7FF0000000000001)",
        ),
        (
            "F03_snan_pos_max",
            [{"op": "set", "off": 10, "len": 8, "val": "fffffffffffff77f"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "positive signaling NaN max payload (0x7FF7FFFFFFFFFFFF)",
        ),
        (
            "F04_snan_neg",
            [{"op": "set", "off": 10, "len": 8, "val": "010000000000f0ff"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "negative signaling NaN (0xFFF0000000000001)",
        ),
        (
            "F05_neg_qnan",
            [{"op": "set", "off": 10, "len": 8, "val": "000000000000f8ff"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "negative quiet NaN (0xFFF8000000000000)",
        ),
        (
            "F06_neg_qnan_payload",
            [{"op": "set", "off": 10, "len": 8, "val": "ffffffffffffffff"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "negative quiet NaN with all-ones payload (0xFFFFFFFFFFFFFFFF)",
        ),
        (
            "F07_pos_qnan_payload_1",
            [{"op": "set", "off": 10, "len": 8, "val": "010000000000f87f"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "positive quiet NaN with low-bit payload (0x7FF8000000000001)",
        ),
        (
            "F08_pos_qnan_deadbeef",
            [{"op": "set", "off": 10, "len": 8, "val": "0000efbeaddef87f"}],
            {"code": "ERR_NON_CANONICAL_FLOAT"},
            ["rust", "py", "wasm"],
            "positive quiet NaN with payload 0x7FF8DEADBEEF0000",
        ),
        (
            "F09_float32_behind_tag_float64",
            [
                {"op": "set", "off": 10, "len": 4, "val": "0000803f"},
                {"op": "truncate", "off": 0, "len": 14},
            ],
            {"code": "ERR_TRUNCATED"},
            ["rust", "py", "wasm"],
            "4-byte IEEE-754 float32 behind TAG_FLOAT64 rejected as truncated",
        ),
        (
            "F10_big_endian_neg_zero_bytes",
            [
                {"op": "set", "off": 10, "len": 8, "val": "0000000000000080"},
                {"op": "permute", "off": 10, "len": 8},
            ],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "big-endian -0.0 bytes reversed via permute -> LE subnormal 0x80 (valid finite f64)",
        ),
        (
            "F11_valid_pos_zero",
            [],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "canonical +0.0 (0x0000000000000000) accepted",
        ),
        (
            "F12_valid_canon_qnan",
            [{"op": "set", "off": 10, "len": 8, "val": "000000000000f87f"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "canonical qNaN (0x7FF8000000000000) accepted",
        ),
        (
            "F13_valid_pos_inf",
            [{"op": "set", "off": 10, "len": 8, "val": "000000000000f07f"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "+Infinity (0x7FF0000000000000) accepted",
        ),
        (
            "F14_valid_neg_inf",
            [{"op": "set", "off": 10, "len": 8, "val": "000000000000f0ff"}],
            {"code": "OK"},
            ["rust", "py", "wasm"],
            "-Infinity (0xFFF0000000000000) accepted",
        ),
    ]
    return [
        case_rec(cid, cls, base, ops, exp, oracles, note, max_allocs=0)
        for cid, ops, exp, oracles, note in cases
    ]


def build_prefix_truncation() -> list[dict]:
    cls = "prefix_truncation_sweep"
    records: list[dict] = []

    # Seed A (14 bytes): UTF-8 string "é!" -> 05 03 c3 a9 21
    seed_a = "434f575201020100000503c3a921"
    len_a = len(bytes.fromhex(seed_a))
    for cut in range(len_a):
        records.append(
            case_rec(
                f"P_str_cut_{cut:02d}",
                cls,
                seed_a,
                [{"op": "truncate", "off": 0, "len": cut}],
                {"code": "ERR_TRUNCATED"},
                ["rust", "py", "wasm"],
                f"prefix cut {cut}/{len_a} of UTF-8 string seed",
                max_allocs=0,
            )
        )

    # Seed B (18 bytes): Float64(1.5) -> 04 000000000000f83f
    seed_b = "434f5752010201000004000000000000f83f"
    len_b = len(bytes.fromhex(seed_b))
    for cut in range(len_b):
        records.append(
            case_rec(
                f"P_f64_cut_{cut:02d}",
                cls,
                seed_b,
                [{"op": "truncate", "off": 0, "len": cut}],
                {"code": "ERR_TRUNCATED"},
                ["rust", "py", "wasm"],
                f"prefix cut {cut}/{len_b} of Float64(1.5) seed",
                max_allocs=0,
            )
        )

    # Seed C (18 bytes): Map {"k": [1, 2]} -> dict=["k"], map(1) {0: array(2) [1, 2]}
    # Cuts 9 (after nkeys=1), 13/14 (after map cnt=1), 16/17 (after array cnt=2) were updated from
    # ERR_ALLOC_LIMIT to ERR_TRUNCATED by FINDING-01 (65a481b).
    seed_c = "434f57520102010001016b08010007024142"
    len_c = len(bytes.fromhex(seed_c))
    finding01_cuts = {9, 13, 14, 16, 17}
    for cut in range(len_c):
        note = (
            f"prefix cut {cut}/{len_c} of map-with-array seed (expectation updated from ERR_ALLOC_LIMIT to ERR_TRUNCATED by FINDING-01)"
            if cut in finding01_cuts
            else f"prefix cut {cut}/{len_c} of map-with-array seed"
        )
        records.append(
            case_rec(
                f"P_map_cut_{cut:02d}",
                cls,
                seed_c,
                [{"op": "truncate", "off": 0, "len": cut}],
                {"code": "ERR_TRUNCATED"},
                ["rust", "py", "wasm"],
                note,
                max_allocs=0,
            )
        )

    # FINDING-01 regression: truncated map cut where bytes remain after a count=500M lie -> ERR_ALLOC_LIMIT
    records.append(
        case_rec(
            "R01_map_trunc_alloc_lie",
            "length_field_lies",
            seed_c,
            [
                {"op": "splice", "off": 12, "len": 1, "val": "80cab5ee01"},
                {"op": "truncate", "off": 0, "len": 21},
            ],
            {"code": "ERR_ALLOC_LIMIT"},
            ["rust", "py", "wasm"],
            "FINDING-01 regression: truncated map cut with 4 bytes remaining after count=500M lie still reports ERR_ALLOC_LIMIT (18)",
            max_allocs=0,
        )
    )

    return records


def build_header_meta_and_abi(vectors: dict) -> list[dict]:
    base = "434f5752010201000040"
    records: list[dict] = []

    # Compact shard base (reused from vectors.json clean_shard_hex)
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

    # Part B Class 4: header_meta_padding_reserved
    header_cases = [
        (
            "H01_magic_cowx",
            base,
            [{"op": "set", "off": 0, "len": 4, "val": "434f5758"}],
            {"code": "ERR_BAD_MAGIC"},
            ["rust", "py", "wasm"],
            "magic COWX rejected with ERR_BAD_MAGIC",
            0,
        ),
        (
            "H02_version_00",
            base,
            [{"op": "set", "off": 4, "len": 1, "val": "00"}],
            {"code": "ERR_UNSUPPORTED_VER"},
            ["rust", "py", "wasm"],
            "version 0x00 rejected",
            0,
        ),
        (
            "H03_version_02",
            base,
            [{"op": "set", "off": 4, "len": 1, "val": "02"}],
            {"code": "ERR_UNSUPPORTED_VER"},
            ["rust", "py", "wasm"],
            "version 0x02 rejected",
            0,
        ),
        (
            "H04_flags_01",
            base,
            [{"op": "set", "off": 7, "len": 1, "val": "01"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "flags 0x01 rejected (compression is never identity)",
            0,
        ),
        (
            "H05_auth_zero",
            base,
            [{"op": "set", "off": 5, "len": 1, "val": "00"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "authority 0x00 (low4==0) rejected",
            0,
        ),
        (
            "H06_auth_reserved_bit",
            base,
            [{"op": "set", "off": 5, "len": 1, "val": "12"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "authority 0x12 (reserved bit 4 set) rejected",
            0,
        ),
        (
            "H07_auth_taint_only",
            base,
            [{"op": "set", "off": 5, "len": 1, "val": "80"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "authority 0x80 (taint bit set with low4==0) rejected",
            0,
        ),
        (
            "H08_epi_zero",
            base,
            [{"op": "set", "off": 6, "len": 1, "val": "00"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "epistemic 0x00 out of range (must be 1..=3)",
            0,
        ),
        (
            "H09_epi_four",
            base,
            [{"op": "set", "off": 6, "len": 1, "val": "04"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "epistemic 0x04 out of range (must be 1..=3)",
            0,
        ),
        (
            "H10_legacy_v0_frame",
            "434f57520100000040",
            [],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "py", "wasm"],
            "legacy v0 frame (COWR\\x01 flags=0 dict=0 val=0x40) rejected, never auto-dispatched",
            0,
        ),
        (
            "H11_tag_0b",
            base,
            [{"op": "set", "off": 9, "len": 1, "val": "0b"}],
            {"code": "ERR_RESERVED_TAG"},
            ["rust", "py", "wasm"],
            "reserved tag 0x0B rejected",
            0,
        ),
        (
            "H12_tag_3f",
            base,
            [{"op": "set", "off": 9, "len": 1, "val": "3f"}],
            {"code": "ERR_RESERVED_TAG"},
            ["rust", "py", "wasm"],
            "reserved tag 0x3F (just below FIXINT 0x40) rejected",
            0,
        ),
        (
            "H13_tag_c0",
            base,
            [{"op": "set", "off": 9, "len": 1, "val": "c0"}],
            {"code": "ERR_RESERVED_TAG"},
            ["rust", "py", "wasm"],
            "reserved tag 0xC0 (just above FIXINT 0xBF) rejected",
            0,
        ),
        (
            "H14_tag_ff",
            base,
            [{"op": "set", "off": 9, "len": 1, "val": "ff"}],
            {"code": "ERR_RESERVED_TAG"},
            ["rust", "py", "wasm"],
            "reserved tag 0xFF rejected",
            0,
        ),
        (
            "H15_cwrf_reserved_nonzero",
            shard_seed_hex,
            shard_base_ops + [{"op": "set", "off": 56, "len": 1, "val": "01"}],
            {"code": "ERR_NON_CANONICAL_FLAGS"},
            ["rust", "wasm"],
            "CWRF header reserved u64 at offset 56 != 0",
            None,
        ),
        (
            "H16_cwrf_wrong_eof_magic",
            shard_seed_hex,
            shard_base_ops + [{"op": "set", "off": len(clean_shard) - 1, "len": 1, "val": "58"}],
            {"code": "ERR_CORRUPT_TRAILER"},
            ["rust", "wasm"],
            "CWRF EOF magic corrupted to CWRX -> ERR_CORRUPT_TRAILER (21) (expectation updated from ERR_BAD_MAGIC by FINDING-02)",
            None,
        ),
        (
            "H16b_cwrf_wrong_start_magic",
            shard_seed_hex,
            shard_base_ops + [{"op": "set", "off": 3, "len": 1, "val": "58"}],
            {"code": "ERR_BAD_MAGIC"},
            ["rust", "wasm"],
            "FINDING-02 regression: CWRF START magic corrupted to CWRX (EOF magic intact) stays ERR_BAD_MAGIC (2)",
            None,
        ),
        (
            "H17_cwrf_unaligned_plane_c",
            shard_seed_hex,
            shard_base_ops + [{"op": "set", "off": 32, "len": 1, "val": "01"}],
            {"code": "ERR_UNALIGNED_ARENA"},
            ["rust", "wasm"],
            "CWRF plane_c_off = 16385 (% 16384 != 0) -> ERR_UNALIGNED_ARENA (19)",
            None,
        ),
        (
            "H18_cwrf_nonzero_pad",
            shard_seed_hex,
            shard_base_ops + [{"op": "set", "off": 400, "len": 1, "val": "01"}],
            {"code": "ERR_NON_ZERO_PAD"},
            ["rust", "wasm"],
            "non-zero byte inside 16 KB alignment padding between Plane A and Plane C -> ERR_NON_ZERO_PAD (20)",
            None,
        ),
        (
            "H19_cwrf_corrupt_trailer",
            shard_seed_hex,
            shard_base_ops + [{"op": "flip", "off": len(clean_shard) - 12, "len": 1, "val": "01"}],
            {"code": "ERR_CORRUPT_TRAILER"},
            ["rust", "wasm"],
            "CWRF EOF trailer footer_off mismatches header footer_off -> ERR_CORRUPT_TRAILER (21)",
            None,
        ),
    ]

    for cid, sh, ops, exp, oracles, note, ma in header_cases:
        records.append(case_rec(cid, "header_meta_padding_reserved", sh, ops, exp, oracles, note, max_allocs=ma))

    # Remaining wire-reachable error codes without fixtures yet:
    # ERR_DUPLICATE_KEY (9), ERR_BAD_DICT_INDEX (13), ERR_UNUSED_DICT_KEY (14),
    # ERR_INVALID_CONTRACT (27), ERR_STATEPAGE_HASH_MISMATCH (24), ERR_AUTH_MAC_MISMATCH (32)
    base_map2 = "434f5752010201000201610162080200410142"
    base_map1 = "434f57520102010001016108010041"
    # Valid TensorRef: arena=0, dtype=0(f32), ndim=1, dim=4, space="emb"
    base_tref = "434f575201020100000a0000010403656d62"

    sp_seed, sp_base_ops, _ = make_minimal_statepage_parts()

    abi_gap_cases = [
        (
            "E09_duplicate_dict_key",
            "dict_and_map_ordering",
            base_map2,
            [{"op": "set", "off": 12, "len": 1, "val": "61"}],
            {"code": "ERR_DUPLICATE_KEY"},
            ["rust", "py", "wasm"],
            "duplicate key 'a' in header dictionary -> ERR_DUPLICATE_KEY (9)",
            0,
        ),
        (
            "E09b_duplicate_map_key",
            "dict_and_map_ordering",
            base_map1,
            [
                {"op": "set", "off": 12, "len": 1, "val": "02"},
                {"op": "insert", "off": 15, "val": "0042"},
            ],
            {"code": "ERR_DUPLICATE_KEY"},
            ["rust", "py", "wasm"],
            "duplicate dict index 0 in TAG_MAP -> ERR_DUPLICATE_KEY (9)",
            0,
        ),
        (
            "E13_bad_dict_index",
            "dict_and_map_ordering",
            base_map1,
            [{"op": "set", "off": 13, "len": 1, "val": "01"}],
            {"code": "ERR_BAD_DICT_INDEX"},
            ["rust", "py", "wasm"],
            "map references dict_idx=1 when nkeys=1 -> ERR_BAD_DICT_INDEX (13)",
            0,
        ),
        (
            "E14_unused_dict_key",
            "dict_and_map_ordering",
            base_map2,
            [
                {"op": "set", "off": 14, "len": 1, "val": "01"},
                {"op": "delete", "off": 17, "len": 2},
            ],
            {"code": "ERR_UNUSED_DICT_KEY"},
            ["rust", "py", "wasm"],
            "dict key 'b' (idx 1) never referenced by any map -> ERR_UNUSED_DICT_KEY (14)",
            0,
        ),
        (
            "E27_tensor_invalid_dtype",
            "header_meta_padding_reserved",
            base_tref,
            [{"op": "set", "off": 11, "len": 1, "val": "09"}],
            {"code": "ERR_INVALID_CONTRACT"},
            ["rust", "py", "wasm"],
            "TAG_TENSOR_REF dtype=9 (>8) -> ERR_INVALID_CONTRACT (27)",
            0,
        ),
        (
            "E27b_tensor_empty_space",
            "header_meta_padding_reserved",
            base_tref,
            [
                {"op": "set", "off": 14, "len": 1, "val": "00"},
                {"op": "delete", "off": 15, "len": 3},
            ],
            {"code": "ERR_INVALID_CONTRACT"},
            ["rust", "py", "wasm"],
            "TAG_TENSOR_REF space_len=0 -> ERR_INVALID_CONTRACT (27)",
            0,
        ),
        (
            "E24_statepage_hash_mismatch",
            "statepage_replay_rollback",
            sp_seed,
            sp_base_ops + [{"op": "flip", "off": 16384, "len": 1, "val": "01"}],
            {"code": "ERR_STATEPAGE_HASH_MISMATCH"},
            ["rust", "wasm"],
            "unsigned CWSP StatePage with 1-bit payload flip -> ERR_STATEPAGE_HASH_MISMATCH (24)",
            None,
        ),
        (
            "E32_statepage_hmac_missing_key",
            "cid_hmac_tamper_precedence",
            sp_seed,
            sp_base_ops + [{"op": "set", "off": 75, "len": 1, "val": "01"}],
            {"code": "ERR_AUTH_MAC_MISMATCH"},
            ["rust", "wasm"],
            "CWSP StatePage with hmac_flag=1 verified without key -> ERR_AUTH_MAC_MISMATCH (32)",
            None,
        ),
        (
            "E32b_statepage_hmac_precedes_contract",
            "cid_hmac_tamper_precedence",
            sp_seed,
            sp_base_ops
            + [
                {"op": "set", "off": 6, "len": 1, "val": "03"},
                {"op": "set", "off": 75, "len": 1, "val": "01"},
            ],
            {"code": "ERR_AUTH_MAC_MISMATCH"},
            ["rust", "wasm"],
            "CWSP double fault (bad flags=3 + hmac_flag=1 without key) -> ERR_AUTH_MAC_MISMATCH (32) precedes contract error (L36/F13)",
            None,
        ),
    ]

    for cid, cls, sh, ops, exp, oracles, note, ma in abi_gap_cases:
        records.append(case_rec(cid, cls, sh, ops, exp, oracles, note, max_allocs=ma))

    return records


def main() -> int:
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    files = {
        "00_ported_vectors.jsonl": build_ported(vectors),
        "01_varint_aliasing.jsonl": build_varint_aliasing(),
        "02_float_canonicality.jsonl": build_float_canonicality(),
        "03_prefix_truncation.jsonl": build_prefix_truncation(),
        "04_header_meta_and_abi.jsonl": build_header_meta_and_abi(vectors),
    }

    total = 0
    seen_ids: set[str] = set()
    for fname, recs in files.items():
        for r in recs:
            assert r["id"] not in seen_ids, f"Duplicate case id: {r['id']}"
            seen_ids.add(r["id"])
        write_jsonl(CASES_DIR / fname, recs)
        print(f"wrote harness/cases/{fname}: {len(recs)} cases")
        total += len(recs)
    print(f"TOTAL GENERATED CASES: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
