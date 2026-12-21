#!/usr/bin/env python3
"""Cowrie v2 Via Negativa & Omen-Minsky Three-Lifetime Primitives Unit Suite.

Verifies all v2 Python SDK bindings against the audited Rust `libcowrie_core` and `libcowrie_lease` libraries:
  1. `libcowrie_lease` crate split & removal of pruned v1/IVF/ZoneMap/StatelessChallenge symbols from `libcowrie_core`.
  2. `CWSP v2` (`save_statepage_v2`, `MappedStatePageView.meta_v2()`, new `SSM_*` / `CWSP_GEOM_*` tags, fail-closed tamper/validation).
  3. `FrameTaintScope` (Two-Level Physical Quarantine: Level 1, Level 2, leaky-reg, non-empty capsule, dirty-world, commit, monotonic history).
  4. `fingerprint_model_full` (100% full-file SHA-256 parity, middle-byte flip detection, cache invalidation, `O_NOFOLLOW`).
  5. `verify_adapter_pack` (Lifetime III read-only `CWRF` `flags=0` NVMe adapter pack verification & fail-closed rejection).
  6. Rust-backed `DurableNonceLedger` (`CWNL0002` open/consume/close, cross-restart replay immunity, expiry pruning, grace window, perms/symlink).
  7. Default-OFF `B2-b` virtualization (`DEFAULT_VIRTUALIZE_BYTES == 0`, opt-in `>= 65536` large-log / Minsky Spill Arena).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import cowrie
from cowrie.integrations.guard import (
    CowrieToolGuard,
    DEFAULT_VIRTUALIZE_BYTES,
    OPT_IN_VIRTUALIZE_BYTES,
)

_PAGE_ALIGN = 16384
_STATEPAGE_CHUNK_BYTES = 4 * 1024 * 1024


def _expect_err(fn, expected_codes: str | tuple[str, ...]) -> None:
    allowed = (expected_codes,) if isinstance(expected_codes, str) else expected_codes
    try:
        fn()
        raise AssertionError(f"Expected CowrieError in {allowed}, but call succeeded")
    except cowrie.CowrieError as exc:
        assert exc.code in allowed, f"got {exc.code} (rc={exc.rc}), expected one of {allowed}"


def _encode_uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _merkle_leaf(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def _reduce_tree_digest(level: list[bytes]) -> bytes:
    if not level:
        return hashlib.sha256(b"").digest()
    cur = list(level)
    while len(cur) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(hashlib.sha256(b"\x01" + cur[i] + cur[i + 1]).digest())
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _reduce_merkle_leaves(leaves: list[bytes]) -> bytes:
    tree_digest = _reduce_tree_digest(leaves)
    return hashlib.sha256(b"\x02" + _encode_uvarint(len(leaves)) + tree_digest).digest()


def _sha256_parallel_merkle(data: bytes) -> bytes:
    if not data:
        return _reduce_merkle_leaves([])
    chunks = [
        _merkle_leaf(data[i : i + _STATEPAGE_CHUNK_BYTES])
        for i in range(0, len(data), _STATEPAGE_CHUNK_BYTES)
    ]
    return _reduce_merkle_leaves(chunks)


def _tensor_merkle_leaf(byte_len: int, merkle_4m: bytes) -> bytes:
    return hashlib.sha256(b"\x03" + _encode_uvarint(byte_len) + merkle_4m).digest()


def _build_cwrf_shard(frames: list[bytes], tensors: list[bytes], flags: int = 0) -> bytes:
    """Pure-Python 16 KB-aligned `CWRF` dual-tree Merkle shard builder matching `shard.rs::build_shard_16kb`."""
    plane_a = bytearray()
    frame_meta: list[tuple[int, int, bytes]] = []
    frame_leaves: list[bytes] = []
    cur = 64
    for f in frames:
        leaf = _merkle_leaf(f)
        frame_meta.append((cur, len(f), leaf))
        frame_leaves.append(leaf)
        plane_a.extend(f)
        cur += len(f)

    pad_a = (_PAGE_ALIGN - (cur % _PAGE_ALIGN)) % _PAGE_ALIGN
    plane_c_off = cur + pad_a

    plane_c = bytearray()
    tensor_meta: list[tuple[int, int, bytes]] = []
    tensor_leaves: list[bytes] = []
    t_cur = plane_c_off
    for tb in tensors:
        assert t_cur % _PAGE_ALIGN == 0
        t_merkle = _sha256_parallel_merkle(tb)
        t_leaf = _tensor_merkle_leaf(len(tb), t_merkle)
        tensor_meta.append((t_cur, len(tb), t_merkle))
        tensor_leaves.append(t_leaf)
        plane_c.extend(tb)
        t_cur += len(tb)
        tpad = (_PAGE_ALIGN - (t_cur % _PAGE_ALIGN)) % _PAGE_ALIGN
        if tpad:
            plane_c.extend(bytes(tpad))
            t_cur += tpad

    footer_off = t_cur
    if not tensor_leaves:
        root32 = _reduce_merkle_leaves(frame_leaves)
    else:
        f_tree = _reduce_tree_digest(frame_leaves)
        t_tree = _reduce_tree_digest(tensor_leaves)
        root32 = hashlib.sha256(
            b"\x04"
            + _encode_uvarint(len(frame_leaves))
            + f_tree
            + _encode_uvarint(len(tensor_leaves))
            + t_tree
        ).digest()
    mroot = b"\x12\x20" + root32

    footer = bytearray()
    for off, flen, leaf in frame_meta:
        footer.extend(struct.pack("<QI", off, flen))
        footer.extend(leaf)
    for toff, tlen, t_merkle in tensor_meta:
        footer.extend(struct.pack("<QQ", toff, tlen))
        footer.extend(t_merkle)
    footer.extend(mroot)
    footer.extend(struct.pack("<Q", footer_off))
    footer.extend(b"CWRF")

    hdr = struct.pack(
        "<4sBBHIIQQQQQQ",
        b"CWRF",
        1,
        14,
        flags,
        len(frames),
        len(tensors),
        64,
        len(plane_a),
        plane_c_off,
        len(plane_c),
        footer_off,
        0,
    )
    assert len(hdr) == 64
    return bytes(hdr) + bytes(plane_a) + bytes(pad_a) + bytes(plane_c) + bytes(footer)


def test_lease_crate_split_and_pruned_symbols() -> None:
    # Removed symbols MUST NOT exist on libcowrie_core or python cowrie module
    for removed in (
        "cowrie_ivf_open",
        "cowrie_ivf_search_trusted",
        "cowrie_ivf_close",
        "cowrie_zoned_write",
        "cowrie_zoned_open",
        "cowrie_zoned_query_keys",
        "cowrie_zoned_query_secondary",
        "cowrie_zoned_close",
        "cowrie_declassify_sign",
        "cowrie_declassify_verify",
        "cowrie_statepage_open",
        "cowrie_statepage_open_checked",
        "cowrie_statepage_open_full",
        "cowrie_statepage_save",
        "cowrie_lease_v1_sign_json",
        "cowrie_lease_v1_verify_json",
        "cowrie_lease_check_path",
    ):
        assert not hasattr(cowrie._LIB, removed), f"libcowrie_core still exports pruned/moved symbol {removed}"

    for removed_py in (
        "ZonedShard",
        "write_zoned_shard",
        "IvfIndex",
        "StatelessChallengeVerifier",
        "sign_declassification",
        "verify_declassification",
    ):
        assert not hasattr(cowrie, removed_py), f"python cowrie still exports removed symbol {removed_py}"

    # libcowrie_lease MUST be loaded cleanly and handle sign/verify/check_path
    assert cowrie._LEASE_LIB is not None and cowrie._LEASE_LIB_PATH is not None
    seed = bytes([0x19]) * 32
    pk = cowrie.ed25519_pubkey(seed)
    with tempfile.TemporaryDirectory(prefix="cowrie_v2_lease_") as td:
        ws = Path(td) / "ws"
        ws.mkdir()
        now = int(time.time())
        signed = cowrie.sign_lease_v1(
            seed,
            {
                "lease_id": "v2-lease-1",
                "subject": "sess-v2",
                "workspace_root": os.path.realpath(str(ws)),
                "tier": "T1",
                "allowed_actions": ["fs_write"],
                "allowed_tool_globs": ["write_file"],
                "denied_path_globs": ["secrets/**"],
                "max_actions": 5,
                "max_bytes_written": 4096,
                "max_external_calls": 0,
                "max_spend_units": 0,
                "issued_at": now,
                "expires_at": now + 300,
                "checkpoint_every_s": 60,
                "flags": ["long_lease"],
            },
        )
        assert cowrie.verify_lease_v1(pk, signed, expected_subject="sess-v2", now_unix=now + 1) is True
        assert cowrie.verify_lease_v1(pk, signed, expected_subject="wrong-subj", now_unix=now + 1) is False
        chk_ok = cowrie.check_lease_path(str(ws), "src/main.py", ["secrets/**"])
        assert chk_ok["allowed_t1"] is True
        chk_esc = cowrie.check_lease_path(str(ws), "../escape.txt", ["secrets/**"])
        assert chk_esc["allowed_t1"] is False

        # Pass-3 FFI regression: (NULL, non_zero_len) denied_globs_json MUST fail closed with ERR_INVALID_CONTRACT (27)
        ws_b = os.path.realpath(str(ws)).encode("utf-8")
        cand_b = os.path.join(os.path.realpath(str(ws)), "prod_config.yaml").encode("utf-8")
        out_buf = cowrie.CowrieBuf()
        rc_null_globs = cowrie._LEASE_LIB.cowrie_lease_check_path(
            ws_b, len(ws_b), cand_b, len(cand_b), None, 42, ctypes.byref(out_buf)
        )
        if out_buf.data:
            cowrie._LEASE_LIB.cowrie_lease_buf_free(out_buf)
        assert rc_null_globs == 27, (
            f"cowrie_lease_check_path(NULL, 42) must fail closed with ERR_INVALID_CONTRACT (27), got {rc_null_globs}"
        )
        assert cowrie._LIB.cowrie_err_name(rc_null_globs).decode("utf-8") == "ERR_INVALID_CONTRACT"

        # Explicit missing COWRIE_LEASE_LIB MUST fail closed
        with mock.patch.dict(os.environ, {"COWRIE_LEASE_LIB": str(Path(td) / "missing_lease.so")}):
            try:
                cowrie._load_lease_lib()
                raise AssertionError("Missing explicit COWRIE_LEASE_LIB must fail closed")
            except FileNotFoundError:
                pass


def test_cwsp_v2_roundtrip_geometry_taint_and_fail_closed() -> None:
    assert (cowrie.SSM_NONE_PURE_ATTN, cowrie.SSM_Q8_0_SPLIT, cowrie.SSM_HYBRID_Q8) == (3, 4, 5)
    assert (
        cowrie.CWSP_GEOM_FOLD_GLOBAL_KV,
        cowrie.CWSP_GEOM_SWA_RING,
        cowrie.CWSP_GEOM_HAS_TAINT_ROOT,
    ) == (1, 2, 4)

    with tempfile.TemporaryDirectory(prefix="cowrie_v2_cwsp_") as td:
        model_sha = "a" * 64
        doc_cid = "b" * 64
        taint_root = hashlib.sha256(b"minsky-taint-root-v2").digest()
        payload = bytes(range(256)) * 128  # 32 KiB
        sp_path = Path(td) / "hibernated.state.cowrie"

        old_hmac = os.environ.get("COWRIE_HMAC_KEY")
        os.environ["COWRIE_HMAC_KEY"] = "v2-test-hmac-secret"
        try:
            # 1. Full v2 save with geometry flags + taint_root + new SSM tag
            cowrie.save_statepage_v2(
                str(sp_path),
                model_sha,
                doc_cid,
                16384,
                payload,
                runtime_id="eureka-minsky",
                kv_quant=cowrie.KV_BF16,
                ssm_dtype=cowrie.SSM_HYBRID_Q8,
                geom_flags=cowrie.CWSP_GEOM_FOLD_GLOBAL_KV | cowrie.CWSP_GEOM_SWA_RING,
                kv_shared_layers=20,
                swa_kv_cap_tokens=4096,
                taint_root=taint_root,
                durable=True,
            )
            probe = cowrie.probe_statepage_header(
                str(sp_path),
                expected_model_sha=model_sha,
                expected_doc_cid=doc_cid,
                expected_runtime_id="eureka-minsky",
                expected_kv_quant=cowrie.KV_BF16,
                expected_ssm_dtype=cowrie.SSM_HYBRID_Q8,
            )
            assert probe["ctx_tokens"] == 16384 and probe["state_len"] == len(payload)

            with cowrie.MappedStatePageView(
                str(sp_path),
                expected_model_sha=model_sha,
                expected_doc_cid=doc_cid,
                expected_runtime_id="eureka-minsky",
                expected_kv_quant=cowrie.KV_BF16,
                expected_ssm_dtype=cowrie.SSM_HYBRID_Q8,
            ) as mp:
                assert mp.hmac_verified is True
                assert bytes(mp.buffer) == payload
                meta = mp.meta_v2()
                assert isinstance(meta, cowrie.StatePageMetaV2)
                assert meta.layout_ver == 2
                assert meta.geom_flags == (
                    cowrie.CWSP_GEOM_FOLD_GLOBAL_KV
                    | cowrie.CWSP_GEOM_SWA_RING
                    | cowrie.CWSP_GEOM_HAS_TAINT_ROOT
                )
                assert meta.kv_shared_layers == 20
                assert meta.swa_kv_cap_tokens == 4096
                assert meta.has_taint_root is True
                assert meta.taint_root == taint_root
                assert meta.taint_root_hex == taint_root.hex()

            # 2. Save v2 WITHOUT taint_root (SSM_NONE_PURE_ATTN)
            sp_clean = Path(td) / "clean_v2.state.cowrie"
            cowrie.save_statepage_v2(
                str(sp_clean),
                model_sha,
                doc_cid,
                4096,
                b"\x44" * 4096,
                runtime_id="eureka-minsky",
                kv_quant=cowrie.KV_FP8_E4M3,
                ssm_dtype=cowrie.SSM_NONE_PURE_ATTN,
                geom_flags=cowrie.CWSP_GEOM_SWA_RING,
                kv_shared_layers=0,
                swa_kv_cap_tokens=1024,
                taint_root=None,
                durable=False,
            )
            with cowrie.MappedStatePageView(
                str(sp_clean),
                expected_model_sha=model_sha,
                expected_doc_cid=doc_cid,
                expected_runtime_id="eureka-minsky",
                expected_kv_quant=cowrie.KV_FP8_E4M3,
                expected_ssm_dtype=cowrie.SSM_NONE_PURE_ATTN,
            ) as mp_c:
                mc = mp_c.meta_v2()
                assert mc.layout_ver == 2
                assert mc.geom_flags == cowrie.CWSP_GEOM_SWA_RING
                assert mc.swa_kv_cap_tokens == 1024
                assert mc.has_taint_root is False and mc.taint_root is None

            # 3. Non-multiple-of-64 swa_kv_cap_tokens MUST fail closed
            _expect_err(
                lambda: cowrie.save_statepage_v2(
                    str(Path(td) / "bad_swa.state.cowrie"),
                    model_sha, doc_cid, 4096, b"\x00" * 1024,
                    runtime_id="eureka-minsky", swa_kv_cap_tokens=100,
                ),
                "ERR_INVALID_CONTRACT",
            )

            # 4. HAS_TAINT_ROOT set with taint_root=None MUST fail closed
            _expect_err(
                lambda: cowrie.save_statepage_v2(
                    str(Path(td) / "bad_tr.state.cowrie"),
                    model_sha, doc_cid, 4096, b"\x00" * 1024,
                    runtime_id="eureka-minsky",
                    geom_flags=cowrie.CWSP_GEOM_HAS_TAINT_ROOT,
                    taint_root=None,
                ),
                "ERR_INVALID_CONTRACT",
            )

            # 5. 1-bit flip inside v2 taint_root [308..340) MUST fail closed (HMAC covers [0..340])
            raw = bytearray(sp_path.read_bytes())
            raw[315] ^= 0x01
            sp_tamper = Path(td) / "tamper_tr.state.cowrie"
            sp_tamper.write_bytes(raw)
            os.chmod(sp_tamper, 0o600)
            _expect_err(
                lambda: cowrie.MappedStatePageView(
                    str(sp_tamper),
                    expected_model_sha=model_sha,
                    expected_doc_cid=doc_cid,
                    expected_runtime_id="eureka-minsky",
                ),
                ("ERR_AUTH_MAC_MISMATCH", "ERR_ROOT_MISMATCH"),
            )

            # 6. Backward compatibility: v1 StatePage still opens & reports layout_ver=1, has_taint_root=False
            sp_v1 = Path(td) / "legacy_v1.state.cowrie"
            cowrie.save_statepage(
                str(sp_v1), model_sha, doc_cid, 2048, b"\x77" * 2048,
                kv_quant=cowrie.KV_FP16, ssm_dtype=cowrie.SSM_FP16,
                runtime_id="vllm-v1", layout_ver=1,
            )
            with cowrie.MappedStatePageView(
                str(sp_v1),
                expected_model_sha=model_sha,
                expected_doc_cid=doc_cid,
                expected_runtime_id="vllm-v1",
            ) as mp_v1:
                mv1 = mp_v1.meta_v2()
                assert mv1.layout_ver == 1 and mv1.geom_flags == 0 and mv1.has_taint_root is False
        finally:
            if old_hmac is None:
                os.environ.pop("COWRIE_HMAC_KEY", None)
            else:
                os.environ["COWRIE_HMAC_KEY"] = old_hmac


def test_frame_taint_scope_two_level_quarantine() -> None:
    assert (
        cowrie.QUARANTINE_PROPAGATED,
        cowrie.QUARANTINE_LEVEL1_ATTENTION,
        cowrie.QUARANTINE_LEVEL2_NON_INTERFERENCE,
    ) == (0, 1, 2)

    cid1 = cowrie.verify_frame(cowrie.encode_json({"src": "ext1"}, authority=cowrie.AUTH_UNTRUSTED_EXT))["cid"]
    cid2 = cowrie.verify_frame(cowrie.encode_json({"src": "ext2"}, authority=cowrie.AUTH_UNTRUSTED_EXT))["cid"]
    cid3 = cowrie.verify_frame(cowrie.encode_json({"src": "ext3"}, authority=cowrie.AUTH_UNTRUSTED_EXT))["cid"]

    # 1. Level 1 Attention Quarantine & Level 2 Non-Interference (history is monotonic!)
    with cowrie.FrameTaintScope() as fts:
        assert fts.is_tainted() is False
        assert fts.history_len() == 0

        # Pop/commit at root depth MUST fail closed
        _expect_err(lambda: fts.pop(), "ERR_INVALID_CONTRACT")
        _expect_err(lambda: fts.commit(), "ERR_INVALID_CONTRACT")

        # Level 1: cap_empty & regs_clean & world_clean, NOT budget_isolated/handle_opaque
        fts.push()
        fts.record(cid1)
        assert fts.is_tainted() is True
        assert fts.history_len() == 1
        assert fts.live_root() == cowrie.session_taint_root([cid1])
        assert fts.live_root_cid() == cowrie.session_taint_root_cid([cid1])
        v1 = fts.pop(cap_empty=True, regs_clean=True, world_clean=True, budget_isolated=False, handle_opaque=False)
        assert v1 == cowrie.QUARANTINE_LEVEL1_ATTENTION
        assert fts.is_tainted() is False
        assert fts.history_len() == 1  # Monotonic audit history never shrinks!

        # Level 2: all 5 quarantine preconditions hold
        fts.push()
        fts.record(cid2.hex())  # hex str accepted too
        assert fts.is_tainted() is True
        assert fts.history_len() == 2
        v2 = fts.pop(cap_empty=True, regs_clean=True, world_clean=True, budget_isolated=True, handle_opaque=True)
        assert v2 == cowrie.QUARANTINE_LEVEL2_NON_INTERFERENCE
        assert fts.is_tainted() is False
        assert fts.history_len() == 2

        # Leaky register (`regs_clean=False`) MUST propagate taint into parent!
        fts.push()
        fts.record(cid3)
        v_leak = fts.pop(cap_empty=True, regs_clean=False, world_clean=True, budget_isolated=True, handle_opaque=True)
        assert v_leak == cowrie.QUARANTINE_PROPAGATED
        assert fts.is_tainted() is True
        assert fts.live_root() == cowrie.session_taint_root([cid3])
        assert fts.history_len() == 3

    # 2. Non-empty capsule (`cap_empty=False`) MUST propagate taint
    with cowrie.FrameTaintScope() as fts:
        fts.push()
        fts.record(cid1)
        v_cap = fts.pop(cap_empty=False, regs_clean=True, world_clean=True, budget_isolated=True, handle_opaque=True)
        assert v_cap == cowrie.QUARANTINE_PROPAGATED
        assert fts.is_tainted() is True
        assert fts.live_root() == cowrie.session_taint_root([cid1])

    # 3. Dirty world (`world_clean=False`) MUST propagate taint
    with cowrie.FrameTaintScope() as fts:
        fts.push()
        fts.record(cid1)
        v_world = fts.pop(cap_empty=True, regs_clean=True, world_clean=False, budget_isolated=True, handle_opaque=True)
        assert v_world == cowrie.QUARANTINE_PROPAGATED
        assert fts.is_tainted() is True

    # 4. `commit()` always propagates child taint into parent; nested frames isolate inner pop
    with cowrie.FrameTaintScope() as fts:
        fts.push()
        fts.record(cid1)
        fts.push()
        fts.record(cid2)
        assert fts.live_root() == cowrie.session_taint_root([cid1, cid2])
        # Inner frame cleanly quarantined -> cid2 dropped from live set, cid1 remains!
        assert fts.pop(cap_empty=True, regs_clean=True, world_clean=True, budget_isolated=True, handle_opaque=True) == cowrie.QUARANTINE_LEVEL2_NON_INTERFERENCE
        assert fts.is_tainted() is True
        assert fts.live_root() == cowrie.session_taint_root([cid1])
        assert fts.history_len() == 2
        # Commit middle frame -> cid1 propagates into root
        fts.commit()
        assert fts.is_tainted() is True
        assert fts.live_root() == cowrie.session_taint_root([cid1])


def test_fingerprint_model_full_cached_and_nofollow() -> None:
    with tempfile.TemporaryDirectory(prefix="cowrie_v2_fp_") as td:
        mpath = Path(td) / "model.gguf"
        data = bytearray(os.urandom(3 * 1024 * 1024 + 137))
        mpath.write_bytes(data)

        expected_1 = hashlib.sha256(data).hexdigest()
        got_1 = cowrie.fingerprint_model_full(str(mpath))
        assert got_1 == expected_1
        # Repeated call hits process cache and returns exact same digest
        assert cowrie.fingerprint_model_full(str(mpath)) == expected_1

        # Flip 1 byte in the middle and change size slightly -> cache MUST invalidate & detect change!
        data[len(data) // 2 + 19] ^= 0x80
        data.append(0x42)
        mpath.write_bytes(data)
        expected_2 = hashlib.sha256(data).hexdigest()
        assert expected_2 != expected_1
        assert cowrie.fingerprint_model_full(str(mpath)) == expected_2

        # Symlink MUST fail closed (`O_NOFOLLOW`)
        sym = Path(td) / "model_link.gguf"
        sym.symlink_to(mpath)
        _expect_err(lambda: cowrie.fingerprint_model_full(str(sym)), ("ERR_IO", "ERR_INVALID_CONTRACT"))


def test_verify_adapter_pack_lifetime_iii() -> None:
    base_sha = hashlib.sha256(b"gemma-4-base-weights").hexdigest()
    wrong_sha = hashlib.sha256(b"other-base-weights").hexdigest()

    # Tensor 0: 16x16 f16 = 512 bytes
    tensor_bytes = bytes((i * 13 + 7) & 0xFF for i in range(512))
    manifest_obj = {
        "kind": "cowrie.adapter_pack.v1",
        "adapter_id": "lora-math-v1",
        "base_model_sha": base_sha,
        "tensors": {
            "layer0_lora_a": {"$tensor": 0, "dtype": "f16", "shape": [16, 16], "space": "lora:a"},
        },
    }
    manifest_frame = cowrie.encode_json(manifest_obj, authority=cowrie.AUTH_SYS_POLICY, epistemic=cowrie.EPI_OBSERVED)
    pack_bytes = _build_cwrf_shard([manifest_frame], [tensor_bytes], flags=0)

    with tempfile.TemporaryDirectory(prefix="cowrie_v2_adapter_") as td:
        pack_path = Path(td) / "lora_math.cowrie"
        pack_path.write_bytes(pack_bytes)
        os.chmod(pack_path, 0o600)

        # 1. Valid adapter pack passes & matches exact CWRF Merkle root
        rep = cowrie.verify_adapter_pack(str(pack_path), base_sha)
        assert rep["tensor_count"] == 1
        assert len(rep["merkle_root"]) == 34
        assert rep["merkle_root"] == cowrie.verify_shard(pack_bytes)

        # 2. Wrong base_model_sha MUST fail with ERR_MODEL_MISMATCH
        _expect_err(lambda: cowrie.verify_adapter_pack(str(pack_path), wrong_sha), "ERR_MODEL_MISMATCH")

        # 3. 1-bit flip in Plane C tensor weight MUST fail with ERR_ROOT_MISMATCH
        tampered = bytearray(pack_bytes)
        tampered[_PAGE_ALIGN + 37] ^= 0x01
        t_path = Path(td) / "tampered.cowrie"
        t_path.write_bytes(tampered)
        os.chmod(t_path, 0o600)
        _expect_err(lambda: cowrie.verify_adapter_pack(str(t_path), base_sha), "ERR_ROOT_MISMATCH")

        # 4. Wrong `kind` MUST fail with ERR_INVALID_CONTRACT
        bad_kind_frame = cowrie.encode_json(
            {**manifest_obj, "kind": "cowrie.wrong_kind.v1"},
            authority=cowrie.AUTH_SYS_POLICY,
        )
        bk_path = Path(td) / "bad_kind.cowrie"
        bk_path.write_bytes(_build_cwrf_shard([bad_kind_frame], [tensor_bytes], flags=0))
        os.chmod(bk_path, 0o600)
        _expect_err(lambda: cowrie.verify_adapter_pack(str(bk_path), base_sha), "ERR_INVALID_CONTRACT")

        # 5. Out-of-bounds TAG_TENSOR_REF (arena_idx=5 when tensor_count=1) MUST fail with ERR_INVALID_CONTRACT
        oob_frame = cowrie.encode_json(
            {
                "kind": "cowrie.adapter_pack.v1",
                "base_model_sha": base_sha,
                "tensors": {"bad": {"$tensor": 5, "dtype": "f16", "shape": [16, 16], "space": "lora"}},
            },
            authority=cowrie.AUTH_SYS_POLICY,
        )
        oob_path = Path(td) / "oob_tensor.cowrie"
        oob_path.write_bytes(_build_cwrf_shard([oob_frame], [tensor_bytes], flags=0))
        os.chmod(oob_path, 0o600)
        _expect_err(lambda: cowrie.verify_adapter_pack(str(oob_path), base_sha), "ERR_INVALID_CONTRACT")

        # 6. World-writable permissions (0o666) and symlinks MUST fail closed
        ww_path = Path(td) / "world_writable.cowrie"
        ww_path.write_bytes(pack_bytes)
        os.chmod(ww_path, 0o666)
        _expect_err(lambda: cowrie.verify_adapter_pack(str(ww_path), base_sha), "ERR_INVALID_CONTRACT")

        sym_path = Path(td) / "sym_pack.cowrie"
        sym_path.symlink_to(pack_path)
        _expect_err(lambda: cowrie.verify_adapter_pack(str(sym_path), base_sha), ("ERR_IO", "ERR_INVALID_CONTRACT"))


def test_rust_backed_durable_nonce_ledger() -> None:
    with tempfile.TemporaryDirectory(prefix="cowrie_v2_nl_") as td:
        nl_path = Path(td) / "cwnl.bin"
        now = 1_980_000_000
        n_expired = bytes([0x11]) * 16
        n_grace = bytes([0x22]) * 16
        n_active = bytes([0x33]) * 16

        with cowrie.DurableNonceLedger(str(nl_path), now_unix=now) as nl:
            nl.consume(n_expired, now - 100, now_unix=now)   # exp + 30 < now -> pruned on reopen
            nl.consume(n_grace, now - 10, now_unix=now)      # exp + 30 >= now -> retained in grace window
            nl.consume(n_active, now + 200, now_unix=now)    # active -> retained
            # Duplicate in-process MUST fail
            _expect_err(lambda: nl.consume(n_active, now + 200, now_unix=now + 1), "ERR_AUTH_MAC_MISMATCH")
            # All-zero nonce MUST fail
            _expect_err(lambda: nl.consume(bytes(16), now + 200, now_unix=now + 1), "ERR_AUTH_MAC_MISMATCH")

        # File must have CWNL0002 header & 0600 permissions
        assert nl_path.read_bytes()[:8] == b"CWNL0002"
        assert (os.stat(nl_path).st_mode & 0o777) == 0o600

        # Reopen via Rust C-ABI: grace + active retained, expired pruned!
        with cowrie.DurableNonceLedger(str(nl_path), now_unix=now) as nl2:
            assert nl2.try_consume(n_active, now + 200, now_unix=now) is False
            assert nl2.try_consume(n_grace, now + 200, now_unix=now) is False
            assert nl2.try_consume(n_expired, now + 200, now_unix=now) is True


def test_b2b_virtualization_default_off_opt_in() -> None:
    assert DEFAULT_VIRTUALIZE_BYTES == 0
    assert OPT_IN_VIRTUALIZE_BYTES == 65_536

    g_default = CowrieToolGuard()
    assert g_default.virtualize_bytes == 0
    big_doc = {"rows": [{"i": i, "txt": "x" * 120} for i in range(600)]}  # > 75 KB
    sealed_off = g_default.seal_output("web_search", big_doc)
    assert sealed_off.virtualized is False and sealed_off.tainted is True

    g_optin = CowrieToolGuard(virtualize_bytes=OPT_IN_VIRTUALIZE_BYTES)
    sealed_on = g_optin.seal_output("web_search", big_doc)
    assert sealed_on.virtualized is True and sealed_on.tainted is True
    assert "<<<COWRIE:ATLAS" in sealed_on.rendered_text
    sliced = g_optin.cowrie_get(sealed_on.handle, pointer="/rows/42")
    assert "<<<COWRIE:SLICE" in sliced


def main() -> int:
    tests = [
        test_lease_crate_split_and_pruned_symbols,
        test_cwsp_v2_roundtrip_geometry_taint_and_fail_closed,
        test_frame_taint_scope_two_level_quarantine,
        test_fingerprint_model_full_cached_and_nofollow,
        test_verify_adapter_pack_lifetime_iii,
        test_rust_backed_durable_nonce_ledger,
        test_b2b_virtualization_default_off_opt_in,
    ]
    for fn in tests:
        t0 = time.monotonic()
        fn()
        dt = (time.monotonic() - t0) * 1000.0
        print(f"PASS {fn.__name__} ({dt:.1f} ms)")
    print(f"COWRIE V2 PRIMITIVES SUITE: {len(tests)}/{len(tests)} PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
