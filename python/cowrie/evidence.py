"""Cowrie v1.3 Offline EvidenceBundle & TrustBundle helpers (Apache-2.0 Core).

Packages and verifies portable, 16 KB-aligned CWRF EvidenceBundle shards containing:
  - Frame 0: `cowrie.evidence_bundle.v1` manifest (bundle_id, tenant_id, time_range, counts, optional anchor)
  - Frame 1: root-signed `cowrie.trust_bundle.v1` (historical kids, rotation/revocation lifecycle)
  - Frames 2..2+M: `cowrie.cwwal_segment.v1` raw `.cwwal` audit logs (`$bytes`)
  - Frames 2+M..2+M+A: `cowrie.approval.v1` records with `COWRIE_CAP_V2` tokens + canonical args
  - Last frame: signed `cowrie.evidence_seal.v1` committing to every ordered frame CID

Verification runs 100% offline via `libcowrie_core` (`cowrie verify-bundle` or `verify_evidence_bundle`).
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Sequence

import cowrie

TRUST_BUNDLE_SIGN_DOMAIN = b"COWRIE_TRUST_BUNDLE_V1\0"
EVIDENCE_CONTENT_DOMAIN = b"COWRIE_EVIDENCE_BUNDLE_V1\0"
EVIDENCE_SEAL_DOMAIN = b"COWRIE_EVIDENCE_SEAL_V1\0"
_RESERVED_SENTINEL_KEYS = frozenset(("$bytes", "$tensor", "$float", "$map"))


def _escape_plain_json_sentinels(obj: Any) -> Any:
    """Wrap any dict containing reserved Cowrie JSON sentinel keys via `{"$map": ...}` so
    `cowrie.encode_json` preserves literal plain-JSON tool arguments bit-for-bit identically to
    `parse_plain_json_to_value` / `canonical_args_hash`."""
    if isinstance(obj, dict):
        escaped = {k: _escape_plain_json_sentinels(v) for k, v in obj.items()}
        if any(k in _RESERVED_SENTINEL_KEYS for k in escaped):
            return {"$map": escaped}
        return escaped
    if isinstance(obj, list):
        return [_escape_plain_json_sentinels(v) for v in obj]
    return obj


def _encode_policy_frame(obj: Dict[str, Any]) -> bytes:
    return cowrie.encode_json(obj, authority=cowrie.AUTH_SYS_POLICY, epistemic=cowrie.EPI_OBSERVED)


def sign_trust_bundle(root_seed_32: bytes, trust_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Attach a root Ed25519 signature (`root_sig`) to a `cowrie.trust_bundle.v1` dict."""
    root_pk_hex = cowrie.ed25519_pubkey(root_seed_32).hex()
    body = {k: v for k, v in trust_bundle.items() if k != "root_sig"}
    body["schema"] = "cowrie.trust_bundle.v1"
    body["root_pubkey"] = root_pk_hex
    frame = _encode_policy_frame(body)
    msg = TRUST_BUNDLE_SIGN_DOMAIN + hashlib.sha256(frame).digest()
    sig = cowrie.ed25519_sign_msg(root_seed_32, msg)
    signed = dict(body)
    signed["root_sig"] = sig.hex()
    return signed


def verify_trust_bundle(trust_bundle: Dict[str, Any], expected_root_pubkey_32: bytes) -> bool:
    """Verify a signed `cowrie.trust_bundle.v1` dict offline against a pinned 32-byte root pubkey."""
    if not isinstance(trust_bundle, dict) or trust_bundle.get("schema") != "cowrie.trust_bundle.v1":
        return False
    tenant_id = trust_bundle.get("tenant_id")
    if not isinstance(tenant_id, str) or not tenant_id:
        return False
    rev_epoch = trust_bundle.get("revocation_epoch")
    if not isinstance(rev_epoch, int) or isinstance(rev_epoch, bool) or rev_epoch < 0:
        return False
    keys = trust_bundle.get("keys")
    if not isinstance(keys, list):
        return False
    seen_kids: set[str] = set()
    for ke in keys:
        if not isinstance(ke, dict):
            return False
        kid = ke.get("kid")
        if not isinstance(kid, str) or not kid or kid in seen_kids:
            return False
        seen_kids.add(kid)
        pk_s = ke.get("pubkey")
        if not isinstance(pk_s, str):
            return False
        try:
            if len(bytes.fromhex(pk_s)) != 32:
                return False
        except ValueError:
            return False
        if ke.get("state") not in ("active_sign", "verify_only", "historical_only", "revoked"):
            return False
        vf = ke.get("valid_from")
        vu = ke.get("valid_until", 0)
        ra = ke.get("revoked_at", 0)
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in (vf, vu, ra)):
            return False
        if vu != 0 and vu < vf:
            return False
    if str(trust_bundle.get("root_pubkey", "")).lower() != bytes(expected_root_pubkey_32).hex():
        return False
    try:
        sig = bytes.fromhex(str(trust_bundle.get("root_sig", "")))
        if len(sig) != 64:
            return False
    except ValueError:
        return False
    body = {k: v for k, v in trust_bundle.items() if k != "root_sig"}
    frame = _encode_policy_frame(body)
    msg = TRUST_BUNDLE_SIGN_DOMAIN + hashlib.sha256(frame).digest()
    return cowrie.ed25519_verify_msg(expected_root_pubkey_32, msg, sig)


def encode_cwwal_segment_record(
    *,
    node_id: str,
    segment_index: int,
    base_seq: int,
    next_seq: int,
    head_hash_hex: str,
    raw_wal_bytes: bytes,
) -> Dict[str, Any]:
    """Build a canonical `cowrie.cwwal_segment.v1` dict carrying raw `.cwwal` bytes as `$bytes`."""
    return {
        "schema": "cowrie.cwwal_segment.v1",
        "node_id": str(node_id),
        "segment_index": int(segment_index),
        "base_seq": int(base_seq),
        "next_seq": int(next_seq),
        "head_hash": str(head_hash_hex).lower(),
        "raw_wal": {"$bytes": bytes(raw_wal_bytes).hex()},
    }


def pack_evidence_bundle(
    *,
    bundle_id: str,
    tenant_id: str,
    time_range: Dict[str, int],
    trust_bundle: Dict[str, Any],
    cwwal_segments: Sequence[Dict[str, Any]],
    approvals: Sequence[Dict[str, Any]],
    signer_seed_32: bytes,
    signer_kid: str = "root",
    issued_at: Optional[int] = None,
    anchor_min_next_seq: Optional[int] = None,
    anchor_head_hash_hex: Optional[str] = None,
) -> bytes:
    """Pack a signed, 16 KB-aligned `CWRF` EvidenceBundle verifiable offline by `cowrie verify-bundle`."""
    manifest: Dict[str, Any] = {
        "schema": "cowrie.evidence_bundle.v1",
        "bundle_id": str(bundle_id),
        "tenant_id": str(tenant_id),
        "time_range": {
            "start": int(time_range["start"]),
            "end": int(time_range["end"]),
        },
        "cwwal_segment_count": len(cwwal_segments),
        "approval_count": len(approvals),
    }
    if anchor_min_next_seq is not None:
        manifest["anchor_min_next_seq"] = int(anchor_min_next_seq)
    if anchor_head_hash_hex is not None:
        manifest["anchor_head_hash"] = str(anchor_head_hash_hex).lower()

    content_frames: List[bytes] = [
        _encode_policy_frame(manifest),
        _encode_policy_frame(trust_bundle),
    ]
    for seg in cwwal_segments:
        s = dict(seg)
        s["schema"] = "cowrie.cwwal_segment.v1"
        content_frames.append(_encode_policy_frame(s))
    for appr in approvals:
        a = dict(appr)
        a["schema"] = "cowrie.approval.v1"
        if "args" in a:
            a["args"] = _escape_plain_json_sentinels(a["args"])
        content_frames.append(_encode_policy_frame(a))

    h = hashlib.sha256(EVIDENCE_CONTENT_DOMAIN)
    for fr in content_frames:
        cid_bytes = cowrie.verify_frame(fr)["cid"]
        h.update(cid_bytes)
    content_digest = h.digest()

    ts = int(time.time()) if issued_at is None else int(issued_at)
    seal_body: Dict[str, Any] = {
        "schema": "cowrie.evidence_seal.v1",
        "bundle_id": str(bundle_id),
        "tenant_id": str(tenant_id),
        "content_digest": content_digest.hex(),
        "issued_at": ts,
        "signer_kid": str(signer_kid),
    }
    seal_frame_no_sig = _encode_policy_frame(seal_body)
    seal_msg = EVIDENCE_SEAL_DOMAIN + content_digest + hashlib.sha256(seal_frame_no_sig).digest()
    seal_sig = cowrie.ed25519_sign_msg(signer_seed_32, seal_msg)
    seal_full = dict(seal_body)
    seal_full["sig"] = seal_sig.hex()

    all_frames = content_frames + [_encode_policy_frame(seal_full)]
    return cowrie.pack_shard(all_frames)


def verify_evidence_bundle(
    bundle_bytes: bytes,
    root_pubkey_32: bytes,
    *,
    expected_merkle_root: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Verify a CWRF EvidenceBundle offline via libcowrie_core."""
    return cowrie.verify_evidence_bundle(
        bundle_bytes,
        root_pubkey_32,
        expected_merkle_root=expected_merkle_root,
    )
