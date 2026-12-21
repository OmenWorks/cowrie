//! Offline `EvidenceBundle` & `TrustBundle` verification (Apache-2.0 Core, zero network).
//!
//! Verifies portable `CWRF` 16 KB Merkle `EvidenceBundle` shards exported by a Cowrie Control Plane
//! (or local audit tooling) completely offline:
//! 1. Outer `CWRF` 16 KB alignment, zero-padding, Plane A canonical frames, and RFC 6962 Merkle root.
//! 2. Root-signed `TrustBundle` (`COWRIE_TRUST_BUNDLE_V1\0`) key lifecycle (`valid_from`, `valid_until`, `revoked_at`).
//! 3. Signed `EvidenceSeal` (`COWRIE_EVIDENCE_SEAL_V1\0`) committing to every ordered frame CID in the bundle.
//! 4. Byte-for-byte `.cwwal` hash-chain replay (`CWAL` v1/v2 + `CWLR` records) + optional monotonic sequence/head anchor.
//! 5. Every `Approval` (`allow`/`break_glass`): `canonical_args_hash(args) == token.args_hash`, key validity at
//!    `token.issued_at`, RFC 8032 Ed25519 `COWRIE_CAP_V2\0` signature, TTL `<= 300s`, and intra-bundle nonce uniqueness.

use std::collections::{HashMap, HashSet};

use crate::canonical::{
    decode_frame_strict, encode_frame, value_to_plain_json, verify_frame_zero_alloc, Value,
};
use crate::ed25519::{
    canonical_args_hash_value, ed25519_sign, ed25519_verify_strict, CapabilityTokenV2,
    DEFAULT_MAX_CAP_TTL_SECS, TAINT_SET_CID_PREFIX,
};
use crate::sha256::{content_address, sha256, to_hex, Sha256};
use crate::shard::{parse_shard_header, verify_shard_and_localize};
use crate::trust::{ToolAction, AUTH_SYS_POLICY, EPI_OBSERVED};
use crate::CowrieError;

pub const TRUST_BUNDLE_SIGN_DOMAIN: &[u8] = b"COWRIE_TRUST_BUNDLE_V1\0";
pub const EVIDENCE_CONTENT_DOMAIN: &[u8] = b"COWRIE_EVIDENCE_BUNDLE_V1\0";
pub const EVIDENCE_SEAL_DOMAIN: &[u8] = b"COWRIE_EVIDENCE_SEAL_V1\0";

const WAL_MAGIC: &[u8; 4] = b"CWAL";
const WAL_REC_MAGIC: &[u8; 4] = b"CWLR";
const WAL_HDR_BYTES: usize = 32;
const WAL_KIND_FRAME: u8 = 0;
const WAL_KIND_TOMBSTONE: u8 = 1;

#[derive(Clone, Debug)]
pub struct TrustKeyEntry {
    pub kid: String,
    pub pubkey: [u8; 32],
    pub state: String,
    pub valid_from: u64,
    pub valid_until: u64,
    pub revoked_at: u64,
}

#[derive(Clone, Debug)]
pub struct VerifiedWalSegment {
    pub base_seq: u64,
    pub next_seq: u64,
    pub head_hash: [u8; 32],
    pub record_count: usize,
}

#[derive(Clone, Debug)]
pub struct EvidenceVerificationReport {
    pub bundle_id: String,
    pub tenant_id: String,
    pub cwrf_merkle_root: [u8; 34],
    pub trust_bundle_epoch: u64,
    pub wal_segments_verified: usize,
    pub wal_records_verified: usize,
    pub approvals_verified: usize,
    pub cap_v2_signatures_verified: usize,
}

fn parse_hex_exact<const N: usize>(s: &str) -> Result<[u8; N], CowrieError> {
    if s.len() != N * 2 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CowrieError::InvalidContract);
    }
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .map_err(|_| CowrieError::InvalidContract)?;
    }
    Ok(out)
}

fn map_entries(v: &Value) -> Result<&[(String, Value)], CowrieError> {
    match v {
        Value::Map(entries) => Ok(entries.as_slice()),
        _ => Err(CowrieError::InvalidContract),
    }
}

fn map_get<'a>(entries: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn req_str<'a>(entries: &'a [(String, Value)], key: &str) -> Result<&'a str, CowrieError> {
    match map_get(entries, key) {
        Some(Value::Str(s)) => Ok(s.as_str()),
        _ => Err(CowrieError::InvalidContract),
    }
}

fn req_u64(entries: &[(String, Value)], key: &str) -> Result<u64, CowrieError> {
    match map_get(entries, key) {
        Some(Value::Uint(u)) => Ok(*u),
        Some(Value::Int(i)) if *i >= 0 => Ok(*i as u64),
        _ => Err(CowrieError::InvalidContract),
    }
}

fn opt_u64(entries: &[(String, Value)], key: &str) -> Result<Option<u64>, CowrieError> {
    match map_get(entries, key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Uint(u)) => Ok(Some(*u)),
        Some(Value::Int(i)) if *i >= 0 => Ok(Some(*i as u64)),
        _ => Err(CowrieError::InvalidContract),
    }
}

fn parse_action_name(s: &str) -> Result<ToolAction, CowrieError> {
    match s {
        "shell_exec" => Ok(ToolAction::ShellExec),
        "cred_read" => Ok(ToolAction::CredRead),
        "fs_write" => Ok(ToolAction::FsWrite),
        "net_exfil" => Ok(ToolAction::NetExfil),
        _ => Err(CowrieError::InvalidContract),
    }
}

fn map_without_key(entries: &[(String, Value)], drop_key: &str) -> Value {
    let filtered: Vec<(String, Value)> = entries
        .iter()
        .filter(|(k, _)| k != drop_key)
        .cloned()
        .collect();
    Value::Map(filtered)
}

/// Compute the canonical signing message for a `TrustBundle` (map with `"root_sig"` excluded).
pub fn trust_bundle_signing_msg(trust_bundle_without_sig: &Value) -> Result<Vec<u8>, CowrieError> {
    let frame = encode_frame(trust_bundle_without_sig, AUTH_SYS_POLICY, EPI_OBSERVED)?;
    let digest = sha256(&frame);
    let mut msg = Vec::with_capacity(TRUST_BUNDLE_SIGN_DOMAIN.len() + 32);
    msg.extend_from_slice(TRUST_BUNDLE_SIGN_DOMAIN);
    msg.extend_from_slice(&digest);
    Ok(msg)
}

/// Sign a `TrustBundle` canonical map (excluding `"root_sig"`) using the tenant root Ed25519 seed.
pub fn sign_trust_bundle_value(
    root_seed: &[u8; 32],
    trust_bundle_without_sig: &Value,
) -> Result<[u8; 64], CowrieError> {
    let msg = trust_bundle_signing_msg(trust_bundle_without_sig)?;
    Ok(ed25519_sign(root_seed, &msg))
}

/// Compute the ordered content digest over frames `0..content_cids.len()`.
pub fn compute_evidence_content_digest(content_cids: &[[u8; 34]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(EVIDENCE_CONTENT_DOMAIN);
    for cid in content_cids {
        h.update(cid);
    }
    h.finalize()
}

/// Compute the signing preimage for an `EvidenceSeal` (map with `"sig"` excluded).
pub fn evidence_seal_signing_msg(
    content_digest: &[u8; 32],
    seal_without_sig: &Value,
) -> Result<Vec<u8>, CowrieError> {
    let frame = encode_frame(seal_without_sig, AUTH_SYS_POLICY, EPI_OBSERVED)?;
    let seal_hash = sha256(&frame);
    let mut msg = Vec::with_capacity(EVIDENCE_SEAL_DOMAIN.len() + 64);
    msg.extend_from_slice(EVIDENCE_SEAL_DOMAIN);
    msg.extend_from_slice(content_digest);
    msg.extend_from_slice(&seal_hash);
    Ok(msg)
}

fn wal_genesis_v2(base_seq: u64) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"COWRIE_WAL_GENESIS_V2\0");
    h.update(&base_seq.to_le_bytes());
    h.finalize()
}

/// Pure in-memory strict `.cwwal` replay verifier (cross-platform, zero disk I/O).
pub fn verify_wal_bytes_strict(raw: &[u8]) -> Result<VerifiedWalSegment, CowrieError> {
    if raw.len() < WAL_HDR_BYTES {
        return Err(CowrieError::Truncated);
    }
    if &raw[0..4] != WAL_MAGIC {
        return Err(CowrieError::BadMagic);
    }
    let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let genesis_v1 = sha256(b"COWRIE_WAL_GENESIS_V1");
    let (mut prev_hash, base_seq) = match ver {
        1 => {
            if raw[8..32] != genesis_v1[0..24] {
                return Err(CowrieError::RootMismatch);
            }
            (genesis_v1, 0u64)
        }
        2 => {
            let bseq = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            let g2 = wal_genesis_v2(bseq);
            if raw[16..32] != g2[0..16] {
                return Err(CowrieError::RootMismatch);
            }
            (g2, bseq)
        }
        _ => return Err(CowrieError::UnsupportedVer),
    };

    let mut seq_exp = base_seq;
    let mut pos = WAL_HDR_BYTES;
    let mut record_count = 0usize;

    while pos < raw.len() {
        if pos + 52 > raw.len() {
            return Err(CowrieError::Truncated);
        }
        if &raw[pos..pos + 4] != WAL_REC_MAGIC || raw[pos + 5..pos + 8] != [0, 0, 0] {
            return Err(CowrieError::CorruptTrailer);
        }
        let kind = raw[pos + 4];
        let seq = u64::from_le_bytes(raw[pos + 8..pos + 16].try_into().unwrap());
        let plen = u32::from_le_bytes(raw[pos + 16..pos + 20].try_into().unwrap()) as usize;
        let rec_end = pos
            .checked_add(52)
            .and_then(|x| x.checked_add(plen))
            .and_then(|x| x.checked_add(32))
            .ok_or(CowrieError::Truncated)?;
        if rec_end > raw.len() {
            return Err(CowrieError::Truncated);
        }
        if seq != seq_exp || raw[pos + 20..pos + 52] != prev_hash {
            return Err(CowrieError::RootMismatch);
        }
        let mut h = Sha256::new();
        h.update(&raw[pos..pos + 52 + plen]);
        let got_hash = h.finalize();
        if got_hash != raw[pos + 52 + plen..rec_end] {
            return Err(CowrieError::RootMismatch);
        }
        let payload = &raw[pos + 52..pos + 52 + plen];
        match kind {
            WAL_KIND_FRAME => {
                let _ = verify_frame_zero_alloc(payload)?;
            }
            WAL_KIND_TOMBSTONE => {
                if payload.len() != 34 {
                    return Err(CowrieError::InvalidContract);
                }
            }
            _ => return Err(CowrieError::InvalidContract),
        }
        prev_hash = got_hash;
        seq_exp = seq_exp.checked_add(1).ok_or(CowrieError::AllocLimit)?;
        record_count += 1;
        pos = rec_end;
    }

    Ok(VerifiedWalSegment {
        base_seq,
        next_seq: seq_exp,
        head_hash: prev_hash,
        record_count,
    })
}

#[inline]
fn key_valid_at(ke: &TrustKeyEntry, ts: u64) -> bool {
    if ts < ke.valid_from {
        return false;
    }
    if ke.valid_until != 0 && ts > ke.valid_until {
        return false;
    }
    if ke.revoked_at != 0 && ts >= ke.revoked_at {
        return false;
    }
    // Fail closed when a key is explicitly marked "revoked" without a revocation timestamp (revoked_at == 0).
    if ke.state == "revoked" && ke.revoked_at == 0 {
        return false;
    }
    true
}

fn extract_shard_frames(shard: &[u8]) -> Result<Vec<&[u8]>, CowrieError> {
    let hdr = parse_shard_header(shard)?;
    let n = usize::try_from(hdr.frame_count).map_err(|_| CowrieError::AllocLimit)?;
    let mut foff = usize::try_from(hdr.footer_off).map_err(|_| CowrieError::AllocLimit)?;
    let mut frames = Vec::with_capacity(n);
    for _ in 0..n {
        if foff.checked_add(44).map_or(true, |end| end > shard.len()) {
            return Err(CowrieError::Truncated);
        }
        let off = usize::try_from(u64::from_le_bytes(shard[foff..foff + 8].try_into().unwrap()))
            .map_err(|_| CowrieError::AllocLimit)?;
        let len = usize::try_from(u32::from_le_bytes(shard[foff + 8..foff + 12].try_into().unwrap()))
            .map_err(|_| CowrieError::AllocLimit)?;
        let end = off.checked_add(len).ok_or(CowrieError::Truncated)?;
        if end > shard.len() {
            return Err(CowrieError::Truncated);
        }
        frames.push(&shard[off..end]);
        foff += 44;
    }
    Ok(frames)
}

/// Verify a portable `CWRF` `EvidenceBundle` completely offline against a pinned `tenant_root_pubkey`.
pub fn verify_evidence_bundle_offline(
    bundle_shard: &[u8],
    expected_root_pubkey: &[u8; 32],
    expected_merkle_root: Option<&[u8; 34]>,
) -> Result<EvidenceVerificationReport, CowrieError> {
    // 1. Verify outer CWRF 16 KB shard, zero-padding, canonical frames, and RFC 6962 Merkle root.
    let shard_report = verify_shard_and_localize(bundle_shard)?;
    if !shard_report.ok {
        return Err(CowrieError::RootMismatch);
    }
    if shard_report.header.tensor_count != 0 || shard_report.header.flags != 0 {
        return Err(CowrieError::InvalidContract);
    }
    if let Some(exp_root) = expected_merkle_root {
        if &shard_report.computed_root != exp_root {
            return Err(CowrieError::RootMismatch);
        }
    }

    let raw_frames = extract_shard_frames(bundle_shard)?;
    if raw_frames.len() < 3 {
        return Err(CowrieError::InvalidContract);
    }
    let mut decoded = Vec::with_capacity(raw_frames.len());
    let mut cids = Vec::with_capacity(raw_frames.len());
    for rf in &raw_frames {
        let df = decode_frame_strict(rf)?;
        if df.authority != AUTH_SYS_POLICY || df.epistemic != EPI_OBSERVED {
            return Err(CowrieError::InvalidContract);
        }
        decoded.push(df.value);
        cids.push(content_address(rf));
    }

    // 2. Parse Frame 0: manifest ("cowrie.evidence_bundle.v1")
    let manifest = map_entries(&decoded[0])?;
    if req_str(manifest, "schema")? != "cowrie.evidence_bundle.v1" {
        return Err(CowrieError::InvalidContract);
    }
    let bundle_id = req_str(manifest, "bundle_id")?.to_string();
    let tenant_id = req_str(manifest, "tenant_id")?.to_string();
    if bundle_id.is_empty() || tenant_id.is_empty() {
        return Err(CowrieError::InvalidContract);
    }
    let seg_count =
        usize::try_from(req_u64(manifest, "cwwal_segment_count")?).map_err(|_| CowrieError::AllocLimit)?;
    let approval_count =
        usize::try_from(req_u64(manifest, "approval_count")?).map_err(|_| CowrieError::AllocLimit)?;
    let anchor_min_next_seq = opt_u64(manifest, "anchor_min_next_seq")?;
    let anchor_head_hash = match map_get(manifest, "anchor_head_hash") {
        None | Some(Value::Null) => None,
        Some(Value::Str(s)) => Some(parse_hex_exact::<32>(s)?),
        _ => return Err(CowrieError::InvalidContract),
    };
    if let Some(tr_val) = map_get(manifest, "time_range") {
        if !matches!(tr_val, Value::Null) {
            let tr = map_entries(tr_val)?;
            let tr_start = req_u64(tr, "start")?;
            let tr_end = req_u64(tr, "end")?;
            if tr_start > tr_end {
                return Err(CowrieError::InvalidContract);
            }
        }
    }

    let expected_total_frames = 2usize
        .checked_add(seg_count)
        .and_then(|x| x.checked_add(approval_count))
        .and_then(|x| x.checked_add(1))
        .ok_or(CowrieError::AllocLimit)?;
    if raw_frames.len() != expected_total_frames {
        return Err(CowrieError::InvalidContract);
    }

    // 3. Parse & verify Frame 1: TrustBundle ("cowrie.trust_bundle.v1")
    let tb = map_entries(&decoded[1])?;
    if req_str(tb, "schema")? != "cowrie.trust_bundle.v1" {
        return Err(CowrieError::InvalidContract);
    }
    if req_str(tb, "tenant_id")? != tenant_id {
        return Err(CowrieError::InvalidContract);
    }
    let trust_bundle_epoch = req_u64(tb, "revocation_epoch")?;
    let tb_issued_at = opt_u64(tb, "issued_at")?;
    let tb_root_pk = parse_hex_exact::<32>(req_str(tb, "root_pubkey")?)?;
    if &tb_root_pk != expected_root_pubkey {
        return Err(CowrieError::AuthMacMismatch);
    }
    let tb_root_sig = parse_hex_exact::<64>(req_str(tb, "root_sig")?)?;
    let tb_without_sig = map_without_key(tb, "root_sig");
    let tb_msg = trust_bundle_signing_msg(&tb_without_sig)?;
    if !ed25519_verify_strict(expected_root_pubkey, &tb_msg, &tb_root_sig) {
        return Err(CowrieError::AuthMacMismatch);
    }

    let mut keys_by_kid: HashMap<String, TrustKeyEntry> = HashMap::new();
    let keys_arr = match map_get(tb, "keys") {
        Some(Value::Array(a)) => a,
        _ => return Err(CowrieError::InvalidContract),
    };
    for kv in keys_arr {
        let ke = map_entries(kv)?;
        let kid = req_str(ke, "kid")?.to_string();
        if kid.is_empty() {
            return Err(CowrieError::InvalidContract);
        }
        let pubkey = parse_hex_exact::<32>(req_str(ke, "pubkey")?)?;
        let state = req_str(ke, "state")?.to_string();
        if !matches!(
            state.as_str(),
            "active_sign" | "verify_only" | "historical_only" | "revoked"
        ) {
            return Err(CowrieError::InvalidContract);
        }
        let valid_from = req_u64(ke, "valid_from")?;
        let valid_until = opt_u64(ke, "valid_until")?.unwrap_or(0);
        if valid_until != 0 && valid_until < valid_from {
            return Err(CowrieError::InvalidContract);
        }
        let revoked_at = opt_u64(ke, "revoked_at")?.unwrap_or(0);
        if keys_by_kid.contains_key(&kid) {
            return Err(CowrieError::DuplicateKey);
        }
        keys_by_kid.insert(
            kid.clone(),
            TrustKeyEntry {
                kid,
                pubkey,
                state,
                valid_from,
                valid_until,
                revoked_at,
            },
        );
    }

    // 4. Verify Last Frame: EvidenceSeal ("cowrie.evidence_seal.v1")
    let seal_idx = raw_frames.len() - 1;
    let seal = map_entries(&decoded[seal_idx])?;
    if req_str(seal, "schema")? != "cowrie.evidence_seal.v1" {
        return Err(CowrieError::InvalidContract);
    }
    if req_str(seal, "bundle_id")? != bundle_id || req_str(seal, "tenant_id")? != tenant_id {
        return Err(CowrieError::InvalidContract);
    }
    let content_digest = compute_evidence_content_digest(&cids[..seal_idx]);
    let claimed_digest = parse_hex_exact::<32>(req_str(seal, "content_digest")?)?;
    if claimed_digest != content_digest {
        return Err(CowrieError::RootMismatch);
    }
    let seal_issued_at = req_u64(seal, "issued_at")?;
    if let Some(tbi) = tb_issued_at {
        if seal_issued_at < tbi {
            return Err(CowrieError::AuthMacMismatch);
        }
    }
    let signer_kid = req_str(seal, "signer_kid")?;
    let seal_sig = parse_hex_exact::<64>(req_str(seal, "sig")?)?;
    let seal_pk = if signer_kid == "root" {
        *expected_root_pubkey
    } else {
        let ke = keys_by_kid.get(signer_kid).ok_or(CowrieError::AuthMacMismatch)?;
        // Only an unrevoked `active_sign` key valid at `seal_issued_at` may seal an EvidenceBundle
        // (blocks revoked/historical/verify_only keys from forging bundles via backdated `issued_at`).
        if ke.state != "active_sign" || ke.revoked_at != 0 || !key_valid_at(ke, seal_issued_at) {
            return Err(CowrieError::AuthMacMismatch);
        }
        ke.pubkey
    };
    let seal_without_sig = map_without_key(seal, "sig");
    let seal_msg = evidence_seal_signing_msg(&content_digest, &seal_without_sig)?;
    if !ed25519_verify_strict(&seal_pk, &seal_msg, &seal_sig) {
        return Err(CowrieError::AuthMacMismatch);
    }

    // 5. Verify embedded .cwwal segments + per-node sequence continuity + optional rollback anchor
    let mut wal_records_verified = 0usize;
    let mut max_next_seq: Option<u64> = None;
    let mut last_head_hash: Option<[u8; 32]> = None;
    let mut head_hash_ambiguous = false;
    let mut node_last_state: HashMap<String, (u64, [u8; 32])> = HashMap::new();
    for idx in 2..(2 + seg_count) {
        let seg = map_entries(&decoded[idx])?;
        if req_str(seg, "schema")? != "cowrie.cwwal_segment.v1" {
            return Err(CowrieError::InvalidContract);
        }
        let node_id = match map_get(seg, "node_id") {
            None | Some(Value::Null) => String::new(),
            Some(Value::Str(s)) => s.clone(),
            _ => return Err(CowrieError::InvalidContract),
        };
        let claimed_base = req_u64(seg, "base_seq")?;
        let claimed_next = req_u64(seg, "next_seq")?;
        let claimed_head = parse_hex_exact::<32>(req_str(seg, "head_hash")?)?;
        let raw_wal = match map_get(seg, "raw_wal") {
            Some(Value::Bytes(b)) => b.as_slice(),
            _ => return Err(CowrieError::InvalidContract),
        };
        let verified = verify_wal_bytes_strict(raw_wal)?;
        if verified.base_seq != claimed_base
            || verified.next_seq != claimed_next
            || verified.head_hash != claimed_head
        {
            return Err(CowrieError::RootMismatch);
        }
        // Reject omitted/spliced sequence gaps or unchained 0-record CWAL v2 base_seq spoofing
        if verified.record_count == 0 && verified.base_seq > 0 {
            match node_last_state.get(&node_id) {
                Some(&(prev_next, prev_head))
                    if verified.base_seq == prev_next && verified.head_hash == prev_head => {}
                _ => return Err(CowrieError::RootMismatch),
            }
        } else if let Some(&(prev_next, prev_head)) = node_last_state.get(&node_id) {
            if verified.base_seq != prev_next {
                return Err(CowrieError::RootMismatch);
            }
            if verified.record_count == 0 && verified.head_hash != prev_head {
                return Err(CowrieError::RootMismatch);
            }
        }
        node_last_state.insert(node_id, (verified.next_seq, verified.head_hash));
        wal_records_verified += verified.record_count;
        // Never allow a 0-record segment with next_seq > 0 to advance max_next_seq or overwrite last_head_hash.
        if verified.record_count > 0 || verified.next_seq == 0 {
            match max_next_seq {
                None => {
                    max_next_seq = Some(verified.next_seq);
                    last_head_hash = Some(verified.head_hash);
                    head_hash_ambiguous = false;
                }
                Some(m) if verified.next_seq > m => {
                    max_next_seq = Some(verified.next_seq);
                    last_head_hash = Some(verified.head_hash);
                    head_hash_ambiguous = false;
                }
                Some(m) if verified.next_seq == m => {
                    if last_head_hash != Some(verified.head_hash) {
                        head_hash_ambiguous = true;
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(min_seq) = anchor_min_next_seq {
        if max_next_seq.unwrap_or(0) < min_seq || (min_seq > 0 && wal_records_verified == 0) {
            return Err(CowrieError::RootMismatch);
        }
    }
    if let Some(exp_head) = anchor_head_hash {
        if head_hash_ambiguous || last_head_hash != Some(exp_head) {
            return Err(CowrieError::RootMismatch);
        }
    }

    // 6. Verify every Approval & COWRIE_CAP_V2 signature against historical kid + args_hash
    let mut cap_v2_signatures_verified = 0usize;
    let mut max_token_issued_at: u64 = 0;
    let mut seen_nonces: HashSet<([u8; 16], String, String)> = HashSet::new();
    for idx in (2 + seg_count)..(2 + seg_count + approval_count) {
        let appr = map_entries(&decoded[idx])?;
        if req_str(appr, "schema")? != "cowrie.approval.v1" {
            return Err(CowrieError::InvalidContract);
        }
        let decision = req_str(appr, "decision")?;
        if !matches!(decision, "allow" | "deny" | "break_glass") {
            return Err(CowrieError::InvalidContract);
        }
        if decision == "deny" {
            continue;
        }
        let kid = req_str(appr, "kid")?;
        let ke = keys_by_kid.get(kid).ok_or(CowrieError::AuthMacMismatch)?;
        let tok_val = map_get(appr, "token").ok_or(CowrieError::InvalidContract)?;
        let tok_map = map_entries(tok_val)?;
        if req_u64(tok_map, "version")? != 2 {
            return Err(CowrieError::AuthMacMismatch);
        }
        let cid_opt = match map_get(tok_map, "cid") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) if !s.is_empty() => Some(parse_hex_exact::<34>(s)?),
            _ => return Err(CowrieError::InvalidContract),
        };
        let root_opt = match map_get(tok_map, "session_taint_root") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) if !s.is_empty() => Some(parse_hex_exact::<32>(s)?),
            _ => return Err(CowrieError::InvalidContract),
        };
        let cid = match (cid_opt, root_opt) {
            (Some(c), None) => c,
            (None, Some(r)) => {
                let mut out = [0u8; 34];
                out[0..2].copy_from_slice(&TAINT_SET_CID_PREFIX);
                out[2..34].copy_from_slice(&r);
                out
            }
            (Some(c), Some(r)) => {
                if c[0..2] != TAINT_SET_CID_PREFIX || c[2..34] != r {
                    return Err(CowrieError::InvalidContract);
                }
                c
            }
            (None, None) => return Err(CowrieError::InvalidContract),
        };
        let action = parse_action_name(req_str(tok_map, "action")?)?;
        let tool = req_str(tok_map, "tool")?.to_string();
        let tok_args_hash = parse_hex_exact::<32>(req_str(tok_map, "args_hash")?)?;
        let destination = req_str(tok_map, "destination")?.to_string();
        let session_id = req_str(tok_map, "session_id")?.to_string();
        let issued_at = req_u64(tok_map, "issued_at")?;
        let expiry = req_u64(tok_map, "expiry")?;
        let nonce = parse_hex_exact::<16>(req_str(tok_map, "nonce")?)?;
        let sig = parse_hex_exact::<64>(req_str(tok_map, "sig")?)?;

        if issued_at > max_token_issued_at {
            max_token_issued_at = issued_at;
        }

        // Check historical key lifecycle at token.issued_at
        if !key_valid_at(ke, issued_at) {
            return Err(CowrieError::AuthMacMismatch);
        }

        // Verify args_hash binds exact logged canonical args (reject smuggled `_cowrie_*` keys)
        let args_val = map_get(appr, "args").ok_or(CowrieError::InvalidContract)?;
        if let Value::Map(arg_entries) = args_val {
            if arg_entries.iter().any(|(k, _)| k.starts_with("_cowrie_")) {
                return Err(CowrieError::InvalidContract);
            }
        }
        let computed_args_hash = canonical_args_hash_value(args_val)?;
        if computed_args_hash != tok_args_hash {
            return Err(CowrieError::AuthMacMismatch);
        }

        // Reject replayed capability nonces within the audited bundle
        if !seen_nonces.insert((nonce, destination.clone(), session_id.clone())) {
            return Err(CowrieError::AuthMacMismatch);
        }

        // Verify COWRIE_CAP_V2\0 Ed25519 signature at historical `issued_at` timestamp
        let cap = CapabilityTokenV2 {
            target_cid: cid,
            action,
            tool_name: tool.clone(),
            args_hash: tok_args_hash,
            destination: destination.clone(),
            session_id: session_id.clone(),
            issued_at_unix_secs: issued_at,
            expiry_unix_secs: expiry,
            nonce,
            signature: sig,
        };
        cap.verify(
            &ke.pubkey,
            &cid,
            action,
            &tool,
            &tok_args_hash,
            &destination,
            &session_id,
            issued_at,
            DEFAULT_MAX_CAP_TTL_SECS,
        )?;
        cap_v2_signatures_verified += 1;
    }

    if seal_issued_at < max_token_issued_at {
        return Err(CowrieError::AuthMacMismatch);
    }

    Ok(EvidenceVerificationReport {
        bundle_id,
        tenant_id,
        cwrf_merkle_root: shard_report.computed_root,
        trust_bundle_epoch,
        wal_segments_verified: seg_count,
        wal_records_verified,
        approvals_verified: approval_count,
        cap_v2_signatures_verified,
    })
}

impl EvidenceVerificationReport {
    pub fn to_json_string(&self) -> String {
        format!(
            "{{\"ok\":true,\"bundle_id\":{},\"tenant_id\":{},\"cwrf_merkle_root\":\"{}\",\"trust_bundle_epoch\":{},\"wal_segments_verified\":{},\"wal_records_verified\":{},\"approvals_verified\":{},\"cap_v2_signatures_verified\":{}}}",
            value_to_plain_json(&Value::Str(self.bundle_id.clone())),
            value_to_plain_json(&Value::Str(self.tenant_id.clone())),
            to_hex(&self.cwrf_merkle_root),
            self.trust_bundle_epoch,
            self.wal_segments_verified,
            self.wal_records_verified,
            self.approvals_verified,
            self.cap_v2_signatures_verified,
        )
    }
}
