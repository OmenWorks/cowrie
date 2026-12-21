//! 16 KB-aligned Shard Container (`CWRF`), RFC 6962 Merkle verification/localization
//! (committing to BOTH Plane A frames and Plane C tensor arenas), unified strided model
//! fingerprinting, atomic `O_CREAT|O_EXCL` `0600` `StatePage` save, optional HMAC-SHA256
//! authentication, and zero-copy `mmap` verified restore.

#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::{Mutex, OnceLock};

#[cfg(unix)]
use crate::canonical::decode_frame_strict;
use crate::canonical::{
    checked_tensor_min_bytes, verify_frame_with_tensor_hook_zero_alloc, Value,
};
#[cfg(unix)]
use crate::sha256::Sha256;
use crate::sha256::{
    ct_eq_32, hmac_sha256, merkle_leaf, sha256, sha256_parallel_merkle,
    shard_merkle_root_from_leaves, tensor_merkle_leaf, to_hex,
};
use crate::CowrieError;

pub const MAGIC_SHARD: &[u8; 4] = b"CWRF";
pub const SHARD_VERSION: u8 = 1;
pub const ALIGN_LOG2: u8 = 14;
pub const PAGE_ALIGN: usize = 16384; // 2^14 = 16 KB
pub const TENSOR_ENTRY_BYTES: usize = 48; // off(8) + len(8) + merkle_4m(32)
pub const STATEPAGE_FOOTER_BYTES: usize = TENSOR_ENTRY_BYTES + 34 + 8 + 4; // 94 bytes

pub const FLAG_STATEPAGE: u16 = 0x0001;
/// Legacy reserved flag bit (`0x0002`): parsed as known bit in `parse_shard_header` and
/// rejected fail-closed with `ERR_INVALID_CONTRACT` in `verify_shard_and_localize` / StatePage parsers.
pub const FLAG_RESERVED_LEGACY_BIT1: u16 = 0x0002;

/* StatePage KV quantization & SSM dtype constants (shared with cowrie.h) */
pub const KV_QUANT_FP16: u8 = 0;
pub const KV_QUANT_Q4_0: u8 = 1;
pub const KV_QUANT_Q8_0: u8 = 2;
pub const KV_QUANT_F32: u8 = 3;
pub const KV_QUANT_BF16: u8 = 10;
pub const KV_QUANT_U8: u8 = 11;
pub const KV_QUANT_FP8_E4M3: u8 = 12;
pub const KV_QUANT_FP8_E5M2: u8 = 13;
pub const KV_QUANT_OTHER: u8 = 14;

pub const SSM_DTYPE_FP16: u8 = 0;
pub const SSM_DTYPE_BF16: u8 = 1;
pub const SSM_DTYPE_FP32: u8 = 2;
pub const SSM_DTYPE_NONE_PURE_ATTN: u8 = 3;
pub const SSM_DTYPE_Q8_0_SPLIT: u8 = 4;
pub const SSM_DTYPE_HYBRID_Q8: u8 = 5;

/* CWSP v2 (layout_ver = 2) Tier-2 Minsky Hibernation geometry & taint flags */
pub const CWSP_GEOM_FOLD_GLOBAL_KV: u16 = 0x0001;
pub const CWSP_GEOM_SWA_RING: u16 = 0x0002;
pub const CWSP_GEOM_HAS_TAINT_ROOT: u16 = 0x0004;
pub const CWSP_GEOM_FLAGS_MASK: u16 =
    CWSP_GEOM_FOLD_GLOBAL_KV | CWSP_GEOM_SWA_RING | CWSP_GEOM_HAS_TAINT_ROOT;
pub const CWSP_PLANE_A_LEN_V1: u64 = 276;
pub const CWSP_PLANE_A_LEN_V2: u64 = 308;
pub const CWSP_LAYOUT_VER_V2: u16 = 2;

#[inline]
pub fn checked_align_16kb(n: usize) -> Result<usize, CowrieError> {
    n.checked_add(PAGE_ALIGN - 1)
        .map(|v| v & !(PAGE_ALIGN - 1))
        .ok_or(CowrieError::AllocLimit)
}

#[inline]
pub fn align_16kb(n: usize) -> usize {
    checked_align_16kb(n).expect("align_16kb overflow")
}

#[inline]
fn u64_to_usize(v: u64) -> Result<usize, CowrieError> {
    usize::try_from(v).map_err(|_| CowrieError::Truncated)
}

#[inline]
pub fn is_lower_hex_64(b: &[u8]) -> bool {
    b.len() == 64 && b.iter().all(|&c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// Decoded 64-byte Shard Header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardHeader {
    pub version: u8,
    pub align_log2: u8,
    pub flags: u16,
    pub frame_count: u32,
    pub tensor_count: u32,
    pub plane_a_off: u64,
    pub plane_a_len: u64,
    pub plane_c_off: u64,
    pub plane_c_len: u64,
    pub footer_off: u64,
}

/// Frame directory entry stored in Plane D (44 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameEntry {
    pub offset: u64,
    pub len: u32,
    pub leaf_sha256: [u8; 32],
}

/// Tensor directory entry stored in Plane D (48 bytes; all offsets strictly `% 16384 == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub offset: u64,
    pub len: u64,
    pub merkle_4m_sha256: [u8; 32],
}

/// Verification report returned by `verify_shard_and_localize`.
#[derive(Clone, Debug)]
pub struct ShardReport {
    pub ok: bool,
    pub header: ShardHeader,
    pub frames: Vec<FrameEntry>,
    pub tensors: Vec<TensorEntry>,
    pub stored_root: [u8; 34],
    pub computed_root: [u8; 34],
    pub bad_frames: Vec<usize>,
    pub bad_tensors: Vec<usize>,
}

/// Recursively verify that every `TAG_TENSOR_REF (0x0A)` inside a Plane A value references
/// a valid Plane C tensor slot whose byte length covers `checked_tensor_min_bytes(dtype, dims)`.
pub fn validate_value_tensor_refs(v: &Value, tensors: &[TensorEntry]) -> Result<(), CowrieError> {
    match v {
        Value::TensorRef { arena_idx, dtype, dims, .. } => {
            let idx = *arena_idx as usize;
            if idx >= tensors.len() {
                return Err(CowrieError::InvalidContract);
            }
            let min_bytes = checked_tensor_min_bytes(*dtype, dims)?;
            if min_bytes > tensors[idx].len {
                return Err(CowrieError::InvalidContract);
            }
            Ok(())
        }
        Value::Array(a) => {
            for x in a {
                validate_value_tensor_refs(x, tensors)?;
            }
            Ok(())
        }
        Value::Map(m) => {
            for (_, x) in m {
                validate_value_tensor_refs(x, tensors)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Build a sealed, strictly 16 KB-aligned `CWRF` shard committing to BOTH Plane A frames and Plane C tensors.
pub fn build_shard_16kb(frames: &[&[u8]], tensors: &[&[u8]], flags: u16) -> Vec<u8> {
    let mut plane_a = Vec::new();
    let mut frame_meta: Vec<(u64, u32, [u8; 32])> = Vec::with_capacity(frames.len());
    let mut frame_leaves: Vec<[u8; 32]> = Vec::with_capacity(frames.len());
    let mut cur: usize = 64;
    for f in frames {
        let leaf = merkle_leaf(f);
        frame_meta.push((cur as u64, f.len() as u32, leaf));
        frame_leaves.push(leaf);
        plane_a.extend_from_slice(f);
        cur += f.len();
    }

    let pad_a = (PAGE_ALIGN - (cur % PAGE_ALIGN)) % PAGE_ALIGN;
    let plane_c_off = cur + pad_a;

    let mut plane_c = Vec::new();
    let mut tensor_meta: Vec<(u64, u64, [u8; 32])> = Vec::with_capacity(tensors.len());
    let mut tensor_leaves: Vec<[u8; 32]> = Vec::with_capacity(tensors.len());
    let mut t_cur = plane_c_off;
    for tb in tensors {
        debug_assert_eq!(t_cur % PAGE_ALIGN, 0);
        let t_merkle = sha256_parallel_merkle(tb);
        let t_leaf = tensor_merkle_leaf(tb.len() as u64, &t_merkle);
        tensor_meta.push((t_cur as u64, tb.len() as u64, t_merkle));
        tensor_leaves.push(t_leaf);
        plane_c.extend_from_slice(tb);
        t_cur += tb.len();
        let tpad = (PAGE_ALIGN - (t_cur % PAGE_ALIGN)) % PAGE_ALIGN;
        if tpad > 0 {
            plane_c.resize(plane_c.len() + tpad, 0u8);
            t_cur += tpad;
        }
    }

    let footer_off = t_cur;
    let mroot = shard_merkle_root_from_leaves(&frame_leaves, &tensor_leaves);

    let mut footer = Vec::with_capacity(frames.len() * 44 + tensors.len() * TENSOR_ENTRY_BYTES + 46);
    for (off, flen, leaf) in &frame_meta {
        footer.extend_from_slice(&off.to_le_bytes());
        footer.extend_from_slice(&flen.to_le_bytes());
        footer.extend_from_slice(leaf);
    }
    for (toff, tlen, t_merkle) in &tensor_meta {
        footer.extend_from_slice(&toff.to_le_bytes());
        footer.extend_from_slice(&tlen.to_le_bytes());
        footer.extend_from_slice(t_merkle);
    }
    footer.extend_from_slice(&mroot);
    footer.extend_from_slice(&(footer_off as u64).to_le_bytes());
    footer.extend_from_slice(MAGIC_SHARD);

    let mut out = Vec::with_capacity(footer_off + footer.len());
    out.extend_from_slice(MAGIC_SHARD);
    out.push(SHARD_VERSION);
    out.push(ALIGN_LOG2);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    out.extend_from_slice(&64u64.to_le_bytes());
    out.extend_from_slice(&(plane_a.len() as u64).to_le_bytes());
    out.extend_from_slice(&(plane_c_off as u64).to_le_bytes());
    out.extend_from_slice(&(plane_c.len() as u64).to_le_bytes());
    out.extend_from_slice(&(footer_off as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    debug_assert_eq!(out.len(), 64);

    out.extend_from_slice(&plane_a);
    out.resize(out.len() + pad_a, 0u8);
    out.extend_from_slice(&plane_c);
    out.extend_from_slice(&footer);
    out
}

pub fn parse_shard_header(shard: &[u8]) -> Result<ShardHeader, CowrieError> {
    if shard.len() < 76 {
        return Err(CowrieError::Truncated);
    }
    if &shard[0..4] != MAGIC_SHARD {
        return Err(CowrieError::BadMagic);
    }
    let version = shard[4];
    let align_log2 = shard[5];
    let flags = u16::from_le_bytes(shard[6..8].try_into().unwrap());
    if version != SHARD_VERSION {
        return Err(CowrieError::UnsupportedVer);
    }
    if align_log2 != ALIGN_LOG2 || (flags & !(FLAG_STATEPAGE | FLAG_RESERVED_LEGACY_BIT1)) != 0 {
        return Err(CowrieError::NonCanonicalFlags);
    }
    let reserved = u64::from_le_bytes(shard[56..64].try_into().unwrap());
    if reserved != 0 {
        return Err(CowrieError::NonCanonicalFlags);
    }
    let frame_count = u32::from_le_bytes(shard[8..12].try_into().unwrap());
    let tensor_count = u32::from_le_bytes(shard[12..16].try_into().unwrap());
    let plane_a_off = u64::from_le_bytes(shard[16..24].try_into().unwrap());
    let plane_a_len = u64::from_le_bytes(shard[24..32].try_into().unwrap());
    let plane_c_off = u64::from_le_bytes(shard[32..40].try_into().unwrap());
    let plane_c_len = u64::from_le_bytes(shard[40..48].try_into().unwrap());
    let footer_off = u64::from_le_bytes(shard[48..56].try_into().unwrap());

    let trailer_foff = u64::from_le_bytes(shard[shard.len() - 12..shard.len() - 4].try_into().unwrap());
    if trailer_foff != footer_off || &shard[shard.len() - 4..] != MAGIC_SHARD {
        return Err(CowrieError::CorruptTrailer);
    }
    if plane_c_off % (PAGE_ALIGN as u64) != 0 {
        return Err(CowrieError::UnalignedArena);
    }
    Ok(ShardHeader {
        version,
        align_log2,
        flags,
        frame_count,
        tensor_count,
        plane_a_off,
        plane_a_len,
        plane_c_off,
        plane_c_len,
        footer_off,
    })
}

/// Strictly verify 16 KB alignment, `0x00` padding, EOF trailer, and RFC 6962 Merkle root
/// across BOTH Plane A frames and Plane C tensors, localizing exact corrupt frame/tensor indices.
pub fn verify_shard_and_localize(shard: &[u8]) -> Result<ShardReport, CowrieError> {
    let header = parse_shard_header(shard)?;
    if header.plane_a_off != 64 {
        return Err(CowrieError::InvalidContract);
    }
    let pa_off = u64_to_usize(header.plane_a_off)?;
    let pa_len = u64_to_usize(header.plane_a_len)?;
    let pa_end = pa_off.checked_add(pa_len).ok_or(CowrieError::Truncated)?;
    let pc_off = u64_to_usize(header.plane_c_off)?;
    if pa_end > pc_off || pc_off > shard.len() {
        return Err(CowrieError::Truncated);
    }
    if pc_off != checked_align_16kb(pa_end).map_err(|_| CowrieError::InvalidContract)? {
        return Err(CowrieError::InvalidContract);
    }
    if shard[pa_end..pc_off].iter().any(|&b| b != 0) {
        return Err(CowrieError::NonZeroPad);
    }
    if (header.flags & FLAG_RESERVED_LEGACY_BIT1) != 0 {
        return Err(CowrieError::InvalidContract);
    }
    if (header.flags & FLAG_STATEPAGE) != 0
        && (header.flags != FLAG_STATEPAGE
            || header.frame_count != 0
            || header.tensor_count != 1
            || (header.plane_a_len != CWSP_PLANE_A_LEN_V1
                && header.plane_a_len != CWSP_PLANE_A_LEN_V2)
            || pc_off != PAGE_ALIGN)
    {
        return Err(CowrieError::InvalidContract);
    }

    let footer_off_usize = u64_to_usize(header.footer_off)?;
    let mut pos = footer_off_usize;
    let frame_cnt = usize::try_from(header.frame_count).map_err(|_| CowrieError::AllocLimit)?;
    let tensor_cnt = usize::try_from(header.tensor_count).map_err(|_| CowrieError::AllocLimit)?;
    let need_footer = frame_cnt
        .checked_mul(44)
        .and_then(|x| x.checked_add(tensor_cnt.checked_mul(TENSOR_ENTRY_BYTES)?))
        .and_then(|x| x.checked_add(34 + 12))
        .ok_or(CowrieError::Truncated)?;
    if pos.checked_add(need_footer).map_or(true, |end| end != shard.len()) {
        return Err(CowrieError::Truncated);
    }

    let mut frames_entries = Vec::with_capacity(frame_cnt);
    let mut actual_frame_leaves = Vec::with_capacity(frame_cnt);
    let mut bad_frames = Vec::new();
    let mut expected_cur: usize = pa_off;

    for idx in 0..frame_cnt {
        let off = u64::from_le_bytes(shard[pos..pos + 8].try_into().unwrap());
        let flen = u32::from_le_bytes(shard[pos + 8..pos + 12].try_into().unwrap());
        let mut expected_leaf = [0u8; 32];
        expected_leaf.copy_from_slice(&shard[pos + 12..pos + 44]);
        pos += 44;

        let off_usize = u64_to_usize(off)?;
        let flen_usize = usize::try_from(flen).map_err(|_| CowrieError::Truncated)?;
        if off_usize != expected_cur {
            return Err(CowrieError::InvalidContract);
        }
        let end = off_usize.checked_add(flen_usize).ok_or(CowrieError::Truncated)?;
        if end > pa_end {
            return Err(CowrieError::Truncated);
        }
        expected_cur = end;
        let fb = &shard[off_usize..end];
        let actual_leaf = merkle_leaf(fb);
        if actual_leaf != expected_leaf {
            bad_frames.push(idx);
        }
        frames_entries.push(FrameEntry {
            offset: off,
            len: flen,
            leaf_sha256: expected_leaf,
        });
        actual_frame_leaves.push(actual_leaf);
    }
    if (header.flags & FLAG_STATEPAGE) == 0 && expected_cur != pa_end {
        return Err(CowrieError::InvalidContract);
    }

    let pc_len = u64_to_usize(header.plane_c_len)?;
    let pc_end = pc_off.checked_add(pc_len).ok_or(CowrieError::Truncated)?;
    if pc_end != footer_off_usize {
        return Err(CowrieError::Truncated);
    }

    let mut tensor_entries = Vec::with_capacity(tensor_cnt);
    let mut actual_tensor_leaves = Vec::with_capacity(tensor_cnt);
    let mut bad_tensors = Vec::new();
    let mut expected_t_cur: usize = pc_off;

    for t_idx in 0..tensor_cnt {
        let toff = u64::from_le_bytes(shard[pos..pos + 8].try_into().unwrap());
        let tlen = u64::from_le_bytes(shard[pos + 8..pos + 16].try_into().unwrap());
        let mut expected_merkle = [0u8; 32];
        expected_merkle.copy_from_slice(&shard[pos + 16..pos + 48]);
        pos += TENSOR_ENTRY_BYTES;

        if toff % (PAGE_ALIGN as u64) != 0 {
            return Err(CowrieError::UnalignedArena);
        }
        let toff_usize = u64_to_usize(toff)?;
        let tlen_usize = u64_to_usize(tlen)?;
        if toff_usize != expected_t_cur {
            return Err(CowrieError::InvalidContract);
        }
        let t_end = toff_usize.checked_add(tlen_usize).ok_or(CowrieError::Truncated)?;
        let t_pad_end = checked_align_16kb(t_end).map_err(|_| CowrieError::Truncated)?;
        if t_pad_end > pc_end {
            return Err(CowrieError::Truncated);
        }
        if shard[t_end..t_pad_end].iter().any(|&b| b != 0) {
            return Err(CowrieError::NonZeroPad);
        }
        expected_t_cur = t_pad_end;

        let actual_merkle = sha256_parallel_merkle(&shard[toff_usize..t_end]);
        if actual_merkle != expected_merkle {
            bad_tensors.push(t_idx);
        }
        actual_tensor_leaves.push(tensor_merkle_leaf(tlen, &actual_merkle));
        tensor_entries.push(TensorEntry {
            offset: toff,
            len: tlen,
            merkle_4m_sha256: expected_merkle,
        });
    }
    if expected_t_cur != pc_end {
        return Err(CowrieError::InvalidContract);
    }

    let mut stored_root = [0u8; 34];
    stored_root.copy_from_slice(&shard[pos..pos + 34]);
    let computed_root = shard_merkle_root_from_leaves(&actual_frame_leaves, &actual_tensor_leaves);
    let ok = (stored_root == computed_root) && bad_frames.is_empty() && bad_tensors.is_empty();

    // If FLAG_STATEPAGE is set, enforce structural Page-0 CWSP v1 (`plane_a_len=276`) /
    // v2 (`plane_a_len=308`, `layout_ver=2`) descriptor invariants (and HMAC when `COWRIE_HMAC_KEY`
    // is active in the environment), closing unauthenticated Page-0 tampering without breaking
    // unkeyed CWRF structural inspection on HMAC-signed files.
    if (header.flags & FLAG_STATEPAGE) != 0 {
        let is_v2 = header.plane_a_len == CWSP_PLANE_A_LEN_V2;
        let hmac_msg_end: usize = if is_v2 { 340 } else { 308 };
        let hdr_end: usize = if is_v2 { 372 } else { 340 };
        let hdr_snap = &shard[0..hdr_end];
        let hmac_flag = hdr_snap[75];
        if let Some(k) = env_hmac_key() {
            if hmac_flag != HMAC_FLAG_PRESENT {
                return Err(CowrieError::AuthMacMismatch);
            }
            let expected_mac = hmac_sha256(&k, &hdr_snap[0..hmac_msg_end]);
            let stored_mac: &[u8; 32] = hdr_snap[hmac_msg_end..hdr_end].try_into().unwrap();
            if !ct_eq_32(&expected_mac, stored_mac) {
                return Err(CowrieError::AuthMacMismatch);
            }
        } else if hmac_flag == 0 {
            if hdr_snap[hmac_msg_end..hdr_end].iter().any(|&b| b != 0) {
                return Err(CowrieError::NonZeroPad);
            }
        } else if hmac_flag != HMAC_FLAG_PRESENT {
            return Err(CowrieError::NonCanonicalFlags);
        }
        if &hdr_snap[64..68] != STATEPAGE_META_MAGIC {
            return Err(CowrieError::BadMagic);
        }
        let hash_mode = hdr_snap[74];
        if hash_mode > HASH_MODE_PARALLEL_MERKLE_4M {
            return Err(CowrieError::NonCanonicalFlags);
        }
        let layout_ver = u16::from_le_bytes(hdr_snap[304..306].try_into().unwrap());
        if is_v2 {
            if layout_ver != CWSP_LAYOUT_VER_V2 {
                return Err(CowrieError::InvalidContract);
            }
            let geom_flags = u16::from_le_bytes(hdr_snap[76..78].try_into().unwrap());
            if (geom_flags & !CWSP_GEOM_FLAGS_MASK) != 0 || hdr_snap[79] != 0 {
                return Err(CowrieError::NonCanonicalFlags);
            }
            if (geom_flags & CWSP_GEOM_HAS_TAINT_ROOT) == 0
                && hdr_snap[308..340].iter().any(|&b| b != 0)
            {
                return Err(CowrieError::NonZeroPad);
            }
        } else if hdr_snap[76..80].iter().any(|&b| b != 0)
            || hdr_snap[306..308].iter().any(|&b| b != 0)
        {
            return Err(CowrieError::NonCanonicalFlags);
        }
        let sp_off = u64::from_le_bytes(hdr_snap[80..88].try_into().unwrap());
        let sp_len = u64::from_le_bytes(hdr_snap[88..96].try_into().unwrap());
        if sp_off != PAGE_ALIGN as u64 || sp_off != tensor_entries[0].offset {
            return Err(CowrieError::UnalignedArena);
        }
        if sp_len != tensor_entries[0].len {
            return Err(CowrieError::CorruptTrailer);
        }
        if !is_lower_hex_64(&hdr_snap[96..160])
            || !is_lower_hex_64(&hdr_snap[160..224])
            || !is_lower_hex_64(&hdr_snap[224..288])
        {
            return Err(CowrieError::InvalidContract);
        }
        let state_sha = std::str::from_utf8(&hdr_snap[224..288]).unwrap();
        if hash_mode == HASH_MODE_PARALLEL_MERKLE_4M {
            if to_hex(&tensor_entries[0].merkle_4m_sha256) != state_sha {
                return Err(CowrieError::RootMismatch);
            }
        } else {
            let off_u = u64_to_usize(sp_off)?;
            let len_u = u64_to_usize(sp_len)?;
            let end_u = off_u.checked_add(len_u).ok_or(CowrieError::Truncated)?;
            if end_u > shard.len() {
                return Err(CowrieError::Truncated);
            }
            if to_hex(&sha256(&shard[off_u..end_u])) != state_sha {
                return Err(CowrieError::RootMismatch);
            }
        }
        let rt_slice = &hdr_snap[288..304];
        let rt_end = rt_slice.iter().position(|&b| b == 0).unwrap_or(16);
        if rt_slice[rt_end..].iter().any(|&b| b != 0)
            || rt_slice[..rt_end].iter().any(|&b| b < 0x20 || b >= 0x7F)
        {
            return Err(CowrieError::InvalidContract);
        }
    }

    // If Merkle seal is intact, enforce zero-allocation canonical frame verification AND TensorRef bounds!
    if ok && (header.flags & FLAG_STATEPAGE) == 0 {
        for fe in &frames_entries {
            let foff = u64_to_usize(fe.offset)?;
            let flen = usize::try_from(fe.len).map_err(|_| CowrieError::Truncated)?;
            let fb = &shard[foff..foff + flen];
            verify_frame_with_tensor_hook_zero_alloc(fb, |arena_idx, dtype, dims| {
                let idx = arena_idx as usize;
                if idx >= tensor_entries.len() {
                    return Err(CowrieError::InvalidContract);
                }
                let min_bytes = checked_tensor_min_bytes(dtype, dims)?;
                if min_bytes > tensor_entries[idx].len {
                    return Err(CowrieError::InvalidContract);
                }
                Ok(())
            })?;
        }
    }

    Ok(ShardReport {
        ok,
        header,
        frames: frames_entries,
        tensors: tensor_entries,
        stored_root,
        computed_root,
        bad_frames,
        bad_tensors,
    })
}

/// Compute a repack-stable 34-byte resolved content identifier for `frame_idx` inside a verified `CWRF` shard.
///
/// Unlike `content_address(frame_bytes)` (which identifies the Plane A frame descriptor alone),
/// `resolved_frame_cid` commits to BOTH the frame descriptor CID AND the exact byte length, dtype/shape contract,
/// and 4 MiB Merkle digest of every Plane C tensor referenced via `TAG_TENSOR_REF (0x0A)` in that frame.
/// Two shards with identical frame descriptors pointing to different tensor bytes produce distinct resolved CIDs,
/// while repacking the same frame + referenced tensors into a different shard preserves the resolved CID.
pub fn resolved_frame_cid(shard: &[u8], frame_idx: usize) -> Result<[u8; 34], CowrieError> {
    let rep = verify_shard_and_localize(shard)?;
    if !rep.ok {
        return Err(CowrieError::RootMismatch);
    }
    let fe = rep.frames.get(frame_idx).ok_or(CowrieError::InvalidContract)?;
    let foff = u64_to_usize(fe.offset)?;
    let flen = usize::try_from(fe.len).map_err(|_| CowrieError::Truncated)?;
    let fb = shard
        .get(foff..foff.checked_add(flen).ok_or(CowrieError::Truncated)?)
        .ok_or(CowrieError::Truncated)?;
    let frame_cid = crate::sha256::content_address(fb);

    let mut refs: Vec<(u32, u8, Vec<u64>)> = Vec::new();
    verify_frame_with_tensor_hook_zero_alloc(fb, |arena_idx, dtype, dims| {
        if (arena_idx as usize) >= rep.tensors.len() {
            return Err(CowrieError::InvalidContract);
        }
        refs.push((arena_idx, dtype, dims.to_vec()));
        Ok(())
    })?;

    let mut h = crate::sha256::Sha256::new();
    h.update(b"COWRIE_RESOLVED_FRAME_V1\0");
    h.update(&frame_cid);
    h.update(&(refs.len() as u64).to_le_bytes());
    for (arena_idx, dtype, dims) in &refs {
        let te = &rep.tensors[*arena_idx as usize];
        h.update(&arena_idx.to_le_bytes());
        h.update(&[*dtype, dims.len() as u8]);
        for &d in dims {
            h.update(&d.to_le_bytes());
        }
        h.update(&te.len.to_le_bytes());
        h.update(&te.merkle_4m_sha256);
    }
    let digest = h.finalize();
    let mut out = [0u8; 34];
    out[0] = 0x12;
    out[1] = 0x20;
    out[2..34].copy_from_slice(&digest);
    Ok(out)
}

// =========================================================================
// FAST STRIDED MODEL CACHE KEY + CACHED 100% FULL-FILE CRYPTOGRAPHIC SHA-256
// =========================================================================

/// Compute a fast **non-cryptographic strided cache key** (64 lowercase hex chars) for a model file:
/// - Files `<= 16 MiB`: hashes full file bytes under `"COWRIE_MODEL_FP_V1\0"`.
/// - Files `> 16 MiB` (multi-GB GGUF/Safetensors): hashes `file_size_le64` + 64 evenly strided
///   64 KiB windows (`4 MiB` total) spanning header, interior layers, and tail (`< 2 ms` on NVMe).
///
/// NOTE: Because files `> 16 MiB` are sampled rather than hashed in full, this is a fast local
/// cache key ONLY and does NOT provide full-file cryptographic collision/tamper resistance.
/// For cryptographic 100% full-file SHA-256 verification (e.g. Lifetime III adapter binding),
/// use [`fingerprint_model_file_full_cached`].
#[cfg(unix)]
pub fn fingerprint_model_file(path: &Path) -> Result<String, CowrieError> {
    const WINDOW: u64 = 65536;               // 64 KiB
    const STRIDES: u64 = 64;                 // 64 * 64 KiB = 4 MiB max read on multi-GB weights
    const FULL_HASH_MAX: u64 = 16 * 1024 * 1024; // 16 MiB full-file threshold

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_NOFOLLOW)
        .open(path)
        .map_err(|_| CowrieError::IoError)?;
    let meta = file.metadata().map_err(|_| CowrieError::IoError)?;
    if !meta.file_type().is_file() {
        return Err(CowrieError::InvalidContract);
    }
    let fsz = meta.len();

    let mut hasher = Sha256::new();
    hasher.update(b"COWRIE_MODEL_FP_V1\0");
    hasher.update(&fsz.to_le_bytes());

    if fsz <= FULL_HASH_MAX {
        let mut rem = fsz as usize;
        let mut off = 0u64;
        let mut buf = vec![0u8; (WINDOW as usize).min(rem.max(1))];
        while rem > 0 {
            let take = buf.len().min(rem);
            file.read_exact_at(&mut buf[..take], off).map_err(|_| CowrieError::IoError)?;
            hasher.update(&buf[..take]);
            off += take as u64;
            rem -= take;
        }
    } else {
        let mut buf = vec![0u8; WINDOW as usize];
        let span = fsz - WINDOW;
        for i in 0..STRIDES {
            let off = if i + 1 == STRIDES {
                span // exact tail 64 KiB
            } else {
                (((span as u128) * (i as u128)) / ((STRIDES - 1) as u128)) as u64
            };
            hasher.update(&off.to_le_bytes());
            file.read_exact_at(&mut buf, off).map_err(|_| CowrieError::IoError)?;
            hasher.update(&buf);
        }
    }

    Ok(to_hex(&hasher.finalize()))
}

#[cfg(unix)]
type FullModelShaKey = (u64, u64, u64, i64, i64);

#[cfg(unix)]
static FULL_MODEL_SHA_CACHE: OnceLock<Mutex<HashMap<FullModelShaKey, String>>> = OnceLock::new();

/// Compute the 100% full-file cryptographic SHA-256 hex digest of a model file (`O_NOFOLLOW`),
/// cached process-wide by `(dev, ino, size, mtime_sec, mtime_nsec)` so repeated verifications
/// of multi-GB weights on warm servers cost O(1) `fstat` instead of re-reading NVMe.
#[cfg(unix)]
pub fn fingerprint_model_file_full_cached(path: &Path) -> Result<String, CowrieError> {
    const CHUNK_BYTES: usize = 256 * 1024;
    const MAX_CACHE_ENTRIES: usize = 1024;

    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_NOFOLLOW)
        .open(path)
        .map_err(|_| CowrieError::IoError)?;
    let meta = file.metadata().map_err(|_| CowrieError::IoError)?;
    if !meta.file_type().is_file() {
        return Err(CowrieError::InvalidContract);
    }
    let key: FullModelShaKey = (
        meta.dev(),
        meta.ino(),
        meta.len(),
        meta.mtime(),
        meta.mtime_nsec(),
    );

    let cache = FULL_MODEL_SHA_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut total_read = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|_| CowrieError::IoError)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_read = total_read
            .checked_add(n as u64)
            .ok_or(CowrieError::AllocLimit)?;
    }

    let post_meta = file.metadata().map_err(|_| CowrieError::IoError)?;
    let post_key: FullModelShaKey = (
        post_meta.dev(),
        post_meta.ino(),
        post_meta.len(),
        post_meta.mtime(),
        post_meta.mtime_nsec(),
    );
    if total_read != key.2 || post_key != key {
        return Err(CowrieError::IoError);
    }

    let hex = to_hex(&hasher.finalize());
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_CACHE_ENTRIES {
            guard.clear();
        }
        guard.insert(key, hex.clone());
    }
    Ok(hex)
}

// =========================================================================
// 16 KB-ALIGNED HYBRID SSM+KV STATEPAGE SHARDS + ZERO-COPY MMAP
// =========================================================================

pub const STATEPAGE_META_MAGIC: &[u8; 4] = b"CWSP";
pub const HASH_MODE_FLAT_SHA256: u8 = 0;
pub const HASH_MODE_PARALLEL_MERKLE_4M: u8 = 1;
pub const HMAC_FLAG_PRESENT: u8 = 1;

#[cfg(unix)]
static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

fn env_hmac_key() -> Option<Vec<u8>> {
    match std::env::var("COWRIE_HMAC_KEY") {
        Ok(s) if !s.is_empty() => Some(s.into_bytes()),
        _ => None,
    }
}

/// Metadata stored in the first 16 KB page of a Cowrie `StatePage` shard (`flags = FLAG_STATEPAGE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatePageMeta {
    pub model_sha: String,     // strictly 64 lowercase ASCII hex chars (no NULs)
    pub doc_cid: String,       // strictly 64 lowercase ASCII hex chars (no NULs)
    pub state_sha: String,     // strictly 64 lowercase ASCII hex chars (no NULs)
    pub runtime_id: String,    // optional 0..=16 ASCII runtime tag (e.g. "llama.cpp", "eureka")
    pub layout_ver: u16,       // runtime state layout version (`2` = CWSP v2 Minsky Tier-2)
    pub hmac_present: bool,    // true when authenticated by HMAC-SHA256 (`COWRIE_HMAC_KEY`)
    pub ctx_tokens: u32,
    pub kv_quant: u8,          // 0=fp16, 1=q4_0, 2=q8_0, 3=f32, 10=bf16, 11=u8, 12=fp8_e4m3, 13=fp8_e5m2, 14=other
    pub ssm_dtype: u8,         // 0=fp16, 1=bf16, 2=fp32, 3=none_pure_attn, 4=q8_0_split, 5=hybrid_q8
    pub hash_mode: u8,         // 0 = flat SHA-256, 1 = parallel 4 MiB chunked RFC 6962 Merkle SHA-256
    pub state_offset: u64,     // strictly % 16384 == 0
    pub state_len: u64,
    // CWSP v2 (layout_ver == 2, plane_a_len == 308) geometry + session taint commitment (zeroed in v1):
    pub geom_flags: u16,
    pub kv_shared_layers: u8,
    pub swa_kv_cap_tokens: u32,
    pub has_taint_root: bool,
    pub taint_root: [u8; 32],
}

#[cfg(unix)]
fn unique_tmp_path(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("statepage.cowrie");
    let pid = std::process::id();
    let seq = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    parent.join(format!(".{}.{}.{}.{:08x}.tmp", fname, pid, seq, ts))
}

#[cfg(unix)]
fn create_unique_tmp_file(path: &Path) -> Result<(PathBuf, File), CowrieError> {
    for _ in 0..64 {
        let tmp_path = unique_tmp_path(path);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(CowrieError::IoError),
        }
    }
    Err(CowrieError::IoError)
}

/// Atomically save a hybrid SSM+KV `StatePage` into a strictly 16 KB-aligned `CWRF` shard on NVMe.
#[cfg(unix)]
pub fn save_statepage_atomic(
    path: &Path,
    model_sha: &str,
    doc_cid: &str,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_bytes: &[u8],
) -> Result<StatePageMeta, CowrieError> {
    save_statepage_atomic_ext(
        path,
        model_sha,
        doc_cid,
        "",
        0,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        state_bytes,
        None,
    )
}

#[cfg(unix)]
fn env_default_statepage_durable() -> bool {
    let fast_on = match std::env::var("COWRIE_FAST_WRITE_PATH") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    };
    if !fast_on {
        return true;
    }
    match std::env::var("COWRIE_STATEPAGE_DURABLE") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    }
}

/// Extended atomic `StatePage` save supporting `runtime_id`, `layout_ver`, `O_CREAT|O_EXCL` `0600`
/// temp-file isolation, parent directory `fsync`, and optional RFC 2104 `HMAC-SHA256` authentication.
/// Default durability is `true` (crash-safe `fsync` on file + parent dir) unless gated via
/// `COWRIE_FAST_WRITE_PATH=1` + `COWRIE_STATEPAGE_DURABLE=0` or explicit `save_statepage_atomic_ext_opts`.
#[cfg(unix)]
pub fn save_statepage_atomic_ext(
    path: &Path,
    model_sha: &str,
    doc_cid: &str,
    runtime_id: &str,
    layout_ver: u16,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_bytes: &[u8],
    explicit_hmac_key: Option<&[u8]>,
) -> Result<StatePageMeta, CowrieError> {
    save_statepage_atomic_ext_opts(
        path,
        model_sha,
        doc_cid,
        runtime_id,
        layout_ver,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        state_bytes,
        explicit_hmac_key,
        env_default_statepage_durable(),
    )
}

/// Extended atomic `StatePage` save with explicit `durable` policy:
///   - `durable = true`: `fsync` temp file + atomic `rename` + parent dir `fsync` (local btrfs/ext4 crash-safe).
///   - `durable = false`: atomic `O_EXCL 0600` temp file + SHA-NI Merkle + HMAC + atomic `rename` without `fsync`
///     (for RAM-bounded ephemeral container/overlayfs caches; never permitted on `.cwwal` audit logs).
#[cfg(unix)]
pub fn save_statepage_atomic_ext_opts(
    path: &Path,
    model_sha: &str,
    doc_cid: &str,
    runtime_id: &str,
    layout_ver: u16,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_bytes: &[u8],
    explicit_hmac_key: Option<&[u8]>,
    durable: bool,
) -> Result<StatePageMeta, CowrieError> {
    if !is_lower_hex_64(model_sha.as_bytes()) || !is_lower_hex_64(doc_cid.as_bytes()) {
        return Err(CowrieError::InvalidContract);
    }
    if runtime_id.len() > 16 || runtime_id.as_bytes().iter().any(|&b| b < 0x20 || b >= 0x7F) {
        return Err(CowrieError::InvalidContract);
    }

    let hash_mode = HASH_MODE_PARALLEL_MERKLE_4M;
    let state_merkle_32 = sha256_parallel_merkle(state_bytes);
    let state_sha = to_hex(&state_merkle_32);
    let state_len = state_bytes.len() as u64;
    let state_offset: u64 = PAGE_ALIGN as u64;
    let padded_state_len = checked_align_16kb(state_bytes.len())?;
    let footer_off = state_offset
        .checked_add(padded_state_len as u64)
        .ok_or(CowrieError::AllocLimit)?;

    let env_key = if explicit_hmac_key.is_none() { env_hmac_key() } else { None };
    let active_hmac_key: Option<&[u8]> = explicit_hmac_key.or(env_key.as_deref());
    let hmac_present = active_hmac_key.is_some();

    let mut page0 = vec![0u8; PAGE_ALIGN];
    // 64B CWRF shard header
    page0[0..4].copy_from_slice(MAGIC_SHARD);
    page0[4] = SHARD_VERSION;
    page0[5] = ALIGN_LOG2;
    page0[6..8].copy_from_slice(&FLAG_STATEPAGE.to_le_bytes());
    page0[8..12].copy_from_slice(&0u32.to_le_bytes()); // frame_count = 0
    page0[12..16].copy_from_slice(&1u32.to_le_bytes()); // tensor_count = 1 (the state slab)
    page0[16..24].copy_from_slice(&64u64.to_le_bytes());
    page0[24..32].copy_from_slice(&276u64.to_le_bytes()); // [64..340) StatePage descriptor + HMAC
    page0[32..40].copy_from_slice(&state_offset.to_le_bytes());
    page0[40..48].copy_from_slice(&(padded_state_len as u64).to_le_bytes());
    page0[48..56].copy_from_slice(&footer_off.to_le_bytes());
    page0[56..64].copy_from_slice(&0u64.to_le_bytes());

    // StatePage metadata block at [64..340)
    page0[64..68].copy_from_slice(STATEPAGE_META_MAGIC);
    page0[68..72].copy_from_slice(&ctx_tokens.to_le_bytes());
    page0[72] = kv_quant;
    page0[73] = ssm_dtype;
    page0[74] = hash_mode;
    page0[75] = if hmac_present { HMAC_FLAG_PRESENT } else { 0 };
    page0[76..80].copy_from_slice(&[0u8; 4]);
    page0[80..88].copy_from_slice(&state_offset.to_le_bytes());
    page0[88..96].copy_from_slice(&state_len.to_le_bytes());
    page0[96..160].copy_from_slice(model_sha.as_bytes());
    page0[160..224].copy_from_slice(doc_cid.as_bytes());
    page0[224..288].copy_from_slice(state_sha.as_bytes());
    page0[288..288 + runtime_id.len()].copy_from_slice(runtime_id.as_bytes());
    page0[304..306].copy_from_slice(&layout_ver.to_le_bytes());
    page0[306..308].copy_from_slice(&[0u8; 2]);

    if let Some(k) = active_hmac_key {
        let mac = hmac_sha256(k, &page0[0..308]);
        page0[308..340].copy_from_slice(&mac);
    }
    // bytes [340..16384) strictly zero

    // Full CWRF Plane D footer committing to the Plane C state slab:
    // 1 TensorEntry (48B) + shard Merkle root (34B) + footer_off (8B) + "CWRF" (4B) = 94B
    let t_leaf = tensor_merkle_leaf(state_len, &state_merkle_32);
    let mroot = shard_merkle_root_from_leaves(&[], &[t_leaf]);
    let mut footer = Vec::with_capacity(STATEPAGE_FOOTER_BYTES);
    footer.extend_from_slice(&state_offset.to_le_bytes());
    footer.extend_from_slice(&state_len.to_le_bytes());
    footer.extend_from_slice(&state_merkle_32);
    footer.extend_from_slice(&mroot);
    footer.extend_from_slice(&footer_off.to_le_bytes());
    footer.extend_from_slice(MAGIC_SHARD);

    let (tmp_path, mut f) = create_unique_tmp_file(path)?;
    let write_res = (|| -> Result<(), CowrieError> {
        f.write_all(&page0).map_err(|_| CowrieError::IoError)?;
        f.write_all(state_bytes).map_err(|_| CowrieError::IoError)?;
        let pad_tail = padded_state_len - state_bytes.len();
        if pad_tail > 0 {
            let zeros = vec![0u8; pad_tail];
            f.write_all(&zeros).map_err(|_| CowrieError::IoError)?;
        }
        f.write_all(&footer).map_err(|_| CowrieError::IoError)?;
        if durable {
            f.sync_all().map_err(|_| CowrieError::IoError)?;
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(_) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CowrieError::IoError);
    }

    // Best-effort parent directory fsync so atomic rename is crash-durable on ext4/xfs/btrfs.
    if durable {
        if let Some(parent) = path.parent() {
            let p = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
            if let Ok(df) = File::open(p) {
                let _ = df.sync_all();
            }
        }
    }

    Ok(StatePageMeta {
        model_sha: model_sha.to_string(),
        doc_cid: doc_cid.to_string(),
        state_sha,
        runtime_id: runtime_id.to_string(),
        layout_ver,
        hmac_present,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        hash_mode,
        state_offset,
        state_len,
        geom_flags: 0,
        kv_shared_layers: 0,
        swa_kv_cap_tokens: 0,
        has_taint_root: false,
        taint_root: [0u8; 32],
    })
}

/// Atomically save a Lifetime I Tier-2 Minsky Hibernation `CWSP v2` (`layout_ver = 2`,
/// `plane_a_len = 308`) StatePage committing to KV geometry (`geom_flags`, `kv_shared_layers`,
/// `swa_kv_cap_tokens` in 64-token units), optional 32-byte `taint_root` (`[308..340)`),
/// optional RFC 2104 `HMAC-SHA256(key, page0[0..340])` at `[340..372)`, and 4 MiB Merkle Plane C.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub fn save_statepage_v2_atomic(
    path: &Path,
    model_sha: &str,
    doc_cid: &str,
    runtime_id: &str,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    geom_flags: u16,
    kv_shared_layers: u8,
    swa_kv_cap_tokens: u32,
    taint_root: Option<[u8; 32]>,
    state_bytes: &[u8],
    explicit_hmac_key: Option<&[u8]>,
    durable: bool,
) -> Result<StatePageMeta, CowrieError> {
    if !is_lower_hex_64(model_sha.as_bytes()) || !is_lower_hex_64(doc_cid.as_bytes()) {
        return Err(CowrieError::InvalidContract);
    }
    if runtime_id.len() > 16 || runtime_id.as_bytes().iter().any(|&b| !(0x20..0x7F).contains(&b)) {
        return Err(CowrieError::InvalidContract);
    }
    if (geom_flags & !CWSP_GEOM_FLAGS_MASK) != 0 {
        return Err(CowrieError::NonCanonicalFlags);
    }
    if !swa_kv_cap_tokens.is_multiple_of(64) {
        return Err(CowrieError::InvalidContract);
    }
    let swa_units = u16::try_from(swa_kv_cap_tokens / 64).map_err(|_| CowrieError::InvalidContract)?;
    if (geom_flags & CWSP_GEOM_HAS_TAINT_ROOT) != 0 && taint_root.is_none() {
        return Err(CowrieError::InvalidContract);
    }
    let eff_geom_flags = if taint_root.is_some() {
        geom_flags | CWSP_GEOM_HAS_TAINT_ROOT
    } else {
        geom_flags
    };
    let has_taint_root = (eff_geom_flags & CWSP_GEOM_HAS_TAINT_ROOT) != 0;
    let taint_root_bytes = taint_root.unwrap_or([0u8; 32]);

    let hash_mode = HASH_MODE_PARALLEL_MERKLE_4M;
    let state_merkle_32 = sha256_parallel_merkle(state_bytes);
    let state_sha = to_hex(&state_merkle_32);
    let state_len = state_bytes.len() as u64;
    let state_offset: u64 = PAGE_ALIGN as u64;
    let padded_state_len = checked_align_16kb(state_bytes.len())?;
    let footer_off = state_offset
        .checked_add(padded_state_len as u64)
        .ok_or(CowrieError::AllocLimit)?;

    let env_key = if explicit_hmac_key.is_none() { env_hmac_key() } else { None };
    let active_hmac_key: Option<&[u8]> = explicit_hmac_key.or(env_key.as_deref());
    let hmac_present = active_hmac_key.is_some();

    let mut page0 = vec![0u8; PAGE_ALIGN];
    // 64B CWRF shard header
    page0[0..4].copy_from_slice(MAGIC_SHARD);
    page0[4] = SHARD_VERSION;
    page0[5] = ALIGN_LOG2;
    page0[6..8].copy_from_slice(&FLAG_STATEPAGE.to_le_bytes());
    page0[8..12].copy_from_slice(&0u32.to_le_bytes());
    page0[12..16].copy_from_slice(&1u32.to_le_bytes());
    page0[16..24].copy_from_slice(&64u64.to_le_bytes());
    page0[24..32].copy_from_slice(&CWSP_PLANE_A_LEN_V2.to_le_bytes()); // 308: [64..372)
    page0[32..40].copy_from_slice(&state_offset.to_le_bytes());
    page0[40..48].copy_from_slice(&(padded_state_len as u64).to_le_bytes());
    page0[48..56].copy_from_slice(&footer_off.to_le_bytes());
    page0[56..64].copy_from_slice(&0u64.to_le_bytes());

    // CWSP v2 metadata block at [64..372)
    page0[64..68].copy_from_slice(STATEPAGE_META_MAGIC);
    page0[68..72].copy_from_slice(&ctx_tokens.to_le_bytes());
    page0[72] = kv_quant;
    page0[73] = ssm_dtype;
    page0[74] = hash_mode;
    page0[75] = if hmac_present { HMAC_FLAG_PRESENT } else { 0 };
    page0[76..78].copy_from_slice(&eff_geom_flags.to_le_bytes());
    page0[78] = kv_shared_layers;
    page0[79] = 0;
    page0[80..88].copy_from_slice(&state_offset.to_le_bytes());
    page0[88..96].copy_from_slice(&state_len.to_le_bytes());
    page0[96..160].copy_from_slice(model_sha.as_bytes());
    page0[160..224].copy_from_slice(doc_cid.as_bytes());
    page0[224..288].copy_from_slice(state_sha.as_bytes());
    page0[288..288 + runtime_id.len()].copy_from_slice(runtime_id.as_bytes());
    page0[304..306].copy_from_slice(&CWSP_LAYOUT_VER_V2.to_le_bytes());
    page0[306..308].copy_from_slice(&swa_units.to_le_bytes());
    page0[308..340].copy_from_slice(&taint_root_bytes);

    if let Some(k) = active_hmac_key {
        let mac = hmac_sha256(k, &page0[0..340]);
        page0[340..372].copy_from_slice(&mac);
    }
    // bytes [372..16384) strictly zero

    let t_leaf = tensor_merkle_leaf(state_len, &state_merkle_32);
    let mroot = shard_merkle_root_from_leaves(&[], &[t_leaf]);
    let mut footer = Vec::with_capacity(STATEPAGE_FOOTER_BYTES);
    footer.extend_from_slice(&state_offset.to_le_bytes());
    footer.extend_from_slice(&state_len.to_le_bytes());
    footer.extend_from_slice(&state_merkle_32);
    footer.extend_from_slice(&mroot);
    footer.extend_from_slice(&footer_off.to_le_bytes());
    footer.extend_from_slice(MAGIC_SHARD);

    let (tmp_path, mut f) = create_unique_tmp_file(path)?;
    let write_res = (|| -> Result<(), CowrieError> {
        f.write_all(&page0).map_err(|_| CowrieError::IoError)?;
        f.write_all(state_bytes).map_err(|_| CowrieError::IoError)?;
        let pad_tail = padded_state_len - state_bytes.len();
        if pad_tail > 0 {
            let zeros = vec![0u8; pad_tail];
            f.write_all(&zeros).map_err(|_| CowrieError::IoError)?;
        }
        f.write_all(&footer).map_err(|_| CowrieError::IoError)?;
        if durable {
            f.sync_all().map_err(|_| CowrieError::IoError)?;
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err(CowrieError::IoError);
    }

    if durable {
        if let Some(parent) = path.parent() {
            let p = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
            if let Ok(df) = File::open(p) {
                let _ = df.sync_all();
            }
        }
    }

    Ok(StatePageMeta {
        model_sha: model_sha.to_string(),
        doc_cid: doc_cid.to_string(),
        state_sha,
        runtime_id: runtime_id.to_string(),
        layout_ver: CWSP_LAYOUT_VER_V2,
        hmac_present,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        hash_mode,
        state_offset,
        state_len,
        geom_flags: eff_geom_flags,
        kv_shared_layers,
        swa_kv_cap_tokens,
        has_taint_root,
        taint_root: taint_root_bytes,
    })
}

pub fn parse_statepage_meta(buf: &[u8]) -> Result<StatePageMeta, CowrieError> {
    parse_statepage_meta_with_hmac(buf, None)
}

/// Shared Page-0 + 94B EOF footer strict parser supporting both CWSP v1 (`plane_a_len = 276`)
/// and CWSP v2 (`plane_a_len = 308`, `layout_ver = 2`). Snapshots `[0..372)` onto the stack
/// before checking HMAC-SHA256 first (`[FORMAL-F13]`), eliminating double-fetch TOCTOU on `mmap`.
fn parse_statepage_page0_and_footer_strict(
    page0: &[u8],
    footer: &[u8],
    total_len: usize,
    explicit_hmac_key: Option<&[u8]>,
) -> Result<(StatePageMeta, usize, usize), CowrieError> {
    if page0.len() != PAGE_ALIGN || footer.len() != STATEPAGE_FOOTER_BYTES {
        return Err(CowrieError::Truncated);
    }
    let mut hdr_snap = [0u8; 372];
    hdr_snap.copy_from_slice(&page0[0..372]);

    let env_key = if explicit_hmac_key.is_none() { env_hmac_key() } else { None };
    let active_key: Option<&[u8]> = explicit_hmac_key.or(env_key.as_deref());

    let plane_a_len_raw = u64::from_le_bytes(hdr_snap[24..32].try_into().unwrap());
    let hmac_flag = hdr_snap[75];
    let is_v2 = match plane_a_len_raw {
        CWSP_PLANE_A_LEN_V1 => false,
        CWSP_PLANE_A_LEN_V2 => true,
        _ => {
            if active_key.is_some() || hmac_flag == HMAC_FLAG_PRESENT {
                return Err(CowrieError::AuthMacMismatch);
            }
            return Err(CowrieError::InvalidContract);
        }
    };
    let hmac_msg_end: usize = if is_v2 { 340 } else { 308 };
    let hdr_end: usize = if is_v2 { 372 } else { 340 };

    // [FORMAL-F13] Verify HMAC-SHA256 STRICTLY FIRST (even before checking `hmac_flag > 1` or
    // semantic header fields) whenever an HMAC key is active or `hmac_flag == 1`.
    let hmac_present = match (active_key, hmac_flag) {
        (Some(k), HMAC_FLAG_PRESENT) => {
            let expected_mac = hmac_sha256(k, &hdr_snap[0..hmac_msg_end]);
            let stored_mac: &[u8; 32] = hdr_snap[hmac_msg_end..hdr_end].try_into().unwrap();
            if !ct_eq_32(&expected_mac, stored_mac) {
                return Err(CowrieError::AuthMacMismatch);
            }
            true
        }
        (Some(_), _) | (None, HMAC_FLAG_PRESENT) => {
            return Err(CowrieError::AuthMacMismatch);
        }
        (None, 0) => {
            if hdr_snap[hmac_msg_end..hdr_end].iter().any(|&b| b != 0) {
                return Err(CowrieError::NonZeroPad);
            }
            false
        }
        (None, _) => {
            return Err(CowrieError::NonCanonicalFlags);
        }
    };

    // Parse 64-byte CWRF shard header from the verified stack snapshot + EOF trailer.
    let mut hdr_and_trailer = [0u8; 76];
    hdr_and_trailer[0..64].copy_from_slice(&hdr_snap[0..64]);
    hdr_and_trailer[64..76].copy_from_slice(&footer[STATEPAGE_FOOTER_BYTES - 12..]);
    let hdr = parse_shard_header(&hdr_and_trailer)?;
    let exp_pa_len = if is_v2 { CWSP_PLANE_A_LEN_V2 } else { CWSP_PLANE_A_LEN_V1 };
    if hdr.flags != FLAG_STATEPAGE
        || hdr.frame_count != 0
        || hdr.tensor_count != 1
        || hdr.plane_a_off != 64
        || hdr.plane_a_len != exp_pa_len
    {
        return Err(CowrieError::InvalidContract);
    }
    if &hdr_snap[64..68] != STATEPAGE_META_MAGIC {
        return Err(CowrieError::BadMagic);
    }
    let ctx_tokens = u32::from_le_bytes(hdr_snap[68..72].try_into().unwrap());
    let kv_quant = hdr_snap[72];
    let ssm_dtype = hdr_snap[73];
    let hash_mode = hdr_snap[74];
    if hash_mode > HASH_MODE_PARALLEL_MERKLE_4M {
        return Err(CowrieError::NonCanonicalFlags);
    }

    let layout_ver = u16::from_le_bytes(hdr_snap[304..306].try_into().unwrap());
    let (geom_flags, kv_shared_layers, swa_kv_cap_tokens, has_taint_root, taint_root) = if is_v2 {
        if layout_ver != CWSP_LAYOUT_VER_V2 {
            return Err(CowrieError::InvalidContract);
        }
        let gf = u16::from_le_bytes(hdr_snap[76..78].try_into().unwrap());
        if (gf & !CWSP_GEOM_FLAGS_MASK) != 0 || hdr_snap[79] != 0 {
            return Err(CowrieError::NonCanonicalFlags);
        }
        let shared = hdr_snap[78];
        let swa_units = u16::from_le_bytes(hdr_snap[306..308].try_into().unwrap());
        let swa_cap = (swa_units as u32) * 64;
        let has_tr = (gf & CWSP_GEOM_HAS_TAINT_ROOT) != 0;
        let mut tr = [0u8; 32];
        tr.copy_from_slice(&hdr_snap[308..340]);
        if !has_tr && tr.iter().any(|&b| b != 0) {
            return Err(CowrieError::NonZeroPad);
        }
        (gf, shared, swa_cap, has_tr, tr)
    } else {
        if hdr_snap[76..80].iter().any(|&b| b != 0) || hdr_snap[306..308].iter().any(|&b| b != 0) {
            return Err(CowrieError::NonCanonicalFlags);
        }
        (0u16, 0u8, 0u32, false, [0u8; 32])
    };

    if page0[hdr_end..PAGE_ALIGN].iter().any(|&b| b != 0) {
        return Err(CowrieError::NonZeroPad);
    }

    let state_offset = u64::from_le_bytes(hdr_snap[80..88].try_into().unwrap());
    let state_len = u64::from_le_bytes(hdr_snap[88..96].try_into().unwrap());
    if state_offset != PAGE_ALIGN as u64 || state_offset != hdr.plane_c_off {
        return Err(CowrieError::UnalignedArena);
    }
    let state_off_usize = u64_to_usize(state_offset)?;
    let state_len_usize = u64_to_usize(state_len)?;
    let end = state_off_usize
        .checked_add(state_len_usize)
        .ok_or(CowrieError::Truncated)?;
    let pad_end = checked_align_16kb(end).map_err(|_| CowrieError::Truncated)?;
    if pad_end
        .checked_add(STATEPAGE_FOOTER_BYTES)
        .is_none_or(|tot| tot != total_len)
    {
        return Err(CowrieError::Truncated);
    }
    if hdr.plane_c_len != (pad_end - state_off_usize) as u64 || hdr.footer_off != pad_end as u64 {
        return Err(CowrieError::InvalidContract);
    }

    // Strict lowercase ASCII hex check: guarantees zero NUL bytes (eliminates FFI CString panic).
    if !is_lower_hex_64(&hdr_snap[96..160])
        || !is_lower_hex_64(&hdr_snap[160..224])
        || !is_lower_hex_64(&hdr_snap[224..288])
    {
        return Err(CowrieError::InvalidContract);
    }
    let model_sha = std::str::from_utf8(&hdr_snap[96..160]).unwrap().to_string();
    let doc_cid = std::str::from_utf8(&hdr_snap[160..224]).unwrap().to_string();
    let state_sha = std::str::from_utf8(&hdr_snap[224..288]).unwrap().to_string();

    let f_toff = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let f_tlen = u64::from_le_bytes(footer[8..16].try_into().unwrap());
    let f_merkle: [u8; 32] = footer[16..48].try_into().unwrap();
    let f_mroot: [u8; 34] = footer[48..82].try_into().unwrap();
    if f_toff != state_offset || f_tlen != state_len {
        return Err(CowrieError::CorruptTrailer);
    }
    if hash_mode == HASH_MODE_PARALLEL_MERKLE_4M && to_hex(&f_merkle) != state_sha {
        return Err(CowrieError::RootMismatch);
    }
    let exp_mroot = shard_merkle_root_from_leaves(&[], &[tensor_merkle_leaf(state_len, &f_merkle)]);
    if f_mroot != exp_mroot {
        return Err(CowrieError::RootMismatch);
    }

    let rt_slice = &hdr_snap[288..304];
    let rt_end = rt_slice.iter().position(|&b| b == 0).unwrap_or(16);
    if rt_slice[rt_end..].iter().any(|&b| b != 0)
        || rt_slice[..rt_end].iter().any(|&b| !(0x20..0x7F).contains(&b))
    {
        return Err(CowrieError::InvalidContract);
    }
    let runtime_id = std::str::from_utf8(&rt_slice[..rt_end]).unwrap().to_string();

    let meta = StatePageMeta {
        model_sha,
        doc_cid,
        state_sha,
        runtime_id,
        layout_ver,
        hmac_present,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        hash_mode,
        state_offset,
        state_len,
        geom_flags,
        kv_shared_layers,
        swa_kv_cap_tokens,
        has_taint_root,
        taint_root,
    };
    Ok((meta, end, pad_end))
}

pub fn parse_statepage_meta_with_hmac(
    buf: &[u8],
    explicit_hmac_key: Option<&[u8]>,
) -> Result<StatePageMeta, CowrieError> {
    if buf.len() < PAGE_ALIGN + STATEPAGE_FOOTER_BYTES {
        return Err(CowrieError::Truncated);
    }
    let footer = &buf[buf.len() - STATEPAGE_FOOTER_BYTES..];
    let (meta, end, pad_end) =
        parse_statepage_page0_and_footer_strict(&buf[0..PAGE_ALIGN], footer, buf.len(), explicit_hmac_key)?;
    if buf[end..pad_end].iter().any(|&b| b != 0) {
        return Err(CowrieError::NonZeroPad);
    }
    Ok(meta)
}

// Raw Unix libc bindings for zero-copy mmap + POSIX_FADV_DONTNEED (Linux) + geteuid + O_NOFOLLOW
#[cfg(unix)]
mod sys {
    extern "C" {
        pub fn mmap(
            addr: *mut std::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut std::ffi::c_void;
        pub fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
        #[cfg(target_os = "linux")]
        pub fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        pub fn geteuid() -> u32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;
    #[cfg(target_os = "linux")]
    pub const POSIX_FADV_DONTNEED: i32 = 4;
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    pub const O_NOFOLLOW: i32 = 0o100000;
    #[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
    pub const O_NOFOLLOW: i32 = 0o400000;
    #[cfg(target_os = "macos")]
    pub const O_NOFOLLOW: i32 = 0x0100;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub const O_NOFOLLOW: i32 = 0;
}

/// Verify an in-memory `StatePage` byte slice (`CWSP` + optional HMAC + 4 MiB Merkle payload).
/// Works identically on native platforms and `wasm32` (browser / WebGPU / Node.js).
/// Fail-closed: `verify_hash == false` is unconditionally rejected (`ERR_INVALID_CONTRACT`).
pub fn verify_statepage_bytes(
    buf: &[u8],
    explicit_hmac_key: Option<&[u8]>,
    verify_hash: bool,
) -> Result<StatePageMeta, CowrieError> {
    if !verify_hash {
        return Err(CowrieError::InvalidContract);
    }
    let meta = parse_statepage_meta_with_hmac(buf, explicit_hmac_key)?;
    let so = u64_to_usize(meta.state_offset)?;
    let sl = u64_to_usize(meta.state_len)?;
    let end = so.checked_add(sl).ok_or(CowrieError::Truncated)?;
    let st = &buf[so..end];
    let got_sha = if meta.hash_mode == HASH_MODE_PARALLEL_MERKLE_4M {
        to_hex(&sha256_parallel_merkle(st))
    } else {
        // [FORMAL-F13] Even in flat SHA-256 mode, verify Plane D footer `f_merkle` matches payload.
        let pad_end = checked_align_16kb(end).map_err(|_| CowrieError::Truncated)?;
        let f_merkle: &[u8; 32] = buf[pad_end + 16..pad_end + 48].try_into().unwrap();
        if sha256_parallel_merkle(st) != *f_merkle {
            return Err(CowrieError::StatePageHashMismatch);
        }
        to_hex(&sha256(st))
    };
    if got_sha != meta.state_sha {
        return Err(CowrieError::StatePageHashMismatch);
    }
    Ok(meta)
}

/// Zero-copy `mmap`-backed verified StatePage handle.
#[cfg(unix)]
pub struct MappedStatePage {
    ptr: *mut u8,
    map_len: usize,
    pub meta: StatePageMeta,
}

#[cfg(unix)]
unsafe impl Send for MappedStatePage {}
#[cfg(unix)]
unsafe impl Sync for MappedStatePage {}

#[cfg(unix)]
impl MappedStatePage {
    #[cfg(unix)]
    pub fn open_verified(
        path: &Path,
        expected_model_sha: Option<&str>,
        verify_hash: bool,
    ) -> Result<Self, CowrieError> {
        Self::open_verified_full(path, expected_model_sha, None, None, None, None, verify_hash)
    }

    #[cfg(unix)]
    pub fn open_verified_checked(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_kv_quant: Option<u8>,
        verify_hash: bool,
    ) -> Result<Self, CowrieError> {
        Self::open_verified_full(
            path,
            expected_model_sha,
            None,
            expected_kv_quant,
            None,
            None,
            verify_hash,
        )
    }

    /// Full security-hardened `StatePage` opener (delegates to `open_verified_strict` without `doc_cid` pin).
    #[cfg(unix)]
    pub fn open_verified_full(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_runtime_id: Option<&str>,
        expected_kv_quant: Option<u8>,
        expected_ssm_dtype: Option<u8>,
        explicit_hmac_key: Option<&[u8]>,
        verify_hash: bool,
    ) -> Result<Self, CowrieError> {
        Self::open_verified_strict(
            path,
            expected_model_sha,
            None,
            expected_runtime_id,
            expected_kv_quant,
            expected_ssm_dtype,
            explicit_hmac_key,
            verify_hash,
        )
    }

    /// Read-only inspection helper (Rust-internal, NOT exposed on C-ABI) that ALWAYS verifies
    /// full payload Merkle/SHA-256 and HMAC integrity without requiring caller-known pins beforehand.
    #[cfg(unix)]
    pub fn open_inspect_verified(path: &Path) -> Result<Self, CowrieError> {
        Self::open_verified_internal(path, None, None, None, None, None, None)
    }

    /// Strict security-hardened `StatePage` opener:
    /// 1. Fail-closed contract checks: rejects `verify_hash == false` and any empty pin string (`""`).
    /// 2. Opens with `O_NOFOLLOW` and validates `fstat(fd)`: regular file, owned by `geteuid()` or `root`, mode `& 0o022 == 0`.
    /// 3. Snapshots Page-0 header onto stack, verifies HMAC-SHA256 first, validates 16 KB alignment, `0x00` padding, and Plane D footer.
    /// 4. Enforces `model_sha`, `doc_cid` (prevents cross-tenant KV swap), `runtime_id`, `kv_quant`, `ssm_dtype`, and parallel 4 MiB Merkle integrity unconditionally.
    #[cfg(unix)]
    pub fn open_verified_strict(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_doc_cid: Option<&str>,
        expected_runtime_id: Option<&str>,
        expected_kv_quant: Option<u8>,
        expected_ssm_dtype: Option<u8>,
        explicit_hmac_key: Option<&[u8]>,
        verify_hash: bool,
    ) -> Result<Self, CowrieError> {
        if !verify_hash {
            return Err(CowrieError::InvalidContract);
        }
        if matches!(expected_model_sha, Some(""))
            || matches!(expected_doc_cid, Some(""))
            || matches!(expected_runtime_id, Some(""))
        {
            return Err(CowrieError::InvalidContract);
        }
        Self::open_verified_internal(
            path,
            expected_model_sha,
            expected_doc_cid,
            expected_runtime_id,
            expected_kv_quant,
            expected_ssm_dtype,
            explicit_hmac_key,
        )
    }

    #[cfg(unix)]
    fn open_verified_internal(
        path: &Path,
        expected_model_sha: Option<&str>,
        expected_doc_cid: Option<&str>,
        expected_runtime_id: Option<&str>,
        expected_kv_quant: Option<u8>,
        expected_ssm_dtype: Option<u8>,
        explicit_hmac_key: Option<&[u8]>,
    ) -> Result<Self, CowrieError> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(sys::O_NOFOLLOW)
            .open(path)
            .map_err(|_| CowrieError::IoError)?;
        let fmeta = file.metadata().map_err(|_| CowrieError::IoError)?;
        if !fmeta.file_type().is_file() {
            return Err(CowrieError::InvalidContract);
        }
        let euid = unsafe { sys::geteuid() };
        if fmeta.uid() != euid && fmeta.uid() != 0 {
            return Err(CowrieError::InvalidContract);
        }
        if (fmeta.mode() & 0o022) != 0 {
            return Err(CowrieError::InvalidContract);
        }

        let len = u64_to_usize(fmeta.len())?;
        if len < PAGE_ALIGN + STATEPAGE_FOOTER_BYTES {
            return Err(CowrieError::Truncated);
        }
        let raw = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == sys::MAP_FAILED {
            return Err(CowrieError::IoError);
        }
        let ptr = raw as *mut u8;
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };

        let meta = match parse_statepage_meta_with_hmac(slice, explicit_hmac_key) {
            Ok(m) => m,
            Err(e) => {
                unsafe { sys::munmap(raw, len) };
                return Err(e);
            }
        };

        if let Some(exp_model) = expected_model_sha {
            if meta.model_sha != exp_model {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::ModelMismatch);
            }
        }

        if let Some(exp_doc) = expected_doc_cid {
            if meta.doc_cid != exp_doc {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::InvalidContract);
            }
        }

        if let Some(exp_rt) = expected_runtime_id {
            if meta.runtime_id != exp_rt {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::RuntimeMismatch);
            }
        }

        if let Some(exp_kvq) = expected_kv_quant {
            if meta.kv_quant != exp_kvq {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::KvQuantMismatch);
            }
        }

        if let Some(exp_ssm) = expected_ssm_dtype {
            if meta.ssm_dtype != exp_ssm {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::SsmDtypeMismatch);
            }
        }

        // Integrity verification is ALWAYS enforced (cannot be bypassed in release builds).
        let so = u64_to_usize(meta.state_offset).map_err(|e| {
            unsafe { sys::munmap(raw, len) };
            e
        })?;
        let sl = u64_to_usize(meta.state_len).map_err(|e| {
            unsafe { sys::munmap(raw, len) };
            e
        })?;
        let st = &slice[so..so + sl];
        let got_sha = if meta.hash_mode == HASH_MODE_PARALLEL_MERKLE_4M {
            to_hex(&sha256_parallel_merkle(st))
        } else {
            let pad_end = checked_align_16kb(so + sl).map_err(|e| {
                unsafe { sys::munmap(raw, len) };
                e
            })?;
            let f_merkle: &[u8; 32] = slice[pad_end + 16..pad_end + 48].try_into().unwrap();
            if sha256_parallel_merkle(st) != *f_merkle {
                unsafe { sys::munmap(raw, len) };
                return Err(CowrieError::StatePageHashMismatch);
            }
            to_hex(&sha256(st))
        };
        if got_sha != meta.state_sha {
            unsafe { sys::munmap(raw, len) };
            return Err(CowrieError::StatePageHashMismatch);
        }

        Ok(Self {
            ptr,
            map_len: len,
            meta,
        })
    }

    /// Zero-copy 16 KB-aligned slice of live hybrid SSM+KV state bytes.
    #[inline]
    pub fn state_slice(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                self.ptr.add(self.meta.state_offset as usize),
                self.meta.state_len as usize,
            )
        }
    }

    #[inline]
    pub fn state_ptr(&self) -> *const u8 {
        unsafe { self.ptr.add(self.meta.state_offset as usize) }
    }
}

#[cfg(unix)]
impl Drop for MappedStatePage {
    fn drop(&mut self) {
        unsafe {
            sys::munmap(self.ptr as *mut std::ffi::c_void, self.map_len);
        }
    }
}

/// Read-only O(1) metadata + HMAC + pin probe for scheduler hit checks:
/// Reads ONLY Page 0 (`16 KB`) and the 94-byte Plane D EOF footer via `pread` (`O_NOFOLLOW`, owner/mode
/// verified), enforces HMAC-SHA256 first, validates alignment/length/footer framing and caller pins,
/// and NEVER mmaps the state slab or exposes a data pointer. Full payload Merkle verification remains
/// unconditionally mandatory on `MappedStatePage::open_verified_strict` before loading any tensor bytes.
#[cfg(unix)]
pub fn probe_statepage_header_strict(
    path: &Path,
    expected_model_sha: Option<&str>,
    expected_doc_cid: Option<&str>,
    expected_runtime_id: Option<&str>,
    expected_kv_quant: Option<u8>,
    expected_ssm_dtype: Option<u8>,
    explicit_hmac_key: Option<&[u8]>,
) -> Result<StatePageMeta, CowrieError> {
    if matches!(expected_model_sha, Some(""))
        || matches!(expected_doc_cid, Some(""))
        || matches!(expected_runtime_id, Some(""))
    {
        return Err(CowrieError::InvalidContract);
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_NOFOLLOW)
        .open(path)
        .map_err(|_| CowrieError::IoError)?;
    let fmeta = file.metadata().map_err(|_| CowrieError::IoError)?;
    if !fmeta.file_type().is_file() {
        return Err(CowrieError::InvalidContract);
    }
    let euid = unsafe { sys::geteuid() };
    if fmeta.uid() != euid && fmeta.uid() != 0 {
        return Err(CowrieError::InvalidContract);
    }
    if (fmeta.mode() & 0o022) != 0 {
        return Err(CowrieError::InvalidContract);
    }
    let total_len = u64_to_usize(fmeta.len())?;
    if total_len < PAGE_ALIGN + STATEPAGE_FOOTER_BYTES {
        return Err(CowrieError::Truncated);
    }

    let mut page0 = vec![0u8; PAGE_ALIGN];
    file.read_exact_at(&mut page0, 0)
        .map_err(|_| CowrieError::IoError)?;
    let mut footer = [0u8; STATEPAGE_FOOTER_BYTES];
    file.read_exact_at(&mut footer, (total_len - STATEPAGE_FOOTER_BYTES) as u64)
        .map_err(|_| CowrieError::IoError)?;

    let (meta, _end, _pad_end) =
        parse_statepage_page0_and_footer_strict(&page0, &footer, total_len, explicit_hmac_key)?;

    if let Some(exp_model) = expected_model_sha {
        if meta.model_sha != exp_model {
            return Err(CowrieError::ModelMismatch);
        }
    }
    if let Some(exp_doc) = expected_doc_cid {
        if meta.doc_cid != exp_doc {
            return Err(CowrieError::InvalidContract);
        }
    }
    if let Some(exp_rt) = expected_runtime_id {
        if meta.runtime_id != exp_rt {
            return Err(CowrieError::RuntimeMismatch);
        }
    }
    if let Some(exp_kvq) = expected_kv_quant {
        if meta.kv_quant != exp_kvq {
            return Err(CowrieError::KvQuantMismatch);
        }
    }
    if let Some(exp_ssm) = expected_ssm_dtype {
        if meta.ssm_dtype != exp_ssm {
            return Err(CowrieError::SsmDtypeMismatch);
        }
    }

    Ok(meta)
}

#[cfg(unix)]
struct ReadOnlyMmap {
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
impl ReadOnlyMmap {
    fn map_file(file: &File, len: usize) -> Result<Self, CowrieError> {
        let raw = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == sys::MAP_FAILED {
            return Err(CowrieError::IoError);
        }
        Ok(Self {
            ptr: raw as *mut u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        unsafe {
            sys::munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

/// Lifetime III Read-Only `CWRF` (`flags == 0`) NVMe Adapter Pack Verifier.
///
/// Opens `path` read-only with `O_NOFOLLOW`, validates regular-file ownership/permissions,
/// verifies the full 16 KB `CWRF` container (`flags == 0`, `frame_count >= 1`, `tensor_count >= 1`,
/// SHA-NI 4 MiB Merkle over every Plane C tensor), decodes Frame 0 (`COWR`) manifest, and enforces:
/// - `kind == "cowrie.adapter_pack.v1"`
/// - `base_model_sha == expected_base_model_sha` (`ERR_MODEL_MISMATCH` on mismatch)
/// - Every `TAG_TENSOR_REF` satisfies `arena_idx < tensors.len()` and `checked_tensor_min_bytes <= tensor.len`.
#[cfg(unix)]
pub fn verify_adapter_pack_cwrf(
    path: &Path,
    expected_base_model_sha: &str,
) -> Result<([u8; 34], u32), CowrieError> {
    if !is_lower_hex_64(expected_base_model_sha.as_bytes()) {
        return Err(CowrieError::InvalidContract);
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_NOFOLLOW)
        .open(path)
        .map_err(|_| CowrieError::IoError)?;
    let fmeta = file.metadata().map_err(|_| CowrieError::IoError)?;
    if !fmeta.file_type().is_file() {
        return Err(CowrieError::InvalidContract);
    }
    let euid = unsafe { sys::geteuid() };
    if fmeta.uid() != euid && fmeta.uid() != 0 {
        return Err(CowrieError::InvalidContract);
    }
    if (fmeta.mode() & 0o022) != 0 {
        return Err(CowrieError::InvalidContract);
    }
    let len = u64_to_usize(fmeta.len())?;
    if len < 76 {
        return Err(CowrieError::Truncated);
    }
    let mmap = ReadOnlyMmap::map_file(&file, len)?;
    let slice = mmap.as_slice();

    let rep = verify_shard_and_localize(slice)?;
    if !rep.ok {
        return Err(CowrieError::RootMismatch);
    }
    if rep.header.flags != 0 || rep.header.frame_count < 1 || rep.header.tensor_count < 1 {
        return Err(CowrieError::InvalidContract);
    }

    let f0_entry = rep.frames.first().ok_or(CowrieError::InvalidContract)?;
    let f0_off = u64_to_usize(f0_entry.offset)?;
    let f0_len = usize::try_from(f0_entry.len).map_err(|_| CowrieError::Truncated)?;
    let f0_end = f0_off.checked_add(f0_len).ok_or(CowrieError::Truncated)?;
    let f0 = slice.get(f0_off..f0_end).ok_or(CowrieError::Truncated)?;

    // Explicitly validate Frame 0 TAG_TENSOR_REF contracts against Plane C tensor table.
    verify_frame_with_tensor_hook_zero_alloc(f0, |arena_idx, dtype, dims| {
        let idx = arena_idx as usize;
        if idx >= rep.tensors.len() {
            return Err(CowrieError::InvalidContract);
        }
        let min_bytes = checked_tensor_min_bytes(dtype, dims)?;
        if min_bytes > rep.tensors[idx].len {
            return Err(CowrieError::InvalidContract);
        }
        Ok(())
    })?;

    let dec = decode_frame_strict(f0)?;
    if dec.value.get("kind").and_then(|v| v.as_str()) != Some("cowrie.adapter_pack.v1") {
        return Err(CowrieError::InvalidContract);
    }
    let Some(base_sha) = dec.value.get("base_model_sha").and_then(|v| v.as_str()) else {
        return Err(CowrieError::InvalidContract);
    };
    if !is_lower_hex_64(base_sha.as_bytes()) {
        return Err(CowrieError::InvalidContract);
    }
    if base_sha != expected_base_model_sha {
        return Err(CowrieError::ModelMismatch);
    }
    Ok((rep.computed_root, rep.header.tensor_count))
}

/// Evict a file from the Linux OS page cache (`POSIX_FADV_DONTNEED`) for cold NVMe benchmarking.
/// No-op on non-Linux Unix targets (e.g., macOS Apple Silicon).
#[cfg(unix)]
pub fn evict_page_cache(path: &Path) -> Result<(), CowrieError> {
    let f = File::open(path).map_err(|_| CowrieError::IoError)?;
    #[cfg(target_os = "linux")]
    unsafe {
        sys::posix_fadvise(f.as_raw_fd(), 0, 0, sys::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
    Ok(())
}
