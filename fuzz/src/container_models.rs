//! Structure-aware container models (`ShardModel`, `StatePageModel`) for `cargo-fuzz`.

use arbitrary::{Arbitrary, Result as ArbResult, Unstructured};
use cowrie_core::canonical::{encode_frame, Value, DTYPE_I8};
use cowrie_core::sha256::{
    hmac_sha256, sha256_parallel_merkle, shard_merkle_root_from_leaves, tensor_merkle_leaf, to_hex,
};
use cowrie_core::shard::{
    build_shard_16kb, checked_align_16kb, FLAG_STATEPAGE, MAGIC_SHARD, PAGE_ALIGN, SHARD_VERSION,
    ALIGN_LOG2, STATEPAGE_FOOTER_BYTES,
};
use cowrie_core::trust::{AUTH_VERIFIED_TOOL, EPI_OBSERVED};

use crate::wire_model::{RuleViolation, WireModel};

pub const FUZZ_HMAC_KEY: &[u8] = b"cowrie-fuzz-statepage-hmac-key01";

#[derive(Clone, Copy, Debug, Arbitrary)]
pub enum ShardMutation {
    None,
    FlipHeader(u8, u8),
    FlipPlaneAPad(u8),
    FlipTensorPad(u8),
    FlipPayload(u16, u8),
    FlipFooter(u16, u8),
    FlipTrailer(u8, u8),
    UnalignedPlaneC,
    ReservedNonZero,
    Truncate(u16),
}

#[derive(Clone, Debug)]
pub struct ShardModel {
    pub frames: Vec<WireModel>,
    pub tensors: Vec<Vec<u8>>,
    pub mutation: ShardMutation,
}

impl<'a> Arbitrary<'a> for ShardModel {
    fn arbitrary(u: &mut Unstructured<'a>) -> ArbResult<Self> {
        let nf = u.int_in_range(1..=3)?;
        let mut frames = Vec::with_capacity(nf);
        for _ in 0..nf {
            frames.push(WireModel::arbitrary(u)?);
        }
        let nt = u.int_in_range(0..=2)?;
        let mut tensors = Vec::with_capacity(nt);
        for _ in 0..nt {
            let tlen = u.int_in_range(16..=128)?;
            let mut tb = vec![0u8; tlen];
            u.fill_buffer(&mut tb)?;
            tensors.push(tb);
        }
        let mutation = ShardMutation::arbitrary(u)?;
        Ok(Self {
            frames,
            tensors,
            mutation,
        })
    }
}

impl ShardModel {
    pub fn emit(&self) -> Vec<u8> {
        let mut frame_bytes: Vec<Vec<u8>> = Vec::with_capacity(self.frames.len() + 1);
        for (i, fm) in self.frames.iter().enumerate() {
            // Keep first frame canonical or single-rule violated so shard verifier sees both valid & invalid frames
            let bytes = if i == 0 && !matches!(self.mutation, ShardMutation::None) {
                fm.emit_canonical().unwrap_or_else(|_| {
                    encode_frame(&Value::Null, AUTH_VERIFIED_TOOL, EPI_OBSERVED).unwrap()
                })
            } else {
                fm.emit_single_rule()
            };
            frame_bytes.push(bytes);
        }
        // When tensors exist, occasionally include a valid TensorRef referencing tensor 0
        if !self.tensors.is_empty() && matches!(self.frames[0].violation, RuleViolation::None) {
            let tref = Value::TensorRef {
                arena_idx: 0,
                dtype: DTYPE_I8,
                dims: vec![self.tensors[0].len() as u64],
                space: "f".into(),
            };
            if let Ok(b) = encode_frame(&tref, AUTH_VERIFIED_TOOL, EPI_OBSERVED) {
                frame_bytes[0] = b;
            }
        }
        let f_refs: Vec<&[u8]> = frame_bytes.iter().map(|v| v.as_slice()).collect();
        let t_refs: Vec<&[u8]> = self.tensors.iter().map(|v| v.as_slice()).collect();
        let mut raw = build_shard_16kb(&f_refs, &t_refs, 0);

        match self.mutation {
            ShardMutation::None => {}
            ShardMutation::FlipHeader(off, mask) => {
                let idx = (off as usize) % 64;
                raw[idx] ^= mask.max(1);
            }
            ShardMutation::FlipPlaneAPad(mask) => {
                let pa_end = 64 + u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
                let pc_off = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
                if pc_off > pa_end {
                    raw[pa_end] ^= mask.max(1);
                }
            }
            ShardMutation::FlipTensorPad(mask) => {
                if !self.tensors.is_empty() {
                    let pc_off = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
                    let t_end = pc_off + self.tensors[0].len();
                    if t_end < raw.len() {
                        raw[t_end] ^= mask.max(1);
                    }
                }
            }
            ShardMutation::FlipPayload(off, mask) => {
                if raw.len() > 64 {
                    let idx = 64 + ((off as usize) % (raw.len() - 64));
                    raw[idx] ^= mask.max(1);
                }
            }
            ShardMutation::FlipFooter(off, mask) => {
                let foff = u64::from_le_bytes(raw[48..56].try_into().unwrap()) as usize;
                if foff < raw.len() {
                    let idx = foff + ((off as usize) % (raw.len() - foff));
                    raw[idx] ^= mask.max(1);
                }
            }
            ShardMutation::FlipTrailer(off, mask) => {
                if raw.len() >= 12 {
                    let idx = raw.len() - 12 + ((off as usize) % 12);
                    raw[idx] ^= mask.max(1);
                }
            }
            ShardMutation::UnalignedPlaneC => {
                raw[32] |= 0x01;
            }
            ShardMutation::ReservedNonZero => {
                raw[56] |= 0x01;
            }
            ShardMutation::Truncate(cut) => {
                let new_len = (cut as usize) % raw.len().max(1);
                raw.truncate(new_len);
            }
        }
        raw
    }
}

/// Exact in-memory builder matching `cowrie_core::shard::save_statepage_atomic_ext_opts` byte-for-byte
/// (verified by unit test) so the `statepage` fuzz target avoids filesystem overhead.
pub fn build_statepage_in_memory(
    model_sha: &str,
    doc_cid: &str,
    runtime_id: &str,
    layout_ver: u16,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_bytes: &[u8],
    hmac_key: Option<&[u8]>,
) -> Vec<u8> {
    let state_merkle_32 = sha256_parallel_merkle(state_bytes);
    let state_sha = to_hex(&state_merkle_32);
    let state_len = state_bytes.len() as u64;
    let state_offset = PAGE_ALIGN as u64;
    let padded_state_len = checked_align_16kb(state_bytes.len()).unwrap();
    let footer_off = state_offset + (padded_state_len as u64);

    let mut page0 = vec![0u8; PAGE_ALIGN];
    page0[0..4].copy_from_slice(MAGIC_SHARD);
    page0[4] = SHARD_VERSION;
    page0[5] = ALIGN_LOG2;
    page0[6..8].copy_from_slice(&FLAG_STATEPAGE.to_le_bytes());
    page0[8..12].copy_from_slice(&0u32.to_le_bytes());
    page0[12..16].copy_from_slice(&1u32.to_le_bytes());
    page0[16..24].copy_from_slice(&64u64.to_le_bytes());
    page0[24..32].copy_from_slice(&276u64.to_le_bytes());
    page0[32..40].copy_from_slice(&state_offset.to_le_bytes());
    page0[40..48].copy_from_slice(&(padded_state_len as u64).to_le_bytes());
    page0[48..56].copy_from_slice(&footer_off.to_le_bytes());
    page0[56..64].copy_from_slice(&0u64.to_le_bytes());

    page0[64..68].copy_from_slice(b"CWSP");
    page0[68..72].copy_from_slice(&ctx_tokens.to_le_bytes());
    page0[72] = kv_quant;
    page0[73] = ssm_dtype;
    page0[74] = 1; // HASH_MODE_PARALLEL_MERKLE_4M
    page0[75] = if hmac_key.is_some() { 1 } else { 0 };
    page0[80..88].copy_from_slice(&state_offset.to_le_bytes());
    page0[88..96].copy_from_slice(&state_len.to_le_bytes());
    page0[96..160].copy_from_slice(model_sha.as_bytes());
    page0[160..224].copy_from_slice(doc_cid.as_bytes());
    page0[224..288].copy_from_slice(state_sha.as_bytes());
    page0[288..288 + runtime_id.len()].copy_from_slice(runtime_id.as_bytes());
    page0[304..306].copy_from_slice(&layout_ver.to_le_bytes());

    if let Some(k) = hmac_key {
        let mac = hmac_sha256(k, &page0[0..308]);
        page0[308..340].copy_from_slice(&mac);
    }

    let t_leaf = tensor_merkle_leaf(state_len, &state_merkle_32);
    let mroot = shard_merkle_root_from_leaves(&[], &[t_leaf]);

    let mut out = Vec::with_capacity(PAGE_ALIGN + padded_state_len + STATEPAGE_FOOTER_BYTES);
    out.extend_from_slice(&page0);
    out.extend_from_slice(state_bytes);
    out.resize(PAGE_ALIGN + padded_state_len, 0u8);
    out.extend_from_slice(&state_offset.to_le_bytes());
    out.extend_from_slice(&state_len.to_le_bytes());
    out.extend_from_slice(&state_merkle_32);
    out.extend_from_slice(&mroot);
    out.extend_from_slice(&footer_off.to_le_bytes());
    out.extend_from_slice(MAGIC_SHARD);
    out
}

#[derive(Clone, Copy, Debug, Arbitrary)]
pub enum StatePageMutation {
    None,
    FlipByte307,
    FlipByte308,
    DoubleFaultModelAndMac,
    FlipPage0Pad(u16, u8),
    FlipStatePad(u16, u8),
    FlipPayload(u16, u8),
    FlipHmacFlag(u8),
    FlipHeaderByte(u8, u8),
    FlipFooterByte(u8, u8),
    Truncate(u16),
}

#[derive(Clone, Debug)]
pub struct StatePageModel {
    pub signed: bool,
    pub ctx_tokens: u32,
    pub kv_quant: u8,
    pub ssm_dtype: u8,
    pub layout_ver: u16,
    pub state_bytes: Vec<u8>,
    pub mutation: StatePageMutation,
    pub pass_key: bool,
    pub wrong_key: bool,
}

impl<'a> Arbitrary<'a> for StatePageModel {
    fn arbitrary(u: &mut Unstructured<'a>) -> ArbResult<Self> {
        let signed: bool = u.arbitrary()?;
        let ctx_tokens: u32 = u.arbitrary()?;
        let kv_quant: u8 = u.arbitrary()?;
        let ssm_dtype: u8 = u.arbitrary()?;
        let layout_ver: u16 = u.arbitrary()?;
        let slen = u.int_in_range(0..=256)?;
        let mut state_bytes = vec![0u8; slen];
        u.fill_buffer(&mut state_bytes)?;
        let mutation = StatePageMutation::arbitrary(u)?;
        let pass_key: bool = u.arbitrary()?;
        let wrong_key: bool = u.arbitrary()?;
        Ok(Self {
            signed,
            ctx_tokens,
            kv_quant,
            ssm_dtype,
            layout_ver,
            state_bytes,
            mutation,
            pass_key,
            wrong_key,
        })
    }
}

impl StatePageModel {
    pub fn emit(&self) -> (Vec<u8>, Option<&'static [u8]>) {
        let model_sha = "a".repeat(64);
        let doc_cid = "b".repeat(64);
        let sign_key = if self.signed { Some(FUZZ_HMAC_KEY) } else { None };
        let mut raw = build_statepage_in_memory(
            &model_sha,
            &doc_cid,
            "fuzz-rt",
            self.layout_ver,
            self.ctx_tokens,
            self.kv_quant,
            self.ssm_dtype,
            &self.state_bytes,
            sign_key,
        );

        match self.mutation {
            StatePageMutation::None => {}
            StatePageMutation::FlipByte307 => raw[307] ^= 0x01,
            StatePageMutation::FlipByte308 => raw[308] ^= 0x01,
            StatePageMutation::DoubleFaultModelAndMac => {
                raw[96] = b'Z';
                raw[308] ^= 0x01;
            }
            StatePageMutation::FlipPage0Pad(off, mask) => {
                let idx = 340 + ((off as usize) % (PAGE_ALIGN - 340));
                raw[idx] ^= mask.max(1);
            }
            StatePageMutation::FlipStatePad(off, mask) => {
                let start = PAGE_ALIGN + self.state_bytes.len();
                let end = raw.len() - STATEPAGE_FOOTER_BYTES;
                if end > start {
                    let idx = start + ((off as usize) % (end - start));
                    raw[idx] ^= mask.max(1);
                }
            }
            StatePageMutation::FlipPayload(off, mask) => {
                if !self.state_bytes.is_empty() {
                    let idx = PAGE_ALIGN + ((off as usize) % self.state_bytes.len());
                    raw[idx] ^= mask.max(1);
                }
            }
            StatePageMutation::FlipHmacFlag(v) => {
                raw[75] = v;
            }
            StatePageMutation::FlipHeaderByte(off, mask) => {
                let idx = (off as usize) % 340;
                raw[idx] ^= mask.max(1);
            }
            StatePageMutation::FlipFooterByte(off, mask) => {
                let fstart = raw.len() - STATEPAGE_FOOTER_BYTES;
                let idx = fstart + ((off as usize) % STATEPAGE_FOOTER_BYTES);
                raw[idx] ^= mask.max(1);
            }
            StatePageMutation::Truncate(cut) => {
                let new_len = (cut as usize) % raw.len().max(1);
                raw.truncate(new_len);
            }
        }

        let verify_key: Option<&'static [u8]> = if self.pass_key {
            if self.wrong_key {
                Some(b"wrong-fuzz-hmac-key-000000000000")
            } else {
                Some(FUZZ_HMAC_KEY)
            }
        } else {
            None
        };
        (raw, verify_key)
    }
}
