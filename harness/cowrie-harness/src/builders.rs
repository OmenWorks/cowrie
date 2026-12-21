//! Step 5 programmatic container builders using `cowrie-core`'s real writers (zero hand-rolled bytes):
//!   - CWRF shard (multi-frame, tensors absent and present) via `build_shard_16kb`
//!   - CWSP StatePage (unsigned and HMAC-signed) via `save_statepage_atomic_ext_opts`
//!   - CWAL log (4 records including a tombstone) via `WalStore::{open,append_frame,append_tombstone}`
//!
//! Each builder parses the emitted container's own header/directory to derive exact padding (slack)
//! ranges and records a structured provenance line (`writer_fn`, `seed`, `bytes`, `sha256`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cowrie_core::canonical::{encode_frame, Value, DTYPE_F32, DTYPE_I8};
use cowrie_core::sha256::{content_address, sha256, to_hex};
use cowrie_core::shard::{build_shard_16kb, checked_align_16kb, save_statepage_atomic_ext_opts, PAGE_ALIGN};
use cowrie_core::wal::WalStore;
use cowrie_core::trust::{AUTH_VERIFIED_TOOL, EPI_OBSERVED};

use crate::json::escape_json_str;
use crate::ops::{derive_bytes, encode_hex, Op, OpKind};

pub const TEST_HMAC_KEY: &[u8] = b"cowrie-phase2-test-hmac-key-0001";

static BUILDER_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_file_path(prefix: &str, ext: &str) -> PathBuf {
    let base = if Path::new("/dev/shm").is_dir() {
        PathBuf::from("/dev/shm")
    } else {
        std::env::temp_dir()
    };
    let n = BUILDER_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    base.join(format!("cowrie_builder_{}_{}_{}.{}", prefix, std::process::id(), n, ext))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddingRange {
    pub name: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug)]
pub struct BuiltContainerSeed {
    pub seed_id: String,
    pub container: String,
    pub writer_fn: String,
    pub seed: u64,
    pub raw: Vec<u8>,
    pub sha256_hex: String,
    pub hmac_key: Option<Vec<u8>>,
    pub padding_ranges: Vec<PaddingRange>,
}

impl BuiltContainerSeed {
    /// Emit the mandatory Step 5 provenance JSONL line: writer_fn, seed, bytes, sha256 (+ padding_ranges).
    pub fn provenance_json_line(&self) -> String {
        let pads: Vec<String> = self
            .padding_ranges
            .iter()
            .map(|p| {
                format!(
                    "{{\"name\":{},\"start\":{},\"end\":{}}}",
                    escape_json_str(&p.name),
                    p.start,
                    p.end
                )
            })
            .collect();
        format!(
            "{{\"seed_id\":{},\"container\":{},\"writer_fn\":{},\"seed\":{},\"bytes\":{},\"sha256\":{},\"padding_ranges\":[{}]}}",
            escape_json_str(&self.seed_id),
            escape_json_str(&self.container),
            escape_json_str(&self.writer_fn),
            self.seed,
            self.raw.len(),
            escape_json_str(&self.sha256_hex),
            pads.join(",")
        )
    }

    pub fn provenance_human_line(&self) -> String {
        format!(
            "PROVENANCE writer_fn={} seed={} bytes={} sha256={} ({})",
            self.writer_fn,
            self.seed,
            self.raw.len(),
            self.sha256_hex,
            self.seed_id
        )
    }
}

/// Deterministic splitmix64 PRNG (zero external deps) for repeatable non-trivial payloads.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = (self.next_u64() & 0xff) as u8;
        }
    }
}

/// Compress runs of `>= 32` consecutive zero bytes into compact `repeat` ops so 16 KB aligned
/// containers stay tiny reviewable text JSONL while deriving bit-identical bytes.
pub fn compress_zeros_to_seed_and_ops(raw: &[u8]) -> (String, Vec<Op>) {
    const MIN_ZERO_RUN: usize = 32;
    let mut compact = Vec::new();
    let mut ops = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == 0 {
            let start = i;
            while i < raw.len() && raw[i] == 0 {
                i += 1;
            }
            let run_len = i - start;
            if run_len >= MIN_ZERO_RUN {
                ops.push(Op {
                    op: OpKind::Repeat,
                    off: Some(start),
                    len: Some(run_len),
                    val: Some(vec![0x00]),
                });
            } else {
                compact.extend_from_slice(&raw[start..i]);
            }
        } else {
            compact.push(raw[i]);
            i += 1;
        }
    }
    let seed_hex = encode_hex(&compact);
    let reconstructed = derive_bytes(&seed_hex, &ops).expect("zero-run RLE self-check");
    assert_eq!(reconstructed, raw, "zero-run RLE roundtrip mismatch");
    (seed_hex, ops)
}

/// Parse CWRF 64-byte header + Plane D tensor directory to derive every alignment padding range.
pub fn derive_cwrf_padding_ranges(buf: &[u8]) -> Vec<PaddingRange> {
    assert!(buf.len() >= 76 && &buf[0..4] == b"CWRF");
    let frame_count = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let tensor_count = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    let pa_off = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
    let pa_len = u64::from_le_bytes(buf[24..32].try_into().unwrap()) as usize;
    let pc_off = u64::from_le_bytes(buf[32..40].try_into().unwrap()) as usize;
    let footer_off = u64::from_le_bytes(buf[48..56].try_into().unwrap()) as usize;

    let mut ranges = Vec::new();
    let pa_end = pa_off + pa_len;
    if pc_off > pa_end {
        ranges.push(PaddingRange {
            name: "plane_a_pad".to_string(),
            start: pa_end,
            end: pc_off,
        });
    }

    let tensor_dir_off = footer_off + frame_count * 44;
    for t in 0..tensor_count {
        let e = tensor_dir_off + t * 48;
        let toff = u64::from_le_bytes(buf[e..e + 8].try_into().unwrap()) as usize;
        let tlen = u64::from_le_bytes(buf[e + 8..e + 16].try_into().unwrap()) as usize;
        let t_end = toff + tlen;
        let t_pad_end = checked_align_16kb(t_end).unwrap();
        if t_pad_end > t_end {
            ranges.push(PaddingRange {
                name: format!("tensor{}_pad", t),
                start: t_end,
                end: t_pad_end,
            });
        }
    }
    ranges
}

/// Parse CWSP header to derive Page 0 slack, Plane C state tail slack, and unused HMAC slot.
pub fn derive_cwsp_padding_ranges(buf: &[u8]) -> Vec<PaddingRange> {
    assert!(buf.len() >= PAGE_ALIGN + 94 && &buf[0..4] == b"CWRF" && &buf[64..68] == b"CWSP");
    let hmac_flag = buf[75];
    let state_off = u64::from_le_bytes(buf[80..88].try_into().unwrap()) as usize;
    let state_len = u64::from_le_bytes(buf[88..96].try_into().unwrap()) as usize;
    let footer_off = u64::from_le_bytes(buf[48..56].try_into().unwrap()) as usize;

    let mut ranges = Vec::new();
    if hmac_flag == 0 {
        ranges.push(PaddingRange {
            name: "hmac_slot_unused".to_string(),
            start: 308,
            end: 340,
        });
    }
    if state_off > 340 {
        ranges.push(PaddingRange {
            name: "page0_pad".to_string(),
            start: 340,
            end: state_off,
        });
    }
    let state_end = state_off + state_len;
    if footer_off > state_end {
        ranges.push(PaddingRange {
            name: "plane_c_state_pad".to_string(),
            start: state_end,
            end: footer_off,
        });
    }
    ranges
}

/// Parse CWAL header + CWLR record headers to derive per-record reserved 3-byte slack ranges & offsets.
pub fn derive_cwal_layout(buf: &[u8]) -> (Vec<PaddingRange>, Vec<(usize, u8, usize)>) {
    assert!(buf.len() >= 32 && &buf[0..4] == b"CWAL");
    let mut ranges = Vec::new();
    let mut records = Vec::new();
    let mut pos = 32usize;
    let mut idx = 0usize;
    while pos < buf.len() {
        assert!(&buf[pos..pos + 4] == b"CWLR");
        let kind = buf[pos + 4];
        let plen = u32::from_le_bytes(buf[pos + 16..pos + 20].try_into().unwrap()) as usize;
        ranges.push(PaddingRange {
            name: format!("rec{}_reserved", idx),
            start: pos + 5,
            end: pos + 8,
        });
        records.push((pos, kind, plen));
        pos += 52 + plen + 32;
        idx += 1;
    }
    (ranges, records)
}

/// Build all 5 valid Step 5 container seeds using `cowrie-core`'s real writers.
pub fn build_all_container_seeds() -> Vec<BuiltContainerSeed> {
    let mut out = Vec::new();

    // 1. CWRF multi-frame shard, tensors absent
    {
        let seed: u64 = 0xC05E_0001;
        let f0 = encode_frame(
            &Value::Map(vec![
                ("id".into(), Value::Int(1)),
                ("tag".into(), Value::Str("alpha".into())),
            ]),
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();
        let f1 = encode_frame(
            &Value::Array(vec![Value::Int(10), Value::Int(-20), Value::Bool(true)]),
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();
        let f2 = encode_frame(
            &Value::Str("cowrie-cwrf-no-tensors".into()),
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();
        let raw = build_shard_16kb(&[&f0, &f1, &f2], &[], 0);
        let padding_ranges = derive_cwrf_padding_ranges(&raw);
        let sha256_hex = to_hex(&sha256(&raw));
        out.push(BuiltContainerSeed {
            seed_id: "cwrf_multi_no_tensors".to_string(),
            container: "cwrf".to_string(),
            writer_fn: "cowrie_core::shard::build_shard_16kb".to_string(),
            seed,
            raw,
            sha256_hex,
            hmac_key: None,
            padding_ranges,
        });
    }

    // 2. CWRF multi-frame shard, tensors present (2 non-page-multiple tensors so both Plane A & tensor slacks exist)
    {
        let seed: u64 = 0xC05E_0002;
        let mut rng = Rng(seed);
        let mut t0 = vec![0u8; 64]; // 4x4 f32 = 64B -> 16320B tail slack
        let mut t1 = vec![0u8; 100]; // 100 i8 = 100B -> 16284B tail slack
        rng.fill_bytes(&mut t0);
        rng.fill_bytes(&mut t1);

        let f0 = encode_frame(
            &Value::Map(vec![
                ("name".into(), Value::Str("emb0".into())),
                (
                    "vec".into(),
                    Value::TensorRef {
                        arena_idx: 0,
                        dtype: DTYPE_F32,
                        dims: vec![4, 4],
                        space: "emb".into(),
                    },
                ),
            ]),
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();
        let f1 = encode_frame(
            &Value::TensorRef {
                arena_idx: 1,
                dtype: DTYPE_I8,
                dims: vec![100],
                space: "quant".into(),
            },
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();
        let f2 = encode_frame(
            &Value::Map(vec![("seq".into(), Value::Int(2))]),
            AUTH_VERIFIED_TOOL,
            EPI_OBSERVED,
        )
        .unwrap();

        let raw = build_shard_16kb(&[&f0, &f1, &f2], &[&t0, &t1], 0);
        let padding_ranges = derive_cwrf_padding_ranges(&raw);
        let sha256_hex = to_hex(&sha256(&raw));
        out.push(BuiltContainerSeed {
            seed_id: "cwrf_multi_with_tensors".to_string(),
            container: "cwrf".to_string(),
            writer_fn: "cowrie_core::shard::build_shard_16kb".to_string(),
            seed,
            raw,
            sha256_hex,
            hmac_key: None,
            padding_ranges,
        });
    }

    // 3. CWSP StatePage without HMAC
    {
        let seed: u64 = 0xC05E_0003;
        let mut rng = Rng(seed);
        let mut state_bytes = vec![0u8; 96];
        rng.fill_bytes(&mut state_bytes);
        let model_sha = "1".repeat(64);
        let doc_cid = "2".repeat(64);
        let tmp = temp_file_path("cwsp_unsigned", "cwsp");
        let _meta = save_statepage_atomic_ext_opts(
            &tmp,
            &model_sha,
            &doc_cid,
            "llama-v1",
            1,
            128,
            1,
            2,
            &state_bytes,
            None,
            false,
        )
        .unwrap();
        let raw = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let padding_ranges = derive_cwsp_padding_ranges(&raw);
        let sha256_hex = to_hex(&sha256(&raw));
        out.push(BuiltContainerSeed {
            seed_id: "cwsp_unsigned".to_string(),
            container: "cwsp".to_string(),
            writer_fn: "cowrie_core::shard::save_statepage_atomic_ext_opts".to_string(),
            seed,
            raw,
            sha256_hex,
            hmac_key: None,
            padding_ranges,
        });
    }

    // 4. CWSP StatePage with HMAC
    {
        let seed: u64 = 0xC05E_0004;
        let mut rng = Rng(seed);
        let mut state_bytes = vec![0u8; 96];
        rng.fill_bytes(&mut state_bytes);
        let model_sha = "3".repeat(64);
        let doc_cid = "4".repeat(64);
        let tmp = temp_file_path("cwsp_hmac", "cwsp");
        let _meta = save_statepage_atomic_ext_opts(
            &tmp,
            &model_sha,
            &doc_cid,
            "vllm-v2",
            2,
            256,
            1,
            2,
            &state_bytes,
            Some(TEST_HMAC_KEY),
            false,
        )
        .unwrap();
        let raw = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let padding_ranges = derive_cwsp_padding_ranges(&raw);
        let sha256_hex = to_hex(&sha256(&raw));
        out.push(BuiltContainerSeed {
            seed_id: "cwsp_hmac".to_string(),
            container: "cwsp".to_string(),
            writer_fn: "cowrie_core::shard::save_statepage_atomic_ext_opts".to_string(),
            seed,
            raw,
            sha256_hex,
            hmac_key: Some(TEST_HMAC_KEY.to_vec()),
            padding_ranges,
        });
    }

    // 5. CWAL log (4 records: frame0, frame1, tombstone(frame0), frame2 -> >=3 records with a tombstone)
    {
        let seed: u64 = 0xC05E_0007;
        let f0 = encode_frame(&Value::Str("wal-rec-0".into()), AUTH_VERIFIED_TOOL, EPI_OBSERVED).unwrap();
        let f1 = encode_frame(&Value::Str("wal-rec-1".into()), AUTH_VERIFIED_TOOL, EPI_OBSERVED).unwrap();
        let f2 = encode_frame(&Value::Str("wal-rec-2".into()), AUTH_VERIFIED_TOOL, EPI_OBSERVED).unwrap();
        let cid0 = content_address(&f0);
        let tmp = temp_file_path("cwal_4rec", "cwwal");
        {
            let mut wal = WalStore::open(&tmp, false).unwrap();
            let (s0, got_cid0) = wal.append_frame(&f0, false).unwrap();
            assert_eq!(s0, 0);
            assert_eq!(got_cid0, cid0);
            let (s1, _) = wal.append_frame(&f1, false).unwrap();
            assert_eq!(s1, 1);
            let s2 = wal.append_tombstone(&cid0, false).unwrap();
            assert_eq!(s2, 2);
            let (s3, _) = wal.append_frame(&f2, false).unwrap();
            assert_eq!(s3, 3);
        }
        let raw = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let (padding_ranges, _) = derive_cwal_layout(&raw);
        let sha256_hex = to_hex(&sha256(&raw));
        out.push(BuiltContainerSeed {
            seed_id: "cwal_4rec_tombstone".to_string(),
            container: "cwal".to_string(),
            writer_fn: "cowrie_core::wal::WalStore::{open,append_frame,append_tombstone}".to_string(),
            seed,
            raw,
            sha256_hex,
            hmac_key: None,
            padding_ranges,
        });
    }

    out
}
