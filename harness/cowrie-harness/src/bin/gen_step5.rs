//! Step 5 generator binary: builds all 7 valid container seeds via `cowrie-core`'s real writers,
//! emits provenance lines to stdout and `harness/container_provenance.jsonl`, derives adversarial
//! cases (including header-derived padding/slack flips and payload/header/trailer mutations), and
//! writes `harness/cases/09_step5_containers.jsonl`.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use cowrie_core::sha256::sha256;
use cowrie_harness::abi::AbiTable;
use cowrie_harness::adapters::RustOracle;
use cowrie_harness::builders::{
    build_all_container_seeds, compress_zeros_to_seed_and_ops, derive_cwal_layout,
    BuiltContainerSeed, TEST_HMAC_KEY,
};
use cowrie_harness::json::escape_json_str;
use cowrie_harness::ops::{derive_bytes, encode_hex, Op, OpKind};
use cowrie_harness::oracle::{EvalContext, Oracle};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn op_to_json(op: &Op) -> String {
    let name = match op.op {
        OpKind::Flip => "flip",
        OpKind::Set => "set",
        OpKind::Insert => "insert",
        OpKind::Delete => "delete",
        OpKind::Truncate => "truncate",
        OpKind::Splice => "splice",
        OpKind::Repeat => "repeat",
        OpKind::Permute => "permute",
    };
    let mut fields = vec![format!("\"op\":{}", escape_json_str(name))];
    if let Some(off) = op.off {
        fields.push(format!("\"off\":{}", off));
    }
    if let Some(len) = op.len {
        fields.push(format!("\"len\":{}", len));
    }
    if let Some(ref val) = op.val {
        fields.push(format!("\"val\":{}", escape_json_str(&encode_hex(val))));
    }
    format!("{{{}}}", fields.join(","))
}

struct CaseOut {
    id: String,
    cls: String,
    seed_hex: String,
    ops: Vec<Op>,
    expect_code: String,
    expect_cid: Option<String>,
    oracles: Vec<String>,
    container: String,
    hmac_key_hex: Option<String>,
    provenance: String,
    note: String,
}

impl CaseOut {
    fn to_jsonl(&self) -> String {
        let ops_s: Vec<String> = self.ops.iter().map(op_to_json).collect();
        let oracles_s: Vec<String> = self.oracles.iter().map(|o| escape_json_str(o)).collect();
        let expect_s = match &self.expect_cid {
            Some(cid) => format!(
                "{{\"code\":{},\"cid\":{}}}",
                escape_json_str(&self.expect_code),
                escape_json_str(cid)
            ),
            None => format!("{{\"code\":{}}}", escape_json_str(&self.expect_code)),
        };
        let mut fields = vec![
            format!("\"id\":{}", escape_json_str(&self.id)),
            format!("\"cls\":{}", escape_json_str(&self.cls)),
            format!("\"seed_hex\":{}", escape_json_str(&self.seed_hex)),
            format!("\"ops\":[{}]", ops_s.join(",")),
            format!("\"expect\":{}", expect_s),
            format!("\"oracles\":[{}]", oracles_s.join(",")),
            "\"max_allocs\":null".to_string(),
            format!("\"container\":{}", escape_json_str(&self.container)),
        ];
        if let Some(ref kh) = self.hmac_key_hex {
            fields.push(format!("\"hmac_key_hex\":{}", escape_json_str(kh)));
        }
        fields.push(format!("\"provenance\":{}", escape_json_str(&self.provenance)));
        fields.push(format!("\"note\":{}", escape_json_str(&self.note)));
        format!("{{{}}}", fields.join(","))
    }
}

fn flip1(off: usize, mask: u8) -> Op {
    Op {
        op: OpKind::Flip,
        off: Some(off),
        len: Some(1),
        val: Some(vec![mask]),
    }
}

fn set_bytes(off: usize, bytes: &[u8]) -> Op {
    Op {
        op: OpKind::Set,
        off: Some(off),
        len: Some(bytes.len()),
        val: Some(bytes.to_vec()),
    }
}

fn truncate_to(new_len: usize) -> Op {
    Op {
        op: OpKind::Truncate,
        off: Some(0),
        len: Some(new_len),
        val: None,
    }
}

fn insert_at(off: usize, bytes: &[u8]) -> Op {
    Op {
        op: OpKind::Insert,
        off: Some(off),
        len: None,
        val: Some(bytes.to_vec()),
    }
}

fn add_checked(
    out: &mut Vec<CaseOut>,
    rust: &RustOracle,
    abi: &AbiTable,
    seed: &BuiltContainerSeed,
    seed_hex: &str,
    base_ops: &[Op],
    id: &str,
    cls: &str,
    extra_ops: Vec<Op>,
    expect_code: &str,
    oracles: &[&str],
    hmac_key: Option<&[u8]>,
    note: &str,
) {
    let mut ops = base_ops.to_vec();
    ops.extend(extra_ops);
    let derived = derive_bytes(seed_hex, &ops).unwrap_or_else(|e| panic!("{}: {}", id, e));
    let ctx = EvalContext {
        container: Some(seed.container.as_str()),
        hmac_key,
    };
    let got = rust.eval_with_ctx(&derived, &ctx);
    let want_num = abi
        .code_for_name(expect_code)
        .unwrap_or_else(|| panic!("{}: unknown ABI code {}", id, expect_code));
    assert_eq!(
        got.code,
        Some(want_num),
        "Case '{}' ({}) got {:?} ({}), expected {}({})",
        id,
        seed.seed_id,
        got.code,
        got.short_label(abi),
        expect_code,
        want_num
    );
    let expect_cid = if want_num == 0 {
        got.cid.map(|c| encode_hex(&c))
    } else {
        None
    };
    let prov = format!(
        "step5-builder:{}:seed={}:bytes={}:sha256={}",
        seed.writer_fn,
        seed.seed,
        seed.raw.len(),
        &seed.sha256_hex[..16]
    );
    out.push(CaseOut {
        id: id.to_string(),
        cls: cls.to_string(),
        seed_hex: seed_hex.to_string(),
        ops,
        expect_code: expect_code.to_string(),
        expect_cid,
        oracles: oracles.iter().map(|s| s.to_string()).collect(),
        container: seed.container.clone(),
        hmac_key_hex: hmac_key.map(encode_hex),
        provenance: prov,
        note: note.to_string(),
    });
}

fn main() {
    let root = repo_root();
    let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
    let rust = RustOracle::new();

    let seeds = build_all_container_seeds();
    let mut cases: Vec<CaseOut> = Vec::new();

    // Write provenance file (`harness/container_provenance.jsonl`) and print every provenance line.
    let prov_path = root.join("harness/container_provenance.jsonl");
    let mut prov_file = std::fs::File::create(&prov_path).unwrap();
    for s in &seeds {
        println!("{}", s.provenance_human_line());
        writeln!(prov_file, "{}", s.provenance_json_line()).unwrap();
    }

    for seed in &seeds {
        let (seed_hex, base_ops) = compress_zeros_to_seed_and_ops(&seed.raw);
        let check = |out: &mut Vec<CaseOut>,
                     id: &str,
                     cls: &str,
                     extra: Vec<Op>,
                     exp: &str,
                     oracles: &[&str],
                     key: Option<&[u8]>,
                     note: &str| {
            add_checked(
                out, &rust, &abi, seed, &seed_hex, &base_ops, id, cls, extra, exp, oracles, key, note,
            );
        };

        match seed.seed_id.as_str() {
            "cwrf_multi_no_tensors" => {
                let raw = &seed.raw;
                let footer_off = u64::from_le_bytes(raw[48..56].try_into().unwrap()) as usize;
                let pad = &seed.padding_ranges[0]; // plane_a_pad

                check(
                    &mut cases,
                    "S5_cwrf_notens_valid",
                    "merkle_proof_forgery",
                    vec![],
                    "OK",
                    &["rust", "wasm"],
                    None,
                    "valid multi-frame CWRF shard (tensors absent) emitted by build_shard_16kb",
                );
                // Header-derived padding slack flips (start, mid, end)
                for (lbl, off) in [
                    ("start", pad.start),
                    ("mid", (pad.start + pad.end) / 2),
                    ("end", pad.end - 1),
                ] {
                    check(
                        &mut cases,
                        &format!("S5_cwrf_notens_pad_{}", lbl),
                        "header_meta_padding_reserved",
                        vec![flip1(off, 0x01)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        None,
                        &format!(
                            "flip in header-derived {} [{}..{}) at off={}",
                            pad.name, pad.start, pad.end, off
                        ),
                    );
                }
                // Payload flips (frame 0 and frame 2)
                check(
                    &mut cases,
                    "S5_cwrf_notens_flip_frame0",
                    "structural_bitflip",
                    vec![flip1(64 + 10, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "1-bit flip inside frame 0 payload -> ERR_ROOT_MISMATCH",
                );
                let f2_off = u64::from_le_bytes(raw[footer_off + 2 * 44..footer_off + 2 * 44 + 8].try_into().unwrap()) as usize;
                check(
                    &mut cases,
                    "S5_cwrf_notens_flip_frame2",
                    "structural_bitflip",
                    vec![flip1(f2_off + 8, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "1-bit flip inside frame 2 payload -> ERR_ROOT_MISMATCH",
                );
                // Header, footer, trailer corruptions
                check(
                    &mut cases,
                    "S5_cwrf_notens_bad_start_magic",
                    "header_meta_padding_reserved",
                    vec![set_bytes(3, b"X")],
                    "ERR_BAD_MAGIC",
                    &["rust", "wasm"],
                    None,
                    "CWRF START magic corrupted to CWRX -> ERR_BAD_MAGIC",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_bad_ver",
                    "header_meta_padding_reserved",
                    vec![set_bytes(4, &[0x02])],
                    "ERR_UNSUPPORTED_VER",
                    &["rust", "wasm"],
                    None,
                    "CWRF version 2 -> ERR_UNSUPPORTED_VER",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_bad_align_log2",
                    "header_meta_padding_reserved",
                    vec![set_bytes(5, &[13])],
                    "ERR_NON_CANONICAL_FLAGS",
                    &["rust", "wasm"],
                    None,
                    "CWRF align_log2=13 (!=14) -> ERR_NON_CANONICAL_FLAGS",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_reserved_nz",
                    "header_meta_padding_reserved",
                    vec![set_bytes(60, &[0x01])],
                    "ERR_NON_CANONICAL_FLAGS",
                    &["rust", "wasm"],
                    None,
                    "CWRF header reserved u64 [56..64) non-zero -> ERR_NON_CANONICAL_FLAGS",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_swap_footer_leaves",
                    "merkle_proof_forgery",
                    vec![
                        set_bytes(footer_off + 12, &raw[footer_off + 44 + 12..footer_off + 44 + 44]),
                        set_bytes(footer_off + 44 + 12, &raw[footer_off + 12..footer_off + 44]),
                    ],
                    "ERR_ROOT_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "swapped footer leaf hashes between frame 0 and frame 1 -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_bad_eof_magic",
                    "header_meta_padding_reserved",
                    vec![set_bytes(raw.len() - 1, b"X")],
                    "ERR_CORRUPT_TRAILER",
                    &["rust", "wasm"],
                    None,
                    "CWRF EOF magic corrupted to CWRX -> ERR_CORRUPT_TRAILER",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_trunc_footer",
                    "prefix_truncation_sweep",
                    vec![truncate_to(raw.len() - 8)],
                    "ERR_CORRUPT_TRAILER",
                    &["rust", "wasm"],
                    None,
                    "CWRF truncated 8 bytes before EOF (EOF magic mismatch caught in trailer check) -> ERR_CORRUPT_TRAILER",
                );
                check(
                    &mut cases,
                    "S5_cwrf_notens_trunc_header",
                    "prefix_truncation_sweep",
                    vec![truncate_to(48)],
                    "ERR_TRUNCATED",
                    &["rust", "wasm"],
                    None,
                    "CWRF truncated inside 64-byte header (<76B) -> ERR_TRUNCATED",
                );
            }

            "cwrf_multi_with_tensors" => {
                let raw = &seed.raw;
                let frame_cnt = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
                let footer_off = u64::from_le_bytes(raw[48..56].try_into().unwrap()) as usize;
                let tdir_off = footer_off + frame_cnt * 44;
                let t0_off = u64::from_le_bytes(raw[tdir_off..tdir_off + 8].try_into().unwrap()) as usize;
                let t1_off = u64::from_le_bytes(raw[tdir_off + 48..tdir_off + 56].try_into().unwrap()) as usize;

                check(
                    &mut cases,
                    "S5_cwrf_tens_valid",
                    "merkle_proof_forgery",
                    vec![],
                    "OK",
                    &["rust", "wasm"],
                    None,
                    "valid multi-frame CWRF shard with 2 Plane C tensors emitted by build_shard_16kb",
                );
                // Flip in EVERY header-derived padding range (plane_a_pad, tensor0_pad, tensor1_pad)
                for pad in &seed.padding_ranges {
                    check(
                        &mut cases,
                        &format!("S5_cwrf_tens_{}_start", pad.name),
                        "header_meta_padding_reserved",
                        vec![flip1(pad.start, 0x01)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        None,
                        &format!(
                            "flip at start of header-derived {} [{}..{})",
                            pad.name, pad.start, pad.end
                        ),
                    );
                    check(
                        &mut cases,
                        &format!("S5_cwrf_tens_{}_end", pad.name),
                        "header_meta_padding_reserved",
                        vec![flip1(pad.end - 1, 0x80)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        None,
                        &format!(
                            "flip at end of header-derived {} [{}..{})",
                            pad.name, pad.start, pad.end
                        ),
                    );
                }
                // Payload flips in both tensors & TensorRef frame
                check(
                    &mut cases,
                    "S5_cwrf_tens_flip_t0_payload",
                    "structural_bitflip",
                    vec![flip1(t0_off + 16, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "1-bit flip inside Plane C tensor 0 payload -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwrf_tens_flip_t1_payload",
                    "structural_bitflip",
                    vec![flip1(t1_off + 50, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "1-bit flip inside Plane C tensor 1 payload -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwrf_tens_unaligned_plane_c",
                    "header_meta_padding_reserved",
                    vec![set_bytes(32, &[0x01])],
                    "ERR_UNALIGNED_ARENA",
                    &["rust", "wasm"],
                    None,
                    "header plane_c_off unaligned (% 16384 != 0) -> ERR_UNALIGNED_ARENA",
                );
                check(
                    &mut cases,
                    "S5_cwrf_tens_unaligned_t0_off",
                    "header_meta_padding_reserved",
                    vec![set_bytes(tdir_off, &[0x01])],
                    "ERR_UNALIGNED_ARENA",
                    &["rust", "wasm"],
                    None,
                    "footer tensor[0].offset unaligned -> ERR_UNALIGNED_ARENA",
                );
            }

            "cwsp_unsigned" => {
                let raw = &seed.raw;
                let state_off = u64::from_le_bytes(raw[80..88].try_into().unwrap()) as usize;

                check(
                    &mut cases,
                    "S5_cwsp_unsigned_valid",
                    "statepage_replay_rollback",
                    vec![],
                    "OK",
                    &["rust", "wasm"],
                    None,
                    "valid unsigned CWSP StatePage emitted by save_statepage_atomic_ext_opts",
                );
                // Flip in every header-derived padding range (hmac_slot_unused, page0_pad, plane_c_state_pad)
                for pad in &seed.padding_ranges {
                    check(
                        &mut cases,
                        &format!("S5_cwsp_unsigned_{}_start", pad.name),
                        "header_meta_padding_reserved",
                        vec![flip1(pad.start, 0x01)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        None,
                        &format!(
                            "flip at start of header-derived {} [{}..{}) -> ERR_NON_ZERO_PAD",
                            pad.name, pad.start, pad.end
                        ),
                    );
                    check(
                        &mut cases,
                        &format!("S5_cwsp_unsigned_{}_end", pad.name),
                        "header_meta_padding_reserved",
                        vec![flip1(pad.end - 1, 0x80)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        None,
                        &format!(
                            "flip at end of header-derived {} [{}..{}) -> ERR_NON_ZERO_PAD",
                            pad.name, pad.start, pad.end
                        ),
                    );
                }
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_reserved_76",
                    "header_meta_padding_reserved",
                    vec![set_bytes(76, &[0x01])],
                    "ERR_NON_CANONICAL_FLAGS",
                    &["rust", "wasm"],
                    None,
                    "CWSP reserved [76..80) non-zero -> ERR_NON_CANONICAL_FLAGS",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_reserved_306",
                    "header_meta_padding_reserved",
                    vec![set_bytes(306, &[0x01])],
                    "ERR_NON_CANONICAL_FLAGS",
                    &["rust", "wasm"],
                    None,
                    "CWSP reserved [306..308) non-zero -> ERR_NON_CANONICAL_FLAGS",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_payload_flip",
                    "statepage_replay_rollback",
                    vec![flip1(state_off + 32, 0x01)],
                    "ERR_STATEPAGE_HASH_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "1-bit flip in unsigned CWSP state payload -> ERR_STATEPAGE_HASH_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_bad_model_hex",
                    "statepage_replay_rollback",
                    vec![set_bytes(96, b"Z")],
                    "ERR_INVALID_CONTRACT",
                    &["rust", "wasm"],
                    None,
                    "non-hex byte in model_sha on unsigned CWSP -> ERR_INVALID_CONTRACT",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_hmac_flag_1_nokey",
                    "cid_hmac_tamper_precedence",
                    vec![set_bytes(75, &[0x01])],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "unsigned CWSP with hmac_flag flipped 0->1 and no key -> ERR_AUTH_MAC_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_hmac_flag_2_nokey",
                    "cid_hmac_tamper_precedence",
                    vec![set_bytes(75, &[0x02])],
                    "ERR_NON_CANONICAL_FLAGS",
                    &["rust", "wasm"],
                    None,
                    "unsigned CWSP with hmac_flag=2 and no key -> ERR_NON_CANONICAL_FLAGS",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_verified_with_key",
                    "cid_hmac_tamper_precedence",
                    vec![],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "unsigned CWSP (hmac_flag=0) rejected when caller supplies an HMAC key -> ERR_AUTH_MAC_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_bad_meta_magic",
                    "header_meta_padding_reserved",
                    vec![set_bytes(64, b"CWXX")],
                    "ERR_BAD_MAGIC",
                    &["rust", "wasm"],
                    None,
                    "CWSP metadata magic corrupted -> ERR_BAD_MAGIC",
                );
                check(
                    &mut cases,
                    "S5_cwsp_unsigned_trunc",
                    "prefix_truncation_sweep",
                    vec![truncate_to(16000)],
                    "ERR_TRUNCATED",
                    &["rust", "wasm"],
                    None,
                    "CWSP truncated below PAGE_ALIGN + 94 -> ERR_TRUNCATED",
                );
            }

            "cwsp_hmac" => {
                let raw = &seed.raw;
                let state_off = u64::from_le_bytes(raw[80..88].try_into().unwrap()) as usize;
                let footer_off = u64::from_le_bytes(raw[48..56].try_into().unwrap()) as usize;
                let wrong_key = b"wrong-hmac-key-for-cowrie-phase2";

                check(
                    &mut cases,
                    "S5_cwsp_hmac_valid",
                    "cid_hmac_tamper_precedence",
                    vec![],
                    "OK",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "valid HMAC-SHA256 signed CWSP StatePage verified with matching key -> OK",
                );
                check(
                    &mut cases,
                    "S5_cwsp_hmac_no_key",
                    "cid_hmac_tamper_precedence",
                    vec![],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    None,
                    "signed CWSP verified without HMAC key -> ERR_AUTH_MAC_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_hmac_wrong_key",
                    "cid_hmac_tamper_precedence",
                    vec![],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    Some(wrong_key),
                    "signed CWSP verified with wrong HMAC key -> ERR_AUTH_MAC_MISMATCH",
                );
                // 307/308 HMAC boundary
                check(
                    &mut cases,
                    "S5_cwsp_hmac_flip_byte_307",
                    "cid_hmac_tamper_precedence",
                    vec![flip1(307, 0x01)],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "flip at byte 307 (last byte covered by HMAC) precedes reserved-flags check -> ERR_AUTH_MAC_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_hmac_flip_byte_308",
                    "cid_hmac_tamper_precedence",
                    vec![flip1(308, 0x01)],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "flip at byte 308 (first byte of 32-byte HMAC tag) -> ERR_AUTH_MAC_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_hmac_double_fault_model_and_mac",
                    "cid_hmac_tamper_precedence",
                    vec![set_bytes(96, b"Z"), flip1(308, 0x01)],
                    "ERR_AUTH_MAC_MISMATCH",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "double fault (non-hex model_sha at byte 96 + MAC flip at 308) -> ERR_AUTH_MAC_MISMATCH precedes contract error",
                );
                // Header-derived padding flips on signed CWSP (with matching key)
                for pad in &seed.padding_ranges {
                    check(
                        &mut cases,
                        &format!("S5_cwsp_hmac_{}_start", pad.name),
                        "header_meta_padding_reserved",
                        vec![flip1(pad.start, 0x01)],
                        "ERR_NON_ZERO_PAD",
                        &["rust", "wasm"],
                        Some(TEST_HMAC_KEY),
                        &format!(
                            "signed CWSP (valid HMAC): flip in header-derived {} [{}..{}) -> ERR_NON_ZERO_PAD",
                            pad.name, pad.start, pad.end
                        ),
                    );
                }
                check(
                    &mut cases,
                    "S5_cwsp_hmac_payload_flip",
                    "statepage_replay_rollback",
                    vec![flip1(state_off + 10, 0x01)],
                    "ERR_STATEPAGE_HASH_MISMATCH",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "signed CWSP (valid HMAC): 1-bit flip in state payload -> ERR_STATEPAGE_HASH_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwsp_hmac_footer_tlen_corrupt",
                    "header_meta_padding_reserved",
                    vec![flip1(footer_off + 8, 0x01)],
                    "ERR_CORRUPT_TRAILER",
                    &["rust", "wasm"],
                    Some(TEST_HMAC_KEY),
                    "signed CWSP (valid HMAC): Plane D footer tensor len mismatch -> ERR_CORRUPT_TRAILER",
                );
            }

            "cwal_4rec_tombstone" => {
                let raw = &seed.raw;
                let (_pads, recs) = derive_cwal_layout(raw);
                assert_eq!(recs.len(), 4);
                let (r0_off, _, r0_plen) = recs[0];
                let (r1_off, _, _r1_plen) = recs[1];
                let (r2_off, r2_kind, _r2_plen) = recs[2];
                let (r3_off, _, r3_plen) = recs[3];
                assert_eq!(r2_kind, 1, "record 2 must be tombstone");

                check(
                    &mut cases,
                    "S5_cwal_valid",
                    "wal_replay_corruption",
                    vec![],
                    "OK",
                    &["rust"],
                    None,
                    "valid 4-record CWAL log (3 frames + 1 tombstone) emitted by WalStore",
                );
                // Header-derived record reserved slack flips (rec0 and tombstone rec2)
                for pad in &seed.padding_ranges {
                    if pad.name == "rec0_reserved" || pad.name == "rec2_reserved" {
                        check(
                            &mut cases,
                            &format!("S5_cwal_{}_flip", pad.name),
                            "wal_replay_corruption",
                            vec![flip1(pad.start, 0x01)],
                            "ERR_CORRUPT_TRAILER",
                            &["rust"],
                            None,
                            &format!(
                                "flip in CWLR {} slack [{}..{}) -> ERR_CORRUPT_TRAILER",
                                pad.name, pad.start, pad.end
                            ),
                        );
                    }
                }
                check(
                    &mut cases,
                    "S5_cwal_bad_magic",
                    "wal_replay_corruption",
                    vec![set_bytes(3, b"X")],
                    "ERR_BAD_MAGIC",
                    &["rust"],
                    None,
                    "CWAL header magic corrupted to CWAX -> ERR_BAD_MAGIC",
                );
                check(
                    &mut cases,
                    "S5_cwal_bad_ver",
                    "wal_replay_corruption",
                    vec![set_bytes(4, &[9, 0, 0, 0])],
                    "ERR_UNSUPPORTED_VER",
                    &["rust"],
                    None,
                    "CWAL header version 9 -> ERR_UNSUPPORTED_VER",
                );
                check(
                    &mut cases,
                    "S5_cwal_bad_genesis_prefix",
                    "wal_replay_corruption",
                    vec![flip1(8, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust"],
                    None,
                    "FINDING-06 regression: CWAL header genesis digest prefix corrupted -> ERR_ROOT_MISMATCH (wal.rs)",
                );
                check(
                    &mut cases,
                    "S5_cwal_bad_rec_magic",
                    "wal_replay_corruption",
                    vec![set_bytes(r1_off + 3, b"X")],
                    "ERR_CORRUPT_TRAILER",
                    &["rust"],
                    None,
                    "CWLR record 1 magic corrupted to CWLX -> ERR_CORRUPT_TRAILER",
                );
                check(
                    &mut cases,
                    "S5_cwal_midlog_payload_flip",
                    "wal_replay_corruption",
                    vec![flip1(r0_off + 52 + r0_plen - 1, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust"],
                    None,
                    "mid-log 1-bit flip in record 0 payload -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwal_tombstone_payload_flip",
                    "wal_replay_corruption",
                    vec![flip1(r2_off + 52 + 10, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust"],
                    None,
                    "mid-log 1-bit flip in tombstone record 2 CID payload -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwal_seq_gap",
                    "wal_replay_corruption",
                    vec![set_bytes(r1_off + 8, &2u64.to_le_bytes())],
                    "ERR_ROOT_MISMATCH",
                    &["rust"],
                    None,
                    "sequence gap on record 1 (seq 1->2) -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwal_prev_hash_corrupt",
                    "wal_replay_corruption",
                    vec![flip1(r1_off + 20, 0x01)],
                    "ERR_ROOT_MISMATCH",
                    &["rust"],
                    None,
                    "corrupted prev_hash on record 1 -> ERR_ROOT_MISMATCH",
                );
                check(
                    &mut cases,
                    "S5_cwal_plen_u32_max",
                    "wal_replay_corruption",
                    vec![set_bytes(r1_off + 16, &u32::MAX.to_le_bytes())],
                    "ERR_TRUNCATED",
                    &["rust"],
                    None,
                    "record 1 plen=0xFFFFFFFF length lie -> ERR_TRUNCATED",
                );
                // Re-hashed bad kind=3 on final record so hash chain passes and kind validator triggers ERR_INVALID_CONTRACT!
                let mut r3_bad_kind = raw[r3_off..r3_off + 52 + r3_plen].to_vec();
                r3_bad_kind[4] = 3; // invalid kind=3
                let r3_bad_hash = sha256(&r3_bad_kind);
                check(
                    &mut cases,
                    "S5_cwal_bad_kind_3_rehashed",
                    "wal_replay_corruption",
                    vec![
                        set_bytes(r3_off + 4, &[3]),
                        set_bytes(r3_off + 52 + r3_plen, &r3_bad_hash),
                    ],
                    "ERR_INVALID_CONTRACT",
                    &["rust"],
                    None,
                    "record 3 kind=3 with valid SHA-256 record_hash reaches kind validation -> ERR_INVALID_CONTRACT",
                );
                check(
                    &mut cases,
                    "S5_cwal_torn_tail_mid_rec3",
                    "wal_replay_corruption",
                    vec![truncate_to(r3_off + 40)],
                    "ERR_TRUNCATED",
                    &["rust"],
                    None,
                    "torn tail cutting mid-record 3 under strict replay (recover_torn_tail=false) -> ERR_TRUNCATED",
                );
                check(
                    &mut cases,
                    "S5_cwal_zero_filled_tail",
                    "wal_replay_corruption",
                    vec![insert_at(raw.len(), &[0u8; 64])],
                    "ERR_CORRUPT_TRAILER",
                    &["rust"],
                    None,
                    "64-byte all-zero tail appended under strict replay (recover_torn_tail=false) -> ERR_CORRUPT_TRAILER",
                );
                // Clean truncation at exact record-2 boundary (drops tombstone + record 3!)
                // Empirically demonstrates Part B Class 12 / Open Decision #2: trailing rollback is undetectable without external head_seq!
                check(
                    &mut cases,
                    "S5_cwal_trailing_rollback_boundary",
                    "wal_replay_corruption",
                    vec![truncate_to(r2_off)],
                    "OK",
                    &["rust"],
                    None,
                    "FINDING-05: truncating CWAL cleanly at record 2 boundary (dropping tombstone+rec3) is ACCEPTED without an external head_seq anchor",
                );
            }

            other => panic!("unhandled container seed {}", other),
        }
    }

    // Check uniqueness against existing manifests
    let mut seen: HashSet<String> = HashSet::new();
    let out_path = root.join("harness/cases/09_step5_containers.jsonl");
    let mut f = std::fs::File::create(&out_path).unwrap();
    for c in &cases {
        assert!(seen.insert(c.id.clone()), "duplicate Step 5 case id {}", c.id);
        writeln!(f, "{}", c.to_jsonl()).unwrap();
    }
    println!(
        "wrote {} ({} cases across {} container builders) and {}",
        out_path.display(),
        cases.len(),
        seeds.len(),
        prov_path.display()
    );
}
