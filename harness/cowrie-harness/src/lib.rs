//! Cowrie adversarial differential harness library.

pub mod abi;
pub mod adapters;
pub mod alloc_count;
pub mod builders;
pub mod json;
pub mod manifest;
pub mod ops;
pub mod oracle;
pub mod runner;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOC: crate::alloc_count::CountingAlloc = crate::alloc_count::CountingAlloc;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::abi::AbiTable;
    use crate::manifest::parse_jsonl_str;
    use crate::ops::{derive_bytes, encode_hex, Op, OpKind};
    use crate::oracle::{Oracle, Outcome};
    use crate::runner::{run_cases, CaseStatus, RunOptions};

    fn repo_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn step0_err_codes_json_covers_every_lib_rs_variant() {
        let root = repo_root();
        let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
        let lib_rs = std::fs::read_to_string(root.join("crates/cowrie-core/src/lib.rs")).unwrap();

        let start = lib_rs.find("pub enum CowrieError").expect("CowrieError enum");
        let body_start = lib_rs[start..].find('{').unwrap() + start + 1;
        let body_end = lib_rs[body_start..].find('}').unwrap() + body_start;
        let variants: Vec<String> = lib_rs[body_start..body_end]
            .lines()
            .map(|l| l.split("//").next().unwrap().trim().trim_end_matches(',').to_string())
            .filter(|l| !l.is_empty())
            .collect();

        assert_eq!(variants.len(), abi.entries.len(), "variant count mismatch");
        for v in &variants {
            assert!(
                abi.entries.iter().any(|e| &e.variant == v),
                "missing CowrieError variant '{}' in harness/err_codes.json",
                v
            );
        }
    }

    #[test]
    fn step1_all_eight_ops_derive_expected_bytes() {
        // flip
        let out = derive_bytes(
            "00ff10",
            &[Op {
                op: OpKind::Flip,
                off: Some(1),
                len: Some(1),
                val: Some(vec![0x01]),
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x00, 0xfe, 0x10]);

        // set
        let out = derive_bytes(
            "01020304",
            &[Op {
                op: OpKind::Set,
                off: Some(1),
                len: Some(2),
                val: Some(vec![0xaa, 0xbb]),
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0xaa, 0xbb, 0x04]);

        // insert
        let out = derive_bytes(
            "0104",
            &[Op {
                op: OpKind::Insert,
                off: Some(1),
                len: None,
                val: Some(vec![0x02, 0x03]),
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0x02, 0x03, 0x04]);

        // delete
        let out = derive_bytes(
            "01020304",
            &[Op {
                op: OpKind::Delete,
                off: Some(1),
                len: Some(2),
                val: None,
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0x04]);

        // truncate
        let out = derive_bytes(
            "0102030405",
            &[Op {
                op: OpKind::Truncate,
                off: Some(0),
                len: Some(3),
                val: None,
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0x02, 0x03]);

        // splice
        let out = derive_bytes(
            "01020304",
            &[Op {
                op: OpKind::Splice,
                off: Some(1),
                len: Some(2),
                val: Some(vec![0xde, 0xad, 0xbe]),
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0xde, 0xad, 0xbe, 0x04]);

        // repeat
        let out = derive_bytes(
            "434f5752010201000000",
            &[Op {
                op: OpKind::Repeat,
                off: Some(9),
                len: Some(3),
                val: Some(vec![0x07, 0x01]),
            }],
        )
        .unwrap();
        assert_eq!(encode_hex(&out), "434f5752010201000007010701070100");

        // permute (swap two 2-byte chunks)
        let out = derive_bytes(
            "01610162",
            &[Op {
                op: OpKind::Permute,
                off: Some(0),
                len: Some(4),
                val: Some(vec![0x01, 0x00]),
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x01, 0x62, 0x01, 0x61]);

        // permute (reverse bytes when val omitted)
        let out = derive_bytes(
            "01020304",
            &[Op {
                op: OpKind::Permute,
                off: Some(0),
                len: Some(4),
                val: None,
            }],
        )
        .unwrap();
        assert_eq!(out, vec![0x04, 0x03, 0x02, 0x01]);
    }

    struct MockOracle {
        name: &'static str,
        outcome: Outcome,
    }
    impl Oracle for MockOracle {
        fn name(&self) -> &'static str {
            self.name
        }
        fn eval(&self, _bytes: &[u8]) -> Outcome {
            self.outcome.clone()
        }
    }

    #[test]
    fn step1_runner_detects_disagreement_and_unavailable_is_never_pass() {
        let root = repo_root();
        let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
        let manifest = r#"
{"id":"T01_agree","cls":"test","seed_hex":"434f5752010201000040","ops":[],"expect":{"code":"ERR_BAD_MAGIC"},"oracles":["rust","py"],"max_allocs":null,"note":"both return 2"}
{"id":"T02_disagree","cls":"test","seed_hex":"434f5752010201000040","ops":[],"expect":{"code":"ERR_BAD_MAGIC"},"oracles":["rust","py"],"max_allocs":null,"note":"py differs"}
"#;
        let cases = parse_jsonl_str(manifest, "inline", &abi).unwrap();
        assert_eq!(cases.len(), 2);

        // Agreement case
        let oracles_ok: Vec<Box<dyn Oracle>> = vec![
            Box::new(MockOracle { name: "rust", outcome: Outcome::err(2) }),
            Box::new(MockOracle { name: "py", outcome: Outcome::err(2) }),
        ];
        let sum_ok = run_cases(&cases[..1], &oracles_ok, &abi, &RunOptions::default()).unwrap();
        assert!(sum_ok.is_clean());
        assert_eq!(sum_ok.exit_code(), 0);

        // Disagreement case -> non-zero exit code 1
        let oracles_diff: Vec<Box<dyn Oracle>> = vec![
            Box::new(MockOracle { name: "rust", outcome: Outcome::err(2) }),
            Box::new(MockOracle { name: "py", outcome: Outcome::err(3) }),
        ];
        let sum_diff = run_cases(&cases[1..], &oracles_diff, &abi, &RunOptions::default()).unwrap();
        assert!(!sum_diff.is_clean());
        assert_eq!(sum_diff.reports[0].status, CaseStatus::Disagree);
        assert_eq!(sum_diff.exit_code(), 1);

        // Unavailable oracle -> UNAVAILABLE (never PASS), non-zero exit code 2
        let oracles_unavail: Vec<Box<dyn Oracle>> = vec![
            Box::new(MockOracle { name: "rust", outcome: Outcome::err(2) }),
            Box::new(MockOracle { name: "py", outcome: Outcome::unavailable() }),
        ];
        let sum_un = run_cases(&cases[..1], &oracles_unavail, &abi, &RunOptions::default()).unwrap();
        assert!(!sum_un.is_clean());
        assert_eq!(sum_un.reports[0].status, CaseStatus::Unavailable);
        assert_eq!(sum_un.exit_code(), 2);
    }

    #[test]
    fn step2_three_real_adapters_agree_and_missing_toolchain_is_unavailable() {
        use crate::adapters::{PythonOracle, RustOracle, WasmOracle};
        use crate::ops::decode_hex;

        let root = repo_root();
        let rust = RustOracle::new();
        let py = PythonOracle::new(&root);
        let wasm = WasmOracle::new(&root);

        assert!(rust.is_available());
        assert!(py.is_available(), "py oracle unavailable: {}", py.detail());
        assert!(wasm.is_available(), "wasm oracle unavailable: {}", wasm.detail());

        // 1. Valid canonical fixint 0 (`434f5752010201000040`) -> all 3 accept, rust/py/wasm match exact CID
        let ok_frame = decode_hex("434f5752010201000040").unwrap();
        let r_ok = rust.eval(&ok_frame);
        let p_ok = py.eval(&ok_frame);
        let w_ok = wasm.eval(&ok_frame);
        assert_eq!(r_ok.code, Some(0));
        assert_eq!(p_ok.code, Some(0));
        assert_eq!(w_ok.code, Some(0));
        assert!(r_ok.cid.is_some());
        assert_eq!(r_ok.cid, p_ok.cid);
        assert_eq!(r_ok.cid, w_ok.cid);
        assert_eq!(r_ok.bytes.as_deref(), Some(ok_frame.as_slice()));
        assert_eq!(w_ok.bytes.as_deref(), Some(ok_frame.as_slice()));

        // 2. -0.0 float (`N07_neg_zero_float`) -> all 3 reject with ERR_NON_CANONICAL_FLOAT (8)
        let neg_zero = decode_hex("434f57520102010000040000000000000080").unwrap();
        assert_eq!(rust.eval(&neg_zero).code, Some(8));
        assert_eq!(py.eval(&neg_zero).code, Some(8));
        assert_eq!(wasm.eval(&neg_zero).code, Some(8));

        // 3. Bad header flags (`N03_nonzero_flags`) -> all 3 reject with ERR_NON_CANONICAL_FLAGS (4)
        let bad_flags = decode_hex("434f5752010201010040").unwrap();
        assert_eq!(rust.eval(&bad_flags).code, Some(4));
        assert_eq!(py.eval(&bad_flags).code, Some(4));
        assert_eq!(wasm.eval(&bad_flags).code, Some(4));

        // 4. Absent WASM artifact MUST report UNAVAILABLE (code: None), NEVER PASS
        let saved = std::env::var("COWRIE_WASM_PATH").ok();
        std::env::set_var("COWRIE_WASM_PATH", "/nonexistent/missing_cowrie_core.wasm");
        let missing_wasm = WasmOracle::new(&root);
        match saved {
            Some(v) => std::env::set_var("COWRIE_WASM_PATH", v),
            None => std::env::remove_var("COWRIE_WASM_PATH"),
        }
        assert!(!missing_wasm.is_available());
        let out_missing = missing_wasm.eval(&ok_frame);
        assert!(out_missing.is_unavailable());
        assert_eq!(out_missing, Outcome::unavailable());
    }

    #[test]
    fn step3_manifest_has_at_least_60_cases_preserves_ported_ids_and_passes_all_oracles() {
        use std::collections::HashSet;
        use crate::adapters::{PythonOracle, RustOracle, WasmOracle};
        use crate::manifest::load_manifest_path;

        let root = repo_root();
        let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
        let cases = load_manifest_path(&root.join("harness/cases"), &abi).unwrap();
        assert!(cases.len() >= 60, "expected >=60 cases, got {}", cases.len());

        let ids: HashSet<&str> = cases.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids.len(), cases.len(), "duplicate case IDs in harness/cases");

        // All 34 ported vector IDs must be preserved verbatim
        let required_ported = [
            "N01_bad_magic", "N02_bad_version", "N03_nonzero_flags", "N04_noncanon_fixint",
            "N05_noncanon_uint", "N06_nonminimal_varint", "N07_neg_zero_float", "N08_noncanon_nan",
            "N09_unsorted_dict", "N10_unsorted_map_keys", "N11_reserved_tag", "N12_trailing_bytes",
            "D01_depth_500_bomb", "D02_depth_65_edge", "D03_arr_oom_1B", "D04_map_oom_500M",
            "D05_dict_oom_1B", "D06_overlong_utf8", "D07_surrogate_utf8", "D08_varint_overflow",
            "C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09",
            "CT00", "CT01", "CT02", "CT03",
        ];
        for id in required_ported {
            assert!(ids.contains(id), "missing ported case id '{}'", id);
        }

        // Run entire manifest across all 3 real adapters (Rust, Python, WASM)
        let oracles: Vec<Box<dyn Oracle>> = vec![
            Box::new(RustOracle::new()),
            Box::new(PythonOracle::new(&root)),
            Box::new(WasmOracle::new(&root)),
        ];
        let summary = run_cases(&cases, &oracles, &abi, &RunOptions::default()).unwrap();
        assert!(
            summary.is_clean(),
            "harness run not clean: pass={} disagree={} expect_fail={} alloc_fail={} unavail={}",
            summary.passed,
            summary.disagreed,
            summary.expect_failed,
            summary.alloc_failed,
            summary.unavailable_cases
        );
        assert_eq!(summary.exit_code(), 0);
    }

    #[test]
    fn step9_failure_semantics_disagree_unavailable_and_every_failure_names_case() {
        use crate::runner::{print_failures, print_table, write_witnesses};

        let root = repo_root();
        let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
        let manifest = r#"
{"id":"F_DISAGREE_CID","cls":"test","seed_hex":"434f5752010201000040","ops":[],"expect":{"accept":true},"oracles":["rust","py"],"max_allocs":null,"note":"cid disagree"}
{"id":"F_UNAVAIL_ORACLE","cls":"test","seed_hex":"434f5752010201000040","ops":[],"expect":{"code":"ERR_BAD_MAGIC"},"oracles":["rust","wasm"],"max_allocs":null,"note":"missing wasm"}
{"id":"F_EXPECT_FAIL","cls":"test","seed_hex":"434f5752010201000040","ops":[],"expect":{"code":"ERR_BAD_MAGIC"},"oracles":["rust"],"max_allocs":null,"note":"expect fail"}
"#;
        let cases = parse_jsonl_str(manifest, "inline", &abi).unwrap();
        let witness = Path::new("/tmp/test_cowrie_witnesses.jsonl");

        // 1. DISAGREE must print case id, each oracle's (code, cid) tuple, and witness path
        let cid_a = [0x11u8; 34];
        let cid_b = [0x22u8; 34];
        let oracles_disagree: Vec<Box<dyn Oracle>> = vec![
            Box::new(MockOracle {
                name: "rust",
                outcome: Outcome::ok(Some(cid_a), None),
            }),
            Box::new(MockOracle {
                name: "py",
                outcome: Outcome::ok(Some(cid_b), None),
            }),
        ];
        let sum_dis = run_cases(&cases[0..1], &oracles_disagree, &abi, &RunOptions::default()).unwrap();
        assert_eq!(sum_dis.exit_code(), 1);
        let mut buf = Vec::new();
        print_table(&mut buf, &sum_dis, &abi, false, Some(witness)).unwrap();
        let out = String::from_utf8(buf).unwrap();
        assert!(out.contains("FAIL [DISAGREE] case=F_DISAGREE_CID"), "missing case id: {}", out);
        assert!(
            out.contains(&format!("rust=(code=OK(0), cid={})", encode_hex(&cid_a))),
            "missing rust (code, cid) tuple: {}",
            out
        );
        assert!(
            out.contains(&format!("py=(code=OK(0), cid={})", encode_hex(&cid_b))),
            "missing py (code, cid) tuple: {}",
            out
        );
        assert!(
            out.contains("witness=/tmp/test_cowrie_witnesses.jsonl"),
            "missing witness path: {}",
            out
        );
        let mut wbuf = Vec::new();
        write_witnesses(&mut wbuf, &sum_dis, &cases[0..1], &abi).unwrap();
        let wtxt = String::from_utf8(wbuf).unwrap();
        assert!(wtxt.contains("\"id\":\"F_DISAGREE_CID\""));
        assert!(wtxt.contains(&encode_hex(&cid_a)));
        assert!(wtxt.contains(&encode_hex(&cid_b)));

        // 2. UNAVAILABLE from required oracle must exit 2, name the oracle, and name the case
        struct UnavailOracle(&'static str, &'static str);
        impl Oracle for UnavailOracle {
            fn name(&self) -> &'static str {
                self.0
            }
            fn eval(&self, _bytes: &[u8]) -> Outcome {
                Outcome::unavailable()
            }
            fn is_available(&self) -> bool {
                false
            }
            fn detail(&self) -> String {
                self.1.to_string()
            }
        }
        let oracles_unavail: Vec<Box<dyn Oracle>> = vec![
            Box::new(MockOracle {
                name: "rust",
                outcome: Outcome::err(2),
            }),
            Box::new(UnavailOracle("wasm", "WASM artifact absent")),
        ];
        let sum_un = run_cases(&cases[1..2], &oracles_unavail, &abi, &RunOptions::default()).unwrap();
        assert_eq!(sum_un.exit_code(), 2);
        let mut fbuf = Vec::new();
        print_failures(&mut fbuf, &sum_un, &abi, Some(witness)).unwrap();
        let fout = String::from_utf8(fbuf).unwrap();
        assert!(
            fout.contains("UNAVAILABLE REQUIRED ORACLE: wasm"),
            "missing oracle name in summary: {}",
            fout
        );
        assert!(
            fout.contains("FAIL [UNAVAILABLE] case=F_UNAVAIL_ORACLE"),
            "missing case id in UNAVAILABLE output: {}",
            fout
        );
        assert!(
            fout.contains("WASM artifact absent"),
            "missing detail in UNAVAILABLE output: {}",
            fout
        );

        // 3. EXPECT_FAIL names the case id and witness path
        let oracles_exp: Vec<Box<dyn Oracle>> = vec![Box::new(MockOracle {
            name: "rust",
            outcome: Outcome::err(1),
        })];
        let sum_exp = run_cases(&cases[2..3], &oracles_exp, &abi, &RunOptions::default()).unwrap();
        assert_eq!(sum_exp.exit_code(), 1);
        let mut ebuf = Vec::new();
        print_failures(&mut ebuf, &sum_exp, &abi, Some(witness)).unwrap();
        let eout = String::from_utf8(ebuf).unwrap();
        assert!(eout.contains("FAIL [EXPECT_FAIL] case=F_EXPECT_FAIL"));
        assert!(eout.contains("rust=(code=ERR_TRUNCATED(1), cid=none)"));
        assert!(eout.contains("witness=/tmp/test_cowrie_witnesses.jsonl"));

        // 4. Filter excluding all oracles for a case fails UNAVAILABLE naming case + required oracles
        let sum_empty = run_cases(
            &cases[2..3],
            &oracles_exp,
            &abi,
            &RunOptions {
                oracle_filter: Some(vec!["wasm".to_string()]),
                verbose: false,
            },
        )
        .unwrap();
        assert_eq!(sum_empty.exit_code(), 2);
        let mut mbuf = Vec::new();
        print_failures(&mut mbuf, &sum_empty, &abi, Some(witness)).unwrap();
        let mout = String::from_utf8(mbuf).unwrap();
        assert!(mout.contains("FAIL [UNAVAILABLE] case=F_EXPECT_FAIL"));
        assert!(mout.contains("NO_ORACLE_SELECTED"));

        // 5. Malformed op in manifest names the failing case id
        let bad_manifest = r#"{"id":"F_BAD_OP","cls":"test","seed_hex":"00","ops":[{"op":"bogus"}],"expect":{"code":"ERR_TRUNCATED"}}"#;
        let err = parse_jsonl_str(bad_manifest, "inline", &abi).unwrap_err();
        assert!(err.contains("F_BAD_OP"), "parse error must name case id: {}", err);
    }

    #[test]
    fn step4_generators_and_key_count_escape_allocation_boundary() {
        use crate::adapters::RustOracle;
        use crate::alloc_count::measure_allocs;
        use crate::manifest::load_manifest_path;

        let root = repo_root();
        let abi = AbiTable::load(&root.join("harness/err_codes.json")).unwrap();
        let cases = load_manifest_path(&root.join("harness/cases"), &abi).unwrap();

        // Target >= 450 total cases
        assert!(cases.len() >= 450, "expected >=450 total cases, got {}", cases.len());

        // All 256 tag bytes must be present
        for tag in 0u8..=255 {
            let expected_id = format!("TAG_{:02x}", tag);
            assert!(
                cases.iter().any(|c| c.id == expected_id),
                "missing per-tag boundary case {}",
                expected_id
            );
        }

        // Key-count escape: assert EXACT allocation counting on 255 / 256 / 257 keys
        let rust = RustOracle::new();
        let find_case = |id: &str| {
            cases
                .iter()
                .find(|c| c.id == id)
                .unwrap_or_else(|| panic!("missing case {}", id))
        };

        let p255 = find_case("KE_keys_255_zero_alloc").derive_payload().unwrap();
        let p256 = find_case("KE_keys_256_zero_alloc").derive_payload().unwrap();
        let p257 = find_case("KE_keys_257_heap_escape").derive_payload().unwrap();

        let (o255, a255) = measure_allocs(|| rust.eval(&p255));
        let (o256, a256) = measure_allocs(|| rust.eval(&p256));
        let (o257, a257) = measure_allocs(|| rust.eval(&p257));

        assert_eq!(o255.code, Some(0));
        assert_eq!(o256.code, Some(0));
        assert_eq!(o257.code, Some(0));
        assert_eq!(a255, 0, "255 keys must stay zero-alloc, got {}", a255);
        assert_eq!(a256, 0, "256 keys must stay zero-alloc, got {}", a256);
        assert!(
            a257 >= 1 && a257 <= 4,
            "257 keys must open bounded heap path (1..=4 allocs), got {}",
            a257
        );
        assert_eq!(a257, 2, "expected exact 2 heap allocs at 257 keys (KeyLenStore + KeyBitset), got {}", a257);

        // Verify min_allocs enforcement fails if 256-key zero-alloc case demanded min_allocs=1
        let mut fake_min = find_case("KE_keys_256_zero_alloc").clone();
        fake_min.oracles = vec!["rust".to_string()];
        fake_min.min_allocs = Some(1);
        fake_min.max_allocs = None;
        let oracles_rust: Vec<Box<dyn Oracle>> = vec![Box::new(RustOracle::new())];
        let sum_min = run_cases(&[fake_min], &oracles_rust, &abi, &RunOptions::default()).unwrap();
        assert_eq!(sum_min.reports[0].status, CaseStatus::AllocFail);
        assert_eq!(sum_min.exit_code(), 1);

        // Verify max_allocs enforcement fails if 257-key heap-escape case demanded max_allocs=0
        let mut fake_max = find_case("KE_keys_257_heap_escape").clone();
        fake_max.oracles = vec!["rust".to_string()];
        fake_max.min_allocs = None;
        fake_max.max_allocs = Some(0);
        let sum_max = run_cases(&[fake_max], &oracles_rust, &abi, &RunOptions::default()).unwrap();
        assert_eq!(sum_max.reports[0].status, CaseStatus::AllocFail);
        assert_eq!(sum_max.exit_code(), 1);
    }

    #[test]
    fn step5_container_builders_are_deterministic_and_cover_all_three_formats() {
        use std::collections::HashSet;
        use crate::adapters::RustOracle;
        use crate::builders::{build_all_container_seeds, compress_zeros_to_seed_and_ops};
        use crate::oracle::EvalContext;

        let root = repo_root();
        let seeds = build_all_container_seeds();
        assert_eq!(seeds.len(), 5, "expected 5 container seeds");

        let containers: HashSet<&str> = seeds.iter().map(|s| s.container.as_str()).collect();
        for req in ["cwrf", "cwsp", "cwal"] {
            assert!(containers.contains(req), "missing container builder for {}", req);
        }

        let prov_text = std::fs::read_to_string(root.join("harness/container_provenance.jsonl"))
            .expect("read harness/container_provenance.jsonl");
        let prov_lines: Vec<&str> = prov_text.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(prov_lines.len(), seeds.len());

        let rust = RustOracle::new();
        for (s, line) in seeds.iter().zip(prov_lines.iter()) {
            assert!(!s.padding_ranges.is_empty(), "{} must expose header-derived padding ranges", s.seed_id);
            assert_eq!(
                s.provenance_json_line(),
                *line,
                "builder {} provenance drifted from harness/container_provenance.jsonl",
                s.seed_id
            );
            let (sh, ops) = compress_zeros_to_seed_and_ops(&s.raw);
            assert_eq!(derive_bytes(&sh, &ops).unwrap(), s.raw);
            let ctx = EvalContext {
                container: Some(s.container.as_str()),
                hmac_key: s.hmac_key.as_deref(),
            };
            let out = rust.eval_with_ctx(&s.raw, &ctx);
            assert_eq!(out.code, Some(0), "valid container seed {} rejected: {:?}", s.seed_id, out);
        }
    }
}
