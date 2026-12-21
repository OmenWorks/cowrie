//! Differential runner: evaluates manifest cases across oracles, checks agreement + expectations + alloc budgets,
//! prints a structured agreement table, and emits optional JSONL witnesses on divergence.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

use crate::abi::AbiTable;
use crate::alloc_count::measure_allocs;
use crate::json::escape_json_str;
use crate::manifest::Case;
use crate::ops::encode_hex;
use crate::oracle::{outcome_matches_expect, outcomes_agree, EvalContext, Oracle, Outcome};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaseStatus {
    Pass,
    Disagree,
    ExpectFail,
    Unavailable,
    AllocFail,
}

#[derive(Clone, Debug)]
pub struct CaseReport {
    pub id: String,
    pub cls: String,
    pub status: CaseStatus,
    pub input_len: usize,
    pub expected_desc: String,
    pub outcomes: Vec<(String, Outcome)>,
    pub rust_allocs: Option<usize>,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct OracleStats {
    pub requested: usize,
    pub evaluated: usize,
    pub agreed: usize,
    pub disagreed: usize,
    pub unavailable: usize,
}

#[derive(Clone, Debug)]
pub struct RunSummary {
    pub oracle_order: Vec<String>,
    pub oracle_details: BTreeMap<String, String>,
    pub reports: Vec<CaseReport>,
    pub per_class_counts: BTreeMap<String, usize>,
    pub per_class_pass: BTreeMap<String, usize>,
    pub per_oracle: BTreeMap<String, OracleStats>,
    pub passed: usize,
    pub disagreed: usize,
    pub expect_failed: usize,
    pub unavailable_cases: usize,
    pub alloc_failed: usize,
}

impl RunSummary {
    pub fn is_clean(&self) -> bool {
        self.disagreed == 0
            && self.expect_failed == 0
            && self.unavailable_cases == 0
            && self.alloc_failed == 0
    }

    pub fn exit_code(&self) -> i32 {
        if self.disagreed > 0 || self.expect_failed > 0 || self.alloc_failed > 0 {
            1
        } else if self.unavailable_cases > 0 {
            2
        } else {
            0
        }
    }
}

pub struct RunOptions {
    pub oracle_filter: Option<Vec<String>>,
    pub verbose: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            oracle_filter: None,
            verbose: false,
        }
    }
}

pub fn run_cases(
    cases: &[Case],
    oracles: &[Box<dyn Oracle>],
    abi: &AbiTable,
    opts: &RunOptions,
) -> Result<RunSummary, String> {
    let mut by_name: HashMap<&str, &dyn Oracle> = HashMap::new();
    let mut oracle_order = Vec::new();
    let mut per_oracle: BTreeMap<String, OracleStats> = BTreeMap::new();

    for o in oracles {
        let name = o.name();
        by_name.insert(name, o.as_ref());
        oracle_order.push(name.to_string());
        per_oracle.insert(name.to_string(), OracleStats::default());
    }

    let mut reports = Vec::with_capacity(cases.len());
    let mut per_class_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_class_pass: BTreeMap<String, usize> = BTreeMap::new();
    let mut passed = 0usize;
    let mut disagreed = 0usize;
    let mut expect_failed = 0usize;
    let mut unavailable_cases = 0usize;
    let mut alloc_failed = 0usize;

    for case in cases {
        let payload = case.derive_payload()?;
        let hmac_key = case.decode_hmac_key()?;
        let ctx = EvalContext {
            container: case.container.as_deref(),
            hmac_key: hmac_key.as_deref(),
        };
        *per_class_counts.entry(case.cls.clone()).or_insert(0) += 1;

        let active_oracles: Vec<String> = match &opts.oracle_filter {
            Some(filt) => case
                .oracles
                .iter()
                .filter(|o| filt.iter().any(|f| f == *o))
                .cloned()
                .collect(),
            None => case.oracles.clone(),
        };

        let mut outcomes: Vec<(String, Outcome)> = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        let mut any_unavailable = false;
        let mut rust_allocs: Option<usize> = None;
        let track_allocs = case.max_allocs.is_some() || case.min_allocs.is_some();

        for oname in &active_oracles {
            per_oracle.entry(oname.clone()).or_default().requested += 1;
            let (outcome, unavail_detail) = match by_name.get(oname.as_str()) {
                Some(oracle) => {
                    let out = if oname == "rust" && track_allocs {
                        // Measure allocations only on rust verify call (caller/adapter pauses post-verify checks).
                        let (out, allocs) = measure_allocs(|| oracle.eval_with_ctx(&payload, &ctx));
                        rust_allocs = Some(allocs);
                        out
                    } else {
                        oracle.eval_with_ctx(&payload, &ctx)
                    };
                    let detail = if out.is_unavailable() {
                        oracle.detail()
                    } else {
                        String::new()
                    };
                    (out, detail)
                }
                None => (
                    Outcome::unavailable(),
                    "unknown oracle adapter".to_string(),
                ),
            };
            if outcome.is_unavailable() {
                any_unavailable = true;
                per_oracle.entry(oname.clone()).or_default().unavailable += 1;
                reasons.push(format!(
                    "oracle={}: UNAVAILABLE ({})",
                    oname, unavail_detail
                ));
            } else {
                per_oracle.entry(oname.clone()).or_default().evaluated += 1;
            }
            outcomes.push((oname.clone(), outcome));
        }

        if outcomes.is_empty() {
            any_unavailable = true;
            let filter_desc = match &opts.oracle_filter {
                Some(filt) => format!("--oracles={}", filt.join(",")),
                None => "none".to_string(),
            };
            reasons.push(format!(
                "NO_ORACLE_SELECTED: UNAVAILABLE (case requires [{}], filter={})",
                case.oracles.join(","),
                filter_desc
            ));
        }

        // Pairwise diff among all available outcomes
        let mut has_disagreement = false;
        let available: Vec<&(String, Outcome)> =
            outcomes.iter().filter(|(_, o)| !o.is_unavailable()).collect();

        if available.len() >= 2 {
            let (base_name, base_out) = available[0];
            for (other_name, other_out) in &available[1..] {
                if let Err(msg) = outcomes_agree(base_name, base_out, other_name, other_out, abi) {
                    has_disagreement = true;
                    reasons.push(format!("DISAGREE: {}", msg));
                }
            }
        }

        // Expectation check per available oracle
        let mut has_expect_fail = false;
        for (oname, out) in &available {
            if let Err(msg) = outcome_matches_expect(oname, out, &case.expect, &payload, abi) {
                has_expect_fail = true;
                reasons.push(format!("EXPECT: {}", msg));
            }
        }

        // Allocation budget check if specified (`max_allocs` upper bound and optional `min_allocs` lower bound)
        let mut has_alloc_fail = false;
        if let (Some(limit), Some(actual)) = (case.max_allocs, rust_allocs) {
            if actual > limit {
                has_alloc_fail = true;
                reasons.push(format!("ALLOC: rust allocs={} > max_allocs={}", actual, limit));
            }
        }
        if let (Some(floor), Some(actual)) = (case.min_allocs, rust_allocs) {
            if actual < floor {
                has_alloc_fail = true;
                reasons.push(format!("ALLOC: rust allocs={} < min_allocs={}", actual, floor));
            }
        }

        // Record per-oracle agreement stats
        for (oname, out) in &outcomes {
            if out.is_unavailable() {
                continue;
            }
            if let Some(st) = per_oracle.get_mut(oname) {
                let this_ok = outcome_matches_expect(oname, out, &case.expect, &payload, abi).is_ok()
                    && !has_disagreement;
                if this_ok {
                    st.agreed += 1;
                } else {
                    st.disagreed += 1;
                }
            }
        }

        let status = if has_disagreement {
            disagreed += 1;
            CaseStatus::Disagree
        } else if has_expect_fail {
            expect_failed += 1;
            CaseStatus::ExpectFail
        } else if has_alloc_fail {
            alloc_failed += 1;
            CaseStatus::AllocFail
        } else if any_unavailable || outcomes.is_empty() {
            unavailable_cases += 1;
            CaseStatus::Unavailable
        } else {
            passed += 1;
            *per_class_pass.entry(case.cls.clone()).or_insert(0) += 1;
            CaseStatus::Pass
        };

        reports.push(CaseReport {
            id: case.id.clone(),
            cls: case.cls.clone(),
            status,
            input_len: payload.len(),
            expected_desc: case.expect.describe(abi),
            outcomes,
            rust_allocs,
            reasons,
        });
    }

    let mut oracle_details: BTreeMap<String, String> = BTreeMap::new();
    for o in oracles {
        oracle_details.insert(o.name().to_string(), o.detail());
    }

    Ok(RunSummary {
        oracle_order,
        oracle_details,
        reports,
        per_class_counts,
        per_class_pass,
        per_oracle,
        passed,
        disagreed,
        expect_failed,
        unavailable_cases,
        alloc_failed,
    })
}

pub fn print_failures<W: Write>(
    w: &mut W,
    summary: &RunSummary,
    abi: &AbiTable,
    witness_path: Option<&Path>,
) -> std::io::Result<()> {
    if summary.is_clean() {
        return Ok(());
    }

    let witness_display = witness_path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "<not-written>".to_string());

    writeln!(w)?;
    writeln!(w, "=== FAILURES ===")?;

    for (name, st) in &summary.per_oracle {
        if st.unavailable > 0 {
            let detail = summary
                .oracle_details
                .get(name)
                .map(|s| s.as_str())
                .unwrap_or("unknown oracle adapter");
            writeln!(
                w,
                "UNAVAILABLE REQUIRED ORACLE: {} ({} cases) — {}",
                name, st.unavailable, detail
            )?;
        }
    }

    let mut printed_cases = 0usize;
    for r in &summary.reports {
        if r.status == CaseStatus::Pass {
            continue;
        }
        printed_cases += 1;
        let status_str = match r.status {
            CaseStatus::Pass => "PASS",
            CaseStatus::Disagree => "DISAGREE",
            CaseStatus::ExpectFail => "EXPECT_FAIL",
            CaseStatus::Unavailable => "UNAVAILABLE",
            CaseStatus::AllocFail => "ALLOC_FAIL",
        };
        writeln!(
            w,
            "FAIL [{}] case={} cls={} expect={} witness={}",
            status_str, r.id, r.cls, r.expected_desc, witness_display
        )?;
        if !r.outcomes.is_empty() {
            let tuples: Vec<String> = r
                .outcomes
                .iter()
                .map(|(n, o)| format!("{}={}", n, o.tuple_label(abi)))
                .collect();
            writeln!(w, "  oracles: {}", tuples.join(" | "))?;
        }
        for reason in &r.reasons {
            writeln!(w, "  reason: {}", reason)?;
        }
    }

    if printed_cases == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            "harness internal bug: non-clean RunSummary had zero failing CaseReports",
        ));
    }

    Ok(())
}

pub fn print_table<W: Write>(
    w: &mut W,
    summary: &RunSummary,
    abi: &AbiTable,
    verbose: bool,
    witness_path: Option<&Path>,
) -> std::io::Result<()> {
    writeln!(w, "=== COWRIE ADVERSARIAL HARNESS — DIFFERENTIAL REPORT ===")?;
    writeln!(
        w,
        "{:<34} {:<10} {:<26} {:<24} {:<24} {:<24}",
        "CASE_ID", "STATUS", "EXPECT", "RUST", "PY", "WASM"
    )?;
    writeln!(w, "{}", "-".repeat(144))?;

    for r in &summary.reports {
        if !verbose && r.status == CaseStatus::Pass {
            // Print compactly in non-verbose? Actually print every row so the table is always complete and auditable!
        }
        let lookup = |name: &str| -> String {
            r.outcomes
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, o)| o.short_label(abi))
                .unwrap_or_else(|| "-".to_string())
        };
        let status_str = match r.status {
            CaseStatus::Pass => "PASS",
            CaseStatus::Disagree => "DISAGREE",
            CaseStatus::ExpectFail => "EXPECT_FAIL",
            CaseStatus::Unavailable => "UNAVAILABLE",
            CaseStatus::AllocFail => "ALLOC_FAIL",
        };
        writeln!(
            w,
            "{:<34} {:<10} {:<26} {:<24} {:<24} {:<24}",
            r.id,
            status_str,
            r.expected_desc,
            lookup("rust"),
            lookup("py"),
            lookup("wasm"),
        )?;
        if r.status != CaseStatus::Pass || verbose {
            for reason in &r.reasons {
                writeln!(w, "    -> {}", reason)?;
            }
        }
    }

    writeln!(w)?;
    writeln!(w, "=== PER-CLASS SUMMARY ===")?;
    writeln!(w, "{:<32} {:>8} {:>8}", "CLASS", "CASES", "PASS")?;
    writeln!(w, "{}", "-".repeat(50))?;
    for (cls, cnt) in &summary.per_class_counts {
        let p = summary.per_class_pass.get(cls).copied().unwrap_or(0);
        writeln!(w, "{:<32} {:>8} {:>8}", cls, cnt, p)?;
    }

    writeln!(w)?;
    writeln!(w, "=== PER-ORACLE AGREEMENT TABLE ===")?;
    writeln!(
        w,
        "{:<10} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "ORACLE", "REQUESTED", "EVALUATED", "AGREED", "DISAGREED", "UNAVAILABLE"
    )?;
    writeln!(w, "{}", "-".repeat(68))?;
    for (name, st) in &summary.per_oracle {
        writeln!(
            w,
            "{:<10} {:>10} {:>10} {:>10} {:>10} {:>12}",
            name, st.requested, st.evaluated, st.agreed, st.disagreed, st.unavailable
        )?;
    }

    if !summary.is_clean() {
        print_failures(w, summary, abi, witness_path)?;
    }

    writeln!(w)?;
    writeln!(
        w,
        "TOTAL: {} cases | PASS: {} | DISAGREE: {} | EXPECT_FAIL: {} | ALLOC_FAIL: {} | UNAVAILABLE: {}",
        summary.reports.len(),
        summary.passed,
        summary.disagreed,
        summary.expect_failed,
        summary.alloc_failed,
        summary.unavailable_cases
    )?;
    Ok(())
}

pub fn write_witnesses<W: Write>(
    w: &mut W,
    summary: &RunSummary,
    cases: &[Case],
    abi: &AbiTable,
) -> std::io::Result<()> {
    for (rep, case) in summary.reports.iter().zip(cases.iter()) {
        if rep.status == CaseStatus::Pass {
            continue;
        }
        let payload_hex = case
            .derive_payload()
            .map(|b| {
                if b.len() <= 256 {
                    encode_hex(&b)
                } else {
                    format!("{}...(len={})", encode_hex(&b[..64]), b.len())
                }
            })
            .unwrap_or_default();
        let mut outs = Vec::new();
        for (n, o) in &rep.outcomes {
            let code_s = match o.code {
                None => "null".to_string(),
                Some(c) => format!("{}", c),
            };
            let label = o.short_label(abi);
            let cid_s = match &o.cid {
                Some(c) => escape_json_str(&encode_hex(c)),
                None => "null".to_string(),
            };
            outs.push(format!(
                "{}:{{\"code\":{},\"label\":{},\"cid\":{}}}",
                escape_json_str(n),
                code_s,
                escape_json_str(&label),
                cid_s
            ));
        }
        let reasons_json: Vec<String> = rep.reasons.iter().map(|s| escape_json_str(s)).collect();
        writeln!(
            w,
            "{{\"id\":{},\"cls\":{},\"status\":{},\"expect\":{},\"payload_hex\":{},\"outcomes\":{{{}}},\"reasons\":[{}]}}",
            escape_json_str(&rep.id),
            escape_json_str(&rep.cls),
            escape_json_str(&format!("{:?}", rep.status)),
            escape_json_str(&rep.expected_desc),
            escape_json_str(&payload_hex),
            outs.join(","),
            reasons_json.join(",")
        )?;
    }
    Ok(())
}
