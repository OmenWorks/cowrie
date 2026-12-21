//! Core `Oracle` trait and `Outcome` disposition tuple.

use crate::abi::AbiTable;
use crate::manifest::Expect;
use crate::ops::encode_hex;

/// Normalized disposition returned by every oracle adapter.
///
/// Convention:
/// - `code: Some(0)` -> ACCEPT (`OK`), with optional 34-byte `cid` and optional canonical re-encoded `bytes`.
/// - `code: Some(c)` (`c >= 1`) -> REJECT with Cowrie ABI `ERR_*` numeric code `c`.
/// - `code: None` -> `UNAVAILABLE` (toolchain/oracle missing or outside formal model scope; NEVER a pass).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub code: Option<u32>,
    pub cid: Option<[u8; 34]>,
    pub bytes: Option<Vec<u8>>,
}

impl Outcome {
    pub fn ok(cid: Option<[u8; 34]>, bytes: Option<Vec<u8>>) -> Self {
        Self {
            code: Some(0),
            cid,
            bytes,
        }
    }

    pub fn err(code: u32) -> Self {
        Self {
            code: Some(code),
            cid: None,
            bytes: None,
        }
    }

    pub fn unavailable() -> Self {
        Self {
            code: None,
            cid: None,
            bytes: None,
        }
    }

    pub fn is_unavailable(&self) -> bool {
        self.code.is_none()
    }

    pub fn is_ok(&self) -> bool {
        self.code == Some(0)
    }

    pub fn short_label(&self, abi: &AbiTable) -> String {
        match self.code {
            None => "UNAVAILABLE".to_string(),
            Some(0) => match &self.cid {
                Some(c) => format!("OK({})", encode_hex(&c[..4])),
                None => "OK".to_string(),
            },
            Some(c) => format!("{}({})", abi.name_for_code(c), c),
        }
    }

    /// Full `(code, cid)` tuple string for disagreement and triage reporting.
    pub fn tuple_label(&self, abi: &AbiTable) -> String {
        let code_str = match self.code {
            None => "UNAVAILABLE".to_string(),
            Some(c) => format!("{}({})", abi.name_for_code(c), c),
        };
        let cid_str = match &self.cid {
            Some(c) => encode_hex(c),
            None => "none".to_string(),
        };
        format!("(code={}, cid={})", code_str, cid_str)
    }
}

/// Optional per-case evaluation context (explicit container type & optional StatePage HMAC key).
#[derive(Clone, Debug, Default)]
pub struct EvalContext<'a> {
    pub container: Option<&'a str>,
    pub hmac_key: Option<&'a [u8]>,
}

/// Uniform trait implemented by all three oracle adapters (Rust, Python, wasm32).
pub trait Oracle {
    fn name(&self) -> &'static str;
    fn eval(&self, bytes: &[u8]) -> Outcome;
    fn eval_with_ctx(&self, bytes: &[u8], _ctx: &EvalContext<'_>) -> Outcome {
        self.eval(bytes)
    }
    fn is_available(&self) -> bool {
        true
    }
    fn detail(&self) -> String {
        if self.is_available() {
            "available".to_string()
        } else {
            "unavailable".to_string()
        }
    }
}

/// Compare two available `Outcome` tuples for strict disposition agreement.
///
/// Rules:
/// 1. Neither outcome may be `UNAVAILABLE` (`code: None`).
/// 2. `code` MUST be identical.
/// 3. If both provide `cid`, `cid` MUST be identical.
/// 4. If both provide `bytes`, `bytes` MUST be identical.
pub fn outcomes_agree(
    name_a: &str,
    a: &Outcome,
    name_b: &str,
    b: &Outcome,
    abi: &AbiTable,
) -> Result<(), String> {
    if a.is_unavailable() || b.is_unavailable() {
        return Err(format!(
            "cannot assert agreement with UNAVAILABLE oracle ({}:{}, {}:{})",
            name_a,
            a.short_label(abi),
            name_b,
            b.short_label(abi)
        ));
    }
    if a.code != b.code {
        return Err(format!(
            "code mismatch: {}={} vs {}={}",
            name_a,
            a.short_label(abi),
            name_b,
            b.short_label(abi)
        ));
    }
    if let (Some(ca), Some(cb)) = (&a.cid, &b.cid) {
        if ca != cb {
            return Err(format!(
                "cid mismatch: {}={} vs {}={}",
                name_a,
                encode_hex(ca),
                name_b,
                encode_hex(cb)
            ));
        }
    }
    if let (Some(ba), Some(bb)) = (&a.bytes, &b.bytes) {
        if ba != bb {
            return Err(format!(
                "re-encoded bytes mismatch: {} (len={}) vs {} (len={})",
                name_a,
                ba.len(),
                name_b,
                bb.len()
            ));
        }
    }
    Ok(())
}

/// Check a single available `Outcome` against a case's `Expect` contract.
pub fn outcome_matches_expect(
    oracle_name: &str,
    outcome: &Outcome,
    expect: &Expect,
    input_bytes: &[u8],
    abi: &AbiTable,
) -> Result<(), String> {
    let code = match outcome.code {
        Some(c) => c,
        None => return Err(format!("{}: UNAVAILABLE (never a pass)", oracle_name)),
    };

    if let Some(exp_code) = expect.code {
        if code != exp_code {
            return Err(format!(
                "{}: got {}({}), expected {}({})",
                oracle_name,
                abi.name_for_code(code),
                code,
                abi.name_for_code(exp_code),
                exp_code
            ));
        }
    }

    if let Some(exp_accept) = expect.accept {
        let got_accept = code == 0;
        if got_accept != exp_accept {
            return Err(format!(
                "{}: got {}, expected accept={}",
                oracle_name,
                outcome.short_label(abi),
                exp_accept
            ));
        }
    }

    if let Some(ref exp_cid) = expect.cid {
        if code != 0 {
            return Err(format!(
                "{}: got {}({}), expected ACCEPT with cid {}",
                oracle_name,
                abi.name_for_code(code),
                code,
                encode_hex(exp_cid)
            ));
        }
        if let Some(ref got_cid) = outcome.cid {
            if got_cid != exp_cid {
                return Err(format!(
                    "{}: cid mismatch got {} expected {}",
                    oracle_name,
                    encode_hex(got_cid),
                    encode_hex(exp_cid)
                ));
            }
        }
    }

    if let Some(ref allowed) = expect.any_of {
        if !allowed.contains(&code) {
            let allow_str: Vec<String> = allowed
                .iter()
                .map(|&c| format!("{}({})", abi.name_for_code(c), c))
                .collect();
            return Err(format!(
                "{}: got {}({}), expected one of [{}]",
                oracle_name,
                abi.name_for_code(code),
                code,
                allow_str.join(", ")
            ));
        }
    }

    // Bijectivity check on accepted canonical frames when re-encoded bytes are returned.
    if code == 0 {
        if let Some(ref reenc) = outcome.bytes {
            if reenc.as_slice() != input_bytes {
                return Err(format!(
                    "{}: canonical bijectivity violation (re-encoded len={} != input len={})",
                    oracle_name,
                    reenc.len(),
                    input_bytes.len()
                ));
            }
        }
    }

    Ok(())
}
