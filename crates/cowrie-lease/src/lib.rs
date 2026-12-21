//! Carbon Autonomy Leases (`COWRIE_LEASE_V1`): bounded, tiered autonomy with
//! Ed25519 verification, host-pinned workspace canonicalization, replay/revocation
//! protection, durable budgets, content-addressed T1 snapshotting + rollback,
//! and compact human checkpoint digests.
//!
//! Pure token verification, policy parsing, glob/surface classification, and
//! stateless challenge verification compile on all targets (including `wasm32`).
//! Host-pinned filesystem canonicalization, content-addressed snapshots, durable
//! budget state, revocation files, and rollback are gated for non-WASM hosts.

pub mod ffi;

#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;

use cowrie_core::canonical::{encode_frame, parse_plain_json_to_value, value_to_plain_json, Value};
use cowrie_core::ed25519::{
    compute_session_taint_root, ed25519_sign, ed25519_verify_strict, MAX_CLOCK_SKEW_SECS,
};
use cowrie_core::sha256::{content_address, ct_eq_32, hmac_sha256, sha256, to_hex};
use cowrie_core::trust::{AUTH_SYS_POLICY, EPI_OBSERVED};
use cowrie_core::CowrieError;

// =========================================================================
// DOMAIN SEPARATION CONSTANTS & HARD CAPS
// =========================================================================

pub const LEASE_V1_VERSION: &str = "COWRIE_LEASE_V1";
pub const LEASE_DIGEST_V1_VERSION: &str = "COWRIE_LEASE_DIGEST_V1";

pub const LEASE_V1_DOMAIN: &[u8] = b"COWRIE_LEASE_V1\0";
pub const LEASE_V1_HIGH_RISK_DOMAIN: &[u8] = b"COWRIE_LEASE_V1_HIGH_RISK\0";
pub const LEASE_V1_CHALLENGE_DOMAIN: &[u8] = b"COWRIE_LEASE_CHAL_V1\0";
pub const LEASE_V1_REVOKE_DOMAIN: &[u8] = b"COWRIE_LEASE_REVOKE_V1\0";

/// Hard ceiling for T0/T1 lease TTLs: 8 hours (28,800 seconds).
pub const MAX_T1_LEASE_TTL_SECS: u64 = 8 * 3600;
/// Hard ceiling for high-risk T2 lease TTLs: 300 seconds (5 minutes).
pub const MAX_T2_HIGH_RISK_TTL_SECS: u64 = 300;
pub const DEFAULT_T1_LEASE_TTL_SECS: u64 = 3600;
pub const DEFAULT_T2_LEASE_TTL_SECS: u64 = 120;
pub const DEFAULT_CHECKPOINT_EVERY_S: u64 = 900;
/// Default configurable byte cap for reversible T1 pre/post-image snapshotting (10 MiB).
pub const DEFAULT_MAX_SNAPSHOT_BYTES: u64 = 10 * 1024 * 1024;

pub const MAX_LEASE_FIELD_LEN: usize = 1024;
pub const MAX_LEASE_ID_LEN: usize = 256;
pub const MAX_LEASE_LIST_LEN: usize = 256;

/// Lease token flag bits (`single_use | long_lease | high_risk`).
pub const LEASE_FLAG_SINGLE_USE: u32 = 1 << 0;
pub const LEASE_FLAG_LONG_LEASE: u32 = 1 << 1;
pub const LEASE_FLAG_HIGH_RISK: u32 = 1 << 2;
pub const LEASE_FLAGS_MASK: u32 =
    LEASE_FLAG_SINGLE_USE | LEASE_FLAG_LONG_LEASE | LEASE_FLAG_HIGH_RISK;

// =========================================================================
// RISK TIERS & DENIAL REASONS
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LeaseTier {
    /// T0 — observe: reads, search, local inspection. Always allowed, no lease needed.
    T0 = 0,
    /// T1 — reversible workspace writes inside host-pinned workspace root, snapshotted.
    T1 = 1,
    /// T2 — irreversible or external: shell, network egress, credential reads,
    /// deletes outside workspace, executable/config surfaces, publishing, payments.
    T2 = 2,
}

impl LeaseTier {
    pub fn as_str(self) -> &'static str {
        match self {
            LeaseTier::T0 => "T0",
            LeaseTier::T1 => "T1",
            LeaseTier::T2 => "T2",
        }
    }

    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "T0" | "t0" | "observe" => Some(LeaseTier::T0),
            "T1" | "t1" | "workspace_write" => Some(LeaseTier::T1),
            "T2" | "t2" | "high_risk" => Some(LeaseTier::T2),
            _ => None,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(LeaseTier::T0),
            1 => Some(LeaseTier::T1),
            2 => Some(LeaseTier::T2),
            _ => None,
        }
    }
}

impl fmt::Display for LeaseTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured, fail-closed lease denial reason mapped cleanly to frozen `CowrieError` codes
/// and machine-readable JSON-RPC error strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseDenial {
    pub code: &'static str,
    pub reason: &'static str,
    pub detail: String,
    pub cowrie_err: CowrieError,
}

impl LeaseDenial {
    pub fn new(
        code: &'static str,
        reason: &'static str,
        detail: impl Into<String>,
        cowrie_err: CowrieError,
    ) -> Self {
        Self {
            code,
            reason,
            detail: detail.into(),
            cowrie_err,
        }
    }
}

impl fmt::Display for LeaseDenial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} ({})", self.code, self.reason, self.detail)
    }
}

impl std::error::Error for LeaseDenial {}

// =========================================================================
// HEX / JSON / UTILITY HELPERS
// =========================================================================

fn parse_hex_exact<const N: usize>(s: &str) -> Option<[u8; N]> {
    let t = s.trim();
    if t.len() != N * 2 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = u8::from_str_radix(&t[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn is_all_zero_16(b: &[u8; 16]) -> bool {
    let mut acc = 0u8;
    for &x in b {
        acc |= x;
    }
    acc == 0
}

fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn get_u64(val: &Value, key: &str) -> Option<u64> {
    match val.get(key)? {
        Value::Uint(u) => Some(*u),
        Value::Int(i) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

fn get_bool(val: &Value, key: &str) -> Option<bool> {
    match val.get(key)? {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

fn get_str_list(val: &Value, key: &str) -> Result<Vec<String>, CowrieError> {
    match val.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(arr)) => {
            if arr.len() > MAX_LEASE_LIST_LEN {
                return Err(CowrieError::AllocLimit);
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or(CowrieError::InvalidContract)?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        _ => Err(CowrieError::InvalidContract),
    }
}

fn is_safe_lease_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_LEASE_ID_LEN {
        return false;
    }
    if id.contains("..") {
        return false;
    }
    id.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

fn is_valid_canonical_workspace_root_str(root: &str) -> bool {
    if root.is_empty() || root.len() > MAX_LEASE_FIELD_LEN {
        return false;
    }
    if !root.starts_with('/') || root == "/" || root.ends_with('/') {
        return false;
    }
    if root.bytes().any(|b| b == 0 || b < 0x20) {
        return false;
    }
    if root.contains("//") {
        return false;
    }
    for seg in root.split('/').skip(1) {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

pub fn is_known_action(action: &str) -> bool {
    matches!(
        action,
        "read_only"
            | "fs_write"
            | "fs_delete"
            | "shell_exec"
            | "net_exfil"
            | "cred_read"
            | "publish"
            | "payment"
    )
}

pub fn is_t2_only_action(action: &str) -> bool {
    matches!(
        action,
        "shell_exec" | "net_exfil" | "cred_read" | "publish" | "payment"
    )
}

pub fn is_external_action(action: &str) -> bool {
    matches!(action, "net_exfil" | "publish" | "payment")
}

pub fn flags_to_names(flags: u32) -> Vec<String> {
    let mut out = Vec::new();
    if (flags & LEASE_FLAG_SINGLE_USE) != 0 {
        out.push("single_use".to_string());
    }
    if (flags & LEASE_FLAG_LONG_LEASE) != 0 {
        out.push("long_lease".to_string());
    }
    if (flags & LEASE_FLAG_HIGH_RISK) != 0 {
        out.push("high_risk".to_string());
    }
    out
}

pub fn parse_flags_value(v: &Value) -> Result<u32, CowrieError> {
    match v {
        Value::Uint(u) => {
            let bits = u32::try_from(*u).map_err(|_| CowrieError::InvalidContract)?;
            if (bits & !LEASE_FLAGS_MASK) != 0 {
                return Err(CowrieError::InvalidContract);
            }
            Ok(bits)
        }
        Value::Int(i) if *i >= 0 => {
            let bits = u32::try_from(*i).map_err(|_| CowrieError::InvalidContract)?;
            if (bits & !LEASE_FLAGS_MASK) != 0 {
                return Err(CowrieError::InvalidContract);
            }
            Ok(bits)
        }
        Value::Array(items) => {
            let mut bits = 0u32;
            for item in items {
                let s = item.as_str().ok_or(CowrieError::InvalidContract)?;
                match s {
                    "single_use" => bits |= LEASE_FLAG_SINGLE_USE,
                    "long_lease" => bits |= LEASE_FLAG_LONG_LEASE,
                    "high_risk" => bits |= LEASE_FLAG_HIGH_RISK,
                    _ => return Err(CowrieError::InvalidContract),
                }
            }
            Ok(bits)
        }
        _ => Err(CowrieError::InvalidContract),
    }
}

// =========================================================================
// BOUNDED NON-BACKTRACKING GLOB MATCHERS & T2 EXECUTABLE/CONFIG SURFACES
// =========================================================================

/// Linear-time wildcard matcher for tool names (`*` matches any sequence, `?` matches 1 char).
/// Empty or whitespace-only patterns or tool names are always rejected fail-closed.
pub fn tool_glob_match(pattern: &str, text: &str) -> bool {
    if pattern.trim().is_empty() || text.trim().is_empty() {
        return false;
    }
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn segment_glob_match(pattern: &str, seg: &str) -> bool {
    tool_glob_match(pattern, seg)
}

/// Segment-aware path glob matcher (`**` matches 0+ path segments, `*`/`?` match within one segment).
/// Uses bounded DP (`O(P * S)`) so hostile patterns can never trigger exponential backtracking.
pub fn path_glob_match(pattern: &str, rel_path: &str) -> bool {
    let pat_norm = pattern.trim().trim_start_matches("./").trim_start_matches('/');
    let path_norm = rel_path.trim().trim_start_matches("./").trim_start_matches('/');
    if pat_norm.is_empty() || path_norm.is_empty() {
        return false;
    }
    let psegs: Vec<&str> = pat_norm.split('/').filter(|s| !s.is_empty()).collect();
    let tsegs: Vec<&str> = path_norm.split('/').filter(|s| !s.is_empty()).collect();
    if psegs.is_empty() || tsegs.is_empty() {
        return false;
    }
    // Single-segment pattern without '/' (e.g. `*.mk`, `build.rs`, `.mcp.json`) matches either full
    // single-segment path OR basename at any depth if pattern has no slash.
    if psegs.len() == 1 && !pat_norm.contains('/') && psegs[0] != "**" {
        if let Some(last) = tsegs.last() {
            if segment_glob_match(psegs[0], last) {
                return true;
            }
        }
    }
    let m = psegs.len();
    let n = tsegs.len();
    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;
    for i in 1..=m {
        if psegs[i - 1] == "**" {
            dp[i][0] = dp[i - 1][0];
        }
    }
    for i in 1..=m {
        for j in 1..=n {
            if psegs[i - 1] == "**" {
                dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
            } else if segment_glob_match(psegs[i - 1], tsegs[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }
    dp[m][n]
}

/// Returns `Some(surface_rule)` if `rel_path` targets an executable or build/agent config surface
/// that is NEVER allowed under T1 and MUST be escalated to T2:
/// `build.rs`, `Makefile`, `*.mk`, `.git/hooks/**`, `.git/config`, `.mcp.json`, `.claude/**`,
/// `setup.py`, `Cargo.toml`, `.cargo/config*`.
pub fn is_t2_executable_or_config_surface(rel_path: &str) -> Option<&'static str> {
    let norm = rel_path.replace('\\', "/");
    let segs: Vec<&str> = norm
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    if segs.is_empty() {
        return None;
    }
    let lower_segs: Vec<String> = segs.iter().map(|s| s.to_ascii_lowercase()).collect();
    let last = lower_segs.last().map(|s| s.as_str()).unwrap_or("");

    if last == "build.rs" {
        return Some("build.rs");
    }
    if last == "makefile" || last == "gnumakefile" || last.ends_with(".mk") {
        return Some("Makefile/*.mk");
    }
    if last == ".mcp.json" {
        return Some(".mcp.json");
    }
    if last == "setup.py" {
        return Some("setup.py");
    }
    if last == "cargo.toml" {
        return Some("Cargo.toml");
    }
    for i in 0..lower_segs.len() {
        if lower_segs[i] == ".claude" {
            return Some(".claude/**");
        }
        if lower_segs[i] == ".git" && i + 1 < lower_segs.len() {
            if lower_segs[i + 1] == "hooks" {
                return Some(".git/hooks/**");
            }
            if lower_segs[i + 1] == "config" {
                return Some(".git/config");
            }
        }
        if lower_segs[i] == ".cargo"
            && i + 1 < lower_segs.len()
            && (lower_segs[i + 1] == "config" || lower_segs[i + 1] == "config.toml")
        {
            return Some(".cargo/config");
        }
    }
    None
}

// =========================================================================
// POLICY SCHEMA (`--policy` JSON `leases` SECTION)
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseIssueRules {
    pub max_actions_ceiling: u64,
    pub max_bytes_written_ceiling: u64,
    pub max_external_calls_ceiling: u64,
    pub max_spend_units_ceiling: u64,
    pub require_separate_high_risk_key: bool,
}

impl Default for LeaseIssueRules {
    fn default() -> Self {
        Self {
            max_actions_ceiling: 0,
            max_bytes_written_ceiling: 0,
            max_external_calls_ceiling: 0,
            max_spend_units_ceiling: 0,
            require_separate_high_risk_key: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeasePolicy {
    pub require_lease: bool,
    pub allow_high_risk: bool,
    pub max_tier: LeaseTier,
    pub default_t1_ttl_s: u64,
    pub max_t1_ttl_s: u64,
    pub default_t2_ttl_s: u64,
    pub max_t2_ttl_s: u64,
    pub default_checkpoint_every_s: u64,
    pub max_snapshot_bytes: u64,
    pub allowed_workspace_roots: Vec<String>,
    pub allowed_path_globs: Vec<String>,
    pub denied_path_globs: Vec<String>,
    pub issue_rules: LeaseIssueRules,
}

impl Default for LeasePolicy {
    fn default() -> Self {
        Self {
            require_lease: false,
            allow_high_risk: true, // When no explicit policy restricts high_risk, signed dual-sig high_risk leases are accepted
            max_tier: LeaseTier::T2,
            default_t1_ttl_s: DEFAULT_T1_LEASE_TTL_SECS,
            max_t1_ttl_s: MAX_T1_LEASE_TTL_SECS,
            default_t2_ttl_s: DEFAULT_T2_LEASE_TTL_SECS,
            max_t2_ttl_s: MAX_T2_HIGH_RISK_TTL_SECS,
            default_checkpoint_every_s: DEFAULT_CHECKPOINT_EVERY_S,
            max_snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            allowed_workspace_roots: Vec::new(),
            allowed_path_globs: Vec::new(),
            denied_path_globs: Vec::new(),
            issue_rules: LeaseIssueRules::default(),
        }
    }
}

impl LeasePolicy {
    /// Parse the `"leases"` section from a parsed `--policy` JSON object.
    /// When a `"leases"` section is present, `require_lease` defaults to `true`,
    /// `allow_high_risk` defaults to `false`, and `max_tier` defaults to `T1` (fail closed!).
    pub fn from_policy_value(root: &Value) -> Result<Option<Self>, CowrieError> {
        let Some(lv) = root.get("leases") else {
            return Ok(None);
        };
        let Value::Map(_) = lv else {
            return Err(CowrieError::InvalidContract);
        };
        let require_lease = get_bool(lv, "require_lease").unwrap_or(true);
        let allow_high_risk = get_bool(lv, "allow_high_risk").unwrap_or(false);
        let max_tier = match lv.get("max_tier") {
            None => {
                if allow_high_risk {
                    LeaseTier::T2
                } else {
                    LeaseTier::T1
                }
            }
            Some(Value::Str(s)) => {
                LeaseTier::from_str_strict(s).ok_or(CowrieError::InvalidContract)?
            }
            _ => return Err(CowrieError::InvalidContract),
        };
        let max_t1_ttl_s = get_u64(lv, "max_t1_ttl_s")
            .unwrap_or(MAX_T1_LEASE_TTL_SECS)
            .clamp(1, MAX_T1_LEASE_TTL_SECS);
        let default_t1_ttl_s = get_u64(lv, "default_t1_ttl_s")
            .unwrap_or(DEFAULT_T1_LEASE_TTL_SECS)
            .clamp(1, max_t1_ttl_s);
        let max_t2_ttl_s = get_u64(lv, "max_t2_ttl_s")
            .unwrap_or(MAX_T2_HIGH_RISK_TTL_SECS)
            .clamp(1, MAX_T2_HIGH_RISK_TTL_SECS);
        let default_t2_ttl_s = get_u64(lv, "default_t2_ttl_s")
            .unwrap_or(DEFAULT_T2_LEASE_TTL_SECS)
            .clamp(1, max_t2_ttl_s);
        let default_checkpoint_every_s =
            get_u64(lv, "default_checkpoint_every_s").unwrap_or(DEFAULT_CHECKPOINT_EVERY_S);
        let max_snapshot_bytes =
            get_u64(lv, "max_snapshot_bytes").unwrap_or(DEFAULT_MAX_SNAPSHOT_BYTES);

        let allowed_workspace_roots = get_str_list(lv, "allowed_workspace_roots")?;
        for r in &allowed_workspace_roots {
            if !is_valid_canonical_workspace_root_str(r) {
                return Err(CowrieError::InvalidContract);
            }
        }
        let allowed_path_globs = get_str_list(lv, "allowed_path_globs")?;
        let denied_path_globs = get_str_list(lv, "denied_path_globs")?;

        let mut issue_rules = LeaseIssueRules::default();
        if let Some(ir) = lv.get("issue_rules") {
            let Value::Map(_) = ir else {
                return Err(CowrieError::InvalidContract);
            };
            issue_rules.max_actions_ceiling = get_u64(ir, "max_actions_ceiling").unwrap_or(0);
            issue_rules.max_bytes_written_ceiling =
                get_u64(ir, "max_bytes_written_ceiling").unwrap_or(0);
            issue_rules.max_external_calls_ceiling =
                get_u64(ir, "max_external_calls_ceiling").unwrap_or(0);
            issue_rules.max_spend_units_ceiling =
                get_u64(ir, "max_spend_units_ceiling").unwrap_or(0);
            issue_rules.require_separate_high_risk_key =
                get_bool(ir, "require_separate_high_risk_key").unwrap_or(false);
        }

        Ok(Some(Self {
            require_lease,
            allow_high_risk,
            max_tier,
            default_t1_ttl_s,
            max_t1_ttl_s,
            default_t2_ttl_s,
            max_t2_ttl_s,
            default_checkpoint_every_s,
            max_snapshot_bytes,
            allowed_workspace_roots,
            allowed_path_globs,
            denied_path_globs,
            issue_rules,
        }))
    }

    pub fn effective_max_tier(&self) -> LeaseTier {
        if !self.allow_high_risk && self.max_tier == LeaseTier::T2 {
            LeaseTier::T1
        } else {
            self.max_tier
        }
    }

    pub fn effective_max_ttl(&self, tier: LeaseTier) -> u64 {
        match tier {
            LeaseTier::T0 | LeaseTier::T1 => self.max_t1_ttl_s.min(MAX_T1_LEASE_TTL_SECS),
            LeaseTier::T2 => self.max_t2_ttl_s.min(MAX_T2_HIGH_RISK_TTL_SECS),
        }
    }
}

// =========================================================================
// LEASE TOKEN (`COWRIE_LEASE_V1`)
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseTokenV1 {
    pub lease_id: String,
    pub subject: String,
    pub workspace_root: String,
    pub tier: LeaseTier,
    pub allowed_actions: Vec<String>,
    pub allowed_tool_globs: Vec<String>,
    pub denied_path_globs: Vec<String>,
    pub taint_root_at_issue: [u8; 32],
    pub max_actions: u64,
    pub max_bytes_written: u64,
    pub max_external_calls: u64,
    pub max_spend_units: u64,
    pub issued_at: u64,
    pub expires_at: u64,
    pub checkpoint_every_s: u64,
    pub nonce: [u8; 16],
    pub flags: u32,
    pub signature: [u8; 64],
    /// Separate Ed25519 signature over `COWRIE_LEASE_V1_HIGH_RISK\0 || SHA-256(preimage)`.
    /// REQUIRED iff `high_risk` flag is set (`tier == T2`); MUST be `None` otherwise.
    pub high_risk_signature: Option<[u8; 64]>,
}

fn push_lp_str(buf: &mut Vec<u8>, s: &str) -> Result<(), CowrieError> {
    let len = u32::try_from(s.len()).map_err(|_| CowrieError::InvalidContract)?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_lp_list(buf: &mut Vec<u8>, items: &[String]) -> Result<(), CowrieError> {
    let cnt = u32::try_from(items.len()).map_err(|_| CowrieError::InvalidContract)?;
    buf.extend_from_slice(&cnt.to_le_bytes());
    for item in items {
        push_lp_str(buf, item)?;
    }
    Ok(())
}

impl LeaseTokenV1 {
    pub fn is_single_use(&self) -> bool {
        (self.flags & LEASE_FLAG_SINGLE_USE) != 0
    }

    pub fn is_long_lease(&self) -> bool {
        (self.flags & LEASE_FLAG_LONG_LEASE) != 0
    }

    pub fn is_high_risk(&self) -> bool {
        (self.flags & LEASE_FLAG_HIGH_RISK) != 0
    }

    pub fn ttl_secs(&self) -> u64 {
        self.expires_at.saturating_sub(self.issued_at)
    }

    /// Structural and semantic field validation (independent of signature and wall clock).
    pub fn validate_fields(&self) -> Result<(), LeaseDenial> {
        if !is_safe_lease_id(&self.lease_id) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_lease_id",
                "lease_id must be 1..=256 safe ASCII chars without '..' or path separators",
                CowrieError::InvalidContract,
            ));
        }
        if self.subject.is_empty()
            || self.subject.len() > MAX_LEASE_FIELD_LEN
            || self.subject.bytes().any(|b| b == 0)
        {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_subject",
                "subject (session_id) must be non-empty and <= 1024 bytes",
                CowrieError::InvalidContract,
            ));
        }
        if !is_valid_canonical_workspace_root_str(&self.workspace_root) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_workspace_root",
                "workspace_root must be a canonical absolute non-root path without '.'/'..' or trailing '/'",
                CowrieError::InvalidContract,
            ));
        }
        if (self.flags & !LEASE_FLAGS_MASK) != 0 {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "unknown_lease_flags",
                format!("unknown flag bits in 0x{:x}", self.flags),
                CowrieError::InvalidContract,
            ));
        }
        let su = self.is_single_use();
        let ll = self.is_long_lease();
        if su == ll {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_lease_mode_flags",
                "exactly one of 'single_use' or 'long_lease' must be set",
                CowrieError::InvalidContract,
            ));
        }
        if su && self.max_actions != 1 {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "single_use_max_actions_must_be_one",
                format!("single_use lease requires max_actions=1, got {}", self.max_actions),
                CowrieError::InvalidContract,
            ));
        }
        if self.tier != LeaseTier::T0 && self.max_actions == 0 {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "zero_max_actions",
                "T1/T2 lease requires max_actions >= 1",
                CowrieError::InvalidContract,
            ));
        }
        if is_all_zero_16(&self.nonce) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "zero_nonce",
                "lease nonce must be non-zero 16 bytes",
                CowrieError::InvalidContract,
            ));
        }
        if self.expires_at <= self.issued_at {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "non_positive_ttl",
                "expires_at must be strictly greater than issued_at",
                CowrieError::InvalidContract,
            ));
        }

        // Tier <-> high_risk flag & TTL hard caps
        match self.tier {
            LeaseTier::T2 => {
                if !self.is_high_risk() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_HIGH_RISK_REQUIRED",
                        "t2_without_high_risk_flag",
                        "T2 lease requires explicit high_risk flag and separate high_risk_signature",
                        CowrieError::InvalidContract,
                    ));
                }
                if self.ttl_secs() > MAX_T2_HIGH_RISK_TTL_SECS {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_TTL_EXCEEDED",
                        "t2_ttl_exceeds_hard_cap",
                        format!(
                            "T2 high_risk lease TTL {}s exceeds hard cap {}s",
                            self.ttl_secs(),
                            MAX_T2_HIGH_RISK_TTL_SECS
                        ),
                        CowrieError::InvalidContract,
                    ));
                }
                if self.allowed_actions.is_empty() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_INVALID",
                        "t2_missing_named_actions",
                        "high_risk T2 lease must explicitly name allowed_actions",
                        CowrieError::InvalidContract,
                    ));
                }
                if self.allowed_tool_globs.is_empty() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_INVALID",
                        "t2_missing_tool_globs",
                        "high_risk T2 lease must explicitly name allowed_tool_globs",
                        CowrieError::InvalidContract,
                    ));
                }
            }
            LeaseTier::T0 | LeaseTier::T1 => {
                if self.is_high_risk() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_INVALID",
                        "high_risk_flag_on_non_t2_lease",
                        "high_risk flag is only permitted on T2 leases",
                        CowrieError::InvalidContract,
                    ));
                }
                if self.ttl_secs() > MAX_T1_LEASE_TTL_SECS {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_TTL_EXCEEDED",
                        "t1_ttl_exceeds_hard_cap",
                        format!(
                            "T1 lease TTL {}s exceeds hard cap {}s",
                            self.ttl_secs(),
                            MAX_T1_LEASE_TTL_SECS
                        ),
                        CowrieError::InvalidContract,
                    ));
                }
            }
        }

        // Validate lists
        if self.allowed_actions.len() > MAX_LEASE_LIST_LEN
            || self.allowed_tool_globs.len() > MAX_LEASE_LIST_LEN
            || self.denied_path_globs.len() > MAX_LEASE_LIST_LEN
        {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "list_limit_exceeded",
                "lease list exceeds MAX_LEASE_LIST_LEN",
                CowrieError::AllocLimit,
            ));
        }
        for act in &self.allowed_actions {
            if act.is_empty() || act.len() > 128 || !is_known_action(act) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "invalid_allowed_action",
                    format!("unknown or wildcard action '{}' in allowed_actions", act),
                    CowrieError::InvalidContract,
                ));
            }
            if self.tier == LeaseTier::T1 && is_t2_only_action(act) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_TIER_DENIED",
                    "t2_action_in_t1_lease",
                    format!("T2 action '{}' cannot appear in a T1 lease", act),
                    CowrieError::InvalidContract,
                ));
            }
            if self.tier == LeaseTier::T0 && act != "read_only" {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_TIER_DENIED",
                    "write_action_in_t0_lease",
                    format!("non-observe action '{}' cannot appear in a T0 lease", act),
                    CowrieError::InvalidContract,
                ));
            }
        }
        for glob in &self.allowed_tool_globs {
            if glob.is_empty()
                || glob.len() > MAX_LEASE_FIELD_LEN
                || glob.bytes().any(|b| b == 0)
            {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "invalid_tool_glob",
                    "allowed_tool_globs entry invalid",
                    CowrieError::InvalidContract,
                ));
            }
            if self.tier == LeaseTier::T2 && !glob.chars().any(|c| c != '*' && c != '?') {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "t2_wildcard_tool_forbidden",
                    "high_risk T2 lease cannot use all-wildcard tool glob",
                    CowrieError::InvalidContract,
                ));
            }
        }
        for dg in &self.denied_path_globs {
            if dg.is_empty() || dg.len() > MAX_LEASE_FIELD_LEN || dg.bytes().any(|b| b == 0) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "invalid_denied_path_glob",
                    "denied_path_globs entry invalid",
                    CowrieError::InvalidContract,
                ));
            }
        }
        Ok(())
    }

    /// Deterministic length-prefixed, domain-separated preimage (`COWRIE_LEASE_V1\0`).
    pub fn build_preimage(&self) -> Result<Vec<u8>, CowrieError> {
        self.validate_fields().map_err(|d| d.cowrie_err)?;
        let mut msg = Vec::with_capacity(256);
        msg.extend_from_slice(LEASE_V1_DOMAIN);
        push_lp_str(&mut msg, &self.lease_id)?;
        push_lp_str(&mut msg, &self.subject)?;
        push_lp_str(&mut msg, &self.workspace_root)?;
        msg.push(self.tier as u8);
        msg.extend_from_slice(&self.flags.to_le_bytes());
        msg.extend_from_slice(&self.taint_root_at_issue);
        msg.extend_from_slice(&self.max_actions.to_le_bytes());
        msg.extend_from_slice(&self.max_bytes_written.to_le_bytes());
        msg.extend_from_slice(&self.max_external_calls.to_le_bytes());
        msg.extend_from_slice(&self.max_spend_units.to_le_bytes());
        msg.extend_from_slice(&self.issued_at.to_le_bytes());
        msg.extend_from_slice(&self.expires_at.to_le_bytes());
        msg.extend_from_slice(&self.checkpoint_every_s.to_le_bytes());
        msg.extend_from_slice(&self.nonce);
        push_lp_list(&mut msg, &self.allowed_actions)?;
        push_lp_list(&mut msg, &self.allowed_tool_globs)?;
        push_lp_list(&mut msg, &self.denied_path_globs)?;
        Ok(msg)
    }

    /// Separate domain-separated preimage for `high_risk` T2 co-signature.
    pub fn build_high_risk_preimage(primary_preimage: &[u8]) -> [u8; 58] {
        let digest = sha256(primary_preimage);
        let mut out = [0u8; 58];
        out[..26].copy_from_slice(LEASE_V1_HIGH_RISK_DOMAIN);
        out[26..58].copy_from_slice(&digest);
        out
    }

    /// Sign a `LeaseTokenV1` using `owner_seed` (and `high_risk_seed` when `high_risk` is set).
    #[allow(clippy::too_many_arguments)]
    pub fn sign(
        owner_seed: &[u8; 32],
        high_risk_seed: Option<&[u8; 32]>,
        lease_id: String,
        subject: String,
        workspace_root: String,
        tier: LeaseTier,
        allowed_actions: Vec<String>,
        allowed_tool_globs: Vec<String>,
        denied_path_globs: Vec<String>,
        taint_root_at_issue: [u8; 32],
        max_actions: u64,
        max_bytes_written: u64,
        max_external_calls: u64,
        max_spend_units: u64,
        issued_at: u64,
        expires_at: u64,
        checkpoint_every_s: u64,
        nonce: [u8; 16],
        flags: u32,
    ) -> Result<Self, LeaseDenial> {
        let mut tok = Self {
            lease_id,
            subject,
            workspace_root,
            tier,
            allowed_actions,
            allowed_tool_globs,
            denied_path_globs,
            taint_root_at_issue,
            max_actions,
            max_bytes_written,
            max_external_calls,
            max_spend_units,
            issued_at,
            expires_at,
            checkpoint_every_s,
            nonce,
            flags,
            signature: [0u8; 64],
            high_risk_signature: None,
        };
        tok.validate_fields()?;
        let preimage = tok.build_preimage().map_err(|e| {
            LeaseDenial::new("ERR_LEASE_INVALID", "preimage_build_failed", e.as_str(), e)
        })?;
        tok.signature = ed25519_sign(owner_seed, &preimage);
        if tok.is_high_risk() {
            let hr_seed = high_risk_seed.ok_or_else(|| {
                LeaseDenial::new(
                    "ERR_LEASE_HIGH_RISK_REQUIRED",
                    "missing_high_risk_signing_seed",
                    "high_risk T2 lease requires an explicit high_risk signing seed for separate signature",
                    CowrieError::InvalidContract,
                )
            })?;
            let hr_msg = Self::build_high_risk_preimage(&preimage);
            tok.high_risk_signature = Some(ed25519_sign(hr_seed, &hr_msg));
        }
        Ok(tok)
    }

    /// Strictly verify field invariants, subject binding, clock/expiry, policy ceilings,
    /// primary RFC 8032 Ed25519 signature, and (if `high_risk`) separate high-risk signature.
    pub fn verify(
        &self,
        lease_pubkey: &[u8; 32],
        high_risk_pubkey: Option<&[u8; 32]>,
        expected_subject: &str,
        now_unix_secs: u64,
        policy: Option<&LeasePolicy>,
    ) -> Result<(), LeaseDenial> {
        self.validate_fields()?;

        if self.subject != expected_subject {
            return Err(LeaseDenial::new(
                "ERR_LEASE_WRONG_SUBJECT",
                "wrong_subject",
                format!(
                    "lease subject '{}' does not match session '{}'",
                    self.subject, expected_subject
                ),
                CowrieError::AuthMacMismatch,
            ));
        }

        if self.issued_at > now_unix_secs.saturating_add(MAX_CLOCK_SKEW_SECS) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_NOT_YET_VALID",
                "issued_in_future",
                format!("issued_at {} exceeds now {}", self.issued_at, now_unix_secs),
                CowrieError::AuthMacMismatch,
            ));
        }

        if now_unix_secs > self.expires_at {
            return Err(LeaseDenial::new(
                "ERR_LEASE_EXPIRED",
                "lease_expired",
                format!("now {} > expires_at {}", now_unix_secs, self.expires_at),
                CowrieError::AuthMacMismatch,
            ));
        }

        if let Some(pol) = policy {
            if self.tier > pol.effective_max_tier() {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_TIER_DENIED",
                    "tier_exceeds_policy",
                    format!(
                        "lease tier {} exceeds policy ceiling {}",
                        self.tier,
                        pol.effective_max_tier()
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            if self.is_high_risk() && !pol.allow_high_risk {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_HIGH_RISK_REQUIRED",
                    "high_risk_disallowed_by_policy",
                    "policy forbids high_risk T2 leases",
                    CowrieError::InvalidContract,
                ));
            }
            let max_ttl = pol.effective_max_ttl(self.tier);
            if self.ttl_secs() > max_ttl {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_TTL_EXCEEDED",
                    "ttl_exceeds_policy",
                    format!("lease TTL {}s exceeds policy cap {}s", self.ttl_secs(), max_ttl),
                    CowrieError::InvalidContract,
                ));
            }
            if !pol.allowed_workspace_roots.is_empty() {
                let ok_root = pol.allowed_workspace_roots.iter().any(|allowed| {
                    self.workspace_root == *allowed
                        || self
                            .workspace_root
                            .starts_with(&format!("{}/", allowed.trim_end_matches('/')))
                });
                if !ok_root {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "workspace_root_not_allowed_by_policy",
                        format!("workspace_root '{}' not in policy allowed_workspace_roots", self.workspace_root),
                        CowrieError::InvalidContract,
                    ));
                }
            }
            let ir = &pol.issue_rules;
            if ir.max_actions_ceiling > 0 && self.max_actions > ir.max_actions_ceiling {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_POLICY_CEILING",
                    "max_actions_exceeds_policy",
                    format!(
                        "max_actions {} > ceiling {}",
                        self.max_actions, ir.max_actions_ceiling
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            if ir.max_bytes_written_ceiling > 0
                && self.max_bytes_written > ir.max_bytes_written_ceiling
            {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_POLICY_CEILING",
                    "max_bytes_written_exceeds_policy",
                    format!(
                        "max_bytes_written {} > ceiling {}",
                        self.max_bytes_written, ir.max_bytes_written_ceiling
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            if ir.max_external_calls_ceiling > 0
                && self.max_external_calls > ir.max_external_calls_ceiling
            {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_POLICY_CEILING",
                    "max_external_calls_exceeds_policy",
                    format!(
                        "max_external_calls {} > ceiling {}",
                        self.max_external_calls, ir.max_external_calls_ceiling
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            if ir.max_spend_units_ceiling > 0 && self.max_spend_units > ir.max_spend_units_ceiling {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_POLICY_CEILING",
                    "max_spend_units_exceeds_policy",
                    format!(
                        "max_spend_units {} > ceiling {}",
                        self.max_spend_units, ir.max_spend_units_ceiling
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            if self.is_high_risk() && ir.require_separate_high_risk_key {
                match high_risk_pubkey {
                    Some(hk) if !ct_eq_32(hk, lease_pubkey) => {}
                    _ => {
                        return Err(LeaseDenial::new(
                            "ERR_LEASE_HIGH_RISK_REQUIRED",
                            "separate_high_risk_key_required",
                            "policy requires a distinct high_risk_pubkey for T2 co-signature",
                            CowrieError::AuthMacMismatch,
                        ));
                    }
                }
            }
        }

        let preimage = self.build_preimage().map_err(|e| {
            LeaseDenial::new("ERR_LEASE_INVALID", "preimage_build_failed", e.as_str(), e)
        })?;
        if !ed25519_verify_strict(lease_pubkey, &preimage, &self.signature) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_BAD_SIGNATURE",
                "invalid_lease_signature",
                "Ed25519 primary signature verification failed",
                CowrieError::AuthMacMismatch,
            ));
        }

        if self.is_high_risk() {
            let Some(hr_sig) = self.high_risk_signature else {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_HIGH_RISK_REQUIRED",
                    "missing_high_risk_signature",
                    "high_risk T2 lease requires separate high_risk_signature",
                    CowrieError::AuthMacMismatch,
                ));
            };
            let hr_msg = Self::build_high_risk_preimage(&preimage);
            let hr_pk = high_risk_pubkey.unwrap_or(lease_pubkey);
            if !ed25519_verify_strict(hr_pk, &hr_msg, &hr_sig) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_BAD_SIGNATURE",
                    "invalid_high_risk_signature",
                    "Ed25519 high_risk co-signature verification failed",
                    CowrieError::AuthMacMismatch,
                ));
            }
            if hr_sig == self.signature {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_BAD_SIGNATURE",
                    "duplicate_high_risk_signature",
                    "high_risk_signature must be distinct from primary signature",
                    CowrieError::AuthMacMismatch,
                ));
            }
        } else if self.high_risk_signature.is_some() {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "unexpected_high_risk_signature",
                "non-high-risk lease must not carry high_risk_signature",
                CowrieError::InvalidContract,
            ));
        }

        Ok(())
    }

    pub fn to_value(&self) -> Value {
        let mut fields = vec![
            ("allowed_actions".to_string(), Value::Array(self.allowed_actions.iter().cloned().map(Value::Str).collect())),
            ("allowed_tool_globs".to_string(), Value::Array(self.allowed_tool_globs.iter().cloned().map(Value::Str).collect())),
            ("checkpoint_every_s".to_string(), Value::Uint(self.checkpoint_every_s)),
            ("denied_path_globs".to_string(), Value::Array(self.denied_path_globs.iter().cloned().map(Value::Str).collect())),
            ("expires_at".to_string(), Value::Uint(self.expires_at)),
            ("flags".to_string(), Value::Array(flags_to_names(self.flags).into_iter().map(Value::Str).collect())),
            (
                "high_risk_signature".to_string(),
                match self.high_risk_signature {
                    Some(s) => Value::Str(to_hex(&s)),
                    None => Value::Null,
                },
            ),
            ("issued_at".to_string(), Value::Uint(self.issued_at)),
            ("lease_id".to_string(), Value::Str(self.lease_id.clone())),
            ("max_actions".to_string(), Value::Uint(self.max_actions)),
            ("max_bytes_written".to_string(), Value::Uint(self.max_bytes_written)),
            ("max_external_calls".to_string(), Value::Uint(self.max_external_calls)),
            ("max_spend_units".to_string(), Value::Uint(self.max_spend_units)),
            ("nonce".to_string(), Value::Str(to_hex(&self.nonce))),
            ("signature".to_string(), Value::Str(to_hex(&self.signature))),
            ("subject".to_string(), Value::Str(self.subject.clone())),
            ("taint_root_at_issue".to_string(), Value::Str(to_hex(&self.taint_root_at_issue))),
            ("tier".to_string(), Value::Str(self.tier.as_str().to_string())),
            ("version".to_string(), Value::Str(LEASE_V1_VERSION.to_string())),
            ("workspace_root".to_string(), Value::Str(self.workspace_root.clone())),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        Value::Map(fields)
    }

    pub fn to_json(&self) -> String {
        value_to_plain_json(&self.to_value())
    }

    pub fn from_value(val: &Value) -> Result<Self, CowrieError> {
        let Value::Map(_) = val else {
            return Err(CowrieError::InvalidContract);
        };
        let ver = val
            .get("version")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?;
        if ver != LEASE_V1_VERSION {
            return Err(CowrieError::UnsupportedVer);
        }
        let lease_id = val
            .get("lease_id")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let subject = val
            .get("subject")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let workspace_root = val
            .get("workspace_root")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let tier = match val.get("tier") {
            Some(Value::Str(s)) => {
                LeaseTier::from_str_strict(s).ok_or(CowrieError::InvalidContract)?
            }
            Some(Value::Uint(u)) if *u <= 2 => {
                LeaseTier::from_u8(*u as u8).ok_or(CowrieError::InvalidContract)?
            }
            Some(Value::Int(i)) if (0..=2).contains(i) => {
                LeaseTier::from_u8(*i as u8).ok_or(CowrieError::InvalidContract)?
            }
            _ => return Err(CowrieError::InvalidContract),
        };
        let allowed_actions = get_str_list(val, "allowed_actions")?;
        let allowed_tool_globs = get_str_list(val, "allowed_tool_globs")?;
        let denied_path_globs = get_str_list(val, "denied_path_globs")?;
        let taint_root_hex = val
            .get("taint_root_at_issue")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?;
        let taint_root_at_issue =
            parse_hex_exact::<32>(taint_root_hex).ok_or(CowrieError::InvalidContract)?;
        let max_actions = get_u64(val, "max_actions").ok_or(CowrieError::InvalidContract)?;
        let max_bytes_written =
            get_u64(val, "max_bytes_written").ok_or(CowrieError::InvalidContract)?;
        let max_external_calls =
            get_u64(val, "max_external_calls").ok_or(CowrieError::InvalidContract)?;
        let max_spend_units =
            get_u64(val, "max_spend_units").ok_or(CowrieError::InvalidContract)?;
        let issued_at = get_u64(val, "issued_at").ok_or(CowrieError::InvalidContract)?;
        let expires_at = get_u64(val, "expires_at").ok_or(CowrieError::InvalidContract)?;
        let checkpoint_every_s =
            get_u64(val, "checkpoint_every_s").ok_or(CowrieError::InvalidContract)?;
        let nonce_hex = val
            .get("nonce")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?;
        let nonce = parse_hex_exact::<16>(nonce_hex).ok_or(CowrieError::InvalidContract)?;
        let flags_val = val.get("flags").ok_or(CowrieError::InvalidContract)?;
        let flags = parse_flags_value(flags_val)?;
        let sig_hex = val
            .get("signature")
            .and_then(|v| v.as_str())
            .ok_or(CowrieError::InvalidContract)?;
        let signature = parse_hex_exact::<64>(sig_hex).ok_or(CowrieError::InvalidContract)?;
        let high_risk_signature = match val.get("high_risk_signature") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) if s.is_empty() => None,
            Some(Value::Str(s)) => {
                Some(parse_hex_exact::<64>(s).ok_or(CowrieError::InvalidContract)?)
            }
            _ => return Err(CowrieError::InvalidContract),
        };
        Ok(Self {
            lease_id,
            subject,
            workspace_root,
            tier,
            allowed_actions,
            allowed_tool_globs,
            denied_path_globs,
            taint_root_at_issue,
            max_actions,
            max_bytes_written,
            max_external_calls,
            max_spend_units,
            issued_at,
            expires_at,
            checkpoint_every_s,
            nonce,
            flags,
            signature,
            high_risk_signature,
        })
    }

    pub fn from_json(s: &str) -> Result<Self, CowrieError> {
        let val = parse_plain_json_to_value(s)?;
        Self::from_value(&val)
    }
}

/// Sign a lease from a JSON specification (all unsigned lease fields) using `owner_seed`
/// (and optional `high_risk_seed` when `high_risk` flag is set). Used by CLI & FFI.
pub fn sign_lease_v1_from_spec_json(
    owner_seed: &[u8; 32],
    high_risk_seed: Option<&[u8; 32]>,
    spec_json: &str,
) -> Result<LeaseTokenV1, LeaseDenial> {
    let val = parse_plain_json_to_value(spec_json).map_err(|e| {
        LeaseDenial::new("ERR_LEASE_INVALID", "invalid_json", e.as_str(), e)
    })?;
    let Value::Map(_) = val else {
        return Err(LeaseDenial::new(
            "ERR_LEASE_INVALID",
            "spec_not_object",
            "lease spec must be a JSON object",
            CowrieError::InvalidContract,
        ));
    };
    let req_s = |k: &str| -> Result<String, LeaseDenial> {
        val.get(k)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| {
                LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "missing_field",
                    format!("missing required string field '{}'", k),
                    CowrieError::InvalidContract,
                )
            })
    };
    let req_u = |k: &str| -> Result<u64, LeaseDenial> {
        get_u64(&val, k).ok_or_else(|| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "missing_field",
                format!("missing required u64 field '{}'", k),
                CowrieError::InvalidContract,
            )
        })
    };
    let lease_id = req_s("lease_id")?;
    let subject = req_s("subject")?;
    let workspace_root = req_s("workspace_root")?;
    let tier = match val.get("tier") {
        Some(Value::Str(s)) => LeaseTier::from_str_strict(s).ok_or_else(|| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_tier",
                format!("invalid tier '{}'", s),
                CowrieError::InvalidContract,
            )
        })?,
        Some(Value::Uint(u)) if *u <= 2 => LeaseTier::from_u8(*u as u8).unwrap(),
        Some(Value::Int(i)) if (0..=2).contains(i) => LeaseTier::from_u8(*i as u8).unwrap(),
        _ => {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "missing_tier",
                "missing or invalid tier",
                CowrieError::InvalidContract,
            ))
        }
    };
    let allowed_actions = get_str_list(&val, "allowed_actions").map_err(|e| {
        LeaseDenial::new("ERR_LEASE_INVALID", "invalid_allowed_actions", e.as_str(), e)
    })?;
    let allowed_tool_globs = get_str_list(&val, "allowed_tool_globs").map_err(|e| {
        LeaseDenial::new("ERR_LEASE_INVALID", "invalid_allowed_tool_globs", e.as_str(), e)
    })?;
    let denied_path_globs = get_str_list(&val, "denied_path_globs").map_err(|e| {
        LeaseDenial::new("ERR_LEASE_INVALID", "invalid_denied_path_globs", e.as_str(), e)
    })?;
    let taint_root_at_issue = match val.get("taint_root_at_issue") {
        None | Some(Value::Null) => compute_session_taint_root(&[]),
        Some(Value::Str(s)) => parse_hex_exact::<32>(s).ok_or_else(|| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_taint_root",
                "taint_root_at_issue must be 64-hex",
                CowrieError::InvalidContract,
            )
        })?,
        _ => {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_taint_root",
                "taint_root_at_issue must be 64-hex string",
                CowrieError::InvalidContract,
            ))
        }
    };
    let max_actions = req_u("max_actions")?;
    let max_bytes_written = get_u64(&val, "max_bytes_written").unwrap_or(0);
    let max_external_calls = get_u64(&val, "max_external_calls").unwrap_or(0);
    let max_spend_units = get_u64(&val, "max_spend_units").unwrap_or(0);
    let issued_at = req_u("issued_at")?;
    let expires_at = req_u("expires_at")?;
    let checkpoint_every_s = get_u64(&val, "checkpoint_every_s").unwrap_or(0);
    let nonce_hex = req_s("nonce")?;
    let nonce = parse_hex_exact::<16>(&nonce_hex).ok_or_else(|| {
        LeaseDenial::new(
            "ERR_LEASE_INVALID",
            "invalid_nonce",
            "nonce must be 32-hex 16 bytes",
            CowrieError::InvalidContract,
        )
    })?;
    let flags_val = val.get("flags").ok_or_else(|| {
        LeaseDenial::new(
            "ERR_LEASE_INVALID",
            "missing_flags",
            "missing flags field",
            CowrieError::InvalidContract,
        )
    })?;
    let flags = parse_flags_value(flags_val).map_err(|e| {
        LeaseDenial::new("ERR_LEASE_INVALID", "invalid_flags", e.as_str(), e)
    })?;

    LeaseTokenV1::sign(
        owner_seed,
        high_risk_seed,
        lease_id,
        subject,
        workspace_root,
        tier,
        allowed_actions,
        allowed_tool_globs,
        denied_path_globs,
        taint_root_at_issue,
        max_actions,
        max_bytes_written,
        max_external_calls,
        max_spend_units,
        issued_at,
        expires_at,
        checkpoint_every_s,
        nonce,
        flags,
    )
}

// =========================================================================
// STATELESS LEASE CHALLENGE VERIFIER (O(1) MEMORY REPLAY DEFENSE)
// =========================================================================

#[derive(Clone, Debug)]
pub struct IssuedLeaseChallenge {
    pub epoch: u64,
    pub nonce: [u8; 16],
    pub issued_at: u64,
    pub expires_at: u64,
    pub binding_mac: [u8; 32],
}

/// Stateless O(1)-memory single-use lease activation challenge verifier reusing the V2
/// monotonic-epoch HMAC-challenge pattern (`COWRIE_LEASE_CHAL_V1\0`).
pub struct StatelessLeaseChallengeVerifier {
    secret: [u8; 32],
    epoch: u64,
    active: Option<IssuedLeaseChallenge>,
}

impl StatelessLeaseChallengeVerifier {
    pub fn new(verifier_secret: [u8; 32]) -> Self {
        Self {
            secret: verifier_secret,
            epoch: 0,
            active: None,
        }
    }

    fn compute_mac(
        secret: &[u8; 32],
        epoch: u64,
        issued_at: u64,
        expires_at: u64,
        lease_id: &str,
        subject: &str,
        workspace_root: &str,
        tier: LeaseTier,
    ) -> [u8; 32] {
        let mut msg = Vec::with_capacity(
            LEASE_V1_CHALLENGE_DOMAIN.len()
                + 25
                + lease_id.len()
                + subject.len()
                + workspace_root.len()
                + 12,
        );
        msg.extend_from_slice(LEASE_V1_CHALLENGE_DOMAIN);
        msg.extend_from_slice(&epoch.to_le_bytes());
        msg.extend_from_slice(&issued_at.to_le_bytes());
        msg.extend_from_slice(&expires_at.to_le_bytes());
        msg.push(tier as u8);
        let _ = push_lp_str(&mut msg, lease_id);
        let _ = push_lp_str(&mut msg, subject);
        let _ = push_lp_str(&mut msg, workspace_root);
        hmac_sha256(secret, &msg)
    }

    pub fn issue_challenge(
        &mut self,
        lease_id: &str,
        subject: &str,
        workspace_root: &str,
        tier: LeaseTier,
        now_unix_secs: u64,
        ttl_secs: u64,
    ) -> Result<IssuedLeaseChallenge, CowrieError> {
        if !is_safe_lease_id(lease_id)
            || subject.is_empty()
            || !is_valid_canonical_workspace_root_str(workspace_root)
        {
            return Err(CowrieError::InvalidContract);
        }
        let ttl = ttl_secs.clamp(1, MAX_T2_HIGH_RISK_TTL_SECS);
        let expires_at = now_unix_secs.saturating_add(ttl);
        self.epoch = self.epoch.wrapping_add(1).max(1);
        let mac = Self::compute_mac(
            &self.secret,
            self.epoch,
            now_unix_secs,
            expires_at,
            lease_id,
            subject,
            workspace_root,
            tier,
        );
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(&mac[..16]);
        if is_all_zero_16(&nonce) {
            nonce[0] = 1;
        }
        let chal = IssuedLeaseChallenge {
            epoch: self.epoch,
            nonce,
            issued_at: now_unix_secs,
            expires_at,
            binding_mac: mac,
        };
        self.active = Some(chal.clone());
        Ok(chal)
    }

    pub fn verify_and_consume(
        &mut self,
        lease: &LeaseTokenV1,
        lease_pubkey: &[u8; 32],
        high_risk_pubkey: Option<&[u8; 32]>,
        expected_subject: &str,
        now_unix_secs: u64,
        policy: Option<&LeasePolicy>,
    ) -> Result<(), LeaseDenial> {
        let Some(chal) = self.active.take() else {
            return Err(LeaseDenial::new(
                "ERR_LEASE_REPLAYED",
                "challenge_missing_or_burned",
                "no active stateless lease challenge",
                CowrieError::AuthMacMismatch,
            ));
        };
        self.epoch = self.epoch.wrapping_add(1).max(1);
        if now_unix_secs > chal.expires_at {
            return Err(LeaseDenial::new(
                "ERR_LEASE_EXPIRED",
                "challenge_expired",
                "stateless lease challenge expired",
                CowrieError::AuthMacMismatch,
            ));
        }
        if !ct_eq_16(&lease.nonce, &chal.nonce) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_REPLAYED",
                "challenge_nonce_mismatch",
                "lease nonce does not match active stateless challenge",
                CowrieError::AuthMacMismatch,
            ));
        }
        let recomputed = Self::compute_mac(
            &self.secret,
            chal.epoch,
            chal.issued_at,
            chal.expires_at,
            &lease.lease_id,
            expected_subject,
            &lease.workspace_root,
            lease.tier,
        );
        if !ct_eq_32(&recomputed, &chal.binding_mac) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_REPLAYED",
                "challenge_binding_mismatch",
                "lease fields do not match stateless challenge binding",
                CowrieError::AuthMacMismatch,
            ));
        }
        lease.verify(
            lease_pubkey,
            high_risk_pubkey,
            expected_subject,
            now_unix_secs,
            policy,
        )
    }
}

// =========================================================================
// CHECKPOINT DIGEST & ACTION/SNAPSHOT RECORDS (CROSS-PLATFORM)
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSnapshotRecord {
    pub snapshot_id: String,
    pub path: String,
    pub existed_before: bool,
    pub pre_image_cid: Option<[u8; 34]>,
    pub pre_image_bytes: u64,
    pub post_image_cid: Option<[u8; 34]>,
    pub post_image_bytes: u64,
    pub pre_mode: Option<u32>,
    pub reversible: bool,
}

impl FileSnapshotRecord {
    pub fn to_value(&self) -> Value {
        let mut fields = vec![
            ("existed_before".to_string(), Value::Bool(self.existed_before)),
            ("path".to_string(), Value::Str(self.path.clone())),
            ("post_image_bytes".to_string(), Value::Uint(self.post_image_bytes)),
            (
                "post_image_cid".to_string(),
                match self.post_image_cid {
                    Some(c) => Value::Str(to_hex(&c)),
                    None => Value::Null,
                },
            ),
            ("pre_image_bytes".to_string(), Value::Uint(self.pre_image_bytes)),
            (
                "pre_image_cid".to_string(),
                match self.pre_image_cid {
                    Some(c) => Value::Str(to_hex(&c)),
                    None => Value::Null,
                },
            ),
            (
                "pre_mode".to_string(),
                match self.pre_mode {
                    Some(m) => Value::Uint(m as u64),
                    None => Value::Null,
                },
            ),
            ("reversible".to_string(), Value::Bool(self.reversible)),
            ("snapshot_id".to_string(), Value::Str(self.snapshot_id.clone())),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        Value::Map(fields)
    }

    pub fn from_value(v: &Value) -> Result<Self, CowrieError> {
        let snapshot_id = v
            .get("snapshot_id")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let path = v
            .get("path")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let existed_before = get_bool(v, "existed_before").ok_or(CowrieError::InvalidContract)?;
        let pre_image_cid = match v.get("pre_image_cid") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) => Some(parse_hex_exact::<34>(s).ok_or(CowrieError::InvalidContract)?),
            _ => return Err(CowrieError::InvalidContract),
        };
        let pre_image_bytes = get_u64(v, "pre_image_bytes").unwrap_or(0);
        let post_image_cid = match v.get("post_image_cid") {
            None | Some(Value::Null) => None,
            Some(Value::Str(s)) => Some(parse_hex_exact::<34>(s).ok_or(CowrieError::InvalidContract)?),
            _ => return Err(CowrieError::InvalidContract),
        };
        let post_image_bytes = get_u64(v, "post_image_bytes").unwrap_or(0);
        let pre_mode = get_u64(v, "pre_mode").map(|u| u as u32);
        let reversible = get_bool(v, "reversible").unwrap_or(false);
        Ok(Self {
            snapshot_id,
            path,
            existed_before,
            pre_image_cid,
            pre_image_bytes,
            post_image_cid,
            post_image_bytes,
            pre_mode,
            reversible,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseActionRecord {
    pub seq: u64,
    pub ts: u64,
    pub tool: String,
    pub action: String,
    pub tier: LeaseTier,
    pub args_hash: [u8; 32],
    pub bytes_written: u64,
    pub external: bool,
    pub spend_units: u64,
    pub snapshots: Vec<FileSnapshotRecord>,
    pub rolled_back: bool,
}

impl LeaseActionRecord {
    pub fn to_value(&self) -> Value {
        let mut fields = vec![
            ("action".to_string(), Value::Str(self.action.clone())),
            ("args_hash".to_string(), Value::Str(to_hex(&self.args_hash))),
            ("bytes_written".to_string(), Value::Uint(self.bytes_written)),
            ("external".to_string(), Value::Bool(self.external)),
            ("rolled_back".to_string(), Value::Bool(self.rolled_back)),
            ("seq".to_string(), Value::Uint(self.seq)),
            (
                "snapshots".to_string(),
                Value::Array(self.snapshots.iter().map(|s| s.to_value()).collect()),
            ),
            ("spend_units".to_string(), Value::Uint(self.spend_units)),
            ("tier".to_string(), Value::Str(self.tier.as_str().to_string())),
            ("tool".to_string(), Value::Str(self.tool.clone())),
            ("ts".to_string(), Value::Uint(self.ts)),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        Value::Map(fields)
    }

    pub fn from_value(v: &Value) -> Result<Self, CowrieError> {
        let seq = get_u64(v, "seq").ok_or(CowrieError::InvalidContract)?;
        let ts = get_u64(v, "ts").unwrap_or(0);
        let tool = v
            .get("tool")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let action = v
            .get("action")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let tier = v
            .get("tier")
            .and_then(|x| x.as_str())
            .and_then(LeaseTier::from_str_strict)
            .ok_or(CowrieError::InvalidContract)?;
        let args_hash = v
            .get("args_hash")
            .and_then(|x| x.as_str())
            .and_then(parse_hex_exact::<32>)
            .ok_or(CowrieError::InvalidContract)?;
        let bytes_written = get_u64(v, "bytes_written").unwrap_or(0);
        let external = get_bool(v, "external").unwrap_or(false);
        let spend_units = get_u64(v, "spend_units").unwrap_or(0);
        let rolled_back = get_bool(v, "rolled_back").unwrap_or(false);
        let mut snapshots = Vec::new();
        if let Some(Value::Array(arr)) = v.get("snapshots") {
            for item in arr {
                snapshots.push(FileSnapshotRecord::from_value(item)?);
            }
        }
        Ok(Self {
            seq,
            ts,
            tool,
            action,
            tier,
            args_hash,
            bytes_written,
            external,
            spend_units,
            snapshots,
            rolled_back,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlaggedActionRecord {
    pub after_seq: u64,
    pub ts: u64,
    pub tool: String,
    pub action: String,
    pub reason: String,
    pub detail: String,
}

impl FlaggedActionRecord {
    pub fn to_value(&self) -> Value {
        let mut fields = vec![
            ("action".to_string(), Value::Str(self.action.clone())),
            ("after_seq".to_string(), Value::Uint(self.after_seq)),
            ("detail".to_string(), Value::Str(self.detail.clone())),
            ("reason".to_string(), Value::Str(self.reason.clone())),
            ("tool".to_string(), Value::Str(self.tool.clone())),
            ("ts".to_string(), Value::Uint(self.ts)),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        Value::Map(fields)
    }

    pub fn from_value(v: &Value) -> Result<Self, CowrieError> {
        Ok(Self {
            after_seq: get_u64(v, "after_seq").unwrap_or(0),
            ts: get_u64(v, "ts").unwrap_or(0),
            tool: v
                .get("tool")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            action: v
                .get("action")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            reason: v
                .get("reason")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            detail: v
                .get("detail")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaintedReadEvent {
    pub after_seq: u64,
    pub ts: u64,
    pub cid: [u8; 34],
}

impl TaintedReadEvent {
    pub fn to_value(&self) -> Value {
        Value::Map(vec![
            ("after_seq".to_string(), Value::Uint(self.after_seq)),
            ("cid".to_string(), Value::Str(to_hex(&self.cid))),
            ("ts".to_string(), Value::Uint(self.ts)),
        ])
    }

    pub fn from_value(v: &Value) -> Result<Self, CowrieError> {
        let cid = v
            .get("cid")
            .and_then(|x| x.as_str())
            .and_then(parse_hex_exact::<34>)
            .ok_or(CowrieError::InvalidContract)?;
        Ok(Self {
            after_seq: get_u64(v, "after_seq").unwrap_or(0),
            ts: get_u64(v, "ts").unwrap_or(0),
            cid,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseDurableState {
    pub lease_id: String,
    pub subject: String,
    pub workspace_root: String,
    pub tier: LeaseTier,
    pub flags: u32,
    pub nonce: [u8; 16],
    pub taint_root_at_issue: [u8; 32],
    pub current_taint_root: [u8; 32],
    pub issued_at: u64,
    pub expires_at: u64,
    pub checkpoint_every_s: u64,
    pub max_actions: u64,
    pub max_bytes_written: u64,
    pub max_external_calls: u64,
    pub max_spend_units: u64,
    pub actions_used: u64,
    pub bytes_written: u64,
    pub external_calls_used: u64,
    pub spend_units_used: u64,
    pub tainted_reads_since_issue: u64,
    pub burned: bool,
    pub revoked: bool,
    pub next_seq: u64,
    pub actions: Vec<LeaseActionRecord>,
    pub flagged_actions: Vec<FlaggedActionRecord>,
    pub tainted_reads: Vec<TaintedReadEvent>,
}

impl LeaseDurableState {
    pub fn new_from_lease(lease: &LeaseTokenV1) -> Self {
        Self {
            lease_id: lease.lease_id.clone(),
            subject: lease.subject.clone(),
            workspace_root: lease.workspace_root.clone(),
            tier: lease.tier,
            flags: lease.flags,
            nonce: lease.nonce,
            taint_root_at_issue: lease.taint_root_at_issue,
            current_taint_root: lease.taint_root_at_issue,
            issued_at: lease.issued_at,
            expires_at: lease.expires_at,
            checkpoint_every_s: lease.checkpoint_every_s,
            max_actions: lease.max_actions,
            max_bytes_written: lease.max_bytes_written,
            max_external_calls: lease.max_external_calls,
            max_spend_units: lease.max_spend_units,
            actions_used: 0,
            bytes_written: 0,
            external_calls_used: 0,
            spend_units_used: 0,
            tainted_reads_since_issue: 0,
            burned: false,
            revoked: false,
            next_seq: 1,
            actions: Vec::new(),
            flagged_actions: Vec::new(),
            tainted_reads: Vec::new(),
        }
    }

    pub fn current_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    pub fn to_value(&self) -> Value {
        let mut fields = vec![
            (
                "actions".to_string(),
                Value::Array(self.actions.iter().map(|a| a.to_value()).collect()),
            ),
            ("actions_used".to_string(), Value::Uint(self.actions_used)),
            ("burned".to_string(), Value::Bool(self.burned)),
            ("bytes_written".to_string(), Value::Uint(self.bytes_written)),
            ("checkpoint_every_s".to_string(), Value::Uint(self.checkpoint_every_s)),
            (
                "current_taint_root".to_string(),
                Value::Str(to_hex(&self.current_taint_root)),
            ),
            ("expires_at".to_string(), Value::Uint(self.expires_at)),
            (
                "external_calls_used".to_string(),
                Value::Uint(self.external_calls_used),
            ),
            (
                "flagged_actions".to_string(),
                Value::Array(self.flagged_actions.iter().map(|f| f.to_value()).collect()),
            ),
            (
                "flags".to_string(),
                Value::Array(flags_to_names(self.flags).into_iter().map(Value::Str).collect()),
            ),
            ("issued_at".to_string(), Value::Uint(self.issued_at)),
            ("lease_id".to_string(), Value::Str(self.lease_id.clone())),
            ("max_actions".to_string(), Value::Uint(self.max_actions)),
            (
                "max_bytes_written".to_string(),
                Value::Uint(self.max_bytes_written),
            ),
            (
                "max_external_calls".to_string(),
                Value::Uint(self.max_external_calls),
            ),
            ("max_spend_units".to_string(), Value::Uint(self.max_spend_units)),
            ("next_seq".to_string(), Value::Uint(self.next_seq)),
            ("nonce".to_string(), Value::Str(to_hex(&self.nonce))),
            ("revoked".to_string(), Value::Bool(self.revoked)),
            (
                "spend_units_used".to_string(),
                Value::Uint(self.spend_units_used),
            ),
            ("subject".to_string(), Value::Str(self.subject.clone())),
            (
                "taint_root_at_issue".to_string(),
                Value::Str(to_hex(&self.taint_root_at_issue)),
            ),
            (
                "tainted_reads".to_string(),
                Value::Array(self.tainted_reads.iter().map(|t| t.to_value()).collect()),
            ),
            (
                "tainted_reads_since_issue".to_string(),
                Value::Uint(self.tainted_reads_since_issue),
            ),
            ("tier".to_string(), Value::Str(self.tier.as_str().to_string())),
            (
                "workspace_root".to_string(),
                Value::Str(self.workspace_root.clone()),
            ),
        ];
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        Value::Map(fields)
    }

    pub fn from_value(v: &Value) -> Result<Self, CowrieError> {
        let lease_id = v
            .get("lease_id")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let subject = v
            .get("subject")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let workspace_root = v
            .get("workspace_root")
            .and_then(|x| x.as_str())
            .ok_or(CowrieError::InvalidContract)?
            .to_string();
        let tier = v
            .get("tier")
            .and_then(|x| x.as_str())
            .and_then(LeaseTier::from_str_strict)
            .ok_or(CowrieError::InvalidContract)?;
        let flags = v
            .get("flags")
            .ok_or(CowrieError::InvalidContract)
            .and_then(parse_flags_value)?;
        let nonce = v
            .get("nonce")
            .and_then(|x| x.as_str())
            .and_then(parse_hex_exact::<16>)
            .ok_or(CowrieError::InvalidContract)?;
        let taint_root_at_issue = v
            .get("taint_root_at_issue")
            .and_then(|x| x.as_str())
            .and_then(parse_hex_exact::<32>)
            .ok_or(CowrieError::InvalidContract)?;
        let current_taint_root = v
            .get("current_taint_root")
            .and_then(|x| x.as_str())
            .and_then(parse_hex_exact::<32>)
            .unwrap_or(taint_root_at_issue);
        let mut actions = Vec::new();
        if let Some(Value::Array(arr)) = v.get("actions") {
            for item in arr {
                actions.push(LeaseActionRecord::from_value(item)?);
            }
        }
        let mut flagged_actions = Vec::new();
        if let Some(Value::Array(arr)) = v.get("flagged_actions") {
            for item in arr {
                flagged_actions.push(FlaggedActionRecord::from_value(item)?);
            }
        }
        let mut tainted_reads = Vec::new();
        if let Some(Value::Array(arr)) = v.get("tainted_reads") {
            for item in arr {
                tainted_reads.push(TaintedReadEvent::from_value(item)?);
            }
        }
        Ok(Self {
            lease_id,
            subject,
            workspace_root,
            tier,
            flags,
            nonce,
            taint_root_at_issue,
            current_taint_root,
            issued_at: get_u64(v, "issued_at").unwrap_or(0),
            expires_at: get_u64(v, "expires_at").unwrap_or(0),
            checkpoint_every_s: get_u64(v, "checkpoint_every_s").unwrap_or(0),
            max_actions: get_u64(v, "max_actions").unwrap_or(0),
            max_bytes_written: get_u64(v, "max_bytes_written").unwrap_or(0),
            max_external_calls: get_u64(v, "max_external_calls").unwrap_or(0),
            max_spend_units: get_u64(v, "max_spend_units").unwrap_or(0),
            actions_used: get_u64(v, "actions_used").unwrap_or(0),
            bytes_written: get_u64(v, "bytes_written").unwrap_or(0),
            external_calls_used: get_u64(v, "external_calls_used").unwrap_or(0),
            spend_units_used: get_u64(v, "spend_units_used").unwrap_or(0),
            tainted_reads_since_issue: get_u64(v, "tainted_reads_since_issue").unwrap_or(0),
            burned: get_bool(v, "burned").unwrap_or(false),
            revoked: get_bool(v, "revoked").unwrap_or(false),
            next_seq: get_u64(v, "next_seq").unwrap_or(1),
            actions,
            flagged_actions,
            tainted_reads,
        })
    }

    /// Build the compact human-readable Checkpoint Digest JSON (`COWRIE_LEASE_DIGEST_V1`)
    /// covering all events strictly after `since_seq` plus deterministic content-addressed `digest_cid`.
    pub fn build_checkpoint_digest(&self, since_seq: u64, checkpoint_at: u64) -> Result<Value, CowrieError> {
        let mut files_changed: Vec<Value> = Vec::new();
        let mut external_calls: Vec<Value> = Vec::new();
        let mut through_seq = since_seq;

        for act in &self.actions {
            if act.seq <= since_seq {
                continue;
            }
            if act.seq > through_seq {
                through_seq = act.seq;
            }
            for snap in &act.snapshots {
                let effective_cid = snap.post_image_cid.or(snap.pre_image_cid);
                let eff_bytes = if snap.post_image_bytes > 0 {
                    snap.post_image_bytes
                } else {
                    act.bytes_written
                };
                files_changed.push(Value::Map(vec![
                    ("bytes".to_string(), Value::Uint(eff_bytes)),
                    (
                        "cid".to_string(),
                        match effective_cid {
                            Some(c) => Value::Str(to_hex(&c)),
                            None => Value::Null,
                        },
                    ),
                    ("path".to_string(), Value::Str(snap.path.clone())),
                    (
                        "post_image_cid".to_string(),
                        match snap.post_image_cid {
                            Some(c) => Value::Str(to_hex(&c)),
                            None => Value::Null,
                        },
                    ),
                    (
                        "pre_image_cid".to_string(),
                        match snap.pre_image_cid {
                            Some(c) => Value::Str(to_hex(&c)),
                            None => Value::Null,
                        },
                    ),
                    ("reversible".to_string(), Value::Bool(snap.reversible)),
                    ("rolled_back".to_string(), Value::Bool(act.rolled_back)),
                    ("seq".to_string(), Value::Uint(act.seq)),
                    ("snapshot_id".to_string(), Value::Str(snap.snapshot_id.clone())),
                ]));
            }
            if act.external {
                external_calls.push(Value::Map(vec![
                    ("action".to_string(), Value::Str(act.action.clone())),
                    ("args_hash".to_string(), Value::Str(to_hex(&act.args_hash))),
                    ("seq".to_string(), Value::Uint(act.seq)),
                    ("spend_units".to_string(), Value::Uint(act.spend_units)),
                    ("tier".to_string(), Value::Str(act.tier.as_str().to_string())),
                    ("tool".to_string(), Value::Str(act.tool.clone())),
                    ("ts".to_string(), Value::Uint(act.ts)),
                ]));
            }
        }

        // Tainted reads strictly after `since_seq`: if since_seq == 0 include after_seq >= 0;
        // if since_seq > 0 include events recorded at or after sequence `since_seq` (i.e. after_seq >= since_seq).
        let tainted_reads_since_checkpoint = self
            .tainted_reads
            .iter()
            .filter(|ev| {
                if since_seq == 0 {
                    true
                } else {
                    ev.after_seq >= since_seq
                }
            })
            .count() as u64;

        let flagged_actions: Vec<Value> = self
            .flagged_actions
            .iter()
            .filter(|fl| {
                if since_seq == 0 {
                    true
                } else {
                    fl.after_seq >= since_seq
                }
            })
            .map(|fl| fl.to_value())
            .collect();

        let actions_remaining = self.max_actions.saturating_sub(self.actions_used);

        let budget_burn = Value::Map(vec![
            ("actions_used".to_string(), Value::Uint(self.actions_used)),
            ("bytes_written".to_string(), Value::Uint(self.bytes_written)),
            (
                "external_calls_used".to_string(),
                Value::Uint(self.external_calls_used),
            ),
            ("max_actions".to_string(), Value::Uint(self.max_actions)),
            (
                "max_bytes_written".to_string(),
                Value::Uint(self.max_bytes_written),
            ),
            (
                "max_external_calls".to_string(),
                Value::Uint(self.max_external_calls),
            ),
            ("max_spend_units".to_string(), Value::Uint(self.max_spend_units)),
            (
                "spend_units_used".to_string(),
                Value::Uint(self.spend_units_used),
            ),
        ]);

        let mut body_fields = vec![
            ("actions_remaining".to_string(), Value::Uint(actions_remaining)),
            ("budget_burn".to_string(), budget_burn),
            ("checkpoint_at".to_string(), Value::Uint(checkpoint_at)),
            (
                "current_taint_root".to_string(),
                Value::Str(to_hex(&self.current_taint_root)),
            ),
            ("external_calls".to_string(), Value::Array(external_calls)),
            ("files_changed".to_string(), Value::Array(files_changed)),
            ("flagged_actions".to_string(), Value::Array(flagged_actions)),
            ("lease_id".to_string(), Value::Str(self.lease_id.clone())),
            ("since_seq".to_string(), Value::Uint(since_seq)),
            ("subject".to_string(), Value::Str(self.subject.clone())),
            (
                "taint_root_at_issue".to_string(),
                Value::Str(to_hex(&self.taint_root_at_issue)),
            ),
            (
                "tainted_reads_since_checkpoint".to_string(),
                Value::Uint(tainted_reads_since_checkpoint),
            ),
            (
                "tainted_reads_total".to_string(),
                Value::Uint(self.tainted_reads_since_issue),
            ),
            ("through_seq".to_string(), Value::Uint(through_seq)),
            ("tier".to_string(), Value::Str(self.tier.as_str().to_string())),
            (
                "version".to_string(),
                Value::Str(LEASE_DIGEST_V1_VERSION.to_string()),
            ),
            (
                "workspace_root".to_string(),
                Value::Str(self.workspace_root.clone()),
            ),
        ];
        body_fields.sort_by(|a, b| a.0.cmp(&b.0));

        // Compute canonical content-addressed `digest_cid` over the COWR frame of the digest body
        let body_val = Value::Map(body_fields.clone());
        let frame = encode_frame(&body_val, AUTH_SYS_POLICY, EPI_OBSERVED)?;
        let digest_cid = content_address(&frame);

        body_fields.push(("digest_cid".to_string(), Value::Str(to_hex(&digest_cid))));
        body_fields.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Value::Map(body_fields))
    }
}

// =========================================================================
// TOOL ARGUMENT PATH & WRITE-BYTE EXTRACTION (CROSS-PLATFORM)
// =========================================================================

fn is_path_arg_key(k: &str) -> bool {
    let lower = k.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "path"
            | "file_path"
            | "filepath"
            | "file"
            | "target"
            | "target_path"
            | "dest"
            | "destination"
            | "destination_path"
            | "source"
            | "source_path"
            | "from"
            | "to"
            | "old_path"
            | "new_path"
            | "output_path"
            | "out"
            | "filename"
            | "dir"
            | "directory"
            | "paths"
            | "files"
    )
}

fn is_content_arg_key(k: &str) -> bool {
    let lower = k.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "content"
            | "contents"
            | "data"
            | "text"
            | "body"
            | "new_str"
            | "newtext"
            | "new_text"
            | "replacement"
            | "patch"
            | "diff"
            | "bytes"
            | "value"
    )
}

fn collect_paths_and_bytes(val: &Value, paths: &mut Vec<String>, bytes: &mut u64, depth: usize) {
    if depth > 16 {
        return;
    }
    match val {
        Value::Map(entries) => {
            for (k, v) in entries {
                if k.starts_with("_cowrie_") {
                    continue;
                }
                if is_path_arg_key(k) {
                    match v {
                        Value::Str(s) => paths.push(s.clone()),
                        Value::Array(items) => {
                            for it in items {
                                if let Value::Str(s) = it {
                                    paths.push(s.clone());
                                }
                            }
                        }
                        _ => {}
                    }
                } else if is_content_arg_key(k) {
                    match v {
                        Value::Str(s) => *bytes = bytes.saturating_add(s.len() as u64),
                        Value::Bytes(b) => *bytes = bytes.saturating_add(b.len() as u64),
                        _ => {}
                    }
                } else if matches!(k.as_str(), "edits" | "changes" | "operations" | "entries") {
                    collect_paths_and_bytes(v, paths, bytes, depth + 1);
                }
            }
        }
        Value::Array(items) => {
            for it in items {
                collect_paths_and_bytes(it, paths, bytes, depth + 1);
            }
        }
        _ => {}
    }
}

/// Extract target paths, estimated bytes written, and spend units from MCP tool arguments.
pub fn extract_write_targets_and_cost(args: &Value, action: &str) -> (Vec<String>, u64, u64) {
    let mut paths = Vec::new();
    let mut est_bytes = 0u64;
    collect_paths_and_bytes(args, &mut paths, &mut est_bytes, 0);
    // Deduplicate paths preserving order
    let mut seen = HashSet::new();
    paths.retain(|p| seen.insert(p.clone()));

    let spend_units = get_u64(args, "spend_units")
        .or_else(|| get_u64(args, "cost_units"))
        .or_else(|| get_u64(args, "amount_cents"))
        .unwrap_or(if action == "payment" { 1 } else { 0 });

    (paths, est_bytes, spend_units)
}

// =========================================================================
// HOST-SIDE WORKSPACE CANONICALIZATION, REVOCATIONS, SNAPSHOTS & ROLLBACK
// (NON-WASM HOSTS)
// =========================================================================

#[cfg(not(target_arch = "wasm32"))]
pub mod host {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::OsString;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Component, Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use cowrie_core::ed25519::NonceLedger;
    use cowrie_core::trust::is_secret_path;

    static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    #[cfg(unix)]
    fn o_nofollow_flag() -> i32 {
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        {
            0o100000
        }
        #[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
        {
            0o400000
        }
        #[cfg(target_os = "macos")]
        {
            0x0100
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            0
        }
    }

    #[cfg(unix)]
    mod lease_flock {
        extern "C" {
            pub fn flock(fd: i32, operation: i32) -> i32;
        }
        pub const LOCK_EX: i32 = 2;
    }

    fn open_unique_atomic_tmp(parent: &Path, fname: &str, mode_0777: u32) -> Result<(PathBuf, File), CowrieError> {
        for _ in 0..64 {
            let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0);
            let tmp = parent.join(format!(".{}.{}.{}.{:08x}.tmp", fname, std::process::id(), seq, ts));
            let mut oo = OpenOptions::new();
            oo.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                oo.mode(mode_0777 & 0o777);
            }
            #[cfg(not(unix))]
            let _ = mode_0777;
            match oo.open(&tmp) {
                Ok(f) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        if f.set_permissions(fs::Permissions::from_mode(mode_0777 & 0o777))
                            .is_err()
                        {
                            drop(f);
                            let _ = fs::remove_file(&tmp);
                            return Err(CowrieError::IoError);
                        }
                    }
                    return Ok((tmp, f));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Err(CowrieError::IoError),
            }
        }
        Err(CowrieError::IoError)
    }

    pub fn write_atomic_0600(path: &Path, data: &[u8]) -> Result<(), CowrieError> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|_| CowrieError::IoError)?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cowrie_lease");
        let (tmp, mut f) = open_unique_atomic_tmp(parent, fname, 0o600)?;

        let res = (|| -> Result<(), CowrieError> {
            f.write_all(data).map_err(|_| CowrieError::IoError)?;
            f.sync_all().map_err(|_| CowrieError::IoError)?;
            Ok(())
        })();
        drop(f);
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err(CowrieError::IoError);
        }
        if let Ok(df) = File::open(parent) {
            let _ = df.sync_all();
        }
        Ok(())
    }

    fn write_atomic_with_mode(path: &Path, data: &[u8], mode_opt: Option<u32>) -> Result<(), CowrieError> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|_| CowrieError::IoError)?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("restore");
        let desired_mode = mode_opt.unwrap_or(0o644) & 0o777;
        let (tmp, mut f) = open_unique_atomic_tmp(parent, fname, desired_mode)?;

        let res = (|| -> Result<(), CowrieError> {
            f.write_all(data).map_err(|_| CowrieError::IoError)?;
            f.sync_all().map_err(|_| CowrieError::IoError)?;
            Ok(())
        })();
        drop(f);
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        // Refuse if target became a symlink right before rename
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                let _ = fs::remove_file(&tmp);
                return Err(CowrieError::InvalidContract);
            }
        }
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err(CowrieError::IoError);
        }
        if let Ok(df) = File::open(parent) {
            let _ = df.sync_all();
        }
        Ok(())
    }

    fn read_file_nofollow_bounded(path: &Path, max_bytes: u64) -> Result<(Vec<u8>, Option<u32>), CowrieError> {
        let mut oo = OpenOptions::new();
        oo.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            oo.custom_flags(o_nofollow_flag());
        }
        let f = oo.open(path).map_err(|_| CowrieError::IoError)?;
        let meta = f.metadata().map_err(|_| CowrieError::IoError)?;
        if !meta.file_type().is_file() {
            return Err(CowrieError::InvalidContract);
        }
        if meta.len() > max_bytes {
            return Err(CowrieError::AllocLimit);
        }
        #[cfg(unix)]
        let mode = {
            use std::os::unix::fs::PermissionsExt;
            Some(meta.permissions().mode() & 0o777)
        };
        #[cfg(not(unix))]
        let mode = None;
        let mut buf = Vec::with_capacity(meta.len() as usize);
        let mut limited = f.take(max_bytes.saturating_add(1));
        limited.read_to_end(&mut buf).map_err(|_| CowrieError::IoError)?;
        if (buf.len() as u64) > max_bytes {
            return Err(CowrieError::AllocLimit);
        }
        Ok((buf, mode))
    }

    fn percent_decode_path(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' && i + 2 < b.len() {
                if let (Some(h1), Some(h2)) = (
                    (b[i + 1] as char).to_digit(16),
                    (b[i + 2] as char).to_digit(16),
                ) {
                    out.push(((h1 << 4) | h2) as u8);
                    i += 3;
                    continue;
                }
            }
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8(out).unwrap_or_else(|_| s.to_string())
    }

    fn normalize_input_path_str(raw: &str) -> Result<String, LeaseDenial> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.bytes().any(|b| b == 0 || b < 0x20) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_PATH_ESCAPE",
                "invalid_path_chars",
                "target path is empty or contains NUL/control bytes",
                CowrieError::InvalidContract,
            ));
        }
        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("file://") {
            let mut rest = &trimmed[7..];
            if let Some(qpos) = rest.find(|c| c == '?' || c == '#') {
                rest = &rest[..qpos];
            }
            let decoded = if rest.starts_with('/') {
                percent_decode_path(rest)
            } else if rest.len() >= 10 && rest[..10].eq_ignore_ascii_case("localhost/") {
                percent_decode_path(&rest[9..])
            } else {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "non_local_file_uri",
                    "remote file:// URI refused",
                    CowrieError::InvalidContract,
                ));
            };
            if decoded.bytes().any(|b| b == 0 || b < 0x20) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "invalid_path_chars",
                    "decoded file:// URI contains NUL/control bytes",
                    CowrieError::InvalidContract,
                ));
            }
            return Ok(decoded);
        }
        Ok(trimmed.to_string())
    }

    /// Verify that `workspace_root_str` exists on the host, is a directory, and its real
    /// canonicalized path matches `workspace_root_str` exactly (no symlink root spoofing).
    pub fn pin_canonical_workspace_root(workspace_root_str: &str) -> Result<PathBuf, LeaseDenial> {
        if !is_valid_canonical_workspace_root_str(workspace_root_str) {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "invalid_workspace_root",
                format!("workspace_root '{}' is not canonical absolute", workspace_root_str),
                CowrieError::InvalidContract,
            ));
        }
        let canon = fs::canonicalize(Path::new(workspace_root_str)).map_err(|_| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "workspace_root_missing",
                format!("workspace_root '{}' does not exist on host", workspace_root_str),
                CowrieError::IoError,
            )
        })?;
        let meta = fs::metadata(&canon).map_err(|_| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "workspace_root_stat_failed",
                format!("cannot stat workspace_root '{}'", workspace_root_str),
                CowrieError::IoError,
            )
        })?;
        if !meta.is_dir() {
            return Err(LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "workspace_root_not_dir",
                format!("workspace_root '{}' is not a directory", workspace_root_str),
                CowrieError::InvalidContract,
            ));
        }
        let canon_str = canon.to_str().ok_or_else(|| {
            LeaseDenial::new(
                "ERR_LEASE_INVALID",
                "workspace_root_non_utf8",
                "workspace_root is not valid UTF-8",
                CowrieError::InvalidUtf8,
            )
        })?;
        if canon_str != workspace_root_str {
            return Err(LeaseDenial::new(
                "ERR_LEASE_PATH_ESCAPE",
                "workspace_root_not_canonical",
                format!(
                    "lease workspace_root '{}' does not match host canonical '{}'",
                    workspace_root_str, canon_str
                ),
                CowrieError::InvalidContract,
            ));
        }
        Ok(canon)
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ResolvedWorkspacePath {
        pub abs_path: PathBuf,
        pub requested_rel: String,
        pub canonical_rel: String,
        pub traversed_symlink: bool,
    }

    /// Resolve a tool's target path strictly against the **host-pinned** `pinned_root`
    /// (NEVER using process or child CWD!).
    ///
    /// Security invariants enforced:
    /// 1. Refuses any `..` traversal component (`Component::ParentDir`).
    /// 2. Refuses any absolute path outside `pinned_root` or equal to `pinned_root`.
    /// 3. Iteratively walks every path component with `symlink_metadata` (including dangling
    ///    symlinks!) up to 40 symlink hops; refuses any symlink pointing outside `pinned_root`
    ///    or forming a loop.
    /// 4. Returns both `requested_rel` and `canonical_rel` so downstream T2-surface, secret-path,
    ///    and `denied_path_globs` checks cannot be bypassed by an intra-workspace symlink alias!
    pub fn resolve_workspace_path(
        pinned_root: &Path,
        raw_path: &str,
    ) -> Result<ResolvedWorkspacePath, LeaseDenial> {
        let norm_in = normalize_input_path_str(raw_path)?;
        // Reject Windows-style backslash traversal tricks on POSIX
        if norm_in.contains('\\') {
            return Err(LeaseDenial::new(
                "ERR_LEASE_PATH_ESCAPE",
                "backslash_in_path",
                format!("backslash not permitted in workspace path '{}'", raw_path),
                CowrieError::InvalidContract,
            ));
        }
        let p = Path::new(&norm_in);

        // Step 1: Reject ANY `..` component immediately before touching the filesystem
        for comp in p.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "path_traversal_refused",
                    format!("'..' traversal refused in path '{}'", raw_path),
                    CowrieError::InvalidContract,
                ));
            }
        }

        // Step 2: Anchor relative paths strictly to `pinned_root`; verify absolute paths stay inside `pinned_root`
        let rel_comps: Vec<OsString> = if p.is_absolute() {
            match p.strip_prefix(pinned_root) {
                Ok(rel) => rel
                    .components()
                    .filter_map(|c| match c {
                        Component::Normal(s) => Some(s.to_os_string()),
                        Component::CurDir => None,
                        _ => None,
                    })
                    .collect(),
                Err(_) => {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "path_outside_workspace",
                        format!("absolute path '{}' is outside pinned workspace root", raw_path),
                        CowrieError::InvalidContract,
                    ));
                }
            }
        } else {
            p.components()
                .filter_map(|c| match c {
                    Component::Normal(s) => Some(s.to_os_string()),
                    Component::CurDir => None,
                    _ => None,
                })
                .collect()
        };

        if rel_comps.is_empty() {
            return Err(LeaseDenial::new(
                "ERR_LEASE_PATH_ESCAPE",
                "workspace_root_target_refused",
                "cannot target workspace root directory itself",
                CowrieError::InvalidContract,
            ));
        }

        let requested_rel = rel_comps
            .iter()
            .map(|s| s.to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");

        // Step 3: Component-by-component walk resolving existing AND dangling symlinks
        let mut cur = pinned_root.to_path_buf();
        let mut queue: VecDeque<OsString> = rel_comps.into_iter().collect();
        let mut hops = 0usize;
        let mut traversed_symlink = false;

        while let Some(seg) = queue.pop_front() {
            if seg == ".." {
                if cur == pinned_root || !cur.starts_with(pinned_root) {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "symlink_escape_refused",
                        format!("symlink target escapes workspace root for '{}'", raw_path),
                        CowrieError::InvalidContract,
                    ));
                }
                cur.pop();
                if !cur.starts_with(pinned_root) {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "symlink_escape_refused",
                        format!("symlink target escapes workspace root for '{}'", raw_path),
                        CowrieError::InvalidContract,
                    ));
                }
                continue;
            }
            if seg == "." || seg.is_empty() {
                continue;
            }
            let next = cur.join(&seg);
            match fs::symlink_metadata(&next) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        traversed_symlink = true;
                        hops += 1;
                        if hops > 40 {
                            return Err(LeaseDenial::new(
                                "ERR_LEASE_PATH_ESCAPE",
                                "symlink_loop_refused",
                                format!("symlink hop limit exceeded for '{}'", raw_path),
                                CowrieError::InvalidContract,
                            ));
                        }
                        let target = fs::read_link(&next).map_err(|_| {
                            LeaseDenial::new(
                                "ERR_LEASE_PATH_ESCAPE",
                                "symlink_read_failed",
                                format!("failed to read symlink '{}'", raw_path),
                                CowrieError::IoError,
                            )
                        })?;
                        let target_for_comps = if target.is_absolute() {
                            match target.strip_prefix(pinned_root) {
                                Ok(rel_t) => {
                                    cur = pinned_root.to_path_buf();
                                    rel_t.to_path_buf()
                                }
                                Err(_) => {
                                    return Err(LeaseDenial::new(
                                        "ERR_LEASE_PATH_ESCAPE",
                                        "symlink_escape_refused",
                                        format!(
                                            "symlink '{}' targets outside pinned workspace root",
                                            raw_path
                                        ),
                                        CowrieError::InvalidContract,
                                    ));
                                }
                            }
                        } else {
                            target
                        };
                        let target_comps: Vec<OsString> = target_for_comps
                            .components()
                            .filter_map(|c| match c {
                                Component::RootDir | Component::CurDir => None,
                                Component::ParentDir => Some(OsString::from("..")),
                                Component::Normal(s) => Some(s.to_os_string()),
                                Component::Prefix(pr) => Some(pr.as_os_str().to_os_string()),
                            })
                            .collect();
                        for tc in target_comps.into_iter().rev() {
                            queue.push_front(tc);
                        }
                        continue;
                    }
                    cur = next;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Remaining components do not exist yet; cur is already verified inside pinned_root
                    cur = next;
                    while let Some(rem) = queue.pop_front() {
                        if rem == ".." {
                            return Err(LeaseDenial::new(
                                "ERR_LEASE_PATH_ESCAPE",
                                "symlink_escape_refused",
                                format!("dangling symlink escapes workspace root for '{}'", raw_path),
                                CowrieError::InvalidContract,
                            ));
                        }
                        if rem != "." && !rem.is_empty() {
                            cur.push(rem);
                        }
                    }
                    break;
                }
                Err(_) => {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "path_stat_failed",
                        format!("cannot inspect path '{}' inside workspace", raw_path),
                        CowrieError::IoError,
                    ));
                }
            }
        }

        if !cur.starts_with(pinned_root) || cur == pinned_root {
            return Err(LeaseDenial::new(
                "ERR_LEASE_PATH_ESCAPE",
                "symlink_escape_refused",
                format!("resolved path escapes pinned workspace root for '{}'", raw_path),
                CowrieError::InvalidContract,
            ));
        }

        let canonical_rel = cur
            .strip_prefix(pinned_root)
            .map_err(|_| {
                LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "path_outside_workspace",
                    format!("resolved path outside pinned workspace root for '{}'", raw_path),
                    CowrieError::InvalidContract,
                )
            })?
            .to_str()
            .ok_or_else(|| {
                LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "path_non_utf8",
                    "resolved path is not valid UTF-8",
                    CowrieError::InvalidUtf8,
                )
            })?
            .to_string();

        Ok(ResolvedWorkspacePath {
            abs_path: cur,
            requested_rel,
            canonical_rel,
            traversed_symlink,
        })
    }

    /// Evaluate a path against a pinned workspace root, secret-path rules, T2 executable/config
    /// surfaces, and `denied_path_globs`. Returns `(resolved, escalated_t2_surface_opt)`.
    pub fn inspect_workspace_write_path(
        pinned_root: &Path,
        raw_path: &str,
        lease_denied_globs: &[String],
        policy_denied_globs: &[String],
        policy_allowed_globs: &[String],
    ) -> Result<(ResolvedWorkspacePath, Option<&'static str>), LeaseDenial> {
        let resolved = resolve_workspace_path(pinned_root, raw_path)?;

        // Never allow secret paths under T1 (even if allow_secret_paths had something, T1 never writes secrets!)
        let abs_str = resolved.abs_path.to_string_lossy();
        if is_secret_path(raw_path, &[])
            || is_secret_path(&resolved.requested_rel, &[])
            || is_secret_path(&resolved.canonical_rel, &[])
            || is_secret_path(&abs_str, &[])
        {
            return Err(LeaseDenial::new(
                "ERR_SECRET_PATH_BLOCKED",
                "secret_path_blocked",
                format!("secret path '{}' is forbidden under autonomy leases", resolved.canonical_rel),
                CowrieError::TaintedExecutionBlocked,
            ));
        }

        // Check denied_path_globs on BOTH requested and canonical relative path
        for g in lease_denied_globs.iter().chain(policy_denied_globs.iter()) {
            if path_glob_match(g, &resolved.requested_rel)
                || path_glob_match(g, &resolved.canonical_rel)
            {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_DENIED",
                    "denied_path_glob",
                    format!("path '{}' matched denied glob '{}'", resolved.canonical_rel, g),
                    CowrieError::TaintedExecutionBlocked,
                ));
            }
        }

        // Check executable/config surfaces (always T2!) on BOTH requested and canonical path
        if let Some(surf) = is_t2_executable_or_config_surface(&resolved.canonical_rel)
            .or_else(|| is_t2_executable_or_config_surface(&resolved.requested_rel))
        {
            return Ok((resolved, Some(surf)));
        }

        // Check policy allowed_path_globs (if non-empty)
        if !policy_allowed_globs.is_empty() {
            let allowed = policy_allowed_globs
                .iter()
                .any(|g| path_glob_match(g, &resolved.canonical_rel));
            if !allowed {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_DENIED",
                    "path_not_in_policy_allowlist",
                    format!("path '{}' not covered by policy allowed_path_globs", resolved.canonical_rel),
                    CowrieError::TaintedExecutionBlocked,
                ));
            }
        }

        Ok((resolved, None))
    }

    // =====================================================================
    // LOCAL REVOCATION LEDGER
    // =====================================================================

    #[derive(Clone, Debug, Default)]
    pub struct RevocationList {
        entries: HashMap<String, (u64, String, Option<String>)>,
    }

    impl RevocationList {
        pub fn is_revoked(&self, lease_id: &str) -> bool {
            self.entries.contains_key(lease_id)
        }

        pub fn load_file(path: &Path) -> Result<Self, CowrieError> {
            let mut oo = OpenOptions::new();
            oo.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                oo.custom_flags(o_nofollow_flag());
            }
            let mut f = match oo.open(path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
                Err(_) => return Err(CowrieError::IoError),
            };
            let meta = f.metadata().map_err(|_| CowrieError::IoError)?;
            if !meta.file_type().is_file() {
                return Err(CowrieError::InvalidContract);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if (meta.mode() & 0o077) != 0 {
                    // Fail closed if revocation file is group/world accessible (must be 0600).
                    return Err(CowrieError::InvalidContract);
                }
            }
            let mut raw = String::new();
            f.read_to_string(&mut raw).map_err(|_| CowrieError::IoError)?;
            if raw.trim().is_empty() {
                return Ok(Self::default());
            }
            let val = parse_plain_json_to_value(&raw)?;
            let mut entries = HashMap::new();
            if let Some(Value::Array(arr)) = val.get("revoked") {
                for item in arr {
                    let lid = item
                        .get("lease_id")
                        .and_then(|v| v.as_str())
                        .ok_or(CowrieError::InvalidContract)?
                        .to_string();
                    let ts = get_u64(item, "revoked_at").unwrap_or(0);
                    let reason = item
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let sig = item
                        .get("signature")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string());
                    entries.insert(lid, (ts, reason, sig));
                }
            } else {
                return Err(CowrieError::InvalidContract);
            }
            Ok(Self { entries })
        }

        pub fn revoke_in_file(
            path: &Path,
            lease_id: &str,
            reason: &str,
            revoked_at: u64,
            signer_seed: Option<&[u8; 32]>,
        ) -> Result<(), CowrieError> {
            if !is_safe_lease_id(lease_id) {
                return Err(CowrieError::InvalidContract);
            }
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent).map_err(|_| CowrieError::IoError)?;
            #[cfg(unix)]
            let _lock_guard = {
                use std::os::unix::fs::OpenOptionsExt;
                use std::os::unix::io::AsRawFd;
                let fname = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("revocations.json");
                let lock_path = parent.join(format!(".{}.lock", fname));
                let lf = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .mode(0o600)
                    .custom_flags(o_nofollow_flag())
                    .open(&lock_path)
                    .map_err(|_| CowrieError::IoError)?;
                loop {
                    if unsafe { lease_flock::flock(lf.as_raw_fd(), lease_flock::LOCK_EX) } == 0 {
                        break;
                    }
                    if std::io::Error::last_os_error().kind()
                        != std::io::ErrorKind::Interrupted
                    {
                        return Err(CowrieError::IoError);
                    }
                }
                lf
            };

            let mut list = Self::load_file(path)?;
            let new_sig = if let Some(seed) = signer_seed {
                let mut msg = Vec::new();
                msg.extend_from_slice(LEASE_V1_REVOKE_DOMAIN);
                push_lp_str(&mut msg, lease_id)?;
                msg.extend_from_slice(&revoked_at.to_le_bytes());
                let sig = ed25519_sign(seed, &msg);
                Some(to_hex(&sig))
            } else {
                None
            };
            list.entries
                .insert(lease_id.to_string(), (revoked_at, reason.to_string(), new_sig));
            let mut keys: Vec<&String> = list.entries.keys().collect();
            keys.sort();
            let mut arr = Vec::with_capacity(keys.len());
            for k in keys {
                let (ts, rsn, sig_opt) = &list.entries[k];
                let mut item = vec![
                    ("lease_id".to_string(), Value::Str(k.clone())),
                    ("reason".to_string(), Value::Str(rsn.clone())),
                    ("revoked_at".to_string(), Value::Uint(*ts)),
                ];
                if let Some(sig_hex) = sig_opt {
                    item.push(("signature".to_string(), Value::Str(sig_hex.clone())));
                }
                item.sort_by(|a, b| a.0.cmp(&b.0));
                arr.push(Value::Map(item));
            }
            let doc = Value::Map(vec![
                ("revoked".to_string(), Value::Array(arr)),
                ("version".to_string(), Value::Str("COWRIE_LEASE_REVOKE_V1".to_string())),
            ]);
            let json = value_to_plain_json(&doc);
            write_atomic_0600(path, json.as_bytes())
        }
    }

    // =====================================================================
    // DURABLE LEASE STATE & CONTENT-ADDRESSED SNAPSHOT STORE
    // =====================================================================

    #[derive(Clone, Debug)]
    pub struct LeaseStateStore {
        state_dir: PathBuf,
    }

    impl LeaseStateStore {
        /// Create/open a host-side lease state directory. Refuses if `state_dir` lies inside
        /// `pinned_workspace_root` (so a workspace-writing agent can NEVER tamper with its own
        /// budgets, snapshots, nonces, or revocations!).
        pub fn open(state_dir: &Path, pinned_workspace_root: Option<&Path>) -> Result<Self, CowrieError> {
            fs::create_dir_all(state_dir.join("blobs")).map_err(|_| CowrieError::IoError)?;
            fs::create_dir_all(state_dir.join("leases")).map_err(|_| CowrieError::IoError)?;
            let canon_state = fs::canonicalize(state_dir).map_err(|_| CowrieError::IoError)?;
            if let Some(ws) = pinned_workspace_root {
                if canon_state.starts_with(ws) {
                    return Err(CowrieError::InvalidContract);
                }
            }
            Ok(Self {
                state_dir: canon_state,
            })
        }

        pub fn state_dir(&self) -> &Path {
            &self.state_dir
        }

        pub fn default_revocations_path(&self) -> PathBuf {
            self.state_dir.join("revocations.json")
        }

        pub fn default_nonce_ledger_path(&self) -> PathBuf {
            self.state_dir.join("nonces.cwnl")
        }

        pub fn lease_state_path(&self, lease_id: &str) -> Result<PathBuf, CowrieError> {
            if !is_safe_lease_id(lease_id) {
                return Err(CowrieError::InvalidContract);
            }
            Ok(self.state_dir.join("leases").join(format!("{}.state.json", lease_id)))
        }

        pub fn blob_path(&self, cid_34: &[u8; 34]) -> PathBuf {
            let hex_sha = to_hex(&cid_34[2..34]);
            self.state_dir.join("blobs").join(hex_sha)
        }

        /// Store immutable content-addressed bytes (`0x12 0x20 || SHA-256(bytes)`).
        pub fn put_blob(&self, data: &[u8]) -> Result<[u8; 34], CowrieError> {
            let cid = content_address(data);
            let p = self.blob_path(&cid);
            if !p.exists() {
                write_atomic_0600(&p, data)?;
            }
            Ok(cid)
        }

        /// Load and cryptographically verify blob bytes against expected 34-byte multihash CID.
        pub fn get_blob_verified(&self, cid_34: &[u8; 34], max_bytes: u64) -> Result<Vec<u8>, CowrieError> {
            if cid_34[0] != 0x12 || cid_34[1] != 0x20 {
                return Err(CowrieError::InvalidContract);
            }
            let p = self.blob_path(cid_34);
            let (bytes, _) = read_file_nofollow_bounded(&p, max_bytes)?;
            let actual_cid = content_address(&bytes);
            if actual_cid != *cid_34 {
                return Err(CowrieError::RootMismatch);
            }
            Ok(bytes)
        }

        pub fn save_state(&self, state: &LeaseDurableState) -> Result<(), CowrieError> {
            let p = self.lease_state_path(&state.lease_id)?;
            let json = value_to_plain_json(&state.to_value());
            write_atomic_0600(&p, json.as_bytes())
        }

        pub fn load_state(&self, lease_id: &str) -> Result<LeaseDurableState, CowrieError> {
            let p = self.lease_state_path(lease_id)?;
            let (bytes, _) = read_file_nofollow_bounded(&p, 64 * 1024 * 1024)?;
            let s = std::str::from_utf8(&bytes).map_err(|_| CowrieError::InvalidUtf8)?;
            let val = parse_plain_json_to_value(s)?;
            LeaseDurableState::from_value(&val)
        }
    }

    // =====================================================================
    // ROLLBACK ENGINE (`cowrie lease rollback --lease <id> --to <seq>`)
    // =====================================================================

    #[derive(Clone, Debug)]
    pub struct RollbackFileOp {
        pub seq: u64,
        pub path: String,
        pub operation: &'static str, // "restored" | "deleted_created_file"
        pub restored_cid: Option<[u8; 34]>,
    }

    #[derive(Clone, Debug)]
    pub struct RollbackReport {
        pub lease_id: String,
        pub workspace_root: String,
        pub rolled_back_to_seq: u64,
        pub actions_reverted: usize,
        pub operations: Vec<RollbackFileOp>,
    }

    impl RollbackReport {
        pub fn to_value(&self) -> Value {
            let ops: Vec<Value> = self
                .operations
                .iter()
                .map(|op| {
                    Value::Map(vec![
                        ("operation".to_string(), Value::Str(op.operation.to_string())),
                        ("path".to_string(), Value::Str(op.path.clone())),
                        (
                            "restored_cid".to_string(),
                            match op.restored_cid {
                                Some(c) => Value::Str(to_hex(&c)),
                                None => Value::Null,
                            },
                        ),
                        ("seq".to_string(), Value::Uint(op.seq)),
                    ])
                })
                .collect();
            Value::Map(vec![
                ("actions_reverted".to_string(), Value::Uint(self.actions_reverted as u64)),
                ("lease_id".to_string(), Value::Str(self.lease_id.clone())),
                ("operations".to_string(), Value::Array(ops)),
                ("rolled_back_to_seq".to_string(), Value::Uint(self.rolled_back_to_seq)),
                ("workspace_root".to_string(), Value::Str(self.workspace_root.clone())),
            ])
        }

        pub fn to_json(&self) -> String {
            value_to_plain_json(&self.to_value())
        }
    }

    /// Restore the host-pinned workspace to the exact state at `to_seq`, undoing every action
    /// with `seq > to_seq` in reverse order using SHA-256-verified CAS pre-image blobs.
    pub fn rollback_lease_to_seq(
        store: &LeaseStateStore,
        lease_id: &str,
        to_seq: u64,
        max_snapshot_bytes: u64,
    ) -> Result<RollbackReport, LeaseDenial> {
        let mut state = store.load_state(lease_id).map_err(|e| {
            LeaseDenial::new(
                "ERR_LEASE_NOT_FOUND",
                "lease_state_load_failed",
                format!("cannot load lease state '{}': {}", lease_id, e),
                e,
            )
        })?;
        let pinned_root = pin_canonical_workspace_root(&state.workspace_root)?;

        // Pre-flight check: verify all actions > to_seq that are not yet rolled back are reversible
        // and all required pre-image blobs exist and verify cleanly before touching disk!
        let indices_to_revert: Vec<usize> = state
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| a.seq > to_seq && !a.rolled_back)
            .map(|(idx, _)| idx)
            .rev()
            .collect();

        let blob_cap = if max_snapshot_bytes == 0 {
            DEFAULT_MAX_SNAPSHOT_BYTES
        } else {
            max_snapshot_bytes.min(64 * 1024 * 1024)
        };
        let resolve_rollback_target = |rel: &str| -> Result<ResolvedWorkspacePath, LeaseDenial> {
            let resolved = resolve_workspace_path(&pinned_root, rel)?;
            if resolved.traversed_symlink {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_PATH_ESCAPE",
                    "rollback_symlink_escape",
                    format!("refusing to roll back through symlink '{}'", rel),
                    CowrieError::InvalidContract,
                ));
            }
            let direct = pinned_root.join(&resolved.requested_rel);
            if let Ok(meta) = fs::symlink_metadata(&direct) {
                if meta.file_type().is_symlink() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "rollback_target_is_symlink",
                        format!("refusing to roll back symlink target '{}'", rel),
                        CowrieError::InvalidContract,
                    ));
                }
            }
            Ok(resolved)
        };

        let mut verified_blobs: HashMap<[u8; 34], Vec<u8>> = HashMap::new();
        for &idx in &indices_to_revert {
            let act = &state.actions[idx];
            if act.snapshots.is_empty() && act.tier == LeaseTier::T2 {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_NON_REVERSIBLE",
                    "cannot_rollback_t2_action",
                    format!(
                        "action seq={} ('{}') is non-reversible T2 and cannot be rolled back",
                        act.seq, act.tool
                    ),
                    CowrieError::InvalidContract,
                ));
            }
            for snap in &act.snapshots {
                if !snap.reversible {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_NON_REVERSIBLE",
                        "snapshot_not_reversible",
                        format!("snapshot '{}' (seq={}) is marked non-reversible", snap.snapshot_id, act.seq),
                        CowrieError::InvalidContract,
                    ));
                }
                // Re-verify path stays strictly inside pinned_root AND traverses zero symlinks
                let _ = resolve_rollback_target(&snap.path)?;
                if snap.existed_before {
                    let cid = snap.pre_image_cid.ok_or_else(|| {
                        LeaseDenial::new(
                            "ERR_LEASE_CORRUPT_SNAPSHOT",
                            "missing_pre_image_cid",
                            format!("snapshot '{}' missing pre_image_cid", snap.snapshot_id),
                            CowrieError::InvalidContract,
                        )
                    })?;
                    if !verified_blobs.contains_key(&cid) {
                        let blob = store
                            .get_blob_verified(&cid, blob_cap)
                            .map_err(|e| {
                                LeaseDenial::new(
                                    "ERR_LEASE_CORRUPT_SNAPSHOT",
                                    "pre_image_blob_verify_failed",
                                    format!("pre-image blob verification failed for '{}': {}", snap.path, e),
                                    e,
                                )
                            })?;
                        verified_blobs.insert(cid, blob);
                    }
                }
            }
        }

        // Apply rollback in reverse chronological order, persisting durable state after each action
        // so any mid-rollback failure never leaves `state.json` out of sync with disk.
        let mut ops = Vec::new();
        for &idx in &indices_to_revert {
            let seq = state.actions[idx].seq;
            let snaps = state.actions[idx].snapshots.clone();
            for snap in snaps.iter().rev() {
                let resolved = resolve_rollback_target(&snap.path)?;
                if snap.existed_before {
                    let cid = snap.pre_image_cid.unwrap();
                    let data = &verified_blobs[&cid];
                    write_atomic_with_mode(&resolved.abs_path, data, snap.pre_mode).map_err(|e| {
                        LeaseDenial::new(
                            "ERR_LEASE_ROLLBACK_IO",
                            "restore_write_failed",
                            format!("failed restoring '{}': {}", snap.path, e),
                            e,
                        )
                    })?;
                    ops.push(RollbackFileOp {
                        seq,
                        path: snap.path.clone(),
                        operation: "restored",
                        restored_cid: Some(cid),
                    });
                } else {
                    match fs::symlink_metadata(&resolved.abs_path) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(LeaseDenial::new(
                                    "ERR_LEASE_PATH_ESCAPE",
                                    "rollback_target_is_symlink",
                                    format!("refusing to remove symlink '{}'", snap.path),
                                    CowrieError::InvalidContract,
                                ));
                            }
                            if !meta.file_type().is_file() {
                                return Err(LeaseDenial::new(
                                    "ERR_LEASE_NON_REVERSIBLE",
                                    "rollback_target_not_file",
                                    format!(
                                        "refusing to delete non-regular file '{}' during rollback",
                                        snap.path
                                    ),
                                    CowrieError::InvalidContract,
                                ));
                            }
                            fs::remove_file(&resolved.abs_path).map_err(|_| {
                                LeaseDenial::new(
                                    "ERR_LEASE_ROLLBACK_IO",
                                    "delete_created_file_failed",
                                    format!("failed removing created file '{}'", snap.path),
                                    CowrieError::IoError,
                                )
                            })?;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(_) => {
                            return Err(LeaseDenial::new(
                                "ERR_LEASE_ROLLBACK_IO",
                                "rollback_stat_failed",
                                format!("cannot stat '{}'", snap.path),
                                CowrieError::IoError,
                            ));
                        }
                    }
                    ops.push(RollbackFileOp {
                        seq,
                        path: snap.path.clone(),
                        operation: "deleted_created_file",
                        restored_cid: None,
                    });
                }
            }
            state.actions[idx].rolled_back = true;
            store.save_state(&state).map_err(|e| {
                LeaseDenial::new(
                    "ERR_LEASE_IO",
                    "save_state_failed",
                    format!("failed saving state after rollback seq={}: {}", seq, e),
                    e,
                )
            })?;
        }

        Ok(RollbackReport {
            lease_id: state.lease_id,
            workspace_root: state.workspace_root,
            rolled_back_to_seq: to_seq,
            actions_reverted: indices_to_revert.len(),
            operations: ops,
        })
    }

    // =====================================================================
    // LEASE CALL PERMIT & RUNTIME ENFORCER
    // =====================================================================

    #[derive(Clone, Debug)]
    pub struct LeaseCallPermit {
        pub lease_id: String,
        pub seq: u64,
        pub tier: LeaseTier,
        pub action: String,
        pub tool: String,
        pub estimated_bytes: u64,
        pub external: bool,
        pub target_paths: Vec<ResolvedWorkspacePath>,
        pub snapshots: Vec<FileSnapshotRecord>,
    }

    /// Local zero-network-per-call lease enforcement engine shared by `cowrie mcp-proxy`
    /// and programmatic callers.
    pub struct LeaseEnforcer {
        pub lease_pubkey: Option<[u8; 32]>,
        pub high_risk_pubkey: Option<[u8; 32]>,
        pub expected_subject: String,
        pub expected_workspace_root: Option<PathBuf>,
        pub policy: LeasePolicy,
        pub max_snapshot_bytes: u64,
        pub store: LeaseStateStore,
        pub revocations_path: PathBuf,
        pub lease_file_path: Option<PathBuf>,
        last_lease_file_sig: Option<(u64, u64, u64)>, // (len, mtime_nanos, ino)
        pub active_lease: Option<LeaseTokenV1>,
        pub pinned_workspace_root: Option<PathBuf>,
        pub durable_state: Option<LeaseDurableState>,
        pub startup_denial: Option<LeaseDenial>,
    }

    fn file_stamp(path: &Path) -> Option<(u64, u64, u64)> {
        let meta = fs::metadata(path).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        #[cfg(unix)]
        let ino = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        #[cfg(not(unix))]
        let ino = 0u64;
        Some((meta.len(), mtime, ino))
    }

    impl LeaseEnforcer {
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            lease_pubkey: Option<[u8; 32]>,
            high_risk_pubkey: Option<[u8; 32]>,
            expected_subject: String,
            expected_workspace_root: Option<PathBuf>,
            policy: LeasePolicy,
            max_snapshot_bytes: u64,
            store: LeaseStateStore,
            revocations_path: PathBuf,
            lease_file_path: Option<PathBuf>,
        ) -> Self {
            Self {
                lease_pubkey,
                high_risk_pubkey,
                expected_subject,
                expected_workspace_root,
                policy,
                max_snapshot_bytes,
                store,
                revocations_path,
                lease_file_path,
                last_lease_file_sig: None,
                active_lease: None,
                pinned_workspace_root: None,
                durable_state: None,
                startup_denial: None,
            }
        }

        pub fn active_lease_id(&self) -> Option<&str> {
            self.active_lease.as_ref().map(|l| l.lease_id.as_str())
        }

        /// Verify and activate a `LeaseTokenV1` (at startup or on renewal).
        /// Enforces Ed25519 signature(s), policy, canonical host workspace root, revocation check,
        /// taint-root check on T2 renewal, and single-activation replay prevention via `NonceLedger`.
        pub fn activate_lease(
            &mut self,
            lease: LeaseTokenV1,
            nonce_ledger: &mut NonceLedger,
            session_tainted_cids: &[[u8; 34]],
            now_unix_secs: u64,
            is_renewal: bool,
        ) -> Result<(), LeaseDenial> {
            let Some(pk) = self.lease_pubkey else {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_NO_PUBKEY",
                    "missing_lease_pubkey",
                    "cannot verify lease without --lease-pubkey",
                    CowrieError::AuthMacMismatch,
                ));
            };

            lease.verify(
                &pk,
                self.high_risk_pubkey.as_ref(),
                &self.expected_subject,
                now_unix_secs,
                Some(&self.policy),
            )?;

            // Host-pin canonical workspace root and assert match against pinned root / CLI override
            let pinned_root = pin_canonical_workspace_root(&lease.workspace_root)?;
            if let Some(ref exp_ws) = self.expected_workspace_root {
                if &pinned_root != exp_ws {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "workspace_root_mismatch",
                        format!(
                            "lease workspace_root '{}' does not match host-pinned '{}'",
                            pinned_root.display(),
                            exp_ws.display()
                        ),
                        CowrieError::InvalidContract,
                    ));
                }
            }
            if let Some(ref cur_ws) = self.pinned_workspace_root {
                if &pinned_root != cur_ws {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "renewal_workspace_root_changed",
                        "renewed lease cannot change host-pinned workspace_root",
                        CowrieError::InvalidContract,
                    ));
                }
            }
            // Ensure lease_state_dir is NOT inside pinned_root
            if self.store.state_dir().starts_with(&pinned_root) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "state_dir_inside_workspace",
                    "lease state directory must live outside pinned workspace_root",
                    CowrieError::InvalidContract,
                ));
            }

            // Check revocations (fail closed on corrupt revocation file)
            let rev = RevocationList::load_file(&self.revocations_path).map_err(|e| {
                LeaseDenial::new(
                    "ERR_LEASE_REVOCATION_CHECK_FAILED",
                    "revocation_file_corrupt",
                    format!("failed reading revocation list: {}", e),
                    e,
                )
            })?;
            if rev.is_revoked(&lease.lease_id) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_REVOKED",
                    "lease_revoked",
                    format!("lease '{}' is revoked", lease.lease_id),
                    CowrieError::AuthMacMismatch,
                ));
            }

            // On T2 high-risk activation/renewal when session already has taint, require exact taint_root binding
            if !session_tainted_cids.is_empty() && lease.tier == LeaseTier::T2 {
                let cur_root = compute_session_taint_root(session_tainted_cids);
                if cur_root != lease.taint_root_at_issue {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_TAINT_MISMATCH",
                        "t2_lease_stale_taint_root",
                        "T2 high_risk lease taint_root_at_issue does not match current session taint root",
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
            }
            let _ = is_renewal;

            // Replay protection via durable/in-memory V2 NonceLedger (`CWNL0002`)
            nonce_ledger.prune_expired(now_unix_secs);
            if nonce_ledger.contains(&lease.nonce) {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_REPLAYED",
                    "lease_replayed",
                    format!("lease '{}' nonce already consumed", lease.lease_id),
                    CowrieError::AuthMacMismatch,
                ));
            }
            nonce_ledger
                .consume(lease.nonce, lease.expires_at)
                .map_err(|e| {
                    LeaseDenial::new(
                        "ERR_LEASE_REPLAYED",
                        "nonce_consume_failed",
                        format!("failed consuming lease nonce: {}", e),
                        e,
                    )
                })?;

            let mut dstate = LeaseDurableState::new_from_lease(&lease);
            if !session_tainted_cids.is_empty() {
                dstate.current_taint_root = compute_session_taint_root(session_tainted_cids);
            }
            self.store.save_state(&dstate).map_err(|e| {
                LeaseDenial::new(
                    "ERR_LEASE_IO",
                    "save_state_failed",
                    format!("failed saving initial lease state: {}", e),
                    e,
                )
            })?;

            self.active_lease = Some(lease);
            self.pinned_workspace_root = Some(pinned_root);
            self.durable_state = Some(dstate);
            self.startup_denial = None;
            Ok(())
        }

        /// Load and activate from `self.lease_file_path` at startup.
        pub fn load_initial_file(
            &mut self,
            nonce_ledger: &mut NonceLedger,
            now_unix_secs: u64,
        ) -> Result<(), LeaseDenial> {
            let Some(ref path) = self.lease_file_path.clone() else {
                return Ok(());
            };
            self.last_lease_file_sig = file_stamp(path);
            let raw = fs::read_to_string(path).map_err(|_| {
                LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "lease_file_read_failed",
                    format!("cannot read lease file '{}'", path.display()),
                    CowrieError::IoError,
                )
            })?;
            let lease = LeaseTokenV1::from_json(&raw).map_err(|e| {
                LeaseDenial::new(
                    "ERR_LEASE_INVALID",
                    "lease_json_invalid",
                    format!("invalid lease JSON: {}", e),
                    e,
                )
            })?;
            match self.activate_lease(lease, nonce_ledger, &[], now_unix_secs, false) {
                Ok(()) => Ok(()),
                Err(d) => {
                    self.startup_denial = Some(d.clone());
                    Err(d)
                }
            }
        }

        /// Hot-reload renewed lease file on disk if its metadata changed since last load.
        pub fn maybe_reload_lease_file(
            &mut self,
            nonce_ledger: &mut NonceLedger,
            session_tainted_cids: &[[u8; 34]],
            now_unix_secs: u64,
        ) -> Option<Result<String, LeaseDenial>> {
            let path = self.lease_file_path.clone()?;
            let stamp = file_stamp(&path);
            if stamp.is_none() || stamp == self.last_lease_file_sig {
                return None;
            }
            let raw = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(_) => {
                    let d = LeaseDenial::new(
                        "ERR_LEASE_INVALID",
                        "lease_renewal_read_failed",
                        format!("cannot read renewed lease file '{}'", path.display()),
                        CowrieError::IoError,
                    );
                    if self.active_lease.is_none() {
                        self.startup_denial = Some(d.clone());
                    }
                    return Some(Err(d));
                }
            };
            let lease = match LeaseTokenV1::from_json(&raw) {
                Ok(l) => l,
                Err(e) => {
                    let d = LeaseDenial::new(
                        "ERR_LEASE_INVALID",
                        "lease_renewal_invalid_json",
                        format!("invalid renewed lease JSON: {}", e),
                        e,
                    );
                    // Preserve a live active lease across transient non-atomic partial/truncated writes
                    // and do NOT cache `last_lease_file_sig` so the next call retries once complete.
                    if self.active_lease.is_none() {
                        self.startup_denial = Some(d.clone());
                    }
                    return Some(Err(d));
                }
            };
            self.last_lease_file_sig = stamp;
            let lid = lease.lease_id.clone();
            match self.activate_lease(lease, nonce_ledger, session_tainted_cids, now_unix_secs, true) {
                Ok(()) => Some(Ok(lid)),
                Err(d) => {
                    self.active_lease = None;
                    self.startup_denial = Some(d.clone());
                    Some(Err(d))
                }
            }
        }

        /// Record a new tainted read during the active lease. Does NOT invalidate T1 writes,
        /// but increments `tainted_reads_since_issue`, updates `current_taint_root`, and
        /// surfaces in the checkpoint digest (and forces fresh approval for T2!).
        pub fn record_tainted_read(
            &mut self,
            cid: [u8; 34],
            all_tainted_cids: &[[u8; 34]],
            now_unix_secs: u64,
        ) {
            if let Some(ref mut st) = self.durable_state {
                let after_seq = st.current_seq();
                st.tainted_reads_since_issue = st.tainted_reads_since_issue.saturating_add(1);
                st.current_taint_root = compute_session_taint_root(all_tainted_cids);
                st.tainted_reads.push(TaintedReadEvent {
                    after_seq,
                    ts: now_unix_secs,
                    cid,
                });
                let _ = self.store.save_state(st);
            }
        }

        /// Record a flagged/refused action so it appears in the checkpoint digest.
        pub fn record_flagged_action(
            &mut self,
            tool: &str,
            action: &str,
            reason: &str,
            detail: &str,
            now_unix_secs: u64,
        ) {
            if let Some(ref mut st) = self.durable_state {
                let after_seq = st.current_seq();
                st.flagged_actions.push(FlaggedActionRecord {
                    after_seq,
                    ts: now_unix_secs,
                    tool: tool.to_string(),
                    action: action.to_string(),
                    reason: reason.to_string(),
                    detail: detail.to_string(),
                });
                let _ = self.store.save_state(st);
            }
        }

        /// Authorize a non-T0 tool call against the active lease, checking revocation, expiry,
        /// single-use burn, tier, action/tool globs, host-pinned workspace paths, executable/config
        /// surfaces, reversibility snapshot cap, and atomic durable budgets.
        #[allow(clippy::too_many_arguments)]
        pub fn authorize_call(
            &mut self,
            tool_name: &str,
            action: &str,
            base_tier: LeaseTier,
            is_external: bool,
            args: &Value,
            args_hash: [u8; 32],
            session_tainted_cids: &[[u8; 34]],
            now_unix_secs: u64,
        ) -> Result<LeaseCallPermit, LeaseDenial> {
            let Some(lease) = self.active_lease.clone() else {
                if let Some(ref d) = self.startup_denial {
                    return Err(d.clone());
                }
                return Err(LeaseDenial::new(
                    "ERR_LEASE_REQUIRED",
                    "no_active_lease",
                    "deny by default: no active verified autonomy lease",
                    CowrieError::TaintedExecutionBlocked,
                ));
            };
            let Some(pinned_root) = self.pinned_workspace_root.clone() else {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_REQUIRED",
                    "no_pinned_workspace_root",
                    "missing host-pinned workspace root",
                    CowrieError::InvalidContract,
                ));
            };

            // 1. Live revocation check (local file, zero network)
            let rev = RevocationList::load_file(&self.revocations_path).map_err(|e| {
                LeaseDenial::new(
                    "ERR_LEASE_REVOCATION_CHECK_FAILED",
                    "revocation_file_corrupt",
                    format!("failed reading revocation list: {}", e),
                    e,
                )
            })?;
            if rev.is_revoked(&lease.lease_id) {
                if let Some(ref mut st) = self.durable_state {
                    st.revoked = true;
                    let _ = self.store.save_state(st);
                }
                return Err(LeaseDenial::new(
                    "ERR_LEASE_REVOKED",
                    "lease_revoked",
                    format!("lease '{}' has been revoked", lease.lease_id),
                    CowrieError::AuthMacMismatch,
                ));
            }

            // 2. Expiry & burned checks
            if now_unix_secs > lease.expires_at {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_EXPIRED",
                    "lease_expired",
                    format!("lease '{}' expired at {}", lease.lease_id, lease.expires_at),
                    CowrieError::AuthMacMismatch,
                ));
            }
            {
                let st = self.durable_state.as_ref().ok_or_else(|| {
                    LeaseDenial::new(
                        "ERR_LEASE_INTERNAL",
                        "missing_durable_state",
                        "internal durable lease state missing",
                        CowrieError::Internal,
                    )
                })?;
                if st.revoked {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_REVOKED",
                        "lease_revoked",
                        format!("lease '{}' is revoked", lease.lease_id),
                        CowrieError::AuthMacMismatch,
                    ));
                }
                if st.burned {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_BURNED",
                        "single_use_lease_burned",
                        format!("single_use lease '{}' already burned after 1 action", lease.lease_id),
                        CowrieError::AuthMacMismatch,
                    ));
                }
            }

            // 3. Extract paths, estimated bytes, and spend units
            let (raw_paths, est_bytes, spend_units) = extract_write_targets_and_cost(args, action);

            let mut effective_tier = base_tier;
            let mut resolved_targets: Vec<ResolvedWorkspacePath> = Vec::new();
            let mut t2_surface_hit: Option<&'static str> = None;
            let mut non_reversible_reason: Option<String> = None;

            if matches!(action, "fs_write" | "fs_delete") {
                if raw_paths.is_empty() {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_PATH_ESCAPE",
                        "missing_target_path",
                        format!("write/delete tool '{}' must specify an explicit target path", tool_name),
                        CowrieError::InvalidContract,
                    ));
                }
                for rp in &raw_paths {
                    match inspect_workspace_write_path(
                        &pinned_root,
                        rp,
                        &lease.denied_path_globs,
                        &self.policy.denied_path_globs,
                        &self.policy.allowed_path_globs,
                    ) {
                        Ok((res, surf_opt)) => {
                            if let Some(surf) = surf_opt {
                                effective_tier = LeaseTier::T2;
                                t2_surface_hit = Some(surf);
                            }
                            // Check reversibility cap on existing file & estimated write bytes
                            if est_bytes > self.max_snapshot_bytes {
                                effective_tier = LeaseTier::T2;
                                non_reversible_reason = Some(format!(
                                    "write size {}B exceeds snapshot cap {}B",
                                    est_bytes, self.max_snapshot_bytes
                                ));
                            } else if let Ok(meta) = fs::symlink_metadata(&res.abs_path) {
                                if !meta.file_type().is_file() {
                                    effective_tier = LeaseTier::T2;
                                    non_reversible_reason = Some(format!(
                                        "target '{}' is not a regular file",
                                        res.canonical_rel
                                    ));
                                } else if meta.len() > self.max_snapshot_bytes {
                                    effective_tier = LeaseTier::T2;
                                    non_reversible_reason = Some(format!(
                                        "pre-image '{}' ({}B) exceeds snapshot cap {}B",
                                        res.canonical_rel,
                                        meta.len(),
                                        self.max_snapshot_bytes
                                    ));
                                }
                            }
                            resolved_targets.push(res);
                        }
                        Err(d) => {
                            // Deletes/writes outside workspace: under T1 always refuse with path escape;
                            // under T2 high_risk lease with explicit fs_delete outside workspace, only
                            // allow if NOT secret path and NOT path traversal on T1.
                            if lease.tier == LeaseTier::T2
                                && lease.is_high_risk()
                                && action == "fs_delete"
                                && d.reason == "path_outside_workspace"
                            {
                                effective_tier = LeaseTier::T2;
                                non_reversible_reason = Some("delete outside workspace".to_string());
                            } else {
                                return Err(d);
                            }
                        }
                    }
                }
            }

            // 4. Tier enforcement
            if effective_tier > lease.tier {
                if let Some(surf) = t2_surface_hit {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_T2_SURFACE",
                        "t2_surface_refused_under_t1",
                        format!("executable/config surface '{}' requires T2 high_risk approval, refused under {}", surf, lease.tier),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                if let Some(nr) = non_reversible_reason {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_TIER_DENIED",
                        "non_reversible_write_requires_t2",
                        format!("non-reversible write ({}) requires T2 approval, refused under {}", nr, lease.tier),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                return Err(LeaseDenial::new(
                    "ERR_LEASE_TIER_DENIED",
                    "action_outside_tier",
                    format!(
                        "action '{}' (tier {}) exceeds lease tier {}",
                        action, effective_tier, lease.tier
                    ),
                    CowrieError::TaintedExecutionBlocked,
                ));
            }

            // 5a. T2 high_risk flag requirement
            if effective_tier == LeaseTier::T2 && !lease.is_high_risk() {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_HIGH_RISK_REQUIRED",
                    "t2_without_high_risk",
                    "T2 action refused without explicit high_risk lease",
                    CowrieError::TaintedExecutionBlocked,
                ));
            }

            // 6. Action & tool glob scope check (runs BEFORE T2 taint mismatch so out-of-scope calls
            // return ERR_LEASE_SCOPE_DENIED rather than ERR_LEASE_TAINT_MISMATCH)
            let action_allowed = lease.allowed_actions.iter().any(|a| a == action);
            if !action_allowed {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_SCOPE_DENIED",
                    "action_not_allowed",
                    format!("action '{}' not in lease allowed_actions", action),
                    CowrieError::TaintedExecutionBlocked,
                ));
            }
            let tool_allowed = lease
                .allowed_tool_globs
                .iter()
                .any(|g| tool_glob_match(g, tool_name));
            if !tool_allowed {
                return Err(LeaseDenial::new(
                    "ERR_LEASE_SCOPE_DENIED",
                    "tool_not_allowed",
                    format!("tool '{}' did not match lease allowed_tool_globs", tool_name),
                    CowrieError::TaintedExecutionBlocked,
                ));
            }

            // 7. Atomic budget check BEFORE T2 taint mismatch so exhausted budgets return
            // ERR_LEASE_BUDGET_EXHAUSTED (and cannot be bypassed via fresh_v2_ok)
            let seq = {
                let st = self.durable_state.as_ref().unwrap();
                if st.actions_used.saturating_add(1) > lease.max_actions {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_BUDGET_EXHAUSTED",
                        "budget_exhausted_actions",
                        format!("actions {}/{} exhausted", st.actions_used, lease.max_actions),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                if est_bytes > 0
                    && st.bytes_written.saturating_add(est_bytes) > lease.max_bytes_written
                {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_BUDGET_EXHAUSTED",
                        "budget_exhausted_bytes",
                        format!(
                            "bytes_written {} + {} > max {}",
                            st.bytes_written, est_bytes, lease.max_bytes_written
                        ),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                if is_external
                    && st.external_calls_used.saturating_add(1) > lease.max_external_calls
                {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_BUDGET_EXHAUSTED",
                        "budget_exhausted_external_calls",
                        format!(
                            "external_calls {}/{} exhausted",
                            st.external_calls_used, lease.max_external_calls
                        ),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                if spend_units > 0
                    && st.spend_units_used.saturating_add(spend_units) > lease.max_spend_units
                {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_BUDGET_EXHAUSTED",
                        "budget_exhausted_spend",
                        format!(
                            "spend_units {} + {} > max {}",
                            st.spend_units_used, spend_units, lease.max_spend_units
                        ),
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
                st.next_seq
            };

            // 5b. T2 taint check: no new taint since lease issuance (requires fresh approval)
            if effective_tier == LeaseTier::T2 {
                let st = self.durable_state.as_ref().unwrap();
                let current_root = if session_tainted_cids.is_empty() {
                    lease.taint_root_at_issue
                } else {
                    compute_session_taint_root(session_tainted_cids)
                };
                if st.tainted_reads_since_issue > 0 || current_root != lease.taint_root_at_issue {
                    return Err(LeaseDenial::new(
                        "ERR_LEASE_TAINT_MISMATCH",
                        "t2_requires_fresh_approval_after_taint",
                        "new tainted reads arrived since lease issuance; T2 always requires fresh approval",
                        CowrieError::TaintedExecutionBlocked,
                    ));
                }
            }

            // 8. Capture content-addressed pre-image snapshots for reversible T1 writes
            let mut snapshots = Vec::new();
            if effective_tier == LeaseTier::T1 {
                for (idx, res) in resolved_targets.iter().enumerate() {
                    let (existed_before, pre_cid, pre_bytes, pre_mode) =
                        match fs::symlink_metadata(&res.abs_path) {
                            Ok(meta) => {
                                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                                    return Err(LeaseDenial::new(
                                        "ERR_LEASE_TIER_DENIED",
                                        "non_reversible_target",
                                        format!("target '{}' is not a regular file", res.canonical_rel),
                                        CowrieError::TaintedExecutionBlocked,
                                    ));
                                }
                                let (data, mode) =
                                    read_file_nofollow_bounded(&res.abs_path, self.max_snapshot_bytes)
                                        .map_err(|e| {
                                            LeaseDenial::new(
                                                "ERR_LEASE_TIER_DENIED",
                                                "pre_image_snapshot_failed",
                                                format!(
                                                    "failed snapshotting '{}': {}",
                                                    res.canonical_rel, e
                                                ),
                                                e,
                                            )
                                        })?;
                                let len = data.len() as u64;
                                let cid = self.store.put_blob(&data).map_err(|e| {
                                    LeaseDenial::new(
                                        "ERR_LEASE_IO",
                                        "blob_store_failed",
                                        format!("failed persisting pre-image blob: {}", e),
                                        e,
                                    )
                                })?;
                                (true, Some(cid), len, mode)
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                (false, None, 0, None)
                            }
                            Err(_) => {
                                return Err(LeaseDenial::new(
                                    "ERR_LEASE_IO",
                                    "pre_image_stat_failed",
                                    format!("cannot stat '{}'", res.canonical_rel),
                                    CowrieError::IoError,
                                ));
                            }
                        };
                    let sid_hash = sha256(
                        format!("{}:{}:{}:{}", lease.lease_id, seq, idx, res.canonical_rel).as_bytes(),
                    );
                    let snapshot_id = format!("snap-{}-{}", seq, &to_hex(&sid_hash)[..8]);
                    snapshots.push(FileSnapshotRecord {
                        snapshot_id,
                        path: res.canonical_rel.clone(),
                        existed_before,
                        pre_image_cid: pre_cid,
                        pre_image_bytes: pre_bytes,
                        post_image_cid: None,
                        post_image_bytes: 0,
                        pre_mode,
                        reversible: true,
                    });
                }
            }

            // 9. Atomically commit decremented budgets & action record to durable state BEFORE forwarding
            {
                let st = self.durable_state.as_mut().unwrap();
                st.actions_used = st.actions_used.saturating_add(1);
                st.bytes_written = st.bytes_written.saturating_add(est_bytes);
                if is_external {
                    st.external_calls_used = st.external_calls_used.saturating_add(1);
                }
                st.spend_units_used = st.spend_units_used.saturating_add(spend_units);
                if lease.is_single_use() {
                    st.burned = true;
                }
                st.next_seq = seq.saturating_add(1);
                st.actions.push(LeaseActionRecord {
                    seq,
                    ts: now_unix_secs,
                    tool: tool_name.to_string(),
                    action: action.to_string(),
                    tier: effective_tier,
                    args_hash,
                    bytes_written: est_bytes,
                    external: is_external,
                    spend_units,
                    snapshots: snapshots.clone(),
                    rolled_back: false,
                });
                self.store.save_state(st).map_err(|e| {
                    LeaseDenial::new(
                        "ERR_LEASE_IO",
                        "durable_budget_commit_failed",
                        format!("failed durably committing lease counter: {}", e),
                        e,
                    )
                })?;
            }

            Ok(LeaseCallPermit {
                lease_id: lease.lease_id,
                seq,
                tier: effective_tier,
                action: action.to_string(),
                tool: tool_name.to_string(),
                estimated_bytes: est_bytes,
                external: is_external,
                target_paths: resolved_targets,
                snapshots,
            })
        }

        /// Reconcile post-image snapshot CIDs and actual bytes written after a T1 tool call returns.
        pub fn complete_call(&mut self, permit: &LeaseCallPermit, now_unix_secs: u64) {
            if permit.tier != LeaseTier::T1 || permit.target_paths.is_empty() {
                return;
            }
            let Some(pinned_root) = self.pinned_workspace_root.clone() else {
                return;
            };
            let mut updated_snaps = permit.snapshots.clone();
            let mut total_post_bytes: u64 = 0;
            let mut anomaly: Option<String> = None;

            for (snap, target) in updated_snaps.iter_mut().zip(permit.target_paths.iter()) {
                match resolve_workspace_path(&pinned_root, &target.canonical_rel) {
                    Ok(re_res) => match fs::symlink_metadata(&re_res.abs_path) {
                        Ok(meta) if meta.file_type().is_file() => {
                            let flen = meta.len();
                            total_post_bytes = total_post_bytes.saturating_add(flen);
                            if flen <= self.max_snapshot_bytes {
                                if let Ok((data, _)) =
                                    read_file_nofollow_bounded(&re_res.abs_path, self.max_snapshot_bytes)
                                {
                                    if let Ok(cid) = self.store.put_blob(&data) {
                                        snap.post_image_cid = Some(cid);
                                        snap.post_image_bytes = flen;
                                    }
                                }
                            } else {
                                snap.post_image_bytes = flen;
                                anomaly = Some(format!(
                                    "post-write '{}' ({}B) exceeded snapshot cap {}B",
                                    snap.path, flen, self.max_snapshot_bytes
                                ));
                            }
                        }
                        Ok(_) => {
                            anomaly = Some(format!(
                                "post-write '{}' became non-regular file or symlink",
                                snap.path
                            ));
                        }
                        Err(_) => {
                            // File deleted or mock server did not mutate disk
                            snap.post_image_cid = None;
                            snap.post_image_bytes = 0;
                        }
                    },
                    Err(d) => {
                        anomaly = Some(format!("post-write path escape detected: {}", d.detail));
                    }
                }
            }

            if let Some(ref mut st) = self.durable_state {
                if total_post_bytes > permit.estimated_bytes {
                    let delta = total_post_bytes - permit.estimated_bytes;
                    st.bytes_written = st.bytes_written.saturating_add(delta);
                }
                if let Some(act) = st.actions.iter_mut().find(|a| a.seq == permit.seq) {
                    act.snapshots = updated_snaps;
                    if total_post_bytes > act.bytes_written {
                        act.bytes_written = total_post_bytes;
                    }
                }
                if let Some(anom) = anomaly {
                    let after_seq = st.current_seq();
                    st.flagged_actions.push(FlaggedActionRecord {
                        after_seq,
                        ts: now_unix_secs,
                        tool: permit.tool.clone(),
                        action: permit.action.clone(),
                        reason: "post_write_anomaly".to_string(),
                        detail: anom,
                    });
                }
                let _ = self.store.save_state(st);
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use super::host::*;
    use cowrie_core::ed25519::{ed25519_public_key, NonceLedger};
    use std::fs;
    use std::path::{Path, PathBuf};

    fn mk_temp_dir(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "cowrie_lease_unit_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&base).unwrap();
        fs::canonicalize(&base).unwrap()
    }

    fn make_t1_lease(
        seed: &[u8; 32],
        ws: &str,
        lease_id: &str,
        subject: &str,
        now: u64,
        ttl: u64,
        max_actions: u64,
        max_bytes: u64,
        nonce_byte: u8,
        single_use: bool,
    ) -> LeaseTokenV1 {
        let flags = if single_use {
            LEASE_FLAG_SINGLE_USE
        } else {
            LEASE_FLAG_LONG_LEASE
        };
        LeaseTokenV1::sign(
            seed,
            None,
            lease_id.to_string(),
            subject.to_string(),
            ws.to_string(),
            LeaseTier::T1,
            vec!["fs_write".to_string()],
            vec!["write_file".to_string(), "edit_*".to_string()],
            vec!["secrets/**".to_string(), "*.secret".to_string()],
            compute_session_taint_root(&[]),
            max_actions,
            max_bytes,
            0,
            0,
            now,
            now + ttl,
            if single_use { 0 } else { 900 },
            [nonce_byte; 16],
            flags,
        )
        .unwrap()
    }

    #[test]
    fn lease_sign_verify_expiry_wrong_subject_tamper_and_t2_high_risk_rules() {
        let seed = [0x11u8; 32];
        let pk = ed25519_public_key(&seed);
        let hr_seed = [0x22u8; 32];
        let hr_pk = ed25519_public_key(&hr_seed);
        let ws = mk_temp_dir("verify");
        let ws_s = ws.to_str().unwrap().to_string();
        let now = 1_800_000_000u64;

        let lease = make_t1_lease(&seed, &ws_s, "l-001", "sess-a", now, 3600, 10, 4096, 1, false);
        // Valid roundtrip JSON
        let rt = LeaseTokenV1::from_json(&lease.to_json()).unwrap();
        assert_eq!(rt, lease);
        assert!(rt.verify(&pk, None, "sess-a", now + 100, None).is_ok());

        // Expired refused
        let err = rt.verify(&pk, None, "sess-a", now + 3601, None).unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_EXPIRED");

        // Wrong subject refused
        let err = rt.verify(&pk, None, "sess-other", now + 10, None).unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_WRONG_SUBJECT");

        // Wrong pubkey refused
        let err = rt.verify(&hr_pk, None, "sess-a", now + 10, None).unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_BAD_SIGNATURE");

        // Tampered field refused
        let mut tampered = rt.clone();
        tampered.max_actions = 999;
        let err = tampered.verify(&pk, None, "sess-a", now + 10, None).unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_BAD_SIGNATURE");

        // T1 TTL > 8h hard cap refused
        let err = LeaseTokenV1::sign(
            &seed,
            None,
            "l-ttl".into(),
            "sess-a".into(),
            ws_s.clone(),
            LeaseTier::T1,
            vec!["fs_write".into()],
            vec!["write_file".into()],
            vec![],
            compute_session_taint_root(&[]),
            5,
            1024,
            0,
            0,
            now,
            now + MAX_T1_LEASE_TTL_SECS + 1,
            900,
            [2u8; 16],
            LEASE_FLAG_LONG_LEASE,
        )
        .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_TTL_EXCEEDED");

        // T2 without high_risk flag refused
        let err = LeaseTokenV1::sign(
            &seed,
            None,
            "l-t2-nohr".into(),
            "sess-a".into(),
            ws_s.clone(),
            LeaseTier::T2,
            vec!["shell_exec".into()],
            vec!["run_shell".into()],
            vec![],
            compute_session_taint_root(&[]),
            1,
            0,
            0,
            0,
            now,
            now + 60,
            0,
            [3u8; 16],
            LEASE_FLAG_SINGLE_USE,
        )
        .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_HIGH_RISK_REQUIRED");

        // T2 high_risk with TTL > 300s refused
        let err = LeaseTokenV1::sign(
            &seed,
            Some(&hr_seed),
            "l-t2-ttl".into(),
            "sess-a".into(),
            ws_s.clone(),
            LeaseTier::T2,
            vec!["shell_exec".into()],
            vec!["run_shell".into()],
            vec![],
            compute_session_taint_root(&[]),
            1,
            0,
            0,
            0,
            now,
            now + 301,
            0,
            [4u8; 16],
            LEASE_FLAG_SINGLE_USE | LEASE_FLAG_HIGH_RISK,
        )
        .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_TTL_EXCEEDED");

        // Valid dual-signed high_risk T2 lease verifies with distinct co-signer key and rejects missing/wrong high_risk_sig
        let hr_lease = LeaseTokenV1::sign(
            &seed,
            Some(&hr_seed),
            "l-t2-ok".into(),
            "sess-a".into(),
            ws_s.clone(),
            LeaseTier::T2,
            vec!["publish".into()],
            vec!["deploy_release".into()],
            vec![],
            compute_session_taint_root(&[]),
            2,
            0,
            2,
            10,
            now,
            now + 180,
            60,
            [5u8; 16],
            LEASE_FLAG_LONG_LEASE | LEASE_FLAG_HIGH_RISK,
        )
        .unwrap();
        assert!(hr_lease.verify(&pk, Some(&hr_pk), "sess-a", now + 10, None).is_ok());
        assert_eq!(
            hr_lease.verify(&pk, Some(&pk), "sess-a", now + 10, None).unwrap_err().code,
            "ERR_LEASE_BAD_SIGNATURE"
        );
        let mut missing_hr = hr_lease.clone();
        missing_hr.high_risk_signature = None;
        assert_eq!(
            missing_hr.verify(&pk, Some(&hr_pk), "sess-a", now + 10, None).unwrap_err().code,
            "ERR_LEASE_HIGH_RISK_REQUIRED"
        );

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn path_traversal_symlink_escape_and_t2_surfaces_refused_under_t1() {
        let ws = mk_temp_dir("paths");
        let outside = mk_temp_dir("outside");
        fs::write(outside.join("secret_out.txt"), b"outside").unwrap();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("src/lib.rs"), b"fn ok() {}").unwrap();
        fs::write(ws.join("build.rs"), b"fn main() {}").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&outside, ws.join("escape_dir")).unwrap();
            symlink(outside.join("does_not_exist.txt"), ws.join("dangling_escape")).unwrap();
            symlink(ws.join("build.rs"), ws.join("safe_alias.rs")).unwrap();
            symlink(Path::new("../outside_rel.txt"), ws.join("rel_escape")).unwrap();
        }

        // Valid workspace file
        let (ok_res, surf) = inspect_workspace_write_path(&ws, "src/lib.rs", &[], &[], &[]).unwrap();
        assert_eq!(ok_res.canonical_rel, "src/lib.rs");
        assert!(surf.is_none());

        // `..` traversal refused
        for bad in ["../evil.txt", "src/../../evil.txt", "/etc/passwd"] {
            let err = inspect_workspace_write_path(&ws, bad, &[], &[], &[]).unwrap_err();
            assert_eq!(err.code, "ERR_LEASE_PATH_ESCAPE", "expected escape refusal for {}", bad);
        }

        // Symlink escapes (existing dir, dangling file, relative symlink) refused
        #[cfg(unix)]
        {
            for sym in ["escape_dir/pwn.txt", "dangling_escape", "rel_escape"] {
                let err = inspect_workspace_write_path(&ws, sym, &[], &[], &[]).unwrap_err();
                assert_eq!(err.code, "ERR_LEASE_PATH_ESCAPE", "expected symlink escape refusal for {}", sym);
            }
            // Intra-workspace symlink aliasing build.rs caught as T2 surface!
            let (alias_res, alias_surf) =
                inspect_workspace_write_path(&ws, "safe_alias.rs", &[], &[], &[]).unwrap();
            assert_eq!(alias_res.canonical_rel, "build.rs");
            assert_eq!(alias_surf, Some("build.rs"));
        }

        // Executable/config surfaces escalated to T2
        for t2p in [
            "build.rs",
            "crates/foo/build.rs",
            "Makefile",
            "rules.mk",
            ".git/hooks/pre-commit",
            ".git/config",
            ".mcp.json",
            ".claude/settings.json",
            "setup.py",
            "Cargo.toml",
            ".cargo/config.toml",
        ] {
            let (_, surf) = inspect_workspace_write_path(&ws, t2p, &[], &[], &[]).unwrap();
            assert!(surf.is_some(), "expected T2 surface escalation for {}", t2p);
        }

        // Secret paths refused
        for sec in [".env", ".env.local", "keys/id_rsa", "cert.pem"] {
            let err = inspect_workspace_write_path(&ws, sec, &[], &[], &[]).unwrap_err();
            assert_eq!(err.code, "ERR_SECRET_PATH_BLOCKED", "expected secret block for {}", sec);
        }

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn enforcer_single_use_burn_replay_revocation_budgets_taint_digest_and_rollback() {
        let seed = [0x33u8; 32];
        let pk = ed25519_public_key(&seed);
        let ws = mk_temp_dir("enf_ws");
        let state_root = mk_temp_dir("enf_state");
        let ws_s = ws.to_str().unwrap().to_string();
        let now = 1_800_000_000u64;

        // Pre-existing file for rollback test
        fs::create_dir_all(ws.join("src")).unwrap();
        let orig_bytes = b"fn main() { println!(\"v0\"); }\n";
        fs::write(ws.join("src/main.rs"), orig_bytes).unwrap();
        let orig_cid = content_address(orig_bytes);

        let store = LeaseStateStore::open(&state_root, Some(&ws)).unwrap();
        let rev_path = store.default_revocations_path();
        let mut nl = NonceLedger::new_in_memory();

        // 1. Single-use lease burns after 1 action and rejects replay
        let su_lease = make_t1_lease(&seed, &ws_s, "su-1", "sess-1", now, 600, 1, 1024, 0xA1, true);
        let mut enf = LeaseEnforcer::new(
            Some(pk),
            None,
            "sess-1".into(),
            Some(ws.clone()),
            LeasePolicy::default(),
            DEFAULT_MAX_SNAPSHOT_BYTES,
            store.clone(),
            rev_path.clone(),
            None,
        );
        enf.activate_lease(su_lease.clone(), &mut nl, &[], now, false).unwrap();

        let args1 = parse_plain_json_to_value(r#"{"path":"src/main.rs","content":"fn main() { println!(\"v1\"); }\n"}"#).unwrap();
        let permit1 = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args1, [1u8; 32], &[], now + 1)
            .unwrap();
        fs::write(ws.join("src/main.rs"), b"fn main() { println!(\"v1\"); }\n").unwrap();
        enf.complete_call(&permit1, now + 1);

        // 2nd action on burned single-use lease refused
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args1, [2u8; 32], &[], now + 2)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_BURNED");

        // Replaying the same single-use lease refused via NonceLedger
        let err = enf.activate_lease(su_lease, &mut nl, &[], now + 3, true).unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_REPLAYED");

        // 2. Long lease: budgets, T2 refusal, taint read counter (T1 still works!), digest, rollback, revocation
        let ll = make_t1_lease(&seed, &ws_s, "ll-1", "sess-1", now, 3600, 3, 100, 0xB2, false);
        enf.activate_lease(ll, &mut nl, &[], now + 5, true).unwrap();

        // Write #1: create new file src/new.rs (20 bytes)
        let args_create = parse_plain_json_to_value(r#"{"path":"src/new.rs","content":"pub fn helper() {}\n"}"#).unwrap();
        let p_c = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_create, [3u8; 32], &[], now + 6)
            .unwrap();
        fs::write(ws.join("src/new.rs"), b"pub fn helper() {}\n").unwrap();
        enf.complete_call(&p_c, now + 6);

        // New tainted read happens -> does NOT invalidate T1 writes!
        let taint_cid = content_address(b"hostile-issue-comment");
        enf.record_tainted_read(taint_cid, &[taint_cid], now + 7);

        // Write #2 after taint: modify src/main.rs -> STILL ALLOWED under T1!
        let args_edit = parse_plain_json_to_value(r#"{"path":"src/main.rs","content":"fn main() { v2(); }\n"}"#).unwrap();
        let p_e = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_edit, [4u8; 32], &[taint_cid], now + 8)
            .unwrap();
        fs::write(ws.join("src/main.rs"), b"fn main() { v2(); }\n").unwrap();
        enf.complete_call(&p_e, now + 8);

        // Write to build.rs refused under T1
        let args_build = parse_plain_json_to_value(r#"{"path":"build.rs","content":"evil"}"#).unwrap();
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_build, [5u8; 32], &[taint_cid], now + 9)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_T2_SURFACE");

        // T2 shell_exec refused under T1
        let args_sh = parse_plain_json_to_value(r#"{"cmd":"rm -rf /"}"#).unwrap();
        let err = enf
            .authorize_call("run_shell", "shell_exec", LeaseTier::T2, false, &args_sh, [6u8; 32], &[taint_cid], now + 10)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_TIER_DENIED");

        // Byte budget exhaustion: 20 + 20 = 40 used, max=100; 70-byte write -> refused!
        let big_str = "A".repeat(70);
        let args_big = Value::Map(vec![
            ("path".into(), Value::Str("src/big.rs".into())),
            ("content".into(), Value::Str(big_str)),
        ]);
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_big, [7u8; 32], &[taint_cid], now + 11)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_BUDGET_EXHAUSTED");

        // Checkpoint digest reflects 2 changed files, 1 tainted read, 1 action remaining, and digest_cid
        let dstate = store.load_state("ll-1").unwrap();
        let digest = dstate.build_checkpoint_digest(0, now + 12).unwrap();
        assert_eq!(digest.get("tainted_reads_since_checkpoint"), Some(&Value::Uint(1)));
        assert_eq!(digest.get("actions_remaining"), Some(&Value::Uint(1)));
        if let Some(Value::Array(fc)) = digest.get("files_changed") {
            assert_eq!(fc.len(), 2);
        } else {
            panic!("missing files_changed in digest");
        }
        assert!(digest.get("digest_cid").and_then(|v| v.as_str()).is_some_and(|s| s.len() == 68));

        // Rollback ll-1 to seq 1 restores src/main.rs to v1 while keeping src/new.rs
        let rb1 = rollback_lease_to_seq(&store, "ll-1", 1, DEFAULT_MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(rb1.actions_reverted, 1);
        assert_eq!(fs::read(ws.join("src/main.rs")).unwrap(), b"fn main() { println!(\"v1\"); }\n");
        assert!(ws.join("src/new.rs").exists());

        // Rollback ll-1 to seq 0 deletes created src/new.rs; rollback su-1 to seq 0 restores v0!
        let rb0 = rollback_lease_to_seq(&store, "ll-1", 0, DEFAULT_MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(rb0.actions_reverted, 1);
        assert!(!ws.join("src/new.rs").exists());
        let rb_su = rollback_lease_to_seq(&store, "su-1", 0, DEFAULT_MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(rb_su.actions_reverted, 1);
        assert_eq!(content_address(&fs::read(ws.join("src/main.rs")).unwrap()), orig_cid);

        // Revocation stops ll-1 immediately
        RevocationList::revoke_in_file(&rev_path, "ll-1", "incident", now + 20, Some(&seed)).unwrap();
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_create, [8u8; 32], &[], now + 21)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_REVOKED");

        // Stateless lease challenge verifier prevents replay
        let mut scv = StatelessLeaseChallengeVerifier::new([0x55u8; 32]);
        let chal = scv.issue_challenge("sc-1", "sess-sc", &ws_s, LeaseTier::T1, now, 60).unwrap();
        let sc_lease = LeaseTokenV1::sign(
            &seed,
            None,
            "sc-1".into(),
            "sess-sc".into(),
            ws_s.clone(),
            LeaseTier::T1,
            vec!["fs_write".into()],
            vec!["write_file".into()],
            vec![],
            compute_session_taint_root(&[]),
            1,
            1024,
            0,
            0,
            now,
            now + 60,
            0,
            chal.nonce,
            LEASE_FLAG_SINGLE_USE,
        )
        .unwrap();
        assert!(scv.verify_and_consume(&sc_lease, &pk, None, "sess-sc", now + 5, None).is_ok());
        // Replay MUST fail
        assert_eq!(
            scv.verify_and_consume(&sc_lease, &pk, None, "sess-sc", now + 6, None).unwrap_err().code,
            "ERR_LEASE_REPLAYED"
        );

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&state_root);
    }

    #[test]
    fn policy_ceilings_oversized_snapshot_t2_escalation_tampered_blob_and_high_risk_taint_invalidation() {
        let seed = [0x61u8; 32];
        let pk = ed25519_public_key(&seed);
        let hr_seed = [0x62u8; 32];
        let hr_pk = ed25519_public_key(&hr_seed);
        let ws = mk_temp_dir("pol_ws");
        let state_root = mk_temp_dir("pol_state");
        let ws_s = ws.to_str().unwrap().to_string();
        let now = 1_800_000_000u64;

        // 1. Policy JSON parsing & enforcement
        let pol_json = format!(
            r#"{{
              "leases": {{
                "require_lease": true,
                "allow_high_risk": true,
                "max_tier": "T2",
                "default_t1_ttl_s": 1800,
                "max_t1_ttl_s": 3600,
                "default_t2_ttl_s": 60,
                "max_t2_ttl_s": 180,
                "default_checkpoint_every_s": 300,
                "max_snapshot_bytes": 64,
                "allowed_workspace_roots": ["{}"],
                "allowed_path_globs": ["src/**", "docs/**"],
                "denied_path_globs": ["src/generated/**"],
                "issue_rules": {{
                  "max_actions_ceiling": 10,
                  "max_bytes_written_ceiling": 2048,
                  "max_external_calls_ceiling": 2,
                  "max_spend_units_ceiling": 5,
                  "require_separate_high_risk_key": true
                }}
              }}
            }}"#,
            ws_s
        );
        let pol_val = parse_plain_json_to_value(&pol_json).unwrap();
        let pol = LeasePolicy::from_policy_value(&pol_val).unwrap().unwrap();
        assert_eq!(pol.max_snapshot_bytes, 64);
        assert!(pol.issue_rules.require_separate_high_risk_key);

        // Policy rejects T1 TTL > policy max_t1_ttl_s (3600)
        let long_t1 = make_t1_lease(&seed, &ws_s, "p-ttl", "sess-p", now, 7200, 5, 1024, 0x10, false);
        assert_eq!(
            long_t1.verify(&pk, None, "sess-p", now + 1, Some(&pol)).unwrap_err().code,
            "ERR_LEASE_TTL_EXCEEDED"
        );
        // Policy rejects max_actions > ceiling (10)
        let many_t1 = make_t1_lease(&seed, &ws_s, "p-act", "sess-p", now, 1800, 11, 1024, 0x11, false);
        assert_eq!(
            many_t1.verify(&pk, None, "sess-p", now + 1, Some(&pol)).unwrap_err().code,
            "ERR_LEASE_POLICY_CEILING"
        );

        // 2. Oversized pre-image (> 64B cap) treated as non-reversible -> escalated to T2 -> refused under T1!
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("src/large.bin"), vec![b'X'; 128]).unwrap();
        fs::write(ws.join("src/small.rs"), b"v0").unwrap();
        let ok_t1 = make_t1_lease(&seed, &ws_s, "p-ok", "sess-p", now, 1800, 5, 1024, 0x12, false);
        let store = LeaseStateStore::open(&state_root, Some(&ws)).unwrap();
        let rev_path = store.default_revocations_path();
        let mut nl = NonceLedger::new_in_memory();
        let mut enf = LeaseEnforcer::new(
            Some(pk),
            Some(hr_pk),
            "sess-p".into(),
            Some(ws.clone()),
            pol.clone(),
            pol.max_snapshot_bytes,
            store.clone(),
            rev_path.clone(),
            None,
        );
        enf.activate_lease(ok_t1, &mut nl, &[], now, false).unwrap();

        let args_large = parse_plain_json_to_value(r#"{"path":"src/large.bin","content":"ok"}"#).unwrap();
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_large, [1u8; 32], &[], now + 1)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_TIER_DENIED");
        assert_eq!(err.reason, "non_reversible_write_requires_t2");

        // Denied by policy denied_path_globs
        let args_gen = parse_plain_json_to_value(r#"{"path":"src/generated/out.rs","content":"ok"}"#).unwrap();
        let err = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_gen, [2u8; 32], &[], now + 2)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_PATH_DENIED");

        // Small write succeeds, then tamper CAS blob -> rollback MUST fail closed (`ERR_LEASE_CORRUPT_SNAPSHOT`)!
        let args_small = parse_plain_json_to_value(r#"{"path":"src/small.rs","content":"v1"}"#).unwrap();
        let p_sm = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args_small, [3u8; 32], &[], now + 3)
            .unwrap();
        fs::write(ws.join("src/small.rs"), b"v1").unwrap();
        enf.complete_call(&p_sm, now + 3);
        let pre_cid = p_sm.snapshots[0].pre_image_cid.unwrap();
        fs::write(store.blob_path(&pre_cid), b"CORRUPTED").unwrap();
        let rb_err = rollback_lease_to_seq(&store, "p-ok", 0, 64).unwrap_err();
        assert_eq!(rb_err.code, "ERR_LEASE_CORRUPT_SNAPSHOT");

        // 3. High-risk T2 lease: requires separate key under policy, tracks external_calls budget,
        //    and blocks T2 immediately after a new tainted read!
        let same_key_hr = LeaseTokenV1::sign(
            &seed,
            Some(&seed),
            "hr-same".into(),
            "sess-p".into(),
            ws_s.clone(),
            LeaseTier::T2,
            vec!["publish".into()],
            vec!["deploy_release".into()],
            vec![],
            compute_session_taint_root(&[]),
            2,
            0,
            1,
            0,
            now,
            now + 120,
            60,
            [0x13u8; 16],
            LEASE_FLAG_LONG_LEASE | LEASE_FLAG_HIGH_RISK,
        )
        .unwrap();
        // Fails when verified with same key under require_separate_high_risk_key
        assert_eq!(
            same_key_hr.verify(&pk, Some(&pk), "sess-p", now + 1, Some(&pol)).unwrap_err().code,
            "ERR_LEASE_HIGH_RISK_REQUIRED"
        );

        let dual_hr = LeaseTokenV1::sign(
            &seed,
            Some(&hr_seed),
            "hr-dual".into(),
            "sess-p".into(),
            ws_s.clone(),
            LeaseTier::T2,
            vec!["publish".into(), "shell_exec".into()],
            vec!["deploy_release".into(), "run_shell".into()],
            vec![],
            compute_session_taint_root(&[]),
            3,
            0,
            1, // max_external_calls = 1
            0,
            now,
            now + 120,
            60,
            [0x14u8; 16],
            LEASE_FLAG_LONG_LEASE | LEASE_FLAG_HIGH_RISK,
        )
        .unwrap();
        enf.activate_lease(dual_hr, &mut nl, &[], now + 10, true).unwrap();

        // 1st external publish call succeeds
        let args_pub = parse_plain_json_to_value(r#"{"tag":"v1.4.0"}"#).unwrap();
        assert!(enf
            .authorize_call("deploy_release", "publish", LeaseTier::T2, true, &args_pub, [4u8; 32], &[], now + 11)
            .is_ok());

        // 2nd external publish call hits max_external_calls=1 -> refused!
        let err = enf
            .authorize_call("deploy_release", "publish", LeaseTier::T2, true, &args_pub, [5u8; 32], &[], now + 12)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_BUDGET_EXHAUSTED");
        assert_eq!(err.reason, "budget_exhausted_external_calls");

        // Now a new tainted read arrives -> even non-external T2 `run_shell` is REFUSED until fresh approval!
        let t_cid = content_address(b"new-untrusted-web-doc");
        enf.record_tainted_read(t_cid, &[t_cid], now + 13);
        let args_sh = parse_plain_json_to_value(r#"{"cmd":"echo hi"}"#).unwrap();
        let err = enf
            .authorize_call("run_shell", "shell_exec", LeaseTier::T2, false, &args_sh, [6u8; 32], &[t_cid], now + 14)
            .unwrap_err();
        assert_eq!(err.code, "ERR_LEASE_TAINT_MISMATCH");

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&state_root);
    }

    #[test]
    fn empty_tool_never_matches_wildcard_and_nonexistent_workspace_root_fails_closed() {
        assert!(!tool_glob_match("*", ""));
        assert!(!tool_glob_match("*", "   "));
        assert!(!tool_glob_match("", "read_file"));
        assert!(!tool_glob_match("   ", "read_file"));
        assert!(tool_glob_match("edit_*", "edit_file"));
        assert!(tool_glob_match("*", "read_file"));

        // Nonexistent or non-canonical workspace root must fail closed
        assert!(host::pin_canonical_workspace_root("/nonexistent_cowrie_ws_root_ablation_guard").is_err());
        assert!(host::pin_canonical_workspace_root("/").is_err());

        // T2 executable/config surface classifier parity
        for surf in ["Makefile", "build.rs", "Cargo.toml", ".git/hooks/pre-commit", ".mcp.json", "setup.py"] {
            assert!(is_t2_executable_or_config_surface(surf).is_some(), "expected T2 surface: {}", surf);
        }
        assert!(is_t2_executable_or_config_surface("src/app.py").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn rollback_refuses_intra_workspace_symlink_and_preserves_mode_and_revocation_sigs() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let pid = std::process::id();
        let ws_raw = std::env::temp_dir().join(format!("cowrie_rt_rb_ws_{}", pid));
        let st_raw = std::env::temp_dir().join(format!("cowrie_rt_rb_st_{}", pid));
        let _ = fs::remove_dir_all(&ws_raw);
        let _ = fs::remove_dir_all(&st_raw);
        fs::create_dir_all(&ws_raw).unwrap();
        fs::create_dir_all(&st_raw).unwrap();
        let ws = fs::canonicalize(&ws_raw).unwrap();
        let ws_s = ws.to_str().unwrap().to_string();

        // 1. T2 all-wildcard tool globs ("***", "?*", "*?") must be rejected
        let seed = [0x44u8; 32];
        let hr_seed = [0x45u8; 32];
        let now = 1_800_000_000u64;
        for bad_glob in ["*", "**", "***", "?*", "*?", "?"] {
            let err = LeaseTokenV1::sign(
                &seed,
                Some(&hr_seed),
                "l-wild".into(),
                "sess-w".into(),
                ws_s.clone(),
                LeaseTier::T2,
                vec!["shell_exec".into()],
                vec![bad_glob.into()],
                vec![],
                compute_session_taint_root(&[]),
                1,
                0,
                0,
                0,
                now,
                now + 60,
                0,
                [0x21u8; 16],
                LEASE_FLAG_HIGH_RISK | LEASE_FLAG_SINGLE_USE,
            )
            .unwrap_err();
            assert_eq!(err.reason, "t2_wildcard_tool_forbidden", "glob={}", bad_glob);
        }

        // 2. RevocationList::revoke_in_file preserves earlier signatures
        let store = host::LeaseStateStore::open(&st_raw, Some(&ws)).unwrap();
        let rev_path = store.default_revocations_path();
        host::RevocationList::revoke_in_file(&rev_path, "lid-a", "r1", now, Some(&seed)).unwrap();
        host::RevocationList::revoke_in_file(&rev_path, "lid-b", "r2", now + 1, None).unwrap();
        let raw_rev = fs::read_to_string(&rev_path).unwrap();
        let val_rev = parse_plain_json_to_value(&raw_rev).unwrap();
        let arr = match val_rev.get("revoked") {
            Some(Value::Array(a)) => a,
            _ => panic!("missing revoked array"),
        };
        let entry_a = arr
            .iter()
            .find(|v| v.get("lease_id").and_then(|x| x.as_str()) == Some("lid-a"))
            .unwrap();
        assert!(
            entry_a
                .get("signature")
                .and_then(|x| x.as_str())
                .map(|s| s.len() == 128)
                .unwrap_or(false),
            "lid-a signature was dropped on subsequent revoke!"
        );

        // 3. Rollback refuses intra-workspace symlink overwrite AND restores mode 0o777 despite umask
        let victim = ws.join("victim.txt");
        fs::write(&victim, b"SAFE_VICTIM").unwrap();
        let script = ws.join("run.txt");
        fs::write(&script, b"ORIG_SCRIPT").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o775)).unwrap();

        let pk = ed25519_public_key(&seed);
        let lease = LeaseTokenV1::sign(
            &seed,
            None,
            "l-rb-sec".into(),
            "sess-rb".into(),
            ws_s.clone(),
            LeaseTier::T1,
            vec!["fs_write".into()],
            vec!["write_file".into()],
            vec![],
            compute_session_taint_root(&[]),
            10,
            65536,
            0,
            0,
            now,
            now + 600,
            60,
            [0x22u8; 16],
            LEASE_FLAG_LONG_LEASE,
        )
        .unwrap();
        let mut nl = NonceLedger::new_in_memory();
        let mut enf = host::LeaseEnforcer::new(
            Some(pk),
            None,
            "sess-rb".into(),
            Some(ws.clone()),
            LeasePolicy::default(),
            DEFAULT_MAX_SNAPSHOT_BYTES,
            store.clone(),
            rev_path.clone(),
            None,
        );
        enf.activate_lease(lease, &mut nl, &[], now + 1, false).unwrap();

        let args1 = parse_plain_json_to_value(r#"{"path":"run.txt","content":"MODIFIED"}"#).unwrap();
        let permit1 = enf
            .authorize_call("write_file", "fs_write", LeaseTier::T1, false, &args1, [1u8; 32], &[], now + 2)
            .unwrap();
        fs::write(&script, b"MODIFIED").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o600)).unwrap();
        enf.complete_call(&permit1, now + 3);

        // Replace run.txt with an intra-workspace symlink pointing to victim.txt
        fs::remove_file(&script).unwrap();
        symlink(&victim, &script).unwrap();

        let rb_err = host::rollback_lease_to_seq(&store, "l-rb-sec", 0, DEFAULT_MAX_SNAPSHOT_BYTES)
            .unwrap_err();
        assert_eq!(rb_err.code, "ERR_LEASE_PATH_ESCAPE");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "SAFE_VICTIM");

        // Replace symlink back with regular file and verify rollback restores exact 0o775 mode
        fs::remove_file(&script).unwrap();
        fs::write(&script, b"MODIFIED").unwrap();
        let rb_ok = host::rollback_lease_to_seq(&store, "l-rb-sec", 0, DEFAULT_MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(rb_ok.actions_reverted, 1);
        assert_eq!(fs::read_to_string(&script).unwrap(), "ORIG_SCRIPT");
        let restored_mode = fs::metadata(&script).unwrap().permissions().mode() & 0o777;
        assert_eq!(restored_mode, 0o775);

        let _ = fs::remove_dir_all(&ws_raw);
        let _ = fs::remove_dir_all(&st_raw);
    }
}

