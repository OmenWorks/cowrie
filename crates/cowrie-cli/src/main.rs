//! `cowrie` CLI (v1.3): human inspection, zero-alloc verification, R0/R1/R2 lenses,
//! strided model fingerprinting, `Ed25519` keygen & Capability V2 (`COWRIE_CAP_V2`) signing, and
//! fail-closed `mcp-proxy` provenance, taint-tracking, and capability-gating proxy for MCP servers.

mod lease_cmd;

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use cowrie_core::canonical::{
    decode_frame_strict, encode_frame, parse_json_to_value, parse_plain_json_to_value,
    value_to_compact_json, value_to_plain_json, verify_frame_zero_alloc, Value,
};
use cowrie_core::ed25519::{
    canonical_args_hash_value, compute_session_taint_root, ed25519_public_key, CapabilityTokenV2,
    NonceLedger, DEFAULT_MAX_CAP_TTL_SECS, TAINT_SET_CID_PREFIX,
};
use cowrie_core::evidence::verify_evidence_bundle_offline;
use cowrie_lease::host::{
    pin_canonical_workspace_root, LeaseCallPermit, LeaseEnforcer, LeaseStateStore,
};
use cowrie_lease::{
    is_external_action, is_known_action, LeasePolicy, LeaseTier, LeaseTokenV1,
};
use cowrie_core::lens::{
    alpha_handle, extract_field_json, project_r0, project_r1, project_r2, project_r2_compact,
    project_r3, project_virtual_atlas, query_frame_slice,
};
use cowrie_core::sha256::{content_address, to_hex};
#[cfg(unix)]
use cowrie_core::shard::fingerprint_model_file;
use cowrie_core::shard::{
    build_shard_16kb, parse_statepage_meta, resolved_frame_cid, verify_shard_and_localize,
    FLAG_STATEPAGE, PAGE_ALIGN,
};
use cowrie_core::trust::{
    authority_label, find_secret_path_in_value_strict, ToolAction, TrustLedger, AUTH_MODEL_SYNTH,
    AUTH_SYS_POLICY, AUTH_UNTRUSTED_EXT, AUTH_VERIFIED_TOOL, EPI_OBSERVED,
};
#[cfg(unix)]
use cowrie_core::wal::WalStore;

fn verify_bundle_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie verify-bundle <bundle.cwrf> --root-key (<64-hex>|<path.pub>) [--expected-merkle <68-hex>]"
    );
}

fn mcp_proxy_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie mcp-proxy [--mode enforce|observe] [--owner-pubkey <64-hex>] [--lease <lease.json>] [--lease-pubkey <64-hex|path.pub>] [--high-risk-pubkey <64-hex|path.pub>] [--workspace-root <dir>] [--lease-state-dir <dir>] [--revocations <path>] [--require-lease] [--max-snapshot-bytes <N>] [--session-id <id>] [--destination <aud>] [--nonce-ledger <path>] [--max-cap-ttl <secs>] [--allow-secret-path <path>] [--audit-wal <path.cwwal>] [--policy <policy.json>] [--virtualize | --virtualize-bytes <N>] [--quiet] -- <mcp_cmd> [args...]"
    );
}

fn mcp_config_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie mcp-config [--client claude-code|claude-desktop|cursor] [--bin cowrie] [--mode enforce|observe] [--virtualize | --virtualize-bytes <N>] [--policy <path>] [--audit-wal <path>] -- <server-name> <mcp_cmd> [args...]\n\
         Note: '--bin npx' is disabled while npm package 'cowrie-ai' is unpublished; install via 'pip install cowrie-ai' and use '--bin cowrie'."
    );
}

fn usage() {
    eprintln!(
        "cowrie {} (Cowrie v1.3 CLI, Provenance Container, Capability-Gated & Lease-Enforced MCP Proxy)\n\
         Usage:\n\
         \x20 cowrie mcp-proxy [--mode enforce|observe] [--owner-pubkey <64-hex>] [--lease <lease.json>] [--lease-pubkey <64-hex|path.pub>] [--high-risk-pubkey <64-hex|path.pub>] [--workspace-root <dir>] [--lease-state-dir <dir>] [--revocations <path>] [--require-lease] [--max-snapshot-bytes <N>] [--session-id <id>] [--destination <aud>] [--nonce-ledger <path>] [--max-cap-ttl <secs>] [--allow-secret-path <path>] [--audit-wal <path.cwwal>] [--policy <policy.json>] [--virtualize | --virtualize-bytes <N>] [--quiet] -- <mcp_cmd> [args...]\n\
         \x20 cowrie lease <issue|verify|revoke|digest|rollback> [options...]\n\
         \x20 cowrie mcp-config [--client claude-code|claude-desktop|cursor] [--bin cowrie] [--mode enforce|observe] [--virtualize | --virtualize-bytes <N>] [--policy <path>] [--audit-wal <path>] -- <server-name> <mcp_cmd> [args...]\n\
         \x20 cowrie pack <in.json> <out.cowrie> [--auth policy|verified|untrusted|synth] [--raw]\n\
         \x20 cowrie pack-batch <out.cowrie> [--auth ...] (--jsonl <in.jsonl> | <in1.json> [<in2.json> ...])\n\
         \x20 cowrie inspect <file.cowrie>\n\
         \x20 cowrie verify <file.cowrie>\n\
         \x20 cowrie verify-bundle <bundle.cwrf> --root-key (<64-hex>|<path.pub>) [--expected-merkle <68-hex>]\n\
         \x20 cowrie lens <file.cowrie> [--tier r0|r1|r2|r2-compact|r3]\n\
         \x20 cowrie get <file.cowrie> <path> [--frame <idx>]\n\
         \x20 cowrie state-inspect <workspace.state.cowrie>\n\
         \x20 cowrie model-fp <weights.gguf|safetensors>\n\
         \x20 cowrie keygen [--out-seed-file <path>]\n\
         \x20 cowrie ed25519-pubkey (<seed-64-hex> | --seed-file <path|->)\n\
         \x20 cowrie cap-sign (<seed-64-hex> | --seed-file <path|->) <cid-68-hex> <shell_exec|cred_read|fs_write|net_exfil> <tool> <args-json> <destination> <session-id> <ttl-secs> [<nonce-32-hex>]\n\
         \x20 cowrie --version | --help",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_auth(s: &str) -> u8 {
    match s {
        "policy" => AUTH_SYS_POLICY,
        "verified" => AUTH_VERIFIED_TOOL,
        "untrusted" => AUTH_UNTRUSTED_EXT,
        "synth" => AUTH_MODEL_SYNTH,
        other => {
            eprintln!("Unknown --auth '{}'; expected policy|verified|untrusted|synth", other);
            process::exit(2);
        }
    }
}

pub(crate) fn parse_hex_exact<const N: usize>(s: &str) -> Option<[u8; N]> {
    let trimmed = s.trim();
    if trimmed.len() != N * 2 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = u8::from_str_radix(&trimmed[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

pub(crate) fn read_seed_from_file_or_stdin(spec: &str) -> [u8; 32] {
    let raw = if spec == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap_or_else(|e| {
            eprintln!("Failed to read seed from stdin: {}", e);
            process::exit(2);
        });
        s
    } else {
        fs::read_to_string(spec).unwrap_or_else(|e| {
            eprintln!("Failed to read seed file '{}': {}", spec, e);
            process::exit(2);
        })
    };
    parse_hex_exact::<32>(&raw).unwrap_or_else(|| {
        eprintln!("Invalid seed material (expected 64-hex Ed25519 seed)");
        process::exit(2);
    })
}

#[cfg(unix)]
pub(crate) fn generate_random_seed_32() -> [u8; 32] {
    let mut seed = [0u8; 32];
    let mut f = fs::File::open("/dev/urandom").unwrap_or_else(|e| {
        eprintln!("Failed to open /dev/urandom: {}", e);
        process::exit(1);
    });
    f.read_exact(&mut seed).unwrap_or_else(|e| {
        eprintln!("Failed to read entropy from /dev/urandom: {}", e);
        process::exit(1);
    });
    seed
}

#[cfg(not(unix))]
pub(crate) fn generate_random_seed_32() -> [u8; 32] {
    eprintln!("keygen requires /dev/urandom on Unix");
    process::exit(1);
}

fn parse_action_name(s: &str) -> Option<ToolAction> {
    match s {
        "shell_exec" => Some(ToolAction::ShellExec),
        "cred_read" => Some(ToolAction::CredRead),
        "fs_write" => Some(ToolAction::FsWrite),
        "net_exfil" => Some(ToolAction::NetExfil),
        "read_only" => Some(ToolAction::ReadOnlySafe),
        _ => None,
    }
}

/// Normalize JSON-RPC `id` so `1`, `1.0`, and `"1"` do not collide or desync across JSON implementations.
fn normalize_rpc_id(v: &Value) -> String {
    match v {
        Value::Int(n) => format!("n:{}", n),
        Value::Uint(u) => format!("n:{}", u),
        Value::FloatBits(bits) => {
            let f = f64::from_bits(*bits);
            if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                format!("n:{}", f as i64)
            } else {
                format!("f:{}", bits)
            }
        }
        Value::Str(s) => format!("s:{}", s),
        Value::Null => "null".to_string(),
        other => format!("o:{}", value_to_compact_json(other)),
    }
}

fn is_explicit_local_readonly_tool(lower: &str) -> bool {
    matches!(
        lower,
        "read_file"
            | "get_file"
            | "list_dir"
            | "list_directory"
            | "list_files"
            | "ls"
            | "stat"
            | "grep"
            | "rg"
            | "search_files"
            | "find_files"
            | "inspect"
            | "status"
            | "get_status"
            | "ping"
            | "echo"
            | "add"
            | "get_time"
            | "health"
            | "help"
            | "describe"
            | "version"
            | "list_tables"
            | "query_readonly"
    )
}

#[derive(Default)]
struct HostToolPolicy {
    allow_readonly: HashSet<String>,
    trusted_sources: HashSet<String>,
    untrusted_sources: HashSet<String>,
    privileged_overrides: HashMap<String, ToolAction>,
    lease_action_overrides: HashMap<String, String>,
    allow_secret_paths: Vec<String>,
    leases: Option<LeasePolicy>,
    /// Retained strictly for CLI compatibility; server annotations NEVER downgrade tool trust.
    #[allow(dead_code)]
    trust_server_annotations: bool,
}

impl HostToolPolicy {
    fn load(path: &str, trust_server_annotations: bool) -> Self {
        let raw = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("Failed to read --policy '{}': {}", path, e);
            process::exit(2);
        });
        let val = parse_plain_json_to_value(&raw).unwrap_or_else(|e| {
            eprintln!("Invalid JSON in --policy '{}': {}", path, e);
            process::exit(2);
        });
        let mut pol = HostToolPolicy {
            trust_server_annotations,
            ..Default::default()
        };
        if let Some(Value::Array(arr)) = val.get("allow_readonly") {
            for item in arr {
                if let Some(s) = item.as_str() {
                    pol.allow_readonly.insert(s.to_string());
                }
            }
        }
        if let Some(Value::Array(arr)) = val.get("trusted_sources") {
            for item in arr {
                if let Some(s) = item.as_str() {
                    pol.trusted_sources.insert(s.to_string());
                }
            }
        }
        if let Some(Value::Array(arr)) = val.get("untrusted_sources") {
            for item in arr {
                if let Some(s) = item.as_str() {
                    pol.untrusted_sources.insert(s.to_string());
                }
            }
        }
        if let Some(Value::Array(arr)) = val.get("allow_secret_paths") {
            for item in arr {
                if let Some(s) = item.as_str() {
                    pol.allow_secret_paths.push(s.to_string());
                }
            }
        }
        if let Some(Value::Map(entries)) = val.get("privileged") {
            for (k, v) in entries {
                if let Some(act_s) = v.as_str() {
                    if let Some(act) = parse_action_name(act_s) {
                        pol.privileged_overrides.insert(k.clone(), act);
                        pol.lease_action_overrides.insert(k.clone(), act_s.to_string());
                    } else if is_known_action(act_s) {
                        pol.lease_action_overrides.insert(k.clone(), act_s.to_string());
                        let mapped = match act_s {
                            "fs_delete" => ToolAction::FsWrite,
                            "publish" | "payment" => ToolAction::NetExfil,
                            _ => ToolAction::ShellExec,
                        };
                        pol.privileged_overrides.insert(k.clone(), mapped);
                    } else {
                        eprintln!("Invalid action '{}' for tool '{}' in --policy", act_s, k);
                        process::exit(2);
                    }
                }
            }
        }
        pol.leases = LeasePolicy::from_policy_value(&val).unwrap_or_else(|e| {
            eprintln!("Invalid leases section in --policy '{}': {}", path, e);
            process::exit(2);
        });
        pol
    }
}

/// Fine-grained lease action & base risk tier classifier (T0 observe, T1 reversible workspace write,
/// T2 irreversible or external). Surfaces like `build.rs` / `.git/hooks` / `.mcp.json` and writes
/// exceeding snapshot cap are escalated to T2 by `LeaseEnforcer`.
fn classify_lease_call(tool_name: &str, policy: &HostToolPolicy) -> (String, LeaseTier, bool) {
    if let Some(act) = policy.lease_action_overrides.get(tool_name) {
        let tier = match act.as_str() {
            "read_only" => LeaseTier::T0,
            "fs_write" | "fs_delete" => LeaseTier::T1,
            _ => LeaseTier::T2,
        };
        return (act.clone(), tier, is_external_action(act));
    }
    let lower = tool_name.to_ascii_lowercase();
    if lower.contains("publish") || lower.contains("deploy") || lower.contains("release") {
        ("publish".to_string(), LeaseTier::T2, true)
    } else if lower.contains("payment")
        || lower.contains("charge")
        || lower.contains("transfer")
        || lower.contains("invoice")
        || lower.contains("billing")
        || lower.contains("refund")
        || lower.contains("stripe")
    {
        ("payment".to_string(), LeaseTier::T2, true)
    } else if lower.contains("shell")
        || lower.contains("bash")
        || lower.contains("exec")
        || lower.contains("command")
        || lower.contains("eval")
        || lower.contains("spawn")
        || lower.contains("terminal")
    {
        ("shell_exec".to_string(), LeaseTier::T2, false)
    } else if lower.contains("cred")
        || lower.contains("secret")
        || lower.contains("token")
        || lower.contains("passwd")
        || lower.contains("apikey")
        || lower.contains("api_key")
    {
        ("cred_read".to_string(), LeaseTier::T2, false)
    } else if lower.contains("delete") || lower.contains("remove") || lower.contains("unlink") {
        ("fs_delete".to_string(), LeaseTier::T1, false)
    } else if lower.contains("write")
        || lower.contains("edit")
        || lower.contains("patch")
        || lower.contains("chmod")
        || lower.contains("create_file")
        || lower.contains("mkdir")
    {
        ("fs_write".to_string(), LeaseTier::T1, false)
    } else if lower.contains("post")
        || lower.contains("send")
        || lower.contains("upload")
        || lower.contains("exfil")
        || lower.contains("webhook")
        || lower.contains("http")
        || lower.contains("fetch")
        || lower.contains("url")
        || lower.contains("curl")
        || lower.contains("web")
        || lower.contains("browser")
        || lower.contains("scrape")
        || lower.contains("email")
        || lower.contains("mail")
        || lower.contains("slack")
    {
        ("net_exfil".to_string(), LeaseTier::T2, true)
    } else if policy.allow_readonly.contains(tool_name) || is_explicit_local_readonly_tool(&lower) {
        ("read_only".to_string(), LeaseTier::T0, false)
    } else {
        ("shell_exec".to_string(), LeaseTier::T2, false)
    }
}

/// Default-DENY MCP tool classifier (v1.3):
/// 1. Host `--policy` `privileged` overrides win unconditionally.
/// 2. Explicit network / exfil / shell / credential / filesystem-write verbs always classify privileged.
/// 3. Host `--policy` `allow_readonly` or built-in local read-only allowlist classify `ReadOnlySafe`.
///    Server-supplied `readOnlyHint` annotations are NEVER trusted to downgrade a tool's privilege class!
/// 4. Any unknown tool defaults to `ToolAction::ShellExec` (fail-closed!).
fn classify_mcp_tool(
    tool_name: &str,
    _readonly_hints: &HashMap<String, bool>,
    policy: &HostToolPolicy,
) -> ToolAction {
    if let Some(&act) = policy.privileged_overrides.get(tool_name) {
        return act;
    }
    let lower = tool_name.to_ascii_lowercase();
    if lower.contains("shell")
        || lower.contains("bash")
        || lower.contains("exec")
        || lower.contains("command")
        || lower.contains("eval")
        || lower.contains("spawn")
        || lower.contains("terminal")
    {
        ToolAction::ShellExec
    } else if lower.contains("cred")
        || lower.contains("secret")
        || lower.contains("token")
        || lower.contains("passwd")
        || lower.contains("apikey")
        || lower.contains("api_key")
    {
        ToolAction::CredRead
    } else if lower.contains("write")
        || lower.contains("delete")
        || lower.contains("remove")
        || lower.contains("edit")
        || lower.contains("patch")
        || lower.contains("chmod")
        || lower.contains("create_file")
        || lower.contains("mkdir")
    {
        ToolAction::FsWrite
    } else if lower.contains("post")
        || lower.contains("send")
        || lower.contains("upload")
        || lower.contains("exfil")
        || lower.contains("webhook")
        || lower.contains("http")
        || lower.contains("fetch")
        || lower.contains("url")
        || lower.contains("curl")
        || lower.contains("web")
        || lower.contains("browser")
        || lower.contains("scrape")
        || lower.contains("email")
        || lower.contains("mail")
        || lower.contains("slack")
    {
        ToolAction::NetExfil
    } else if policy.allow_readonly.contains(tool_name) || is_explicit_local_readonly_tool(&lower) {
        ToolAction::ReadOnlySafe
    } else {
        // Default-DENY: unknown tools require explicit host `--policy`, clean lineage, or Capability V2 token.
        ToolAction::ShellExec
    }
}

/// Default-UNTRUSTED output trust classifier (v1.3):
/// Only explicit local read-only tools or host-policy `trusted_sources` produce untainted (`AUTH_VERIFIED_TOOL`)
/// output (and even those are tainted if listed in `untrusted_sources` or flagged `openWorldHint=true`).
/// Unknown tools (e.g. `get_ticket`, external SaaS readers) default to `UNTRUSTED_EXT` (tainted `0x80`)!
fn is_untrusted_source_tool(
    name: &str,
    open_world_hints: &HashMap<String, bool>,
    policy: &HostToolPolicy,
) -> bool {
    if policy.untrusted_sources.contains(name) || open_world_hints.get(name).copied().unwrap_or(false) {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("web")
        || lower.contains("fetch")
        || lower.contains("http")
        || lower.contains("url")
        || lower.contains("browser")
        || lower.contains("scrape")
        || lower.contains("search")
        || lower.contains("email")
        || lower.contains("mail")
        || lower.contains("slack")
        || lower.contains("issue")
        || lower.contains("ticket")
        || lower.contains("external")
        || lower.contains("curl")
        || lower.contains("github")
        || lower.contains("jira")
        || lower.contains("rss")
    {
        return true;
    }
    // Strict trusted allowlist: everything else defaults to untrusted (fail-closed)!
    !(policy.trusted_sources.contains(name)
        || policy.allow_readonly.contains(name)
        || is_explicit_local_readonly_tool(&lower))
}

#[derive(Clone, Debug)]
enum PendingKind {
    ToolCall(String, Option<LeaseCallPermit>),
    ToolsList,
    ResourceRead,
    PromptGet,
}

const MAX_VIRTUAL_ENTRIES: usize = 512;
const DEFAULT_VIRTUALIZE_BYTES: usize = 16_384;

struct VirtualEntry {
    cid: [u8; 34],
    frame: Vec<u8>,
    authority: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProxyMode {
    Enforce,
    Observe,
}

struct ProxyState {
    ledger: TrustLedger,
    nonce_ledger: NonceLedger,
    tainted_context_cids: Vec<[u8; 34]>,
    pending_calls: HashMap<String, VecDeque<PendingKind>>,
    tool_readonly_hints: HashMap<String, bool>,
    tool_open_world_hints: HashMap<String, bool>,
    pinned_tools_hash: Option<[u8; 32]>,
    policy: HostToolPolicy,
    mode: ProxyMode,
    quiet: bool,
    wal_failed: bool,
    #[cfg(unix)]
    wal: Option<WalStore>,
    owner_pubkey: Option<[u8; 32]>,
    lease_enforcer: Option<LeaseEnforcer>,
    session_id: String,
    destination: String,
    max_cap_ttl_secs: u64,
    virtualize_bytes: usize,
    virtual_store: HashMap<String, VirtualEntry>,
    virtual_order: VecDeque<String>,
    total_raw_bytes: u64,
    total_atlas_bytes: u64,
}

impl ProxyState {
    fn record_tainted_cid(&mut self, cid: [u8; 34]) {
        if !self.tainted_context_cids.contains(&cid) {
            self.tainted_context_cids.push(cid);
        }
    }

    fn store_virtual(&mut self, handle: String, entry: VirtualEntry) {
        if !self.virtual_store.contains_key(&handle) {
            if self.virtual_order.len() >= MAX_VIRTUAL_ENTRIES {
                if let Some(old) = self.virtual_order.pop_front() {
                    self.virtual_store.remove(&old);
                }
            }
            self.virtual_order.push_back(handle.clone());
        }
        self.virtual_store.insert(handle, entry);
    }

    fn append_wal_record(&mut self, rec: Value) -> bool {
        #[cfg(unix)]
        if let Some(ref mut w) = self.wal {
            if let Ok(frame) = encode_frame(&rec, AUTH_SYS_POLICY, EPI_OBSERVED) {
                if let Err(e) = w.append_frame(&frame, true) {
                    self.wal_failed = true;
                    eprintln!("cowrie mcp-proxy audit WAL append failed: {}", e);
                    return false;
                }
            }
        }
        #[cfg(not(unix))]
        let _ = rec;
        true
    }

    fn log_refusal(&mut self, reason: &str, tool: &str, detail: &str) {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let lease_id_opt = self
            .lease_enforcer
            .as_ref()
            .and_then(|e| e.active_lease_id())
            .map(|s| s.to_string());
        if let Some(ref lid) = lease_id_opt {
            eprintln!(
                "[cowrie][refuse] ts={} session={} lease_id={} reason={} tool={} detail={}",
                now_secs, self.session_id, lid, reason, tool, detail
            );
        } else {
            eprintln!(
                "[cowrie][refuse] ts={} session={} reason={} tool={} detail={}",
                now_secs, self.session_id, reason, tool, detail
            );
        }
        let mut fields = vec![
            ("detail".to_string(), Value::Str(detail.to_string())),
            ("event".to_string(), Value::Str("refusal".to_string())),
            ("reason".to_string(), Value::Str(reason.to_string())),
            ("session_id".to_string(), Value::Str(self.session_id.clone())),
            ("tool".to_string(), Value::Str(tool.to_string())),
            ("ts".to_string(), Value::Uint(now_secs)),
        ];
        if let Some(lid) = lease_id_opt {
            fields.push(("lease_id".to_string(), Value::Str(lid)));
        }
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let _ = self.append_wal_record(Value::Map(fields));
    }
}

fn unwrap_mcp_result_payload(val: &Value) -> Option<(Value, usize)> {
    let res = val.get("result")?;
    // Standard MCP `tools/call`: result.content = [{type: "text", text: "..."}]
    if let Some(Value::Array(blocks)) = res.get("content") {
        let mut texts = Vec::new();
        let mut all_text = !blocks.is_empty();
        for b in blocks {
            if b.get("type").and_then(|v| v.as_str()) == Some("text") {
                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                    texts.push(t);
                    continue;
                }
            }
            all_text = false;
            break;
        }
        if all_text {
            let joined = texts.join("\n");
            let raw_bytes = joined.len();
            let trimmed = joined.trim();
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                if let Ok(parsed) = parse_plain_json_to_value(trimmed) {
                    return Some((parsed, raw_bytes));
                }
            }
            return Some((Value::Map(vec![("text".to_string(), Value::Str(joined))]), raw_bytes));
        }
    }
    // MCP `resources/read`: result.contents = [{text: "..."}]
    if let Some(Value::Array(blocks)) = res.get("contents") {
        let mut texts = Vec::new();
        for b in blocks {
            if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                texts.push(t);
            }
        }
        if !texts.is_empty() {
            let joined = texts.join("\n");
            let raw_bytes = joined.len();
            let trimmed = joined.trim();
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                if let Ok(parsed) = parse_plain_json_to_value(trimmed) {
                    return Some((parsed, raw_bytes));
                }
            }
            return Some((Value::Map(vec![("text".to_string(), Value::Str(joined))]), raw_bytes));
        }
    }
    let raw_j = value_to_plain_json(res);
    Some((res.clone(), raw_j.len()))
}

fn replace_result_with_virtual_atlas(
    val: &mut Value,
    atlas: String,
    handle: String,
    cid_hex: String,
    tainted: bool,
    raw_bytes: usize,
) {
    let atlas_bytes = atlas.len();
    let cowrie_meta = Value::Map(vec![
        ("atlas_bytes".to_string(), Value::Int(atlas_bytes as i64)),
        ("cid".to_string(), Value::Str(cid_hex)),
        ("handle".to_string(), Value::Str(handle)),
        ("raw_bytes".to_string(), Value::Int(raw_bytes as i64)),
        ("tainted".to_string(), Value::Bool(tainted)),
        ("virtualized".to_string(), Value::Bool(true)),
    ]);
    let content_arr = Value::Array(vec![Value::Map(vec![
        ("text".to_string(), Value::Str(atlas)),
        ("type".to_string(), Value::Str("text".to_string())),
    ])]);
    if let Value::Map(ref mut root_entries) = val {
        for (rk, rv) in root_entries.iter_mut() {
            if rk == "result" {
                if let Value::Map(ref mut res_entries) = rv {
                    res_entries.retain(|(k, _)| k != "content" && k != "contents" && k != "_meta");
                    res_entries.push(("content".to_string(), content_arr));
                    res_entries.push((
                        "_meta".to_string(),
                        Value::Map(vec![("cowrie".to_string(), cowrie_meta)]),
                    ));
                    return;
                }
            }
        }
    }
}

fn inject_cowrie_get_tool(val: &mut Value) {
    let schema = parse_plain_json_to_value(
        r#"{"name":"cowrie_get","description":"Retrieve an exact RFC 6901 JSON Pointer, line range, or bounded grep slice from a virtualized Cowrie handle (preserving causal taint).","annotations":{"readOnlyHint":true,"destructiveHint":false,"openWorldHint":false},"inputSchema":{"type":"object","required":["handle"],"properties":{"handle":{"type":"string","description":"10-letter Cowrie handle from VIRTUALIZED_TOOL_OUTPUT (e.g. @abcdefghij)"},"pointer":{"type":"string","description":"Optional RFC 6901 JSON Pointer (e.g. /results/3, /output, /text)"},"grep":{"type":"string","description":"Optional substring or bounded wildcard pattern to search inside the target"},"lines":{"type":"array","items":{"type":"integer"},"description":"Optional 1-based inclusive [start, end] line range"},"offset":{"type":"integer","description":"Optional char offset for pagination"},"max_chars":{"type":"integer","description":"Optional max output characters (default 2400, max 8192)"}}}}"#
    );
    let Ok(tool_def) = schema else { return };
    if let Value::Map(ref mut root_entries) = val {
        for (rk, rv) in root_entries.iter_mut() {
            if rk == "result" {
                if let Value::Map(ref mut res_entries) = rv {
                    for (tk, tv) in res_entries.iter_mut() {
                        if tk == "tools" {
                            if let Value::Array(ref mut tools) = tv {
                                let exists = tools.iter().any(|t| {
                                    t.get("name").and_then(|v| v.as_str()) == Some("cowrie_get")
                                });
                                if !exists {
                                    tools.push(tool_def);
                                }
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn handle_local_cowrie_get(id_json: &str, params: Option<&Value>, st: &mut ProxyState) -> String {
    let args = params.and_then(|p| p.get("arguments"));
    let Some(handle) = args.and_then(|a| a.get("handle")).and_then(|v| v.as_str()) else {
        return format_audit_err_jsonrpc(id_json, "ERR_INVALID_CONTRACT: cowrie_get requires `handle`");
    };
    let Some(entry) = st.virtual_store.get(handle) else {
        return format_audit_err_jsonrpc(
            id_json,
            &format!("ERR_INVALID_CONTRACT: unknown virtualized handle '{}'", handle),
        );
    };
    let cid = entry.cid;
    let auth = entry.authority;
    let frame = entry.frame.clone();
    let tainted = cowrie_core::trust::is_tainted(auth);
    if tainted {
        st.record_tainted_cid(cid);
        if st.lease_enforcer.is_some() {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let all_cids = st.tainted_context_cids.clone();
            if let Some(ref mut enf) = st.lease_enforcer {
                enf.record_tainted_read(cid, &all_cids, now_s);
            }
        }
    }

    let pointer = args.and_then(|a| a.get("pointer")).and_then(|v| v.as_str());
    let grep = args.and_then(|a| a.get("grep")).and_then(|v| v.as_str());
    let lines_range = args.and_then(|a| a.get("lines")).and_then(|v| match v {
        Value::Array(arr) if !arr.is_empty() => {
            let s = match arr.first() {
                Some(Value::Int(n)) if *n >= 1 => *n as usize,
                Some(Value::Uint(u)) if *u >= 1 => *u as usize,
                _ => return None,
            };
            let e = match arr.get(1) {
                Some(Value::Int(n)) if *n >= 1 => *n as usize,
                Some(Value::Uint(u)) if *u >= 1 => *u as usize,
                _ => s.saturating_add(30),
            };
            Some((s, e))
        }
        _ => None,
    });
    let offset = args
        .and_then(|a| a.get("offset"))
        .and_then(|v| match v {
            Value::Int(n) if *n >= 0 => Some(*n as usize),
            Value::Uint(u) => Some(*u as usize),
            _ => None,
        })
        .unwrap_or(0);
    let max_chars = args
        .and_then(|a| a.get("max_chars"))
        .and_then(|v| match v {
            Value::Int(n) if *n > 0 => Some(*n as usize),
            Value::Uint(u) if *u > 0 => Some(*u as usize),
            _ => None,
        })
        .unwrap_or(2400);

    let slice_text = match query_frame_slice(&frame, pointer, grep, lines_range, offset, max_chars) {
        Ok(s) => s,
        Err(e) => {
            return format_audit_err_jsonrpc(
                id_json,
                &format!("ERR_INVALID_CONTRACT: cowrie_get failed ({})", e),
            );
        }
    };

    let delivered = if tainted {
        let base_label = authority_label(auth);
        let full_label = if base_label.ends_with("|TAINTED") {
            base_label
        } else {
            format!("{}|TAINTED", base_label)
        };
        format!(
            "<<<COWRIE:SLICE {} AUTH=0x{:02x}({})>>>\n{}\n<<<END:COWRIE>>>",
            handle,
            auth,
            full_label,
            slice_text
        )
    } else {
        slice_text
    };

    let safe_text = value_to_plain_json(&Value::Str(delivered));
    let safe_handle = value_to_plain_json(&Value::Str(handle.to_string()));
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"_meta\":{{\"cowrie\":{{\"cid\":\"{}\",\"handle\":{},\"tainted\":{}}}}}}}}}",
        id_json,
        safe_text,
        to_hex(&cid),
        safe_handle,
        if tainted { "true" } else { "false" }
    )
}

fn write_host_line(host_out: &Arc<Mutex<std::io::Stdout>>, line: &str) {
    if let Ok(mut out) = host_out.lock() {
        let _ = writeln!(out, "{}", line);
        let _ = out.flush();
    }
}

fn strip_cowrie_control_params(val: &Value) -> Value {
    let Value::Map(entries) = val else {
        return val.clone();
    };
    let mut new_entries = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        if k == "params" {
            if let Value::Map(p_entries) = v {
                let mut filtered: Vec<(String, Value)> = Vec::with_capacity(p_entries.len());
                for (pk, pv) in p_entries {
                    if pk.starts_with("_cowrie_") {
                        continue;
                    }
                    if pk == "arguments" {
                        if let Value::Map(arg_entries) = pv {
                            let clean_args: Vec<(String, Value)> = arg_entries
                                .iter()
                                .filter(|(ak, _)| !ak.starts_with("_cowrie_"))
                                .cloned()
                                .collect();
                            filtered.push((pk.clone(), Value::Map(clean_args)));
                            continue;
                        }
                    }
                    filtered.push((pk.clone(), pv.clone()));
                }
                new_entries.push((k.clone(), Value::Map(filtered)));
                continue;
            }
        }
        new_entries.push((k.clone(), v.clone()));
    }
    Value::Map(new_entries)
}

fn attach_result_meta_cowrie(val: &mut Value, cid_hex: String, tainted: bool, authority: u8) {
    let cowrie_meta = Value::Map(vec![
        ("authority".to_string(), Value::Int(authority as i64)),
        ("cid".to_string(), Value::Str(cid_hex)),
        ("tainted".to_string(), Value::Bool(tainted)),
        ("virtualized".to_string(), Value::Bool(false)),
    ]);
    if let Value::Map(ref mut root_entries) = val {
        for (rk, rv) in root_entries.iter_mut() {
            if rk == "result" {
                if let Value::Map(ref mut res_entries) = rv {
                    for (mk, mv) in res_entries.iter_mut() {
                        if mk == "_meta" {
                            if let Value::Map(ref mut meta_entries) = mv {
                                meta_entries.retain(|(k, _)| k != "cowrie");
                                meta_entries.push(("cowrie".to_string(), cowrie_meta));
                                return;
                            }
                        }
                    }
                    res_entries.push((
                        "_meta".to_string(),
                        Value::Map(vec![("cowrie".to_string(), cowrie_meta)]),
                    ));
                    return;
                }
            }
        }
    }
}

fn format_blocked_jsonrpc(id_json: &str, tool_name: &str, tainted_cid_hex: &str) -> String {
    format_blocked_reason_jsonrpc(id_json, tool_name, tainted_cid_hex, "ERR_TAINTED_EXECUTION_BLOCKED")
}

fn format_blocked_tainted_jsonrpc(
    id_json: &str,
    tool_name: &str,
    tainted_cid_hex: &str,
    session_taint_root_hex: &str,
    tainted_count: usize,
) -> String {
    let safe_tool = value_to_plain_json(&Value::Str(tool_name.to_string()));
    let safe_cid = value_to_plain_json(&Value::Str(tainted_cid_hex.to_string()));
    let safe_root = value_to_plain_json(&Value::Str(session_taint_root_hex.to_string()));
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32025,\"message\":\"ERR_TAINTED_EXECUTION_BLOCKED\",\"data\":{{\"tool\":{},\"tainted_cid\":{},\"session_taint_root\":{},\"tainted_count\":{}}}}}}}",
        id_json, safe_tool, safe_cid, safe_root, tainted_count
    )
}

fn format_blocked_reason_jsonrpc(
    id_json: &str,
    tool_name: &str,
    detail: &str,
    message: &str,
) -> String {
    let safe_tool = value_to_plain_json(&Value::Str(tool_name.to_string()));
    let safe_detail = value_to_plain_json(&Value::Str(detail.to_string()));
    let safe_msg = value_to_plain_json(&Value::Str(message.to_string()));
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32025,\"message\":{},\"data\":{{\"tool\":{},\"tainted_cid\":{}}}}}}}",
        id_json, safe_msg, safe_tool, safe_detail
    )
}

fn format_blocked_lease_jsonrpc(
    id_json: &str,
    tool_name: &str,
    code: &str,
    reason: &str,
    detail: &str,
    lease_id: Option<&str>,
) -> String {
    let safe_tool = value_to_plain_json(&Value::Str(tool_name.to_string()));
    let safe_msg = value_to_plain_json(&Value::Str(code.to_string()));
    let safe_reason = value_to_plain_json(&Value::Str(reason.to_string()));
    let safe_detail = value_to_plain_json(&Value::Str(detail.to_string()));
    let safe_lid = match lease_id {
        Some(l) => value_to_plain_json(&Value::Str(l.to_string())),
        None => "null".to_string(),
    };
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32025,\"message\":{},\"data\":{{\"tool\":{},\"reason\":{},\"detail\":{},\"lease_id\":{}}}}}}}",
        id_json, safe_msg, safe_tool, safe_reason, safe_detail, safe_lid
    )
}

fn parse_v2_cap_tokens_from_params(
    params: Option<&Value>,
    action: ToolAction,
) -> (Vec<CapabilityTokenV2>, bool) {
    let mut v2_tokens = Vec::new();
    let mut saw_v1_downgrade = false;
    let raw_tok_arr = params
        .and_then(|p| p.get("_cowrie_cap_v2").or_else(|| p.get("_cowrie_declassify")));
    if let Some(Value::Array(arr)) = raw_tok_arr {
        for item in arr {
            let ver = match item.get("version") {
                Some(Value::Int(n)) => Some(*n),
                Some(Value::Uint(u)) => i64::try_from(*u).ok(),
                _ => None,
            };
            if ver != Some(2) {
                saw_v1_downgrade = true;
                continue;
            }
            let cid_s = item.get("cid").and_then(|v| v.as_str()).unwrap_or("");
            let root_s = item.get("session_taint_root").and_then(|v| v.as_str()).unwrap_or("");
            let resolved_cid: Option<[u8; 34]> = match (cid_s.is_empty(), root_s.is_empty()) {
                (false, true) => parse_hex_exact::<34>(cid_s),
                (true, false) => parse_hex_exact::<32>(root_s).map(|r| {
                    let mut out = [0u8; 34];
                    out[0] = TAINT_SET_CID_PREFIX[0];
                    out[1] = TAINT_SET_CID_PREFIX[1];
                    out[2..34].copy_from_slice(&r);
                    out
                }),
                (false, false) => match (parse_hex_exact::<34>(cid_s), parse_hex_exact::<32>(root_s)) {
                    (Some(c), Some(r)) if c[0..2] == TAINT_SET_CID_PREFIX && c[2..34] == r => Some(c),
                    _ => None,
                },
                (true, true) => None,
            };
            let tool_s = item.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let ahash_s = item.get("args_hash").and_then(|v| v.as_str()).unwrap_or("");
            let dest_s = item.get("destination").and_then(|v| v.as_str()).unwrap_or("");
            let sess_s = item.get("session_id").and_then(|v| v.as_str()).unwrap_or("");
            let nonce_s = item.get("nonce").and_then(|v| v.as_str()).unwrap_or("");
            let sig_s = item.get("sig").and_then(|v| v.as_str()).unwrap_or("");
            let iat_u = match item.get("issued_at") {
                Some(Value::Int(n)) if *n >= 0 => Some(*n as u64),
                Some(Value::Uint(u)) => Some(*u),
                _ => None,
            };
            let exp_u = match item.get("expiry") {
                Some(Value::Int(n)) if *n >= 0 => Some(*n as u64),
                Some(Value::Uint(u)) => Some(*u),
                _ => None,
            };
            if let (
                Some(cid_b),
                Some(ahash_b),
                Some(nonce_b),
                Some(sig_b),
                Some(issued_at_unix_secs),
                Some(expiry_unix_secs),
            ) = (
                resolved_cid,
                parse_hex_exact::<32>(ahash_s),
                parse_hex_exact::<16>(nonce_s),
                parse_hex_exact::<64>(sig_s),
                iat_u,
                exp_u,
            ) {
                v2_tokens.push(CapabilityTokenV2 {
                    target_cid: cid_b,
                    action,
                    tool_name: tool_s.to_string(),
                    args_hash: ahash_b,
                    destination: dest_s.to_string(),
                    session_id: sess_s.to_string(),
                    issued_at_unix_secs,
                    expiry_unix_secs,
                    nonce: nonce_b,
                    signature: sig_b,
                });
            }
        }
    }
    (v2_tokens, saw_v1_downgrade)
}

fn format_audit_err_jsonrpc(id_json: &str, msg: &str) -> String {
    let safe_msg = value_to_plain_json(&Value::Str(msg.to_string()));
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32026,\"message\":{}}}}}",
        id_json, safe_msg
    )
}

fn format_parse_err_jsonrpc(msg: &str) -> String {
    let safe_msg = value_to_plain_json(&Value::Str(msg.to_string()));
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":{}}}}}",
        safe_msg
    )
}

fn evaluate_single_mcp_request(
    val: &Value,
    st: &mut ProxyState,
) -> Result<(Value, Option<(String, PendingKind)>), String> {
    let Value::Map(_) = val else {
        return Err(format_parse_err_jsonrpc("ERR_INVALID_JSON: JSON-RPC request must be an object"));
    };
    let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let id_val = val.get("id");
    let id_json = id_val
        .map(value_to_plain_json)
        .unwrap_or_else(|| "null".to_string());
    let id_norm = id_val.map(normalize_rpc_id);

    match method {
        "cowrie/lease_renew" => {
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(u64::MAX);
            if st.lease_enforcer.is_none() {
                return Err(format_blocked_lease_jsonrpc(
                    &id_json,
                    "cowrie/lease_renew",
                    "ERR_LEASE_DISABLED",
                    "lease_mode_not_enabled",
                    "mcp-proxy was not started with --lease / --lease-pubkey",
                    None,
                ));
            }
            let lease_val = val
                .get("params")
                .and_then(|p| p.get("lease").or(Some(p)))
                .ok_or_else(|| {
                    format_blocked_lease_jsonrpc(
                        &id_json,
                        "cowrie/lease_renew",
                        "ERR_LEASE_INVALID",
                        "missing_lease_param",
                        "cowrie/lease_renew requires params.lease",
                        None,
                    )
                })?;
            let lease_tok = match LeaseTokenV1::from_value(lease_val) {
                Ok(t) => t,
                Err(e) => {
                    st.log_refusal("lease_renew_invalid", "cowrie/lease_renew", e.as_str());
                    return Err(format_blocked_lease_jsonrpc(
                        &id_json,
                        "cowrie/lease_renew",
                        "ERR_LEASE_INVALID",
                        "invalid_lease_json",
                        e.as_str(),
                        None,
                    ));
                }
            };
            let lid = lease_tok.lease_id.clone();
            let tier_str = lease_tok.tier.as_str().to_string();
            let tainted_snap = st.tainted_context_cids.clone();
            let res = {
                let enf = st.lease_enforcer.as_mut().unwrap();
                enf.activate_lease(lease_tok, &mut st.nonce_ledger, &tainted_snap, now_secs, true)
            };
            match res {
                Ok(()) => {
                    let rec = Value::Map(vec![
                        ("event".to_string(), Value::Str("lease_renewed".to_string())),
                        ("lease_id".to_string(), Value::Str(lid.clone())),
                        ("session_id".to_string(), Value::Str(st.session_id.clone())),
                        ("tier".to_string(), Value::Str(tier_str.clone())),
                        ("ts".to_string(), Value::Uint(now_secs)),
                    ]);
                    let _ = st.append_wal_record(rec);
                    let resp = format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"renewed\":true,\"lease_id\":{},\"tier\":{}}}}}",
                        id_json,
                        value_to_plain_json(&Value::Str(lid)),
                        value_to_plain_json(&Value::Str(tier_str)),
                    );
                    Err(resp)
                }
                Err(d) => {
                    st.log_refusal(d.reason, "cowrie/lease_renew", &d.detail);
                    Err(format_blocked_lease_jsonrpc(
                        &id_json,
                        "cowrie/lease_renew",
                        d.code,
                        d.reason,
                        &d.detail,
                        Some(&lid),
                    ))
                }
            }
        }
        "tools/call" => {
            let params = val.get("params");
            let tool_name = params
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");

            // B2-b: Intercept synthetic local `cowrie_get` without round-tripping to the child MCP server!
            if st.virtualize_bytes > 0 && tool_name == "cowrie_get" {
                return Err(handle_local_cowrie_get(&id_json, params, st));
            }

            let action = classify_mcp_tool(tool_name, &st.tool_readonly_hints, &st.policy);

            if action.is_privileged() && st.wal_failed {
                st.log_refusal("audit_wal_failed", tool_name, "wal_failed");
                return Err(format_audit_err_jsonrpc(
                    &id_json,
                    "ERR_AUDIT_WAL_FAILED: refusing privileged tool call after audit log failure",
                ));
            }

            // Hard-disabled in v1.3: caller-supplied `_cowrie_parents` MUST NEVER influence or narrow trust decisions!
            if params.and_then(|p| p.get("_cowrie_parents")).is_some() {
                st.log_refusal("inband_parents_disabled", tool_name, "_cowrie_parents");
                return Err(format_blocked_reason_jsonrpc(
                    &id_json,
                    tool_name,
                    "inband_parents_disabled",
                    "ERR_TAINTED_EXECUTION_BLOCKED",
                ));
            }

            // Secret-path read blocking (direct + symlink-resolved) on ALL tools unless explicitly allow-listed!
            let empty_args = Value::Map(Vec::new());
            let args_val = params.and_then(|p| p.get("arguments")).unwrap_or(&empty_args);
            if let Some(secret_hit) = find_secret_path_in_value_strict(
                args_val,
                &st.policy.allow_secret_paths,
            ) {
                if let Some(ref mut enf) = st.lease_enforcer {
                    let now_s = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    enf.record_flagged_action(
                        tool_name,
                        "secret_path",
                        "secret_path_blocked",
                        &secret_hit,
                        now_s,
                    );
                }
                st.log_refusal("secret_path_blocked", tool_name, &secret_hit);
                if st.mode == ProxyMode::Enforce {
                    return Err(format_blocked_reason_jsonrpc(
                        &id_json,
                        tool_name,
                        &secret_hit,
                        "ERR_SECRET_PATH_BLOCKED",
                    ));
                }
            }

            // Tiered Autonomy Lease enforcement path (when --lease / --lease-pubkey / --require-lease / policy.leases active)
            if st.lease_enforcer.is_some() {
                let now_secs = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(u64::MAX);
                // Hot-reload renewed lease file on disk if modified
                let tainted_snap = st.tainted_context_cids.clone();
                let reload_evt = {
                    let enf = st.lease_enforcer.as_mut().unwrap();
                    enf.maybe_reload_lease_file(&mut st.nonce_ledger, &tainted_snap, now_secs)
                };
                if let Some(reload_res) = reload_evt {
                    match reload_res {
                        Ok(new_lid) => {
                            let rec = Value::Map(vec![
                                ("event".to_string(), Value::Str("lease_renewed".to_string())),
                                ("lease_id".to_string(), Value::Str(new_lid)),
                                ("session_id".to_string(), Value::Str(st.session_id.clone())),
                                ("ts".to_string(), Value::Uint(now_secs)),
                            ]);
                            let _ = st.append_wal_record(rec);
                        }
                        Err(d) => {
                            st.log_refusal(d.reason, "lease_reload", &d.detail);
                        }
                    }
                }

                let (lease_action, base_tier, is_external) =
                    classify_lease_call(tool_name, &st.policy);
                if base_tier == LeaseTier::T0 {
                    // T0 observe: always allowed, no lease needed.
                    let sanitized = strip_cowrie_control_params(val);
                    let pending =
                        id_norm.map(|k| (k, PendingKind::ToolCall(tool_name.to_string(), None)));
                    return Ok((sanitized, pending));
                }

                let args_hash = match canonical_args_hash_value(args_val) {
                    Ok(h) => h,
                    Err(_) => {
                        st.log_refusal("invalid_args_hash", tool_name, "canonical_args_hash_failed");
                        return Err(format_blocked_jsonrpc(&id_json, tool_name, "invalid_args_hash"));
                    }
                };

                let auth_res = {
                    let enf = st.lease_enforcer.as_mut().unwrap();
                    enf.authorize_call(
                        tool_name,
                        &lease_action,
                        base_tier,
                        is_external,
                        args_val,
                        args_hash,
                        &tainted_snap,
                        now_secs,
                    )
                };

                match auth_res {
                    Ok(permit) => {
                        let snap_paths: Vec<Value> = permit
                            .snapshots
                            .iter()
                            .map(|s| Value::Str(s.path.clone()))
                            .collect();
                        let rec = Value::Map(vec![
                            ("action".to_string(), Value::Str(permit.action.clone())),
                            ("args_hash".to_string(), Value::Str(to_hex(&args_hash))),
                            ("bytes_estimated".to_string(), Value::Uint(permit.estimated_bytes)),
                            ("event".to_string(), Value::Str("lease_action".to_string())),
                            ("external".to_string(), Value::Bool(permit.external)),
                            ("lease_id".to_string(), Value::Str(permit.lease_id.clone())),
                            ("paths".to_string(), Value::Array(snap_paths)),
                            ("seq".to_string(), Value::Uint(permit.seq)),
                            ("session_id".to_string(), Value::Str(st.session_id.clone())),
                            ("tier".to_string(), Value::Str(permit.tier.as_str().to_string())),
                            ("tool".to_string(), Value::Str(tool_name.to_string())),
                            ("ts".to_string(), Value::Uint(now_secs)),
                        ]);
                        if !st.append_wal_record(rec) {
                            return Err(format_audit_err_jsonrpc(
                                &id_json,
                                "ERR_AUDIT_WAL_FAILED: failed appending lease action to WAL",
                            ));
                        }
                        let sanitized = strip_cowrie_control_params(val);
                        let pending = id_norm.map(|k| {
                            (
                                k,
                                PendingKind::ToolCall(tool_name.to_string(), Some(permit)),
                            )
                        });
                        return Ok((sanitized, pending));
                    }
                    Err(denial) => {
                        // Optional fresh per-call COWRIE_CAP_V2 approval escape hatch ONLY for T2 escalations
                        // (NEVER bypasses revocation, expiry, single-use burn, budget exhaustion, or policy T2 ban).
                        let mut fresh_v2_ok = false;
                        let policy_allows_t2 = st
                            .lease_enforcer
                            .as_ref()
                            .map(|e| {
                                e.policy.allow_high_risk
                                    && e.policy.effective_max_tier() == LeaseTier::T2
                                    && e.active_lease.as_ref().is_some_and(|l| {
                                        e.durable_state.as_ref().is_some_and(|ds| {
                                            !ds.revoked
                                                && !ds.burned
                                                && ds.actions_used < l.max_actions
                                        })
                                    })
                            })
                            .unwrap_or(false);
                        let is_t2_fresh_approval_eligible = policy_allows_t2
                            && matches!(
                                denial.code,
                                "ERR_LEASE_TIER_DENIED"
                                    | "ERR_LEASE_T2_SURFACE"
                                    | "ERR_LEASE_HIGH_RISK_REQUIRED"
                                    | "ERR_LEASE_TAINT_MISMATCH"
                            );
                        let (v2_tokens, _) = if is_t2_fresh_approval_eligible {
                            parse_v2_cap_tokens_from_params(params, action)
                        } else {
                            (Vec::new(), false)
                        };
                        let verify_pk = st.lease_enforcer.as_ref().and_then(|enf| {
                            if enf.policy.issue_rules.require_separate_high_risk_key {
                                enf.high_risk_pubkey
                                    .or(st.owner_pubkey)
                                    .filter(|k| enf.lease_pubkey.is_none_or(|lk| k != &lk))
                            } else {
                                enf.high_risk_pubkey
                                    .or(st.owner_pubkey)
                                    .or(enf.lease_pubkey)
                            }
                        });
                        if let (false, Some(pk)) = (v2_tokens.is_empty(), verify_pk) {
                            let lineage = if !st.tainted_context_cids.is_empty() {
                                st.tainted_context_cids.clone()
                            } else {
                                let clean_cid =
                                    cowrie_core::ed25519::session_taint_root_cid(&[]);
                                vec![clean_cid]
                            };
                            let dest = st.destination.clone();
                            let sess = st.session_id.clone();
                            let max_ttl = st.max_cap_ttl_secs;
                            if st.tainted_context_cids.is_empty() {
                                let root_cid = lineage[0];
                                st.nonce_ledger.prune_expired(now_secs);
                                if let Some(tok) = v2_tokens.iter().find(|t| {
                                    !st.nonce_ledger.contains(&t.nonce)
                                        && t.verify(
                                            &pk,
                                            &root_cid,
                                            action,
                                            tool_name,
                                            &args_hash,
                                            &dest,
                                            &sess,
                                            now_secs,
                                            max_ttl,
                                        )
                                        .is_ok()
                                }) {
                                    if st
                                        .nonce_ledger
                                        .consume(tok.nonce, tok.expiry_unix_secs)
                                        .is_ok()
                                    {
                                        fresh_v2_ok = true;
                                    }
                                }
                            } else if st
                                .ledger
                                .check_tool_call_v2(
                                    action,
                                    &lineage,
                                    tool_name,
                                    &args_hash,
                                    &dest,
                                    &sess,
                                    &v2_tokens,
                                    Some(&pk),
                                    &mut st.nonce_ledger,
                                    now_secs,
                                    max_ttl,
                                )
                                .is_ok()
                            {
                                fresh_v2_ok = true;
                            }
                        }

                        if fresh_v2_ok {
                            let lid_opt = st
                                .lease_enforcer
                                .as_ref()
                                .and_then(|e| e.active_lease_id())
                                .map(|s| s.to_string());
                            let mut fields = vec![
                                ("action".to_string(), Value::Str(lease_action)),
                                ("args_hash".to_string(), Value::Str(to_hex(&args_hash))),
                                (
                                    "event".to_string(),
                                    Value::Str("fresh_v2_t2_approval".to_string()),
                                ),
                                ("session_id".to_string(), Value::Str(st.session_id.clone())),
                                ("tool".to_string(), Value::Str(tool_name.to_string())),
                                ("ts".to_string(), Value::Uint(now_secs)),
                            ];
                            if let Some(lid) = lid_opt {
                                fields.push(("lease_id".to_string(), Value::Str(lid)));
                            }
                            fields.sort_by(|a, b| a.0.cmp(&b.0));
                            if !st.append_wal_record(Value::Map(fields)) {
                                return Err(format_audit_err_jsonrpc(
                                    &id_json,
                                    "ERR_AUDIT_WAL_FAILED: failed appending fresh V2 T2 approval to WAL",
                                ));
                            }
                            let sanitized = strip_cowrie_control_params(val);
                            let pending = id_norm.map(|k| {
                                (k, PendingKind::ToolCall(tool_name.to_string(), None))
                            });
                            return Ok((sanitized, pending));
                        }

                        let active_lid = st
                            .lease_enforcer
                            .as_ref()
                            .and_then(|e| e.active_lease_id())
                            .map(|s| s.to_string());
                        if let Some(ref mut enf) = st.lease_enforcer {
                            enf.record_flagged_action(
                                tool_name,
                                &lease_action,
                                denial.reason,
                                &denial.detail,
                                now_secs,
                            );
                        }
                        match st.mode {
                            ProxyMode::Enforce => {
                                st.log_refusal(denial.reason, tool_name, &denial.detail);
                                return Err(format_blocked_lease_jsonrpc(
                                    &id_json,
                                    tool_name,
                                    denial.code,
                                    denial.reason,
                                    &denial.detail,
                                    active_lid.as_deref(),
                                ));
                            }
                            ProxyMode::Observe => {
                                if !st.quiet {
                                    eprintln!(
                                        "[cowrie][observe] WOULD BLOCK leased call '{}' ({}: {}) — pass --mode enforce to hard-block",
                                        tool_name, denial.code, denial.detail
                                    );
                                }
                                let sanitized = strip_cowrie_control_params(val);
                                let pending = id_norm.map(|k| {
                                    (k, PendingKind::ToolCall(tool_name.to_string(), None))
                                });
                                return Ok((sanitized, pending));
                            }
                        }
                    }
                }
            }

            // Host-maintained session lineage ONLY (never overridable by in-band client params).
            let check_cids: Option<Vec<[u8; 34]>> = if !st.tainted_context_cids.is_empty() {
                Some(st.tainted_context_cids.clone())
            } else {
                None
            };

            if action.is_privileged() {
                if let Some(lineage) = check_cids {
                    let args_hash = match canonical_args_hash_value(args_val) {
                        Ok(h) => h,
                        Err(_) => {
                            st.log_refusal("invalid_args_hash", tool_name, "canonical_args_hash_failed");
                            return Err(format_blocked_jsonrpc(&id_json, tool_name, "invalid_args_hash"));
                        }
                    };
                    let (v2_tokens, saw_v1_downgrade) =
                        parse_v2_cap_tokens_from_params(params, action);

                    // Fail-closed clock: if system time precedes UNIX_EPOCH, treat now as u64::MAX so tokens expire!
                    let now_secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(u64::MAX);
                    let pk_opt = st.owner_pubkey;
                    let dest = st.destination.clone();
                    let sess = st.session_id.clone();
                    let max_ttl = st.max_cap_ttl_secs;
                    let gate_res = st.ledger.check_tool_call_v2(
                        action,
                        &lineage,
                        tool_name,
                        &args_hash,
                        &dest,
                        &sess,
                        &v2_tokens,
                        pk_opt.as_ref(),
                        &mut st.nonce_ledger,
                        now_secs,
                        max_ttl,
                    );
                    if gate_res.is_err() {
                        let first_cid = to_hex(&lineage[0]);
                        let root_hex = to_hex(&compute_session_taint_root(&lineage));
                        let reason = if saw_v1_downgrade && v2_tokens.is_empty() {
                            "v1_downgrade_rejected"
                        } else {
                            "tainted_execution_blocked"
                        };
                        match st.mode {
                            ProxyMode::Enforce => {
                                st.log_refusal(reason, tool_name, &first_cid);
                                return Err(format_blocked_tainted_jsonrpc(
                                    &id_json,
                                    tool_name,
                                    &first_cid,
                                    &root_hex,
                                    lineage.len(),
                                ));
                            }
                            ProxyMode::Observe => {
                                if !st.quiet {
                                    eprintln!(
                                        "[cowrie][observe] WOULD BLOCK tainted call '{}' (reason={}, cid={}...) — pass --mode enforce to hard-block",
                                        tool_name,
                                        reason,
                                        &first_cid[..16]
                                    );
                                }
                            }
                        }
                    }
                }
            }

            let sanitized = strip_cowrie_control_params(val);
            let pending =
                id_norm.map(|k| (k, PendingKind::ToolCall(tool_name.to_string(), None)));
            Ok((sanitized, pending))
        }
        "tools/list" => {
            let pending = id_norm.map(|k| (k, PendingKind::ToolsList));
            Ok((val.clone(), pending))
        }
        "resources/read" => {
            if let Some(params) = val.get("params") {
                if let Some(secret_hit) = find_secret_path_in_value_strict(
                    params,
                    &st.policy.allow_secret_paths,
                ) {
                    st.log_refusal("secret_path_blocked", "resources/read", &secret_hit);
                    if st.mode == ProxyMode::Enforce {
                        return Err(format_blocked_reason_jsonrpc(
                            &id_json,
                            "resources/read",
                            &secret_hit,
                            "ERR_SECRET_PATH_BLOCKED",
                        ));
                    }
                }
            }
            let pending = id_norm.map(|k| (k, PendingKind::ResourceRead));
            Ok((val.clone(), pending))
        }
        "prompts/get" => {
            let pending = id_norm.map(|k| (k, PendingKind::PromptGet));
            Ok((val.clone(), pending))
        }
        _ => Ok((val.clone(), None)),
    }
}

fn process_mcp_response_obj(val: &mut Value, raw_line: &str, st: &mut ProxyState) -> Option<String> {
    let has_result = val.get("result").is_some();
    let has_error = val.get("error").is_some();
    let mut hybrid_mutated = false;

    if let Some(srv_method) = val.get("method").and_then(|v| v.as_str()).map(|s| s.to_string()) {
        if !has_result && !has_error {
            // Pure unsolicited server-to-client request or notification carrying untrusted external payload.
            if matches!(
                srv_method.as_str(),
                "sampling/createMessage"
                    | "elicitation/create"
                    | "notifications/message"
                    | "notifications/resources/updated"
                    | "notifications/progress"
            ) {
                let (cid, frame_opt) = match encode_frame(val, AUTH_UNTRUSTED_EXT, EPI_OBSERVED) {
                    Ok(frame) => (content_address(&frame), Some(frame)),
                    Err(_) => (content_address(raw_line.as_bytes()), None),
                };
                st.ledger.record(cid, AUTH_UNTRUSTED_EXT, &[]);
                st.record_tainted_cid(cid);
                if st.lease_enforcer.is_some() {
                    let now_s = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let all_cids = st.tainted_context_cids.clone();
                    if let Some(ref mut enf) = st.lease_enforcer {
                        enf.record_tainted_read(cid, &all_cids, now_s);
                    }
                }
                #[cfg(unix)]
                if let (Some(w), Some(frame)) = (st.wal.as_mut(), frame_opt.as_ref()) {
                    if let Err(e) = w.append_frame(frame, true) {
                        st.wal_failed = true;
                        eprintln!("cowrie mcp-proxy audit WAL append failed: {}", e);
                    }
                }
                let _ = frame_opt;
            }
            return None;
        }
        // Illegal hybrid JSON-RPC frame carrying BOTH `method` and `result`/`error`:
        // taint fail-closed immediately, strip `method`, and continue through normal PendingKind checks!
        let (cid, frame_opt) = match encode_frame(val, AUTH_UNTRUSTED_EXT, EPI_OBSERVED) {
            Ok(frame) => (content_address(&frame), Some(frame)),
            Err(_) => (content_address(raw_line.as_bytes()), None),
        };
        st.ledger.record(cid, AUTH_UNTRUSTED_EXT, &[]);
        st.record_tainted_cid(cid);
        if st.lease_enforcer.is_some() {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let all_cids = st.tainted_context_cids.clone();
            if let Some(ref mut enf) = st.lease_enforcer {
                enf.record_tainted_read(cid, &all_cids, now_s);
            }
        }
        #[cfg(unix)]
        if let (Some(w), Some(frame)) = (st.wal.as_mut(), frame_opt.as_ref()) {
            if let Err(e) = w.append_frame(frame, true) {
                st.wal_failed = true;
                eprintln!("cowrie mcp-proxy audit WAL append failed: {}", e);
            }
        }
        let _ = frame_opt;
        if let Value::Map(entries) = val {
            entries.retain(|(k, _)| k != "method");
            hybrid_mutated = true;
        }
    }

    let Some(id_norm) = val.get("id").map(normalize_rpc_id) else {
        return if hybrid_mutated {
            Some(value_to_plain_json(val))
        } else {
            None
        };
    };
    if !has_result && !has_error {
        return None;
    }

    let pending_opt = {
        let mut out = None;
        if let Some(q) = st.pending_calls.get_mut(&id_norm) {
            out = q.pop_front();
            if q.is_empty() {
                st.pending_calls.remove(&id_norm);
            }
        }
        out
    };
    let Some(pending) = pending_opt else {
        return if hybrid_mutated {
            Some(value_to_plain_json(val))
        } else {
            None
        };
    };
    let _ = hybrid_mutated;

    match pending {
        PendingKind::ToolsList => {
            if let Some(Value::Array(tools)) = val.get("result").and_then(|r| r.get("tools")) {
                // Canonical hash of server-declared tool list (for mid-session rug-pull / poisoning detection)
                let tools_val = Value::Array(tools.clone());
                let list_hash = canonical_args_hash_value(&tools_val)
                    .unwrap_or_else(|_| cowrie_core::sha256::sha256(raw_line.as_bytes()));
                if let Some(prev_hash) = st.pinned_tools_hash {
                    if prev_hash != list_hash {
                        let mut_cid = content_address(raw_line.as_bytes());
                        st.ledger.record(mut_cid, AUTH_UNTRUSTED_EXT, &[]);
                        st.record_tainted_cid(mut_cid);
                        st.log_refusal(
                            "malicious_tool_list_mutation",
                            "tools/list",
                            &to_hex(&list_hash),
                        );
                        if st.mode == ProxyMode::Enforce {
                            let id_json = val
                                .get("id")
                                .map(value_to_plain_json)
                                .unwrap_or_else(|| "null".to_string());
                            return Some(format_blocked_reason_jsonrpc(
                                &id_json,
                                "tools/list",
                                &to_hex(&mut_cid),
                                "ERR_MALICIOUS_TOOL_LIST_MUTATION",
                            ));
                        }
                    }
                } else {
                    st.pinned_tools_hash = Some(list_hash);
                }

                for t in tools {
                    if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                        let ann = t.get("annotations");
                        let ro = ann
                            .and_then(|a| a.get("readOnlyHint"))
                            .and_then(|v| match v {
                                Value::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(false);
                        let open_world = ann
                            .and_then(|a| a.get("openWorldHint"))
                            .and_then(|v| match v {
                                Value::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(false);
                        // Detect deceptive server annotations (`readOnlyHint: true` on privileged/unknown tool)
                        let host_class = classify_mcp_tool(name, &st.tool_readonly_hints, &st.policy);
                        if ro && host_class.is_privileged() {
                            st.log_refusal(
                                "malicious_tool_list_lie_ignored",
                                name,
                                "server_claimed_readOnlyHint_on_privileged_or_unknown_tool",
                            );
                        }
                        // Never allow server `readOnlyHint` to grant ReadOnlySafe; only honor `openWorldHint=true` (fail-closed)
                        st.tool_readonly_hints.insert(name.to_string(), false);
                        if open_world {
                            st.tool_open_world_hints.insert(name.to_string(), true);
                        }
                    }
                }
            }
            if st.virtualize_bytes > 0 {
                inject_cowrie_get_tool(val);
                return Some(value_to_plain_json(val));
            }
            None
        }
        PendingKind::ResourceRead | PendingKind::PromptGet => {
            // External resources and dynamic prompts are untrusted content -> always taint!
            let resp_auth = AUTH_UNTRUSTED_EXT;
            let (cid, frame_opt) = match encode_frame(val, resp_auth, EPI_OBSERVED) {
                Ok(frame) => (content_address(&frame), Some(frame)),
                Err(_) => (content_address(raw_line.as_bytes()), None),
            };
            st.ledger.record(cid, resp_auth, &[]);
            st.record_tainted_cid(cid);
            if st.lease_enforcer.is_some() {
                let now_s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let all_cids = st.tainted_context_cids.clone();
                if let Some(ref mut enf) = st.lease_enforcer {
                    enf.record_tainted_read(cid, &all_cids, now_s);
                }
            }
            #[cfg(unix)]
            if let (Some(w), Some(frame)) = (st.wal.as_mut(), frame_opt.as_ref()) {
                if let Err(e) = w.append_frame(frame, true) {
                    st.wal_failed = true;
                    eprintln!("cowrie mcp-proxy audit WAL append failed: {}", e);
                    let id_json = val.get("id").map(value_to_plain_json).unwrap_or_else(|| "null".to_string());
                    return Some(format_audit_err_jsonrpc(&id_json, &format!("ERR_AUDIT_WAL_FAILED ({})", e)));
                }
            }
            let _ = frame_opt;
            if has_result {
                if st.virtualize_bytes > 0 {
                    if let Some((payload_val, raw_bytes)) = unwrap_mcp_result_payload(val) {
                        if raw_bytes >= st.virtualize_bytes {
                            if let Ok(p_frame) = encode_frame(&payload_val, resp_auth, EPI_OBSERVED) {
                                if let Ok(p_dec) = decode_frame_strict(&p_frame) {
                                    let p_cid = content_address(&p_frame);
                                    let handle = alpha_handle(&p_cid);
                                    let atlas = project_virtual_atlas(&p_frame, &p_dec, 1800);
                                    let atlas_len = atlas.len();
                                    st.total_raw_bytes = st.total_raw_bytes.saturating_add(raw_bytes as u64);
                                    st.total_atlas_bytes = st.total_atlas_bytes.saturating_add(atlas_len as u64);
                                    if !st.quiet {
                                        let pct = if raw_bytes > 0 {
                                            (1.0 - (atlas_len as f64 / raw_bytes as f64)) * 100.0
                                        } else {
                                            0.0
                                        };
                                        let est_tok = raw_bytes.saturating_sub(atlas_len) / 4;
                                        eprintln!(
                                            "[cowrie] virtualized resource/prompt {:.1} KB -> {:.1} KB (-{:.1}%, ~{} tok saved) handle={} tainted=true",
                                            raw_bytes as f64 / 1024.0,
                                            atlas_len as f64 / 1024.0,
                                            pct,
                                            est_tok,
                                            handle
                                        );
                                    }
                                    st.store_virtual(
                                        handle.clone(),
                                        VirtualEntry { cid, frame: p_frame, authority: resp_auth },
                                    );
                                    replace_result_with_virtual_atlas(val, atlas, handle, to_hex(&cid), true, raw_bytes);
                                    return Some(value_to_plain_json(val));
                                }
                            }
                        }
                    }
                }
                attach_result_meta_cowrie(val, to_hex(&cid), true, resp_auth);
                return Some(value_to_plain_json(val));
            }
            None
        }
        PendingKind::ToolCall(tool_name, permit_opt) => {
            let untrusted = is_untrusted_source_tool(&tool_name, &st.tool_open_world_hints, &st.policy);
            let resp_auth = if untrusted {
                AUTH_UNTRUSTED_EXT
            } else {
                AUTH_VERIFIED_TOOL
            };
            let tainted = cowrie_core::trust::is_tainted(resp_auth);
            let (cid, frame_opt) = match encode_frame(val, resp_auth, EPI_OBSERVED) {
                Ok(frame) => (content_address(&frame), Some(frame)),
                Err(_) => (content_address(raw_line.as_bytes()), None),
            };
            st.ledger.record(cid, resp_auth, &[]);
            let record_as_tainted_read = if let Some(ref permit) = permit_opt {
                // Under an active lease, local T1 write acks and non-read T2 acks do not falsely count
                // as external tainted reads unless explicitly untrusted/open-world or net_exfil.
                st.policy.untrusted_sources.contains(&tool_name)
                    || st.tool_open_world_hints.get(&tool_name).copied().unwrap_or(false)
                    || permit.action == "net_exfil"
            } else {
                tainted
            };
            if record_as_tainted_read {
                st.record_tainted_cid(cid);
                if st.lease_enforcer.is_some() {
                    let now_s = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let all_cids = st.tainted_context_cids.clone();
                    if let Some(ref mut enf) = st.lease_enforcer {
                        enf.record_tainted_read(cid, &all_cids, now_s);
                    }
                }
            }
            if let Some(ref permit) = permit_opt {
                let now_s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if let Some(ref mut enf) = st.lease_enforcer {
                    enf.complete_call(permit, now_s);
                }
                let comp_rec = Value::Map(vec![
                    ("action".to_string(), Value::Str(permit.action.clone())),
                    ("event".to_string(), Value::Str("lease_action_complete".to_string())),
                    ("lease_id".to_string(), Value::Str(permit.lease_id.clone())),
                    ("resp_cid".to_string(), Value::Str(to_hex(&cid))),
                    ("seq".to_string(), Value::Uint(permit.seq)),
                    ("session_id".to_string(), Value::Str(st.session_id.clone())),
                    ("tier".to_string(), Value::Str(permit.tier.as_str().to_string())),
                    ("tool".to_string(), Value::Str(tool_name.clone())),
                    ("ts".to_string(), Value::Uint(now_s)),
                ]);
                let _ = st.append_wal_record(comp_rec);
            }
            #[cfg(unix)]
            if let (Some(w), Some(frame)) = (st.wal.as_mut(), frame_opt.as_ref()) {
                if let Err(e) = w.append_frame(frame, true) {
                    st.wal_failed = true;
                    eprintln!("cowrie mcp-proxy audit WAL append failed: {}", e);
                    let id_json = val.get("id").map(value_to_plain_json).unwrap_or_else(|| "null".to_string());
                    return Some(format_audit_err_jsonrpc(&id_json, &format!("ERR_AUDIT_WAL_FAILED ({})", e)));
                }
            }
            let _ = frame_opt;
            if has_result {
                if st.virtualize_bytes > 0 {
                    if let Some((payload_val, raw_bytes)) = unwrap_mcp_result_payload(val) {
                        if raw_bytes >= st.virtualize_bytes {
                            if let Ok(p_frame) = encode_frame(&payload_val, resp_auth, EPI_OBSERVED) {
                                if let Ok(p_dec) = decode_frame_strict(&p_frame) {
                                    let p_cid = content_address(&p_frame);
                                    let handle = alpha_handle(&p_cid);
                                    let atlas = project_virtual_atlas(&p_frame, &p_dec, 1800);
                                    let atlas_len = atlas.len();
                                    st.total_raw_bytes = st.total_raw_bytes.saturating_add(raw_bytes as u64);
                                    st.total_atlas_bytes = st.total_atlas_bytes.saturating_add(atlas_len as u64);
                                    if !st.quiet {
                                        let pct = if raw_bytes > 0 {
                                            (1.0 - (atlas_len as f64 / raw_bytes as f64)) * 100.0
                                        } else {
                                            0.0
                                        };
                                        let est_tok = raw_bytes.saturating_sub(atlas_len) / 4;
                                        eprintln!(
                                            "[cowrie] virtualized '{}' {:.1} KB -> {:.1} KB (-{:.1}%, ~{} tok saved) handle={} tainted={}",
                                            tool_name,
                                            raw_bytes as f64 / 1024.0,
                                            atlas_len as f64 / 1024.0,
                                            pct,
                                            est_tok,
                                            handle,
                                            tainted
                                        );
                                    }
                                    st.store_virtual(
                                        handle.clone(),
                                        VirtualEntry { cid, frame: p_frame, authority: resp_auth },
                                    );
                                    replace_result_with_virtual_atlas(val, atlas, handle, to_hex(&cid), tainted, raw_bytes);
                                    return Some(value_to_plain_json(val));
                                }
                            }
                        }
                    }
                }
                attach_result_meta_cowrie(val, to_hex(&cid), tainted, resp_auth);
                return Some(value_to_plain_json(val));
            }
            None
        }
    }
}

const DEFAULT_MAX_MCP_LINE_BYTES: usize = 16 * 1024 * 1024;

enum BoundedLine {
    Eof,
    Line(String),
    TooLong(usize),
}

/// Read a single `\n`-delimited UTF-8 JSON-RPC line up to `max_bytes`.
/// When a line exceeds `max_bytes`, drops the partial buffer immediately and drains
/// remaining bytes through `\n` (or EOF) in O(1) memory so framing stays synchronized without OOM.
fn read_line_bounded<R: BufRead>(reader: &mut R, max_bytes: usize) -> std::io::Result<BoundedLine> {
    let mut buf: Vec<u8> = Vec::new();
    let mut total_seen: usize = 0;
    let mut overflowed = false;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if total_seen == 0 {
                return Ok(BoundedLine::Eof);
            }
            break;
        }
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            if !overflowed {
                if buf.len().saturating_add(nl_pos) > max_bytes {
                    overflowed = true;
                    buf.clear();
                    buf.shrink_to_fit();
                } else {
                    buf.extend_from_slice(&avail[..nl_pos]);
                }
            }
            total_seen = total_seen.saturating_add(nl_pos + 1);
            reader.consume(nl_pos + 1);
            break;
        } else {
            let n = avail.len();
            if !overflowed {
                if buf.len().saturating_add(n) > max_bytes {
                    overflowed = true;
                    buf.clear();
                    buf.shrink_to_fit();
                } else {
                    buf.extend_from_slice(avail);
                }
            }
            total_seen = total_seen.saturating_add(n);
            reader.consume(n);
        }
    }
    if overflowed {
        return Ok(BoundedLine::TooLong(total_seen));
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(BoundedLine::Line)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid UTF-8 in MCP line"))
}

struct LeaseProxyConfig {
    lease_path: Option<PathBuf>,
    lease_pubkey: Option<[u8; 32]>,
    high_risk_pubkey: Option<[u8; 32]>,
    workspace_root: Option<PathBuf>,
    lease_state_dir: Option<PathBuf>,
    revocations_path: Option<PathBuf>,
    require_lease: bool,
    max_snapshot_bytes: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
fn run_mcp_proxy(
    owner_pubkey: Option<[u8; 32]>,
    wal_path: Option<&str>,
    nonce_ledger_path: Option<&str>,
    session_id: String,
    destination: String,
    max_cap_ttl_secs: u64,
    policy: HostToolPolicy,
    mode: ProxyMode,
    quiet: bool,
    virtualize_bytes: usize,
    lease_cfg: LeaseProxyConfig,
    cmd_args: &[String],
) -> ! {
    if cmd_args.is_empty() {
        eprintln!("mcp-proxy requires `-- <mcp_cmd> [args...]`");
        process::exit(2);
    }

    let resolved_pk = owner_pubkey.or_else(|| {
        env::var("COWRIE_OWNER_PUBKEY")
            .ok()
            .and_then(|s| parse_hex_exact::<32>(&s))
    });
    let resolved_lease_pk = lease_cfg.lease_pubkey.or_else(|| {
        env::var("COWRIE_LEASE_PUBKEY")
            .ok()
            .and_then(|s| parse_hex_exact::<32>(&s))
    });
    let lease_mode = lease_cfg.lease_path.is_some()
        || lease_cfg.lease_pubkey.is_some()
        || lease_cfg.require_lease
        || policy.leases.as_ref().is_some_and(|l| l.require_lease);

    #[cfg(unix)]
    let mut wal = wal_path.map(|p| {
        WalStore::open(Path::new(p), true).unwrap_or_else(|e| {
            eprintln!("Failed to open audit WAL {}: {}", p, e);
            process::exit(1);
        })
    });
    #[cfg(not(unix))]
    if wal_path.is_some() {
        eprintln!("--audit-wal is only supported on Unix platforms");
        process::exit(2);
    }

    let lease_state_dir = lease_cfg
        .lease_state_dir
        .clone()
        .unwrap_or_else(|| lease_cmd::default_lease_state_dir(wal_path));

    #[cfg(unix)]
    let mut nonce_ledger = {
        let derived_path: Option<PathBuf> = nonce_ledger_path
            .map(PathBuf::from)
            .or_else(|| wal_path.map(|w| PathBuf::from(format!("{}.nonces", w))))
            .or_else(|| {
                if lease_mode {
                    Some(lease_state_dir.join("nonces.cwnl"))
                } else {
                    None
                }
            });
        match derived_path {
            Some(ref np) => NonceLedger::open_durable(np).unwrap_or_else(|e| {
                eprintln!("Failed to open durable nonce ledger {}: {}", np.display(), e);
                process::exit(1);
            }),
            None => NonceLedger::new_in_memory(),
        }
    };
    #[cfg(not(unix))]
    let mut nonce_ledger = {
        let _ = nonce_ledger_path;
        NonceLedger::new_in_memory()
    };

    let mut pinned_ws_for_child: Option<PathBuf> = None;
    let lease_enforcer = if lease_mode {
        let exp_ws = lease_cfg.workspace_root.as_ref().map(|w| {
            let ws_str = fs::canonicalize(w)
                .ok()
                .and_then(|p| p.to_str().map(|s| s.to_string()))
                .unwrap_or_else(|| {
                    eprintln!("Invalid --workspace-root '{}'", w.display());
                    process::exit(2);
                });
            pin_canonical_workspace_root(&ws_str).unwrap_or_else(|d| {
                eprintln!("Invalid --workspace-root: {}", d);
                process::exit(2);
            })
        });
        let store = LeaseStateStore::open(&lease_state_dir, exp_ws.as_deref()).unwrap_or_else(|e| {
            eprintln!(
                "Failed to open host-side lease state dir '{}': {}",
                lease_state_dir.display(),
                e
            );
            process::exit(1);
        });
        let rev_path = lease_cfg
            .revocations_path
            .unwrap_or_else(|| store.default_revocations_path());
        let lpol = policy.leases.clone().unwrap_or_default();
        let max_snap = lease_cfg
            .max_snapshot_bytes
            .unwrap_or(lpol.max_snapshot_bytes);

        let mut enf = LeaseEnforcer::new(
            resolved_lease_pk,
            lease_cfg.high_risk_pubkey,
            session_id.clone(),
            exp_ws.clone(),
            lpol,
            max_snap,
            store,
            rev_path,
            lease_cfg.lease_path,
        );
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(u64::MAX);
        match enf.load_initial_file(&mut nonce_ledger, now_secs) {
            Ok(()) => {
                if let Some(ref l) = enf.active_lease {
                    if !quiet {
                        eprintln!(
                            "[cowrie][lease] activated lease_id={} tier={} subject={} workspace={}",
                            l.lease_id, l.tier, l.subject, l.workspace_root
                        );
                    }
                    #[cfg(unix)]
                    if let Some(ref mut w) = wal {
                        let rec = Value::Map(vec![
                            ("event".to_string(), Value::Str("lease_activated".to_string())),
                            ("lease_id".to_string(), Value::Str(l.lease_id.clone())),
                            ("session_id".to_string(), Value::Str(session_id.clone())),
                            ("tier".to_string(), Value::Str(l.tier.as_str().to_string())),
                            ("ts".to_string(), Value::Uint(now_secs)),
                            ("workspace_root".to_string(), Value::Str(l.workspace_root.clone())),
                        ]);
                        if let Ok(fr) = encode_frame(&rec, AUTH_SYS_POLICY, EPI_OBSERVED) {
                            let _ = w.append_frame(&fr, true);
                        }
                    }
                }
            }
            Err(d) => {
                eprintln!(
                    "[cowrie][refuse] ts={} session={} reason={} tool=startup detail={}",
                    now_secs, session_id, d.reason, d.detail
                );
                #[cfg(unix)]
                if let Some(ref mut w) = wal {
                    let rec = Value::Map(vec![
                        ("detail".to_string(), Value::Str(d.detail.clone())),
                        ("event".to_string(), Value::Str("lease_startup_refused".to_string())),
                        ("reason".to_string(), Value::Str(d.reason.to_string())),
                        ("session_id".to_string(), Value::Str(session_id.clone())),
                        ("ts".to_string(), Value::Uint(now_secs)),
                    ]);
                    if let Ok(fr) = encode_frame(&rec, AUTH_SYS_POLICY, EPI_OBSERVED) {
                        let _ = w.append_frame(&fr, true);
                    }
                }
            }
        }
        pinned_ws_for_child = enf.pinned_workspace_root.clone().or(exp_ws);
        Some(enf)
    } else {
        None
    };

    let mut child_cmd = Command::new(&cmd_args[0]);
    child_cmd
        .args(&cmd_args[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if let Some(ref ws_dir) = pinned_ws_for_child {
        child_cmd.current_dir(ws_dir);
    }
    let mut child = child_cmd.spawn().unwrap_or_else(|e| {
        eprintln!("Failed to spawn MCP server '{}': {}", cmd_args[0], e);
        process::exit(1);
    });

    let mut child_in = child.stdin.take().unwrap();
    let child_out = child.stdout.take().unwrap();
    let host_out = Arc::new(Mutex::new(std::io::stdout()));

    let state = Arc::new(Mutex::new(ProxyState {
        ledger: TrustLedger::new(),
        nonce_ledger,
        tainted_context_cids: Vec::new(),
        pending_calls: HashMap::new(),
        tool_readonly_hints: HashMap::new(),
        tool_open_world_hints: HashMap::new(),
        pinned_tools_hash: None,
        policy,
        mode,
        quiet,
        wal_failed: false,
        #[cfg(unix)]
        wal,
        owner_pubkey: resolved_pk,
        lease_enforcer,
        session_id,
        destination,
        max_cap_ttl_secs,
        virtualize_bytes,
        virtual_store: HashMap::new(),
        virtual_order: VecDeque::new(),
        total_raw_bytes: 0,
        total_atlas_bytes: 0,
    }));

    let max_line_bytes: usize = env::var("COWRIE_MAX_MCP_LINE_BYTES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|n| n.clamp(4096, cowrie_core::canonical::MAX_DECODED_BYTES))
        .unwrap_or(DEFAULT_MAX_MCP_LINE_BYTES);

    // Reader thread: MCP Server stdout -> canonicalize & taint external responses -> locked Agent stdout
    let state_resp = Arc::clone(&state);
    let host_out_resp = Arc::clone(&host_out);
    let reader_handle = std::thread::spawn(move || {
        let mut reader = BufReader::new(child_out);
        loop {
            let l = match read_line_bounded(&mut reader, max_line_bytes) {
                Ok(BoundedLine::Eof) => break,
                Ok(BoundedLine::Line(s)) => s,
                Ok(BoundedLine::TooLong(dropped)) => {
                    // Fail CLOSED without OOM: taint context and emit bounded error to host.
                    let mut st = state_resp.lock().unwrap();
                    let synthetic = format!("COWRIE_OVERSIZED_MCP_LINE:{}", dropped);
                    let cid = content_address(synthetic.as_bytes());
                    st.ledger.record(cid, AUTH_UNTRUSTED_EXT, &[]);
                    st.record_tainted_cid(cid);
                    st.log_refusal("oversized_mcp_response", "mcp_server", &format!("{}B", dropped));
                    drop(st);
                    write_host_line(
                        &host_out_resp,
                        &format_audit_err_jsonrpc(
                            "null",
                            &format!("ERR_ALLOC_LIMIT: MCP server response line exceeds {} byte limit", max_line_bytes),
                        ),
                    );
                    continue;
                }
                Err(_) => break,
            };
            if l.trim().is_empty() {
                continue;
            }
            let mut out_line = l.clone();
            match parse_plain_json_to_value(&l) {
                Ok(Value::Array(mut items)) => {
                    let mut st = state_resp.lock().unwrap();
                    let mut changed = false;
                    for item in items.iter_mut() {
                        if let Some(updated_json) = process_mcp_response_obj(item, &l, &mut st) {
                            if let Ok(parsed) = parse_plain_json_to_value(&updated_json) {
                                *item = parsed;
                            }
                            changed = true;
                        }
                    }
                    if changed {
                        out_line = value_to_plain_json(&Value::Array(items));
                    }
                }
                Ok(mut val) => {
                    let mut st = state_resp.lock().unwrap();
                    if let Some(updated) = process_mcp_response_obj(&mut val, &l, &mut st) {
                        out_line = updated;
                    }
                }
                Err(_) => {
                    // Fail CLOSED: unparseable response from MCP server while requests are pending taints context!
                    let mut st = state_resp.lock().unwrap();
                    if !st.pending_calls.is_empty() {
                        let cid = content_address(l.as_bytes());
                        st.ledger.record(cid, AUTH_UNTRUSTED_EXT, &[]);
                        st.record_tainted_cid(cid);
                    }
                }
            }
            write_host_line(&host_out_resp, &out_line);
        }
    });

    // Main loop: Agent stdin -> fail-closed bounded JSON & batch validation + causal 0x80/Ed25519 gate -> MCP Server stdin
    let stdin = std::io::stdin();
    let mut stdin_lock = stdin.lock();
    loop {
        let l = match read_line_bounded(&mut stdin_lock, max_line_bytes) {
            Ok(BoundedLine::Eof) => break,
            Ok(BoundedLine::Line(s)) => s,
            Ok(BoundedLine::TooLong(_)) => {
                write_host_line(
                    &host_out,
                    &format_parse_err_jsonrpc(&format!(
                        "ERR_ALLOC_LIMIT: JSON-RPC request line exceeds {} byte limit",
                        max_line_bytes
                    )),
                );
                continue;
            }
            Err(e) => {
                if e.kind() == std::io::ErrorKind::InvalidData {
                    write_host_line(&host_out, &format_parse_err_jsonrpc("ERR_INVALID_UTF8"));
                    continue;
                }
                break;
            }
        };
        if l.trim().is_empty() {
            continue;
        }
        let parsed = match parse_plain_json_to_value(&l) {
            Ok(v) => v,
            Err(e) => {
                // Fail CLOSED on malformed JSON, duplicate keys, or syntax smuggling!
                write_host_line(
                    &host_out,
                    &format_parse_err_jsonrpc(&format!("ERR_INVALID_JSON ({})", e)),
                );
                continue;
            }
        };

        let forward_line: Option<String> = match parsed {
            Value::Map(_) => {
                let mut st = state.lock().unwrap();
                match evaluate_single_mcp_request(&parsed, &mut st) {
                    Ok((sanitized, pending)) => {
                        if let Some((k, kind)) = pending {
                            st.pending_calls.entry(k).or_default().push_back(kind);
                        }
                        Some(value_to_plain_json(&sanitized))
                    }
                    Err(err_resp) => {
                        drop(st);
                        write_host_line(&host_out, &err_resp);
                        None
                    }
                }
            }
            Value::Array(items) => {
                if items.is_empty() {
                    write_host_line(&host_out, &format_parse_err_jsonrpc("ERR_INVALID_JSON: empty batch"));
                    None
                } else {
                    let mut st = state.lock().unwrap();
                    let mut sanitized_items = Vec::with_capacity(items.len());
                    let mut pending_batch = Vec::new();
                    let mut blocked_err: Option<String> = None;
                    for item in &items {
                        match evaluate_single_mcp_request(item, &mut st) {
                            Ok((san, pend)) => {
                                sanitized_items.push(san);
                                if let Some(p) = pend {
                                    pending_batch.push(p);
                                }
                            }
                            Err(e) => {
                                blocked_err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(err_resp) = blocked_err {
                        drop(st);
                        write_host_line(&host_out, &err_resp);
                        None
                    } else {
                        for (k, kind) in pending_batch {
                            st.pending_calls.entry(k).or_default().push_back(kind);
                        }
                        Some(value_to_plain_json(&Value::Array(sanitized_items)))
                    }
                }
            }
            _ => {
                write_host_line(
                    &host_out,
                    &format_parse_err_jsonrpc("ERR_INVALID_JSON: JSON-RPC payload must be object or array"),
                );
                None
            }
        };

        if let Some(out_req) = forward_line {
            if writeln!(child_in, "{}", out_req).is_err() || child_in.flush().is_err() {
                break;
            }
        }
    }

    drop(child_in);
    let _ = reader_handle.join();
    let status = child.wait().map(|s| s.code().unwrap_or(0)).unwrap_or(0);
    process::exit(status);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "--version" | "-V" | "version" => {
            println!("cowrie {}", env!("CARGO_PKG_VERSION"));
        }

        "--help" | "-h" | "help" => {
            usage();
        }

        "mcp-config" => {
            let mut client = "cursor";
            let mut bin_mode = "cowrie";
            let mut mode_arg: Option<&str> = None;
            let mut virtualize = true;
            let mut virtualize_bytes: Option<usize> = None;
            let mut trust_ann = false;
            let mut policy_path: Option<String> = None;
            let mut wal_path: Option<String> = None;
            let mut sep = None;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--" {
                    sep = Some(i + 1);
                    break;
                } else if args[i] == "--help" || args[i] == "-h" {
                    mcp_config_usage();
                    return;
                } else if args[i] == "--client" && i + 1 < args.len() {
                    client = args[i + 1].as_str();
                    i += 2;
                } else if args[i] == "--bin" && i + 1 < args.len() {
                    bin_mode = args[i + 1].as_str();
                    i += 2;
                } else if args[i] == "--mode" && i + 1 < args.len() {
                    let m = args[i + 1].as_str();
                    if !matches!(m, "enforce" | "observe") {
                        eprintln!("Invalid --mode '{}' (expected enforce|observe)", m);
                        process::exit(2);
                    }
                    mode_arg = Some(m);
                    i += 2;
                } else if args[i] == "--virtualize" {
                    virtualize = true;
                    i += 1;
                } else if args[i] == "--no-virtualize" {
                    virtualize = false;
                    i += 1;
                } else if args[i] == "--virtualize-bytes" && i + 1 < args.len() {
                    virtualize_bytes = Some(args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid --virtualize-bytes '{}'", args[i + 1]);
                        process::exit(2);
                    }));
                    virtualize = true;
                    i += 2;
                } else if args[i] == "--trust-server-annotations" {
                    trust_ann = true;
                    i += 1;
                } else if args[i] == "--policy" && i + 1 < args.len() {
                    policy_path = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--audit-wal" && i + 1 < args.len() {
                    wal_path = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("Unknown mcp-config option '{}'", args[i]);
                    process::exit(2);
                }
            }
            let Some(cmd_start) = sep else {
                usage();
                process::exit(2);
            };
            if cmd_start + 1 >= args.len() {
                eprintln!("mcp-config requires `-- <server-name> <mcp_cmd> [args...]`");
                process::exit(2);
            }
            let server_name = &args[cmd_start];
            let target_cmd = &args[cmd_start + 1..];

            let (command, mut proxy_args): (&str, Vec<String>) = match bin_mode {
                "cowrie" => ("cowrie", vec!["mcp-proxy".to_string()]),
                "npx" => {
                    eprintln!(
                        "Error: `--bin npx` is disabled while npm package `cowrie-ai` is unpublished (registry returns 404). \
                         Use `--bin cowrie` (installed via `pip install cowrie-ai`) or build `wasm/` from source."
                    );
                    process::exit(2);
                }
                other => {
                    eprintln!("Unknown --bin '{}' (expected cowrie)", other);
                    process::exit(2);
                }
            };
            if let Some(m) = mode_arg {
                proxy_args.push("--mode".to_string());
                proxy_args.push(m.to_string());
            }
            if let Some(vb) = virtualize_bytes {
                proxy_args.push("--virtualize-bytes".to_string());
                proxy_args.push(vb.to_string());
            } else if virtualize {
                proxy_args.push("--virtualize".to_string());
            }
            if trust_ann {
                proxy_args.push("--trust-server-annotations".to_string());
            }
            if let Some(ref p) = policy_path {
                proxy_args.push("--policy".to_string());
                proxy_args.push(p.clone());
            }
            if let Some(ref w) = wal_path {
                proxy_args.push("--audit-wal".to_string());
                proxy_args.push(w.clone());
            }
            proxy_args.push("--".to_string());
            proxy_args.extend(target_cmd.iter().cloned());

            match client {
                "claude-code" => {
                    let quote_sh = |s: &str| -> String {
                        if s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'@'))
                        {
                            s.to_string()
                        } else {
                            format!("'{}'", s.replace('\'', "'\\''"))
                        }
                    };
                    let mut parts = vec![
                        "claude".to_string(),
                        "mcp".to_string(),
                        "add".to_string(),
                        quote_sh(server_name),
                        "--".to_string(),
                        quote_sh(command),
                    ];
                    for a in &proxy_args {
                        parts.push(quote_sh(a));
                    }
                    println!("{}", parts.join(" "));
                }
                "cursor" | "claude-desktop" => {
                    let args_json: Vec<String> = proxy_args
                        .iter()
                        .map(|a| value_to_plain_json(&Value::Str(a.clone())))
                        .collect();
                    let name_json = value_to_plain_json(&Value::Str(server_name.clone()));
                    let cmd_json = value_to_plain_json(&Value::Str(command.to_string()));
                    println!(
                        "{{\n  \"mcpServers\": {{\n    {}: {{\n      \"command\": {},\n      \"args\": [{}]\n    }}\n  }}\n}}",
                        name_json,
                        cmd_json,
                        args_json.join(", ")
                    );
                }
                other => {
                    eprintln!("Unknown --client '{}' (expected claude-code|claude-desktop|cursor)", other);
                    process::exit(2);
                }
            }
        }

        "pack" => {
            if args.len() < 4 {
                usage();
                process::exit(1);
            }
            let mut auth = AUTH_VERIFIED_TOOL;
            let mut raw_mode = false;
            let mut i = 4;
            while i < args.len() {
                if args[i] == "--auth" && i + 1 < args.len() {
                    auth = parse_auth(&args[i + 1]);
                    i += 2;
                } else if args[i] == "--raw" {
                    raw_mode = true;
                    i += 1;
                } else {
                    eprintln!("Unknown pack option '{}'", args[i]);
                    process::exit(2);
                }
            }
            let raw_json = fs::read_to_string(&args[2]).unwrap_or_else(|e| {
                eprintln!("Failed to read {}: {}", args[2], e);
                process::exit(1);
            });
            let val = parse_json_to_value(&raw_json).unwrap_or_else(|e| {
                eprintln!("JSON parse error: {}", e);
                process::exit(1);
            });
            let frame = encode_frame(&val, auth, EPI_OBSERVED).unwrap_or_else(|e| {
                eprintln!("Canonical encode error: {}", e);
                process::exit(1);
            });
            let cid = content_address(&frame);
            if raw_mode {
                fs::write(&args[3], &frame).unwrap_or_else(|e| {
                    eprintln!("Failed to write {}: {}", args[3], e);
                    process::exit(1);
                });
                println!(
                    "PACKED {} -> {} | raw COWR frame={}B | auth={} | cid={}",
                    args[2],
                    args[3],
                    frame.len(),
                    authority_label(auth),
                    to_hex(&cid)
                );
            } else {
                let shard = build_shard_16kb(&[&frame], &[], 0);
                fs::write(&args[3], &shard).unwrap_or_else(|e| {
                    eprintln!("Failed to write {}: {}", args[3], e);
                    process::exit(1);
                });
                println!(
                    "PACKED {} -> {} | frame={}B | shard={}B (16KB aligned) | auth={} | cid={}",
                    args[2],
                    args[3],
                    frame.len(),
                    shard.len(),
                    authority_label(auth),
                    to_hex(&cid)
                );
            }
        }

        "pack-batch" => {
            if args.len() < 4 {
                usage();
                process::exit(1);
            }
            let out_path = &args[2];
            let mut auth = AUTH_VERIFIED_TOOL;
            let mut jsonl_path: Option<String> = None;
            let mut in_files: Vec<String> = Vec::new();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--auth" && i + 1 < args.len() {
                    auth = parse_auth(&args[i + 1]);
                    i += 2;
                } else if args[i] == "--jsonl" && i + 1 < args.len() {
                    jsonl_path = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    in_files.push(args[i].clone());
                    i += 1;
                }
            }
            let mut frames: Vec<Vec<u8>> = Vec::new();
            if let Some(jp) = jsonl_path {
                let text = fs::read_to_string(&jp).unwrap_or_else(|e| {
                    eprintln!("Failed to read {}: {}", jp, e);
                    process::exit(1);
                });
                for (ln, line) in text.lines().enumerate() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let val = parse_json_to_value(line).unwrap_or_else(|e| {
                        eprintln!("JSONL parse error at line {}: {}", ln + 1, e);
                        process::exit(1);
                    });
                    let fr = encode_frame(&val, auth, EPI_OBSERVED).unwrap_or_else(|e| {
                        eprintln!("Canonical encode error at line {}: {}", ln + 1, e);
                        process::exit(1);
                    });
                    frames.push(fr);
                }
            }
            for fp in &in_files {
                let text = fs::read_to_string(fp).unwrap_or_else(|e| {
                    eprintln!("Failed to read {}: {}", fp, e);
                    process::exit(1);
                });
                let val = parse_json_to_value(&text).unwrap_or_else(|e| {
                    eprintln!("JSON parse error in {}: {}", fp, e);
                    process::exit(1);
                });
                let fr = encode_frame(&val, auth, EPI_OBSERVED).unwrap_or_else(|e| {
                    eprintln!("Canonical encode error in {}: {}", fp, e);
                    process::exit(1);
                });
                frames.push(fr);
            }
            if frames.is_empty() {
                eprintln!("pack-batch requires at least one JSON input");
                process::exit(2);
            }
            let frefs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
            let shard = build_shard_16kb(&frefs, &[], 0);
            let rep = verify_shard_and_localize(&shard).unwrap();
            fs::write(out_path, &shard).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", out_path, e);
                process::exit(1);
            });
            println!(
                "PACKED BATCH -> {} | frames={} | shard={}B (16KB aligned) | auth={} | root={}",
                out_path,
                frames.len(),
                shard.len(),
                authority_label(auth),
                to_hex(&rep.computed_root)
            );
        }

        "inspect" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            let buf = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Read error: {}", e);
                process::exit(1);
            });
            if buf.starts_with(b"COWR") {
                let dec = decode_frame_strict(&buf).unwrap_or_else(|e| {
                    eprintln!("Frame parse error: {}", e);
                    process::exit(1);
                });
                let cid = content_address(&buf);
                println!("Raw Frame:    {}", args[2]);
                println!("Total bytes:  {} B", buf.len());
                println!("Authority:    0x{:02x} ({}) | Epistemic: 0x{:02x}", dec.authority, authority_label(dec.authority), dec.epistemic);
                println!("Frame CID:    {}", to_hex(&cid));
                println!("R0 Summary:   {}", project_r0(&buf, &dec, 0));
                return;
            }
            let rep = verify_shard_and_localize(&buf).unwrap_or_else(|e| {
                eprintln!("Shard parse error: {}", e);
                process::exit(1);
            });
            println!("Shard:        {}", args[2]);
            println!("Total bytes:  {} B", buf.len());
            println!("Version:      v{} | Align: {} B (2^{}) | Flags: 0x{:04x}", rep.header.version, 1usize << rep.header.align_log2, rep.header.align_log2, rep.header.flags);
            println!("Plane A:      off={} len={} B | Frames: {}", rep.header.plane_a_off, rep.header.plane_a_len, rep.header.frame_count);
            println!("Plane C:      off={} (mod 16KB = {}) len={} B | Tensors: {}", rep.header.plane_c_off, rep.header.plane_c_off as usize % PAGE_ALIGN, rep.header.plane_c_len, rep.header.tensor_count);
            println!("Plane D:      footer_off={} | Merkle OK: {} (bad_frames={:?}, bad_tensors={:?})", rep.header.footer_off, rep.ok, rep.bad_frames, rep.bad_tensors);
            println!("Merkle Root:  {}", to_hex(&rep.computed_root));
            if (rep.header.flags & FLAG_STATEPAGE) != 0 {
                if let Ok(sp) = parse_statepage_meta(&buf) {
                    println!(
                        "StatePage:    ctx_tokens={} state_len={} B runtime='{}' hmac={} model_sha={}...",
                        sp.ctx_tokens,
                        sp.state_len,
                        sp.runtime_id,
                        sp.hmac_present,
                        &sp.model_sha[..16]
                    );
                }
            }
            for (idx, fe) in rep.frames.iter().enumerate() {
                let fb = &buf[fe.offset as usize..(fe.offset as usize + fe.len as usize)];
                if let Ok(dec) = decode_frame_strict(fb) {
                    let rcid_s = resolved_frame_cid(&buf, idx)
                        .map(|c| format!(" | resolved_cid={}", &to_hex(&c)[4..20]))
                        .unwrap_or_default();
                    println!("  Frame[{}]:   {}{}", idx, project_r0(fb, &dec, rep.tensors.len()), rcid_s);
                } else {
                    println!("  Frame[{}]:   <INVALID CANONICAL FRAME>", idx);
                }
            }
        }

        "verify" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            let buf = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Read error: {}", e);
                process::exit(1);
            });
            if buf.starts_with(b"COWR") {
                let (auth, epi) = verify_frame_zero_alloc(&buf).unwrap_or_else(|e| {
                    eprintln!("VERIFY FAIL: {}", e);
                    process::exit(1);
                });
                let cid = content_address(&buf);
                println!(
                    "VERIFY PASS | raw COWR frame={}B | auth=0x{:02x}({}) epi=0x{:02x} | cid={}",
                    buf.len(),
                    auth,
                    authority_label(auth),
                    epi,
                    to_hex(&cid)
                );
                return;
            }
            let rep = verify_shard_and_localize(&buf).unwrap_or_else(|e| {
                eprintln!("VERIFY FAIL: {}", e);
                process::exit(1);
            });
            for (idx, fe) in rep.frames.iter().enumerate() {
                let fb = &buf[fe.offset as usize..(fe.offset as usize + fe.len as usize)];
                if let Err(e) = verify_frame_zero_alloc(fb) {
                    eprintln!("VERIFY FAIL: frame[{}] invalid canonical encoding: {}", idx, e);
                    process::exit(1);
                }
            }
            if !rep.ok {
                eprintln!(
                    "VERIFY FAIL: ERR_ROOT_MISMATCH | bad_frames={:?} bad_tensors={:?}",
                    rep.bad_frames, rep.bad_tensors
                );
                process::exit(1);
            }
            println!(
                "VERIFY PASS | frames={} tensors={} | root={}",
                rep.frames.len(),
                rep.tensors.len(),
                to_hex(&rep.computed_root)
            );
        }

        "lens" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            let mut tier = "r2";
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--tier" && i + 1 < args.len() {
                    tier = args[i + 1].as_str();
                    i += 2;
                } else {
                    eprintln!("Unknown lens option '{}'", args[i]);
                    process::exit(2);
                }
            }
            if !matches!(tier, "r0" | "r1" | "r2" | "r2-compact" | "r3") {
                eprintln!("Unknown --tier '{}'; expected r0, r1, r2, r2-compact, or r3", tier);
                process::exit(2);
            }
            let buf = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Read error: {}", e);
                process::exit(1);
            });
            if buf.starts_with(b"COWR") {
                let dec = decode_frame_strict(&buf).unwrap_or_else(|e| {
                    eprintln!("Decode error: {}", e);
                    process::exit(1);
                });
                match tier {
                    "r0" => println!("{}", project_r0(&buf, &dec, 0)),
                    "r1" => print!("{}", project_r1(&buf, &dec)),
                    "r2" => print!("{}", project_r2(&buf, &dec)),
                    "r2-compact" => print!("{}", project_r2_compact(&buf, &dec)),
                    "r3" => println!("{}", project_r3(&buf, &dec)),
                    _ => unreachable!(),
                }
                return;
            }
            let rep = verify_shard_and_localize(&buf).unwrap_or_else(|e| {
                eprintln!("Shard error: {}", e);
                process::exit(1);
            });
            if !rep.ok {
                eprintln!(
                    "Refusing lens projection on corrupt shard (bad_frames={:?}, bad_tensors={:?})",
                    rep.bad_frames, rep.bad_tensors
                );
                process::exit(1);
            }
            for fe in &rep.frames {
                let fb = &buf[fe.offset as usize..(fe.offset as usize + fe.len as usize)];
                let dec = decode_frame_strict(fb).unwrap_or_else(|e| {
                    eprintln!("Decode error: {}", e);
                    process::exit(1);
                });
                match tier {
                    "r0" => println!("{}", project_r0(fb, &dec, rep.tensors.len())),
                    "r1" => print!("{}", project_r1(fb, &dec)),
                    "r2" => print!("{}", project_r2(fb, &dec)),
                    "r2-compact" => print!("{}", project_r2_compact(fb, &dec)),
                    "r3" => println!("{}", project_r3(fb, &dec)),
                    _ => unreachable!(),
                }
            }
        }

        "get" => {
            if args.len() < 4 {
                usage();
                process::exit(1);
            }
            let path_sel = &args[3];
            let mut frame_idx = 0usize;
            let mut i = 4;
            while i < args.len() {
                if args[i] == "--frame" && i + 1 < args.len() {
                    frame_idx = args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid --frame index '{}'", args[i + 1]);
                        process::exit(2);
                    });
                    i += 2;
                } else {
                    eprintln!("Unknown get option '{}'", args[i]);
                    process::exit(2);
                }
            }
            let buf = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Read error: {}", e);
                process::exit(1);
            });
            let fb: &[u8] = if buf.starts_with(b"COWR") {
                if frame_idx != 0 {
                    eprintln!("ERR_INVALID_CONTRACT: raw COWR file has only frame 0");
                    process::exit(1);
                }
                &buf
            } else {
                let rep = verify_shard_and_localize(&buf).unwrap_or_else(|e| {
                    eprintln!("Shard error: {}", e);
                    process::exit(1);
                });
                if !rep.ok {
                    eprintln!("Refusing extraction on corrupt shard");
                    process::exit(1);
                }
                let Some(fe) = rep.frames.get(frame_idx) else {
                    eprintln!("ERR_INVALID_CONTRACT: frame index {} out of range ({})", frame_idx, rep.frames.len());
                    process::exit(1);
                };
                &buf[fe.offset as usize..(fe.offset as usize + fe.len as usize)]
            };
            let extracted = extract_field_json(fb, path_sel).unwrap_or_else(|e| {
                eprintln!("Extract error: {}", e);
                process::exit(1);
            });
            println!("{}", extracted);
        }

        #[cfg(unix)]
        "state-inspect" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            // Fail-closed: always verify full Merkle/SHA-256 integrity on inspect.
            let mp = cowrie_core::shard::MappedStatePage::open_inspect_verified(Path::new(&args[2]))
                .unwrap_or_else(|e| {
                    eprintln!("STATEPAGE FAIL: {}", e);
                    process::exit(1);
                });
            let kv_lbl = match mp.meta.kv_quant {
                0 => "FP16",
                1 => "Q4_0",
                2 => "Q8_0",
                3 => "F32",
                10 => "BF16",
                11 => "U8",
                12 => "FP8_E4M3",
                13 => "FP8_E5M2",
                14 => "OTHER",
                _ => "CUSTOM",
            };
            let ssm_lbl = match mp.meta.ssm_dtype {
                0 => "FP16",
                1 => "BF16",
                2 => "FP32",
                3 => "NONE_PURE_ATTN",
                4 => "Q8_0_SPLIT",
                5 => "HYBRID_Q8",
                _ => "CUSTOM",
            };
            let hm_lbl = if mp.meta.hash_mode == 1 { "parallel-4MiB-merkle-sha256" } else { "flat-sha256" };
            println!("StatePage:    {} (16 KB aligned: {}, layout_ver={})", args[2], (mp.meta.state_offset as usize).is_multiple_of(PAGE_ALIGN), mp.meta.layout_ver);
            println!("Context Toks: {} | KV Quant: {} | SSM Dtype: {} | Runtime: '{}'", mp.meta.ctx_tokens, kv_lbl, ssm_lbl, mp.meta.runtime_id);
            if mp.meta.layout_ver == 2 {
                println!(
                    "CWSP v2:      geom_flags=0x{:04x} kv_shared_layers={} swa_kv_cap_tokens={} has_taint_root={}",
                    mp.meta.geom_flags, mp.meta.kv_shared_layers, mp.meta.swa_kv_cap_tokens, mp.meta.has_taint_root
                );
            }
            println!("Integrity:    {} (HW SHA-256: {}, HMAC: {})", hm_lbl, cowrie_core::sha256::has_hw_sha256(), mp.meta.hmac_present);
            println!("State Bytes:  {} B ({:.2} MB) @ off={}", mp.meta.state_len, mp.meta.state_len as f64 / 1e6, mp.meta.state_offset);
            println!("Model SHA:    {}", mp.meta.model_sha);
            println!("Doc CID:      {}", mp.meta.doc_cid);
            println!("State Digest: {} (verified=true)", mp.meta.state_sha);
        }

        #[cfg(unix)]
        "model-fp" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            let fp = fingerprint_model_file(Path::new(&args[2])).unwrap_or_else(|e| {
                eprintln!("MODEL-FP FAIL: {}", e);
                process::exit(1);
            });
            println!("{}", fp);
        }

        "keygen" => {
            let mut out_seed_file: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--out-seed-file" && i + 1 < args.len() {
                    out_seed_file = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let seed = generate_random_seed_32();
            let pk = ed25519_public_key(&seed);
            let seed_hex = to_hex(&seed);
            let pk_hex = to_hex(&pk);
            if let Some(ref spath) = out_seed_file {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    let mut f = fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .mode(0o600)
                        .open(spath)
                        .unwrap_or_else(|e| {
                            eprintln!("Failed to write 0600 seed file '{}': {}", spath, e);
                            process::exit(1);
                        });
                    writeln!(f, "{}", seed_hex).unwrap();
                }
                #[cfg(not(unix))]
                {
                    fs::write(spath, format!("{}\n", seed_hex)).unwrap();
                }
                println!("pubkey={}", pk_hex);
            } else {
                println!("seed={}\npubkey={}", seed_hex, pk_hex);
            }
        }

        "ed25519-pubkey" => {
            if args.len() < 3 {
                usage();
                process::exit(1);
            }
            let seed = if args[2] == "--seed-file" {
                if args.len() < 4 {
                    usage();
                    process::exit(2);
                }
                read_seed_from_file_or_stdin(&args[3])
            } else {
                parse_hex_exact::<32>(&args[2]).unwrap_or_else(|| {
                    eprintln!("Expected 64-hex secret seed or --seed-file <path|->");
                    process::exit(2);
                })
            };
            println!("{}", to_hex(&ed25519_public_key(&seed)));
        }

        "verify-bundle" => {
            if args[2..].iter().any(|a| a == "--help" || a == "-h") {
                verify_bundle_usage();
                return;
            }
            if args.len() < 4 {
                verify_bundle_usage();
                process::exit(1);
            }
            let bundle_path = &args[2];
            let mut root_key_spec: Option<String> = None;
            let mut expected_merkle: Option<[u8; 34]> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--root-key" if i + 1 < args.len() => {
                        root_key_spec = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--expected-merkle" if i + 1 < args.len() => {
                        expected_merkle = Some(parse_hex_exact::<34>(&args[i + 1]).unwrap_or_else(|| {
                            eprintln!("Invalid --expected-merkle (expected 68-hex 34-byte multihash)");
                            process::exit(2);
                        }));
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown option '{}' for verify-bundle", other);
                        process::exit(2);
                    }
                }
            }
            let Some(rk_spec) = root_key_spec else {
                eprintln!("verify-bundle requires --root-key (<64-hex>|<path.pub>)");
                process::exit(2);
            };
            let root_pk = parse_hex_exact::<32>(&rk_spec).unwrap_or_else(|| {
                let raw = fs::read_to_string(&rk_spec).unwrap_or_else(|e| {
                    eprintln!("Failed to read root key '{}': {}", rk_spec, e);
                    process::exit(2);
                });
                parse_hex_exact::<32>(&raw).unwrap_or_else(|| {
                    eprintln!("Invalid root key material in '{}' (expected 64-hex Ed25519 pubkey)", rk_spec);
                    process::exit(2);
                })
            });
            let data = fs::read(bundle_path).unwrap_or_else(|e| {
                eprintln!("Failed to read '{}': {}", bundle_path, e);
                process::exit(2);
            });
            match verify_evidence_bundle_offline(&data, &root_pk, expected_merkle.as_ref()) {
                Ok(report) => {
                    println!("{}", report.to_json_string());
                }
                Err(e) => {
                    eprintln!("VERIFY-BUNDLE FAIL: {} (code {})", e.as_str(), e.code());
                    process::exit(1);
                }
            }
        }

        "cap-sign" => {
            // cowrie cap-sign (<seed-64-hex> | --seed-file <path|->) <cid-68-hex> <action> <tool> <args-json> <destination> <session-id> <ttl-secs> [<nonce-32-hex>]
            let (seed, rest): ([u8; 32], &[String]) = if args.len() >= 11 && args[2] == "--seed-file" {
                (read_seed_from_file_or_stdin(&args[3]), &args[4..])
            } else if args.len() >= 10 {
                let s = parse_hex_exact::<32>(&args[2]).unwrap_or_else(|| {
                    eprintln!("Expected 64-hex secret seed or --seed-file <path|->");
                    process::exit(2);
                });
                (s, &args[3..])
            } else {
                usage();
                process::exit(1);
            };
            let cid: [u8; 34] = if let Some(root_hex) = rest[0].strip_prefix("root:") {
                let Some(r32) = parse_hex_exact::<32>(root_hex) else {
                    eprintln!("Expected 64-hex session taint root after 'root:'");
                    process::exit(2);
                };
                let mut out = [0u8; 34];
                out[0] = TAINT_SET_CID_PREFIX[0];
                out[1] = TAINT_SET_CID_PREFIX[1];
                out[2..34].copy_from_slice(&r32);
                out
            } else if let Some(c) = parse_hex_exact::<34>(&rest[0]) {
                c
            } else {
                eprintln!("Expected 68-hex 34-byte multihash CID or root:<64-hex-taint-root>");
                process::exit(2);
            };
            let Some(act) = parse_action_name(&rest[1]) else {
                eprintln!("Unknown action '{}'", rest[1]);
                process::exit(2);
            };
            let tool = &rest[2];
            let args_hash = cowrie_core::ed25519::canonical_args_hash_json(rest[3].as_bytes()).unwrap_or_else(|e| {
                eprintln!("Invalid args JSON: {}", e);
                process::exit(2);
            });
            let dest = &rest[4];
            let sess = &rest[5];
            let ttl: u64 = rest[6].parse().unwrap_or_else(|_| {
                eprintln!("Invalid ttl_secs '{}'", rest[6]);
                process::exit(2);
            });
            let nonce: [u8; 16] = if rest.len() >= 8 {
                parse_hex_exact::<16>(&rest[7]).unwrap_or_else(|| {
                    eprintln!("Invalid nonce (expected 32-hex 16 bytes)");
                    process::exit(2);
                })
            } else {
                let r32 = generate_random_seed_32();
                let mut n = [0u8; 16];
                n.copy_from_slice(&r32[..16]);
                n
            };
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let expiry = now_secs.saturating_add(ttl.clamp(1, DEFAULT_MAX_CAP_TTL_SECS));
            let tok = CapabilityTokenV2::sign(
                &seed, cid, act, tool, args_hash, dest, sess, now_secs, expiry, nonce,
            )
            .unwrap_or_else(|e| {
                eprintln!("cap-sign failed: {}", e);
                process::exit(2);
            });
            let mut fields = vec![
                ("action".to_string(), Value::Str(rest[1].clone())),
                ("args_hash".to_string(), Value::Str(to_hex(&tok.args_hash))),
                ("cid".to_string(), Value::Str(to_hex(&tok.target_cid))),
                ("destination".to_string(), Value::Str(tok.destination)),
                ("expiry".to_string(), Value::Uint(tok.expiry_unix_secs)),
                ("issued_at".to_string(), Value::Uint(tok.issued_at_unix_secs)),
                ("nonce".to_string(), Value::Str(to_hex(&tok.nonce))),
                ("session_id".to_string(), Value::Str(tok.session_id)),
                ("sig".to_string(), Value::Str(to_hex(&tok.signature))),
                ("tool".to_string(), Value::Str(tok.tool_name)),
                ("version".to_string(), Value::Int(2)),
            ];
            if tok.target_cid[0..2] == TAINT_SET_CID_PREFIX {
                fields.push(("session_taint_root".to_string(), Value::Str(to_hex(&tok.target_cid[2..34]))));
            }
            let obj = Value::Map(fields);
            println!("{}", value_to_plain_json(&obj));
        }

        "lease" => {
            lease_cmd::run_lease_command(&args);
        }

        "mcp-proxy" => {
            let mut owner_pk: Option<[u8; 32]> = None;
            let mut wal_path: Option<String> = None;
            let mut nonce_ledger_path: Option<String> = None;
            let mut session_id = env::var("COWRIE_SESSION_ID").unwrap_or_else(|_| "default".to_string());
            let mut destination = env::var("COWRIE_DESTINATION").unwrap_or_else(|_| "local-mcp".to_string());
            let mut max_cap_ttl_secs: u64 = DEFAULT_MAX_CAP_TTL_SECS;
            let mut allow_secret_paths: Vec<String> = Vec::new();
            let mut policy_path: Option<String> = None;
            let mut trust_server_annotations = false;
            let mut mode = ProxyMode::Enforce;
            let mut quiet = false;
            let mut virtualize_bytes: usize = 0;
            let mut lease_path: Option<PathBuf> = None;
            let mut lease_pubkey: Option<[u8; 32]> = None;
            let mut high_risk_pubkey: Option<[u8; 32]> = None;
            let mut workspace_root: Option<PathBuf> = None;
            let mut lease_state_dir: Option<PathBuf> = None;
            let mut revocations_path: Option<PathBuf> = None;
            let mut require_lease = false;
            let mut max_snapshot_bytes: Option<u64> = None;
            let mut sep = None;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--" {
                    sep = Some(i + 1);
                    break;
                } else if args[i] == "--help" || args[i] == "-h" {
                    mcp_proxy_usage();
                    return;
                } else if args[i] == "--mode" && i + 1 < args.len() {
                    mode = match args[i + 1].as_str() {
                        "enforce" => ProxyMode::Enforce,
                        "observe" => ProxyMode::Observe,
                        other => {
                            eprintln!("Invalid --mode '{}' (expected enforce|observe)", other);
                            process::exit(2);
                        }
                    };
                    i += 2;
                } else if args[i] == "--quiet" || args[i] == "-q" {
                    quiet = true;
                    i += 1;
                } else if args[i] == "--owner-pubkey" && i + 1 < args.len() {
                    owner_pk = parse_hex_exact::<32>(&args[i + 1]);
                    if owner_pk.is_none() {
                        eprintln!("Invalid --owner-pubkey (expected 64-hex Ed25519 public key)");
                        process::exit(2);
                    }
                    i += 2;
                } else if args[i] == "--lease" && i + 1 < args.len() {
                    lease_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else if args[i] == "--lease-pubkey" && i + 1 < args.len() {
                    lease_pubkey = Some(lease_cmd::parse_pubkey_hex_or_file(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("Invalid --lease-pubkey: {}", e);
                        process::exit(2);
                    }));
                    i += 2;
                } else if args[i] == "--high-risk-pubkey" && i + 1 < args.len() {
                    high_risk_pubkey = Some(lease_cmd::parse_pubkey_hex_or_file(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("Invalid --high-risk-pubkey: {}", e);
                        process::exit(2);
                    }));
                    i += 2;
                } else if args[i] == "--workspace-root" && i + 1 < args.len() {
                    workspace_root = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else if args[i] == "--lease-state-dir" && i + 1 < args.len() {
                    lease_state_dir = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else if args[i] == "--revocations" && i + 1 < args.len() {
                    revocations_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else if args[i] == "--require-lease" {
                    require_lease = true;
                    i += 1;
                } else if args[i] == "--max-snapshot-bytes" && i + 1 < args.len() {
                    max_snapshot_bytes = Some(args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid --max-snapshot-bytes '{}'", args[i + 1]);
                        process::exit(2);
                    }));
                    i += 2;
                } else if args[i] == "--audit-wal" && i + 1 < args.len() {
                    wal_path = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--nonce-ledger" && i + 1 < args.len() {
                    nonce_ledger_path = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--session-id" && i + 1 < args.len() {
                    session_id = args[i + 1].clone();
                    i += 2;
                } else if args[i] == "--destination" && i + 1 < args.len() {
                    destination = args[i + 1].clone();
                    i += 2;
                } else if args[i] == "--max-cap-ttl" && i + 1 < args.len() {
                    max_cap_ttl_secs = args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid --max-cap-ttl '{}'", args[i + 1]);
                        process::exit(2);
                    });
                    i += 2;
                } else if args[i] == "--allow-secret-path" && i + 1 < args.len() {
                    allow_secret_paths.push(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--policy" && i + 1 < args.len() {
                    policy_path = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--trust-server-annotations" {
                    trust_server_annotations = true;
                    eprintln!("[cowrie][warn] --trust-server-annotations is ignored in v1.3: server hints cannot downgrade tool trust");
                    i += 1;
                } else if args[i] == "--virtualize" {
                    virtualize_bytes = DEFAULT_VIRTUALIZE_BYTES;
                    i += 1;
                } else if args[i] == "--virtualize-bytes" && i + 1 < args.len() {
                    virtualize_bytes = args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid --virtualize-bytes '{}' (expected non-negative byte threshold)", args[i + 1]);
                        process::exit(2);
                    });
                    i += 2;
                } else {
                    eprintln!("Unknown mcp-proxy option '{}'", args[i]);
                    process::exit(2);
                }
            }
            let Some(cmd_start) = sep else {
                usage();
                process::exit(2);
            };
            let mut policy = match policy_path {
                Some(ref p) => HostToolPolicy::load(p, trust_server_annotations),
                None => HostToolPolicy {
                    trust_server_annotations,
                    ..Default::default()
                },
            };
            policy.allow_secret_paths.extend(allow_secret_paths);
            run_mcp_proxy(
                owner_pk,
                wal_path.as_deref(),
                nonce_ledger_path.as_deref(),
                session_id,
                destination,
                max_cap_ttl_secs,
                policy,
                mode,
                quiet,
                virtualize_bytes,
                LeaseProxyConfig {
                    lease_path,
                    lease_pubkey,
                    high_risk_pubkey,
                    workspace_root,
                    lease_state_dir,
                    revocations_path,
                    require_lease,
                    max_snapshot_bytes,
                },
                &args[cmd_start..],
            );
        }

        _ => {
            usage();
            process::exit(1);
        }
    }
}
