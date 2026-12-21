//! `cowrie lease` CLI subcommands: `issue`, `verify`, `revoke`, `digest`, `rollback`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use cowrie_core::canonical::{parse_plain_json_to_value, value_to_plain_json, Value};
use cowrie_core::ed25519::compute_session_taint_root;
use cowrie_lease::host::{
    pin_canonical_workspace_root, rollback_lease_to_seq, write_atomic_0600, LeaseStateStore,
    RevocationList,
};
use cowrie_lease::{
    LeasePolicy, LeaseTier, LeaseTokenV1, DEFAULT_CHECKPOINT_EVERY_S, DEFAULT_MAX_SNAPSHOT_BYTES,
    DEFAULT_T1_LEASE_TTL_SECS, DEFAULT_T2_LEASE_TTL_SECS, LEASE_FLAG_HIGH_RISK,
    LEASE_FLAG_LONG_LEASE, LEASE_FLAG_SINGLE_USE,
};
use cowrie_core::sha256::to_hex;

use crate::{generate_random_seed_32, parse_hex_exact, read_seed_from_file_or_stdin};

pub fn default_lease_state_dir(audit_wal_path: Option<&str>) -> PathBuf {
    if let Some(w) = audit_wal_path {
        return PathBuf::from(format!("{}.lease_state", w));
    }
    if let Ok(d) = env::var("COWRIE_LEASE_STATE_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(xdg) = env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("cowrie").join("leases");
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("cowrie")
                .join("leases");
        }
    }
    env::temp_dir().join(format!("cowrie-leases-{}", process::id()))
}

pub fn parse_pubkey_hex_or_file(spec: &str) -> Result<[u8; 32], String> {
    if let Some(pk) = parse_hex_exact::<32>(spec) {
        return Ok(pk);
    }
    let raw = fs::read_to_string(spec)
        .map_err(|e| format!("Failed to read pubkey '{}': {}", spec, e))?;
    parse_hex_exact::<32>(&raw)
        .ok_or_else(|| format!("Invalid Ed25519 pubkey in '{}' (expected 64-hex)", spec))
}

fn now_unix_fail_closed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(u64::MAX)
}

fn split_csv(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim())
        .filter(|x| !x.is_empty())
        .map(|x| x.to_string())
        .collect()
}

fn load_lease_policy(policy_path: &str) -> LeasePolicy {
    let raw = fs::read_to_string(policy_path).unwrap_or_else(|e| {
        eprintln!("Failed to read --policy '{}': {}", policy_path, e);
        process::exit(2);
    });
    let val = parse_plain_json_to_value(&raw).unwrap_or_else(|e| {
        eprintln!("Invalid JSON in --policy '{}': {}", policy_path, e);
        process::exit(2);
    });
    LeasePolicy::from_policy_value(&val)
        .unwrap_or_else(|e| {
            eprintln!("Invalid leases section in --policy '{}': {}", policy_path, e);
            process::exit(2);
        })
        .unwrap_or_default()
}

pub fn lease_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease issue (--seed <64-hex> | --seed-file <path|->) [--high-risk-seed <64-hex> | --high-risk-seed-file <path>] --lease-id <id> --subject <session-id> --workspace-root <dir> --tier T0|T1|T2 --actions <csv> --tools <csv> [--deny-paths <csv>] [--taint-root <64-hex>] [--max-actions <N>] [--max-bytes <N>] [--max-external-calls <N>] [--max-spend-units <N>] [--ttl <secs>] [--checkpoint-every <secs>] [--single-use | --long-lease] [--high-risk] [--nonce <32-hex>] [--policy <policy.json>] [--out <lease.json>]\n\
         \x20 cowrie lease verify <lease.json> --lease-pubkey <64-hex|path.pub> [--high-risk-pubkey <64-hex|path.pub>] [--subject <session-id>] [--workspace-root <dir>] [--revocations <path>] [--policy <policy.json>]\n\
         \x20 cowrie lease revoke --lease-id <id> [--state-dir <dir>] [--revocations <path>] [--reason <text>] [--seed-file <path>]\n\
         \x20 cowrie lease digest --lease <id> [--since <seq>] [--state-dir <dir>]\n\
         \x20 cowrie lease rollback --lease <id> --to <seq> [--state-dir <dir>] [--max-snapshot-bytes <N>]"
    );
}

fn lease_issue_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease issue (--seed <64-hex> | --seed-file <path|->) [--high-risk-seed <64-hex> | --high-risk-seed-file <path>] --lease-id <id> --subject <session-id> --workspace-root <dir> --tier T0|T1|T2 --actions <csv> --tools <csv> [--deny-paths <csv>] [--taint-root <64-hex>] [--max-actions <N>] [--max-bytes <N>] [--max-external-calls <N>] [--max-spend-units <N>] [--ttl <secs>] [--checkpoint-every <secs>] [--single-use | --long-lease] [--high-risk] [--nonce <32-hex>] [--policy <policy.json>] [--out <lease.json>]"
    );
}

fn lease_verify_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease verify <lease.json> --lease-pubkey <64-hex|path.pub> [--high-risk-pubkey <64-hex|path.pub>] [--subject <session-id>] [--workspace-root <dir>] [--revocations <path>] [--policy <policy.json>]"
    );
}

fn lease_revoke_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease revoke --lease-id <id> [--state-dir <dir>] [--revocations <path>] [--reason <text>] [--seed-file <path>]"
    );
}

fn lease_digest_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease digest --lease <id> [--since <seq>] [--state-dir <dir>]"
    );
}

fn lease_rollback_usage() {
    println!(
        "Usage:\n\
         \x20 cowrie lease rollback --lease <id> --to <seq> [--state-dir <dir>] [--max-snapshot-bytes <N>]"
    );
}

pub fn run_lease_command(args: &[String]) {
    if args.len() < 3 {
        lease_usage();
        process::exit(2);
    }
    match args[2].as_str() {
        "issue" => cmd_lease_issue(&args[3..]),
        "verify" => cmd_lease_verify(&args[3..]),
        "revoke" => cmd_lease_revoke(&args[3..]),
        "digest" => cmd_lease_digest(&args[3..]),
        "rollback" => cmd_lease_rollback(&args[3..]),
        "--help" | "-h" | "help" => lease_usage(),
        other => {
            eprintln!("Unknown `cowrie lease` subcommand '{}'", other);
            lease_usage();
            process::exit(2);
        }
    }
}

fn cmd_lease_issue(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        lease_issue_usage();
        return;
    }
    let mut seed: Option<[u8; 32]> = None;
    let mut high_risk_seed: Option<[u8; 32]> = None;
    let mut lease_id: Option<String> = None;
    let mut subject: Option<String> = None;
    let mut workspace_root: Option<String> = None;
    let mut tier: Option<LeaseTier> = None;
    let mut allowed_actions: Vec<String> = Vec::new();
    let mut allowed_tool_globs: Vec<String> = Vec::new();
    let mut denied_path_globs: Vec<String> = Vec::new();
    let mut taint_root: Option<[u8; 32]> = None;
    let mut max_actions: Option<u64> = None;
    let mut max_bytes_written: u64 = 10 * 1024 * 1024;
    let mut max_external_calls: u64 = 0;
    let mut max_spend_units: u64 = 0;
    let mut ttl_secs: Option<u64> = None;
    let mut checkpoint_every_s: Option<u64> = None;
    let mut single_use = false;
    let mut long_lease = false;
    let mut high_risk = false;
    let mut nonce: Option<[u8; 16]> = None;
    let mut policy_path: Option<String> = None;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" if i + 1 < args.len() => {
                seed = Some(parse_hex_exact::<32>(&args[i + 1]).unwrap_or_else(|| {
                    eprintln!("Invalid --seed (expected 64-hex Ed25519 seed)");
                    process::exit(2);
                }));
                i += 2;
            }
            "--seed-file" if i + 1 < args.len() => {
                seed = Some(read_seed_from_file_or_stdin(&args[i + 1]));
                i += 2;
            }
            "--high-risk-seed" if i + 1 < args.len() => {
                high_risk_seed = Some(parse_hex_exact::<32>(&args[i + 1]).unwrap_or_else(|| {
                    eprintln!("Invalid --high-risk-seed (expected 64-hex Ed25519 seed)");
                    process::exit(2);
                }));
                i += 2;
            }
            "--high-risk-seed-file" if i + 1 < args.len() => {
                high_risk_seed = Some(read_seed_from_file_or_stdin(&args[i + 1]));
                i += 2;
            }
            "--lease-id" if i + 1 < args.len() => {
                lease_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--subject" if i + 1 < args.len() => {
                subject = Some(args[i + 1].clone());
                i += 2;
            }
            "--workspace-root" if i + 1 < args.len() => {
                workspace_root = Some(args[i + 1].clone());
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = Some(LeaseTier::from_str_strict(&args[i + 1]).unwrap_or_else(|| {
                    eprintln!("Invalid --tier '{}' (expected T0|T1|T2)", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--actions" if i + 1 < args.len() => {
                allowed_actions.extend(split_csv(&args[i + 1]));
                i += 2;
            }
            "--tools" if i + 1 < args.len() => {
                allowed_tool_globs.extend(split_csv(&args[i + 1]));
                i += 2;
            }
            "--deny-paths" if i + 1 < args.len() => {
                denied_path_globs.extend(split_csv(&args[i + 1]));
                i += 2;
            }
            "--taint-root" if i + 1 < args.len() => {
                taint_root = Some(parse_hex_exact::<32>(&args[i + 1]).unwrap_or_else(|| {
                    eprintln!("Invalid --taint-root (expected 64-hex SHA-256 digest)");
                    process::exit(2);
                }));
                i += 2;
            }
            "--max-actions" if i + 1 < args.len() => {
                max_actions = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --max-actions '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--max-bytes" | "--max-bytes-written" if i + 1 < args.len() => {
                max_bytes_written = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --max-bytes '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--max-external-calls" if i + 1 < args.len() => {
                max_external_calls = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --max-external-calls '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--max-spend-units" if i + 1 < args.len() => {
                max_spend_units = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --max-spend-units '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--ttl" if i + 1 < args.len() => {
                ttl_secs = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --ttl '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--checkpoint-every" if i + 1 < args.len() => {
                checkpoint_every_s = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --checkpoint-every '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--single-use" => {
                single_use = true;
                i += 1;
            }
            "--long-lease" => {
                long_lease = true;
                i += 1;
            }
            "--high-risk" => {
                high_risk = true;
                i += 1;
            }
            "--nonce" if i + 1 < args.len() => {
                nonce = Some(parse_hex_exact::<16>(&args[i + 1]).unwrap_or_else(|| {
                    eprintln!("Invalid --nonce (expected 32-hex 16 bytes)");
                    process::exit(2);
                }));
                i += 2;
            }
            "--policy" if i + 1 < args.len() => {
                policy_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("Unknown `cowrie lease issue` option '{}'", other);
                process::exit(2);
            }
        }
    }

    let Some(seed_32) = seed else {
        eprintln!("`cowrie lease issue` requires --seed or --seed-file");
        process::exit(2);
    };
    let Some(lid) = lease_id else {
        eprintln!("`cowrie lease issue` requires --lease-id");
        process::exit(2);
    };
    let Some(subj) = subject else {
        eprintln!("`cowrie lease issue` requires --subject");
        process::exit(2);
    };
    let Some(ws_raw) = workspace_root else {
        eprintln!("`cowrie lease issue` requires --workspace-root");
        process::exit(2);
    };
    let tier = tier.unwrap_or(LeaseTier::T1);
    let policy_opt = policy_path.as_deref().map(load_lease_policy);

    let canonical_ws = fs::canonicalize(Path::new(&ws_raw))
        .ok()
        .and_then(|p| p.to_str().map(|s| s.to_string()))
        .unwrap_or(ws_raw);

    if !single_use && !long_lease {
        long_lease = true;
    }
    let mut flags = 0u32;
    if single_use {
        flags |= LEASE_FLAG_SINGLE_USE;
    }
    if long_lease {
        flags |= LEASE_FLAG_LONG_LEASE;
    }
    if high_risk {
        flags |= LEASE_FLAG_HIGH_RISK;
    }

    let max_act = max_actions.unwrap_or(if single_use { 1 } else { 50 });
    let default_ttl = match (tier, policy_opt.as_ref()) {
        (LeaseTier::T2, Some(p)) => p.default_t2_ttl_s,
        (LeaseTier::T2, None) => DEFAULT_T2_LEASE_TTL_SECS,
        (_, Some(p)) => p.default_t1_ttl_s,
        (_, None) => DEFAULT_T1_LEASE_TTL_SECS,
    };
    let ttl = ttl_secs.unwrap_or(default_ttl);
    let ckpt = checkpoint_every_s.unwrap_or_else(|| {
        if single_use {
            0
        } else {
            policy_opt
                .as_ref()
                .map(|p| p.default_checkpoint_every_s)
                .unwrap_or(DEFAULT_CHECKPOINT_EVERY_S)
        }
    });
    let taint_root_32 = taint_root.unwrap_or_else(|| compute_session_taint_root(&[]));
    let nonce_16 = nonce.unwrap_or_else(|| {
        let r32 = generate_random_seed_32();
        let mut n = [0u8; 16];
        n.copy_from_slice(&r32[..16]);
        if n == [0u8; 16] {
            n[0] = 1;
        }
        n
    });
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let expires_at = now.saturating_add(ttl);
    let hr_seed_eff = if high_risk {
        Some(high_risk_seed.as_ref().unwrap_or(&seed_32))
    } else {
        None
    };

    let tok = LeaseTokenV1::sign(
        &seed_32,
        hr_seed_eff,
        lid,
        subj,
        canonical_ws,
        tier,
        allowed_actions,
        allowed_tool_globs,
        denied_path_globs,
        taint_root_32,
        max_act,
        max_bytes_written,
        max_external_calls,
        max_spend_units,
        now,
        expires_at,
        ckpt,
        nonce_16,
        flags,
    )
    .unwrap_or_else(|d| {
        eprintln!("LEASE ISSUE FAIL: {}", d);
        process::exit(1);
    });

    if let Some(ref pol) = policy_opt {
        let pk = cowrie_core::ed25519::ed25519_public_key(&seed_32);
        let hr_pk = hr_seed_eff.map(cowrie_core::ed25519::ed25519_public_key);
        if let Err(d) = tok.verify(&pk, hr_pk.as_ref(), &tok.subject, now, Some(pol)) {
            eprintln!("LEASE ISSUE POLICY FAIL: {}", d);
            process::exit(1);
        }
    }

    let json = tok.to_json();
    if let Some(ref op) = out_path {
        write_atomic_0600(Path::new(op), format!("{}\n", json).as_bytes()).unwrap_or_else(|e| {
            eprintln!("Failed to write '{}': {}", op, e);
            process::exit(1);
        });
    } else {
        println!("{}", json);
    }
}

fn cmd_lease_verify(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        lease_verify_usage();
        return;
    }
    if args.is_empty() {
        lease_verify_usage();
        process::exit(2);
    }
    let lease_path = &args[0];
    let mut lease_pubkey: Option<[u8; 32]> = None;
    let mut high_risk_pubkey: Option<[u8; 32]> = None;
    let mut expected_subject: Option<String> = None;
    let mut expected_workspace_root: Option<String> = None;
    let mut revocations_path: Option<String> = None;
    let mut policy_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--lease-pubkey" if i + 1 < args.len() => {
                lease_pubkey = Some(parse_pubkey_hex_or_file(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    process::exit(2);
                }));
                i += 2;
            }
            "--high-risk-pubkey" if i + 1 < args.len() => {
                high_risk_pubkey = Some(parse_pubkey_hex_or_file(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    process::exit(2);
                }));
                i += 2;
            }
            "--subject" if i + 1 < args.len() => {
                expected_subject = Some(args[i + 1].clone());
                i += 2;
            }
            "--workspace-root" if i + 1 < args.len() => {
                expected_workspace_root = Some(args[i + 1].clone());
                i += 2;
            }
            "--revocations" if i + 1 < args.len() => {
                revocations_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--policy" if i + 1 < args.len() => {
                policy_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("Unknown `cowrie lease verify` option '{}'", other);
                process::exit(2);
            }
        }
    }

    let Some(pk) = lease_pubkey else {
        eprintln!("`cowrie lease verify` requires --lease-pubkey <64-hex|path.pub>");
        process::exit(2);
    };
    let raw = fs::read_to_string(lease_path).unwrap_or_else(|e| {
        eprintln!("Failed to read '{}': {}", lease_path, e);
        process::exit(1);
    });
    let tok = LeaseTokenV1::from_json(&raw).unwrap_or_else(|e| {
        eprintln!("LEASE VERIFY FAIL: invalid lease JSON ({})", e);
        process::exit(1);
    });
    let subj = expected_subject.as_deref().unwrap_or(&tok.subject);
    let pol = policy_path.as_deref().map(load_lease_policy);
    let now = now_unix_fail_closed();

    if let Err(d) = tok.verify(&pk, high_risk_pubkey.as_ref(), subj, now, pol.as_ref()) {
        eprintln!("LEASE VERIFY FAIL: {}", d);
        process::exit(1);
    }
    if let Some(ref exp_ws) = expected_workspace_root {
        let canon_exp = fs::canonicalize(Path::new(exp_ws)).unwrap_or_else(|e| {
            eprintln!("LEASE VERIFY FAIL: invalid --workspace-root '{}': {}", exp_ws, e);
            process::exit(1);
        });
        let canon_lease = pin_canonical_workspace_root(&tok.workspace_root).unwrap_or_else(|d| {
            eprintln!("LEASE VERIFY FAIL: {}", d);
            process::exit(1);
        });
        if canon_lease != canon_exp {
            eprintln!(
                "LEASE VERIFY FAIL: workspace_root '{}' != '{}'",
                canon_lease.display(),
                canon_exp.display()
            );
            process::exit(1);
        }
    }
    if let Some(ref rev_p) = revocations_path {
        let rev = RevocationList::load_file(Path::new(rev_p)).unwrap_or_else(|e| {
            eprintln!("LEASE VERIFY FAIL: corrupt revocation list '{}': {}", rev_p, e);
            process::exit(1);
        });
        if rev.is_revoked(&tok.lease_id) {
            eprintln!("LEASE VERIFY FAIL: ERR_LEASE_REVOKED ({})", tok.lease_id);
            process::exit(1);
        }
    }

    let report = Value::Map(vec![
        ("expires_at".to_string(), Value::Uint(tok.expires_at)),
        ("high_risk".to_string(), Value::Bool(tok.is_high_risk())),
        ("lease_id".to_string(), Value::Str(tok.lease_id.clone())),
        ("nonce".to_string(), Value::Str(to_hex(&tok.nonce))),
        ("ok".to_string(), Value::Bool(true)),
        ("single_use".to_string(), Value::Bool(tok.is_single_use())),
        ("subject".to_string(), Value::Str(tok.subject.clone())),
        ("tier".to_string(), Value::Str(tok.tier.as_str().to_string())),
        ("workspace_root".to_string(), Value::Str(tok.workspace_root.clone())),
    ]);
    println!("{}", value_to_plain_json(&report));
}

fn cmd_lease_revoke(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        lease_revoke_usage();
        return;
    }
    let mut lease_id: Option<String> = None;
    let mut state_dir: Option<PathBuf> = None;
    let mut revocations_path: Option<PathBuf> = None;
    let mut reason = "operator_revoked".to_string();
    let mut signer_seed: Option<[u8; 32]> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lease-id" | "--lease" if i + 1 < args.len() => {
                lease_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--state-dir" if i + 1 < args.len() => {
                state_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--revocations" if i + 1 < args.len() => {
                revocations_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--reason" if i + 1 < args.len() => {
                reason = args[i + 1].clone();
                i += 2;
            }
            "--seed-file" if i + 1 < args.len() => {
                signer_seed = Some(read_seed_from_file_or_stdin(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("Unknown `cowrie lease revoke` option '{}'", other);
                process::exit(2);
            }
        }
    }
    let Some(lid) = lease_id else {
        eprintln!("`cowrie lease revoke` requires --lease-id <id>");
        process::exit(2);
    };
    let rev_path = revocations_path.unwrap_or_else(|| {
        let sd = state_dir.unwrap_or_else(|| default_lease_state_dir(None));
        sd.join("revocations.json")
    });
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    RevocationList::revoke_in_file(&rev_path, &lid, &reason, now, signer_seed.as_ref())
        .unwrap_or_else(|e| {
            eprintln!("LEASE REVOKE FAIL: {}", e);
            process::exit(1);
        });
    let out = Value::Map(vec![
        ("lease_id".to_string(), Value::Str(lid)),
        ("reason".to_string(), Value::Str(reason)),
        ("revocations_file".to_string(), Value::Str(rev_path.to_string_lossy().to_string())),
        ("revoked".to_string(), Value::Bool(true)),
        ("revoked_at".to_string(), Value::Uint(now)),
    ]);
    println!("{}", value_to_plain_json(&out));
}

fn cmd_lease_digest(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        lease_digest_usage();
        return;
    }
    let mut lease_id: Option<String> = None;
    let mut since_seq: u64 = 0;
    let mut state_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lease" | "--lease-id" if i + 1 < args.len() => {
                lease_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--since" if i + 1 < args.len() => {
                since_seq = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --since '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--state-dir" if i + 1 < args.len() => {
                state_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("Unknown `cowrie lease digest` option '{}'", other);
                process::exit(2);
            }
        }
    }
    let Some(lid) = lease_id else {
        eprintln!("`cowrie lease digest` requires --lease <id>");
        process::exit(2);
    };
    let sd = state_dir.unwrap_or_else(|| default_lease_state_dir(None));
    let store = LeaseStateStore::open(&sd, None).unwrap_or_else(|e| {
        eprintln!("LEASE DIGEST FAIL: cannot open state dir '{}': {}", sd.display(), e);
        process::exit(1);
    });
    let state = store.load_state(&lid).unwrap_or_else(|e| {
        eprintln!("LEASE DIGEST FAIL: cannot load lease '{}': {}", lid, e);
        process::exit(1);
    });
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let digest = state.build_checkpoint_digest(since_seq, now).unwrap_or_else(|e| {
        eprintln!("LEASE DIGEST FAIL: {}", e);
        process::exit(1);
    });
    println!("{}", value_to_plain_json(&digest));
}

fn cmd_lease_rollback(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        lease_rollback_usage();
        return;
    }
    let mut lease_id: Option<String> = None;
    let mut to_seq: Option<u64> = None;
    let mut state_dir: Option<PathBuf> = None;
    let mut max_snapshot_bytes: u64 = DEFAULT_MAX_SNAPSHOT_BYTES;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lease" | "--lease-id" if i + 1 < args.len() => {
                lease_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--to" if i + 1 < args.len() => {
                to_seq = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --to '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--state-dir" if i + 1 < args.len() => {
                state_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-snapshot-bytes" if i + 1 < args.len() => {
                max_snapshot_bytes = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --max-snapshot-bytes '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            other => {
                eprintln!("Unknown `cowrie lease rollback` option '{}'", other);
                process::exit(2);
            }
        }
    }
    let Some(lid) = lease_id else {
        eprintln!("`cowrie lease rollback` requires --lease <id>");
        process::exit(2);
    };
    let Some(seq) = to_seq else {
        eprintln!("`cowrie lease rollback` requires --to <seq>");
        process::exit(2);
    };
    let sd = state_dir.unwrap_or_else(|| default_lease_state_dir(None));
    let store = LeaseStateStore::open(&sd, None).unwrap_or_else(|e| {
        eprintln!("LEASE ROLLBACK FAIL: cannot open state dir '{}': {}", sd.display(), e);
        process::exit(1);
    });
    let report = rollback_lease_to_seq(&store, &lid, seq, max_snapshot_bytes).unwrap_or_else(|d| {
        eprintln!("LEASE ROLLBACK FAIL: {}", d);
        process::exit(1);
    });
    println!("{}", report.to_json());
}
