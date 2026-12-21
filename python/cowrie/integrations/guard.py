"""Shared zero-dependency Cowrie tool virtualization, R2-Compact lens, and causal taint guard.

Backs the LangGraph, PydanticAI, and OpenAI Agents SDK connectors with exact
parity to `cowrie mcp-proxy`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import fnmatch
import functools
import inspect
import json
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Iterable, Optional, Sequence

import cowrie

# B2-b virtualization is OFF by default; opt-in >= 65536 for large logs / Minsky Spill Arena.
DEFAULT_VIRTUALIZE_BYTES = 0
OPT_IN_VIRTUALIZE_BYTES = 65_536
MAX_VIRTUAL_ENTRIES = 512

LOCAL_READONLY_TOOLS = frozenset(
    {
        "read_file", "get_file", "list_dir", "list_directory", "list_files", "ls",
        "stat", "grep", "rg", "search_files", "find_files", "inspect", "status",
        "get_status", "ping", "echo", "add", "get_time", "health", "help",
        "describe", "version", "list_tables", "query_readonly",
    }
)

_RESERVED_SENTINELS = frozenset({"$bytes", "$tensor", "$float", "$map"})

_RE_SHELL = re.compile(r"(shell|bash|exec|command|eval|spawn|terminal)")
_RE_CRED = re.compile(r"(cred|secret|token|passwd|apikey|api_key)")
_RE_WRITE = re.compile(r"(write|delete|remove|edit|patch|chmod|create_file|mkdir)")
_RE_NET = re.compile(r"(post|send|upload|exfil|webhook|http|fetch|url|curl|web|browser|scrape|email|mail|slack)")
_RE_PUBLISH = re.compile(r"(publish|deploy|release)")
_RE_PAYMENT = re.compile(r"(payment|charge|transfer|invoice|billing|refund|stripe)")
_RE_UNTRUSTED = re.compile(
    r"(web|fetch|http|url|browser|scrape|search|email|mail|slack|issue|ticket|external|curl|github|jira|rss)"
)
_PATH_ARG_KEYS = frozenset({
    "path", "file_path", "filepath", "file", "target", "target_path",
    "dest", "destination", "destination_path", "source", "source_path",
    "from", "to", "old_path", "new_path", "output_path", "out",
    "filename", "dir", "directory", "paths", "files",
})
_CONTENT_ARG_KEYS = frozenset({
    "content", "contents", "data", "text", "body", "new_str",
    "newtext", "new_text", "replacement", "patch", "diff", "bytes", "value",
})


class CowrieTaintBlockedError(PermissionError):
    """Raised when a tainted/policy-denied agent context attempts an unauthorized tool call."""

    def __init__(self, tool_name: str, action: str, tainted_cids: list[str], reason: str = "ERR_TAINTED_EXECUTION_BLOCKED"):
        self.tool_name = tool_name
        self.action = action
        self.tainted_cids = list(tainted_cids)
        self.reason = reason
        super().__init__(
            f"{reason}: tool={tool_name!r} action={action!r} "
            f"tainted_cids={self.tainted_cids[:3]}"
        )


@dataclass(frozen=True)
class TaintBlockContext:
    """Context passed to `on_taint_block` HITL approval callbacks before a tainted privileged call."""

    tool_name: str
    action: str
    tainted_cids: list[str]
    now_unix: int
    args_hash_hex: str = ""
    destination: str = "local-tools"
    session_id: str = "default"
    session_taint_root_hex: str = ""


def make_ed25519_hitl_callback(
    seed_32: bytes,
    approver_fn: Callable[[TaintBlockContext], Any],
    *,
    ttl_secs: int = 300,
) -> Callable[[TaintBlockContext], Any]:
    """Build an `on_taint_block` callback that asks `approver_fn(ctx)` and signs Capability V2 tokens.

    Supports both sync and `async def` `approver_fn` returning bool (or `{"approved": True}`).
    For multi-CID tainted sessions, mints ONE V2 token bound to the exact `session_taint_root_cid`.
    Every returned V2 token is strictly verified by `CowrieToolGuard` against `owner_pubkey` and consumed once.
    """
    if not isinstance(seed_32, (bytes, bytearray)) or len(seed_32) != 32:
        raise ValueError("seed_32 must be exactly 32 bytes")
    seed_bytes = bytes(seed_32)

    def _mint(ctx: TaintBlockContext, decision: Any) -> Optional[list[dict[str, Any]]]:
        approved = decision.get("approved") is True if isinstance(decision, dict) else bool(decision)
        if not approved:
            return None
        ttl = max(1, min(int(ttl_secs), cowrie.DEFAULT_MAX_CAP_TTL_SECS))
        expiry = ctx.now_unix + ttl
        args_h = bytes.fromhex(ctx.args_hash_hex) if len(ctx.args_hash_hex) == 64 else cowrie.canonical_args_hash({})
        if len(ctx.tainted_cids) > 1:
            target_cid = cowrie.session_taint_root_cid(ctx.tainted_cids)
            return [
                cowrie.sign_capability_v2(
                    seed_bytes,
                    target_cid,
                    ctx.action,
                    ctx.tool_name,
                    args_h,
                    ctx.destination,
                    ctx.session_id,
                    ctx.now_unix,
                    expiry,
                )
            ]
        tokens: list[dict[str, Any]] = []
        for cid_hex in ctx.tainted_cids:
            tok = cowrie.sign_capability_v2(
                seed_bytes,
                bytes.fromhex(cid_hex),
                ctx.action,
                ctx.tool_name,
                args_h,
                ctx.destination,
                ctx.session_id,
                ctx.now_unix,
                expiry,
            )
            tokens.append(tok)
        return tokens

    if inspect.iscoroutinefunction(approver_fn):
        async def _async_cb(ctx: TaintBlockContext) -> Optional[list[dict[str, Any]]]:
            decision = await approver_fn(ctx)
            return _mint(ctx, decision)

        return _async_cb

    def _sync_cb(ctx: TaintBlockContext) -> Optional[list[dict[str, Any]]]:
        decision = approver_fn(ctx)
        return _mint(ctx, decision)

    return _sync_cb


@dataclass(frozen=True)
class SealedToolOutput:
    """Canonical Cowrie-sealed tool result with deterministic handle, CID, metadata, and bounded prompt rendering."""

    tool_name: str
    frame: bytes
    cid_hex: str
    handle: str
    authority: int
    tainted: bool
    virtualized: bool
    raw_bytes: int
    rendered_text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class _VirtualEntry:
    cid: bytes
    cid_hex: str
    frame: bytes
    authority: int


class CowrieToolGuard:
    """Thread-safe tool output virtualizer, R2-Compact projector, secret-path blocker, and Capability V2 taint gate."""

    def __init__(
        self,
        *,
        virtualize_bytes: int = DEFAULT_VIRTUALIZE_BYTES,
        compact_r2: bool = True,
        mode: str = "enforce",
        on_taint_block: Optional[Callable[[TaintBlockContext], Any]] = None,
        owner_pubkey_hex: Optional[str] = None,
        audit_wal_path: Optional[str] = None,
        nonce_ledger_path: Optional[str] = None,
        session_id: str = "default",
        destination: str = "local-tools",
        max_cap_ttl_secs: int = cowrie.DEFAULT_MAX_CAP_TTL_SECS,
        allow_readonly: Iterable[str] = (),
        trusted_sources: Iterable[str] = (),
        untrusted_sources: Iterable[str] = (),
        allow_secret_paths: Iterable[str] = (),
        privileged_overrides: Optional[dict[str, str]] = None,
        max_virtual_entries: int = MAX_VIRTUAL_ENTRIES,
        atlas_max_chars: int = 1800,
        lease: Optional[dict[str, Any]] = None,
        lease_pubkey_hex: Optional[str] = None,
        high_risk_pubkey_hex: Optional[str] = None,
        require_lease: bool = False,
        revoked_lease_ids: Iterable[str] = (),
        now_unix: Optional[int] = None,
    ):
        if mode not in ("enforce", "observe"):
            raise ValueError(f"mode must be 'enforce' or 'observe', got {mode!r}")
        self.virtualize_bytes = max(0, int(virtualize_bytes))
        self.compact_r2 = bool(compact_r2)
        self.mode = mode
        self.on_taint_block = on_taint_block
        self.atlas_max_chars = int(atlas_max_chars)
        self.max_virtual_entries = max(1, int(max_virtual_entries))
        self.session_id = str(session_id or "default")
        self.destination = str(destination or "local-tools")
        self.max_cap_ttl_secs = int(max_cap_ttl_secs)

        pk_hex = owner_pubkey_hex or os.environ.get("COWRIE_OWNER_PUBKEY", "")
        self.owner_pubkey: Optional[bytes] = bytes.fromhex(pk_hex) if len(pk_hex) == 64 else None
        lpk_hex = lease_pubkey_hex or os.environ.get("COWRIE_LEASE_PUBKEY", "")
        self.lease_pubkey: Optional[bytes] = bytes.fromhex(lpk_hex) if len(lpk_hex) == 64 else None
        hrpk_hex = high_risk_pubkey_hex or ""
        self.high_risk_pubkey: Optional[bytes] = bytes.fromhex(hrpk_hex) if len(hrpk_hex) == 64 else None
        self.lease_mode_enabled: bool = bool(require_lease or lease is not None or lease_pubkey_hex is not None)
        self._revoked_lease_ids: set[str] = {str(x) for x in revoked_lease_ids}
        self._active_lease: Optional[dict[str, Any]] = None
        self._lease_state: Optional[dict[str, Any]] = None
        self._lease_startup_error: Optional[str] = None

        self.allow_readonly: set[str] = set(allow_readonly)
        self.trusted_sources: set[str] = set(trusted_sources)
        self.untrusted_sources: set[str] = set(untrusted_sources)
        self.allow_secret_paths: list[str] = [str(p) for p in allow_secret_paths]
        self.privileged_overrides: dict[str, str] = dict(privileged_overrides or {})

        self._lock = threading.RLock()
        self._tainted_cids: dict[str, bytes] = {}
        self._virtual_store: dict[str, _VirtualEntry] = {}
        self._virtual_order: deque[str] = deque()
        self.refusals: list[dict[str, Any]] = []
        self._wal: Optional[cowrie.Wal] = (
            cowrie.Wal(audit_wal_path, recover_torn_tail=True) if audit_wal_path else None
        )
        self._wal_failed: bool = False
        derived_nonce_path = nonce_ledger_path or (f"{audit_wal_path}.nonces" if audit_wal_path else None)
        self._nonce_ledger = cowrie.DurableNonceLedger(derived_nonce_path)
        self._stats = {
            "calls": 0,
            "virtualized": 0,
            "blocked": 0,
            "would_block": 0,
            "hitl_approved": 0,
            "bytes_in": 0,
            "bytes_out": 0,
        }
        if lease is not None:
            try:
                self.renew_lease(lease, now_unix=now_unix)
            except CowrieTaintBlockedError as exc:
                self._lease_startup_error = exc.reason

    def close(self) -> None:
        with self._lock:
            if self._wal is not None:
                self._wal.close()
                self._wal = None
            if self._nonce_ledger is not None:
                self._nonce_ledger.close()

    def _log_refusal(self, reason: str, tool_name: str, detail: str) -> None:
        ev = {
            "ts": int(time.time()),
            "session_id": self.session_id,
            "reason": reason,
            "tool": tool_name,
            "detail": detail,
        }
        with self._lock:
            self.refusals.append(ev)
            if self._wal is not None:
                try:
                    fr = cowrie.encode_json({"event": "refusal", **ev}, authority=cowrie.AUTH_SYS_POLICY)
                    self._wal.append_frame(fr, fsync=True)
                except Exception as exc:
                    self._wal_failed = True
                    sys.stderr.write(f"[cowrie][wal_error] refusal WAL append failed: {exc}\n")
        sys.stderr.write(
            f"[cowrie][refuse] ts={ev['ts']} session={self.session_id} reason={reason} tool={tool_name} detail={detail}\n"
        )

    def __enter__(self) -> "CowrieToolGuard":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def is_tainted(self) -> bool:
        with self._lock:
            return bool(self._tainted_cids)

    @property
    def tainted_cids(self) -> list[str]:
        with self._lock:
            return list(self._tainted_cids.keys())

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def reset_taint(self) -> None:
        """Clear session taint state (e.g., when starting an independent user turn/thread)."""
        with self._lock:
            self._tainted_cids.clear()

    def classify_tool(self, tool_name: str) -> str:
        if tool_name in self.privileged_overrides:
            return self.privileged_overrides[tool_name]
        # Synthetic `cowrie_get` is read-only ONLY when virtualization is enabled (otherwise default-deny).
        if tool_name == "cowrie_get" and self.virtualize_bytes > 0:
            return "read_only"
        lower = tool_name.lower()
        if _RE_SHELL.search(lower):
            return "shell_exec"
        if _RE_CRED.search(lower):
            return "cred_read"
        if _RE_WRITE.search(lower):
            return "fs_write"
        if _RE_NET.search(lower):
            return "net_exfil"
        if tool_name in self.allow_readonly or lower in LOCAL_READONLY_TOOLS:
            return "read_only"
        # Default-deny: unknown tools require explicit allow_readonly, clean lineage, or Capability V2 token.
        return "shell_exec"

    def is_untrusted_source(self, tool_name: str) -> bool:
        if tool_name in self.untrusted_sources:
            return True
        lower = tool_name.lower()
        if _RE_UNTRUSTED.search(lower):
            return True
        # Strict default-untrusted allowlist (closes unknown-tool misses like `get_ticket`)
        return not (
            tool_name in self.trusted_sources
            or tool_name in self.allow_readonly
            or lower in LOCAL_READONLY_TOOLS
        )

    def _canonical_call_args_hash(self, tool_args: Any) -> bytes:
        # Do not escape reserved `$`-keys when hashing args so hashes match Rust `canonical_args_hash_value`.
        safe_args = self._to_cowrie_safe({} if tool_args is None else tool_args, escape_sentinels=False)
        return cowrie.canonical_args_hash(safe_args)

    def _verify_all_tokens(
        self,
        tainted_items: list[tuple[str, bytes]],
        tool_name: str,
        resolved_action: str,
        args_hash: bytes,
        tokens: Sequence[dict[str, Any]],
        now: int,
        *,
        destination: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        if self.owner_pubkey is None:
            return False
        eff_dest = destination or self.destination
        eff_sess = session_id or self.session_id
        to_consume: list[tuple[bytes, int]] = []
        batch_nonces: set[bytes] = set()
        with self._lock:
            # Fast-path O(1): single V2 capability token bound to exact session taint root snapshot
            if tainted_items:
                root_cid_bytes = cowrie.session_taint_root_cid([b for _, b in tainted_items])
                root_cid_hex = root_cid_bytes.hex()
                root_hex_32 = root_cid_bytes[2:].hex()
                for tok in tokens:
                    if not isinstance(tok, dict) or tok.get("version") != 2:
                        continue
                    t_cid = str(tok.get("cid", "")).lower()
                    t_root = str(tok.get("session_taint_root", "")).lower()
                    if t_root:
                        if t_root != root_hex_32 or (t_cid and t_cid != root_cid_hex):
                            continue
                    elif t_cid != root_cid_hex:
                        continue
                    try:
                        nonce_b = bytes.fromhex(str(tok.get("nonce", "")))
                        expiry = int(tok.get("expiry", 0))
                    except (ValueError, TypeError):
                        continue
                    if len(nonce_b) != 16:
                        continue
                    if self._nonce_ledger.path is None and self._nonce_ledger.contains(nonce_b):
                        continue
                    if cowrie.verify_capability_v2(
                        self.owner_pubkey,
                        tok,
                        expected_target_cid_34=root_cid_bytes,
                        expected_action=resolved_action,
                        expected_tool_name=tool_name,
                        expected_args=args_hash,
                        expected_destination=eff_dest,
                        expected_session_id=eff_sess,
                        now_unix=now,
                        max_ttl_secs=self.max_cap_ttl_secs,
                    ):
                        if self._nonce_ledger.try_consume(nonce_b, expiry, now):
                            return True
                        continue

            for cid_hex, cid_bytes in tainted_items:
                matched_pair: Optional[tuple[bytes, int]] = None
                for tok in tokens:
                    if not isinstance(tok, dict) or tok.get("version") != 2:
                        continue
                    if str(tok.get("cid", "")).lower() != cid_hex:
                        continue
                    try:
                        nonce_b = bytes.fromhex(str(tok.get("nonce", "")))
                        expiry = int(tok.get("expiry", 0))
                    except (ValueError, TypeError):
                        continue
                    if len(nonce_b) != 16:
                        continue
                    if nonce_b in batch_nonces or (
                        self._nonce_ledger.path is None and self._nonce_ledger.contains(nonce_b)
                    ):
                        continue
                    if cowrie.verify_capability_v2(
                        self.owner_pubkey,
                        tok,
                        expected_target_cid_34=cid_bytes,
                        expected_action=resolved_action,
                        expected_tool_name=tool_name,
                        expected_args=args_hash,
                        expected_destination=eff_dest,
                        expected_session_id=eff_sess,
                        now_unix=now,
                        max_ttl_secs=self.max_cap_ttl_secs,
                    ):
                        matched_pair = (nonce_b, expiry)
                        break
                if matched_pair is None:
                    return False
                batch_nonces.add(matched_pair[0])
                to_consume.append(matched_pair)
            for nonce_b, exp in to_consume:
                if not self._nonce_ledger.try_consume(nonce_b, exp, now):
                    return False
        return True

    def revoke_lease(self, lease_id: str) -> None:
        """Immediately revoke a lease ID locally in this guard."""
        with self._lock:
            self._revoked_lease_ids.add(str(lease_id))
            if self._lease_state is not None and self._lease_state["lease_id"] == str(lease_id):
                self._lease_state["revoked"] = True

    def renew_lease(self, lease: dict[str, Any], *, now_unix: Optional[int] = None) -> None:
        """Verify and activate a signed `COWRIE_LEASE_V1` dict via audited Rust `libcowrie_core`."""
        now = int(time.time()) if now_unix is None else int(now_unix)
        if self.lease_pubkey is None:
            raise CowrieTaintBlockedError("lease", "renew", ["missing_lease_pubkey"], reason="ERR_LEASE_NO_PUBKEY")
        if not isinstance(lease, dict):
            raise CowrieTaintBlockedError("lease", "renew", ["invalid_lease"], reason="ERR_LEASE_INVALID")
        lid = str(lease.get("lease_id", ""))
        with self._lock:
            if lid in self._revoked_lease_ids:
                raise CowrieTaintBlockedError("lease", "renew", [lid], reason="ERR_LEASE_REVOKED")
            if not cowrie.verify_lease_v1(
                self.lease_pubkey,
                lease,
                expected_subject=self.session_id,
                now_unix=now,
                high_risk_pubkey_32=self.high_risk_pubkey,
            ):
                raise CowrieTaintBlockedError("lease", "renew", [lid], reason="ERR_LEASE_INVALID")
            nonce_b = bytes.fromhex(str(lease.get("nonce", "")))
            if len(nonce_b) != 16:
                raise CowrieTaintBlockedError("lease", "renew", [lid], reason="ERR_LEASE_REPLAYED")
            if lease.get("tier") == "T2" and self._tainted_cids:
                cur_root = cowrie.session_taint_root(list(self._tainted_cids.values())).hex()
                if str(lease.get("taint_root_at_issue", "")).lower() != cur_root:
                    raise CowrieTaintBlockedError("lease", "renew", [lid], reason="ERR_LEASE_TAINT_MISMATCH")
            if not self._nonce_ledger.try_consume(nonce_b, int(lease.get("expires_at", now)), now):
                raise CowrieTaintBlockedError("lease", "renew", [lid], reason="ERR_LEASE_REPLAYED")
            self._active_lease = dict(lease)
            self._lease_startup_error = None
            self._lease_state = {
                "lease_id": lid,
                "tier": str(lease.get("tier", "T0")),
                "workspace_root": str(lease.get("workspace_root", "")),
                "flags": list(lease.get("flags", [])),
                "max_actions": int(lease.get("max_actions", 0)),
                "max_bytes_written": int(lease.get("max_bytes_written", 0)),
                "max_external_calls": int(lease.get("max_external_calls", 0)),
                "max_spend_units": int(lease.get("max_spend_units", 0)),
                "actions_used": 0,
                "bytes_written": 0,
                "external_calls_used": 0,
                "spend_units_used": 0,
                "tainted_reads_since_issue": 0,
                "burned": False,
                "revoked": False,
                "next_seq": 1,
                "files_changed": [],
                "external_calls": [],
                "flagged_actions": [],
                "tainted_reads": [],
            }

    def lease_digest(self, *, since_seq: int = 0) -> dict[str, Any]:
        """Return a compact human checkpoint digest for the active lease."""
        with self._lock:
            st = self._lease_state
            lease = self._active_lease
            if st is None or lease is None:
                raise RuntimeError("No active lease in CowrieToolGuard")
            files = [f for f in st["files_changed"] if f["seq"] > since_seq]
            exts = [e for e in st["external_calls"] if e["seq"] > since_seq]
            flagged = [fl for fl in st["flagged_actions"] if (since_seq == 0 or fl["after_seq"] >= since_seq)]
            t_reads = sum(1 for tr in st["tainted_reads"] if (since_seq == 0 or tr["after_seq"] >= since_seq))
            cur_root = (
                cowrie.session_taint_root(list(self._tainted_cids.values())).hex()
                if self._tainted_cids
                else str(lease.get("taint_root_at_issue", ""))
            )
            body = {
                "version": "COWRIE_LEASE_DIGEST_V1",
                "lease_id": st["lease_id"],
                "subject": self.session_id,
                "workspace_root": st["workspace_root"],
                "tier": st["tier"],
                "since_seq": int(since_seq),
                "through_seq": max(int(since_seq), st["next_seq"] - 1),
                "taint_root_at_issue": str(lease.get("taint_root_at_issue", "")),
                "current_taint_root": cur_root,
                "files_changed": files,
                "external_calls": exts,
                "tainted_reads_since_checkpoint": t_reads,
                "tainted_reads_total": st["tainted_reads_since_issue"],
                "actions_remaining": max(0, st["max_actions"] - st["actions_used"]),
                "budget_burn": {
                    "actions_used": st["actions_used"],
                    "max_actions": st["max_actions"],
                    "bytes_written": st["bytes_written"],
                    "max_bytes_written": st["max_bytes_written"],
                    "external_calls_used": st["external_calls_used"],
                    "max_external_calls": st["max_external_calls"],
                    "spend_units_used": st["spend_units_used"],
                    "max_spend_units": st["max_spend_units"],
                },
                "flagged_actions": flagged,
            }
            fr = cowrie.encode_json(body, authority=cowrie.AUTH_SYS_POLICY, epistemic=cowrie.EPI_OBSERVED)
            body["digest_cid"] = cowrie.verify_frame(fr)["cid"].hex()
            return body

    @staticmethod
    def _extract_lease_paths_and_bytes(tool_args: Any) -> tuple[list[str], int, int]:
        paths: list[str] = []
        est_bytes = 0
        spend_units = 0

        def _walk(obj: Any, depth: int = 0) -> None:
            nonlocal est_bytes, spend_units
            if depth > 16:
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    ks = str(k)
                    if ks.startswith("_cowrie_"):
                        continue
                    kl = ks.lower()
                    if kl in _PATH_ARG_KEYS:
                        if isinstance(v, str):
                            paths.append(v)
                        elif isinstance(v, list):
                            paths.extend(str(x) for x in v if isinstance(x, str))
                    elif kl in _CONTENT_ARG_KEYS:
                        if isinstance(v, str):
                            est_bytes += len(v.encode("utf-8"))
                        elif isinstance(v, (bytes, bytearray)):
                            est_bytes += len(v)
                    elif kl in ("spend_units", "cost_units", "amount_cents") and isinstance(v, int) and v >= 0:
                        spend_units = max(spend_units, v)
                    elif kl in ("edits", "changes", "operations", "entries"):
                        _walk(v, depth + 1)
            elif isinstance(obj, list):
                for it in obj:
                    _walk(it, depth + 1)

        _walk(tool_args)
        dedup = list(dict.fromkeys(paths))
        return dedup, est_bytes, spend_units

    def _check_lease_before_call(
        self,
        tool_name: str,
        resolved_action: str,
        tool_args: Any,
        now: int,
    ) -> None:
        """Enforce tiered autonomy lease rules for non-T0 calls when lease mode is enabled."""
        def _deny(code: str, detail: str) -> None:
            self._log_refusal(code.lower(), tool_name, detail)
            with self._lock:
                if self._lease_state is not None:
                    self._lease_state["flagged_actions"].append({
                        "after_seq": max(0, self._lease_state["next_seq"] - 1),
                        "ts": now,
                        "tool": tool_name,
                        "action": resolved_action,
                        "reason": code.lower(),
                        "detail": detail,
                    })
            if self.mode == "observe":
                with self._lock:
                    self._stats["would_block"] += 1
                return
            with self._lock:
                self._stats["blocked"] += 1
            raise CowrieTaintBlockedError(tool_name, resolved_action, [detail], reason=code)

        with self._lock:
            lease = self._active_lease
            st = self._lease_state
            startup_err = self._lease_startup_error
        if lease is None or st is None:
            _deny(startup_err or "ERR_LEASE_REQUIRED", "no_active_lease")
            return
        lid = st["lease_id"]
        with self._lock:
            if lid in self._revoked_lease_ids or st["revoked"]:
                st["revoked"] = True
                _deny("ERR_LEASE_REVOKED", lid)
                return
            if now > int(lease["expires_at"]):
                _deny("ERR_LEASE_EXPIRED", lid)
                return
            if st["burned"]:
                _deny("ERR_LEASE_BURNED", lid)
                return

        lower = tool_name.lower()
        eff_action = resolved_action
        if tool_name not in self.privileged_overrides:
            if _RE_PUBLISH.search(lower):
                eff_action = "publish"
            elif _RE_PAYMENT.search(lower):
                eff_action = "payment"
        is_external = eff_action in ("net_exfil", "publish", "payment")
        base_tier = 1 if eff_action in ("fs_write", "fs_delete") else 2
        eff_tier = base_tier

        paths, est_bytes, spend_units = self._extract_lease_paths_and_bytes(tool_args)
        if eff_action == "payment" and spend_units == 0:
            spend_units = 1
        checked_rels: list[str] = []

        if eff_action in ("fs_write", "fs_delete"):
            if not paths:
                _deny("ERR_LEASE_PATH_ESCAPE", "missing_target_path")
                return
            for rp in paths:
                res = cowrie.check_lease_path(
                    st["workspace_root"], rp, lease.get("denied_path_globs", ())
                )
                if not res.get("allowed_t1"):
                    if res.get("t2_surface"):
                        eff_tier = 2
                        if lease.get("tier") != "T2":
                            _deny("ERR_LEASE_T2_SURFACE", str(res["t2_surface"]))
                            return
                    else:
                        _deny(str(res.get("code", "ERR_LEASE_PATH_ESCAPE")), str(res.get("detail", rp)))
                        return
                checked_rels.append(str(res.get("canonical_rel", rp)))

        lease_tier_num = {"T0": 0, "T1": 1, "T2": 2}.get(str(lease.get("tier")), 0)
        if eff_tier > lease_tier_num:
            _deny("ERR_LEASE_TIER_DENIED", f"{eff_action}:T{eff_tier}>T{lease_tier_num}")
            return
        if eff_tier == 2:
            if "high_risk" not in lease.get("flags", []):
                _deny("ERR_LEASE_HIGH_RISK_REQUIRED", "t2_without_high_risk")
                return
            with self._lock:
                cur_taint_mismatch = bool(self._tainted_cids) and (
                    cowrie.session_taint_root(list(self._tainted_cids.values())).hex()
                    != str(lease.get("taint_root_at_issue", "")).lower()
                )
                if st["tainted_reads_since_issue"] > 0 or cur_taint_mismatch:
                    _deny("ERR_LEASE_TAINT_MISMATCH", "t2_requires_fresh_approval_after_taint")
                    return
        if eff_action not in lease.get("allowed_actions", []):
            _deny("ERR_LEASE_SCOPE_DENIED", f"action_not_allowed:{eff_action}")
            return
        if not any(fnmatch.fnmatchcase(tool_name, g) for g in lease.get("allowed_tool_globs", [])):
            _deny("ERR_LEASE_SCOPE_DENIED", f"tool_not_allowed:{tool_name}")
            return

        with self._lock:
            if st["actions_used"] + 1 > st["max_actions"]:
                _deny("ERR_LEASE_BUDGET_EXHAUSTED", "actions")
                return
            if est_bytes > 0 and st["bytes_written"] + est_bytes > st["max_bytes_written"]:
                _deny("ERR_LEASE_BUDGET_EXHAUSTED", "bytes")
                return
            if is_external and st["external_calls_used"] + 1 > st["max_external_calls"]:
                _deny("ERR_LEASE_BUDGET_EXHAUSTED", "external_calls")
                return
            if spend_units > 0 and st["spend_units_used"] + spend_units > st["max_spend_units"]:
                _deny("ERR_LEASE_BUDGET_EXHAUSTED", "spend_units")
                return

            seq = st["next_seq"]
            st["next_seq"] = seq + 1
            st["actions_used"] += 1
            st["bytes_written"] += est_bytes
            if is_external:
                st["external_calls_used"] += 1
                st["external_calls"].append({"seq": seq, "tool": tool_name, "action": eff_action, "tier": f"T{eff_tier}"})
            st["spend_units_used"] += spend_units
            if "single_use" in st["flags"]:
                st["burned"] = True
            for rel in checked_rels:
                st["files_changed"].append({"seq": seq, "path": rel, "bytes": est_bytes, "reversible": eff_tier == 1})
            if self._wal is not None:
                try:
                    fr = cowrie.encode_json(
                        {
                            "event": "lease_action",
                            "lease_id": lid,
                            "seq": seq,
                            "tool": tool_name,
                            "action": eff_action,
                            "tier": f"T{eff_tier}",
                            "bytes": est_bytes,
                            "ts": now,
                        },
                        authority=cowrie.AUTH_SYS_POLICY,
                    )
                    self._wal.append_frame(fr, fsync=True)
                except Exception as exc:
                    self._wal_failed = True
                    sys.stderr.write(f"[cowrie][wal_error] lease_action WAL append failed: {exc}\n")
                    raise CowrieTaintBlockedError(
                        tool_name, eff_action, ["wal_failed"], reason="ERR_AUDIT_WAL_FAILED"
                    ) from exc

    def _check_secret_and_parents(self, tool_name: str, resolved_action: str, tool_args: Any) -> None:
        if isinstance(tool_args, dict) and "_cowrie_parents" in tool_args:
            self._log_refusal("inband_parents_disabled", tool_name, "_cowrie_parents")
            if self.mode == "enforce":
                with self._lock:
                    self._stats["blocked"] += 1
                raise CowrieTaintBlockedError(tool_name, resolved_action, ["inband_parents_disabled"])
        if tool_args is not None:
            sec = cowrie.find_secret_path(tool_args, self.allow_secret_paths, skip_top_control_keys=False)
            if sec is not None:
                self._log_refusal("secret_path_blocked", tool_name, sec)
                if self.mode == "enforce":
                    with self._lock:
                        self._stats["blocked"] += 1
                    raise CowrieTaintBlockedError(tool_name, resolved_action, [sec], reason="ERR_SECRET_PATH_BLOCKED")

    def check_before_call(
        self,
        tool_name: str,
        *,
        action: Optional[str] = None,
        tool_args: Any = None,
        declassify_tokens: Optional[Sequence[dict[str, Any]]] = None,
        now_unix: Optional[int] = None,
        destination: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Verify secret-path rules and causal taint + Capability V2 policy before invoking `tool_name`."""
        resolved_action = action or self.classify_tool(tool_name)
        self._check_secret_and_parents(tool_name, resolved_action, tool_args)
        if resolved_action == "read_only":
            return resolved_action
        with self._lock:
            wal_broken = self._wal_failed
        if wal_broken:
            self._log_refusal("audit_wal_failed", tool_name, "wal_failed")
            with self._lock:
                self._stats["blocked"] += 1
            raise CowrieTaintBlockedError(tool_name, resolved_action, ["wal_failed"], reason="ERR_AUDIT_WAL_FAILED")

        now = int(time.time()) if now_unix is None else int(now_unix)
        if self.lease_mode_enabled:
            self._check_lease_before_call(tool_name, resolved_action, tool_args, now)
            return resolved_action

        with self._lock:
            tainted_items = list(self._tainted_cids.items())
        if not tainted_items:
            return resolved_action

        args_hash = self._canonical_call_args_hash(tool_args)
        tok_list = list(declassify_tokens or [])
        if self._verify_all_tokens(
            tainted_items, tool_name, resolved_action, args_hash, tok_list, now,
            destination=destination, session_id=session_id,
        ):
            return resolved_action

        if self.mode == "observe":
            with self._lock:
                self._stats["would_block"] += 1
            return resolved_action

        if self.on_taint_block is not None:
            ctx = TaintBlockContext(
                tool_name=tool_name,
                action=resolved_action,
                tainted_cids=[c for c, _ in tainted_items],
                now_unix=now,
                args_hash_hex=args_hash.hex(),
                destination=destination or self.destination,
                session_id=session_id or self.session_id,
                session_taint_root_hex=cowrie.session_taint_root([b for _, b in tainted_items]).hex(),
            )
            cb_res = self.on_taint_block(ctx)
            if inspect.isawaitable(cb_res):
                raise RuntimeError(
                    "Async `on_taint_block` callback used inside sync tool call; use `async def` tool or sync callback"
                )
            if isinstance(cb_res, (list, tuple)) and self._verify_all_tokens(
                tainted_items, tool_name, resolved_action, args_hash, cb_res, now,
                destination=destination, session_id=session_id,
            ):
                with self._lock:
                    self._stats["hitl_approved"] += 1
                return resolved_action

        saw_v1 = any(isinstance(t, dict) and t.get("version") != 2 for t in tok_list)
        self._log_refusal(
            "v1_downgrade_rejected" if saw_v1 else "tainted_execution_blocked",
            tool_name,
            tainted_items[0][0],
        )
        with self._lock:
            self._stats["blocked"] += 1
        raise CowrieTaintBlockedError(tool_name, resolved_action, [c for c, _ in tainted_items])

    async def acheck_before_call(
        self,
        tool_name: str,
        *,
        action: Optional[str] = None,
        tool_args: Any = None,
        declassify_tokens: Optional[Sequence[dict[str, Any]]] = None,
        now_unix: Optional[int] = None,
        destination: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Async counterpart to `check_before_call`, supporting `async def` `on_taint_block` HITL callbacks."""
        resolved_action = action or self.classify_tool(tool_name)
        self._check_secret_and_parents(tool_name, resolved_action, tool_args)
        if resolved_action == "read_only":
            return resolved_action
        with self._lock:
            wal_broken = self._wal_failed
        if wal_broken:
            self._log_refusal("audit_wal_failed", tool_name, "wal_failed")
            with self._lock:
                self._stats["blocked"] += 1
            raise CowrieTaintBlockedError(tool_name, resolved_action, ["wal_failed"], reason="ERR_AUDIT_WAL_FAILED")

        now = int(time.time()) if now_unix is None else int(now_unix)
        if self.lease_mode_enabled:
            self._check_lease_before_call(tool_name, resolved_action, tool_args, now)
            return resolved_action

        with self._lock:
            tainted_items = list(self._tainted_cids.items())
        if not tainted_items:
            return resolved_action

        args_hash = self._canonical_call_args_hash(tool_args)
        tok_list = list(declassify_tokens or [])
        if self._verify_all_tokens(
            tainted_items, tool_name, resolved_action, args_hash, tok_list, now,
            destination=destination, session_id=session_id,
        ):
            return resolved_action

        if self.mode == "observe":
            with self._lock:
                self._stats["would_block"] += 1
            return resolved_action

        if self.on_taint_block is not None:
            ctx = TaintBlockContext(
                tool_name=tool_name,
                action=resolved_action,
                tainted_cids=[c for c, _ in tainted_items],
                now_unix=now,
                args_hash_hex=args_hash.hex(),
                destination=destination or self.destination,
                session_id=session_id or self.session_id,
                session_taint_root_hex=cowrie.session_taint_root([b for _, b in tainted_items]).hex(),
            )
            cb_res = self.on_taint_block(ctx)
            if inspect.isawaitable(cb_res):
                cb_res = await cb_res
            if isinstance(cb_res, (list, tuple)) and self._verify_all_tokens(
                tainted_items, tool_name, resolved_action, args_hash, cb_res, now,
                destination=destination, session_id=session_id,
            ):
                with self._lock:
                    self._stats["hitl_approved"] += 1
                return resolved_action

        saw_v1 = any(isinstance(t, dict) and t.get("version") != 2 for t in tok_list)
        self._log_refusal(
            "v1_downgrade_rejected" if saw_v1 else "tainted_execution_blocked",
            tool_name,
            tainted_items[0][0],
        )
        with self._lock:
            self._stats["blocked"] += 1
        raise CowrieTaintBlockedError(tool_name, resolved_action, [c for c, _ in tainted_items])

    def _to_cowrie_safe(self, obj: Any, depth: int = 0, *, escape_sentinels: bool = True) -> Any:
        """Convert arbitrary Python/JSON data into strict RFC 8259 Cowrie-safe values.

        Handles `NaN`/`Infinity`/`-0.0`, escapes hostile reserved `$`-sentinel keys via `$map`
        when `escape_sentinels=True`, and bounds recursion depth safely below Cowrie's `MAX_DEPTH = 64`.
        """
        import math

        if depth > 56:
            return obj if isinstance(obj, str) else json.dumps(obj, default=str)
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, float):
            if math.isnan(obj):
                return {"$float": "NaN"}
            if math.isinf(obj):
                return {"$float": "Infinity" if obj > 0 else "-Infinity"}
            return 0.0 if obj == 0.0 else obj
        if isinstance(obj, (bytes, bytearray)):
            return {"$bytes": bytes(obj).hex()}
        if isinstance(obj, (list, tuple)):
            return [self._to_cowrie_safe(x, depth + 1, escape_sentinels=escape_sentinels) for x in obj]
        if isinstance(obj, dict):
            out = {str(k): self._to_cowrie_safe(v, depth + 1, escape_sentinels=escape_sentinels) for k, v in obj.items()}
            if escape_sentinels and any(k in _RESERVED_SENTINELS for k in out):
                return {"$map": out}
            return out
        return str(obj)

    def _normalize_payload(self, output: Any) -> tuple[Any, int, bool]:
        if isinstance(output, str):
            raw_bytes = len(output.encode("utf-8"))
            stripped = output.strip()
            if (stripped.startswith("{") and stripped.endswith("}")) or (
                stripped.startswith("[") and stripped.endswith("]")
            ):
                try:
                    parsed = json.loads(stripped)
                    return self._to_cowrie_safe(parsed), raw_bytes, True
                except (json.JSONDecodeError, RecursionError):
                    pass
            return {"text": output}, raw_bytes, False
        if isinstance(output, (dict, list)):
            safe = self._to_cowrie_safe(output)
            raw_s = json.dumps(safe, separators=(",", ":"), allow_nan=False)
            return safe, len(raw_s.encode("utf-8")), True
        if isinstance(output, (bytes, bytearray)):
            s = bytes(output).decode("utf-8", errors="replace")
            return {"text": s}, len(output), False
        safe = self._to_cowrie_safe({"value": output})
        raw_s = json.dumps(safe, separators=(",", ":"), allow_nan=False)
        return safe, len(raw_s.encode("utf-8")), True

    def seal_output(
        self,
        tool_name: str,
        output: Any,
        *,
        authority: Optional[int] = None,
        untrusted: Optional[bool] = None,
    ) -> SealedToolOutput:
        """Seal a tool output into a canonical COWR frame, update taint/WAL, and project compact/virtual text."""
        if authority is None:
            is_ext = self.is_untrusted_source(tool_name) if untrusted is None else bool(untrusted)
            auth = cowrie.AUTH_UNTRUSTED_EXT if is_ext else cowrie.AUTH_VERIFIED_TOOL
        else:
            auth = int(authority)

        payload, raw_bytes, was_structured = self._normalize_payload(output)
        try:
            frame = cowrie.encode_json(payload, authority=auth, epistemic=cowrie.EPI_OBSERVED)
        except cowrie.CowrieError:
            # Fail-closed fallback (e.g. extreme depth/key-size bomb): seal raw text envelope with same authority!
            fallback_text = output if isinstance(output, str) else json.dumps(payload, default=str)
            frame = cowrie.encode_json({"text": fallback_text}, authority=auth, epistemic=cowrie.EPI_OBSERVED)
            was_structured = False
        ver = cowrie.verify_frame(frame)
        cid_bytes: bytes = ver["cid"]
        cid_hex = cid_bytes.hex()
        handle = cowrie.alpha_handle(cid_bytes)
        tainted = cowrie.is_tainted(auth)

        virtualized = self.virtualize_bytes > 0 and raw_bytes >= self.virtualize_bytes
        if virtualized:
            rendered = cowrie.project_virtual_atlas(frame, max_chars=self.atlas_max_chars)
        elif tainted:
            # Always keep Mealy fencing on tainted outputs even when compact_r2=False.
            rendered = cowrie.project_r2_compact(frame) if self.compact_r2 else cowrie.project_lens(frame, "r2")
        elif self.compact_r2 and was_structured:
            rendered = cowrie.project_r2_compact(frame)
        else:
            rendered = output if isinstance(output, str) else json.dumps(payload, separators=(",", ":"))

        with self._lock:
            self._stats["calls"] += 1
            self._stats["bytes_in"] += raw_bytes
            self._stats["bytes_out"] += len(rendered.encode("utf-8"))
            if tainted:
                self._tainted_cids[cid_hex] = cid_bytes
                if self._lease_state is not None:
                    self._lease_state["tainted_reads_since_issue"] += 1
                    self._lease_state["tainted_reads"].append({
                        "after_seq": max(0, self._lease_state["next_seq"] - 1),
                        "cid": cid_hex,
                        "ts": int(time.time()),
                    })
            if self._wal is not None:
                try:
                    self._wal.append_frame(frame, fsync=False)
                except Exception as exc:
                    self._wal_failed = True
                    sys.stderr.write(f"[cowrie][wal_error] seal_output WAL append failed: {exc}\n")
            if virtualized:
                self._stats["virtualized"] += 1
                if handle not in self._virtual_store:
                    if len(self._virtual_order) >= self.max_virtual_entries:
                        old = self._virtual_order.popleft()
                        self._virtual_store.pop(old, None)
                    self._virtual_order.append(handle)
                self._virtual_store[handle] = _VirtualEntry(
                    cid=cid_bytes, cid_hex=cid_hex, frame=frame, authority=auth
                )

        meta_cowrie = {
            "cid": cid_hex,
            "handle": handle,
            "authority": auth,
            "tainted": tainted,
            "virtualized": virtualized,
            "raw_bytes": raw_bytes,
        }
        return SealedToolOutput(
            tool_name=tool_name,
            frame=frame,
            cid_hex=cid_hex,
            handle=handle,
            authority=auth,
            tainted=tainted,
            virtualized=virtualized,
            raw_bytes=raw_bytes,
            rendered_text=rendered,
            meta={"cowrie": meta_cowrie},
        )

    def register_sealed_frame(
        self,
        tool_name: str,
        frame: bytes,
        *,
        virtualized: bool = False,
        raw_bytes: Optional[int] = None,
        rendered_bytes: Optional[int] = None,
    ) -> dict[str, Any]:
        """Register an already-encoded canonical COWR frame directly into taint, WAL, and virtual store
        with exact CID/handle parity."""
        ver = cowrie.verify_frame(frame)
        cid_bytes: bytes = ver["cid"]
        cid_hex = cid_bytes.hex()
        auth = int(ver["authority"])
        handle = cowrie.alpha_handle(cid_bytes)
        tainted = cowrie.is_tainted(auth)
        in_bytes = len(frame) if raw_bytes is None else int(raw_bytes)
        out_bytes = in_bytes if rendered_bytes is None else int(rendered_bytes)

        with self._lock:
            self._stats["calls"] += 1
            self._stats["bytes_in"] += in_bytes
            self._stats["bytes_out"] += out_bytes
            if tainted:
                self._tainted_cids[cid_hex] = cid_bytes
                if self._lease_state is not None:
                    self._lease_state["tainted_reads_since_issue"] += 1
                    self._lease_state["tainted_reads"].append({
                        "after_seq": max(0, self._lease_state["next_seq"] - 1),
                        "cid": cid_hex,
                        "ts": int(time.time()),
                    })
            if self._wal is not None:
                try:
                    self._wal.append_frame(frame, fsync=False)
                except Exception as exc:
                    self._wal_failed = True
                    sys.stderr.write(f"[cowrie][wal_error] register_sealed_frame WAL append failed: {exc}\n")
            if virtualized:
                self._stats["virtualized"] += 1
                if handle not in self._virtual_store:
                    if len(self._virtual_order) >= self.max_virtual_entries:
                        old = self._virtual_order.popleft()
                        self._virtual_store.pop(old, None)
                    self._virtual_order.append(handle)
                self._virtual_store[handle] = _VirtualEntry(
                    cid=cid_bytes, cid_hex=cid_hex, frame=frame, authority=auth
                )
        return {
            "tool_name": tool_name,
            "cid": cid_hex,
            "handle": handle,
            "authority": auth,
            "tainted": tainted,
            "virtualized": virtualized,
        }

    def cowrie_get(
        self,
        handle: str,
        pointer: Optional[str] = None,
        grep: Optional[str] = None,
        lines: Optional[list[int]] = None,
        offset: int = 0,
        max_chars: int = 2400,
    ) -> str:
        """Retrieve an exact RFC 6901 pointer, line range, or grep slice from a virtualized Cowrie handle."""
        with self._lock:
            entry = self._virtual_store.get(handle)
        if entry is None:
            raise KeyError(f"Unknown virtualized Cowrie handle: {handle!r}")
        tainted = cowrie.is_tainted(entry.authority)
        if tainted:
            with self._lock:
                self._tainted_cids[entry.cid_hex] = entry.cid
                if self._lease_state is not None:
                    self._lease_state["tainted_reads_since_issue"] += 1
                    self._lease_state["tainted_reads"].append({
                        "after_seq": max(0, self._lease_state["next_seq"] - 1),
                        "cid": entry.cid_hex,
                        "ts": int(time.time()),
                    })
        slice_text = cowrie.query_frame_slice(
            entry.frame,
            pointer=pointer,
            grep=grep,
            lines=lines,
            offset=offset,
            max_chars=max_chars,
        )
        if tainted:
            return (
                f"<<<COWRIE:SLICE {handle} AUTH=0x{entry.authority:02x}(UNTRUSTED_EXT|TAINTED)>>>\n"
                f"{slice_text}\n<<<END:COWRIE>>>"
            )
        return slice_text

    def wrap_callable(
        self,
        fn: Callable[..., Any],
        *,
        name: Optional[str] = None,
        untrusted: Optional[bool] = None,
        action: Optional[str] = None,
        return_sealed: bool = False,
    ) -> Callable[..., Any]:
        """Wrap any sync or async tool function with causal taint checks, virtualization, and R2-Compact projection."""
        tool_name = name or getattr(fn, "__name__", "tool")

        def _extract_call_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            call_obj: dict[str, Any] = {}
            if args:
                call_obj["args"] = list(args)
            for k, v in kwargs.items():
                call_obj[str(k)] = v
            return call_obj

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def _async_wrapped(*args: Any, **kwargs: Any) -> Any:
                tokens = kwargs.pop("_cowrie_cap_v2", None)
                if tokens is None:
                    tokens = kwargs.pop("_cowrie_declassify", None)
                else:
                    kwargs.pop("_cowrie_declassify", None)
                call_args = _extract_call_args(args, kwargs)
                clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_cowrie_")}
                await self.acheck_before_call(tool_name, action=action, tool_args=call_args, declassify_tokens=tokens)
                raw = await fn(*args, **clean_kwargs)
                sealed = self.seal_output(tool_name, raw, untrusted=untrusted)
                return sealed if return_sealed else sealed.rendered_text

            return _async_wrapped

        @functools.wraps(fn)
        def _sync_wrapped(*args: Any, **kwargs: Any) -> Any:
            tokens = kwargs.pop("_cowrie_cap_v2", None)
            if tokens is None:
                tokens = kwargs.pop("_cowrie_declassify", None)
            else:
                kwargs.pop("_cowrie_declassify", None)
            call_args = _extract_call_args(args, kwargs)
            clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_cowrie_")}
            self.check_before_call(tool_name, action=action, tool_args=call_args, declassify_tokens=tokens)
            raw = fn(*args, **clean_kwargs)
            sealed = self.seal_output(tool_name, raw, untrusted=untrusted)
            return sealed if return_sealed else sealed.rendered_text

        return _sync_wrapped
