# Cowrie Security Model (`v2.0.0`)

This document states **exactly what Cowrie guarantees** and **what Cowrie does not guarantee**.

> **Withdrawal of earlier phrasing:** Earlier drafts and README banners described `cowrie mcp-proxy` as a "taint firewall" or "prompt-injection firewall." That claim is **withdrawn**. Cowrie is a **verified container, provenance ledger, and capability-gated proxy boundary** — not a prompt-injection firewall, not a host-boundary replacement, and not an OS sandbox.

---

## 1. What Cowrie Guarantees

All guarantees below are enforced by the audited zero-dependency Rust workspace (`libcowrie_core`, `libcowrie_lease`, `cowrie_core.wasm`) and verified by the stateful adversarial suite ([`receipt_security_v1_3_summary.json`](../receipts/receipt_security_v1_3_summary.json), `12/12` attack classes, `213/213` attacks refused), the audit regression suite (`tests/test_carbon_audit_regressions.py`), Rust workspace unit tests, the `722`-case Rust/WASM/Python differential harness, and **40 Lean 4 theorems** (`26` Lean kernel mutants + `16` constructive refutations + `1,664`-vector Lean 4 <-> WASM lockstep; see [`formal/lean/`](../formal/lean/)).

### 1.1 Byte Integrity & Anti-Malleability (Plane A / Plane C)
- **Bijective canonical encoding (`COWR`):** Strict UTF-8 byte-sorted key dictionaries, shortest varints, no duplicate keys, no trailing bytes, bounded depth (`MAX_DEPTH = 64`), and deterministic 34-byte SHA-256 multihash CIDs.
- **Authenticated shards, `CWSP` v1/v2 StatePages & Lifetime III Adapter Packs (`CWRF` / `CWSP`):** Dual-tree RFC 6962 Merkle roots over frames and tensor arenas, parallel 4 MiB SHA-256 Merkle leaves over KV/SSM state and adapter payloads, optional RFC 2104 `HMAC-SHA256` (`COWRIE_HMAC_KEY`, verified before field parsing), `O_NOFOLLOW` open, and `0600` owner-only permission enforcement. `CWSP v2` (`layout_ver = 2`, `plane_a_len = 308`) additionally binds Minsky Tier-2 hibernation geometry (`geom_flags`, `kv_shared_layers`, `swa_kv_cap_tokens`) and the active `taint_root_32` inside the HMAC-protected header. `cowrie_adapter_pack_verify_file` verifies Lifetime III read-only `CWRF` NVMe adapter packs against `kind == "cowrie.adapter_pack.v1"` and `expected_base_model_sha` (using cached full-file SHA-256 `cowrie_model_fingerprint_full`, failing closed with `ERR_MODEL_MISMATCH` on drift).
- **Fail-closed C-ABI verification pins:** At the C-ABI boundary, `cowrie_statepage_open_strict` and Python `MappedStatePageView` **unconditionally reject** `verify_hash=False`, NULL/empty `expected_model_sha`, NULL/empty `expected_doc_cid`, and NULL/empty `expected_runtime_id` with `ERR_INVALID_CONTRACT`; `cowrie_statepage_verify_bytes` enforces `verify_hash=True` and structural/HMAC/Merkle integrity on raw byte slices. Legacy unpinned `cowrie_statepage_open*` and `cowrie_statepage_save` C-ABI stubs have been removed. No environment variable can silently disable verification in a release build.

### 1.2 Provenance, Sticky Taint & Two-Level Physical Quarantine (Plane D)
- **Out-of-band authority & `BIT_TAINTED (0x80)`:** Authority (`SYS_POLICY`, `VERIFIED_TOOL`, `UNTRUSTED_EXT`, `MODEL_SYNTH`) lives in the binary frame header, never in model-controllable text.
- **Lifetime II — `FrameTaintScope` Two-Level Physical Quarantine (`cowrie_frame_taint_*`):** Call-frame LIFO taint stacks track live tainted CIDs per execution frame alongside a strictly monotonic `history_cids` audit log. Popping a tainted child frame drops its live taint ONLY when `cap_empty && regs_clean && world_clean` hold (**Level 1 Attention Quarantine**; upgraded to **Level 2 Non-Interference** when `budget_isolated && handle_opaque` also hold). Otherwise — or on `commit` — taint propagates unconditionally into the parent frame (`PROPAGATED`).
- **Taint survival independent of virtualization (`B2-b` opt-in, default `0`):** `B2-b` virtualization is OFF by default (`virtualize_bytes = 0`; opt-in `>= 64 KB` for large logs / Spill Arena). Taint metadata (`_meta.cowrie`: `cid`, `authority`, `tainted`, `virtualized`) and sticky `0x80` taint survive payloads of any size, opt-in `B2-b` virtualization, `cowrie_get` slices, `A2-Split` canonicalization (`canonicalize_a2_split`), and `S3` semantic capsules (`encode_s3_capsule` / `decode_s3_capsule`).
- **Omitted-parent summary protection:** Once a `CowrieMemoryStore` session ingests tainted data, subsequent `AUTH_MODEL_SYNTH` / `EPI_DERIVED` writes with `parents=[]` irrevocably inherit `BIT_TAINTED (0x80)`.
- **Host-maintained lineage only:** Caller-supplied in-band `_cowrie_parents` parameters are hard-disabled (`-32025` refusal) across Rust `cowrie mcp-proxy`, Python `CowrieToolGuard`, and Node/WASM `CowrieMcpMediator`.
- **Default-untrusted unknown tools & hybrid-frame defense:** Unknown tools (e.g., `get_ticket`) default to untrusted (`AUTH_UNTRUSTED_EXT` / `tainted=True`) on output and privileged (`shell_exec`) on invocation unless explicitly allow-listed by host policy. Hybrid MCP frames carrying both `method` and `result`/`error` taint fail-closed immediately and cannot bypass `tools/list` pinning or `PendingKind` handling.
- **Malicious MCP `tools/list` defense:** Server-supplied `annotations.readOnlyHint: true` never downgrades a privileged or unknown tool. The first `tools/list` response is canonically hashed and pinned; any mid-session tool-list mutation (rug-pull) taints the session and is refused with `-32025` (`ERR_MALICIOUS_TOOL_LIST_MUTATION`).

### 1.3 Capability Tokens V2 (`COWRIE_CAP_V2\0`) & Durable Replay Prevention
- **Strict field binding:** Privileged calls in a tainted session require an RFC 8032 Ed25519 Capability V2 token (`version: 2`) cryptographically bound via a length-prefixed preimage to:
  1. `target_cid` (34-byte tainted CID or `0x53 0x20` `COWRIE_TAINT_SET_V1` session taint root),
  2. `action` (`shell_exec`, `cred_read`, `fs_write`, `net_exfil`),
  3. `tool_name` (exact tool identifier),
  4. `args_hash` (32-byte SHA-256 of canonical `COWR`-encoded call arguments, stripping `_cowrie_*`),
  5. `destination` / audience (exact target proxy/service identifier),
  6. `session_id` (exact session identifier),
  7. `issued_at` + short `expiry` (enforced `expiry > issued_at`, `expiry - issued_at <= max_ttl` default `300 s`, clock skew `<= 30 s`),
  8. `nonce` (16-byte non-zero single-use nonce).
- **V1 downgrade rejection:** Legacy `COWRIE_DECLASSIFY_V1` tokens are unconditionally rejected on all runtime authorization gates; legacy `cowrie_declassify_{sign,verify}` C-ABI stubs and `StatelessChallengeVerifier` (`COWRIE_CHAL_V2`) have been removed.
- **Durable replay ledger (`CWNL0002` C-ABI & Cloudflare Durable Objects):** Rust `NonceLedger` (`CWNL0002`, `0600`, `O_NOFOLLOW`, `fsync` per consume) is exported directly over C-ABI (`cowrie_nonce_ledger_{open,consume,close}`) and used by Python `DurableNonceLedger` and C/C++ hosts to reject token reuse both in-process and across OS restarts. On Cloudflare Workers, `/mcp` strictly requires a Durable Object binding (`COWRIE_MCP_SESSION` / `COWRIE_SESSION`, persisting tainted CIDs and spent nonces across isolate evictions) and fails closed with HTTP `503` if absent.

### 1.4 Secret-Path Refusal, Carbon Audit Hardening, Autonomy Leases (`cowrie-lease`) & Auditability
- **Secret-path blocking:** Direct paths, `file://localhost/` URIs, interior quotes/backslash escapes, command tokens, and **symlink targets (including dangling/multi-level symlinks) resolved via `canonicalize`/`realpath`** pointing to sensitive credential locations (`~/.ssh`, `id_rsa`, `id_ed25519`, `.env`, `.env.*`, `.aws`, `.kube`, `.gnupg`, `/etc/shadow`, `/proc/self/environ`, `*.pem`, `*.key`, etc.) are blocked across all tools (including `read_file` and `resources/read`) unless explicitly allow-listed by operator policy (`"/"` allowlist refused; `_cowrie_*` argument smuggling stripped).
- **Session taint root & bounded parsing:** Multi-read tainted sessions bind one signature via `COWRIE_TAINT_SET_V1`; JSON parsing is bounded (`64 MiB` decoded budget, `65,536 B` key cap) and oversize MCP stdio lines drain in O(1) without desynchronizing JSON-RPC; `CWNL0002` prunes expired nonces atomically; `EvidenceBundle` refuses `revoked_at == 0`, unchained 0-record `CWAL v2` segments (`base_seq > 0`), unsigned Plane C tensors, and unescaped control characters.
- **Tiered Autonomy Leases (`COWRIE_LEASE_V1`, `crates/cowrie-lease`):** Isolated in the zero-dependency `cowrie-lease` crate (`libcowrie_lease`), enforcing local T0/T1/T2 leases (single-use or long lease), host-pinned workspace roots, durable budgets (checked prior to taint declassification), content-addressed pre/post-image snapshots with `cowrie lease rollback`, compact `COWRIE_LEASE_DIGEST_V1` checkpoint digests, revocation lists, and optional dual-key high-risk T2 co-signatures (`<= 300 s`).
- **Refusal audit logging:** Every refusal is logged to stderr (`[cowrie][refuse] ...`) and persisted to the hash-chained `.cwwal` audit log when configured.

---

## 2. What Cowrie Does NOT Guarantee

1. **Not a prompt-injection firewall:** Cowrie does not inspect natural language semantics and cannot stop an LLM from obeying adversarial instructions inside allowed, read-only, or clean-classified text channels, or from leaking data through an already-authorized tool output.
2. **Not a host-boundary replacement:** Cowrie enforces provenance and capability gates at the **proxy / adapter / container layer**. If the host application invokes tools outside Cowrie, bypasses `cowrie mcp-proxy`, or runs with leaked owner signing seeds, Cowrie cannot prevent misuse.
3. **Not an OS or network sandbox:** Cowrie does not provide Linux namespaces, `seccomp`, `AppArmor`/`SELinux`, container isolation, or egress network filtering. A child MCP server process runs with whatever OS privileges the parent granted it. Run untrusted MCP servers inside a real OS/container sandbox alongside Cowrie.
4. **No protection against compromised owner signing keys:** Anyone possessing the 32-byte Ed25519 owner seed can mint valid Capability V2 tokens. Store signing seeds outside agent-readable paths (`0600` / HSM / external HITL approver).
5. **No semantic sanitization of opaque encodings:** Base64, hex, or paraphrased text inside untrusted data remains opaque data; Cowrie mitigates its impact via out-of-band `0x80` taint gating and Mealy framing rather than trying to decode every possible encoding.

---

## 3. Verification Evidence

Run the full stateful adversarial validation, Carbon audit regression, and autonomy lease suites:
```bash
python3 tests/test_security_v1_3_adversarial.py
python3 tests/test_carbon_audit_regressions.py
python3 tests/test_autonomy_leases.py
```

Receipts & Specifications:
- Summary receipt: [`receipts/receipt_security_v1_3_summary.json`](../receipts/receipt_security_v1_3_summary.json) (`12/12` classes, `205/205` refused)
- Per-attack-class receipts (`SEC-01`..`SEC-12`): [`receipts/security/`](../receipts/security/)
- Wire specification: [`SPEC.md`](../SPEC.md)
- Machine-readable receipt index: [`receipts/RUN-INDEX.json`](../receipts/RUN-INDEX.json)
