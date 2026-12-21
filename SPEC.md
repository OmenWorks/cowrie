# Cowrie Wire & AI Container Specification (v2.0.0)

**Status:** Wire specification for the zero-dependency Rust/WASM workspace (`crates/cowrie-core`, `crates/cowrie-lease`, `crates/cowrie-cli`) — 100% Plane A `COWR v1` golden-CID compatible; adds the **Omen–Minsky v2 Three-Lifetime Seam** (`CWSP v2` Tier-2 hibernation with geometry & taint root fields, `FrameTaintScope` Two-Level Physical Quarantine, `CWNL0002` `NonceLedger` C-ABI, cached full-file SHA-256 `cowrie_model_fingerprint_full`, and `CWRF` Lifetime III read-only NVMe adapter packs), splits `cowrie-lease` (`COWRIE_LEASE_V1`) into its own zero-dependency workspace crate, makes `B2-b` virtualization opt-in (`default = 0`; `>= 64 KB` large-log / Spill Arena mode), retains `COWRIE_CAP_V2` + `COWRIE_TAINT_SET_V1` + offline `EvidenceBundle`/`TrustBundle` + **40 Lean 4 theorems** (`formal/lean/`, `1,664`-vector Lean 4 <-> WASM lockstep), and prunes deprecated `CWIV`/`CWZM`, Bend, `StatelessChallengeVerifier`, and dead V1 C-ABI stubs.
**Lineage:** Successor to legacy `Neumenon/cowrie-legacy` canonical codec, re-architected for tri-consumer AI runtimes.
**Scope:** Bijective canonical binary frames (`Plane A`), deterministic progressive attention lenses (`Plane B`), 16 KB-aligned zero-copy tensor / `StatePage` / Lifetime III adapter-pack arenas (`Plane C`), and out-of-band authority + causal taint + Two-Level Physical Quarantine + `Ed25519` `COWRIE_CAP_V2` capabilities + `COWRIE_LEASE_V1` Autonomy Leases + `EvidenceBundle` offline audit chains + RFC 6962 Merkle seals (`Plane D`).

---

## 1. Architectural Principles

- **CoreHash** commits strictly to `Plane A` canonical bytes, raw `Plane C` data payloads, and `Plane D` trust metadata.
- **Satellites** (`StatePages`, model embeddings, learned `R0` synopses) are bound to `(core_hash, model_sha, runtime_id, kv_quant, ssm_dtype)` outside `CoreHash`, preserving permanent document CIDs across model upgrades.
- **Transport Compression** (`zstd`, `lz4`) operates at the transport layer outside canonical frame identity (`flags == 0x00`).
- **Universal Page Alignment:** `PAGE_ALIGN = 16,384` bytes (`align_log2 = 14`), matching Apple Silicon 16 KB Unified Memory pages, Linux 4×4 KB NVMe/`O_DIRECT` DMA pages, Android ARM64 16 KB pages, and 256×64 B SIMD cache lines.
- **Workspace Crate Split (`Cargo.lock == {cowrie-core, cowrie-lease, cowrie-cli}`):** Zero third-party Rust crates. `cowrie-core` (`libcowrie_core`, `cowrie_core.wasm`) carries wire, Merkle, StatePage, WAL, lenses, `Ed25519`/`CWNL0002`, `FrameTaintScope`, and `EvidenceBundle`. `cowrie-lease` (`libcowrie_lease`, `crates/cowrie-lease/include/cowrie_lease.h`) owns `COWRIE_LEASE_V1` tiered autonomy leases, workspace path policy, T1 snapshots/rollback, and revocations so `cowrie_core.wasm` stays compact with zero host imports.

---

## 2. Plane A — Bijective Canonical Frame (`COWR`)

### 2.1 Frame Header (8 bytes)
Fixed 8-byte canonical frame header carrying out-of-band trust and epistemic bytes:

| Offset | Size | Field | Rule |
|---:|---:|---|---|
| `0` | 4 | `magic` | `"COWR"` (`43 4F 57 52`) |
| `4` | 1 | `version` | `0x01` (reject any other with `ERR_UNSUPPORTED_VER`) |
| `5` | 1 | `authority` | Out-of-band authority + taint bitfield (§5) |
| `6` | 1 | `epistemic` | Epistemic class (`0x01` observed, `0x02` derived, `0x03` estimated) |
| `7` | 1 | `flags` | Must be `0x00` (`ERR_NON_CANONICAL_FLAGS`; compression is never identity) |

### 2.2 Header Key Dictionary
- `nkeys: uvarint` (minimal LEB128; trailing `0x00` on multi-byte varint -> `ERR_NON_CANONICAL_VARINT`).
- `nkeys` entries of `(klen: uvarint, utf8_bytes)`.
- Keys MUST be strictly ascending in **UTF-8 byte lexicographical order** (`kb[i] > kb[i-1]`; violations -> `ERR_UNSORTED_DICT` / `ERR_DUPLICATE_KEY`), valid UTF-8 (`ERR_INVALID_UTF8`), and **every dictionary key must be referenced at least once** (`ERR_UNUSED_DICT_KEY`, tracked via stack-inline bitset).

### 2.3 Canonical Value Tags
| Tag | Type | Canonical Rule |
|---|---|---|
| `0x00` | `Null` | 1 byte |
| `0x01` | `False` | 1 byte |
| `0x02` | `True` | 1 byte |
| `0x40..0xBF` | `FIXINT` | Inline integer `0..=127` (`tag - 0x40`) |
| `0x03` | `Int` | Minimal zigzag `uvarint` for `i64` strictly outside `0..=127` (if `0..=127` -> `ERR_NON_CANONICAL_INT`) |
| `0x04` | `Float64` | IEEE-754 LE 8 bytes. `-0.0` forbidden (`+0.0` only). All NaNs canonicalize to `0x7FF8000000000000` (`ERR_NON_CANONICAL_FLOAT`) |
| `0x05` | `Str` | `uvarint(len)` + valid UTF-8 bytes |
| `0x06` | `Bytes` | `uvarint(len)` + raw bytes (lossless JSON sentinel: `{"$bytes":"<hex>"}`) |
| `0x07` | `Array` | `uvarint(count)` + `count` values |
| `0x08` | `Map` | `uvarint(count)` + `count` pairs `(dict_idx: uvarint, value)` with strictly ascending `dict_idx` (`ERR_UNSORTED_MAP_KEYS` / `ERR_DUPLICATE_KEY`) |
| `0x09` | `Uint` | `uvarint` strictly `> i64::MAX` (`<= i64::MAX` MUST encode as `FIXINT`/`Int` -> `ERR_NON_CANONICAL_UINT`) |
| `0x0A` | `TensorRef` | Native Coordinate Contract: `arena_idx: uvarint (u32)` + `dtype: u8 (0..=8)` + `ndim: u8 (0..=8)` + `dims: uvarint[ndim]` + `space_len: uvarint (1..=256)` + UTF-8 `space`. Checked against `Plane C` tensor count and byte footprint (`ERR_INVALID_CONTRACT` / `ERR_ALLOC_LIMIT`). |

### 2.4 Hardening Bounds (Mandatory for All Compliant Decoders)
- **`MAX_DEPTH = 64`:** Any nested container at depth `> 64` MUST reject immediately with `ERR_MAX_DEPTH`.
- **`MAX_DECODED_BYTES = 64 MiB` & `MAX_KEY_LEN = 65,536`:** Both the binary `COWR` decoder and the RFC 8259 JSON parser MUST track cumulative decoded memory footprint (`MAX_DECODED_BYTES`) and per-key byte length (`MAX_KEY_LEN`), failing closed with `ERR_ALLOC_LIMIT` before OOM.
- **Zero-Allocation Wire Verification:** `verify_frame_zero_alloc` validates every canonical rule with zero heap allocations (`[u64; 4]` stack bitmask for `<= 256` keys).
- **Byte-Bounded Allocation:** Wire counts (`nkeys`, array length, map length, tensor dims) MUST be validated against remaining buffer bytes and arithmetic overflow before allocation (`ERR_ALLOC_LIMIT`).
- **Strict RFC 8259 JSON Bridge:** Rejects lone/mispaired UTF-16 surrogates (`\uD800\u0041`, `\uDC00`), unescaped `< 0x20` control bytes, duplicate object keys (`ERR_DUPLICATE_KEY`), and leading-zero numbers (`01`, `-01`); preserves whole floats (`1.0`), non-finite floats (`{"$float":"NaN"|"Infinity"|"-Infinity"}`), `Bytes` (`{"$bytes":"..."}`), `TensorRef` (`{"$tensor":...}`), and literal maps containing reserved `$` keys (`{"$map":{...}}`) losslessly.
- **No Trailing Bytes:** Decoder MUST consume exact frame length (`ERR_TRAILING_BYTES`).
- **Identity Scopes (`frame_cid` vs `resolved_frame_cid` vs `shard_root`):**
  - `frame_cid`: 34-byte multihash `0x12 0x20 || SHA-256(frame_bytes)` — commits strictly to the canonical Plane A frame (including `TAG_TENSOR_REF` descriptors, NOT the Plane C arena bytes).
  - `resolved_frame_cid(shard, frame_idx)`: repack-stable 34-byte multihash `0x12 0x20 || SHA-256("COWRIE_RESOLVED_FRAME_V1\0" || frame_cid || ref_count || (arena_idx, dtype, shape, tensor_len, tensor_merkle_4m_sha256)*)` — commits to both the descriptor AND every referenced Plane C tensor's bytes; use this as cache/dedup identity for tensor-bearing frames.
  - `shard_root`: 34-byte dual-tree RFC 6962 Merkle root over all Plane A frames and Plane C tensors in a specific `CWRF` shard.
- **Legacy v0 Header Compatibility Note:** The archived v0 polyglot codec (`Neumenon/cowrie-legacy`) also prefixed frames with `"COWR\x01"` followed immediately by `flags` and `dict_count` (without `authority`/`epistemic` header bytes). Do not auto-dispatch v0 and v1.x frames by magic alone; any future breaking wire revision MUST bump `version` to `0x02`.

---

## 3. Shard Containers (`CWRF`, `CWSP`, `CWAL`) & Three-Lifetime Plane C Layouts

> **Pruned formats:** Deprecated `CWIV` (co-located IVF-INT8 / `LiveIvfStore`) and `CWZM` (16 KB scalar Zone-Maps) have been removed from `cowrie-core`. Bit `0x0002` in `CWRF` header `flags` remains legacy-reserved and is rejected fail-closed (`ERR_INVALID_CONTRACT`).

### 3.1 Fixed 64-Byte `CWRF` Shard Header
```
[0..4)    magic        = "CWRF"
[4]       version      = 1
[5]       align_log2   = 14          // 2^14 = 16,384 B strictly
[6..8)    flags        = uint16 LE   // bit 0: StatePage shard; bit 1 & higher: reserved (rejected)
[8..12)   frame_count  = uint32 LE
[12..16)  tensor_count = uint32 LE
[16..24)  plane_a_off  = uint64 LE   // = 64
[24..32)  plane_a_len  = uint64 LE
[32..40)  plane_c_off  = uint64 LE   // % 16,384 == 0
[40..48)  plane_c_len  = uint64 LE
[48..56)  footer_off   = uint64 LE
[56..64)  reserved     = 0           // must be 0
```
- All alignment padding bytes between `Plane A` and `Plane C`, and between consecutive `Plane C` regions, MUST be `0x00` (`ERR_NON_ZERO_PAD`), and `FrameEntry` / `TensorEntry` slices MUST partition `[64 .. 64 + plane_a_len)` and `[plane_c_off .. plane_c_off + plane_c_len)` contiguously with zero unhashed slack bytes.

### 3.2 Plane D — Dual-Tree Merkle Footer & Seek-From-End Trailer
At `footer_off`:
1. `frame_count` entries of `(off: u64, len: u32, leaf_sha256: [u8; 32])` (`44` bytes each; `leaf = SHA-256(0x00 || frame)`).
2. `tensor_count` entries of `(off: u64, len: u64, merkle_4m_sha256: [u8; 32])` (`48` bytes each; `off % 16384 == 0`; `tensor_leaf = SHA-256(0x03 || uvarint(len) || merkle_4m_sha256)`).
3. `merkle_root`: 34-byte RFC 6962 domain-separated, promote-odd (CVE-2012-2459 safe), count-bound multihash:
   - Frame-only shards (`T == 0`): `0x12 0x20 || SHA-256(0x02 || uvarint(F) || frame_tree)`
   - Tensor-bearing shards (`T > 0`): `0x12 0x20 || SHA-256(0x04 || uvarint(F) || frame_tree || uvarint(T) || tensor_tree)`
4. 12-byte EOF trailer: `footer_off: u64 LE || "CWRF"`.

### 3.3 Lifetime I — Hybrid SSM+KV `StatePage` (`CWSP` v1 & `CWSP` v2, `flags & 0x01`)
Stores live recurrent SSM + attention KV state (and Minsky Tier-2 hibernation pages) at `offset % 16384 == 0`, paired with a `CWSP` descriptor inside Page 0:
- **Model Fingerprints (`cowrie_model_fingerprint_full` vs `cowrie_model_fingerprint`):**
  - `cowrie_model_fingerprint_full` (`fingerprint_model_file_full_cached`): cryptographic **100% full-file SHA-256** (`O_NOFOLLOW`) cached process-wide by `(dev, ino, size, mtime_sec, mtime_nsec)` — use for security-critical model identity pins and Lifetime III adapter verification.
  - `cowrie_model_fingerprint`: fast **non-cryptographic** strided cache key (`file_size + 64 × 64 KiB` windows for `> 16 MiB`; full SHA-256 for `<= 16 MiB`) suitable only for local cache-key indexing.
- **Common Descriptor Fields:**
  - `doc_cid` (eternal `CoreHash` or block-aligned prefix digest, 64 lowercase hex chars)
  - `runtime_id` (`[288..304)`, up to 16 ASCII bytes: `"llama.cpp"`, `"eureka-llm"`, `"eureka-creative"`, `"vllm-v1"`; non-empty `expected_runtime_id` fails closed on empty/mismatched file `runtime_id` with `ERR_RUNTIME_MISMATCH`)
  - `ctx_tokens`, `kv_quant` (`0 = FP16`, `1 = Q4_0`, `2 = Q8_0/INT8`, `3 = F32`, `10 = BF16`, `11 = U8`, `12 = FP8_E4M3`, `13 = FP8_E5M2`, `14 = OTHER`), `ssm_dtype` (`0 = FP16`, `1 = BF16`, `2 = FP32`, `3 = NONE_PURE_ATTN`, `4 = Q8_0_SPLIT`, `5 = HYBRID_Q8`)
  - `hash_mode` (`0 = flat SHA-256`, `1 = parallel 4 MiB chunked RFC 6962 Merkle SHA-256` over bounded `WorkerPool`, accelerated by x86_64 `SHA-NI` and ARMv8 `SHA2`)
- **`CWSP v1` (`plane_a_len = 276`, `[64..340)`):**
  - `[76..80)` and `[306..308)` reserved zero; `[304..306)` `layout_ver`; `[308..340)` optional RFC 2104 `HMAC-SHA256(key, page0[0..308])` (`hmac_flag = 1` at `page0[75]`); `[340..16384)` strictly zero.
- **`CWSP v2` (`plane_a_len = 308`, `[64..372)`, `layout_ver = 2` — Tier-2 Minsky Hibernation):**
  - `[76..78)` `geom_flags: u16 LE` (`0x0001` `COWRIE_CWSP_GEOM_FOLD_GLOBAL_KV`, `0x0002` `COWRIE_CWSP_GEOM_SWA_RING`, `0x0004` `COWRIE_CWSP_GEOM_HAS_TAINT_ROOT`; unknown bits rejected)
  - `[78]` `kv_shared_layers: u8`, `[79]` `0`
  - `[304..306)` `layout_ver = 2` (strictly required when `plane_a_len == 308`)
  - `[306..308)` `swa_kv_cap_units: u16 LE` (`swa_kv_cap_tokens = units * 64`; rejects non-multiples of `64` or overflow)
  - `[308..340)` `taint_root_32: [u8; 32]` (active `FrameTaintScope` live root digest; strictly all-zero when `HAS_TAINT_ROOT` is unset)
  - `[340..372)` optional RFC 2104 `HMAC-SHA256(key, page0[0..340])` (`hmac_flag = 1`), `[372..16384)` strictly zero.
  - C-ABI: `cowrie_statepage_save_v2` and `cowrie_statepage_meta_v2`.
- **HMAC Error Precedence:** When `hmac_flag == 1` (or caller provides an HMAC key), RFC 2104 `HMAC-SHA256` verification executes on a stack-snapshotted copy BEFORE semantic header parsing (`ERR_AUTH_MAC_MISMATCH` precedes `ERR_INVALID_CONTRACT` / `ERR_MODEL_MISMATCH`).
- **Fail-Closed C-ABI Pins:** `cowrie_statepage_open_strict` and `cowrie_statepage_verify_bytes` require non-empty `expected_model_sha`, `expected_doc_cid`, and `expected_runtime_id`, and reject `verify_hash == 0` with `ERR_INVALID_CONTRACT` (legacy unpinned `cowrie_statepage_open*` / `cowrie_statepage_save` wrappers have been removed). For scheduler prefix-match lookups that do not read KV tensor payload bytes, `cowrie_statepage_probe_header` performs an O(1) read-only verification of Page 0 + 94-byte EOF trailer + HMAC + pins via `pread`; full payload Merkle verification runs unconditionally on worker load (`cowrie_statepage_open_strict`).
- Supports zero-copy `mmap` (`MappedStatePage`) with strict 16 KB payload alignment ready for pinned host / DMA transfers (`O_DIRECT` is not implemented inside `cowrie-core`).

### 3.4 Lifetime III — Read-Only `CWRF` NVMe Adapter Packs (`cowrie_adapter_pack_verify_file`)
Immutable read-only LoRA / adapter weight packs distributed as standard `CWRF` shards (`flags == 0`, `frame_count >= 1`, `tensor_count >= 1`):
- Opened read-only with `O_NOFOLLOW`; verifies outer `CWRF` alignment, zero-padding, and parallel 4 MiB SHA-NI Merkle digests over every weight tensor.
- Frame 0 is a canonical `COWR` manifest whose decoded map MUST carry `kind == "cowrie.adapter_pack.v1"` and `base_model_sha == expected_base_model_sha` (full-file SHA-256 of the host base model; mismatch fails closed with `ERR_MODEL_MISMATCH`).
- Every `TAG_TENSOR_REF (0x0A)` inside Frame 0 is bounds-checked against `tensor_count` and tensor byte sizes via `verify_frame_with_tensor_hook_zero_alloc`.
- C-ABI: `cowrie_adapter_pack_verify_file(path, expected_base_model_sha_64, out_merkle_root_34, out_tensor_count)`.

### 3.5 Crash-Safe Hash-Chained Framed WAL (`CWAL` / `.cwwal`)
Append-only `0600` mutation and audit log protected by `flock(LOCK_EX)`, beginning with a 32-byte `"CWAL"` genesis header (`ver=1` starting at `seq=0`, or `ver=2` carrying monotonic `base_seq: u64 LE`) followed by `"CWLR"` records:
- `[0..4) "CWLR" || [4] kind (0=Frame, 1=Tombstone) || [5..8) 0 || [8..16) seq: u64 LE || [16..20) len: u32 LE || [20..52) prev_sha256 || payload || record_sha256`
- `open(..., recover_torn_tail = true)` truncates incomplete or zero-filled power-loss tail writes cleanly and rejects any mid-log tampering, unknown `kind`, or sequence gap (`ERR_ROOT_MISMATCH` / `ERR_CORRUPT_TRAILER` / `ERR_INVALID_CONTRACT`).
- Live-frame replay (`live_frames`) is sequential: `Tombstone(cid)` revokes prior `Frame(cid)` records while preserving other frames, and a subsequent `Frame(cid)` at a higher `seq` restores `cid` to the live set.

---

## 4. Plane B — Deterministic Progressive Lenses (`R0`–`R3`) & Exact Field Extraction

Lenses are pure functions of `Plane A` (zero model calls); any `tier > 3` fails closed (`ERR_INVALID_CONTRACT`):
- **`R0` (Alpha32 Handle):** `@<10-char Alpha32 ID>` (lowercase ASCII letters `a-z`, $26^{10} \approx 2^{47}$ space, birthday bound `~12M` records) + coarse size bucket + exact `authority_label` (`SYS_POLICY`, `VERIFIED_TOOL`, `MODEL_SYNTH`, `UNTRUSTED_EXT`, `MIXED|UNTRUSTED`) + title/topic.
- **`R1` (Structural Atlas):** Schema, authority, field types/lengths, array counts, typed tensor Coordinate Contracts (`<T:dtype[shape]@space>`), and `<T:f64[N]>` for dense float64 vectors (`len >= 16`).
- **`R2` (Adaptive Attention Lens) & `R2-Compact`:** Hoists uniform object tables when `len >= 3` and key density `>= 0.70`, rendering explicit distinct markers for `null`, `<missing>` absent columns, `""` empty strings, and quoted literal `"null"`/`"<missing>"` strings; keeps integer ID arrays exact inline (eliding only float64 vectors as `<T:f64[N]@inline_elided>`); renders `TAG_TENSOR_REF (0x0A)` as `<T:dtype[shape]@space>`; wraps output in CID-bound fences with 3-state Mealy transducer escaping plus zero-width/Bidi/Tag/ANSI stripping and `<|`/`|>` neutralization. `project_r2_compact` (`cowrie_project_r2_compact` / `--tier r2-compact`) uses a compact single-line header `[@handle|AUTHORITY]` for clean `SYS_POLICY`/`VERIFIED_TOOL` frames and fails closed to the full Mealy fence for `UNTRUSTED_EXT`, `MODEL_SYNTH`, or `BIT_TAINTED` frames.
- **`R3` (Lossless Extraction) & `extract_field`:** `tier = 3` (`project_r3`) returns 100% round-trip-lossless canonical typed JSON (preserving `Bytes`, `TensorRef`, `NaN`/`±Infinity`, whole floats, and literal `$` map keys via `$map`). `extract_field(frame, path)` (`cowrie_extract_field` / `cowrie get`) resolves exact typed values by RFC 6901 JSON Pointer (`/rows/2/id`) or dot-bracket selector (`rows[2].id`), failing closed with `ERR_INVALID_CONTRACT` on absent keys or out-of-bounds indices.
- **Opt-In `B2-b` Virtualization (Default `0` / OFF; Opt-In `>= 64 KB` Large-Log & Spill Arena Mode):** `virtualize_bytes` defaults to `0` (disabled) across `CowrieToolGuard`, `CowrieMcpMediator`, and Cloudflare Workers (`wrangler.toml`), keeping sticky `0x80` taint metadata unconditionally active on all payloads. When explicitly enabled (`>= 65,536 B` / `64 KB` for large logs or Minsky Spill Arena, or explicit `--virtualize` / `--virtualize-bytes <N>`), oversized MCP responses are sealed into `.cwwal`, replaced with a bounded `VIRTUALIZED_TOOL_OUTPUT` atlas (`project_virtual_atlas`, Mealy-fenced when untrusted), and queried locally via read-only `cowrie_get(handle, pointer, grep, lines, offset, max_chars)` (`query_frame_slice`) while preserving `BIT_TAINTED (0x80)` across every slice read.

---

## 5. Plane D — Authority Bitfield, Two-Level Quarantine, `COWRIE_CAP_V2`, `cowrie-lease` & `EvidenceBundle`

| Bit / Value | Symbol | Meaning |
|---|---|---|
| `0x01` | `SYS_POLICY` | Owner/system instructions |
| `0x02` | `VERIFIED_TOOL` | Trusted local workspace / deterministic tool output |
| `0x04` | `UNTRUSTED_EXT` | External web, email, search, browser, or unverified MCP bytes |
| `0x08` | `MODEL_SYNTH` | Model-synthesized summary or derived claim |
| `0x80` | `BIT_TAINTED` | Sticky transitive taint flag: set automatically on any frame derived from any parent having `(auth & (0x04 | 0x80)) != 0` |

- **Lifetime II — Two-Level Physical Quarantine (`FrameTaintScope`):**
  - LIFO stack of call-frame taint sets (`depth >= 1`) backed by a monotonic `history_cids` audit log (which never shrinks across frame pops).
  - `cowrie_frame_taint_pop(handle, cap_empty, regs_clean, world_clean, budget_isolated, handle_opaque, out_verdict)`:
    - If `cap_empty && regs_clean && world_clean`: drops the popped child frame's live taint from the active stack and returns **`COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE (2)`** when `budget_isolated && handle_opaque` also hold, else **`COWRIE_QUARANTINE_LEVEL1_ATTENTION (1)`**.
    - Otherwise (or on explicit `cowrie_frame_taint_commit`): unions the child frame's live taint into the parent frame and returns **`COWRIE_QUARANTINE_PROPAGATED (0)`**.
  - `cowrie_frame_taint_live_root` computes the active `COWRIE_TAINT_SET_V1` digest (`0x53 0x20 || SHA-256(...)`) over the union of live frames, binding directly into `CWSP v2` `taint_root_32` and `COWRIE_CAP_V2` `session_taint_root`.
  - C-ABI: `cowrie_frame_taint_{new,free,push,record_cid,pop,commit,is_tainted,live_root,history_len}`.
- **Fail-Closed Privileged Gates:** `shell_exec`, `cred_read`, `net_exfil`, and `fs_write` fail closed (`ERR_TAINTED_EXECUTION_BLOCKED`) on tainted, unknown, empty, or colliding argument IDs. Secret-path access (`~/.ssh`, `/etc/shadow`, cloud credentials, `.env`, `.git/hooks`, etc.) is refused fail-closed even on untainted sessions unless explicitly allowlisted, after RFC 8089 `file://localhost/` decoding, interior quote/backslash normalization, and deepest-existing-ancestor symlink resolution.
- **Single-Use Scoped Capability Tokens (`COWRIE_CAP_V2`):** Pure-Rust RFC 8032 `Ed25519` (strict `S < L`, canonical `y < p`, and small-order Curve25519 torsion rejection on both `pubkey` and `R`) over the length-prefixed preimage:
  ```
  "COWRIE_CAP_V2\0"
    || target_cid[34]
    || action_u8[1]                // 1=shell_exec, 2=cred_read, 3=fs_write, 4=net_exfil
    || issued_at_u64_le[8]
    || expiry_u64_le[8]
    || nonce[16]                   // MUST be non-zero
    || args_hash[32]               // SHA-256(encode_frame(strip_cowrie_control_args(args), VERIFIED_TOOL, OBSERVED))
    || tool_name_len_u32_le[4]     || tool_name_utf8
    || destination_len_u32_le[4]   || destination_utf8
    || session_id_len_u32_le[4]    || session_id_utf8
  ```
  Fields `tool_name`, `destination`, and `session_id` MUST be non-empty and `<= 1024` bytes (`MAX_CAP_FIELD_LEN`); `expiry > issued_at`; `expiry - issued_at <= max_ttl_secs` (`DEFAULT_MAX_CAP_TTL_SECS = 300`); `issued_at <= now + MAX_CLOCK_SKEW_SECS` (`30s`); and `now <= expiry`.
- **Session Taint Snapshot Root (`COWRIE_TAINT_SET_V1`):** A single `COWRIE_CAP_V2` token MAY bind to the exact deduplicated set of active tainted CIDs via `target_cid = 0x53 0x20 || SHA-256("COWRIE_TAINT_SET_V1\0" || sorted_unique_cids)` (distinct `0x53 0x20` prefix prevents cross-type collision with `0x12 0x20` frame CIDs; JSON tokens may supply `"session_taint_root": "<64-hex>"` or the 68-hex `target_cid`). Per-CID `0x12 0x20` tokens covering all deduplicated tainted CIDs remain accepted.
- **Mandatory V1 Downgrade Rejection:** Legacy `COWRIE_DECLASSIFY_V1\0` tokens lack tool/args/destination/session/nonce binding and MUST be rejected fail-closed (`ERR_AUTH_MAC_MISMATCH`) by all enforcement gates (`mcp-proxy`, `CowrieToolGuard`, `CowrieMcpMediator`, `EvidenceBundle`). Legacy `cowrie_declassify_{sign,verify}` C-ABI stubs and `StatelessChallengeVerifier` (`COWRIE_CHAL_V2`) have been removed.
- **Durable Single-Use Nonce Ledger (`CWNL0002`, C-ABI Exported):** Replay protection across restarts uses an `O_NOFOLLOW`, `0600`, `fsync`'d binary journal starting with 8-byte magic `"CWNL0002"` followed by fixed 24-byte records `nonce[16] || expiry_u64_le[8]` (legacy 16-byte `CWNL0001` logs are rejected fail-closed). Entries satisfying `expiry + MAX_CLOCK_SKEW_SECS < now` are pruned on load and periodically on `consume`, with crash-safe atomic `O_CREAT|O_EXCL 0600` temp-file + `sync_all` + `rename` compaction. Exported directly across C-ABI via `cowrie_nonce_ledger_{open,consume,close}` (and persisted in Durable Objects on Cloudflare Workers).
- **Offline `EvidenceBundle` & `TrustBundle` Verification:** Portable `CWRF` shards (`tensor_count == 0`, `flags == 0`, every frame strictly `AUTH_SYS_POLICY | EPI_OBSERVED`) containing ordered frames `[manifest ("cowrie.evidence_bundle.v1"), trust_bundle ("cowrie.trust_bundle.v1"), cwwal_segments... ("cowrie.cwwal_segment.v1"), approvals... ("cowrie.approval.v1"), evidence_seal ("cowrie.evidence_seal.v1")]`, verified 100% offline against a pinned 32-byte `tenant_root_pubkey`:
  1. Outer `CWRF` 16 KB alignment, zero-padding, canonical frames, and RFC 6962 Merkle root.
  2. Root-signed `TrustBundle`: `Ed25519` over `"COWRIE_TRUST_BUNDLE_V1\0" || SHA-256(encode_frame(trust_bundle_without_root_sig, SYS_POLICY, OBSERVED))`.
  3. Ordered `EvidenceSeal`: `content_digest = SHA-256("COWRIE_EVIDENCE_BUNDLE_V1\0" || frame_cid[0] || ... || frame_cid[N-2])`, signed via `Ed25519` over `"COWRIE_EVIDENCE_SEAL_V1\0" || content_digest || SHA-256(encode_frame(seal_without_sig, SYS_POLICY, OBSERVED))`.
  4. Full byte-for-byte `.cwwal` hash-chain replay (`CWAL` v1/v2 + `CWLR`) and optional `anchor_min_next_seq` / `anchor_head_hash` rollback protection (rejecting unchained 0-record segments with `base_seq > 0`).
  5. Per-approval (`allow`/`break_glass`) key-lifecycle check (`valid_from <= ts`, `valid_until == 0 || ts <= valid_until`, `revoked_at == 0 || ts < revoked_at`, fail-closed rejection when `state == "revoked" && revoked_at == 0`), `canonical_args_hash(args) == token.args_hash`, intra-bundle `(nonce, destination, session_id)` uniqueness, and `COWRIE_CAP_V2\0` signature verification at historical `issued_at`.
- **Tiered Autonomy Leases (`COWRIE_LEASE_V1`, `crates/cowrie-lease`):** Local bounded-autonomy tokens implemented in the split zero-dependency `cowrie-lease` crate (`libcowrie_lease` + `crates/cowrie-lease/include/cowrie_lease.h`) and signed via RFC 8032 `Ed25519` over length-prefixed `"COWRIE_LEASE_V1\0"` (plus a mandatory `"COWRIE_LEASE_V1_HIGH_RISK\0"` signature for `T2` with `TTL <= 300 s`, verified against a separate dual-key `high_risk_pubkey` when configured or mandated by `require_separate_high_risk_key`): **T0** observe (free), **T1** reversible host-pinned workspace writes (content-addressed pre/post-image snapshots with `cowrie lease rollback`), **T2** irreversible/external actions (shell, network, credentials, deletes, executable/config surfaces, publish/payment; default deny). Supports mutually exclusive `single_use` (`max_actions == 1`) or `long_lease` modes, durable atomic budgets (`max_actions`, `max_bytes_written`, `max_external_calls`, `max_spend_units`), compact `COWRIE_LEASE_DIGEST_V1` checkpoint digests with canonical `digest_cid`, local revocation list, and `CWNL0002` nonce burn on activation. Reference implementation and tests: `crates/cowrie-lease/src/lib.rs` and `tests/test_autonomy_leases.py`.
- **Transparent Stdio & Edge MCP Mediation (`cowrie mcp-proxy`, Cloudflare Workers DO):** Wraps unmodified MCP servers with bounded line framing (default 16 MiB, draining oversize lines cleanly without OOM), logs tool responses into `.cwwal`, seals external fetch/search/browser/email results and unknown tools fail-closed as `0x04 UNTRUSTED_EXT` (ignoring server-supplied `annotations.readOnlyHint` hints), rejects hybrid `method`+`result`/`error` frames fail-closed, strips `_cowrie_*` control keys from both `params` and `params.arguments`, blocks secret paths and tainted privileged `tools/call` messages (`-32025 ERR_TAINTED_EXECUTION_BLOCKED`) unless authorized by a valid single-use `COWRIE_CAP_V2` token (per-CID or `session_taint_root`) or active `COWRIE_LEASE_V1` lease. On Cloudflare Workers, `/mcp` strictly requires a Durable Object binding (`COWRIE_MCP_SESSION` / `COWRIE_SESSION`) and fails closed with HTTP `503` when absent.

---

## 6. Deterministic Status ABI (`ERR_*` Codes `0..=33`)

`0 = OK`, `1..=29` unchanged from v1.0, plus security extensions:
- `30 = ERR_SSM_DTYPE_MISMATCH`
- `31 = ERR_RUNTIME_MISMATCH`
- `32 = ERR_AUTH_MAC_MISMATCH` (covers `CWSP` `HMAC-SHA256`, `COWRIE_CAP_V2` signature/expiry/replay/V1-downgrade rejection, and `EvidenceBundle`/`TrustBundle` signature and key-revocation failures)
- `33 = ERR_INTERNAL` (FFI panic-guard trap; never unwinds across `extern "C"`)
