# Cowrie Wire & AI Container Specification (v1.3.0)

**Status:** Frozen v1.3.0 wire spec (`2026-11-30`; runtime release `v1.3.1`) — 100% Plane A `COWR v1` golden-CID compatible; adds `COWRIE_CAP_V2` single-use scoped capability tokens (with mandatory `COWRIE_DECLASSIFY_V1` downgrade rejection), deterministic multi-CID session taint roots (`COWRIE_TAINT_SET_V1`), tiered Autonomy Leases (`COWRIE_LEASE_V1`, `crates/cowrie-core/src/lease.rs`), durable `CWNL0002` nonce ledger with skew-guarded expiry pruning, `StatelessChallengeVerifier` (`COWRIE_CHAL_V2`), offline-verifiable `CWRF` `EvidenceBundle` + `TrustBundle` audit packages (`cowrie verify-bundle`), fail-closed StatePage C-ABI pins + O(1) header probe (`cowrie_statepage_probe_header`), bounded JSON parser & MCP stdio framing, and **40 Lean 4 theorems** (26 Lean kernel mutants + 16 constructive refutations, `formal/lean/`) on top of all `v1.2` formats (`CWZM`, `.cwwal`, `LiveIvfStore`, 4-runtime KV/StatePage parity, zero-import `wasm32-unknown-unknown`).
**Lineage:** Successor to legacy `Neumenon/cowrie-legacy` canonical codec, re-architected for tri-consumer AI runtimes.
**Scope:** Bijective canonical binary frames (`Plane A`), deterministic progressive attention lenses (`Plane B`), 16 KB-aligned zero-copy tensor / `StatePage` / co-located IVF arenas (`Plane C`), and out-of-band authority + causal taint + `Ed25519` `COWRIE_CAP_V2` capabilities + `EvidenceBundle` offline audit chains + 16 KB Zone-Maps + RFC 6962 Merkle seals (`Plane D`).

---

## 1. Architectural Principles

- **CoreHash** commits strictly to `Plane A` canonical bytes, raw `Plane C` data payloads, and `Plane D` trust metadata.
- **Satellites** (`StatePages`, model embeddings, learned `R0` synopses, `CWIV` vector clusters) are bound to `(core_hash, model_sha, runtime_id, kv_quant, ssm_dtype)` outside `CoreHash`, preserving permanent document CIDs across model upgrades.
- **Transport Compression** (`zstd`, `lz4`) operates at the transport layer outside canonical frame identity (`flags == 0x00`).
- **Universal Page Alignment:** `PAGE_ALIGN = 16,384` bytes (`align_log2 = 14`), matching Apple Silicon 16 KB Unified Memory pages, Linux 4×4 KB NVMe/`O_DIRECT` DMA pages, Android ARM64 16 KB pages, and 256×64 B SIMD cache lines.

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

## 3. Shard Containers (`CWRF`, `CWZM`, `CWAL`) & Plane C Layouts

### 3.1 Fixed 64-Byte `CWRF` Shard Header
```
[0..4)    magic        = "CWRF"
[4]       version      = 1
[5]       align_log2   = 14          // 2^14 = 16,384 B strictly
[6..8)    flags        = uint16 LE   // bit 0: StatePage shard; bit 1: Co-located IVF-INT8 shard; reserved bits = 0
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

### 3.3 Plane C Profile A — Hybrid SSM+KV `StatePage` (`CWSP`, `flags & 0x01`)
Stores live recurrent SSM + attention KV state at `offset % 16384 == 0`, paired with a `276`-byte `CWSP` descriptor inside Page 0 (`[64..340)`):
- `model_sha` (64 lowercase hex chars via `cowrie_model_fingerprint`: full-file SHA-NI for `<= 16 MiB`; `file_size + 64 × 64 KiB` strided windows for `> 16 MiB`)
- `doc_cid` (eternal `CoreHash` or block-aligned prefix digest, 64 lowercase hex chars)
- `runtime_id` (`[288..304)`, up to 16 ASCII bytes: `"llama.cpp"`, `"eureka-llm"`, `"eureka-creative"`, `"vllm-v1"`; when a caller specifies a non-empty `expected_runtime_id`, an empty or mismatched file `runtime_id` MUST fail closed with `ERR_RUNTIME_MISMATCH`) + `layout_ver: u16` (`[304..306)`)
- `ctx_tokens`, `kv_quant` (`0 = FP16`, `1 = Q4_0`, `2 = Q8_0/INT8`, `3 = F32`, `10 = BF16`, `11 = U8`, `12 = FP8 E4M3`, `13 = FP8 E5M2`, `14 = other`), `ssm_dtype` (`0 = FP16`, `1 = BF16`, `2 = FP32`)
- `hash_mode` (`0 = flat SHA-256`, `1 = parallel 4 MiB chunked RFC 6962 Merkle SHA-256` over bounded `WorkerPool`, accelerated by x86_64 `SHA-NI` and ARMv8 `SHA2`)
- Optional **RFC 2104 HMAC-SHA256** tag (`[308..340)`, `hmac_flag = 1` at `page0[75]` when `COWRIE_HMAC_KEY` is configured)
- **HMAC Error Precedence:** When `hmac_flag == 1` (or caller provides an HMAC key), RFC 2104 `HMAC-SHA256` verification over Page-0 `[0..308)` MUST execute on a stack-snapshotted copy BEFORE semantic header parsing (`ERR_AUTH_MAC_MISMATCH` precedes `ERR_INVALID_CONTRACT` / `ERR_MODEL_MISMATCH`).
- **Fail-Closed C-ABI Pins (`v1.3`):** `cowrie_statepage_open_strict` and `cowrie_statepage_verify_bytes` require non-empty `expected_model_sha`, `expected_doc_cid`, and `expected_runtime_id`, and reject `verify_hash == 0` with `ERR_INVALID_CONTRACT` (legacy unpinned `cowrie_statepage_open*` wrappers fail closed with `ERR_INVALID_CONTRACT`). For scheduler prefix-match lookups that do not read KV tensor payload bytes, `cowrie_statepage_probe_header` performs an O(1) read-only verification of Page 0 + 94-byte EOF trailer + HMAC + pins via `pread` without mapping payload bytes; full payload Merkle verification runs unconditionally once on worker load (`cowrie_statepage_open_strict`).
- Supports both zero-copy `mmap` (`MappedStatePage`) and 16 KB-aligned `O_DIRECT` into double-buffered `cudaHostAlloc` pinned memory overlapped with dual-stream `cudaMemcpyAsync`.

### 3.4 Plane C Profile B — Co-Located 16 KB IVF-INT8 Index (`CWIV`, `flags & 0x02`) & `LiveIvfStore`
1. `centroids[K, D]` (`int8`, 16 KB-aligned)
2. `cluster_toc[K]` (`(disk_off: u64, disk_len: u64, vec_count: u32, reserved: u32)`, 16 KB-aligned, bounds-checked against `file_len`)
3. `K` **co-located 16 KB-aligned cluster blocks**: `[embs_c || meta_c || 0x00 pad -> 16 KB]` queried over `WorkerPool` with `AVX2`/`NEON` signed INT8 dot-product kernels and `0x04 | 0x80` trust filtering.
4. **`LiveIvfStore` (`v1.2`):** Pairs an immutable `CWIV` base generation with a `.cwwal` SIMD delta tail (`WAL_KIND_IVF_VEC = 2`) and bounded-memory streaming compaction (`compact_to_cwiv()`). Compaction writes immutable `<base>.gen.<N>.cwiv` one cluster at a time, atomically publishes an 88-byte SHA-256-authenticated generation manifest `<base>.cwgen` (`"CWG1"`, `gen_id`, `applied_wal_seq_exclusive`, `base_gen_sha256`), and then atomically resets `.cwwal` to `CWAL v2` starting at monotonic `base_seq = applied_wal_seq_exclusive`. Recovery skips WAL entries with `seq < applied_wal_seq_exclusive`, guaranteeing exact multiplicity across crashes at any step.

### 3.5 Plane D Storage Layout — 16 KB Page-Targeted Scalar Zone-Map Shards (`CWZM`)
Packs sorted canonical `COWR` frames into self-verifying `16,384`-byte leaf pages (`[count: u16, res: u16, slots[count] * 20B, frames...]`) and appends a `16 KB`-aligned Plane D Zone-Map directory of **64-byte cache-line entries**:
- `(min_key: i64, max_key: i64, min_sec: i64, max_sec: i64, leaf_sha256: [u8; 32])` (`64 B` per 16 KB leaf page), enforcing monotonic primary-key fences (`z[p].min_key <= z[p].max_key` and `z[p].max_key <= z[p+1].min_key`).
- Header commits to the RFC 6962 Merkle root over full 64-byte Zone-Map entries (`SHA-256(0x00 || zm_entry_64B)`, `hdr[48..82)`), authenticating both fence bounds and leaf digests.
- Point and narrow-range queries prune non-overlapping pages in L1 cache and `pread` (`read_exact_at`) matching 16 KB pages, verifying each touched page's `leaf_sha256` via hardware SHA-NI and filtering `(auth & (0x04 | 0x80)) != 0` in `O(1)`.

### 3.6 Crash-Safe Hash-Chained Framed WAL (`CWAL` / `.cwwal`, `v1.2`)
Append-only `0600` mutation and audit log protected by `flock(LOCK_EX)`, beginning with a 32-byte `"CWAL"` genesis header (`ver=1` starting at `seq=0`, or `ver=2` carrying monotonic `base_seq: u64 LE` across compactions) followed by `"CWLR"` records:
- `[0..4) "CWLR" || [4] kind (0=Frame, 1=Tombstone, 2=IvfVec) || [5..8) 0 || [8..16) seq: u64 LE || [16..20) len: u32 LE || [20..52) prev_sha256 || payload || record_sha256`
- `open(..., recover_torn_tail = true)` truncates incomplete or zero-filled power-loss tail writes cleanly and rejects any mid-log tampering, unknown `kind > 2`, or sequence gap (`ERR_ROOT_MISMATCH` / `ERR_CORRUPT_TRAILER` / `ERR_INVALID_CONTRACT`).
- Live-frame replay (`live_frames`) is sequential: `Tombstone(cid)` revokes prior `Frame(cid)` records while preserving other frames, and a subsequent `Frame(cid)` at a higher `seq` restores `cid` to the live set.

---

## 4. Plane B — Deterministic Progressive Lenses (`R0`–`R3`) & Exact Field Extraction

Lenses are pure functions of `Plane A` (zero model calls); any `tier > 3` fails closed (`ERR_INVALID_CONTRACT`):
- **`R0` (Alpha32 Handle):** `@<10-char Alpha32 ID>` (lowercase ASCII letters `a-z`, $26^{10} \approx 2^{47}$ space, birthday bound `~12M` records) + coarse size bucket + exact `authority_label` (`SYS_POLICY`, `VERIFIED_TOOL`, `MODEL_SYNTH`, `UNTRUSTED_EXT`, `MIXED|UNTRUSTED`) + title/topic.
- **`R1` (Structural Atlas):** Schema, authority, field types/lengths, array counts, typed tensor Coordinate Contracts (`<T:dtype[shape]@space>`), and `<T:f64[N]>` for dense float64 vectors (`len >= 16`).
- **`R2` (Adaptive Attention Lens) & `R2-Compact`:** Hoists uniform object tables when `len >= 3` and key density `>= 0.70`, rendering explicit distinct markers for `null`, `<missing>` absent columns, `""` empty strings, and quoted literal `"null"`/`"<missing>"` strings; keeps integer ID arrays exact inline (eliding only float64 vectors as `<T:f64[N]@inline_elided>`); renders `TAG_TENSOR_REF (0x0A)` as `<T:dtype[shape]@space>`; wraps output in CID-bound fences with 3-state Mealy transducer escaping plus zero-width/Bidi/Tag/ANSI stripping and `<|`/`|>` neutralization. `project_r2_compact` (`cowrie_project_r2_compact` / `--tier r2-compact`) uses a compact single-line header `[@handle|AUTHORITY]` for clean `SYS_POLICY`/`VERIFIED_TOOL` frames and fails closed to the full Mealy fence for `UNTRUSTED_EXT`, `MODEL_SYNTH`, or `BIT_TAINTED` frames.
- **`R3` (Lossless Extraction) & `extract_field`:** `tier = 3` (`project_r3`) returns 100% round-trip-lossless canonical typed JSON (preserving `Bytes`, `TensorRef`, `NaN`/`±Infinity`, whole floats, and literal `$` map keys via `$map`). `extract_field(frame, path)` (`cowrie_extract_field` / `cowrie get`) resolves exact typed values by RFC 6901 JSON Pointer (`/rows/2/id`) or dot-bracket selector (`rows[2].id`), failing closed with `ERR_INVALID_CONTRACT` on absent keys or out-of-bounds indices.
- **Pre-Append MCP Virtualization (`mcp-proxy --virtualize` / `--virtualize-bytes <N>`):** Seals oversized MCP responses (`>= 16,384 B` default) into `.cwwal`, replaces `result.content` with a bounded `VIRTUALIZED_TOOL_OUTPUT` structural/text atlas (`project_virtual_atlas`, Mealy-fenced when untrusted), injects read-only `cowrie_get(handle, pointer, grep, lines, offset, max_chars)` (`query_frame_slice`) served locally in `<1 ms`, and preserves `BIT_TAINTED (0x80)` across every slice read.

---

## 5. Plane D — Authority Bitfield, Causal Taint, `COWRIE_CAP_V2`, `EvidenceBundle` & MCP Proxy

| Bit / Value | Symbol | Meaning |
|---|---|---|
| `0x01` | `SYS_POLICY` | Owner/system instructions |
| `0x02` | `VERIFIED_TOOL` | Trusted local workspace / deterministic tool output |
| `0x04` | `UNTRUSTED_EXT` | External web, email, search, browser, or unverified MCP bytes |
| `0x08` | `MODEL_SYNTH` | Model-synthesized summary or derived claim |
| `0x80` | `BIT_TAINTED` | Sticky transitive taint flag: set automatically on any frame derived from any parent having `(auth & (0x04 | 0x80)) != 0` |

- **Fail-Closed Privileged Gates:** `shell_exec`, `cred_read`, `net_exfil`, and `fs_write` fail closed (`ERR_TAINTED_EXECUTION_BLOCKED`) on tainted, unknown, empty, or colliding argument IDs. Secret-path access (`~/.ssh`, `/etc/shadow`, cloud credentials, `.env`, `.git/hooks`, etc.) is refused fail-closed even on untainted sessions unless explicitly allowlisted, after RFC 8089 `file://localhost/` decoding, interior quote/backslash normalization, and deepest-existing-ancestor symlink resolution.
- **Single-Use Scoped Capability Tokens (`COWRIE_CAP_V2`, `v1.3`):** Pure-Rust RFC 8032 `Ed25519` (strict `S < L`, canonical `y < p`, and small-order Curve25519 torsion rejection on both `pubkey` and `R`) over the length-prefixed preimage:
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
- **Session Taint Snapshot Root (`COWRIE_TAINT_SET_V1`, `v1.3`):** To prevent signature explosion on multi-read tainted sessions without weakening taint binding, a single `COWRIE_CAP_V2` token MAY bind to the exact deduplicated set of active tainted CIDs via `target_cid = 0x53 0x20 || SHA-256("COWRIE_TAINT_SET_V1\0" || sorted_unique_cids)` (distinct `0x53 0x20` prefix prevents cross-type collision with `0x12 0x20` frame CIDs; JSON tokens may supply `"session_taint_root": "<64-hex>"` or the 68-hex `target_cid`). Per-CID `0x12 0x20` tokens covering all deduplicated tainted CIDs remain accepted for backward compatibility.
- **Mandatory V1 Downgrade Rejection (`v1_downgrade_rejected`):** Legacy `COWRIE_DECLASSIFY_V1\0` tokens lack tool/args/destination/session/nonce binding and MUST be rejected fail-closed (`ERR_AUTH_MAC_MISMATCH`) by all v1.3 enforcement gates (`mcp-proxy`, `CowrieToolGuard`, `EvidenceBundle`). Legacy `cowrie_declassify_*` symbols are retained strictly for ABI compatibility and regression testing.
- **Durable Single-Use Nonce Ledger (`CWNL0002`, `v1.3`):** Replay protection across restarts uses an `O_NOFOLLOW`, `0600`, `fsync`'d binary journal starting with 8-byte magic `"CWNL0002"` followed by fixed 24-byte records `nonce[16] || expiry_u64_le[8]` (legacy 16-byte `CWNL0001` logs are rejected fail-closed). Entries satisfying `expiry + MAX_CLOCK_SKEW_SECS < now` are pruned on load and periodically on `consume`, with crash-safe atomic `O_CREAT|O_EXCL 0600` temp-file + `sync_all` + `rename` compaction.
- **Stateless Challenge-Response Verifier (`StatelessChallengeVerifier`, `COWRIE_CHAL_V2\0`):** For zero-disk or serverless deployments (e.g. edge workers), the verifier mints an ephemeral single-use challenge nonce `nonce = HMAC-SHA256(secret, "COWRIE_CHAL_V2\0" || epoch_u64_le || issued_at_u64_le || expiry_u64_le || tool_name || args_hash || destination || session_id)[..16]`, stores one active slot, and unconditionally burns the slot and increments `epoch` on `verify_and_consume`, eliminating replay without a persistent nonce file.
- **Offline `EvidenceBundle` & `TrustBundle` Verification (`v1.3`):** Portable `CWRF` shards (`tensor_count == 0`, `flags == 0`, every frame strictly `AUTH_SYS_POLICY | EPI_OBSERVED`) containing ordered frames `[manifest ("cowrie.evidence_bundle.v1"), trust_bundle ("cowrie.trust_bundle.v1"), cwwal_segments... ("cowrie.cwwal_segment.v1"), approvals... ("cowrie.approval.v1"), evidence_seal ("cowrie.evidence_seal.v1")]`, verified 100% offline against a pinned 32-byte `tenant_root_pubkey`:
  1. Outer `CWRF` 16 KB alignment, zero-padding, canonical frames, and RFC 6962 Merkle root.
  2. Root-signed `TrustBundle`: `Ed25519` over `"COWRIE_TRUST_BUNDLE_V1\0" || SHA-256(encode_frame(trust_bundle_without_root_sig, SYS_POLICY, OBSERVED))`.
  3. Ordered `EvidenceSeal`: `content_digest = SHA-256("COWRIE_EVIDENCE_BUNDLE_V1\0" || frame_cid[0] || ... || frame_cid[N-2])`, signed via `Ed25519` over `"COWRIE_EVIDENCE_SEAL_V1\0" || content_digest || SHA-256(encode_frame(seal_without_sig, SYS_POLICY, OBSERVED))`.
  4. Full byte-for-byte `.cwwal` hash-chain replay (`CWAL` v1/v2 + `CWLR`) and optional `anchor_min_next_seq` / `anchor_head_hash` rollback protection.
  5. Per-approval (`allow`/`break_glass`) key-lifecycle check (`valid_from <= ts`, `valid_until == 0 || ts <= valid_until`, `revoked_at == 0 || ts < revoked_at`, and fail-closed rejection when `state == "revoked" && revoked_at == 0`), `canonical_args_hash(args) == token.args_hash`, intra-bundle `(nonce, destination, session_id)` uniqueness, and `COWRIE_CAP_V2\0` signature verification at historical `issued_at`.
- **Tiered Autonomy Leases (`COWRIE_LEASE_V1`, `v1.3`):** Local bounded-autonomy tokens signed via RFC 8032 `Ed25519` over length-prefixed `"COWRIE_LEASE_V1\0"` (plus mandatory dual-key `"COWRIE_LEASE_V1_HIGH_RISK\0"` co-signature for `T2` with `TTL <= 300 s`): **T0** observe (free), **T1** reversible host-pinned workspace writes (content-addressed pre/post-image snapshots with `cowrie lease rollback`), **T2** irreversible/external actions (shell, network, credentials, deletes, executable/config surfaces, publish/payment; default deny). Supports mutually exclusive `single_use` (`max_actions == 1`) or `long_lease` modes, durable atomic budgets (`max_actions`, `max_bytes_written`, `max_external_calls`, `max_spend_units`), compact `COWRIE_LEASE_DIGEST_V1` checkpoint digests with canonical `digest_cid`, local revocation list, and `CWNL0002` nonce burn on activation. Reference implementation and tests: `crates/cowrie-core/src/lease.rs` and `tests/test_autonomy_leases.py`.
- **Transparent Stdio MCP Proxy (`cowrie mcp-proxy`, `v1.3`):** Wraps unmodified stdio JSON-RPC MCP servers with bounded line framing (default 16 MiB, draining oversize lines cleanly without OOM), logs tool responses into `.cwwal`, seals external fetch/search/browser/email results and unknown tools fail-closed as `0x04 UNTRUSTED_EXT` (ignoring server-supplied `annotations.readOnlyHint` hints and the deprecated `--trust-server-annotations` CLI flag), strips `_cowrie_*` control keys from both `params` and `params.arguments`, blocks secret paths and tainted privileged `tools/call` messages (`-32025 ERR_TAINTED_EXECUTION_BLOCKED`) unless authorized by a valid single-use `COWRIE_CAP_V2` token (per-CID or `session_taint_root`) or active `COWRIE_LEASE_V1` lease.

---

## 6. Deterministic Status ABI (`ERR_*` Codes `0..=33`)

`0 = OK`, `1..=29` unchanged from v1.0, plus v1.1–v1.3 security extensions:
- `30 = ERR_SSM_DTYPE_MISMATCH`
- `31 = ERR_RUNTIME_MISMATCH`
- `32 = ERR_AUTH_MAC_MISMATCH` (covers `CWSP` `HMAC-SHA256`, `COWRIE_CAP_V2` signature/expiry/replay/V1-downgrade rejection, `StatelessChallengeVerifier`, and `EvidenceBundle`/`TrustBundle` signature and key-revocation failures)
- `33 = ERR_INTERNAL` (FFI panic-guard trap; never unwinds across `extern "C"`)
