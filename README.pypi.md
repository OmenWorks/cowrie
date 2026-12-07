<p align="center">
  <a href="https://omenworks.dev/">
    <img alt="Cowrie v1.3.1 — Binary infrastructure for live AI by OmenWorks" src="https://raw.githubusercontent.com/OmenWorks/cowrie/v1.3.1/docs/assets/cowrie-banner-dark.svg" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://omenworks.dev/"><strong>omenworks.dev</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/cowrie/releases/tag/v1.3.1">Release v1.3.1</a> &nbsp;&middot;&nbsp;
  <a href="https://omenworks.dev/benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/cowrie/blob/main/SPEC.md">Wire Spec</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/cowrie/blob/main/docs/SECURITY.md">Security</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/cowrie/blob/main/CHANGELOG.md">Changelog</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/wshard">W-SHARD (Physical AI)</a>
</p>

---

# Cowrie (`v1.3.1`)

**The canonical binary runtime for live AI systems — verified KV & feature StatePages (`vLLM V4`, `llama.cpp`, `W-SHARD`), `98%–100%` KV prefix reuse (`A2-Split`), `S3` semantic capsules, cryptographic capability & provenance enforcement, tiered Autonomy Leases, and offline audit verification in one zero-dependency Rust/WASM core.**

```bash
pip install cowrie-ai==1.3.1
```

---

## Proven Performance & Security

Every number below is measured on real hardware with committed JSON receipts:

| Capability | Hardware & Stack | Measured Result | Receipt |
|---|---|---|---|
| **Canonical Wire & `A2-Split`** | Ryzen 7 7700X · 5 LLMs (`llama.cpp` + `vLLM 0.34.0`) | **`169.8 ns`** zero-alloc C verify · **`98.2%–100.0%`** syntactic KV prefix hit (**`85.1%–99.1%`** w/ volatile timestamp split), **`7.0–12.4×`** faster prefill | [`hardening`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_v1_1_hardening.json) · [`a2-multi`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_exp_b2_a2_multi_engine.json) · [`a3-prefix`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_exp_a3_canonical_prefix.json) |
| **Edge KV StatePages (`Profile E`)** | RTX 3090 · `llama.cpp` · `32K → 250K` | **`12.1× → 59.0×`** cold E2E-64 (**`73×`** warm · **`76.7× → 175.6×`** TTFT), `KL=0.00`, **`100%`** parity | [`edge-32k-250k`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_reframe_edge_32k_250k_3090.json) |
| **Cloud KV StatePages (`Profile C`)** | NVIDIA Blackwell · `vLLM 0.34.0` V4 · `32K` | **`5.91×`** `Llama-3.3-70B-AWQ` (`64/64`) · **`3.30×`** `GLM-4.5-Air` (`3/3` QA) · **`3.15×`** `Mixtral-46.7B` (`64/64`) | [`cloud-big-moe`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_reframe_cloud_big_moe_blackwell.json) |
| **Physical-AI Feature Cache & Audit** | NVIDIA H100 80GB · [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard) | **`1,790.0×`** verified `CWSP` reads vs live H.264 decode (**`31.47×`** warm Stage 1 rerun) · **`3/3`** tamper/drift probes blocked · **`16.6 KB`** offline `CWRF` audit | [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard) |
| **`S3` Semantic Capsules** | Cross-model context handoff | **`~2 KB`** wire vs `907 MB` raw KV · **`100%`** accuracy (`Qwen2.5-14B → 1.5B`, `4K`/`32K`) · **`+100 pp`** beyond worker context window | [`RUN-INDEX.json`](https://github.com/OmenWorks/cowrie/blob/main/receipts/RUN-INDEX.json) |
| **Capability V2 & Autonomy Leases** | Adversarial multi-turn security suite | **`12/12`** attack classes, **`205/205`** attacks blocked · Ed25519 single-use capabilities · T0/T1/T2 leases w/ content-addressed rollback | [`security-v1.3`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_security_v1_3_summary.json) · [`SPEC.md`](https://github.com/OmenWorks/cowrie/blob/main/SPEC.md) |
| **Formal Proofs & Zero-Import WASM** | Lean 4 + Rust + V8 / Node v22 | **`40`** Lean 4 theorems (`leanchecker --fresh`) · **`753`**-case differential harness (`0` disagreements) · **`135.2 KiB`** gzipped WASM (`0.42 ms` warm, `1.91 µs` verify+CID) | [`formal-lean`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_v1_2_formal_lean.json) · [`wasm-binaries`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_v1_3_wasm_and_binaries.json) |

---

## Core Capabilities

Cowrie ships **one zero-dependency canonical core** (`libcowrie_core`, `cowrie` CLI, `cowrie_core.wasm`) with tailored Edge (`Profile E`) and Cloud (`Profile C`) runtime presets:

- **Canonical `COWR` Wire & `CWRF` Merkle Shards:** Bijective, key-order-invariant binary frames with 34-byte SHA-256 multihash CIDs and 16 KB-aligned RFC 6962 Merkle proofs.
- **Zero-Overhead Prefix Caching (`A2-Split`):** Canonicalizes tool schemas and isolates volatile metadata trailers so `vLLM`, `llama.cpp`, and API prompt caches achieve up to `100%` syntactic KV hit rates with zero extra turns.
- **Cryptographically Verified StatePages (`CWSP`):** 16 KB SHA-NI-verified KV and feature pages pinned to `(doc_cid, runtime_id, model_sha)`. Accelerates long-context LLM serving (`vLLM V4`, `llama.cpp`), diffusion pipelines (`Diffusers`, `ComfyUI`), and robotics vision backbones (`W-SHARD`) while rejecting bit-rot and model-version drift automatically.
- **Cross-Model `S3` Semantic Capsules:** Compresses `907 MB` raw KV caches into `~2 KB` portable, taint-preserving capsules for handing long-context state from frontier models to fast edge workers.
- **Sticky Provenance & Capability V2 (`COWRIE_CAP_V2`):** Out-of-band `0x80` taint tracking, single-use Ed25519 capabilities bound to `(cid, action, tool, canonical_args_hash, destination, session_id, expiry, nonce)`, session taint roots (`COWRIE_TAINT_SET_V1`), durable `CWNL0002` nonce ledgers, symlink-safe path policies, and pinned MCP `tools/list` rug-pull detection (`-32025`).
- **Tiered Autonomy Leases (`COWRIE_LEASE_V1`):** Replace repetitive per-call approval modals with cryptographically bounded delegation — **T0** observe, **T1** reversible workspace writes with automatic content-addressed snapshots & `cowrie lease rollback`, and **T2** high-risk external/exec actions gated by short-lived co-signatures (`<= 300 s`), durable budgets, and revocation lists.
- **100% Offline Audit Verification (`cowrie verify-bundle`):** Independently verify `.cwwal` hash chains, root-signed `TrustBundle` key lifecycles, and `CWRF` EvidenceBundles with zero network, Python, or GPU required.

### Deployment Profiles (`python/cowrie/profiles.py`)

| Capability | Profile E (`edge`) — Local Workstation & Robotics | Profile C (`cloud`) — Single-Node Multi-Tenant Serving |
|---|---|---|
| **KV / Feature StatePages** | Durable NVMe/`btrfs` (`fsync`), active from `>= 4K` context | High-throughput `/dev/shm` or dedicated NVMe, tuned for `>= 32K` long-context serving |
| **Prefix Cache Optimization** | `A2-Split` + `S3` capsules + targeted large-log retrieval (`>= 64 KB`) | `A2-Split` + `S3` capsules for maximum prompt-cache reuse |
| **Verification & Security** | Always-on `verify_hash`, durable `CWNL0002` nonce ledger, Autonomy Leases | Always-on `verify_hash`, stateless challenge-nonce or Durable Object verifier |

---

## Physical AI & Robotics Stack ([`OmenWorks/wshard`](https://github.com/OmenWorks/wshard))

Cowrie pairs cleanly with **[W-SHARD](https://github.com/OmenWorks/wshard)** across a single 64-character SHA-256 identity seam (**`W-SHARD episode_identity ≡ Cowrie doc_cid`**):

- **Plane 1 — [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard):** Sealed single-file `.wshard` episodes and `.wpack` cloud bundles with short-GOP `WVID` video seeks, strict `int64` nanosecond causal alignment, zero-duplication parent-bound overlays, and parallel data QA.
- **Plane 2 — [`OmenWorks/cowrie`](https://github.com/OmenWorks/cowrie):** 16 KB SHA-NI `CWSP` NVMe feature caches (`1,790×` faster than live H.264 decode, `31.47×` faster warm reruns, `3/3` tamper/drift checks blocked), sticky `0x84` taint + `EPI_ESTIMATED` governance for mixed web+robot pretraining (`10/10` DataComp-VLM H100 gates PASS), and `16.6 KB` offline-verifiable `CWRF` EvidenceBundles.

See [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard) and its committed H100 JSON receipts for end-to-end recipes.

---

## Quick Start

### Install from PyPI

```bash
pip install cowrie-ai==1.3.1
cowrie --help
python3 -c "import cowrie; print(cowrie.__version__)"
```

Prebuilt `manylinux_2_39_x86_64` wheels and source distributions (`sdist`, builds offline in `< 10 s` with Rust `cargo` on macOS, Windows, `aarch64`, and older Linux glibc) are published on [PyPI (`cowrie-ai==1.3.1`)](https://pypi.org/project/cowrie-ai/1.3.1/) and [GitHub Releases (`v1.3.1`)](https://github.com/OmenWorks/cowrie/releases/tag/v1.3.1).

### Autonomy Leases CLI

```bash
cowrie lease issue --help
cowrie lease verify --help
cowrie lease rollback --help
cowrie verify-bundle --help
```

### Build From Source & Run Test Suites

Builds default to `/tmp/cowrie-cargo-target` so the repository stays clean:

```bash
make test                                       # Rust core unit tests (31/31)
make conformance                                # C-ABI + 150 golden/fuzz vectors + Python oracle
make wasm                                       # Zero-import 135.2 KiB cowrie_core.wasm + V8 conformance
make abi-check && make adversarial              # 753-case differential harness
make connectors                                 # LangGraph, PydanticAI, OpenAI Agents, ComfyUI, Diffusers, LanceDB, Cloudflare Workers
python3 tests/test_vllm_kv_connector_unit.py    # vLLM V1/V4 connector + Profile E/C
python3 tests/test_security_v1_3_adversarial.py # Stateful multi-turn security suite (12/12 classes, 205/205 attacks)
python3 tests/test_autonomy_leases.py           # Tiered Autonomy Leases (T0/T1/T2, budgets, rollback)
python3 tests/test_evidence_bundle.py           # Offline cowrie verify-bundle + TrustBundle + .cwwal replay
```

---

## Ecosystem Integrations

Drop-in adapters live under [`adapters/`](https://github.com/OmenWorks/cowrie/tree/main/adapters): **vLLM V1/V4 (`CowrieKVConnectorV1`)**, **`llama.cpp`**, **W-SHARD (Physical AI)**, **MCP (`cowrie mcp-proxy`)**, **LangGraph**, **PydanticAI**, **OpenAI Agents SDK**, **ComfyUI**, **Hugging Face Diffusers**, **LanceDB**, **Cloudflare Workers**, and **Eureka Engine**.

---

## Documentation & Verification

- **Wire Spec & Security:** [`SPEC.md`](https://github.com/OmenWorks/cowrie/blob/main/SPEC.md) · [`docs/SECURITY.md`](https://github.com/OmenWorks/cowrie/blob/main/docs/SECURITY.md) · [`receipts/receipt_security_v1_3_summary.json`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_security_v1_3_summary.json)
- **Formal Proofs & Receipts:** [`formal/lean/`](https://github.com/OmenWorks/cowrie/tree/main/formal/lean) (`40` Lean 4 theorems) · [`receipts/RUN-INDEX.json`](https://github.com/OmenWorks/cowrie/blob/main/receipts/RUN-INDEX.json) · [`receipts/receipt_v1_3_wasm_and_binaries.json`](https://github.com/OmenWorks/cowrie/blob/main/receipts/receipt_v1_3_wasm_and_binaries.json)
- **Releases & Citation:** [`CHANGELOG.md`](https://github.com/OmenWorks/cowrie/blob/main/CHANGELOG.md) · [`CITATION.cff`](https://github.com/OmenWorks/cowrie/blob/main/CITATION.cff) · [GitHub Release `v1.3.1`](https://github.com/OmenWorks/cowrie/releases/tag/v1.3.1)

---

## OmenWorks

Built by **[Femi Adeniran](https://femiadeniran.com/)** at **[OmenWorks](https://omenworks.dev/)** (`Apache-2.0`):

- **Repositories:** [`OmenWorks/cowrie`](https://github.com/OmenWorks/cowrie) · [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard) · [`OmenWorks/shard`](https://github.com/OmenWorks/shard) · [`phenomenon0/eureka-engine`](https://github.com/phenomenon0/eureka-engine) ([live browser WebGPU runtime](https://phenomenon0.github.io/eureka-engine/))
- **Benchmarks & Writing:** [omenworks.dev](https://omenworks.dev/) · [omenworks.dev/benchmarks](https://omenworks.dev/benchmarks) · [omenworks.dev/estimator](https://omenworks.dev/estimator) · [Mostly Quantized](https://mostlyquantized.com/)
