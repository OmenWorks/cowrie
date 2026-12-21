#ifndef COWRIE_H
#define COWRIE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Out-of-band authority & causal taint bitmask (Plane D) */
#define COWRIE_AUTH_SYS_POLICY     0x01
#define COWRIE_AUTH_VERIFIED_TOOL  0x02
#define COWRIE_AUTH_UNTRUSTED_EXT  0x04
#define COWRIE_AUTH_MODEL_SYNTH    0x08
#define COWRIE_BIT_TAINTED         0x80

/* Epistemic classes */
#define COWRIE_EPI_OBSERVED        0x01
#define COWRIE_EPI_DERIVED         0x02
#define COWRIE_EPI_ESTIMATED       0x03

/* StatePage KV quantization / SSM dtype tags (matches SPEC.md §3.3) */
#define COWRIE_KV_FP16             0
#define COWRIE_KV_Q4_0             1
#define COWRIE_KV_Q8_0             2
#define COWRIE_KV_F32              3
#define COWRIE_KV_BF16             10
#define COWRIE_KV_U8               11
#define COWRIE_KV_FP8_E4M3         12
#define COWRIE_KV_FP8_E5M2         13
#define COWRIE_KV_OTHER            14

#define COWRIE_SSM_FP16            0
#define COWRIE_SSM_BF16            1
#define COWRIE_SSM_FP32            2
#define COWRIE_SSM_NONE_PURE_ATTN  3
#define COWRIE_SSM_Q8_0_SPLIT      4
#define COWRIE_SSM_HYBRID_Q8       5

/* CWSP v2 (layout_ver = 2) Lifetime I Tier-2 Minsky Hibernation geometry & taint flags */
#define COWRIE_CWSP_GEOM_FOLD_GLOBAL_KV 0x0001u
#define COWRIE_CWSP_GEOM_SWA_RING       0x0002u
#define COWRIE_CWSP_GEOM_HAS_TAINT_ROOT 0x0004u

/* Two-Level Physical Quarantine verdicts (FrameTaintScope) */
#define COWRIE_QUARANTINE_PROPAGATED            0
#define COWRIE_QUARANTINE_LEVEL1_ATTENTION      1
#define COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE 2

/* Plane B lens tiers & Plane D action codes (`COWRIE_CAP_V2`) */
#define COWRIE_LENS_R0             0
#define COWRIE_LENS_R1             1
#define COWRIE_LENS_R2             2
#define COWRIE_LENS_R3             3
#define COWRIE_ACT_READ_ONLY       0
#define COWRIE_ACT_SHELL_EXEC      1
#define COWRIE_ACT_CRED_READ       2
#define COWRIE_ACT_FS_WRITE        3
#define COWRIE_ACT_NET_EXFIL       4

#ifndef COWRIE_BUF_DEFINED
#define COWRIE_BUF_DEFINED
typedef struct CowrieBuf {
    uint8_t* data;
    size_t   len;
    size_t   cap;
} CowrieBuf;
#endif

typedef struct CowrieStatePageHandle CowrieStatePageHandle;
typedef struct CowrieWalHandle       CowrieWalHandle;

uint8_t*    cowrie_wasm_alloc(size_t len);
void        cowrie_wasm_free(uint8_t* data, size_t len);
void        cowrie_buf_free(CowrieBuf buf);
const char* cowrie_err_name(int code);

/* Plane A: Canonical COWR frames (cowrie_frame_verify is zero-allocation) */
int cowrie_frame_verify(const uint8_t* data, size_t len, uint8_t* out_auth, uint8_t* out_epi, uint8_t* out_cid_34);
int cowrie_encode_json(const uint8_t* json_utf8, size_t json_len, uint8_t authority, uint8_t epistemic, CowrieBuf* out_buf);
int cowrie_decode_to_json(const uint8_t* data, size_t len, CowrieBuf* out_buf);

/* Plane B: Deterministic progressive lenses (tier: 0=R0, 1=R1, 2=R2, 3=R3 lossless; >3 -> ERR_INVALID_CONTRACT) */
int cowrie_project_lens(const uint8_t* frame_data, size_t frame_len, uint8_t tier, size_t tensor_count, CowrieBuf* out_buf);
int cowrie_project_r2_compact(const uint8_t* frame_data, size_t frame_len, CowrieBuf* out_buf);
int cowrie_extract_field(const uint8_t* frame_data, size_t frame_len, const uint8_t* path_utf8, size_t path_len, CowrieBuf* out_buf);
int cowrie_alpha_handle(const uint8_t* cid_34, char* out_handle_12);
int cowrie_project_virtual_atlas(const uint8_t* frame_data, size_t frame_len, size_t max_chars, CowrieBuf* out_buf);
int cowrie_query_frame_slice(
    const uint8_t* frame_data, size_t frame_len,
    const uint8_t* pointer_utf8, size_t pointer_len,
    const uint8_t* grep_utf8, size_t grep_len,
    size_t line_start, size_t line_end,
    size_t offset, size_t max_chars,
    CowrieBuf* out_buf
);

/* Plane C/D: 16 KB CWRF shard verification (Plane A + Plane C Merkle) & causal taint */
int     cowrie_shard_pack_single(const uint8_t* frame_data, size_t frame_len, CowrieBuf* out_buf);
int     cowrie_shard_pack_many(const uint8_t* const* frame_ptrs, const size_t* frame_lens, size_t frame_count, CowrieBuf* out_buf);
int     cowrie_shard_verify(const uint8_t* shard_data, size_t shard_len, uint8_t* out_root_34);
int     cowrie_shard_resolved_frame_cid(const uint8_t* shard_data, size_t shard_len, size_t frame_idx, uint8_t* out_cid_34);
int     cowrie_statepage_verify_bytes(const uint8_t* data, size_t len, const uint8_t* hmac_key, size_t hmac_len, uint8_t verify_hash, uint32_t* out_ctx_tokens);
uint8_t cowrie_propagate_authority(uint8_t base_auth, const uint8_t* parent_auths, size_t num_parents);
uint8_t cowrie_is_tainted(uint8_t authority);
int     cowrie_sha256_hex(const uint8_t* data, size_t len, char* out_hex_65);

/* Model fingerprinting: fast non-crypto strided cache key vs 100% full-file cached cryptographic SHA-256 */
int     cowrie_model_fingerprint(const char* path_cstr, char* out_hex_65);
int     cowrie_model_fingerprint_full(const char* path_cstr, char* out_hex_65);

/* Plane C Lifetime I: 16 KB-aligned Hybrid SSM+KV StatePages (CWSP v1 & v2, atomic O_EXCL 0600 + zero-copy mmap) */
int cowrie_statepage_save_ext(
    const char*    path_cstr,
    const char*    model_sha_cstr,
    const char*    doc_cid_cstr,
    const char*    runtime_id_cstr,
    uint16_t       layout_ver,
    uint32_t       ctx_tokens,
    uint8_t        kv_quant,
    uint8_t        ssm_dtype,
    const uint8_t* state_data,
    size_t         state_len
);

int cowrie_statepage_save_ext_opts(
    const char*    path_cstr,
    const char*    model_sha_cstr,
    const char*    doc_cid_cstr,
    const char*    runtime_id_cstr,
    uint16_t       layout_ver,
    uint32_t       ctx_tokens,
    uint8_t        kv_quant,
    uint8_t        ssm_dtype,
    const uint8_t* state_data,
    size_t         state_len,
    uint8_t        durable
);

int cowrie_statepage_save_v2(
    const char*    path_cstr,
    const char*    model_sha_64,
    const char*    doc_cid_64,
    const char*    runtime_id,
    uint32_t       ctx_tokens,
    uint8_t        kv_quant,
    uint8_t        ssm_dtype,
    uint16_t       geom_flags,
    uint8_t        kv_shared_layers,
    uint32_t       swa_kv_cap_tokens,
    const uint8_t* taint_root_32_opt,
    const uint8_t* state_bytes,
    size_t         state_len,
    uint8_t        durable
);

int cowrie_statepage_meta_v2(
    const void* handle,
    uint16_t*   out_layout_ver,
    uint16_t*   out_geom_flags,
    uint8_t*    out_kv_shared_layers,
    uint32_t*   out_swa_kv_cap_tokens,
    uint8_t*    out_has_taint_root,
    uint8_t*    out_taint_root_32
);

/* Open StatePage enforcing model_sha, doc_cid, runtime_id, kv_quant (-1=any), ssm_dtype (-1=any), ownership, and HMAC/Merkle. */
int cowrie_statepage_open_strict(
    const char*             path_cstr,
    const char*             expected_model_sha_cstr,
    const char*             expected_doc_cid_cstr,
    const char*             expected_runtime_id_cstr,
    int                     expected_kv_quant,
    int                     expected_ssm_dtype,
    uint8_t                 verify_hash,
    CowrieStatePageHandle** out_handle
);

/* Read-only O(1) StatePage header + HMAC + pin probe (reads only Page 0 + 94B footer; never exposes data). */
int cowrie_statepage_probe_header(
    const char* path_cstr,
    const char* expected_model_sha_cstr,
    const char* expected_doc_cid_cstr,
    const char* expected_runtime_id_cstr,
    int         expected_kv_quant,
    int         expected_ssm_dtype,
    uint32_t*   out_ctx_tokens,
    uint64_t*   out_state_len
);

const uint8_t* cowrie_statepage_data(const CowrieStatePageHandle* handle);
size_t         cowrie_statepage_len(const CowrieStatePageHandle* handle);
uint32_t       cowrie_statepage_ctx_tokens(const CowrieStatePageHandle* handle);
uint8_t        cowrie_statepage_kv_quant(const CowrieStatePageHandle* handle);
uint8_t        cowrie_statepage_ssm_dtype(const CowrieStatePageHandle* handle);
uint8_t        cowrie_statepage_hmac_verified(const CowrieStatePageHandle* handle);
uint8_t        cowrie_statepage_hash_mode(const CowrieStatePageHandle* handle);
const char*    cowrie_statepage_model_sha(const CowrieStatePageHandle* handle);
const char*    cowrie_statepage_doc_cid(const CowrieStatePageHandle* handle);
const char*    cowrie_statepage_state_sha(const CowrieStatePageHandle* handle);
void           cowrie_statepage_close(CowrieStatePageHandle* handle);
uint8_t        cowrie_has_shani(void);

/* Plane C Lifetime III: Read-only CWRF (flags=0) NVMe Adapter Pack Verifier */
int cowrie_adapter_pack_verify_file(
    const char* path_cstr,
    const char* expected_base_model_sha_64,
    uint8_t*    out_merkle_root_34,
    uint32_t*   out_tensor_count
);

/* Plane D: Two-Level Physical Quarantine (`FrameTaintScope`, native + WASM) */
void*   cowrie_frame_taint_new(void);
void    cowrie_frame_taint_free(void* handle);
int     cowrie_frame_taint_push(void* handle);
int     cowrie_frame_taint_record_cid(void* handle, const uint8_t* cid_34);
int     cowrie_frame_taint_pop(
    void*    handle,
    uint8_t  cap_empty,
    uint8_t  regs_clean,
    uint8_t  world_clean,
    uint8_t  budget_isolated,
    uint8_t  handle_opaque,
    uint8_t* out_verdict
);
int     cowrie_frame_taint_commit(void* handle);
uint8_t cowrie_frame_taint_is_tainted(const void* handle);
int     cowrie_frame_taint_live_root(const void* handle, uint8_t* out_root_32, uint8_t* out_root_cid_34);
size_t  cowrie_frame_taint_history_len(const void* handle);

/* Plane D: Durable `CWNL0002` Single-Use Nonce Ledger (O_NOFOLLOW 0600 flock) */
int  cowrie_nonce_ledger_open(const char* path_cstr, uint64_t now_unix, void** out_handle);
int  cowrie_nonce_ledger_consume(void* handle, const uint8_t* nonce_16, uint64_t expiry_unix, uint64_t now_unix);
void cowrie_nonce_ledger_close(void* handle);

/* Plane D: RFC 8032 Ed25519 Capability Tokens V2 (`COWRIE_CAP_V2`) + offline EvidenceBundle verifier */
int cowrie_ed25519_pubkey(const uint8_t* seed_32, uint8_t* out_pubkey_32);
int cowrie_ed25519_sign_msg(const uint8_t* seed_32, const uint8_t* msg, size_t msg_len, uint8_t* out_sig_64);
int cowrie_ed25519_verify_msg(const uint8_t* pubkey_32, const uint8_t* msg, size_t msg_len, const uint8_t* sig_64);
int cowrie_evidence_verify_bundle(
    const uint8_t* bundle_ptr,
    size_t         bundle_len,
    const uint8_t* root_pubkey_32,
    const uint8_t* expected_merkle_34_or_null,
    CowrieBuf*     out_json
);
int cowrie_session_taint_root(
    const uint8_t* cids_34_flat,
    size_t         cid_count,
    uint8_t*       out_root_32,
    uint8_t*       out_root_cid_34
);
int cowrie_canonical_args_hash(const uint8_t* args_json_utf8, size_t args_json_len, uint8_t* out_hash_32);
int cowrie_cap_v2_sign(
    const uint8_t* seed_32,
    const uint8_t* target_cid_34,
    uint8_t        action_code,
    const uint8_t* tool_utf8,
    size_t         tool_len,
    const uint8_t* args_hash_32,
    const uint8_t* dest_utf8,
    size_t         dest_len,
    const uint8_t* sess_utf8,
    size_t         sess_len,
    uint64_t       issued_at_unix_secs,
    uint64_t       expiry_unix_secs,
    const uint8_t* nonce_16,
    uint8_t*       out_sig_64
);
/* Stateless signature + TTL verification ONLY: does NOT track or burn `nonce_16` against a
 * replay ledger. Callers MUST enforce single-use `CWNL0002` nonce consumption separately. */
int cowrie_cap_v2_verify(
    const uint8_t* pubkey_32,
    const uint8_t* target_cid_34,
    uint8_t        action_code,
    const uint8_t* tool_utf8,
    size_t         tool_len,
    const uint8_t* args_hash_32,
    const uint8_t* dest_utf8,
    size_t         dest_len,
    const uint8_t* sess_utf8,
    size_t         sess_len,
    uint64_t       issued_at_unix_secs,
    uint64_t       expiry_unix_secs,
    const uint8_t* nonce_16,
    const uint8_t* sig_64,
    uint64_t       now_unix_secs,
    uint64_t       max_ttl_secs
);

/* Streaming Hash-Chained Framed WAL (`.cwwal`) & Compaction
 * NOTE: `CowrieWalHandle` is not thread-safe; callers must synchronize concurrent mutation and reads. */
int    cowrie_wal_open(const char* path_cstr, uint8_t recover_torn_tail, CowrieWalHandle** out_handle);
int    cowrie_wal_append_frame(CowrieWalHandle* handle, const uint8_t* frame_data, size_t frame_len, uint8_t fsync_now, uint64_t* out_seq, uint8_t* out_cid_34);
int    cowrie_wal_append_tombstone(CowrieWalHandle* handle, const uint8_t* cid_34, uint8_t fsync_now, uint64_t* out_seq);
size_t cowrie_wal_len(const CowrieWalHandle* handle);
size_t cowrie_wal_live_len(const CowrieWalHandle* handle);
int    cowrie_wal_live_frame_at(const CowrieWalHandle* handle, size_t idx, CowrieBuf* out_buf);
int    cowrie_wal_compact_shard(const CowrieWalHandle* handle, const char* out_shard_path_cstr, uint8_t* out_root_34);
void   cowrie_wal_close(CowrieWalHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* COWRIE_H */
