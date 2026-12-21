#ifndef COWRIE_LEASE_H
#define COWRIE_LEASE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef COWRIE_BUF_DEFINED
#define COWRIE_BUF_DEFINED
typedef struct CowrieBuf {
    uint8_t* data;
    size_t   len;
    size_t   cap;
} CowrieBuf;
#endif

/* Free a CowrieBuf returned by any cowrie_lease_* FFI call. */
void cowrie_lease_buf_free(CowrieBuf buf);

/* Carbon Autonomy Leases (`COWRIE_LEASE_V1`) */
int cowrie_lease_v1_sign_json(
    const uint8_t* seed_32,
    const uint8_t* high_risk_seed_32_or_null,
    const uint8_t* spec_json_utf8,
    size_t         spec_json_len,
    CowrieBuf*     out_json
);

int cowrie_lease_v1_verify_json(
    const uint8_t* lease_pubkey_32,
    const uint8_t* high_risk_pubkey_32_or_null,
    const uint8_t* lease_json_utf8,
    size_t         lease_json_len,
    const uint8_t* expected_subject_utf8,
    size_t         expected_subject_len,
    uint64_t       now_unix_secs
);

/* Returns 0 (`OK`) with JSON `{"allowed_t1": false, ...}` in `out_json` on policy denial;
 * non-zero return codes indicate contract/UTF-8 argument errors. */
int cowrie_lease_check_path(
    const uint8_t* workspace_root_utf8,
    size_t         workspace_root_len,
    const uint8_t* raw_path_utf8,
    size_t         raw_path_len,
    const uint8_t* denied_globs_json_utf8,
    size_t         denied_globs_json_len,
    CowrieBuf*     out_json
);

#ifdef __cplusplus
}
#endif

#endif /* COWRIE_LEASE_H */
