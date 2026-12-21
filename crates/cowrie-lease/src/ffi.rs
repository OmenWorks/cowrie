//! C-ABI FFI surface (`libcowrie_lease.so` / `cowrie_lease.h`) for Carbon Autonomy Leases (`COWRIE_LEASE_V1`).
//! Every `extern "C"` entrypoint is guarded by `catch_unwind` so panics never unwind across FFI.

use std::os::raw::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

use cowrie_core::ffi::CowrieBuf;
use cowrie_core::CowrieError;

#[inline]
fn ffi_code<F: FnOnce() -> c_int>(f: F) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => CowrieError::Internal.code(),
    }
}

/// Bounds- and alignment-checked `from_raw_parts` guard preventing `len * size_of::<T>() > isize::MAX`
/// or misaligned typed-pointer UB across the C-ABI boundary.
#[inline]
unsafe fn ffi_slice_raw<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], CowrieError> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(CowrieError::InvalidContract);
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CowrieError::AllocLimit)?;
    if byte_len > isize::MAX as usize {
        return Err(CowrieError::AllocLimit);
    }
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(CowrieError::InvalidContract);
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

/// Free a buffer returned by any `cowrie_lease_*` FFI call.
#[no_mangle]
pub unsafe extern "C" fn cowrie_lease_buf_free(buf: CowrieBuf) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            let _ = Vec::from_raw_parts(buf.data, buf.len, buf.cap);
        }
    }));
}

/// Sign a Carbon Autonomy Lease (`COWRIE_LEASE_V1`) from an unsigned JSON spec using Ed25519
/// (and a separate `COWRIE_LEASE_V1_HIGH_RISK\0` signature when `high_risk` is set).
#[no_mangle]
pub unsafe extern "C" fn cowrie_lease_v1_sign_json(
    seed_32: *const u8,
    high_risk_seed_32_or_null: *const u8,
    spec_json_utf8: *const u8,
    spec_json_len: usize,
    out_json: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if !out_json.is_null() {
            *out_json = CowrieBuf::empty();
        }
        if seed_32.is_null() || out_json.is_null() || spec_json_utf8.is_null() || spec_json_len == 0 {
            return CowrieError::InvalidContract.code();
        }
        let seed: &[u8; 32] = std::slice::from_raw_parts(seed_32, 32).try_into().unwrap();
        let hr_seed: Option<&[u8; 32]> = if high_risk_seed_32_or_null.is_null() {
            None
        } else {
            Some(
                std::slice::from_raw_parts(high_risk_seed_32_or_null, 32)
                    .try_into()
                    .unwrap(),
            )
        };
        let spec_bytes = match ffi_slice_raw(spec_json_utf8, spec_json_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let Ok(spec_str) = std::str::from_utf8(spec_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        match crate::sign_lease_v1_from_spec_json(seed, hr_seed, spec_str) {
            Ok(tok) => {
                *out_json = CowrieBuf::from_string(tok.to_json());
                0
            }
            Err(d) => d.cowrie_err.code(),
        }
    })
}

/// Strictly verify a signed Carbon Autonomy Lease (`COWRIE_LEASE_V1`) JSON against pubkey(s),
/// expected session subject, hard TTL ceilings, flags, and wall-clock timestamp.
#[no_mangle]
pub unsafe extern "C" fn cowrie_lease_v1_verify_json(
    lease_pubkey_32: *const u8,
    high_risk_pubkey_32_or_null: *const u8,
    lease_json_utf8: *const u8,
    lease_json_len: usize,
    expected_subject_utf8: *const u8,
    expected_subject_len: usize,
    now_unix_secs: u64,
) -> c_int {
    ffi_code(|| {
        if lease_pubkey_32.is_null()
            || lease_json_utf8.is_null()
            || lease_json_len == 0
            || expected_subject_utf8.is_null()
            || expected_subject_len == 0
        {
            return CowrieError::InvalidContract.code();
        }
        let pk: &[u8; 32] = std::slice::from_raw_parts(lease_pubkey_32, 32).try_into().unwrap();
        let hr_pk: Option<&[u8; 32]> = if high_risk_pubkey_32_or_null.is_null() {
            None
        } else {
            Some(
                std::slice::from_raw_parts(high_risk_pubkey_32_or_null, 32)
                    .try_into()
                    .unwrap(),
            )
        };
        let lease_bytes = match ffi_slice_raw(lease_json_utf8, lease_json_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let subj_bytes = match ffi_slice_raw(expected_subject_utf8, expected_subject_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let Ok(lease_str) = std::str::from_utf8(lease_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(subj_str) = std::str::from_utf8(subj_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let tok = match crate::LeaseTokenV1::from_json(lease_str) {
            Ok(t) => t,
            Err(e) => return e.code(),
        };
        match tok.verify(pk, hr_pk, subj_str, now_unix_secs, None) {
            Ok(()) => 0,
            Err(d) => d.cowrie_err.code(),
        }
    })
}

/// Resolve and classify a candidate write path against a host-pinned canonical workspace root,
/// refusing `..` traversal, symlink escapes, secret paths, and `denied_path_globs`, and flagging
/// T2 executable/config surfaces (`build.rs`, `Makefile`, `*.mk`, `.git/hooks/**`, `.mcp.json`, etc.).
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn cowrie_lease_check_path(
    workspace_root_utf8: *const u8,
    workspace_root_len: usize,
    raw_path_utf8: *const u8,
    raw_path_len: usize,
    denied_globs_json_utf8: *const u8,
    denied_globs_json_len: usize,
    out_json: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if !out_json.is_null() {
            *out_json = CowrieBuf::empty();
        }
        if out_json.is_null()
            || workspace_root_utf8.is_null()
            || workspace_root_len == 0
            || raw_path_utf8.is_null()
            || raw_path_len == 0
        {
            return CowrieError::InvalidContract.code();
        }
        let ws_bytes = match ffi_slice_raw(workspace_root_utf8, workspace_root_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let raw_bytes = match ffi_slice_raw(raw_path_utf8, raw_path_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let Ok(ws_str) = std::str::from_utf8(ws_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(raw_str) = std::str::from_utf8(raw_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let mut denied_globs: Vec<String> = Vec::new();
        if denied_globs_json_len > 0 {
            let dg_bytes = match ffi_slice_raw(denied_globs_json_utf8, denied_globs_json_len) {
                Ok(s) => s,
                Err(e) => return e.code(),
            };
            let Ok(dg_str) = std::str::from_utf8(dg_bytes) else {
                return CowrieError::InvalidUtf8.code();
            };
            let Ok(cowrie_core::canonical::Value::Array(arr)) =
                cowrie_core::canonical::parse_plain_json_to_value(dg_str)
            else {
                return CowrieError::InvalidContract.code();
            };
            for item in arr {
                if let Some(s) = item.as_str() {
                    denied_globs.push(s.to_string());
                } else {
                    return CowrieError::InvalidContract.code();
                }
            }
        }
        let pinned = match crate::host::pin_canonical_workspace_root(ws_str) {
            Ok(p) => p,
            Err(d) => {
                let obj = cowrie_core::canonical::Value::Map(vec![
                    ("allowed_t1".to_string(), cowrie_core::canonical::Value::Bool(false)),
                    ("code".to_string(), cowrie_core::canonical::Value::Str(d.code.to_string())),
                    ("detail".to_string(), cowrie_core::canonical::Value::Str(d.detail)),
                    ("reason".to_string(), cowrie_core::canonical::Value::Str(d.reason.to_string())),
                ]);
                *out_json = CowrieBuf::from_string(cowrie_core::canonical::value_to_plain_json(&obj));
                return 0;
            }
        };
        let obj = match crate::host::inspect_workspace_write_path(
            &pinned,
            raw_str,
            &denied_globs,
            &[],
            &[],
        ) {
            Ok((res, surf_opt)) => cowrie_core::canonical::Value::Map(vec![
                ("allowed_t1".to_string(), cowrie_core::canonical::Value::Bool(surf_opt.is_none())),
                ("canonical_rel".to_string(), cowrie_core::canonical::Value::Str(res.canonical_rel)),
                ("requested_rel".to_string(), cowrie_core::canonical::Value::Str(res.requested_rel)),
                (
                    "t2_surface".to_string(),
                    match surf_opt {
                        Some(s) => cowrie_core::canonical::Value::Str(s.to_string()),
                        None => cowrie_core::canonical::Value::Null,
                    },
                ),
            ]),
            Err(d) => cowrie_core::canonical::Value::Map(vec![
                ("allowed_t1".to_string(), cowrie_core::canonical::Value::Bool(false)),
                ("code".to_string(), cowrie_core::canonical::Value::Str(d.code.to_string())),
                ("detail".to_string(), cowrie_core::canonical::Value::Str(d.detail)),
                ("reason".to_string(), cowrie_core::canonical::Value::Str(d.reason.to_string())),
            ]),
        };
        *out_json = CowrieBuf::from_string(cowrie_core::canonical::value_to_plain_json(&obj));
        0
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn check_path_rejects_null_denied_globs_with_nonzero_len() {
        let ws_dir = std::env::temp_dir().join(format!(
            "cowrie_lease_ffi_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&ws_dir);
        std::fs::create_dir_all(&ws_dir).expect("create temp workspace");
        let ws = ws_dir.to_string_lossy().into_owned();
        let raw = "notes.txt";

        // (NULL, >0) must fail closed with InvalidContract, never silently drop denied_globs.
        let mut out_err = CowrieBuf::empty();
        let rc_err = unsafe {
            cowrie_lease_check_path(
                ws.as_ptr(),
                ws.len(),
                raw.as_ptr(),
                raw.len(),
                std::ptr::null(),
                17,
                &mut out_err,
            )
        };
        assert_eq!(rc_err, CowrieError::InvalidContract.code());
        assert!(out_err.data.is_null());
        assert_eq!(out_err.len, 0);
        assert_eq!(out_err.cap, 0);

        // (NULL, 0) remains valid as omitted optional denied_globs.
        let mut out_ok = CowrieBuf::empty();
        let rc_ok = unsafe {
            cowrie_lease_check_path(
                ws.as_ptr(),
                ws.len(),
                raw.as_ptr(),
                raw.len(),
                std::ptr::null(),
                0,
                &mut out_ok,
            )
        };
        assert_eq!(rc_ok, 0);
        assert!(!out_ok.data.is_null());
        let json = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(out_ok.data, out_ok.len))
                .expect("utf8 json")
                .to_string()
        };
        unsafe { cowrie_lease_buf_free(out_ok) };
        assert!(json.contains("\"allowed_t1\":true"), "unexpected json: {json}");

        let _ = std::fs::remove_dir_all(&ws_dir);
    }
}
