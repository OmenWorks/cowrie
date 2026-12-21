//! C-ABI FFI surface (`libcowrie_core.so` / `cowrie.h`) for C++, CUDA (`llama.cpp`, `Eureka`),
//! Swift/Metal, and Python (`ctypes`) consumers linking directly against one audited Rust core.
//! Every `extern "C"` entrypoint is guarded by `catch_unwind` so panics never unwind across FFI.

#[cfg(unix)]
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(unix)]
use std::path::Path;
use std::ptr;

use crate::canonical::{
    decode_frame_strict, encode_frame, parse_json_to_value, value_to_compact_json,
    verify_frame_zero_alloc,
};
use crate::ed25519::{
    action_from_code, canonical_args_hash_json, ed25519_public_key, ed25519_sign,
    ed25519_verify_strict, CapabilityTokenV2,
};
#[cfg(unix)]
use crate::ed25519::NonceLedger;
use crate::evidence::verify_evidence_bundle_offline;
use crate::lens::{
    alpha_handle, extract_field_json, project_r0, project_r1, project_r2, project_r2_compact,
    project_r3, project_virtual_atlas, query_frame_slice,
};
use crate::sha256::{content_address, to_hex};
use crate::shard::{
    build_shard_16kb, resolved_frame_cid, verify_shard_and_localize, verify_statepage_bytes,
};
#[cfg(unix)]
use crate::shard::{
    fingerprint_model_file, fingerprint_model_file_full_cached, save_statepage_atomic_ext,
    save_statepage_v2_atomic, verify_adapter_pack_cwrf, MappedStatePage,
};
use crate::trust::{
    is_tainted, propagate_authority, FrameTaintScope, QUARANTINE_PROPAGATED,
};
#[cfg(unix)]
use crate::wal::WalStore;
use crate::CowrieError;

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

/// Opaque buffer owned by Rust; free with `cowrie_buf_free`.
#[repr(C)]
pub struct CowrieBuf {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl CowrieBuf {
    pub fn from_vec(mut v: Vec<u8>) -> Self {
        let b = Self {
            data: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        };
        std::mem::forget(v);
        b
    }

    pub fn from_string(s: String) -> Self {
        Self::from_vec(s.into_bytes())
    }

    pub fn empty() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

/// Allocate `len` zeroed, 8-byte aligned bytes in Rust/WASM linear memory (free with `cowrie_wasm_free`).
#[no_mangle]
pub extern "C" fn cowrie_wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return ptr::null_mut();
    }
    let Ok(layout) = std::alloc::Layout::from_size_align(len, 8) else {
        return ptr::null_mut();
    };
    unsafe { std::alloc::alloc_zeroed(layout) }
}

/// Free a buffer previously allocated by `cowrie_wasm_alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_wasm_free(data: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !data.is_null() && len > 0 {
            if let Ok(layout) = std::alloc::Layout::from_size_align(len, 8) {
                std::alloc::dealloc(data, layout);
            }
        }
    }));
}

/// Free a buffer returned by any `cowrie_*` FFI call.
#[no_mangle]
pub unsafe extern "C" fn cowrie_buf_free(buf: CowrieBuf) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            let _ = Vec::from_raw_parts(buf.data, buf.len, buf.cap);
        }
    }));
}

/// Map a `CowrieError` integer status code to its static `ERR_*` C-string name.
#[no_mangle]
pub extern "C" fn cowrie_err_name(code: c_int) -> *const c_char {
    let s: &'static [u8] = match code {
        0 => b"OK\0",
        1 => b"ERR_TRUNCATED\0",
        2 => b"ERR_BAD_MAGIC\0",
        3 => b"ERR_UNSUPPORTED_VER\0",
        4 => b"ERR_NON_CANONICAL_FLAGS\0",
        5 => b"ERR_NON_CANONICAL_VARINT\0",
        6 => b"ERR_NON_CANONICAL_INT\0",
        7 => b"ERR_NON_CANONICAL_UINT\0",
        8 => b"ERR_NON_CANONICAL_FLOAT\0",
        9 => b"ERR_DUPLICATE_KEY\0",
        10 => b"ERR_UNSORTED_DICT\0",
        11 => b"ERR_UNSORTED_MAP_KEYS\0",
        12 => b"ERR_INVALID_UTF8\0",
        13 => b"ERR_BAD_DICT_INDEX\0",
        14 => b"ERR_UNUSED_DICT_KEY\0",
        15 => b"ERR_RESERVED_TAG\0",
        16 => b"ERR_TRAILING_BYTES\0",
        17 => b"ERR_MAX_DEPTH\0",
        18 => b"ERR_ALLOC_LIMIT\0",
        19 => b"ERR_UNALIGNED_ARENA\0",
        20 => b"ERR_NON_ZERO_PAD\0",
        21 => b"ERR_CORRUPT_TRAILER\0",
        22 => b"ERR_ROOT_MISMATCH\0",
        23 => b"ERR_MODEL_MISMATCH\0",
        24 => b"ERR_STATEPAGE_HASH_MISMATCH\0",
        25 => b"ERR_TAINTED_EXECUTION_BLOCKED\0",
        26 => b"ERR_INVALID_JSON\0",
        27 => b"ERR_INVALID_CONTRACT\0",
        28 => b"ERR_IO\0",
        29 => b"ERR_KV_QUANT_MISMATCH\0",
        30 => b"ERR_SSM_DTYPE_MISMATCH\0",
        31 => b"ERR_RUNTIME_MISMATCH\0",
        32 => b"ERR_AUTH_MAC_MISMATCH\0",
        33 => b"ERR_INTERNAL\0",
        _ => b"ERR_UNKNOWN\0",
    };
    s.as_ptr() as *const c_char
}

/// Zero-allocation strict canonical `COWR` frame verifier. Returns 0 (`OK`) or exact `ERR_*` code.
#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_verify(
    data: *const u8,
    len: usize,
    out_auth: *mut u8,
    out_epi: *mut u8,
    out_cid_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if data.is_null() && len > 0 {
            return CowrieError::Truncated.code();
        }
        let slice = match ffi_slice_raw(data, len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match verify_frame_zero_alloc(slice) {
            Ok((authority, epistemic)) => {
                // Compute CID before writing output pointers so overlapping out_auth/out_epi cannot alias/mutate `slice`.
                let cid_opt = if !out_cid_34.is_null() {
                    Some(content_address(slice))
                } else {
                    None
                };
                if !out_auth.is_null() {
                    *out_auth = authority;
                }
                if !out_epi.is_null() {
                    *out_epi = epistemic;
                }
                if let Some(cid) = cid_opt {
                    ptr::copy_nonoverlapping(cid.as_ptr(), out_cid_34, 34);
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Encode a UTF-8 JSON string into a canonical `COWR` binary frame.
#[no_mangle]
pub unsafe extern "C" fn cowrie_encode_json(
    json_utf8: *const u8,
    json_len: usize,
    authority: u8,
    epistemic: u8,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (json_utf8.is_null() && json_len > 0) {
            return CowrieError::InvalidJson.code();
        }
        *out_buf = CowrieBuf::empty();
        let raw = match ffi_slice_raw(json_utf8, json_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let s = match std::str::from_utf8(raw) {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let val = match parse_json_to_value(s) {
            Ok(v) => v,
            Err(e) => return e.code(),
        };
        match encode_frame(&val, authority, epistemic) {
            Ok(wire) => {
                *out_buf = CowrieBuf::from_vec(wire);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Decode a strict canonical `COWR` frame into minified JSON UTF-8.
#[no_mangle]
pub unsafe extern "C" fn cowrie_decode_to_json(
    data: *const u8,
    len: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (data.is_null() && len > 0) {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let slice = match ffi_slice_raw(data, len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match decode_frame_strict(slice) {
            Ok(dec) => {
                *out_buf = CowrieBuf::from_string(value_to_compact_json(&dec.value));
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Project a canonical `COWR` frame into a deterministic lens (`tier`: 0=R0, 1=R1, 2=R2, 3=R3 lossless).
/// Any `tier > 3` fails closed with `ERR_INVALID_CONTRACT`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_project_lens(
    frame_data: *const u8,
    frame_len: usize,
    tier: u8,
    tensor_count: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (frame_data.is_null() && frame_len > 0) {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        if tier > 3 {
            return CowrieError::InvalidContract.code();
        }
        let slice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let dec = match decode_frame_strict(slice) {
            Ok(d) => d,
            Err(e) => return e.code(),
        };
        let rendered = match tier {
            0 => project_r0(slice, &dec, tensor_count),
            1 => project_r1(slice, &dec),
            2 => project_r2(slice, &dec),
            3 => project_r3(slice, &dec),
            _ => return CowrieError::InvalidContract.code(),
        };
        *out_buf = CowrieBuf::from_string(rendered);
        0
    })
}

/// Project a canonical `COWR` frame into the trust-tiered `R2-Compact` lens (B2-a):
/// clean `SYS_POLICY`/`VERIFIED_TOOL` frames receive a compact single-line header, while
/// untrusted, model-synthesized, or tainted frames fail closed to the full Mealy-escaped `R2` fence.
#[no_mangle]
pub unsafe extern "C" fn cowrie_project_r2_compact(
    frame_data: *const u8,
    frame_len: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (frame_data.is_null() && frame_len > 0) {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let slice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let dec = match decode_frame_strict(slice) {
            Ok(d) => d,
            Err(e) => return e.code(),
        };
        *out_buf = CowrieBuf::from_string(project_r2_compact(slice, &dec));
        0
    })
}

/// Strictly verify a `COWR` frame and extract the exact value at `path` (RFC 6901 `/a/0/b` or `a[0].b`)
/// as lossless typed JSON.
#[no_mangle]
pub unsafe extern "C" fn cowrie_extract_field(
    frame_data: *const u8,
    frame_len: usize,
    path_utf8: *const u8,
    path_len: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null()
            || (frame_data.is_null() && frame_len > 0)
            || (path_utf8.is_null() && path_len > 0)
        {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let fslice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let pslice = match ffi_slice_raw(path_utf8, path_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let path_str = match std::str::from_utf8(pslice) {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match extract_field_json(fslice, path_str) {
            Ok(rendered) => {
                *out_buf = CowrieBuf::from_string(rendered);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Format the deterministic 10-letter 47-bit `Alpha32` handle (`@abcdefghij`, 11 bytes + NUL)
/// from a 34-byte SHA-256 multihash CID.
#[no_mangle]
pub unsafe extern "C" fn cowrie_alpha_handle(
    cid_34: *const u8,
    out_handle_12: *mut c_char,
) -> c_int {
    ffi_code(|| {
        if cid_34.is_null() || out_handle_12.is_null() {
            return CowrieError::Truncated.code();
        }
        let cid: [u8; 34] = std::slice::from_raw_parts(cid_34, 34).try_into().unwrap();
        let handle = alpha_handle(&cid);
        let bytes = handle.as_bytes();
        if bytes.len() != 11 {
            return CowrieError::Internal.code();
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), out_handle_12 as *mut u8, 11);
        *out_handle_12.add(11) = 0;
        0
    })
}

/// Project a canonical `COWR` frame into a bounded pre-append virtualization atlas (`B2-b`),
/// automatically Mealy-fenced whenever the frame is untrusted or tainted.
#[no_mangle]
pub unsafe extern "C" fn cowrie_project_virtual_atlas(
    frame_data: *const u8,
    frame_len: usize,
    max_chars: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (frame_data.is_null() && frame_len > 0) {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let slice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let dec = match decode_frame_strict(slice) {
            Ok(d) => d,
            Err(e) => return e.code(),
        };
        let cap = if max_chars == 0 { 1800 } else { max_chars };
        *out_buf = CowrieBuf::from_string(project_virtual_atlas(slice, &dec, cap));
        0
    })
}

/// Bounded `cowrie_get` slice query over a canonical `COWR` frame (`pointer`, `grep`, 1-based
/// inclusive `line_start..=line_end`, char `offset`, `max_chars`). Pass `0` for omitted lengths
/// or `line_start == 0` when no line range is requested.
#[no_mangle]
pub unsafe extern "C" fn cowrie_query_frame_slice(
    frame_data: *const u8,
    frame_len: usize,
    pointer_utf8: *const u8,
    pointer_len: usize,
    grep_utf8: *const u8,
    grep_len: usize,
    line_start: usize,
    line_end: usize,
    offset: usize,
    max_chars: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null()
            || (frame_data.is_null() && frame_len > 0)
            || (pointer_utf8.is_null() && pointer_len > 0)
            || (grep_utf8.is_null() && grep_len > 0)
        {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let fslice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let ptr_opt = if pointer_len == 0 {
            None
        } else {
            let pbytes = match ffi_slice_raw(pointer_utf8, pointer_len) {
                Ok(s) => s,
                Err(e) => return e.code(),
            };
            let s = match std::str::from_utf8(pbytes) {
                Ok(v) => v,
                Err(_) => return CowrieError::InvalidUtf8.code(),
            };
            Some(s)
        };
        let grep_opt = if grep_len == 0 {
            None
        } else {
            let gbytes = match ffi_slice_raw(grep_utf8, grep_len) {
                Ok(s) => s,
                Err(e) => return e.code(),
            };
            let s = match std::str::from_utf8(gbytes) {
                Ok(v) => v,
                Err(_) => return CowrieError::InvalidUtf8.code(),
            };
            Some(s)
        };
        let lines_opt = if line_start > 0 {
            let end = if line_end > 0 { line_end } else { line_start.saturating_add(30) };
            Some((line_start, end))
        } else {
            None
        };
        let cap = if max_chars == 0 { 2400 } else { max_chars };
        match query_frame_slice(fslice, ptr_opt, grep_opt, lines_opt, offset, cap) {
            Ok(rendered) => {
                *out_buf = CowrieBuf::from_string(rendered);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Verify a `CWRF` shard buffer (both Plane A frames and Plane C tensor arenas).
#[no_mangle]
pub unsafe extern "C" fn cowrie_shard_verify(
    shard_data: *const u8,
    shard_len: usize,
    out_root_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if shard_data.is_null() && shard_len > 0 {
            return CowrieError::Truncated.code();
        }
        let slice = match ffi_slice_raw(shard_data, shard_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match verify_shard_and_localize(slice) {
            Ok(rep) => {
                if !out_root_34.is_null() {
                    ptr::copy_nonoverlapping(rep.computed_root.as_ptr(), out_root_34, 34);
                }
                if rep.ok { 0 } else { CowrieError::RootMismatch.code() }
            }
            Err(e) => e.code(),
        }
    })
}

/// Compute the repack-stable 34-byte resolved content identifier for `frame_idx` inside a verified `CWRF` shard,
/// committing to BOTH the frame descriptor CID and every referenced Plane C tensor's Merkle digest and length.
#[no_mangle]
pub unsafe extern "C" fn cowrie_shard_resolved_frame_cid(
    shard_data: *const u8,
    shard_len: usize,
    frame_idx: usize,
    out_cid_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if out_cid_34.is_null() || (shard_data.is_null() && shard_len > 0) {
            return CowrieError::Truncated.code();
        }
        let slice = match ffi_slice_raw(shard_data, shard_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match resolved_frame_cid(slice, frame_idx) {
            Ok(cid) => {
                ptr::copy_nonoverlapping(cid.as_ptr(), out_cid_34, 34);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Compute effective derived authority byte (sticky `BIT_TAINTED = 0x80` causal propagation).
#[no_mangle]
pub unsafe extern "C" fn cowrie_propagate_authority(
    base_auth: u8,
    parent_auths: *const u8,
    num_parents: usize,
) -> u8 {
    match catch_unwind(AssertUnwindSafe(|| {
        // [FORMAL-F12] Fail closed if caller supplies a NULL pointer with non-zero parent count.
        if parent_auths.is_null() && num_parents > 0 {
            return base_auth | crate::trust::BIT_TAINTED;
        }
        let parents = match ffi_slice_raw(parent_auths, num_parents) {
            Ok(s) => s,
            Err(_) => return base_auth | crate::trust::BIT_TAINTED,
        };
        propagate_authority(base_auth, parents)
    })) {
        Ok(a) => a,
        Err(_) => base_auth | crate::trust::BIT_TAINTED, // fail closed on panic
    }
}

#[no_mangle]
pub extern "C" fn cowrie_is_tainted(authority: u8) -> u8 {
    if is_tainted(authority) { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn cowrie_has_shani() -> u8 {
    if crate::sha256::has_hw_sha256() { 1 } else { 0 }
}

/// Pack a single canonical `COWR` frame into a 16 KB-aligned `CWRF` shard buffer in memory.
#[no_mangle]
pub unsafe extern "C" fn cowrie_shard_pack_single(
    frame_data: *const u8,
    frame_len: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null() || (frame_data.is_null() && frame_len > 0) {
            return CowrieError::Truncated.code();
        }
        *out_buf = CowrieBuf::empty();
        let fb = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let _ = match verify_frame_zero_alloc(fb) {
            Ok(x) => x,
            Err(e) => return e.code(),
        };
        let shard = build_shard_16kb(&[fb], &[], 0);
        *out_buf = CowrieBuf::from_vec(shard);
        0
    })
}

/// Pack multiple canonical `COWR` frames into a 16 KB-aligned `CWRF` shard buffer in memory.
#[no_mangle]
pub unsafe extern "C" fn cowrie_shard_pack_many(
    frame_ptrs: *const *const u8,
    frame_lens: *const usize,
    frame_count: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if out_buf.is_null()
            || frame_count == 0
            || frame_ptrs.is_null()
            || frame_lens.is_null()
        {
            return CowrieError::InvalidContract.code();
        }
        *out_buf = CowrieBuf::empty();
        let ptrs = match ffi_slice_raw(frame_ptrs, frame_count) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let lens = match ffi_slice_raw(frame_lens, frame_count) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let mut frames: Vec<&[u8]> = Vec::with_capacity(frame_count.min(4096));
        for i in 0..frame_count {
            if ptrs[i].is_null() && lens[i] > 0 {
                return CowrieError::Truncated.code();
            }
            let fb = match ffi_slice_raw(ptrs[i], lens[i]) {
                Ok(s) => s,
                Err(e) => return e.code(),
            };
            if let Err(e) = verify_frame_zero_alloc(fb) {
                return e.code();
            }
            frames.push(fb);
        }
        let shard = build_shard_16kb(&frames, &[], 0);
        *out_buf = CowrieBuf::from_vec(shard);
        0
    })
}

/// Verify an in-memory `StatePage` byte slice (`CWSP` + optional HMAC + 4 MiB Merkle payload).
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_verify_bytes(
    data: *const u8,
    len: usize,
    hmac_key: *const u8,
    hmac_len: usize,
    verify_hash: u8,
    out_ctx_tokens: *mut u32,
) -> c_int {
    ffi_code(|| {
        if data.is_null() && len > 0 {
            return CowrieError::Truncated.code();
        }
        // [FORMAL-F15] Fail closed if caller passes NULL hmac_key with non-zero hmac_len.
        if hmac_key.is_null() && hmac_len > 0 {
            return CowrieError::AuthMacMismatch.code();
        }
        // Fail-closed C-ABI contract: `verify_hash == 0` is unconditionally rejected.
        if verify_hash == 0 {
            return CowrieError::InvalidContract.code();
        }
        let slice = match ffi_slice_raw(data, len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let key_opt = if hmac_len > 0 {
            match ffi_slice_raw(hmac_key, hmac_len) {
                Ok(s) => Some(s),
                Err(e) => return e.code(),
            }
        } else {
            None
        };
        match verify_statepage_bytes(slice, key_opt, verify_hash != 0) {
            Ok(meta) => {
                if !out_ctx_tokens.is_null() {
                    *out_ctx_tokens = meta.ctx_tokens;
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

// =========================================================================
// UNIFIED MODEL FINGERPRINTING + STATEPAGE FFI (UNIX MMAP/FS)
// =========================================================================

#[cfg(unix)]
mod unix_sp_ffi {
use super::*;

pub struct CowrieStatePageHandle {
    inner: MappedStatePage,
    model_sha_c: CString,
    doc_cid_c: CString,
    state_sha_c: CString,
}

/// Fast non-cryptographic strided 64-hex model cache key (`file_size + 64 x 64 KiB windows`).
#[no_mangle]
pub unsafe extern "C" fn cowrie_model_fingerprint(
    path_cstr: *const c_char,
    out_hex_65: *mut c_char,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || out_hex_65.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match fingerprint_model_file(path) {
            Ok(hex) => {
                ptr::copy_nonoverlapping(hex.as_ptr(), out_hex_65 as *mut u8, 64);
                *(out_hex_65.add(64)) = 0;
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// 100% full-file cryptographic SHA-256 hex digest of a model file (`O_NOFOLLOW`), cached
/// process-wide by `(dev, ino, size, mtime_sec, mtime_nsec)`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_model_fingerprint_full(
    path_cstr: *const c_char,
    out_hex_65: *mut c_char,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || out_hex_65.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match fingerprint_model_file_full_cached(path) {
            Ok(hex) => {
                ptr::copy_nonoverlapping(hex.as_ptr(), out_hex_65 as *mut u8, 64);
                *(out_hex_65.add(64)) = 0;
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Extended atomic `StatePage` save binding `runtime_id` and `layout_ver`.
/// Fail-closed C-ABI contract: NULL or empty `runtime_id_cstr` is rejected (`ERR_INVALID_CONTRACT`)
/// so every C-ABI saved `StatePage` is strictly openable by `cowrie_statepage_open_strict`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_save_ext(
    path_cstr: *const c_char,
    model_sha_cstr: *const c_char,
    doc_cid_cstr: *const c_char,
    runtime_id_cstr: *const c_char,
    layout_ver: u16,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_data: *const u8,
    state_len: usize,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null()
            || model_sha_cstr.is_null()
            || doc_cid_cstr.is_null()
            || runtime_id_cstr.is_null()
            || (state_data.is_null() && state_len > 0)
        {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let model_sha = match CStr::from_ptr(model_sha_cstr).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let doc_cid = match CStr::from_ptr(doc_cid_cstr).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let runtime_id = match CStr::from_ptr(runtime_id_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let slice = match ffi_slice_raw(state_data, state_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match save_statepage_atomic_ext(
            path,
            model_sha,
            doc_cid,
            runtime_id,
            layout_ver,
            ctx_tokens,
            kv_quant,
            ssm_dtype,
            slice,
            None,
        ) {
            Ok(_) => 0,
            Err(e) => e.code(),
        }
    })
}

/// Extended atomic `StatePage` save with explicit `durable` flag (`1` = fsync file+dir, `0` = atomic rename without fsync).
/// Fail-closed C-ABI contract: NULL or empty `runtime_id_cstr` is rejected (`ERR_INVALID_CONTRACT`).
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_save_ext_opts(
    path_cstr: *const c_char,
    model_sha_cstr: *const c_char,
    doc_cid_cstr: *const c_char,
    runtime_id_cstr: *const c_char,
    layout_ver: u16,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    state_data: *const u8,
    state_len: usize,
    durable: u8,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null()
            || model_sha_cstr.is_null()
            || doc_cid_cstr.is_null()
            || runtime_id_cstr.is_null()
            || (state_data.is_null() && state_len > 0)
        {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let model_sha = match CStr::from_ptr(model_sha_cstr).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let doc_cid = match CStr::from_ptr(doc_cid_cstr).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let runtime_id = match CStr::from_ptr(runtime_id_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let slice = match ffi_slice_raw(state_data, state_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match crate::shard::save_statepage_atomic_ext_opts(
            path,
            model_sha,
            doc_cid,
            runtime_id,
            layout_ver,
            ctx_tokens,
            kv_quant,
            ssm_dtype,
            slice,
            None,
            durable != 0,
        ) {
            Ok(_) => 0,
            Err(e) => e.code(),
        }
    })
}

/// Atomically save a `CWSP v2` (`layout_ver = 2`, `plane_a_len = 308`) Lifetime I Tier-2
/// Minsky Hibernation StatePage committing to KV geometry and optional 32-byte session taint root.
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_save_v2(
    path_cstr: *const c_char,
    model_sha_64: *const c_char,
    doc_cid_64: *const c_char,
    runtime_id: *const c_char,
    ctx_tokens: u32,
    kv_quant: u8,
    ssm_dtype: u8,
    geom_flags: u16,
    kv_shared_layers: u8,
    swa_kv_cap_tokens: u32,
    taint_root_32_opt: *const u8,
    state_bytes: *const u8,
    state_len: usize,
    durable: u8,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null()
            || model_sha_64.is_null()
            || doc_cid_64.is_null()
            || runtime_id.is_null()
            || (state_bytes.is_null() && state_len > 0)
        {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let model_sha = match CStr::from_ptr(model_sha_64).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let doc_cid = match CStr::from_ptr(doc_cid_64).to_str() {
            Ok(s) => s,
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let rt = match CStr::from_ptr(runtime_id).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let slice = match ffi_slice_raw(state_bytes, state_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let taint_opt = if taint_root_32_opt.is_null() {
            None
        } else {
            let mut tr = [0u8; 32];
            tr.copy_from_slice(std::slice::from_raw_parts(taint_root_32_opt, 32));
            Some(tr)
        };
        match save_statepage_v2_atomic(
            path,
            model_sha,
            doc_cid,
            rt,
            ctx_tokens,
            kv_quant,
            ssm_dtype,
            geom_flags,
            kv_shared_layers,
            swa_kv_cap_tokens,
            taint_opt,
            slice,
            None,
            durable != 0,
        ) {
            Ok(_) => 0,
            Err(e) => e.code(),
        }
    })
}

/// Read `CWSP v2` (or zero-defaulted v1) geometry & taint-root metadata from an open StatePage handle.
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_meta_v2(
    handle: *const c_void,
    out_layout_ver: *mut u16,
    out_geom_flags: *mut u16,
    out_kv_shared_layers: *mut u8,
    out_swa_kv_cap_tokens: *mut u32,
    out_has_taint_root: *mut u8,
    out_taint_root_32: *mut u8,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let h = &*(handle as *const CowrieStatePageHandle);
        let m = &h.inner.meta;
        if !out_layout_ver.is_null() {
            *out_layout_ver = m.layout_ver;
        }
        if !out_geom_flags.is_null() {
            *out_geom_flags = m.geom_flags;
        }
        if !out_kv_shared_layers.is_null() {
            *out_kv_shared_layers = m.kv_shared_layers;
        }
        if !out_swa_kv_cap_tokens.is_null() {
            *out_swa_kv_cap_tokens = m.swa_kv_cap_tokens;
        }
        if !out_has_taint_root.is_null() {
            *out_has_taint_root = if m.has_taint_root { 1 } else { 0 };
        }
        if !out_taint_root_32.is_null() {
            ptr::copy_nonoverlapping(m.taint_root.as_ptr(), out_taint_root_32, 32);
        }
        0
    })
}

/// Strict StatePage opener enforcing `model_sha`, `doc_cid`, `runtime_id`, `kv_quant`, `ssm_dtype`, ownership, and HMAC/Merkle.
/// Fail-closed C-ABI contract: NULL or empty `expected_model_sha`, `expected_doc_cid`, `expected_runtime_id`,
/// or `verify_hash == 0` are unconditionally rejected with `ERR_INVALID_CONTRACT` (never silently defaulted).
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_open_strict(
    path_cstr: *const c_char,
    expected_model_sha_cstr: *const c_char,
    expected_doc_cid_cstr: *const c_char,
    expected_runtime_id_cstr: *const c_char,
    expected_kv_quant: c_int,
    expected_ssm_dtype: c_int,
    verify_hash: u8,
    out_handle: *mut *mut CowrieStatePageHandle,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || out_handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        *out_handle = ptr::null_mut();
        if verify_hash == 0
            || expected_model_sha_cstr.is_null()
            || expected_doc_cid_cstr.is_null()
            || expected_runtime_id_cstr.is_null()
        {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_model = match CStr::from_ptr(expected_model_sha_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_doc = match CStr::from_ptr(expected_doc_cid_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_rt = match CStr::from_ptr(expected_runtime_id_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        if !(-1..=255).contains(&expected_kv_quant) || !(-1..=255).contains(&expected_ssm_dtype) {
            return CowrieError::InvalidContract.code();
        }
        let exp_kvq = if expected_kv_quant < 0 { None } else { Some(expected_kv_quant as u8) };
        let exp_ssm = if expected_ssm_dtype < 0 { None } else { Some(expected_ssm_dtype as u8) };

        match MappedStatePage::open_verified_strict(
            path,
            Some(exp_model),
            Some(exp_doc),
            Some(exp_rt),
            exp_kvq,
            exp_ssm,
            None,
            true,
        ) {
            Ok(mapped) => {
                // Guaranteed NUL-free by `is_lower_hex_64` in `parse_statepage_meta_with_hmac`,
                // but still handled without `.unwrap()` for zero-panic FFI discipline.
                let Ok(model_sha_c) = CString::new(mapped.meta.model_sha.as_str()) else {
                    return CowrieError::InvalidContract.code();
                };
                let Ok(doc_cid_c) = CString::new(mapped.meta.doc_cid.as_str()) else {
                    return CowrieError::InvalidContract.code();
                };
                let Ok(state_sha_c) = CString::new(mapped.meta.state_sha.as_str()) else {
                    return CowrieError::InvalidContract.code();
                };
                let h = Box::new(CowrieStatePageHandle {
                    inner: mapped,
                    model_sha_c,
                    doc_cid_c,
                    state_sha_c,
                });
                *out_handle = Box::into_raw(h);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Read-only O(1) StatePage metadata + HMAC + pin probe (reads ONLY Page 0 + 94B EOF footer via `pread`).
/// NEVER mmaps or exposes payload bytes; intended strictly for scheduler cache-hit checks before
/// `cowrie_statepage_open_strict` performs full Merkle payload verification in the worker load path.
#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_probe_header(
    path_cstr: *const c_char,
    expected_model_sha_cstr: *const c_char,
    expected_doc_cid_cstr: *const c_char,
    expected_runtime_id_cstr: *const c_char,
    expected_kv_quant: c_int,
    expected_ssm_dtype: c_int,
    out_ctx_tokens: *mut u32,
    out_state_len: *mut u64,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null()
            || expected_model_sha_cstr.is_null()
            || expected_doc_cid_cstr.is_null()
            || expected_runtime_id_cstr.is_null()
        {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_model = match CStr::from_ptr(expected_model_sha_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_doc = match CStr::from_ptr(expected_doc_cid_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_rt = match CStr::from_ptr(expected_runtime_id_cstr).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        if !(-1..=255).contains(&expected_kv_quant) || !(-1..=255).contains(&expected_ssm_dtype) {
            return CowrieError::InvalidContract.code();
        }
        let exp_kvq = if expected_kv_quant < 0 { None } else { Some(expected_kv_quant as u8) };
        let exp_ssm = if expected_ssm_dtype < 0 { None } else { Some(expected_ssm_dtype as u8) };

        match crate::shard::probe_statepage_header_strict(
            path,
            Some(exp_model),
            Some(exp_doc),
            Some(exp_rt),
            exp_kvq,
            exp_ssm,
            None,
        ) {
            Ok(meta) => {
                if !out_ctx_tokens.is_null() {
                    *out_ctx_tokens = meta.ctx_tokens;
                }
                if !out_state_len.is_null() {
                    *out_state_len = meta.state_len;
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_data(handle: *const CowrieStatePageHandle) -> *const u8 {
    if handle.is_null() { return ptr::null(); }
    (*handle).inner.state_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_len(handle: *const CowrieStatePageHandle) -> usize {
    if handle.is_null() { return 0; }
    (*handle).inner.meta.state_len as usize
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_ctx_tokens(handle: *const CowrieStatePageHandle) -> u32 {
    if handle.is_null() { return 0; }
    (*handle).inner.meta.ctx_tokens
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_kv_quant(handle: *const CowrieStatePageHandle) -> u8 {
    if handle.is_null() { return 0; }
    (*handle).inner.meta.kv_quant
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_ssm_dtype(handle: *const CowrieStatePageHandle) -> u8 {
    if handle.is_null() { return 0; }
    (*handle).inner.meta.ssm_dtype
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_hmac_verified(handle: *const CowrieStatePageHandle) -> u8 {
    if handle.is_null() { return 0; }
    if (*handle).inner.meta.hmac_present { 1 } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_hash_mode(handle: *const CowrieStatePageHandle) -> u8 {
    if handle.is_null() { return 0; }
    (*handle).inner.meta.hash_mode
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_model_sha(handle: *const CowrieStatePageHandle) -> *const c_char {
    if handle.is_null() { return ptr::null(); }
    (*handle).model_sha_c.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_doc_cid(handle: *const CowrieStatePageHandle) -> *const c_char {
    if handle.is_null() { return ptr::null(); }
    (*handle).doc_cid_c.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_state_sha(handle: *const CowrieStatePageHandle) -> *const c_char {
    if handle.is_null() { return ptr::null(); }
    (*handle).state_sha_c.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_statepage_close(handle: *mut CowrieStatePageHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            let _ = Box::from_raw(handle);
        }
    }));
}

/// Verify a Lifetime III read-only `CWRF` (`flags == 0`) NVMe Adapter Pack on disk (`O_NOFOLLOW`,
/// full SHA-NI 4 MiB Merkle over every Plane C tensor, Frame 0 `kind == "cowrie.adapter_pack.v1"`,
/// `base_model_sha == expected_base_model_sha_64`, and `TAG_TENSOR_REF` contracts).
#[no_mangle]
pub unsafe extern "C" fn cowrie_adapter_pack_verify_file(
    path_cstr: *const c_char,
    expected_base_model_sha_64: *const c_char,
    out_merkle_root_34: *mut u8,
    out_tensor_count: *mut u32,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || expected_base_model_sha_64.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        let exp_sha = match CStr::from_ptr(expected_base_model_sha_64).to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match verify_adapter_pack_cwrf(path, exp_sha) {
            Ok((root, tensor_count)) => {
                if !out_merkle_root_34.is_null() {
                    ptr::copy_nonoverlapping(root.as_ptr(), out_merkle_root_34, 34);
                }
                if !out_tensor_count.is_null() {
                    *out_tensor_count = tensor_count;
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Open or create a durable `0600` `O_NOFOLLOW` `CWNL0002` single-use nonce ledger protected by `flock`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_nonce_ledger_open(
    path_cstr: *const c_char,
    now_unix: u64,
    out_handle: *mut *mut c_void,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || out_handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        *out_handle = ptr::null_mut();
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) if !s.is_empty() => Path::new(s),
            Ok(_) => return CowrieError::InvalidContract.code(),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match NonceLedger::open_durable_at(path, now_unix) {
            Ok(nl) => {
                *out_handle = Box::into_raw(Box::new(nl)) as *mut c_void;
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Atomically consume a 16-byte nonce in the durable `CWNL0002` ledger (fails closed with
/// `ERR_AUTH_MAC_MISMATCH` on replay or all-zero nonce).
#[no_mangle]
pub unsafe extern "C" fn cowrie_nonce_ledger_consume(
    handle: *mut c_void,
    nonce_16: *const u8,
    expiry_unix: u64,
    now_unix: u64,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || nonce_16.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let nl = &mut *(handle as *mut NonceLedger);
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(std::slice::from_raw_parts(nonce_16, 16));
        match nl.consume_at(nonce, expiry_unix, now_unix) {
            Ok(()) => 0,
            Err(e) => e.code(),
        }
    })
}

/// Close and free a `CWNL0002` nonce ledger handle opened by `cowrie_nonce_ledger_open`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_nonce_ledger_close(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            let _ = Box::from_raw(handle as *mut NonceLedger);
        }
    }));
}

} // mod unix_sp_ffi
#[cfg(unix)]
pub use unix_sp_ffi::*;

/// Helper: SHA-256 hex of arbitrary bytes (64 hex chars + NUL written into `out_hex_65`).
#[no_mangle]
pub unsafe extern "C" fn cowrie_sha256_hex(data: *const u8, len: usize, out_hex_65: *mut c_char) -> c_int {
    ffi_code(|| {
        if out_hex_65.is_null() || (data.is_null() && len > 0) {
            return CowrieError::Truncated.code();
        }
        let slice = match ffi_slice_raw(data, len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let hex = to_hex(&crate::sha256::sha256(slice));
        ptr::copy_nonoverlapping(hex.as_ptr(), out_hex_65 as *mut u8, 64);
        *(out_hex_65.add(64)) = 0;
        0
    })
}

// =========================================================================
// TWO-LEVEL PHYSICAL QUARANTINE (`FrameTaintScope`) C-ABI (NATIVE + WASM)
// =========================================================================

#[no_mangle]
pub extern "C" fn cowrie_frame_taint_new() -> *mut c_void {
    match catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(FrameTaintScope::new())) as *mut c_void
    })) {
        Ok(p) => p,
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_free(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            let _ = Box::from_raw(handle as *mut FrameTaintScope);
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_push(handle: *mut c_void) -> c_int {
    ffi_code(|| {
        if handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let scope = &mut *(handle as *mut FrameTaintScope);
        match scope.push() {
            Ok(_) => 0,
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_record_cid(
    handle: *mut c_void,
    cid_34: *const u8,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || cid_34.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let scope = &mut *(handle as *mut FrameTaintScope);
        let mut cid = [0u8; 34];
        cid.copy_from_slice(std::slice::from_raw_parts(cid_34, 34));
        scope.record_cid(cid);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_pop(
    handle: *mut c_void,
    cap_empty: u8,
    regs_clean: u8,
    world_clean: u8,
    budget_isolated: u8,
    handle_opaque: u8,
    out_verdict: *mut u8,
) -> c_int {
    ffi_code(|| {
        if !out_verdict.is_null() {
            *out_verdict = QUARANTINE_PROPAGATED;
        }
        if handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let scope = &mut *(handle as *mut FrameTaintScope);
        match scope.pop(
            cap_empty != 0,
            regs_clean != 0,
            world_clean != 0,
            budget_isolated != 0,
            handle_opaque != 0,
        ) {
            Ok(v) => {
                if !out_verdict.is_null() {
                    *out_verdict = v as u8;
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_commit(handle: *mut c_void) -> c_int {
    ffi_code(|| {
        if handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let scope = &mut *(handle as *mut FrameTaintScope);
        match scope.commit() {
            Ok(()) => 0,
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_is_tainted(handle: *const c_void) -> u8 {
    match catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return 1; // fail closed on NULL handle
        }
        let scope = &*(handle as *const FrameTaintScope);
        if scope.is_tainted() { 1 } else { 0 }
    })) {
        Ok(b) => b,
        Err(_) => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_live_root(
    handle: *const c_void,
    out_root_32: *mut u8,
    out_root_cid_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || (out_root_32.is_null() && out_root_cid_34.is_null()) {
            return CowrieError::InvalidContract.code();
        }
        let scope = &*(handle as *const FrameTaintScope);
        let (root_32, root_cid_34) = scope.live_root();
        if !out_root_32.is_null() {
            ptr::copy_nonoverlapping(root_32.as_ptr(), out_root_32, 32);
        }
        if !out_root_cid_34.is_null() {
            ptr::copy_nonoverlapping(root_cid_34.as_ptr(), out_root_cid_34, 34);
        }
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_frame_taint_history_len(handle: *const c_void) -> usize {
    if handle.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let scope = &*(handle as *const FrameTaintScope);
        scope.history_len()
    }))
    .unwrap_or(0)
}

// =========================================================================
// ED25519 CAPABILITY V2, EVIDENCE BUNDLE, & FRAMED WAL C-ABI
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn cowrie_ed25519_pubkey(
    seed_32: *const u8,
    out_pubkey_32: *mut u8,
) -> c_int {
    ffi_code(|| {
        if seed_32.is_null() || out_pubkey_32.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let seed: &[u8; 32] = std::slice::from_raw_parts(seed_32, 32).try_into().unwrap();
        let pk = ed25519_public_key(seed);
        ptr::copy_nonoverlapping(pk.as_ptr(), out_pubkey_32, 32);
        0
    })
}

/// Sign an arbitrary domain-separated byte message using RFC 8032 Ed25519.
#[no_mangle]
pub unsafe extern "C" fn cowrie_ed25519_sign_msg(
    seed_32: *const u8,
    msg: *const u8,
    msg_len: usize,
    out_sig_64: *mut u8,
) -> c_int {
    ffi_code(|| {
        if seed_32.is_null() || out_sig_64.is_null() || (msg.is_null() && msg_len > 0) {
            return CowrieError::InvalidContract.code();
        }
        let seed: &[u8; 32] = std::slice::from_raw_parts(seed_32, 32).try_into().unwrap();
        let slice = match ffi_slice_raw(msg, msg_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let sig = ed25519_sign(seed, slice);
        ptr::copy_nonoverlapping(sig.as_ptr(), out_sig_64, 64);
        0
    })
}

/// Strictly verify an RFC 8032 Ed25519 signature over an arbitrary domain-separated byte message.
#[no_mangle]
pub unsafe extern "C" fn cowrie_ed25519_verify_msg(
    pubkey_32: *const u8,
    msg: *const u8,
    msg_len: usize,
    sig_64: *const u8,
) -> c_int {
    ffi_code(|| {
        if pubkey_32.is_null() || sig_64.is_null() || (msg.is_null() && msg_len > 0) {
            return CowrieError::InvalidContract.code();
        }
        let pk: &[u8; 32] = std::slice::from_raw_parts(pubkey_32, 32).try_into().unwrap();
        let sig: &[u8; 64] = std::slice::from_raw_parts(sig_64, 64).try_into().unwrap();
        let slice = match ffi_slice_raw(msg, msg_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        if ed25519_verify_strict(pk, slice, sig) {
            0
        } else {
            CowrieError::AuthMacMismatch.code()
        }
    })
}

/// Offline-verify a portable `CWRF` `EvidenceBundle` shard against a pinned 32-byte tenant root
/// Ed25519 pubkey (and optional 34-byte expected Merkle root). Writes a JSON report to `*out_json`.
#[no_mangle]
pub unsafe extern "C" fn cowrie_evidence_verify_bundle(
    bundle_ptr: *const u8,
    bundle_len: usize,
    root_pubkey_32: *const u8,
    expected_merkle_34_or_null: *const u8,
    out_json: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if !out_json.is_null() {
            *out_json = CowrieBuf::empty();
        }
        if bundle_ptr.is_null() || bundle_len == 0 || root_pubkey_32.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let shard = match ffi_slice_raw(bundle_ptr, bundle_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let root_pk: &[u8; 32] = std::slice::from_raw_parts(root_pubkey_32, 32).try_into().unwrap();
        let exp_merkle = if expected_merkle_34_or_null.is_null() {
            None
        } else {
            let mut r = [0u8; 34];
            r.copy_from_slice(std::slice::from_raw_parts(expected_merkle_34_or_null, 34));
            Some(r)
        };
        match verify_evidence_bundle_offline(shard, root_pk, exp_merkle.as_ref()) {
            Ok(report) => {
                if !out_json.is_null() {
                    *out_json = CowrieBuf::from_string(report.to_json_string());
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Compute the deterministic 32-byte session taint root (`SHA-256("COWRIE_TAINT_SET_V1\0" || sorted_unique_cids)`)
/// and/or its 34-byte domain-separated CID (`0x53 0x20 || root_32`) over `cid_count` concatenated 34-byte CIDs.
#[no_mangle]
pub unsafe extern "C" fn cowrie_session_taint_root(
    cids_34_flat: *const u8,
    cid_count: usize,
    out_root_32: *mut u8,
    out_root_cid_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if cids_34_flat.is_null()
            || cid_count == 0
            || (out_root_32.is_null() && out_root_cid_34.is_null())
        {
            return CowrieError::InvalidContract.code();
        }
        let Some(total_bytes) = cid_count.checked_mul(34) else {
            return CowrieError::AllocLimit.code();
        };
        let raw = match ffi_slice_raw(cids_34_flat, total_bytes) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let mut cids = Vec::with_capacity(cid_count);
        for chunk in raw.chunks_exact(34) {
            let mut c = [0u8; 34];
            c.copy_from_slice(chunk);
            cids.push(c);
        }
        let root_32 = crate::ed25519::compute_session_taint_root(&cids);
        if !out_root_32.is_null() {
            ptr::copy_nonoverlapping(root_32.as_ptr(), out_root_32, 32);
        }
        if !out_root_cid_34.is_null() {
            let mut cid_34 = [0u8; 34];
            cid_34[0] = crate::ed25519::TAINT_SET_CID_PREFIX[0];
            cid_34[1] = crate::ed25519::TAINT_SET_CID_PREFIX[1];
            cid_34[2..34].copy_from_slice(&root_32);
            ptr::copy_nonoverlapping(cid_34.as_ptr(), out_root_cid_34, 34);
        }
        0
    })
}

/// Compute the canonical 32-byte SHA-256 hash of a tool's JSON arguments (stripping `_cowrie_*` control keys).
#[no_mangle]
pub unsafe extern "C" fn cowrie_canonical_args_hash(
    args_json_utf8: *const u8,
    args_json_len: usize,
    out_hash_32: *mut u8,
) -> c_int {
    ffi_code(|| {
        if out_hash_32.is_null() || (args_json_utf8.is_null() && args_json_len > 0) {
            return CowrieError::InvalidContract.code();
        }
        let slice = match ffi_slice_raw(args_json_utf8, args_json_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match canonical_args_hash_json(slice) {
            Ok(h) => {
                ptr::copy_nonoverlapping(h.as_ptr(), out_hash_32, 32);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Sign a Capability V2 token (`COWRIE_CAP_V2\0`) bound to target CID, action, tool name, canonical args hash,
/// destination/audience, session id, issued_at, short expiry, and single-use 16-byte nonce.
#[no_mangle]
pub unsafe extern "C" fn cowrie_cap_v2_sign(
    seed_32: *const u8,
    target_cid_34: *const u8,
    action_code: u8,
    tool_utf8: *const u8,
    tool_len: usize,
    args_hash_32: *const u8,
    dest_utf8: *const u8,
    dest_len: usize,
    sess_utf8: *const u8,
    sess_len: usize,
    issued_at_unix_secs: u64,
    expiry_unix_secs: u64,
    nonce_16: *const u8,
    out_sig_64: *mut u8,
) -> c_int {
    ffi_code(|| {
        if seed_32.is_null()
            || target_cid_34.is_null()
            || args_hash_32.is_null()
            || nonce_16.is_null()
            || out_sig_64.is_null()
            || tool_utf8.is_null()
            || tool_len == 0
            || dest_utf8.is_null()
            || dest_len == 0
            || sess_utf8.is_null()
            || sess_len == 0
        {
            return CowrieError::InvalidContract.code();
        }
        let Some(act) = action_from_code(action_code) else {
            return CowrieError::InvalidContract.code();
        };
        let tool_bytes = match ffi_slice_raw(tool_utf8, tool_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let dest_bytes = match ffi_slice_raw(dest_utf8, dest_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let sess_bytes = match ffi_slice_raw(sess_utf8, sess_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let Ok(tool) = std::str::from_utf8(tool_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(dest) = std::str::from_utf8(dest_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(sess) = std::str::from_utf8(sess_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let seed: &[u8; 32] = std::slice::from_raw_parts(seed_32, 32).try_into().unwrap();
        let mut cid = [0u8; 34];
        cid.copy_from_slice(std::slice::from_raw_parts(target_cid_34, 34));
        let mut ahash = [0u8; 32];
        ahash.copy_from_slice(std::slice::from_raw_parts(args_hash_32, 32));
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(std::slice::from_raw_parts(nonce_16, 16));
        match CapabilityTokenV2::sign(
            seed,
            cid,
            act,
            tool,
            ahash,
            dest,
            sess,
            issued_at_unix_secs,
            expiry_unix_secs,
            nonce,
        ) {
            Ok(tok) => {
                ptr::copy_nonoverlapping(tok.signature.as_ptr(), out_sig_64, 64);
                0
            }
            Err(e) => e.code(),
        }
    })
}

/// Strictly verify a Capability V2 token (`COWRIE_CAP_V2\0`) against all bound call parameters and TTL limits.
#[no_mangle]
pub unsafe extern "C" fn cowrie_cap_v2_verify(
    pubkey_32: *const u8,
    target_cid_34: *const u8,
    action_code: u8,
    tool_utf8: *const u8,
    tool_len: usize,
    args_hash_32: *const u8,
    dest_utf8: *const u8,
    dest_len: usize,
    sess_utf8: *const u8,
    sess_len: usize,
    issued_at_unix_secs: u64,
    expiry_unix_secs: u64,
    nonce_16: *const u8,
    sig_64: *const u8,
    now_unix_secs: u64,
    max_ttl_secs: u64,
) -> c_int {
    ffi_code(|| {
        if pubkey_32.is_null()
            || target_cid_34.is_null()
            || args_hash_32.is_null()
            || nonce_16.is_null()
            || sig_64.is_null()
            || tool_utf8.is_null()
            || tool_len == 0
            || dest_utf8.is_null()
            || dest_len == 0
            || sess_utf8.is_null()
            || sess_len == 0
        {
            return CowrieError::InvalidContract.code();
        }
        let Some(act) = action_from_code(action_code) else {
            return CowrieError::InvalidContract.code();
        };
        let tool_bytes = match ffi_slice_raw(tool_utf8, tool_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let dest_bytes = match ffi_slice_raw(dest_utf8, dest_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let sess_bytes = match ffi_slice_raw(sess_utf8, sess_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        let Ok(tool) = std::str::from_utf8(tool_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(dest) = std::str::from_utf8(dest_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let Ok(sess) = std::str::from_utf8(sess_bytes) else {
            return CowrieError::InvalidUtf8.code();
        };
        let pk: &[u8; 32] = std::slice::from_raw_parts(pubkey_32, 32).try_into().unwrap();
        let mut cid = [0u8; 34];
        cid.copy_from_slice(std::slice::from_raw_parts(target_cid_34, 34));
        let mut ahash = [0u8; 32];
        ahash.copy_from_slice(std::slice::from_raw_parts(args_hash_32, 32));
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(std::slice::from_raw_parts(nonce_16, 16));
        let mut sig = [0u8; 64];
        sig.copy_from_slice(std::slice::from_raw_parts(sig_64, 64));
        let tok = CapabilityTokenV2 {
            target_cid: cid,
            action: act,
            tool_name: tool.to_string(),
            args_hash: ahash,
            destination: dest.to_string(),
            session_id: sess.to_string(),
            issued_at_unix_secs,
            expiry_unix_secs,
            nonce,
            signature: sig,
        };
        match tok.verify(
            pk,
            &cid,
            act,
            tool,
            &ahash,
            dest,
            sess,
            now_unix_secs,
            max_ttl_secs,
        ) {
            Ok(()) => 0,
            Err(e) => e.code(),
        }
    })
}

#[cfg(unix)]
mod unix_wal_ffi {
use super::*;

pub struct CowrieWalHandle {
    inner: WalStore,
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_open(
    path_cstr: *const c_char,
    recover_torn_tail: u8,
    out_handle: *mut *mut CowrieWalHandle,
) -> c_int {
    ffi_code(|| {
        if path_cstr.is_null() || out_handle.is_null() {
            return CowrieError::InvalidContract.code();
        }
        *out_handle = ptr::null_mut();
        let path = match CStr::from_ptr(path_cstr).to_str() {
            Ok(s) => Path::new(s),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match WalStore::open(path, recover_torn_tail != 0) {
            Ok(w) => {
                *out_handle = Box::into_raw(Box::new(CowrieWalHandle { inner: w }));
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_append_frame(
    handle: *mut CowrieWalHandle,
    frame_data: *const u8,
    frame_len: usize,
    fsync_now: u8,
    out_seq: *mut u64,
    out_cid_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || (frame_data.is_null() && frame_len > 0) {
            return CowrieError::InvalidContract.code();
        }
        let slice = match ffi_slice_raw(frame_data, frame_len) {
            Ok(s) => s,
            Err(e) => return e.code(),
        };
        match (*handle).inner.append_frame(slice, fsync_now != 0) {
            Ok((seq, cid)) => {
                if !out_seq.is_null() {
                    *out_seq = seq;
                }
                if !out_cid_34.is_null() {
                    ptr::copy_nonoverlapping(cid.as_ptr(), out_cid_34, 34);
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_append_tombstone(
    handle: *mut CowrieWalHandle,
    cid_34: *const u8,
    fsync_now: u8,
    out_seq: *mut u64,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || cid_34.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let mut cid = [0u8; 34];
        cid.copy_from_slice(std::slice::from_raw_parts(cid_34, 34));
        match (*handle).inner.append_tombstone(&cid, fsync_now != 0) {
            Ok(seq) => {
                if !out_seq.is_null() {
                    *out_seq = seq;
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_len(handle: *const CowrieWalHandle) -> usize {
    if handle.is_null() { return 0; }
    (*handle).inner.len()
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_live_len(handle: *const CowrieWalHandle) -> usize {
    if handle.is_null() { return 0; }
    catch_unwind(AssertUnwindSafe(|| (*handle).inner.live_frames().len())).unwrap_or(0)
}

/// Copy the `idx`-th live (non-tombstoned) canonical frame from the WAL into `out_buf` (free with `cowrie_buf_free`).
#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_live_frame_at(
    handle: *const CowrieWalHandle,
    idx: usize,
    out_buf: *mut CowrieBuf,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || out_buf.is_null() {
            return CowrieError::InvalidContract.code();
        }
        *out_buf = CowrieBuf::empty();
        let live = (*handle).inner.live_frames();
        let Some(frame) = live.get(idx) else {
            return CowrieError::Truncated.code();
        };
        *out_buf = CowrieBuf::from_vec(frame.to_vec());
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_compact_shard(
    handle: *const CowrieWalHandle,
    out_shard_path_cstr: *const c_char,
    out_root_34: *mut u8,
) -> c_int {
    ffi_code(|| {
        if handle.is_null() || out_shard_path_cstr.is_null() {
            return CowrieError::InvalidContract.code();
        }
        let out_path = match CStr::from_ptr(out_shard_path_cstr).to_str() {
            Ok(s) => Path::new(s),
            Err(_) => return CowrieError::InvalidUtf8.code(),
        };
        match (*handle).inner.compact_to_shard(out_path) {
            Ok(root) => {
                if !out_root_34.is_null() {
                    ptr::copy_nonoverlapping(root.as_ptr(), out_root_34, 34);
                }
                0
            }
            Err(e) => e.code(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cowrie_wal_close(handle: *mut CowrieWalHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            let _ = Box::from_raw(handle);
        }
    }));
}

} // mod unix_wal_ffi
#[cfg(unix)]
pub use unix_wal_ffi::*;
