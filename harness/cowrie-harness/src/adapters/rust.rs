//! Native Rust adapter calling `cowrie_core::ffi`, `cowrie_core::canonical`,
//! and `WalStore` directly.

use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use cowrie_core::canonical::{decode_frame_strict, encode_frame};
use cowrie_core::ffi::{
    cowrie_frame_verify, cowrie_shard_verify, cowrie_statepage_verify_bytes,
};
use cowrie_core::wal::WalStore;

use crate::alloc_count::with_tracking_paused;
use crate::oracle::{EvalContext, Oracle, Outcome};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_container_path(ext: &str) -> PathBuf {
    let base = if Path::new("/dev/shm").is_dir() {
        PathBuf::from("/dev/shm")
    } else {
        std::env::temp_dir()
    };
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    base.join(format!("cowrie_harness_{}_{}.{}", std::process::id(), n, ext))
}

fn eval_file_backed<F>(bytes: &[u8], ext: &str, verify: F) -> Outcome
where
    F: FnOnce(&Path) -> Result<Option<[u8; 34]>, cowrie_core::CowrieError>,
{
    let p = temp_container_path(ext);
    if std::fs::write(&p, bytes).is_err() {
        let _ = std::fs::remove_file(&p);
        return Outcome::err(cowrie_core::CowrieError::IoError.code() as u32);
    }
    let res = verify(&p);
    let _ = std::fs::remove_file(&p);
    match res {
        Ok(cid) => Outcome::ok(cid, None),
        Err(e) => Outcome::err(e.code() as u32),
    }
}

pub struct RustOracle;

impl RustOracle {
    pub fn new() -> Self {
        Self
    }

    fn eval_statepage(&self, bytes: &[u8], hmac_key: Option<&[u8]>) -> Outcome {
        let mut ctx_tokens: u32 = 0;
        let (kptr, klen) = match hmac_key {
            Some(k) if !k.is_empty() => (k.as_ptr(), k.len()),
            _ => (ptr::null(), 0),
        };
        let rc = unsafe {
            cowrie_statepage_verify_bytes(
                bytes.as_ptr(),
                bytes.len(),
                kptr,
                klen,
                1,
                &mut ctx_tokens,
            )
        };
        if rc == 0 {
            Outcome::ok(None, None)
        } else {
            Outcome::err(rc as u32)
        }
    }

    fn eval_shard(&self, bytes: &[u8]) -> Outcome {
        let mut root = [0u8; 34];
        let rc = unsafe { cowrie_shard_verify(bytes.as_ptr(), bytes.len(), root.as_mut_ptr()) };
        if rc == 0 {
            Outcome::ok(Some(root), None)
        } else {
            Outcome::err(rc as u32)
        }
    }

    fn eval_wal(&self, bytes: &[u8]) -> Outcome {
        // Strict replay (recover_torn_tail = false) so truncations & corruptions fail closed.
        // Note: empty 0-byte WAL creates a fresh WAL header in `WalStore::open`; treat 0-byte input as Truncated.
        if bytes.is_empty() {
            return Outcome::err(cowrie_core::CowrieError::Truncated.code() as u32);
        }
        eval_file_backed(bytes, "cwwal", |p| {
            let _wal = WalStore::open(p, false)?;
            Ok(None)
        })
    }

    fn eval_frame(&self, bytes: &[u8]) -> Outcome {
        // Plane A COWR frame via zero-allocation FFI verifier (allocation-tracked!)
        let mut auth: u8 = 0;
        let mut epi: u8 = 0;
        let mut cid = [0u8; 34];
        let rc = unsafe {
            cowrie_frame_verify(
                bytes.as_ptr(),
                bytes.len(),
                &mut auth,
                &mut epi,
                cid.as_mut_ptr(),
            )
        };

        // Pause allocation tracking while checking decode_frame_strict lockstep & canonical re-encode.
        with_tracking_paused(|| {
            if rc == 0 {
                match decode_frame_strict(bytes) {
                    Ok(dec) => match encode_frame(&dec.value, dec.authority, dec.epistemic) {
                        Ok(reencoded) => Outcome::ok(Some(cid), Some(reencoded)),
                        Err(e) => {
                            eprintln!(
                                "[rust-oracle] verify_frame OK but re-encode failed: {}",
                                e
                            );
                            Outcome::err(e.code() as u32)
                        }
                    },
                    Err(e) => {
                        eprintln!(
                            "[rust-oracle] verify_frame_zero_alloc OK but decode_frame_strict returned {}",
                            e
                        );
                        Outcome::err(e.code() as u32)
                    }
                }
            } else {
                // Verify zero-alloc verifier and strict decoder reject with identical error code.
                match decode_frame_strict(bytes) {
                    Ok(_) => {
                        eprintln!(
                            "[rust-oracle] internal divergence: verify_frame rc={} but decode_frame_strict OK",
                            rc
                        );
                        Outcome::err(33)
                    }
                    Err(e) if e.code() != rc => {
                        eprintln!(
                            "[rust-oracle] internal divergence: verify_frame rc={} vs decode_frame_strict rc={} ({})",
                            rc,
                            e.code(),
                            e
                        );
                        Outcome::err(33)
                    }
                    Err(_) => Outcome::err(rc as u32),
                }
            }
        })
    }
}

impl Default for RustOracle {
    fn default() -> Self {
        Self::new()
    }
}

impl Oracle for RustOracle {
    fn name(&self) -> &'static str {
        "rust"
    }

    fn detail(&self) -> String {
        "available (cowrie-core FFI)".to_string()
    }

    fn eval(&self, bytes: &[u8]) -> Outcome {
        self.eval_with_ctx(bytes, &EvalContext::default())
    }

    fn eval_with_ctx(&self, bytes: &[u8], ctx: &EvalContext<'_>) -> Outcome {
        if let Some(kind) = ctx.container {
            return match kind {
                "cwsp" => self.eval_statepage(bytes, ctx.hmac_key),
                "cwrf" => self.eval_shard(bytes),
                "cwal" => self.eval_wal(bytes),
                _ => self.eval_frame(bytes),
            };
        }

        // Auto-sniff dispatch (preserves Phase 1 behavior for manifests without `container`).
        // 1. CWSP StatePage shard (CWRF header or intact EOF magic + CWSP descriptor at offset 64)
        if bytes.len() >= 68
            && (&bytes[0..4] == b"CWRF" || bytes.ends_with(b"CWRF"))
            && &bytes[64..68] == b"CWSP"
        {
            return self.eval_statepage(bytes, ctx.hmac_key);
        }

        // 2. CWRF 16 KB Shard (START magic or intact EOF trailer magic for bad-START-magic shard tests)
        if bytes.starts_with(b"CWRF")
            || (bytes.len() >= 76 && !bytes.starts_with(b"COWR") && bytes.ends_with(b"CWRF"))
        {
            return self.eval_shard(bytes);
        }

        // 3. CWAL write-ahead log
        if bytes.starts_with(b"CWAL") {
            return self.eval_wal(bytes);
        }

        // 4. Plane A COWR frame
        self.eval_frame(bytes)
    }
}
