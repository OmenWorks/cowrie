//! Crash-Safe Hash-Chained Append-Only Framed WAL (`.cwwal`) & Compaction.
//!
//! Turns Cowrie from a static snapshot container into a live mutating store:
//! - Every appended frame or tombstone entry is chained via `SHA-256` (`prev_hash -> record_hash`).
//! - Torn tail writes from power loss / `SIGKILL` recover cleanly on `open(..., recover_torn_tail = true)`,
//!   while any mid-log tampering fails closed (`ERR_CORRUPT_TRAILER` / `ERR_ROOT_MISMATCH`).
//! - `compact_to_shard()` seals all live frames into a 16 KB-aligned `CWRF` shard atomically.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::canonical::verify_frame_zero_alloc;
use crate::sha256::{content_address, sha256, Sha256};
use crate::shard::build_shard_16kb;
use crate::CowrieError;

pub const WAL_MAGIC: &[u8; 4] = b"CWAL";
pub const WAL_REC_MAGIC: &[u8; 4] = b"CWLR";
const WAL_HDR_BYTES: usize = 32;

pub const WAL_KIND_FRAME: u8 = 0;
pub const WAL_KIND_TOMBSTONE: u8 = 1;

static WAL_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

mod wal_sys {
    extern "C" {
        pub fn flock(fd: i32, operation: i32) -> i32;
    }
    pub const LOCK_EX: i32 = 2;
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    pub const O_NOFOLLOW: i32 = 0o100000;
    #[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
    pub const O_NOFOLLOW: i32 = 0o400000;
    #[cfg(target_os = "macos")]
    pub const O_NOFOLLOW: i32 = 0x0100;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub const O_NOFOLLOW: i32 = 0;
}

fn unique_wal_tmp_path(path: &Path, suffix: &str) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("wal");
    let seq = WAL_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    parent.join(format!(".{}.{}.{}.{}.{:08x}.tmp", fname, suffix, std::process::id(), seq, ts))
}

fn create_unique_wal_tmp(path: &Path, suffix: &str) -> Result<(PathBuf, File), CowrieError> {
    for _ in 0..64 {
        let tmp = unique_wal_tmp_path(path, suffix);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
        {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(CowrieError::IoError),
        }
    }
    Err(CowrieError::IoError)
}

fn fsync_parent_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        let p = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
        if let Ok(df) = File::open(p) {
            let _ = df.sync_all();
        }
    }
}

#[derive(Clone, Debug)]
pub struct WalEntry {
    pub seq: u64,
    pub kind: u8,
    pub payload: Vec<u8>,
    pub record_hash: [u8; 32],
    pub cid: Option<[u8; 34]>,
}

fn wal_genesis_v2(base_seq: u64) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"COWRIE_WAL_GENESIS_V2\0");
    h.update(&base_seq.to_le_bytes());
    h.finalize()
}

/// Tamper-evident hash-chained append-only Write-Ahead Log (`.cwwal`) protected by `flock(LOCK_EX)`.
pub struct WalStore {
    #[allow(dead_code)]
    path: PathBuf,
    file: File,
    next_seq: u64,
    head_hash: [u8; 32],
    entries: Vec<WalEntry>,
}

impl WalStore {
    /// Open or create a `0600` `.cwwal` file under exclusive `flock(LOCK_EX)`, verifying the entire SHA-256 hash chain.
    /// If `recover_torn_tail` is true, an incomplete or zero-filled trailing record at EOF is truncated cleanly.
    pub fn open(path: &Path, recover_torn_tail: bool) -> Result<Self, CowrieError> {
        Self::open_with_base_seq(path, 0, recover_torn_tail)
    }

    /// Open or create a `.cwwal` file whose empty genesis starts at `initial_base_seq` (monotonic across compactions).
    pub fn open_with_base_seq(
        path: &Path,
        initial_base_seq: u64,
        recover_torn_tail: bool,
    ) -> Result<Self, CowrieError> {
        let mut file = {
            let mut locked = None;
            for _ in 0..16 {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .mode(0o600)
                    .custom_flags(wal_sys::O_NOFOLLOW)
                    .open(path)
                    .map_err(|_| CowrieError::IoError)?;
                let meta = f.metadata().map_err(|_| CowrieError::IoError)?;
                if !meta.file_type().is_file() {
                    return Err(CowrieError::InvalidContract);
                }
                if unsafe { wal_sys::flock(f.as_raw_fd(), wal_sys::LOCK_EX) } != 0 {
                    return Err(CowrieError::IoError);
                }
                // Re-verify (dev, ino) after acquiring flock so concurrent compaction rename()
                // can never leave a waiter locked on an unlinked orphan inode.
                match fs::symlink_metadata(path) {
                    Ok(pmeta) if pmeta.dev() == meta.dev() && pmeta.ino() == meta.ino() => {
                        locked = Some(f);
                        break;
                    }
                    _ => {
                        drop(f);
                    }
                }
            }
            locked.ok_or(CowrieError::IoError)?
        };

        let flen = file.metadata().map_err(|_| CowrieError::IoError)?.len();
        let genesis_v1 = sha256(b"COWRIE_WAL_GENESIS_V1");

        if flen == 0 || (flen < WAL_HDR_BYTES as u64 && recover_torn_tail) {
            file.set_len(0).map_err(|_| CowrieError::IoError)?;
            file.seek(SeekFrom::Start(0)).map_err(|_| CowrieError::IoError)?;
            let mut hdr = [0u8; WAL_HDR_BYTES];
            hdr[0..4].copy_from_slice(WAL_MAGIC);
            let head_hash = if initial_base_seq == 0 {
                hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
                hdr[8..32].copy_from_slice(&genesis_v1[0..24]);
                genesis_v1
            } else {
                let g2 = wal_genesis_v2(initial_base_seq);
                hdr[4..8].copy_from_slice(&2u32.to_le_bytes());
                hdr[8..16].copy_from_slice(&initial_base_seq.to_le_bytes());
                hdr[16..32].copy_from_slice(&g2[0..16]);
                g2
            };
            file.write_all(&hdr).map_err(|_| CowrieError::IoError)?;
            file.sync_all().map_err(|_| CowrieError::IoError)?;
            fsync_parent_dir(path);
            return Ok(Self {
                path: path.to_path_buf(),
                file,
                next_seq: initial_base_seq,
                head_hash,
                entries: Vec::new(),
            });
        }

        if flen < WAL_HDR_BYTES as u64 {
            return Err(CowrieError::Truncated);
        }
        let flen_usize = usize::try_from(flen).map_err(|_| CowrieError::AllocLimit)?;
        let mut raw = Vec::with_capacity(flen_usize);
        file.seek(SeekFrom::Start(0)).map_err(|_| CowrieError::IoError)?;
        file.read_to_end(&mut raw).map_err(|_| CowrieError::IoError)?;

        if &raw[0..4] != WAL_MAGIC {
            return Err(CowrieError::BadMagic);
        }
        let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let (mut prev_hash, mut seq_exp) = match ver {
            1 => {
                // [FINDING-06] Corrupted genesis digest prefix is a hash-chain integrity error, not UnsupportedVer.
                if raw[8..32] != genesis_v1[0..24] {
                    return Err(CowrieError::RootMismatch);
                }
                (genesis_v1, 0u64)
            }
            2 => {
                let bseq = u64::from_le_bytes(raw[8..16].try_into().unwrap());
                let g2 = wal_genesis_v2(bseq);
                if raw[16..32] != g2[0..16] {
                    return Err(CowrieError::RootMismatch);
                }
                (g2, bseq)
            }
            _ => return Err(CowrieError::UnsupportedVer),
        };

        let mut pos = WAL_HDR_BYTES;
        let mut entries = Vec::new();
        let mut truncate_to: Option<usize> = None;

        // Record wire format:
        // [0..4)   "CWLR"
        // [4]      kind
        // [5..8)   reserved (0)
        // [8..16)  seq: u64 LE
        // [16..20) payload_len: u32 LE
        // [20..52) prev_hash: [u8; 32]
        // [52..52+len) payload
        // [52+len..84+len) record_hash: [u8; 32]
        while pos < raw.len() {
            if pos + 52 > raw.len() {
                if recover_torn_tail {
                    truncate_to = Some(pos);
                    break;
                }
                return Err(CowrieError::Truncated);
            }
            // Power-loss filesystem preallocation often leaves an all-zero tail >= 52 bytes at EOF.
            if recover_torn_tail && raw[pos..].iter().all(|&b| b == 0) {
                truncate_to = Some(pos);
                break;
            }
            if &raw[pos..pos + 4] != WAL_REC_MAGIC || raw[pos + 5..pos + 8] != [0, 0, 0] {
                return Err(CowrieError::CorruptTrailer);
            }
            let kind = raw[pos + 4];
            let seq = u64::from_le_bytes(raw[pos + 8..pos + 16].try_into().unwrap());
            let plen = u32::from_le_bytes(raw[pos + 16..pos + 20].try_into().unwrap()) as usize;
            let rec_end = pos
                .checked_add(52)
                .and_then(|x| x.checked_add(plen))
                .and_then(|x| x.checked_add(32))
                .ok_or(CowrieError::Truncated)?;
            if rec_end > raw.len() {
                if recover_torn_tail {
                    truncate_to = Some(pos);
                    break;
                }
                return Err(CowrieError::Truncated);
            }

            if seq != seq_exp || raw[pos + 20..pos + 52] != prev_hash {
                return Err(CowrieError::RootMismatch);
            }
            let mut h = Sha256::new();
            h.update(&raw[pos..pos + 52 + plen]);
            let got_hash = h.finalize();
            let stored_hash: [u8; 32] = raw[pos + 52 + plen..rec_end].try_into().unwrap();
            if got_hash != stored_hash {
                // Only treat as torn tail if this is the final partial/unflushed record AND caller opted in;
                // mid-log hash mismatch ALWAYS fails closed!
                if recover_torn_tail && rec_end == raw.len() {
                    truncate_to = Some(pos);
                    break;
                }
                return Err(CowrieError::RootMismatch);
            }

            let payload = raw[pos + 52..pos + 52 + plen].to_vec();
            let cid = match kind {
                WAL_KIND_FRAME => {
                    let _ = verify_frame_zero_alloc(&payload)?;
                    Some(content_address(&payload))
                }
                WAL_KIND_TOMBSTONE => {
                    if payload.len() != 34 {
                        return Err(CowrieError::InvalidContract);
                    }
                    let mut c = [0u8; 34];
                    c.copy_from_slice(&payload);
                    Some(c)
                }
                _ => return Err(CowrieError::InvalidContract),
            };
            prev_hash = got_hash;
            entries.push(WalEntry {
                seq,
                kind,
                payload,
                record_hash: got_hash,
                cid,
            });
            seq_exp = seq_exp.checked_add(1).ok_or(CowrieError::AllocLimit)?;
            pos = rec_end;
        }

        if let Some(cut) = truncate_to {
            file.set_len(cut as u64).map_err(|_| CowrieError::IoError)?;
            file.seek(SeekFrom::End(0)).map_err(|_| CowrieError::IoError)?;
            file.sync_all().map_err(|_| CowrieError::IoError)?;
        } else {
            file.seek(SeekFrom::End(0)).map_err(|_| CowrieError::IoError)?;
        }

        Ok(Self {
            path: path.to_path_buf(),
            file,
            next_seq: seq_exp,
            head_hash: prev_hash,
            entries,
        })
    }

    fn append_raw(
        &mut self,
        kind: u8,
        payload: &[u8],
        cid: Option<[u8; 34]>,
        fsync_now: bool,
    ) -> Result<u64, CowrieError> {
        let plen = u32::try_from(payload.len()).map_err(|_| CowrieError::AllocLimit)?;
        let seq = self.next_seq;
        // [FORMAL-F16] Check sequence overflow BEFORE writing to disk so u64::MAX never bricks the WAL.
        let next_seq = self.next_seq.checked_add(1).ok_or(CowrieError::AllocLimit)?;
        let mut rec = Vec::with_capacity(84 + payload.len());
        rec.extend_from_slice(WAL_REC_MAGIC);
        rec.push(kind);
        rec.extend_from_slice(&[0u8; 3]);
        rec.extend_from_slice(&seq.to_le_bytes());
        rec.extend_from_slice(&plen.to_le_bytes());
        rec.extend_from_slice(&self.head_hash);
        rec.extend_from_slice(payload);

        let rec_hash = sha256(&rec);
        rec.extend_from_slice(&rec_hash);

        let pre_offset = self.file.stream_position().map_err(|_| CowrieError::IoError)?;
        if self.file.write_all(&rec).is_err()
            || (fsync_now && self.file.sync_all().is_err())
        {
            let _ = self.file.set_len(pre_offset);
            let _ = self.file.seek(SeekFrom::Start(pre_offset));
            return Err(CowrieError::IoError);
        }

        self.head_hash = rec_hash;
        self.next_seq = next_seq;
        self.entries.push(WalEntry {
            seq,
            kind,
            payload: payload.to_vec(),
            record_hash: rec_hash,
            cid,
        });
        Ok(seq)
    }

    /// Zero-alloc verify and append a canonical `COWR` frame to the WAL.
    pub fn append_frame(&mut self, frame: &[u8], fsync_now: bool) -> Result<(u64, [u8; 34]), CowrieError> {
        let _ = verify_frame_zero_alloc(frame)?;
        let cid = content_address(frame);
        let seq = self.append_raw(WAL_KIND_FRAME, frame, Some(cid), fsync_now)?;
        Ok((seq, cid))
    }

    /// Append a tombstone revoking a 34-byte `CID` on next compaction.
    pub fn append_tombstone(&mut self, cid: &[u8; 34], fsync_now: bool) -> Result<u64, CowrieError> {
        self.append_raw(WAL_KIND_TOMBSTONE, cid, Some(*cid), fsync_now)
    }

    pub fn sync(&mut self) -> Result<(), CowrieError> {
        self.file.sync_all().map_err(|_| CowrieError::IoError)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn head_hash(&self) -> [u8; 32] {
        self.head_hash
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn entries(&self) -> &[WalEntry] {
        &self.entries
    }

    /// [FINDING-05] Open a WAL with an externally anchored monotonic `min_next_seq` (and optional
    /// exact head hash when `next_seq == min_next_seq`), failing closed on silent trailing rollback
    /// or log fork at clean record boundaries.
    pub fn open_anchored(
        path: &Path,
        recover_torn_tail: bool,
        min_next_seq: u64,
        expected_head_hash_if_exact: Option<[u8; 32]>,
    ) -> Result<Self, CowrieError> {
        let wal = Self::open(path, recover_torn_tail)?;
        if wal.next_seq < min_next_seq {
            return Err(CowrieError::RootMismatch);
        }
        if wal.next_seq == min_next_seq {
            if let Some(expected_hash) = expected_head_hash_if_exact {
                if wal.head_hash != expected_hash {
                    return Err(CowrieError::RootMismatch);
                }
            }
        }
        Ok(wal)
    }

    /// Return all live (non-tombstoned) canonical frames in `O(N)` via sequential log replay:
    /// `WAL_KIND_TOMBSTONE(cid)` revokes prior frames with `cid`, while a LATER re-insertion
    /// of `cid` (`append_frame` at a higher `seq`) makes `cid` live again (preventing zombie tombstones, `L14b`).
    pub fn live_frames(&self) -> Vec<&[u8]> {
        let mut slots: Vec<Option<&[u8]>> = Vec::with_capacity(self.entries.len());
        let mut by_cid: HashMap<[u8; 34], usize> = HashMap::with_capacity(self.entries.len());
        for e in &self.entries {
            match e.kind {
                WAL_KIND_FRAME => {
                    let cid = e.cid.unwrap_or_else(|| content_address(&e.payload));
                    if let Some(old_idx) = by_cid.insert(cid, slots.len()) {
                        slots[old_idx] = None;
                    }
                    slots.push(Some(e.payload.as_slice()));
                }
                WAL_KIND_TOMBSTONE if e.payload.len() == 34 => {
                    let t_cid = e.cid.unwrap_or_else(|| {
                        let mut c = [0u8; 34];
                        c.copy_from_slice(&e.payload);
                        c
                    });
                    if let Some(old_idx) = by_cid.remove(&t_cid) {
                        slots[old_idx] = None;
                    }
                }
                _ => {}
            }
        }
        slots.into_iter().flatten().collect()
    }

    /// Compact all live WAL frames into a sealed 16 KB-aligned `CWRF` shard on disk (`O_EXCL` `0600` atomic rename).
    pub fn compact_to_shard(&self, out_shard_path: &Path) -> Result<[u8; 34], CowrieError> {
        let live = self.live_frames();
        let shard = build_shard_16kb(&live, &[], 0);
        let rep = crate::shard::verify_shard_and_localize(&shard)?;
        let (tmp, mut f) = create_unique_wal_tmp(out_shard_path, "compact")?;
        let write_res = (|| -> Result<(), CowrieError> {
            f.write_all(&shard).map_err(|_| CowrieError::IoError)?;
            f.sync_all().map_err(|_| CowrieError::IoError)?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if fs::rename(&tmp, out_shard_path).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err(CowrieError::IoError);
        }
        fsync_parent_dir(out_shard_path);
        Ok(rep.computed_root)
    }
}
