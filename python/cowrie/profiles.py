"""Explicit deployment profile presets for Cowrie v1.3: Edge (`Profile E`) and Cloud (`Profile C`).

Matches the finalized architectural split:
  - Shared core: canonical `COWR` wire, `0x80` causal taint, Capability V2 (`COWRIE_CAP_V2`),
    fail-closed StatePage pin/Merkle verification (`verify_hash=True` always on), and `S3` capsules.
  - Profile E (Edge / Local Workstation): `durable=True` (`btrfs`/local NVMe), `min_statepage_ctx_tokens=4096`,
    targeted large-log `B2-b` virtualization (`64 KB`), `A2-Split` on, durable single-use nonce ledger.
  - Profile C (Cloud / Multi-Tenant Serving): `durable=False` (`/dev/shm` restart/swap or dedicated local NVMe),
    StatePage hard-gated OFF below `32,768` tokens (`65,536` recommended for dense 8B) and hard-gated OFF on
    `overlayfs`, `MambaSpec` fail-closed, `B2-b` off on cached APIs, durable `CWNL0002` / Durable Object nonces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class CowrieProfile:
    """Immutable deployment profile preset with fail-closed security invariants."""

    name: str
    label: str
    verify_hash: bool = True
    durable_statepage: bool = True
    fast_write_path: bool = True
    native_v4: bool = True
    min_statepage_ctx_tokens: int = 4096
    dense_8b_recommended_min_ctx_tokens: int = 4096
    refuse_overlayfs: bool = False
    mamba_fail_closed: bool = True
    b2b_virtualize_bytes: int = 65_536
    a2_split_enabled: bool = True
    s3_capsules_enabled: bool = True
    max_cap_ttl_secs: int = 300
    nonce_mode: str = "durable_file"
    recommended_storage: str = "local NVMe (btrfs / ext4)"
    env_defaults: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.verify_hash:
            raise ValueError("CowrieProfile invariant violated: verify_hash MUST remain True")
        if self.min_statepage_ctx_tokens < 0:
            raise ValueError("min_statepage_ctx_tokens must be non-negative")
        if self.max_cap_ttl_secs < 1 or self.max_cap_ttl_secs > 300:
            raise ValueError("max_cap_ttl_secs must be within [1, 300]")


PROFILE_E = CowrieProfile(
    name="edge",
    label="Profile E (Edge / Local Workstation)",
    verify_hash=True,
    durable_statepage=True,
    fast_write_path=True,
    native_v4=True,
    min_statepage_ctx_tokens=4096,
    dense_8b_recommended_min_ctx_tokens=4096,
    refuse_overlayfs=False,
    mamba_fail_closed=True,
    b2b_virtualize_bytes=65_536,
    a2_split_enabled=True,
    s3_capsules_enabled=True,
    max_cap_ttl_secs=300,
    nonce_mode="durable_file",
    recommended_storage="local NVMe (btrfs / ext4) with fsync durability",
    env_defaults={
        "COWRIE_PROFILE": "edge",
        "COWRIE_VERIFY_HASH": "1",
        "COWRIE_FAST_WRITE_PATH": "1",
        "COWRIE_BACKEND_NATIVE_V4": "1",
        "COWRIE_STATEPAGE_DURABLE": "1",
        "COWRIE_MIN_CTX_TOKENS": "4096",
        "COWRIE_REFUSE_OVERLAYFS": "0",
        "COWRIE_VIRTUALIZE_BYTES": "65536",
        "COWRIE_MAX_CAP_TTL_SECS": "300",
    },
)

PROFILE_C = CowrieProfile(
    name="cloud",
    label="Profile C (Cloud / Multi-Tenant Serving)",
    verify_hash=True,
    durable_statepage=False,
    fast_write_path=True,
    native_v4=True,
    min_statepage_ctx_tokens=32_768,
    dense_8b_recommended_min_ctx_tokens=65_536,
    refuse_overlayfs=True,
    mamba_fail_closed=True,
    b2b_virtualize_bytes=0,
    a2_split_enabled=True,
    s3_capsules_enabled=True,
    max_cap_ttl_secs=300,
    nonce_mode="durable_nonce_ledger",
    recommended_storage="/dev/shm (restart/swap) or dedicated local NVMe (never overlayfs)",
    env_defaults={
        "COWRIE_PROFILE": "cloud",
        "COWRIE_VERIFY_HASH": "1",
        "COWRIE_FAST_WRITE_PATH": "1",
        "COWRIE_BACKEND_NATIVE_V4": "1",
        "COWRIE_STATEPAGE_DURABLE": "0",
        "COWRIE_MIN_CTX_TOKENS": "32768",
        "COWRIE_REFUSE_OVERLAYFS": "1",
        "COWRIE_VIRTUALIZE_BYTES": "0",
        "COWRIE_MAX_CAP_TTL_SECS": "300",
    },
)

PROFILES: dict[str, CowrieProfile] = {
    "edge": PROFILE_E,
    "e": PROFILE_E,
    "profile-e": PROFILE_E,
    "profile_e": PROFILE_E,
    "cloud": PROFILE_C,
    "c": PROFILE_C,
    "profile-c": PROFILE_C,
    "profile_c": PROFILE_C,
}


def get_profile(name: Optional[str] = None) -> CowrieProfile:
    """Resolve an explicit profile name or `COWRIE_PROFILE` env var (defaults to `PROFILE_E`)."""
    raw = name if name is not None else os.environ.get("COWRIE_PROFILE", "edge")
    key = str(raw).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown Cowrie profile {raw!r}; expected 'edge' (Profile E) or 'cloud' (Profile C)")
    return PROFILES[key]


def detect_filesystem_type(path: str | Path) -> str:
    """Detect the backing Linux filesystem type for `path` via `/proc/mounts` without spawning a subprocess."""
    try:
        resolved = str(Path(path).resolve())
        best_mp = ""
        best_fs = "unknown"
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp, fstype = parts[1], parts[2]
                if resolved == mp or resolved.startswith(mp.rstrip("/") + "/") or mp == "/":
                    if len(mp) > len(best_mp):
                        best_mp = mp
                        best_fs = fstype
        return best_fs
    except OSError:
        return "unknown"


def check_statepage_admission(
    profile: CowrieProfile | str,
    *,
    storage_dir: str | Path,
    ctx_tokens: int,
    fstype: Optional[str] = None,
    is_mamba: bool = False,
) -> tuple[bool, str]:
    """Evaluate StatePage admission policy for `profile` (fail-closed on Mamba, overlayfs on cloud, and <min_ctx)."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    if is_mamba and prof.mamba_fail_closed:
        return False, "mamba_fail_closed"
    fs = fstype if fstype is not None else detect_filesystem_type(storage_dir)
    if prof.refuse_overlayfs and fs.lower() in ("overlay", "overlayfs"):
        return False, "overlayfs_gated_off"
    if int(ctx_tokens) < prof.min_statepage_ctx_tokens:
        return False, f"below_min_ctx_tokens:{int(ctx_tokens)}<{prof.min_statepage_ctx_tokens}"
    return True, "admitted"


def apply_profile_env(profile: CowrieProfile | str, *, overwrite: bool = False) -> dict[str, str]:
    """Populate environment variables for `profile` (returns the applied mapping; `COWRIE_VERIFY_HASH` is always `1`)."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    applied: dict[str, str] = {}
    for k, v in prof.env_defaults.items():
        if k == "COWRIE_VERIFY_HASH":
            os.environ[k] = "1"
            applied[k] = "1"
        elif overwrite or k not in os.environ:
            os.environ[k] = v
            applied[k] = v
        else:
            applied[k] = os.environ[k]
    return applied


def profile_summary(profile: CowrieProfile | str) -> dict[str, Any]:
    prof = get_profile(profile) if isinstance(profile, str) else profile
    return {
        "name": prof.name,
        "label": prof.label,
        "verify_hash": prof.verify_hash,
        "durable_statepage": prof.durable_statepage,
        "fast_write_path": prof.fast_write_path,
        "native_v4": prof.native_v4,
        "min_statepage_ctx_tokens": prof.min_statepage_ctx_tokens,
        "dense_8b_recommended_min_ctx_tokens": prof.dense_8b_recommended_min_ctx_tokens,
        "refuse_overlayfs": prof.refuse_overlayfs,
        "mamba_fail_closed": prof.mamba_fail_closed,
        "b2b_virtualize_bytes": prof.b2b_virtualize_bytes,
        "a2_split_enabled": prof.a2_split_enabled,
        "s3_capsules_enabled": prof.s3_capsules_enabled,
        "max_cap_ttl_secs": prof.max_cap_ttl_secs,
        "nonce_mode": prof.nonce_mode,
        "recommended_storage": prof.recommended_storage,
        "env_defaults": dict(prof.env_defaults),
    }


__all__ = [
    "CowrieProfile",
    "PROFILE_C",
    "PROFILE_E",
    "PROFILES",
    "apply_profile_env",
    "check_statepage_admission",
    "detect_filesystem_type",
    "get_profile",
    "profile_summary",
]
