"""Native `vLLM 0.15+` V1 Engine `KVConnectorBase_V1` Offloader backed by Cowrie (`libcowrie_core.so`).

Packs ALL attention layers' paged KV blocks for a request into ONE 16 KB-aligned `.state.cowrie`
(`CWSP`) shard on NVMe via `cowrie_statepage_save_ext`, scoped to `(tp_rank, tp_size, pp_rank,
pp_size, kv_dtype, layout)`, with:
  1. Strict `(model_sha, doc_cid, runtime_id="vllm-v1", kv_quant, layout_ver)` + optional RFC 2104
     `HMAC-SHA256` (`COWRIE_HMAC_KEY`) + parallel 4 MiB hardware `SHA-NI`/`ARMv8 SHA2` Merkle seal.
  2. O(1) in-memory prefix length index + bounded `max_cache_bytes` LRU eviction (default `8 GiB`).
  3. Non-blocking background `ThreadPoolExecutor` NVMe persistence so GPU workers do not stall on `fsync`.
  4. Chunked-prefill save scheduling, lazy MLA detection, `register_kv_caches()`, and `vllm.general_plugins` hook.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import itertools
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Optional
import warnings

import torch

import importlib.util
if importlib.util.find_spec("cowrie") is None:
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT / "python") not in sys.path:
        sys.path.insert(0, str(ROOT / "python"))

import cowrie

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA as _SupportsHMA
    SUPPORTS_HMA_NATIVE = True
except ImportError:  # Older vLLM V1 builds without SupportsHMA
    SUPPORTS_HMA_NATIVE = False

    class _SupportsHMA:  # type: ignore[no-redef]
        pass
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

VLLM_RUNTIME_ID = "vllm-v1"
VLLM_LAYOUT_VER = 3
DEFAULT_MAX_CACHE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB
DEFAULT_MAX_INFLIGHT_BYTES = 512 * 1024 * 1024    # 512 MiB host-RAM backpressure cap
DEFAULT_PINNED_SLAB_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB pinned-RAM cap (fallback to pre-faulted pageable above cap)
_STATS_FILE_PREFIX = ".cowrie_stats_"
_INSTANCE_COUNTER = itertools.count(1)


def _env_flag(name: str, default: Optional[bool] = None) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def _detect_path_fstype(path: Path) -> str:
    """Detect filesystem type for `path` via `/proc/mounts` (no subprocess)."""
    try:
        resolved = str(path.resolve())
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


def _detect_avail_host_ram_bytes() -> int:
    """Detect available host RAM from `/proc/meminfo` (fallback 8 GiB on non-Linux)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 8 * 1024 * 1024 * 1024


def _detect_avail_fs_bytes(path: Path) -> int:
    """Detect available filesystem capacity at `path` (fallback 16 GiB)."""
    try:
        st = os.statvfs(str(path))
        return int(st.f_bavail) * int(st.f_frsize)
    except (OSError, AttributeError):
        return 16 * 1024 * 1024 * 1024


def _default_profile_caps(
    storage_dir: Path,
    profile_name: Optional[str],
    native_v4: bool,
) -> tuple[int, int]:
    """Compute RAM/FS-aware `(max_cache_bytes, max_inflight_bytes)` defaults without Edge OOM.

    Cloud / native V4 32K+ shards reach 4.3-10.0 GiB (`Llama-3.1-8B` .. `Llama-3.3-70B`), so
    a fixed 512 MiB inflight cap or 8 GiB cache cap would silently skip or self-evict every shard.
    """
    gib = 1024 * 1024 * 1024
    mem_avail = _detect_avail_host_ram_bytes()
    fs_avail = _detect_avail_fs_bytes(storage_dir)
    if profile_name == "cloud" or native_v4:
        max_inflight = max(2 * gib, min(16 * gib, mem_avail // 4))
        max_cache = max(16 * gib, min(64 * gib, fs_avail // 2))
    else:
        max_inflight = max(DEFAULT_MAX_INFLIGHT_BYTES, min(2 * gib, mem_avail // 8))
        max_cache = max(DEFAULT_MAX_CACHE_BYTES, min(16 * gib, fs_avail // 2))
    return max_cache, max_inflight


class _ReusableSlabPool:
    """Bounded reusable host slab pool (pinned up to `pinned_cap_bytes`, pre-faulted pageable above).

    Eliminates per-save 3-copy staging (`gather` + `torch.stack` + `.tobytes()`) and minor page-fault
    storms while keeping non-swappable pinned memory strictly bounded to avoid container cgroup OOMs.
    """

    def __init__(self, pinned_cap_bytes: int = DEFAULT_PINNED_SLAB_MAX_BYTES, max_pooled: int = 3):
        self._pinned_cap = max(0, int(pinned_cap_bytes))
        self._max_pooled = max(1, int(max_pooled))
        self._lock = threading.Lock()
        self._pinned_in_use = 0
        self._free_pinned: list[torch.Tensor] = []
        self._free_pageable: list[torch.Tensor] = []

    def acquire(self, nbytes: int, want_pinned: bool) -> tuple[torch.Tensor, bool]:
        reserve_pinned = False
        with self._lock:
            if want_pinned and nbytes <= self._pinned_cap:
                for i, t in enumerate(self._free_pinned):
                    if t.numel() >= nbytes:
                        return self._free_pinned.pop(i), True
                # Evict idle smaller pinned slabs if needed to avoid fragmentation starvation.
                while self._pinned_in_use + nbytes > self._pinned_cap and self._free_pinned:
                    evicted = self._free_pinned.pop(0)
                    self._pinned_in_use = max(0, self._pinned_in_use - evicted.numel())
                if self._pinned_in_use + nbytes <= self._pinned_cap:
                    self._pinned_in_use += nbytes
                    reserve_pinned = True
            if not reserve_pinned:
                for i, t in enumerate(self._free_pageable):
                    if t.numel() >= nbytes:
                        return self._free_pageable.pop(i), False
        if reserve_pinned:
            try:
                t = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                t.zero_()  # pre-fault once
                return t, True
            except Exception:
                with self._lock:
                    self._pinned_in_use = max(0, self._pinned_in_use - nbytes)
                # Fall through to pageable fallback on RuntimeError; re-raise unexpected errors?
                # Keep graceful fallback on RuntimeError (OOM / CUDA pin failure), else re-raise.
                with self._lock:
                    for i, fp in enumerate(self._free_pageable):
                        if fp.numel() >= nbytes:
                            return self._free_pageable.pop(i), False
        # Pre-faulted pageable fallback (for huge 32K-128K shards > pinned cap or CPU-only tests)
        t = torch.empty(nbytes, dtype=torch.uint8)
        t.zero_()
        return t, False

    def release(self, slab: torch.Tensor, is_pinned: bool) -> None:
        with self._lock:
            if is_pinned:
                if len(self._free_pinned) < self._max_pooled:
                    self._free_pinned.append(slab)
                else:
                    self._pinned_in_use = max(0, self._pinned_in_use - slab.numel())
            else:
                if len(self._free_pageable) < self._max_pooled:
                    self._free_pageable.append(slab)


def _extract_mm_hashes(obj: Any) -> list[str]:
    feats = getattr(obj, "mm_features", None) or []
    return [str(getattr(f, "identifier", getattr(f, "mm_hash", ""))) for f in feats]


def _detect_kv_layout(
    kv_layer: torch.Tensor,
    is_mla: bool,
    block_size: Optional[int] = None,
) -> str:
    """Detect KV cache tensor layout using structural shape + MLA capability (no version strings).

    Supported layouts:
      - ``mla_4d``         : ``(num_blocks, 1, block_size, kv_lora+rope)`` (vLLM 0.34 standardized MLA view)
      - ``mla_3d``         : ``(num_blocks, block_size, kv_lora+rope)``    (squeezed MLA layer view / vLLM 0.15)
      - ``2_blocks_first`` : ``(2, num_blocks, block_size, ...)``          (legacy FlashAttention GQA view)
      - ``blocks_2_first`` : ``(num_blocks, 2, block_size, ...)``          (vLLM 0.34 standardized GQA / FlashInfer)

    Any other shape (e.g. hybrid Mamba/GDN linear-attention state caches) fails closed.
    """
    shape = tuple(int(d) for d in kv_layer.shape)
    ndim = len(shape)
    if is_mla:
        if ndim == 4 and shape[1] == 1 and (block_size is None or shape[2] == block_size):
            return "mla_4d"
        if ndim == 3 and (block_size is None or shape[1] == block_size):
            return "mla_3d"
        raise ValueError(
            f"Unsupported MLA KV cache tensor shape for CowrieKVConnectorV1: {shape} "
            f"(expected (blocks, 1, {block_size}, C) or (blocks, {block_size}, C))"
        )
    if ndim == 4 and shape[1] == 1 and block_size is not None and shape[2] == block_size:
        return "mla_4d"
    if ndim == 3 and block_size is not None and shape[1] == block_size:
        return "mla_3d"
    if ndim >= 3 and shape[0] == 2 and (block_size is None or shape[2] == block_size):
        return "2_blocks_first"
    if ndim >= 3 and shape[1] == 2 and (block_size is None or shape[2] == block_size):
        return "blocks_2_first"
    raise ValueError(
        f"Unsupported KV cache tensor shape for CowrieKVConnectorV1: {shape} "
        f"(block_size={block_size}, is_mla={is_mla}). "
        f"Hybrid Mamba/GDN linear-attention state caches are not supported in layout_ver={VLLM_LAYOUT_VER}."
    )


def _canonical_layout_label(layout: str) -> str:
    return "mla" if layout in ("mla_3d", "mla_4d") else layout


def _resolve_block_size(vllm_config: Any, kv_cache_config: Any) -> int:
    bs = getattr(getattr(vllm_config, "cache_config", None), "block_size", None)
    if bs is not None and int(bs) > 0:
        return int(bs)
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    for grp in groups:
        spec = getattr(grp, "kv_cache_spec", None)
        sbs = getattr(spec, "block_size", None)
        if sbs is not None and int(sbs) > 0:
            return int(sbs)
    return 16


def _kv_cache_config_is_mla(kv_cache_config: Any) -> bool:
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    for grp in groups:
        spec = getattr(grp, "kv_cache_spec", None)
        if spec is not None and "MLA" in type(spec).__name__:
            return True
    return False


def reset_connector_stats(storage_dir: str | Path) -> int:
    """Remove persisted `.cowrie_stats_*.json` snapshots in `storage_dir` (leaves `.state.cowrie` shards intact)."""
    d = Path(storage_dir)
    if not d.is_dir():
        return 0
    removed = 0
    for f in d.glob(f"{_STATS_FILE_PREFIX}*.json"):
        try:
            f.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def read_connector_stats(storage_dir: str | Path) -> dict[str, Any]:
    """Read and aggregate all persisted `CowrieKVConnectorV1` counter snapshots from `storage_dir`."""
    d = Path(storage_dir)
    instances: list[dict[str, Any]] = []
    if d.is_dir():
        for f in sorted(d.glob(f"{_STATS_FILE_PREFIX}*.json")):
            if ".tmp." in f.name:
                continue
            try:
                instances.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue

    sum_int_keys = (
        "register_kv_caches_calls",
        "get_num_new_matched_tokens_calls",
        "scheduler_hits",
        "scheduler_misses",
        "scheduler_matched_tokens",
        "update_state_after_alloc_load_calls",
        "update_state_after_alloc_store_calls",
        "build_connector_meta_calls",
        "meta_load_requests",
        "meta_store_requests",
        "request_finished_calls",
        "request_finished_all_groups_calls",
        "start_load_kv_calls",
        "loads_completed",
        "loads_failed",
        "loaded_tokens",
        "loaded_bytes",
        "save_kv_layer_calls",
        "wait_for_save_calls",
        "saves_submitted",
        "saves_completed",
        "saves_failed",
        "saves_skipped_inflight_cap",
        "saved_tokens",
        "saved_bytes",
        "inflight_saves",
        "inflight_bytes",
    )
    totals: dict[str, Any] = {k: sum(int(inst.get(k, 0)) for inst in instances) for k in sum_int_keys}
    totals["load_ms_total"] = round(sum(float(inst.get("load_ms_total", 0.0)) for inst in instances), 3)
    totals["save_ms_total"] = round(sum(float(inst.get("save_ms_total", 0.0)) for inst in instances), 3)
    totals["instance_count"] = len(instances)
    totals["roles_seen"] = sorted({str(inst.get("role", "")) for inst in instances if inst.get("role")})
    totals["kv_layouts"] = sorted({str(inst.get("kv_layout", "")) for inst in instances if inst.get("kv_layout")})
    totals["any_supports_hma"] = any(bool(inst.get("supports_hma", False)) for inst in instances)
    totals["all_supports_hma"] = bool(instances) and all(bool(inst.get("supports_hma", False)) for inst in instances)
    return {"instances": instances, "totals": totals}


def _request_lora_tag(request: Any) -> str:
    lr = getattr(request, "lora_request", None)
    if lr is None:
        return "base"
    name = getattr(lr, "lora_name", None) or getattr(lr, "name", None) or ""
    lid = getattr(lr, "lora_int_id", None)
    path = getattr(lr, "lora_path", None) or getattr(lr, "local_path", None) or ""
    if path and Path(str(path)).exists():
        try:
            p = Path(str(path))
            if p.is_file():
                return f"lora:{name}:{cowrie.fingerprint_model(str(p))[:16]}"
            if p.is_dir():
                parts = [
                    f"{f.name}:{cowrie.fingerprint_model(str(f))[:16]}"
                    for f in sorted(p.glob("*.safetensors")) + sorted(p.glob("adapter_config.json"))
                    if f.is_file()
                ]
                if parts:
                    return f"lora:{name}:{cowrie.sha256_hex('|'.join(parts).encode('utf-8'))[:16]}"
        except Exception:
            pass
    return f"lora:{name}:{lid}:{path}"


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "cowrie" / "vllm_kv"


def _is_single_mla_metadata(obj: Any) -> bool:
    if obj is None:
        return False
    try:
        from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
        if isinstance(obj, MLACommonMetadata):
            return True
    except Exception:
        pass
    return "MLA" in type(obj).__name__


def _is_mla_metadata(attn_metadata: Any) -> bool:
    if attn_metadata is None:
        return False
    if isinstance(attn_metadata, dict):
        return any(_is_single_mla_metadata(v) for v in attn_metadata.values() if v is not None)
    if isinstance(attn_metadata, (list, tuple)):
        return any(_is_mla_metadata(item) for item in attn_metadata)
    return _is_single_mla_metadata(attn_metadata)


def _get_parallel_topology(vllm_config: VllmConfig) -> tuple[int, int, int, int]:
    p_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = int(getattr(p_cfg, "tensor_parallel_size", 1) or 1)
    pp_size = int(getattr(p_cfg, "pipeline_parallel_size", 1) or 1)
    tp_rank = 0
    pp_rank = 0
    try:
        from vllm.distributed import (
            get_pp_group,
            get_tensor_model_parallel_rank,
        )
        tp_rank = int(get_tensor_model_parallel_rank())
        pp_rank = int(get_pp_group().rank_in_group)
    except Exception:
        tp_rank = int(os.environ.get("VLLM_TP_RANK", "0"))
        pp_rank = int(os.environ.get("VLLM_PP_RANK", "0"))
    return tp_rank, tp_size, pp_rank, pp_size


def aligned_prefix_tokens(num_tokens: int, block_size: int) -> int:
    """Return block-aligned prefix token count leaving >= 1 final token for next-token logit prefill."""
    if num_tokens <= 1:
        return 0
    return ((num_tokens - 1) // block_size) * block_size


def _compute_vllm_model_sha(model_name_or_path: str) -> str:
    p = Path(model_name_or_path)
    if p.is_file():
        return cowrie.fingerprint_model(str(p))
    if p.is_dir():
        parts = []
        for f in sorted(p.glob("*.safetensors")) + sorted(p.glob("config.json")):
            if f.is_file():
                parts.append(f"{f.name}:{cowrie.fingerprint_model(str(f))}")
        if parts:
            return cowrie.sha256_hex("|".join(parts).encode("utf-8"))
    return cowrie.sha256_hex(f"vllm-model:{model_name_or_path}".encode("utf-8"))


def _kv_dtype_tag(dtype: torch.dtype) -> tuple[int, str]:
    """Return `(cowrie_kv_quant_u8, distinct_dtype_slug)` preserving fp16 vs bf16 and fp8 vs int8 distinction."""
    if dtype == torch.float16:
        return 0, "f16"
    if dtype == torch.bfloat16:
        return 10, "bf16"
    if dtype == torch.float32:
        return 3, "f32"
    if dtype == torch.int8:
        return 2, "i8"
    if dtype == torch.uint8:
        return 11, "u8"
    name = str(dtype).replace("torch.", "").replace(".", "_")
    if "e4m3" in name:
        return 12, "fp8e4m3"
    if "e5m2" in name:
        return 13, "fp8e5m2"
    return 14, name[:12]


def _hash_prefix(token_ids: list[int], num_tokens: int, mm_hashes: list[str], extra_salt: str = "") -> str:
    prefix = token_ids[:num_tokens]
    raw_key = struct.pack(f"<{num_tokens}i", *prefix)
    if mm_hashes:
        raw_key += ("|" + "|".join(mm_hashes)).encode("utf-8")
    if extra_salt:
        raw_key += ("|" + extra_salt).encode("utf-8")
    return cowrie.sha256_hex(raw_key)


@dataclass
class CowrieReqMeta:
    req_id: str
    doc_cid: str
    num_tokens: int
    slot_mapping: torch.Tensor
    is_store: bool
    group_block_ids: tuple[list[int], ...] = ()

    @staticmethod
    def build(
        req_id: str,
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        num_tokens: int,
        is_store: bool,
        mm_hashes: list[str],
        topology_salt: str,
        all_group_blocks: Optional[tuple[list[int], ...]] = None,
    ) -> Optional["CowrieReqMeta"]:
        alloc_cap = len(block_ids) * block_size
        actual_tokens = min(num_tokens, alloc_cap)
        actual_tokens = (actual_tokens // block_size) * block_size
        if actual_tokens <= 0:
            return None
        doc_cid = _hash_prefix(token_ids, actual_tokens, mm_hashes, topology_salt)
        num_blocks = actual_tokens // block_size
        blk_t = torch.tensor(block_ids[:num_blocks], dtype=torch.long)
        offs = torch.arange(0, block_size, dtype=torch.long)
        slots = (offs.unsqueeze(0) + blk_t.unsqueeze(1) * block_size).flatten()[:actual_tokens]
        g_blks = tuple(list(g) for g in all_group_blocks) if all_group_blocks else (list(block_ids[:num_blocks]),)
        return CowrieReqMeta(
            req_id=req_id,
            doc_cid=doc_cid,
            num_tokens=actual_tokens,
            slot_mapping=slots,
            is_store=is_store,
            group_block_ids=g_blks,
        )


@dataclass
class CowrieConnectorMetadata(KVConnectorMetadata):
    requests: list[CowrieReqMeta] = field(default_factory=list)


class CowrieKVConnectorV1(KVConnectorBase_V1, _SupportsHMA):
    """vLLM V1 KVConnector storing/restoring multi-layer KV blocks as single 16 KB `.state.cowrie` shards."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = _resolve_block_size(vllm_config, kv_cache_config)
        self._spec_is_mla = _kv_cache_config_is_mla(kv_cache_config)
        self._requests_need_load: dict[str, tuple["Request", int]] = {}
        self._requests_pending_store: dict[str, "Request"] = {}
        self._cached_sched_matches: dict[str, tuple[str, int, Path]] = {}
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        raw_dir = extra.get("cowrie_state_dir")
        self._storage_dir = Path(raw_dir) if raw_dir else _default_cache_dir()
        self._storage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self._storage_dir, 0o700)

        self._tenant_id = str(extra.get("cowrie_tenant_id") or os.environ.get("COWRIE_TENANT_ID", ""))
        self._tp_rank, self._tp_size, self._pp_rank, self._pp_size = _get_parallel_topology(vllm_config)
        self._cache_dtype = str(getattr(vllm_config.cache_config, "cache_dtype", "auto"))
        self._model_dtype = str(getattr(vllm_config.model_config, "dtype", "auto"))
        self._model_sha = _compute_vllm_model_sha(vllm_config.model_config.model)
        self._model_tag = self._model_sha[:12]
        self._topo_tag = self._make_topo_tag(self._tp_rank, self._pp_rank)

        # Explicit Profile E (Edge) / Profile C (Cloud) preset resolution
        raw_profile = str(extra.get("cowrie_profile") or os.environ.get("COWRIE_PROFILE", "")).strip()
        self._profile = cowrie.profiles.get_profile(raw_profile) if raw_profile else None

        # Native self-describing V4 backend software update (gated behind COWRIE_BACKEND_NATIVE_V4=1 or profile)
        env_v4 = _env_flag("COWRIE_BACKEND_NATIVE_V4", None)
        default_v4 = self._profile.native_v4 if self._profile is not None else False
        self._native_v4: bool = bool(
            env_v4 if env_v4 is not None else extra.get("cowrie_backend_native_v4", default_v4)
        )
        default_max_cache, default_max_inflight = _default_profile_caps(
            self._storage_dir,
            self._profile.name if self._profile is not None else None,
            self._native_v4,
        )
        self._max_cache_bytes = int(extra.get("cowrie_max_cache_bytes", default_max_cache))
        self._max_inflight_bytes = int(extra.get("cowrie_max_inflight_bytes", default_max_inflight))
        self._layout_ver: int = 4 if self._native_v4 else VLLM_LAYOUT_VER
        # MambaSpec fails closed by default under V4 until vLLM exposes exact recurrent-state slot layout.
        self._v4_mamba_mode: str = str(
            os.environ.get("COWRIE_V4_MAMBA_MODE", extra.get("cowrie_v4_mamba_mode", "fail_closed"))
        ).strip().lower()
        self._v4_num_blocks: int = int(getattr(kv_cache_config, "num_blocks", 0) or 0)
        self._v4_groups: list[dict[str, Any]] = []
        self._v4_layer_to_group: dict[str, int] = {}
        self._v4_layer_page_bytes: dict[str, int] = {}
        self._v4_layer_is_mamba: dict[str, bool] = {}
        self._v4_layer_meta: dict[str, dict[str, Any]] = {}
        self._v4_pending_save_reqs: dict[tuple[int, str], CowrieReqMeta] = {}
        self._req_all_group_blocks: dict[str, list[list[int]]] = {}
        for g_idx, grp in enumerate(getattr(kv_cache_config, "kv_cache_groups", None) or []):
            spec = getattr(grp, "kv_cache_spec", None)
            spec_cls = type(spec).__name__ if spec is not None else "UnknownSpec"
            g_bs = int(getattr(spec, "block_size", self._block_size) or self._block_size)
            g_layers = list(getattr(grp, "layer_names", None) or [])
            per_layer_specs = getattr(spec, "kv_cache_specs", None) or {}
            self._v4_groups.append({
                "group_idx": g_idx,
                "spec_class": spec_cls,
                "block_size": g_bs,
                "layer_names": g_layers,
            })
            for ln in g_layers:
                self._v4_layer_to_group[ln] = g_idx
                lspec = per_layer_specs.get(ln, spec)
                pbytes = int(getattr(lspec, "page_size_bytes", 0) or 0)
                if pbytes > 0:
                    self._v4_layer_page_bytes[ln] = pbytes
                lcls = type(lspec).__name__ if lspec is not None else spec_cls
                self._v4_layer_is_mamba[ln] = ("Mamba" in lcls)
        if self._native_v4 and self._v4_groups:
            self._block_size = max(int(g["block_size"]) for g in self._v4_groups)

        self._base_salt = self._make_topo_salt(self._tp_rank, self._pp_rank)

        self._lock = threading.Lock()
        self._dir_mtime_ns: int = -1
        self._index_by_len: dict[int, set[str]] = {}
        self._staging: dict[tuple[int, str], list[tuple[str, torch.Tensor]]] = {}
        self._fast_staging: dict[tuple[int, str], dict[str, Any]] = {}
        self._req_all_block_ids: dict[str, list[int]] = {}
        self._kv_caches: dict[str, torch.Tensor] = {}
        self._sorted_layer_names: list[str] = []
        self._layer_name_to_idx: dict[str, int] = {}

        # Write-path upgrade gated behind COWRIE_FAST_WRITE_PATH=1 (or profile / extra_config)
        env_fast = _env_flag("COWRIE_FAST_WRITE_PATH", None)
        default_fast = self._profile.fast_write_path if self._profile is not None else False
        self._fast_write_path: bool = bool(
            (env_fast if env_fast is not None else extra.get("cowrie_fast_write_path", default_fast))
            or self._native_v4
        )
        self._storage_fstype: str = str(extra.get("_test_storage_fstype") or _detect_path_fstype(self._storage_dir))

        # Admission gates from Profile E/C (Cloud gates OFF <32K tokens and on overlayfs; security always ON)
        default_min_ctx = self._profile.min_statepage_ctx_tokens if self._profile is not None else 0
        raw_min_ctx = os.environ.get("COWRIE_MIN_CTX_TOKENS")
        self._min_ctx_tokens: int = max(
            0,
            int(raw_min_ctx) if (raw_min_ctx is not None and raw_min_ctx.strip())
            else int(extra.get("cowrie_min_ctx_tokens", default_min_ctx)),
        )
        default_refuse_ovl = self._profile.refuse_overlayfs if self._profile is not None else False
        env_refuse_ovl = _env_flag("COWRIE_REFUSE_OVERLAYFS", None)
        self._refuse_overlayfs: bool = bool(
            env_refuse_ovl if env_refuse_ovl is not None else extra.get("cowrie_refuse_overlayfs", default_refuse_ovl)
        )
        self._statepage_gated_off: bool = bool(
            self._refuse_overlayfs and self._storage_fstype.lower() in ("overlay", "overlayfs")
        )
        if self._statepage_gated_off:
            logger.warning(
                "CowrieKVConnectorV1: StatePage gated OFF on overlayfs under %s (set dedicated local NVMe or /dev/shm).",
                self._profile.label if self._profile is not None else "COWRIE_REFUSE_OVERLAYFS=1",
            )

        if self._fast_write_path:
            env_dur = _env_flag("COWRIE_STATEPAGE_DURABLE", None)
            if env_dur is not None:
                self._durable = env_dur
            elif "cowrie_durable" in extra:
                self._durable = bool(extra["cowrie_durable"])
            elif self._profile is not None:
                self._durable = self._profile.durable_statepage
            else:
                # Policy split: durable=True on local persistent filesystems (btrfs/ext4/xfs),
                # durable=False on ephemeral container/RAM filesystems (overlay/tmpfs).
                self._durable = self._storage_fstype not in ("overlay", "overlayfs", "tmpfs", "ramfs")
            pinned_cap = int(
                os.environ.get(
                    "COWRIE_PINNED_SLAB_MAX_BYTES",
                    str(extra.get("cowrie_pinned_slab_max_bytes", DEFAULT_PINNED_SLAB_MAX_BYTES)),
                )
            )
            self._slab_pool: Optional[_ReusableSlabPool] = _ReusableSlabPool(
                pinned_cap_bytes=pinned_cap, max_pooled=3
            )
            self._d2h_stream: Optional[torch.cuda.Stream] = None
            io_workers = int(extra.get("cowrie_io_workers", 3))
        else:
            self._durable = True
            self._slab_pool = None
            self._d2h_stream = None
            io_workers = 2

        self._io_pool = ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="cowrie-kv-io")
        self._inflight_saves: set[tuple[int, str]] = set()
        self._inflight_bytes: int = 0
        self._role_name = getattr(role, "name", str(role)).lower()
        self._pid = os.getpid()
        self._instance_id = next(_INSTANCE_COUNTER)
        self._stats_path = (
            self._storage_dir
            / f"{_STATS_FILE_PREFIX}{self._role_name}_{self._topo_tag}_{self._pid}_{self._instance_id}.json"
        )
        self._stats: dict[str, Any] = {
            "role": self._role_name,
            "pid": self._pid,
            "instance_id": self._instance_id,
            "tp_rank": self._tp_rank,
            "tp_size": self._tp_size,
            "pp_rank": self._pp_rank,
            "pp_size": self._pp_size,
            "topo_tag": self._topo_tag,
            "model_sha": self._model_sha,
            "block_size": self._block_size,
            "runtime_id": VLLM_RUNTIME_ID,
            "layout_ver": self._layout_ver,
            "native_v4": self._native_v4,
            "v4_mamba_mode": self._v4_mamba_mode if self._native_v4 else "",
            "fast_write_path": self._fast_write_path,
            "durable": self._durable,
            "storage_fstype": self._storage_fstype,
            "profile": self._profile.name if self._profile is not None else "custom",
            "min_ctx_tokens": self._min_ctx_tokens,
            "refuse_overlayfs": self._refuse_overlayfs,
            "statepage_gated_off": self._statepage_gated_off,
            "verify_hash_always_on": True,
            "saves_skipped_below_min_ctx": 0,
            "saves_skipped_overlayfs": 0,
            "supports_hma": bool(SUPPORTS_HMA_NATIVE and isinstance(self, _SupportsHMA)),
            "supports_hma_native_import": bool(SUPPORTS_HMA_NATIVE),
            "max_cache_bytes": self._max_cache_bytes,
            "max_inflight_bytes": self._max_inflight_bytes,
            "kv_layout": "",
            "register_kv_caches_calls": 0,
            "registered_layers": 0,
            "get_num_new_matched_tokens_calls": 0,
            "scheduler_hits": 0,
            "scheduler_misses": 0,
            "scheduler_matched_tokens": 0,
            "update_state_after_alloc_load_calls": 0,
            "update_state_after_alloc_store_calls": 0,
            "build_connector_meta_calls": 0,
            "meta_load_requests": 0,
            "meta_store_requests": 0,
            "request_finished_calls": 0,
            "request_finished_all_groups_calls": 0,
            "start_load_kv_calls": 0,
            "loads_completed": 0,
            "loads_failed": 0,
            "loaded_tokens": 0,
            "loaded_bytes": 0,
            "load_ms_total": 0.0,
            "save_kv_layer_calls": 0,
            "wait_for_save_calls": 0,
            "saves_submitted": 0,
            "saves_completed": 0,
            "saves_failed": 0,
            "saves_skipped_inflight_cap": 0,
            "saved_tokens": 0,
            "saved_bytes": 0,
            "save_ms_total": 0.0,
            "shutdown_called": False,
        }
        self._scan_existing_index(force=True)
        self._flush_stats()

    def get_stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of this connector instance's runtime counters."""
        with self._lock:
            snap = dict(self._stats)
            snap["inflight_saves"] = len(self._inflight_saves)
            snap["inflight_bytes"] = self._inflight_bytes
            snap["indexed_shards"] = sum(len(v) for v in self._index_by_len.values())
            snap["updated_at_unix"] = round(time.time(), 6)
        return snap

    def _flush_stats(self) -> None:
        snap = self.get_stats()
        tmp_path = (
            self._storage_dir
            / f"{_STATS_FILE_PREFIX}tmp.{self._pid}.{threading.get_ident()}.{time.time_ns()}.json"
        )
        try:
            payload = json.dumps(snap, sort_keys=True).encode("utf-8")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(tmp_path), flags, 0o600)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            os.replace(str(tmp_path), str(self._stats_path))
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _make_topo_tag(self, tp_rank: int, pp_rank: int) -> str:
        return f"tp{tp_rank}of{self._tp_size}_pp{pp_rank}of{self._pp_size}"

    def _rank_doc_cid(
        self,
        base_doc_cid: str,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
    ) -> str:
        """Derive a rank-scoped `doc_cid` from the scheduler's broadcast `base_doc_cid`.
        Preserves bit-exact `base_doc_cid` for single-rank (`tp_size==1 && pp_size==1`) and rank (0,0),
        while giving every non-zero TP/PP rank a deterministic rank-bound CID preventing cross-rank swaps."""
        if self._tp_size <= 1 and self._pp_size <= 1:
            return base_doc_cid
        r_tp = self._tp_rank if tp_rank is None else tp_rank
        r_pp = self._pp_rank if pp_rank is None else pp_rank
        if r_tp == 0 and r_pp == 0:
            return base_doc_cid
        return cowrie.sha256_hex(f"{base_doc_cid}|{self._make_topo_tag(r_tp, r_pp)}".encode("utf-8"))

    def _make_topo_salt(self, tp_rank: int, pp_rank: int, lora_tag: str = "base") -> str:
        topo = self._make_topo_tag(tp_rank, pp_rank)
        v4_tag = f"|mm={self._v4_mamba_mode}" if self._native_v4 else ""
        return (
            f"m={self._model_sha}|{topo}|cd={self._cache_dtype}|md={self._model_dtype}"
            f"|lora={lora_tag}|tenant={self._tenant_id}|v={self._layout_ver}{v4_tag}"
        )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._native_v4:
            if any(self._v4_layer_is_mamba.values()) and self._v4_mamba_mode != "unsafe_experimental":
                raise ValueError(
                    "MambaSpec hybrid linear-attention state caches fail closed in CowrieKVConnectorV1 "
                    "(vLLM recurrent-state slot layout is not exposed cleanly; align/terminal scored 0/64 parity)."
                )
            self._v4_layer_meta.clear()
            mapped_caches: dict[str, torch.Tensor] = {}
            num_blocks = self._v4_num_blocks
            for layer_name, tensor in sorted(kv_caches.items()):
                page = self._v4_layer_page_bytes.get(layer_name, 0)
                is_mamba = self._v4_layer_is_mamba.get(layer_name, False)
                used_canonical_byte_view = False
                if (
                    num_blocks > 0
                    and page > 0
                    and hasattr(tensor, "untyped_storage")
                    and len(tensor.shape) >= 1
                    and (tensor.shape[0] == num_blocks or (tensor.shape[0] > num_blocks and tensor.shape[0] % num_blocks == 0))
                ):
                    ref = tensor if tensor.shape[0] == num_blocks else tensor.unflatten(0, (num_blocks, -1))
                    elem_size = ref.element_size()
                    byte_offset = ref.storage_offset() * elem_size
                    block_stride_bytes = page if is_mamba else (ref.stride(0) * elem_size)
                    storage = ref.untyped_storage()
                    need_bytes = byte_offset + max(0, num_blocks - 1) * block_stride_bytes + page
                    if block_stride_bytes >= page and need_bytes <= storage.nbytes():
                        byte_view = torch.tensor([], dtype=torch.uint8, device=ref.device).set_(
                            storage,
                            byte_offset,
                            (num_blocks, page),
                            (block_stride_bytes, 1),
                        )
                        mapped_caches[layer_name] = byte_view
                        self._v4_layer_meta[layer_name] = {
                            "block_axis": 0,
                            "shape": [num_blocks, page],
                            "dtype": str(byte_view.dtype),
                            "orig_dtype": str(tensor.dtype),
                            "group_idx": self._v4_layer_to_group.get(layer_name, 0),
                            "canonical_byte_view": True,
                            "orig_shape": list(int(d) for d in tensor.shape),
                            "page_size_bytes": page,
                            "block_stride_bytes": block_stride_bytes,
                        }
                        used_canonical_byte_view = True
                if not used_canonical_byte_view:
                    shape = tuple(int(d) for d in tensor.shape)
                    if num_blocks > 0 and len(shape) >= 1 and shape[0] == num_blocks:
                        b_axis = 0
                    elif num_blocks > 0 and len(shape) >= 2 and shape[1] == num_blocks:
                        b_axis = 1
                    elif len(shape) >= 3 and shape[0] == 2:
                        b_axis = 1
                    else:
                        b_axis = 0
                    mapped_caches[layer_name] = tensor
                    self._v4_layer_meta[layer_name] = {
                        "block_axis": b_axis,
                        "shape": list(shape),
                        "dtype": str(tensor.dtype),
                        "orig_dtype": str(tensor.dtype),
                        "group_idx": self._v4_layer_to_group.get(layer_name, 0),
                        "canonical_byte_view": False,
                    }
            self._kv_caches = mapped_caches
            self._sorted_layer_names = sorted(self._kv_caches.keys())
            self._layer_name_to_idx = {name: i for i, name in enumerate(self._sorted_layer_names)}
            with self._lock:
                self._stats["register_kv_caches_calls"] += 1
                self._stats["registered_layers"] = len(self._kv_caches)
                self._stats["kv_layout"] = f"native_v4_g{max(1, len(self._v4_groups))}"
            self._flush_stats()
            return
        detected: set[str] = set()
        for layer_name, tensor in kv_caches.items():
            try:
                layout = _detect_kv_layout(tensor, self._spec_is_mla, self._block_size)
            except ValueError as exc:
                raise ValueError(f"Layer {layer_name!r}: {exc}") from exc
            detected.add(_canonical_layout_label(layout))
        self._kv_caches = dict(kv_caches)
        self._sorted_layer_names = sorted(self._kv_caches.keys())
        self._layer_name_to_idx = {name: i for i, name in enumerate(self._sorted_layer_names)}
        with self._lock:
            self._stats["register_kv_caches_calls"] += 1
            self._stats["registered_layers"] = len(self._kv_caches)
            if len(detected) == 1 and not self._stats["kv_layout"]:
                self._stats["kv_layout"] = next(iter(detected))
        self._flush_stats()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        self._requests_need_load.pop(request.request_id, None)
        self._requests_pending_store.pop(request.request_id, None)
        self._cached_sched_matches.pop(request.request_id, None)
        self._req_all_block_ids.pop(request.request_id, None)
        self._req_all_group_blocks.pop(request.request_id, None)
        with self._lock:
            self._stats["request_finished_calls"] += 1
        self._flush_stats()
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        self._requests_need_load.pop(request.request_id, None)
        self._requests_pending_store.pop(request.request_id, None)
        self._cached_sched_matches.pop(request.request_id, None)
        self._req_all_block_ids.pop(request.request_id, None)
        self._req_all_group_blocks.pop(request.request_id, None)
        with self._lock:
            self._stats["request_finished_all_groups_calls"] += 1
        self._flush_stats()
        return False, None

    def shutdown(self) -> None:
        self._io_pool.shutdown(wait=True)
        with self._lock:
            self._stats["shutdown_called"] = True
        self._flush_stats()

    def _shard_path(self, num_tokens: int, doc_cid: str, topo_tag: Optional[str] = None) -> Path:
        tt = topo_tag or self._topo_tag
        return self._storage_dir / f"vllm_{self._model_tag}_{tt}_{num_tokens}_{doc_cid[:32]}.state.cowrie"

    def _scan_existing_index(self, force: bool = False) -> None:
        try:
            cur_mtime = os.stat(self._storage_dir).st_mtime_ns
        except OSError:
            return
        prefix = f"vllm_{self._model_tag}_{self._topo_tag}_"
        with self._lock:
            if not force and cur_mtime == self._dir_mtime_ns:
                return
            self._dir_mtime_ns = cur_mtime
            self._index_by_len.clear()
            for f in self._storage_dir.glob(f"{prefix}*.state.cowrie"):
                rest = f.name[len(prefix):]
                parts = rest.split("_", 1)
                if len(parts) == 2 and parts[0].isdigit():
                    nt = int(parts[0])
                    if nt > 0 and nt % self._block_size == 0:
                        self._index_by_len.setdefault(nt, set()).add(f.name)

    def _evict_lru_if_needed(self, keep_name: Optional[str] = None) -> None:
        if self._max_cache_bytes <= 0:
            return
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for f in self._storage_dir.glob(f"vllm_{self._model_tag}_{self._topo_tag}_*.state.cowrie"):
            try:
                st = f.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, f))
        if total <= self._max_cache_bytes:
            return
        entries.sort(key=lambda x: x[0])  # oldest mtime first
        for _, sz, f in entries:
            if total <= self._max_cache_bytes:
                break
            if keep_name is not None and f.name == keep_name:
                continue
            try:
                f.unlink()
                total -= sz
                with self._lock:
                    for s in self._index_by_len.values():
                        s.discard(f.name)
            except OSError:
                continue

    def _candidate_lengths(self, max_tokens: int) -> list[int]:
        # Multi-process vLLM V1: refresh directory index when worker processes persist new shards.
        self._scan_existing_index(force=False)
        with self._lock:
            lengths = [nt for nt, files in self._index_by_len.items() if files and 0 < nt <= max_tokens]
        lengths.sort(reverse=True)
        return lengths

    def _all_ranks_ready(
        self, base_doc_cid: str, num_tokens: int
    ) -> bool:
        if self._tp_size <= 1 and self._pp_size <= 1:
            return True
        for r_tp in range(self._tp_size):
            for r_pp in range(self._pp_size):
                rcid = self._rank_doc_cid(base_doc_cid, r_tp, r_pp)
                rsp = self._shard_path(num_tokens, rcid, self._make_topo_tag(r_tp, r_pp))
                if not rsp.is_file():
                    return False
                if r_tp != self._tp_rank or r_pp != self._pp_rank:
                    try:
                        cowrie.probe_statepage_header(
                            str(rsp),
                            expected_model_sha=self._model_sha,
                            expected_doc_cid=rcid,
                            expected_runtime_id=VLLM_RUNTIME_ID,
                        )
                    except cowrie.CowrieError:
                        return False
        return True

    def _find_longest_match(
        self, token_ids: list[int], mm_hashes: list[str], lora_tag: str = "base"
    ) -> Optional[tuple[str, int, Path]]:
        if self._statepage_gated_off:
            return None
        max_valid = aligned_prefix_tokens(len(token_ids), self._block_size)
        if max_valid <= 0 or max_valid < self._min_ctx_tokens:
            return None
        salt = self._make_topo_salt(self._tp_rank, self._pp_rank, lora_tag)
        for nt in self._candidate_lengths(max_valid):
            cid = _hash_prefix(token_ids, nt, mm_hashes, salt)
            sp = self._shard_path(nt, cid)
            if not sp.is_file():
                continue
            try:
                # O(1) header + HMAC + pin probe in scheduler thread (no multi-GB payload Merkle scan).
                # Full payload Merkle verification runs unconditionally once inside worker `start_load_kv`.
                cowrie.probe_statepage_header(
                    str(sp),
                    expected_model_sha=self._model_sha,
                    expected_doc_cid=cid,
                    expected_runtime_id=VLLM_RUNTIME_ID,
                )
            except cowrie.CowrieError:
                continue
            if not self._all_ranks_ready(cid, nt):
                continue
            return cid, nt, sp
        return None

    # ==============================
    # Scheduler-side V1 protocol
    # ==============================

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        hit = self._find_longest_match(
            list(request.prompt_token_ids or []),
            _extract_mm_hashes(request),
            _request_lora_tag(request),
        )
        if hit is None:
            self._cached_sched_matches.pop(request.request_id, None)
            with self._lock:
                self._stats["get_num_new_matched_tokens_calls"] += 1
                self._stats["scheduler_misses"] += 1
                misses = self._stats["scheduler_misses"]
            if misses == 1 or misses % 64 == 0:
                self._flush_stats()
            return 0, False
        _, matched_tokens, _ = hit
        if matched_tokens <= num_computed_tokens:
            self._cached_sched_matches.pop(request.request_id, None)
            with self._lock:
                self._stats["get_num_new_matched_tokens_calls"] += 1
                self._stats["scheduler_misses"] += 1
                misses = self._stats["scheduler_misses"]
            if misses == 1 or misses % 64 == 0:
                self._flush_stats()
            return 0, False
        self._cached_sched_matches[request.request_id] = hit
        new_matched = matched_tokens - num_computed_tokens
        with self._lock:
            self._stats["get_num_new_matched_tokens_calls"] += 1
            self._stats["scheduler_hits"] += 1
            self._stats["scheduler_matched_tokens"] += int(new_matched)
        self._flush_stats()
        return new_matched, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        cached = self._cached_sched_matches.pop(request.request_id, None)
        if num_external_tokens > 0:
            hit = cached if cached is not None else self._find_longest_match(
                list(request.prompt_token_ids or []),
                _extract_mm_hashes(request),
                _request_lora_tag(request),
            )
            matched = hit[1] if hit is not None else num_external_tokens
            self._requests_need_load[request.request_id] = (request, matched)
            with self._lock:
                self._stats["update_state_after_alloc_load_calls"] += 1
        else:
            self._requests_pending_store[request.request_id] = request
            with self._lock:
                self._stats["update_state_after_alloc_store_calls"] += 1

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = CowrieConnectorMetadata()
        consumed_load_ids: set[str] = set()
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = list(new_req.prompt_token_ids or [])
            mm_hashes = _extract_mm_hashes(new_req)
            req_lora = _request_lora_tag(new_req)
            req_salt = self._make_topo_salt(self._tp_rank, self._pp_rank, req_lora)
            if new_req.req_id in self._requests_need_load:
                _, matched_toks = self._requests_need_load[new_req.req_id]
                consumed_load_ids.add(new_req.req_id)
                rm = CowrieReqMeta.build(
                    new_req.req_id,
                    token_ids,
                    new_req.block_ids[0],
                    self._block_size,
                    matched_toks,
                    False,
                    mm_hashes,
                    req_salt,
                    all_group_blocks=tuple(list(g) for g in new_req.block_ids),
                )
                if rm is not None:
                    meta.requests.append(rm)
            else:
                self._req_all_block_ids[new_req.req_id] = list(new_req.block_ids[0])
                self._req_all_group_blocks[new_req.req_id] = [list(g) for g in new_req.block_ids]
                num_sched = int(scheduler_output.num_scheduled_tokens.get(new_req.req_id, len(token_ids)))
                alloc_cap = len(new_req.block_ids[0]) * self._block_size
                ready_toks = min(num_sched, len(token_ids))
                full_target = aligned_prefix_tokens(len(token_ids), self._block_size)
                # Under fast_write_path, avoid saving partial intermediate prefill chunks when prompt spans
                # multiple chunked-prefill steps — save the full prompt prefix once the last chunk finishes.
                if self._fast_write_path and ready_toks < full_target:
                    store_toks = 0
                else:
                    store_toks = min(aligned_prefix_tokens(ready_toks, self._block_size), alloc_cap)
                    store_toks = (store_toks // self._block_size) * self._block_size
                if store_toks > 0:
                    if self._statepage_gated_off:
                        with self._lock:
                            self._stats["saves_skipped_overlayfs"] += 1
                    elif store_toks < self._min_ctx_tokens:
                        with self._lock:
                            self._stats["saves_skipped_below_min_ctx"] += 1
                    else:
                        cid = _hash_prefix(token_ids, store_toks, mm_hashes, req_salt)
                        if not (self._shard_path(store_toks, cid).is_file() and self._all_ranks_ready(cid, store_toks)):
                            rm = CowrieReqMeta.build(
                                new_req.req_id,
                                token_ids,
                                new_req.block_ids[0],
                                self._block_size,
                                store_toks,
                                True,
                                mm_hashes,
                                req_salt,
                                all_group_blocks=tuple(list(g) for g in new_req.block_ids),
                            )
                            if rm is not None:
                                meta.requests.append(rm)
                                if store_toks >= full_target:
                                    self._requests_pending_store.pop(new_req.req_id, None)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed_ids = getattr(cached_reqs, "resumed_req_ids", None)
        for i, req_id in enumerate(cached_reqs.req_ids):
            total_tokens = cached_reqs.num_computed_tokens[i] + scheduler_output.num_scheduled_tokens[req_id]
            new_block_ids = cached_reqs.new_block_ids[i]
            if new_block_ids is not None and req_id in self._req_all_block_ids:
                self._req_all_block_ids[req_id].extend(new_block_ids[0])
            if new_block_ids is not None and req_id in self._req_all_group_blocks:
                acc = self._req_all_group_blocks[req_id]
                for gi in range(min(len(acc), len(new_block_ids))):
                    acc[gi].extend(new_block_ids[gi])
            if req_id in self._requests_need_load and (resumed_ids is None or req_id in resumed_ids):
                request, matched_toks = self._requests_need_load[req_id]
                consumed_load_ids.add(req_id)
                req_salt = self._make_topo_salt(self._tp_rank, self._pp_rank, _request_lora_tag(request))
                if new_block_ids is not None:
                    req_tokens = getattr(request, "all_token_ids", None) or request.prompt_token_ids or []
                    rm = CowrieReqMeta.build(
                        req_id,
                        list(req_tokens[:total_tokens]),
                        new_block_ids[0],
                        self._block_size,
                        min(matched_toks, aligned_prefix_tokens(total_tokens, self._block_size)),
                        False,
                        _extract_mm_hashes(request),
                        req_salt,
                        all_group_blocks=tuple(list(g) for g in new_block_ids),
                    )
                    if rm is not None:
                        meta.requests.append(rm)
            elif req_id in self._requests_pending_store:
                # Chunked prefill completion: save full block-aligned prompt prefix once computed.
                request = self._requests_pending_store[req_id]
                prompt_toks = list(request.prompt_token_ids or [])
                target_store = aligned_prefix_tokens(len(prompt_toks), self._block_size)
                all_blks = self._req_all_block_ids.get(req_id) or (new_block_ids[0] if new_block_ids is not None else [])
                all_gblks = tuple(self._req_all_group_blocks[req_id]) if req_id in self._req_all_group_blocks else (
                    tuple(list(g) for g in new_block_ids) if new_block_ids is not None else None
                )
                if target_store > 0 and total_tokens >= target_store and all_blks:
                    if self._statepage_gated_off:
                        with self._lock:
                            self._stats["saves_skipped_overlayfs"] += 1
                    elif target_store < self._min_ctx_tokens:
                        with self._lock:
                            self._stats["saves_skipped_below_min_ctx"] += 1
                    else:
                        mm_hashes = _extract_mm_hashes(request)
                        req_salt = self._make_topo_salt(self._tp_rank, self._pp_rank, _request_lora_tag(request))
                        cid = _hash_prefix(prompt_toks, target_store, mm_hashes, req_salt)
                        if not (self._shard_path(target_store, cid).is_file() and self._all_ranks_ready(cid, target_store)):
                            rm = CowrieReqMeta.build(
                                req_id,
                                prompt_toks,
                                all_blks,
                                self._block_size,
                                target_store,
                                True,
                                mm_hashes,
                                req_salt,
                                all_group_blocks=all_gblks,
                            )
                            if rm is not None:
                                meta.requests.append(rm)
                    self._requests_pending_store.pop(req_id, None)

        for rid in consumed_load_ids:
            self._requests_need_load.pop(rid, None)
        n_load = sum(1 for r in meta.requests if not r.is_store)
        n_store = sum(1 for r in meta.requests if r.is_store)
        with self._lock:
            self._stats["build_connector_meta_calls"] += 1
            self._stats["meta_load_requests"] += n_load
            self._stats["meta_store_requests"] += n_store
            should_flush = bool(meta.requests) or self._stats["build_connector_meta_calls"] == 1
        if should_flush:
            self._flush_stats()
        return meta

    # ==============================
    # Worker-side V1 protocol
    # ==============================

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, CowrieConnectorMetadata) or not metadata.requests:
            return
        if self._native_v4:
            self._start_load_kv_v4(metadata)
            return
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            attn_metadata = kwargs.get("attn_metadata")
        if attn_metadata is None:
            return
        is_mla = self._spec_is_mla or _is_mla_metadata(attn_metadata)

        attn_layers: list[tuple[str, torch.Tensor]] = []
        if self._kv_caches:
            for layer_name in sorted(self._kv_caches.keys()):
                attn_layers.append((layer_name, self._kv_caches[layer_name]))
        else:
            for layer_name in sorted(forward_context.no_compile_layers.keys()):
                layer = forward_context.no_compile_layers[layer_name]
                kv_attr = getattr(layer, "kv_cache", None)
                if kv_attr is not None:
                    kv_tensor = kv_attr[forward_context.virtual_engine] if isinstance(kv_attr, (list, tuple)) else kv_attr
                    attn_layers.append((layer_name, kv_tensor))
        if not attn_layers:
            return

        sample_layer = attn_layers[0][1]
        layout = _detect_kv_layout(sample_layer, is_mla, self._block_size)
        with self._lock:
            self._stats["start_load_kv_calls"] += 1
            if not self._stats["kv_layout"]:
                self._stats["kv_layout"] = _canonical_layout_label(layout)
        kv_quant, _ = _kv_dtype_tag(sample_layer.dtype)
        any_load = False

        for req in metadata.requests:
            if req.is_store:
                continue
            any_load = True
            rank_cid = self._rank_doc_cid(req.doc_cid)
            sp = self._shard_path(req.num_tokens, rank_cid)
            t_load0 = time.perf_counter()
            try:
                with cowrie.MappedStatePageView(
                    str(sp),
                    expected_model_sha=self._model_sha,
                    expected_doc_cid=rank_cid,
                    expected_runtime_id=VLLM_RUNTIME_ID,
                    expected_kv_quant=kv_quant,
                    verify_hash=True,
                ) as mp:
                    n_bytes = len(mp.buffer)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        raw_u8 = torch.frombuffer(mp.buffer, dtype=torch.uint8)
                    stacked_cpu = raw_u8.view(sample_layer.dtype)
                    # Synchronous host-to-device copy ensures mp.buffer is finished before munmap on __exit__.
                    stacked_gpu = stacked_cpu.to(device=sample_layer.device, non_blocking=False)
                    slots = req.slot_mapping.to(device=sample_layer.device, non_blocking=False)
                    n_layers = len(attn_layers)

                    if layout == "mla_4d":
                        # Standardized vLLM 0.34 MLA view: (num_blocks, 1, block_size, kv_lora+rope)
                        stacked_gpu = stacked_gpu.reshape(n_layers, req.num_tokens, -1)
                        for idx, (_, dst_layer) in enumerate(attn_layers):
                            page_size = int(dst_layer.shape[2])
                            blk_idx = slots // page_size
                            blk_off = slots % page_size
                            dst_layer[blk_idx, 0, blk_off, :] = stacked_gpu[idx]
                    elif layout == "mla_3d":
                        # Squeezed MLA view: (num_blocks, block_size, kv_lora+rope)
                        stacked_gpu = stacked_gpu.reshape(n_layers, req.num_tokens, -1)
                        for idx, (_, dst_layer) in enumerate(attn_layers):
                            page_size = int(dst_layer.shape[1])
                            blk_idx = slots // page_size
                            blk_off = slots % page_size
                            dst_layer[blk_idx, blk_off, :] = stacked_gpu[idx]
                    elif layout == "2_blocks_first":
                        # Legacy FlashAttention view: (2, num_blocks, block_size, ...)
                        stacked_gpu = stacked_gpu.reshape(n_layers, 2, req.num_tokens, -1)
                        for idx, (_, dst_layer) in enumerate(attn_layers):
                            page_size = int(dst_layer.shape[2])
                            tail_shape = dst_layer.shape[3:]
                            blk_idx = slots // page_size
                            blk_off = slots % page_size
                            dst_layer[0, blk_idx, blk_off, ...] = stacked_gpu[idx, 0].reshape(
                                req.num_tokens, *tail_shape
                            )
                            dst_layer[1, blk_idx, blk_off, ...] = stacked_gpu[idx, 1].reshape(
                                req.num_tokens, *tail_shape
                            )
                    else:  # "blocks_2_first": (num_blocks, 2, block_size, ...)
                        stacked_gpu = stacked_gpu.reshape(n_layers, 2, req.num_tokens, -1)
                        for idx, (_, dst_layer) in enumerate(attn_layers):
                            page_size = int(dst_layer.shape[2])
                            tail_shape = dst_layer.shape[3:]
                            blk_idx = slots // page_size
                            blk_off = slots % page_size
                            dst_layer[blk_idx, 0, blk_off, ...] = stacked_gpu[idx, 0].reshape(
                                req.num_tokens, *tail_shape
                            )
                            dst_layer[blk_idx, 1, blk_off, ...] = stacked_gpu[idx, 1].reshape(
                                req.num_tokens, *tail_shape
                            )
                    try:
                        os.utime(sp, None)
                    except OSError:
                        pass
                load_ms = (time.perf_counter() - t_load0) * 1000.0
                with self._lock:
                    self._stats["loads_completed"] += 1
                    self._stats["loaded_tokens"] += int(req.num_tokens)
                    self._stats["loaded_bytes"] += int(n_bytes)
                    self._stats["load_ms_total"] = round(self._stats["load_ms_total"] + load_ms, 3)
            except (cowrie.CowrieError, RuntimeError, ValueError, OSError) as exc:
                # Fail CLOSED: scheduler already credited external prefix tokens for `req`;
                # proceeding on uninitialized GPU KV blocks would silently corrupt model output.
                with self._lock:
                    self._stats["loads_failed"] += 1
                self._flush_stats()
                logger.error("Cowrie StatePage verified load failed for %s: %s", sp.name, exc)
                raise RuntimeError(
                    f"Cowrie StatePage verified restore failed for {sp.name} (refusing uninitialized KV reuse): {exc}"
                ) from exc
        if any_load:
            self._flush_stats()

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, CowrieConnectorMetadata) or not metadata.requests:
            return
        if self._native_v4:
            with self._lock:
                self._stats["save_kv_layer_calls"] += 1
            for req in metadata.requests:
                if req.is_store:
                    rank_cid = self._rank_doc_cid(req.doc_cid)
                    self._v4_pending_save_reqs[(req.num_tokens, rank_cid)] = req
            return
        is_mla = self._spec_is_mla or _is_mla_metadata(attn_metadata)
        layout = _detect_kv_layout(kv_layer, is_mla, self._block_size)
        with self._lock:
            self._stats["save_kv_layer_calls"] += 1
            if not self._stats["kv_layout"]:
                self._stats["kv_layout"] = _canonical_layout_label(layout)

        for req in metadata.requests:
            if not req.is_store:
                continue
            rank_cid = self._rank_doc_cid(req.doc_cid)
            key = (req.num_tokens, rank_cid)
            is_cuda = bool(getattr(kv_layer, "is_cuda", False))
            if (
                self._fast_write_path
                and self._slab_pool is not None
                and hasattr(torch, "empty")
                and hasattr(kv_layer, "index_select")
                and layer_name in self._layer_name_to_idx
                and len(self._sorted_layer_names) > 0
            ):
                l_idx = self._layer_name_to_idx[layer_name]
                n_layers = len(self._sorted_layer_names)
                slots = req.slot_mapping.to(device=kv_layer.device, non_blocking=is_cuda)
                page_size = int(kv_layer.shape[1] if layout == "mla_3d" else kv_layer.shape[2])
                use_block_gather = (
                    req.num_tokens > 0
                    and req.num_tokens % page_size == 0
                    and slots.numel() == req.num_tokens
                )
                if use_block_gather:
                    blk_ids = slots[::page_size] // page_size
                    if layout == "mla_4d":
                        tmp = kv_layer.index_select(0, blk_ids)[:, 0, :, :].reshape(req.num_tokens, -1).contiguous()
                    elif layout == "mla_3d":
                        tmp = kv_layer.index_select(0, blk_ids).reshape(req.num_tokens, -1).contiguous()
                    elif layout == "2_blocks_first":
                        k_sl = kv_layer[0].index_select(0, blk_ids).reshape(req.num_tokens, -1)
                        v_sl = kv_layer[1].index_select(0, blk_ids).reshape(req.num_tokens, -1)
                        tmp = torch.stack((k_sl, v_sl), dim=0).contiguous()
                    else:  # blocks_2_first
                        sel = kv_layer.index_select(0, blk_ids)
                        k_sl = sel[:, 0, ...].reshape(req.num_tokens, -1)
                        v_sl = sel[:, 1, ...].reshape(req.num_tokens, -1)
                        tmp = torch.stack((k_sl, v_sl), dim=0).contiguous()
                else:
                    blk_idx = slots // page_size
                    blk_off = slots % page_size
                    if layout == "mla_4d":
                        tmp = kv_layer[blk_idx, 0, blk_off, :].reshape(req.num_tokens, -1).contiguous()
                    elif layout == "mla_3d":
                        tmp = kv_layer[blk_idx, blk_off, :].reshape(req.num_tokens, -1).contiguous()
                    elif layout == "2_blocks_first":
                        k_sl = kv_layer[0, blk_idx, blk_off, ...].reshape(req.num_tokens, -1)
                        v_sl = kv_layer[1, blk_idx, blk_off, ...].reshape(req.num_tokens, -1)
                        tmp = torch.stack((k_sl, v_sl), dim=0).contiguous()
                    else:
                        k_sl = kv_layer[blk_idx, 0, blk_off, ...].reshape(req.num_tokens, -1)
                        v_sl = kv_layer[blk_idx, 1, blk_off, ...].reshape(req.num_tokens, -1)
                        tmp = torch.stack((k_sl, v_sl), dim=0).contiguous()

                per_layer_bytes = tmp.numel() * tmp.element_size()
                total_bytes = n_layers * per_layer_bytes
                entry = self._fast_staging.get(key)
                if entry is None:
                    with self._lock:
                        skip = (
                            key in self._inflight_saves
                            or (
                                self._max_inflight_bytes > 0
                                and (self._inflight_bytes + total_bytes) > self._max_inflight_bytes
                            )
                            or (
                                self._max_cache_bytes > 0
                                and total_bytes > self._max_cache_bytes
                            )
                        )
                        if not skip:
                            self._inflight_saves.add(key)
                            self._inflight_bytes += total_bytes
                    if skip:
                        self._fast_staging[key] = {"skipped": True, "total_bytes": total_bytes}
                        continue
                    slab: Optional[torch.Tensor] = None
                    is_pinned = False
                    try:
                        slab, is_pinned = self._slab_pool.acquire(total_bytes, want_pinned=is_cuda)
                        kv_quant, _ = _kv_dtype_tag(tmp.dtype)
                        entry = {
                            "skipped": False,
                            "reserved": True,
                            "slab": slab,
                            "is_pinned": is_pinned,
                            "total_bytes": total_bytes,
                            "per_layer_bytes": per_layer_bytes,
                            "kv_quant": kv_quant,
                            "n_layers": n_layers,
                            "seen": 0,
                            "used_cuda": is_cuda,
                            "device": kv_layer.device if is_cuda else None,
                        }
                        self._fast_staging[key] = entry
                    except Exception:
                        if slab is not None:
                            self._slab_pool.release(slab, is_pinned)
                        with self._lock:
                            self._inflight_saves.discard(key)
                            self._inflight_bytes = max(0, self._inflight_bytes - total_bytes)
                        raise
                if entry["skipped"]:
                    continue

                off = l_idx * entry["per_layer_bytes"]
                dst_u8 = entry["slab"][off : off + per_layer_bytes]
                dst_view = dst_u8.view(tmp.dtype).reshape(tmp.shape)
                if is_cuda:
                    if self._d2h_stream is None:
                        self._d2h_stream = torch.cuda.Stream(device=kv_layer.device)
                    cur_stream = torch.cuda.current_stream(device=kv_layer.device)
                    self._d2h_stream.wait_stream(cur_stream)
                    with torch.cuda.stream(self._d2h_stream):
                        dst_view.copy_(tmp, non_blocking=entry["is_pinned"])
                    tmp.record_stream(self._d2h_stream)
                else:
                    dst_view.copy_(tmp)
                entry["seen"] += 1
                continue

            slots = req.slot_mapping.to(device=kv_layer.device)
            if layout == "mla_4d":
                page_size = int(kv_layer.shape[2])
                blk_idx = slots // page_size
                blk_off = slots % page_size
                sliced = kv_layer[blk_idx, 0, blk_off, :].reshape(req.num_tokens, -1).contiguous().cpu()
            elif layout == "mla_3d":
                page_size = int(kv_layer.shape[1])
                blk_idx = slots // page_size
                blk_off = slots % page_size
                sliced = kv_layer[blk_idx, blk_off, :].reshape(req.num_tokens, -1).contiguous().cpu()
            elif layout == "2_blocks_first":
                page_size = int(kv_layer.shape[2])
                blk_idx = slots // page_size
                blk_off = slots % page_size
                k_sl = kv_layer[0, blk_idx, blk_off, ...].reshape(req.num_tokens, -1)
                v_sl = kv_layer[1, blk_idx, blk_off, ...].reshape(req.num_tokens, -1)
                sliced = torch.stack((k_sl, v_sl), dim=0).contiguous().cpu()
            else:  # "blocks_2_first": (num_blocks, 2, block_size, ...)
                page_size = int(kv_layer.shape[2])
                blk_idx = slots // page_size
                blk_off = slots % page_size
                k_sl = kv_layer[blk_idx, 0, blk_off, ...].reshape(req.num_tokens, -1)
                v_sl = kv_layer[blk_idx, 1, blk_off, ...].reshape(req.num_tokens, -1)
                sliced = torch.stack((k_sl, v_sl), dim=0).contiguous().cpu()
            self._staging.setdefault(key, []).append((layer_name, sliced))

    def _persist_shard_bg(
        self,
        sp: Path,
        num_tokens: int,
        doc_cid: str,
        kv_quant: int,
        raw_bytes: bytes,
    ) -> None:
        key = (num_tokens, doc_cid)
        t_save0 = time.perf_counter()
        try:
            cowrie.save_statepage(
                str(sp),
                self._model_sha,
                doc_cid,
                num_tokens,
                raw_bytes,
                kv_quant=kv_quant,
                ssm_dtype=0,
                runtime_id=VLLM_RUNTIME_ID,
                layout_ver=self._layout_ver,
                durable=self._durable,
            )
            save_ms = (time.perf_counter() - t_save0) * 1000.0
            with self._lock:
                self._index_by_len.setdefault(num_tokens, set()).add(sp.name)
                self._stats["saves_completed"] += 1
                self._stats["saved_tokens"] += int(num_tokens)
                self._stats["saved_bytes"] += len(raw_bytes)
                self._stats["save_ms_total"] = round(self._stats["save_ms_total"] + save_ms, 3)
            self._evict_lru_if_needed(keep_name=sp.name)
        except Exception as exc:
            with self._lock:
                self._stats["saves_failed"] += 1
            logger.warning("Cowrie background StatePage save failed for %s: %s", sp.name, exc)
        finally:
            with self._lock:
                self._inflight_saves.discard(key)
                self._inflight_bytes = max(0, self._inflight_bytes - len(raw_bytes))
            self._flush_stats()

    def _persist_slab_bg(
        self,
        sp: Path,
        num_tokens: int,
        doc_cid: str,
        kv_quant: int,
        slab: torch.Tensor,
        total_bytes: int,
        is_pinned: bool,
        cuda_event: Any,
    ) -> None:
        key = (num_tokens, doc_cid)
        t_save0 = time.perf_counter()
        try:
            if cuda_event is not None:
                cuda_event.synchronize()
            # Zero-copy memoryview straight from reusable host slab into Rust libcowrie_core
            mv = slab[:total_bytes].numpy()
            cowrie.save_statepage(
                str(sp),
                self._model_sha,
                doc_cid,
                num_tokens,
                mv,
                kv_quant=kv_quant,
                ssm_dtype=0,
                runtime_id=VLLM_RUNTIME_ID,
                layout_ver=self._layout_ver,
                durable=self._durable,
            )
            save_ms = (time.perf_counter() - t_save0) * 1000.0
            with self._lock:
                self._index_by_len.setdefault(num_tokens, set()).add(sp.name)
                self._stats["saves_completed"] += 1
                self._stats["saved_tokens"] += int(num_tokens)
                self._stats["saved_bytes"] += int(total_bytes)
                self._stats["save_ms_total"] = round(self._stats["save_ms_total"] + save_ms, 3)
            self._evict_lru_if_needed(keep_name=sp.name)
        except Exception as exc:
            with self._lock:
                self._stats["saves_failed"] += 1
            logger.warning("Cowrie fast-path StatePage save failed for %s: %s", sp.name, exc)
        finally:
            if self._slab_pool is not None:
                self._slab_pool.release(slab, is_pinned)
            with self._lock:
                self._inflight_saves.discard(key)
                self._inflight_bytes = max(0, self._inflight_bytes - total_bytes)
            self._flush_stats()

    def _start_load_kv_v4(self, metadata: CowrieConnectorMetadata) -> None:
        """Self-describing block-opaque V4 multi-group StatePage restore (LBNHC GQA, MLA, MambaSpec/GDN)."""
        if not self._kv_caches:
            return
        with self._lock:
            self._stats["start_load_kv_calls"] += 1
        any_load = False
        for req in metadata.requests:
            if req.is_store:
                continue
            any_load = True
            rank_cid = self._rank_doc_cid(req.doc_cid)
            sp = self._shard_path(req.num_tokens, rank_cid)
            t_load0 = time.perf_counter()
            try:
                with cowrie.MappedStatePageView(
                    str(sp),
                    expected_model_sha=self._model_sha,
                    expected_doc_cid=rank_cid,
                    expected_runtime_id=VLLM_RUNTIME_ID,
                    expected_kv_quant=-1,
                    verify_hash=True,
                ) as mp:
                    buf = mp.buffer
                    n_bytes = len(buf)
                    if n_bytes < 8 or bytes(buf[:4]) != b"CWV4":
                        raise ValueError(f"Invalid V4 StatePage header magic in {sp.name}")
                    (m_len,) = struct.unpack("<I", bytes(buf[4:8]))
                    if 8 + m_len > n_bytes:
                        raise ValueError(f"Truncated V4 manifest in {sp.name}")
                    manifest = json.loads(bytes(buf[8 : 8 + m_len]).decode("utf-8"))
                    if int(manifest.get("v", 0)) != 4 or int(manifest.get("num_tokens", -1)) != int(req.num_tokens):
                        raise ValueError(f"V4 manifest contract mismatch in {sp.name}")
                    layers = manifest.get("layers") or []
                    if len(layers) != len(self._kv_caches):
                        raise ValueError(
                            f"V4 layer count mismatch: shard={len(layers)} live={len(self._kv_caches)}"
                        )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        raw_u8 = torch.frombuffer(buf, dtype=torch.uint8)
                    for entry in layers:
                        lname = entry["name"]
                        if lname not in self._kv_caches:
                            raise ValueError(f"V4 unknown layer {lname!r}")
                        dst = self._kv_caches[lname]
                        if str(dst.dtype) != entry["dtype"]:
                            raise ValueError(f"V4 dtype mismatch for {lname}: {dst.dtype} vs {entry['dtype']}")
                        live_orig_dtype = str(self._v4_layer_meta.get(lname, {}).get("orig_dtype", dst.dtype))
                        if "orig_dtype" in entry and live_orig_dtype != str(entry["orig_dtype"]):
                            raise ValueError(
                                f"V4 underlying KV dtype mismatch for {lname}: {live_orig_dtype} vs {entry['orig_dtype']}"
                            )
                        if entry.get("mamba_terminal"):
                            raise ValueError(f"Unsupported mamba_terminal V4 shard for {lname}")
                        b_axis = int(entry["block_axis"])
                        g_idx = int(entry["group_idx"])
                        n_blks = int(entry["n_blocks"])
                        shape = tuple(int(x) for x in entry["shape"])
                        off = int(entry["offset"])
                        nb = int(entry["nbytes"])
                        if off < 8 + m_len or nb < 0 or off + nb > n_bytes:
                            raise ValueError(
                                f"V4 layer {lname!r} byte slice [{off}:{off + nb}] out of bounds "
                                f"(header_end={8 + m_len}, payload={n_bytes})"
                            )
                        if g_idx < len(req.group_block_ids):
                            g_blks = req.group_block_ids[g_idx]
                        else:
                            g_bs = int(entry.get("group_block_size", self._block_size))
                            g_blks = (req.slot_mapping[::g_bs] // g_bs).tolist()
                        full_g_blks = g_blks[: int(entry.get("full_n_blocks", n_blks))]
                        sel_blks = full_g_blks[-1:] if entry.get("mamba_terminal") else full_g_blks[:n_blks]
                        if len(sel_blks) != n_blks:
                            raise ValueError(f"V4 block count mismatch for {lname}: {len(sel_blks)} vs {n_blks}")
                        src_cpu = raw_u8[off : off + nb].view(dst.dtype).reshape(shape)
                        src_dev = src_cpu.to(device=dst.device, non_blocking=False)
                        blk_t = torch.tensor(sel_blks, dtype=torch.long, device=dst.device)
                        if b_axis == 0:
                            dst[blk_t] = src_dev
                        elif b_axis == 1:
                            dst[:, blk_t] = src_dev
                        else:
                            raise ValueError(f"Unsupported V4 block_axis={b_axis} for {lname}")
                    try:
                        os.utime(sp, None)
                    except OSError:
                        pass
                load_ms = (time.perf_counter() - t_load0) * 1000.0
                with self._lock:
                    self._stats["loads_completed"] += 1
                    self._stats["loaded_tokens"] += int(req.num_tokens)
                    self._stats["loaded_bytes"] += int(n_bytes)
                    self._stats["load_ms_total"] = round(self._stats["load_ms_total"] + load_ms, 3)
            except (cowrie.CowrieError, RuntimeError, ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
                with self._lock:
                    self._stats["loads_failed"] += 1
                self._flush_stats()
                logger.error("Cowrie V4 StatePage verified load failed for %s: %s", sp.name, exc)
                raise RuntimeError(
                    f"Cowrie V4 StatePage verified restore failed for {sp.name}: {exc}"
                ) from exc
        if any_load:
            self._flush_stats()

    def _release_slab_safe(self, slab: torch.Tensor, is_pinned: bool, used_cuda: bool) -> None:
        """Synchronize the async D2H stream before returning a CUDA-staged slab to the pool."""
        if used_cuda and self._d2h_stream is not None:
            try:
                self._d2h_stream.synchronize()
            except Exception:
                pass
        if self._slab_pool is not None:
            self._slab_pool.release(slab, is_pinned)

    def _wait_for_save_v4(self, metadata: CowrieConnectorMetadata) -> None:
        """Self-describing block-opaque V4 multi-group StatePage save across ALL KV/SSM groups."""
        if not self._kv_caches:
            self._v4_pending_save_reqs.clear()
            return
        reqs_to_save: list[CowrieReqMeta] = []
        seen_keys: set[tuple[int, str]] = set()
        for req in metadata.requests:
            if req.is_store:
                rank_cid = self._rank_doc_cid(req.doc_cid)
                k = (req.num_tokens, rank_cid)
                if k not in seen_keys:
                    seen_keys.add(k)
                    reqs_to_save.append(req)
        for k, req in list(self._v4_pending_save_reqs.items()):
            if k not in seen_keys:
                seen_keys.add(k)
                reqs_to_save.append(req)
        self._v4_pending_save_reqs.clear()
        if not reqs_to_save:
            return
        with self._lock:
            self._stats["wait_for_save_calls"] += 1
        any_change = False
        for req in reqs_to_save:
            rank_cid = self._rank_doc_cid(req.doc_cid)
            key = (req.num_tokens, rank_cid)
            with self._lock:
                if key in self._inflight_saves:
                    continue
            # Build layer descriptors & gather contiguous per-layer block slices
            layer_entries: list[dict[str, Any]] = []
            gathered: list[tuple[torch.Tensor, int, int]] = []
            used_cuda = False
            cuda_dev = None
            cur_off = 0  # relative to payload start (after padded header)
            for lname in self._sorted_layer_names:
                t = self._kv_caches[lname]
                meta_l = self._v4_layer_meta.get(lname, {"block_axis": 0, "group_idx": 0})
                b_axis = int(meta_l["block_axis"])
                g_idx = int(meta_l["group_idx"])
                g_info = self._v4_groups[g_idx] if g_idx < len(self._v4_groups) else {
                    "spec_class": "UnknownSpec", "block_size": self._block_size
                }
                g_bs = int(g_info["block_size"])
                spec_cls = str(g_info["spec_class"])
                full_n_blks = req.num_tokens // g_bs
                if g_idx < len(req.group_block_ids):
                    raw_blks = req.group_block_ids[g_idx][:full_n_blks]
                else:
                    raw_blks = (req.slot_mapping[::g_bs] // g_bs).tolist()[:full_n_blks]
                is_mamba_layer = self._v4_layer_is_mamba.get(lname, "Mamba" in spec_cls)
                if is_mamba_layer and self._v4_mamba_mode != "unsafe_experimental":
                    raise ValueError(
                        "MambaSpec hybrid linear-attention state caches fail closed in CowrieKVConnectorV1"
                    )
                sel_blks = raw_blks
                if not sel_blks:
                    continue
                is_cuda = bool(getattr(t, "is_cuda", False))
                if is_cuda:
                    used_cuda = True
                    cuda_dev = t.device
                blk_t = torch.tensor(sel_blks, dtype=torch.long, device=t.device)
                tmp = t.index_select(b_axis, blk_t).contiguous()
                nb = tmp.numel() * tmp.element_size()
                cur_off = (cur_off + 63) & ~63
                layer_entries.append({
                    "name": lname,
                    "group_idx": g_idx,
                    "spec": spec_cls,
                    "group_block_size": g_bs,
                    "block_axis": b_axis,
                    "full_n_blocks": len(raw_blks),
                    "n_blocks": len(sel_blks),
                    "mamba_terminal": False,
                    "shape": list(tmp.shape),
                    "dtype": str(tmp.dtype),
                    "orig_dtype": str(meta_l.get("orig_dtype", tmp.dtype)),
                    "rel_offset": cur_off,
                    "nbytes": nb,
                })
                gathered.append((tmp, cur_off, nb))
                cur_off += nb

            if not gathered:
                continue
            # First pass manifest to know exact padded header size (multiple of 4096 B)
            manifest_probe = {"v": 4, "num_tokens": int(req.num_tokens), "mamba_mode": self._v4_mamba_mode, "layers": layer_entries}
            probe_bytes = json.dumps(manifest_probe, separators=(",", ":")).encode("utf-8")
            hdr_padded = ((8 + len(probe_bytes) + 64 + 4095) // 4096) * 4096
            for e in layer_entries:
                e["offset"] = hdr_padded + e.pop("rel_offset")
            manifest_bytes = json.dumps(
                {"v": 4, "num_tokens": int(req.num_tokens), "mamba_mode": self._v4_mamba_mode, "layers": layer_entries},
                separators=(",", ":"),
            ).encode("utf-8")
            while 8 + len(manifest_bytes) > hdr_padded:
                old_hdr_padded = hdr_padded
                hdr_padded = ((8 + len(manifest_bytes) + 4095) // 4096) * 4096
                delta = hdr_padded - old_hdr_padded
                for e in layer_entries:
                    e["offset"] += delta
                manifest_bytes = json.dumps(
                    {"v": 4, "num_tokens": int(req.num_tokens), "mamba_mode": self._v4_mamba_mode, "layers": layer_entries},
                    separators=(",", ":"),
                ).encode("utf-8")

            total_bytes = hdr_padded + cur_off
            with self._lock:
                if key in self._inflight_saves:
                    continue
                if (
                    (self._max_inflight_bytes > 0 and (self._inflight_bytes + total_bytes) > self._max_inflight_bytes)
                    or (self._max_cache_bytes > 0 and total_bytes > self._max_cache_bytes)
                ):
                    self._stats["saves_skipped_inflight_cap"] += 1
                    any_change = True
                    continue
                self._inflight_saves.add(key)
                self._inflight_bytes += total_bytes
                self._stats["saves_submitted"] += 1
                any_change = True

            slab: Optional[torch.Tensor] = None
            is_pinned = False
            try:
                slab, is_pinned = self._slab_pool.acquire(total_bytes, want_pinned=used_cuda)
                hdr_raw = b"CWV4" + struct.pack("<I", len(manifest_bytes)) + manifest_bytes
                slab[: len(hdr_raw)].copy_(torch.frombuffer(bytearray(hdr_raw), dtype=torch.uint8))
                # Zero header padding and inter-layer 64B alignment gaps on reused slabs (no cross-request bleed).
                if len(hdr_raw) < hdr_padded:
                    slab[len(hdr_raw):hdr_padded].zero_()
                prev_end = hdr_padded
                for _, rel_off, nb in gathered:
                    off = hdr_padded + rel_off
                    if off > prev_end:
                        slab[prev_end:off].zero_()
                    prev_end = off + nb
                if used_cuda and cuda_dev is not None:
                    if self._d2h_stream is None:
                        self._d2h_stream = torch.cuda.Stream(device=cuda_dev)
                    self._d2h_stream.wait_stream(torch.cuda.current_stream(device=cuda_dev))
                    with torch.cuda.stream(self._d2h_stream):
                        for tmp, rel_off, nb in gathered:
                            off = hdr_padded + rel_off
                            dst_view = slab[off : off + nb].view(tmp.dtype).reshape(tmp.shape)
                            dst_view.copy_(tmp, non_blocking=is_pinned)
                            tmp.record_stream(self._d2h_stream)
                    cuda_event = torch.cuda.Event()
                    cuda_event.record(self._d2h_stream)
                else:
                    for tmp, rel_off, nb in gathered:
                        off = hdr_padded + rel_off
                        slab[off : off + nb].view(tmp.dtype).reshape(tmp.shape).copy_(tmp)
                    cuda_event = None

                sp = self._shard_path(req.num_tokens, rank_cid)
                self._io_pool.submit(
                    self._persist_slab_bg,
                    sp,
                    req.num_tokens,
                    rank_cid,
                    0,
                    slab,
                    total_bytes,
                    is_pinned,
                    cuda_event,
                )
            except Exception:
                if slab is not None:
                    self._release_slab_safe(slab, is_pinned, used_cuda)
                with self._lock:
                    self._inflight_saves.discard(key)
                    self._inflight_bytes = max(0, self._inflight_bytes - total_bytes)
                    self._stats["saves_failed"] += 1
                raise
        if any_change:
            self._flush_stats()

    def wait_for_save(self) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, CowrieConnectorMetadata):
            return
        if self._native_v4:
            self._wait_for_save_v4(metadata)
            return
        if not self._staging and not self._fast_staging:
            return
        with self._lock:
            self._stats["wait_for_save_calls"] += 1
        any_change = False
        try:
            for req in metadata.requests:
                rank_cid = self._rank_doc_cid(req.doc_cid)
                key = (req.num_tokens, rank_cid)
                if not req.is_store:
                    continue
                if key in self._fast_staging:
                    entry = self._fast_staging.pop(key)
                    nbytes = int(entry["total_bytes"])
                    if entry.get("skipped"):
                        with self._lock:
                            self._stats["saves_skipped_inflight_cap"] += 1
                            any_change = True
                        continue
                    slab = entry["slab"]
                    is_pinned = bool(entry["is_pinned"])
                    used_cuda = bool(entry.get("used_cuda", False))
                    reserved = bool(entry.get("reserved", False))
                    if entry["seen"] != entry["n_layers"]:
                        self._release_slab_safe(slab, is_pinned, used_cuda)
                        if reserved:
                            with self._lock:
                                self._inflight_saves.discard(key)
                                self._inflight_bytes = max(0, self._inflight_bytes - nbytes)
                        continue
                    cuda_event = None
                    if used_cuda and self._d2h_stream is not None:
                        cuda_event = torch.cuda.Event()
                        cuda_event.record(self._d2h_stream)
                    aborted = False
                    with self._lock:
                        if reserved:
                            self._stats["saves_submitted"] += 1
                            any_change = True
                        elif key in self._inflight_saves:
                            aborted = True
                        elif self._max_inflight_bytes > 0 and (self._inflight_bytes + nbytes) > self._max_inflight_bytes:
                            self._stats["saves_skipped_inflight_cap"] += 1
                            any_change = True
                            aborted = True
                        else:
                            self._inflight_saves.add(key)
                            self._inflight_bytes += nbytes
                            self._stats["saves_submitted"] += 1
                            any_change = True
                    if aborted:
                        self._release_slab_safe(slab, is_pinned, used_cuda)
                        continue
                    sp = self._shard_path(req.num_tokens, rank_cid)
                    try:
                        self._io_pool.submit(
                            self._persist_slab_bg,
                            sp,
                            req.num_tokens,
                            rank_cid,
                            int(entry["kv_quant"]),
                            slab,
                            nbytes,
                            is_pinned,
                            cuda_event,
                        )
                    except Exception:
                        self._release_slab_safe(slab, is_pinned, used_cuda)
                        with self._lock:
                            self._inflight_saves.discard(key)
                            self._inflight_bytes = max(0, self._inflight_bytes - nbytes)
                            self._stats["saves_failed"] += 1
                        raise
                    continue

                if key not in self._staging:
                    continue
                items = self._staging.pop(key)
                items.sort(key=lambda kv: kv[0])
                stacked = torch.stack([t for _, t in items], dim=0).contiguous()
                kv_quant, _ = _kv_dtype_tag(stacked.dtype)
                raw_bytes = stacked.view(torch.uint8).numpy().tobytes()
                nbytes = len(raw_bytes)
                with self._lock:
                    if key in self._inflight_saves:
                        continue
                    if (
                        (self._max_inflight_bytes > 0 and (self._inflight_bytes + nbytes) > self._max_inflight_bytes)
                        or (self._max_cache_bytes > 0 and nbytes > self._max_cache_bytes)
                    ):
                        self._stats["saves_skipped_inflight_cap"] += 1
                        any_change = True
                        logger.warning(
                            "Skipping Cowrie KV save (%d B): host-RAM inflight/cache cap reached (inflight=%d B, cache=%d B)",
                            nbytes,
                            self._max_inflight_bytes,
                            self._max_cache_bytes,
                        )
                        continue
                    self._inflight_saves.add(key)
                    self._inflight_bytes += nbytes
                    self._stats["saves_submitted"] += 1
                    any_change = True
                sp = self._shard_path(req.num_tokens, rank_cid)
                try:
                    self._io_pool.submit(
                        self._persist_shard_bg, sp, req.num_tokens, rank_cid, kv_quant, raw_bytes
                    )
                except Exception:
                    with self._lock:
                        self._inflight_saves.discard(key)
                        self._inflight_bytes = max(0, self._inflight_bytes - nbytes)
                        self._stats["saves_failed"] += 1
                    raise
        finally:
            self._staging.clear()
            for orphan_key, orphan in self._fast_staging.items():
                if not orphan.get("skipped") and "slab" in orphan:
                    self._release_slab_safe(
                        orphan["slab"],
                        bool(orphan.get("is_pinned", False)),
                        bool(orphan.get("used_cuda", False)),
                    )
                    if orphan.get("reserved"):
                        with self._lock:
                            self._inflight_saves.discard(orphan_key)
                            self._inflight_bytes = max(0, self._inflight_bytes - int(orphan.get("total_bytes", 0)))
            self._fast_staging.clear()
            if any_change:
                self._flush_stats()


def register_vllm_plugin() -> None:
    """Entry-point hook for `vllm.general_plugins` so CowrieKVConnectorV1 is auto-discoverable."""
    from cowrie_vllm_adapters._plugin import register_vllm_plugin as _reg
    _reg()
