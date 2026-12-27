# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Hardware-adaptive conservative ceiling configuration layer.

Probes host CPU affinity, physical cores (deduplicating SMT/HT siblings),
Linux cgroup v2/v1 CPU & memory limits, available RAM, and visible GPUs
(strictly non-allocating: respects ``CUDA_VISIBLE_DEVICES`` and never
eagerly initializes a CUDA context or imports ``torch`` during probing).

Policy ("CPU vs GPU — pick whichever is faster per workload"):
- Drive C simulation & rule-based ``Evaluator`` (IDM, PDM, constant_velocity):
  multi-core CPU with conservative ~75% physical core ceiling, empirically
  calibrated workload upper caps (24 for IDM/CV, 48 for compute-heavy PDM),
  in-process C-thread vs multiprocess RAM accounting, and ``OMP_NUM_THREADS``
  control via ``apply_omp_num_threads()``.
- WOSAC 32-rollout realism metric computation: multi-core CPU via native C++
  BVH/AVX2/std::thread kernels (faster than GPU, zero VRAM), capped at 48
  threads (R15 lazy 3-tier MapAsset + buf_R=1 + skip_metrics=2 eliminated the
  former cross-socket NUMA cliff), sharded by complete ``unique_map_id``
  (``scenario_id``) groups.
- Neural inference (SMART, PPO, WorldModel, Conditioned*, Hybrid) & training:
  prefer GPU (``cuda``) when available with empirically calibrated VRAM-scaled
  multiple-of-8 batch sizes (SMART capped at 128), falling back gracefully to
  ``cpu`` when no GPU is present.
- Manual overrides ALWAYS win over ``"auto"`` defaults.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any


log = logging.getLogger("hardware")

_MIB = 1024 * 1024
_GIB = 1024 * _MIB

# Conservative utilization ceilings
DEFAULT_CPU_UTILIZATION = 0.75
DEFAULT_RAM_UTILIZATION = 0.75
DEFAULT_VRAM_UTILIZATION = 0.70

# Per-process RAM budgets for multiprocess ("spawn") fallback workers (bytes)
RAM_PER_WORKER_DRIVE_EVAL = 768 * _MIB
RAM_PER_WORKER_WOSAC = 1024 * _MIB
RAM_PER_WORKER_NEURAL_CPU = 2048 * _MIB
RAM_PER_WORKER_VECTOR_ENV = 512 * _MIB

# In-process multi-threaded C/C++ RAM budgets (bytes, children=0).
# Calibrated from 64-core full-2,000-map RSS/PSS sweeps:
# - Pure-C Drive Evaluator: ~1.74-1.80 GiB base + 1.55-2.47 MiB/thread
# - Fast-C++ WOSAC 32-rollout: ~6.50 GiB base (2k maps) + ~0.80 MiB/thread
# Using 16 MiB/thread safely covers thread stack + allocator arena without
# falsely starving in-process threads on low-RAM laptops or containers.
RAM_BASE_DRIVE_EVAL_THREADED = 1024 * _MIB
RAM_PER_THREAD_DRIVE_EVAL = 16 * _MIB
RAM_BASE_WOSAC_THREADED = 1536 * _MIB
RAM_PER_THREAD_WOSAC = 16 * _MIB

# Empirically calibrated CPU worker upper caps (64-idle-core 2,000-map sweeps):
# - WOSAC 32-rollout scales cleanly through w=48 after R15 eliminated the NUMA cliff
#   (det_tot ~0.71s, st_tot ~1.41s vs R14 2.34s / 3.40s).
# - IDM pure-C peaks at w=24 (0.578s cold) and slows at w=32-48 (0.61-0.88s).
# - PDM pure-C scales strongly through w=48 (1.548s cold; 75% of 64 physical cores).
MAX_WORKERS_DRIVE_EVAL = 24
MAX_WORKERS_DRIVE_EVAL_PDM = 48
MAX_WORKERS_WOSAC = 48
MAX_WORKERS_NEURAL_CPU = 24
MAX_WORKERS_VECTOR_ENV = 48
MAX_OMP_THREADS = 16

# Neural inference batch-size scaling budgets & conservative caps.
# SMART GPU calibrated from exclusive 24 GiB RTX 4090 2,000-map sweep (bs=8..320):
# - Active peak_alloc: ~645 MiB + ~55.2 MiB/scenario
# - Caching-allocator peak_reserved fragmentation: ~1.49-3.21x active on variable-length graphs
# - Global throughput peak at bs=128 (5.261s, alloc=7.64 GiB, reserved=11.37 GiB);
#   bs=160/192/256 are slower (5.304-5.389s) and bs=320 OOMs on 24 GiB.
# - At 0.70 VRAM utilization, 115 MiB/sc provisions ~164 MiB/sc (~3.0x active),
#   picking bs=128 (>=22 GiB free), bs=48 (11-11.5 GiB), bs=32 (7-8 GiB), bs=24 (6.5 GiB).
SMART_GPU_BASE_MIB = 1024.0
SMART_GPU_PER_SCENARIO_MIB = 115.0
SMART_GPU_MIN_BATCH = 1
SMART_GPU_MAX_BATCH = 128
SMART_CPU_MIN_BATCH = 1
SMART_CPU_MAX_BATCH = 16

PPO_GPU_BASE_MIB = 512.0
PPO_GPU_PER_AGENT_MIB = 0.25
PPO_GPU_MIN_BATCH = 256
PPO_GPU_MAX_BATCH = 131072
PPO_CPU_MIN_BATCH = 256
PPO_CPU_MAX_BATCH = 8192

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_WOSAC_CPU_OP_NAMES = ("wosac_distance_to_nearest_object_cpu",)
_WOSAC_BATCH_CPU_OP_NAMES = (
    "wosac_check_identical_rollouts_cpu",
    "wosac_kinematic_features_mt_cpu",
    "wosac_interaction_batch_cpu",
    "wosac_map_batch_cpu",
    "wosac_displacement_error_mt_cpu",
    "wosac_histogram_ll_timeseries_mt_cpu",
)
_C_EXT_OP_PROBE_CACHE: dict[tuple[str, int, int, tuple[str, ...]], bool] = {}
_PHYSICAL_CORES_CACHE: dict[frozenset[int], int] = {}

_NEURAL_PLANNER_TYPES = frozenset(
    {
        "ppo",
        "ppo_nogoal",
        "smart",
        "hybrid",
        "world_model",
        "conditioned",
        "conditioned_mix",
        "conditioned_aggr",
        "conditioned_normal",
        "conditioned_caut",
        "conditioned_paper",
        "conditioned_jerk",
    }
)

_DISABLED_CUDA_TOKENS = frozenset({"", "-1", "nodevfiles", "none"})

# Sentinel threshold above which cgroup v1 memory.limit_in_bytes means "unlimited"
_CGROUP_V1_UNLIMITED_BYTES = 1 << 60


@dataclass(frozen=True)
class GpuInfo:
    """Non-allocating snapshot of one visible GPU device."""

    index: int
    physical_index: int
    name: str
    total_vram_bytes: int
    free_vram_bytes: int
    uuid: str = ""

    @property
    def total_vram_gib(self) -> float:
        return self.total_vram_bytes / _GIB

    @property
    def free_vram_gib(self) -> float:
        return self.free_vram_bytes / _GIB


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host/container compute and memory profile."""

    logical_cpus: int
    physical_cores: int
    cgroup_cpu_quota: float | None
    effective_physical_cores: int
    host_ram_total_bytes: int
    host_ram_available_bytes: int
    cgroup_ram_limit_bytes: int | None
    cgroup_ram_current_bytes: int | None
    effective_ram_available_bytes: int
    gpus: tuple[GpuInfo, ...]
    gpu_probe_source: str = "none"

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def has_gpu(self) -> bool:
        return len(self.gpus) > 0

    @property
    def primary_gpu(self) -> GpuInfo | None:
        return self.gpus[0] if self.gpus else None

    @property
    def primary_gpu_free_vram_bytes(self) -> int:
        return self.gpus[0].free_vram_bytes if self.gpus else 0

    @property
    def primary_gpu_total_vram_bytes(self) -> int:
        return self.gpus[0].total_vram_bytes if self.gpus else 0

    @property
    def effective_ram_available_gib(self) -> float:
        return self.effective_ram_available_bytes / _GIB


@dataclass(frozen=True)
class WorkloadConfig:
    """Resolved execution parameters for a workload."""

    workload: str
    device: str
    num_workers: int
    batch_size: int | None
    omp_num_threads: int
    reason: str
    hardware: HardwareProfile


@dataclass(frozen=True)
class RealismHardwarePlan:
    """Resolved hardware plan for WOSAC realism evaluation (split rollout vs metrics)."""

    planner_type: str
    metrics_device: str
    planner_device: str
    num_workers: int
    batch_size: int | None
    omp_num_threads: int
    hardware: HardwareProfile


def is_auto(value: Any) -> bool:
    """Return True if a config value represents automatic hardware selection."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() == "auto"
    return False


def is_neural_planner(planner_type: str | None) -> bool:
    """Return True if ``planner_type`` runs neural network inference."""
    if not planner_type:
        return False
    return str(planner_type).strip().lower() in _NEURAL_PLANNER_TYPES


# ---------------------------------------------------------------------------
# CPU affinity & physical core deduplication
# ---------------------------------------------------------------------------


def _parse_cpu_list(spec: str) -> frozenset[int]:
    """Parse a Linux cpulist string like ``'0,72'`` or ``'0-3,8-11:2'``."""
    cpus: set[int] = set()
    text = spec.strip()
    if not text:
        return frozenset()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            range_part, step_str = part.split(":", 1)
            step = max(1, int(step_str))
        else:
            range_part = part
        if "-" in range_part:
            lo_str, hi_str = range_part.split("-", 1)
            lo, hi = int(lo_str), int(hi_str)
            if hi >= lo:
                cpus.update(range(lo, hi + 1, step))
        else:
            cpus.add(int(range_part))
    return frozenset(cpus)


def _probe_allowed_cpus() -> frozenset[int]:
    """Return logical CPU IDs allowed for this process (respecting ``taskset``/affinity)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                return frozenset(int(c) for c in aff)
        except OSError:
            pass
    count = os.cpu_count() or 1
    return frozenset(range(max(1, count)))


def _read_text_file(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _count_physical_cores_sysfs(allowed_cpus: frozenset[int], sysfs_cpu_root: str) -> int | None:
    """Deduplicate HT/SMT siblings within ``allowed_cpus`` using Linux sysfs topology."""
    core_keys: set[tuple[Any, ...]] = set()
    matched = 0
    for cpu_id in sorted(allowed_cpus):
        topo = os.path.join(sysfs_cpu_root, f"cpu{cpu_id}", "topology")
        siblings_str = _read_text_file(os.path.join(topo, "core_cpus_list"))
        if not siblings_str:
            siblings_str = _read_text_file(os.path.join(topo, "thread_siblings_list"))
        if siblings_str:
            try:
                sibs = _parse_cpu_list(siblings_str)
                if sibs:
                    core_keys.add(("sibs", sibs))
                    matched += 1
                    continue
            except ValueError:
                pass
        pkg_str = _read_text_file(os.path.join(topo, "physical_package_id"))
        core_str = _read_text_file(os.path.join(topo, "core_id"))
        if pkg_str is not None and core_str is not None:
            die_str = _read_text_file(os.path.join(topo, "die_id")) or "0"
            core_keys.add(("id", pkg_str, die_str, core_str))
            matched += 1
    if matched == len(allowed_cpus) and core_keys:
        return len(core_keys)
    return None


def _count_physical_cores_cpuinfo(allowed_cpus: frozenset[int], cpuinfo_path: str) -> int | None:
    """Fallback physical core deduplication via ``/proc/cpuinfo``."""
    text = _read_text_file(cpuinfo_path)
    if not text:
        return None
    core_keys: set[tuple[str, str]] = set()
    matched = 0
    for block in text.split("\n\n"):
        proc_id: int | None = None
        phys_id: str | None = None
        core_id: str | None = None
        for line in block.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            key = k.strip().lower()
            val = v.strip()
            if key == "processor":
                try:
                    proc_id = int(val)
                except ValueError:
                    proc_id = None
            elif key == "physical id":
                phys_id = val
            elif key == "core id":
                core_id = val
        if proc_id is not None and proc_id in allowed_cpus and phys_id is not None and core_id is not None:
            core_keys.add((phys_id, core_id))
            matched += 1
    if matched == len(allowed_cpus) and core_keys:
        return len(core_keys)
    return None


def _count_physical_cores_in_affinity(
    allowed_cpus: frozenset[int],
    *,
    sysfs_cpu_root: str = "/sys/devices/system/cpu",
    cpuinfo_path: str = "/proc/cpuinfo",
) -> int:
    """Return deduplicated physical core count within ``allowed_cpus``."""
    use_cache = sysfs_cpu_root == "/sys/devices/system/cpu" and cpuinfo_path == "/proc/cpuinfo"
    if use_cache:
        cached = _PHYSICAL_CORES_CACHE.get(allowed_cpus)
        if cached is not None:
            return cached
    logical = max(1, len(allowed_cpus))
    sysfs_count = _count_physical_cores_sysfs(allowed_cpus, sysfs_cpu_root)
    if sysfs_count is not None:
        res = max(1, min(sysfs_count, logical))
        if use_cache:
            _PHYSICAL_CORES_CACHE[allowed_cpus] = res
        return res
    cpuinfo_count = _count_physical_cores_cpuinfo(allowed_cpus, cpuinfo_path)
    if cpuinfo_count is not None:
        res = max(1, min(cpuinfo_count, logical))
        if use_cache:
            _PHYSICAL_CORES_CACHE[allowed_cpus] = res
        return res
    try:
        import psutil

        ps_phys = psutil.cpu_count(logical=False)
        if ps_phys is not None and ps_phys > 0:
            res = max(1, min(int(ps_phys), logical))
            if use_cache:
                _PHYSICAL_CORES_CACHE[allowed_cpus] = res
            return res
    except Exception:
        pass
    if use_cache:
        _PHYSICAL_CORES_CACHE[allowed_cpus] = logical
    return logical


# ---------------------------------------------------------------------------
# Linux cgroup v2 / v1 CPU & memory limits + host RAM
# ---------------------------------------------------------------------------


def _probe_host_ram(meminfo_path: str = "/proc/meminfo") -> tuple[int, int]:
    """Return ``(total_bytes, available_bytes)`` for host RAM."""
    text = _read_text_file(meminfo_path)
    if text:
        values_kb: dict[str, int] = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                values_kb[key.strip()] = int(parts[0])
        total_kb = values_kb.get("MemTotal")
        if total_kb is not None and total_kb > 0:
            avail_kb = values_kb.get("MemAvailable")
            if avail_kb is None:
                avail_kb = values_kb.get("MemFree", 0) + values_kb.get("Buffers", 0) + values_kb.get("Cached", 0)
            return total_kb * 1024, min(total_kb, max(0, avail_kb)) * 1024
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        return 8 * _GIB, 4 * _GIB


def _ancestor_cgroup_dirs(root: str, relpath: str) -> list[str]:
    """Return directories from ``root/relpath`` up to ``root`` (inclusive), safely bounded."""
    root_abs = os.path.abspath(root)
    cleaned = relpath.strip().lstrip("/")
    if not cleaned:
        return [root_abs]
    parts = [p for p in cleaned.split("/") if p and p not in (".", "..")]
    dirs: list[str] = []
    for depth in range(len(parts), 0, -1):
        dirs.append(os.path.join(root_abs, *parts[:depth]))
    dirs.append(root_abs)
    return dirs


def _parse_cgroup_v2_cpu_max(text: str) -> float | None:
    parts = text.split()
    if len(parts) < 2 or parts[0] == "max":
        return None
    try:
        quota = int(parts[0])
        period = int(parts[1])
    except ValueError:
        return None
    if quota > 0 and period > 0:
        return quota / period
    return None


def _parse_cgroup_int(text: str | None) -> int | None:
    if text is None:
        return None
    s = text.strip()
    if not s or s.lower() == "max":
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _probe_cgroup_v2_hierarchy(
    cgroup_root: str,
    relpath: str,
) -> tuple[float | None, int | None, int | None]:
    cpu_quota: float | None = None
    mem_limit: int | None = None
    mem_limit_dir: str | None = None
    dirs = _ancestor_cgroup_dirs(cgroup_root, relpath)
    for d in dirs:
        cpu_txt = _read_text_file(os.path.join(d, "cpu.max"))
        if cpu_txt is not None:
            q = _parse_cgroup_v2_cpu_max(cpu_txt)
            if q is not None:
                cpu_quota = q if cpu_quota is None else min(cpu_quota, q)
        mem_val = _parse_cgroup_int(_read_text_file(os.path.join(d, "memory.max")))
        if mem_val is not None and mem_val > 0:
            if mem_limit is None or mem_val < mem_limit:
                mem_limit = mem_val
                mem_limit_dir = d
    mem_current: int | None = None
    if mem_limit_dir is not None:
        mem_current = _parse_cgroup_int(_read_text_file(os.path.join(mem_limit_dir, "memory.current")))
        if mem_current is None and dirs:
            mem_current = _parse_cgroup_int(_read_text_file(os.path.join(dirs[0], "memory.current")))
    return cpu_quota, mem_limit, mem_current


def _probe_cgroup_v1_cpu(mount_dir: str, relpath: str) -> float | None:
    cpu_quota: float | None = None
    for d in _ancestor_cgroup_dirs(mount_dir, relpath):
        q = _parse_cgroup_int(_read_text_file(os.path.join(d, "cpu.cfs_quota_us")))
        p = _parse_cgroup_int(_read_text_file(os.path.join(d, "cpu.cfs_period_us")))
        if q is not None and p is not None and q > 0 and p > 0:
            val = q / p
            cpu_quota = val if cpu_quota is None else min(cpu_quota, val)
    return cpu_quota


def _probe_cgroup_v1_memory(
    mount_dir: str,
    relpath: str,
    host_ram_total_bytes: int | None,
) -> tuple[int | None, int | None]:
    mem_limit: int | None = None
    mem_limit_dir: str | None = None
    sentinel = _CGROUP_V1_UNLIMITED_BYTES
    if host_ram_total_bytes is not None and host_ram_total_bytes > 0:
        sentinel = min(sentinel, host_ram_total_bytes * 2)
    dirs = _ancestor_cgroup_dirs(mount_dir, relpath)
    for d in dirs:
        lim = _parse_cgroup_int(_read_text_file(os.path.join(d, "memory.limit_in_bytes")))
        if lim is not None and 0 < lim < sentinel:
            if mem_limit is None or lim < mem_limit:
                mem_limit = lim
                mem_limit_dir = d
    mem_usage: int | None = None
    if mem_limit_dir is not None:
        mem_usage = _parse_cgroup_int(_read_text_file(os.path.join(mem_limit_dir, "memory.usage_in_bytes")))
        if mem_usage is None and dirs:
            mem_usage = _parse_cgroup_int(_read_text_file(os.path.join(dirs[0], "memory.usage_in_bytes")))
    return mem_limit, mem_usage


def _probe_cgroup_limits(
    *,
    proc_cgroup_path: str = "/proc/self/cgroup",
    cgroup_root: str = "/sys/fs/cgroup",
    host_ram_total_bytes: int | None = None,
) -> tuple[float | None, int | None, int | None]:
    """Detect Linux cgroup v2 and v1 CPU quota (cores) and memory limit/current (bytes)."""
    cpu_quota: float | None = None
    mem_limit: int | None = None
    mem_current: int | None = None

    v2_paths: list[str] = []
    v1_cpu_paths: list[tuple[str, str]] = []
    v1_mem_paths: list[str] = []

    cg_text = _read_text_file(proc_cgroup_path)
    if cg_text:
        for line in cg_text.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            hier_id, controllers, relpath = parts
            if hier_id == "0" and controllers == "":
                v2_paths.append(relpath)
            else:
                ctrl_list = [c.strip() for c in controllers.split(",") if c.strip()]
                if "cpu" in ctrl_list:
                    v1_cpu_paths.append((controllers, relpath))
                if "memory" in ctrl_list:
                    v1_mem_paths.append(relpath)

    # Always also inspect root cgroup v2 if present (containers with namespace root)
    if not v2_paths and os.path.isdir(cgroup_root):
        v2_paths.append("/")

    for rel in v2_paths:
        q, lim, cur = _probe_cgroup_v2_hierarchy(cgroup_root, rel)
        if q is not None:
            cpu_quota = q if cpu_quota is None else min(cpu_quota, q)
        if lim is not None and (mem_limit is None or lim < mem_limit):
            mem_limit = lim
            mem_current = cur

    # cgroup v1 CPU
    if not v1_cpu_paths:
        for sub in ("cpu", "cpu,cpuacct"):
            if os.path.isdir(os.path.join(cgroup_root, sub)):
                v1_cpu_paths.append((sub, "/"))
    for controllers, rel in v1_cpu_paths:
        for sub in (controllers, "cpu", "cpu,cpuacct"):
            mdir = os.path.join(cgroup_root, sub)
            if os.path.isdir(mdir):
                q = _probe_cgroup_v1_cpu(mdir, rel)
                if q is not None:
                    cpu_quota = q if cpu_quota is None else min(cpu_quota, q)

    # cgroup v1 memory
    if not v1_mem_paths and os.path.isdir(os.path.join(cgroup_root, "memory")):
        v1_mem_paths.append("/")
    mem_mdir = os.path.join(cgroup_root, "memory")
    if os.path.isdir(mem_mdir):
        for rel in v1_mem_paths:
            lim, cur = _probe_cgroup_v1_memory(mem_mdir, rel, host_ram_total_bytes)
            if lim is not None and (mem_limit is None or lim < mem_limit):
                mem_limit = lim
                mem_current = cur

    return cpu_quota, mem_limit, mem_current


# ---------------------------------------------------------------------------
# Non-allocating GPU probing (respecting CUDA_VISIBLE_DEVICES)
# ---------------------------------------------------------------------------


def _parse_cuda_visible_devices(env_val: str | None) -> tuple[bool, tuple[str, ...] | None]:
    """Parse ``CUDA_VISIBLE_DEVICES`` following CUDA runtime visibility rules.

    Returns ``(enabled, tokens)`` where ``tokens=None`` means all physical GPUs
    are visible, and ``enabled=False`` means CUDA is explicitly masked off.
    """
    if env_val is None:
        return True, None
    stripped = env_val.strip()
    if stripped.lower() in _DISABLED_CUDA_TOKENS:
        return False, ()
    raw_tokens = [tok.strip() for tok in stripped.split(",")]
    tokens: list[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        if tok.lower() in _DISABLED_CUDA_TOKENS:
            break
        try:
            if int(tok) < 0:
                break
        except ValueError:
            pass
        tokens.append(tok)
    if not tokens:
        return False, ()
    return True, tuple(tokens)


def _filter_visible_gpus(
    physical_gpus: list[GpuInfo],
    visible_tokens: tuple[str, ...] | None,
) -> tuple[GpuInfo, ...]:
    """Filter and reorder physical GPUs according to ``CUDA_VISIBLE_DEVICES`` tokens."""
    if visible_tokens is None:
        return tuple(
            GpuInfo(
                index=i,
                physical_index=g.physical_index,
                name=g.name,
                total_vram_bytes=g.total_vram_bytes,
                free_vram_bytes=g.free_vram_bytes,
                uuid=g.uuid,
            )
            for i, g in enumerate(physical_gpus)
        )
    by_index = {g.physical_index: g for g in physical_gpus}
    selected: list[GpuInfo] = []
    seen_phys: set[int] = set()
    for tok in visible_tokens:
        matched: GpuInfo | None = None
        try:
            idx = int(tok)
        except ValueError:
            idx = None
        if idx is not None:
            matched = by_index.get(idx)
        else:
            exact_matches = [g for g in physical_gpus if g.uuid and g.uuid == tok]
            if exact_matches:
                matched = exact_matches[0]
            elif tok.startswith(("GPU-", "MIG-")):
                prefix_matches = [g for g in physical_gpus if g.uuid and g.uuid.startswith(tok)]
                if len(prefix_matches) == 1:
                    matched = prefix_matches[0]
        if matched is None:
            # CUDA runtime stops enumerating at the first invalid entry
            break
        if matched.physical_index in seen_phys:
            continue
        seen_phys.add(matched.physical_index)
        selected.append(
            GpuInfo(
                index=len(selected),
                physical_index=matched.physical_index,
                name=matched.name,
                total_vram_bytes=matched.total_vram_bytes,
                free_vram_bytes=matched.free_vram_bytes,
                uuid=matched.uuid,
            )
        )
    return tuple(selected)


def _probe_gpus_nvml() -> list[GpuInfo] | None:
    """Query physical GPUs via NVML (0 VRAM allocated, no CUDA context created)."""
    try:
        import pynvml
    except ImportError:
        return None
    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        count = int(pynvml.nvmlDeviceGetCount())
        gpus: list[GpuInfo] = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append(
                GpuInfo(
                    index=i,
                    physical_index=i,
                    name=str(name),
                    total_vram_bytes=int(mem.total),
                    free_vram_bytes=int(mem.free),
                    uuid=str(uuid),
                )
            )
        return gpus
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _probe_gpus_nvidia_smi() -> list[GpuInfo] | None:
    """Query physical GPUs via ``nvidia-smi`` (0 VRAM allocated, no CUDA context)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    gpus: list[GpuInfo] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            phys_idx = int(parts[0])
            uuid = parts[1]
            total_mib = float(parts[-2])
            free_mib = float(parts[-1])
            name = ", ".join(parts[2:-2])
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=len(gpus),
                physical_index=phys_idx,
                name=name,
                total_vram_bytes=int(total_mib * _MIB),
                free_vram_bytes=int(free_mib * _MIB),
                uuid=uuid,
            )
        )
    return gpus


def _probe_gpus_torch_if_initialized() -> list[GpuInfo] | None:
    """Query GPUs via ``torch.cuda`` ONLY if CUDA is ALREADY initialized in this process.

    Never imports ``torch`` or creates a new CUDA context during config probing.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not cuda_mod.is_initialized():
        return None
    try:
        count = int(cuda_mod.device_count())
        gpus: list[GpuInfo] = []
        for i in range(count):
            free_b, total_b = cuda_mod.mem_get_info(i)
            name = str(cuda_mod.get_device_name(i))
            gpus.append(
                GpuInfo(
                    index=i,
                    physical_index=i,
                    name=name,
                    total_vram_bytes=int(total_b),
                    free_vram_bytes=int(free_b),
                )
            )
        return gpus
    except Exception:
        return None


def _probe_gpus(
    env: Mapping[str, str] | None = None,
    *,
    nvml_probe: Callable[[], list[GpuInfo] | None] | None = None,
    nvidia_smi_probe: Callable[[], list[GpuInfo] | None] | None = None,
    torch_probe: Callable[[], list[GpuInfo] | None] | None = None,
) -> tuple[tuple[GpuInfo, ...], str]:
    """Probe visible GPUs without allocating VRAM or creating a CUDA context."""
    env_map = os.environ if env is None else env
    enabled, visible_tokens = _parse_cuda_visible_devices(env_map.get("CUDA_VISIBLE_DEVICES"))
    if not enabled:
        return (), "cuda_visible_devices_disabled"

    nvml_fn = _probe_gpus_nvml if nvml_probe is None else nvml_probe
    smi_fn = _probe_gpus_nvidia_smi if nvidia_smi_probe is None else nvidia_smi_probe
    torch_fn = _probe_gpus_torch_if_initialized if torch_probe is None else torch_probe

    phys = nvml_fn()
    if phys is not None:
        return _filter_visible_gpus(phys, visible_tokens), "nvml"

    phys = smi_fn()
    if phys is not None:
        return _filter_visible_gpus(phys, visible_tokens), "nvidia-smi"

    # torch.cuda (when already initialized) already reflects CUDA_VISIBLE_DEVICES
    visible = torch_fn()
    if visible is not None:
        return tuple(visible), "torch.cuda"

    return (), "none"


def probe_hardware(
    *,
    env: Mapping[str, str] | None = None,
    allowed_cpus: frozenset[int] | None = None,
    sysfs_cpu_root: str = "/sys/devices/system/cpu",
    cpuinfo_path: str = "/proc/cpuinfo",
    meminfo_path: str = "/proc/meminfo",
    proc_cgroup_path: str = "/proc/self/cgroup",
    cgroup_root: str = "/sys/fs/cgroup",
    nvml_probe: Callable[[], list[GpuInfo] | None] | None = None,
    nvidia_smi_probe: Callable[[], list[GpuInfo] | None] | None = None,
    torch_probe: Callable[[], list[GpuInfo] | None] | None = None,
    probe_gpus: bool = True,
) -> HardwareProfile:
    """Probe effective CPU cores, RAM, Linux cgroup limits, and visible GPUs.

    Strictly non-allocating: never creates a CUDA context or allocates VRAM.
    All filesystem/driver probes are injectable for deterministic unit testing.
    """
    cpus = _probe_allowed_cpus() if allowed_cpus is None else frozenset(allowed_cpus)
    logical_cpus = max(1, len(cpus))
    physical_cores = _count_physical_cores_in_affinity(
        cpus,
        sysfs_cpu_root=sysfs_cpu_root,
        cpuinfo_path=cpuinfo_path,
    )
    host_total, host_avail = _probe_host_ram(meminfo_path=meminfo_path)
    cg_cpu, cg_mem_limit, cg_mem_cur = _probe_cgroup_limits(
        proc_cgroup_path=proc_cgroup_path,
        cgroup_root=cgroup_root,
        host_ram_total_bytes=host_total,
    )

    eff_cores = physical_cores
    if cg_cpu is not None:
        eff_cores = min(eff_cores, max(1, int(math.floor(cg_cpu))))
    eff_cores = max(1, eff_cores)

    eff_ram_avail = host_avail
    if cg_mem_limit is not None:
        cg_avail = max(0, cg_mem_limit - (cg_mem_cur or 0))
        eff_ram_avail = min(eff_ram_avail, cg_avail)
    eff_ram_avail = max(0, eff_ram_avail)

    if probe_gpus:
        gpus, gpu_source = _probe_gpus(
            env=env,
            nvml_probe=nvml_probe,
            nvidia_smi_probe=nvidia_smi_probe,
            torch_probe=torch_probe,
        )
    else:
        gpus, gpu_source = (), "skipped"
    return HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cores=physical_cores,
        cgroup_cpu_quota=cg_cpu,
        effective_physical_cores=eff_cores,
        host_ram_total_bytes=host_total,
        host_ram_available_bytes=host_avail,
        cgroup_ram_limit_bytes=cg_mem_limit,
        cgroup_ram_current_bytes=cg_mem_cur,
        effective_ram_available_bytes=eff_ram_avail,
        gpus=gpus,
        gpu_probe_source=gpu_source,
    )


# ---------------------------------------------------------------------------
# Workload-aware conservative ceilings ("CPU vs GPU — pick whichever is faster")
# ---------------------------------------------------------------------------


def _probe_c_extension_ops(op_names: tuple[str, ...]) -> bool:
    """Check whether native ``pufferlib._C`` exposes ``op_names`` without importing ``torch``.

    If both ``torch`` and ``pufferlib._C`` are already loaded in ``sys.modules``,
    queries ``torch.ops.pufferlib`` directly. Otherwise locates the compiled
    ``pufferlib._C`` binary via ``importlib.util.find_spec`` and checks for the
    registered operator names on disk (cached by file stat) with zero ``torch``
    import and zero CUDA initialization.
    """
    if "pufferlib._C" in sys.modules:
        c_mod = sys.modules["pufferlib._C"]
        if c_mod is None:
            return False
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            ops_ns = getattr(getattr(torch_mod, "ops", None), "pufferlib", None)
            if ops_ns is not None:
                return all(getattr(ops_ns, name, None) is not None for name in op_names)

    try:
        spec = importlib.util.find_spec("pufferlib._C")
    except Exception:
        return False
    if spec is None or not spec.origin:
        return False

    origin = spec.origin
    try:
        st = os.stat(origin)
    except OSError:
        return False

    cache_key = (origin, st.st_size, st.st_mtime_ns, op_names)
    cached = _C_EXT_OP_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        with open(origin, "rb") as f:
            blob = f.read()
        found = all(name.encode("ascii") in blob for name in op_names)
    except OSError:
        found = False
    _C_EXT_OP_PROBE_CACHE[cache_key] = found
    return found


def _has_wosac_cpu_ops() -> bool:
    """Return True if native C++ WOSAC CPU ops are available without importing ``torch``."""
    return _probe_c_extension_ops(_WOSAC_CPU_OP_NAMES)


def _has_wosac_batch_cpu_ops() -> bool:
    """Return True if in-process multi-threaded C++ WOSAC batch ops exist (zero ``torch`` import)."""
    return _probe_c_extension_ops(_WOSAC_BATCH_CPU_OP_NAMES)


def apply_omp_num_threads(
    omp_num_threads: int,
    *,
    env: MutableMapping[str, str] | None = None,
    apply_torch: bool = True,
) -> dict[str, str]:
    """Apply resolved OpenMP/BLAS thread ceiling without overriding explicit user env vars.

    Uses ``setdefault`` so any pre-existing ``OMP_NUM_THREADS`` or BLAS thread
    variable ALWAYS wins. Never imports ``torch``; if ``torch`` is already loaded
    in ``sys.modules`` and ``OMP_NUM_THREADS`` was not pre-set by the user, also
    calls ``torch.set_num_threads(n)`` so PyTorch's intra-op thread pool matches.

    Returns a dict of environment keys that were newly populated.
    """
    n = max(1, int(omp_num_threads))
    target_env = os.environ if env is None else env
    user_set_omp = bool(target_env.get("OMP_NUM_THREADS", "").strip())

    applied: dict[str, str] = {}
    val = str(n)
    for key in _THREAD_ENV_KEYS:
        if not target_env.get(key, "").strip():
            target_env[key] = val
            applied[key] = val

    if apply_torch and not user_set_omp and env is None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                torch_mod.set_num_threads(n)
            except Exception:
                pass
    return applied


def _parse_cuda_device_index(device: str) -> int:
    s = device.strip().lower()
    if ":" in s:
        _, idx_str = s.split(":", 1)
        try:
            return max(0, int(idx_str))
        except ValueError:
            return 0
    return 0


def _align_gpu_batch_size(raw: int, *, min_batch: int, max_batch: int) -> int:
    """Align GPU batch size to a clean multiple of 8 (step 8 in [8, 32), step 16 in [32, max])."""
    clamped = max(min_batch, min(max_batch, int(raw)))
    if clamped < 8:
        return clamped
    step = 8 if clamped < 32 else 16
    aligned = (clamped // step) * step
    return max(min_batch, aligned)


def _align_cpu_smart_batch_size(
    raw: int,
    *,
    min_batch: int = SMART_CPU_MIN_BATCH,
    max_batch: int = SMART_CPU_MAX_BATCH,
) -> int:
    """Align CPU SMART batch size to clean powers of 2 / multiples of 8 (1, 2, 4, 8, 16)."""
    clamped = max(min_batch, min(max_batch, int(raw)))
    if clamped >= 8:
        return max(min_batch, (clamped // 8) * 8)
    pow2 = 1
    while pow2 * 2 <= clamped:
        pow2 *= 2
    return max(min_batch, pow2)


def _single_worker_omp_threads(profile: HardwareProfile) -> int:
    """Compute conservative OpenMP thread count when running with a single outer worker."""
    core_cap = max(1, int(math.floor(profile.effective_physical_cores * DEFAULT_CPU_UTILIZATION)))
    return max(1, min(core_cap, MAX_OMP_THREADS))


def conservative_cpu_workers(
    hw: HardwareProfile | None = None,
    *,
    num_items: int | None = None,
    ram_per_worker_bytes: int = RAM_PER_WORKER_DRIVE_EVAL,
    ram_base_bytes: int = 0,
    utilization: float = DEFAULT_CPU_UTILIZATION,
    max_workers: int | None = None,
) -> int:
    """Compute conservative CPU worker count (~75% physical cores, RAM & item capped).

    When ``ram_base_bytes > 0`` (in-process multi-threaded C/C++ workloads),
    models memory as ``ram_base_bytes + (workers - 1) * ram_per_worker_bytes``.
    When ``ram_base_bytes == 0`` (multiprocess ``spawn`` pools), models memory as
    ``workers * ram_per_worker_bytes``.
    """
    profile = probe_hardware(probe_gpus=False) if hw is None else hw
    core_cap = max(1, int(math.floor(profile.effective_physical_cores * utilization)))
    usable_ram = int(profile.effective_ram_available_bytes * DEFAULT_RAM_UTILIZATION)
    per_worker = max(1, int(ram_per_worker_bytes))
    base_bytes = max(0, int(ram_base_bytes))
    if base_bytes > 0:
        if usable_ram <= base_bytes:
            ram_cap = 1
        else:
            ram_cap = 1 + (usable_ram - base_bytes) // per_worker
    else:
        ram_cap = max(1, usable_ram // per_worker)
    workers = min(core_cap, ram_cap)
    if max_workers is not None:
        workers = min(workers, max(1, int(max_workers)))
    if num_items is not None and num_items > 0:
        workers = min(workers, int(num_items))
    return max(1, workers)


def resolve_device(
    device: Any = "auto",
    *,
    workload: str = "neural_inference",
    hw: HardwareProfile | None = None,
    c_wosac_cpu_available: bool | None = None,
) -> str:
    """Resolve ``device`` for a workload. Explicit manual values ALWAYS win.

    - ``"drive_eval"``, ``"drive_eval_pdm"``: always ``"cpu"``.
    - ``"wosac_metrics"``: ``"cpu"`` when native C++ BVH/AVX2/std::thread kernels are
      available (faster than GPU, 0 VRAM), otherwise ``"cuda"`` if GPU present.
    - ``"smart_inference"``, ``"ppo_inference"``, ``"neural_inference"``, ``"training"``:
      ``"cuda"`` when a visible GPU is present, else ``"cpu"`` fallback.
    """
    if not is_auto(device):
        s = str(device).strip()
        if s:
            return s

    wl = str(workload).strip().lower()
    if wl in ("drive_eval", "drive_eval_pdm"):
        return "cpu"

    if wl == "wosac_metrics":
        has_cpp = _has_wosac_cpu_ops() if c_wosac_cpu_available is None else bool(c_wosac_cpu_available)
        if has_cpp:
            return "cpu"
        profile = probe_hardware() if hw is None else hw
        return "cuda" if profile.has_gpu else "cpu"

    profile = probe_hardware() if hw is None else hw
    return "cuda" if profile.has_gpu else "cpu"


def _ram_budget_for_workload(workload: str, *, in_process: bool | None = None) -> tuple[int, int]:
    """Return ``(ram_base_bytes, ram_per_worker_bytes)`` for ``workload``.

    Distinguishes in-process C/C++ threaded fast paths (``children=0``, small
    per-thread marginal RAM) from multiprocess ``spawn`` pools (full per-process
    RAM duplication).
    """
    wl = workload.strip().lower()
    if wl == "wosac_metrics":
        use_threaded = _has_wosac_batch_cpu_ops() if in_process is None else bool(in_process)
        if use_threaded:
            return RAM_BASE_WOSAC_THREADED, RAM_PER_THREAD_WOSAC
        return 0, RAM_PER_WORKER_WOSAC
    if wl in ("neural_eval_cpu", "smart_inference", "ppo_inference", "neural_inference"):
        return 0, RAM_PER_WORKER_NEURAL_CPU
    if wl == "vector_env":
        return 0, RAM_PER_WORKER_VECTOR_ENV
    if wl in ("drive_eval", "drive_eval_pdm"):
        use_threaded = True if in_process is None else bool(in_process)
        if use_threaded:
            return RAM_BASE_DRIVE_EVAL_THREADED, RAM_PER_THREAD_DRIVE_EVAL
        return 0, RAM_PER_WORKER_DRIVE_EVAL
    if in_process:
        return RAM_BASE_DRIVE_EVAL_THREADED, RAM_PER_THREAD_DRIVE_EVAL
    return 0, RAM_PER_WORKER_DRIVE_EVAL


def _default_max_workers_for_workload(workload: str) -> int | None:
    """Return empirically calibrated upper worker cap for ``workload``."""
    wl = workload.strip().lower()
    if wl == "wosac_metrics":
        return MAX_WORKERS_WOSAC
    if wl == "drive_eval_pdm":
        return MAX_WORKERS_DRIVE_EVAL_PDM
    if wl == "drive_eval":
        return MAX_WORKERS_DRIVE_EVAL
    if wl in ("neural_eval_cpu", "smart_inference", "ppo_inference", "neural_inference"):
        return MAX_WORKERS_NEURAL_CPU
    if wl == "vector_env":
        return MAX_WORKERS_VECTOR_ENV
    return MAX_WORKERS_DRIVE_EVAL


def resolve_num_workers(
    num_workers: int | str | None = "auto",
    *,
    workload: str = "drive_eval",
    device: str | None = None,
    num_items: int | None = None,
    hw: HardwareProfile | None = None,
    max_workers: int | None = None,
    in_process: bool | None = None,
) -> int:
    """Resolve worker count for a workload. Explicit positive integers ALWAYS win."""
    if not is_auto(num_workers):
        if isinstance(num_workers, bool):
            raise ValueError(f"num_workers must be 'auto' or a positive integer, got {num_workers!r}")
        try:
            n = int(num_workers)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"num_workers must be 'auto' or a positive integer, got {num_workers!r}") from exc
        if n < 1:
            raise ValueError(f"num_workers must be >= 1, got {n}")
        return n

    if device is not None and str(device).strip().lower().startswith("cuda"):
        # Avoid spawning multiple CUDA contexts on a single GPU
        return 1

    ram_base, ram_per_w = _ram_budget_for_workload(workload, in_process=in_process)
    eff_max = _default_max_workers_for_workload(workload) if max_workers is None else max_workers
    return conservative_cpu_workers(
        hw,
        num_items=num_items,
        ram_per_worker_bytes=ram_per_w,
        ram_base_bytes=ram_base,
        max_workers=eff_max,
    )


def resolve_vector_num_workers(
    num_workers: int | str | None = "auto",
    *,
    num_envs: int,
    hw: HardwareProfile | None = None,
) -> int:
    """Resolve ``num_workers`` for ``pufferlib.vector.make`` (must divide ``num_envs``).

    Explicit positive integers ALWAYS win. Under ``"auto"``, selects the largest
    divisor of ``num_envs`` within the conservative CPU physical-core and RAM ceiling.
    """
    if not is_auto(num_workers):
        if isinstance(num_workers, bool):
            raise ValueError(f"num_workers must be 'auto' or a positive integer, got {num_workers!r}")
        try:
            n = int(num_workers)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"num_workers must be 'auto' or a positive integer, got {num_workers!r}") from exc
        if n < 1:
            raise ValueError(f"num_workers must be >= 1, got {n}")
        return n
    n_envs = max(1, int(num_envs))
    cap = conservative_cpu_workers(
        hw,
        num_items=n_envs,
        ram_per_worker_bytes=RAM_PER_WORKER_VECTOR_ENV,
        max_workers=MAX_WORKERS_VECTOR_ENV,
    )
    for candidate in range(min(cap, n_envs), 0, -1):
        if n_envs % candidate == 0:
            return candidate
    return 1


def resolve_batch_size(
    batch_size: int | str | None = "auto",
    *,
    workload: str = "smart_inference",
    device: Any = "auto",
    hw: HardwareProfile | None = None,
    max_items: int | None = None,
) -> int:
    """Resolve conservative inference batch/chunk size from free GPU VRAM or host RAM.

    Explicit positive integers ALWAYS win.
    - ``"smart_inference"``: scenarios per forward pass (VRAM-scaled with 30% headroom
      and fragmentation margin, multiple-of-8 aligned on GPU, capped at 128).
    - ``"ppo_inference"``: agents per forward pass (VRAM-scaled with 30% headroom,
      256/1024 aligned).
    """
    if not is_auto(batch_size):
        if isinstance(batch_size, bool):
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")
        try:
            n = int(batch_size)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}") from exc
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {n}")
        return n

    need_gpu_probe = is_auto(device) or str(device).strip().lower().startswith("cuda")
    profile = probe_hardware(probe_gpus=need_gpu_probe) if hw is None else hw
    eff_dev = resolve_device(device, workload=workload, hw=profile)
    wl = str(workload).strip().lower()

    if eff_dev.lower().startswith("cuda"):
        gpu_idx = _parse_cuda_device_index(eff_dev)
        gpu = profile.gpus[gpu_idx] if gpu_idx < len(profile.gpus) else profile.primary_gpu
        if wl == "smart_inference":
            if gpu is None:
                res = 8
            else:
                usable_mib = max(0.0, (gpu.free_vram_bytes / _MIB) * DEFAULT_VRAM_UTILIZATION - SMART_GPU_BASE_MIB)
                raw = int(usable_mib // SMART_GPU_PER_SCENARIO_MIB)
                res = _align_gpu_batch_size(raw, min_batch=SMART_GPU_MIN_BATCH, max_batch=SMART_GPU_MAX_BATCH)
        elif wl == "ppo_inference":
            if gpu is None:
                res = 4096
            else:
                usable_mib = max(0.0, (gpu.free_vram_bytes / _MIB) * DEFAULT_VRAM_UTILIZATION - PPO_GPU_BASE_MIB)
                raw = int(usable_mib / PPO_GPU_PER_AGENT_MIB)
                step = 1024 if raw >= 1024 else 256
                aligned = (raw // step) * step
                res = max(PPO_GPU_MIN_BATCH, min(PPO_GPU_MAX_BATCH, aligned))
        else:
            res = 32
    else:
        avail_mib = profile.effective_ram_available_bytes / _MIB
        if wl == "smart_inference":
            raw = int((avail_mib * 0.25) // 512.0)
            res = _align_cpu_smart_batch_size(raw, min_batch=SMART_CPU_MIN_BATCH, max_batch=SMART_CPU_MAX_BATCH)
        elif wl == "ppo_inference":
            raw = int((avail_mib * 0.25) / 0.50)
            aligned = (raw // 256) * 256
            res = max(PPO_CPU_MIN_BATCH, min(PPO_CPU_MAX_BATCH, aligned))
        else:
            res = 8

    if max_items is not None and max_items > 0:
        res = max(1, min(res, int(max_items)))
    return res


def resolve_eval_batch_size(
    batch_size: int | str | None = "auto",
    *,
    num_maps: int | None = None,
    skip_observations: bool = False,
    hw: HardwareProfile | None = None,
) -> int:
    """Resolve wavefront multi-map batch size for closed-loop custom-model evaluation.

    Explicit positive integer overrides ALWAYS win. Under ``"auto"``, chooses a
    conservative batch size scaled to available host RAM (respecting the 75% safety
    margin) and effective physical CPU cores so parallel C simulation threads stay
    saturated without memory pressure.
    """
    if not is_auto(batch_size):
        if isinstance(batch_size, bool):
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")
        try:
            n = int(batch_size)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}") from exc
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {n}")
        return n

    profile = probe_hardware(probe_gpus=False) if hw is None else hw
    avail_mib = max(0.0, profile.effective_ram_available_bytes / _MIB)
    # Conservative 25% of currently available RAM for simultaneous C Drive envs + obs buffers
    budget_mib = avail_mib * 0.25
    per_env_mib = 3.0 if skip_observations else 14.0
    ram_cap = max(1, int(budget_mib // per_env_mib))

    # Scale with physical cores (2x cores keeps parallel C threads fed even as early-done
    # maps finish mid-wavefront), rounded up to a clean multiple of 8, capped at 128.
    eff_cores = max(1, profile.effective_physical_cores)
    core_target = min(128, max(16, eff_cores * 2))
    res = max(1, min(core_target, ram_cap, 128))
    if num_maps is not None and num_maps > 0:
        res = max(1, min(res, int(num_maps)))
    return res


def recommend_eval_config(
    *,
    planner_type: str = "pdm",
    traffic_type: str = "idm",
    planner_device: Any = "auto",
    traffic_device: Any = "auto",
    num_workers: int | str | None = "auto",
    num_maps: int | None = None,
    hw: HardwareProfile | None = None,
    in_process: bool | None = None,
    viz: bool = False,
    compute_uncertainty: bool = False,
) -> WorkloadConfig:
    """Compute hardware-adaptive config for closed-loop ``Evaluator`` runs."""
    pt = str(planner_type).strip().lower()
    tt = str(traffic_type).strip().lower()
    ego_neural = is_neural_planner(pt)
    traffic_neural = is_neural_planner(tt)
    need_gpu = (ego_neural and (is_auto(planner_device) or str(planner_device).strip().lower().startswith("cuda"))) or (
        traffic_neural and (is_auto(traffic_device) or str(traffic_device).strip().lower().startswith("cuda"))
    )
    profile = probe_hardware(probe_gpus=need_gpu) if hw is None else hw

    ego_dev = (
        resolve_device(planner_device, workload="neural_inference", hw=profile)
        if ego_neural
        else "cpu"
    )
    traffic_dev = (
        resolve_device(traffic_device, workload="neural_inference", hw=profile)
        if traffic_neural
        else "cpu"
    )

    uses_cuda = ego_dev.lower().startswith("cuda") or traffic_dev.lower().startswith("cuda")
    if uses_cuda:
        wl = "neural_inference"
        eff_device = ego_dev if ego_dev.lower().startswith("cuda") else traffic_dev
    elif ego_neural or traffic_neural:
        wl = "neural_eval_cpu"
        eff_device = "cpu"
    elif pt == "pdm" or tt == "pdm":
        wl = "drive_eval_pdm"
        eff_device = "cpu"
    else:
        wl = "drive_eval"
        eff_device = "cpu"

    if in_process is None:
        eff_in_process = (
            not uses_cuda
            and not ego_neural
            and not traffic_neural
            and not viz
            and not compute_uncertainty
            and pt in ("idm", "constant_velocity", "pdm")
            and tt in ("idm", "constant_velocity")
        )
    else:
        eff_in_process = bool(in_process)

    workers = resolve_num_workers(
        num_workers,
        workload=wl,
        device=eff_device if uses_cuda else "cpu",
        num_items=num_maps,
        hw=profile,
        in_process=eff_in_process,
    )
    omp_threads = 1 if workers > 1 else _single_worker_omp_threads(profile)
    reason = (
        f"workload={wl} device={eff_device} workers={workers} omp_threads={omp_threads} "
        f"(in_process={eff_in_process}, eff_phys_cores={profile.effective_physical_cores}, "
        f"avail_ram={profile.effective_ram_available_gib:.1f}GiB, "
        f"gpus={profile.gpu_count})"
    )
    return WorkloadConfig(
        workload=wl,
        device=eff_device,
        num_workers=workers,
        batch_size=None,
        omp_num_threads=omp_threads,
        reason=reason,
        hardware=profile,
    )


def resolve_wosac_metric_workers(
    num_workers: int | str | None = "auto",
    *,
    metrics_device: Any = "cpu",
    num_maps: int | None = None,
    num_rollouts: int | None = None,
    hw: HardwareProfile | None = None,
    in_process: bool | None = None,
) -> int:
    """Resolve effective WOSAC metric worker count shared by planning and ``WOSACEvaluator``.

    Validates explicit overrides first, forces 1 worker on CUDA devices,
    respects explicit positive overrides on CPU (clamped to ``num_maps`` when known),
    and under ``"auto"`` amortizes pool/thread startup by keeping 1 worker when
    ``num_maps < 4`` or ``num_maps * num_rollouts < 32``.
    """
    explicit_n: int | None = None
    if not is_auto(num_workers):
        explicit_n = resolve_num_workers(
            num_workers, workload="wosac_metrics", device="cpu", hw=hw, in_process=in_process
        )

    if str(metrics_device).strip().lower().startswith("cuda"):
        return 1

    if num_maps is not None:
        n_maps = int(num_maps)
        if n_maps <= 1:
            return 1
        if explicit_n is not None:
            return max(1, min(explicit_n, n_maps))
        if n_maps < 4:
            return 1
        if num_rollouts is not None and (n_maps * max(1, int(num_rollouts))) < 32:
            return 1
        target = resolve_num_workers(
            "auto",
            workload="wosac_metrics",
            device="cpu",
            num_items=n_maps,
            hw=hw,
            in_process=in_process,
        )
        return max(1, min(target, n_maps))

    if explicit_n is not None:
        return explicit_n

    return resolve_num_workers(
        "auto",
        workload="wosac_metrics",
        device="cpu",
        num_items=None,
        hw=hw,
        in_process=in_process,
    )


def recommend_realism_config(
    *,
    planner_type: str = "idm",
    metrics_device: Any = "auto",
    planner_device: Any = "auto",
    num_workers: int | str | None = "auto",
    batch_size: int | str | None = "auto",
    num_maps: int | None = None,
    num_rollouts: int | None = None,
    hw: HardwareProfile | None = None,
    c_wosac_cpu_available: bool | None = None,
) -> RealismHardwarePlan:
    """Compute hardware-adaptive plan for WOSAC realism evaluation (``eval_realism.py``)."""
    pt = str(planner_type).strip().lower()
    metrics_needs_gpu = (
        str(metrics_device).strip().lower().startswith("cuda")
        or (
            is_auto(metrics_device)
            and not (
                _has_wosac_cpu_ops()
                if c_wosac_cpu_available is None
                else bool(c_wosac_cpu_available)
            )
        )
    )
    planner_needs_gpu = is_neural_planner(pt) and (
        is_auto(planner_device) or str(planner_device).strip().lower().startswith("cuda")
    )
    profile = probe_hardware(probe_gpus=(metrics_needs_gpu or planner_needs_gpu)) if hw is None else hw
    resolved_metrics_dev = resolve_device(
        metrics_device,
        workload="wosac_metrics",
        hw=profile,
        c_wosac_cpu_available=c_wosac_cpu_available,
    )
    if pt == "smart":
        resolved_planner_dev = resolve_device(planner_device, workload="smart_inference", hw=profile)
        resolved_batch_size: int | None = resolve_batch_size(
            batch_size, workload="smart_inference", device=resolved_planner_dev, hw=profile
        )
    elif is_neural_planner(pt):
        resolved_planner_dev = resolve_device(planner_device, workload="ppo_inference", hw=profile)
        resolved_batch_size = resolve_batch_size(
            batch_size, workload="ppo_inference", device=resolved_planner_dev, hw=profile
        )
    else:
        resolved_planner_dev = "cpu"
        resolved_batch_size = (
            None
            if is_auto(batch_size)
            else resolve_batch_size(batch_size, workload="cpu", device="cpu", hw=profile)
        )

    in_process_wosac = (
        str(resolved_metrics_dev).strip().lower() == "cpu"
        and (
            _has_wosac_batch_cpu_ops()
            if c_wosac_cpu_available is None
            else bool(c_wosac_cpu_available)
        )
    )
    resolved_workers = resolve_wosac_metric_workers(
        num_workers,
        metrics_device=resolved_metrics_dev,
        num_maps=num_maps,
        num_rollouts=num_rollouts,
        hw=profile,
        in_process=in_process_wosac,
    )
    omp_threads = 1 if resolved_workers > 1 else _single_worker_omp_threads(profile)
    return RealismHardwarePlan(
        planner_type=pt,
        metrics_device=resolved_metrics_dev,
        planner_device=resolved_planner_dev,
        num_workers=resolved_workers,
        batch_size=resolved_batch_size,
        omp_num_threads=omp_threads,
        hardware=profile,
    )


__all__ = [
    "GpuInfo",
    "HardwareProfile",
    "WorkloadConfig",
    "RealismHardwarePlan",
    "is_auto",
    "is_neural_planner",
    "probe_hardware",
    "apply_omp_num_threads",
    "conservative_cpu_workers",
    "resolve_device",
    "resolve_num_workers",
    "resolve_vector_num_workers",
    "resolve_wosac_metric_workers",
    "resolve_batch_size",
    "resolve_eval_batch_size",
    "recommend_eval_config",
    "recommend_realism_config",
]
