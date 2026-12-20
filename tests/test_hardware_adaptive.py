"""Comprehensive CPU-only unit and integration tests for hardware-adaptive ceilings.

All tests run strictly without touching any GPU (CUDA_VISIBLE_DEVICES="").
GPU tiers, cgroups v1/v2, taskset affinity, and HT topology are tested via
deterministic mocks and temporary sysfs/cgroup/proc fixtures.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pufferlib.hardware import (
    MAX_OMP_THREADS,
    MAX_WORKERS_DRIVE_EVAL,
    MAX_WORKERS_DRIVE_EVAL_PDM,
    MAX_WORKERS_WOSAC,
    SMART_GPU_MAX_BATCH,
    GpuInfo,
    HardwareProfile,
    _filter_visible_gpus,
    _parse_cpu_list,
    _parse_cuda_visible_devices,
    apply_omp_num_threads,
    conservative_cpu_workers,
    is_auto,
    is_neural_planner,
    probe_hardware,
    recommend_eval_config,
    recommend_realism_config,
    resolve_batch_size,
    resolve_device,
    resolve_num_workers,
    resolve_vector_num_workers,
    resolve_wosac_metric_workers,
)


_GIB = 1024 * 1024 * 1024


def _make_profile(
    *,
    logical_cpus: int,
    physical_cores: int,
    ram_total_gib: float,
    ram_avail_gib: float,
    cgroup_cpu_quota: float | None = None,
    cgroup_ram_limit_gib: float | None = None,
    cgroup_ram_current_gib: float | None = None,
    gpu_vram_gibs: tuple[tuple[float, float], ...] = (),
) -> HardwareProfile:
    eff_cores = physical_cores
    if cgroup_cpu_quota is not None:
        eff_cores = max(1, min(eff_cores, int(cgroup_cpu_quota)))
    host_total = int(ram_total_gib * _GIB)
    host_avail = int(ram_avail_gib * _GIB)
    cg_lim = int(cgroup_ram_limit_gib * _GIB) if cgroup_ram_limit_gib is not None else None
    cg_cur = int(cgroup_ram_current_gib * _GIB) if cgroup_ram_current_gib is not None else None
    eff_ram = host_avail
    if cg_lim is not None:
        eff_ram = min(eff_ram, max(0, cg_lim - (cg_cur or 0)))
    gpus = tuple(
        GpuInfo(
            index=i,
            physical_index=i,
            name=f"MockGPU-{int(tot)}G",
            total_vram_bytes=int(tot * _GIB),
            free_vram_bytes=int(free * _GIB),
            uuid=f"GPU-mock-{i:04d}",
        )
        for i, (tot, free) in enumerate(gpu_vram_gibs)
    )
    return HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cores=physical_cores,
        cgroup_cpu_quota=cgroup_cpu_quota,
        effective_physical_cores=max(1, eff_cores),
        host_ram_total_bytes=host_total,
        host_ram_available_bytes=host_avail,
        cgroup_ram_limit_bytes=cg_lim,
        cgroup_ram_current_bytes=cg_cur,
        effective_ram_available_bytes=max(0, eff_ram),
        gpus=gpus,
        gpu_probe_source="mock" if gpus else "none",
    )


def _write_synthetic_drive_map(bin_path: Path, unique_map_id: int, *, speed_offset: float = 0.0, t_len: int = 30) -> None:
    """Write a deterministic self-contained binary map for Drive/Evaluator/WOSAC tests."""
    from pufferlib.ocean.drive.drive import save_map_binary

    dt = 0.1

    def _veh(vid: int, x0: float, y0: float, vx: float, gx: float, gy: float) -> dict:
        return {
            "id": vid,
            "type": "vehicle",
            "position": [{"x": x0 + vx * dt * t, "y": y0, "z": 0.0} for t in range(t_len)],
            "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
            "heading": [0.0 for _ in range(t_len)],
            "valid": [1 for _ in range(t_len)],
            "width": 2.0,
            "length": 4.6,
            "height": 1.6,
            "goalPosition": {"x": gx, "y": gy, "z": 0.0},
            "mark_as_expert": False,
        }

    lane0 = [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(0, 120, 5)]
    lane1 = [{"x": float(x), "y": 3.5, "z": 0.0} for x in range(0, 120, 5)]
    edge_r = [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(0, 120, 10)]
    edge_l = [{"x": float(x), "y": 7.5, "z": 0.0} for x in range(0, 120, 10)]

    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}, {"track_index": 1}]},
        "objects": [
            _veh(1, 10.0, 0.0, 6.0 + speed_offset, 110.0, 0.0),
            _veh(2, 32.0, 0.0, 4.0 + 0.5 * speed_offset, 110.0, 0.0),
            _veh(3, 25.0, 3.5, 5.5 + speed_offset, 110.0, 3.5),
        ],
        "roads": [
            {"id": 100, "type": "lane", "geometry": lane0, "exit_lanes": []},
            {"id": 101, "type": "lane", "geometry": lane1, "exit_lanes": []},
            {"id": 200, "type": "road_edge", "geometry": edge_r, "exit_lanes": []},
            {"id": 201, "type": "road_edge", "geometry": edge_l, "exit_lanes": []},
        ],
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=unique_map_id, trajectory_length=t_len)


# ---------------------------------------------------------------------------
# 1. CPU topology, HT deduplication, cgroup v2/v1, and non-allocating GPU probe
# ---------------------------------------------------------------------------


def test_cpulist_parsing_and_ht_sibling_deduplication(tmp_path: Path):
    """Verify sysfs HT sibling deduplication and /proc/cpuinfo fallback across taskset subsets."""
    assert _parse_cpu_list("0,72") == frozenset({0, 72})
    assert _parse_cpu_list("0-3,8-11:2") == frozenset({0, 1, 2, 3, 8, 10})

    # Synthetic 8-logical / 4-physical CPU sysfs topology: siblings (0,4), (1,5), (2,6), (3,7)
    sysfs = tmp_path / "sys_cpu"
    for phys in range(4):
        sib_str = f"{phys},{phys + 4}"
        for cpu_id in (phys, phys + 4):
            topo = sysfs / f"cpu{cpu_id}" / "topology"
            topo.mkdir(parents=True)
            (topo / "core_cpus_list").write_text(sib_str + "\n")

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16777216 kB\nMemAvailable:   12582912 kB\n")
    cg_proc = tmp_path / "proc_cgroup"
    cg_proc.write_text("0::/\n")
    cg_root = tmp_path / "cg_root"
    cg_root.mkdir()

    # Full machine: 8 logical -> 4 physical
    p_all = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset(range(8)),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(cg_proc),
        cgroup_root=str(cg_root),
    )
    assert p_all.logical_cpus == 8
    assert p_all.physical_cores == 4
    assert p_all.effective_physical_cores == 4

    # taskset -c 0,4 (two HT siblings of ONE physical core) -> 1 physical core
    p_ht_pair = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset({0, 4}),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(cg_proc),
        cgroup_root=str(cg_root),
    )
    assert p_ht_pair.logical_cpus == 2
    assert p_ht_pair.physical_cores == 1
    assert p_ht_pair.effective_physical_cores == 1

    # taskset -c 0,1,4,5 (2 physical cores with both HT siblings) -> 2 physical cores
    p_two_cores = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset({0, 1, 4, 5}),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(cg_proc),
        cgroup_root=str(cg_root),
    )
    assert p_two_cores.logical_cpus == 4
    assert p_two_cores.physical_cores == 2

    # taskset -c 0,1,2,3 (4 distinct physical cores, 1 thread each) -> 4 physical cores
    p_four_distinct = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset({0, 1, 2, 3}),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(cg_proc),
        cgroup_root=str(cg_root),
    )
    assert p_four_distinct.logical_cpus == 4
    assert p_four_distinct.physical_cores == 4

    # Fallback to /proc/cpuinfo when sysfs is missing
    cpuinfo = tmp_path / "cpuinfo"
    blocks = []
    for phys in range(4):
        for cpu_id in (phys, phys + 4):
            blocks.append(f"processor\t: {cpu_id}\nphysical id\t: 0\ncore id\t\t: {phys}")
    cpuinfo.write_text("\n\n".join(blocks) + "\n")
    p_cpuinfo = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset({0, 1, 4, 5}),
        sysfs_cpu_root=str(tmp_path / "missing_sysfs"),
        cpuinfo_path=str(cpuinfo),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(cg_proc),
        cgroup_root=str(cg_root),
    )
    assert p_cpuinfo.physical_cores == 2


def test_cgroup_v2_and_v1_cpu_and_memory_limits(tmp_path: Path):
    """Verify hierarchical cgroup v2 and v1 CPU & memory quotas constrain effective resources."""
    sysfs = tmp_path / "sys_cpu"
    for c in range(16):
        topo = sysfs / f"cpu{c}" / "topology"
        topo.mkdir(parents=True)
        (topo / "core_cpus_list").write_text(f"{c}\n")

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       67108864 kB\nMemAvailable:   60000000 kB\n")

    # cgroup v2 nested hierarchy: parent caps CPU=8, leaf caps CPU=4 & mem=4GiB (cur=1GiB -> 3GiB avail)
    cg2_root = tmp_path / "cg2"
    parent_dir = cg2_root / "slice"
    leaf_dir = parent_dir / "job"
    leaf_dir.mkdir(parents=True)
    (parent_dir / "cpu.max").write_text("800000 100000\n")
    (leaf_dir / "cpu.max").write_text("400000 100000\n")
    (parent_dir / "memory.max").write_text("max\n")
    (leaf_dir / "memory.max").write_text(f"{4 * _GIB}\n")
    (leaf_dir / "memory.current").write_text(f"{1 * _GIB}\n")
    proc_cg2 = tmp_path / "proc_cg2"
    proc_cg2.write_text("0::/slice/job\n")

    p2 = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset(range(16)),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(proc_cg2),
        cgroup_root=str(cg2_root),
    )
    assert p2.physical_cores == 16
    assert p2.cgroup_cpu_quota == pytest.approx(4.0)
    assert p2.effective_physical_cores == 4
    assert p2.cgroup_ram_limit_bytes == 4 * _GIB
    assert p2.cgroup_ram_current_bytes == 1 * _GIB
    assert p2.effective_ram_available_bytes == 3 * _GIB
    assert conservative_cpu_workers(p2) == 3  # floor(4 * 0.75) = 3

    # Tight RAM cgroup (2 GiB limit, 1 GiB used -> 1 GiB avail -> usable 0.75 GiB -> 1 worker)
    (leaf_dir / "memory.max").write_text(f"{2 * _GIB}\n")
    p2_tight = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset(range(16)),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(proc_cg2),
        cgroup_root=str(cg2_root),
    )
    assert p2_tight.effective_ram_available_bytes == 1 * _GIB
    assert conservative_cpu_workers(p2_tight) == 1

    # cgroup v1 hierarchy: cpu=6 cores, memory=6 GiB (usage=2 GiB -> 4 GiB avail)
    cg1_root = tmp_path / "cg1"
    cg1_cpu = cg1_root / "cpu,cpuacct" / "kubepods" / "pod1"
    cg1_mem = cg1_root / "memory" / "kubepods" / "pod1"
    cg1_cpu.mkdir(parents=True)
    cg1_mem.mkdir(parents=True)
    (cg1_cpu / "cpu.cfs_quota_us").write_text("600000\n")
    (cg1_cpu / "cpu.cfs_period_us").write_text("100000\n")
    (cg1_mem / "memory.limit_in_bytes").write_text(f"{6 * _GIB}\n")
    (cg1_mem / "memory.usage_in_bytes").write_text(f"{2 * _GIB}\n")
    proc_cg1 = tmp_path / "proc_cg1"
    proc_cg1.write_text("4:cpu,cpuacct:/kubepods/pod1\n7:memory:/kubepods/pod1\n")

    p1 = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset(range(16)),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(proc_cg1),
        cgroup_root=str(cg1_root),
    )
    assert p1.cgroup_cpu_quota == pytest.approx(6.0)
    assert p1.effective_physical_cores == 6
    assert p1.cgroup_ram_limit_bytes == 6 * _GIB
    assert p1.effective_ram_available_bytes == 4 * _GIB
    assert conservative_cpu_workers(p1) == 4  # min(floor(6*0.75)=4, floor(4*0.75/0.75)=4)

    # cgroup v1 sentinel unlimited value must be ignored
    (cg1_mem / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    p1_unlim = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        allowed_cpus=frozenset(range(16)),
        sysfs_cpu_root=str(sysfs),
        meminfo_path=str(meminfo),
        proc_cgroup_path=str(proc_cg1),
        cgroup_root=str(cg1_root),
    )
    assert p1_unlim.cgroup_ram_limit_bytes is None
    assert p1_unlim.effective_ram_available_bytes == 60000000 * 1024


def test_cuda_visible_devices_and_non_allocating_gpu_probe():
    """Verify CUDA_VISIBLE_DEVICES filtering and zero-GPU-contact when masked off."""
    for disabled in ("", "   ", "-1", "NoDevFiles", "none"):
        en, toks = _parse_cuda_visible_devices(disabled)
        assert not en and toks == ()

    phys = [
        GpuInfo(0, 0, "GPU0-8G", 8 * _GIB, 7 * _GIB, uuid="GPU-aaa-000"),
        GpuInfo(1, 1, "GPU1-24G", 24 * _GIB, 22 * _GIB, uuid="GPU-bbb-111"),
        GpuInfo(2, 2, "GPU2-80G", 80 * _GIB, 78 * _GIB, uuid="GPU-ccc-222"),
    ]

    called = {"nvml": 0, "smi": 0, "torch": 0}

    def _boom_nvml():
        called["nvml"] += 1
        return phys

    def _boom_smi():
        called["smi"] += 1
        return phys

    def _boom_torch():
        called["torch"] += 1
        return phys

    # When CUDA_VISIBLE_DEVICES="", NONE of the driver probes may be called
    p_disabled = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": ""},
        nvml_probe=_boom_nvml,
        nvidia_smi_probe=_boom_smi,
        torch_probe=_boom_torch,
    )
    assert p_disabled.gpu_count == 0
    assert p_disabled.gpu_probe_source == "cuda_visible_devices_disabled"
    assert called == {"nvml": 0, "smi": 0, "torch": 0}

    # Index reordering: CUDA_VISIBLE_DEVICES="2,0"
    p_reordered = probe_hardware(
        env={"CUDA_VISIBLE_DEVICES": "2,0"},
        nvml_probe=lambda: phys,
        nvidia_smi_probe=lambda: None,
        torch_probe=lambda: None,
    )
    assert [g.physical_index for g in p_reordered.gpus] == [2, 0]
    assert [g.index for g in p_reordered.gpus] == [0, 1]
    assert p_reordered.primary_gpu is not None
    assert p_reordered.primary_gpu.name == "GPU2-80G"

    # UUID prefix match
    vis_uuid = _filter_visible_gpus(phys, ("GPU-bbb",))
    assert len(vis_uuid) == 1 and vis_uuid[0].physical_index == 1 and vis_uuid[0].index == 0

    # Invalid token stops further enumeration (matching CUDA runtime semantics)
    vis_stop = _filter_visible_gpus(phys, ("1", "99", "2"))
    assert [g.physical_index for g in vis_stop] == [1]

    # Fallback from NVML -> nvidia-smi -> initialized torch.cuda
    p_smi = probe_hardware(
        env={},
        nvml_probe=lambda: None,
        nvidia_smi_probe=lambda: [phys[1]],
        torch_probe=lambda: None,
    )
    assert p_smi.gpu_probe_source == "nvidia-smi"
    assert p_smi.gpu_count == 1 and p_smi.gpus[0].name == "GPU1-24G"


def test_probe_never_imports_torch_or_initializes_cuda_in_subprocess():
    """Verify ALL hardware probe/recommendation APIs (including wosac_metrics) never import torch."""
    code = (
        "import sys, pufferlib.hardware as hw\n"
        "p = hw.probe_hardware()\n"
        "assert 'torch' not in sys.modules, 'probe_hardware eagerly imported torch'\n"
        "assert p.gpu_count == 0\n"
        "assert p.effective_physical_cores >= 1\n"
        "dev_wosac = hw.resolve_device('auto', workload='wosac_metrics', hw=p)\n"
        "assert dev_wosac == 'cpu'\n"
        "assert 'torch' not in sys.modules, 'resolve_device(wosac_metrics) imported torch'\n"
        "assert 'pufferlib._C' not in sys.modules, 'resolve_device(wosac_metrics) imported pufferlib._C'\n"
        "w_wosac = hw.resolve_wosac_metric_workers('auto', metrics_device=dev_wosac, num_maps=2000, num_rollouts=32, hw=p)\n"
        "assert 1 <= w_wosac <= hw.MAX_WORKERS_WOSAC\n"
        "assert 'torch' not in sys.modules, 'resolve_wosac_metric_workers imported torch'\n"
        "ev = hw.recommend_eval_config(planner_type='pdm', traffic_type='idm', num_maps=2000, hw=p)\n"
        "assert ev.device == 'cpu' and 1 <= ev.num_workers <= hw.MAX_WORKERS_DRIVE_EVAL_PDM\n"
        "assert 'torch' not in sys.modules, 'recommend_eval_config imported torch'\n"
        "rl = hw.recommend_realism_config(planner_type='smart', num_maps=2000, num_rollouts=32, hw=p)\n"
        "assert rl.metrics_device == 'cpu' and 1 <= rl.num_workers <= hw.MAX_WORKERS_WOSAC\n"
        "assert 'torch' not in sys.modules, 'recommend_realism_config imported torch'\n"
        "assert 'pufferlib._C' not in sys.modules, 'recommend_realism_config imported pufferlib._C'\n"
        "hw.apply_omp_num_threads(ev.omp_num_threads, env={})\n"
        "assert 'torch' not in sys.modules, 'apply_omp_num_threads imported torch'\n"
        "import torch\n"
        "assert not torch.cuda.is_initialized(), 'CUDA was initialized during CPU-only probe'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\n{res.stderr}"


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="os.sched_getaffinity is Linux-only")
def test_live_taskset_affinity_probe_in_subprocess():
    """Verify real OS sched_getaffinity subset is respected on this host."""
    code = (
        "import os, pufferlib.hardware as hw\n"
        "aff = sorted(os.sched_getaffinity(0))\n"
        "if len(aff) >= 2:\n"
        "    os.sched_setaffinity(0, {aff[0], aff[1]})\n"
        "    p = hw.probe_hardware()\n"
        "    assert p.logical_cpus == 2\n"
        "    assert 1 <= p.physical_cores <= 2\n"
        "    assert p.effective_physical_cores <= 2\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Live affinity probe failed:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 2. Workload-aware CPU-vs-GPU policy, VRAM scaling tiers, & manual overrides
# ---------------------------------------------------------------------------


def test_gpu_vram_tier_batch_size_scaling_and_cpu_fallback():
    """Verify conservative monotonic batch_size scaling across CPU-only and 8/16/24/80 GiB GPUs."""
    cpu_laptop = _make_profile(logical_cpus=8, physical_cores=4, ram_total_gib=8, ram_avail_gib=4)
    gpu_8g = _make_profile(
        logical_cpus=16, physical_cores=8, ram_total_gib=32, ram_avail_gib=24, gpu_vram_gibs=((8, 8),)
    )
    gpu_16g = _make_profile(
        logical_cpus=16, physical_cores=8, ram_total_gib=64, ram_avail_gib=48, gpu_vram_gibs=((16, 16),)
    )
    gpu_24g = _make_profile(
        logical_cpus=32, physical_cores=16, ram_total_gib=128, ram_avail_gib=96, gpu_vram_gibs=((24, 24),)
    )
    gpu_80g = _make_profile(
        logical_cpus=128, physical_cores=64, ram_total_gib=512, ram_avail_gib=400, gpu_vram_gibs=((80, 80),)
    )

    # Device selection: CPU-only falls back gracefully, GPU tiers pick cuda for neural workloads
    assert resolve_device("auto", workload="smart_inference", hw=cpu_laptop) == "cpu"
    assert resolve_device("auto", workload="ppo_inference", hw=cpu_laptop) == "cpu"
    for prof in (gpu_8g, gpu_16g, gpu_24g, gpu_80g):
        assert resolve_device("auto", workload="smart_inference", hw=prof) == "cuda"
        assert resolve_device("auto", workload="ppo_inference", hw=prof) == "cuda"
        assert resolve_device("auto", workload="drive_eval", hw=prof) == "cpu"
        # WOSAC metrics prefer multi-core CPU when C++ kernels exist, GPU only when C++ ops absent
        assert resolve_device("auto", workload="wosac_metrics", hw=prof, c_wosac_cpu_available=True) == "cpu"
        assert resolve_device("auto", workload="wosac_metrics", hw=prof, c_wosac_cpu_available=False) == "cuda"
    assert resolve_device("auto", workload="wosac_metrics", hw=cpu_laptop, c_wosac_cpu_available=False) == "cpu"

    # SMART GPU batch sizes: empirically calibrated to RTX 4090 sweep (peak at bs=128), multiple-of-8 aligned
    s_cpu = resolve_batch_size("auto", workload="smart_inference", hw=cpu_laptop)
    s_8 = resolve_batch_size("auto", workload="smart_inference", hw=gpu_8g)
    s_16 = resolve_batch_size("auto", workload="smart_inference", hw=gpu_16g)
    s_24 = resolve_batch_size("auto", workload="smart_inference", hw=gpu_24g)
    s_80 = resolve_batch_size("auto", workload="smart_inference", hw=gpu_80g)
    assert s_cpu in (1, 2, 4, 8, 16)
    assert 1 <= s_8 < s_16 < s_24 <= s_80 <= SMART_GPU_MAX_BATCH
    assert s_8 == 32 and s_8 % 8 == 0
    assert s_16 == 80 and s_16 % 8 == 0
    assert s_24 == 128  # Matches empirical RTX 4090 24 GiB global throughput peak
    assert s_80 == 128  # Capped at global throughput peak (bs=160/192/256 are slower)

    # PPO GPU batch sizes: strictly monotonic and conservatively capped
    p_cpu = resolve_batch_size("auto", workload="ppo_inference", hw=cpu_laptop)
    p_8 = resolve_batch_size("auto", workload="ppo_inference", hw=gpu_8g)
    p_16 = resolve_batch_size("auto", workload="ppo_inference", hw=gpu_16g)
    p_24 = resolve_batch_size("auto", workload="ppo_inference", hw=gpu_24g)
    p_80 = resolve_batch_size("auto", workload="ppo_inference", hw=gpu_80g)
    assert 256 <= p_cpu <= 8192 and p_cpu % 8 == 0
    assert 256 <= p_8 < p_16 < p_24 < p_80 <= 131072
    for pb in (p_8, p_16, p_24, p_80):
        assert pb % 8 == 0


def test_dense_vram_multiple_of_8_and_cpu_smart_alignment():
    """Verify dense 2..80 GiB VRAM sweep emits strict multiples of 8 (>=8) and clean CPU SMART sizes."""
    prev_smart = 0
    prev_ppo = 0
    for quarter_gib in range(8, 321):  # 2.00 GiB .. 80.00 GiB in 0.25 GiB increments
        free_gib = quarter_gib * 0.25
        prof = _make_profile(
            logical_cpus=32,
            physical_cores=16,
            ram_total_gib=128,
            ram_avail_gib=96,
            gpu_vram_gibs=((max(80.0, free_gib), free_gib),),
        )
        s_bs = resolve_batch_size("auto", workload="smart_inference", hw=prof)
        p_bs = resolve_batch_size("auto", workload="ppo_inference", hw=prof)
        assert 1 <= s_bs <= SMART_GPU_MAX_BATCH
        assert s_bs >= prev_smart, f"Non-monotonic SMART batch_size at {free_gib} GiB: {s_bs} < {prev_smart}"
        if s_bs >= 8:
            assert s_bs % 8 == 0, f"SMART GPU batch_size={s_bs} at {free_gib} GiB is not a multiple of 8"
        assert 256 <= p_bs <= 131072
        assert p_bs >= prev_ppo, f"Non-monotonic PPO batch_size at {free_gib} GiB: {p_bs} < {prev_ppo}"
        assert p_bs % 8 == 0, f"PPO GPU batch_size={p_bs} at {free_gib} GiB is not a multiple of 8"
        prev_smart = s_bs
        prev_ppo = p_bs

    # CPU SMART batch_size across 1..128 GiB available RAM: clean powers of 2 / multiples of 8 (never 13)
    prev_cpu_smart = 0
    for ram_gib in (1, 2, 4, 6.5, 8, 12, 16, 20, 26, 32, 64, 128):
        prof = _make_profile(logical_cpus=16, physical_cores=16, ram_total_gib=ram_gib, ram_avail_gib=ram_gib)
        c_bs = resolve_batch_size("auto", workload="smart_inference", hw=prof)
        assert c_bs in (1, 2, 4, 8, 16), f"Unexpected CPU SMART batch_size={c_bs} at {ram_gib} GiB RAM"
        assert c_bs >= prev_cpu_smart
        prev_cpu_smart = c_bs


def test_ten_tier_calibrated_machine_matrix_and_ram_models():
    """Verify empirically calibrated outputs across the full 10-tier hardware matrix + RAM models."""
    matrix = [
        # (name, profile, idm_w, pdm_w, wosac_w, smart_bs, ppo_bs, single_omp)
        (
            "Laptop 8c/16G/8G",
            _make_profile(logical_cpus=16, physical_cores=8, ram_total_gib=16, ram_avail_gib=12, gpu_vram_gibs=((8, 7),)),
            6, 6, 6, 32, 17408, 6,
        ),
        (
            "Desktop 16c/32G/12G",
            _make_profile(logical_cpus=32, physical_cores=16, ram_total_gib=32, ram_avail_gib=26, gpu_vram_gibs=((12, 11),)),
            12, 12, 12, 48, 28672, 12,
        ),
        (
            "WS 16c/64G/24G",
            _make_profile(logical_cpus=32, physical_cores=16, ram_total_gib=64, ram_avail_gib=56, gpu_vram_gibs=((24, 23),)),
            12, 12, 12, 128, 63488, 12,
        ),
        (
            "Server 36c/256G/24G",
            _make_profile(logical_cpus=72, physical_cores=36, ram_total_gib=256, ram_avail_gib=220, gpu_vram_gibs=((24, 23),)),
            24, 27, 24, 128, 63488, 16,
        ),
        (
            "Server 72c/512G/80G",
            _make_profile(logical_cpus=144, physical_cores=72, ram_total_gib=512, ram_avail_gib=450, gpu_vram_gibs=((80, 78),)),
            24, 48, 24, 128, 131072, 16,
        ),
        (
            "Server 128c/1T/80G",
            _make_profile(logical_cpus=256, physical_cores=128, ram_total_gib=1024, ram_avail_gib=900, gpu_vram_gibs=((80, 78),)),
            24, 48, 24, 128, 131072, 16,
        ),
        (
            "CPU-only 16c/32G",
            _make_profile(logical_cpus=32, physical_cores=16, ram_total_gib=32, ram_avail_gib=26, gpu_vram_gibs=()),
            12, 12, 12, 8, 8192, 12,
        ),
        (
            "Docker 4c/8G/8G",
            _make_profile(
                logical_cpus=16,
                physical_cores=16,
                ram_total_gib=64,
                ram_avail_gib=48,
                cgroup_cpu_quota=4.0,
                cgroup_ram_limit_gib=8.0,
                cgroup_ram_current_gib=1.5,
                gpu_vram_gibs=((8, 7),),
            ),
            3, 3, 3, 32, 17408, 3,
        ),
        (
            "Shared 36c/256G/11.5G free",
            _make_profile(logical_cpus=72, physical_cores=36, ram_total_gib=256, ram_avail_gib=220, gpu_vram_gibs=((24, 11.5),)),
            24, 27, 24, 48, 30720, 16,
        ),
        (
            "Multi-GPU 8c/64G/2x24G",
            _make_profile(logical_cpus=16, physical_cores=8, ram_total_gib=64, ram_avail_gib=56, gpu_vram_gibs=((24, 23), (24, 23))),
            6, 6, 6, 128, 63488, 6,
        ),
    ]
    for name, prof, exp_idm, exp_pdm, exp_wosac, exp_smart, exp_ppo, exp_omp1 in matrix:
        ev_idm = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=2000, hw=prof)
        ev_pdm = recommend_eval_config(planner_type="pdm", traffic_type="idm", num_maps=2000, hw=prof)
        rl_smart = recommend_realism_config(
            planner_type="smart", num_maps=2000, num_rollouts=32, hw=prof, c_wosac_cpu_available=True
        )
        rl_ppo = recommend_realism_config(
            planner_type="ppo", num_maps=2000, num_rollouts=32, hw=prof, c_wosac_cpu_available=True
        )
        ev_single = recommend_eval_config(planner_type="idm", traffic_type="idm", num_workers=1, num_maps=2000, hw=prof)

        assert ev_idm.num_workers == exp_idm, f"{name}: idm_w={ev_idm.num_workers} != {exp_idm}"
        assert ev_pdm.num_workers == exp_pdm, f"{name}: pdm_w={ev_pdm.num_workers} != {exp_pdm}"
        assert rl_smart.num_workers == exp_wosac, f"{name}: wosac_w={rl_smart.num_workers} != {exp_wosac}"
        assert rl_smart.batch_size == exp_smart, f"{name}: smart_bs={rl_smart.batch_size} != {exp_smart}"
        assert rl_ppo.batch_size == exp_ppo, f"{name}: ppo_bs={rl_ppo.batch_size} != {exp_ppo}"
        assert ev_single.omp_num_threads == exp_omp1, f"{name}: omp(w=1)={ev_single.omp_num_threads} != {exp_omp1}"
        assert ev_idm.omp_num_threads == 1 and rl_smart.omp_num_threads == 1

    # Tight 8 GiB laptop with 6.5 GiB free VRAM selects bs=24 (safe under 6.46 GiB reserved)
    tight_8g = _make_profile(logical_cpus=16, physical_cores=8, ram_total_gib=16, ram_avail_gib=12, gpu_vram_gibs=((8, 6.5),))
    assert resolve_batch_size("auto", workload="smart_inference", hw=tight_8g) == 24

    # In-process C/C++ threaded RAM model vs multiprocess spawn fallback on low-RAM 8c/3G-avail box
    low_ram_8c = _make_profile(logical_cpus=8, physical_cores=8, ram_total_gib=4, ram_avail_gib=3)
    # In-process C/C++ threads add only ~1-3 MiB/thread (16 MiB budgeted): NOT falsely starved!
    assert resolve_num_workers("auto", workload="drive_eval", hw=low_ram_8c, in_process=True) == 6
    assert resolve_num_workers("auto", workload="wosac_metrics", hw=low_ram_8c, in_process=True) == 6
    assert recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=100, hw=low_ram_8c).num_workers == 6
    assert recommend_realism_config(
        planner_type="idm", num_maps=100, num_rollouts=32, hw=low_ram_8c, c_wosac_cpu_available=True
    ).num_workers == 6
    # Multiprocess spawn fallback (viz=True or in_process=False) enforces full per-process RAM caps
    assert resolve_num_workers("auto", workload="drive_eval", hw=low_ram_8c, in_process=False) == 3
    assert resolve_num_workers("auto", workload="wosac_metrics", hw=low_ram_8c, in_process=False) == 2
    assert recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=100, hw=low_ram_8c, viz=True).num_workers == 3
    assert recommend_realism_config(
        planner_type="idm", metrics_device="cpu", num_maps=100, num_rollouts=32, hw=low_ram_8c, c_wosac_cpu_available=False
    ).num_workers == 2

    # Ultra-tight 1 GiB avail cgroup stays safely at 1 worker under both models
    tiny_1g = _make_profile(logical_cpus=8, physical_cores=8, ram_total_gib=2, ram_avail_gib=1)
    assert resolve_num_workers("auto", workload="drive_eval", hw=tiny_1g, in_process=True) == 1
    assert resolve_num_workers("auto", workload="wosac_metrics", hw=tiny_1g, in_process=True) == 1
    assert resolve_num_workers("auto", workload="drive_eval", hw=tiny_1g, in_process=False) == 1


def test_workload_policies_small_laptop_vs_64core_server_and_manual_overrides():
    """Verify CPU-vs-GPU routing across laptop/server profiles and 100% manual override precedence."""
    laptop = _make_profile(logical_cpus=8, physical_cores=4, ram_total_gib=8, ram_avail_gib=4)
    server64_gpu = _make_profile(
        logical_cpus=128, physical_cores=64, ram_total_gib=512, ram_avail_gib=256, gpu_vram_gibs=((80, 76),)
    )

    # Rule-based Drive Evaluator: calibrated per-workload caps (IDM=24, PDM=48), capped by num_maps
    ev_laptop = recommend_eval_config(planner_type="pdm", traffic_type="idm", num_maps=100, hw=laptop)
    assert ev_laptop.device == "cpu" and ev_laptop.num_workers == 3 and ev_laptop.omp_num_threads == 1

    ev_srv = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=1000, hw=server64_gpu)
    assert ev_srv.device == "cpu" and ev_srv.num_workers == MAX_WORKERS_DRIVE_EVAL and ev_srv.omp_num_threads == 1

    ev_srv_pdm = recommend_eval_config(planner_type="pdm", traffic_type="idm", num_maps=1000, hw=server64_gpu)
    assert ev_srv_pdm.device == "cpu" and ev_srv_pdm.num_workers == MAX_WORKERS_DRIVE_EVAL_PDM and ev_srv_pdm.omp_num_threads == 1

    ev_srv_few = recommend_eval_config(planner_type="pdm", traffic_type="constant_velocity", num_maps=6, hw=server64_gpu)
    assert ev_srv_few.num_workers == 6

    # Neural Evaluator on GPU server: uses cuda and keeps num_workers=1 (omp_num_threads capped at MAX_OMP_THREADS)
    ev_neural = recommend_eval_config(planner_type="ppo", traffic_type="idm", num_maps=100, hw=server64_gpu)
    assert ev_neural.device == "cuda" and ev_neural.num_workers == 1 and ev_neural.omp_num_threads == MAX_OMP_THREADS

    # WOSAC realism hybrid split: SMART on GPU + WOSAC metrics on multi-core CPU (capped at 24 to avoid NUMA cliff)
    wosac_smart = recommend_realism_config(
        planner_type="smart",
        num_maps=2000,
        hw=server64_gpu,
        c_wosac_cpu_available=True,
    )
    assert wosac_smart.planner_device == "cuda"
    assert wosac_smart.metrics_device == "cpu"
    assert wosac_smart.num_workers == MAX_WORKERS_WOSAC
    assert wosac_smart.batch_size == 128

    # Manual overrides ALWAYS win (including values above empirical caps and non-multiples of 8)
    assert resolve_device("cpu", workload="smart_inference", hw=server64_gpu) == "cpu"
    assert resolve_device("cuda", workload="wosac_metrics", hw=server64_gpu, c_wosac_cpu_available=True) == "cuda"
    assert resolve_device("cuda:1", workload="ppo_inference", hw=server64_gpu) == "cuda:1"
    assert resolve_num_workers(1, workload="drive_eval", hw=server64_gpu) == 1
    assert resolve_num_workers(8, workload="drive_eval", hw=laptop) == 8
    assert resolve_num_workers(48, workload="drive_eval", hw=server64_gpu) == 48
    assert resolve_num_workers(64, workload="wosac_metrics", hw=server64_gpu) == 64
    assert resolve_batch_size(50, workload="smart_inference", hw=laptop) == 50
    assert resolve_batch_size(13, workload="smart_inference", hw=server64_gpu) == 13
    assert resolve_batch_size(192, workload="smart_inference", hw=server64_gpu) == 192
    assert resolve_batch_size(4, workload="smart_inference", hw=server64_gpu) == 4
    assert resolve_vector_num_workers(4, num_envs=8, hw=laptop) == 4

    # CUDA metrics always resolve to 1 worker (matching WOSACEvaluator._resolve_metric_workers)
    wosac_manual_cuda = recommend_realism_config(
        planner_type="smart",
        metrics_device="cuda",
        planner_device="cpu",
        num_workers=4,
        batch_size=7,
        num_maps=2000,
        hw=server64_gpu,
        c_wosac_cpu_available=True,
    )
    assert wosac_manual_cuda.metrics_device == "cuda"
    assert wosac_manual_cuda.planner_device == "cpu"
    assert wosac_manual_cuda.num_workers == 1
    assert wosac_manual_cuda.batch_size == 7

    # Explicit positive CPU worker override is respected (even above default cap 24)
    wosac_manual_cpu = recommend_realism_config(
        planner_type="smart",
        metrics_device="cpu",
        planner_device="cpu",
        num_workers=40,
        batch_size=7,
        num_maps=2000,
        hw=server64_gpu,
        c_wosac_cpu_available=True,
    )
    assert wosac_manual_cpu.metrics_device == "cpu"
    assert wosac_manual_cpu.planner_device == "cpu"
    assert wosac_manual_cpu.num_workers == 40
    assert wosac_manual_cpu.batch_size == 7

    ev_manual = recommend_eval_config(
        planner_type="ppo",
        traffic_type="idm",
        planner_device="cpu",
        num_workers=2,
        num_maps=50,
        hw=server64_gpu,
    )
    assert ev_manual.device == "cpu" and ev_manual.num_workers == 2

    # Vector divisibility under auto
    assert resolve_vector_num_workers("auto", num_envs=64, hw=laptop) == 2  # largest divisor of 64 <= 3
    assert resolve_vector_num_workers("auto", num_envs=12, hw=laptop) == 3  # largest divisor of 12 <= 3
    assert resolve_vector_num_workers("auto", num_envs=64, hw=server64_gpu) == 32  # largest divisor of 64 <= 48

    # Helpers & validation (M1, M2, M3)
    assert is_auto("auto") and is_auto(" AUTO ") and is_auto(None) and not is_auto(4) and not is_auto("cpu")
    assert is_neural_planner("smart") and is_neural_planner("ppo") and not is_neural_planner("pdm")
    for bad_workers in (0, -1, True, False, "invalid"):
        with pytest.raises(ValueError):
            resolve_num_workers(bad_workers)
        with pytest.raises(ValueError):
            resolve_vector_num_workers(bad_workers, num_envs=8)
        with pytest.raises(ValueError):
            recommend_realism_config(
                planner_type="idm",
                metrics_device="cuda",
                num_workers=bad_workers,
                num_maps=10,
                hw=server64_gpu,
            )
    assert resolve_vector_num_workers("4", num_envs=8, hw=laptop) == 4

    for bad_bs in (0, -5, True, False, "invalid"):
        with pytest.raises(ValueError):
            resolve_batch_size(bad_bs)
        with pytest.raises(ValueError):
            recommend_realism_config(planner_type="idm", batch_size=bad_bs, num_maps=10, hw=laptop)
    assert recommend_realism_config(planner_type="idm", batch_size="auto", num_maps=10, hw=laptop).batch_size is None
    assert recommend_realism_config(planner_type="idm", batch_size=16, num_maps=10, hw=laptop).batch_size == 16


def test_recommend_realism_config_aligns_with_wosac_evaluator_workers():
    """Verify M3: hw_plan.num_workers matches WOSACEvaluator._resolve_metric_workers across all regimes."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    host_hw = probe_hardware()
    cases = [
        # (metrics_device, num_workers, num_maps, num_rollouts, expected_exact_or_none)
        ("cuda", "auto", 2000, 32, 1),
        ("cuda", 4, 2000, 32, 1),
        ("cuda:0", 6, 100, 32, 1),
        ("cpu", "auto", 1, 32, 1),
        ("cpu", "auto", 2, 32, 1),
        ("cpu", "auto", 3, 32, 1),
        ("cpu", "auto", 4, 1, 1),
        ("cpu", "auto", 8, 32, None),
        ("cpu", 2, 2, 1, 2),
        ("cpu", 8, 3, 32, 3),
        ("cpu", 4, 2000, 32, 4),
    ]
    for m_dev, nw, n_maps, n_rollouts, expected in cases:
        plan = recommend_realism_config(
            planner_type="idm",
            metrics_device=m_dev,
            num_workers=nw,
            num_maps=n_maps,
            num_rollouts=n_rollouts,
            hw=host_hw,
            c_wosac_cpu_available=True,
        )
        ev = WOSACEvaluator(
            {
                "eval": {"wosac_init_steps": 0, "wosac_num_rollouts": n_rollouts, "num_workers": nw},
                "train": {"device": m_dev},
            }
        )
        ev_workers = ev._resolve_metric_workers(n_maps, n_rollouts)
        assert plan.num_workers == ev_workers, (
            f"Mismatch for device={m_dev}, nw={nw}, maps={n_maps}, rollouts={n_rollouts}: "
            f"plan={plan.num_workers} vs evaluator={ev_workers}"
        )
        if expected is not None:
            assert plan.num_workers == expected
        direct = resolve_wosac_metric_workers(
            nw, metrics_device=m_dev, num_maps=n_maps, num_rollouts=n_rollouts, hw=host_hw
        )
        assert direct == ev_workers

    # Explicit validation on vector.make prevents ZeroDivisionError on num_workers=0/-1/bool
    import pufferlib.vector

    for bad_nw in (0, -1, True):
        with pytest.raises(ValueError):
            pufferlib.vector.make(
                lambda: None,
                backend=pufferlib.vector.Multiprocessing,
                num_envs=4,
                num_workers=bad_nw,
            )


def test_ini_and_cli_config_auto_defaults_and_manual_overrides():
    """Verify evaluation.ini, realism.ini, EvaluatorConfig, and BatchSMARTController respect auto + overrides."""
    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.ocean.benchmark.eval_realism import load_realism_config
    from pufferlib.planning.registry import load_eval_config

    eval_default = load_eval_config(argv=[])
    assert eval_default["eval"]["num_workers"] == "auto"
    assert eval_default["planner"]["ppo"]["device"] == "auto"
    assert eval_default["planner"]["smart"]["device"] == "auto"
    assert eval_default["planner"]["smart"]["batch_size"] == "auto"

    eval_override = load_eval_config(
        argv=[
            "--eval.num-workers",
            "3",
            "--planner.type",
            "ppo",
            "--planner.ppo.device",
            "cpu",
            "--planner.smart.batch-size",
            "12",
        ]
    )
    assert eval_override["eval"]["num_workers"] == 3
    assert eval_override["planner"]["ppo"]["device"] == "cpu"
    assert eval_override["planner"]["smart"]["batch_size"] == 12

    realism_default = load_realism_config(argv=[])
    assert realism_default["realism"]["device"] == "auto"
    assert realism_default["realism"]["num_workers"] == "auto"
    assert realism_default["planner"]["smart"]["device"] == "auto"
    assert realism_default["planner"]["smart"]["batch_size"] == "auto"
    assert realism_default["planner"]["ppo"]["device"] == "auto"
    assert realism_default["planner"]["ppo"]["batch_size"] == "auto"

    realism_override = load_realism_config(
        argv=[
            "--realism.device",
            "cuda",
            "--realism.num-workers",
            "4",
            "--planner.smart.device",
            "cpu",
            "--planner.smart.batch-size",
            "9",
            "--planner.ppo.batch-size",
            "2048",
        ]
    )
    assert realism_override["realism"]["device"] == "cuda"
    assert realism_override["realism"]["num_workers"] == 4
    assert realism_override["planner"]["smart"]["device"] == "cpu"
    assert realism_override["planner"]["smart"]["batch_size"] == 9
    assert realism_override["planner"]["ppo"]["batch_size"] == 2048

    assert EvaluatorConfig().num_workers == "auto"
    assert EvaluatorConfig(num_workers=4).num_workers == 4
    assert EvaluatorConfig(num_workers="2").num_workers == 2
    with pytest.raises(ValueError):
        EvaluatorConfig(num_workers=0)
    with pytest.raises(ValueError):
        EvaluatorConfig(num_workers=True)


# ---------------------------------------------------------------------------
# 3. End-to-end multi-worker Evaluator 0.0 invariance & zero semaphore leaks
# ---------------------------------------------------------------------------


def test_evaluator_multiworker_deterministic_zero_diff_and_zero_sem_leaks(tmp_path: Path, monkeypatch):
    """Verify Evaluator num_workers=1 vs num_workers=3 vs auto produces 0.0 diff in exact map_ids order."""
    from pufferlib.evaluation import Evaluator, EvaluatorConfig
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(6):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, speed_offset=0.4 * mid)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    permuted_ids = [5, 2, 0, 4, 1, 3]

    def _run_eval(nw, tag, ego_type_name, ego_fac, traffic_fac):
        ecfg = EvaluatorConfig(
            split="testing",
            episode_length=20,
            action_type="continuous",
            goal_behavior=3,
            termination_mode=1,
            collision_behavior=2,
            offroad_behavior=2,
            output_dir=str(tmp_path / f"out_{ego_type_name}_{tag}"),
            viz=False,
            planner_viz=False,
            num_workers=nw,
            env_reward_overrides={"num_maps": 1},
        )
        ev = Evaluator(ecfg, ego_fac, traffic_fac)
        summary = ev.run(permuted_ids)
        return ev, summary

    for ego_type, ego_extra in (
        ("idm", {}),
        ("constant_velocity", {}),
        ("pdm", {"horizon": 8, "velocity_fractions": (0.5, 1.0), "lateral_offsets": (-0.5, 0.0, 0.5)}),
    ):
        cfg_dict = {
            "eval": {"episode_length": 20},
            "planner": {"type": ego_type, ego_type: ego_extra},
            "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}},
        }
        ego_factory = functools.partial(create_ego_planner, cfg_dict)
        traffic_factory = functools.partial(create_traffic_controller, cfg_dict)

        ev1, sum1 = _run_eval(1, "w1", ego_type, ego_factory, traffic_factory)
        ev3, sum3 = _run_eval(3, "w3", ego_type, ego_factory, traffic_factory)
        ev_auto, sum_auto = _run_eval("auto", "wauto", ego_type, ego_factory, traffic_factory)
        assert ev1.resolved_num_workers == 1
        assert ev3.resolved_num_workers == 3
        assert 1 <= ev_auto.resolved_num_workers <= len(permuted_ids)
        for ev_cmp, sum_cmp in ((ev3, sum3), (ev_auto, sum_auto)):
            assert len(ev1.all_metrics) == len(ev_cmp.all_metrics) == len(permuted_ids)
            assert [m.map_id for m in ev1.all_metrics] == [m.map_id for m in ev_cmp.all_metrics] == permuted_ids

            for m1, m2 in zip(ev1.all_metrics, ev_cmp.all_metrics):
                assert m1.total_reward == m2.total_reward
                assert m1.num_steps == m2.num_steps
                assert m1.goal_reached == m2.goal_reached
                assert m1.collision_rate == m2.collision_rate
                assert m1.at_fault_collision_rate == m2.at_fault_collision_rate
                assert m1.offroad_rate == m2.offroad_rate
                assert m1.final_goal_distance == m2.final_goal_distance
                assert m1.mean_speed_mps == m2.mean_speed_mps
                assert m1.score_comfort == m2.score_comfort
                assert m1.score_l_align == m2.score_l_align
                assert m1.score_l_center == m2.score_l_center
                assert m1.reward_components == m2.reward_components
                assert m1.reward_components_raw == m2.reward_components_raw

            assert sum1["reward"] == sum_cmp["reward"]
            assert sum1["goal_distance"] == sum_cmp["goal_distance"]
            assert sum1["goal_reached_count"] == sum_cmp["goal_reached_count"]
            assert sum1["collision_rate"] == sum_cmp["collision_rate"]
            assert sum1["offroad_rate"] == sum_cmp["offroad_rate"]

    # Subprocess check: multi-worker Evaluator leaks 0 /dev/shm/sem.mp-* semaphores & 0 warnings
    probe = tmp_path / "eval_mp_probe.py"
    probe.write_text(
        "import functools, os\n"
        "from pufferlib.evaluation import Evaluator, EvaluatorConfig\n"
        "from pufferlib.planning.registry import create_ego_planner, create_traffic_controller\n"
        "if __name__ == '__main__':\n"
        "    cfg = {'eval': {'episode_length': 12}, 'planner': {'type': 'idm', 'idm': {}}, 'traffic': {'type': 'idm', 'idm': {}}}\n"
        f"    ecfg = EvaluatorConfig(split='testing', episode_length=12, output_dir={str(tmp_path / 'sub_out')!r}, num_workers=3, env_reward_overrides={{'num_maps': 1}})\n"
        "    ev = Evaluator(ecfg, functools.partial(create_ego_planner, cfg), functools.partial(create_traffic_controller, cfg))\n"
        "    ev.run([0, 1, 2, 3])\n"
        "    assert ev.resolved_num_workers == 3\n"
        "    assert len(ev.all_metrics) == 4\n"
    )
    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    res = subprocess.run(
        [sys.executable, str(probe)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "DRIVE_BINARIES_DATA_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert res.returncode == 0, f"Evaluator MP probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "leaked semaphore" not in res.stderr
    assert "resource_tracker" not in res.stderr
    assert after_sems - before_sems == set(), f"Leaked semaphores: {after_sems - before_sems}"


# ---------------------------------------------------------------------------
# 4. WOSAC unique_map_id-grouped sharding 0.0 invariance & zero semaphore leaks
# ---------------------------------------------------------------------------


def _build_synthetic_wosac_dataset(num_scenarios: int = 8, num_rollouts: int = 32, num_steps: int = 25):
    """Create multi-scenario WOSAC arrays with varying agent counts, obstacles (id=-1), and road edges."""
    rng = np.random.default_rng(2026)
    xs, ys, zs, hs, valids, ids, sids, is_vehs = [], [], [], [], [], [], [], []
    lengths, widths = [], []
    re_x_list, re_y_list, re_len_list, re_sid_list = [], [], [], []

    for s_idx in range(num_scenarios):
        sid = 100 + s_idx * 7  # non-contiguous unique_map_id values
        n_eval = 2 + (s_idx % 3)
        n_bg = 1 + (s_idx % 2)  # non-evaluated obstacle agents (id = -1)
        n_ag = n_eval + n_bg
        t_ax = np.arange(num_steps, dtype=np.float32) * 0.5
        base_x = np.arange(n_ag, dtype=np.float32)[:, None, None] * 8.0 + t_ax[None, None, :]
        base_y = (np.arange(n_ag, dtype=np.float32) * 2.8)[:, None, None] + np.zeros((1, 1, num_steps), dtype=np.float32)
        xs.append(base_x)
        ys.append(base_y)
        zs.append(np.zeros_like(base_x))
        hs.append(np.full_like(base_x, 0.05 * s_idx))
        v = np.ones((n_ag, 1, num_steps), dtype=bool)
        v[0, 0, -2:] = False
        valids.append(v)
        ag_ids = np.array([sid * 10 + i for i in range(n_eval)] + [-1] * n_bg, dtype=np.int32)[:, None]
        ids.append(ag_ids)
        sids.append(np.full((n_ag, 1), sid, dtype=np.int32))
        is_vehs.append(np.array([1 if i != 1 else 0 for i in range(n_ag)], dtype=np.int32)[:, None])
        lengths.append(np.full(n_ag, 4.5, dtype=np.float32))
        widths.append(np.full(n_ag, 2.0, dtype=np.float32))

        # Two road-edge polylines per scenario
        p1_x = np.linspace(-5.0, 50.0, 12, dtype=np.float32)
        p1_y = np.full(12, -3.5, dtype=np.float32)
        p2_x = np.linspace(-5.0, 50.0, 10, dtype=np.float32)
        p2_y = np.full(10, 12.0, dtype=np.float32)
        re_x_list.extend([p1_x, p2_x])
        re_y_list.extend([p1_y, p2_y])
        re_len_list.extend([12, 10])
        re_sid_list.extend([sid, sid])

    gt = {
        "x": np.concatenate(xs, axis=0),
        "y": np.concatenate(ys, axis=0),
        "z": np.concatenate(zs, axis=0),
        "heading": np.concatenate(hs, axis=0),
        "valid": np.concatenate(valids, axis=0),
        "id": np.concatenate(ids, axis=0),
        "scenario_id": np.concatenate(sids, axis=0),
        "is_vehicle": np.concatenate(is_vehs, axis=0),
    }
    n_total = gt["x"].shape[0]
    noise_x = rng.normal(0.0, 0.25, size=(n_total, num_rollouts, num_steps)).astype(np.float32)
    noise_y = rng.normal(0.0, 0.20, size=(n_total, num_rollouts, num_steps)).astype(np.float32)
    noise_h = rng.normal(0.0, 0.03, size=(n_total, num_rollouts, num_steps)).astype(np.float32)
    sim = {
        "x": np.repeat(gt["x"], num_rollouts, axis=1) + noise_x,
        "y": np.repeat(gt["y"], num_rollouts, axis=1) + noise_y,
        "z": np.zeros((n_total, num_rollouts, num_steps), dtype=np.float32),
        "heading": np.repeat(gt["heading"], num_rollouts, axis=1) + noise_h,
        "id": np.broadcast_to(gt["id"][:, :, None], (n_total, num_rollouts, num_steps)).copy(),
    }
    agent_state = {"length": np.concatenate(lengths), "width": np.concatenate(widths)}
    road_edges = {
        "x": np.concatenate(re_x_list),
        "y": np.concatenate(re_y_list),
        "lengths": np.array(re_len_list, dtype=np.int64),
        "scenario_id": np.array(re_sid_list, dtype=np.int32),
    }
    return gt, sim, agent_state, road_edges


def test_wosac_unique_map_id_sharding_zero_diff_and_zero_sem_leaks(tmp_path: Path):
    """Verify WOSAC unique_map_id-grouped sharding has 0.0 diff vs num_workers=1 and 0 semaphore leaks."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator, shard_wosac_inputs_by_scenario

    gt, sim, agent_state, road_edges = _build_synthetic_wosac_dataset(num_scenarios=8, num_rollouts=32, num_steps=25)

    # 1. Verify shard grouping invariant: no scenario_id ever split across shards, obstacles preserved
    shards = shard_wosac_inputs_by_scenario(gt, sim, agent_state, road_edges, num_shards=4)
    assert len(shards) == 4
    seen_sids: set[int] = set()
    total_agents_sharded = 0
    total_bg_sharded = 0
    for s_gt, _s_sim, _s_st, s_re in shards:
        shard_sids = set(int(x) for x in np.unique(s_gt["scenario_id"]))
        assert shard_sids.isdisjoint(seen_sids), "A unique_map_id/scenario_id was split across shards!"
        seen_sids.update(shard_sids)
        assert set(int(x) for x in np.unique(s_re["scenario_id"])).issubset(shard_sids)
        total_agents_sharded += s_gt["x"].shape[0]
        total_bg_sharded += int(np.sum(s_gt["id"][:, 0] < 0))
    assert seen_sids == set(int(x) for x in np.unique(gt["scenario_id"]))
    assert total_agents_sharded == gt["x"].shape[0]
    assert total_bg_sharded == int(np.sum(gt["id"][:, 0] < 0))

    # 2. Duplicate scenario_id=0 across all maps must stay together in 1 shard
    gt_dup = dict(gt, scenario_id=np.zeros_like(gt["scenario_id"]))
    re_dup = dict(road_edges, scenario_id=np.zeros_like(road_edges["scenario_id"]))
    shards_dup = shard_wosac_inputs_by_scenario(gt_dup, sim, agent_state, re_dup, num_shards=4)
    assert len(shards_dup) == 1

    # 3. Auto device selection resolves to CPU for WOSAC metrics; manual override wins
    ev_auto = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": 32, "num_workers": "auto"}, "train": {"device": "auto"}})
    assert ev_auto.device == "cpu"
    ev_manual_cuda = WOSACEvaluator({"eval": {"wosac_init_steps": 0}, "train": {"device": "cuda"}})
    assert ev_manual_cuda.device == "cuda"

    # 4. Exact 0.0 diff: num_workers=1 vs num_workers=2 vs num_workers=4 (both DataFrame and aggregate dict)
    ev1 = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": 32, "num_workers": 1}, "train": {"device": "cpu"}})
    df1 = ev1.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=False)
    agg1 = ev1.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=True)
    assert ev1.resolved_num_workers == 1

    for nw in (2, 4, "auto"):
        ev_n = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": 32, "num_workers": nw}, "train": {"device": "cpu"}})
        df_n = ev_n.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=False)
        agg_n = ev_n.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=True)
        if nw == "auto":
            assert 1 <= ev_n.resolved_num_workers <= 8
        else:
            assert ev_n.resolved_num_workers == nw
        assert list(df_n.index) == list(df1.index)
        assert list(df_n.columns) == list(df1.columns)
        pd.testing.assert_frame_equal(df_n, df1, check_exact=True)
        assert agg_n.keys() == agg1.keys()
        for k in agg1:
            assert agg_n[k] == agg1[k], f"Metric {k} differed for num_workers={nw}: {agg_n[k]} != {agg1[k]}"

    # 5. Subprocess check: WOSAC sharded pool leaks 0 /dev/shm/sem.mp-* semaphores & 0 warnings
    probe = tmp_path / "wosac_mp_probe.py"
    probe.write_text(
        "import numpy as np\n"
        "from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator\n"
        "from tests.test_hardware_adaptive import _build_synthetic_wosac_dataset\n"
        "if __name__ == '__main__':\n"
        "    gt, sim, st, re = _build_synthetic_wosac_dataset(num_scenarios=6, num_rollouts=8, num_steps=16)\n"
        "    ev = WOSACEvaluator({'eval': {'wosac_init_steps': 0, 'wosac_num_rollouts': 8, 'num_workers': 3}, 'train': {'device': 'auto'}})\n"
        "    agg = ev.compute_metrics(gt, sim, st, re, aggregate_results=True)\n"
        "    assert ev.device == 'cpu'\n"
        "    assert ev.resolved_num_workers == 3\n"
        "    assert np.isfinite(agg['realism_meta_score'])\n"
    )
    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, str(probe)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert res.returncode == 0, f"WOSAC MP probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "leaked semaphore" not in res.stderr
    assert "resource_tracker" not in res.stderr
    assert after_sems - before_sems == set(), f"Leaked semaphores: {after_sems - before_sems}"


def test_wosac_is_vehicle_1d_and_2d_interleaved_sharding_invariance():
    """Verify B1: both 1D (N,) and 2D (N, 1) is_vehicle preserve 0.0 shard invariance with finite TTC."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator, shard_wosac_inputs_by_scenario

    gt, sim, agent_state, road_edges = _build_synthetic_wosac_dataset(num_scenarios=6, num_rollouts=16, num_steps=20)
    assert gt["is_vehicle"].ndim == 2 and gt["is_vehicle"].shape == (gt["x"].shape[0], 1)

    # Set odd scenarios' first evaluated agent to non-vehicle (is_vehicle=0) while keeping later agents as vehicles
    sids_flat = gt["scenario_id"].reshape(-1)
    eval_mask = gt["id"][:, 0] >= 0
    unique_sids = list(np.unique(sids_flat[eval_mask]))
    for idx, sid in enumerate(unique_sids):
        ag_rows = np.flatnonzero((sids_flat == sid) & eval_mask)
        assert ag_rows.size >= 2
        if idx % 2 == 1:
            gt["is_vehicle"][ag_rows[0], 0] = 0
            gt["is_vehicle"][ag_rows[1:], 0] = 1
        else:
            gt["is_vehicle"][ag_rows[0], 0] = 1
            gt["is_vehicle"][ag_rows[1], 0] = 0

    # Deterministically interleave agents across scenarios so rows are non-contiguous
    rng = np.random.default_rng(777)
    perm = rng.permutation(gt["x"].shape[0])
    gt_2d = {k: np.ascontiguousarray(v[perm]) for k, v in gt.items()}
    sim_p = {k: np.ascontiguousarray(v[perm]) for k, v in sim.items()}
    st_p = {k: np.ascontiguousarray(v[perm]) for k, v in agent_state.items()}
    gt_1d = dict(gt_2d, is_vehicle=gt_2d["is_vehicle"].reshape(-1).copy())

    # Confirm the adversarial condition: at least one shard starts with an evaluated agent whose is_vehicle == 0
    shards = shard_wosac_inputs_by_scenario(gt_1d, sim_p, st_p, road_edges, num_shards=2)
    assert len(shards) == 2
    first_eval_is_veh = [
        int(s_gt["is_vehicle"][s_gt["id"][:, 0] >= 0].reshape(-1)[0]) for s_gt, *_ in shards
    ]
    assert 0 in first_eval_is_veh, f"Expected a shard starting with is_vehicle=0, got {first_eval_is_veh}"

    ev1 = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": 16, "num_workers": 1}, "train": {"device": "cpu"}})
    ev2 = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": 16, "num_workers": 2}, "train": {"device": "cpu"}})

    df1_2d = ev1.compute_metrics(gt_2d, sim_p, st_p, road_edges, aggregate_results=False)
    df2_2d = ev2.compute_metrics(gt_2d, sim_p, st_p, road_edges, aggregate_results=False)
    df1_1d = ev1.compute_metrics(gt_1d, sim_p, st_p, road_edges, aggregate_results=False)
    df2_1d = ev2.compute_metrics(gt_1d, sim_p, st_p, road_edges, aggregate_results=False)

    assert ev2.resolved_num_workers == 2
    for label, df in (("2d_w1", df1_2d), ("2d_w2", df2_2d), ("1d_w1", df1_1d), ("1d_w2", df2_1d)):
        assert np.all(np.isfinite(df["likelihood_time_to_collision"].to_numpy())), f"Non-finite TTC in {label}"
        assert np.all(np.isfinite(df["realism_meta_score"].to_numpy())), f"Non-finite realism_meta_score in {label}"

    pd.testing.assert_frame_equal(df2_2d, df1_2d, check_exact=True)
    pd.testing.assert_frame_equal(df2_1d, df1_1d, check_exact=True)
    pd.testing.assert_frame_equal(df1_1d, df1_2d, check_exact=True)

    agg1_2d = ev1.compute_metrics(gt_2d, sim_p, st_p, road_edges, aggregate_results=True)
    agg2_2d = ev2.compute_metrics(gt_2d, sim_p, st_p, road_edges, aggregate_results=True)
    agg1_1d = ev1.compute_metrics(gt_1d, sim_p, st_p, road_edges, aggregate_results=True)
    agg2_1d = ev2.compute_metrics(gt_1d, sim_p, st_p, road_edges, aggregate_results=True)
    assert agg2_2d == agg1_2d
    assert agg2_1d == agg1_1d
    assert agg1_1d == agg1_2d


def test_evaluate_open_loop_resolves_batch_size_once(monkeypatch, tmp_path: Path):
    """Verify M4: _evaluate_open_loop resolves batch_size once before the rollout loop."""
    import torch

    import pufferlib.hardware as hw_mod
    import pufferlib.prediction.dataset as ds_mod
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop

    num_maps = 2
    agents_per_map = 2
    total_agents = num_maps * agents_per_map
    sim_steps = 20

    class _DummyEnv:
        num_envs = num_maps
        num_agents = total_agents
        agent_offsets = [0, 2, 4]
        data_root = str(tmp_path)
        split = "validation"
        map_ids = [0, 1]

        def reset(self):
            return np.zeros((total_agents, 1), dtype=np.float32), {}

        def get_ground_truth_trajectories(self):
            t_ax = np.arange(sim_steps, dtype=np.float32)
            x = np.broadcast_to(t_ax[None, None, :], (total_agents, 1, sim_steps)).copy()
            y = np.arange(total_agents, dtype=np.float32)[:, None, None] * np.ones((1, 1, sim_steps), dtype=np.float32)
            return {
                "x": x,
                "y": y,
                "z": np.zeros_like(x),
                "heading": np.zeros_like(x),
                "valid": np.ones((total_agents, 1, sim_steps), dtype=np.int32),
                "id": np.arange(total_agents, dtype=np.int32)[:, None],
                "scenario_id": np.array([[0], [0], [1], [1]], dtype=np.int32),
                "is_vehicle": np.ones((total_agents, 1), dtype=np.int32),
            }

        def get_global_agent_state(self):
            return {"length": np.full(total_agents, 4.5, dtype=np.float32), "width": np.full(total_agents, 2.0, dtype=np.float32)}

        def get_road_edge_polylines(self):
            return {
                "x": np.zeros(0, dtype=np.float32),
                "y": np.zeros(0, dtype=np.float32),
                "lengths": np.zeros(0, dtype=np.int64),
                "scenario_id": np.zeros(0, dtype=np.int32),
            }

    class _DummyGraph(dict):
        def to(self, _dev):
            return self

    class _DummyDataset:
        def __init__(self, **_kw):
            self._items = [
                _DummyGraph(
                    agent={
                        "num_nodes": agents_per_map,
                        "position": torch.zeros((agents_per_map, sim_steps, 2), dtype=torch.float32),
                    }
                )
                for _ in range(num_maps)
            ]

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

    class _DummySmartModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def inference(self, batch_data, greedy=False, temperature=1.0):
            n = int(batch_data["agent"]["num_nodes"])
            return {
                "pred_traj": torch.zeros((n, 80, 2), dtype=torch.float32),
                "pred_head": torch.zeros((n, 80), dtype=torch.float32),
            }

    def _fake_read_binary_scenario(_path):
        return {
            "sdc_track_index": 0,
            "objects": [{"type": 1, "traj_x": np.zeros(sim_steps, dtype=np.float32), "traj_y": np.zeros(sim_steps, dtype=np.float32)}],
        }

    calls: list[tuple] = []
    real_resolve_batch_size = hw_mod.resolve_batch_size

    def _spy_resolve_batch_size(*args, **kwargs):
        calls.append((args, kwargs))
        assert real_resolve_batch_size(*args, **kwargs) >= 1
        return 1

    monkeypatch.setattr(ds_mod, "WaymoBinaryDataset", _DummyDataset)
    monkeypatch.setattr(ds_mod, "read_binary_scenario", _fake_read_binary_scenario)
    monkeypatch.setattr(hw_mod, "resolve_batch_size", _spy_resolve_batch_size)

    _gt, sim, _valid, _st, _re = _evaluate_open_loop(
        _DummyEnv(),
        "smart",
        {"batch_size": "auto", "greedy": False, "temperature": 1.0},
        None,
        num_rollouts=4,
        sim_steps=sim_steps,
        episode_length=sim_steps,
        smart_model=_DummySmartModel(),
        smart_codebooks=None,
    )
    assert sim["x"].shape == (total_agents, 4, sim_steps)
    assert len(calls) == 1, f"Expected resolve_batch_size once before rollout loop, got {len(calls)} calls"


# ---------------------------------------------------------------------------
# 5. PPO chunked batch_size invariance & vector.make auto resolution
# ---------------------------------------------------------------------------


def test_ppo_chunked_batch_size_bit_exact_and_batch_smart_override(tmp_path: Path):
    """Verify PPO rollout chunking (batch_size=1 vs 2 vs 64) is bit-exact and BatchSMARTController honors overrides."""
    import torch

    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.models import LSTMWrapper
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_batch
    from pufferlib.ocean.drive.drive import Drive
    from pufferlib.ocean.torch import Drive as DrivePolicy
    from pufferlib.planning.policy import _make_drive_space_proxy
    from pufferlib.planning.smart import BatchSMARTController

    split_dir = tmp_path / "validation"
    split_dir.mkdir(parents=True)
    for mid in range(2):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=30)

    env = Drive(
        num_agents=10,
        num_maps=2,
        use_all_maps=True,
        data_root=str(tmp_path),
        split="validation",
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_wosac",
        goal_behavior=2,
        episode_length=30,
        init_steps=5,
    )
    try:
        assert env.num_agents >= 4
        torch.manual_seed(99)
        proxy = _make_drive_space_proxy(env, action_type="discrete")
        policy = LSTMWrapper(proxy, DrivePolicy(proxy, input_size=64, hidden_size=256), 256, 256).eval()
        ckpt = tmp_path / "ppo_chunk_test.pt"
        torch.save({"model_state_dict": policy.state_dict()}, ckpt)

        ac = ActionConfig()
        results = {}
        for bs in (1, 2, 64, "auto"):
            torch.manual_seed(1234)
            _, sim, valid, _, _ = _evaluate_batch(
                env,
                "ppo",
                {"weights_path": str(ckpt), "device": "auto", "batch_size": bs, "temperature": 0.9},
                ac,
                num_rollouts=2,
                sim_steps=6,
                episode_length=30,
            )
            results[bs] = (sim, valid)

        ref_sim, ref_valid = results[64]
        for bs in (1, 2, "auto"):
            sim_b, valid_b = results[bs]
            assert np.array_equal(sim_b["x"], ref_sim["x"]), f"batch_size={bs} x mismatch"
            assert np.array_equal(sim_b["y"], ref_sim["y"]), f"batch_size={bs} y mismatch"
            assert np.array_equal(sim_b["heading"], ref_sim["heading"]), f"batch_size={bs} heading mismatch"
            assert np.array_equal(valid_b, ref_valid), f"batch_size={bs} valid mismatch"

        # BatchSMARTController manual override vs auto on CPU
        ctrl_manual = BatchSMARTController([], None, torch.device("cpu"), inference_chunk_size=17)
        assert ctrl_manual.inference_chunk_size == 17
        ctrl_auto = BatchSMARTController([], None, torch.device("cpu"), inference_chunk_size="auto")
        assert 1 <= ctrl_auto.inference_chunk_size <= 16
    finally:
        env.close()


def _assert_omp_one_ego_factory(env, action_config, other_planner, ego_idx):
    """Picklable ego planner factory verifying OMP_NUM_THREADS=1 inside spawned workers."""
    from pufferlib.planning.idm import IDMPlanner

    assert os.environ.get("OMP_NUM_THREADS") == "1", f"Expected OMP_NUM_THREADS=1, got {os.environ.get('OMP_NUM_THREADS')!r}"
    ac_lb, ac_ub = action_config.bounds
    return IDMPlanner(env=env, agent_indices=[ego_idx], horizon=1, action_lb=ac_lb, action_ub=ac_ub)


def _assert_omp_one_other_factory(env, action_config, ego_idx):
    """Picklable traffic planner factory verifying OMP_NUM_THREADS=1 inside spawned workers."""
    from pufferlib.planning.idm import IDMPlanner

    assert os.environ.get("OMP_NUM_THREADS") == "1"
    ac_lb, ac_ub = action_config.bounds
    return IDMPlanner(
        env=env,
        agent_indices=[i for i in range(env.num_agents) if i != ego_idx],
        horizon=1,
        action_lb=ac_lb,
        action_ub=ac_ub,
    )


def test_evaluator_workers_pin_omp_one_and_restore_parent_env(tmp_path: Path, monkeypatch):
    """Verify spawned Evaluator workers run with OMP_NUM_THREADS=1 while parent env is preserved."""
    from pufferlib.evaluation import Evaluator, EvaluatorConfig

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=15)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "7")

    ecfg = EvaluatorConfig(
        split="testing",
        episode_length=12,
        output_dir=str(tmp_path / "omp_check"),
        num_workers=2,
        env_reward_overrides={"num_maps": 1},
    )
    ev = Evaluator(ecfg, _assert_omp_one_ego_factory, _assert_omp_one_other_factory)
    ev.run([0, 1, 2, 3])
    assert ev.resolved_num_workers == 2
    assert len(ev.all_metrics) == 4
    assert os.environ.get("OMP_NUM_THREADS") == "7"


def test_evaluator_unpicklable_factory_falls_back_to_serial(tmp_path: Path, monkeypatch):
    """Verify Evaluator gracefully falls back to num_workers=1 when given unpicklable lambda factories."""
    from pufferlib.evaluation import Evaluator, EvaluatorConfig
    from pufferlib.planning.idm import IDMPlanner

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(2):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=15)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    lb = np.array([-1.0, -1.0], dtype=np.float32)
    ub = np.array([1.0, 1.0], dtype=np.float32)
    ecfg = EvaluatorConfig(
        split="testing",
        episode_length=12,
        output_dir=str(tmp_path / "lambda_fallback"),
        num_workers="auto",
        env_reward_overrides={"num_maps": 1},
    )
    ev = Evaluator(
        ecfg,
        ego_planner_factory=lambda env, _ac, _other, ego_i: IDMPlanner(
            env=env, agent_indices=[ego_i], horizon=1, action_lb=lb, action_ub=ub
        ),
        other_planner_factory=lambda env, _ac, ego_i: IDMPlanner(
            env=env,
            agent_indices=[i for i in range(env.num_agents) if i != ego_i],
            horizon=1,
            action_lb=lb,
            action_ub=ub,
        ),
    )
    ev.run([0, 1])
    assert ev.resolved_num_workers == 1
    assert len(ev.all_metrics) == 2


def test_vector_make_auto_workers_and_batch_size_divisible(tmp_path: Path):
    """Verify pufferlib.vector.make handles num_envs/num_workers/batch_size='auto' with 0 leaked semaphores."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    _write_synthetic_drive_map(split_dir / "map_000000.bin", unique_map_id=0, t_len=20)

    probe = tmp_path / "vec_auto_probe.py"
    probe.write_text(
        "import numpy as np\n"
        "import pufferlib.vector\n"
        "from pufferlib.ocean.drive.drive import Drive\n"
        "\n"
        "def _make_env(**kw):\n"
        f"    return Drive(data_root={str(tmp_path)!r}, split='testing', num_maps=1, num_agents=1, "
        "use_all_maps=True, action_type='continuous', episode_length=20, **kw)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    for n_envs in (4, 6):\n"
        "        with pufferlib.vector.make(\n"
        "            _make_env,\n"
        "            backend=pufferlib.vector.Multiprocessing,\n"
        "            num_envs=n_envs,\n"
        "            num_workers='auto',\n"
        "            batch_size='auto',\n"
        "        ) as vec:\n"
        "            assert vec.num_workers >= 1\n"
        "            assert n_envs % vec.num_workers == 0\n"
        "            vec.reset(seed=0)\n"
        "            vec.step(np.zeros((vec.agents_per_batch, 2), dtype=np.float32))\n"
    )
    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    res = subprocess.run(
        [sys.executable, str(probe)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert res.returncode == 0, f"vec_auto_probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "leaked semaphore" not in res.stderr
    assert "resource_tracker" not in res.stderr
    assert after_sems - before_sems == set(), f"Leaked semaphores: {after_sems - before_sems}"


def test_apply_omp_num_threads_precedence_and_torch_wiring(monkeypatch):
    """Verify apply_omp_num_threads populates unset keys and NEVER overrides explicit OMP_NUM_THREADS."""
    import torch

    # 1. Dict-scoped check: unset keys populated; explicit keys preserved verbatim
    env_empty: dict[str, str] = {}
    applied = apply_omp_num_threads(6, env=env_empty)
    assert env_empty["OMP_NUM_THREADS"] == "6"
    assert env_empty["OPENBLAS_NUM_THREADS"] == "6"
    assert env_empty["MKL_NUM_THREADS"] == "6"
    assert applied == env_empty

    env_manual = {"OMP_NUM_THREADS": "5", "MKL_NUM_THREADS": "3"}
    applied2 = apply_omp_num_threads(1, env=env_manual)
    assert env_manual["OMP_NUM_THREADS"] == "5"
    assert env_manual["MKL_NUM_THREADS"] == "3"
    assert env_manual["OPENBLAS_NUM_THREADS"] == "1"
    assert "OMP_NUM_THREADS" not in applied2
    assert "MKL_NUM_THREADS" not in applied2

    # 2. Live os.environ + torch.set_num_threads behavior
    prev_threads = torch.get_num_threads()
    try:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            monkeypatch.delenv(k, raising=False)
        apply_omp_num_threads(1)
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert torch.get_num_threads() == 1

        # Explicit OMP_NUM_THREADS env var must NOT be overwritten and must NOT overwrite torch threads
        torch.set_num_threads(2)
        monkeypatch.setenv("OMP_NUM_THREADS", "9")
        apply_omp_num_threads(1)
        assert os.environ["OMP_NUM_THREADS"] == "9"
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(prev_threads)


def test_batch_smart_controller_cuda_oom_chunk_halving(monkeypatch):
    """Verify BatchSMARTController halves chunk_size on CUDA OutOfMemoryError and recovers cleanly."""
    import torch

    from pufferlib.planning.smart import BatchSMARTController

    class _DummyData(dict):
        def to(self, _dev):
            return self

    class _DummyPlanner:
        def __init__(self, idx: int):
            self.idx = idx
            self.config = type("_Cfg", (), {"repredict_interval": 5})()
            self.injected = None

        def prepare_step(self, _step, prefetched_state=None):
            return True

        def _build_hetero_data(self):
            return _DummyData(agent={"num_nodes": 1})

        def inject_predictions(self, traj, head, step):
            self.injected = (traj, head, step)

        def _positions_to_actions(self, agent_indices, _step, _pos, _h, _spd):
            return np.zeros((len(agent_indices), 2), dtype=np.float32)

    class _DummyBatch:
        @staticmethod
        def from_data_list(chunk):
            return _DummyData(agent={"num_nodes": len(chunk)})

    seen_sizes: list[int] = []

    class _FlakyModel:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            n = int(batch_data["agent"]["num_nodes"])
            seen_sizes.append(n)
            if n > 4:
                raise torch.OutOfMemoryError("simulated CUDA OOM")
            return {
                "pred_traj": torch.full((n, 5, 2), float(n), dtype=torch.float32),
                "pred_head": torch.zeros((n, 5), dtype=torch.float32),
            }

    class _DummyEnv:
        num_agents = 16
        agent_offsets = list(range(17))
        c_envs = None

    import pufferlib.ocean.drive.binding as drive_binding
    import pufferlib.planning.smart as smart_mod

    monkeypatch.setattr(smart_mod, "Batch", _DummyBatch)
    monkeypatch.setattr(drive_binding, "vec_get_global_agent_state", lambda *args: None)

    planners = [_DummyPlanner(i) for i in range(16)]
    ctrl = BatchSMARTController(planners, _FlakyModel(), torch.device("cuda:0"), inference_chunk_size=16)
    assert ctrl.inference_chunk_size == 16

    actions = ctrl.step(0, _DummyEnv(), obs=None)
    assert actions.shape == (16, 2)
    # 16 OOM -> 8 OOM -> 4 succeeds for all 4 chunks of 4!
    assert seen_sizes == [16, 8, 4, 4, 4, 4]
    assert ctrl.inference_chunk_size == 4
    assert all(p.injected is not None for p in planners)

    # At chunk_size=1, OOM must propagate rather than looping
    class _AlwaysOOM:
        def inference(self, *_args, **_kwargs):
            raise torch.OutOfMemoryError("fatal OOM")

    ctrl_fatal = BatchSMARTController([_DummyPlanner(0)], _AlwaysOOM(), torch.device("cuda:0"), inference_chunk_size=1)
    with pytest.raises(torch.OutOfMemoryError):
        ctrl_fatal.step(0, type("_E1", (), {"num_agents": 1, "agent_offsets": [0, 1], "c_envs": None})(), obs=None)


def test_batch_smart_controller_oom_uses_actual_chunk_and_stages_outputs(monkeypatch):
    """Verify BatchSMARTController halves from len(chunk) (zero redundant OOM retries) and stages outputs atomically."""
    import torch

    import pufferlib.ocean.drive.binding as drive_binding
    import pufferlib.planning.smart as smart_mod
    from pufferlib.planning.smart import BatchSMARTController

    class _DummyData(dict):
        def to(self, _dev):
            return self

    class _DummyPlanner:
        def __init__(self, idx: int):
            self.idx = idx
            self.config = type("_Cfg", (), {"repredict_interval": 5})()
            self.injected = None

        def prepare_step(self, _step, prefetched_state=None):
            return True

        def _build_hetero_data(self):
            return _DummyData(agent={"num_nodes": 1})

        def inject_predictions(self, traj, head, step):
            self.injected = (traj, head, step)

        def _positions_to_actions(self, agent_indices, _step, _pos, _h, _spd):
            return np.zeros((len(agent_indices), 2), dtype=np.float32)

    class _DummyBatch:
        @staticmethod
        def from_data_list(chunk):
            return _DummyData(agent={"num_nodes": len(chunk)})

    monkeypatch.setattr(smart_mod, "Batch", _DummyBatch)
    monkeypatch.setattr(drive_binding, "vec_get_global_agent_state", lambda *args: None)

    # Case 1: N=4, inference_chunk_size=128, fails when n > 2 -> calls [4, 2, 2], NOT 6 redundant OOMs!
    seen_n4: list[int] = []

    class _ModelFailOver2:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            n = int(batch_data["agent"]["num_nodes"])
            seen_n4.append(n)
            if n > 2:
                raise torch.OutOfMemoryError("simulated OOM for n > 2")
            return {
                "pred_traj": torch.full((n, 5, 2), float(n), dtype=torch.float32),
                "pred_head": torch.zeros((n, 5), dtype=torch.float32),
            }

    planners4 = [_DummyPlanner(i) for i in range(4)]
    ctrl4 = BatchSMARTController(planners4, _ModelFailOver2(), torch.device("cuda:0"), inference_chunk_size=128)
    env4 = type("_E4", (), {"num_agents": 4, "agent_offsets": [0, 1, 2, 3, 4], "c_envs": None})()
    actions4 = ctrl4.step(0, env4, obs=None)
    assert actions4.shape == (4, 2)
    assert seen_n4 == [4, 2, 2]
    assert ctrl4.inference_chunk_size == 2
    assert all(p.injected is not None for p in planners4)

    # Case 2: N=1, inference_chunk_size=128, always OOMs -> 1 call then immediate raise, chunk_size NOT crushed to 1!
    seen_n1: list[int] = []

    class _ModelAlwaysOOM:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            seen_n1.append(int(batch_data["agent"]["num_nodes"]))
            raise torch.OutOfMemoryError("single-element OOM")

    ctrl1 = BatchSMARTController([_DummyPlanner(0)], _ModelAlwaysOOM(), torch.device("cuda:0"), inference_chunk_size=128)
    env1 = type("_E1", (), {"num_agents": 1, "agent_offsets": [0, 1], "c_envs": None})()
    with pytest.raises(torch.OutOfMemoryError):
        ctrl1.step(0, env1, obs=None)
    assert seen_n1 == [1]
    assert ctrl1.inference_chunk_size == 128

    # Case 3: Tail 1-element chunk OOM (N=5, chunk_size=4) -> 1 call on tail then immediate raise, chunk_size preserved!
    seen_tail: list[int] = []

    class _ModelTailOOM:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            n = int(batch_data["agent"]["num_nodes"])
            seen_tail.append(n)
            if n == 1:
                raise torch.OutOfMemoryError("tail 1-element OOM")
            return {
                "pred_traj": torch.zeros((n, 5, 2), dtype=torch.float32),
                "pred_head": torch.zeros((n, 5), dtype=torch.float32),
            }

    planners5 = [_DummyPlanner(i) for i in range(5)]
    ctrl5 = BatchSMARTController(planners5, _ModelTailOOM(), torch.device("cuda:0"), inference_chunk_size=4)
    env5 = type("_E5", (), {"num_agents": 5, "agent_offsets": [0, 1, 2, 3, 4, 5], "c_envs": None})()
    with pytest.raises(torch.OutOfMemoryError):
        ctrl5.step(0, env5, obs=None)
    assert seen_tail == [4, 1]
    assert ctrl5.inference_chunk_size == 4

    # Case 4: OOM during pred_head.cpu().numpy() on chunk=2 must NOT desync all_pred_traj vs all_pred_head on retry
    class _FailHeadOnce:
        def __init__(self, n: int):
            self._n = n

        def cpu(self):
            if self._n > 1:
                raise torch.OutOfMemoryError("OOM transferring pred_head")
            return torch.full((self._n, 5), 7.0, dtype=torch.float32)

    class _ModelHeadFailOn2:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            n = int(batch_data["agent"]["num_nodes"])
            return {
                "pred_traj": torch.full((n, 5, 2), 3.0, dtype=torch.float32),
                "pred_head": _FailHeadOnce(n),
            }

    planners2 = [_DummyPlanner(0), _DummyPlanner(1)]
    ctrl2 = BatchSMARTController(planners2, _ModelHeadFailOn2(), torch.device("cuda:0"), inference_chunk_size=16)
    env2 = type("_E2", (), {"num_agents": 2, "agent_offsets": [0, 1, 2], "c_envs": None})()
    ctrl2.step(0, env2, obs=None)
    assert ctrl2.inference_chunk_size == 1
    for p in planners2:
        assert p.injected is not None
        assert p.injected[0].shape == (1, 5, 2)
        assert p.injected[1].shape == (1, 5)


def test_eval_realism_open_loop_cuda_oom_chunk_halving(monkeypatch):
    """Verify eval_realism._evaluate_open_loop halves from actual len(chunk) and propagates immediately at len=1."""
    import torch

    import pufferlib.ocean.benchmark.eval_realism as realism_mod
    import pufferlib.prediction.dataset as ds_mod
    import pufferlib.prediction.smart.graph_data as gd_mod

    class _DummyData(dict):
        def to(self, _dev):
            return self

    class _DummyBatch:
        @staticmethod
        def from_data_list(chunk):
            return _DummyData(agent={"num_nodes": len(chunk)})

    class _FakeDataset:
        def __init__(self, *, max_files: int, **_kw):
            self._n = max_files

        def __len__(self):
            return self._n

        def __getitem__(self, idx):
            return _DummyData(
                agent={
                    "num_nodes": 1,
                    "position": torch.zeros((1, 11, 2), dtype=torch.float32),
                }
            )

    def _fake_read_binary_scenario(_path):
        return {
            "sdc_track_index": 0,
            "objects": [{"type": 1, "traj_x": [0.0] * 20, "traj_y": [0.0] * 20}],
        }

    def _make_dummy_env(n_maps: int, sim_steps: int = 16):
        class _DummyEnv:
            data_root = "/dev/null"
            split = "testing"
            num_envs = n_maps
            num_agents = n_maps
            agent_offsets = list(range(n_maps + 1))
            map_ids = list(range(n_maps))

            def reset(self):
                return None, {}

            def get_ground_truth_trajectories(self):
                return {
                    "x": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                    "y": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                    "z": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                    "heading": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                    "id": np.arange(n_maps, dtype=np.int32)[:, None],
                }

            def get_global_agent_state(self):
                return {}

            def get_road_edge_polylines(self):
                return []

        return _DummyEnv()

    monkeypatch.setattr(ds_mod, "WaymoBinaryDataset", _FakeDataset)
    monkeypatch.setattr(ds_mod, "read_binary_scenario", _fake_read_binary_scenario)
    monkeypatch.setattr(gd_mod, "Batch", _DummyBatch)

    fake_cuda_param = type("_FakeParam", (), {"device": torch.device("cuda", 0)})()

    # Case 1: N=4, batch_size=128, OOMs for n > 2, 2 rollouts -> [4, 2, 2] then [2, 2] (NOT 6 OOMs!)
    seen_open: list[int] = []

    class _FlakyOpenLoopModel:
        def parameters(self):
            return iter([fake_cuda_param])

        def inference(self, batch_data, greedy=False, temperature=1.0):
            n = int(batch_data["agent"]["num_nodes"])
            seen_open.append(n)
            if n > 2:
                raise torch.OutOfMemoryError("simulated open-loop CUDA OOM")
            return {
                "pred_traj": torch.full((n, 80, 2), 5.0, dtype=torch.float32),
                "pred_head": torch.full((n, 80), 0.25, dtype=torch.float32),
            }

    _, sim, _, _, _ = realism_mod._evaluate_open_loop(
        _make_dummy_env(4),
        "smart",
        {"batch_size": 128, "greedy": True, "temperature": 1.0},
        None,
        num_rollouts=2,
        sim_steps=16,
        episode_length=16,
        smart_model=_FlakyOpenLoopModel(),
        smart_codebooks=None,
    )
    assert seen_open == [4, 2, 2, 2, 2]
    assert np.allclose(sim["x"][:, :, 11:], 5.0)
    assert np.allclose(sim["heading"][:, :, 11:], 0.25)

    # Case 2: N=1, batch_size=128, always OOMs -> 1 call then immediate raise (NOT 8 OOMs!)
    seen_open_n1: list[int] = []

    class _AlwaysOOMOpenLoopModel:
        def parameters(self):
            return iter([fake_cuda_param])

        def inference(self, batch_data, greedy=False, temperature=1.0):
            seen_open_n1.append(int(batch_data["agent"]["num_nodes"]))
            raise torch.OutOfMemoryError("fatal 1-element open-loop OOM")

    with pytest.raises(torch.OutOfMemoryError):
        realism_mod._evaluate_open_loop(
            _make_dummy_env(1),
            "smart",
            {"batch_size": 128, "greedy": True, "temperature": 1.0},
            None,
            num_rollouts=1,
            sim_steps=16,
            episode_length=16,
            smart_model=_AlwaysOOMOpenLoopModel(),
            smart_codebooks=None,
        )
    assert seen_open_n1 == [1]


def test_eval_main_wires_eval_hw_plan_and_omp_num_threads(tmp_path: Path, monkeypatch):
    """Verify eval.py passes resolved eval_hw_plan.num_workers to EvaluatorConfig and applies omp_num_threads."""
    import pufferlib.hardware as hw_mod
    import pufferlib.ocean.benchmark.eval as eval_mod

    split_dir = tmp_path / "pufferinter"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=15)

    captured_cfg = {}
    captured_omp: list[int] = []

    class _SpyEvaluator:
        def __init__(self, cfg, _ego_f, _traffic_f):
            captured_cfg["num_workers"] = cfg.num_workers

        def run(self, map_ids):
            return {"maps": len(map_ids)}

    fake_profile = _make_profile(logical_cpus=144, physical_cores=72, ram_total_gib=512, ram_avail_gib=450)
    real_recommend = hw_mod.recommend_eval_config
    real_apply_omp = hw_mod.apply_omp_num_threads

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(eval_mod, "Evaluator", _SpyEvaluator)
    monkeypatch.setattr(eval_mod.logging, "FileHandler", lambda *_a, **_kw: eval_mod.logging.NullHandler())
    monkeypatch.setattr(
        hw_mod,
        "recommend_eval_config",
        lambda **kw: real_recommend(**kw, hw=fake_profile),
    )

    def _spy_apply_omp(n, **kw):
        captured_omp.append(int(n))
        return real_apply_omp(n, env={}, apply_torch=False)

    monkeypatch.setattr(hw_mod, "apply_omp_num_threads", _spy_apply_omp)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.py",
            "--planner.type",
            "idm",
            "--traffic.type",
            "idm",
            "--eval.split",
            "pufferinter",
            "--map-ids",
            "0-3",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    summary = eval_mod.main()
    assert summary == {"maps": 4}
    # eval.py MUST forward the resolved integer eval_hw_plan.num_workers (not raw "auto")
    assert captured_cfg["num_workers"] == 4
    assert captured_omp == [1]


def test_eval_main_agrees_with_evaluator_multiprocess_ram_cap_on_tight_ram(tmp_path: Path, monkeypatch):
    """Verify eval.py applies the 768 MiB/worker multiprocess RAM cap whenever C thread pool is disabled."""
    import pufferlib.hardware as hw_mod
    import pufferlib.ocean.benchmark.eval as eval_mod
    from pufferlib.evaluation import Evaluator, EvaluatorConfig, can_use_c_thread_pool
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "pufferinter"
    split_dir.mkdir(parents=True)
    for mid in range(12):
        _write_synthetic_drive_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=15)

    # Tight RAM host: 16 physical cores (CPU ceiling = 12), 3.0 GiB avail RAM (usable = 2.25 GiB):
    # - in_process=True (16 MiB/thread + 1 GiB base): RAM allows 80 threads -> CPU-limited to 12 workers
    # - in_process=False (768 MiB/worker = 0.75 GiB): RAM-limited to floor(2.25 / 0.75) = 3 workers!
    tight_ram_profile = _make_profile(logical_cpus=32, physical_cores=16, ram_total_gib=4.0, ram_avail_gib=3.0)
    real_recommend = hw_mod.recommend_eval_config
    real_apply_omp = hw_mod.apply_omp_num_threads

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(eval_mod.logging, "FileHandler", lambda *_a, **_kw: eval_mod.logging.NullHandler())
    monkeypatch.setattr(
        hw_mod,
        "apply_omp_num_threads",
        lambda n, **_kw: real_apply_omp(n, env={}, apply_torch=False),
    )

    def _run_eval_cli(extra_args: list[str], tag: str) -> tuple[int, bool | None]:
        captured: dict[str, object] = {}

        class _SpyEvaluator:
            def __init__(self, cfg, ego_f, traffic_f):
                # Also verify Evaluator._can_use_c_thread_pool() matches eval.py's in_process decision!
                real_ev = Evaluator(cfg, ego_f, traffic_f)
                captured["num_workers"] = cfg.num_workers
                captured["evaluator_can_c_threads"] = real_ev._can_use_c_thread_pool()

            def run(self, map_ids):
                return {"maps": len(map_ids)}

        def _spy_recommend(**kw):
            captured["in_process_arg"] = kw.get("in_process")
            return real_recommend(**kw, hw=tight_ram_profile)

        monkeypatch.setattr(eval_mod, "Evaluator", _SpyEvaluator)
        monkeypatch.setattr(hw_mod, "recommend_eval_config", _spy_recommend)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval.py",
                "--eval.split",
                "pufferinter",
                "--map-ids",
                "0-11",
                "--output-dir",
                str(tmp_path / f"out_{tag}"),
                *extra_args,
            ],
        )
        eval_mod.main()
        assert captured["in_process_arg"] == captured["evaluator_can_c_threads"]
        return int(captured["num_workers"]), captured["in_process_arg"]  # type: ignore[return-value]

    # 1. Baseline pure-C IDM vs IDM (goal_behavior=3, reward_conditioning=False) -> in-process threaded -> 12 workers
    w_base, inp_base = _run_eval_cli(["--planner.type", "idm", "--traffic.type", "idm"], "base")
    assert inp_base is True
    assert w_base == 12

    # 2. goal_behavior=5 disables C thread pool -> multiprocess 768 MiB/w cap -> 3 workers (NOT 12!)
    w_gb5, inp_gb5 = _run_eval_cli(
        ["--planner.type", "idm", "--traffic.type", "idm", "--eval.goal-behavior", "5"], "gb5"
    )
    assert inp_gb5 is False
    assert w_gb5 == 3

    # 3. Non-deterministic reward_conditioning disables C thread pool -> multiprocess 768 MiB/w cap -> 3 workers!
    w_rc, inp_rc = _run_eval_cli(
        ["--planner.type", "idm", "--traffic.type", "idm", "--eval.reward-conditioning", "True"], "rc"
    )
    assert inp_rc is False
    assert w_rc == 3

    # 4. PDM with unsupported proposal_other disables C thread pool -> multiprocess 768 MiB/w cap -> 3 workers!
    w_pdm, inp_pdm = _run_eval_cli(
        ["--planner.type", "pdm", "--planner.pdm.proposal-other", "smart", "--traffic.type", "idm"], "pdm_prop"
    )
    assert inp_pdm is False
    assert w_pdm == 3

    # 5. Direct helper parity check with Evaluator._can_use_c_thread_pool()
    for gb, rc, det, prop_other, want in (
        (3, False, False, "constant_velocity", True),
        (5, False, False, "constant_velocity", False),
        (3, True, False, "constant_velocity", False),
        (3, True, True, "constant_velocity", True),
        (3, False, False, "idm", True),
        (3, False, False, "smart", False),
    ):
        cfg_dict = {
            "planner": {"type": "pdm", "pdm": {"proposal_other": prop_other}},
            "traffic": {"type": "idm", "idm": {}},
            "eval": {"episode_length": 91},
        }
        ecfg = EvaluatorConfig(
            goal_behavior=gb,
            reward_conditioning=rc,
            creward_deterministic=det,
            episode_length=91,
        )
        ev = Evaluator(
            ecfg,
            functools.partial(create_ego_planner, cfg_dict),
            functools.partial(create_traffic_controller, cfg_dict),
        )
        helper_val = can_use_c_thread_pool(
            planner_type="pdm",
            traffic_type="idm",
            planner_cfg={"proposal_other": prop_other},
            goal_behavior=gb,
            reward_conditioning=rc,
            creward_deterministic=det,
            episode_length=91,
        )
        assert helper_val is want
        assert ev._can_use_c_thread_pool() is want


def test_wosac_c_ops_probe_handles_missing_extension_without_torch(monkeypatch):
    """Verify _has_wosac_cpu_ops / _has_wosac_batch_cpu_ops return False when _C is unavailable."""
    import pufferlib.hardware as hw_mod

    monkeypatch.setitem(sys.modules, "pufferlib._C", None)
    assert hw_mod._has_wosac_cpu_ops() is False
    assert hw_mod._has_wosac_batch_cpu_ops() is False
    gpu_prof = _make_profile(logical_cpus=8, physical_cores=8, ram_total_gib=32, ram_avail_gib=24, gpu_vram_gibs=((24, 23),))
    assert resolve_device("auto", workload="wosac_metrics", hw=gpu_prof) == "cuda"
