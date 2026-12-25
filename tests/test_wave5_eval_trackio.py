# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Wave 5 tests for opt-in local-only Trackio evaluation summary telemetry in behavior-benchX."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pufferlib.tracking import sync_trackio_dir


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "benchmark_behavior_benchx.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_bbx_w5_mod", BENCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_off_zero_trackio_import_and_cli_defaults(tmp_path: Path) -> None:
    """Default OFF imports zero trackio and preserves benchmark_behavior_benchx CLI behavior."""
    tree = ast.parse(BENCH_SCRIPT.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "trackio"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "trackio"

    script = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("bbx_bench_sub", {str(BENCH_SCRIPT)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.log_benchmark_summary_trackio({{"ppo_and_json2bin": {{"ppo_b8192_iter_ms": 10.0}}}}, enabled=False) is None
assert "trackio" not in sys.modules, "trackio imported when OFF!"
print("DEFAULT_OFF_OK")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=env)
    assert "DEFAULT_OFF_OK" in proc.stdout

    mod = _load_bench_module()
    parser = mod.build_arg_parser()
    ns_off = parser.parse_args([])
    assert ns_off.trackio is False
    assert ns_off.trackio_dir is None
    assert ns_off.trackio_project == "behavior-benchx-eval"
    assert ns_off.trackio_run_name is None

    ns_on = parser.parse_args(
        ["--trackio", "--trackio-dir", str(tmp_path / "tr"), "--trackio-project", "bbx-eval", "--trackio-run-name", "r0"]
    )
    assert ns_on.trackio is True
    assert ns_on.trackio_dir == str(tmp_path / "tr")
    assert ns_on.trackio_project == "bbx-eval"
    assert ns_on.trackio_run_name == "r0"


def test_real_trackio_sqlite_hardening_restore_and_remote_ban(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled ON writes hardened local SQLite DB via single batched log(step=0), restores env, and bans remote."""
    import trackio

    mod = _load_bench_module()
    stale_dir = (tmp_path / "stale_a").resolve()
    target_dir = (tmp_path / "isolated_b").resolve()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRACKIO_DIR", str(stale_dir))
    for var in ("TRACKIO_SPACE_ID", "TRACKIO_BUCKET_ID", "TRACKIO_SERVER_URL"):
        monkeypatch.delenv(var, raising=False)
    sync_trackio_dir(stale_dir)

    cached_mods = [
        importlib.import_module(m)
        for m in ("trackio", "trackio.utils", "trackio.sqlite_storage", "trackio.bucket_storage", "trackio.registry_bucket")
    ]
    for m in cached_mods:
        assert m.TRACKIO_DIR == stale_dir

    sample_res = {
        "python": "3.13.18",
        "torch": "2.16.0",
        "cuda": False,
        "ppo_and_json2bin": {
            "ppo_b8192_iter_ms": 14.5,
            "ppo_b8192_vram_mb": 0.0,
            "json2bin_town02_ms": 3.25,
            "rss_mb": 256.0,
        },
    }

    # Remote uploads rejected with ValueError
    for bad_kw in (
        {"space_id": "org/space"},
        {"bucket_id": "org/bucket"},
        {"dataset_id": "org/ds"},
        {"server_url": "https://remote.invalid"},
        {"webhook_url": "https://hooks.invalid/x"},
    ):
        with pytest.raises(ValueError, match="Remote Trackio"):
            mod.log_benchmark_summary_trackio(sample_res, enabled=True, trackio_dir=target_dir, **bad_kw)

    orig_init = trackio.init
    orig_log = trackio.log
    orig_finish = trackio.finish
    init_kwargs: list[dict] = []
    log_calls: list[tuple[dict, int | None]] = []
    finish_count = 0

    def _spy_init(**kwargs):
        init_kwargs.append(dict(kwargs))
        assert os.environ.get("TRACKIO_DIR") == str(target_dir)
        assert os.environ.get("TRACKIO_LOGBOOK_AUTONOTE") == "0"
        for m in cached_mods:
            assert m.TRACKIO_DIR == target_dir
        return orig_init(**kwargs)

    def _spy_log(payload, step=None):
        log_calls.append((dict(payload), step))
        return orig_log(payload, step=step)

    def _spy_finish():
        nonlocal finish_count
        finish_count += 1
        return orig_finish()

    with (
        patch.object(trackio, "init", side_effect=_spy_init),
        patch.object(trackio, "log", side_effect=_spy_log),
        patch.object(trackio, "finish", side_effect=_spy_finish),
        patch.object(mod, "bench_ppo_and_json2bin", return_value=sample_res["ppo_and_json2bin"]),
    ):
        mod.main(
            [
                "--trackio",
                "--trackio-dir",
                str(target_dir),
                "--trackio-project",
                "bbx-w5-eval",
                "--trackio-run-name",
                "bench-0",
            ]
        )

    assert len(init_kwargs) == 1
    assert init_kwargs[0]["auto_log_gpu"] is False
    assert init_kwargs[0]["auto_log_cpu"] is False
    assert init_kwargs[0]["embed"] is False
    assert len(log_calls) == 1 and log_calls[0][1] == 0
    assert log_calls[0][0]["ppo_and_json2bin/ppo_b8192_iter_ms"] == pytest.approx(14.5)
    assert finish_count == 1

    # Env & cached modules restored cleanly
    assert os.environ.get("TRACKIO_DIR") == str(stale_dir)
    for m in cached_mods:
        assert m.TRACKIO_DIR == stale_dir

    # Local SQLite DB strictly written into target_dir (never stale_dir)
    assert list(stale_dir.glob("*.db")) == []
    dbs = list(target_dir.glob("*.db"))
    assert len(dbs) == 1
    conn = sqlite3.connect(str(dbs[0]))
    try:
        rows = conn.execute("SELECT metrics FROM metrics").fetchall()
    finally:
        conn.close()
    assert len(rows) >= 1
    stored = json.loads(rows[-1][0])
    assert stored["ppo_and_json2bin/ppo_b8192_iter_ms"] == pytest.approx(14.5)


def test_degraded_missing_trackio_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing trackio leaves default OFF working and raises actionable ImportError when enabled."""
    mod = _load_bench_module()
    prev_dir = str((tmp_path / "prev").resolve())
    monkeypatch.setenv("TRACKIO_DIR", prev_dir)
    for var in ("TRACKIO_SPACE_ID", "TRACKIO_BUCKET_ID", "TRACKIO_SERVER_URL"):
        monkeypatch.delenv(var, raising=False)

    for mod_name in list(sys.modules):
        if mod_name == "trackio" or mod_name.startswith("trackio."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "trackio", None)

    sample_res = {"ppo_and_json2bin": {"ppo_b8192_iter_ms": 10.0}}
    assert mod.log_benchmark_summary_trackio(sample_res, enabled=False) is None

    with pytest.raises(ImportError, match="trackio"):
        mod.log_benchmark_summary_trackio(sample_res, enabled=True, trackio_dir=tmp_path / "tr")
    assert os.environ.get("TRACKIO_DIR") == prev_dir
