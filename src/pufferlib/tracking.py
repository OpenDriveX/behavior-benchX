# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Local-only Trackio 0.47.1 hardening utilities for BehaviorBenchX.

Enforces cluster-safe local-only tracking:
- Synchronizes ``TRACKIO_DIR`` (plus ``MEDIA_DIR`` and ``ARTIFACTS_DIR``) across ``os.environ``
  and all cached ``trackio.*`` modules (``trackio``, ``trackio.utils``, ``trackio.sqlite_storage``,
  ``trackio.bucket_storage``, ``trackio.registry_bucket``, ``trackio.media.media``,
  ``trackio.run``, ``trackio.table``) even when ``trackio`` was imported earlier in the process.
- Always forces ``auto_log_gpu=False``, ``auto_log_cpu=False``, ``embed=False``, and
  ``TRACKIO_LOGBOOK_AUTONOTE=0``.
- Blocks remote uploads (``space_id``, ``bucket_id``, ``webhook_url``, non-loopback ``server_url``).
- Provides automatic temporary video file cleanup after Trackio media ingestion.
"""

from __future__ import annotations

import contextlib
import os
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


TRACKIO_DIR_CACHING_MODULES = (
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
    "trackio.media.media",
    "trackio.run",
    "trackio.table",
)

_ENV_KEYS_TO_TRACK = (
    "TRACKIO_DIR",
    "TRACKIO_LOGBOOK_AUTONOTE",
    "TRACKIO_STORAGE_MODE",
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def unlink_quietly(path: str | os.PathLike[str] | None) -> None:
    """Remove a temporary file if it exists, ignoring filesystem errors."""
    if not path:
        return
    with contextlib.suppress(OSError):
        os.unlink(path)


def _set_trackio_module_dirs(target_dir: Path) -> None:
    """Patch cached ``TRACKIO_DIR`` / ``MEDIA_DIR`` / ``ARTIFACTS_DIR`` across loaded trackio modules."""
    media_dir = target_dir / "media"
    artifacts_dir = target_dir / "artifacts"
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or (mod_name != "trackio" and not mod_name.startswith("trackio.")):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            mod.TRACKIO_DIR = target_dir
        if hasattr(mod, "MEDIA_DIR"):
            mod.MEDIA_DIR = media_dir
        if hasattr(mod, "ARTIFACTS_DIR"):
            mod.ARTIFACTS_DIR = artifacts_dir


def resolve_trackio_dir(
    target_dir: str | os.PathLike[str] | None = None,
    *,
    fallback_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve a local Trackio storage directory (never defaulting to ``~/.cache/huggingface``)."""
    if target_dir is not None and str(target_dir).strip():
        return Path(target_dir).expanduser().resolve()
    env_dir = os.environ.get("TRACKIO_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if fallback_dir is not None and str(fallback_dir).strip():
        return Path(fallback_dir).expanduser().resolve()
    return (Path.cwd() / "experiments" / "trackio").resolve()


def sync_trackio_dir(
    target_dir: str | os.PathLike[str] | None = None,
    *,
    fallback_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Point Trackio storage and all cached 0.47.1 module constants strictly at ``target_dir``."""
    resolved = resolve_trackio_dir(target_dir, fallback_dir=fallback_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(resolved, 0o700)

    os.environ["TRACKIO_DIR"] = str(resolved)
    os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    os.environ.setdefault("TRACKIO_STORAGE_MODE", "sqlite")
    _set_trackio_module_dirs(resolved)
    return resolved


def snapshot_trackio_state() -> dict[str, Any]:
    """Capture current Trackio env vars and cached module directory for clean restoration."""
    prev_env = {k: os.environ.get(k) for k in _ENV_KEYS_TO_TRACK}
    prev_utils = sys.modules.get("trackio.utils")
    prev_mod_dir = getattr(prev_utils, "TRACKIO_DIR", None) if prev_utils is not None else None
    return {"env": prev_env, "mod_dir": prev_mod_dir}


def restore_trackio_state(state: Mapping[str, Any] | None) -> None:
    """Restore Trackio environment variables and module constants saved by ``snapshot_trackio_state``."""
    if not state:
        return
    prev_env: Mapping[str, str | None] = state.get("env", {})
    for key, val in prev_env.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val

    restore_dir: Path | None = None
    prev_mod_dir = state.get("mod_dir")
    if prev_mod_dir is not None:
        restore_dir = Path(prev_mod_dir)
    elif prev_env.get("TRACKIO_DIR"):
        restore_dir = Path(str(prev_env["TRACKIO_DIR"])).expanduser().resolve()
    else:
        utils_mod = sys.modules.get("trackio.utils")
        get_dir = getattr(utils_mod, "_get_trackio_dir", None) if utils_mod is not None else None
        if callable(get_dir):
            restore_dir = Path(get_dir())
    if restore_dir is not None:
        _set_trackio_module_dirs(restore_dir)


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.hostname in _LOOPBACK_HOSTS


def validate_local_only_trackio(
    *,
    space_id: str | None = None,
    bucket_id: str | None = None,
    server_url: str | None = None,
    webhook_url: str | None = None,
) -> None:
    """Reject any remote Trackio upload option (HF Spaces, Buckets, external servers, webhooks)."""
    effective_space = space_id or os.environ.get("TRACKIO_SPACE_ID")
    if effective_space:
        raise ValueError(
            f"Remote Trackio space_id ({effective_space!r}) is disabled in BehaviorBenchX; "
            "use local-only TRACKIO_DIR storage."
        )
    effective_bucket = bucket_id or os.environ.get("TRACKIO_BUCKET_ID")
    if effective_bucket:
        raise ValueError(
            f"Remote Trackio bucket_id ({effective_bucket!r}) is disabled in BehaviorBenchX; "
            "use local-only TRACKIO_DIR storage."
        )
    if webhook_url:
        raise ValueError(
            "External Trackio webhook_url is disabled in BehaviorBenchX; use local-only storage."
        )
    effective_server = server_url or os.environ.get("TRACKIO_SERVER_URL")
    if effective_server and not _is_loopback_url(str(effective_server)):
        raise ValueError(
            f"Non-loopback Trackio server_url ({effective_server!r}) is disabled in BehaviorBenchX."
        )


def init_trackio_local(
    *,
    project: str,
    name: str | None = None,
    group: str | None = None,
    config: Mapping[str, Any] | None = None,
    resume: str = "allow",
    trackio_dir: str | os.PathLike[str] | None = None,
    fallback_dir: str | os.PathLike[str] | None = None,
    space_id: str | None = None,
    bucket_id: str | None = None,
    server_url: str | None = None,
    webhook_url: str | None = None,
) -> tuple[Any, Any, Path]:
    """Initialize Trackio in hardened local-only mode.

    Syncs ``TRACKIO_DIR`` across all cached 0.47.1 modules before calling ``trackio.init()``,
    sets ``TRACKIO_LOGBOOK_AUTONOTE=0``, forces ``auto_log_gpu=False, auto_log_cpu=False,
    embed=False``, and blocks ``space_id`` / ``bucket_id`` remote uploads.

    Returns:
        ``(trackio_module, run, resolved_trackio_dir)``
    """
    validate_local_only_trackio(
        space_id=space_id,
        bucket_id=bucket_id,
        server_url=server_url,
        webhook_url=webhook_url,
    )

    resolved_dir = sync_trackio_dir(trackio_dir, fallback_dir=fallback_dir)
    import trackio

    # Re-sync after import to patch every loaded trackio.* module (including if already imported).
    sync_trackio_dir(resolved_dir)

    init_kwargs: dict[str, Any] = {
        "project": project,
        "name": name,
        "resume": resume,
        "embed": False,
        "auto_log_gpu": False,
        "auto_log_cpu": False,
    }
    if group:
        init_kwargs["group"] = group
    if config is not None:
        init_kwargs["config"] = {
            str(k): v for k, v in config.items() if not str(k).startswith("_")
        }

    run = trackio.init(**init_kwargs)
    return trackio, run, resolved_dir


def make_autocleanup_trackio_video(
    tmp_path: str | os.PathLike[str],
    *,
    format: str = "gif",
    fps: int | None = None,
    caption: str | None = None,
) -> Any:
    """Create a ``trackio.Video`` that unlinks its temporary file after media ingestion or GC."""
    import trackio

    path_str = str(tmp_path)

    class _AutoCleanupTrackioVideo(trackio.Video):
        def __init__(self) -> None:
            super().__init__(path_str, caption=caption, fps=fps, format=format)
            self._cleanup_path = path_str
            self._finalizer = weakref.finalize(self, unlink_quietly, path_str)

        def _save_media(self, file_path: Path) -> None:
            try:
                super()._save_media(file_path)
            finally:
                self.cleanup()

        def cleanup(self) -> None:
            if self._finalizer.alive:
                self._finalizer()

    return _AutoCleanupTrackioVideo()
