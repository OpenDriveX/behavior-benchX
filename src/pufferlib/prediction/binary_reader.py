# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Binary reader for Waymo .bin scenario files.

Inverse of save_map_binary() in pufferlib/ocean/drive/drive.py.
Reads binary files containing agent trajectories and road geometry using a
single buffered read + zero-copy NumPy buffer slicing (algo_exact, bit-exact).
"""

import struct
from pathlib import Path
from typing import Any

import numpy as np


_UNPACK_I = struct.Struct("<i").unpack_from
_UNPACK_2I = struct.Struct("<2i").unpack_from
_UNPACK_4I = struct.Struct("<4i").unpack_from
_UNPACK_6F2I = struct.Struct("<6f2i").unpack_from

_C_READ_BIN = None
_C_READ_BIN_CHECKED = False


def _get_c_read_binary_scenario():
    global _C_READ_BIN, _C_READ_BIN_CHECKED
    if not _C_READ_BIN_CHECKED:
        _C_READ_BIN_CHECKED = True
        try:
            from pufferlib.ocean.drive import binding as _drive_binding

            _C_READ_BIN = getattr(_drive_binding, "read_binary_scenario_c", None)
        except Exception:
            _C_READ_BIN = None
    return _C_READ_BIN


def _read_binary_scenario_python(filepath: str) -> dict[str, Any]:
    """Pure-Python reference reader for .bin scenario files."""
    with open(filepath, "rb") as f:
        buf = f.read()

    mv = memoryview(buf)
    total_len = len(mv)
    pos = 0

    def _require(nbytes: int, ctx: str) -> None:
        if nbytes < 0 or pos + nbytes > total_len:
            raise ValueError(f"Truncated or corrupt binary scenario while reading {ctx} in {filepath}")

    _require(8, "header")
    sdc_track_index, num_tracks = _UNPACK_2I(mv, pos)
    pos += 8
    if num_tracks < 0 or num_tracks > (total_len - pos) // 4:
        raise ValueError(f"Invalid num_tracks={num_tracks} in {filepath}")

    if num_tracks > 0:
        tracks_to_predict = list(struct.unpack_from(f"<{num_tracks}i", mv, pos))
        pos += 4 * num_tracks
    else:
        tracks_to_predict = []

    _require(8, "counts")
    num_objects, num_roads = _UNPACK_2I(mv, pos)
    pos += 8
    if num_objects < 0 or num_roads < 0 or num_objects > (total_len - pos) // 48 or num_roads > (total_len - pos) // 48:
        raise ValueError(f"Invalid counts num_objects={num_objects}, num_roads={num_roads} in {filepath}")

    objects: list[dict[str, Any]] = []
    for _ in range(num_objects):
        _require(16, "object header")
        scenario_id, obj_type, obj_id, array_size = _UNPACK_4I(mv, pos)
        pos += 16
        if array_size < 0 or array_size > (total_len - pos) // 32:
            raise ValueError(f"Invalid object array_size={array_size} in {filepath}")

        nbytes = 4 * array_size
        # 7 float32 arrays (x, y, z, vx, vy, vz, heading) + 1 int32 array (valid)
        floats = np.frombuffer(mv, dtype=np.float32, count=7 * array_size, offset=pos).reshape(7, array_size).copy()
        pos += 7 * nbytes
        traj_valid = np.frombuffer(mv, dtype=np.int32, count=array_size, offset=pos).copy()
        pos += nbytes

        _require(32, "object trailer")
        width, length, height, goal_x, goal_y, goal_z, mark_as_expert, num_exit_lanes = _UNPACK_6F2I(mv, pos)
        pos += 32
        if num_exit_lanes < 0 or num_exit_lanes > (total_len - pos) // 4:
            raise ValueError(f"Invalid object num_exit_lanes={num_exit_lanes} in {filepath}")
        if num_exit_lanes > 0:
            pos += 4 * num_exit_lanes

        objects.append(
            {
                "scenario_id": scenario_id,
                "type": obj_type,
                "id": obj_id,
                "traj_x": floats[0],
                "traj_y": floats[1],
                "traj_z": floats[2],
                "traj_vx": floats[3],
                "traj_vy": floats[4],
                "traj_vz": floats[5],
                "traj_heading": floats[6],
                "traj_valid": traj_valid,
                "width": width,
                "length": length,
                "height": height,
                "goal_position": np.array([goal_x, goal_y, goal_z], dtype=np.float32),
                "mark_as_expert": mark_as_expert,
            }
        )

    roads: list[dict[str, Any]] = []
    for _ in range(num_roads):
        _require(16, "road header")
        scenario_id, road_type, road_id, array_size = _UNPACK_4I(mv, pos)
        pos += 16
        if array_size < 0 or array_size > (total_len - pos) // 12:
            raise ValueError(f"Invalid road array_size={array_size} in {filepath}")

        nbytes = 4 * array_size
        if array_size > 0:
            coords = np.frombuffer(mv, dtype=np.float32, count=3 * array_size, offset=pos).reshape(3, array_size).copy()
            px, py, pz = coords[0], coords[1], coords[2]
            pos += 3 * nbytes
        else:
            px = np.empty(0, dtype=np.float32)
            py = np.empty(0, dtype=np.float32)
            pz = np.empty(0, dtype=np.float32)

        # Skip width, length, height, goal_x, goal_y, goal_z, mark_as_expert (28 bytes), read num_exit_lanes
        _require(32, "road trailer")
        num_exit_lanes = _UNPACK_I(mv, pos + 28)[0]
        pos += 32
        if num_exit_lanes < 0 or num_exit_lanes > (total_len - pos) // 4:
            raise ValueError(f"Invalid road num_exit_lanes={num_exit_lanes} in {filepath}")
        if num_exit_lanes > 0:
            exit_lanes = list(struct.unpack_from(f"<{num_exit_lanes}i", mv, pos))
            pos += 4 * num_exit_lanes
        else:
            exit_lanes = []

        roads.append(
            {
                "scenario_id": scenario_id,
                "type": road_type,
                "id": road_id,
                "polyline_x": px,
                "polyline_y": py,
                "polyline_z": pz,
                "exit_lanes": exit_lanes,
            }
        )

    return {
        "sdc_track_index": sdc_track_index,
        "tracks_to_predict": tracks_to_predict,
        "objects": objects,
        "roads": roads,
    }


def read_binary_scenario(filepath: str) -> dict[str, Any]:
    """Read a .bin scenario file and return structured data."""
    fn = _get_c_read_binary_scenario()
    if fn is not None:
        return fn(str(filepath))
    return _read_binary_scenario_python(str(filepath))


def list_binary_files(data_dir: str, split: str = "training") -> list[str]:
    """List all .bin files in a data directory."""
    data_path = Path(data_dir) / split
    if not data_path.exists():
        data_path = Path(data_dir)
    return sorted([str(p) for p in data_path.glob("*.bin")])
