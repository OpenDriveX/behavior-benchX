"""Test script for PufferDrive raylib 6.2 rendering functionality."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_drive_render(tmp_path: Path) -> None:
    """Compile and run standalone raylib 6.2 visualizer cleanly in tmp_path without touching repo files."""
    if shutil.which("xvfb-run") is None:
        pytest.skip("xvfb-run is not installed in this environment")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed in this environment")
    if shutil.which("gcc") is None:
        pytest.skip("gcc is not installed in this environment")

    raylib_dir = REPO_ROOT / "raylib-6.2_linux_amd64"
    inih_dir = REPO_ROOT / "inih-r63"
    if not (raylib_dir / "lib" / "libraylib.a").is_file() or not (inih_dir / "ini.c").is_file():
        pytest.skip("Native raylib-6.2 or inih-r63 build assets are not present")

    # Generate a self-contained v2 binary map inside tmp_path (zero repo writes)
    from pufferlib.ocean.drive.drive import save_map_binary

    map_path = tmp_path / "map_000000.bin"
    t_len = 91
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.5, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 45.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            }
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 65, 5)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 4.0, "z": 0.0} for x in range(-10, 65, 5)],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(-10, 65, 5)],
            },
        ],
    }
    save_map_binary(map_data, str(map_path), unique_map_id=0, trajectory_length=t_len)

    viz_bin = tmp_path / "visualize"
    compile_cmd = [
        "gcc",
        "-O2",
        "-o",
        str(viz_bin),
        str(REPO_ROOT / "csrc" / "ocean" / "drive" / "visualize.c"),
        str(inih_dir / "ini.c"),
        f"-I{REPO_ROOT / 'csrc' / 'extensions'}",
        f"-I{inih_dir}",
        f"-I{raylib_dir / 'include'}",
        str(raylib_dir / "lib" / "libraylib.a"),
        "-l:libX11.so.6",
        "-lm",
        "-lpthread",
        "-ldl",
        "-lrt",
    ]
    build = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=120, check=False)
    assert build.returncode == 0, f"visualize build failed:\n{build.stderr}"
    assert viz_bin.is_file()

    weights_path = tmp_path / "dummy_weights.bin"
    rng = np.random.default_rng(0)
    rng.standard_normal(700_000, dtype=np.float32).tofile(weights_path)

    out_topdown = tmp_path / "output_topdown.mp4"
    out_agent = tmp_path / "output_agent.mp4"

    result = subprocess.run(
        [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x720x24",
            str(viz_bin),
            "--frame-skip",
            "10",
            "--map-name",
            str(map_path),
            "--policy-name",
            str(weights_path),
            "--output-topdown",
            str(out_topdown),
            "--output-agent",
            str(out_agent),
            "--view",
            "topdown",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, f"visualize exited with {result.returncode}:\nstdout={result.stdout}\nstderr={result.stderr}"
    assert out_topdown.is_file() and out_topdown.stat().st_size > 0
