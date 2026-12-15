# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Create binaries with lane connectivity for all splits (training, validation, testing).

Efficient pipeline:
1. For each split, process all TFRecords in parallel → extract connectivity per scenario_id
2. Enrich all JSONs with connectivity in parallel (workers share connectivity via fork COW)
3. Convert enriched JSONs to .bin files in parallel

Directory structure:
  Input JSONs:     /path/to/gpudrive/{training,validation,testing}/
  Input TFRecords: /path/to/waymo/{training,validation,testing}/
  Output JSONs:    <enriched-root>/{training,validation,testing}/
  Output Binaries: <output-root>/{training,validation,testing}/

Usage:
    python data_utils/womd/create_training_binaries.py \
        --tfrecord-root /path/to/waymo \
        --json-root /path/to/gpudrive \
        --enriched-root /path/to/gpudrive_with_connectivity \
        --output-root /path/to/binaries \
        --workers 80
"""
import argparse
import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

from tqdm import tqdm


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---- Global for fork COW sharing ----
_global_connectivity_map = None


def _enrich_init(connectivity_map):
    global _global_connectivity_map
    _global_connectivity_map = connectivity_map


def _enrich_worker(args):
    json_path, output_path = args
    try:
        with open(json_path) as f:
            data = json.load(f)
        sid = data.get("scenario_id", "")
        connectivity = _global_connectivity_map.get(sid, {})
        if connectivity:
            for road in data.get("roads", []):
                rid = road.get("id")
                if rid in connectivity:
                    road["entry_lanes"] = connectivity[rid]["entry_lanes"]
                    road["exit_lanes"] = connectivity[rid]["exit_lanes"]
        with open(output_path, "w") as f:
            json.dump(data, f)
        return (True, bool(connectivity))
    except (OSError, ValueError, TypeError) as e:
        return (False, str(e))


def _tfrecord_worker(tf_path: str):
    """Extract lane connectivity from a single TFRecord without TensorFlow."""
    from data_utils.womd.tfrecord_reader import extract_connectivity_from_tfrecord

    try:
        return extract_connectivity_from_tfrecord(tf_path), None
    except (OSError, EOFError, ValueError) as e:
        return {}, f"{tf_path}: {e}"


def extract_connectivity_parallel(tfrecord_dir, num_workers=80):
    """Process all TFRecords in parallel using the pure-Python protobuf reader."""
    tfrecord_dir = Path(tfrecord_dir)
    tfrecord_files = sorted(f for f in tfrecord_dir.iterdir() if 'tfrecord' in f.name)
    if not tfrecord_files:
        print(f"  No TFRecord files found in {tfrecord_dir}")
        return {}

    workers = min(num_workers, len(tfrecord_files), cpu_count())
    print(f"  Processing {len(tfrecord_files)} TFRecord files with {workers} workers...")

    connectivity_map = {}
    failed_workers = 0
    with Pool(workers) as pool:
        pbar = tqdm(
            pool.imap_unordered(_tfrecord_worker, [str(f) for f in tfrecord_files]),
            total=len(tfrecord_files),
            desc="  TFRecord files",
            unit="file",
        )
        for data, err in pbar:
            if err is not None:
                tqdm.write(f"    WARN: {err}")
                failed_workers += 1
            else:
                connectivity_map.update(data)
            pbar.set_postfix(scenarios=len(connectivity_map), failed=failed_workers)

    print(f"  Total: {len(connectivity_map)} scenarios with connectivity")
    return connectivity_map


def process_split(split, tfrecord_root, json_root, enriched_root, output_root, workers):
    """Process one split end-to-end."""
    tfrecord_dir = Path(tfrecord_root) / split
    json_dir = Path(json_root) / split
    enriched_dir = Path(enriched_root) / split
    output_dir = Path(output_root) / split

    enriched_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(json_dir.glob("*.json"))
    print(f"\n{'='*60}")
    print(f"SPLIT: {split}")
    print(f"  JSONs: {len(json_files)} in {json_dir}")
    print(f"  TFRecords: {tfrecord_dir}")
    print(f"  Enriched output: {enriched_dir}")
    print(f"  Binary output: {output_dir}")
    print(f"{'='*60}")

    if not json_files:
        print("  SKIP: No JSON files found")
        return

    # Step 1: Extract connectivity
    print(f"\n[{split}] Step 1: Extract lane connectivity from TFRecords")
    connectivity_map = extract_connectivity_parallel(tfrecord_dir, num_workers=workers)

    # Step 2: Enrich JSONs
    print(f"\n[{split}] Step 2: Enrich {len(json_files)} JSONs with connectivity")
    tasks = [(jf, enriched_dir / jf.name) for jf in json_files]

    with Pool(workers, initializer=_enrich_init, initargs=(connectivity_map,)) as pool:
        results = list(tqdm(pool.imap(_enrich_worker, tasks, chunksize=50),
                            total=len(tasks), desc=f"Enriching {split}"))

    ok = sum(1 for s, _ in results if s)
    fail = sum(1 for s, _ in results if not s)
    matched = sum(1 for s, enriched in results if s and enriched)
    print(f"  Success: {ok}, Failed: {fail}, With connectivity: {matched}")

    # Free connectivity map before binary conversion
    del connectivity_map

    # Step 3: Convert to binaries
    print(f"\n[{split}] Step 3: Convert enriched JSONs to binaries")
    from pufferlib.ocean.drive.drive import process_all_maps
    process_all_maps(
        json_dir=enriched_dir,
        binary_dir=output_dir,
        max_maps=10_000_000,
        num_workers=workers,
    )

    bin_count = len(list(output_dir.glob("*.bin")))
    print(f"  [{split}] Done: {bin_count} binary files in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create binaries with lane connectivity for all splits")
    parser.add_argument("--tfrecord-root", required=True, help="Root dir with TFRecords (has training/validation/testing)")
    parser.add_argument("--json-root", required=True, help="Root dir with gpudrive JSONs (has training/validation/testing)")
    parser.add_argument("--enriched-root", required=True, help="Output root for enriched JSONs")
    parser.add_argument("--output-root", required=True, help="Output root for binary .bin files")
    parser.add_argument("--workers", type=int, default=80, help="Number of parallel workers")
    parser.add_argument("--splits", type=str, default="training,validation,testing",
                        help="Comma-separated splits to process")
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",")]

    print(f"Processing splits: {splits}")
    print(f"Workers: {args.workers}")
    print(f"TFRecord root: {args.tfrecord_root}")
    print(f"JSON root: {args.json_root}")
    print(f"Enriched root: {args.enriched_root}")
    print(f"Binary root: {args.output_root}")

    for split in splits:
        process_split(split, args.tfrecord_root, args.json_root,
                       args.enriched_root, args.output_root, args.workers)

    # Final summary
    print(f"\n{'='*60}")
    print("ALL DONE!")
    for split in splits:
        output_dir = Path(args.output_root) / split
        bin_count = len(list(output_dir.glob("*.bin"))) if output_dir.exists() else 0
        enriched_dir = Path(args.enriched_root) / split
        json_count = len(list(enriched_dir.glob("*.json"))) if enriched_dir.exists() else 0
        print(f"  {split}: {json_count} enriched JSONs, {bin_count} binaries")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
