#!/usr/bin/env python3
"""Generate the real-data label CSV for Neural Master.

Runs `neural-master-train fit` on every (degraded, master) WAV pair in
data/sonicmaster/ and writes one row per pair to data/sonicmaster-labels.csv:
11 measured input features + 7 chain settings fitted by coordinate descent.

Usage: python3 data/make_labels.py [workers]
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAIR_DIR = os.path.join(HERE, "sonicmaster")
OUT_CSV = os.path.join(HERE, "sonicmaster-labels.csv")
FIT_BIN = os.path.join(ROOT, "target", "release", "neural-master-train")

HEADER = ("song,loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,"
          "peak_db,transient_density,centroid,target_lufs,"
          "input_db,low_db,mid_db,high_db,glue,width,output_db")


def song_of(path: str) -> str:
    """The SonicMaster file is <song>_deg<N>_in.wav; keep every degradation in one group."""
    return os.path.basename(path).split("_deg")[0]


def fit_one(in_path: str):
    gt_path = in_path[:-7] + "_gt.wav"  # strip "_in.wav"
    if not os.path.exists(gt_path):
        return in_path, None, "missing gt"
    proc = subprocess.run(
        [FIT_BIN, "fit", in_path, gt_path], capture_output=True, text=True
    )
    if proc.returncode != 0:
        return in_path, None, proc.stderr.strip().splitlines()[-1] if proc.stderr else "fit failed"
    lines = [l for l in proc.stdout.strip().splitlines() if l]
    row = lines[-1]
    if row.startswith("loudness_db"):
        row = lines[-2]
    cost = proc.stderr.strip().splitlines()[-1] if proc.stderr else ""
    return in_path, row, cost


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    inputs = sorted(
        os.path.join(PAIR_DIR, f) for f in os.listdir(PAIR_DIR) if f.endswith("_in.wav")
    )
    print(f"fitting {len(inputs)} pairs with {workers} workers -> {OUT_CSV}", flush=True)

    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (path, row, info) in enumerate(pool.map(fit_one, inputs), 1):
            name = os.path.basename(path)
            if row is None:
                print(f"[{i}/{len(inputs)}] {name}: SKIP ({info})", flush=True)
            else:
                rows[path] = row
                if i % 10 == 0 or i == len(inputs):
                    print(f"[{i}/{len(inputs)}] {name}: {info}", flush=True)

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n")
        for path in inputs:
            if path in rows:
                f.write(f"{song_of(path)},{rows[path]}\n")
    print(f"wrote {len(rows)} rows to {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
