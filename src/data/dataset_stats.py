"""Dataset plots for slides. Run: python src/data/dataset_stats.py --data data"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLS = ["frame", "id", "x", "y", "w", "h", "f1", "f2", "f3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    ws, hs, per_frame = [], [], []
    for p in sorted((Path(args.data) / "TrainLabels").glob("*.txt")):
        df = pd.read_csv(p, header=None, sep=r"[,\s]+", engine="python")
        if df.shape[1] != len(COLS):
            raise ValueError(f"{p.name}: {df.shape[1]} columns, expected {len(COLS)}")
        df.columns = COLS
        ws.append(df.w.to_numpy())
        hs.append(df.h.to_numpy())
        per_frame.append(df.groupby("frame").size().to_numpy())  # true per-frame counts

    w, h, n = np.concatenate(ws), np.concatenate(hs), np.concatenate(per_frame)
    size = np.sqrt(w * h)  # "equivalent side length" in px

    print(f"boxes: {len(w)}")
    print(f"sqrt(area) median {np.median(size):.1f}px | p5 {np.percentile(size, 5):.1f} | p95 {np.percentile(size, 95):.1f}")
    print(f"share with sqrt(area) < 8px:  {(size < 8).mean():.1%}")
    print(f"share with sqrt(area) < 16px: {(size < 16).mean():.1%}")
    print(f"share COCO-small (area < 32^2): {(w * h < 32 ** 2).mean():.1%}")
    print(f"targets per labeled frame: median {np.median(n):.0f}, p95 {np.percentile(n, 95):.0f}, max {n.max()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, arr, label in zip(ax, [w, h, size], ["Width (px)", "Height (px)", "sqrt(area) (px)"]):
        a.hist(arr, bins=60, color="skyblue", edgecolor="black")
        a.set_yscale("log")
        a.set_xlabel(label)
        a.set_ylabel("Boxes (log scale)")
    plt.tight_layout()
    fig.savefig(out / "box_sizes.png", dpi=150)

    fig2, a2 = plt.subplots(figsize=(7, 4))
    a2.hist(n, bins=range(1, int(n.max()) + 2), color="skyblue", edgecolor="black")
    a2.set_xlabel("Targets in a frame")
    a2.set_ylabel("Frames")
    plt.tight_layout()
    fig2.savefig(out / "targets_per_frame.png", dpi=150)
    print(f"saved plots to {out}/")


if __name__ == "__main__":
    main()