"""Make fake detections from GT (noisy boxes, no IDs) to test trackers.
Run: python src/data/noisy_gt.py
Output: data/mot/<split>/<seq>/det/det.txt  (frame,-1,x,y,w,h,conf,-1,-1,-1)"""
from pathlib import Path
import numpy as np
import pandas as pd
from parse_labels import IMG_W, IMG_H, read_split

# settings
split = "val"
limit = None                    # first N sequences (None = all)
mot_root = Path("data/mot")
jitter = 0.10                # box shift/resize, as a fraction of box size
miss_rate = 0.10             # share of real boxes dropped (missed drones)
fp_per_frame = 0.5           # average number of fake boxes per frame
seed = 0

rng = np.random.default_rng(seed)
cols = ["frame", "id", "x", "y", "w", "h", "c1", "c2", "c3"]

for seq in read_split(split)[:limit]:
    gt = pd.read_csv(mot_root / split / seq / "gt" / "gt.txt", header=None, names=cols)

    # 1. drop some boxes (misses)
    keep = rng.random(len(gt)) > miss_rate
    det = gt[keep].copy()

    # 2. shift and resize the kept boxes (noise scales with box size)
    det["x"] += rng.normal(0, jitter, len(det)) * det["w"]
    det["y"] += rng.normal(0, jitter, len(det)) * det["h"]
    det["w"] *= 1 + rng.normal(0, jitter, len(det))
    det["h"] *= 1 + rng.normal(0, jitter, len(det))
    det["conf"] = rng.uniform(0.5, 1.0, len(det))          # real drones: higher score

    # 3. add fake boxes (false alarms) with a typical drone size
    frames = gt["frame"].unique()
    n_fake = rng.poisson(fp_per_frame * len(frames))
    box_w = gt["w"].median()
    box_h = gt["h"].median()
    fake = pd.DataFrame({
        "frame": rng.choice(frames, n_fake),
        "x": rng.uniform(0, IMG_W - box_w, n_fake),
        "y": rng.uniform(0, IMG_H - box_h, n_fake),
        "w": box_w,
        "h": box_h,
        "conf": rng.uniform(0.1, 0.6, n_fake),             # fakes: lower score
    })

    # 4. combine, keep boxes inside the image, write MOT detection format
    det = pd.concat([det[["frame", "x", "y", "w", "h", "conf"]], fake], ignore_index=True)
    det["w"] = det["w"].clip(lower=1)
    det["h"] = det["h"].clip(lower=1)
    det["x"] = det["x"].clip(lower=0, upper=IMG_W - det["w"])
    det["y"] = det["y"].clip(lower=0, upper=IMG_H - det["h"])
    det = det.sort_values("frame")
    det.insert(1, "id", -1)                                 # detections have no ID
    det["a"] = det["b"] = det["c"] = -1

    out_dir = mot_root / split / seq / "det"
    out_dir.mkdir(parents=True, exist_ok=True)
    det.to_csv(out_dir / "det.txt", header=False, index=False, float_format="%.3f")

    print(seq, "| gt boxes:", len(gt), "| kept:", keep.sum(), "| fake:", n_fake)
