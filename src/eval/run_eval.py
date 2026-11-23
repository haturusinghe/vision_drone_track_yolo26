"""Score tracker output against GT with MOT metrics (MOTA, IDF1, ID switches).
Run: python src/eval/run_eval.py
Input:  data/mot/<split>/<seq>/gt/gt.txt and tracks/<tracker>.txt
Output: results/tracking_<split>.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import motmetrics as mm

sys.path.append("src/data")
from parse_labels import read_split

# settings
split = "val"
limit = None                               # first N sequences (None = all)
mot_root = Path("data/mot")
tracker_names = ["bytetrack_yolo", "botsort_yolo"]
iou_min = 0.5                              # a box counts as a match if IoU >= 0.5
out_file = Path(f"results/tracking_{split}_yolo.csv")

metrics = ["idf1", "mota", "num_switches", "recall", "precision", "num_false_positives", "num_misses", "num_unique_objects"]
cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]


def iou_distance(gt_boxes, hyp_boxes):
    """1 - IoU for every gt/track pair; NaN where IoU is too low (no match).
    (motmetrics' own iou_matrix breaks on NumPy 2, so we compute it here.)"""
    if len(gt_boxes) == 0 or len(hyp_boxes) == 0:
        return np.empty((len(gt_boxes), len(hyp_boxes)))
    gx1, gy1, gw, gh = gt_boxes.T
    hx1, hy1, hw, hh = hyp_boxes.T
    inter_w = np.clip(np.minimum(gx1[:, None] + gw[:, None], hx1 + hw) - np.maximum(gx1[:, None], hx1), 0, None)
    inter_h = np.clip(np.minimum(gy1[:, None] + gh[:, None], hy1 + hh) - np.maximum(gy1[:, None], hy1), 0, None)
    inter = inter_w * inter_h
    union = (gw * gh)[:, None] + hw * hh - inter
    dist = 1 - inter / union
    dist[dist > 1 - iou_min] = np.nan
    return dist


rows = []
for tracker in tracker_names:
    accs = []
    names = []
    for seq in read_split(split)[:limit]:
        seq_dir = mot_root / split / seq
        gt = pd.read_csv(seq_dir / "gt" / "gt.txt", header=None, names=cols[:9])
        hyp = pd.read_csv(seq_dir / "tracks" / f"{tracker}.txt", header=None, names=cols)

        acc = mm.MOTAccumulator(auto_id=True)
        for frame in range(1, int(gt["frame"].max()) + 1):
            g = gt[gt["frame"] == frame]
            h = hyp[hyp["frame"] == frame]
            dist = iou_distance(g[["x", "y", "w", "h"]].to_numpy(float), h[["x", "y", "w", "h"]].to_numpy(float))
            acc.update(g["id"].tolist(), h["id"].tolist(), dist)
        accs.append(acc)
        names.append(seq)

    summary = mm.metrics.create().compute_many(accs, metrics=metrics, names=names, generate_overall=True)
    summary.insert(0, "tracker", tracker)
    rows.append(summary)
    overall = summary.loc["OVERALL"]
    print(f"{tracker:10s} | IDF1 {overall['idf1']:.3f} | MOTA {overall['mota']:.3f} | ID switches {int(overall['num_switches'])}")

table = pd.concat(rows)
out_file.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out_file, float_format="%.4f")
print("saved:", out_file)
