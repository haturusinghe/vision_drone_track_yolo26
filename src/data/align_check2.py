"""Alignment check v2. For each label box, find the actual blob in the image and measure
(blob centre - label centre). Run:
python src/data/align_check2.py --seq MultiUAV-216 MultiUAV-002 MultiUAV-100 MultiUAV-150 --n_frames 40"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from parse_labels import clip_boxes, load_labels

M = 4  # extra pixels searched around each box


def read_frames(video, wanted):
    cap, out, i = cv2.VideoCapture(str(video)), {}, 0
    while i < max(wanted):
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        if i in wanted:
            out[i] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cap.release()
    return out


def blob_centroid(gray, x, y, w, h):
    """Centre of the strongest local deviation inside the box plus a margin (continuous coords)."""
    x1, y1 = int(np.floor(x)) - M, int(np.floor(y)) - M
    x2, y2 = int(np.ceil(x + w)) + M, int(np.ceil(y + h)) + M
    if x1 < 0 or y1 < 0 or x2 > gray.shape[1] or y2 > gray.shape[0]:
        return None
    win = gray[y1:y2, x1:x2]
    d = np.abs(win - np.median(win))
    peak = d.max()
    if peak < 10:                       # no visible blob: skip
        return None
    wgt = d * (d >= 0.5 * peak)
    ys, xs = np.mgrid[y1:y2, x1:x2]
    s = wgt.sum()
    return ((xs + 0.5) * wgt).sum() / s, ((ys + 0.5) * wgt).sum() / s


def report(seq, a):
    if len(a) < 20:
        print(f"\n{seq}: too few usable boxes ({len(a)})")
        return
    ox, oy, vx, vy, sz = a.T
    sx, sy = ox - np.median(ox), oy - np.median(oy)
    mag = np.hypot(sx, sy)
    speed = np.hypot(vx, vy)
    print(f"\n{seq}: {len(a)} boxes used, median box size {np.median(sz):.1f}px")
    print(f"  static offset (blob - label centre): dx={np.median(ox):+.2f}px  dy={np.median(oy):+.2f}px")
    print(f"  scatter around it: median {np.median(mag):.2f}px, 90th pct {np.percentile(mag, 90):.2f}px")
    print(f"  drone speed: median {np.median(speed):.2f}px/frame, 90th pct {np.percentile(speed, 90):.2f}px/frame")
    den = (vx ** 2 + vy ** 2).sum()
    if den < 1e-6:
        print("  frame offset: drones do not move, cannot estimate")
        return
    k = (vx * sx + vy * sy).sum() / den
    rng, ks = np.random.default_rng(0), []
    for _ in range(300):
        i = rng.integers(0, len(a), len(a))
        ks.append((vx[i] * sx[i] + vy[i] * sy[i]).sum() / (vx[i] ** 2 + vy[i] ** 2).sum())
    lo, hi = np.percentile(ks, [2.5, 97.5])
    print(f"  frame offset k = {k:+.2f}  (95% CI {lo:+.2f} .. {hi:+.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--n_frames", type=int, default=40)
    args = ap.parse_args()

    for seq in args.seq:
        df = clip_boxes(load_labels(Path(args.data) / "TrainLabels" / f"{seq}.txt"))
        df = df.assign(cx=df.x + df.w / 2, cy=df.y + df.h / 2)
        pos = {(r.frame, r.id): (r.cx, r.cy) for r in df.itertuples()}
        last = int(df.frame.max())
        frames = sorted(set(np.linspace(2, last - 1, args.n_frames).astype(int).tolist()))
        grays = read_frames(Path(args.data) / "TrainVideos" / f"{seq}.mp4", set(frames))
        rows = []
        for f in frames:
            if f not in grays:
                continue
            g = df[df.frame == f]
            centers = g[["cx", "cy"]].to_numpy()
            for i, r in enumerate(g.itertuples()):
                nxt, prv = pos.get((f + 1, r.id)), pos.get((f - 1, r.id))
                if nxt is None or prv is None:
                    continue
                if (np.hypot(*(centers - centers[i]).T) < 14).sum() > 1:   # skip crowded boxes
                    continue
                c = blob_centroid(grays[f], r.x, r.y, r.w, r.h)
                if c is None:
                    continue
                rows.append((c[0] - r.cx, c[1] - r.cy,
                             (nxt[0] - prv[0]) / 2, (nxt[1] - prv[1]) / 2, np.sqrt(r.w * r.h)))
        report(seq, np.array(rows))


if __name__ == "__main__":
    main()