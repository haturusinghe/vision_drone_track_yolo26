"""Are boxes aligned with the video? Contrast (box interior vs surrounding ring) as a function
of frame offset d and pixel shift (dx, dy). Peak at 0 / (0,0) = aligned.
Run: python src/data/align_check.py --seq MultiUAV-216 --frames 21 321 621"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from parse_labels import IMG_H, IMG_W, clip_boxes, load_labels

R = 3  # search range: frames and pixels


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


def contrast(img, boxes, dx=0, dy=0, pad=3):
    vals = []
    for x, y, w, h in boxes:
        x1, y1 = int(round(x + dx)), int(round(y + dy))
        x2, y2 = max(x1 + 1, int(round(x + dx + w))), max(y1 + 1, int(round(y + dy + h)))
        inner = img[y1:y2, x1:x2]
        outer = img[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
        n_ring = outer.size - inner.size
        if n_ring > 0:
            vals.append(abs(inner.mean() - (outer.sum() - inner.sum()) / n_ring))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--max_boxes", type=int, default=40)
    args = ap.parse_args()

    df = clip_boxes(load_labels(Path(args.data) / "TrainLabels" / f"{args.seq}.txt"))
    wanted = {f + d for f in args.frames for d in range(-R, R + 1) if f + d >= 1}
    imgs = read_frames(Path(args.data) / "TrainVideos" / f"{args.seq}.mp4", wanted)

    # same boxes for every shift: keep only boxes far enough from the border
    m = R + 4
    sets = {}
    for f in args.frames:
        g = df[df.frame == f]
        g = g[(g.x >= m) & (g.y >= m) & (g.x + g.w <= IMG_W - m) & (g.y + g.h <= IMG_H - m)]
        sets[f] = g[["x", "y", "w", "h"]].to_numpy()[: args.max_boxes]
        print(f"frame {f}: using {len(sets[f])} boxes")

    print("\nFrame offset d (box labels of frame f, image of frame f+d). Aligned = peak at d=0")
    for d in range(-R, R + 1):
        v = np.nanmean([contrast(imgs[f + d], sets[f]) for f in args.frames if f + d in imgs and len(sets[f])])
        print(f"  d={d:+d}: {v:6.2f} {'#' * int(v)}")

    print("\nPixel shift (dx right, dy down) at d=0. Aligned = peak at (0,0)")
    grid = np.zeros((2 * R + 1, 2 * R + 1))
    for iy, dy in enumerate(range(-R, R + 1)):
        for ix, dx in enumerate(range(-R, R + 1)):
            grid[iy, ix] = np.nanmean([contrast(imgs[f], sets[f], dx, dy) for f in args.frames if len(sets[f])])
    print("      " + " ".join(f"dx={dx:+d}" for dx in range(-R, R + 1)))
    for iy, dy in enumerate(range(-R, R + 1)):
        print(f"dy={dy:+d} " + " ".join(f"{v:5.1f} " for v in grid[iy]))
    by, bx = np.unravel_index(np.argmax(grid), grid.shape)
    print(f"\nbest shift: dx={bx - R:+d}, dy={by - R:+d}  (centre value {grid[R, R]:.2f}, best {grid[by, bx]:.2f})")


if __name__ == "__main__":
    main()