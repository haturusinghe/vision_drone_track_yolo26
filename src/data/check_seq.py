"""Inspect one sequence at chosen frames (1-based, like the labels).
Run: python src/data/check_seq.py --seq MultiUAV-260 --frames 100 500 531 532 560 588"""
import argparse
from pathlib import Path

import cv2

from parse_labels import load_labels


def draw(img, boxes, color):
    for x, y, w, h in boxes:
        cv2.rectangle(img, (int(round(x)), int(round(y))),
                      (int(round(x + w)), int(round(y + h))), color, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    df = load_labels(Path(args.data) / "TrainLabels" / f"{args.seq}.txt")
    first, last = int(df.frame.min()), int(df.frame.max())
    present = set(df.frame.unique())
    gaps = [f for f in range(first, last + 1) if f not in present]
    print(f"labeled frames {first}..{last}, {len(gaps)} frames inside that range have no labels")
    print("targets in the last 5 labeled frames:",
          df[df.frame > last - 5].groupby("frame").size().to_dict())

    cap = cv2.VideoCapture(str(Path(args.data) / "TrainVideos" / f"{args.seq}.mp4"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    want, idx = set(args.frames), 0
    while want:
        ok, img = cap.read()
        if not ok:
            print(f"video ended at frame {idx}")
            break
        idx += 1  # 1-based frame number, same as the labels
        if idx not in want:
            continue
        want.discard(idx)
        rows = df[df.frame == idx]
        if len(rows):
            draw(img, rows[["x", "y", "w", "h"]].values, (0, 255, 0))
            tag = f"frame {idx}: {len(rows)} labeled (green)"
        else:
            stale = df[df.frame == last]
            draw(img, stale[["x", "y", "w", "h"]].values, (0, 0, 255))
            tag = f"frame {idx}: NO labels, red = boxes from last labeled frame {last}"
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{args.seq}_{idx:04d}.png"), img)
        print("saved", out / f"{args.seq}_{idx:04d}.png")


if __name__ == "__main__":
    main()