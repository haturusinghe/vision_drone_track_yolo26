"""Export YOLO labels for every Nth frame. Run: python src/data/to_yolo.py --limit 3
Output: data/yolo/labels/<split>/<seq>_<frame:05d>.txt with lines '0 cx cy w h' (normalized).
Frames with no drones get an EMPTY file (valid background images)."""
import argparse
from pathlib import Path

from parse_labels import IMG_H, IMG_W, clip_boxes, last_labeled_frame, load_labels, read_split, sampled_frames


def xywh_to_yolo(x, y, w, h, img_w=IMG_W, img_h=IMG_H):
    """Top-left pixel box -> normalized center box (cx, cy, w, h)."""
    return (x + w / 2) / img_w, (y + h / 2) / img_h, w / img_w, h / img_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    for split in args.splits:
        out_dir = Path(args.out) / "labels" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        n_files = n_boxes = 0
        for seq in read_split(split)[: args.limit]:
            raw = load_labels(Path(args.data) / "TrainLabels" / f"{seq}.txt")
            last = last_labeled_frame(raw)          # never go past the last labeled frame
            by_frame = {f: g for f, g in clip_boxes(raw).groupby("frame")}
            for f in sampled_frames(last, args.step):
                lines = []
                if f in by_frame:
                    for r in by_frame[f].itertuples():
                        cx, cy, w, h = xywh_to_yolo(r.x, r.y, r.w, r.h)
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                (out_dir / f"{seq}_{f:05d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                n_files += 1
                n_boxes += len(lines)
        print(f"{split}: {n_files} label files, {n_boxes} boxes")


if __name__ == "__main__":
    main()