"""Issue #4: draw YOLO-format labels back onto video frames.
Reads the YOLO label FILES (not the raw labels), so it tests the converter's output.
Run: python src/data/verify_yolo.py --n 8"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from parse_labels import IMG_H, IMG_W, read_split


def read_yolo(path):
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)


def yolo_to_xyxy(rows, w=IMG_W, h=IMG_H):
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def get_frame(video_path, frame_1based):
    """Sequential decode: slower than seeking but exact."""
    cap = cv2.VideoCapture(str(video_path))
    for _ in range(frame_1based - 1):
        if not cap.grab():
            cap.release()
            return None
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--yolo", default="data/yolo")
    ap.add_argument("--n", type=int, default=8, help="total images (half train, half val)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out", default="results/figures/verify")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    picks = []
    for split in ("train", "val"):
        for seq in rng.sample(read_split(split), args.n // 2):
            files = sorted(Path(args.yolo, "labels", split).glob(f"{seq}_*.txt"))
            picks.append((split, seq, rng.choice(files)))

    k = args.scale
    for split, seq, lab in picks:
        frame = int(lab.stem.split("_")[-1])
        img = get_frame(Path(args.data) / "TrainVideos" / f"{seq}.mp4", frame)
        if img is None:
            print("could not read", seq, frame)
            continue
        boxes = yolo_to_xyxy(read_yolo(lab))
        inside = bool(len(boxes) == 0 or (boxes[:, :2].min() >= -0.5 and boxes[:, 2].max() <= IMG_W + 0.5
                                           and boxes[:, 3].max() <= IMG_H + 0.5))
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (round(x1 * k), round(y1 * k)), (round(x2 * k), round(y2 * k)), (0, 255, 0), 1)
        cv2.putText(img, f"{seq} frame {frame} [{split}] {len(boxes)} boxes",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        name = out / f"{split}_{seq}_{frame:05d}.png"
        cv2.imwrite(str(name), img)
        print(f"{name}  boxes={len(boxes)}  inside_image={inside}")


if __name__ == "__main__":
    main()