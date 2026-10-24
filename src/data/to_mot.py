"""Export GT in MOT format. Run: python src/data/to_mot.py --limit 3
Output: data/mot/<split>/<seq>/gt/gt.txt  (frame,id,x,y,w,h,1,1,1) + seqinfo.ini"""
import argparse
from pathlib import Path

import cv2

from parse_labels import IMG_H, IMG_W, clip_boxes, load_labels, read_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/mot")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only first N sequences per split")
    args = ap.parse_args()

    for split in args.splits:
        for seq in read_split(split)[: args.limit]:
            df = clip_boxes(load_labels(Path(args.data) / "TrainLabels" / f"{seq}.txt"))
            df = df.sort_values(["frame", "id"])
            gt = df[["frame", "id", "x", "y", "w", "h"]].copy()
            gt["c1"] = gt["c2"] = gt["c3"] = 1

            seq_dir = Path(args.out) / split / seq
            (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
            gt.to_csv(seq_dir / "gt" / "gt.txt", header=False, index=False, float_format="%.3f")

            cap = cv2.VideoCapture(str(Path(args.data) / "TrainVideos" / f"{seq}.mp4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            (seq_dir / "seqinfo.ini").write_text(
                f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=25\nseqLength={n}\n"
                f"imWidth={IMG_W}\nimHeight={IMG_H}\nimExt=.jpg\n")
        print(f"{split}: done")


if __name__ == "__main__":
    main()