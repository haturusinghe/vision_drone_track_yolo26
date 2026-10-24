"""Day 1 data checks (issue #1). Run: python src/data/day1_checks.py --data data"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

COLS = ["frame", "id", "x", "y", "w", "h", "f1", "f2", "f3"]


def read_labels(path):
    df = pd.read_csv(path, header=None, sep=r"[,\s]+", engine="python")
    if df.shape[1] != len(COLS):
        raise ValueError(f"{path.name}: {df.shape[1]} columns, expected {len(COLS)}")
    df.columns = COLS
    return df


def count_frames_exact(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--exact", action="store_true",
                    help="decode mismatching videos to count real frames (slower)")
    args = ap.parse_args()

    root = Path(args.data)
    vids = {p.stem: p for p in (root / "TrainVideos").glob("*.mp4")}
    labs = {p.stem: p for p in (root / "TrainLabels").glob("*.txt")}

    print("== 1. Names and counts ==")
    print(f"videos: {len(vids)}  labels: {len(labs)}")
    print("videos without labels:", sorted(set(vids) - set(labs)))
    print("labels without videos:", sorted(set(labs) - set(vids)))

    rows, all_flags, all_boxes = [], set(), []
    for seq in sorted(set(vids) & set(labs)):
        df = read_labels(labs[seq])
        cap = cv2.VideoCapture(str(vids[seq]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        all_flags |= set(map(tuple, df[["f1", "f2", "f3"]].drop_duplicates().values.tolist()))
        all_boxes.append(df[["w", "h"]])
        per_frame = df.groupby("frame").size()
        oob = ((df.x < 0) | (df.y < 0) | (df.x + df.w > W) | (df.y + df.h > H)).sum()
        rows.append(dict(
            seq=seq, fps=fps, video_frames=nframes, W=W, H=H,
            label_min_frame=df.frame.min(), label_max_frame=df.frame.max(),
            label_rows=len(df), unique_ids=df.id.nunique(),
            max_targets=per_frame.max(), out_of_bounds_boxes=int(oob),
            nonpositive_boxes=int(((df.w <= 0) | (df.h <= 0)).sum()),
        ))

    s = pd.DataFrame(rows)
    s["frame_diff"] = s.video_frames - s.label_max_frame

    if args.exact:
        bad = s.frame_diff != 0
        s.loc[bad, "decoded_frames"] = [count_frames_exact(vids[q]) for q in s.loc[bad, "seq"]]

    print("\n== 2. fps / resolution / length ==")
    print("fps values:", s.fps.round(2).value_counts().to_dict())
    print("resolutions:", s.groupby(["W", "H"]).size().to_dict())
    print("video frames: min", s.video_frames.min(), "median", s.video_frames.median(),
          "max", s.video_frames.max())

    print("\n== 3. Video frames vs label max frame ==")
    print("min label frame values:", s.label_min_frame.value_counts().to_dict(), "(1 = 1-based)")
    print("frame_diff counts (video - label max):", s.frame_diff.value_counts().to_dict())
    mism = s[s.frame_diff != 0]
    if len(mism):
        print(mism[["seq", "video_frames", "label_max_frame", "frame_diff"]
                   + (["decoded_frames"] if args.exact else [])].to_string(index=False))

    print("\n== 4. Flags ==")
    print("distinct (f1,f2,f3) combinations:", sorted(all_flags))

    print("\n== 5. Boxes ==")
    b = pd.concat(all_boxes)
    print(b.describe().loc[["min", "50%", "max"]].round(1).to_string())
    print("total label rows:", int(s.label_rows.sum()))
    print("max simultaneous targets in one frame:", int(s.max_targets.max()))
    print("boxes outside image bounds:", int(s.out_of_bounds_boxes.sum()),
          "| non-positive boxes:", int(s.nonpositive_boxes.sum()))

    out = Path("results/day1_per_video.csv")
    out.parent.mkdir(exist_ok=True)
    s.to_csv(out, index=False)
    print(f"\nper-video table saved to {out}")


if __name__ == "__main__":
    main()