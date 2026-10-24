"""Load Anti-UAV MultiUAV labels. Raw format: frame,id,x,y,w,h,f1,f2,f3
(x,y = top-left corner in pixels, frames are 1-based)."""
from pathlib import Path

import pandas as pd

COLS = ["frame", "id", "x", "y", "w", "h", "f1", "f2", "f3"]
IMG_W, IMG_H = 640, 512

def read_split(name, cfg="configs"):
    """Sequence IDs of a split ('train', 'val' or 'test')."""
    return [l.strip() for l in (Path(cfg) / f"split_{name}.txt").read_text().splitlines() if l.strip()]


def clip_boxes(df, img_w=IMG_W, img_h=IMG_H):
    """Clip xywh boxes to the image. Boxes left with no area are dropped. Returns a copy."""
    df = df.copy()
    x1, y1 = df.x.clip(lower=0), df.y.clip(lower=0)
    x2, y2 = (df.x + df.w).clip(upper=img_w), (df.y + df.h).clip(upper=img_h)
    df["x"], df["y"], df["w"], df["h"] = x1, y1, x2 - x1, y2 - y1
    return df[(df.w > 0) & (df.h > 0)]


def sampled_frames(last_frame, step=10):
    """1-based frame numbers used for training: 1, 1+step, ... up to last_frame.
    extract_frames.py and to_yolo.py must both use this, so images and labels match."""
    return list(range(1, last_frame + 1, step))

def load_labels(path):
    """Read one label file into a DataFrame with named columns. Raises on bad shape."""
    path = Path(path)
    df = pd.read_csv(path, header=None, sep=",")
    if df.shape[1] != len(COLS):  # fall back to whitespace/comma mix
        df = pd.read_csv(path, header=None, sep=r"[,\s]+", engine="python")
    if df.shape[1] != len(COLS):
        raise ValueError(f"{path.name}: {df.shape[1]} columns, expected {len(COLS)}")
    df.columns = COLS
    df = df.astype({"frame": int, "id": int})
    if (df.frame < 1).any():
        raise ValueError(f"{path.name}: frame index < 1 (expected 1-based)")
    return df


def list_sequences(data_root="data"):
    """Sequence IDs that have both a video and a label file, sorted."""
    root = Path(data_root)
    vids = {p.stem for p in (root / "TrainVideos").glob("*.mp4")}
    labs = {p.stem for p in (root / "TrainLabels").glob("*.txt")}
    return sorted(vids & labs)


def load_all(data_root="data"):
    """Dict seq_id -> DataFrame for every sequence."""
    root = Path(data_root)
    return {s: load_labels(root / "TrainLabels" / f"{s}.txt") for s in list_sequences(root)}


def last_labeled_frame(df):
    """Frames after this have no labels. Do not use them for training or evaluation."""
    return int(df.frame.max())


if __name__ == "__main__":
    seqs = load_all()
    rows = sum(len(d) for d in seqs.values())
    print(f"parsed {len(seqs)} sequences, {rows} label rows")