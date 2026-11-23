"""Run a tracker on MOT-format detections and save tracks.
Run: python src/track/run_tracker.py
Input:  data/mot/<split>/<seq>/det/<det_name>.txt   (frame,-1,x,y,w,h,conf,-1,-1,-1)
Output: data/mot/<split>/<seq>/tracks/<out_name>.txt (frame,id,x,y,w,h,conf,-1,-1,-1)"""
import sys
import configparser
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

sys.path.append("src/data")
from parse_labels import IMG_W, IMG_H, read_split

# settings
split = "val"
limit = None                       # first N sequences (None = all)
mot_root = Path("data/mot")
video_root = Path("data/TrainVideos")
tracker_name = "botsort"           # "bytetrack" or "botsort"
use_video = True                   # botsort only: read frames for camera-motion compensation
det_name = "yolo"                  # "det" = noisy GT (#11/#12), "yolo" = trained detector (#16)

trackers = {"bytetrack": BYTETracker, "botsort": BOTSORT}
cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]

cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{tracker_name}.yaml")))
out_name = tracker_name if det_name == "det" else f"{tracker_name}_{det_name}"
read_frames = tracker_name == "botsort" and use_video
if tracker_name == "botsort" and not use_video:
    cfg.gmc_method = "none"        # no frames -> no camera-motion compensation

for seq in read_split(split)[:limit]:
    seq_dir = mot_root / split / seq
    det = pd.read_csv(seq_dir / "det" / f"{det_name}.txt", header=None, names=cols)

    # number of frames in the video (so frames with no detections are still sent)
    info = configparser.ConfigParser()
    info.read(seq_dir / "seqinfo.ini")
    n_frames = int(info["Sequence"]["seqLength"])

    tracker = trackers[tracker_name](cfg)     # new tracker for every video
    video = cv2.VideoCapture(str(video_root / f"{seq}.mp4")) if read_frames else None
    rows = []

    for frame in range(1, n_frames + 1):
        d = det[det["frame"] == frame]
        image = video.read()[1] if read_frames else None

        # tracker wants [x1, y1, x2, y2, conf, class]
        boxes = np.zeros((len(d), 6), dtype=np.float32)
        boxes[:, 0] = d["x"]
        boxes[:, 1] = d["y"]
        boxes[:, 2] = d["x"] + d["w"]
        boxes[:, 3] = d["y"] + d["h"]
        boxes[:, 4] = d["conf"]

        tracks = tracker.update(Boxes(boxes, (IMG_H, IMG_W)), image)

        # each track row: [x1, y1, x2, y2, track_id, score, class, idx]
        for t in tracks.reshape(-1, 8):
            x1, y1, x2, y2, track_id, score = t[:6]
            rows.append([frame, int(track_id), x1, y1, x2 - x1, y2 - y1, score, -1, -1, -1])

    if video is not None:
        video.release()

    out = pd.DataFrame(rows, columns=cols)
    out_dir = seq_dir / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{out_name}.txt", header=False, index=False, float_format="%.3f")

    gt = pd.read_csv(seq_dir / "gt" / "gt.txt", header=None)
    print(out_name, seq, "| gt ids:", gt[1].nunique(), "| track ids:", out["id"].nunique())
