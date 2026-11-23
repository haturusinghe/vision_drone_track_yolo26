"""Draw tracker output (boxes, IDs, short trails) on test videos and join them into one demo video.
Run: python src/viz/render_demo.py
Output: results/demo/demo_<tracks_name>.mp4"""
from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# settings
split = "test"
clips = [                                   # (video, title shown before the clip)
    ("MultiUAV-245", "Good case: 20 drones, 20 IDs kept"),
    ("MultiUAV-204", "Medium crowd: 30 drones"),
    ("MultiUAV-005", "Crowded scene: 92 drones"),
    ("MultiUAV-281", "Hard case: false alarms create extra IDs"),
]
tracks_name = "botsort_yolo"                # tracks file made by run_tracker.py
mot_root = Path("data/mot")
video_root = Path("data/TrainVideos")
out_dir = Path("results/demo")
frames_per_clip = 750                       # 30 s at 25 fps (whole video) -> 4 clips = 2 min
title_seconds = 2                           # title card before each clip
trail_len = 15                              # how many past positions to draw per drone

palette = [(0, 255, 0), (0, 200, 255), (255, 100, 0), (255, 0, 255), (0, 255, 255),
           (255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 0, 128), (128, 255, 0)]
cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]
out_dir.mkdir(parents=True, exist_ok=True)

# video size and speed from the first clip
first = cv2.VideoCapture(str(video_root / f"{clips[0][0]}.mp4"))
fps = first.get(cv2.CAP_PROP_FPS)
width = int(first.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
first.release()

out_path = out_dir / f"demo_{tracks_name}.mp4"
writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
written = 0

for seq, title in clips:
    # title card
    card = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(card, seq, (30, height // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(card, title, (30, height // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)
    for _ in range(int(title_seconds * fps)):
        writer.write(card)
        written += 1

    # the clip with tracks drawn on it
    tracks = pd.read_csv(mot_root / split / seq / "tracks" / f"{tracks_name}.txt", header=None, names=cols)
    video = cv2.VideoCapture(str(video_root / f"{seq}.mp4"))
    trails = defaultdict(lambda: deque(maxlen=trail_len))    # past centres per track ID
    for f in range(1, frames_per_clip + 1):
        ok, image = video.read()
        if not ok:
            break
        boxes = tracks[tracks["frame"] == f]
        for b in boxes.itertuples():
            color = palette[int(b.id) % len(palette)]
            x1, y1, x2, y2 = int(b.x), int(b.y), int(b.x + b.w), int(b.y + b.h)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
            cv2.putText(image, str(int(b.id)), (x1, max(y1 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            trails[b.id].append((int(b.x + b.w / 2), int(b.y + b.h / 2)))
            pts = list(trails[b.id])
            for p, q in zip(pts[:-1], pts[1:]):
                cv2.line(image, p, q, color, 1)
        label = f"{seq} | frame {f} | tracked: {len(boxes)} | yolo26n + BoT-SORT"
        cv2.putText(image, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
        written += 1
    video.release()
    print("added:", seq)

writer.release()
print("saved:", out_path, "|", round(written / fps / 60, 1), "min |", round(out_path.stat().st_size / 1e6, 1), "MB")
