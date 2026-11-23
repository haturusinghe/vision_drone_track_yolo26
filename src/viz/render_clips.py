"""Draw tracker output (boxes, IDs, short trails) on videos to make demo clips.
Run: python src/viz/render_demo.py
Output: results/demo/<seq>_<tracks_name>.mp4"""
from collections import defaultdict, deque
from pathlib import Path
import cv2
import pandas as pd

# settings
split = "test"
videos = ["MultiUAV-245", "MultiUAV-005", "MultiUAV-281"]   # good / crowded / hard (false alarms)
tracks_name = "botsort_yolo"                # tracks file made by run_tracker.py
mot_root = Path("data/mot")
video_root = Path("data/TrainVideos")
out_dir = Path("results/demo")
n_frames = 300                              # 12 s at 25 fps (keeps files small)
trail_len = 15                              # how many past positions to draw per drone

palette = [(0, 255, 0), (0, 200, 255), (255, 100, 0), (255, 0, 255), (0, 255, 255),
           (255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 0, 128), (128, 255, 0)]
cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]
out_dir.mkdir(parents=True, exist_ok=True)

for seq in videos:
    tracks = pd.read_csv(mot_root / split / seq / "tracks" / f"{tracks_name}.txt", header=None, names=cols)
    video = cv2.VideoCapture(str(video_root / f"{seq}.mp4"))
    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = out_dir / f"{seq}_{tracks_name}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    trails = defaultdict(lambda: deque(maxlen=trail_len))    # past centres per track ID
    written = 0
    for f in range(1, n_frames + 1):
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
        label = f"{seq} | frame {f} | drones tracked: {len(boxes)} | yolo26n + BoT-SORT"
        cv2.putText(image, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
        written += 1

    video.release()
    writer.release()
    print(seq, "| frames:", written, "| saved:", out_path, "|", round(out_path.stat().st_size / 1e6, 1), "MB")
