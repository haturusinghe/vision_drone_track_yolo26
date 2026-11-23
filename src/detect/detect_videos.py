"""Run the trained detector on every video and save detections in MOT format.
Run: python src/detect/detect_videos.py
Output: data/mot/<split>/<seq>/det/yolo.txt  (frame,-1,x,y,w,h,conf,-1,-1,-1)"""
import sys
import time
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

sys.path.append("src/data")
from parse_labels import read_split

# settings
weights = "runs/detect/yolo26n_full_10ep/weights/best.pt"   # model from #10
split = "val"
limit = None                       # first N sequences (None = all)
mot_root = Path("data/mot")
video_root = Path("data/TrainVideos")
conf_min = 0.1                     # keep low scores too (trackers use them in a 2nd matching round)
image_size = 640
device = "mps"                     # Mac GPU ("cpu" if MPS gives errors)
det_name = "yolo"                  # output file name

model = YOLO(weights)
cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]

for seq in read_split(split)[:limit]:
    start = time.time()
    rows = []
    results = model.predict(source=str(video_root / f"{seq}.mp4"), stream=True, conf=conf_min,
                            imgsz=image_size, device=device, verbose=False)

    for frame, r in enumerate(results, start=1):              # frame numbers start at 1 (same as labels)
        for (x1, y1, x2, y2), score in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            rows.append([frame, -1, x1, y1, x2 - x1, y2 - y1, score, -1, -1, -1])

    det = pd.DataFrame(rows, columns=cols)
    out_dir = mot_root / split / seq / "det"
    out_dir.mkdir(parents=True, exist_ok=True)
    det.to_csv(out_dir / f"{det_name}.txt", header=False, index=False, float_format="%.3f")

    print(seq, "| frames:", frame, "| boxes:", len(det), "| time:", round(time.time() - start, 1), "s")
