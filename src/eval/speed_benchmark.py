"""Measure speed (frames per second) of detector only, and detector + tracker, on real videos.
Run: python src/eval/speed_benchmark.py
Output: results/speed_benchmark.csv"""
import time
from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

# settings
weights = "runs/detect/yolo26n_full_10ep/weights/best.pt"
video_root = Path("data/TrainVideos")
videos = ["MultiUAV-009", "MultiUAV-048"]   # few drones vs crowded (~35 drones)
n_frames = 300                              # frames timed per video
warmup = 20                                 # first frames not timed (GPU warm-up)
devices = ["mps", "cpu"]                    # Mac GPU and CPU
modes = ["detector only", "bytetrack", "botsort"]
conf_min = 0.1
image_size = 640
out_file = Path("results/speed_benchmark.csv")

trackers = {"bytetrack": BYTETracker, "botsort": BOTSORT}
rows = []

for device in devices:
    model = YOLO(weights)
    for mode in modes:
        for seq in videos:
            tracker = None
            if mode in trackers:
                cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{mode}.yaml")))
                tracker = trackers[mode](cfg)

            video = cv2.VideoCapture(str(video_root / f"{seq}.mp4"))
            det_time = 0.0
            track_time = 0.0
            timed = 0

            for i in range(warmup + n_frames):
                ok, frame = video.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                result = model.predict(frame, conf=conf_min, imgsz=image_size, device=device, verbose=False)[0]
                t1 = time.perf_counter()
                if tracker is not None:
                    tracker.update(result.boxes.cpu().numpy(), frame)
                t2 = time.perf_counter()
                if i >= warmup:                     # skip warm-up frames
                    det_time += t1 - t0
                    track_time += t2 - t1
                    timed += 1
            video.release()

            total = det_time + track_time
            fps = timed / total
            rows.append([device, mode, seq, timed, round(1000 * det_time / timed, 1), round(1000 * track_time / timed, 1), round(fps, 1)])
            print(f"{device:4s} | {mode:13s} | {seq} | detector {1000 * det_time / timed:6.1f} ms | tracker {1000 * track_time / timed:5.1f} ms | {fps:5.1f} fps")

table = pd.DataFrame(rows, columns=["device", "mode", "video", "frames", "detector_ms", "tracker_ms", "fps"])
out_file.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out_file, index=False)
print("saved:", out_file)
