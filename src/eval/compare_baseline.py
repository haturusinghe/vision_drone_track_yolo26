"""Compare the zero-shot models (#9) with the trained model (#10) on the same frames.
Run: python src/eval/compare_baseline.py
Output: results/baseline_compare.csv"""
from pathlib import Path
import numpy as np
import pandas as pd
from ultralytics import YOLO

# settings
image_folder = Path("data/yolo/images/val")
label_folder = Path("data/yolo/labels/val")
baseline_videos = ["MultiUAV-009", "MultiUAV-018", "MultiUAV-021"]   # the 3 videos used in #9
step = 11                                   # #9 took every 11th frame of these videos
models = {
    "zero-shot yolo26s (#9)": "yolo26s.pt",
    "zero-shot yolo26n": "yolo26n.pt",
    "trained yolo26n (#10)": "runs/detect/yolo26n_full_10ep/weights/best.pt",
}
conf_min = 0.25                             # same cut-off as #9
iou_min = 0.5                               # a box is correct if it overlaps a real drone by >= 50%
device = "cpu"
img_w, img_h = 640, 512
out_file = Path("results/baseline_compare.csv")


def iou(a, b):
    """IoU between two boxes [x1, y1, x2, y2]."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_gt(image_path):
    """Read a YOLO label file and return boxes in pixels [x1, y1, x2, y2]."""
    label_file = label_folder / image_path.name.replace(".jpg", ".txt")
    boxes = []
    for line in label_file.read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append([(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h])
    return boxes


# frame sets: the 21 frames from #9, and all val frames
all_frames = sorted(image_folder.glob("*.jpg"))
baseline_frames = [p for p in all_frames if p.name.rsplit("_", 1)[0] in baseline_videos][::step]
frame_sets = {"#9 frames": baseline_frames, "all val frames": all_frames}

rows = []
for model_name, weights in models.items():
    model = YOLO(weights)
    for set_name, frames in frame_sets.items():
        tp = fp = fn = 0
        for i in range(0, len(frames), 8):                       # predict in chunks to save memory
            results = model.predict([str(p) for p in frames[i:i + 8]], conf=conf_min,
                                    device=device, verbose=False)
            for path, r in zip(frames[i:i + 8], results):
                gt = load_gt(path)
                pred = r.boxes.xyxy.tolist()                      # any class counts (zero-shot has no "drone")
                used = set()
                for p in pred:                                    # match each box to its best free real drone
                    scores = [iou(p, g) if j not in used else 0 for j, g in enumerate(gt)]
                    best = int(np.argmax(scores)) if scores else -1
                    if best >= 0 and scores[best] >= iou_min:
                        used.add(best)
                        tp += 1
                    else:
                        fp += 1
                fn += len(gt) - len(used)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        rows.append([model_name, set_name, len(frames), tp + fn, tp + fp, tp, fp, fn, round(precision, 3), round(recall, 3)])
        print(f"{model_name:24s} | {set_name:15s} | frames {len(frames):5d} | found {tp:6d} of {tp + fn:6d} | P {precision:.3f} | R {recall:.3f}")

table = pd.DataFrame(rows, columns=["model", "frames_set", "frames", "real_drones", "boxes", "tp", "fp", "fn", "precision", "recall"])
out_file.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out_file, index=False)
print("saved:", out_file)
