from pathlib import Path
import tarfile                                # packs files into one .tar
import cv2                                    # reads videos and saves images
from parse_labels import load_labels, last_labeled_frame, read_split, sampled_frames

splits = ["train", "val"]
step = 10                                     # every 10th frame
limit = None                                     # first 3 sequences per split (None = all)
out_root = Path("data/yolo")
tar_path = Path("data/yolo_frames.tar")

#extract frames
for split in splits:
    out_folder = out_root / "images" / split
    out_folder.mkdir(parents=True, exist_ok=True)

    for seq in read_split(split)[:limit]:     # sequence names from configs/split_<split>.txt
        labels = load_labels(f"data/TrainLabels/{seq}.txt")
        last = last_labeled_frame(labels)
        frames = sampled_frames(last, step)   # 1, 11, 21, ... (same as to_yolo.py)

        video = cv2.VideoCapture(f"data/TrainVideos/{seq}.mp4")
        for f in range(1, last + 1):          # frame numbers start at 1
            ok, image = video.read()
            if not ok:
                break
            if f in frames:
                cv2.imwrite(str(out_folder / f"{seq}_{f:05d}.jpg"), image)
        video.release()

        print(split, seq, len(frames), "frames")
with tarfile.open(tar_path, "w") as tar:
    tar.add(out_root / "images", arcname="images")
    if (out_root / "labels").exists():
        tar.add(out_root / "labels", arcname="labels")

print("packed:", tar_path)