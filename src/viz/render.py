import sys
import cv2                                    # reads/writes videos, draws boxes
sys.path.append("src/data")                   # lets us use the teammate's label reader
from parse_labels import load_labels

seq = "MultiUAV-002"
out_path = f"results/render_{seq}.mp4"

# Reading all labels
labels = load_labels(f"data/TrainLabels/{seq}.txt")

# Input video
video = cv2.VideoCapture(f"data/TrainVideos/{seq}.mp4")
fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

# output vidoe 
codec = cv2.VideoWriter_fourcc(*"mp4v")       # .mp4 format
writer = cv2.VideoWriter(out_path, codec, fps, (width, height))

# checking all the frame 
f = 0
while True:
    ok, image = video.read()
    if not ok:                                # no more frames
        break
    f += 1                                    # frame number, starts at 1 like the labels

    boxes = labels[labels.frame == f]         # labels for this frame
    for b in boxes.itertuples():
        x1, y1 = int(b.x), int(b.y)
        x2, y2 = int(b.x + b.w), int(b.y + b.h)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(image, str(b.id), (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    writer.write(image)                       # add this frame to the new video

video.release()
writer.release()
print("frames written:", f)
print("saved:", out_path)