import cv2                                    # reads/writes videos, draws boxes
import pandas as pd                           # reads the boxes file

seq = "MultiUAV-002"
boxes_path = f"data/TrainLabels/{seq}.txt"    # labels now; later a detections or tracks file
out_path = f"results/render_{seq}.mp4"

#read boxes: first 6 columns are frame, id, x, y, w, h (MOT format) ---
labels = pd.read_csv(boxes_path, header=None, usecols=range(6),
                     names=["frame", "id", "x", "y", "w", "h"])

# Input vidoe
video = cv2.VideoCapture(f"data/TrainVideos/{seq}.mp4")
fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

#outpput video
codec = cv2.VideoWriter_fourcc(*"mp4v")       # .mp4 format
writer = cv2.VideoWriter(out_path, codec, fps, (width, height))

f = 0
while True:
    ok, image = video.read()
    if not ok:                                # no more frames
        break
    f += 1                                    # frame number, starts at 1 like the labels

    boxes = labels[labels.frame == f]         # boxes for this frame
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