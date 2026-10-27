import os
import random
import cv2
import numpy as np
import pandas as pd

# settings
n_videos = 10
seed = 0
out_path = "results/figures/gt_montage.jpg"

# list all sequence names
names = []
for file in os.listdir("data/TrainLabels"):
    names.append(file.replace(".txt", ""))
names.sort()

# pick 10 random sequences
random.seed(seed)
picked = random.sample(names, n_videos)

tiles = []
for seq in picked:
    # read labels
    labels = pd.read_csv("data/TrainLabels/" + seq + ".txt", header=None, usecols=range(6))
    labels.columns = ["frame", "id", "x", "y", "w", "h"]

    # pick a random frame that has labels
    last = int(labels["frame"].max())
    f = random.randint(1, last)

    # read the video until frame f
    video = cv2.VideoCapture("data/TrainVideos/" + seq + ".mp4")
    for i in range(f):
        ok, image = video.read()
    video.release()

    # draw boxes of frame f
    boxes = labels[labels["frame"] == f]
    for b in boxes.itertuples():
        x1 = int(b.x)
        y1 = int(b.y)
        x2 = int(b.x + b.w)
        y2 = int(b.y + b.h)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)

    # write name and frame number
    text = seq + " f" + str(f)
    cv2.putText(image, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # make it smaller and keep it
    small = cv2.resize(image, (320, 256))
    tiles.append(small)
    print(seq, "frame", f, "boxes", len(boxes))

# make 2 rows of 5 images
row1 = np.hstack(tiles[0:5])
row2 = np.hstack(tiles[5:10])
montage = np.vstack([row1, row2])

# save
os.makedirs("results/figures", exist_ok=True)
cv2.imwrite(out_path, montage)
print("saved:", out_path)