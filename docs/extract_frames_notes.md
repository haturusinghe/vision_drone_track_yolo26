# Extract frames (#5)

I wrote `src/data/extract_frames.py` to save frames from the videos as jpg images, so we can train YOLO on them.

It saves every 10th frame (1, 11, 21 and so on). Frame numbers start at 1, same as in the label files, so each image matches its labels. It also stops at the last frame that has labels.

For now I only ran it on the first 3 videos of train and val (`limit = 3`). To run it on all videos, set `limit = None`.

| Split | Videos | Images | Label files |
|---|---|---|---|
| train | 002, 004, 008 | 225 | 225 |
| val | 009, 018, 021 | 223 | 223 |

The numbers match, so every image has a label file. Video 009 gave 73 images instead of 75 because its labels end a bit earlier.

I packed the images and labels into `yolo_frames.tar` and put it on Drive.

Before the real training (#10) we should run it on all the videos, not just 3.
