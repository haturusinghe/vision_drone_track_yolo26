# Data notes and known issues (#30)

## Duplicate labels in MultiUAV-256 (train split)
- Frames 1-97: every drone is labelled twice with two different IDs (frame 1 has 40 IDs for ~20 drones); 1,940 duplicate boxes in total
- MultiUAV-265 has 1 duplicate box
- Both videos are in the train split, so no evaluation results are affected
- Ultralytics removes exact duplicate boxes during training ("duplicate labels removed" in the log)
- The original label files are kept unchanged (source data)

## Making tar files on macOS
macOS adds hidden `._` files to tar archives. Make tars without them:

    cd data/yolo && COPYFILE_DISABLE=1 tar -cf ../yolo_kaggle.tar images labels

## Two label-alignment checks
- `src/data/align_check.py`: contrast of the box interior vs the ring around it, for different frame offsets and pixel shifts; a peak at 0 / (0, 0) means labels and video are aligned
- `src/data/align_check2.py`: for each label box, finds the bright blob in the image and measures blob centre minus label centre
- They are different methods, so both are kept

## Issue numbers
GitHub numbers 13-21 were used by pull requests, so issues titled "Issue 13" to "Issue 21" have the real numbers #22 to #30.

| Title | Real # |
|---|---|
| Issue 13: cloud training setup and frame sampling | #22 |
| Issue 14: first model vs zero-shot baseline | #23 |
| Issue 15: improve small-drone detection | #24 |
| Issue 16: tracker on real detections | #25 |
| Issue 17: real-time speed benchmark | #26 |
| Issue 18: trajectory prediction (optional) | #27 |
| Issue 19: final test-set evaluation | #28 |
| Issue 20: demo, README and final report | #29 |
| Issue 21: repo cleanup | #30 |

Note: some early commit messages and PR titles say "#16" for the tracker work; the real issue is #25.
