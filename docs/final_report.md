# Final report: Autonomous Vision Drone Tracking

Data Science Club ELTE, November 2026

## 1. Goal
Detect and track many small drones in thermal video, in real time, and keep one ID per drone over time.

## 2. Data
- MultiUAV thermal videos: 640x512 pixels, 25 fps, up to ~90 drones per video; drones are tiny (5-30 px)
- 200 videos, split by video: 150 train, 25 val, 25 test
  - Splitting by video (not by frame) stops near-identical frames of one video from leaking into val or test
- Detection data: every 10th frame (11,393 train, 1,889 val, 1,875 test frames)
- Tracking data: full videos with ground-truth IDs in MOT format
- Label quality was checked visually and with two alignment checks; one train video (MultiUAV-256) has duplicate labels in frames 1-97 (see docs/data_notes.md)

## 3. Method

    thermal video -> YOLO26n detector -> detections (boxes + scores) -> BoT-SORT tracker -> tracks with IDs

- **Detector:** YOLO26n (Ultralytics 8.4.190), pretrained on COCO and fine-tuned on our frames with one class, "drone"
- **Tracker:** BoT-SORT with default settings; it reads the video frames for camera-motion compensation
- **Metrics:** detection with precision, recall, mAP50 and mAP50-95; tracking with IDF1 (one ID per drone), MOTA (misses, false alarms and ID switches together) and ID switches

## 4. Steps and results

### 4.1 Zero-shot baseline (#9)
The COCO-pretrained model has no "drone" class. On 21 val frames it found 5 of 147 drones (~3%), calling them "kite".

### 4.2 First training (#10)
- One epoch on a MacBook Air M1 took ~40 minutes, so training moved to Google Colab (T4 GPU)
- 10 epochs on the full train split took 34.6 minutes
- Val: precision 0.934, recall 0.923, mAP50 0.946, mAP50-95 0.535
- mAP50-95 was still rising at the last epoch, so longer training should help

### 4.3 Fair comparison with the baseline (#23)
Same 21 frames, same scoring (confidence 0.25, IoU >= 0.5):

| Model | Recall on the 21 frames | Recall on all val frames |
|---|---|---|
| Zero-shot yolo26s | 0.034 | 0.012 |
| Zero-shot yolo26n | 0.163 | 0.029 |
| **Trained yolo26n** | **0.980** | **0.936** |

Training is what makes the difference; model size barely matters without it.

### 4.4 Choosing a tracker (#11, #12)
- A noisy-ground-truth generator (box jitter, missed drones, fake boxes) tests trackers separately from the detector
- On all 25 val videos with noisy ground truth: BoT-SORT IDF1 0.793 vs ByteTrack 0.593; ID switches 1,104 vs 4,870
- BoT-SORT was chosen. Camera-motion compensation matters because drones are tiny: a small camera shift means boxes no longer overlap between frames

### 4.5 Detector + tracker on real detections (#25)
On 25 val videos: BoT-SORT IDF1 0.810, MOTA 0.851, 701 ID switches (ByteTrack: 0.587, 0.806, 2,587). The choice held with real detections.

### 4.6 Speed (#26)
- MacBook Air M1 GPU: 60-67 fps for detector + BoT-SORT, faster than the videos' 25 fps, so real time
- The detector takes ~13 ms per frame; BoT-SORT adds only 2-4 ms
- CPU only: 17.5-21 fps, just below real time

### 4.7 Final test (#28)
Run once on the 25 unseen test videos, with the model and tracker settings frozen:

| | Val | **Test** |
|---|---|---|
| Detection precision | 0.934 | **0.864** |
| Detection recall | 0.923 | **0.863** |
| Detection mAP50 | 0.946 | **0.892** |
| Detection mAP50-95 | 0.535 | **0.435** |
| Tracking IDF1 | 0.810 | **0.705** |
| Tracking MOTA | 0.851 | **0.719** |
| ID switches | 701 | **2,262** |

Test is lower than val, as expected, because val was used to make choices. The detector still finds 86% of drones in new videos.

## 5. What works and what does not
- **Works well:** many videos track almost perfectly (MultiUAV-245: 20 drones, 20 IDs; MultiUAV-255: 20 drones, 21 IDs)
- **Main failure:** detector false alarms become many short fake tracks (MultiUAV-281: 20 drones, 358 IDs; MultiUAV-286: 20 drones, 319 IDs)
- **Weakest detection metric:** mAP50-95. The model finds drones, but tight boxes on tiny drones are harder

## 6. Limitations
- Only 10 training epochs, one model size (nano), one image size (640)
- Default tracker settings, no tuning
- Evaluation covers one dataset (MultiUAV thermal)

## 7. Future work
1. Raise BoT-SORT `new_track_thresh` so weak boxes cannot start tracks (targets the main failure)
2. Train longer, and try image size 1024 and a larger model (#24)
3. Trajectory prediction from the tracks (#27)

## 8. Lessons from the process
- Split data by video and keep the test set untouched until the end
- Reproduce a baseline exactly before comparing against it (#23 reproduced #9: 5 of 147)
- Test tracking separately from detection with noisy ground truth, then with real detections
- Free cloud GPUs (Colab, Kaggle) make training possible without a strong laptop
- On macOS, make tar files with `COPYFILE_DISABLE=1` to avoid hidden `._` files

## Demo
- 2-minute demo video: https://drive.google.com/drive/folders/1GC8Eat064baDHYGEjs2Lc9DDwoNB58I_
- Short clips: `results/demo/`

## Where to find the details
Step notes are in `docs/`, all runs are listed in `results/experiments.md`, and per-video numbers are in the CSV files in `results/`.
