# Autonomous Vision Drone Tracking

Detect and track many small drones in thermal video, in real time.
Project of the Data Science Club ELTE.

**Pipeline:** thermal video → YOLO26n drone detector (fine-tuned) → BoT-SORT tracker → drone tracks with IDs

## Demo
- **2-minute demo video** (4 test videos: good, medium crowd, crowded, hard case): [https://drive.google.com/drive/folders/1GC8Eat064baDHYGEjs2Lc9DDwoNB58I_](https://drive.google.com/drive/folders/1GC8Eat064baDHYGEjs2Lc9DDwoNB58I_)
- Short clips in this repo (12 s each, test videos):
  - `results/demo/MultiUAV-245_botsort_yolo.mp4`: good case, 20 drones, 20 IDs kept
  - `results/demo/MultiUAV-005_botsort_yolo.mp4`: crowded scene, 92 drones
  - `results/demo/MultiUAV-281_botsort_yolo.mp4`: hard case, false alarms create extra IDs

Each drone gets its own colour and ID, with a short trail of where it flew.

## Final results (test split: 25 unseen videos)

| Detection (yolo26n) | Val | **Test** |
|---|---|---|
| Precision | 0.934 | **0.864** |
| Recall | 0.923 | **0.863** |
| mAP50 | 0.946 | **0.892** |
| mAP50-95 | 0.535 | **0.435** |

| Tracking (detector + BoT-SORT) | Val | **Test** |
|---|---|---|
| IDF1 | 0.810 | **0.705** |
| MOTA | 0.851 | **0.719** |
| ID switches | 701 | **2,262** |

- **Training matters:** the pretrained model without training found ~3% of drones; the trained model finds 98% on the same frames
- **BoT-SORT beats ByteTrack:** ~4x fewer ID switches (camera-motion compensation helps with tiny drones)
- **Real time:** 60-67 fps for detector + tracker on a MacBook Air M1 GPU (videos are 25 fps)

## Data
- MultiUAV thermal videos, 640x512, 25 fps, many small drones (5-30 px)
- 200 videos split **by video**: 150 train / 25 val / 25 test (no frames of one video in two splits)
- Every 10th frame used for detection training: 11,393 train, 1,889 val, 1,875 test frames
- Known label issue: see `docs/data_notes.md`

## How to run

Setup (conda environment `drone`, Python 3.11):

    conda activate drone
    pip install -r requirements.txt

1. Prepare data (labels, frames, MOT ground truth):

    python src/data/to_yolo.py --splits train val test
    python src/data/extract_frames.py
    python src/data/to_mot.py --splits val test

2. Train the detector (Google Colab, T4 GPU): open `notebooks/train_colab.ipynb` and run the cells in order

3. Detect, track and evaluate (set `split` at the top of each script):

    python src/detect/detect_videos.py
    python src/track/run_tracker.py
    python src/eval/run_eval.py

4. Demo videos:

    python src/viz/render_clips.py
    python src/viz/render_demo.py

Trained weights (`best.pt`, 5 MB) are not in git; ask the team for the Google Drive link.

## Repository structure

    configs/      data config and fixed splits
    docs/         notes for each step (start with docs/final_report.md)
    notebooks/    Colab training notebook
    results/      metrics (CSV), figures, demo clips, experiments.md
    src/data/     parsing, frame extraction, YOLO/MOT conversion, noisy-GT generator
    src/detect/   training timing, video detection
    src/track/    tracker runner (ByteTrack, BoT-SORT)
    src/eval/     tracking metrics, baseline comparison, speed benchmark
    src/viz/      ground-truth and demo video rendering

## Notes for each step
| Step | Notes |
|---|---|
| Zero-shot baseline | `docs/zero_shot_baseline.md` |
| First training (#10) | `results/experiments.md`, `notebooks/train_colab.ipynb` |
| Tracker skeleton (#11) | `docs/tracking_skeleton.md` |
| ByteTrack vs BoT-SORT (#12) | `docs/tracker_comparison.md` |
| Trained vs zero-shot (#23) | `docs/baseline_comparison.md` |
| Detector + tracker (#25) | `docs/detector_tracker.md` |
| Speed (#26) | `docs/speed_benchmark.md` |
| Final test (#28) | `docs/final_test.md` |
| Data notes (#30) | `docs/data_notes.md` |

## Limitations and future work
- Main failure: detector false alarms become short fake tracks (e.g. MultiUAV-281: 20 drones, 358 IDs)
- Only 10 training epochs (mAP50-95 was still rising), one model size, image size 640
- Next: higher BoT-SORT `new_track_thresh`, more epochs, larger image size (1024) for tiny drones, larger model
