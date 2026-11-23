# ByteTrack vs BoT-SORT on val sequences (#12)

## Setup
- Input: noisy ground truth from noisy_gt.py (jitter 0.10, miss rate 0.10, 0.5 fake boxes per frame, seed 0)
- Data: all 25 val videos (~380,000 GT boxes)
- Trackers: Ultralytics default settings (bytetrack.yaml, botsort.yaml)
- BoT-SORT reads the video frames for camera-motion compensation (gmc_method: sparseOptFlow), no ReID
- Metrics: motmetrics, IoU >= 0.5 counts as a match (own IoU function, motmetrics' iou_matrix breaks on NumPy 2)

## Results (all 25 val videos)
| Tracker | IDF1 (higher better) | MOTA (higher better) | ID switches (lower better) |
|---|---|---|---|
| ByteTrack | 0.593 | 0.822 | 4,870 |
| **BoT-SORT** | **0.793** | **0.876** | **1,104** |

Per-video numbers: results/tracking_val.csv

## Findings
- BoT-SORT is better on every metric: ~4.4x fewer ID switches, IDF1 +0.20
- Likely reason: camera-motion compensation. Drones are tiny (5-30 px), so a small camera shift makes boxes stop overlapping between frames; ByteTrack then starts a new ID
- IDF1 is the key metric for us (does each drone keep one ID?)

## Limitations
- Detections are noisy GT, not real detector output; the real test is #25 (trained detector + tracker)
- Default tracker settings only; no tuning yet
- BoT-SORT is slower, because it analyses every video frame

## Decision
Use BoT-SORT for the next steps (#25).

## How to run
python src/data/to_mot.py --splits val
python src/data/noisy_gt.py
python src/track/run_tracker.py            # tracker_name = "bytetrack"
python src/track/run_tracker.py            # after setting tracker_name = "botsort"
python src/eval/run_eval.py
