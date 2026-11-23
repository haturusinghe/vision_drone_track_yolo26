# Detector + tracker on real detections (#25)

## Pipeline
val videos -> best.pt (yolo26n from #10) -> det/yolo.txt -> BoT-SORT / ByteTrack -> tracks -> run_eval.py

## Setup
- Detector: yolo26n fine-tuned in #10 (best.pt), conf >= 0.1 (low scores kept for the trackers' 2nd matching round), imgsz 640, Mac M1 (MPS)
- Detection speed: ~60 fps on M1 (all 25 val videos in ~5 min)
- Trackers: Ultralytics defaults; BoT-SORT reads video frames for camera-motion compensation
- Metrics: motmetrics, IoU >= 0.5

## Results (25 val videos)
| Tracker | IDF1 | MOTA | ID switches |
|---|---|---|---|
| ByteTrack + detector | 0.587 | 0.806 | 2,587 |
| **BoT-SORT + detector** | **0.810** | **0.851** | **701** |

For comparison, noisy GT input (#12): BoT-SORT IDF1 0.793, MOTA 0.876.

Per-video numbers: results/tracking_val_yolo.csv

## Findings
- BoT-SORT stays clearly better with real detections (~3.7x fewer ID switches)
- IDF1 is slightly higher than with noisy GT: real detector errors are steadier over time than random noise
- MOTA is lower than with noisy GT because of detector false alarms
- Problem videos: MultiUAV-294 (6 drones -> 88 IDs), 193 (17 -> 159), 175 (15 -> 138); they also have far more detections than GT boxes, so false alarms become short fake tracks

## Next steps
- Try a higher new_track_thresh (e.g. 0.5) so only confident boxes start tracks
- Improve the detector on the problem videos (#24)
- Final evaluation on the test split (#28)

## How to run
python src/detect/detect_videos.py
python src/track/run_tracker.py              # tracker_name = "botsort", det_name = "yolo"
python src/eval/run_eval.py                  # tracker_names = ["bytetrack_yolo", "botsort_yolo"]
