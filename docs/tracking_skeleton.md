# Noisy-GT generator and tracker runner (#11)

## Pipeline
labels -> to_mot.py (gt.txt) -> noisy_gt.py (det.txt) -> run_tracker.py (tracks/bytetrack.txt)

## noisy_gt.py
Makes fake detector output from ground truth, so trackers can be tested without the detector.
- jitter 0.10: shifts/resizes boxes by ~10% of their size (scales with box size; drones are 5-30 px)
- miss_rate 0.10: drops 10% of boxes (missed drones)
- fp_per_frame 0.5: adds fake boxes at random places, with lower confidence
- IDs removed (-1), confidence added; seed 0 for reproducibility

## run_tracker.py
Feeds det.txt frame by frame into Ultralytics ByteTrack (bytetrack.yaml defaults) and saves tracks in MOT format.
Every frame is sent, including frames with no detections; a new tracker is made for each video.

## Sanity check (3 val videos)
| Video | GT IDs | Track IDs, zero noise | Track IDs, default noise |
|---|---|---|---|
| MultiUAV-009 | 43 | 49 | 79 |
| MultiUAV-018 | 5 | 5 | 8 |
| MultiUAV-021 | 5 | 5 | 6 |

- Zero noise: 018 and 021 are perfect, so the runner is correct
- MultiUAV-009 gets extra IDs even with perfect boxes (crowded, edge-cut drones): a tracker limit to study in #12
- Fake boxes are mostly filtered out (they never form tracks)

## How to run
python src/data/to_mot.py --splits val --limit 3
python src/data/noisy_gt.py
python src/track/run_tracker.py

## Next (#12)
Compare ByteTrack vs BoT-SORT with proper metrics (MOTA, IDF1, ID switches) on all val sequences.
