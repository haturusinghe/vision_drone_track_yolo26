# Final test-set evaluation (#28)

## Rules
- Run once, after all choices were frozen on val: best.pt from #10, BoT-SORT with default settings (#12, #25)
- Test split: 25 videos never used for training, choices or tuning
- Test data made the same way as train/val (every 10th frame): 1,875 frames, 45,145 drones

## Detection (yolo26n, best.pt from #10)
| Metric | Val | Test |
|---|---|---|
| Precision | 0.934 | **0.864** |
| Recall | 0.923 | **0.863** |
| mAP50 | 0.946 | **0.892** |
| mAP50-95 | 0.535 | **0.435** |

## Tracking (detector + BoT-SORT, 25 full test videos)
| Metric | Val | Test |
|---|---|---|
| IDF1 | 0.810 | **0.705** |
| MOTA | 0.851 | **0.719** |
| ID switches | 701 | **2,262** |

Per-video numbers: results/tracking_test_yolo.csv

## Findings
- Test scores are lower than val, as expected: val was used for choices, test was unseen
- Detection still finds 86% of drones in new videos (zero-shot found ~3%)
- Box precision on tiny drones generalises least (mAP50-95 -0.10)
- Tracking drops more than detection, because detection errors also break tracks
- Main failure: false alarms become many short fake tracks (MultiUAV-281: 20 drones -> 358 IDs; 286: 20 -> 319; 070: 35 -> 316; 267: 14 -> 261)
- Many videos track almost perfectly (MultiUAV-245: 20 -> 20 IDs; 255: 20 -> 21)

## Future work
- Raise BoT-SORT new_track_thresh so weak boxes cannot start tracks
- Improve the detector: more epochs, larger image size, larger model (#24)

## How to reproduce
1. Test data: `python src/data/to_yolo.py --splits test`, run `src/data/extract_frames.py` with splits = ["test"], `python src/data/to_mot.py --splits test`
2. Detection: model.val(data="configs/yolo_data.yaml", split="test")
3. Tracking: set split = "test" in detect_videos.py, run_tracker.py, run_eval.py, then run them in that order

## Figures
![PR curve](../results/figures/final_test/BoxPR_curve.png)
![Confusion matrix](../results/figures/final_test/confusion_matrix.png)
![Ground truth](../results/figures/final_test/val_batch0_labels.jpg)
![Predictions](../results/figures/final_test/val_batch0_pred.jpg)
