# Real-time speed benchmark (#26)

## Setup
- Model: yolo26n trained in #10 (best.pt), imgsz 640, conf >= 0.1
- Videos: MultiUAV-009 (few drones) and MultiUAV-048 (crowded, ~35 drones); 300 timed frames each, first 20 frames skipped (warm-up)
- One frame at a time (like a live camera); video decoding is not included in the timing
- Hardware: MacBook Air M1 (MPS GPU and CPU); Colab T4 number from #10
- Code: `python src/eval/speed_benchmark.py`

## Results (frames per second; videos are 25 fps)
| Device | Detector only | + ByteTrack | + BoT-SORT | Real time? |
|---|---|---|---|---|
| M1 GPU (MPS) | 75-81 | 70-72 | **60-67** | yes (~2.5x faster than needed) |
| M1 CPU | 20-21 | ~20 | 17.5-18 | no (just below 25 fps) |
| Colab T4 (#10, detector only) | ~200 | - | - | yes |

Per-video numbers: results/speed_benchmark.csv

## Findings
- The full system (detector + BoT-SORT) runs in real time on the M1 GPU
- The detector takes most of the time (~13 ms/frame on MPS); BoT-SORT adds only 2-4 ms, ByteTrack 1-2 ms
- More drones means slightly more tracking time (MultiUAV-048: 3.7 ms vs 2.2 ms for BoT-SORT)
- CPU only is slightly too slow for live use, so a GPU is needed
