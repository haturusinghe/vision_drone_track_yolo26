# Trained model vs zero-shot baseline (#23)

## Goal
A fair comparison between the zero-shot models (#9) and the trained model (#10): same frames, same scoring.

## Method
- Frames: the same 21 frames as #9 (every 11th frame of MultiUAV-009, -018, -021; 147 drones), plus all 1,889 val frames (37,290 drones)
- Confidence cut-off 0.25 (same as #9)
- A box is correct if it overlaps a real drone by IoU >= 0.5 (each drone matched once)
- Zero-shot boxes count with any class (COCO has no "drone" class)
- Code: `python src/eval/compare_baseline.py` (CPU, batches of 8; larger batches on MPS hit the NMS time limit)

## Results
| Model | #9 frames: found | #9 frames: recall | All val: precision | All val: recall |
|---|---|---|---|---|
| Zero-shot yolo26s (#9) | 5 of 147 | 0.034 | 0.402 | 0.012 |
| Zero-shot yolo26n | 24 of 147 | 0.163 | 0.513 | 0.029 |
| **Trained yolo26n (#10)** | **144 of 147** | **0.980** | **0.912** | **0.936** |

Full table: results/baseline_compare.csv

## Findings
- The script reproduces #9 exactly (5 of 147, precision 0.714), so the comparison is fair
- Training raises recall from 3.4% to 98.0% on the #9 frames, and from 1-3% to 93.6% on all val frames
- Without training, model size barely matters (yolo26n 2.9% vs yolo26s 1.2% on all val)
- Precision/recall differ slightly from the #10 validation (P 0.934, R 0.923) because #10 picks the best confidence cut-off automatically; here it is fixed at 0.25

## Examples (same frames as #9)
| Zero-shot (#9) | Trained (#10) |
|---|---|
| ![](../results/figures/zero_shot/MultiUAV-009_00001.jpg) | ![](../results/figures/trained_examples/MultiUAV-009_00001.jpg) |
| ![](../results/figures/zero_shot/MultiUAV-009_00111.jpg) | ![](../results/figures/trained_examples/MultiUAV-009_00111.jpg) |
| ![](../results/figures/zero_shot/MultiUAV-018_00151.jpg) | ![](../results/figures/trained_examples/MultiUAV-018_00151.jpg) |
