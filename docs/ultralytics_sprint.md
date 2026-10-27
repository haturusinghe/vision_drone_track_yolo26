# Ultralytics learning sprint (#7)

## Setup
- Ultralytics 8.4.190, model `yolo26s.pt` (YOLO26s: 260 layers, ~10M parameters, 23.1 GFLOPs)
- Trained on Mac M1 GPU (`device="mps"`)

## Training on coco8
- coco8 = tiny practice dataset: 4 train and 4 val images, 17 objects
- 3 epochs, image size 640, seed 0, about 30 seconds

| Metric | Result | Meaning |
|---|---|---|
| Precision | 0.79 | 79% of drawn boxes were correct |
| Recall | 0.87 | found 87% of the real objects |
| mAP50 | 0.917 | score when a box only needs to overlap the real box by 50% |
| mAP50-95 | 0.677 | score when boxes must be very precise (50% to 95% overlap) |

Per class: dog and umbrella almost perfect; person found 7 of 10; elephant weakest (1 of 2).

## Findings
- Scores did not change over the 3 epochs. The model was already pre-trained on COCO, and 3 epochs on 4 images with a very small learning rate (0.000119) is too little to change it.
- mAP50-95 is much lower than mAP50: finding objects is easier than placing boxes very precisely.
- Inference was faster on the second run (50 ms vs 187 ms per image) because the first run includes GPU warm-up.
- For our project: thermal drones are new to the model, so we expect low zero-shot scores (#9) and clear improvement after training (#10).

## How mAP50 and mAP50-95 are defined
- **IoU (Intersection over Union):** how much a predicted box overlaps the real box (0 = no overlap, 1 = perfect).
- **AP (Average Precision):** for one class, the area under the precision-recall curve.
- **mAP50:** mean AP over all classes, where a box counts as correct if IoU >= 0.50.
- **mAP50-95:** mean AP averaged over 10 IoU thresholds (0.50, 0.55, ..., 0.95). Stricter, because boxes must be precise.

## How to reproduce
- Run: `python src/detect/learn_yolo.py` (inside the `drone` conda environment)
- coco8 and the model download automatically
- Results are saved to `runs/detect/train/` (not committed)
- Training uses `seed=0`. Verified: running twice gave identical results (mAP50 0.917, mAP50-95 0.677)
- Numbers may differ slightly on other hardware (GPU vs CPU)
- Versions: Ultralytics 8.4.190, PyTorch 2.14.1, Python 3.11.17, Mac M1 (MPS)

## Figures
![Training curves](../results/figures/coco8/results.png)
![PR curve](../results/figures/coco8/BoxPR_curve.png)
![Predictions](../results/figures/coco8/val_batch0_pred.jpg)

## Tracking with .track()
(to be added after Step 3)
