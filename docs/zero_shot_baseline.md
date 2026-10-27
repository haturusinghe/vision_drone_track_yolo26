# Zero-shot baseline on thermal frames (#9)

## What we did
- Model: `yolo26s.pt` (pretrained on COCO, no training on our data)
- Data: 21 val frames from 3 videos (MultiUAV-009, -018, -021), 147 real drones
- Settings: confidence cut-off 0.25, image size 640
- Code: `python src/detect/yolo_infer.py`

## Result
The model drew only 7 boxes. 5 were called "kite" (on real drones) and 2 were called "broccoli" (false alarms). So it found about 3% of the drones (5 of 147).

## What we saw
- No box was called "drone". The pretrained model was trained on COCO (80 classes), and "drone" is not one of them. It can only pick the closest names it knows.
- Most images got no boxes at all, even when the drones are big and clear against the clouds.
- Far-away drones are only tiny white dots (a few pixels), and the model cannot see them at all.
- The "kite" boxes were on real drones, but with low confidence (0.33 to 0.35). In that image it boxed only 3 of about 15 drones.
- The "broccoli" boxes were on dark cloud texture, not on drones.

## Examples

**Many clear drones, no boxes:** the drones are easy to see, but the model found nothing.
![no boxes example](../results/figures/zero_shot/MultiUAV-009_00001.jpg)

**Kite:** 3 drones found and called "kite", about 12 other drones missed.
![kite example](../results/figures/zero_shot/MultiUAV-009_00111.jpg)

**Broccoli and tiny drones:** "broccoli" box on dark clouds (false alarm), and 5 tiny drones in the middle with no boxes.
![broccoli example](../results/figures/zero_shot/MultiUAV-018_00151.jpg)

## Conclusion
The pretrained model does not know what a thermal drone looks like. We need to train it on our own frames with a "drone" class (#10).
