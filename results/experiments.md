# Experiments

| Date | Issue | Model | Data | Settings | Result | Notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | #9 | yolo26s.pt (pretrained, no training) | 21 val frames from 3 sequences, 147 drones | conf 0.25, imgsz 640 | found 5 of 147 drones (~3%), 2 false alarms | drones called "kite" (conf 0.33-0.35); "broccoli" on trees/ground; misses both clear and tiny drones |
| 2026-11-23 | #10 | yolo26n.pt (fine-tuned, 10 epochs) | full train split (11,393 frames, 150 videos) / full val split (1,889 frames, 37,290 drones) | imgsz 640, batch 16, AdamW lr 0.002 (auto), warmup 1, close_mosaic 3, seed 0, Colab T4, 34.6 min | P 0.934, R 0.923, mAP50 0.946, mAP50-95 0.535 | best = epoch 10; mAP50-95 still rising at the end (0.519 → 0.530 → 0.535), so more epochs should help; ~4.8 ms/image (~200 FPS on T4); zero-shot (#9) found ~3% on 21 frames, not yet compared on the same frames (#14) |
