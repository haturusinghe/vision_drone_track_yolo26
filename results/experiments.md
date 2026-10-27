# Experiments

| Date | Issue | Model | Data | Settings | Result | Notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | #9 | yolo26s.pt (pretrained, no training) | 21 val frames from 3 sequences, 147 drones | conf 0.25, imgsz 640 | found 5 of 147 drones (~3%), 2 false alarms | drones called "kite" (conf 0.33-0.35); "broccoli" on trees/ground; misses both clear and tiny drones |
