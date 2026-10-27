# Draw label boxes on video (#6)

`src/viz/render.py` draws the label boxes and the drone IDs on every frame of a video and saves it as a new video. I tested it on MultiUAV-002.

It reads any file with the columns frame, id, x, y, w, h. So later we can also use it to show the model's detections or tracks. You only need to change `boxes_path`.

`src/data/visualize.py` picks 10 random videos, takes one frame from each, draws the boxes and puts them together in one image:

![GT montage](../results/figures/gt_montage.jpg)

Things I noticed:
- The boxes are on the drones in all 10 frames, so the labels look fine.
- Some backgrounds make drones hard to see, like the buildings in 293 and the bright clouds in 018.
- In 104, 189 and 198 the drones fly very close and the boxes overlap. I think this will be hard for detection and for keeping the right IDs.
- Some drones are cut at the edge of the frame (104, 122).
- Drones look bigger in 104 than in the other videos, maybe they are closer to the camera.
- Every frame has a "Channel 2" text in the corner.
- Not sure about 187 frame 546, there might be a small drone without a box. Someone can double check.
