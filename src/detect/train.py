from ultralytics import YOLO
import time

# settings
model_name = "yolo26n.pt"            # small, fast model
data_file = "configs/yolo_data.yaml" # full dataset
epochs = 1                           # 1 epoch to measure the time
image_size = 640
batch_size = 8
run_name = "epoch_timing"

model = YOLO(model_name)

start = time.time()
model.train(
    data=data_file,
    epochs=epochs,
    imgsz=image_size,
    batch=batch_size,
    device="mps",                    # Mac GPU
    seed=0,
    deterministic=False,             # faster on the Mac GPU
    name=run_name,                   # saved to runs/detect/epoch_timing
    exist_ok=True,
)
end = time.time()

minutes = (end - start) / 60
print("one epoch (train + val):", round(minutes, 1), "min")
print("estimated 25 epochs:", round(minutes * 25 / 60, 1), "hours")
