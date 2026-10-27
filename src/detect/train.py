from ultralytics import YOLO
import time

# settings
model_name = "yolo26s.pt"            # start from the COCO model
data_file = "configs/yolo_data.yaml"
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
    project="runs/detect",
    name=run_name,
    exist_ok=True,
)
end = time.time()

minutes = (end - start) / 60
print("total time:", round(minutes, 1), "minutes for", epochs, "epoch(s)")
