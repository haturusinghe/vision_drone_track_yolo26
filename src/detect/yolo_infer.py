from ultralytics import YOLO
import os

model = YOLO("yolo26s.pt")

image_folder = "data/yolo/images/val"
label_folder = "data/yolo/labels/val"

# take every 11th image 
names = sorted(os.listdir(image_folder))[::11]

paths = []
for name in names:
    paths.append(image_folder + "/" + name)

# count real drones from the label files
real_drones = 0
for name in names:
    label_file = label_folder + "/" + name.replace(".jpg", ".txt")
    real_drones += len(open(label_file).read().splitlines())

# run yolo without training
results = model.predict(paths, conf=0.25, device="mps", save=True,
                        project="results/figures", name="zero_shot", exist_ok=True)

# count what it found
found = 0
classes = {}
for r in results:
    for c in r.boxes.cls:
        label = model.names[int(c)]
        if label in classes:
            classes[label] += 1
        else:
            classes[label] = 1
        found += 1

print("images:", len(results))
print("real drones:", real_drones)
print("found:", found)
print("classes:", classes)

