from ultralytics import YOLO
import ultralytics

# check the version
print("ultralytics version:", ultralytics.__version__)

# load the model (downloads it the first time)
model = YOLO("yolo26s.pt")

# show model info
model.info()
