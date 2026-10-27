from ultralytics import YOLO
import ultralytics

# check the version
print("ultralytics version:", ultralytics.__version__)

# load the model (downloads it the first time)
model = YOLO("yolo26s.pt")

# show model info
model.info()

# train for a few epochs on the tiny coco8 dataset
results = model.train(
    data="coco8.yaml",    
    epochs=3,              
    imgsz=640,           
    device="mps",          
)