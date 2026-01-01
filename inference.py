from ultralytics import YOLO
import cv2

# Load your trained YOLOv11m model
model = YOLO("model.pt")  # update path if needed

# Run inference on an image
results = model(
    source="test2.jpg", 
    conf=0.25,
    iou=0.45,
    imgsz=640,
    save=True,
    show=True
)

print("Inference complete")