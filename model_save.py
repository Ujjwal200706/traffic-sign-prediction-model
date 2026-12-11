from ultralytics import YOLO

model = YOLO("yolov8s-worldv2.pt")
print(model.names)
