"""Train the hand detector.   python train.py dataset/data.yaml"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("--weights", default="yolo11n.pt")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--device", default=None, help="0 for first GPU, cpu for no GPU")
a = p.parse_args()
model = YOLO(a.weights)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=a.device, workers=2, degrees=10, flipud=0.0, patience=30)
print("Best weights:", model.trainer.best)
