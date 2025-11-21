import argparse
import os
from pathlib import Path
import cv2
import numpy as np


def find_weights(run_dir: Path):
    w1 = run_dir / 'best.pt'
    w2 = run_dir / 'last.pt'
    if w1.exists():
        return str(w1)
    if w2.exists():
        return str(w2)
    raise FileNotFoundError(f'No weights found in {run_dir}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='./runs/train/rats_yolov8/weights', help='Path to weights .pt or run dir (if run dir provided, will pick best.pt/last.pt)')
    p.add_argument('--images', default='data/yolo/images/val', help='Folder with images to run predictions on')
    p.add_argument('--max', type=int, default=10, help='Max images to process')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as e:
        raise SystemExit('ultralytics is required. Install with: pip install -r requirements.txt') from e

    weights = args.weights
    if weights and os.path.isdir(weights):
        weights = find_weights(Path(weights))
    if not weights:
        raise SystemExit('Provide --weights path to a .pt file or a run directory')

    imgs = [f for f in os.listdir(args.images) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    imgs.sort()
    imgs = imgs[: args.max]

    model = YOLO(weights)

    for fn in imgs:
        src = str(Path(args.images) / fn)
        # Get predictions
        model.predict(source=src, imgsz=args.imgsz, device=args.device, save=True)
        

if __name__ == '__main__':
    main()
