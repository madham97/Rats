import argparse
import os
from pathlib import Path


def find_weights(run_dir: Path):
    """Find the best or last weights file in a run directory."""
    w1 = run_dir / 'best.pt'
    w2 = run_dir / 'last.pt'
    if w1.exists():
        return str(w1)
    if w2.exists():
        return str(w2)
    raise FileNotFoundError(f'No weights found in {run_dir}')


def main():
    parser = argparse.ArgumentParser(description='Run trained YOLO model on video')
    parser.add_argument('--weights', default='./runs/train/rats_yolov8/weights', help='Path to weights .pt or run dir')
    parser.add_argument('--video', default='rat_maze.mp4', help='Path to video file')
    parser.add_argument('--imgsz', type=int, default=640, help='Inference size')
    parser.add_argument('--device', default='cuda', help='Device id or cpu')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IOU threshold')
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as e:
        raise SystemExit('ultralytics is required. Install with: pip install -r requirements.txt') from e

    weights = args.weights
    if weights and os.path.isdir(weights):
        weights = find_weights(Path(weights))
    if not weights:
        raise SystemExit('Provide --weights path to a .pt file or a run directory')

    if not os.path.exists(args.video):
        raise SystemExit(f'Video file not found: {args.video}')

    model = YOLO(weights)

    # Run inference on video
    print(f'Running inference on {args.video}...')
    model.predict(
        source=args.video,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        save=True,
    )

if __name__ == '__main__':
    main()
