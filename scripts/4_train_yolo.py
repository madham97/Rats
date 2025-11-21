import argparse
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser(description='Train YOLO model using ultralytics')
    p.add_argument('--data', default='data/yolo/dataset.yaml', help='Path to dataset.yaml')
    p.add_argument('--model', default='yolov8n.pt', help='Pretrained model / yaml to use (e.g. yolov8n.pt)')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--project', default='runs/train', help='Ultralytics project folder')
    p.add_argument('--name', default='rats_yolov8', help='Run name')
    p.add_argument('--device', default='cpu', help='Device id or cpu')
    return p.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f'Dataset file not found: {data_path}')

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
    )


if __name__ == '__main__':
    main()
