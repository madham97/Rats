import argparse
import json
import os
import random
import shutil
from pathlib import Path


def load_mapping(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    frames = set()
    mapping = {}
    for item in data:
        for ann in item.get('annotations', []) or []:
            for res in ann.get('result', []) or []:
                val = res.get('value') or {}
                seq = val.get('sequence') or []
                for entry in seq:
                    if 'frame' in entry:
                        fr = int(entry['frame'])
                        frames.add(fr)
                        mapping.setdefault(fr, []).append(entry)

    return sorted(frames), mapping


def convert_entry_to_yolo(entry):
    # Label Studio rectangle values are percentages (0..100)
    # YOLO format needs center coordinates + size (all normalized 0..1)
    def norm(v):
        v = float(v)
        if v > 1.0:
            return v / 100.0
        return v

    x = norm(entry.get('x', 0.0))
    y = norm(entry.get('y', 0.0))
    w = norm(entry.get('width', 0.0))
    h = norm(entry.get('height', 0.0))
    
    # Convert from top-left corner to center coordinates
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    
    return center_x, center_y, w, h


def prepare(args):
    frames, mapping = load_mapping(args.json)
    if not frames:
        print('No annotated frames found in JSON.')
        return

    images_dir = Path(args.frames_dir)
    out_images = Path(args.out_dir) / 'images'
    out_labels = Path(args.out_dir) / 'labels'

    # create train/val subfolders
    train_img = out_images / 'train'
    val_img = out_images / 'val'
    train_lbl = out_labels / 'train'
    val_lbl = out_labels / 'val'

    for p in (train_img, val_img, train_lbl, val_lbl):
        p.mkdir(parents=True, exist_ok=True)

    # collect available image files for annotated frames
    entries = []
    for fr in frames:
        img_name = f'frame_{fr:06d}.png'
        img_path = images_dir / img_name
        if img_path.exists():
            entries.append((fr, img_path))
        else:
            print(f'Warning: image for frame {fr} not found at {img_path}')

    random.seed(args.seed)
    random.shuffle(entries)

    split_idx = int(len(entries) * args.train_fraction)
    train_entries = entries[:split_idx]
    val_entries = entries[split_idx:]

    classes = args.classes or ['rat']
    # write classes.txt
    cls_path = Path(args.out_dir) / 'classes.txt'
    with open(cls_path, 'w', encoding='utf-8') as f:
        for c in classes:
            f.write(c + '\n')

    # process a set of entries and write labels
    def process_list(list_entries, img_dest, lbl_dest):
        for fr, img_path in list_entries:
            dest_img = img_dest / img_path.name
            shutil.copy2(img_path, dest_img)

            ann_list = mapping.get(fr, [])
            lines = []
            for ann in ann_list:
                x, y, w, h = convert_entry_to_yolo(ann)
                # assume single class id 0
                lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

            lbl_file = lbl_dest / (img_path.stem + '.txt')
            with open(lbl_file, 'w', encoding='utf-8') as lf:
                lf.write('\n'.join(lines))

    process_list(train_entries, train_img, train_lbl)
    process_list(val_entries, val_img, val_lbl)

    # dataset yaml
    yaml_path = Path(args.out_dir) / 'dataset.yaml'
    yaml_content = (
        f"train: {str(train_img.resolve()).replace(chr(92),'/')}\n"
        f"val: {str(val_img.resolve()).replace(chr(92),'/')}\n"
        f"nc: {len(classes)}\n"
        f"names: {classes}\n"
    )
    with open(yaml_path, 'w', encoding='utf-8') as yf:
        yf.write(yaml_content)

    print(f'Prepared YOLO dataset at {args.out_dir} — {len(train_entries)} train, {len(val_entries)} val')


def main():
    p = argparse.ArgumentParser(description='Prepare YOLO dataset from Label Studio JSON and extracted frames')
    p.add_argument('--json', default='rat_maze_annot.json')
    p.add_argument('--frames-dir', default='frames/annotated')
    p.add_argument('--out-dir', default='data/yolo', help='Output dataset root')
    p.add_argument('--train-fraction', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--classes', nargs='*', help='List of class names (default: rat)')
    args = p.parse_args()
    prepare(args)


if __name__ == '__main__':
    main()
