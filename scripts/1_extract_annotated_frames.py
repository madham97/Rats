import json
import os
import argparse
import cv2


def collect_frames_from_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    frames = set()
    mapping = {}

    for item in data:
        ann_list = item.get('annotations') or []
        for ann in ann_list:
            for res in ann.get('result', []):
                val = res.get('value') or {}
                seq = val.get('sequence') or []
                for entry in seq:
                    if 'frame' in entry:
                        fr = int(entry['frame'])
                        frames.add(fr)
                        mapping.setdefault(fr, []).append(entry)

    return sorted(frames), mapping


def extract_frames(video_path, frames, out_dir, zero_based=True, annot_fps=24.0):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'Total frames in video: {total}')

    # detect video fps (may be 0 on some files)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if video_fps <= 0:
        print('Warning: cannot detect video FPS (CAP_PROP_FPS returned 0). Assuming annot_fps; no frame mapping will be applied.')

    saved = []
    for fr in frames:
        # convert annotated frame index to zero-based frame index for time mapping
        base_idx = fr if zero_based else (fr - 1)

        if video_fps > 0 and annot_fps and annot_fps > 0:
            # map annotated frame index (at annot_fps) to video frame index (at video_fps)
            mapped_idx = int(round(base_idx * (video_fps / float(annot_fps))))
        else:
            mapped_idx = base_idx

        idx = mapped_idx
        if idx < 0 or idx >= total:
            print(f'Warning: annotated frame {fr} maps to video idx {idx} out of range (0..{total-1})')
            continue

        print(f'Extracting annotated frame {fr} -> video idx {idx} (video_fps={video_fps}, annot_fps={annot_fps})')
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            print(f'Warning: failed to read video frame for annotated frame {fr} (video idx {idx})')
            continue
        # keep filename reflecting the annotated frame for traceability
        out_name = os.path.join(out_dir, f'frame_{fr:06d}.png')
        cv2.imwrite(out_name, frame)
        saved.append({'annot_frame': fr, 'video_frame_idx': idx, 'out': out_name})

    cap.release()
    return saved


def main():
    p = argparse.ArgumentParser(description='Extract frames that have annotations in a Label Studio JSON')
    p.add_argument('--json', default='rat_maze_annot.json', help='Path to Label Studio JSON')
    p.add_argument('--video', default='rat_maze.mp4', help='Path to video file')
    p.add_argument('--out', default='frames/annotated', help='Output directory for extracted frames')
    p.add_argument('--zero-based', action='store_true', help='Treat JSON frame numbers as zero-based (default: false)')
    p.add_argument('--annot-fps', type=float, default=25.0, help='Frame rate at which annotations were made (default: 25.0)')
    args = p.parse_args()

    frames, mapping = collect_frames_from_json(args.json)
    if not frames:
        print('No frames found in JSON.')
        return

    print(f'Found {len(frames)} unique annotated frames. Extracting...')
    saved = extract_frames(args.video, frames, args.out, zero_based=args.zero_based, annot_fps=args.annot_fps)
    print(f'Saved {len(saved)} frames to {args.out}')

    # write mapping file with video frame index and original annotation entries
    map_path = os.path.join(args.out, 'annotated_frames_map.json')
    out_map = {}

    for item in saved:
        af = item['annot_frame']
        ann_entries = mapping.get(af, [])

        out_map[str(af)] = {
            'annotation_entries': ann_entries,
            'video_frame_index': item['video_frame_idx'],
            'image_path': item['out']
        }

    with open(map_path, 'w', encoding='utf-8') as f:
        json.dump(out_map, f, indent=2)


if __name__ == '__main__':
    main()
