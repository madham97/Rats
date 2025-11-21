import json
import os
import cv2
import argparse
from pathlib import Path


def load_annotation_map(map_path):
    """Load the annotated frames mapping file."""
    with open(map_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def convert_bbox_to_pixels(bbox_data, img_width, img_height):
    """
    Convert normalized bounding box (percentage) to pixel coordinates.
    
    Args:
        bbox_data: Dict with x, y, width, height as percentages (0-100)
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        Tuple of (x1, y1, x2, y2) in pixel coordinates
    """
    def norm(v):
        v = float(v)
        if v > 1.0:
            return v / 100.0
        return v
    
    x = norm(bbox_data['x'])
    y = norm(bbox_data['y'])
    w = norm(bbox_data['width'])
    h = norm(bbox_data['height'])
    
    # Convert from normalized coordinates to pixels
    x1 = int(x * img_width)
    y1 = int(y * img_height)
    x2 = int((x + w) * img_width)
    y2 = int((y + h) * img_height)
    
    return x1, y1, x2, y2


def visualize_frame(image_path, annotation_entries, output_path=None, color=(0, 255, 0), thickness=2):
    """
    Draw bounding boxes on an image and optionally save it.
    
    Args:
        image_path: Path to the image file
        annotation_entries: List of annotation entries with bbox data
        output_path: Path to save the annotated image (optional)
        color: BGR color tuple for bounding boxes
        thickness: Line thickness for bounding boxes
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f'Warning: Could not read image {image_path}')
        return False
    
    img_height, img_width = img.shape[:2]
    
    # Draw each bounding box
    for entry in annotation_entries:
        if entry.get('enabled', True):  # Only draw enabled bboxes
            x1, y1, x2, y2 = convert_bbox_to_pixels(entry, img_width, img_height)
            
            # Clamp to image bounds
            x1 = max(0, min(x1, img_width - 1))
            y1 = max(0, min(y1, img_height - 1))
            x2 = max(0, min(x2, img_width - 1))
            y2 = max(0, min(y2, img_height - 1))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, img)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Visualize bounding boxes on annotated frames')
    parser.add_argument('--frames-dir', default='frames/annotated', help='Directory containing annotated frames')
    parser.add_argument('--map-file', default='frames/annotated/annotated_frames_map.json', 
                        help='Path to the annotated frames mapping JSON')
    parser.add_argument('--output-dir', default='frames/annotated_with_bboxes', 
                        help='Output directory for visualized frames')
    parser.add_argument('--color', type=str, default='0,255,0', 
                        help='BGR color for bounding boxes (e.g., 0,255,0 for green)')
    parser.add_argument('--thickness', type=int, default=2, help='Line thickness for bounding boxes')
    parser.add_argument('--view', action='store_true', help='Display images instead of saving them')
    parser.add_argument('--limit', type=int, default=None, help='Only process n images (optional)')
    args = parser.parse_args()
    
    # Parse color
    color_parts = args.color.split(',')
    color = tuple(int(c.strip()) for c in color_parts)
    
    # Load annotation map
    if not os.path.exists(args.map_file):
        print(f'Error: Map file not found: {args.map_file}')
        return
    
    annot_map = load_annotation_map(args.map_file)
    print(f'Loaded annotation map with {len(annot_map)} frames')
    
    processed = 0
    skipped = 0
    frame_items = list(annot_map.items())
    
    if args.limit:
        frame_items = frame_items[:args.limit]
    
    for frame_num, frame_data in frame_items:
        image_path = frame_data.get('image_path')
        annotation_entries = frame_data.get('annotation_entries', [])
        
        # Handle both forward and backslash paths
        image_path = image_path.replace('\\', os.sep)
        
        # If path is relative, make it relative to the frames directory
        if not os.path.isabs(image_path):
            full_image_path = os.path.join(args.frames_dir, os.path.basename(image_path))
        else:
            full_image_path = image_path
        
        if not os.path.exists(full_image_path):
            print(f'Warning: Image not found: {full_image_path}')
            skipped += 1
            continue
        
        if args.view:
            # Display mode
            img = cv2.imread(full_image_path)
            if img is not None:
                img_height, img_width = img.shape[:2]
                for entry in annotation_entries:
                    if entry.get('enabled', True):
                        x1, y1, x2, y2 = convert_bbox_to_pixels(entry, img_width, img_height)
                        x1 = max(0, min(x1, img_width - 1))
                        y1 = max(0, min(y1, img_height - 1))
                        x2 = max(0, min(x2, img_width - 1))
                        y2 = max(0, min(y2, img_height - 1))
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, args.thickness)
                
                cv2.imshow(f'Frame {frame_num}', img)
                key = cv2.waitKey(0)
                if key == ord('q'):
                    break
                cv2.destroyAllWindows()
        else:
            # Save mode
            output_path = os.path.join(args.output_dir, f'frame_{int(frame_num):06d}_annotated.png')
            if visualize_frame(full_image_path, annotation_entries, output_path, color, args.thickness):
                processed += 1
            else:
                skipped += 1
    
    if not args.view:
        print(f'Processed {processed} frames, skipped {skipped}')
        print(f'Annotated frames saved to {args.output_dir}')


if __name__ == '__main__':
    main()
