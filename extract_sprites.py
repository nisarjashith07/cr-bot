"""
Extract Troop Sprites from Annotated Screenshots

Takes your Roboflow-annotated images and extracts clean sprite crops.
This gives you a sprite library from REAL in-game footage!

Usage:
    python extract_sprites_from_screenshots.py --images path/to/roboflow/images --labels path/to/roboflow/labels --output sprite_library/
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
from collections import defaultdict
import json


class SpriteExtractor:
    """Extract sprites from annotated screenshots"""
    
    def __init__(self, output_dir: str = 'sprite_library'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Track extracted sprites
        self.sprite_counts = defaultdict(int)
        self.sprite_sizes = defaultdict(list)
        
        print(f"📦 Sprite library output: {self.output_dir}")
    
    def parse_yolo_label(self, label_file: Path, img_width: int, img_height: int):
        """Parse YOLO format label file"""
        bboxes = []
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Convert from YOLO format (normalized) to pixel coordinates
                x1 = int((x_center - width/2) * img_width)
                y1 = int((y_center - height/2) * img_height)
                x2 = int((x_center + width/2) * img_width)
                y2 = int((y_center + height/2) * img_height)
                
                # Ensure within bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_width, x2)
                y2 = min(img_height, y2)
                
                bboxes.append({
                    'class_id': class_id,
                    'bbox': (x1, y1, x2, y2)
                })
        
        return bboxes
    
    def extract_sprites(self, images_dir: str, labels_dir: str, class_names: dict):
        """
        Extract sprites from annotated images
        
        Args:
            images_dir: Directory with images
            labels_dir: Directory with YOLO label files
            class_names: Dict mapping class_id to class_name (e.g., {0: 'my_knight', 1: 'enemy_knight'})
        """
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)
        
        print(f"\n🔍 Extracting sprites...")
        print(f"Images: {images_dir}")
        print(f"Labels: {labels_dir}")
        print(f"Classes: {len(class_names)}")
        print("="*60)
        
        # Process each image
        for img_file in sorted(images_path.glob('*.jpg')) + sorted(images_path.glob('*.png')):
            # Find corresponding label file
            label_file = labels_path / f"{img_file.stem}.txt"
            
            if not label_file.exists():
                print(f"⚠️  No label for {img_file.name}")
                continue
            
            # Load image
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"❌ Failed to load {img_file.name}")
                continue
            
            h, w = img.shape[:2]
            
            # Parse labels
            bboxes = self.parse_yolo_label(label_file, w, h)
            
            if not bboxes:
                print(f"⚠️  No boxes in {img_file.name}")
                continue
            
            print(f"\n📸 Processing {img_file.name} ({len(bboxes)} troops)")
            
            # Extract each sprite
            for bbox_data in bboxes:
                class_id = bbox_data['class_id']
                x1, y1, x2, y2 = bbox_data['bbox']
                
                # Get class name
                class_name = class_names.get(class_id, f'class_{class_id}')
                
                # Validate bbox
                if x2 <= x1 or y2 <= y1:
                    print(f"   ⚠️  Invalid bbox for {class_name}")
                    continue
                
                # Crop sprite
                sprite = img[y1:y2, x1:x2]
                
                if sprite.size == 0:
                    print(f"   ⚠️  Empty crop for {class_name}")
                    continue
                
                # Create class directory
                class_dir = self.output_dir / class_name
                class_dir.mkdir(exist_ok=True)
                
                # Save sprite with unique name
                sprite_count = self.sprite_counts[class_name]
                sprite_filename = class_dir / f"{class_name}_{sprite_count:04d}.png"
                
                # Save with transparency if possible (add alpha channel)
                cv2.imwrite(str(sprite_filename), sprite)
                
                self.sprite_counts[class_name] += 1
                self.sprite_sizes[class_name].append((x2-x1, y2-y1))
                
                print(f"   ✅ {class_name}: {x2-x1}x{y2-y1}px → {sprite_filename.name}")
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print extraction summary"""
        print("\n" + "="*60)
        print("SPRITE EXTRACTION SUMMARY")
        print("="*60)
        
        total_sprites = sum(self.sprite_counts.values())
        print(f"\nTotal sprites extracted: {total_sprites}")
        print(f"Unique troop types: {len(self.sprite_counts)}")
        
        print("\nSprites per class:")
        for class_name in sorted(self.sprite_counts.keys()):
            count = self.sprite_counts[class_name]
            sizes = self.sprite_sizes[class_name]
            
            if sizes:
                avg_w = int(np.mean([s[0] for s in sizes]))
                avg_h = int(np.mean([s[1] for s in sizes]))
                print(f"  {class_name:30s}: {count:3d} sprites (avg: {avg_w}x{avg_h}px)")
            else:
                print(f"  {class_name:30s}: {count:3d} sprites")
        
        print("\n💡 Next steps:")
        print(f"  1. Review sprites in {self.output_dir}/")
        print(f"  2. Use these sprites to generate synthetic training data")
        print(f"  3. Augment with backgrounds, rotations, scales")
        print(f"  4. Train YOLO model with 1000+ generated images")
        print("="*60)
    
    def create_class_names_file(self, class_names: dict):
        """Save class names mapping"""
        output_file = self.output_dir / 'class_names.json'
        
        with open(output_file, 'w') as f:
            json.dump(class_names, f, indent=2)
        
        print(f"\n💾 Saved class names to {output_file}")


def load_class_names_from_roboflow(dataset_yaml: str) -> dict:
    """Load class names from Roboflow data.yaml"""
    import yaml
    
    with open(dataset_yaml, 'r') as f:
        data = yaml.safe_load(f)
    
    # Extract class names
    names = data.get('names', {})
    
    # Convert to dict if it's a list
    if isinstance(names, list):
        names = {i: name for i, name in enumerate(names)}
    
    return names


def main():
    parser = argparse.ArgumentParser(description='Extract sprites from annotated screenshots')
    parser.add_argument('--images', required=True, help='Path to images directory')
    parser.add_argument('--labels', required=True, help='Path to labels directory')
    parser.add_argument('--yaml', help='Path to data.yaml (Roboflow format)')
    parser.add_argument('--output', default='sprite_library', help='Output directory')
    parser.add_argument('--classes', help='Comma-separated class names (e.g., "my_knight,enemy_knight,my_archer")')
    
    args = parser.parse_args()
    
    # Load class names
    if args.yaml:
        print(f"Loading class names from {args.yaml}")
        class_names = load_class_names_from_roboflow(args.yaml)
    elif args.classes:
        class_list = args.classes.split(',')
        class_names = {i: name.strip() for i, name in enumerate(class_list)}
    else:
        print("❌ Error: Must provide either --yaml or --classes")
        return
    
    print(f"\nClass mapping:")
    for class_id, class_name in sorted(class_names.items()):
        print(f"  {class_id}: {class_name}")
    
    # Extract sprites
    extractor = SpriteExtractor(output_dir=args.output)
    extractor.extract_sprites(args.images, args.labels, class_names)
    extractor.create_class_names_file(class_names)
    
    print("\n✅ Done! Check the sprite_library/ folder")


if __name__ == "__main__":
    main()