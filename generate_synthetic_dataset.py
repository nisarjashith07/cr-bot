"""
Synthetic Training Data Generator for YOLO

Takes extracted sprites and generates 1000+ training images by:
- Pasting sprites on arena backgrounds
- Adding augmentations (rotation, scale, blur)
- Auto-generating YOLO annotations
- Creating balanced dataset

Usage:
    python3 generate_synthetic_dataset.py \
      --sprites sprite_library \
      --backgrounds backgrounds \
      --output yolo_dataset \
      --num_images 2000
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
import random
import json
from typing import List, Tuple, Dict
import yaml


class SyntheticDataGenerator:
    """Generate synthetic YOLO training data from sprites"""
    
    def __init__(self, sprite_dir: str, output_dir: str, image_size: int = 640):
        self.sprite_dir = Path(sprite_dir)
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        
        # Create YOLO directory structure
        self.images_dir = self.output_dir / 'images' / 'train'
        self.labels_dir = self.output_dir / 'labels' / 'train'
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Load sprites
        self.sprites = self.load_sprites()
        self.class_to_idx = self.create_class_mapping()
        
        print(f"\n{'='*60}")
        print(f"Synthetic Data Generator Initialized")
        print(f"{'='*60}")
        print(f"Sprite classes: {len(self.sprites)}")
        print(f"Total sprites: {sum(len(s) for s in self.sprites.values())}")
        print(f"Output: {self.output_dir}")
        print(f"Image size: {self.image_size}x{self.image_size}")
        print(f"{'='*60}\n")
    
    def load_sprites(self) -> Dict[str, List[np.ndarray]]:
        """Load all sprites organized by class"""
        sprites = {}
        
        for class_dir in sorted(self.sprite_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            
            class_name = class_dir.name
            class_sprites = []
            
            for sprite_file in sorted(class_dir.glob('*.png')):
                sprite = cv2.imread(str(sprite_file), cv2.IMREAD_UNCHANGED)
                if sprite is not None:
                    class_sprites.append(sprite)
            
            if class_sprites:
                sprites[class_name] = class_sprites
                print(f"  Loaded {len(class_sprites):3d} sprites for {class_name}")
        
        return sprites
    
    def create_class_mapping(self) -> Dict[str, int]:
        """Create class name to index mapping"""
        class_names = sorted(self.sprites.keys())
        return {name: idx for idx, name in enumerate(class_names)}
    
    def create_arena_background(self) -> np.ndarray:
        """Create simple arena-like background"""
        # Create gradient background (green arena)
        background = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # Green gradient
        for i in range(self.image_size):
            intensity = int(40 + (i / self.image_size) * 40)  # 40-80
            background[i, :] = [intensity//2, intensity, intensity//2]  # BGR green
        
        # Add some noise for texture
        noise = np.random.randint(-10, 10, background.shape, dtype=np.int16)
        background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Add some darker patches (simulating arena tiles)
        for _ in range(random.randint(3, 8)):
            x = random.randint(0, self.image_size - 100)
            y = random.randint(0, self.image_size - 100)
            w = random.randint(50, 150)
            h = random.randint(50, 150)
            overlay = background[y:y+h, x:x+w].copy()
            overlay = (overlay * 0.85).astype(np.uint8)
            background[y:y+h, x:x+w] = overlay
        
        return background
    
    def augment_sprite(self, sprite: np.ndarray) -> np.ndarray:
        """Apply random augmentations to sprite"""
        h, w = sprite.shape[:2]
        
        # Random scale (80% to 120%)
        scale = random.uniform(0.8, 1.2)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        if new_w > 0 and new_h > 0:
            sprite = cv2.resize(sprite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Random rotation (-15 to +15 degrees)
        angle = random.uniform(-15, 15)
        h, w = sprite.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        sprite = cv2.warpAffine(sprite, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        
        # Random brightness adjustment
        if len(sprite.shape) == 3 and sprite.shape[2] == 4:
            # Has alpha channel
            bgr = sprite[:, :, :3]
            alpha = sprite[:, :, 3]
            
            brightness = random.uniform(0.85, 1.15)
            bgr = np.clip(bgr * brightness, 0, 255).astype(np.uint8)
            sprite = np.dstack([bgr, alpha])
        else:
            brightness = random.uniform(0.85, 1.15)
            sprite = np.clip(sprite * brightness, 0, 255).astype(np.uint8)
        
        # Random blur (sometimes)
        if random.random() < 0.2:
            sprite = cv2.GaussianBlur(sprite, (3, 3), 0)
        
        return sprite
    
    def paste_sprite(self, background: np.ndarray, sprite: np.ndarray, 
                    x: int, y: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Paste sprite onto background, return bbox"""
        h_s, w_s = sprite.shape[:2]
        h_b, w_b = background.shape[:2]
        
        # Ensure sprite fits
        if x + w_s > w_b:
            w_s = w_b - x
        if y + h_s > h_b:
            h_s = h_b - y
        if x < 0:
            w_s += x
            x = 0
        if y < 0:
            h_s += y
            y = 0
        
        if w_s <= 0 or h_s <= 0:
            return background, None
        
        sprite = sprite[:h_s, :w_s]
        
        # Handle alpha channel
        if len(sprite.shape) == 3 and sprite.shape[2] == 4:
            # Has alpha
            alpha = sprite[:, :, 3:] / 255.0
            sprite_bgr = sprite[:, :, :3]
            
            bg_region = background[y:y+h_s, x:x+w_s]
            blended = (alpha * sprite_bgr + (1 - alpha) * bg_region).astype(np.uint8)
            background[y:y+h_s, x:x+w_s] = blended
        else:
            # No alpha, just paste
            background[y:y+h_s, x:x+w_s] = sprite
        
        # Return bbox
        bbox = (x, y, x + w_s, y + h_s)
        return background, bbox
    
    def generate_image(self, image_id: int) -> Tuple[np.ndarray, List[Dict]]:
        """Generate single synthetic image with annotations"""
        # Create background
        background = self.create_arena_background()
        
        # Decide number of troops (3-15 per image)
        num_troops = random.randint(3, 15)
        
        annotations = []
        placed_bboxes = []
        
        # Select classes (favor classes with more sprites)
        class_weights = {cls: len(sprites) for cls, sprites in self.sprites.items()}
        total_weight = sum(class_weights.values())
        class_probs = {cls: weight / total_weight for cls, weight in class_weights.items()}
        
        classes = list(class_probs.keys())
        probs = list(class_probs.values())
        
        for _ in range(num_troops):
            # Select random class
            class_name = random.choices(classes, weights=probs, k=1)[0]
            
            # Select random sprite from this class
            sprite = random.choice(self.sprites[class_name]).copy()
            
            # Augment sprite
            sprite = self.augment_sprite(sprite)
            
            # Random position (avoid edges)
            margin = 20
            max_x = self.image_size - sprite.shape[1] - margin
            max_y = self.image_size - sprite.shape[0] - margin
            
            if max_x <= margin or max_y <= margin:
                continue
            
            x = random.randint(margin, max_x)
            y = random.randint(margin, max_y)
            
            # Check overlap (simple check)
            overlap = False
            new_bbox = (x, y, x + sprite.shape[1], y + sprite.shape[0])
            
            for placed_bbox in placed_bboxes:
                if self.bboxes_overlap(new_bbox, placed_bbox):
                    overlap = True
                    break
            
            # Allow some overlap (realistic)
            if overlap and random.random() < 0.7:
                continue
            
            # Paste sprite
            background, bbox = self.paste_sprite(background, sprite, x, y)
            
            if bbox:
                placed_bboxes.append(bbox)
                annotations.append({
                    'class_name': class_name,
                    'class_id': self.class_to_idx[class_name],
                    'bbox': bbox
                })
        
        return background, annotations
    
    def bboxes_overlap(self, bbox1: Tuple, bbox2: Tuple, threshold: float = 0.5) -> bool:
        """Check if two bboxes overlap significantly"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Calculate intersection
        x_left = max(x1_min, x2_min)
        y_top = max(y1_min, y2_min)
        x_right = min(x1_max, x2_max)
        y_bottom = min(y1_max, y2_max)
        
        if x_right < x_left or y_bottom < y_top:
            return False
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        overlap_ratio = intersection_area / min(bbox1_area, bbox2_area)
        
        return overlap_ratio > threshold
    
    def bbox_to_yolo(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
        """Convert bbox to YOLO format (normalized x_center, y_center, width, height)"""
        x1, y1, x2, y2 = bbox
        
        x_center = ((x1 + x2) / 2) / self.image_size
        y_center = ((y1 + y2) / 2) / self.image_size
        width = (x2 - x1) / self.image_size
        height = (y2 - y1) / self.image_size
        
        return x_center, y_center, width, height
    
    def save_image_and_labels(self, image_id: int, image: np.ndarray, annotations: List[Dict]):
        """Save image and YOLO label file"""
        # Save image
        image_file = self.images_dir / f"synthetic_{image_id:06d}.jpg"
        cv2.imwrite(str(image_file), image)
        
        # Save label
        label_file = self.labels_dir / f"synthetic_{image_id:06d}.txt"
        
        with open(label_file, 'w') as f:
            for ann in annotations:
                class_id = ann['class_id']
                x_center, y_center, width, height = self.bbox_to_yolo(ann['bbox'])
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    def generate_dataset(self, num_images: int):
        """Generate complete synthetic dataset"""
        print(f"\n🎨 Generating {num_images} synthetic images...")
        print(f"{'='*60}\n")
        
        for i in range(num_images):
            # Generate image
            image, annotations = self.generate_image(i)
            
            # Save
            self.save_image_and_labels(i, image, annotations)
            
            if (i + 1) % 100 == 0:
                print(f"  Generated {i + 1}/{num_images} images...")
        
        print(f"\n✅ Generated {num_images} images!")
        
        # Create data.yaml
        self.create_data_yaml()
        
        # Print statistics
        self.print_statistics()
    
    def create_data_yaml(self):
        """Create data.yaml for YOLO training"""
        yaml_content = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/train',  # Using same for now
            'nc': len(self.class_to_idx),
            'names': list(self.class_to_idx.keys())
        }
        
        yaml_file = self.output_dir / 'data.yaml'
        with open(yaml_file, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)
        
        print(f"\n💾 Created {yaml_file}")
    
    def print_statistics(self):
        """Print dataset statistics"""
        total_images = len(list(self.images_dir.glob('*.jpg')))
        total_labels = len(list(self.labels_dir.glob('*.txt')))
        
        print(f"\n{'='*60}")
        print("DATASET STATISTICS")
        print(f"{'='*60}")
        print(f"Total images: {total_images}")
        print(f"Total label files: {total_labels}")
        print(f"Classes: {len(self.class_to_idx)}")
        print(f"\nClass mapping:")
        for class_name, class_id in sorted(self.class_to_idx.items(), key=lambda x: x[1]):
            print(f"  {class_id:2d}: {class_name}")
        print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic YOLO dataset')
    parser.add_argument('--sprites', required=True, help='Path to sprite library')
    parser.add_argument('--output', default='yolo_synthetic_dataset', help='Output directory')
    parser.add_argument('--num_images', type=int, default=2000, help='Number of images to generate')
    parser.add_argument('--image_size', type=int, default=640, help='Image size (default: 640)')
    
    args = parser.parse_args()
    
    # Generate dataset
    generator = SyntheticDataGenerator(
        sprite_dir=args.sprites,
        output_dir=args.output,
        image_size=args.image_size
    )
    
    generator.generate_dataset(args.num_images)
    
    print(f"\n✅ Synthetic dataset ready!")
    print(f"\n📂 Output: {args.output}")
    print(f"\n🚀 Next step: Train YOLO")
    print(f"   yolo train data={args.output}/data.yaml model=yolov8n.pt epochs=100")


if __name__ == "__main__":
    main()