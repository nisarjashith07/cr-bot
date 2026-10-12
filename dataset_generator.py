"""
IMPROVED Synthetic Clash Royale Digit Dataset Generator
Now with MUCH more realistic augmentations to match actual gameplay!

Key improvements:
- Glow/shadow effects (CR has glowing numbers)
- More aggressive blur/noise
- Background texture variation
- Color bleeding
- Stroke/outline effects
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from pathlib import Path
import random
from typing import List, Tuple
import os


class RealisticCRDigitGenerator:
    """
    Generate REALISTIC synthetic digit images that actually look like CR gameplay
    Much heavier augmentation than before!
    """
    
    def __init__(self, font_path: str, output_dir='cr_digit_dataset_realistic'):
        self.font_path = font_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        for i in range(11):
            (self.output_dir / f'digit_{i}').mkdir(exist_ok=True)
        
        # Font sizes (CR varies between 16-32px depending on resolution)
        self.font_sizes = [16, 18, 20, 22, 24, 26, 28, 30, 32]
        self.fonts = {}
        
        try:
            for size in self.font_sizes:
                self.fonts[size] = ImageFont.truetype(font_path, size)
            print(f"✅ Loaded font: {font_path}")
        except Exception as e:
            print(f"❌ Failed to load font: {e}")
            self.fonts = {24: ImageFont.load_default()}
        
        # CR uses WHITE/YELLOW numbers with GLOW on DARK backgrounds
        self.text_colors = [
            (255, 255, 255),  # Pure white
            (255, 255, 245),  # Warm white
            (255, 255, 230),  # Slight yellow
            (250, 250, 255),  # Slight blue tint
            (245, 245, 245),  # Dim white
        ]
        
        # CR backgrounds are dark blue/purple/black
        self.bg_colors = [
            (15, 25, 45),   # Dark blue
            (20, 30, 50),   # Medium dark blue
            (25, 35, 55),   # Lighter dark blue
            (10, 20, 35),   # Very dark
            (30, 40, 60),   # Arena-ish
            (18, 28, 42),   # Purple tint
        ]
        
        self.counts = {i: 0 for i in range(11)}
    
    def generate_digit_with_glow(self, digit: int, font_size: int, 
                                 text_color: Tuple[int, int, int],
                                 bg_color: Tuple[int, int, int]) -> np.ndarray:
        """
        Generate digit with GLOW effect (CR numbers glow!)
        This is KEY to making it look realistic
        """
        img_size = (64, 48)  # Larger for glow
        
        # Create base image
        img = Image.new('RGB', img_size, color=bg_color)
        draw = ImageDraw.Draw(img)
        
        text = str(digit)
        font = self.fonts.get(font_size, self.fonts[24])
        
        # Get text size and center
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (img_size[0] - text_width) // 2
        y = (img_size[1] - text_height) // 2 - 2
        
        # Draw SHADOW first (darker)
        if random.random() > 0.3:
            shadow_offset = random.randint(1, 2)
            shadow_color = tuple(max(0, c - 50) for c in bg_color)
            draw.text((x + shadow_offset, y + shadow_offset), text, 
                     fill=shadow_color, font=font)
        
        # Draw GLOW (multiple layers with decreasing opacity)
        if random.random() > 0.2:
            glow_layers = random.randint(2, 4)
            for i in range(glow_layers):
                offset = i + 1
                glow_alpha = int(100 / (i + 1))  # Fade out
                
                # Create glow layer
                glow_img = Image.new('RGBA', img_size, color=(0, 0, 0, 0))
                glow_draw = ImageDraw.Draw(glow_img)
                
                # Glow color (slightly colored)
                glow_color = tuple(max(100, c - 30) for c in text_color) + (glow_alpha,)
                
                # Draw at offset positions
                for dx in [-offset, 0, offset]:
                    for dy in [-offset, 0, offset]:
                        if dx == 0 and dy == 0:
                            continue
                        glow_draw.text((x + dx, y + dy), text, 
                                      fill=glow_color, font=font)
                
                # Blur the glow
                glow_img = glow_img.filter(ImageFilter.GaussianBlur(offset * 0.8))
                
                # Composite
                img = Image.alpha_composite(img.convert('RGBA'), glow_img).convert('RGB')
        
        # Draw main text (bright)
        draw = ImageDraw.Draw(img)
        draw.text((x, y), text, fill=text_color, font=font)
        
        # Optional: Add slight stroke/outline
        if random.random() > 0.6:
            stroke_color = tuple(max(0, c - 80) for c in text_color)
            # Draw outline by drawing at offset positions
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                draw.text((x + dx, y + dy), text, fill=stroke_color, font=font)
            # Redraw main text on top
            draw.text((x, y), text, fill=text_color, font=font)
        
        return np.array(img)
    
    def apply_extreme_augmentations(self, img: np.ndarray) -> np.ndarray:
        """
        Apply EXTREME augmentations to match real gameplay
        Much more aggressive than before!
        """
        pil_img = Image.fromarray(img)
        
        # Heavy blur (gameplay footage is often blurry)
        blur_type = random.random()
        if blur_type > 0.6:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        elif blur_type > 0.3:
            pil_img = pil_img.filter(ImageFilter.BLUR)
        
        # Motion blur (from fast movement)
        if random.random() > 0.7:
            kernel_size = random.choice([3, 5, 7])
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[kernel_size // 2, :] = 1 / kernel_size  # Horizontal motion
            if random.random() > 0.5:
                kernel = kernel.T  # Vertical motion
            
            img_np = np.array(pil_img)
            img_np = cv2.filter2D(img_np, -1, kernel)
            pil_img = Image.fromarray(img_np)
        
        # Brightness variation (different lighting conditions)
        if random.random() > 0.1:
            enhancer = ImageEnhance.Brightness(pil_img)
            factor = random.uniform(0.6, 1.4)  # More extreme
            pil_img = enhancer.enhance(factor)
        
        # Contrast variation
        if random.random() > 0.1:
            enhancer = ImageEnhance.Contrast(pil_img)
            factor = random.uniform(0.7, 1.6)  # More extreme
            pil_img = enhancer.enhance(factor)
        
        # Color shift (different screen settings)
        if random.random() > 0.4:
            enhancer = ImageEnhance.Color(pil_img)
            factor = random.uniform(0.8, 1.3)
            pil_img = enhancer.enhance(factor)
        
        # Rotation
        if random.random() > 0.5:
            angle = random.uniform(-5, 5)  # More rotation
            pil_img = pil_img.rotate(angle, fillcolor=tuple(pil_img.getpixel((0, 0))))
        
        img = np.array(pil_img)
        
        # Heavy noise (compression artifacts)
        if random.random() > 0.2:
            noise_level = random.randint(5, 15)  # More noise
            noise = np.random.normal(0, noise_level, img.shape)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
        # Salt and pepper noise
        if random.random() > 0.7:
            noise_mask = np.random.random(img.shape[:2])
            img[noise_mask < 0.01] = 255  # Salt
            img[noise_mask > 0.99] = 0    # Pepper
        
        # JPEG compression (streaming artifacts)
        if random.random() > 0.3:
            quality = random.randint(60, 90)  # Lower quality
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, encimg = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), encode_param)
            img = cv2.imdecode(encimg, 1)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Background texture variation
        if random.random() > 0.5:
            # Add texture to background
            texture = np.random.randint(-15, 15, img.shape, dtype=np.int16)
            
            # Mask: only apply to dark areas (background)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            bg_mask = gray < 100
            
            for i in range(3):
                channel = img[:, :, i].astype(np.int16)
                channel[bg_mask] += texture[:, :, i][bg_mask]
                img[:, :, i] = np.clip(channel, 0, 255).astype(np.uint8)
        
        # Color bleeding (from glow/blur)
        if random.random() > 0.6:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        
        # Random scaling
        if random.random() > 0.5:
            scale = random.uniform(0.85, 1.15)
            h, w = img.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            
            # Crop or pad back
            if scale > 1:
                start_y = (new_h - h) // 2
                start_x = (new_w - w) // 2
                img = img[start_y:start_y+h, start_x:start_x+w]
            else:
                pad_y = (h - new_h) // 2
                pad_x = (w - new_w) // 2
                bg_color = tuple(int(img[0, 0, i]) for i in range(3))
                img = cv2.copyMakeBorder(img, pad_y, h-new_h-pad_y, 
                                        pad_x, w-new_w-pad_x, 
                                        cv2.BORDER_CONSTANT, value=bg_color)
        
        # Random pixel shift (chromatic aberration)
        if random.random() > 0.8:
            shift = random.randint(1, 2)
            img_shifted = img.copy()
            img_shifted[:, :, 0] = np.roll(img[:, :, 0], shift, axis=1)  # Shift red
            img = cv2.addWeighted(img, 0.7, img_shifted, 0.3, 0)
        
        return img
    
    def generate_dataset(self, samples_per_digit=1000, preview=True):
        """Generate realistic dataset with heavy augmentation"""
        
        print(f"\n{'='*60}")
        print(f"🎮 Generating REALISTIC CR Digit Dataset")
        print(f"{'='*60}")
        print(f"Samples per digit: {samples_per_digit}")
        print(f"Total images: {samples_per_digit * 11}")
        print(f"Font: {self.font_path}")
        print(f"Output: {self.output_dir}")
        print()
        print("⚠️  Using HEAVY augmentation for realism:")
        print("   ✓ Glow effects")
        print("   ✓ Shadow effects")
        print("   ✓ Heavy blur/noise")
        print("   ✓ Compression artifacts")
        print("   ✓ Color variations")
        print("   ✓ Background textures")
        print()
        
        preview_images = []
        
        for digit in range(11):
            print(f"Generating digit {digit}... ", end='', flush=True)
            
            for i in range(samples_per_digit):
                # Random parameters
                font_size = random.choice(self.font_sizes)
                text_color = random.choice(self.text_colors)
                bg_color = random.choice(self.bg_colors)
                
                # Add color variation
                text_color = tuple(
                    max(200, min(255, c + random.randint(-15, 15))) 
                    for c in text_color
                )
                bg_color = tuple(
                    max(0, min(100, c + random.randint(-10, 10))) 
                    for c in bg_color
                )
                
                # Generate with glow
                img = self.generate_digit_with_glow(digit, font_size, text_color, bg_color)
                
                # Apply extreme augmentations
                img_aug = self.apply_extreme_augmentations(img)
                
                # Resize to standard CNN input size
                img_aug = cv2.resize(img_aug, (32, 24), interpolation=cv2.INTER_AREA)
                
                # Save
                filename = f'digit_{digit}_{i:04d}.png'
                save_path = self.output_dir / f'digit_{digit}' / filename
                
                img_bgr = cv2.cvtColor(img_aug, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(save_path), img_bgr)
                
                # Preview
                if preview and i < 10:
                    preview_images.append((digit, img_aug))
                
                self.counts[digit] += 1
            
            print(f"✓ ({self.counts[digit]} images)")
        
        print(f"\n{'='*60}")
        print(f"✅ Realistic Dataset Generated!")
        print(f"{'='*60}")
        print(f"Total: {sum(self.counts.values())} images")
        print(f"Location: {self.output_dir}")
        print()
        print("Next steps:")
        print("  1. python cr_digit_classifier.py train")
        print("  2. Test on REAL gameplay: python test_detector.py --mode cnn")
        print("  3. If still fails, collect real data from gameplay video")
        print()
        
        if preview and preview_images:
            self._show_preview(preview_images)
    
    def _show_preview(self, preview_images: List[Tuple[int, np.ndarray]]):
        """Show preview grid"""
        print("Showing preview (close window to continue)...")
        
        rows = 11
        cols = 10
        cell_h, cell_w = 24, 32
        margin = 3
        
        grid_h = rows * (cell_h + margin) + margin
        grid_w = cols * (cell_w + margin) + margin
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        grid.fill(30)
        
        for idx, (digit, img) in enumerate(preview_images):
            row = digit
            col = idx % cols
            
            y = row * (cell_h + margin) + margin
            x = col * (cell_w + margin) + margin
            
            grid[y:y+cell_h, x:x+cell_w] = img
        
        # Add labels
        for i in range(11):
            y = i * (cell_h + margin) + margin + 15
            cv2.putText(grid, str(i), (2, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Scale up
        grid_large = cv2.resize(grid, (grid_w*2, grid_h*2), 
                               interpolation=cv2.INTER_NEAREST)
        
        cv2.putText(grid_large, "Realistic Dataset Preview (10 samples per digit)", 
                   (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Preview', grid_large)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ============= USAGE =============

if __name__ == '__main__':
    import sys
    
    print("""
╔════════════════════════════════════════════════════════════╗
║  REALISTIC Synthetic CR Digit Generator V2                ║
║  Now with glow, shadows, and heavy augmentation!          ║
╚════════════════════════════════════════════════════════════╝

RECOMMENDED: Use a BOLD font for best results!

System fonts:
  Windows: C:/Windows/Fonts/arialbd.ttf
  Windows: C:/Windows/Fonts/impact.ttf
  Mac: /System/Library/Fonts/Supplemental/Arial Bold.ttf
  Linux: /usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf
""")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python synthetic_digit_generator_v2.py <font_path> [samples_per_digit]")
        print("\nExample:")
        print("  python synthetic_digit_generator_v2.py C:/Windows/Fonts/arialbd.ttf 1000")
        print()
        print("Recommended: 1000+ samples per digit for best results")
        sys.exit(1)
    
    font_path = sys.argv[1]
    samples_per_digit = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    
    if not os.path.exists(font_path):
        print(f"❌ Font not found: {font_path}")
        sys.exit(1)
    
    # Generate
    generator = RealisticCRDigitGenerator(font_path, output_dir='cr_digit_dataset_realistic')
    generator.generate_dataset(samples_per_digit=samples_per_digit, preview=True)
    
    print("\n" + "="*60)
    print("✅ Done! Now train with the FIXED classifier:")
    print("="*60)
    print()
    print("1. Use the improved training script:")
    print("   python cr_digit_classifier.py train")
    print()
    print("2. The script should use: cr_digit_dataset_realistic/")
    print()
    print("3. Test on real gameplay:")
    print("   python test_detector.py --mode cnn")
    print()
    print("4. If still doesn't work well:")
    print("   Collect 200+ real samples from gameplay:")
    print("   python cr_digit_classifier.py collect <your_gameplay.mp4>")
    print("="*60)