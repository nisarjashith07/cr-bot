"""
Tower Health Screenshot Capture Tool
Captures and saves tower health regions so we can see what they look like
and tune the OCR preprocessing accordingly
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
from pathlib import Path
from capture.scrcpy_capture import ScrcpyCapture
import config


def capture_tower_health_samples():
    """
    Interactive tool to capture tower health screenshots
    Press keys to save different tower regions
    """
    print("\n" + "="*60)
    print("Tower Health Screenshot Capture Tool")
    print("="*60)
    print("\nThis will help us see what tower health numbers look like")
    print("so we can optimize OCR preprocessing.")
    print("\nMake sure you're IN A MATCH with all towers visible!")
    input("Press Enter when ready...")
    
    # Create output directory
    output_dir = Path('tower_health_samples')
    output_dir.mkdir(exist_ok=True)
    
    # Initialize capture
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)
    
    try:
        print("\nStarting scrcpy...")
        capture.start()
        print("Waiting for stream...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("❌ Scrcpy failed to start!")
            return
        
        print("✅ Stream ready!")
        
        print("\n" + "-"*60)
        print("CONTROLS:")
        print("  1 - Save my left tower")
        print("  2 - Save my king tower")
        print("  3 - Save my right tower")
        print("  4 - Save enemy left tower")
        print("  5 - Save enemy king tower")
        print("  6 - Save enemy right tower")
        print("  a - Auto-save all 6 towers")
        print("  s - Save full screenshot")
        print("  q - Quit")
        print("-"*60)
        
        counts = {name: 0 for name in config.TOWER_HEALTH_REGIONS.keys()}
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Create visualization
            vis_frame = frame.copy()
            
            # Draw all tower regions with labels
            tower_labels = {
                'my_left_tower': ('My Left (1)', (0, 255, 0)),
                'my_king_tower': ('My King (2)', (0, 255, 0)),
                'my_right_tower': ('My Right (3)', (0, 255, 0)),
                'enemy_left_tower': ('Enemy Left (4)', (0, 0, 255)),
                'enemy_king_tower': ('Enemy King (5)', (0, 0, 255)),
                'enemy_right_tower': ('Enemy Right (6)', (0, 0, 255)),
            }
            
            for tower_name, region_coords in config.TOWER_HEALTH_REGIONS.items():
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                label, color = tower_labels[tower_name]
                
                # Draw box
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label with count
                count = counts[tower_name]
                label_text = f"{label} [{count}]"
                cv2.putText(vis_frame, label_text, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Show extracted region in corner (scaled up)
                if x2 > x1 and y2 > y1:
                    tower_img = frame[y1:y2, x1:x2]
                    if tower_img.size > 0:
                        # Scale up for visibility
                        scale = 3
                        tower_large = cv2.resize(tower_img, 
                                                (tower_img.shape[1] * scale, 
                                                 tower_img.shape[0] * scale),
                                                interpolation=cv2.INTER_NEAREST)
                        
                        # Position in grid (3x2)
                        tower_idx = list(config.TOWER_HEALTH_REGIONS.keys()).index(tower_name)
                        row = tower_idx // 3
                        col = tower_idx % 3
                        
                        preview_h = tower_large.shape[0]
                        preview_w = tower_large.shape[1]
                        
                        y_offset = 10 + row * (preview_h + 10)
                        x_offset = w - (3 * (preview_w + 10))
                        
                        x_start = x_offset + col * (preview_w + 10)
                        y_start = y_offset
                        
                        # Draw preview
                        if (y_start + preview_h < h and 
                            x_start + preview_w < w):
                            vis_frame[y_start:y_start+preview_h, 
                                    x_start:x_start+preview_w] = tower_large
                            cv2.rectangle(vis_frame, 
                                        (x_start, y_start),
                                        (x_start + preview_w, y_start + preview_h),
                                        color, 2)
            
            # Instructions
            cv2.putText(vis_frame, "Press 1-6 to save individual | A: save all | Q: quit", 
                       (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Tower Health Capture", vis_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save full screenshot
                timestamp = int(time.time())
                filename = f"full_screenshot_{timestamp}.png"
                cv2.imwrite(str(output_dir / filename), frame)
                print(f"💾 Saved full screenshot: {filename}")
            elif key == ord('a'):
                # Auto-save all towers
                timestamp = int(time.time())
                saved = []
                for tower_name, region_coords in config.TOWER_HEALTH_REGIONS.items():
                    x1 = int(region_coords[0] * w)
                    y1 = int(region_coords[1] * h)
                    x2 = int(region_coords[2] * w)
                    y2 = int(region_coords[3] * h)
                    
                    if x2 > x1 and y2 > y1:
                        tower_img = frame[y1:y2, x1:x2]
                        if tower_img.size > 0:
                            filename = f"{tower_name}_{counts[tower_name]:03d}_{timestamp}.png"
                            cv2.imwrite(str(output_dir / filename), tower_img)
                            counts[tower_name] += 1
                            saved.append(tower_name)
                
                print(f"💾 Auto-saved all towers: {', '.join(saved)}")
            elif ord('1') <= key <= ord('6'):
                # Save individual tower
                tower_idx = key - ord('1')
                tower_name = list(config.TOWER_HEALTH_REGIONS.keys())[tower_idx]
                region_coords = config.TOWER_HEALTH_REGIONS[tower_name]
                
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                if x2 > x1 and y2 > y1:
                    tower_img = frame[y1:y2, x1:x2]
                    if tower_img.size > 0:
                        timestamp = int(time.time())
                        filename = f"{tower_name}_{counts[tower_name]:03d}_{timestamp}.png"
                        cv2.imwrite(str(output_dir / filename), tower_img)
                        counts[tower_name] += 1
                        print(f"💾 Saved {tower_name}: {filename}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("CAPTURE SUMMARY")
        print("="*60)
        for tower_name, count in counts.items():
            print(f"  {tower_name}: {count} samples")
        
        total = sum(counts.values())
        print(f"\nTotal samples: {total}")
        print(f"Saved to: {output_dir}/")
        print()
        print("Next steps:")
        print("  1. Look at the saved images")
        print("  2. Check what the numbers look like")
        print("  3. Tune OCR preprocessing in fast_detector.py")
        print("="*60)


def analyze_saved_samples():
    """
    Analyze saved samples and show preprocessing steps
    """
    print("\n" + "="*60)
    print("Tower Health Sample Analyzer")
    print("="*60)
    
    samples_dir = Path('tower_health_samples')
    
    if not samples_dir.exists():
        print(f"\n❌ Directory not found: {samples_dir}/")
        print("Run capture mode first!")
        return
    
    # Find all tower health images
    images = list(samples_dir.glob('*.png'))
    images = [img for img in images if not img.name.startswith('full_')]
    
    if not images:
        print("\n❌ No tower health samples found!")
        return
    
    print(f"\nFound {len(images)} samples")
    print("Showing preprocessing steps...")
    print("\nPress any key to cycle through samples, ESC to quit")
    
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Original
        original = img.copy()
        
        # Preprocessing steps
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Binary threshold
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if needed
        if np.mean(binary) > 127:
            binary_inv = cv2.bitwise_not(binary)
        else:
            binary_inv = binary
        
        # Scale up for display
        scale = 8
        h, w = original.shape[:2]
        
        original_large = cv2.resize(original, (w * scale, h * scale), 
                                   interpolation=cv2.INTER_NEAREST)
        gray_large = cv2.resize(gray, (w * scale, h * scale), 
                               interpolation=cv2.INTER_NEAREST)
        enhanced_large = cv2.resize(enhanced, (w * scale, h * scale), 
                                   interpolation=cv2.INTER_NEAREST)
        binary_large = cv2.resize(binary, (w * scale, h * scale), 
                                 interpolation=cv2.INTER_NEAREST)
        binary_inv_large = cv2.resize(binary_inv, (w * scale, h * scale), 
                                     interpolation=cv2.INTER_NEAREST)
        
        # Convert grayscale back to BGR for concatenation
        gray_large = cv2.cvtColor(gray_large, cv2.COLOR_GRAY2BGR)
        enhanced_large = cv2.cvtColor(enhanced_large, cv2.COLOR_GRAY2BGR)
        binary_large = cv2.cvtColor(binary_large, cv2.COLOR_GRAY2BGR)
        binary_inv_large = cv2.cvtColor(binary_inv_large, cv2.COLOR_GRAY2BGR)
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(original_large, "Original", (5, 20), font, 0.5, (0, 255, 0), 1)
        cv2.putText(gray_large, "Grayscale", (5, 20), font, 0.5, (0, 255, 0), 1)
        cv2.putText(enhanced_large, "CLAHE", (5, 20), font, 0.5, (0, 255, 0), 1)
        cv2.putText(binary_large, "Binary", (5, 20), font, 0.5, (0, 255, 0), 1)
        cv2.putText(binary_inv_large, "Binary Inverted (for OCR)", (5, 20), font, 0.5, (0, 255, 0), 1)
        
        # Stack images
        row1 = np.hstack([original_large, gray_large, enhanced_large])
        row2 = np.hstack([binary_large, binary_inv_large, 
                         np.zeros_like(binary_inv_large)])
        
        combined = np.vstack([row1, row2])
        
        # Show filename
        title = f"Analyzing: {img_path.name}"
        cv2.putText(combined, title, (10, combined.shape[0] - 10),
                   font, 0.7, (0, 255, 255), 2)
        
        cv2.imshow("Tower Health Analysis", combined)
        
        key = cv2.waitKey(0) & 0xFF
        if key == 27:  # ESC
            break
    
    cv2.destroyAllWindows()
    print("\n✅ Analysis complete!")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Tower Health Capture Tool")
    parser.add_argument('--mode', choices=['capture', 'analyze'], 
                       default='capture',
                       help='Capture samples or analyze saved samples')
    
    args = parser.parse_args()
    
    if args.mode == 'capture':
        capture_tower_health_samples()
    elif args.mode == 'analyze':
        analyze_saved_samples()