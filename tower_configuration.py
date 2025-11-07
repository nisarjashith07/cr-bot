"""
Tower Health Region Calibration
Interactive tool to identify and calibrate regions for reading tower health numbers
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import time
from capture.scrcpy_capture import ScrcpyCapture
from pathlib import Path
import config


def preprocess_for_ocr(img):
    """Preprocess image to make numbers more readable"""
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Increase contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Threshold to get white text on black background
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Invert if needed (we want white text on black bg)
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
    
    return binary


def tower_health_calibration():
    """
    Interactive tool to calibrate tower health regions
    Helps identify where health numbers appear for all 6 towers
    """
    print("\n" + "="*70)
    print("TOWER HEALTH REGION CALIBRATOR")
    print("="*70)
    print("\nThis tool will help you identify regions for reading tower health values")
    print("\nYou need to calibrate 6 regions:")
    print("  1. Your Left Tower")
    print("  2. Your Right Tower")
    print("  3. Your King Tower")
    print("  4. Enemy Left Tower")
    print("  5. Enemy Right Tower")
    print("  6. Enemy King Tower")
    print("\nHealth values are typically 4-digit numbers displayed above/near towers")
    print("="*70)
    
    # Check if there are existing regions
    if hasattr(config, 'TOWER_HEALTH_REGIONS'):
        print("\nExisting TOWER_HEALTH_REGIONS found:")
        for name, region in config.TOWER_HEALTH_REGIONS.items():
            print(f"  {name}: {region}")
    else:
        print("\nNo existing regions found - we'll create new ones")
    
    input("\nPress Enter to start scrcpy capture...")
    
    # Start scrcpy capture
    print("\nStarting scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        print("✅ Capture ready!")
        print("\nGet into a match and position your camera to see towers clearly...")
        input("Press Enter when ready...")
        
        # Initial region proposals (you'll adjust these)
        # Format: (x1, y1, x2, y2) in normalized coordinates
        working_regions = {
            'my_left_tower': [0.100, 0.450, 0.250, 0.500],
            'my_right_tower': [0.750, 0.450, 0.900, 0.500],
            'my_king_tower': [0.420, 0.550, 0.580, 0.600],
            'enemy_left_tower': [0.100, 0.150, 0.250, 0.200],
            'enemy_right_tower': [0.750, 0.150, 0.900, 0.200],
            'enemy_king_tower': [0.420, 0.100, 0.580, 0.150],
        }
        
        tower_names = list(working_regions.keys())
        current_tower = 0
        show_processed = False
        
        print("\n" + "="*70)
        print("INTERACTIVE CALIBRATION")
        print("="*70)
        print("\nControls:")
        print("  1-6: Select tower (1=My Left, 2=My Right, 3=My King, 4=Enemy Left, 5=Enemy Right, 6=Enemy King)")
        print("  I/K: Move region up/down")
        print("  J/L: Move region left/right")
        print("  W/S: Adjust height (W=taller, S=shorter)")
        print("  A/D: Adjust width (A=narrower, D=wider)")
        print("  P: Toggle processed view (see OCR preprocessing)")
        print("  T: Test OCR on current region")
        print("  R: Reset to default positions")
        print("  SPACE: Save current region as finalized")
        print("  C: Copy config to clipboard")
        print("  Q: Quit")
        print("="*70)
        
        finalized_towers = set()
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            vis = frame.copy()
            
            # Draw all tower regions
            for i, (tower_name, region) in enumerate(working_regions.items()):
                x1 = int(region[0] * w)
                y1 = int(region[1] * h)
                x2 = int(region[2] * w)
                y2 = int(region[3] * h)
                
                # Ensure valid coordinates
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                
                # Color coding
                is_selected = (i == current_tower)
                is_finalized = tower_name in finalized_towers
                
                if is_selected:
                    color = (0, 255, 0)  # Green for selected
                    thickness = 3
                elif is_finalized:
                    color = (255, 0, 255)  # Magenta for finalized
                    thickness = 2
                else:
                    color = (0, 165, 255)  # Orange for unfinalized
                    thickness = 2
                
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
                
                # Label with tower name
                label = tower_name.replace('_', ' ').title()
                if is_finalized:
                    label += " ✓"
                
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(vis, (x1, y1 - label_size[1] - 8), 
                            (x1 + label_size[0] + 4, y1), color, -1)
                cv2.putText(vis, label, (x1 + 2, y1 - 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                
                # Show preview of selected region
                if is_selected and x2 > x1 and y2 > y1:
                    tower_img = frame[y1:y2, x1:x2]
                    
                    if tower_img.size > 0:
                        # Create preview window in corner
                        preview_h = 100
                        preview_w = int((x2 - x1) * preview_h / (y2 - y1)) if y2 > y1 else 100
                        preview_w = max(preview_w, 50)
                        
                        try:
                            preview = cv2.resize(tower_img, (preview_w, preview_h))
                            
                            # Choose view
                            if show_processed:
                                preview = preprocess_for_ocr(preview)
                                preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
                            
                            # Position in top-left corner
                            py, px = 10, 10
                            pye, pxe = py + preview_h, px + preview_w
                            
                            if pye < h and pxe < w:
                                vis[py:pye, px:pxe] = preview
                                cv2.rectangle(vis, (px-2, py-2), (pxe+2, pye+2), (0, 255, 0), 2)
                                mode_text = "Processed" if show_processed else "Original"
                                cv2.putText(vis, f"{label} ({mode_text})", (px, py-8),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        except:
                            pass
            
            # Instructions overlay
            tower_label = tower_names[current_tower].replace('_', ' ').title()
            info_y = h - 140
            
            cv2.rectangle(vis, (0, info_y - 10), (w, h), (0, 0, 0), -1)
            
            cv2.putText(vis, f"Calibrating: {tower_label}", (10, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, f"Finalized: {len(finalized_towers)}/6 towers", (10, info_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if len(finalized_towers) == 6 else (255, 255, 255), 2)
            cv2.putText(vis, "1-6:Select | I/K:Up/Down | J/L:Left/Right | W/S:Height | A/D:Width | P:Toggle | T:Test | SPACE:Save | Q:Quit", 
                       (10, info_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            region = working_regions[tower_names[current_tower]]
            cv2.putText(vis, f"Region: ({region[0]:.3f}, {region[1]:.3f}, {region[2]:.3f}, {region[3]:.3f})", 
                       (10, info_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            cv2.imshow("Tower Health Calibrator", vis)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif ord('1') <= key <= ord('6'):
                current_tower = key - ord('1')
                if current_tower < len(tower_names):
                    print(f"\nSelected: {tower_names[current_tower]}")
            elif key == ord('i'):  # Move up
                working_regions[tower_names[current_tower]][1] = max(0.0, working_regions[tower_names[current_tower]][1] - 0.005)
                working_regions[tower_names[current_tower]][3] = max(0.0, working_regions[tower_names[current_tower]][3] - 0.005)
                print(f"Moved up: y1={working_regions[tower_names[current_tower]][1]:.3f}")
            elif key == ord('k'):  # Move down
                working_regions[tower_names[current_tower]][1] = min(1.0, working_regions[tower_names[current_tower]][1] + 0.005)
                working_regions[tower_names[current_tower]][3] = min(1.0, working_regions[tower_names[current_tower]][3] + 0.005)
                print(f"Moved down: y1={working_regions[tower_names[current_tower]][1]:.3f}")
            elif key == ord('j'):  # Move left
                working_regions[tower_names[current_tower]][0] = max(0.0, working_regions[tower_names[current_tower]][0] - 0.005)
                working_regions[tower_names[current_tower]][2] = max(0.0, working_regions[tower_names[current_tower]][2] - 0.005)
                print(f"Moved left: x1={working_regions[tower_names[current_tower]][0]:.3f}")
            elif key == ord('l'):  # Move right
                working_regions[tower_names[current_tower]][0] = min(1.0, working_regions[tower_names[current_tower]][0] + 0.005)
                working_regions[tower_names[current_tower]][2] = min(1.0, working_regions[tower_names[current_tower]][2] + 0.005)
                print(f"Moved right: x1={working_regions[tower_names[current_tower]][0]:.3f}")
            elif key == ord('w'):  # Make taller
                working_regions[tower_names[current_tower]][1] = max(0.0, working_regions[tower_names[current_tower]][1] - 0.005)
            elif key == ord('s'):  # Make shorter
                working_regions[tower_names[current_tower]][1] = min(working_regions[tower_names[current_tower]][3] - 0.01,
                                                                     working_regions[tower_names[current_tower]][1] + 0.005)
            elif key == ord('a'):  # Make narrower
                working_regions[tower_names[current_tower]][2] = max(working_regions[tower_names[current_tower]][0] + 0.01,
                                                                     working_regions[tower_names[current_tower]][2] - 0.005)
            elif key == ord('d'):  # Make wider
                working_regions[tower_names[current_tower]][2] = min(1.0, working_regions[tower_names[current_tower]][2] + 0.005)
            elif key == ord('p'):
                show_processed = not show_processed
                print(f"\nToggled to {'processed' if show_processed else 'original'} view")
            elif key == ord('t'):
                # Test OCR on current region
                region = working_regions[tower_names[current_tower]]
                x1 = int(region[0] * w)
                y1 = int(region[1] * h)
                x2 = int(region[2] * w)
                y2 = int(region[3] * h)
                
                if x2 > x1 and y2 > y1:
                    tower_img = frame[y1:y2, x1:x2]
                    processed = preprocess_for_ocr(tower_img)
                    
                    # Save test images
                    cv2.imwrite(f"tower_test_{tower_names[current_tower]}_original.png", tower_img)
                    cv2.imwrite(f"tower_test_{tower_names[current_tower]}_processed.png", processed)
                    print(f"\n✅ Saved test images for {tower_names[current_tower]}")
                    print("   Check the processed image - numbers should be clear white on black")
            elif key == ord(' '):  # Space - finalize current region
                tower_name = tower_names[current_tower]
                finalized_towers.add(tower_name)
                print(f"\n✓ Finalized {tower_name}")
                
                # Move to next unfinalized tower
                for i in range(len(tower_names)):
                    next_idx = (current_tower + i + 1) % len(tower_names)
                    if tower_names[next_idx] not in finalized_towers:
                        current_tower = next_idx
                        print(f"  Moved to {tower_names[current_tower]}")
                        break
            elif key == ord('c'):
                print("\n" + "="*70)
                print("CONFIG FOR config.py")
                print("="*70)
                print("\n# Tower Health Regions (for OCR)")
                print("TOWER_HEALTH_REGIONS = {")
                for tower_name, region in working_regions.items():
                    status = " # ✓" if tower_name in finalized_towers else ""
                    print(f"    '{tower_name}': ({region[0]:.3f}, {region[1]:.3f}, {region[2]:.3f}, {region[3]:.3f}),{status}")
                print("}")
                print("\n" + "="*70)
                print(f"Finalized: {len(finalized_towers)}/6 towers")
                if len(finalized_towers) < 6:
                    print("⚠️  Finalize remaining towers before using!")
                else:
                    print("✅ All towers finalized - ready to use!")
                print("="*70)
            elif key == ord('r'):
                # Reset to the values you provided
                working_regions = {
                    'my_left_tower': [0.100, 0.450, 0.250, 0.500],
                    'my_right_tower': [0.750, 0.450, 0.900, 0.500],
                    'my_king_tower': [0.420, 0.550, 0.580, 0.600],
                    'enemy_left_tower': [0.100, 0.150, 0.250, 0.200],
                    'enemy_right_tower': [0.750, 0.150, 0.900, 0.200],
                    'enemy_king_tower': [0.420, 0.100, 0.580, 0.150],
                }
                finalized_towers.clear()
                print("\n↻ Reset to your calibrated positions")
        
        # Final summary
        print("\n" + "="*70)
        print("CALIBRATION COMPLETE")
        print("="*70)
        print("\nFinal TOWER_HEALTH_REGIONS config:")
        print("\nTOWER_HEALTH_REGIONS = {")
        for tower_name, region in working_regions.items():
            status = " # ✓" if tower_name in finalized_towers else ""
            print(f"    '{tower_name}': ({region[0]:.3f}, {region[1]:.3f}, {region[2]:.3f}, {region[3]:.3f}),{status}")
        print("}")
        print("\n" + "="*70)
        print("\nNext steps:")
        print("  1. Copy the config above to config.py")
        print("  2. Implement OCR reading using pytesseract or easyocr")
        print("  3. Use preprocess_for_ocr() function for better accuracy")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def main():
    print("\n" + "="*70)
    print("TOWER HEALTH DETECTION - Region Calibration")
    print("="*70)
    print("\nThis tool helps you identify regions for reading tower health numbers")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. Clash Royale is open")
    print("  3. You're IN A MATCH with towers visible")
    print("  4. Camera shows both your towers and enemy towers")
    print("="*70)
    
    input("\nPress Enter to start...")
    
    tower_health_calibration()
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()