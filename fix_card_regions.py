"""
Fix Card Region Calibration
The card regions are extracting the wrong aspect ratio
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


def fix_card_regions_interactive():
    """
    Interactive tool to fix card region coordinates
    Shows you exactly what's being extracted vs what should be extracted
    Uses SCRCPY for capture (not MSS)
    """
    print("\n" + "="*70)
    print("CARD REGION FIXER")
    print("="*70)
    print("\nProblem: Card regions are extracting wrong aspect ratio")
    print("Solution: We'll adjust the regions to match card proportions")
    print("\nTarget aspect ratio: ~1.4 (height / width)")
    print("Cards should be roughly 100px wide x 140px tall")
    print("="*70)
    
    # Check current regions
    print("\nCurrent CARD_REGIONS:")
    for i, region in enumerate(config.CARD_REGIONS):
        print(f"  Card {i+1}: {region}")
    
    input("\nPress Enter to start scrcpy capture and show current extraction...")
    
    # Start scrcpy capture
    print("\nStarting scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        print("✅ Capture ready!")
        print("\nAnalyzing current card regions...")
        
        # Get a frame
        frame = capture.capture_frame()
        h, w = frame.shape[:2]
        
        print(f"\nFrame size: {w}x{h}")
        print("\n" + "="*70)
        print("CARD REGION ANALYSIS")
        print("="*70)
        
        # Analyze each card region
        for i, region_coords in enumerate(config.CARD_REGIONS):
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_w = x2 - x1
            card_h = y2 - y1
            aspect = card_h / card_w if card_w > 0 else 0
            
            print(f"\nCard {i+1}:")
            print(f"  Region: ({region_coords[0]:.3f}, {region_coords[1]:.3f}, "
                  f"{region_coords[2]:.3f}, {region_coords[3]:.3f})")
            print(f"  Pixels: {card_w}x{card_h}")
            print(f"  Aspect ratio: {aspect:.2f}")
            
            if aspect < 1.2:
                print(f"  ⚠️  TOO WIDE - needs to be taller!")
            elif aspect > 1.6:
                print(f"  ⚠️  TOO TALL - needs to be wider!")
            else:
                print(f"  ✓ Aspect ratio OK")
            
            # Extract and save
            card_img = frame[y1:y2, x1:x2]
            if card_img.size > 0:
                cv2.imwrite(f"card_region_analysis_{i+1}.png", card_img)
        
        print("\n" + "="*70)
        print("RECOMMENDED FIX")
        print("="*70)
        
        # Calculate better regions based on proper aspect ratio
        # Cards should have aspect ratio ~1.4 (height/width)
        
        # Current bottom is good, but we need to make them taller
        card_bottom = 0.948  # Keep current bottom
        
        # For proper 1.4 aspect ratio, if width is 0.17, height should be ~0.238
        # But screen space is limited, so we adjust
        
        # Better regions (making them taller to match template aspect ratio)
        new_regions = [
            (0.222, 0.820, 0.392, 0.948),  # Card 1 - made taller (was 0.835)
            (0.417, 0.820, 0.580, 0.948),  # Card 2 - made taller (was 0.830)
            (0.603, 0.820, 0.766, 0.948),  # Card 3 - made taller (was 0.835)
            (0.790, 0.820, 0.955, 0.948),  # Card 4 - made taller (was 0.835)
        ]
        
        print("\nProposed new CARD_REGIONS:")
        print("CARD_REGIONS = [")
        for i, region in enumerate(new_regions):
            # Calculate what aspect ratio this would give
            test_x1 = int(region[0] * w)
            test_y1 = int(region[1] * h)
            test_x2 = int(region[2] * w)
            test_y2 = int(region[3] * h)
            test_w = test_x2 - test_x1
            test_h = test_y2 - test_y1
            test_aspect = test_h / test_w if test_w > 0 else 0
            
            print(f"    {region},  # Card {i+1} - {test_w}x{test_h} (aspect: {test_aspect:.2f})")
        print("]")
        
        print("\n" + "="*70)
        print("INTERACTIVE ADJUSTMENT")
        print("="*70)
        print("\nNow let's fine-tune the regions interactively...")
        print("\nControls:")
        print("  1-4: Select card slot")
        print("  Arrow keys: Adjust top edge (make taller/shorter)")
        print("  s: Save and show new config")
        print("  r: Reset to proposed regions")
        print("  q: Quit")
        
        # Start with proposed regions
        working_regions = [list(r) for r in new_regions]
        current_card = 0
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            vis = frame.copy()
            
            # Draw all card regions
            for i, region in enumerate(working_regions):
                x1 = int(region[0] * w)
                y1 = int(region[1] * h)
                x2 = int(region[2] * w)
                y2 = int(region[3] * h)
                
                # Highlight selected card
                color = (0, 255, 0) if i == current_card else (0, 165, 255)
                thickness = 3 if i == current_card else 2
                
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
                
                # Show dimensions
                card_w = x2 - x1
                card_h = y2 - y1
                aspect = card_h / card_w if card_w > 0 else 0
                
                label = f"Card {i+1}: {card_w}x{card_h} (AR:{aspect:.2f})"
                cv2.putText(vis, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                # Show if aspect ratio is good
                if 1.3 <= aspect <= 1.5:
                    cv2.putText(vis, "OK", (x2 - 30, y1 + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    cv2.putText(vis, "FIX", (x2 - 35, y1 + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Draw preview of selected card
                if i == current_card:
                    card_preview = frame[y1:y2, x1:x2]
                    if card_preview.size > 0:
                        # Resize to standard template size
                        preview_resized = cv2.resize(card_preview, (100, 140))
                        
                        # Place in corner
                        py, px = 50, 50
                        if py + 140 < h and px + 100 < w:
                            vis[py:py+140, px:px+100] = preview_resized
                            cv2.rectangle(vis, (px-2, py-2), (px+102, py+142), (0, 255, 0), 2)
                            cv2.putText(vis, f"Card {i+1} @ 100x140", (px, py-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Instructions
            cv2.putText(vis, f"Selected: Card {current_card+1}", (10, h-100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, "1-4: Select | Arrows: Adjust | S: Save | Q: Quit", (10, h-60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(vis, "Target aspect ratio: 1.4 (height/width)", (10, h-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow("Card Region Fixer", vis)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('1'):
                current_card = 0
            elif key == ord('2'):
                current_card = 1
            elif key == ord('3'):
                current_card = 2
            elif key == ord('4'):
                current_card = 3
            elif key == 82:  # Up arrow - make taller (move top up)
                working_regions[current_card][1] = max(0.0, working_regions[current_card][1] - 0.005)
                print(f"Card {current_card+1} top: {working_regions[current_card][1]:.3f}")
            elif key == 84:  # Down arrow - make shorter (move top down)
                working_regions[current_card][1] = min(working_regions[current_card][3] - 0.01, 
                                                       working_regions[current_card][1] + 0.005)
                print(f"Card {current_card+1} top: {working_regions[current_card][1]:.3f}")
            elif key == ord('s'):
                print("\n" + "="*70)
                print("NEW CONFIG FOR config.py")
                print("="*70)
                print("\nCARD_REGIONS = [")
                for i, region in enumerate(working_regions):
                    print(f"    ({region[0]:.3f}, {region[1]:.3f}, {region[2]:.3f}, {region[3]:.3f}),  # Card {i+1}")
                print("]")
                print("\n" + "="*70)
                print("\nCopy these values to config.py, then:")
                print("  1. Restart your detection script")
                print("  2. Re-run card matching test")
                print("="*70)
            elif key == ord('r'):
                working_regions = [list(r) for r in new_regions]
                print("Reset to proposed regions")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def main():
    print("\n" + "="*70)
    print("CARD DETECTION FIX - Region Calibration")
    print("="*70)
    print("\nThis will fix the aspect ratio problem causing template matching to fail")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. Clash Royale is open")
    print("  3. You're IN A MATCH with cards visible")
    print("="*70)
    
    input("\nPress Enter to start...")
    
    fix_card_regions_interactive()
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()