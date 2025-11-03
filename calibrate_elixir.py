"""
Calibrate elixir WHITE TEXT detection
The elixir shows as white numbers on purple background
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import time
from capture.scrcpy_capture import ScrcpyCapture
import config


def calibrate_elixir():
    """
    Interactive elixir calibration for white text detection
    """
    print("\n" + "="*70)
    print("ELIXIR WHITE TEXT CALIBRATION")
    print("="*70)
    print("\nThis will help you calibrate white text threshold")
    print("\nTEST WITH DIFFERENT ELIXIR VALUES:")
    print("  1. Start at elixir = 0")
    print("  2. Let it charge to 1, 2, 3... up to 10")
    print("  3. Observe the white pixel ratio for each value")
    print("\nMake sure you're in a Clash Royale match!")
    input("\nPress Enter when ready...")
    
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)
    
    try:
        print("\nStarting scrcpy...")
        capture.start()
        time.sleep(3)
        
        print("✅ Capture ready!")
        print("\nInstructions:")
        print("  - Watch elixir charge from 0 to 10")
        print("  - Note the WHITE% for each elixir value")
        print("  - Adjust THRESHOLD trackbar if needed")
        print("  - Press 'q' when done")
        
        # Create window with trackbar
        cv2.namedWindow('Elixir Calibration')
        
        # Threshold trackbar (default 180 = detect bright white)
        cv2.createTrackbar('Threshold', 'Elixir Calibration', 180, 255, lambda x: None)
        
        # Store observations
        observations = []
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Extract elixir region
            x1 = int(config.ELIXIR_REGION[0] * w)
            y1 = int(config.ELIXIR_REGION[1] * h)
            x2 = int(config.ELIXIR_REGION[2] * w)
            y2 = int(config.ELIXIR_REGION[3] * h)
            
            elixir_region = frame[y1:y2, x1:x2]
            
            if elixir_region.size == 0:
                continue
            
            # Resize for better visibility
            elixir_display = cv2.resize(elixir_region, (200, 200))
            
            # Get threshold
            threshold = cv2.getTrackbarPos('Threshold', 'Elixir Calibration')
            
            # FIXED: Check for TRUE WHITE (all RGB channels high)
            # This excludes colored outlines
            b, g, r = cv2.split(elixir_display)
            white_mask = (r > threshold) & (g > threshold) & (b > threshold)
            
            # Convert boolean mask to uint8 for display
            thresh = (white_mask * 255).astype(np.uint8)
            
            # Count white pixels
            white_pixels = np.count_nonzero(white_mask)
            total_pixels = thresh.size
            white_ratio = white_pixels / total_pixels if total_pixels > 0 else 0
            
            # Estimate elixir based on white ratio
            if white_ratio < 0.05:
                estimated = 0
            elif white_ratio < 0.08:
                estimated = 1
            elif white_ratio < 0.11:
                estimated = 2
            elif white_ratio < 0.14:
                estimated = 3
            elif white_ratio < 0.17:
                estimated = 4
            elif white_ratio < 0.20:
                estimated = 5
            elif white_ratio < 0.23:
                estimated = 6
            elif white_ratio < 0.26:
                estimated = 7
            elif white_ratio < 0.29:
                estimated = 8
            elif white_ratio < 0.32:
                estimated = 9
            else:
                estimated = 10
            
            # Apply colormap to threshold for visualization
            thresh_colored = cv2.applyColorMap(thresh, cv2.COLORMAP_JET)
            
            # Stack images
            display = np.hstack([elixir_display, thresh_colored])
            
            # Add text overlays
            cv2.putText(display, "Original", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, "White Pixels", (210, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(display, f"WHITE: {white_ratio*100:.1f}%", (10, 170),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(display, f"Estimated: {estimated}", (10, 190),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Instructions
            cv2.putText(display, "Let elixir charge, press S to save observation", 
                       (10, display.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            cv2.imshow('Elixir Calibration', display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Ask user what the actual elixir is
                print(f"\nSAVED: WHITE%={white_ratio*100:.1f}%, Estimated={estimated}")
                actual = input("What is the ACTUAL elixir value? (0-10): ")
                try:
                    actual_val = int(actual)
                    if 0 <= actual_val <= 10:
                        observations.append((actual_val, white_ratio))
                        print(f"✓ Recorded: Elixir {actual_val} = {white_ratio*100:.1f}% white")
                except:
                    print("Invalid input")
        
        # Print calibration results
        if observations:
            print("\n" + "="*70)
            print("CALIBRATION RESULTS")
            print("="*70)
            observations.sort()
            print("\nElixir | White%")
            print("-" * 20)
            for elixir, ratio in observations:
                print(f"  {elixir:2d}   | {ratio*100:5.1f}%")
            
            print("\n" + "="*70)
            print("RECOMMENDED THRESHOLDS")
            print("="*70)
            print("\nUpdate these values in vision/fast_detector.py:")
            print("\nif white_ratio < X.XX:")
            print("    elixir = N")
            print("\nUse the values above to create better thresholds!")
        else:
            print("\n⚠️  No observations saved. Run again and press 'S' to record values.")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    calibrate_elixir()