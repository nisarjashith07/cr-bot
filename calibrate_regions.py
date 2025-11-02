#!/usr/bin/env python3
"""Interactive calibration tool"""

import cv2
import time
from capture.scrcpy_capture import ScrcpyCapture
import config
import numpy as np

print("="*70)
print("REGION CALIBRATION TOOL")
print("="*70)

capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)

try:
    capture.start()
    time.sleep(2)
    
    # Get a frame to work with
    frame = capture.capture_frame()
    h, w = frame.shape[:2]
    
    print(f"\nFrame size: {w}x{h}")
    print("\nShowing detection regions...")
    print("Press keys to toggle regions:")
    print("  1 - Elixir region (should cover elixir counter)")
    print("  2 - Card regions (should cover 4 card slots)")
    print("  3 - Arena region (main gameplay area)")
    print("  s - Save screenshot")
    print("  q - Quit")
    
    show_elixir = True
    show_cards = True
    show_arena = True
    
    while True:
        frame = capture.capture_frame()
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw elixir region
        if show_elixir:
            x1 = int(config.ELIXIR_REGION[0] * w)
            y1 = int(config.ELIXIR_REGION[1] * h)
            x2 = int(config.ELIXIR_REGION[2] * w)
            y2 = int(config.ELIXIR_REGION[3] * h)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(vis_frame, "ELIXIR", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            # Show the actual region
            elixir_crop = frame[y1:y2, x1:x2]
            if elixir_crop.size > 0:
                elixir_big = cv2.resize(elixir_crop, (200, 100))
                vis_frame[10:110, 10:210] = elixir_big
        
        # Draw card regions
        if show_cards:
            for i, region in enumerate(config.CARD_REGIONS):
                x1 = int(region[0] * w)
                y1 = int(region[1] * h)
                x2 = int(region[2] * w)
                y2 = int(region[3] * h)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(vis_frame, f"C{i+1}", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Draw arena region
        if show_arena:
            x1 = int(config.ARENA_REGION[0] * w)
            y1 = int(config.ARENA_REGION[1] * h)
            x2 = int(config.ARENA_REGION[2] * w)
            y2 = int(config.ARENA_REGION[3] * h)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Instructions
        cv2.putText(vis_frame, "1:Elixir 2:Cards 3:Arena Q:Quit", 
                   (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Calibration - Are regions correct?", vis_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            show_elixir = not show_elixir
        elif key == ord('2'):
            show_cards = not show_cards
        elif key == ord('3'):
            show_arena = not show_arena
        elif key == ord('s'):
            cv2.imwrite(f"calibration_{int(time.time())}.png", vis_frame)
            print("Screenshot saved!")
    
    print("\n" + "="*70)
    print("CURRENT REGIONS IN config.py:")
    print("="*70)
    print(f"\nELIXIR_REGION = {config.ELIXIR_REGION}")
    print(f"CARD_REGIONS = [")
    for region in config.CARD_REGIONS:
        print(f"    {region},")
    print(f"]")
    print(f"ARENA_REGION = {config.ARENA_REGION}")
    print("\n" + "="*70)
    print("REGIONS IN PIXELS (for this frame):")
    print("="*70)
    print(f"Frame size: {w}x{h}")
    print(f"\nElixir: x1={int(config.ELIXIR_REGION[0]*w)}, y1={int(config.ELIXIR_REGION[1]*h)}, x2={int(config.ELIXIR_REGION[2]*w)}, y2={int(config.ELIXIR_REGION[3]*h)}")
    
    print("\n💡 If regions are wrong, edit config.py with correct normalized coordinates (0.0 to 1.0)")
    
finally:
    capture.stop()
    cv2.destroyAllWindows()
