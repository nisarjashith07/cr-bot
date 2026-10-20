"""
Test Script for Tower Health Detection
Real-time visualization of tower health OCR
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import time
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector
import config


def test_tower_detection():
    """
    Test tower health detection in real-time
    Shows live feed with tower health readings
    """
    print("\n" + "="*70)
    print("TOWER HEALTH DETECTION TEST")
    print("="*70)
    print("\nThis will test real-time tower health reading")
    print("\nFeatures:")
    print("  - Real-time OCR of all 6 tower healths")
    print("  - Visual overlay showing detected values")
    print("  - Performance metrics (FPS)")
    print("  - Individual tower region inspection")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. Clash Royale is open")
    print("  3. You're IN A MATCH with towers visible")
    print("  4. pytesseract is installed (pip install pytesseract)")
    print("="*70)
    
    input("\nPress Enter to start...")
    
    # Initialize detector
    print("\nInitializing detector...")
    detector = FastDetector(enable_card_cnn=False, enable_digit_cnn=False, enable_tower_health=True, enable_troops=False)
    
    # Check if tower detection is enabled
    if not detector.tower_detector:
        print("\n[ERROR] Tower health detection is NOT enabled!")
        return
    
    print("[OK] Tower health detector initialized (Bar-fill percentage tracking)")
    
    # Start scrcpy capture
    print("\nStarting scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        print("✅ Capture ready!\n")
        
        # Test mode flags
        show_debug = True
        show_individual_towers = False
        selected_tower = 0
        tower_names = list(config.TOWER_HEALTH_REGIONS.keys())
        
        # Performance tracking
        frame_times = []
        fps_update_time = time.time()
        fps = 0
        
        print("Controls:")
        print("  D: Toggle debug regions")
        print("  T: Toggle individual tower inspection")
        print("  1-6: Select tower to inspect (when in tower mode)")
        print("  S: Save screenshot with detections")
        print("  Q: Quit")
        print("\nStarting detection...\n")
        
        frame_count = 0
        
        while True:
            start_time = time.time()
            
            # Capture frame
            frame = capture.capture_frame()
            if frame is None:
                continue
            
            h, w = frame.shape[:2]
            
            # Extract game state (includes tower health)
            game_state = detector.extract_game_state(frame)
            
            # Visualize
            vis_frame = detector.visualize_detection(frame, game_state)
            
            # Show individual tower inspection mode
            if show_individual_towers:
                tower_name = tower_names[selected_tower]
                region_coords = config.TOWER_HEALTH_REGIONS[tower_name]
                
                # Extract tower region
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    tower_img = frame[y1:y2, x1:x2]
                    
                    # Show original
                    tower_large = cv2.resize(tower_img, (200, 100), 
                                            interpolation=cv2.INTER_CUBIC)
                    
                    # Show preprocessed bar mask
                    from vision.tower_health import _bar_mask
                    team = "enemy" if "enemy" in tower_name else "friendly"
                    bar_mask = _bar_mask(tower_img, team)
                    tower_processed_bgr = np.zeros_like(tower_img)
                    color = (0, 0, 255) if team == "enemy" else (255, 200, 0)
                    tower_processed_bgr[bar_mask] = color
                    tower_processed_bgr = cv2.resize(tower_processed_bgr, (200, 100),
                                                     interpolation=cv2.INTER_NEAREST)
                    
                    # Place side by side in top right
                    preview_x = w - 420
                    preview_y = 10
                    
                    # Original
                    vis_frame[preview_y:preview_y+100, preview_x:preview_x+200] = tower_large
                    cv2.rectangle(vis_frame, (preview_x-2, preview_y-2), 
                                (preview_x+202, preview_y+102), (255, 255, 255), 2)
                    cv2.putText(vis_frame, "Original", (preview_x, preview_y-8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    
                    # Processed
                    preview_x2 = preview_x + 210
                    vis_frame[preview_y:preview_y+100, preview_x2:preview_x2+200] = tower_processed_bgr
                    cv2.rectangle(vis_frame, (preview_x2-2, preview_y-2), 
                                (preview_x2+202, preview_y+102), (0, 255, 255), 2)
                    cv2.putText(vis_frame, "Bar Mask", (preview_x2, preview_y-8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    # Tower info
                    health = game_state['tower_healths'].get(tower_name)
                    tower_display = tower_name.replace('_', ' ').title()
                    info_text = f"{tower_display}: {health if health else 'N/A'}"
                    
                    cv2.putText(vis_frame, info_text, (preview_x, preview_y+125),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    # Instructions
                    cv2.putText(vis_frame, "Tower Inspect: 1-6 to switch", (preview_x, preview_y+150),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # FPS overlay
            if time.time() - fps_update_time > 0.5:
                if len(frame_times) > 0:
                    fps = len(frame_times) / sum(frame_times)
                fps_update_time = time.time()
                frame_times.clear()
            
            cv2.putText(vis_frame, f"FPS: {fps:.1f}", (w - 200, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Mode indicators
            mode_y = h - 60
            if show_individual_towers:
                cv2.putText(vis_frame, "Mode: Tower Inspect", (w - 250, mode_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(vis_frame, "Mode: Overview", (w - 250, mode_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Tower health summary table
            tower_healths = game_state['tower_healths']
            table_y = 500
            cv2.putText(vis_frame, "Tower Health Summary:", (10, table_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            table_data = [
                ("Enemy Left", tower_healths.get('enemy_left_tower')),
                ("Enemy King", tower_healths.get('enemy_king_tower')),
                ("Enemy Right", tower_healths.get('enemy_right_tower')),
                ("My Left", tower_healths.get('my_left_tower')),
                ("My King", tower_healths.get('my_king_tower')),
                ("My Right", tower_healths.get('my_right_tower')),
            ]
            
            for i, (name, health) in enumerate(table_data):
                y = table_y + 30 + i * 25
                color = (0, 0, 255) if 'Enemy' in name else (0, 255, 0)
                health_str = str(health) if health is not None else "????"
                
                cv2.putText(vis_frame, f"{name:12} : {health_str:>4}", (10, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show frame
            cv2.imshow("Tower Health Detection Test", vis_frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('d'):
                show_debug = not show_debug
                print(f"Debug regions: {'ON' if show_debug else 'OFF'}")
            elif key == ord('t'):
                show_individual_towers = not show_individual_towers
                print(f"Tower inspect mode: {'ON' if show_individual_towers else 'OFF'}")
            elif ord('1') <= key <= ord('6'):
                idx = key - ord('1')
                if idx < len(tower_names):
                    selected_tower = idx
                    print(f"Selected tower: {tower_names[selected_tower]}")
            elif key == ord('s'):
                filename = f"tower_test_screenshot_{frame_count}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"Screenshot saved: {filename}")
            
            # Performance tracking
            frame_time = time.time() - start_time
            frame_times.append(frame_time)
            
            if len(frame_times) > 30:
                frame_times.pop(0)
            
            frame_count += 1
            
            # Print status every 100 frames
            if frame_count % 100 == 0:
                print(f"\nFrame {frame_count}:")
                print(f"  FPS: {fps:.1f}")
                print(f"  Tower Healths:")
                for tower_name, health in tower_healths.items():
                    status = f"{health}" if health is not None else "N/A"
                    print(f"    {tower_name:20}: {status}")
        
        print("\n" + "="*70)
        print("TEST COMPLETE")
        print("="*70)
        print(f"\nTotal frames processed: {frame_count}")
        print(f"Average FPS: {fps:.1f}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("\n✅ Cleanup complete")


def main():
    print("\n" + "="*70)
    print("TOWER HEALTH OCR - Detection Test")
    print("="*70)
    print("\nThis script tests the tower health detection system")
    print("It will show you:")
    print("  - Live tower health readings for all 6 towers")
    print("  - OCR preprocessing visualization")
    print("  - Individual tower inspection mode")
    print("  - Performance metrics")
    print("="*70)
    
    # Check dependencies
    print("\nChecking dependencies...")
    
    try:
        import pytesseract
        print("  ✓ pytesseract installed")
    except ImportError:
        print("  ✗ pytesseract NOT installed")
        print("    Install with: pip install pytesseract")
        print("    On Mac with Homebrew: brew install tesseract")
        return
    
    try:
        import torch
        print("  ✓ torch installed")
    except ImportError:
        print("  ✗ torch NOT installed (CNN card detection will be disabled)")
    
    print("\n" + "="*70)
    
    input("\nPress Enter to start test...")
    
    test_tower_detection()
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()