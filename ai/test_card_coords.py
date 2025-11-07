"""
Test Card Coordinate Mapping
Helps diagnose if card positions are correctly mapped to device screen
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import time
from control.adb_controller import ADBController
from capture.scrcpy_capture import ScrcpyCapture
import config


def test_card_taps():
    """Test tapping each card position to verify coordinates are correct"""
    print("\n" + "="*70)
    print("CARD COORDINATE TEST")
    print("="*70)
    print("\nThis will tap each card position one by one")
    print("Watch your game to see if the taps land on the cards")
    print("\nMake sure you're IN A MATCH with cards visible!")
    
    input("\nPress Enter to start...")
    
    # Initialize
    controller = ADBController(config.ADB_DEVICE)
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    print(f"\n📱 Device resolution: {controller.screen_width}x{controller.screen_height}")
    
    try:
        capture.start()
        time.sleep(3)
        
        print("\n" + "="*70)
        print("TESTING CARD POSITIONS")
        print("="*70)
        
        for i, card_region in enumerate(config.CARD_REGIONS):
            print(f"\n--- Card Slot {i+1} ---")
            print(f"Region (normalized): {card_region}")
            
            # Calculate center of card region
            center_norm_x = (card_region[0] + card_region[2]) / 2
            center_norm_y = (card_region[1] + card_region[3]) / 2
            
            # Convert to device pixels
            center_x = int(center_norm_x * controller.screen_width)
            center_y = int(center_norm_y * controller.screen_height)
            
            print(f"Center (normalized): ({center_norm_x:.3f}, {center_norm_y:.3f})")
            print(f"Center (pixels): ({center_x}, {center_y})")
            
            # Capture current frame and show where we'll tap
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Convert normalized coords to frame pixels for visualization
            frame_x = int(center_norm_x * w)
            frame_y = int(center_norm_y * h)
            
            # Draw on frame
            vis_frame = frame.copy()
            
            # Draw all card regions
            for j, region in enumerate(config.CARD_REGIONS):
                x1 = int(region[0] * w)
                y1 = int(region[1] * h)
                x2 = int(region[2] * w)
                y2 = int(region[3] * h)
                
                color = (0, 255, 0) if j == i else (100, 100, 100)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis_frame, f"Card {j+1}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw tap target
            cv2.circle(vis_frame, (frame_x, frame_y), 20, (0, 0, 255), 3)
            cv2.circle(vis_frame, (frame_x, frame_y), 5, (0, 0, 255), -1)
            cv2.putText(vis_frame, f"TAP HERE", (frame_x - 40, frame_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("Card Tap Test", vis_frame)
            cv2.waitKey(1)
            
            print(f"\n⏳ Tapping in 2 seconds...")
            print(f"   Watch your game screen - does it select Card {i+1}?")
            time.sleep(2)
            
            # Tap the card
            controller.tap(center_x, center_y)
            print(f"✓ Tapped!")
            
            # Wait to see result
            time.sleep(1.5)
            
            # Check if it worked
            response = input(f"\nDid it tap Card {i+1} correctly? (y/n): ").strip().lower()
            
            if response != 'y':
                print(f"❌ Card {i+1} tap was incorrect!")
                print(f"\n   Debug info:")
                print(f"   - Config region: {card_region}")
                print(f"   - Calculated center: ({center_x}, {center_y})")
                print(f"   - Device resolution: {controller.screen_width}x{controller.screen_height}")
                print(f"\n   Possible issues:")
                print(f"   1. Device resolution mismatch")
                print(f"   2. Card regions in config.py need recalibration")
                print(f"   3. Screen scaling/DPI issues")
                
                fix_choice = input(f"\n   Try to continue testing? (y/n): ").strip().lower()
                if fix_choice != 'y':
                    break
            else:
                print(f"✅ Card {i+1} tap worked correctly!")
        
        print("\n" + "="*70)
        print("TEST COMPLETE")
        print("="*70)
        
        print("\nIf all taps worked correctly:")
        print("  ✅ Your card regions are properly calibrated")
        print("  ✅ Card dragging should work in the environment")
        
        print("\nIf some taps were off:")
        print("  1. Run: python calibrate_regions.py")
        print("  2. Adjust CARD_REGIONS in config.py")
        print("  3. Re-run this test")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def test_drag_simulation():
    """Test the full drag gesture (card to arena)"""
    print("\n" + "="*70)
    print("DRAG GESTURE TEST")
    print("="*70)
    print("\nThis will simulate dragging card 1 to arena center")
    print("Watch to see if it actually places the card")
    
    input("\nPress Enter to start...")
    
    controller = ADBController(config.ADB_DEVICE)
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        # Get card 1 center
        card_region = config.CARD_REGIONS[0]
        source_norm_x = (card_region[0] + card_region[2]) / 2
        source_norm_y = (card_region[1] + card_region[3]) / 2
        source_x = int(source_norm_x * controller.screen_width)
        source_y = int(source_norm_y * controller.screen_height)
        
        # Get arena center
        arena = config.ARENA_REGION
        target_norm_x = (arena[0] + arena[2]) / 2
        target_norm_y = (arena[1] + arena[3]) / 2
        target_x = int(target_norm_x * controller.screen_width)
        target_y = int(target_norm_y * controller.screen_height)
        
        print(f"\nDrag details:")
        print(f"  From: Card 1 center ({source_x}, {source_y})")
        print(f"  To: Arena center ({target_x}, {target_y})")
        print(f"  Duration: 250ms")
        
        # Show visualization
        frame = capture.capture_frame()
        h, w = frame.shape[:2]
        vis_frame = frame.copy()
        
        # Draw source and target
        source_vis_x = int(source_norm_x * w)
        source_vis_y = int(source_norm_y * h)
        target_vis_x = int(target_norm_x * w)
        target_vis_y = int(target_norm_y * h)
        
        cv2.circle(vis_frame, (source_vis_x, source_vis_y), 20, (0, 255, 0), 3)
        cv2.putText(vis_frame, "START", (source_vis_x - 30, source_vis_y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.circle(vis_frame, (target_vis_x, target_vis_y), 20, (0, 0, 255), 3)
        cv2.putText(vis_frame, "END", (target_vis_x - 20, target_vis_y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.arrowedLine(vis_frame, (source_vis_x, source_vis_y), 
                       (target_vis_x, target_vis_y), (255, 0, 255), 3)
        
        cv2.imshow("Drag Test", vis_frame)
        cv2.waitKey(1)
        
        input("\nPress Enter to execute drag...")
        
        # Execute drag
        controller.swipe(source_x, source_y, target_x, target_y, duration_ms=250)
        
        print("✓ Drag executed!")
        
        time.sleep(1)
        
        response = input("\nDid it place the card in the arena? (y/n): ").strip().lower()
        
        if response == 'y':
            print("✅ SUCCESS! Drag gesture works correctly!")
        else:
            print("❌ Drag didn't work. Possible issues:")
            print("   1. Card wasn't selected (first tap missed)")
            print("   2. Not enough elixir")
            print("   3. Card wasn't ready")
            print("   4. Arena coordinates are off")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def main():
    """Main test menu"""
    print("\n" + "="*70)
    print("CARD PLACEMENT COORDINATE TEST")
    print("="*70)
    print("\nChoose test:")
    print("  1. Test card tap positions (diagnostic)")
    print("  2. Test drag gesture (full simulation)")
    print("  3. Both tests")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        test_card_taps()
    elif choice == '2':
        test_drag_simulation()
    elif choice == '3':
        test_card_taps()
        print("\n" + "="*70)
        time.sleep(2)
        test_drag_simulation()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()