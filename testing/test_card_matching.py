"""
Test Card Name Detection
Comprehensive testing of card matching system
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import time
import numpy as np
from capture.adb_screencap import ADBScreenCapture
from vision.fast_detector import FastDetector
from vision.card_matcher import CardMatcher
import config


def test_card_matching_live():
    """
    Test card matching in real-time with detailed stats
    """
    print("\n" + "="*70)
    print("CARD NAME DETECTION TEST")
    print("="*70)
    print("\nThis will test card name detection in real-time")
    print("\nMake sure:")
    print("  1. You're IN A MATCH")
    print("  2. Cards are visible at bottom")
    print("  3. You have templates in card_templates/ folder")
    print("="*70)
    
    # Check for templates
    matcher = CardMatcher()
    if not matcher.templates:
        print("\n❌ No card templates found!")
        print("\n📝 To create templates, run:")
        print("   python vision/card_matcher.py --mode live")
        print("\nOr:")
        print("   1. Take a screenshot in a match")
        print("   2. python vision/card_matcher.py --mode extract --screenshot screenshot.png")
        return
    
    print(f"\n✅ Loaded {len(matcher.templates)} templates:")
    print(f"   {', '.join(matcher.card_names)}")
    
    input("\nPress Enter to start testing...")
    
    # Initialize
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=10)
    detector = FastDetector(enable_card_matching=True)
    
    try:
        capture.start()
        time.sleep(2)
        
        print("\n✅ Capture started!")
        print("\nControls:")
        print("  q - Quit")
        print("  s - Save screenshot with detections")
        print("  d - Toggle debug view")
        print("  SPACE - Pause/Resume")
        
        paused = False
        debug_mode = False
        frame_count = 0
        match_times = []
        
        while True:
            if not paused:
                try:
                    frame = capture.capture_frame()
                    
                    # Time the detection
                    start_time = time.time()
                    game_state = detector.extract_game_state(frame)
                    detection_time = (time.time() - start_time) * 1000
                    match_times.append(detection_time)
                    
                    # Visualize
                    vis_frame = detector.visualize_detection(frame, game_state)
                    
                    # Add debug info
                    if debug_mode:
                        vis_frame = add_debug_overlay(vis_frame, game_state, 
                                                     detection_time, matcher)
                    
                    cv2.imshow("Card Matching Test", vis_frame)
                    frame_count += 1
                    
                    # Print status every 30 frames
                    if frame_count % 30 == 0:
                        print_status(game_state, detection_time)
                    
                except Exception as e:
                    print(f"\n⚠️  Error: {e}")
                    time.sleep(0.1)
                    continue
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
                print(f"\n{'⏸️  PAUSED' if paused else '▶️  RESUMED'}")
            elif key == ord('d'):
                debug_mode = not debug_mode
                print(f"\nDebug mode: {'ON' if debug_mode else 'OFF'}")
            elif key == ord('s'):
                filename = f"card_detection_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"\n💾 Saved: {filename}")
        
        # Final statistics
        print_final_stats(match_times, frame_count)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def add_debug_overlay(frame, game_state, detection_time, matcher):
    """Add detailed debug information overlay"""
    h, w = frame.shape[:2]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    
    # Debug panel background
    cv2.rectangle(overlay, (w - 400, 0), (w, 300), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Debug info
    y_offset = 30
    debug_lines = [
        "=== DEBUG INFO ===",
        f"Frame: {game_state['frame_number']}",
        f"Detection: {detection_time:.1f}ms",
        f"Elixir: {game_state['elixir']}/10",
        "",
        "Cards Ready:",
    ]
    
    for i, (ready, name) in enumerate(zip(game_state['cards'], 
                                          game_state.get('card_names', [None]*4))):
        status = "✓ READY" if ready else "✗ NOT READY"
        card_info = f"  {i+1}. {status}"
        if name:
            card_info += f" - {name.replace('_', ' ').title()}"
        debug_lines.append(card_info)
    
    debug_lines.extend([
        "",
        f"Templates: {len(matcher.templates)}",
        f"Match state: {game_state['match_state']}"
    ])
    
    for i, line in enumerate(debug_lines):
        cv2.putText(frame, line, (w - 390, y_offset + i * 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return frame


def print_status(game_state, detection_time):
    """Print status to console"""
    print(f"\n--- Frame {game_state['frame_number']} ---")
    print(f"Elixir: {game_state['elixir']}/10")
    print(f"Detection: {detection_time:.1f}ms")
    
    print("Cards:")
    for i, (ready, name) in enumerate(zip(game_state['cards'], 
                                          game_state.get('card_names', [None]*4))):
        status = "✓" if ready else "✗"
        card_name = name.replace('_', ' ').title() if name else "Unknown"
        print(f"  {i+1}. [{status}] {card_name}")


def print_final_stats(match_times, frame_count):
    """Print final statistics"""
    if not match_times:
        return
    
    print("\n" + "="*70)
    print("SESSION STATISTICS")
    print("="*70)
    print(f"Frames processed: {frame_count}")
    print(f"Average detection time: {np.mean(match_times):.2f}ms")
    print(f"Min detection time: {np.min(match_times):.2f}ms")
    print(f"Max detection time: {np.max(match_times):.2f}ms")
    
    avg_time = np.mean(match_times)
    if avg_time < 30:
        print("\n✅ EXCELLENT - Fast enough for real-time bot")
    elif avg_time < 50:
        print("\n✅ GOOD - Acceptable for bot operation")
    else:
        print("\n⚠️  SLOW - Consider using 'fast' matching method")
    
    print("="*70)


def test_single_card_accuracy():
    """
    Test matching accuracy on individual cards
    Useful for debugging template quality
    """
    print("\n" + "="*70)
    print("SINGLE CARD ACCURACY TEST")
    print("="*70)
    print("\nThis will show confidence scores for each card")
    print("Helps identify which templates need improvement")
    
    matcher = CardMatcher()
    if not matcher.templates:
        print("\n❌ No templates found!")
        return
    
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=5)
    
    try:
        capture.start()
        time.sleep(2)
        
        print("\n✅ Ready!")
        print("Press SPACE to analyze current cards")
        print("Press 'q' to quit\n")
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Show frame
            cv2.putText(frame, "Press SPACE to analyze", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow("Single Card Test", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                # Analyze each card
                print("\n" + "-"*70)
                print("CARD ANALYSIS")
                print("-"*70)
                
                for i, region_coords in enumerate(config.CARD_REGIONS):
                    x1 = int(region_coords[0] * w)
                    y1 = int(region_coords[1] * h)
                    x2 = int(region_coords[2] * w)
                    y2 = int(region_coords[3] * h)
                    
                    card_image = frame[y1:y2, x1:x2]
                    
                    # Try all three methods
                    print(f"\nCard Slot {i+1}:")
                    
                    for method in ['fast', 'hsv', 'multi']:
                        name, conf = matcher.match_card(card_image, method=method)
                        method_label = f"{method:6s}"
                        if name:
                            print(f"  {method_label}: {name:15s} (confidence: {conf:.3f})")
                        else:
                            print(f"  {method_label}: No match")
                
                print("-"*70)
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def create_templates_wizard():
    """
    Interactive wizard to create templates
    """
    print("\n" + "="*70)
    print("CARD TEMPLATE CREATION WIZARD")
    print("="*70)
    print("\nThis will help you create card templates")
    print("\nOptions:")
    print("  1. Capture from live game (recommended)")
    print("  2. Extract from screenshot")
    print("  3. Cancel")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        from vision.card_matcher import quick_capture_templates
        quick_capture_templates()
    elif choice == '2':
        screenshot = input("Enter screenshot path: ").strip()
        if os.path.exists(screenshot):
            from vision.card_matcher import extract_card_templates_from_screenshot
            extract_card_templates_from_screenshot(screenshot)
        else:
            print(f"❌ File not found: {screenshot}")
    else:
        print("Cancelled")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test card matching")
    parser.add_argument('--mode', 
                       choices=['live', 'accuracy', 'create'],
                       default='live',
                       help='Test mode')
    
    args = parser.parse_args()
    
    if args.mode == 'live':
        test_card_matching_live()
    elif args.mode == 'accuracy':
        test_single_card_accuracy()
    elif args.mode == 'create':
        create_templates_wizard()