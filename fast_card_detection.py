"""
Fast Card Detection Test - Using Scrcpy (No Timeouts!)
Tests card name detection with proper fast capture
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import time
import numpy as np
from capture.scrcpy_capture import ScrcpyCapture  # FAST capture, not ADB screencap
from vision.fast_detector import FastDetector
import config


def test_fast_card_detection():
    """Test card detection with FAST scrcpy capture"""
    print("\n" + "="*70)
    print("FAST CARD DETECTION TEST (Using Scrcpy)")
    print("="*70)
    
    print("\n✅ Using scrcpy for capture (10-30ms per frame)")
    print("❌ NOT using ADB screencap (100-200ms, causes timeouts)")
    
    print("\nMake sure:")
    print("  1. You're IN A MATCH")
    print("  2. Cards are visible at bottom")
    print("  3. You have templates in card_templates/")
    
    # Check for templates first
    from pathlib import Path
    templates_dir = Path('card_templates')
    if not templates_dir.exists() or not list(templates_dir.glob('*.png')):
        print("\n❌ No card templates found!")
        print("\n📝 Create templates first:")
        print("   python fix_card_detection.py")
        print("\n   OR:")
        print("   python vision/card_matcher.py --mode live")
        return
    
    template_count = len(list(templates_dir.glob('*.png')))
    print(f"\n✅ Found {template_count} templates in card_templates/")
    
    input("\nPress Enter to start...")
    
    # Initialize with FAST capture (scrcpy)
    print("\n🚀 Starting scrcpy capture (fast)...")
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=15,  # Lower FPS = more stable
        max_size=1280
    )
    
    # Initialize detector with card matching ENABLED
    print("🔧 Initializing detector with card matching...")
    detector = FastDetector(enable_card_matching=True)
    
    if not detector.card_matcher or not detector.card_matcher.templates:
        print("\n❌ Card matcher failed to initialize!")
        print("   Check that templates exist and are valid PNG files")
        return
    
    try:
        capture.start()
        print("✅ Capture started!")
        
        print("\nWaiting for stream to stabilize...")
        time.sleep(3)
        
        print("\n" + "="*70)
        print("RUNNING DETECTION")
        print("="*70)
        print("\nControls:")
        print("  q - Quit")
        print("  s - Save screenshot")
        print("  d - Toggle debug mode")
        print("  SPACE - Pause/Resume")
        
        paused = False
        debug_mode = True
        frame_count = 0
        detection_times = []
        
        while True:
            if not paused:
                try:
                    # Time the capture
                    capture_start = time.time()
                    frame = capture.capture_frame()
                    capture_time = (time.time() - capture_start) * 1000
                    
                    # Time the detection
                    detect_start = time.time()
                    game_state = detector.extract_game_state(frame)
                    detect_time = (time.time() - detect_start) * 1000
                    
                    detection_times.append(detect_time)
                    
                    # Visualize
                    vis_frame = detector.visualize_detection(frame, game_state)
                    
                    # Add performance overlay
                    h, w = vis_frame.shape[:2]
                    
                    # Performance stats
                    avg_detect = np.mean(detection_times[-30:]) if detection_times else 0
                    
                    perf_color = (0, 255, 0) if avg_detect < 30 else (0, 165, 255)
                    cv2.putText(vis_frame, f"Capture: {capture_time:.1f}ms", 
                               (w - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                               perf_color, 2)
                    cv2.putText(vis_frame, f"Detect: {detect_time:.1f}ms", 
                               (w - 250, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                               perf_color, 2)
                    cv2.putText(vis_frame, f"Total: {capture_time + detect_time:.1f}ms", 
                               (w - 250, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                               perf_color, 2)
                    
                    # Debug info
                    if debug_mode:
                        y_start = 200
                        cv2.putText(vis_frame, "=== CARD DETECTION DEBUG ===",
                                   (10, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                   (255, 255, 0), 1)
                        
                        card_names = game_state.get('card_names', [None]*4)
                        cards_ready = game_state['cards']
                        
                        for i in range(4):
                            ready_status = "READY" if cards_ready[i] else "NOT READY"
                            card_name = card_names[i] if card_names[i] else "???"
                            
                            color = (0, 255, 0) if cards_ready[i] else (100, 100, 100)
                            
                            text = f"Slot {i+1}: {ready_status:10s} - {card_name}"
                            cv2.putText(vis_frame, text, (10, y_start + 30 + i*25),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        
                        # Show template count
                        cv2.putText(vis_frame, 
                                   f"Templates loaded: {len(detector.card_matcher.templates)}",
                                   (10, y_start + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                   (255, 255, 255), 1)
                    
                    cv2.imshow("Fast Card Detection (Scrcpy)", vis_frame)
                    frame_count += 1
                    
                    # Console output every 30 frames
                    if frame_count % 30 == 0:
                        print(f"\nFrame {frame_count}:")
                        print(f"  Performance: Capture {capture_time:.1f}ms + "
                              f"Detect {detect_time:.1f}ms = {capture_time + detect_time:.1f}ms")
                        print(f"  Elixir: {game_state['elixir']}/10")
                        print(f"  Cards ready: {sum(game_state['cards'])}/4")
                        
                        card_names = game_state.get('card_names', [None]*4)
                        for i, (ready, name) in enumerate(zip(game_state['cards'], card_names)):
                            status = "✓" if ready else "✗"
                            name_display = name if name else "???"
                            print(f"    [{status}] Slot {i+1}: {name_display}")
                
                except Exception as e:
                    print(f"\n⚠️  Frame error: {e}")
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
        if detection_times:
            print("\n" + "="*70)
            print("SESSION STATISTICS")
            print("="*70)
            print(f"Frames processed: {frame_count}")
            print(f"Average detection time: {np.mean(detection_times):.2f}ms")
            print(f"Min detection time: {np.min(detection_times):.2f}ms")
            print(f"Max detection time: {np.max(detection_times):.2f}ms")
            
            avg_time = np.mean(detection_times)
            if avg_time < 30:
                print("\n✅ EXCELLENT - Fast enough for real-time bot")
            elif avg_time < 50:
                print("\n✅ GOOD - Acceptable for bot operation")
            else:
                print("\n⚠️  SLOW - Consider optimizing or reducing template count")
            
            print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n" + "="*70)
        print("TROUBLESHOOTING")
        print("="*70)
        print("\nIf scrcpy failed:")
        print("  1. Check ADB connection: adb devices")
        print("  2. Test scrcpy manually: scrcpy --serial 127.0.0.1:5555")
        print("  3. Restart BlueStacks")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def quick_template_quality_check():
    """Quick check of template quality"""
    print("\n" + "="*70)
    print("TEMPLATE QUALITY CHECK")
    print("="*70)
    
    from pathlib import Path
    templates_dir = Path('card_templates')
    
    if not templates_dir.exists():
        print("\n❌ No templates directory found!")
        return
    
    template_files = list(templates_dir.glob('*.png'))
    
    if not template_files:
        print("\n❌ No template files found!")
        return
    
    print(f"\nChecking {len(template_files)} templates...")
    
    issues = []
    
    for template_path in template_files:
        img = cv2.imread(str(template_path))
        
        if img is None:
            issues.append(f"❌ {template_path.name}: Cannot load (corrupted?)")
            continue
        
        h, w = img.shape[:2]
        
        # Check size
        if w < 40 or h < 60:
            issues.append(f"⚠️  {template_path.name}: Too small ({w}x{h})")
        
        # Check brightness
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        if avg_brightness < 30:
            issues.append(f"⚠️  {template_path.name}: Too dark (brightness: {avg_brightness:.1f})")
        
        # Check if it's mostly one color (might be empty slot)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat_std = np.std(hsv[:,:,1])
        
        if sat_std < 20:
            issues.append(f"⚠️  {template_path.name}: Low color variety (might be empty slot)")
        
        print(f"  ✓ {template_path.name:25s} {w:3d}x{h:3d}  brightness:{avg_brightness:5.1f}")
    
    if issues:
        print("\n" + "="*70)
        print("ISSUES FOUND")
        print("="*70)
        for issue in issues:
            print(f"  {issue}")
        print("\n💡 TIP: Recreate these templates when cards are bright and clear")
    else:
        print("\n✅ All templates look good!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast card detection test")
    parser.add_argument('--mode', choices=['test', 'check_templates'],
                       default='test',
                       help='Test mode or check template quality')
    
    args = parser.parse_args()
    
    if args.mode == 'check_templates':
        quick_template_quality_check()
    else:
        test_fast_card_detection()