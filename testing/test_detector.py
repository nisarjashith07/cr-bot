"""
Test vision detection system
Run this to verify game state detection works
ALWAYS uses scrcpy - MSS removed completely
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector
import config


def test_detector_realtime(use_full_detector=False):
    """
    Test detector in real-time using scrcpy
    Shows detection results overlaid on game screen
    """
    print("\n" + "="*60)
    print("Vision Detector Test - Real-time")
    print("="*60)
    
    print("\nMake sure you're IN A MATCH in Clash Royale!")
    input("Press Enter when ready...")
    
    # Initialize detector
    print("\nInitializing detector...")
    if use_full_detector:
        print("⚠️  WARNING: Full detector with OCR is VERY SLOW (1400ms)")
        print("   Only use for testing OCR. Use default for real-time.")
        from vision.detector import GameStateDetector
        detector = GameStateDetector(use_gpu=config.USE_GPU)
    else:
        print("Using FastDetector (color-based, no OCR)")
        detector = FastDetector()
    
    # Initialize capture
    print("Initializing scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    
    try:
        print("Starting scrcpy stream...")
        capture.start()
        print("Waiting for stream to stabilize...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("\n❌ ERROR: Scrcpy failed to start!")
            print("Make sure BlueStacks is running and you're connected:")
            print(f"  adb connect {config.ADB_DEVICE}")
            return
        
        print("✅ Scrcpy stream ready!")
        
        print("\n" + "-"*60)
        print("CONTROLS:")
        print("  q - Quit")
        print("  s - Save screenshot with detection")
        print("  SPACE - Pause/Resume")
        print("-"*60)
        print("\nDetecting game state...")
        
        paused = False
        frame_count = 0
        detection_times = []
        
        while True:
            if not paused:
                try:
                    # Capture frame
                    start_time = time.time()
                    frame = capture.capture_frame()
                    
                    # Detect game state
                    game_state = detector.extract_game_state(frame)
                    
                    detection_time = (time.time() - start_time) * 1000  # ms
                    detection_times.append(detection_time)
                    
                    # Visualize
                    vis_frame = detector.visualize_detection(frame, game_state)
                    
                    # Show detection time
                    avg_time = sum(detection_times[-30:]) / len(detection_times[-30:])
                    color = (0, 255, 0) if avg_time < 20 else (0, 165, 255) if avg_time < 50 else (0, 0, 255)
                    cv2.putText(vis_frame, f"Detection: {detection_time:.1f}ms (avg: {avg_time:.1f}ms)", 
                               (10, vis_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, color, 2)
                    
                    cv2.imshow("Vision Detector Test", vis_frame)
                    frame_count += 1
                    
                    # Print state every 30 frames
                    if frame_count % 30 == 0:
                        print(f"\nFrame {frame_count}:")
                        print(f"  Elixir: {game_state['elixir']}/10")
                        cards_status = ['✓' if c else '✗' for c in game_state['cards']]
                        print(f"  Cards: {' '.join(cards_status)}")
                        print(f"  State: {game_state.get('match_state', 'unknown')}")
                        print(f"  Avg detection: {avg_time:.1f}ms")
                        
                        # Performance check
                        if avg_time < 20:
                            status = "✅ EXCELLENT"
                        elif avg_time < 50:
                            status = "⚠️  OK"
                        else:
                            status = "❌ TOO SLOW"
                        print(f"  Performance: {status}")
                        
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
                print(f"\n{'PAUSED' if paused else 'RESUMED'}")
            elif key == ord('s'):
                filename = f"detection_screenshot_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"\nSaved screenshot: {filename}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Statistics
        if detection_times:
            print("\n" + "="*60)
            print("DETECTION STATISTICS")
            print("="*60)
            print(f"Frames processed: {frame_count}")
            print(f"Avg detection time: {sum(detection_times)/len(detection_times):.2f}ms")
            print(f"Min detection time: {min(detection_times):.2f}ms")
            print(f"Max detection time: {max(detection_times):.2f}ms")
            
            # Check if fast enough for real-time
            avg_time = sum(detection_times) / len(detection_times)
            print("\n" + "-"*60)
            if avg_time < 20:
                print("✅ EXCELLENT - Detection is very fast for real-time control")
                print("   You can train at 30-60 FPS")
            elif avg_time < 50:
                print("✅ GOOD - Detection is fast enough for real-time")
                print("   You can train at 20-30 FPS")
            else:
                print("⚠️  SLOW - Detection may bottleneck training")
                print("   Recommended: Make sure you're using FastDetector (default)")
                print("   Or lower TARGET_FPS in config.py")
            print("-"*60)
        
        capture.stop()
        cv2.destroyAllWindows()


def test_calibration():
    """
    Interactive calibration verification
    Shows your detection zones overlaid on the actual game
    """
    print("\n" + "="*60)
    print("Detection Region Verification")
    print("="*60)
    print("\nThis will show your calibrated detection regions")
    print("Make sure you're in a Clash Royale match!")
    input("Press Enter when ready...")
    
    print("\nInitializing scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)
    detector = FastDetector()
    
    try:
        print("Starting scrcpy stream...")
        capture.start()
        print("Waiting for stream to stabilize...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("\n❌ ERROR: Scrcpy failed to start!")
            return
        
        print("✅ Scrcpy stream ready!")
        
        print("\n" + "-"*60)
        print("CONTROLS:")
        print("  q - Quit")
        print("  1 - Toggle elixir region")
        print("  2 - Toggle card regions")
        print("  3 - Toggle arena region")
        print("  s - Save screenshot")
        print("-"*60)
        
        show_elixir = True
        show_cards = True
        show_arena = True
        
        while True:
            try:
                frame = capture.capture_frame()
                
                # Get detection results
                game_state = detector.extract_game_state(frame)
                
                vis_frame = frame.copy()
                h, w = vis_frame.shape[:2]
                
                # Draw regions
                if show_elixir:
                    x1 = int(config.ELIXIR_REGION[0] * w)
                    y1 = int(config.ELIXIR_REGION[1] * h)
                    x2 = int(config.ELIXIR_REGION[2] * w)
                    y2 = int(config.ELIXIR_REGION[3] * h)
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.putText(vis_frame, f"ELIXIR: {game_state['elixir']}", (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                
                if show_cards:
                    for i, region in enumerate(config.CARD_REGIONS):
                        x1 = int(region[0] * w)
                        y1 = int(region[1] * h)
                        x2 = int(region[2] * w)
                        y2 = int(region[3] * h)
                        
                        has_card = game_state['cards'][i]
                        color = (0, 255, 0) if has_card else (100, 100, 100)
                        thickness = 3 if has_card else 2
                        
                        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, thickness)
                        status = "✓" if has_card else "✗"
                        cv2.putText(vis_frame, f"CARD {i+1} {status}", (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                if show_arena:
                    x1 = int(config.ARENA_REGION[0] * w)
                    y1 = int(config.ARENA_REGION[1] * h)
                    x2 = int(config.ARENA_REGION[2] * w)
                    y2 = int(config.ARENA_REGION[3] * h)
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(vis_frame, "ARENA", (x1+10, y1+30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # Instructions
                cv2.putText(vis_frame, "1: Elixir | 2: Cards | 3: Arena | Q: Quit | S: Save", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Match state
                cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                           (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.imshow("Calibration Check", vis_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('1'):
                    show_elixir = not show_elixir
                    print(f"Elixir region: {'ON' if show_elixir else 'OFF'}")
                elif key == ord('2'):
                    show_cards = not show_cards
                    print(f"Card regions: {'ON' if show_cards else 'OFF'}")
                elif key == ord('3'):
                    show_arena = not show_arena
                    print(f"Arena region: {'ON' if show_arena else 'OFF'}")
                elif key == ord('s'):
                    filename = f"calibration_check_{int(time.time())}.png"
                    cv2.imwrite(filename, vis_frame)
                    print(f"\nSaved: {filename}")
                    
            except Exception as e:
                print(f"\n⚠️  Frame error: {e}")
                time.sleep(0.1)
                continue
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("Calibration Tips")
        print("="*60)
        print("\nIf regions don't align correctly:")
        print("  1. Take a new screenshot: python capture_screenshot.py")
        print("  2. Adjust zones: python adjust_from_screenshot.py cr_screenshot.png")
        print("  3. Update config.py with the new values")
        print("  4. Re-run this test")
        print("="*60)


def quick_test():
    """Quick 10-second test"""
    print("\n" + "="*60)
    print("Quick Detection Test (10 seconds)")
    print("="*60)
    
    print("\nMake sure you're in a Clash Royale match!")
    input("Press Enter to start...")
    
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    detector = FastDetector()
    
    try:
        print("\nStarting scrcpy...")
        capture.start()
        print("Waiting for stream...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("❌ Scrcpy failed to start")
            return
        
        print("✅ Testing detection for 10 seconds...")
        start = time.time()
        frames = 0
        
        while time.time() - start < 10:
            try:
                frame = capture.capture_frame()
                state = detector.extract_game_state(frame)
                frames += 1
                
                if frames % 30 == 0:
                    print(f"  Elixir: {state['elixir']}, Cards: {sum(state['cards'])}/4")
            except:
                continue
        
        fps = frames / 10
        print(f"\n✅ Captured {frames} frames in 10s ({fps:.1f} FPS)")
        
        if fps >= 25:
            print("✅ Performance is excellent!")
        else:
            print("⚠️  Performance is lower than expected")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test vision detector")
    parser.add_argument('--mode', choices=['realtime', 'calibrate', 'quick'], 
                       default='realtime', help='Test mode')
    parser.add_argument('--full', action='store_true',
                       help='Use full detector with OCR (SLOW - not recommended)')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("CLASH ROYALE VISION DETECTOR TEST")
    print("="*60)
    print("\n✓ Always uses scrcpy (direct game capture)")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. You're IN A MATCH (not menu)")
    print("  3. Cards and elixir are visible")
    print("="*60)
    
    if args.mode == 'realtime':
        test_detector_realtime(use_full_detector=args.full)
    elif args.mode == 'calibrate':
        test_calibration()
    elif args.mode == 'quick':
        quick_test()