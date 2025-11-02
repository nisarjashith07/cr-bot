"""
Test vision detection system
Run this to verify game state detection works
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
from capture.mss_capture import MSSCapture
from capture.scrcpy_capture import ScrcpyCapture
from vision.detector import GameStateDetector, SimpleColorDetector
import config


def test_detector_realtime(capture_method='mss', use_simple=False):
    """
    Test detector in real-time
    Shows detection results overlaid on game screen
    """
    print("\n" + "="*60)
    print("Vision Detector Test - Real-time")
    print("="*60)
    
    # Initialize capture
    if capture_method == 'mss':
        print("\nUsing MSS capture")
        print("Make sure scrcpy is running and Clash Royale is visible!")
        input("Press Enter when ready...")
        capture = MSSCapture(config.MSS_MONITOR, target_fps=30)
    else:
        print("\nUsing scrcpy stream")
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    
    # Initialize detector
    print("\nInitializing detector...")
    if use_simple:
        print("Using SimpleColorDetector (fast)")
        detector = SimpleColorDetector()
    else:
        print("Using GameStateDetector (full)")
        detector = GameStateDetector(use_gpu=config.USE_GPU)
    
    capture.start()
    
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
    
    try:
        while True:
            if not paused:
                # Capture frame
                start_time = time.time()
                frame = capture.capture_frame()
                
                # Detect game state
                if use_simple:
                    # Simple detection
                    elixir = detector.detect_elixir_simple(frame)
                    cards = detector.detect_cards_simple(frame)
                    game_state = {
                        'elixir': elixir,
                        'cards': cards,
                        'match_state': 'unknown'
                    }
                else:
                    # Full detection
                    game_state = detector.extract_game_state(frame)
                
                detection_time = (time.time() - start_time) * 1000  # ms
                detection_times.append(detection_time)
                
                # Visualize
                if not use_simple:
                    vis_frame = detector.visualize_detection(frame, game_state)
                else:
                    vis_frame = frame.copy()
                    # Draw simple results
                    cv2.putText(vis_frame, f"Elixir: {game_state['elixir']}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    for i, has_card in enumerate(game_state['cards']):
                        status = "✓" if has_card else "✗"
                        cv2.putText(vis_frame, f"Card {i+1}: {status}", 
                                   (10, 70 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                   (0, 255, 0) if has_card else (0, 0, 255), 2)
                
                # Show detection time
                avg_time = sum(detection_times[-30:]) / len(detection_times[-30:])
                cv2.putText(vis_frame, f"Detection: {detection_time:.1f}ms (avg: {avg_time:.1f}ms)", 
                           (10, vis_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (255, 255, 0), 2)
                
                cv2.imshow("Vision Detector Test", vis_frame)
                frame_count += 1
                
                # Print state every 30 frames
                if frame_count % 30 == 0:
                    print(f"\nFrame {frame_count}:")
                    print(f"  Elixir: {game_state['elixir']}")
                    print(f"  Cards: {game_state['cards']}")
                    print(f"  State: {game_state.get('match_state', 'unknown')}")
                    print(f"  Avg detection time: {avg_time:.1f}ms")
            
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
            if avg_time < 33:  # 30 FPS
                print("\n✅ Detection is fast enough for 30 FPS real-time control")
            elif avg_time < 50:
                print("\n⚠️  Detection is acceptable for 20 FPS")
            else:
                print("\n❌ Detection is too slow - consider using SimpleColorDetector")
        
        capture.stop()
        cv2.destroyAllWindows()


def test_calibration():
    """
    Interactive calibration for detection regions
    Helps you adjust config.py values
    """
    print("\n" + "="*60)
    print("Detection Region Calibration")
    print("="*60)
    print("\nThis will help you calibrate detection regions")
    print("Make sure you're in a Clash Royale match!")
    input("Press Enter when ready...")
    
    capture = MSSCapture(config.MSS_MONITOR, target_fps=10)
    capture.start()
    
    print("\n" + "-"*60)
    print("CONTROLS:")
    print("  q - Quit")
    print("  1 - Toggle elixir region")
    print("  2 - Toggle card regions")
    print("  3 - Toggle arena region")
    print("-"*60)
    
    show_elixir = True
    show_cards = True
    show_arena = True
    
    try:
        while True:
            frame = capture.capture_frame()
            vis_frame = frame.copy()
            h, w = vis_frame.shape[:2]
            
            # Draw regions
            if show_elixir:
                x1 = int(config.ELIXIR_REGION[0] * w)
                y1 = int(config.ELIXIR_REGION[1] * h)
                x2 = int(config.ELIXIR_REGION[2] * w)
                y2 = int(config.ELIXIR_REGION[3] * h)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 0), 3)
                cv2.putText(vis_frame, "ELIXIR", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            if show_cards:
                for i, region in enumerate(config.CARD_REGIONS):
                    x1 = int(region[0] * w)
                    y1 = int(region[1] * h)
                    x2 = int(region[2] * w)
                    y2 = int(region[3] * h)
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    cv2.putText(vis_frame, f"CARD {i+1}", (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            if show_arena:
                x1 = int(config.ARENA_REGION[0] * w)
                y1 = int(config.ARENA_REGION[1] * h)
                x2 = int(config.ARENA_REGION[2] * w)
                y2 = int(config.ARENA_REGION[3] * h)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(vis_frame, "ARENA", (x1+10, y1+30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Instructions
            cv2.putText(vis_frame, "1: Elixir | 2: Cards | 3: Arena | Q: Quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("Calibration", vis_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                show_elixir = not show_elixir
            elif key == ord('2'):
                show_cards = not show_cards
            elif key == ord('3'):
                show_arena = not show_arena
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("Calibration Tips")
        print("="*60)
        print("\nIf regions don't align, edit config.py:")
        print("\nELIXIR_REGION = (x1, y1, x2, y2)  # normalized 0-1")
        print("  - Should cover the elixir number/bar")
        print("\nCARD_REGIONS = [(x1, y1, x2, y2), ...]")
        print("  - Should cover each of the 4 card slots")
        print("\nARENA_REGION = (x1, y1, x2, y2)")
        print("  - Should cover the main battle area")


def benchmark_detectors():
    """Compare detection methods"""
    print("\n" + "="*60)
    print("Detector Benchmark")
    print("="*60)
    
    print("\nInitializing detectors...")
    full_detector = GameStateDetector(use_gpu=config.USE_GPU)
    simple_detector = SimpleColorDetector()
    
    print("Initializing capture...")
    capture = MSSCapture(config.MSS_MONITOR, target_fps=60)
    capture.start()
    
    time.sleep(1)  # Let capture stabilize
    
    # Benchmark full detector
    print("\nBenchmarking GameStateDetector (full)...")
    full_times = []
    for i in range(100):
        frame = capture.capture_frame()
        start = time.time()
        state = full_detector.extract_game_state(frame)
        full_times.append((time.time() - start) * 1000)
    
    # Benchmark simple detector
    print("Benchmarking SimpleColorDetector...")
    simple_times = []
    for i in range(100):
        frame = capture.capture_frame()
        start = time.time()
        elixir = simple_detector.detect_elixir_simple(frame)
        cards = simple_detector.detect_cards_simple(frame)
        simple_times.append((time.time() - start) * 1000)
    
    capture.stop()
    
    # Results
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    print("\nGameStateDetector (full):")
    print(f"  Avg: {sum(full_times)/len(full_times):.2f}ms")
    print(f"  Min: {min(full_times):.2f}ms")
    print(f"  Max: {max(full_times):.2f}ms")
    print(f"  Max FPS: {1000/(sum(full_times)/len(full_times)):.1f}")
    
    print("\nSimpleColorDetector:")
    print(f"  Avg: {sum(simple_times)/len(simple_times):.2f}ms")
    print(f"  Min: {min(simple_times):.2f}ms")
    print(f"  Max: {max(simple_times):.2f}ms")
    print(f"  Max FPS: {1000/(sum(simple_times)/len(simple_times)):.1f}")
    
    speedup = (sum(full_times)/len(full_times)) / (sum(simple_times)/len(simple_times))
    print(f"\nSimple detector is {speedup:.1f}x faster")
    
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60)
    if sum(full_times)/len(full_times) < 33:
        print("✅ Full detector is fast enough for 30 FPS")
    elif sum(simple_times)/len(simple_times) < 33:
        print("⚠️  Use SimpleColorDetector for real-time control")
    else:
        print("❌ Both detectors too slow - optimize capture first")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test vision detector")
    parser.add_argument('--mode', choices=['realtime', 'calibrate', 'benchmark'], 
                       default='realtime', help='Test mode')
    parser.add_argument('--capture', choices=['mss', 'scrcpy'], default='mss',
                       help='Capture method')
    parser.add_argument('--simple', action='store_true',
                       help='Use SimpleColorDetector instead of full detector')
    
    args = parser.parse_args()
    
    if args.mode == 'realtime':
        test_detector_realtime(args.capture, args.simple)
    elif args.mode == 'calibrate':
        test_calibration()
    elif args.mode == 'benchmark':
        benchmark_detectors()