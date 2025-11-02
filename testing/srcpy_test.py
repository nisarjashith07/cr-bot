"""
Quick test for ScrcpyCapture
Tests if scrcpy can capture your BlueStacks screen
"""

import cv2
import time
import numpy as np
from capture.scrcpy_capture import ScrcpyCapture
import config

def test_scrcpy_capture():
    """Test ScrcpyCapture with your BlueStacks"""
    
    print("\n" + "="*70)
    print("SCRCPY CAPTURE TEST")
    print("="*70)
    print("\nThis will capture directly from BlueStacks using scrcpy")
    print("No window positioning needed!")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. ADB is connected: adb connect 127.0.0.1:5555")
    print("-"*70)
    
    input("Press ENTER to start...")
    
    # Initialize capture
    print("\nInitializing ScrcpyCapture...")
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=30,
        max_size=1280
    )
    
    try:
        # Start capture
        print("Starting capture (this may take a few seconds)...")
        capture.start()
        
        # Wait for stream to initialize
        print("Waiting for video stream to start...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("\n❌ ERROR: Scrcpy process died")
            print("Check if:")
            print("  1. scrcpy is installed: scrcpy --version")
            print("  2. ADB is connected: adb devices")
            print("  3. BlueStacks is running")
            return
        
        print("\n✓ Scrcpy started successfully!")
        print("\n" + "-"*70)
        print("CONTROLS:")
        print("  q - Quit")
        print("  s - Save screenshot")
        print("  SPACE - Pause/Resume")
        print("-"*70)
        
        paused = False
        frame_count = 0
        fps_history = []
        
        while True:
            if not paused:
                try:
                    # Capture frame
                    start_time = time.time()
                    frame = capture.capture_frame()
                    capture_time = (time.time() - start_time) * 1000
                    
                    # Calculate FPS
                    fps = capture.get_fps()
                    fps_history.append(fps)
                    if len(fps_history) > 30:
                        fps_history.pop(0)
                    avg_fps = np.mean(fps_history)
                    
                    # Add overlay
                    info_frame = frame.copy()
                    cv2.putText(info_frame, f"FPS: {avg_fps:.1f}", (10, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    cv2.putText(info_frame, f"Frame: {frame_count}", (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(info_frame, f"Capture: {capture_time:.1f}ms", (10, 115),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(info_frame, f"Size: {frame.shape[1]}x{frame.shape[0]}", (10, 145),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Show
                    cv2.imshow("ScrcpyCapture Test - YOUR GAME!", info_frame)
                    
                    frame_count += 1
                    
                    # Print stats every 30 frames
                    if frame_count % 30 == 0:
                        print(f"Frame {frame_count}: FPS={avg_fps:.1f}, "
                              f"Capture={capture_time:.1f}ms")
                
                except Exception as e:
                    print(f"\n❌ Capture error: {e}")
                    break
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord(' '):
                paused = not paused
                print(f"{'PAUSED' if paused else 'RESUMED'}")
            elif key == ord('s'):
                filename = f"scrcpy_capture_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"\n✓ Screenshot saved: {filename}")
        
        # Statistics
        if fps_history:
            print("\n" + "="*70)
            print("CAPTURE STATISTICS")
            print("="*70)
            print(f"Total frames: {frame_count}")
            print(f"Average FPS: {np.mean(fps_history):.2f}")
            print(f"Min FPS: {np.min(fps_history):.2f}")
            print(f"Max FPS: {np.max(fps_history):.2f}")
            
            avg_fps = np.mean(fps_history)
            if avg_fps >= 25:
                print("\n✅ EXCELLENT - Scrcpy capture is working great!")
            elif avg_fps >= 15:
                print("\n⚠️  OK - Capture is working but a bit slow")
            else:
                print("\n❌ SLOW - Check your system performance")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nCleaning up...")
        capture.stop()
        cv2.destroyAllWindows()
        print("Done!")


def test_with_detector():
    """Test ScrcpyCapture with the FastDetector"""
    
    print("\n" + "="*70)
    print("SCRCPY + DETECTOR TEST")
    print("="*70)
    print("\nThis tests scrcpy capture WITH game state detection")
    input("Press ENTER to start...")
    
    from vision.fast_detector import FastDetector
    
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    detector = FastDetector()
    
    try:
        capture.start()
        time.sleep(3)
        
        print("\n" + "-"*70)
        print("Capturing with detection... Press 'q' to quit")
        print("-"*70)
        
        frame_count = 0
        
        while True:
            frame = capture.capture_frame()
            
            # Detect game state
            start = time.time()
            state = detector.extract_game_state(frame)
            detection_time = (time.time() - start) * 1000
            
            # Visualize
            vis_frame = detector.visualize_detection(frame, state)
            
            # Add detection time
            cv2.putText(vis_frame, f"Detection: {detection_time:.1f}ms", 
                       (10, vis_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow("Scrcpy + Detector", vis_frame)
            
            frame_count += 1
            
            # Print every 30 frames
            if frame_count % 30 == 0:
                print(f"\nFrame {frame_count}:")
                print(f"  Elixir: {state['elixir']}")
                print(f"  Cards: {state['cards']}")
                print(f"  State: {state['match_state']}")
                print(f"  Detection: {detection_time:.1f}ms")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-detector', action='store_true',
                       help='Test with game state detector')
    
    args = parser.parse_args()
    
    if args.with_detector:
        test_with_detector()
    else:
        test_scrcpy_capture()