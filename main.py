"""
Main entry point for Clash Royale Bot
"""

import argparse
import sys
import cv2
from capture.mss_capture import MSSCapture
from capture.scrcpy_capture import ScrcpyCapture
from control.adb_controller import ADBController
import config


def run_realtime_demo(capture_method='mss'):
    """
    Run real-time capture + control demo
    Shows captured frames and allows keyboard control
    """
    print("\n" + "="*60)
    print("Clash Royale Bot - Real-time Demo")
    print("="*60)
    
    # Initialize capture
    if capture_method == 'mss':
        print("\nUsing MSS capture (make sure scrcpy window is visible)")
        input("Position scrcpy window and press Enter...")
        capture = MSSCapture(config.MSS_MONITOR, target_fps=config.CAPTURE_FPS)
    else:
        print("\nUsing scrcpy stream capture")
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=config.CAPTURE_FPS)
    
    # Initialize controller
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nStarting capture...")
    capture.start()
    
    print("\n" + "-"*60)
    print("CONTROLS:")
    print("  q - Quit")
    print("  1-4 - Simulate placing card 1-4 at center")
    print("  g - Show grid overlay")
    print("  SPACE - Pause/Resume")
    print("-"*60)
    
    paused = False
    show_grid = False
    frame_count = 0
    
    try:
        while True:
            if not paused:
                # Capture frame
                frame = capture.capture_frame()
                fps = capture.get_fps()
                
                # Display info
                info_frame = frame.copy()
                cv2.putText(info_frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(info_frame, f"Frame: {frame_count}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Draw grid if enabled
                if show_grid:
                    h, w = info_frame.shape[:2]
                    # Vertical lines
                    for col in range(config.GRID_COLS + 1):
                        x = int(w * col / config.GRID_COLS)
                        cv2.line(info_frame, (x, int(h*0.1)), (x, int(h*0.8)), (0, 255, 255), 1)
                    # Horizontal lines
                    arena_h = int(h * 0.7)
                    for row in range(config.GRID_ROWS + 1):
                        y = int(h * 0.1 + arena_h * row / config.GRID_ROWS)
                        cv2.line(info_frame, (0, y), (w, y), (0, 255, 255), 1)
                
                cv2.imshow("Clash Royale Bot", info_frame)
                frame_count += 1
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord(' '):
                paused = not paused
                print(f"{'PAUSED' if paused else 'RESUMED'}")
            elif key == ord('g'):
                show_grid = not show_grid
                print(f"Grid overlay: {'ON' if show_grid else 'OFF'}")
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                card_idx = int(chr(key)) - 1
                print(f"Placing card {card_idx + 1} at center...")
                controller.place_card_at_grid(card_idx, 4, 2, config.GRID_ROWS, config.GRID_COLS)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nCleaning up...")
        capture.stop()
        cv2.destroyAllWindows()
        print("Done!")


def run_benchmark():
    """Benchmark both capture methods"""
    from testing.test_capture import benchmark_both
    benchmark_both()


def run_tests():
    """Run all tests"""
    print("\n" + "="*60)
    print("Running All Tests")
    print("="*60)
    
    from tests import test_capture, test_control
    
    print("\n1. Testing Capture Methods...")
    test_capture.benchmark_both()
    
    print("\n2. Testing Controls...")
    test_control.test_basic_tap()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clash Royale AI Bot")
    parser.add_argument('--mode', choices=['demo', 'benchmark', 'test'], default='demo',
                       help='Run mode')
    parser.add_argument('--capture', choices=['mss', 'scrcpy'], default='mss',
                       help='Capture method for demo mode')
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        run_realtime_demo(args.capture)
    elif args.mode == 'benchmark':
        run_benchmark()
    elif args.mode == 'test':
        run_tests()