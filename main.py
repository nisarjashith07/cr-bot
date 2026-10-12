"""
Main entry point for Clash Royale Bot - Scrcpy Version
"""

import argparse
import sys
import cv2
import time
from capture.scrcpy_capture import ScrcpyCapture
from control.adb_controller import ADBController
import config
from capture.adb_screencap import ADBScreenCapture


def run_realtime_demo():
    """
    Run real-time capture + control demo with scrcpy
    Shows captured frames and allows keyboard control
    """
    print("\n" + "="*60)
    print("Clash Royale Bot - Real-time Demo (Scrcpy)")
    print("="*60)
    
    print("\nUsing scrcpy stream capture")
    print(f"Device: {config.ADB_DEVICE}")
    print(f"Resolution: {config.SCRCPY_MAX_SIZE}px max")
    print(f"FPS: {config.CAPTURE_FPS}")
    print(f"Codec: {config.SCRCPY_CODEC}")
    
    # Initialize capture
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=config.CAPTURE_FPS,
        max_size=config.SCRCPY_MAX_SIZE
    )
    
    # Initialize controller
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nStarting capture...")
    try:
        capture.start()
    except Exception as e:
        print(f"\n❌ Failed to start capture: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure BlueStacks is running")
        print("  2. Check ADB connection: adb connect 127.0.0.1:5555")
        print("  3. Verify scrcpy is installed: scrcpy --version")
        return
    
    print("\n" + "-"*60)
    print("CONTROLS:")
    print("  q - Quit")
    print("  1-4 - Place card 1-4 at center")
    print("  g - Show grid overlay")
    print("  i - Show stream info")
    print("  s - Save screenshot")
    print("  SPACE - Pause/Resume")
    print("-"*60)
    
    paused = False
    show_grid = False
    frame_count = 0
    last_info_time = 0
    
    try:
        while True:
            if not paused:
                # Check if capture is still alive
                if not capture.is_alive():
                    print("\n⚠️  Scrcpy process died!")
                    break
                
                try:
                    # Capture frame
                    frame = capture.capture_frame()
                    fps = capture.get_fps()
                    
                    # Display info
                    info_frame = frame.copy()
                    h, w = info_frame.shape[:2]
                    
                    cv2.putText(info_frame, f"FPS: {fps:.1f}", (10, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    cv2.putText(info_frame, f"Frame: {frame_count}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    
                    # Draw grid if enabled
                    if show_grid:
                        # Arena region
                        arena_top = int(h * config.ARENA_REGION[1])
                        arena_bottom = int(h * config.ARENA_REGION[3])
                        
                        # Vertical lines
                        for col in range(config.GRID_COLS + 1):
                            x = int(w * col / config.GRID_COLS)
                            cv2.line(info_frame, (x, arena_top), (x, arena_bottom),
                                    (0, 255, 255), 2)
                        
                        # Horizontal lines
                        arena_height = arena_bottom - arena_top
                        for row in range(config.GRID_ROWS + 1):
                            y = arena_top + int(arena_height * row / config.GRID_ROWS)
                            cv2.line(info_frame, (0, y), (w, y), (0, 255, 255), 2)
                        
                        # Grid labels
                        cv2.putText(info_frame, f"Grid: {config.GRID_ROWS}x{config.GRID_COLS}",
                                   (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
                    # Zoom out by scaling the frame to half size (fit on standard screens)
                    display_frame = cv2.resize(info_frame, (w // 2, h // 2))
                    cv2.imshow("Clash Royale Bot", display_frame)
                    frame_count += 1
                    
                except Exception as e:
                    print(f"\n⚠️  Frame capture error: {e}")
                    # Try to continue
                    time.sleep(0.1)
                    continue
            else:
                # Still need to process events when paused
                cv2.waitKey(100)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord(' '):
                paused = not paused
                print(f"\n{'⏸️  PAUSED' if paused else '▶️  RESUMED'}")
            elif key == ord('g'):
                show_grid = not show_grid
                print(f"\nGrid overlay: {'ON' if show_grid else 'OFF'}")
            elif key == ord('i'):
                # Show stream info
                info = capture.get_stream_info()
                print("\n" + "-"*60)
                print("Stream Information:")
                print(f"  Device: {info['device']}")
                print(f"  Is alive: {info['is_alive']}")
                print(f"  Total frames: {info['total_frames']}")
                print(f"  Errors: {info['error_count']}")
                print(f"  Queue size: {info['queue_size']}")
                print(f"  Target FPS: {info['target_fps']}")
                print(f"  Actual FPS: {fps:.1f}")
                print("-"*60)
            elif key == ord('s'):
                filename = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"\n💾 Screenshot saved: {filename}")
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                card_idx = int(chr(key)) - 1
                print(f"\n🃏 Placing card {card_idx + 1} at center...")
                controller.place_card_at_grid(
                    card_idx,
                    config.GRID_ROWS // 2,
                    config.GRID_COLS // 2,
                    config.GRID_ROWS,
                    config.GRID_COLS
                )
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n🧹 Cleaning up...")
        capture.stop()
        cv2.destroyAllWindows()
        
        # Final stats
        if frame_count > 0:
            stream_info = capture.get_stream_info()
            print("\n" + "="*60)
            print("Session Statistics")
            print("="*60)
            print(f"Frames displayed: {frame_count}")
            print(f"Total frames captured: {stream_info['total_frames']}")
            print(f"Errors: {stream_info['error_count']}")
            error_rate = (stream_info['error_count'] / stream_info['total_frames'] * 100 
                         if stream_info['total_frames'] > 0 else 0)
            print(f"Error rate: {error_rate:.2f}%")
            print("="*60)
        
        print("\n✅ Done!")


def run_benchmark():
    """Benchmark scrcpy capture performance"""
    print("\n" + "="*60)
    print("Scrcpy Capture Benchmark")
    print("="*60)
    
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=config.CAPTURE_FPS,
        max_size=config.SCRCPY_MAX_SIZE
    )
    
    try:
        print("\nStarting capture...")
        capture.start()
        
        print("Benchmarking for 10 seconds...")
        frame_times = []
        start_time = time.time()
        
        while time.time() - start_time < 10:
            frame_start = time.time()
            frame = capture.capture_frame()
            frame_time = (time.time() - frame_start) * 1000
            frame_times.append(frame_time)
        
        # Results
        import numpy as np
        avg_time = np.mean(frame_times)
        min_time = np.min(frame_times)
        max_time = np.max(frame_times)
        p95_time = np.percentile(frame_times, 95)
        avg_fps = 1000 / avg_time
        
        stream_info = capture.get_stream_info()
        
        print("\n" + "="*60)
        print("Benchmark Results")
        print("="*60)
        print(f"Frames captured: {len(frame_times)}")
        print(f"Duration: 10.0 seconds")
        print(f"\nTiming:")
        print(f"  Average: {avg_time:.2f}ms")
        print(f"  Min: {min_time:.2f}ms")
        print(f"  Max: {max_time:.2f}ms")
        print(f"  95th percentile: {p95_time:.2f}ms")
        print(f"\nFPS:")
        print(f"  Average: {avg_fps:.1f}")
        print(f"  Target: {config.CAPTURE_FPS}")
        print(f"\nStream:")
        print(f"  Total frames: {stream_info['total_frames']}")
        print(f"  Errors: {stream_info['error_count']}")
        print("="*60)
        
        # Evaluation
        if avg_fps >= config.CAPTURE_FPS * 0.9:
            print("\n✅ Excellent performance!")
        elif avg_fps >= 30:
            print("\n⚠️  Good, but below target. Consider lowering SCRCPY_MAX_SIZE")
        else:
            print("\n❌ Performance too low. Check system resources and config")
        
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()


def quick_test():
    """Quick connectivity test"""
    print("\n" + "="*60)
    print("Quick Connectivity Test")
    print("="*60)
    
    print("\n1. Testing ADB connection...")
    try:
        controller = ADBController(config.ADB_DEVICE)
        print("[OK] ADB connected")
    except Exception as e:
        print(f"[ERROR] ADB failed: {e}")
        return
    
    print("\n2. Testing scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    
    try:
        capture.start()
        print("[OK] Scrcpy started")
        
        print("\n3. Capturing test frame...")
        frame = capture.capture_frame()
        print(f"✅ Frame captured: {frame.shape}")
        
        print("\n4. Testing tap control...")
        controller.tap(640, 360)
        print("✅ Tap sent")
        
        print("\n" + "="*60)
        print("✅ ALL SYSTEMS OPERATIONAL!")
        print("="*60)
        print("\nYou're ready to use the bot!")
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clash Royale AI Bot (Scrcpy)")
    parser.add_argument('--mode', choices=['demo', 'benchmark', 'test'], default='demo',
                       help='Run mode')
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        run_realtime_demo()
    elif args.mode == 'benchmark':
        run_benchmark()
    elif args.mode == 'test':
        quick_test()