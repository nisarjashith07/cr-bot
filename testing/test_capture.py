"""
Test and benchmark capture methods
Run this to verify your setup and find the best capture method
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
import numpy as np
from capture.mss_capture import MSSCapture
from capture.scrcpy_capture import ScrcpyCapture
import config


def test_mss_capture():
    """Test MSS-based capture"""
    print("\n" + "="*60)
    print("Testing MSS Capture (captures scrcpy window)")
    print("="*60)
    print("\nMake sure scrcpy is running and visible!")
    print("Run in terminal: scrcpy --serial 127.0.0.1:5555")
    input("\nPress Enter when scrcpy window is visible...")
    
    capture = MSSCapture(config.MSS_MONITOR, target_fps=60)
    
    try:
        capture.start()
        
        print("\nCapturing frames... Press 'q' to quit, 'c' to calibrate")
        frame_times = []
        
        for i in range(300):  # Capture for ~5 seconds at 60 FPS
            start = time.time()
            
            try:
                frame = capture.capture_frame()
                
                # Calculate FPS
                fps = capture.get_fps()
                
                # Display info on frame
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Frame: {i}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, "Press 'q' to quit", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.imshow("MSS Capture Test", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    capture.calibrate()
                    break
                
                frame_times.append(time.time() - start)
                
            except Exception as e:
                print(f"Error capturing frame: {e}")
                break
        
        # Statistics
        if frame_times:
            avg_time = np.mean(frame_times) * 1000  # ms
            min_time = np.min(frame_times) * 1000
            max_time = np.max(frame_times) * 1000
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            print(f"\n{'MSS Capture Statistics':^60}")
            print("-" * 60)
            print(f"Average frame time: {avg_time:.2f} ms")
            print(f"Min frame time: {min_time:.2f} ms")
            print(f"Max frame time: {max_time:.2f} ms")
            print(f"Average FPS: {avg_fps:.1f}")
            print(f"Target FPS: 60")
            print("-" * 60)
            
            if avg_fps >= 55:
                print("✅ MSS Capture is working great!")
            elif avg_fps >= 30:
                print("⚠️  MSS Capture is working but a bit slow")
            else:
                print("❌ MSS Capture is too slow - check monitor region settings")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def test_scrcpy_capture():
    """Test scrcpy stream capture"""
    print("\n" + "="*60)
    print("Testing Scrcpy Stream Capture (direct stream)")
    print("="*60)
    print("\nThis will start scrcpy automatically (no window needed)")
    input("\nPress Enter to start...")
    
    capture = ScrcpyCapture(device=config.ADB_DEVICE, target_fps=60)
    
    try:
        capture.start()
        time.sleep(2)  # Wait for stream to initialize
        
        print("\nCapturing frames... Press 'q' to quit")
        frame_times = []
        
        for i in range(300):
            start = time.time()
            
            try:
                frame = capture.capture_frame()
                
                # Calculate FPS
                fps = capture.get_fps()
                
                # Display info
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Frame: {i}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, "Press 'q' to quit", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.imshow("Scrcpy Stream Test", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_times.append(time.time() - start)
                
            except Exception as e:
                print(f"Error: {e}")
                break
        
        # Statistics
        if frame_times:
            avg_time = np.mean(frame_times) * 1000
            min_time = np.min(frame_times) * 1000
            max_time = np.max(frame_times) * 1000
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            print(f"\n{'Scrcpy Capture Statistics':^60}")
            print("-" * 60)
            print(f"Average frame time: {avg_time:.2f} ms")
            print(f"Min frame time: {min_time:.2f} ms")
            print(f"Max frame time: {max_time:.2f} ms")
            print(f"Average FPS: {avg_fps:.1f}")
            print("-" * 60)
            
            if avg_fps >= 55:
                print("✅ Scrcpy capture is working great!")
            elif avg_fps >= 30:
                print("⚠️  Scrcpy capture is working but slower than expected")
            else:
                print("❌ Scrcpy capture is too slow")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def benchmark_both():
    """Compare both capture methods"""
    print("\n" + "="*60)
    print("BENCHMARK: Comparing Capture Methods")
    print("="*60)
    
    print("\n1. Testing MSS Capture...")
    test_mss_capture()
    
    print("\n2. Testing Scrcpy Stream Capture...")
    test_scrcpy_capture()
    
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60)
    print("\nFor development:")
    print("- Use MSS if avg FPS >= 30 (simpler, easier to debug)")
    print("\nFor production:")
    print("- Use Scrcpy Stream for lowest latency")
    print("- Or use MSS if it achieves 60 FPS")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test capture methods")
    parser.add_argument('--method', choices=['mss', 'scrcpy', 'both'], default='both',
                       help='Which capture method to test')
    
    args = parser.parse_args()
    
    if args.method == 'mss':
        test_mss_capture()
    elif args.method == 'scrcpy':
        test_scrcpy_capture()
    else:
        benchmark_both()