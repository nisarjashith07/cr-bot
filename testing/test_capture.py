"""
Test and benchmark capture methods
Run this to verify your setup and find the best capture method
FIXED: Better error handling and scrcpy as default recommendation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
import numpy as np
from capture.mss_capture import MSSCapture
# from capture.scrcpy_capture import ScrcpyCapture
from capture.adb_screencap import ADBScreenCapture
import config


def test_mss_capture():
    """Test MSS-based capture"""
    print("\n" + "="*60)
    print("Testing MSS Capture (captures window on screen)")
    print("="*60)
    print("\n⚠️  NOTE: MSS may not work on all systems!")
    print("If you only see desktop wallpaper, use scrcpy instead.")
    print("\nMake sure scrcpy window is visible or BlueStacks is open")
    input("\nPress Enter when ready...")
    
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=10)
    
    try:
        capture.start()
        
        print("\nCapturing frames... Press 'q' to quit")
        frame_times = []
        frame_count = 0
        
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
                cv2.putText(frame, "Do you see your game?", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, "Press 'q' to quit", (10, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.imshow("MSS Capture Test", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                
                frame_times.append(time.time() - start)
                frame_count += 1
                
            except Exception as e:
                print(f"Error capturing frame: {e}")
                break
        
        cv2.destroyAllWindows()
        
        # Statistics
        if frame_times:
            avg_time = np.mean(frame_times) * 1000  # ms
            min_time = np.min(frame_times) * 1000
            max_time = np.max(frame_times) * 1000
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            print(f"\n{'MSS Capture Statistics':^60}")
            print("-" * 60)
            print(f"Frames captured: {frame_count}")
            print(f"Average frame time: {avg_time:.2f} ms")
            print(f"Min frame time: {min_time:.2f} ms")
            print(f"Max frame time: {max_time:.2f} ms")
            print(f"Average FPS: {avg_fps:.1f}")
            print(f"Target FPS: 60")
            print("-" * 60)
            
            # Ask if they saw the game
            saw_game = input("\nDid you see your GAME in the preview? (y/n): ").strip().lower()
            
            if saw_game == 'y':
                if avg_fps >= 55:
                    print("✅ MSS Capture is working great!")
                elif avg_fps >= 30:
                    print("⚠️  MSS Capture is working but a bit slow")
                else:
                    print("❌ MSS Capture is too slow")
            else:
                print("\n❌ MSS cannot see your game window!")
                print("This is a known issue on some systems.")
                print("\n🎯 SOLUTION: Use scrcpy capture instead:")
                print("   python testing/test_capture.py --method scrcpy")
        
    except Exception as e:
        print(f"\n❌ MSS Capture failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def test_scrcpy_capture():
    """Test scrcpy stream capture"""
    print("\n" + "="*60)
    print("Testing Scrcpy Stream Capture (RECOMMENDED)")
    print("="*60)
    print("\nThis captures directly from Android - no window needed!")
    print("\nPrerequisites:")
    print("  1. scrcpy installed: brew install scrcpy")
    print("  2. ADB connected: adb connect 127.0.0.1:5555")
    print("  3. BlueStacks running")
    
    # Check prerequisites
    print("\nChecking prerequisites...")
    
    # Check scrcpy
    import subprocess
    try:
        result = subprocess.run(['scrcpy', '--version'], 
                               capture_output=True, timeout=2)
        print("  ✓ scrcpy is installed")
    except FileNotFoundError:
        print("  ✗ scrcpy not found")
        print("\nInstall scrcpy:")
        print("  macOS: brew install scrcpy")
        print("  Linux: sudo apt install scrcpy")
        return
    except Exception as e:
        print(f"  ⚠️  Could not check scrcpy: {e}")
    
    # Check ADB connection
    try:
        result = subprocess.run(['adb', 'devices'], 
                               capture_output=True, text=True, timeout=2)
        if config.ADB_DEVICE in result.stdout:
            print(f"  ✓ ADB connected to {config.ADB_DEVICE}")
        else:
            print(f"  ✗ Device {config.ADB_DEVICE} not connected")
            print(f"\nRun: adb connect {config.ADB_DEVICE}")
            return
    except Exception as e:
        print(f"  ⚠️  Could not check ADB: {e}")
    
    input("\nPress Enter to start scrcpy capture...")
    
    capture = ScrcpyCapture(device=config.ADB_DEVICE, target_fps=60, max_size=1280)
    
    try:
        print("\nStarting scrcpy (this may take a few seconds)...")
        capture.start()
        
        print("Waiting for video stream to initialize...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("\n❌ ERROR: Scrcpy process failed to start or died")
            print("\nTroubleshooting:")
            print("  1. Check ADB: adb devices")
            print("  2. Test scrcpy manually: scrcpy --serial 127.0.0.1:5555")
            print("  3. Check if BlueStacks is running")
            return
        
        print("\n✓ Scrcpy started successfully!")
        print("\nCapturing frames... Press 'q' to quit")
        frame_times = []
        frame_count = 0
        
        for i in range(300):
            start = time.time()
            
            try:
                frame = capture.capture_frame()
                
                # Calculate FPS
                fps = capture.get_fps()
                
                # Display info
                info_text = [
                    (f"FPS: {fps:.1f}", (10, 40), 1.2, (0, 255, 0), 3),
                    (f"Frame: {i}", (10, 80), 0.8, (0, 255, 0), 2),
                    (f"YOUR GAME!", (10, 120), 1.0, (0, 255, 255), 2),
                    ("Press 'q' to quit", (10, 160), 0.7, (255, 255, 0), 2),
                ]
                
                for text, pos, scale, color, thick in info_text:
                    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 
                               scale, color, thick)
                
                cv2.imshow("Scrcpy Stream Test - This is your game!", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_times.append(time.time() - start)
                frame_count += 1
                
                # Progress indicator
                if i % 50 == 0 and i > 0:
                    print(f"  Captured {i} frames, FPS: {fps:.1f}")
                
            except Exception as e:
                print(f"Error: {e}")
                break
        
        cv2.destroyAllWindows()
        
        # Statistics
        if frame_times:
            avg_time = np.mean(frame_times) * 1000
            min_time = np.min(frame_times) * 1000
            max_time = np.max(frame_times) * 1000
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            print(f"\n{'Scrcpy Capture Statistics':^60}")
            print("-" * 60)
            print(f"Frames captured: {frame_count}")
            print(f"Average frame time: {avg_time:.2f} ms")
            print(f"Min frame time: {min_time:.2f} ms")
            print(f"Max frame time: {max_time:.2f} ms")
            print(f"Average FPS: {avg_fps:.1f}")
            print(f"Target FPS: 60")
            print("-" * 60)
            
            if avg_fps >= 55:
                print("✅ Scrcpy capture is working GREAT!")
            elif avg_fps >= 30:
                print("✅ Scrcpy capture is working well (30+ FPS)")
            elif avg_fps >= 20:
                print("⚠️  Scrcpy capture is working but slower than expected")
            else:
                print("❌ Scrcpy capture is too slow")
            
            print("\n💡 This is the RECOMMENDED capture method!")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ Scrcpy capture error: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n" + "="*60)
        print("TROUBLESHOOTING")
        print("="*60)
        print("\n1. Check ADB connection:")
        print("   adb devices")
        print(f"   (should show {config.ADB_DEVICE})")
        print("\n2. Test scrcpy manually:")
        print(f"   scrcpy --serial {config.ADB_DEVICE}")
        print("\n3. Check if 'av' module is installed:")
        print("   pip install av")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def benchmark_both():
    """Compare both capture methods"""
    print("\n" + "="*60)
    print("BENCHMARK: Comparing Capture Methods")
    print("="*60)
    print("\nWe'll test both MSS and Scrcpy capture methods")
    print("This helps determine which works best on your system")
    
    print("\n" + "-"*60)
    input("Press Enter to start benchmark...")
    
    print("\n1. Testing Scrcpy Stream Capture (recommended)...")
    test_scrcpy_capture()
    
    print("\n" + "-"*60)
    print("Now testing MSS (may not work on all systems)...")
    input("Press Enter to continue...")
    
    print("\n2. Testing MSS Capture...")
    test_mss_capture()
    
    print("\n" + "="*60)
    print("FINAL RECOMMENDATION")
    print("="*60)
    print("\n🎯 For most users: Use Scrcpy Stream Capture")
    print("\nReasons:")
    print("  ✓ Works on all systems (no window capture issues)")
    print("  ✓ Lower latency (direct from Android)")
    print("  ✓ No window positioning needed")
    print("  ✓ More reliable")
    print("\nOnly use MSS if:")
    print("  - Scrcpy doesn't work on your system")
    print("  - You prefer capturing a window")
    print("  - MSS achieved 60 FPS AND showed your game correctly")


def quick_scrcpy_test():
    """Quick 10-second test of scrcpy"""
    print("\n" + "="*60)
    print("QUICK SCRCPY TEST (10 seconds)")
    print("="*60)
    
    capture = ScrcpyCapture(device=config.ADB_DEVICE, target_fps=30)
    
    try:
        print("\nStarting scrcpy...")
        capture.start()
        time.sleep(3)
        
        if not capture.is_alive():
            print("❌ Scrcpy failed to start")
            return
        
        print("✓ Capturing... (10 seconds)")
        
        for i in range(300):  # ~10 seconds at 30fps
            frame = capture.capture_frame()
            cv2.imshow("Quick Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        print("✅ Scrcpy works!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test capture methods")
    parser.add_argument('--method', choices=['mss', 'scrcpy', 'both', 'quick'], 
                       default='scrcpy',
                       help='Which capture method to test (default: scrcpy)')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("CLASH ROYALE BOT - CAPTURE TEST")
    print("="*60)
    
    if args.method == 'mss':
        test_mss_capture()
    elif args.method == 'scrcpy':
        test_scrcpy_capture()
    elif args.method == 'quick':
        quick_scrcpy_test()
    else:
        benchmark_both()
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)
    print("\nNext steps:")
    print("  1. If scrcpy worked: You're ready to go!")
    print("  2. Update main.py to use ScrcpyCapture by default")
    print("  3. Test with detector: python main.py --mode demo --capture scrcpy")