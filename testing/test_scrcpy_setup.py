"""
Comprehensive testing script for scrcpy setup
Tests connection, capture, control, and integration
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
import numpy as np
import subprocess
from capture.scrcpy_capture import ScrcpyCapture
from control.adb_controller import ADBController
import config


class Colors:
    """Terminal colors for better output"""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}\n")


def print_success(text):
    print(f"{Colors.OKGREEN}✅ {text}{Colors.ENDC}")


def print_warning(text):
    print(f"{Colors.WARNING}⚠️  {text}{Colors.ENDC}")


def print_error(text):
    print(f"{Colors.FAIL}❌ {text}{Colors.ENDC}")


def print_info(text):
    print(f"{Colors.OKCYAN}ℹ️  {text}{Colors.ENDC}")


def test_prerequisites():
    """Test if all prerequisites are installed"""
    print_header("STEP 1: Testing Prerequisites")
    
    all_ok = True
    
    # Test ADB
    print("Checking ADB installation...")
    try:
        result = subprocess.run(['adb', 'version'], capture_output=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.decode().split('\n')[0]
            print_success(f"ADB found: {version}")
        else:
            print_error("ADB found but returned error")
            all_ok = False
    except FileNotFoundError:
        print_error("ADB not found!")
        print_info("Install with: brew install android-platform-tools (macOS)")
        all_ok = False
    except Exception as e:
        print_error(f"Error checking ADB: {e}")
        all_ok = False
    
    # Test scrcpy
    print("\nChecking scrcpy installation...")
    try:
        result = subprocess.run(['scrcpy', '--version'], capture_output=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.decode().strip()
            print_success(f"scrcpy found: {version}")
        else:
            print_error("scrcpy found but returned error")
            all_ok = False
    except FileNotFoundError:
        print_error("scrcpy not found!")
        print_info("Install with: brew install scrcpy (macOS)")
        all_ok = False
    except Exception as e:
        print_error(f"Error checking scrcpy: {e}")
        all_ok = False
    
    # Test Python packages
    print("\nChecking Python packages...")
    required_packages = {
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'av': 'av'
    }
    
    for module, package in required_packages.items():
        try:
            __import__(module)
            print_success(f"{package} installed")
        except ImportError:
            print_error(f"{package} not found!")
            print_info(f"Install with: pip install {package}")
            all_ok = False
    
    return all_ok


def test_device_connection():
    """Test ADB connection to BlueStacks"""
    print_header("STEP 2: Testing Device Connection")
    
    print(f"Attempting to connect to {config.ADB_DEVICE}...")
    
    try:
        # Try to connect
        result = subprocess.run(
            ['adb', 'connect', config.ADB_DEVICE],
            capture_output=True,
            text=True,
            timeout=10
        )
        print(result.stdout)
        
        # Check if connected
        time.sleep(1)
        result = subprocess.run(
            ['adb', 'devices'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if config.ADB_DEVICE in result.stdout:
            print_success(f"Connected to {config.ADB_DEVICE}")
            
            # Get device info
            result = subprocess.run(
                ['adb', '-s', config.ADB_DEVICE, 'shell', 'getprop', 'ro.product.model'],
                capture_output=True,
                text=True,
                timeout=5
            )
            device_model = result.stdout.strip()
            print_info(f"Device model: {device_model}")
            
            # Get screen resolution
            result = subprocess.run(
                ['adb', '-s', config.ADB_DEVICE, 'shell', 'wm', 'size'],
                capture_output=True,
                text=True,
                timeout=5
            )
            print_info(f"Screen info: {result.stdout.strip()}")
            
            return True
        else:
            print_error(f"Device {config.ADB_DEVICE} not found in connected devices")
            print_info("Make sure BlueStacks is running with ADB enabled")
            print_info("In BlueStacks: Settings > Advanced > Enable Android Debug Bridge")
            return False
            
    except Exception as e:
        print_error(f"Connection failed: {e}")
        return False


def test_scrcpy_capture():
    """Test scrcpy screen capture"""
    print_header("STEP 3: Testing Scrcpy Capture")
    
    print("Initializing scrcpy capture...")
    print_info(f"This will capture at {config.CAPTURE_FPS} FPS, {config.SCRCPY_MAX_SIZE}px max size")
    
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=config.CAPTURE_FPS,
        max_size=config.SCRCPY_MAX_SIZE,
        bit_rate=config.SCRCPY_BIT_RATE,
        codec=config.SCRCPY_CODEC
    )
    
    try:
        capture.start()
        
        print_success("Scrcpy started successfully!")
        print_info("Capturing frames for 5 seconds...")
        print_info("Press 'q' to quit early, 's' to save screenshot")
        
        frame_times = []
        frame_count = 0
        start_time = time.time()
        
        while time.time() - start_time < 5:
            frame_start = time.time()
            
            try:
                frame = capture.capture_frame()
                frame_time = (time.time() - frame_start) * 1000
                frame_times.append(frame_time)
                frame_count += 1
                
                # Display info
                fps = capture.get_fps()
                info_frame = frame.copy()
                
                cv2.putText(info_frame, f"FPS: {fps:.1f}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Frame: {frame_count}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Latency: {frame_time:.1f}ms", (10, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Resolution: {frame.shape[1]}x{frame.shape[0]}", 
                           (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                
                cv2.imshow("Scrcpy Capture Test", info_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print_info("Quit by user")
                    break
                elif key == ord('s'):
                    filename = f"scrcpy_screenshot_{int(time.time())}.png"
                    cv2.imwrite(filename, frame)
                    print_success(f"Screenshot saved: {filename}")
                
            except Exception as e:
                print_error(f"Error capturing frame: {e}")
                break
        
        # Statistics
        cv2.destroyAllWindows()
        
        if frame_times:
            avg_time = np.mean(frame_times)
            min_time = np.min(frame_times)
            max_time = np.max(frame_times)
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            print("\n" + "-"*70)
            print(f"{'Capture Statistics':^70}")
            print("-"*70)
            print(f"Frames captured: {frame_count}")
            print(f"Average frame time: {avg_time:.2f}ms")
            print(f"Min frame time: {min_time:.2f}ms")
            print(f"Max frame time: {max_time:.2f}ms")
            print(f"Average FPS: {avg_fps:.1f}")
            print(f"Target FPS: {config.CAPTURE_FPS}")
            print("-"*70)
            
            # Stream info
            stream_info = capture.get_stream_info()
            print(f"\nStream Info:")
            print(f"  Total frames received: {stream_info['total_frames']}")
            print(f"  Errors: {stream_info['error_count']}")
            print(f"  Queue size: {stream_info['queue_size']}")
            
            # Evaluation
            if avg_fps >= config.CAPTURE_FPS * 0.9:  # Within 10% of target
                print_success(f"Excellent! Achieving {avg_fps:.1f} FPS (target: {config.CAPTURE_FPS})")
                return True
            elif avg_fps >= 30:
                print_warning(f"Good, but below target: {avg_fps:.1f} FPS (target: {config.CAPTURE_FPS})")
                print_info("Consider lowering SCRCPY_MAX_SIZE or CAPTURE_FPS in config.py")
                return True
            else:
                print_error(f"Too slow: {avg_fps:.1f} FPS")
                print_info("Try: Reduce SCRCPY_MAX_SIZE to 720 or 960 in config.py")
                return False
        else:
            print_error("No frames captured!")
            return False
            
    except Exception as e:
        print_error(f"Capture test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def test_control_basic():
    """Test basic ADB control"""
    print_header("STEP 4: Testing ADB Control")
    
    print("Initializing ADB controller...")
    controller = ADBController(config.ADB_DEVICE)
    
    print_info("This will tap the center of the screen in 3 seconds")
    print_info("Watch your BlueStacks window!")
    
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
    
    try:
        x = controller.screen_width // 2
        y = controller.screen_height // 2
        print(f"Tapping at ({x}, {y})")
        controller.tap(x, y)
        time.sleep(0.5)
        
        print_success("Tap sent successfully!")
        response = input("Did you see the tap? (y/n): ").strip().lower()
        
        if response == 'y':
            print_success("Control test passed!")
            return True
        else:
            print_error("Control test failed - tap not visible")
            print_info("Check if BlueStacks has touch input enabled")
            return False
            
    except Exception as e:
        print_error(f"Control test failed: {e}")
        return False


def test_integrated_capture_control():
    """Test capture + control integration"""
    print_header("STEP 5: Testing Integrated Capture + Control")
    
    print("This will display the game screen with grid overlay")
    print("Use number keys 1-4 to place cards at center")
    print("Press 'q' to quit")
    
    input("\nMake sure Clash Royale is open. Press Enter to continue...")
    
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=30,
        max_size=config.SCRCPY_MAX_SIZE
    )
    controller = ADBController(config.ADB_DEVICE)
    
    try:
        capture.start()
        
        print_success("Integration test running...")
        print_info("Controls:")
        print_info("  1-4: Place card at center")
        print_info("  g: Toggle grid overlay")
        print_info("  q: Quit")
        
        show_grid = True
        frame_count = 0
        
        while True:
            try:
                frame = capture.capture_frame()
                fps = capture.get_fps()
                frame_count += 1
                
                vis_frame = frame.copy()
                h, w = vis_frame.shape[:2]
                
                # Draw grid
                if show_grid:
                    # Arena region
                    arena_top = int(h * config.ARENA_REGION[1])
                    arena_bottom = int(h * config.ARENA_REGION[3])
                    
                    # Vertical lines
                    for col in range(config.GRID_COLS + 1):
                        x = int(w * col / config.GRID_COLS)
                        cv2.line(vis_frame, (x, arena_top), (x, arena_bottom), 
                                (0, 255, 255), 2)
                    
                    # Horizontal lines
                    arena_height = arena_bottom - arena_top
                    for row in range(config.GRID_ROWS + 1):
                        y = arena_top + int(arena_height * row / config.GRID_ROWS)
                        cv2.line(vis_frame, (0, y), (w, y), (0, 255, 255), 2)
                    
                    # Mark center
                    center_x = w // 2
                    center_y = (arena_top + arena_bottom) // 2
                    cv2.circle(vis_frame, (center_x, center_y), 20, (0, 0, 255), -1)
                    cv2.putText(vis_frame, "CENTER", (center_x - 50, center_y - 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Info overlay
                cv2.putText(vis_frame, f"FPS: {fps:.1f}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(vis_frame, f"Frame: {frame_count}", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(vis_frame, "Press 1-4 to place card", (10, h - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                cv2.imshow("Integration Test", vis_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('g'):
                    show_grid = not show_grid
                    print_info(f"Grid: {'ON' if show_grid else 'OFF'}")
                elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                    card_idx = int(chr(key)) - 1
                    print_info(f"Placing card {card_idx + 1} at center...")
                    controller.place_card_at_grid(
                        card_idx, 
                        config.GRID_ROWS // 2,  # Middle row
                        config.GRID_COLS // 2,  # Middle column
                        config.GRID_ROWS,
                        config.GRID_COLS
                    )
                    print_success("Card placement command sent!")
                
            except Exception as e:
                print_error(f"Error in integration loop: {e}")
                break
        
        print_success("Integration test completed!")
        return True
        
    except Exception as e:
        print_error(f"Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def run_full_test_suite():
    """Run all tests in sequence"""
    print_header("CLASH ROYALE BOT - SCRCPY SETUP TEST SUITE")
    
    results = {}
    
    # Test 1: Prerequisites
    results['prerequisites'] = test_prerequisites()
    if not results['prerequisites']:
        print_error("\nPrerequisites not met. Please install missing components.")
        return False
    
    # Test 2: Device Connection
    results['connection'] = test_device_connection()
    if not results['connection']:
        print_error("\nDevice connection failed. Cannot proceed.")
        return False
    
    # Test 3: Scrcpy Capture
    results['capture'] = test_scrcpy_capture()
    if not results['capture']:
        print_error("\nCapture test failed. Check scrcpy configuration.")
        return False
    
    # Test 4: Basic Control
    results['control'] = test_control_basic()
    
    # Test 5: Integration
    if all([results['prerequisites'], results['connection'], 
            results['capture'], results['control']]):
        print_info("\nAll basic tests passed! Running integration test...")
        results['integration'] = test_integrated_capture_control()
    
    # Summary
    print_header("TEST SUMMARY")
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name.upper():20s} {status}")
    
    print()
    
    if all(results.values()):
        print_success("🎉 ALL TESTS PASSED! Your setup is ready!")
        print_info("\nNext steps:")
        print_info("  1. Run: python main.py --mode demo --capture scrcpy")
        print_info("  2. Test vision detection: python testing/test_detector.py --mode realtime")
        print_info("  3. Start training your AI!")
        return True
    else:
        print_error("Some tests failed. Please fix the issues above.")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test scrcpy setup")
    parser.add_argument('--test', 
                       choices=['all', 'prereq', 'connection', 'capture', 
                               'control', 'integration'],
                       default='all',
                       help='Which test to run')
    
    args = parser.parse_args()
    
    try:
        if args.test == 'all':
            success = run_full_test_suite()
        elif args.test == 'prereq':
            success = test_prerequisites()
        elif args.test == 'connection':
            success = test_device_connection()
        elif args.test == 'capture':
            success = test_scrcpy_capture()
        elif args.test == 'control':
            success = test_control_basic()
        elif args.test == 'integration':
            success = test_integrated_capture_control()
        
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print_info("\n\nTest interrupted by user")
        sys.exit(130)
    except Exception as e:
        print_error(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)