#!/usr/bin/env python3
"""Ultra-simple test - will show all errors"""

print("Starting test...")

try:
    print("1. Importing capture...")
    from capture.scrcpy_capture import ScrcpyCapture
    print("   ✅ ScrcpyCapture imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("2. Importing detector...")
    from vision.fast_detector import FastDetector
    print("   ✅ FastDetector imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("3. Importing config...")
    import config
    print("   ✅ Config imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*70)
print("All imports successful! Starting test...")
print("="*70)

import cv2
import time

capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
detector = FastDetector()

try:
    print("\nStarting capture...")
    capture.start()
    time.sleep(3)
    
    print("Capturing frames... Press Ctrl+C to stop")
    
    frame_count = 0
    while frame_count < 100:
        frame = capture.capture_frame()
        state = detector.extract_game_state(frame)
        
        vis_frame = detector.visualize_detection(frame, state)
        cv2.imshow("Test", vis_frame)
        
        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: Elixir={state['elixir']}, Cards={state['cards']}")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    print("\n✅ Test completed successfully!")
    
except KeyboardInterrupt:
    print("\n\nStopped by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    capture.stop()
    cv2.destroyAllWindows()
