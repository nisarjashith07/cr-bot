"""
Simple ADB screenshot capture
Uses 'adb screencap' to grab frames directly from device
Slower than scrcpy but ALWAYS works and shows actual game
"""

import subprocess
import numpy as np
import cv2
import time
from .base_capture import BaseCapture


class ADBScreenCapture(BaseCapture):
    """Capture screenshots directly from Android via ADB"""
    
    def __init__(self, device="127.0.0.1:5555", target_fps=10):
        """
        Args:
            device: ADB device address
            target_fps: Target FPS (max ~10-15 for ADB screencap)
        """
        super().__init__(target_fps)
        self.device = device
        self.running = False
        
        # Note: ADB screencap is slow (~100-200ms per frame)
        # So we limit to 10 FPS max
        if target_fps > 15:
            print(f"⚠️  Warning: ADB screencap is slow. Limiting to 10 FPS (you requested {target_fps})")
            self.target_fps = 10
            self.frame_time = 1.0 / 10
    
    def start(self):
        """Initialize ADB connection"""
        # Verify device
        try:
            result = subprocess.run(
                ['adb', 'devices'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if self.device not in result.stdout:
                raise RuntimeError(f"Device {self.device} not connected")
            
            print(f"✅ ADB connected to {self.device}")
            print(f"📸 Using ADB screencap (10 FPS max)")
            print(f"💡 This is SLOW but shows actual game screen")
            
            self.running = True
            
        except Exception as e:
            raise RuntimeError(f"ADB connection failed: {e}")
    
    def stop(self):
        """Cleanup"""
        self.running = False
        print("ADB capture stopped")
    
    def capture_frame(self) -> np.ndarray:
        """
        Capture frame using 'adb screencap'
        
        Returns: BGR numpy array
        """
        if not self.running:
            raise RuntimeError("Capture not started")
        
        try:
            # Capture screenshot via ADB
            # This outputs PNG data to stdout
            result = subprocess.run(
                ['adb', '-s', self.device, 'exec-out', 'screencap', '-p'],
                capture_output=True,
                timeout=1.0
            )
            
            if result.returncode != 0:
                raise RuntimeError("screencap command failed")
            
            if len(result.stdout) < 1000:
                raise RuntimeError("Got invalid screenshot data")
            
            # Decode PNG
            nparr = np.frombuffer(result.stdout, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise RuntimeError("Failed to decode screenshot")
            
            return img
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("Screenshot capture timeout")
        except Exception as e:
            raise RuntimeError(f"Capture error: {e}")
    
    def is_alive(self) -> bool:
        """Check if capture is running"""
        return self.running


# Test function
def test_adb_capture():
    """Test ADB screenshot capture"""
    print("\n" + "="*60)
    print("ADB Screenshot Capture Test")
    print("="*60)
    print("\nThis captures DIRECTLY from your Android device")
    print("Shows actual game screen (not desktop wallpaper!)")
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. ADB connected: adb connect 127.0.0.1:5555")
    print("  3. Clash Royale is open")
    
    input("\nPress Enter to start...")
    
    capture = ADBScreenCapture(device="127.0.0.1:5555", target_fps=10)
    
    try:
        capture.start()
        
        print("\n📸 Capturing frames... (Press 'q' to quit)")
        print("⚠️  Note: This is slow (~10 FPS) but shows REAL game")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            try:
                # Capture frame
                frame_start = time.time()
                frame = capture.capture_frame()
                capture_time = (time.time() - frame_start) * 1000
                
                # Display
                info_frame = frame.copy()
                h, w = info_frame.shape[:2]
                
                fps = capture.get_fps()
                
                # Add info
                cv2.putText(info_frame, f"FPS: {fps:.1f}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Frame: {frame_count}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Capture: {capture_time:.0f}ms", (10, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(info_frame, f"Resolution: {w}x{h}", (10, 190),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                
                # Source indicator
                cv2.putText(info_frame, "Source: ADB SCREENCAP", (10, h - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
                
                cv2.imshow("ADB Capture - YOUR ACTUAL GAME!", info_frame)
                
                frame_count += 1
                
                # Stats every 10 frames
                if frame_count % 10 == 0:
                    elapsed = time.time() - start_time
                    actual_fps = frame_count / elapsed
                    print(f"Captured {frame_count} frames, FPS: {actual_fps:.1f}, Latency: {capture_time:.0f}ms")
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = f"adb_screenshot_{int(time.time())}.png"
                    cv2.imwrite(filename, frame)
                    print(f"💾 Saved: {filename}")
                
            except Exception as e:
                print(f"❌ Frame error: {e}")
                break
        
        print(f"\n✅ Captured {frame_count} frames")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_adb_capture()