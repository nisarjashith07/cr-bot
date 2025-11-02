"""
Simple and reliable screen capture using ADB screencap
This ALWAYS works if ADB is connected - no window detection needed!

While slower than scrcpy streaming (~10-20 FPS), it's perfect for:
- Initial testing and development
- When scrcpy window capture fails
- Guaranteed to work on any system
"""

import subprocess
import numpy as np
import cv2
import time
from capture.base_capture import BaseCapture


class ADBScreenCapture(BaseCapture):
    """
    Capture screenshots directly via ADB
    Simple, reliable, works everywhere
    """
    
    def __init__(self, device="127.0.0.1:5555", target_fps=10):
        super().__init__(target_fps)
        self.device = device
        self.running = False
        self.frame_count = 0
        
        # Keep target_fps reasonable (ADB screencap is slower)
        if target_fps > 20:
            print(f"⚠️  Warning: ADB screencap limited to ~20 FPS")
            print(f"   Requested {target_fps} FPS, using 15 FPS instead")
            self.target_fps = 15
    
    def start(self):
        """Initialize ADB capture"""
        if not self._verify_device():
            raise RuntimeError(f"Device {self.device} not connected")
        
        print(f"Starting ADB screen capture...")
        print(f"Device: {self.device}")
        print(f"Target FPS: {self.target_fps}")
        print(f"Method: adb screencap (simple & reliable)")
        
        # Test capture
        try:
            test_frame = self._capture_single_frame()
            h, w = test_frame.shape[:2]
            print(f"✅ Test capture successful: {w}x{h}")
            self.running = True
        except Exception as e:
            raise RuntimeError(f"Test capture failed: {e}")
    
    def stop(self):
        """Stop capture"""
        self.running = False
        print(f"ADB capture stopped. Captured {self.frame_count} frames")
    
    def capture_frame(self) -> np.ndarray:
        """
        Capture a single frame via ADB
        
        Returns: BGR numpy array (H, W, 3)
        """
        if not self.running:
            raise RuntimeError("Capture not started. Call start() first.")
        
        frame = self._capture_single_frame()
        self.frame_count += 1
        return frame
    
    def _capture_single_frame(self) -> np.ndarray:
        """
        Capture screenshot using adb screencap
        
        This method:
        1. Takes screenshot on device
        2. Transfers via ADB
        3. Decodes to numpy array
        
        Speed: ~50-100ms per frame (10-20 FPS max)
        """
        try:
            # Method 1: Direct PNG capture (slower but more reliable)
            cmd = ['adb', '-s', self.device, 'exec-out', 'screencap', '-p']
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=1.0
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"screencap failed: {result.stderr.decode()}")
            
            # Decode PNG
            img_array = np.frombuffer(result.stdout, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if frame is None:
                raise RuntimeError("Failed to decode frame")
            
            return frame
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("ADB screencap timeout")
        except Exception as e:
            raise RuntimeError(f"Capture failed: {e}")
    
    def _verify_device(self) -> bool:
        """Verify ADB connection"""
        try:
            result = subprocess.run(
                ['adb', 'devices'],
                capture_output=True,
                text=True,
                timeout=5
            )
            return self.device in result.stdout
        except:
            return False
    
    def is_alive(self) -> bool:
        """Check if capture is running"""
        return self.running
    
    def get_stream_info(self) -> dict:
        """Get capture information"""
        return {
            'device': self.device,
            'target_fps': self.target_fps,
            'is_alive': self.is_alive(),
            'total_frames': self.frame_count,
            'method': 'ADB screencap'
        }


class FastADBCapture(BaseCapture):
    """
    Faster ADB capture using raw framebuffer
    Can achieve 20-30 FPS
    """
    
    def __init__(self, device="127.0.0.1:5555", target_fps=20):
        super().__init__(target_fps)
        self.device = device
        self.running = False
        self.frame_count = 0
        self.width = 0
        self.height = 0
        
    def start(self):
        """Initialize capture and detect screen size"""
        if not self._verify_device():
            raise RuntimeError(f"Device {self.device} not connected")
        
        print("Starting fast ADB capture...")
        
        # Get screen resolution
        self._detect_screen_size()
        
        # Test capture
        test_frame = self._capture_raw_frame()
        print(f"✅ Fast capture initialized: {self.width}x{self.height}")
        self.running = True
    
    def _detect_screen_size(self):
        """Detect device screen resolution"""
        cmd = ['adb', '-s', self.device, 'shell', 'wm', 'size']
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        # Parse: "Physical size: 1280x720"
        for line in result.stdout.split('\n'):
            if 'Physical size:' in line:
                size_str = line.split(':')[1].strip()
                w, h = map(int, size_str.split('x'))
                self.width = w
                self.height = h
                return
        
        # Default fallback
        self.width = 1280
        self.height = 720
    
    def capture_frame(self) -> np.ndarray:
        """Capture frame using raw method"""
        if not self.running:
            raise RuntimeError("Capture not started")
        
        frame = self._capture_raw_frame()
        self.frame_count += 1
        return frame
    
    def _capture_raw_frame(self) -> np.ndarray:
        """
        Capture using raw framebuffer (faster than PNG)
        
        Speed: ~30-50ms per frame (20-30 FPS)
        """
        try:
            # Use exec-out for binary output
            cmd = ['adb', '-s', self.device, 'exec-out', 'screencap']
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=0.5
            )
            
            if result.returncode != 0:
                raise RuntimeError("screencap failed")
            
            # Parse raw framebuffer data
            # Format: 4 byte header (width, height, format), then pixel data
            data = result.stdout
            
            if len(data) < 12:
                raise RuntimeError("Invalid data")
            
            # Skip header (12 bytes)
            raw_data = data[12:]
            
            # Convert to numpy array (RGBA format)
            pixels = np.frombuffer(raw_data, dtype=np.uint8)
            
            # Reshape to image
            expected_size = self.width * self.height * 4
            if len(pixels) < expected_size:
                # Fallback to PNG method
                return self._capture_png_fallback()
            
            frame = pixels[:expected_size].reshape((self.height, self.width, 4))
            
            # Convert RGBA to BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            
            return frame
            
        except Exception as e:
            # Fallback to PNG method
            return self._capture_png_fallback()
    
    def _capture_png_fallback(self) -> np.ndarray:
        """Fallback to PNG capture"""
        cmd = ['adb', '-s', self.device, 'exec-out', 'screencap', '-p']
        result = subprocess.run(cmd, capture_output=True, timeout=1.0)
        
        img_array = np.frombuffer(result.stdout, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise RuntimeError("PNG fallback failed")
        
        return frame
    
    def stop(self):
        """Stop capture"""
        self.running = False
        print(f"Fast ADB capture stopped. {self.frame_count} frames")
    
    def _verify_device(self) -> bool:
        try:
            result = subprocess.run(['adb', 'devices'], capture_output=True, text=True)
            return self.device in result.stdout
        except:
            return False
    
    def is_alive(self) -> bool:
        return self.running


# Quick test script
if __name__ == "__main__":
    print("Testing ADB Screen Capture...")
    
    capture = ADBScreenCapture()
    
    try:
        capture.start()
        
        print("\nCapturing frames... Press 'q' to quit")
        
        for i in range(100):
            start = time.time()
            frame = capture.capture_frame()
            capture_time = (time.time() - start) * 1000
            
            # Display
            cv2.putText(frame, f"Frame: {i}", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Time: {capture_time:.1f}ms", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("ADB Capture Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        
    finally:
        capture.stop()