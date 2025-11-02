"""
MSS-based screen capture (captures scrcpy window)
Fast and simple - recommended for initial development
"""

import mss
import numpy as np
import cv2
from .base_capture import BaseCapture


class MSSCapture(BaseCapture):
    """Capture screen using MSS library"""
    
    def __init__(self, monitor_region, target_fps=60):
        super().__init__(target_fps)
        self.monitor_region = monitor_region
        self.sct = None
        
    def start(self):
        """Initialize MSS"""
        self.sct = mss.mss()
        print(f"MSS Capture started: {self.monitor_region}")
        print(f"Target FPS: {self.target_fps}")
        
    def stop(self):
        """Cleanup MSS"""
        if self.sct:
            self.sct.close()
            self.sct = None
        print("MSS Capture stopped")
        
    def capture_frame(self) -> np.ndarray:
        """
        Capture frame from screen region
        Returns: BGR numpy array
        """
        if not self.sct:
            raise RuntimeError("Capture not started. Call start() first.")
        
        # Capture screen region
        img = self.sct.grab(self.monitor_region)
        
        # Convert to numpy array (BGRA format)
        frame = np.array(img)
        
        # Convert BGRA to BGR (remove alpha channel)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        return frame
    
    def auto_detect_window(self, window_title="scrcpy"):
        """
        Attempt to auto-detect scrcpy window position
        Note: This is platform-specific and may not work on all systems
        """
        # TODO: Implement window detection using pyautogui or AppKit on macOS
        print("Auto-detection not implemented. Please manually set monitor region in config.py")
        print("Run tests/test_capture.py to help find the correct coordinates")
        
    def calibrate(self):
        """
        Interactive calibration to find scrcpy window
        Shows captured region and allows adjustment
        """
        print("\nCalibration Mode")
        print("Position your scrcpy window and press Enter...")
        input()
        
        while True:
            frame = self.capture_frame()
            
            # Display captured region
            cv2.putText(frame, "Is this correct? (y/n)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Calibration", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('y'):
                print("Calibration successful!")
                cv2.destroyAllWindows()
                break
            elif key == ord('n'):
                print("\nAdjust MSS_MONITOR values in config.py:")
                print(f"Current: {self.monitor_region}")
                cv2.destroyAllWindows()
                break