"""
Scrcpy capture using window mode + OpenCV
Simple and reliable approach for scrcpy 3.x
"""

import subprocess
import threading
import queue
import numpy as np
import cv2
import time
import sys
import mss
from .base_capture import BaseCapture


class ScrcpyCapture(BaseCapture):
    """Capture from scrcpy using window capture (hybrid approach)"""
    
    def __init__(self, device="127.0.0.1:5555", target_fps=60, max_size=1280, 
                 bit_rate=8000000, codec='h264'):
        super().__init__(target_fps)
        self.device = device
        self.max_size = max_size
        self.bit_rate = bit_rate
        self.codec = codec
        self.process = None
        self.frame_queue = queue.Queue(maxsize=3)
        self.running = False
        self.capture_thread = None
        self.last_frame = None
        self.error_count = 0
        self.total_frames = 0
        self.sct = None
        self.window_region = None
        
    def start(self):
        """Start scrcpy process and capture thread"""
        # Verify ADB connection first
        if not self._verify_device():
            raise RuntimeError(f"Device {self.device} not connected. Run: adb connect {self.device}")
        
        print(f"Starting scrcpy capture...")
        print(f"Device: {self.device}")
        print(f"Resolution: max {self.max_size}px")
        print(f"FPS: {self.target_fps}")
        
        # Build scrcpy command - keep it simple
        # scrcpy 3.3+ has different flag syntax
        scrcpy_cmd = [
            'scrcpy',
            '--serial', self.device,
            '--max-fps', str(self.target_fps),
            '--max-size', str(self.max_size),
            '--no-audio',
            '--always-on-top',
            '--window-title', 'ClashRoyaleBot',
            '--stay-awake',  # Prevent device from sleeping
        ]
        
        try:
            # Start scrcpy process
            # IMPORTANT: Don't redirect stdout/stderr - scrcpy needs them!
            print("Launching scrcpy window...")
            self.process = subprocess.Popen(
                scrcpy_cmd,
                stdin=subprocess.DEVNULL
                # Let stdout and stderr go to terminal naturally
            )
            
            # Wait for window to appear (but don't check if alive yet)
            print("Waiting for scrcpy window...")
            time.sleep(2)  # Just enough for window to appear
            
            # Don't check is_alive() here - window needs time to stabilize
            # Instead, start capture immediately and let it handle errors
            
            # Auto-detect window position
            print("Auto-detecting window...")
            if not self._auto_detect_window():
                print("⚠️  Auto-detection failed, using default position")
                # Set default anyway
                self.window_region = {
                    'left': 0,
                    'top': 100,
                    'width': self.max_size,
                    'height': int(self.max_size * 16 / 9)
                }
            
            # Initialize screen capture
            self.sct = mss.mss()
            
            # Start capture thread IMMEDIATELY
            # This keeps the connection active
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            # Wait for first frame with longer timeout
            print("Waiting for first frame...")
            start_wait = time.time()
            while self.frame_queue.empty() and time.time() - start_wait < 10:
                time.sleep(0.1)
                # Check if process died during this time
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "Scrcpy process died while waiting for frames. "
                        "The window appeared but then closed - this might be a "
                        "device screen timeout or interaction issue."
                    )
            
            if self.frame_queue.empty():
                raise RuntimeError("No frames received after 10 seconds")
            
            print("✅ Scrcpy capture started successfully")
            print(f"   Window region: {self.window_region}")
            
        except FileNotFoundError:
            raise RuntimeError(
                "scrcpy not found. Install with:\n"
                "  macOS: brew install scrcpy\n"
                "  Ubuntu: sudo apt install scrcpy"
            )
        except Exception as e:
            self.stop()
            raise RuntimeError(f"Failed to start scrcpy: {e}")
    
    def stop(self):
        """Stop capture and cleanup"""
        print("Stopping scrcpy capture...")
        self.running = False
        
        # Wait for capture thread
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2)
        
        # Close screen capture
        if self.sct:
            try:
                self.sct.close()
            except:
                pass
            self.sct = None
        
        # Terminate scrcpy process
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print("Force killing scrcpy process...")
                self.process.kill()
                self.process.wait()
            except Exception as e:
                print(f"Error stopping process: {e}")
            finally:
                self.process = None
        
        # Clear queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        
        if self.total_frames > 0:
            print(f"Total frames captured: {self.total_frames}")
            print(f"Errors encountered: {self.error_count}")
        print("Scrcpy capture stopped")
    
    def _verify_device(self) -> bool:
        """Verify device is connected via ADB"""
        try:
            result = subprocess.run(
                ['adb', 'devices'],
                capture_output=True,
                text=True,
                timeout=5
            )
            return self.device in result.stdout
        except Exception:
            return False
    
    def _auto_detect_window(self) -> bool:
        """Try to auto-detect scrcpy window position (Windows)"""
        try:
            import pygetwindow as gw
            import ctypes
            
            # Make process DPI aware so pygetwindow returns physical pixels instead of scaled logical pixels!
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except:
                pass
            
            # Give window time to appear
            time.sleep(2)
            
            windows = gw.getWindowsWithTitle('ClashRoyaleBot')
            if not windows:
                for win in gw.getAllWindows():
                    if 'ClashRoyaleBot' in win.title:
                        windows = [win]
                        break
                        
            if windows:
                win = windows[0]
                
                # Standard Windows 10/11 title bar and border offsets
                border_x = 8
                title_y = 31
                border_bottom = 8
                
                self.window_region = {
                    'left': win.left + border_x,
                    'top': win.top + title_y,
                    'width': win.width - (border_x * 2),
                    'height': win.height - title_y - border_bottom
                }
                print(f"[OK] Window detected at: {self.window_region}")
                return True
                
            print("\n[WARNING] Auto-detection failed. 'ClashRoyaleBot' window not found.")
            print("Using default position (top-left).")
            self.window_region = {
                'left': 0,
                'top': 100,
                'width': self.max_size,
                'height': int(self.max_size * 16 / 9)
            }
            return True
            
        except ImportError:
            print("\n[WARNING] pygetwindow not installed. Run: pip install pygetwindow")
            self.window_region = { 'left': 0, 'top': 100, 'width': self.max_size, 'height': int(self.max_size * 16 / 9) }
            return True
        except Exception as e:
            print(f"Auto-detection error: {e}")
            self.window_region = { 'left': 0, 'top': 100, 'width': self.max_size, 'height': int(self.max_size * 16 / 9) }
            return True
    
    def _capture_loop(self):
        """Background thread that continuously captures frames"""
        try:
            print("Starting capture loop...")
            
            while self.running:
                try:
                    # Capture screen region
                    img = self.sct.grab(self.window_region)
                    
                    # Convert to numpy array
                    frame = np.array(img)
                    
                    # Convert BGRA to BGR
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    
                    self.total_frames += 1
                    self.last_frame = frame
                    
                    # Add to queue
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait(frame)
                        except queue.Empty:
                            pass
                    
                    # Control frame rate
                    time.sleep(1.0 / self.target_fps)
                    
                except Exception as e:
                    self.error_count += 1
                    if self.error_count % 100 == 0:
                        print(f"Capture error (total: {self.error_count}): {e}")
                    time.sleep(0.01)
                    
        except Exception as e:
            print(f"Capture loop error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("Capture loop ended")
    
    def capture_frame(self) -> np.ndarray:
        """
        Get latest frame from queue
        Returns: BGR numpy array
        """
        if not self.running:
            raise RuntimeError("Capture not started. Call start() first.")
        
        try:
            frame = self.frame_queue.get(timeout=0.5)
            return frame
        except queue.Empty:
            if self.last_frame is not None:
                return self.last_frame.copy()
            
            if not self.is_alive():
                raise RuntimeError("Scrcpy process has died")
            
            raise RuntimeError("No frames available")
    
    def is_alive(self) -> bool:
        """Check if capture is still running"""
        if not self.running:
            return False
        
        if self.process is None:
            return False
        
        return self.process.poll() is None
    
    def get_stream_info(self) -> dict:
        """Get information about the stream"""
        return {
            'device': self.device,
            'target_fps': self.target_fps,
            'max_size': self.max_size,
            'codec': self.codec,
            'bit_rate': self.bit_rate,
            'is_alive': self.is_alive(),
            'total_frames': self.total_frames,
            'error_count': self.error_count,
            'queue_size': self.frame_queue.qsize(),
            'window_region': self.window_region
        }
    
    def calibrate_window(self):
        """Interactive calibration to find scrcpy window"""
        print("\nWindow Calibration Mode")
        print("Make sure scrcpy window is visible")
        input("Press Enter when ready...")
        
        while True:
            frame = self.capture_frame()
            
            cv2.putText(frame, "Is this correct? (y/n)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Region: {self.window_region}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.imshow("Calibration", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('y'):
                print("✅ Calibration successful!")
                cv2.destroyAllWindows()
                break
            elif key == ord('n'):
                print(f"\n❌ Calibration failed")
                print(f"Current region: {self.window_region}")
                print("You may need to manually adjust the window position")
                cv2.destroyAllWindows()
                break