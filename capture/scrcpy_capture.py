"""
Scrcpy capture using window mode + OpenCV
Compatible with scrcpy 3.3
"""

import subprocess
import threading
import queue
import numpy as np
import cv2
import time
import sys
import mss

try:
    from capture.base_capture import BaseCapture
except ImportError:
    from base_capture import BaseCapture


class ScrcpyCapture(BaseCapture):
    """Capture from scrcpy using window capture"""
    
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
        if not self._verify_device():
            raise RuntimeError(f"Device {self.device} not connected. Run: adb connect {self.device}")
        
        print(f"Starting scrcpy capture...")
        print(f"Device: {self.device}")
        print(f"Resolution: max {self.max_size}px")
        print(f"FPS: {self.target_fps}")
        
        # FIXED: Compatible command for scrcpy 3.3
        scrcpy_cmd = [
            'scrcpy',
            '--serial', self.device,
            '--max-fps', str(self.target_fps),
            '--max-size', str(self.max_size),
            '--no-audio',
            '--always-on-top',
            '--window-title', 'ClashRoyaleBot',
            '--stay-awake'
        ]
        
        try:
            print("Launching scrcpy window...")
            self.process = subprocess.Popen(
                scrcpy_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            print("Waiting for scrcpy window (5 seconds)...")
            time.sleep(5)
            
            print("\n" + "="*70)
            print("WINDOW POSITIONING")
            print("="*70)
            print("You should see a scrcpy window with your BlueStacks screen.")
            print("Move it to the TOP-LEFT corner of your screen.")
            print("="*70)
            input("\nPress Enter when window is positioned...")
            
            # Use default position (top-left)
            self.window_region = {
                'left': 0,
                'top': 100,  # Account for macOS menu bar
                'width': 640,
                'height': 1138
            }
            print(f"Using region: {self.window_region}")
            
            # Initialize screen capture
            self.sct = mss.mss()
            
            # Start capture thread
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            # Wait for first frame
            print("Waiting for first frame...")
            start_wait = time.time()
            while self.frame_queue.empty() and time.time() - start_wait < 10:
                time.sleep(0.1)
                if self.process.poll() is not None:
                    raise RuntimeError("Scrcpy process died")
            
            if self.frame_queue.empty():
                raise RuntimeError("No frames received after 10 seconds")
            
            print("✅ Scrcpy capture started successfully")
            
        except FileNotFoundError:
            raise RuntimeError("scrcpy not found. Install with: brew install scrcpy")
        except Exception as e:
            self.stop()
            raise RuntimeError(f"Failed to start scrcpy: {e}")
    
    def stop(self):
        """Stop capture and cleanup"""
        print("Stopping scrcpy capture...")
        self.running = False
        
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2)
        
        if self.sct:
            try:
                self.sct.close()
            except:
                pass
            self.sct = None
        
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            except:
                pass
            finally:
                self.process = None
        
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        
        if self.total_frames > 0:
            print(f"Total frames captured: {self.total_frames}")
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
        except:
            return False
    
    def _capture_loop(self):
        """Background thread that continuously captures frames"""
        try:
            while self.running:
                try:
                    img = self.sct.grab(self.window_region)
                    frame = np.array(img)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    
                    self.total_frames += 1
                    self.last_frame = frame
                    
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait(frame)
                        except queue.Empty:
                            pass
                    
                    time.sleep(1.0 / self.target_fps)
                    
                except Exception as e:
                    self.error_count += 1
                    if self.error_count % 100 == 0:
                        print(f"Capture error: {e}")
                    time.sleep(0.01)
                    
        except Exception as e:
            print(f"Capture loop error: {e}")
    
    def capture_frame(self) -> np.ndarray:
        """Get latest frame from queue"""
        if not self.running:
            raise RuntimeError("Capture not started")
        
        try:
            frame = self.frame_queue.get(timeout=0.5)
            return frame
        except queue.Empty:
            if self.last_frame is not None:
                return self.last_frame.copy()
            raise RuntimeError("No frames available")
    
    def is_alive(self) -> bool:
        """Check if capture is still running"""
        return self.running and self.process and self.process.poll() is None
    
    def get_stream_info(self) -> dict:
        """Get information about the stream"""
        return {
            'device': self.device,
            'target_fps': self.target_fps,
            'max_size': self.max_size,
            'is_alive': self.is_alive(),
            'total_frames': self.total_frames,
            'error_count': self.error_count,
            'queue_size': self.frame_queue.qsize(),
            'window_region': self.window_region
        }
    
    def get_fps(self) -> float:
        """Calculate current FPS"""
        return super().get_fps()