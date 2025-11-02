"""
Direct scrcpy stream capture (no window required)
Lower latency but more complex implementation
"""

import subprocess
import threading
import queue
import numpy as np
import cv2
import av
from .base_capture import BaseCapture


class ScrcpyCapture(BaseCapture):
    """Capture directly from scrcpy video stream"""
    
    def __init__(self, device="127.0.0.1:5555", target_fps=60, max_size=1280):
        super().__init__(target_fps)
        self.device = device
        self.max_size = max_size
        self.process = None
        self.frame_queue = queue.Queue(maxsize=2)
        self.running = False
        self.capture_thread = None
        
    def start(self):
        """Start scrcpy process and capture thread"""
        # Start scrcpy with video output to stdout
        scrcpy_cmd = [
            'scrcpy',
            '--serial', self.device,
            '--max-fps', str(self.target_fps),
            '--max-size', str(self.max_size),
            '--video-codec', 'h264',
            '--no-audio',
            '--no-window',  # Don't show GUI window
            '--video-bit-rate', '8M',
            '--encoder', 'video/avc',
            '--record', '-'  # Output to stdout
        ]
        
        print(f"Starting scrcpy stream capture...")
        print(f"Command: {' '.join(scrcpy_cmd)}")
        
        try:
            self.process = subprocess.Popen(
                scrcpy_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=10**8
            )
            
            # Start capture thread
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            print("Scrcpy capture started successfully")
            
        except FileNotFoundError:
            raise RuntimeError("scrcpy not found. Install with: brew install scrcpy")
        except Exception as e:
            raise RuntimeError(f"Failed to start scrcpy: {e}")
    
    def stop(self):
        """Stop capture and cleanup"""
        print("Stopping scrcpy capture...")
        self.running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
        
        print("Scrcpy capture stopped")
    
    def _capture_loop(self):
        """Background thread that continuously reads video stream"""
        try:
            # Open video stream with PyAV
            container = av.open(self.process.stdout, format='h264')
            
            for frame in container.decode(video=0):
                if not self.running:
                    break
                
                # Convert frame to numpy array
                img = frame.to_ndarray(format='bgr24')
                
                # Add to queue (drop old frames if full)
                try:
                    self.frame_queue.put_nowait(img)
                except queue.Full:
                    # Drop old frame
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(img)
                    except queue.Empty:
                        pass
                        
        except Exception as e:
            print(f"Capture thread error: {e}")
            self.running = False
    
    def capture_frame(self) -> np.ndarray:
        """
        Get latest frame from queue
        Returns: BGR numpy array
        """
        if not self.running:
            raise RuntimeError("Capture not started. Call start() first.")
        
        try:
            # Get latest frame (block for up to 1 second)
            frame = self.frame_queue.get(timeout=1.0)
            return frame
        except queue.Empty:
            raise RuntimeError("No frames available. Check if scrcpy is running.")
    
    def is_alive(self) -> bool:
        """Check if capture is still running"""
        return self.running and (self.process is not None) and (self.process.poll() is None)