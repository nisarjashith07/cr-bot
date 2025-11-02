"""
Scrcpy capture using window mode + OpenCV
Simple and reliable approach for scrcpy 3.x
FIXED: Command-line arguments compatible with scrcpy 3.3
"""

import subprocess
import threading
import queue
import numpy as np
import cv2
import time
import sys
import mss
from capture.base_capture import BaseCapture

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
        
        # Build scrcpy command - FIXED for scrcpy 3.3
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
            # Start scrcpy process
            print("Launching scrcpy window...")
            self.process = subprocess.Popen(
                scrcpy_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            # Wait for window to appear
            print("Waiting for scrcpy window (5 seconds)...")
            time.sleep(5)
            
            # Auto-detect window position
            print("Auto-detecting window...")
            if not self._auto_detect_window():
                print("⚠️  Auto-detection failed")
                print("\n" + "="*70)
                print("MANUAL WINDOW POSITIONING")
                print("="*70)
                print("\n1. You should see a scrcpy window with your phone screen")
                print("2. Move it to the TOP-LEFT corner of your screen")
                print("3. Press Enter when positioned")
                print("\nIf you don't see the window, scrcpy failed to start.")
                print("="*70)
                input("\nPress Enter when window is positioned (or Ctrl+C to quit)...")
                
                # Use default position
                self.window_region = {
                    'left': 0,
                    'top': 100,
                    'width': self.max_size // 2,  # Scrcpy might scale it
                    'height': int(self.max_size * 16 / 9) // 2
                }
                print(f"Using default region: {self.window_region}")
            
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
        """Try to auto-detect scrcpy window position"""
        try:
            if sys.platform == 'darwin':  # macOS
                # Wait a bit more for window
                time.sleep(2)
                
                # Try different process name variations
                process_names = [
                    'scrcpy',
                    'ClashRoyaleBot',
                    'java'  # scrcpy might run as Java
                ]
                
                for proc_name in process_names:
                    script = f'''
                    tell application "System Events"
                        try
                            set procList to (name of every process)
                            repeat with procName in procList
                                if procName contains "{proc_name}" then
                                    tell process procName
                                        if (count of windows) > 0 then
                                            set windowPosition to position of window 1
                                            set windowSize to size of window 1
                                            return {{item 1 of windowPosition, item 2 of windowPosition, item 1 of windowSize, item 2 of windowSize}}
                                        end if
                                    end tell
                                end if
                            end repeat
                        end try
                        return "fail"
                    end tell
                    '''
                    
                    result = subprocess.run(
                        ['osascript', '-e', script],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    
                    if result.returncode == 0 and 'fail' not in result.stdout:
                        try:
                            values = [int(x.strip()) for x in result.stdout.strip().split(',')]
                            self.window_region = {
                                'left': values[0],
                                'top': values[1],
                                'width': values[2],
                                'height': values[3]
                            }
                            print(f"✅ Window detected: {self.window_region}")
                            return True
                        except:
                            continue
            
            return False
            
        except Exception as e:
            print(f"Auto-detection error: {e}")
            return False
    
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
        """Get latest frame from queue"""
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
        
        # Show what we're capturing
        print("\nShowing current capture region...")
        print("Adjust if needed:")
        
        for i in range(50):  # Show for 5 seconds
            try:
                frame = self.capture_frame()
                
                cv2.putText(frame, "Is this correct? (y/n)", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Region: {self.window_region}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.imshow("Calibration", frame)
                
                key = cv2.waitKey(100) & 0xFF
                if key == ord('y'):
                    print("✅ Calibration successful!")
                    cv2.destroyAllWindows()
                    return True
                elif key == ord('n'):
                    break
            except:
                time.sleep(0.1)
        
        cv2.destroyAllWindows()
        
        # Manual adjustment
        print("\n" + "="*70)
        print("MANUAL CALIBRATION")
        print("="*70)
        print(f"\nCurrent region: {self.window_region}")
        print("\nTo adjust, edit the window_region in capture/scrcpy_capture.py")
        print("Or manually set it:")
        print("  capture.window_region = {'left': X, 'top': Y, 'width': W, 'height': H}")
        
        return False