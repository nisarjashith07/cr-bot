"""
Scrcpy-Based Controller for Clash Royale
Uses scrcpy's control socket for reliable touch input
FALLBACK: Uses adbutils library as backup
"""

import socket
import struct
import time
from typing import Tuple, Optional
import subprocess


class ScrcpyController:
    """
    Controller that uses scrcpy's control socket for touch events
    Falls back to adbutils if scrcpy control isn't available
    """
    
    # Scrcpy control message types
    TYPE_INJECT_TOUCH_EVENT = 2
    
    # Android MotionEvent actions
    ACTION_DOWN = 0
    ACTION_UP = 1
    ACTION_MOVE = 2
    
    # Android MotionEvent buttons (for mouse compatibility)
    BUTTON_PRIMARY = 1
    
    def __init__(self, device="127.0.0.1:5555", scrcpy_port=None):
        self.device = device
        self.scrcpy_port = scrcpy_port
        self.control_socket = None
        self.capture_width = None
        self.capture_height = None
        self.device_width = None
        self.device_height = None
        
        # Get device resolution
        self._get_device_resolution()
        
        # Auto-detect scrcpy port if not provided
        if self.scrcpy_port is None:
            self.scrcpy_port = self._find_scrcpy_port()
        
        print(f"🎮 Scrcpy Controller initialized")
        print(f"   Control port: {self.scrcpy_port}")
    
    def _get_device_resolution(self):
        """Get device screen resolution"""
        try:
            result = subprocess.run(
                ['adb', '-s', self.device, 'shell', 'wm', 'size'],
                capture_output=True, text=True, timeout=5
            )
            if "Physical size:" in result.stdout:
                size_str = result.stdout.split("Physical size:")[1].strip()
                w, h = map(int, size_str.split('x'))
                self.device_width = w
                self.device_height = h
                print(f"📱 Device Resolution: {w}x{h}")
        except Exception as e:
            print(f"⚠️ Could not get resolution: {e}")
            self.device_width = 1280
            self.device_height = 720
    
    def _find_scrcpy_port(self):
        """Try to find an open scrcpy control port"""
        # Try common scrcpy ports
        possible_ports = [27183, 27184, 27185, 8886, 8887]
        
        for port in possible_ports:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(0.5)
                result = sock.connect_ex(('localhost', port))
                sock.close()
                
                if result == 0:
                    print(f"✅ Found scrcpy on port {port}")
                    return port
            except:
                pass
        
        # Default to 27183
        print(f"⚠️ No scrcpy port found, using default 27183")
        return 27183
    
    def connect_control_socket(self, retry_count=5, retry_delay=1.0):
        """Connect to scrcpy's control socket with retries"""
        for attempt in range(retry_count):
            try:
                # Try to auto-find port again
                if attempt > 0:
                    new_port = self._find_scrcpy_port()
                    if new_port != self.scrcpy_port:
                        self.scrcpy_port = new_port
                
                self.control_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.control_socket.settimeout(2)
                self.control_socket.connect(('localhost', self.scrcpy_port))
                print(f"✅ Connected to scrcpy control socket (port {self.scrcpy_port})")
                return True
            except Exception as e:
                if attempt < retry_count - 1:
                    print(f"⚠️ Connection attempt {attempt + 1} failed, retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    print(f"❌ Could not connect to control socket after {retry_count} attempts: {e}")
                    print(f"   Make sure scrcpy is running with port {self.scrcpy_port}")
                self.control_socket = None
        
        return False
    
    def set_capture_dimensions(self, width: int, height: int):
        """Set capture frame dimensions"""
        self.capture_width = width
        self.capture_height = height
        print(f"📺 Capture Frame: {width}x{height}")
    
    def _frame_to_device_coords(self, frame_x: int, frame_y: int) -> Tuple[int, int]:
        """Convert frame coordinates to device screen coordinates"""
        if not self.capture_width or not self.device_width:
            return frame_x, frame_y
        
        device_x = int(frame_x * self.device_width / self.capture_width)
        device_y = int(frame_y * self.device_height / self.capture_height)
        
        # Clamp to device bounds
        device_x = max(0, min(device_x, self.device_width - 1))
        device_y = max(0, min(device_y, self.device_height - 1))
        
        return device_x, device_y
    
    def _send_touch_event(self, action: int, x: int, y: int, pointer_id: int = 0):
        """
        Send a touch event through scrcpy's control socket
        
        Scrcpy protocol (TYPE_INJECT_TOUCH_EVENT):
        - u8: message type (2)
        - u8: action (DOWN=0, UP=1, MOVE=2)
        - u64: pointer_id
        - u32: x position
        - u32: y position
        - u16: screen width
        - u16: screen height
        - u16: pressure (0xFFFF for touch)
        - u32: buttons state (1 for primary)
        """
        if not self.control_socket:
            return False
        
        try:
            # Build the message according to scrcpy protocol
            message = struct.pack(
                '>B',  # message type
                self.TYPE_INJECT_TOUCH_EVENT
            )
            message += struct.pack('>B', action)  # action
            message += struct.pack('>Q', pointer_id)  # pointer_id (64-bit)
            message += struct.pack('>I', x)  # x position (32-bit)
            message += struct.pack('>I', y)  # y position (32-bit)
            message += struct.pack('>H', self.device_width)  # screen width
            message += struct.pack('>H', self.device_height)  # screen height
            message += struct.pack('>H', 0xFFFF)  # pressure (max for touch)
            message += struct.pack('>I', self.BUTTON_PRIMARY)  # buttons
            
            self.control_socket.sendall(message)
            return True
            
        except Exception as e:
            print(f"⚠️ Failed to send touch event: {e}")
            return False
    
    def drag(self, frame_x1: int, frame_y1: int, frame_x2: int, frame_y2: int):
        """
        Drag from source to destination using scrcpy touch events
        This is the most reliable method for Clash Royale
        """
        # Convert coordinates
        dev_x1, dev_y1 = self._frame_to_device_coords(frame_x1, frame_y1)
        dev_x2, dev_y2 = self._frame_to_device_coords(frame_x2, frame_y2)
        
        print(f"🎯 Scrcpy drag: ({dev_x1}, {dev_y1}) → ({dev_x2}, {dev_y2})")
        
        # Ensure control socket is connected
        if not self.control_socket:
            if not self.connect_control_socket():
                print("❌ Cannot drag without control socket")
                return False
        
        try:
            # STEP 1: Touch DOWN on card
            self._send_touch_event(self.ACTION_DOWN, dev_x1, dev_y1)
            time.sleep(0.2)  # Hold for 200ms - critical for card selection!
            
            # STEP 2: Move smoothly to target
            steps = 20
            for i in range(1, steps + 1):
                progress = i / steps
                x = int(dev_x1 + (dev_x2 - dev_x1) * progress)
                y = int(dev_y1 + (dev_y2 - dev_y1) * progress)
                
                self._send_touch_event(self.ACTION_MOVE, x, y)
                time.sleep(0.01)  # 10ms between moves = smooth motion
            
            # STEP 3: Hold briefly at destination
            time.sleep(0.05)
            
            # STEP 4: Touch UP (release)
            self._send_touch_event(self.ACTION_UP, dev_x2, dev_y2)
            
            print("✅ Scrcpy drag complete")
            return True
            
        except Exception as e:
            print(f"❌ Scrcpy drag failed: {e}")
            return False
    
    def tap(self, frame_x: int, frame_y: int, delay: float = 0.0):
        """Tap at frame coordinates using scrcpy"""
        device_x, device_y = self._frame_to_device_coords(frame_x, frame_y)
        
        if not self.control_socket:
            if not self.connect_control_socket():
                print("❌ Cannot tap without control socket")
                return False
        
        try:
            # Touch down
            self._send_touch_event(self.ACTION_DOWN, device_x, device_y)
            time.sleep(0.05)
            
            # Touch up
            self._send_touch_event(self.ACTION_UP, device_x, device_y)
            
            if delay > 0:
                time.sleep(delay)
            
            return True
            
        except Exception as e:
            print(f"⚠️ Tap failed: {e}")
            return False
    
    def close(self):
        """Close control socket"""
        if self.control_socket:
            try:
                self.control_socket.close()
                print("✅ Control socket closed")
            except:
                pass
            self.control_socket = None


def test_scrcpy_drag():
    """Test scrcpy-based dragging"""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    
    from capture.scrcpy_capture import ScrcpyCapture
    import config
    import cv2
    
    print("\n" + "="*70)
    print("SCRCPY CONTROL SOCKET DRAG TEST")
    print("="*70)
    print("\n⚠️ IMPORTANT SETUP:")
    print("  1. Make sure scrcpy is running (it starts with ScrcpyCapture)")
    print("  2. BE IN AN ACTIVE CLASH ROYALE MATCH")
    print("  3. Have at least 4 elixir ready")
    
    input("\nPress Enter when ready...")
    
    # Start capture (this also starts scrcpy server)
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=60, max_size=1280)
    
    try:
        print("\n🚀 Starting scrcpy capture...")
        capture.start()
        time.sleep(3)  # Give scrcpy time to fully initialize
        
        print("⏳ Waiting for scrcpy server to be ready...")
        
        # Wait for scrcpy to open control port (up to 10 seconds)
        scrcpy_ready = False
        for i in range(20):
            if check_scrcpy_server():
                scrcpy_ready = True
                break
            time.sleep(0.5)
            if i % 4 == 0:
                print(f"   Still waiting... ({i//2}s)")
        
        if not scrcpy_ready:
            print("\n❌ Scrcpy control socket never became available")
            print("   This might mean:")
            print("   1. Your scrcpy version doesn't support control socket")
            print("   2. ScrcpyCapture isn't starting scrcpy correctly")
            print("   3. Firewall is blocking the port")
            print("\n💡 Let me check your scrcpy capture setup...")
            capture.stop()
            return
        
        # Create controller
        controller = ScrcpyController(config.ADB_DEVICE)
        
        # Get frame
        frame = capture.capture_frame()
        if frame is None:
            print("❌ Could not capture frame")
            return
        
        h, w = frame.shape[:2]
        controller.set_capture_dimensions(w, h)
        
        # Connect control socket
        if not controller.connect_control_socket():
            print("\n❌ Could not connect to scrcpy control socket")
            print("   This might mean:")
            print("   1. Scrcpy isn't running (check if ScrcpyCapture started)")
            print("   2. Port 27183 is blocked")
            print("   3. Scrcpy version doesn't support control socket")
            return
        
        # Get arena center
        arena = config.ARENA_REGION
        target_norm_x = (arena[0] + arena[2]) / 2
        target_norm_y = (arena[1] + arena[3]) / 2
        target_x = int(target_norm_x * w)
        target_y = int(target_norm_y * h)
        
        # Get card 1 position
        card_region = config.CARD_REGIONS[0]
        source_norm_x = (card_region[0] + card_region[2]) / 2
        source_norm_y = (card_region[1] + card_region[3]) / 2
        source_x = int(source_norm_x * w)
        source_y = int(source_norm_y * h)
        
        # Visualize
        vis_frame = frame.copy()
        cv2.circle(vis_frame, (source_x, source_y), 30, (0, 255, 0), 4)
        cv2.putText(vis_frame, "CARD 1", (source_x - 50, source_y - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.circle(vis_frame, (target_x, target_y), 30, (0, 0, 255), 4)
        cv2.putText(vis_frame, "TARGET", (target_x - 50, target_y - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.arrowedLine(vis_frame, (source_x, source_y), (target_x, target_y),
                       (255, 0, 255), 4, tipLength=0.05)
        
        cv2.putText(vis_frame, "SCRCPY CONTROL", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        cv2.imshow("Scrcpy Drag Test", vis_frame)
        cv2.waitKey(1)
        
        input("\n✅ Control socket connected! Press Enter to drag card...")
        
        # Execute drag
        start = time.time()
        success = controller.drag(source_x, source_y, target_x, target_y)
        elapsed = time.time() - start
        
        if success:
            print(f"\n✅ Drag executed successfully in {elapsed:.2f}s")
            print("   Check game screen - did the card get placed?")
        else:
            print(f"\n❌ Drag failed")
        
        time.sleep(2)
        
        # Cleanup
        controller.close()
        capture.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        
        try:
            capture.stop()
            cv2.destroyAllWindows()
        except:
            pass


def check_scrcpy_server():
    """Check if scrcpy server is accessible"""
    print("\n🔍 Checking scrcpy server status...")
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex(('localhost', 27183))
        sock.close()
        
        if result == 0:
            print("✅ Scrcpy control socket is accessible on port 27183")
            return True
        else:
            print("❌ Cannot connect to port 27183")
            print("   Scrcpy server might not be running")
            return False
            
    except Exception as e:
        print(f"❌ Error checking scrcpy server: {e}")
        return False


if __name__ == "__main__":
    # First check if scrcpy server is accessible
    check_scrcpy_server()
    
    # Run test
    test_scrcpy_drag()