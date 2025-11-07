"""
Scrcpy Direct Input Controller - FIXED for Clash Royale card dragging
Properly holds card before dragging to ensure selection
"""

import socket
import struct
import time
from typing import Tuple


class ScrcpyController:
    """
    Controller that sends input directly through scrcpy
    This ensures coordinates match exactly with what we see on screen
    """
    
    # Scrcpy control message types
    TYPE_INJECT_KEYCODE = 0
    TYPE_INJECT_TEXT = 1
    TYPE_INJECT_TOUCH_EVENT = 2
    TYPE_INJECT_SCROLL_EVENT = 3
    TYPE_BACK_OR_SCREEN_ON = 4
    TYPE_EXPAND_NOTIFICATION_PANEL = 5
    TYPE_COLLAPSE_NOTIFICATION_PANEL = 6
    TYPE_GET_CLIPBOARD = 7
    TYPE_SET_CLIPBOARD = 8
    TYPE_SET_SCREEN_POWER_MODE = 9
    TYPE_ROTATE_DEVICE = 10
    
    # Touch actions
    ACTION_DOWN = 0
    ACTION_UP = 1
    ACTION_MOVE = 2
    
    def __init__(self, device="127.0.0.1:5555", scrcpy_port=27183):
        """
        Initialize scrcpy controller
        
        Args:
            device: ADB device address
            scrcpy_port: Scrcpy control socket port (default: 27183)
        """
        self.device = device
        self.scrcpy_port = scrcpy_port
        self.socket = None
        self.screen_width = 1280  # Will be updated from capture
        self.screen_height = 720
        self.pointer_id = 0x1234567890abcdef  # Arbitrary pointer ID
        
        print(f"ScrcpyController initialized")
        print(f"  Device: {device}")
        print(f"  Control port: {scrcpy_port}")
    
    def connect(self):
        """Connect to scrcpy control socket"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect(("127.0.0.1", self.scrcpy_port))
            print(f"✅ Connected to scrcpy control socket")
            return True
        except Exception as e:
            print(f"❌ Failed to connect to scrcpy control socket: {e}")
            print(f"   Make sure scrcpy is running with: --tcpip={self.scrcpy_port}")
            return False
    
    def disconnect(self):
        """Disconnect from scrcpy"""
        if self.socket:
            self.socket.close()
            self.socket = None
    
    def set_screen_size(self, width: int, height: int):
        """Set screen dimensions (from capture)"""
        self.screen_width = width
        self.screen_height = height
        print(f"Screen size set: {width}x{height}")
    
    def _send_touch_event(self, action: int, x: int, y: int):
        """
        Send touch event through scrcpy control socket
        
        Args:
            action: ACTION_DOWN, ACTION_MOVE, or ACTION_UP
            x: X coordinate in pixels
            y: Y coordinate in pixels
        """
        if not self.socket:
            raise RuntimeError("Not connected to scrcpy. Call connect() first.")
        
        # Clamp coordinates
        x = max(0, min(x, self.screen_width - 1))
        y = max(0, min(y, self.screen_height - 1))
        
        # Build message according to scrcpy protocol
        message = struct.pack(
            '>BBQIIHHHxx',  # Big-endian format
            self.TYPE_INJECT_TOUCH_EVENT,
            action,
            self.pointer_id,
            x,
            y,
            self.screen_width,
            self.screen_height,
            0xffff  # Max pressure
        )
        
        self.socket.sendall(message)
    
    def tap(self, x: int, y: int, delay: float = 0.05):
        """
        Tap at coordinates
        
        Args:
            x: X coordinate in pixels
            y: Y coordinate in pixels
            delay: Delay between down and up (seconds)
        """
        self._send_touch_event(self.ACTION_DOWN, x, y)
        time.sleep(delay)
        self._send_touch_event(self.ACTION_UP, x, y)
    
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 200, steps: int = 20):
        """
        Swipe from (x1, y1) to (x2, y2)
        
        Args:
            x1, y1: Start coordinates
            x2, y2: End coordinates
            duration_ms: Duration of swipe in milliseconds
            steps: Number of intermediate points
        """
        # Touch down at start
        self._send_touch_event(self.ACTION_DOWN, x1, y1)
        
        # Move in steps
        step_delay = duration_ms / 1000.0 / steps
        
        for i in range(1, steps + 1):
            # Linear interpolation
            progress = i / steps
            x = int(x1 + (x2 - x1) * progress)
            y = int(y1 + (y2 - y1) * progress)
            
            self._send_touch_event(self.ACTION_MOVE, x, y)
            time.sleep(step_delay)
        
        # Touch up at end
        self._send_touch_event(self.ACTION_UP, x2, y2)
    
    def drag_card(self, card_index: int, target_x: int, target_y: int, 
                  card_regions: list):
        """
        Drag card from hand to position - OPTIMIZED FOR CLASH ROYALE
        
        This method is specifically designed for Clash Royale's card dragging:
        1. Press and HOLD on card (important!)
        2. Wait briefly to ensure card is selected
        3. Drag smoothly to target
        4. Release
        
        Args:
            card_index: Card slot (0-3)
            target_x: Target X coordinate in pixels
            target_y: Target Y coordinate in pixels
            card_regions: List of card region tuples (normalized)
        """
        # Get card center (normalized)
        card_region = card_regions[card_index]
        source_norm_x = (card_region[0] + card_region[2]) / 2
        source_norm_y = (card_region[1] + card_region[3]) / 2
        
        # Convert to pixels
        source_x = int(source_norm_x * self.screen_width)
        source_y = int(source_norm_y * self.screen_height)
        
        # Step 1: Press DOWN on card
        self._send_touch_event(self.ACTION_DOWN, source_x, source_y)
        
        # Step 2: HOLD for a moment to ensure card is selected
        # This is CRITICAL for Clash Royale!
        time.sleep(0.15)  # 150ms hold - adjust if needed
        
        # Step 3: Drag smoothly to target
        steps = 25  # Smooth drag
        duration_ms = 300  # Slower drag for better reliability
        step_delay = duration_ms / 1000.0 / steps
        
        for i in range(1, steps + 1):
            progress = i / steps
            x = int(source_x + (target_x - source_x) * progress)
            y = int(source_y + (target_y - source_y) * progress)
            
            self._send_touch_event(self.ACTION_MOVE, x, y)
            time.sleep(step_delay)
        
        # Step 4: Release at target
        self._send_touch_event(self.ACTION_UP, target_x, target_y)
        
        # Optional: Small delay after release
        time.sleep(0.05)
    
    def tap_normalized(self, norm_x: float, norm_y: float, delay: float = 0.05):
        """
        Tap using normalized coordinates (0-1)
        
        Args:
            norm_x: X coordinate (0.0 = left, 1.0 = right)
            norm_y: Y coordinate (0.0 = top, 1.0 = bottom)
            delay: Delay after tap
        """
        x = int(norm_x * self.screen_width)
        y = int(norm_y * self.screen_height)
        self.tap(x, y, delay)


class ScrcpyControllerFallback:
    """
    Fallback controller using standard ADB
    Used if scrcpy control socket is not available
    """
    
    def __init__(self, device="127.0.0.1:5555"):
        from control.adb_controller import ADBController
        self.controller = ADBController(device)
        self.screen_width = self.controller.screen_width
        self.screen_height = self.controller.screen_height
        print("⚠️  Using ADB fallback controller (drags may not work well!)")
    
    def connect(self):
        return True
    
    def disconnect(self):
        pass
    
    def set_screen_size(self, width: int, height: int):
        self.screen_width = width
        self.screen_height = height
    
    def tap(self, x: int, y: int, delay: float = 0.05):
        self.controller.tap(x, y, delay)
    
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 200, steps: int = 20):
        self.controller.swipe(x1, y1, x2, y2, duration_ms)
    
    def drag_card(self, card_index: int, target_x: int, target_y: int, card_regions: list):
        """
        Drag card using ADB - less reliable than scrcpy direct control
        """
        card_region = card_regions[card_index]
        source_norm_x = (card_region[0] + card_region[2]) / 2
        source_norm_y = (card_region[1] + card_region[3]) / 2
        
        source_x = int(source_norm_x * self.screen_width)
        source_y = int(source_norm_y * self.screen_height)
        
        # ADB swipe with longer duration for better reliability
        self.controller.swipe(source_x, source_y, target_x, target_y, duration_ms=400)
    
    def tap_normalized(self, norm_x: float, norm_y: float, delay: float = 0.05):
        self.controller.tap_normalized(norm_x, norm_y, delay)


def test_scrcpy_controller():
    """Test scrcpy controller with visual feedback"""
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    
    from capture.scrcpy_capture import ScrcpyCapture
    import config
    import cv2
    
    print("\n" + "="*70)
    print("SCRCPY CONTROLLER TEST - CLASH ROYALE CARD DRAGGING")
    print("="*70)
    print("\n⚠️  IMPORTANT:")
    print("1. Start scrcpy with: scrcpy --serial 127.0.0.1:5555 --tcpip=27183")
    print("2. Be IN AN ACTIVE MATCH with cards visible")
    print("\nThis will test the HOLD-and-DRAG gesture for card placement")
    
    input("\nPress Enter to start test...")
    
    # Try to use scrcpy controller
    try:
        controller = ScrcpyController()
        if not controller.connect():
            print("\n⚠️  Scrcpy control socket not available")
            print("   Falling back to ADB controller...")
            controller = ScrcpyControllerFallback()
            controller.connect()
    except Exception as e:
        print(f"\n⚠️  Error connecting to scrcpy: {e}")
        print("   Falling back to ADB controller...")
        controller = ScrcpyControllerFallback()
        controller.connect()
    
    # Start capture
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=60, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        # Get screen size
        frame = capture.capture_frame()
        h, w = frame.shape[:2]
        controller.set_screen_size(w, h)
        
        print(f"\n📺 Screen size: {w}x{h}")
        
        # Test: Drag each card to arena center
        print("\n" + "="*70)
        print("TEST: DRAG CARDS TO ARENA CENTER")
        print("="*70)
        
        # Arena center
        arena = config.ARENA_REGION
        target_norm_x = (arena[0] + arena[2]) / 2
        target_norm_y = (arena[1] + arena[3]) / 2
        target_x = int(target_norm_x * w)
        target_y = int(target_norm_y * h)
        
        for i in range(4):
            print(f"\n--- Testing Card {i+1} ---")
            
            # Show visualization
            frame = capture.capture_frame()
            vis_frame = frame.copy()
            
            # Get card position
            card_region = config.CARD_REGIONS[i]
            source_norm_x = (card_region[0] + card_region[2]) / 2
            source_norm_y = (card_region[1] + card_region[3]) / 2
            source_x = int(source_norm_x * w)
            source_y = int(source_norm_y * h)
            
            # Draw source (green)
            cv2.circle(vis_frame, (source_x, source_y), 25, (0, 255, 0), 3)
            cv2.putText(vis_frame, f"Card {i+1}", (source_x - 30, source_y - 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw target (red)
            cv2.circle(vis_frame, (target_x, target_y), 25, (0, 0, 255), 3)
            cv2.putText(vis_frame, "Target", (target_x - 30, target_y - 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Draw arrow
            cv2.arrowedLine(vis_frame, (source_x, source_y), (target_x, target_y),
                           (255, 0, 255), 3, tipLength=0.05)
            
            # Show
            cv2.imshow("Card Drag Test", vis_frame)
            cv2.waitKey(1)
            
            print(f"Will drag from ({source_x}, {source_y}) to ({target_x}, {target_y})")
            input(f"Press Enter to drag Card {i+1}...")
            
            # Execute drag using the new drag_card method
            controller.drag_card(i, target_x, target_y, config.CARD_REGIONS)
            
            print("✓ Drag executed!")
            time.sleep(1)
            
            response = input(f"Did Card {i+1} get placed? (y/n): ").strip().lower()
            if response == 'y':
                print(f"✅ Card {i+1} placement successful!")
            else:
                print(f"❌ Card {i+1} placement failed!")
                print("   Possible issues:")
                print("   - Not enough elixir")
                print("   - Card not ready")
                print("   - Position invalid")
                print("   - Using ADB fallback (less reliable)")
            
            time.sleep(2)  # Wait for cooldown
        
        print("\n✅ Test completed!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        controller.disconnect()
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_scrcpy_controller()