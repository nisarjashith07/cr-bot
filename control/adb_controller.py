"""
ADB-based input controller for sending taps and swipes
Also supports keyboard input to the host machine (for Bluestacks)
"""

import subprocess
import time
from typing import Tuple

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
    # Disable pyautogui failsafe for smoother operation
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.05  # Small delay between pyautogui commands
except ImportError:
    PYAUTOGUI_AVAILABLE = False
    print("Warning: pyautogui not available. Install with: pip install pyautogui")
    print("Keyboard shortcuts will not work without pyautogui!")


class ADBController:
    """Controls Android device via ADB commands"""
    
    def __init__(self, device="127.0.0.1:5555"):
        self.device = device
        self.screen_width = 1280
        self.screen_height = 720
        self._verify_connection()
        
    def _verify_connection(self):
        """Verify ADB connection to device"""
        try:
            result = subprocess.run(
                ['adb', 'devices'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if self.device not in result.stdout:
                raise RuntimeError(f"Device {self.device} not found. Run: adb connect {self.device}")
            
            print(f"ADB connected to {self.device}")
            
            # Get actual screen resolution
            self._get_screen_resolution()
            
        except FileNotFoundError:
            raise RuntimeError("ADB not found. Install with: brew install android-platform-tools")
        except Exception as e:
            raise RuntimeError(f"ADB connection failed: {e}")
    
    def _get_screen_resolution(self):
        """Get device screen resolution"""
        try:
            result = subprocess.run(
                ['adb', '-s', self.device, 'shell', 'wm', 'size'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            # Parse: "Physical size: 1280x720"
            if "Physical size:" in result.stdout:
                size_str = result.stdout.split("Physical size:")[1].strip()
                w, h = map(int, size_str.split('x'))
                self.screen_width = w
                self.screen_height = h
                print(f"Screen resolution: {w}x{h}")
                
        except Exception as e:
            print(f"Could not get screen resolution: {e}")
            print(f"Using default: {self.screen_width}x{self.screen_height}")
    
    def tap(self, x: int, y: int, delay: float = 0.0):
        """
        Tap at specified coordinates
        
        Args:
            x: X coordinate (0 to screen_width)
            y: Y coordinate (0 to screen_height)
            delay: Optional delay after tap (seconds)
        """
        # Clamp coordinates
        x = max(0, min(x, self.screen_width))
        y = max(0, min(y, self.screen_height))
        
        cmd = ['adb', '-s', self.device, 'shell', 'input', 'tap', str(x), str(y)]
        
        try:
            subprocess.run(cmd, capture_output=True, timeout=1)
            if delay > 0:
                time.sleep(delay)
        except Exception as e:
            print(f"Tap failed: {e}")
    
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 100):
        """
        Swipe from (x1, y1) to (x2, y2)
        
        Args:
            x1, y1: Start coordinates
            x2, y2: End coordinates
            duration_ms: Swipe duration in milliseconds
        """
        cmd = [
            'adb', '-s', self.device, 'shell', 'input', 'swipe',
            str(x1), str(y1), str(x2), str(y2), str(duration_ms)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, timeout=2)
        except Exception as e:
            print(f"Swipe failed: {e}")
    
    def press_key(self, key: str):
        """
        Press a keyboard key on the HOST machine (for Bluestacks keyboard shortcuts)
        
        This sends keyboard input to your laptop/desktop, NOT to Android via ADB.
        Requires pyautogui: pip install pyautogui
        
        Args:
            key: Key to press (e.g., '1', '2', '3', '4', 'a', 'b', etc.)
        """
        if not PYAUTOGUI_AVAILABLE:
            print("ERROR: pyautogui not installed. Cannot send keyboard input.")
            print("Install with: pip install pyautogui")
            return
        
        try:
            # Use pyautogui to press the key on the host machine
            pyautogui.press(key)
            print(f"Pressed key '{key}' on host machine")
        except Exception as e:
            print(f"Key press failed: {e}")
    
    def drag_card(self, card_index: int, target_x: int, target_y: int):
        """
        Drag card from hand to arena
        
        Args:
            card_index: Card slot (0-3)
            target_x, target_y: Where to place the card
        """
        # Calculate card position (bottom center of screen)
        card_spacing = self.screen_width // 4
        card_x = card_spacing * card_index + card_spacing // 2
        card_y = int(self.screen_height * 0.9)  # Bottom of screen
        
        # Swipe from card to target
        self.swipe(card_x, card_y, target_x, target_y, duration_ms=200)
    
    def tap_normalized(self, norm_x: float, norm_y: float, delay: float = 0.0):
        """
        Tap using normalized coordinates (0.0 to 1.0)
        
        Args:
            norm_x: X coordinate (0.0 = left, 1.0 = right)
            norm_y: Y coordinate (0.0 = top, 1.0 = bottom)
            delay: Optional delay after tap
        """
        x = int(norm_x * self.screen_width)
        y = int(norm_y * self.screen_height)
        self.tap(x, y, delay)
    
    def place_card_at_grid(self, card_index: int, grid_row: int, grid_col: int, grid_rows: int = 8, grid_cols: int = 4):
        """
        Place card using grid-based positioning
        
        Args:
            card_index: Card slot (0-3)
            grid_row: Row in arena grid (0 = top, grid_rows-1 = bottom)
            grid_col: Column in arena grid (0 = left, grid_cols-1 = right)
            grid_rows: Number of rows in grid
            grid_cols: Number of columns in grid
        """
        # Calculate grid cell center
        # Arena is roughly 0.1 to 0.8 vertically (normalized)
        arena_top = 0.1
        arena_bottom = 0.8
        arena_height = arena_bottom - arena_top
        
        cell_height = arena_height / grid_rows
        cell_width = 1.0 / grid_cols
        
        norm_x = (grid_col + 0.5) * cell_width
        norm_y = arena_top + (grid_row + 0.5) * cell_height
        
        # Drag card to position
        target_x = int(norm_x * self.screen_width)
        target_y = int(norm_y * self.screen_height)
        
        self.drag_card(card_index, target_x, target_y)
    
    def press_back(self):
        """Press back button"""
        cmd = ['adb', '-s', self.device, 'shell', 'input', 'keyevent', 'KEYCODE_BACK']
        subprocess.run(cmd, capture_output=True, timeout=1)
    
    def press_home(self):
        """Press home button"""
        cmd = ['adb', '-s', self.device, 'shell', 'input', 'keyevent', 'KEYCODE_HOME']
        subprocess.run(cmd, capture_output=True, timeout=1)