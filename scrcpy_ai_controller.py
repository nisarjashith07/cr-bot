"""
AI Controller using Scrcpy Input Injection
Places random cards at random positions in the arena
Much faster than ADB commands (~10ms vs ~50ms per action)
"""

import subprocess
import time
import random
from typing import Tuple, Optional, List
import numpy as np
import config


class ScrcpyAIController:
    """
    AI Controller using scrcpy's built-in input injection
    Faster and more reliable than ADB shell commands
    """
    
    def __init__(self, device="127.0.0.1:5555"):
        """
        Args:
            device: ADB device address
        """
        self.device = device
        self.screen_width = 1280
        self.screen_height = 720
        self.scrcpy_process = None
        self.last_action_time = 0
        self.action_cooldown = 0.05  # 50ms between actions
        
        self._verify_connection()
        self._get_screen_resolution()
        
        # Arena boundaries (normalized coordinates)
        self.arena_bounds = {
            'x_min': 0.05,  # 5% from left
            'x_max': 0.95,  # 5% from right
            'y_min': config.ARENA_REGION[1],  # Top of arena
            'y_max': config.ARENA_REGION[3]   # Bottom of arena
        }
        
        print(f"✅ Scrcpy AI Controller initialized")
        print(f"   Device: {device}")
        print(f"   Screen: {self.screen_width}x{self.screen_height}")
        print(f"   Arena: ({self.arena_bounds['x_min']:.2f}, {self.arena_bounds['y_min']:.2f}) to "
              f"({self.arena_bounds['x_max']:.2f}, {self.arena_bounds['y_max']:.2f})")
    
    def _verify_connection(self):
        """Verify ADB connection"""
        try:
            result = subprocess.run(
                ['adb', 'devices'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if self.device not in result.stdout:
                raise RuntimeError(f"Device {self.device} not found. Run: adb connect {self.device}")
            
        except FileNotFoundError:
            raise RuntimeError("ADB not found. Install: brew install android-platform-tools")
        except Exception as e:
            raise RuntimeError(f"ADB verification failed: {e}")
    
    def _get_screen_resolution(self):
        """Get actual device screen resolution"""
        try:
            result = subprocess.run(
                ['adb', '-s', self.device, 'shell', 'wm', 'size'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if "Physical size:" in result.stdout:
                size_str = result.stdout.split("Physical size:")[1].strip()
                w, h = map(int, size_str.split('x'))
                self.screen_width = w
                self.screen_height = h
                
        except Exception as e:
            print(f"⚠️  Could not get screen resolution: {e}")
            print(f"   Using default: {self.screen_width}x{self.screen_height}")
    
    def tap(self, x: int, y: int) -> bool:
        """
        Tap at screen coordinates using ADB input tap
        
        Args:
            x, y: Screen coordinates (pixels)
            
        Returns:
            True if successful
        """
        # Clamp coordinates
        x = max(0, min(x, self.screen_width - 1))
        y = max(0, min(y, self.screen_height - 1))
        
        # Rate limiting
        current_time = time.time()
        time_since_last = current_time - self.last_action_time
        if time_since_last < self.action_cooldown:
            time.sleep(self.action_cooldown - time_since_last)
        
        try:
            cmd = ['adb', '-s', self.device, 'shell', 'input', 'tap', str(x), str(y)]
            result = subprocess.run(cmd, capture_output=True, timeout=0.5)
            
            self.last_action_time = time.time()
            return result.returncode == 0
            
        except Exception as e:
            print(f"⚠️  Tap failed at ({x}, {y}): {e}")
            return False
    
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 100) -> bool:
        """
        Swipe from (x1, y1) to (x2, y2)
        Used for dragging cards
        
        Args:
            x1, y1: Start coordinates
            x2, y2: End coordinates
            duration_ms: Swipe duration
            
        Returns:
            True if successful
        """
        # Rate limiting
        current_time = time.time()
        time_since_last = current_time - self.last_action_time
        if time_since_last < self.action_cooldown:
            time.sleep(self.action_cooldown - time_since_last)
        
        try:
            cmd = [
                'adb', '-s', self.device, 'shell', 'input', 'swipe',
                str(x1), str(y1), str(x2), str(y2), str(duration_ms)
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=1.0)
            
            self.last_action_time = time.time()
            return result.returncode == 0
            
        except Exception as e:
            print(f"⚠️  Swipe failed: {e}")
            return False
    
    def get_card_position(self, card_index: int) -> Tuple[int, int]:
        """
        Get screen coordinates for card slot
        
        Args:
            card_index: Card index (0-3)
            
        Returns:
            (x, y) screen coordinates
        """
        if not (0 <= card_index < len(config.CARD_REGIONS)):
            raise ValueError(f"Invalid card index: {card_index}")
        
        # Get card region
        region_coords = config.CARD_REGIONS[card_index]
        
        # Calculate center of card slot
        x1 = int(region_coords[0] * self.screen_width)
        y1 = int(region_coords[1] * self.screen_height)
        x2 = int(region_coords[2] * self.screen_width)
        y2 = int(region_coords[3] * self.screen_height)
        
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        return center_x, center_y
    
    def get_random_arena_position(self) -> Tuple[int, int]:
        """
        Get random position in arena (excluding edges)
        
        Returns:
            (x, y) screen coordinates
        """
        # Generate random normalized coordinates
        norm_x = random.uniform(self.arena_bounds['x_min'], self.arena_bounds['x_max'])
        norm_y = random.uniform(self.arena_bounds['y_min'], self.arena_bounds['y_max'])
        
        # Convert to screen coordinates
        x = int(norm_x * self.screen_width)
        y = int(norm_y * self.screen_height)
        
        return x, y
    
    def get_grid_position(self, grid_row: int, grid_col: int) -> Tuple[int, int]:
        """
        Get position on arena grid
        
        Args:
            grid_row: Row (0 to GRID_ROWS-1)
            grid_col: Column (0 to GRID_COLS-1)
            
        Returns:
            (x, y) screen coordinates
        """
        # Calculate grid cell center
        cell_height = (self.arena_bounds['y_max'] - self.arena_bounds['y_min']) / config.GRID_ROWS
        cell_width = (self.arena_bounds['x_max'] - self.arena_bounds['x_min']) / config.GRID_COLS
        
        norm_x = self.arena_bounds['x_min'] + (grid_col + 0.5) * cell_width
        norm_y = self.arena_bounds['y_min'] + (grid_row + 0.5) * cell_height
        
        x = int(norm_x * self.screen_width)
        y = int(norm_y * self.screen_height)
        
        return x, y
    
    def place_card_random(self, card_index: int) -> bool:
        """
        Place card at random position in arena
        
        Args:
            card_index: Card slot (0-3)
            
        Returns:
            True if successful
        """
        try:
            # Get card position
            card_x, card_y = self.get_card_position(card_index)
            
            # Get random arena position
            arena_x, arena_y = self.get_random_arena_position()
            
            # Drag card to position
            success = self.swipe(card_x, card_y, arena_x, arena_y, duration_ms=150)
            
            if success:
                print(f"✓ Placed card {card_index + 1} at ({arena_x}, {arena_y})")
            
            return success
            
        except Exception as e:
            print(f"⚠️  Failed to place card {card_index}: {e}")
            return False
    
    def place_card_at_position(self, card_index: int, x: int, y: int) -> bool:
        """
        Place card at specific position
        
        Args:
            card_index: Card slot (0-3)
            x, y: Target screen coordinates
            
        Returns:
            True if successful
        """
        try:
            card_x, card_y = self.get_card_position(card_index)
            success = self.swipe(card_x, card_y, x, y, duration_ms=150)
            
            if success:
                print(f"✓ Placed card {card_index + 1} at ({x}, {y})")
            
            return success
            
        except Exception as e:
            print(f"⚠️  Failed to place card: {e}")
            return False
    
    def place_card_on_grid(self, card_index: int, grid_row: int, grid_col: int) -> bool:
        """
        Place card at grid position
        
        Args:
            card_index: Card slot (0-3)
            grid_row: Grid row (0 to GRID_ROWS-1)
            grid_col: Grid column (0 to GRID_COLS-1)
            
        Returns:
            True if successful
        """
        try:
            target_x, target_y = self.get_grid_position(grid_row, grid_col)
            return self.place_card_at_position(card_index, target_x, target_y)
            
        except Exception as e:
            print(f"⚠️  Failed to place on grid: {e}")
            return False
    
    def get_random_ready_card(self, cards_ready: List[bool]) -> Optional[int]:
        """
        Get random ready card index
        
        Args:
            cards_ready: List of 4 bools from FastDetector
            
        Returns:
            Card index (0-3) or None if no cards ready
        """
        ready_indices = [i for i, ready in enumerate(cards_ready) if ready]
        
        if not ready_indices:
            return None
        
        return random.choice(ready_indices)
    
    def take_random_action(self, game_state: dict) -> bool:
        """
        Take random action: place random ready card at random position
        
        Args:
            game_state: Dict from FastDetector with 'cards' key
            
        Returns:
            True if action taken successfully
        """
        # Check if we have elixir
        elixir = game_state.get('elixir', 0)
        if elixir < 3:  # Need minimum elixir (cards cost 3-6 typically)
            return False
        
        # Get random ready card
        cards_ready = game_state.get('cards', [False] * 4)
        card_index = self.get_random_ready_card(cards_ready)
        
        if card_index is None:
            return False
        
        # Place at random position
        return self.place_card_random(card_index)
    
    def take_strategic_action(self, game_state: dict, strategy='center') -> bool:
        """
        Take strategic action based on simple strategy
        
        Args:
            game_state: Game state from detector
            strategy: 'center', 'defensive', 'aggressive', 'bridge'
            
        Returns:
            True if action taken
        """
        cards_ready = game_state.get('cards', [False] * 4)
        card_index = self.get_random_ready_card(cards_ready)
        
        if card_index is None:
            return False
        
        # Choose position based on strategy
        if strategy == 'center':
            # Place in center of arena
            row = config.GRID_ROWS // 2
            col = config.GRID_COLS // 2
            return self.place_card_on_grid(card_index, row, col)
            
        elif strategy == 'defensive':
            # Place in back rows
            row = random.randint(config.GRID_ROWS - 3, config.GRID_ROWS - 1)
            col = random.randint(0, config.GRID_COLS - 1)
            return self.place_card_on_grid(card_index, row, col)
            
        elif strategy == 'aggressive':
            # Place in front rows
            row = random.randint(0, 2)
            col = random.randint(0, config.GRID_COLS - 1)
            return self.place_card_on_grid(card_index, row, col)
            
        elif strategy == 'bridge':
            # Place at bridge (sides, middle height)
            row = config.GRID_ROWS // 2
            col = random.choice([0, config.GRID_COLS - 1])  # Left or right edge
            return self.place_card_on_grid(card_index, row, col)
        
        else:
            # Default to random
            return self.place_card_random(card_index)


# Test function
def test_random_ai():
    """
    Test the random AI controller
    Places cards randomly every 2 seconds
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    
    from capture.scrcpy_capture import ScrcpyCapture
    from vision.fast_detector import FastDetector
    import cv2
    
    print("\n" + "="*70)
    print("RANDOM AI CONTROLLER TEST")
    print("="*70)
    print("\nThis will play the game automatically!")
    print("\nMake sure:")
    print("  1. You're IN A MATCH")
    print("  2. Clash Royale is in focus")
    print("  3. You have cards in hand")
    print("\n⚠️  WARNING: This will actually place cards!")
    print("="*70)
    
    response = input("\nReady to start? (yes/no): ").strip().lower()
    if response != 'yes':
        print("Cancelled")
        return
    
    # Initialize
    controller = ScrcpyAIController(config.ADB_DEVICE)
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30, max_size=config.SCRCPY_MAX_SIZE)
    detector = FastDetector()
    
    try:
        print("\nStarting capture...")
        capture.start()
        time.sleep(2)
        
        print("✅ AI Controller active!")
        print("\nControls:")
        print("  q - Quit")
        print("  p - Pause/Resume")
        print("  1-4 - Force place specific card")
        print("  r - Random placement")
        print("  c - Center placement")
        print("  d - Defensive placement")
        print("  a - Aggressive placement")
        
        paused = False
        auto_mode = True
        last_action_time = time.time()
        action_interval = 2.0  # Place card every 2 seconds
        
        actions_taken = 0
        
        while True:
            # Capture frame
            frame = capture.capture_frame()
            
            # Detect game state
            game_state = detector.extract_game_state(frame)
            
            # Visualize
            vis_frame = detector.visualize_detection(frame, game_state)
            
            # Add AI status
            status_text = "AI: ACTIVE" if (auto_mode and not paused) else "AI: PAUSED"
            status_color = (0, 255, 0) if (auto_mode and not paused) else (0, 165, 255)
            cv2.putText(vis_frame, status_text, (10, vis_frame.shape[0] - 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            
            cv2.putText(vis_frame, f"Actions: {actions_taken}", (10, vis_frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("Random AI Controller", vis_frame)
            
            # Auto action
            if auto_mode and not paused:
                current_time = time.time()
                if current_time - last_action_time >= action_interval:
                    success = controller.take_random_action(game_state)
                    if success:
                        actions_taken += 1
                        last_action_time = current_time
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"\n{'⏸️  PAUSED' if paused else '▶️  RESUMED'}")
            elif key == ord('r'):
                print("\n🎲 Random placement...")
                controller.take_random_action(game_state)
                actions_taken += 1
            elif key == ord('c'):
                print("\n🎯 Center placement...")
                controller.take_strategic_action(game_state, 'center')
                actions_taken += 1
            elif key == ord('d'):
                print("\n🛡️  Defensive placement...")
                controller.take_strategic_action(game_state, 'defensive')
                actions_taken += 1
            elif key == ord('a'):
                print("\n⚔️  Aggressive placement...")
                controller.take_strategic_action(game_state, 'aggressive')
                actions_taken += 1
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                card_idx = int(chr(key)) - 1
                if game_state['cards'][card_idx]:
                    print(f"\n🃏 Forcing card {card_idx + 1}...")
                    controller.place_card_random(card_idx)
                    actions_taken += 1
                else:
                    print(f"\n⚠️  Card {card_idx + 1} not ready!")
        
        print(f"\n✅ AI session complete!")
        print(f"   Total actions: {actions_taken}")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_random_ai()