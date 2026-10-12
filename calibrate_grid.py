"""
Interactive Arena Grid Size Calibrator for Clash Royale Bot
Uses scrcpy feed to adjust BOTH arena region AND grid square size

Controls:
  === ARENA REGION ===
  T/G - Move up/down
  F/H - Move left/right
  Q/E - Resize width
  Z/C - Resize height
  
  === GRID SQUARES ===
  W/S - Increase/decrease grid rows (vertical squares)
  A/D - Decrease/increase grid columns (horizontal squares)
  I/K - Fine adjust rows (+1/-1)
  J/L - Fine adjust columns (+1/-1)
  
  === OTHER ===
  TAB - Toggle mode (Arena/Grid)
  R - Reset current mode to defaults
  SPACE - Save and exit
  ESC - Exit without saving
"""

import cv2
import numpy as np
import json
from pathlib import Path
import sys

# Import your capture system
sys.path.append(str(Path(__file__).parent.parent))
from capture.scrcpy_capture import ScrcpyCapture


class ArenaGridCalibrator:
    """Interactive tool to calibrate arena region and grid square size"""
    
    def __init__(self):
        # Arena region (normalized coordinates)
        self.arena_region = [0.0, 0.15, 1.0, 0.75]  # [x1, y1, x2, y2]
        
        # Default arena for reset
        self.default_arena = [0.0, 0.15, 1.0, 0.75]
        
        # Grid settings (number of squares)
        self.grid_cols = 18  # Horizontal squares
        self.grid_rows = 32  # Vertical squares
        
        # Default grid for reset
        self.default_cols = 18
        self.default_rows = 32
        
        # Calibration mode
        self.mode = 'grid'  # 'arena' or 'grid'
        
        # Arena adjustment step size
        self.arena_step = 0.01
        self.arena_fine_step = 0.001
        
        # Capture
        self.capture = None
        self.running = False
        
        # Config file
        self.config_file = Path(__file__).parent.parent / "config_grid.json"
        
        # Load existing config if available
        self._load_config()
    
    def _load_config(self):
        """Load existing grid config if available"""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    self.grid_cols = config.get('grid_cols', self.grid_cols)
                    self.grid_rows = config.get('grid_rows', self.grid_rows)
                    self.arena_region = config.get('arena_region', self.arena_region)
                    print(f"✅ Loaded existing config:")
                    print(f"   Arena: {self.arena_region}")
                    print(f"   Grid: {self.grid_cols}x{self.grid_rows}")
            except Exception as e:
                print(f"⚠️  Could not load config: {e}")
    
    def _save_config(self):
        """Save grid configuration to file"""
        config = {
            'arena_region': self.arena_region,
            'grid_cols': self.grid_cols,
            'grid_rows': self.grid_rows,
            'grid_square_width': 1.0 / self.grid_cols,
            'grid_square_height': (self.arena_region[3] - self.arena_region[1]) / self.grid_rows
        }
        
        try:
            with open(self.config_file, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"✅ Config saved to {self.config_file}")
            return True
        except Exception as e:
            print(f"❌ Failed to save config: {e}")
            return False
    
    def _draw_grid(self, frame: np.ndarray) -> np.ndarray:
        """Draw arena grid overlay on frame"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Calculate arena region in pixels
        x1 = int(self.arena_region[0] * w)
        y1 = int(self.arena_region[1] * h)
        x2 = int(self.arena_region[2] * w)
        y2 = int(self.arena_region[3] * h)
        
        # Ensure valid bounds
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        
        arena_width = x2 - x1
        arena_height = y2 - y1
        
        # Draw arena boundary (different color based on mode)
        if self.mode == 'arena':
            boundary_color = (0, 255, 0)  # Green when in arena mode
            boundary_thickness = 3
        else:
            boundary_color = (255, 0, 0)  # Blue when in grid mode
            boundary_thickness = 2
        
        cv2.rectangle(overlay, (x1, y1), (x2, y2), boundary_color, boundary_thickness)
        
        # Draw corner handles for arena mode
        if self.mode == 'arena':
            handle_size = 10
            cv2.circle(overlay, (x1, y1), handle_size, (0, 255, 0), -1)
            cv2.circle(overlay, (x2, y1), handle_size, (0, 255, 0), -1)
            cv2.circle(overlay, (x1, y2), handle_size, (0, 255, 0), -1)
            cv2.circle(overlay, (x2, y2), handle_size, (0, 255, 0), -1)
        
        # Calculate grid square size
        square_width = arena_width / self.grid_cols if self.grid_cols > 0 else 0
        square_height = arena_height / self.grid_rows if self.grid_rows > 0 else 0
        
        # Draw vertical lines (columns)
        for i in range(self.grid_cols + 1):
            if arena_width > 0:
                x = x1 + int(i * square_width)
                color = (0, 255, 255) if i % 3 == 0 else (100, 100, 100)
                thickness = 2 if i % 3 == 0 else 1
                cv2.line(overlay, (x, y1), (x, y2), color, thickness)
        
        # Draw horizontal lines (rows)
        for i in range(self.grid_rows + 1):
            if arena_height > 0:
                y = y1 + int(i * square_height)
                color = (0, 255, 255) if i % 4 == 0 else (100, 100, 100)
                thickness = 2 if i % 4 == 0 else 1
                cv2.line(overlay, (x1, y), (x2, y), color, thickness)
        
        # Blend overlay
        result = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Draw info panel
        self._draw_info_panel(result, square_width, square_height)
        
        return result
    
    def _draw_info_panel(self, frame: np.ndarray, square_w: float, square_h: float):
        """Draw info panel with controls and measurements"""
        h, w = frame.shape[:2]
        
        # Semi-transparent background (adjust size based on mode)
        overlay = frame.copy()
        panel_height = 350 if self.mode == 'arena' else 320
        cv2.rectangle(overlay, (10, 10), (520, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Title with mode indicator
        mode_text = "ARENA MODE" if self.mode == 'arena' else "GRID MODE"
        mode_color = (0, 255, 0) if self.mode == 'arena' else (0, 255, 255)
        cv2.putText(frame, f"Calibrator - {mode_text}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)
        
        y_offset = 70
        
        if self.mode == 'arena':
            # Arena info
            cv2.putText(frame, f"Arena: [{self.arena_region[0]:.3f}, {self.arena_region[1]:.3f},", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
            cv2.putText(frame, f"        {self.arena_region[2]:.3f}, {self.arena_region[3]:.3f}]", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset += 30
            arena_w = self.arena_region[2] - self.arena_region[0]
            arena_h = self.arena_region[3] - self.arena_region[1]
            cv2.putText(frame, f"Size: {arena_w:.3f} x {arena_h:.3f} (normalized)", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Arena controls
            y_offset += 40
            cv2.putText(frame, "Arena Controls:", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            controls = [
                ("T/G", "Move up/down"),
                ("F/H", "Move left/right"),
                ("Q/E", "Width -/+"),
                ("Z/C", "Height -/+"),
                ("Shift+T/G/F/H", "Fine adjust position"),
                ("Shift+Q/E/Z/C", "Fine adjust size"),
                ("R", "Reset arena"),
                ("TAB", "Switch to Grid Mode")
            ]
        else:
            # Grid info
            cv2.putText(frame, f"Grid: {self.grid_cols} x {self.grid_rows}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_offset += 30
            cv2.putText(frame, f"Square: {square_w:.1f}px x {square_h:.1f}px", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Grid controls
            y_offset += 40
            cv2.putText(frame, "Grid Controls:", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            controls = [
                ("W/S", "Rows +5/-5"),
                ("A/D", "Cols -5/+5"),
                ("I/K", "Rows +1/-1"),
                ("J/L", "Cols -1/+1"),
                ("R", "Reset grid"),
                ("TAB", "Switch to Arena Mode")
            ]
        
        y_offset += 25
        for key, action in controls:
            cv2.putText(frame, f"{key:16s} - {action}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            y_offset += 20
        
        # Common controls
        y_offset += 10
        cv2.putText(frame, "SPACE - Save  |  ESC - Exit", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    def _handle_key(self, key: int, modifiers: int = 0) -> str:
        """
        Handle keyboard input
        Returns: 'continue', 'save', or 'exit'
        """
        # Check for shift modifier (for fine adjustment)
        shift_pressed = modifiers & cv2.EVENT_FLAG_SHIFTKEY
        step = self.arena_fine_step if shift_pressed else self.arena_step
        
        # TAB - Toggle mode
        if key == 9:  # TAB
            self.mode = 'grid' if self.mode == 'arena' else 'arena'
            print(f"\n🔄 Switched to {self.mode.upper()} mode")
            return 'continue'
        
        # === ARENA MODE ===
        if self.mode == 'arena':
            # T/G - Move up/down
            if key == ord('t') or key == ord('T'):
                self.arena_region[1] = max(0.0, self.arena_region[1] - step)
                self.arena_region[3] = max(self.arena_region[1] + 0.1, self.arena_region[3] - step)
                print(f"Move up: y1={self.arena_region[1]:.3f}, y2={self.arena_region[3]:.3f}")
            
            elif key == ord('g') or key == ord('G'):
                self.arena_region[1] = min(1.0, self.arena_region[1] + step)
                self.arena_region[3] = min(1.0, self.arena_region[3] + step)
                print(f"Move down: y1={self.arena_region[1]:.3f}, y2={self.arena_region[3]:.3f}")
            
            # F/H - Move left/right
            elif key == ord('f') or key == ord('F'):
                self.arena_region[0] = max(0.0, self.arena_region[0] - step)
                self.arena_region[2] = max(self.arena_region[0] + 0.1, self.arena_region[2] - step)
                print(f"Move left: x1={self.arena_region[0]:.3f}, x2={self.arena_region[2]:.3f}")
            
            elif key == ord('h') or key == ord('H'):
                self.arena_region[0] = min(1.0, self.arena_region[0] + step)
                self.arena_region[2] = min(1.0, self.arena_region[2] + step)
                print(f"Move right: x1={self.arena_region[0]:.3f}, x2={self.arena_region[2]:.3f}")
            
            # Q/E - Adjust width
            elif key == ord('q') or key == ord('Q'):
                self.arena_region[2] = max(self.arena_region[0] + 0.1, self.arena_region[2] - step)
                print(f"Width: {self.arena_region[2] - self.arena_region[0]:.3f}")
            
            elif key == ord('e') or key == ord('E'):
                self.arena_region[2] = min(1.0, self.arena_region[2] + step)
                print(f"Width: {self.arena_region[2] - self.arena_region[0]:.3f}")
            
            # Z/C - Adjust height
            elif key == ord('z') or key == ord('Z'):
                self.arena_region[3] = max(self.arena_region[1] + 0.1, self.arena_region[3] - step)
                print(f"Height: {self.arena_region[3] - self.arena_region[1]:.3f}")
            
            elif key == ord('c') or key == ord('C'):
                self.arena_region[3] = min(1.0, self.arena_region[3] + step)
                print(f"Height: {self.arena_region[3] - self.arena_region[1]:.3f}")
            
            # R - Reset arena
            elif key == ord('r') or key == ord('R'):
                self.arena_region = self.default_arena.copy()
                print(f"Reset arena to: {self.arena_region}")
        
        # === GRID MODE ===
        elif self.mode == 'grid':
            # W - Increase rows (smaller squares vertically)
            if key == ord('w') or key == ord('W'):
                self.grid_rows += 5
                print(f"Rows: {self.grid_rows} (smaller vertical squares)")
            
            # S - Decrease rows (larger squares vertically)
            elif key == ord('s') or key == ord('S'):
                self.grid_rows = max(8, self.grid_rows - 5)
                print(f"Rows: {self.grid_rows} (larger vertical squares)")
            
            # A - Decrease columns (larger squares horizontally)
            elif key == ord('a') or key == ord('A'):
                self.grid_cols = max(6, self.grid_cols - 5)
                print(f"Cols: {self.grid_cols} (larger horizontal squares)")
            
            # D - Increase columns (smaller squares horizontally)
            elif key == ord('d') or key == ord('D'):
                self.grid_cols += 5
                print(f"Cols: {self.grid_cols} (smaller horizontal squares)")
            
            # I - Fine adjust rows up
            elif key == ord('i') or key == ord('I'):
                self.grid_rows += 1
                print(f"Rows: {self.grid_rows}")
            
            # K - Fine adjust rows down
            elif key == ord('k') or key == ord('K'):
                self.grid_rows = max(8, self.grid_rows - 1)
                print(f"Rows: {self.grid_rows}")
            
            # J - Fine adjust cols down
            elif key == ord('j') or key == ord('J'):
                self.grid_cols = max(6, self.grid_cols - 1)
                print(f"Cols: {self.grid_cols}")
            
            # L - Fine adjust cols up
            elif key == ord('l') or key == ord('L'):
                self.grid_cols += 1
                print(f"Cols: {self.grid_cols}")
            
            # R - Reset grid
            elif key == ord('r') or key == ord('R'):
                self.grid_cols = self.default_cols
                self.grid_rows = self.default_rows
                print(f"Reset grid to: {self.grid_cols}x{self.grid_rows}")
        
        # === COMMON CONTROLS ===
        # SPACE - Save and exit
        if key == ord(' '):
            return 'save'
        
        # ESC - Exit without saving
        elif key == 27:
            return 'exit'
        
        return 'continue'
    
    def run(self, device="127.0.0.1:5555"):
        """Run interactive calibration"""
        print("\n" + "="*60)
        print("Arena Region & Grid Size Calibrator")
        print("="*60)
        print(f"\nCurrent arena: {self.arena_region}")
        print(f"Current grid: {self.grid_cols} cols x {self.grid_rows} rows")
        print(f"\nStarting in {self.mode.upper()} mode")
        print("\nStarting scrcpy capture...")
        
        try:
            # Initialize capture
            self.capture = ScrcpyCapture(
                device=device,
                target_fps=30,
                max_size=1280
            )
            
            self.capture.start()
            self.running = True
            
            print("\n✅ Capture started!")
            print("\n=== Instructions ===")
            print("1. Start in ARENA mode (green border)")
            print("   - Use T/G to move up/down, F/H for left/right")
            print("   - Use Q/E to adjust width, Z/C for height")
            print("   - Hold SHIFT for fine adjustments")
            print("2. Press TAB to switch to GRID mode (cyan border)")
            print("   - Use WASD to adjust grid density (±5)")
            print("   - Use IJKL for fine adjustments (±1)")
            print("3. Press SPACE when satisfied, ESC to cancel\n")
            
            # Main loop
            while self.running:
                try:
                    # Get frame
                    frame = self.capture.capture_frame()
                    
                    if frame is None:
                        print("⚠️  No frame received")
                        break
                    
                    # Draw grid overlay
                    display_frame = self._draw_grid(frame)
                    
                    # Show
                    cv2.imshow("Arena & Grid Calibration", display_frame)
                    
                    # Handle input (with modifiers)
                    key = cv2.waitKeyEx(1)
                    if key != -1:  # Key pressed
                        # Get modifiers from the window
                        # Note: This is a simplified approach
                        action = self._handle_key(key)
                        
                        if action == 'save':
                            print("\n💾 Saving configuration...")
                            if self._save_config():
                                print("✅ Configuration saved successfully!")
                                print(f"   Arena: {self.arena_region}")
                                print(f"   Grid: {self.grid_cols}x{self.grid_rows}")
                                print(f"   File: {self.config_file}")
                            break
                        
                        elif action == 'exit':
                            print("\n❌ Exiting without saving")
                            break
                
                except KeyboardInterrupt:
                    print("\n\n⚠️  Interrupted by user")
                    break
                except Exception as e:
                    print(f"❌ Error in main loop: {e}")
                    import traceback
                    traceback.print_exc()
                    break
        
        finally:
            self.running = False
            cv2.destroyAllWindows()
            
            if self.capture:
                self.capture.stop()
            
            print("\n" + "="*60)
            print("Calibration Complete")
            print("="*60)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Interactive Arena Region & Grid Size Calibrator"
    )
    parser.add_argument(
        '--device',
        default='127.0.0.1:5555',
        help='ADB device address (default: 127.0.0.1:5555)'
    )
    parser.add_argument(
        '--mode',
        choices=['arena', 'grid'],
        default='arena',
        help='Starting mode (default: arena)'
    )
    
    args = parser.parse_args()
    
    # Run calibrator
    calibrator = ArenaGridCalibrator()
    calibrator.mode = args.mode
    calibrator.run(device=args.device)


if __name__ == "__main__":
    main()