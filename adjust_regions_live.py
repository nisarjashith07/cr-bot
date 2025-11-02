"""
Simple Manual Region Adjuster
Adjust detection regions to match your game UI
"""

import cv2
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from capture.scrcpy_capture import ScrcpyCapture
import config


class SimpleRegionAdjuster:
    """
    Simple tool to adjust detection regions
    Shows you exactly what each region captures
    """
    
    def __init__(self):
        # Start with current config values
        self.elixir = list(config.ELIXIR_REGION)
        self.cards = [list(r) for r in config.CARD_REGIONS]
        
        self.current_region = 'elixir'
        self.current_corner = 0  # 0=x1,y1  1=x2,y2
        self.step = 0.005  # How much to move per keypress
        
    def run(self, capture):
        """Interactive adjustment loop"""
        
        print("\n" + "="*70)
        print("REGION ADJUSTMENT TOOL")
        print("="*70)
        print("\nYou'll see boxes on your game showing where detection looks")
        print("\nKEYBOARD CONTROLS:")
        print("  1     = Select Elixir region")
        print("  2-5   = Select Card 1-4 regions")
        print("  TAB   = Switch between corners (top-left / bottom-right)")
        print("  ↑↓←→  = Move selected corner")
        print("  +/-   = Adjust movement speed")
        print("  s     = Save & print values for config.py")
        print("  r     = Reset to defaults")
        print("  q     = Quit")
        print("="*70)
        
        help_shown = True
        
        while True:
            try:
                # Get frame
                frame = capture.capture_frame()
                
                # Draw all regions
                display = self._draw_regions(frame)
                
                # Show instructions on screen
                if help_shown:
                    self._draw_help(display)
                
                cv2.imshow('Region Adjuster - Look at your game!', display)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nQuitting...")
                    break
                    
                elif key == ord('1'):
                    self.current_region = 'elixir'
                    print(f"\n→ Selected: ELIXIR")
                    help_shown = False
                    
                elif key == ord('2'):
                    self.current_region = 'card1'
                    print(f"\n→ Selected: CARD 1")
                    help_shown = False
                    
                elif key == ord('3'):
                    self.current_region = 'card2'
                    print(f"\n→ Selected: CARD 2")
                    help_shown = False
                    
                elif key == ord('4'):
                    self.current_region = 'card3'
                    print(f"\n→ Selected: CARD 3")
                    help_shown = False
                    
                elif key == ord('5'):
                    self.current_region = 'card4'
                    print(f"\n→ Selected: CARD 4")
                    help_shown = False
                    
                elif key == 9:  # TAB
                    self.current_corner = 1 - self.current_corner
                    corner_name = "TOP-LEFT" if self.current_corner == 0 else "BOTTOM-RIGHT"
                    print(f"→ Editing: {corner_name} corner")
                    
                elif key == ord('+') or key == ord('='):
                    self.step = min(0.05, self.step * 1.5)
                    print(f"→ Speed: {self.step:.4f}")
                    
                elif key == ord('-') or key == ord('_'):
                    self.step = max(0.001, self.step / 1.5)
                    print(f"→ Speed: {self.step:.4f}")
                    
                elif key == 82:  # Up arrow
                    self._move(0, -self.step)
                    
                elif key == 84:  # Down arrow
                    self._move(0, self.step)
                    
                elif key == 81:  # Left arrow
                    self._move(-self.step, 0)
                    
                elif key == 83:  # Right arrow
                    self._move(self.step, 0)
                    
                elif key == ord('s'):
                    self._save_config()
                    
                elif key == ord('r'):
                    self._reset()
                    print("\n→ Reset to original config.py values")
                    
                elif key == ord('h'):
                    help_shown = not help_shown
                    
            except Exception as e:
                print(f"\nError: {e}")
                break
        
        cv2.destroyAllWindows()
    
    def _draw_regions(self, frame):
        """Draw all regions on frame"""
        display = frame.copy()
        h, w = display.shape[:2]
        
        # Draw elixir region
        self._draw_single_region(display, self.elixir, 'ELIXIR', 
                                 (255, 0, 255),  # Magenta
                                 self.current_region == 'elixir')
        
        # Draw card regions
        for i, card_region in enumerate(self.cards):
            region_name = f'card{i+1}'
            is_selected = (self.current_region == region_name)
            
            self._draw_single_region(display, card_region, f'CARD {i+1}',
                                    (0, 255, 255),  # Yellow
                                    is_selected)
        
        # Show zoomed preview of selected region
        self._draw_preview(display, frame)
        
        return display
    
    def _draw_single_region(self, display, region, label, color, is_selected):
        """Draw a single region box"""
        h, w = display.shape[:2]
        
        x1 = int(region[0] * w)
        y1 = int(region[1] * h)
        x2 = int(region[2] * w)
        y2 = int(region[3] * h)
        
        # Make selected region more visible
        thickness = 4 if is_selected else 2
        
        # Draw rectangle
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
        
        # Draw corner markers if selected
        if is_selected:
            # Top-left corner
            tl_color = (0, 255, 0) if self.current_corner == 0 else (255, 255, 255)
            cv2.circle(display, (x1, y1), 10, tl_color, -1)
            cv2.circle(display, (x1, y1), 12, (0, 0, 0), 2)
            
            # Bottom-right corner
            br_color = (0, 255, 0) if self.current_corner == 1 else (255, 255, 255)
            cv2.circle(display, (x2, y2), 10, br_color, -1)
            cv2.circle(display, (x2, y2), 12, (0, 0, 0), 2)
        
        # Label
        label_color = (0, 255, 0) if is_selected else color
        cv2.putText(display, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)
    
    def _draw_preview(self, display, original_frame):
        """Show zoomed preview of selected region"""
        h, w = display.shape[:2]
        
        # Get current region
        if self.current_region == 'elixir':
            region = self.elixir
            label = 'ELIXIR'
        else:
            card_idx = int(self.current_region[-1]) - 1
            region = self.cards[card_idx]
            label = self.current_region.upper()
        
        # Extract region
        x1 = int(region[0] * w)
        y1 = int(region[1] * h)
        x2 = int(region[2] * w)
        y2 = int(region[3] * h)
        
        # Ensure valid region
        if x2 <= x1 or y2 <= y1:
            return
        
        region_img = original_frame[y1:y2, x1:x2]
        
        if region_img.size == 0:
            return
        
        # Scale up 3x
        scale = 3
        zoomed = cv2.resize(region_img, None, fx=scale, fy=scale, 
                           interpolation=cv2.INTER_NEAREST)
        
        zh, zw = zoomed.shape[:2]
        
        # Position in top-right corner
        margin = 20
        paste_x = w - zw - margin
        paste_y = margin + 40
        
        # Draw background
        cv2.rectangle(display, 
                     (paste_x - 5, paste_y - 35),
                     (paste_x + zw + 5, paste_y + zh + 5),
                     (0, 0, 0), -1)
        
        # Draw border
        cv2.rectangle(display, 
                     (paste_x - 5, paste_y - 35),
                     (paste_x + zw + 5, paste_y + zh + 5),
                     (0, 255, 0), 2)
        
        # Paste zoomed region
        if paste_y + zh < h and paste_x + zw < w:
            display[paste_y:paste_y+zh, paste_x:paste_x+zw] = zoomed
        
        # Label
        cv2.putText(display, f"{label} (3x)", 
                   (paste_x, paste_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    def _draw_help(self, display):
        """Draw help text on screen"""
        help_lines = [
            f"Selected: {self.current_region.upper()}",
            f"Corner: {'TOP-LEFT' if self.current_corner == 0 else 'BOTTOM-RIGHT'}",
            f"Speed: {self.step:.4f}",
            "",
            "1-5: Select | TAB: Corner",
            "Arrows: Move | +/-: Speed",
            "S: Save | R: Reset | Q: Quit"
        ]
        
        y = 40
        for line in help_lines:
            cv2.putText(display, line, (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 25
    
    def _move(self, dx, dy):
        """Move the selected corner"""
        # Get current region
        if self.current_region == 'elixir':
            region = self.elixir
        else:
            card_idx = int(self.current_region[-1]) - 1
            region = self.cards[card_idx]
        
        # Move the appropriate corner
        if self.current_corner == 0:  # Top-left (x1, y1)
            region[0] = max(0.0, min(region[2] - 0.01, region[0] + dx))
            region[1] = max(0.0, min(region[3] - 0.01, region[1] + dy))
        else:  # Bottom-right (x2, y2)
            region[2] = max(region[0] + 0.01, min(1.0, region[2] + dx))
            region[3] = max(region[1] + 0.01, min(1.0, region[3] + dy))
    
    def _reset(self):
        """Reset to config defaults"""
        self.elixir = list(config.ELIXIR_REGION)
        self.cards = [list(r) for r in config.CARD_REGIONS]
    
    def _save_config(self):
        """Print new config values"""
        print("\n" + "="*70)
        print("COPY THESE VALUES TO config.py")
        print("="*70)
        print()
        print("# Elixir region (normalized 0-1 coordinates)")
        print(f"ELIXIR_REGION = ({self.elixir[0]:.3f}, {self.elixir[1]:.3f}, "
              f"{self.elixir[2]:.3f}, {self.elixir[3]:.3f})")
        print()
        print("# Card regions")
        print("CARD_REGIONS = [")
        for i, card in enumerate(self.cards):
            print(f"    ({card[0]:.3f}, {card[1]:.3f}, {card[2]:.3f}, {card[3]:.3f}),  # Card {i+1}")
        print("]")
        print()
        print("="*70)


def main():
    """Run the adjuster"""
    print("\n" + "="*70)
    print("MANUAL REGION ADJUSTER")
    print("="*70)
    print("\nMake sure:")
    print("  1. BlueStacks is running")
    print("  2. Clash Royale is open")
    print("  3. You're in a match (so we can see elixir and cards)")
    print()
    
    ready = input("Ready? (y/n): ").strip().lower()
    if ready != 'y':
        print("Cancelled")
        return
    
    print("\nStarting scrcpy capture...")
    
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=30,
        max_size=config.SCRCPY_MAX_SIZE
    )
    
    try:
        capture.start()
        print("✅ Capture started")
        
        import time
        time.sleep(2)
        
        adjuster = SimpleRegionAdjuster()
        adjuster.run(capture)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        print("\nDone!")


if __name__ == "__main__":
    main()