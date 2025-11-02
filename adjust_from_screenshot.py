"""
Adjust regions using a screenshot
Use this if live capture isn't working
"""

import cv2
import numpy as np


class ScreenshotRegionAdjuster:
    """Adjust regions using a saved screenshot"""
    
    def __init__(self, screenshot_path):
        self.img = cv2.imread(screenshot_path)
        if self.img is None:
            raise ValueError(f"Could not load image: {screenshot_path}")
        
        h, w = self.img.shape[:2]
        print(f"Loaded screenshot: {w}x{h}")
        
        # Initialize regions (normalized coordinates)
        # Starting positions - adjust these to roughly match your UI
        self.elixir = [0.88, 0.90, 0.98, 0.98]
        self.cards = [
            [0.12, 0.88, 0.24, 0.98],  # Card 1
            [0.29, 0.88, 0.41, 0.98],  # Card 2
            [0.46, 0.88, 0.58, 0.98],  # Card 3
            [0.63, 0.88, 0.75, 0.98],  # Card 4
        ]
        
        self.current_region = 'elixir'
        self.current_corner = 0
        self.step = 0.005
    
    def run(self):
        """Run interactive adjustment"""
        print("\n" + "="*70)
        print("SCREENSHOT REGION ADJUSTER")
        print("="*70)
        print("\nControls:")
        print("  1-5   : Select region")
        print("  TAB   : Switch corner")
        print("  WASD  : Move corner (W=up, S=down, A=left, D=right)")
        print("  +/-   : Speed")
        print("  x     : Save values")
        print("  q     : Quit")
        print("="*70)
        
        while True:
            display = self._draw()
            cv2.imshow('Adjust Regions on Screenshot', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('1'):
                self.current_region = 'elixir'
                print("\n→ ELIXIR")
            elif key == ord('2'):
                self.current_region = 'card1'
                print("\n→ CARD 1")
            elif key == ord('3'):
                self.current_region = 'card2'
                print("\n→ CARD 2")
            elif key == ord('4'):
                self.current_region = 'card3'
                print("\n→ CARD 3")
            elif key == ord('5'):
                self.current_region = 'card4'
                print("\n→ CARD 4")
            elif key == 9:  # TAB
                self.current_corner = 1 - self.current_corner
                corner = "TOP-LEFT" if self.current_corner == 0 else "BOTTOM-RIGHT"
                print(f"→ {corner}")
            elif key == ord('+') or key == ord('='):
                self.step = min(0.05, self.step * 1.5)
                print(f"→ Speed: {self.step:.4f}")
            elif key == ord('-'):
                self.step = max(0.001, self.step / 1.5)
                print(f"→ Speed: {self.step:.4f}")
            elif key == 82:  # Up
                self._move(0, -self.step)
            elif key == 84:  # Down
                self._move(0, self.step)
            elif key == 81:  # Left
                self._move(-self.step, 0)
            elif key == 83:  # Right
                self._move(self.step, 0)
            elif key == ord('s'):
                self._save()
        
        cv2.destroyAllWindows()
    
    def _draw(self):
        """Draw regions on image"""
        display = self.img.copy()
        h, w = display.shape[:2]
        
        # Draw elixir
        self._draw_region(display, self.elixir, 'ELIXIR', (255, 0, 255),
                         self.current_region == 'elixir')
        
        # Draw cards
        for i, card in enumerate(self.cards):
            is_selected = (self.current_region == f'card{i+1}')
            self._draw_region(display, card, f'CARD {i+1}', (0, 255, 255), is_selected)
        
        # Info text
        info = [
            f"Region: {self.current_region.upper()}",
            f"Corner: {'TOP-LEFT' if self.current_corner == 0 else 'BOTTOM-RIGHT'}",
            f"Speed: {self.step:.4f}"
        ]
        
        for i, text in enumerate(info):
            cv2.putText(display, text, (10, 30 + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show zoomed preview
        self._draw_preview(display)
        
        return display
    
    def _draw_region(self, display, region, label, color, is_selected):
        """Draw a region box"""
        h, w = display.shape[:2]
        
        x1 = int(region[0] * w)
        y1 = int(region[1] * h)
        x2 = int(region[2] * w)
        y2 = int(region[3] * h)
        
        thickness = 4 if is_selected else 2
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
        
        if is_selected:
            # Corner markers
            tl_color = (0, 255, 0) if self.current_corner == 0 else (255, 255, 255)
            br_color = (0, 255, 0) if self.current_corner == 1 else (255, 255, 255)
            
            cv2.circle(display, (x1, y1), 8, tl_color, -1)
            cv2.circle(display, (x2, y2), 8, br_color, -1)
        
        cv2.putText(display, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def _draw_preview(self, display):
        """Show 3x zoom of selected region"""
        h, w = display.shape[:2]
        
        if self.current_region == 'elixir':
            region = self.elixir
        else:
            idx = int(self.current_region[-1]) - 1
            region = self.cards[idx]
        
        x1 = int(region[0] * w)
        y1 = int(region[1] * h)
        x2 = int(region[2] * w)
        y2 = int(region[3] * h)
        
        if x2 <= x1 or y2 <= y1:
            return
        
        crop = self.img[y1:y2, x1:x2]
        if crop.size == 0:
            return
        
        zoomed = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        zh, zw = zoomed.shape[:2]
        
        # Position in bottom-right
        px = w - zw - 20
        py = h - zh - 20
        
        if py > 0 and px > 0:
            # Background
            cv2.rectangle(display, (px-5, py-5), (px+zw+5, py+zh+5), (0, 0, 0), -1)
            # Zoomed image
            display[py:py+zh, px:px+zw] = zoomed
            # Border
            cv2.rectangle(display, (px-5, py-5), (px+zw+5, py+zh+5), (0, 255, 0), 2)
    
    def _move(self, dx, dy):
        """Move selected corner"""
        if self.current_region == 'elixir':
            region = self.elixir
        else:
            idx = int(self.current_region[-1]) - 1
            region = self.cards[idx]
        
        if self.current_corner == 0:  # Top-left
            region[0] = max(0.0, min(region[2] - 0.01, region[0] + dx))
            region[1] = max(0.0, min(region[3] - 0.01, region[1] + dy))
        else:  # Bottom-right
            region[2] = max(region[0] + 0.01, min(1.0, region[2] + dx))
            region[3] = max(region[1] + 0.01, min(1.0, region[3] + dy))
    
    def _save(self):
        """Print values"""
        print("\n" + "="*70)
        print("COPY TO config.py")
        print("="*70)
        print(f"\nELIXIR_REGION = ({self.elixir[0]:.3f}, {self.elixir[1]:.3f}, "
              f"{self.elixir[2]:.3f}, {self.elixir[3]:.3f})")
        print("\nCARD_REGIONS = [")
        for i, card in enumerate(self.cards):
            print(f"    ({card[0]:.3f}, {card[1]:.3f}, {card[2]:.3f}, {card[3]:.3f}),  # Card {i+1}")
        print("]")
        print("="*70)


def main():
    """Run from a screenshot"""
    import sys
    
    if len(sys.argv) < 2:
        print("\nUsage: python adjust_from_screenshot.py <screenshot.png>")
        print("\nSteps:")
        print("  1. Take a screenshot of Clash Royale in a match")
        print("  2. Save it as 'game_screenshot.png'")
        print("  3. Run: python adjust_from_screenshot.py game_screenshot.png")
        return
    
    screenshot = sys.argv[1]
    
    try:
        adjuster = ScreenshotRegionAdjuster(screenshot)
        adjuster.run()
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()