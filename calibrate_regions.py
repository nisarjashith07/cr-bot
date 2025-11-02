"""
Interactive Region Calibrator for Clash Royale Bot
Run this to calibrate detection regions visually
"""

import cv2
import numpy as np
from capture.scrcpy_capture import ScrcpyCapture
import config


class RegionCalibrator:
    """Interactive tool to calibrate detection regions"""
    
    def __init__(self):
        self.current_region = 'elixir'
        self.regions = {
            'elixir': list(config.ELIXIR_REGION),
            'card1': list(config.CARD_REGIONS[0]),
            'card2': list(config.CARD_REGIONS[1]),
            'card3': list(config.CARD_REGIONS[2]),
            'card4': list(config.CARD_REGIONS[3]),
        }
        self.selected_corner = None  # 'tl' or 'br' (top-left or bottom-right)
        self.adjustment_speed = 0.01
        
    def calibrate(self, capture):
        """
        Interactive calibration mode
        
        Controls:
        - 1-5: Switch between regions (1=elixir, 2-5=cards)
        - Arrow keys: Move selected corner
        - Tab: Switch between corners (top-left, bottom-right)
        - +/-: Increase/decrease adjustment speed
        - s: Save and print config
        - r: Reset to defaults
        - q: Quit
        """
        print("\n" + "="*70)
        print("REGION CALIBRATION MODE")
        print("="*70)
        print("\nControls:")
        print("  1-5: Select region (1=Elixir, 2-5=Cards)")
        print("  TAB: Switch between top-left and bottom-right corners")
        print("  Arrow Keys: Move selected corner")
        print("  +/-: Adjust speed (current: {:.3f})".format(self.adjustment_speed))
        print("  s: Save and print new config values")
        print("  r: Reset to defaults")
        print("  q: Quit")
        print("-"*70)
        
        self.selected_corner = 'tl'  # Start with top-left
        
        while True:
            try:
                frame = capture.capture_frame()
                vis_frame = self._draw_regions(frame)
                
                cv2.imshow("Region Calibration", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_config()
                elif key == ord('r'):
                    self._reset_defaults()
                elif key == ord('1'):
                    self.current_region = 'elixir'
                    print(f"Selected: Elixir region")
                elif key == ord('2'):
                    self.current_region = 'card1'
                    print(f"Selected: Card 1 region")
                elif key == ord('3'):
                    self.current_region = 'card2'
                    print(f"Selected: Card 2 region")
                elif key == ord('4'):
                    self.current_region = 'card3'
                    print(f"Selected: Card 3 region")
                elif key == ord('5'):
                    self.current_region = 'card4'
                    print(f"Selected: Card 4 region")
                elif key == 9:  # Tab
                    self.selected_corner = 'br' if self.selected_corner == 'tl' else 'tl'
                    corner_name = "Top-Left" if self.selected_corner == 'tl' else "Bottom-Right"
                    print(f"Editing: {corner_name} corner")
                elif key == ord('+') or key == ord('='):
                    self.adjustment_speed = min(0.05, self.adjustment_speed + 0.005)
                    print(f"Speed: {self.adjustment_speed:.3f}")
                elif key == ord('-') or key == ord('_'):
                    self.adjustment_speed = max(0.001, self.adjustment_speed - 0.005)
                    print(f"Speed: {self.adjustment_speed:.3f}")
                elif key == 82 or key == 0:  # Up arrow
                    self._adjust_region(0, -self.adjustment_speed)
                elif key == 84 or key == 1:  # Down arrow
                    self._adjust_region(0, self.adjustment_speed)
                elif key == 81 or key == 2:  # Left arrow
                    self._adjust_region(-self.adjustment_speed, 0)
                elif key == 83 or key == 3:  # Right arrow
                    self._adjust_region(self.adjustment_speed, 0)
                    
            except Exception as e:
                print(f"Error: {e}")
                break
        
        cv2.destroyAllWindows()
    
    def _draw_regions(self, frame):
        """Draw all regions with current selection highlighted"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw all regions
        for name, region in self.regions.items():
            x1 = int(region[0] * w)
            y1 = int(region[1] * h)
            x2 = int(region[2] * w)
            y2 = int(region[3] * h)
            
            # Choose color
            if name == self.current_region:
                color = (0, 255, 0)  # Green for selected
                thickness = 3
            else:
                color = (0, 165, 255)  # Orange for others
                thickness = 2
            
            # Draw rectangle
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw corner markers for selected region
            if name == self.current_region:
                # Top-left corner
                tl_color = (255, 255, 0) if self.selected_corner == 'tl' else (255, 255, 255)
                cv2.circle(vis_frame, (x1, y1), 8, tl_color, -1)
                cv2.circle(vis_frame, (x1, y1), 10, (0, 0, 0), 2)
                
                # Bottom-right corner
                br_color = (255, 255, 0) if self.selected_corner == 'br' else (255, 255, 255)
                cv2.circle(vis_frame, (x2, y2), 8, br_color, -1)
                cv2.circle(vis_frame, (x2, y2), 10, (0, 0, 0), 2)
            
            # Label
            label = name.upper()
            cv2.putText(vis_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show actual region content (zoomed)
            if name == self.current_region:
                region_img = frame[y1:y2, x1:x2]
                if region_img.size > 0:
                    # Scale up for better visibility
                    scale = 3
                    zoomed = cv2.resize(region_img, None, fx=scale, fy=scale, 
                                       interpolation=cv2.INTER_NEAREST)
                    
                    # Position in top-left of screen
                    zoom_h, zoom_w = zoomed.shape[:2]
                    if zoom_h > 0 and zoom_w > 0:
                        paste_y = 50
                        paste_x = 50
                        
                        # Create background
                        cv2.rectangle(vis_frame, 
                                    (paste_x - 5, paste_y - 30),
                                    (paste_x + zoom_w + 5, paste_y + zoom_h + 5),
                                    (0, 0, 0), -1)
                        
                        # Paste zoomed region
                        if paste_y + zoom_h < h and paste_x + zoom_w < w:
                            vis_frame[paste_y:paste_y+zoom_h, paste_x:paste_x+zoom_w] = zoomed
                        
                        # Label
                        cv2.putText(vis_frame, f"{label} (3x zoom)", 
                                   (paste_x, paste_y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw instructions
        instructions = [
            f"Region: {self.current_region.upper()}",
            f"Corner: {('Top-Left' if self.selected_corner == 'tl' else 'Bottom-Right')}",
            f"Speed: {self.adjustment_speed:.3f}",
            "",
            "1-5: Select | TAB: Corner",
            "Arrows: Move | +/-: Speed",
            "S: Save | R: Reset | Q: Quit"
        ]
        
        y_offset = h - 180
        for i, text in enumerate(instructions):
            cv2.putText(vis_frame, text, (10, y_offset + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame
    
    def _adjust_region(self, dx, dy):
        """Adjust the selected corner of current region"""
        region = self.regions[self.current_region]
        
        if self.selected_corner == 'tl':
            # Adjust top-left (x1, y1)
            region[0] = max(0.0, min(region[2] - 0.01, region[0] + dx))
            region[1] = max(0.0, min(region[3] - 0.01, region[1] + dy))
        else:
            # Adjust bottom-right (x2, y2)
            region[2] = max(region[0] + 0.01, min(1.0, region[2] + dx))
            region[3] = max(region[1] + 0.01, min(1.0, region[3] + dy))
    
    def _reset_defaults(self):
        """Reset to default config values"""
        self.regions = {
            'elixir': list(config.ELIXIR_REGION),
            'card1': list(config.CARD_REGIONS[0]),
            'card2': list(config.CARD_REGIONS[1]),
            'card3': list(config.CARD_REGIONS[2]),
            'card4': list(config.CARD_REGIONS[3]),
        }
        print("Reset to default values")
    
    def _save_config(self):
        """Print new config values"""
        print("\n" + "="*70)
        print("CALIBRATED REGIONS - Copy to config.py")
        print("="*70)
        print(f"\nELIXIR_REGION = {tuple(self.regions['elixir'])}")
        print(f"\nCARD_REGIONS = [")
        print(f"    {tuple(self.regions['card1'])},  # Card 1")
        print(f"    {tuple(self.regions['card2'])},  # Card 2")
        print(f"    {tuple(self.regions['card3'])},  # Card 3")
        print(f"    {tuple(self.regions['card4'])},  # Card 4")
        print(f"]")
        print("="*70)


def main():
    """Run the calibrator"""
    print("\n" + "="*70)
    print("CLASH ROYALE BOT - REGION CALIBRATOR")
    print("="*70)
    print("\nStarting scrcpy capture...")
    
    capture = ScrcpyCapture(
        device=config.ADB_DEVICE,
        target_fps=30,
        max_size=config.SCRCPY_MAX_SIZE
    )
    
    try:
        capture.start()
        print("✓ Capture started")
        
        import time
        time.sleep(2)  # Let it stabilize
        
        calibrator = RegionCalibrator()
        calibrator.calibrate(capture)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        print("\nDone!")


if __name__ == "__main__":
    main()