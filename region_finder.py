"""
Interactive Region Finder Tool for Match End Detection
LIVE MODE - Works directly with scrcpy capture during gameplay!

Controls:
    WASD - Move CENTER TEXT region (where "WINNER!" or "VS" appears)
    IJKL - Move BOTTOM PLATFORM region (where your towers are)
    Q/E - Increase/Decrease CENTER region height
    U/O - Increase/Decrease BOTTOM region height
    R - Reset to defaults
    F - Freeze current frame (to fine-tune on a match end screen)
    SPACE - Unfreeze (back to live view)
    S - Save current positions
    ESC - Quit

The tool will show you:
1. CENTER TEXT region (cyan box) - should cover "WINNER!" or "VS" text
2. BOTTOM PLATFORM region (green box) - should cover your blue towers at bottom
3. Color detection masks in real-time
"""

import cv2
import numpy as np
import json
import sys
import os
from datetime import datetime
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

class LiveRegionFinder:
    def __init__(self):
        # Default regions (as percentages of image size)
        self.center_region = {
            'y_start': 0.35,  # Start at 35% down from top
            'y_end': 0.55,    # End at 55% down from top
            'x_start': 0.25,  # Start at 25% from left
            'x_end': 0.75     # End at 75% from left
        }
        
        self.bottom_region = {
            'y_start': 0.55,  # Start at 55% down from top
            'y_end': 0.75,    # End at 75% down from top
            'x_start': 0.15,  # Start at 15% from left
            'x_end': 0.85     # End at 85% from left
        }
        
        # Movement speed
        self.move_step = 0.02  # 2% of image size per keypress
        self.size_step = 0.02  # 2% size change per keypress
        
        # Color ranges for detection (will be adjustable)
        # "WINNER!" text is BRIGHT CYAN
        self.cyan_range = {
            'lower': np.array([85, 100, 180]),   # Cyan text (adjustable)
            'upper': np.array([100, 255, 255])
        }
        
        # White text
        self.white_range = {
            'lower': np.array([0, 0, 180]),
            'upper': np.array([180, 40, 255])
        }
        
        # Adjustable parameters
        self.adjust_mode = None  # 'cyan_h', 'cyan_s', 'cyan_v', etc.
        self.color_adjust_step = 5
        
        self.blue_range = {
            'lower': np.array([90, 40, 60]),
            'upper': np.array([120, 255, 255])
        }
        
        self.gold_range = {
            'lower': np.array([15, 100, 150]),
            'upper': np.array([35, 255, 255])
        }
        
        self.pink_range = {
            'lower': np.array([135, 40, 60]),
            'upper': np.array([175, 255, 255])
        }
        
        # Initialize direct scrcpy capture (no MCC)
        print("🎮 Initializing direct scrcpy capture...")
        
        # Import ScrcpyCapture directly
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ai'))
        from capture.scrcpy_capture import ScrcpyCapture
        import config
        
        self.capture = ScrcpyCapture(device=config.ADB_DEVICE)
        self.capture.start()
        
        print("⏳ Waiting for capture to start...")
        time.sleep(3)
        
        # Get initial frame
        self.current_frame = None
        self.frozen_frame = None
        self.is_frozen = False
        
        print("📷 Attempting to capture first frame...")
        for i in range(20):  # Try 20 times
            frame = self.capture.capture_frame()
            if frame is not None and frame.size > 0:
                self.current_frame = frame
                print(f"✅ Got frame on attempt {i+1}")
                break
            time.sleep(0.3)
        
        if self.current_frame is None:
            raise Exception("Could not get frame from scrcpy! Make sure scrcpy window is visible.")
        
        self.h, self.w = self.current_frame.shape[:2]
        print(f"✅ Capture started! Resolution: {self.w}x{self.h}")
        
        # Create windows
        cv2.namedWindow('Live Region Finder', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Live Region Finder', 1200, 800)
        cv2.namedWindow('Color Masks', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Color Masks', 800, 600)
    
    def get_region_pixels(self, region_config):
        """Convert percentage-based region to pixel coordinates"""
        return {
            'y1': int(self.h * region_config['y_start']),
            'y2': int(self.h * region_config['y_end']),
            'x1': int(self.w * region_config['x_start']),
            'x2': int(self.w * region_config['x_end'])
        }
    
    def move_center_region(self, dy, dx):
        """Move center text region"""
        height = self.center_region['y_end'] - self.center_region['y_start']
        width = self.center_region['x_end'] - self.center_region['x_start']
        
        self.center_region['y_start'] = max(0, min(1 - height, self.center_region['y_start'] + dy))
        self.center_region['y_end'] = self.center_region['y_start'] + height
        
        self.center_region['x_start'] = max(0, min(1 - width, self.center_region['x_start'] + dx))
        self.center_region['x_end'] = self.center_region['x_start'] + width
    
    def move_bottom_region(self, dy, dx):
        """Move bottom platform region"""
        height = self.bottom_region['y_end'] - self.bottom_region['y_start']
        width = self.bottom_region['x_end'] - self.bottom_region['x_start']
        
        self.bottom_region['y_start'] = max(0, min(1 - height, self.bottom_region['y_start'] + dy))
        self.bottom_region['y_end'] = self.bottom_region['y_start'] + height
        
        self.bottom_region['x_start'] = max(0, min(1 - width, self.bottom_region['x_start'] + dx))
        self.bottom_region['x_end'] = self.bottom_region['x_start'] + width
    
    def resize_center_region(self, dh):
        """Change height of center region"""
        height = self.center_region['y_end'] - self.center_region['y_start']
        new_height = max(0.1, min(0.8, height + dh))
        
        # Keep center point the same
        center_y = (self.center_region['y_start'] + self.center_region['y_end']) / 2
        self.center_region['y_start'] = max(0, center_y - new_height / 2)
        self.center_region['y_end'] = min(1, center_y + new_height / 2)
    
    def resize_bottom_region(self, dh):
        """Change height of bottom region"""
        height = self.bottom_region['y_end'] - self.bottom_region['y_start']
        new_height = max(0.1, min(0.8, height + dh))
        
        # Keep center point the same
        center_y = (self.bottom_region['y_start'] + self.bottom_region['y_end']) / 2
        self.bottom_region['y_start'] = max(0, center_y - new_height / 2)
        self.bottom_region['y_end'] = min(1, center_y + new_height / 2)
    
    def detect_colors_in_region(self, frame, region_pixels):
        """Detect colors in a region and return stats"""
        y1, y2, x1, x2 = region_pixels['y1'], region_pixels['y2'], region_pixels['x1'], region_pixels['x2']
        
        if y2 <= y1 or x2 <= x1:
            return {}
        
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return {}
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Detect different colors
        cyan_mask = cv2.inRange(hsv, self.cyan_range['lower'], self.cyan_range['upper'])
        white_mask = cv2.inRange(hsv, self.white_range['lower'], self.white_range['upper'])
        blue_mask = cv2.inRange(hsv, self.blue_range['lower'], self.blue_range['upper'])
        gold_mask = cv2.inRange(hsv, self.gold_range['lower'], self.gold_range['upper'])
        pink_mask = cv2.inRange(hsv, self.pink_range['lower'], self.pink_range['upper'])
        
        total_pixels = cyan_mask.size
        
        return {
            'cyan': cv2.countNonZero(cyan_mask) / total_pixels if total_pixels > 0 else 0,
            'white': cv2.countNonZero(white_mask) / total_pixels if total_pixels > 0 else 0,
            'blue': cv2.countNonZero(blue_mask) / total_pixels if total_pixels > 0 else 0,
            'gold': cv2.countNonZero(gold_mask) / total_pixels if total_pixels > 0 else 0,
            'pink': cv2.countNonZero(pink_mask) / total_pixels if total_pixels > 0 else 0,
            'masks': {
                'cyan': cyan_mask,
                'white': white_mask,
                'blue': blue_mask,
                'gold': gold_mask,
                'pink': pink_mask
            }
        }
    
    def draw_visualization(self, frame):
        """Draw the regions and detection results"""
        vis = frame.copy()
        
        # Get pixel coordinates
        center_px = self.get_region_pixels(self.center_region)
        bottom_px = self.get_region_pixels(self.bottom_region)
        
        # Detect colors
        center_stats = self.detect_colors_in_region(frame, center_px)
        bottom_stats = self.detect_colors_in_region(frame, bottom_px)
        
        # Draw center region (CYAN)
        cv2.rectangle(vis, 
                     (center_px['x1'], center_px['y1']),
                     (center_px['x2'], center_px['y2']),
                     (255, 255, 0), 3)  # Cyan
        cv2.putText(vis, "CENTER (WASD)", 
                   (center_px['x1'], center_px['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Draw bottom region (GREEN)
        cv2.rectangle(vis,
                     (bottom_px['x1'], bottom_px['y1']),
                     (bottom_px['x2'], bottom_px['y2']),
                     (0, 255, 0), 3)  # Green
        cv2.putText(vis, "BOTTOM (IJKL)", 
                   (bottom_px['x1'], bottom_px['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Create info panel
        info_height = 400  # Increased for color adjustment info
        info_panel = np.zeros((info_height, self.w, 3), dtype=np.uint8)
        
        y_pos = 30
        
        # Title
        title = "🎮 LIVE REGION FINDER" + (" [FROZEN]" if self.is_frozen else " [LIVE]")
        cv2.putText(info_panel, title,
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y_pos += 40
        
        # Center region stats
        cv2.putText(info_panel, f"CENTER (WASD to move, Q/E to resize) - For 'WINNER!' text:",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y_pos += 25
        
        if center_stats:
            cv2.putText(info_panel, 
                       f"  Cyan: {center_stats['cyan']:.4f}  White: {center_stats['white']:.4f}  "
                       f"Pink: {center_stats['pink']:.4f}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 25
            
            # Recommendation
            if center_stats['cyan'] > 0.005 or center_stats['white'] > 0.05:
                cv2.putText(info_panel, "  ✓ GOOD - Text detected! (cyan or white)",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(info_panel, "  ✗ Move to cover 'WINNER!' or 'VS' text (wait for match end)",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        y_pos += 35
        
        # Bottom region stats
        cv2.putText(info_panel, f"BOTTOM (IJKL to move, U/O to resize) - For your towers:",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_pos += 25
        
        if bottom_stats:
            cv2.putText(info_panel,
                       f"  Blue: {bottom_stats['blue']:.4f}  Gold: {bottom_stats['gold']:.4f}  "
                       f"Pink: {bottom_stats['pink']:.4f}",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 25
            
            # Recommendation
            if bottom_stats['blue'] > 0.02 or bottom_stats['gold'] > 0.02:
                cv2.putText(info_panel, "  ✓ GOOD - Your towers detected! (blue or gold)",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(info_panel, "  ✗ Move to cover your blue towers at bottom (when you win)",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        y_pos += 35
        
        # Match result prediction
        cv2.line(info_panel, (0, y_pos - 10), (self.w, y_pos - 10), (100, 100, 100), 1)
        
        match_ended = (center_stats and (center_stats['cyan'] > 0.005 or center_stats['white'] > 0.05))
        is_victory = bottom_stats and (bottom_stats['blue'] > 0.02 or bottom_stats['gold'] > 0.02)
        is_defeat = bottom_stats and (bottom_stats['pink'] > 0.02 or bottom_stats['blue'] < 0.01)
        
        if match_ended:
            cv2.putText(info_panel, "🏁 MATCH ENDED DETECTED!",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y_pos += 30
            
            if is_victory:
                cv2.putText(info_panel, "  → Result: VICTORY 🏆",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            elif is_defeat:
                cv2.putText(info_panel, "  → Result: DEFEAT 💀",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(info_panel, "  → Result: UNCERTAIN (adjust bottom region)",
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        else:
            cv2.putText(info_panel, "⏳ Waiting for match end screen...",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        y_pos += 35
        
        # Color adjustment info
        cv2.line(info_panel, (0, y_pos - 10), (self.w, y_pos - 10), (100, 100, 100), 1)
        cv2.putText(info_panel, f"COLOR ADJUSTMENT: 1-6 to select, +/- to adjust",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        y_pos += 20
        
        cv2.putText(info_panel, 
                   f"Cyan: H[{self.cyan_range['lower'][0]}-{self.cyan_range['upper'][0]}] "
                   f"S[{self.cyan_range['lower'][1]}-{self.cyan_range['upper'][1]}] "
                   f"V[{self.cyan_range['lower'][2]}-{self.cyan_range['upper'][2]}]",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        y_pos += 20
        
        if self.adjust_mode:
            cv2.putText(info_panel, f">>> Adjusting: {self.adjust_mode} (use +/- keys) >>>",
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        y_pos += 15
        
        # Controls
        cv2.line(info_panel, (0, y_pos - 10), (self.w, y_pos - 10), (100, 100, 100), 1)
        cv2.putText(info_panel, "F=Freeze | SPACE=Unfreeze | R=Reset | S=Save | ESC=Quit",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_pos += 25
        cv2.putText(info_panel, "1-6=Adjust color ranges | +=Increase | -=Decrease",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        y_pos += 25
        cv2.putText(info_panel, "TIP: Freeze on 'WINNER!' screen, adjust cyan range until text is white!",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        
        # Combine
        result = np.vstack([vis, info_panel])
        
        # Create mask visualization
        if center_stats and 'masks' in center_stats:
            mask_vis = np.zeros_like(frame)
            
            # Center region masks (cyan + white)
            cy1, cy2, cx1, cx2 = center_px['y1'], center_px['y2'], center_px['x1'], center_px['x2']
            if cy2 > cy1 and cx2 > cx1:
                cyan_colored = cv2.cvtColor(center_stats['masks']['cyan'], cv2.COLOR_GRAY2BGR)
                cyan_colored[:, :, 0] = center_stats['masks']['cyan']
                cyan_colored[:, :, 1] = center_stats['masks']['cyan']
                mask_vis[cy1:cy2, cx1:cx2] = cyan_colored
                
                white_colored = cv2.cvtColor(center_stats['masks']['white'], cv2.COLOR_GRAY2BGR)
                white_colored[:, :] = center_stats['masks']['white'][:, :, np.newaxis]
                mask_vis[cy1:cy2, cx1:cx2] = cv2.addWeighted(
                    mask_vis[cy1:cy2, cx1:cx2], 1, white_colored, 0.7, 0)
            
            # Bottom region masks (blue + gold + pink)
            by1, by2, bx1, bx2 = bottom_px['y1'], bottom_px['y2'], bottom_px['x1'], bottom_px['x2']
            if by2 > by1 and bx2 > bx1:
                # Blue
                blue_colored = cv2.cvtColor(bottom_stats['masks']['blue'], cv2.COLOR_GRAY2BGR)
                blue_colored[:, :, 0] = bottom_stats['masks']['blue']
                mask_vis[by1:by2, bx1:bx2] = blue_colored
                
                # Gold
                gold_colored = cv2.cvtColor(bottom_stats['masks']['gold'], cv2.COLOR_GRAY2BGR)
                gold_colored[:, :, 1] = bottom_stats['masks']['gold']
                gold_colored[:, :, 2] = bottom_stats['masks']['gold']
                mask_vis[by1:by2, bx1:bx2] = cv2.addWeighted(
                    mask_vis[by1:by2, bx1:bx2], 1, gold_colored, 1, 0)
                
                # Pink
                pink_colored = cv2.cvtColor(bottom_stats['masks']['pink'], cv2.COLOR_GRAY2BGR)
                pink_colored[:, :, 1] = bottom_stats['masks']['pink'] // 2
                pink_colored[:, :, 2] = bottom_stats['masks']['pink']
                mask_vis[by1:by2, bx1:bx2] = cv2.addWeighted(
                    mask_vis[by1:by2, bx1:bx2], 1, pink_colored, 1, 0)
            
            return result, mask_vis
        
        return result, None
    
    def save_positions(self):
        """Save current region positions AND color ranges to file"""
        config = {
            'center_region': self.center_region,
            'bottom_region': self.bottom_region,
            'color_ranges': {
                'cyan_range': {
                    'lower': self.cyan_range['lower'].tolist(),
                    'upper': self.cyan_range['upper'].tolist()
                },
                'white_range': {
                    'lower': self.white_range['lower'].tolist(),
                    'upper': self.white_range['upper'].tolist()
                },
                'blue_range': {
                    'lower': self.blue_range['lower'].tolist(),
                    'upper': self.blue_range['upper'].tolist()
                },
                'gold_range': {
                    'lower': self.gold_range['lower'].tolist(),
                    'upper': self.gold_range['upper'].tolist()
                },
                'pink_range': {
                    'lower': self.pink_range['lower'].tolist(),
                    'upper': self.pink_range['upper'].tolist()
                }
            },
            'timestamp': datetime.now().isoformat()
        }
        
        filename = 'region_config.json'
        with open(filename, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"\n✅ Saved positions AND color ranges to {filename}")
        print(f"Center: y={self.center_region['y_start']:.3f}-{self.center_region['y_end']:.3f}, "
              f"x={self.center_region['x_start']:.3f}-{self.center_region['x_end']:.3f}")
        print(f"Bottom: y={self.bottom_region['y_start']:.3f}-{self.bottom_region['y_end']:.3f}, "
              f"x={self.bottom_region['x_start']:.3f}-{self.bottom_region['x_end']:.3f}")
        print(f"Cyan range: H[{self.cyan_range['lower'][0]}-{self.cyan_range['upper'][0]}] "
              f"S[{self.cyan_range['lower'][1]}-{self.cyan_range['upper'][1]}] "
              f"V[{self.cyan_range['lower'][2]}-{self.cyan_range['upper'][2]}]")
    
    def reset_positions(self):
        """Reset to default positions"""
        self.center_region = {
            'y_start': 0.35, 'y_end': 0.55,
            'x_start': 0.25, 'x_end': 0.75
        }
        self.bottom_region = {
            'y_start': 0.55, 'y_end': 0.75,
            'x_start': 0.15, 'x_end': 0.85
        }
        print("\n🔄 Reset to default positions")
    
    def _adjust_color_value(self, delta):
        """Adjust color range value"""
        if not self.adjust_mode:
            return
        
        if self.adjust_mode == 'cyan_h_low':
            self.cyan_range['lower'][0] = max(0, min(180, self.cyan_range['lower'][0] + delta))
            print(f"Cyan Hue Lower: {self.cyan_range['lower'][0]}")
        elif self.adjust_mode == 'cyan_h_high':
            self.cyan_range['upper'][0] = max(0, min(180, self.cyan_range['upper'][0] + delta))
            print(f"Cyan Hue Upper: {self.cyan_range['upper'][0]}")
        elif self.adjust_mode == 'cyan_s_low':
            self.cyan_range['lower'][1] = max(0, min(255, self.cyan_range['lower'][1] + delta))
            print(f"Cyan Saturation Lower: {self.cyan_range['lower'][1]}")
        elif self.adjust_mode == 'cyan_s_high':
            self.cyan_range['upper'][1] = max(0, min(255, self.cyan_range['upper'][1] + delta))
            print(f"Cyan Saturation Upper: {self.cyan_range['upper'][1]}")
        elif self.adjust_mode == 'cyan_v_low':
            self.cyan_range['lower'][2] = max(0, min(255, self.cyan_range['lower'][2] + delta))
            print(f"Cyan Value Lower: {self.cyan_range['lower'][2]}")
        elif self.adjust_mode == 'cyan_v_high':
            self.cyan_range['upper'][2] = max(0, min(255, self.cyan_range['upper'][2] + delta))
            print(f"Cyan Value Upper: {self.cyan_range['upper'][2]}")
    
    def run(self):
        """Main loop"""
        print("\n" + "="*70)
        print("🎮 LIVE REGION FINDER")
        print("="*70)
        print("\n1. Play a match or wait for match end screen")
        print("2. When you see 'WINNER!' screen, press F to FREEZE")
        print("3. Adjust CYAN color range so 'WINNER!' text appears WHITE in mask:")
        print("   - Press 5 then - to lower V (brightness) threshold")
        print("   - Press 3 then - to lower S (saturation) threshold")
        print("   - Goal: Make the WINNER text light up in the mask!")
        print("4. Adjust regions using WASD (center) and IJKL (bottom)")
        print("5. Press S to SAVE when detection looks good")
        print("\nColor Adjustment Keys:")
        print("  1 = Cyan Hue Lower    |  2 = Cyan Hue Upper")
        print("  3 = Cyan Sat Lower    |  4 = Cyan Sat Upper")
        print("  5 = Cyan Val Lower    |  6 = Cyan Val Upper")
        print("  + = Increase selected | - = Decrease selected")
        print("  0 = Exit adjustment mode")
        print("="*70)
        
        try:
            while True:
                # Get frame
                if self.is_frozen:
                    frame = self.frozen_frame.copy()
                else:
                    new_frame = self.capture.capture_frame()
                    if new_frame is not None and new_frame.size > 0:
                        self.current_frame = new_frame
                        self.h, self.w = self.current_frame.shape[:2]
                    frame = self.current_frame.copy()
                
                # Draw visualization
                result, mask_vis = self.draw_visualization(frame)
                cv2.imshow('Live Region Finder', result)
                
                if mask_vis is not None:
                    cv2.imshow('Color Masks', mask_vis)
                
                # Handle keyboard input
                key = cv2.waitKey(30) & 0xFF
                
                if key == 27:  # ESC
                    break
                
                # Freeze/unfreeze
                elif key == ord('f'):
                    if not self.is_frozen:
                        self.frozen_frame = self.current_frame.copy()
                        self.is_frozen = True
                        print("\n❄️  FROZEN - Now adjust regions!")
                
                elif key == ord(' '):  # SPACE
                    if self.is_frozen:
                        self.is_frozen = False
                        print("\n▶️  UNFROZEN - Back to live view")
                
                # Center region movement (WASD)
                elif key == ord('w'):
                    self.move_center_region(-self.move_step, 0)
                elif key == ord('s'):
                    self.move_center_region(self.move_step, 0)
                elif key == ord('a'):
                    self.move_center_region(0, -self.move_step)
                elif key == ord('d'):
                    self.move_center_region(0, self.move_step)
                
                # Bottom region movement (IJKL)
                elif key == ord('i'):
                    self.move_bottom_region(-self.move_step, 0)
                elif key == ord('k'):
                    self.move_bottom_region(self.move_step, 0)
                elif key == ord('j'):
                    self.move_bottom_region(0, -self.move_step)
                elif key == ord('l'):
                    self.move_bottom_region(0, self.move_step)
                
                # Resize center region (Q/E)
                elif key == ord('q'):
                    self.resize_center_region(-self.size_step)
                elif key == ord('e'):
                    self.resize_center_region(self.size_step)
                
                # Resize bottom region (U/O)
                elif key == ord('u'):
                    self.resize_bottom_region(-self.size_step)
                elif key == ord('o'):
                    self.resize_bottom_region(self.size_step)
                
                # Reset (R)
                elif key == ord('r'):
                    self.reset_positions()
                
                # Save (S)
                elif key == ord('s'):
                    self.save_positions()
                
                # Color adjustment mode selection (1-6)
                elif key == ord('1'):
                    self.adjust_mode = 'cyan_h_low'
                    print("\n🎨 Adjusting: Cyan Hue Lower (use +/- keys)")
                elif key == ord('2'):
                    self.adjust_mode = 'cyan_h_high'
                    print("\n🎨 Adjusting: Cyan Hue Upper (use +/- keys)")
                elif key == ord('3'):
                    self.adjust_mode = 'cyan_s_low'
                    print("\n🎨 Adjusting: Cyan Saturation Lower (use +/- keys)")
                elif key == ord('4'):
                    self.adjust_mode = 'cyan_s_high'
                    print("\n🎨 Adjusting: Cyan Saturation Upper (use +/- keys)")
                elif key == ord('5'):
                    self.adjust_mode = 'cyan_v_low'
                    print("\n🎨 Adjusting: Cyan Value Lower (use +/- keys)")
                elif key == ord('6'):
                    self.adjust_mode = 'cyan_v_high'
                    print("\n🎨 Adjusting: Cyan Value Upper (use +/- keys)")
                
                # Adjust color values (+/-)
                elif key == ord('=') or key == ord('+'):
                    if self.adjust_mode:
                        self._adjust_color_value(+self.color_adjust_step)
                elif key == ord('-') or key == ord('_'):
                    if self.adjust_mode:
                        self._adjust_color_value(-self.color_adjust_step)
                elif key == ord('0'):
                    self.adjust_mode = None
                    print("\n🎨 Color adjustment mode OFF")
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user")
        
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()
            print("\n👋 Goodbye!")


def main():
    print("\n🎮 Starting Live Region Finder...")
    print("Make sure scrcpy is connected to your device!")
    
    try:
        finder = LiveRegionFinder()
        finder.run()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()