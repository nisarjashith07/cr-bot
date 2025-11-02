"""
Fast Game State Detector - Optimized for real-time performance
Uses simple color/brightness detection instead of OCR
Target: < 10ms per frame
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
import config


class FastDetector:
    """
    Ultra-fast detector using only OpenCV operations
    No OCR, no deep learning - just color and brightness analysis
    
    Perfect for initial bot development and testing
    """
    
    def __init__(self):
        self.last_elixir = 0
        self.frame_count = 0
        self.elixir_history = []  # For smoothing
        
    def extract_game_state(self, frame: np.ndarray) -> Dict:
        """
        Fast game state extraction
        
        Returns:
            {
                'elixir': int (0-10),
                'cards': List[bool] (4 slots),
                'match_state': str,
                'frame_number': int
            }
        """
        self.frame_count += 1
        
        state = {
            'elixir': self.detect_elixir(frame),
            'cards': self.detect_cards(frame),
            'match_state': self.detect_match_state(frame),
            'frame_number': self.frame_count
        }
        
        return state
    
    def detect_elixir(self, frame: np.ndarray) -> int:
        """
        Detect elixir using color analysis
        Looks for purple/pink elixir bar
        
        Speed: ~1-2ms
        """
        h, w = frame.shape[:2]
        
        # Extract elixir region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        
        elixir_region = frame[y1:y2, x1:x2]
        
        if elixir_region.size == 0:
            return self.last_elixir
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(elixir_region, cv2.COLOR_BGR2HSV)
        
        # Purple/pink range for elixir bar (Clash Royale uses bright purple)
        lower_purple = np.array([130, 80, 80])
        upper_purple = np.array([160, 255, 255])
        
        mask = cv2.inRange(hsv, lower_purple, upper_purple)
        
        # Calculate fill percentage
        filled_pixels = cv2.countNonZero(mask)
        total_pixels = mask.size
        
        if total_pixels == 0:
            return self.last_elixir
        
        fill_ratio = filled_pixels / total_pixels
        
        # Convert to elixir (0-10)
        raw_elixir = fill_ratio * 10
        elixir = int(round(raw_elixir))
        elixir = max(0, min(10, elixir))
        
        # Smooth elixir readings (reduce noise)
        self.elixir_history.append(elixir)
        if len(self.elixir_history) > 5:
            self.elixir_history.pop(0)
        
        # Use median to reduce flicker
        smoothed_elixir = int(np.median(self.elixir_history))
        self.last_elixir = smoothed_elixir
        
        return smoothed_elixir
    
    def detect_cards(self, frame: np.ndarray) -> List[bool]:
        """
        Detect which card slots are filled
        Returns: [slot1_filled, slot2_filled, slot3_filled, slot4_filled]
        
        Speed: ~0.5ms
        """
        h, w = frame.shape[:2]
        cards = []
        
        for region_coords in config.CARD_REGIONS:
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_region = frame[y1:y2, x1:x2]
            
            if card_region.size == 0:
                cards.append(False)
                continue
            
            # Check if card is present
            # Cards are colorful and bright, empty slots are dark
            is_filled = self._is_card_present(card_region)
            cards.append(is_filled)
        
        return cards
    
    def _is_card_present(self, card_region: np.ndarray) -> bool:
        """
        Check if a card is in the slot
        
        Method: Cards are colorful (high saturation) and bright
        Empty slots are dark gray/black
        """
        if card_region.size == 0:
            return False
        
        # Convert to HSV
        hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
        
        # Extract value (brightness) channel
        v_channel = hsv[:, :, 2]
        avg_brightness = np.mean(v_channel)
        
        # Extract saturation channel
        s_channel = hsv[:, :, 1]
        avg_saturation = np.mean(s_channel)
        
        # Card present if:
        # 1. Bright enough (brightness > threshold)
        # 2. Colorful enough (saturation > threshold)
        brightness_threshold = 70
        saturation_threshold = 40
        
        is_bright = avg_brightness > brightness_threshold
        is_colorful = avg_saturation > saturation_threshold
        
        return is_bright and is_colorful
    
    def detect_match_state(self, frame: np.ndarray) -> str:
        """
        Detect if in match, menu, victory, or defeat
        
        Simple heuristic:
        - If cards visible at bottom -> in_match
        - If dark -> menu or loading
        - More complex detection can be added later
        
        Speed: ~1ms
        """
        h, w = frame.shape[:2]
        
        # Check bottom region for game HUD
        bottom_region = frame[int(h*0.8):, :]
        
        if bottom_region.size == 0:
            return 'unknown'
        
        gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        # HUD is visible and bright in match
        if avg_brightness > 50:
            return 'in_match'
        else:
            return 'menu'
    
    def visualize_detection(self, frame: np.ndarray, game_state: Dict) -> np.ndarray:
        """
        Draw detection results on frame
        
        Args:
            frame: Original frame
            game_state: Dict from extract_game_state()
            
        Returns:
            Frame with overlay
        """
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw elixir
        elixir_color = (0, 255, 0) if game_state['elixir'] >= 4 else (0, 165, 255)
        cv2.putText(vis_frame, f"Elixir: {game_state['elixir']}/10", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, elixir_color, 3)
        
        # Draw elixir bar
        bar_width = 200
        bar_height = 20
        bar_x = 10
        bar_y = 60
        
        # Background
        cv2.rectangle(vis_frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Fill
        fill_width = int(bar_width * game_state['elixir'] / 10)
        cv2.rectangle(vis_frame, (bar_x, bar_y), 
                     (bar_x + fill_width, bar_y + bar_height), (180, 100, 255), -1)
        
        # Border
        cv2.rectangle(vis_frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
        
        # Draw card status
        cv2.putText(vis_frame, "Cards:", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        for i, has_card in enumerate(game_state['cards']):
            status = "●" if has_card else "○"
            color = (0, 255, 0) if has_card else (100, 100, 100)
            cv2.putText(vis_frame, status, (100 + i*40, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        # Draw match state
        state_colors = {
            'in_match': (0, 255, 0),
            'menu': (0, 165, 255),
            'unknown': (128, 128, 128)
        }
        state_color = state_colors.get(game_state['match_state'], (255, 255, 255))
        cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
        
        # Draw detection regions (debug)
        self._draw_debug_regions(vis_frame)
        
        return vis_frame
    
    def _draw_debug_regions(self, frame: np.ndarray):
        """Draw detection region boxes"""
        h, w = frame.shape[:2]
        
        # Elixir region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
        
        # Card regions
        for i, region_coords in enumerate(config.CARD_REGIONS):
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)


class ColorCalibrator:
    """
    Interactive tool to help calibrate color ranges
    Useful if the default purple range doesn't work for your setup
    """
    
    def __init__(self):
        self.hue_min = 130
        self.hue_max = 160
        self.sat_min = 80
        self.val_min = 80
        
    def calibrate_elixir_color(self, frame: np.ndarray):
        """
        Interactive calibration for elixir color detection
        
        Usage:
            calibrator = ColorCalibrator()
            calibrator.calibrate_elixir_color(frame)
        """
        h, w = frame.shape[:2]
        
        # Extract elixir region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        
        elixir_region = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(elixir_region, cv2.COLOR_BGR2HSV)
        
        # Create window
        cv2.namedWindow('Elixir Color Calibration')
        
        # Create trackbars
        cv2.createTrackbar('Hue Min', 'Elixir Color Calibration', 
                          self.hue_min, 180, lambda x: None)
        cv2.createTrackbar('Hue Max', 'Elixir Color Calibration', 
                          self.hue_max, 180, lambda x: None)
        cv2.createTrackbar('Sat Min', 'Elixir Color Calibration', 
                          self.sat_min, 255, lambda x: None)
        cv2.createTrackbar('Val Min', 'Elixir Color Calibration', 
                          self.val_min, 255, lambda x: None)
        
        print("\n" + "="*70)
        print("ELIXIR COLOR CALIBRATION")
        print("="*70)
        print("\nAdjust sliders until the mask shows the elixir bar clearly")
        print("Press 'q' to finish and get the HSV values")
        print("-"*70)
        
        while True:
            # Get trackbar values
            h_min = cv2.getTrackbarPos('Hue Min', 'Elixir Color Calibration')
            h_max = cv2.getTrackbarPos('Hue Max', 'Elixir Color Calibration')
            s_min = cv2.getTrackbarPos('Sat Min', 'Elixir Color Calibration')
            v_min = cv2.getTrackbarPos('Val Min', 'Elixir Color Calibration')
            
            # Create mask
            lower = np.array([h_min, s_min, v_min])
            upper = np.array([h_max, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            
            # Apply mask
            result = cv2.bitwise_and(elixir_region, elixir_region, mask=mask)
            
            # Stack images
            display = np.hstack([elixir_region, result])
            
            # Add text
            cv2.putText(display, "Original", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display, "Mask Result", (elixir_region.shape[1] + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow('Elixir Color Calibration', display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n" + "="*70)
                print("CALIBRATED VALUES")
                print("="*70)
                print("\nAdd these to your detector:")
                print(f"\nlower_purple = np.array([{h_min}, {s_min}, {v_min}])")
                print(f"upper_purple = np.array([{h_max}, 255, 255])")
                break
        
        cv2.destroyAllWindows()