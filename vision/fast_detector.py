"""
Fast Game State Detector - With pytesseract OCR for elixir
Uses OCR for accurate number reading
Target: < 20ms per frame
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
import config

# Try to import pytesseract
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("⚠️  pytesseract not available, using fallback elixir detection")
    print("   Install with: brew install tesseract && pip install pytesseract")


class FastDetector:
    """
    Fast detector with OCR for elixir numbers
    """
    
    def __init__(self):
        self.last_elixir = 0
        self.frame_count = 0
        self.elixir_history = []
        self.ocr_frame_skip = 2  # Run OCR every N frames to save time
        self.ocr_counter = 0
        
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
        Detect elixir using pytesseract OCR
        
        Speed: ~10-15ms (but only runs every 2 frames)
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
        
        # Frame skipping: only run OCR every N frames
        self.ocr_counter += 1
        if self.ocr_counter < self.ocr_frame_skip and self.last_elixir >= 0:
            return self.last_elixir
        self.ocr_counter = 0
        
        if TESSERACT_AVAILABLE:
            try:
                # Resize for better OCR (larger is better)
                elixir_large = cv2.resize(elixir_region, (150, 80), interpolation=cv2.INTER_CUBIC)
                
                # Convert to grayscale
                gray = cv2.cvtColor(elixir_large, cv2.COLOR_BGR2GRAY)
                
                # Threshold to isolate white text
                _, thresh = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
                
                # Invert (tesseract likes black text on white background)
                thresh_inv = cv2.bitwise_not(thresh)
                
                # Configure tesseract for digits only
                # PSM 7 = single text line
                # PSM 8 = single word
                # PSM 10 = single character (use if getting bad results)
                custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789'
                
                # Run OCR
                text = pytesseract.image_to_string(thresh_inv, config=custom_config)
                
                # Clean and parse
                text_clean = ''.join(filter(str.isdigit, text))
                
                if text_clean:
                    elixir = int(text_clean)
                    if 0 <= elixir <= 10:
                        # Smooth with history
                        self.elixir_history.append(elixir)
                        if len(self.elixir_history) > 3:
                            self.elixir_history.pop(0)
                        
                        smoothed = int(np.median(self.elixir_history))
                        self.last_elixir = smoothed
                        return smoothed
                
            except Exception as e:
                # Silently fall through to fallback
                pass
        
        # Fallback if OCR fails or not available
        return self._detect_elixir_fallback(elixir_region)
    
    def _detect_elixir_fallback(self, elixir_region: np.ndarray) -> int:
        """
        Fallback elixir detection using pixel counting
        Not very accurate but better than nothing
        """
        if elixir_region.shape[0] < 30 or elixir_region.shape[1] < 30:
            elixir_region = cv2.resize(elixir_region, (80, 80))
        
        # Count pure white pixels
        b, g, r = cv2.split(elixir_region)
        white_mask = (r > 200) & (g > 200) & (b > 200)
        
        white_pixels = np.count_nonzero(white_mask)
        total_pixels = white_mask.size
        
        if total_pixels == 0:
            return self.last_elixir
        
        white_ratio = white_pixels / total_pixels
        
        # Very rough estimate
        elixir = min(10, max(0, int(white_ratio * 45)))
        
        return elixir
    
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
            is_filled = self._is_card_present(card_region)
            cards.append(is_filled)
        
        return cards
    
    def _is_card_present(self, card_region: np.ndarray) -> bool:
        """
        Check if a card is in the slot
        """
        if card_region.size == 0:
            return False
        
        # Cards are bright and colorful, empty slots are dark
        avg_brightness = np.mean(card_region)
        
        return avg_brightness > 70
    
    def detect_match_state(self, frame: np.ndarray) -> str:
        """
        Detect if in match, menu, victory, or defeat
        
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
        
        cv2.rectangle(vis_frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        fill_width = int(bar_width * game_state['elixir'] / 10)
        cv2.rectangle(vis_frame, (bar_x, bar_y), 
                     (bar_x + fill_width, bar_y + bar_height), (180, 100, 255), -1)
        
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