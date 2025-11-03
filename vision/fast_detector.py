"""
Fast Game State Detector - FIXED Card Detection
Uses texture analysis and uniformity checks to detect empty slots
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
    Fast detector with OCR for elixir and FIXED card detection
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
                'cards': List[bool] (4 slots - True if READY to play),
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
        FIXED: Detect which card slots have READY cards (not greyed out or empty)
        
        Returns: [slot1_ready, slot2_ready, slot3_ready, slot4_ready]
        
        Speed: ~2ms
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
            
            # FIXED: Check if card is READY (not empty slot or greyed)
            is_ready = self._is_card_ready(card_region)
            cards.append(is_ready)
        
        return cards
    
    def _is_card_ready(self, card_region: np.ndarray) -> bool:
        """
        FIXED: Check if card is READY to play (not greyed out or empty)
        
        Strategy:
        1. Empty slots: SOLID BLUE gradient (very uniform, low texture)
        2. Greyed/loading cards: DESATURATED (grey, monochrome, low saturation)
        3. Ready cards: COLORFUL (high saturation) + textured + varied
        
        Returns: True only if card is READY to play
        """
        if card_region.size == 0 or card_region.shape[0] < 10 or card_region.shape[1] < 10:
            return False
        
        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]  # Hue
        s_channel = hsv[:, :, 1]  # Saturation
        v_channel = hsv[:, :, 2]  # Brightness/Value
        
        # ============================================================
        # STEP 1: Check for EMPTY SLOT (solid blue gradient)
        # ============================================================
        
        # Empty slots are very uniform in color (smooth gradient)
        # Cards have lots of texture and detail
        
        # Check color variance (empty slots are very smooth)
        hue_std = np.std(h_channel)
        sat_std = np.std(s_channel)
        val_std = np.std(v_channel)
        
        # Empty slot: very low variance in all channels (smooth gradient)
        is_very_uniform = (hue_std < 20 and sat_std < 30 and val_std < 35)
        
        # Check if it's predominantly one color (blue-ish)
        # Empty slots have narrow color range
        hue_range = np.ptp(h_channel)  # peak-to-peak (max - min)
        is_narrow_color_range = hue_range < 40
        
        # Empty slots have medium-high saturation (not grey, but not super saturated)
        avg_saturation = np.mean(s_channel)
        is_medium_saturation = 40 < avg_saturation < 120
        
        # If all checks pass, it's likely an empty slot
        if is_very_uniform and is_narrow_color_range and is_medium_saturation:
            return False
        
        # ============================================================
        # STEP 2: Check for GREYED/LOADING CARD (monochrome)
        # ============================================================
        
        # Greyed cards are DESATURATED (low saturation = grey/monochrome)
        saturated_pixels = np.sum(s_channel > 60)
        total_pixels = s_channel.size
        saturated_ratio = saturated_pixels / total_pixels if total_pixels > 0 else 0
        
        # If less than 10% of pixels are colorful, it's greyed out
        if saturated_ratio < 0.10:
            return False
        
        # ============================================================
        # STEP 3: Check for READY CARD (colorful + textured)
        # ============================================================
        
        # Ready cards have:
        # - High saturation (colorful, not grey)
        # - High texture (lots of details)
        # - Varied colors (multiple hues for card art)
        
        # Check if card has enough colorful pixels
        if saturated_ratio < 0.15:
            return False
        
        # Check for texture/detail (cards have lots of edges and patterns)
        # Empty slots are smooth gradients with no texture
        gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_score = np.var(laplacian)
        
        # Cards have high texture, empty slots have very low texture
        if texture_score < 50:  # Too smooth = empty slot
            return False
        
        # Check brightness (very dark cards are suspicious)
        avg_brightness = np.mean(v_channel)
        if avg_brightness < 40:
            return False
        
        # Check for color diversity (cards have multiple colors in artwork)
        # Empty slots and greyed cards are monochromatic
        if hue_std < 15:  # Too uniform in color
            return False
        
        # ============================================================
        # Passed all checks - card is ready!
        # ============================================================
        return True
    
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
        Draw detection results on frame with FIXED card visualization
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
        
        # Draw card status with FIXED visualization
        cv2.putText(vis_frame, "Cards:", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        for i, is_ready in enumerate(game_state['cards']):
            # Green circle for READY, grey for NOT READY
            status = "●" if is_ready else "○"
            color = (0, 255, 0) if is_ready else (100, 100, 100)
            cv2.putText(vis_frame, status, (100 + i*40, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        # Summary count
        ready_count = sum(game_state['cards'])
        cv2.putText(vis_frame, f"Ready: {ready_count}/4", (300, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Draw match state
        state_colors = {
            'in_match': (0, 255, 0),
            'menu': (0, 165, 255),
            'unknown': (128, 128, 128)
        }
        state_color = state_colors.get(game_state['match_state'], (255, 255, 255))
        cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
        
        # Draw detection regions with status (debug)
        self._draw_debug_regions(vis_frame, game_state['cards'])
        
        return vis_frame
    
    def _draw_debug_regions(self, frame: np.ndarray, cards_ready: List[bool]):
        """Draw detection region boxes with ready/not ready colors"""
        h, w = frame.shape[:2]
        
        # Elixir region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
        
        # Card regions with ready/not ready colors
        for i, region_coords in enumerate(config.CARD_REGIONS):
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            # Green if ready, red if not
            color = (0, 255, 0) if cards_ready[i] else (0, 0, 255)
            thickness = 2 if cards_ready[i] else 1
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Add status label
            status = "✓" if cards_ready[i] else "✗"
            cv2.putText(frame, status, (x1 + 5, y1 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# Standalone test function
def test_improved_card_detection():
    """
    Test the FIXED card detection live
    Shows detailed metrics for each card slot
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    from capture.scrcpy_capture import ScrcpyCapture
    from capture.adb_screencap import ADBScreenCapture
    import time
    
    print("\n" + "="*70)
    print("FIXED CARD DETECTION TEST")
    print("="*70)
    print("\nThis will show detailed analysis of card detection")
    print("\nMake sure you're in a match with:")
    print("  - Some cards READY (colorful)")
    print("  - Some cards LOADING (greyed out)")
    print("  - Some EMPTY slots (blue gradient)")
    print("\n" + "="*70)
    input("\nPress Enter to start...")
    
    # Use ADB capture for reliability
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=10)
    detector = FastDetector()
    
    try:
        print("\nStarting capture...")
        capture.start()
        time.sleep(2)
        
        print("✅ Analyzing cards... Press 'q' to quit, 's' to save")
        
        frame_count = 0
        
        while True:
            frame = capture.capture_frame()
            
            # Detect game state
            state = detector.extract_game_state(frame)
            
            # Visualize
            vis_frame = detector.visualize_detection(frame, state)
            
            # Add detailed card analysis
            h, w = vis_frame.shape[:2]
            y_offset = 180
            
            cv2.putText(vis_frame, "Card Analysis (Tex=Texture, Sat=Saturation, Hue=Color variety):", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            for i, region_coords in enumerate(config.CARD_REGIONS):
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_region = frame[y1:y2, x1:x2]
                
                if card_region.size > 0 and card_region.shape[0] > 10:
                    hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
                    h_channel = hsv[:, :, 0]
                    s_channel = hsv[:, :, 1]
                    v_channel = hsv[:, :, 2]
                    
                    # Calculate metrics
                    hue_std = np.std(h_channel)
                    sat_std = np.std(s_channel)
                    saturated_ratio = np.sum(s_channel > 60) / s_channel.size
                    
                    # Texture score
                    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
                    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                    texture = np.var(laplacian)
                    
                    # Uniformity check
                    hue_range = np.ptp(h_channel)
                    val_std = np.std(v_channel)
                    
                    status_text = f"Card {i+1}: "
                    if state['cards'][i]:
                        status_text += f"READY"
                        color = (0, 255, 0)
                    else:
                        status_text += f"NOT READY"
                        color = (0, 0, 255)
                    
                    # Add debug info with thresholds shown
                    debug_text = f"  Tex:{texture:.0f}[>50] Sat:{saturated_ratio:.2f}[>0.15] Hue:{hue_std:.0f}[>15]"
                    
                    cv2.putText(vis_frame, status_text, (10, y_offset + 25 + i*40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(vis_frame, debug_text, (10, y_offset + 43 + i*40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            cv2.imshow("FIXED Card Detection", vis_frame)
            
            frame_count += 1
            
            # Print status every 20 frames
            if frame_count % 20 == 0:
                ready_count = sum(state['cards'])
                print(f"Frame {frame_count}: {ready_count}/4 cards ready - {state['cards']}")
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"fixed_card_detection_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"✅ Saved: {filename}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("\n✅ Test complete!")


if __name__ == "__main__":
    test_improved_card_detection()