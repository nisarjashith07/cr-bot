"""
Game State Detector for Clash Royale
Extracts relevant information from game frames
"""

import cv2
import numpy as np
import easyocr
from typing import Dict, List, Tuple, Optional
import config


class GameStateDetector:
    """Detects game state from Clash Royale frames"""
    
    def __init__(self, use_gpu=True):
        self.use_gpu = use_gpu
        self.ocr_reader = None
        self.template_cache = {}
        self.last_elixir = 0
        self.frame_count = 0
        
        # Initialize OCR (lazy loading)
        self._init_ocr_reader()
        
    def _init_ocr_reader(self):
        """Initialize EasyOCR reader for text detection"""
        try:
            # Use GPU on M4 for faster OCR
            self.ocr_reader = easyocr.Reader(['en'], gpu=self.use_gpu, verbose=False)
            print("OCR reader initialized")
        except Exception as e:
            print(f"Failed to initialize OCR: {e}")
            print("Elixir detection will use color-based fallback")
    
    def extract_game_state(self, frame: np.ndarray) -> Dict:
        """
        Extract complete game state from frame
        
        Args:
            frame: BGR image from capture (H, W, 3)
            
        Returns:
            Dictionary containing:
            - elixir: Current elixir count (0-10)
            - cards: List of detected cards [card1, card2, card3, card4]
            - enemy_troops: List of detected enemy troop positions
            - own_troops: List of detected own troop positions
            - tower_health: Health of towers
            - match_state: "in_match", "victory", "defeat", "menu"
        """
        self.frame_count += 1
        
        state = {
            'elixir': self.detect_elixir(frame),
            'cards': self.detect_cards(frame),
            'enemy_troops': self.detect_troops(frame, side='enemy'),
            'own_troops': self.detect_troops(frame, side='own'),
            'tower_health': self.detect_tower_health(frame),
            'match_state': self.detect_match_state(frame),
            'frame_number': self.frame_count
        }
        
        return state
    
    def detect_elixir(self, frame: np.ndarray) -> int:
        """
        Detect elixir count (0-10)
        
        Strategy:
        1. Try OCR on elixir region
        2. Fallback to bar detection if OCR fails
        """
        h, w = frame.shape[:2]
        
        # Extract elixir region (bottom right, normalized coords from config)
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        
        elixir_region = frame[y1:y2, x1:x2]
        
        if elixir_region.size == 0:
            return self.last_elixir
        
        # Try OCR first
        if self.ocr_reader is not None:
            try:
                # Preprocess for better OCR
                gray = cv2.cvtColor(elixir_region, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
                
                # Run OCR
                results = self.ocr_reader.readtext(thresh, detail=0)
                
                # Parse number
                for text in results:
                    # Look for single digit or "X/10" format
                    if text.isdigit():
                        elixir = int(text)
                        if 0 <= elixir <= 10:
                            self.last_elixir = elixir
                            return elixir
                    elif '/' in text:
                        # Handle "5/10" format
                        current = text.split('/')[0].strip()
                        if current.isdigit():
                            elixir = int(current)
                            if 0 <= elixir <= 10:
                                self.last_elixir = elixir
                                return elixir
            except:
                pass
        
        # Fallback: Color-based detection (pink/purple elixir bar)
        elixir = self._detect_elixir_by_color(elixir_region)
        if elixir is not None:
            self.last_elixir = elixir
            return elixir
        
        return self.last_elixir
    
    def _detect_elixir_by_color(self, region: np.ndarray) -> Optional[int]:
        """
        Detect elixir by analyzing the pink/purple bar fill
        """
        if region.size == 0:
            return None
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Purple/pink color range for elixir
        lower_purple = np.array([140, 50, 50])
        upper_purple = np.array([170, 255, 255])
        
        # Create mask
        mask = cv2.inRange(hsv, lower_purple, upper_purple)
        
        # Calculate fill percentage
        filled_pixels = cv2.countNonZero(mask)
        total_pixels = mask.size
        
        if total_pixels == 0:
            return None
        
        fill_ratio = filled_pixels / total_pixels
        
        # Convert ratio to elixir (0-10)
        elixir = int(fill_ratio * 10)
        return max(0, min(10, elixir))
    
    def detect_cards(self, frame: np.ndarray) -> List[Optional[str]]:
        """
        Detect which cards are in hand
        
        Returns: List of 4 card identifiers (or None if can't detect)
        
        Note: Full card recognition requires:
        - Template matching with card image database
        - Or a CNN classifier trained on card images
        
        For now, this detects if a card slot is filled
        """
        h, w = frame.shape[:2]
        cards = []
        
        for region_coords in config.CARD_REGIONS:
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_region = frame[y1:y2, x1:x2]
            
            # Simple detection: check if card slot is filled
            # (Cards are colorful, empty slots are dark)
            is_filled = self._is_card_slot_filled(card_region)
            cards.append("unknown_card" if is_filled else None)
        
        return cards
    
    def _is_card_slot_filled(self, card_region: np.ndarray) -> bool:
        """Check if a card slot contains a card"""
        if card_region.size == 0:
            return False
        
        # Calculate average brightness
        gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        # Cards are bright, empty slots are dark
        return avg_brightness > 60
    
    def detect_troops(self, frame: np.ndarray, side='enemy') -> List[Dict]:
        """
        Detect troops on the battlefield
        
        Args:
            frame: Game frame
            side: 'enemy' or 'own'
            
        Returns:
            List of detected troops with positions
            [{'type': 'troop_name', 'x': x, 'y': y, 'confidence': conf}, ...]
        
        Note: Full implementation requires:
        - YOLOv8 model trained on CR troops
        - Or template matching with troop sprites
        
        This is a placeholder for now
        """
        # TODO: Implement YOLO-based troop detection
        # For now, return empty list
        return []
    
    def detect_tower_health(self, frame: np.ndarray) -> Dict[str, int]:
        """
        Detect tower health percentages
        
        Returns:
            {
                'own_king': 100,
                'own_left': 100,
                'own_right': 100,
                'enemy_king': 100,
                'enemy_left': 100,
                'enemy_right': 100
            }
        """
        # TODO: Implement tower health detection
        # Can use:
        # - OCR on health numbers
        # - Or analyze health bar colors (green -> yellow -> red)
        
        # Placeholder
        return {
            'own_king': 100,
            'own_left': 100,
            'own_right': 100,
            'enemy_king': 100,
            'enemy_left': 100,
            'enemy_right': 100
        }
    
    def detect_match_state(self, frame: np.ndarray) -> str:
        """
        Detect current match state
        
        Returns:
            'in_match' | 'victory' | 'defeat' | 'menu' | 'loading'
        """
        # Strategy: Look for victory/defeat text or UI elements
        
        # Check for "Victory" text (usually golden/yellow)
        if self._contains_text(frame, "victory", color_range='yellow'):
            return 'victory'
        
        # Check for "Defeat" text (usually blue/gray)
        if self._contains_text(frame, "defeat", color_range='blue'):
            return 'defeat'
        
        # Check if in menu (look for main menu buttons)
        if self._is_in_menu(frame):
            return 'menu'
        
        # Check if in match (look for elixir bar, arena)
        if self._is_in_match(frame):
            return 'in_match'
        
        return 'unknown'
    
    def _contains_text(self, frame: np.ndarray, text: str, color_range='any') -> bool:
        """Check if frame contains specific text"""
        if self.ocr_reader is None:
            return False
        
        try:
            results = self.ocr_reader.readtext(frame, detail=0)
            text_lower = text.lower()
            return any(text_lower in result.lower() for result in results)
        except:
            return False
    
    def _is_in_menu(self, frame: np.ndarray) -> bool:
        """Detect if player is in main menu"""
        # Look for characteristic menu colors/patterns
        # Placeholder implementation
        return False
    
    def _is_in_match(self, frame: np.ndarray) -> bool:
        """Detect if player is in active match"""
        # Check for game HUD elements (elixir bar, cards, etc.)
        h, w = frame.shape[:2]
        
        # Check bottom region for cards (should be visible in match)
        bottom_region = frame[int(h*0.8):, :]
        avg_brightness = np.mean(cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY))
        
        # In match, bottom should have visible cards (bright)
        return avg_brightness > 50
    
    def visualize_detection(self, frame: np.ndarray, game_state: Dict) -> np.ndarray:
        """
        Draw detection results on frame for debugging
        
        Args:
            frame: Original frame
            game_state: Game state dict from extract_game_state()
            
        Returns:
            Frame with visualization overlay
        """
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw elixir
        cv2.putText(vis_frame, f"Elixir: {game_state['elixir']}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw match state
        cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw card slots
        for i, card in enumerate(game_state['cards']):
            status = "✓" if card else "✗"
            cv2.putText(vis_frame, f"Card {i+1}: {status}", 
                       (10, 110 + i*40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (0, 255, 0) if card else (0, 0, 255), 2)
        
        # Draw detection regions (for debugging)
        # Elixir region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(vis_frame, "Elixir", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Card regions
        for i, region_coords in enumerate(config.CARD_REGIONS):
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis_frame, f"C{i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw troops
        for troop in game_state['enemy_troops']:
            cv2.circle(vis_frame, (troop['x'], troop['y']), 10, (0, 0, 255), -1)
        
        for troop in game_state['own_troops']:
            cv2.circle(vis_frame, (troop['x'], troop['y']), 10, (0, 255, 0), -1)
        
        return vis_frame


class SimpleColorDetector:
    """
    Simplified detector using only color analysis
    Faster but less accurate than full detector
    Good for initial testing
    """
    
    def __init__(self):
        pass
    
    def detect_elixir_simple(self, frame: np.ndarray) -> int:
        """Quick elixir detection using color"""
        h, w = frame.shape[:2]
        
        # Elixir region (bottom right)
        elixir_region = frame[int(h*0.85):, int(w*0.85):]
        
        # Convert to HSV
        hsv = cv2.cvtColor(elixir_region, cv2.COLOR_BGR2HSV)
        
        # Purple/pink for elixir
        lower = np.array([140, 50, 50])
        upper = np.array([170, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        
        # Calculate fill
        fill_ratio = cv2.countNonZero(mask) / mask.size if mask.size > 0 else 0
        
        return int(fill_ratio * 10)
    
    def detect_cards_simple(self, frame: np.ndarray) -> List[bool]:
        """Quick card slot detection"""
        h, w = frame.shape[:2]
        cards = []
        
        # Bottom region, 4 slots
        card_width = w // 4
        for i in range(4):
            x1 = i * card_width
            x2 = (i + 1) * card_width
            y1 = int(h * 0.85)
            
            slot = frame[y1:, x1:x2]
            gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            
            cards.append(avg_brightness > 60)
        
        return cards