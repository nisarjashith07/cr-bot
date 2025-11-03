"""
Card Matcher for Game Asset Templates
Handles matching game assets against in-game card screenshots
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import config


class GameAssetMatcher:
    """
    Match cards using game asset templates
    Handles differences between assets and in-game screenshots
    """
    
    def __init__(self, templates_dir='card_templates'):
        self.templates_dir = Path(templates_dir)
        self.templates = {}
        self.card_names = []
        self._load_templates()
    
    def _load_templates(self):
        """Load game asset templates"""
        if not self.templates_dir.exists():
            print(f"⚠️  Template directory not found: {self.templates_dir}")
            return
        
        template_files = sorted(self.templates_dir.glob('*.png'))
        
        for template_path in template_files:
            card_name = template_path.stem.lower().replace('-', '_')
            template = cv2.imread(str(template_path))
            
            if template is None:
                continue
            
            # Store original
            self.templates[card_name] = {
                'original': template,
                'processed': self._preprocess_template(template)
            }
            
            self.card_names.append(card_name)
        
        if self.templates:
            print(f"✅ Loaded {len(self.templates)} game asset templates")
    
    def _preprocess_template(self, template):
        """
        Preprocess game asset template to match in-game appearance
        
        Steps:
        1. Crop to inner artwork (remove decorative border)
        2. Resize to match in-game size
        3. Create normalized version for matching
        """
        h, w = template.shape[:2]
        
        # Crop inner region (remove ~20% border from each side)
        crop_percent = 0.18
        crop_h = int(h * crop_percent)
        crop_w = int(w * crop_percent)
        
        # Crop to center artwork
        cropped = template[crop_h:h-crop_h, crop_w:w-crop_w]
        
        # Resize to typical in-game size (excluding elixir cost area)
        # In-game cards are roughly 50x70 pixels for artwork
        resized = cv2.resize(cropped, (50, 70), interpolation=cv2.INTER_AREA)
        
        return resized
    
    def _preprocess_game_card(self, card_image):
        """
        Preprocess in-game card image for matching
        
        Steps:
        1. Remove blue border (outer 10%)
        2. Remove elixir cost (bottom 20%)
        3. Resize to standard size
        """
        h, w = card_image.shape[:2]
        
        # Remove outer blue border (10% from sides, 8% from top)
        border_w = int(w * 0.10)
        border_t = int(h * 0.08)
        border_b = int(h * 0.08)
        
        # Remove elixir cost at bottom (bottom 20%)
        cost_h = int(h * 0.22)
        
        # Crop to card artwork only
        cropped = card_image[border_t:h-cost_h, border_w:w-border_w]
        
        if cropped.size == 0:
            return None
        
        # Resize to match template size
        resized = cv2.resize(cropped, (50, 70), interpolation=cv2.INTER_AREA)
        
        return resized
    
    def match_card(self, card_image: np.ndarray, method='hybrid') -> Tuple[Optional[str], float]:
        """
        Match in-game card against game asset templates
        
        Args:
            card_image: BGR image of card from game
            method: 'hybrid' (color+structure), 'color', or 'structure'
        
        Returns:
            (card_name, confidence) or (None, 0.0)
        """
        if not self.templates or card_image.size == 0:
            return None, 0.0
        
        # Preprocess game card
        game_card = self._preprocess_game_card(card_image)
        
        if game_card is None:
            return None, 0.0
        
        best_match = None
        best_score = 0.0
        
        for card_name, template_data in self.templates.items():
            template = template_data['processed']
            
            if method == 'hybrid':
                score = self._hybrid_match(game_card, template)
            elif method == 'color':
                score = self._color_match(game_card, template)
            else:  # structure
                score = self._structure_match(game_card, template)
            
            if score > best_score:
                best_score = score
                best_match = card_name
        
        # Threshold
        if best_score > 0.55:
            return best_match, best_score
        
        return None, 0.0
    
    def _hybrid_match(self, game_card, template):
        """
        Hybrid matching: Color histogram + Template matching
        More robust to lighting and scaling
        """
        # Color histogram matching (60% weight)
        game_hsv = cv2.cvtColor(game_card, cv2.COLOR_BGR2HSV)
        template_hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
        
        # Compare histograms in HSV space
        hist_score = 0.0
        for i in range(3):  # H, S, V channels
            hist_game = cv2.calcHist([game_hsv], [i], None, [32], [0, 256])
            hist_template = cv2.calcHist([template_hsv], [i], None, [32], [0, 256])
            
            hist_game = cv2.normalize(hist_game, hist_game).flatten()
            hist_template = cv2.normalize(hist_template, hist_template).flatten()
            
            # Correlation
            corr = cv2.compareHist(hist_game, hist_template, cv2.HISTCMP_CORREL)
            hist_score += corr
        
        hist_score = hist_score / 3.0  # Average across channels
        
        # Template matching (40% weight)
        result = cv2.matchTemplate(game_card, template, cv2.TM_CCOEFF_NORMED)
        _, template_score, _, _ = cv2.minMaxLoc(result)
        
        # Weighted combination
        combined_score = (hist_score * 0.6) + (template_score * 0.4)
        
        return combined_score
    
    def _color_match(self, game_card, template):
        """Color histogram matching only"""
        game_hsv = cv2.cvtColor(game_card, cv2.COLOR_BGR2HSV)
        template_hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
        
        # Use only Hue and Saturation (ignore brightness/value)
        hist_game = cv2.calcHist([game_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist_template = cv2.calcHist([template_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        
        hist_game = cv2.normalize(hist_game, hist_game).flatten()
        hist_template = cv2.normalize(hist_template, hist_template).flatten()
        
        return cv2.compareHist(hist_game, hist_template, cv2.HISTCMP_CORREL)
    
    def _structure_match(self, game_card, template):
        """Template matching only"""
        result = cv2.matchTemplate(game_card, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return max_val
    
    def match_all_cards(self, frame: np.ndarray, cards_ready: List[bool]) -> List[Optional[str]]:
        """Match all 4 card slots"""
        h, w = frame.shape[:2]
        card_names = []
        
        for i, region_coords in enumerate(config.CARD_REGIONS):
            if not cards_ready[i]:
                card_names.append(None)
                continue
            
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_image = frame[y1:y2, x1:x2]
            card_name, confidence = self.match_card(card_image, method='hybrid')
            card_names.append(card_name)
        
        return card_names
    
    def visualize_preprocessing(self, card_image, card_name="test"):
        """
        Debug visualization showing preprocessing steps
        """
        h, w = card_image.shape[:2]
        
        # Original
        vis = card_image.copy()
        
        # Draw crop regions
        border_w = int(w * 0.10)
        border_t = int(h * 0.08)
        cost_h = int(h * 0.22)
        
        # Blue border removal area
        cv2.rectangle(vis, (0, 0), (border_w, h), (255, 0, 0), 2)
        cv2.rectangle(vis, (w-border_w, 0), (w, h), (255, 0, 0), 2)
        cv2.rectangle(vis, (0, 0), (w, border_t), (255, 0, 0), 2)
        
        # Elixir cost removal area
        cv2.rectangle(vis, (0, h-cost_h), (w, h), (0, 0, 255), 2)
        
        # Processed result
        processed = self._preprocess_game_card(card_image)
        
        if processed is not None:
            # Scale up for visibility
            processed_large = cv2.resize(processed, (100, 140), 
                                        interpolation=cv2.INTER_NEAREST)
            
            # Side by side
            combined = np.hstack([vis, 
                                 cv2.copyMakeBorder(processed_large, 0, 0, 10, 0, 
                                                   cv2.BORDER_CONSTANT, value=[0,0,0])])
            
            cv2.imshow(f"Preprocessing: {card_name}", combined)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def test_game_asset_matching():
    """
    Test matching with game asset templates
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    from capture.scrcpy_capture import ScrcpyCapture
    import time
    
    print("\n" + "="*70)
    print("GAME ASSET TEMPLATE MATCHING TEST")
    print("="*70)
    print("\nThis matches game assets against in-game screenshots")
    print("Handles border/cost differences automatically")
    print("\nMake sure you're in a match with cards visible!")
    input("\nPress Enter to start...")
    
    matcher = GameAssetMatcher()
    
    if not matcher.templates:
        print("\n❌ No templates loaded!")
        return
    
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        print("\n✅ Testing matching... Press 'q' to quit, 'd' for debug view")
        
        debug_mode = False
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            vis_frame = frame.copy()
            
            for i, region_coords in enumerate(config.CARD_REGIONS):
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_image = frame[y1:y2, x1:x2]
                
                if card_image.size == 0:
                    continue
                
                # Match card
                card_name, confidence = matcher.match_card(card_image)
                
                # Draw result
                if card_name:
                    color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
                    label = f"{card_name.replace('_', ' ').title()}"
                    conf_label = f"({confidence:.2f})"
                    
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis_frame, label, (x1, y1-25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    cv2.putText(vis_frame, conf_label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                else:
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                    cv2.putText(vis_frame, f"? ({confidence:.2f})", (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                
                # Debug visualization
                if debug_mode and i == 0:  # Show first card
                    matcher.visualize_preprocessing(card_image, card_name or "unknown")
                    debug_mode = False
            
            cv2.putText(vis_frame, "Press 'd' for debug view", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Game Asset Matching", vis_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                debug_mode = True
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_game_asset_matching()