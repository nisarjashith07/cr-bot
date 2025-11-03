"""
Card Recognition System for Clash Royale
Identifies which specific card/troop is in each slot

Methods:
1. Template Matching - Fast, simple, requires card templates
2. Feature Matching - More robust to scaling/rotation
3. CNN Classifier - Most accurate, requires training data

We'll implement all three with Template Matching as default (fastest)
"""

import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class CardRecognizer:
    """
    Recognizes card types using template matching or CNN
    """
    
    def __init__(self, method='template', templates_dir='card_templates'):
        """
        Args:
            method: 'template', 'features', or 'cnn'
            templates_dir: Path to card template images
        """
        self.method = method
        self.templates_dir = Path(templates_dir)
        self.templates = {}
        self.card_names = []
        
        # Load templates if using template/feature matching
        if method in ['template', 'features']:
            self._load_templates()
        elif method == 'cnn':
            self._load_cnn_model()
    
    def _load_templates(self):
        """Load card template images"""
        if not self.templates_dir.exists():
            print(f"⚠️  Template directory not found: {self.templates_dir}")
            print("   Creating directory structure...")
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            print(f"   Place card images in: {self.templates_dir}/")
            print("   Format: card_name.png (e.g., knight.png, fireball.png)")
            return
        
        # Load all PNG images as templates
        for template_path in self.templates_dir.glob('*.png'):
            card_name = template_path.stem  # filename without extension
            template = cv2.imread(str(template_path))
            
            if template is not None:
                # Resize template to standard size for faster matching
                template = cv2.resize(template, (100, 140))
                self.templates[card_name] = template
                self.card_names.append(card_name)
        
        if len(self.templates) > 0:
            print(f"✅ Loaded {len(self.templates)} card templates")
            print(f"   Cards: {', '.join(self.card_names)}")
        else:
            print(f"⚠️  No templates found in {self.templates_dir}")
    
    def _load_cnn_model(self):
        """Load pre-trained CNN model (if available)"""
        # TODO: Implement CNN model loading
        print("⚠️  CNN method not yet implemented")
        print("   Falling back to template matching")
        self.method = 'template'
        self._load_templates()
    
    def recognize_card(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Recognize which card this is
        
        Args:
            card_image: BGR image of card region
            
        Returns:
            (card_name, confidence) or (None, 0.0) if not recognized
        """
        if card_image.size == 0:
            return None, 0.0
        
        if self.method == 'template':
            return self._recognize_by_template(card_image)
        elif self.method == 'features':
            return self._recognize_by_features(card_image)
        elif self.method == 'cnn':
            return self._recognize_by_cnn(card_image)
        
        return None, 0.0
    
    def _recognize_by_template(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Template matching - fast but sensitive to scale/rotation
        
        Speed: ~5-10ms per card (depends on number of templates)
        """
        if len(self.templates) == 0:
            return None, 0.0
        
        # Resize card to match template size
        card_resized = cv2.resize(card_image, (100, 140))
        
        # Try matching with each template
        best_match = None
        best_score = 0.0
        
        for card_name, template in self.templates.items():
            # Method 1: Template Matching (pixel-wise comparison)
            result = cv2.matchTemplate(card_resized, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            
            if max_val > best_score:
                best_score = max_val
                best_match = card_name
        
        # Only return if confidence is high enough
        if best_score > 0.6:  # Threshold
            return best_match, best_score
        
        return None, 0.0
    
    def _recognize_by_features(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Feature matching using ORB/SIFT - more robust
        
        Speed: ~10-20ms per card
        """
        if len(self.templates) == 0:
            return None, 0.0
        
        # Create ORB detector
        orb = cv2.ORB_create()
        
        # Detect keypoints and descriptors in card image
        card_gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
        kp1, des1 = orb.detectAndCompute(card_gray, None)
        
        if des1 is None:
            return None, 0.0
        
        # Create matcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        best_match = None
        best_score = 0
        
        for card_name, template in self.templates.items():
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            kp2, des2 = orb.detectAndCompute(template_gray, None)
            
            if des2 is None:
                continue
            
            # Match descriptors
            matches = bf.match(des1, des2)
            
            # Count good matches
            good_matches = [m for m in matches if m.distance < 50]
            score = len(good_matches)
            
            if score > best_score:
                best_score = score
                best_match = card_name
        
        # Normalize score to 0-1
        confidence = min(1.0, best_score / 20.0)
        
        if confidence > 0.4:
            return best_match, confidence
        
        return None, 0.0
    
    def _recognize_by_cnn(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        CNN-based recognition - most accurate
        
        Requires trained model
        """
        # TODO: Implement CNN inference
        return None, 0.0
    
    def recognize_all_cards(self, frame: np.ndarray, card_regions: List[Tuple]) -> List[Optional[str]]:
        """
        Recognize all 4 cards in hand
        
        Args:
            frame: Full game frame
            card_regions: List of 4 (x1, y1, x2, y2) tuples
            
        Returns:
            List of 4 card names (or None if not recognized)
        """
        cards = []
        
        for (x1, y1, x2, y2) in card_regions:
            card_image = frame[y1:y2, x1:x2]
            card_name, confidence = self.recognize_card(card_image)
            cards.append(card_name)
        
        return cards


class CardTemplateCreator:
    """
    Helper to create card templates from gameplay screenshots
    """
    
    def __init__(self, output_dir='card_templates'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.current_card_index = 0
        self.card_names_list = [
            # Common cards
            'knight', 'archers', 'goblins', 'minions', 'mini_pekka',
            'musketeer', 'bomber', 'baby_dragon', 'prince', 'skeleton_army',
            'witch', 'giant', 'balloon', 'pekka', 'hog_rider',
            
            # Spells
            'arrows', 'fireball', 'zap', 'lightning', 'rocket',
            'freeze', 'poison', 'tornado', 'rage', 'clone',
            
            # Buildings
            'cannon', 'goblin_hut', 'inferno_tower', 'tesla', 'bomb_tower',
            'elixir_collector', 'x_bow', 'mortar',
            
            # Add more cards as needed...
        ]
    
    def create_templates_interactive(self, capture):
        """
        Interactive mode to capture card templates from gameplay
        
        Usage:
            1. Start a match in Clash Royale
            2. This will show each card slot
            3. Type the card name and press Enter to save
            4. Repeat for all cards you want to recognize
        """
        import config
        
        print("\n" + "="*70)
        print("CARD TEMPLATE CREATOR")
        print("="*70)
        print("\nInstructions:")
        print("  1. Make sure you're in a match with cards visible")
        print("  2. For each card, type its name and press ENTER")
        print("  3. Press 's' to skip, 'q' to quit")
        print("  4. Templates will be saved to:", self.output_dir)
        print("\nCard names should be lowercase with underscores")
        print("Examples: knight, mini_pekka, goblin_barrel, fireball")
        print("="*70)
        
        input("\nPress Enter to start...")
        
        card_index = 0
        
        while True:
            try:
                frame = capture.capture_frame()
                h, w = frame.shape[:2]
                
                # Get card region
                if card_index >= len(config.CARD_REGIONS):
                    print("\n✅ All card slots captured!")
                    print(f"   Saved templates to: {self.output_dir}")
                    break
                
                region_coords = config.CARD_REGIONS[card_index]
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_image = frame[y1:y2, x1:x2]
                
                # Show the card
                display = frame.copy()
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                # Zoom card
                if card_image.size > 0:
                    card_large = cv2.resize(card_image, (300, 420))
                    
                    # Place in corner
                    display[50:470, 50:350] = card_large
                    cv2.rectangle(display, (48, 48), (352, 472), (0, 255, 0), 2)
                
                cv2.putText(display, f"Card Slot {card_index + 1}/4", 
                           (10, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display, "Type card name and press ENTER", 
                           (10, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display, "Press 's' to skip, 'q' to quit", 
                           (10, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow("Card Template Creator", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n❌ Cancelled by user")
                    break
                elif key == ord('s'):
                    print(f"  Skipped card slot {card_index + 1}")
                    card_index += 1
                    continue
                
                # Check if user pressed Enter in terminal
                # (This is a simplified version - you'd need proper input handling)
                
            except KeyboardInterrupt:
                # User typed a card name in terminal
                card_name = input(f"\nEnter name for card {card_index + 1}: ").strip().lower()
                
                if card_name:
                    # Save template
                    output_path = self.output_dir / f"{card_name}.png"
                    cv2.imwrite(str(output_path), card_image)
                    print(f"  ✅ Saved: {output_path}")
                    card_index += 1
        
        cv2.destroyAllWindows()


# Integration with FastDetector
def add_card_recognition_to_detector():
    """
    Shows how to integrate card recognition into FastDetector
    """
    
    code_example = '''
# In vision/fast_detector.py, add to __init__:
from vision.card_recognizer import CardRecognizer

class FastDetector:
    def __init__(self):
        # ... existing code ...
        
        # Add card recognizer
        self.card_recognizer = CardRecognizer(method='template')
    
    def extract_game_state(self, frame: np.ndarray) -> Dict:
        state = {
            'elixir': self.detect_elixir(frame),
            'cards': self.detect_cards(frame),
            'card_names': self.detect_card_names(frame),  # NEW!
            'match_state': self.detect_match_state(frame),
            'frame_number': self.frame_count
        }
        return state
    
    def detect_card_names(self, frame: np.ndarray) -> List[Optional[str]]:
        """Detect specific card names"""
        h, w = frame.shape[:2]
        card_names = []
        
        for i, region_coords in enumerate(config.CARD_REGIONS):
            # Only try to recognize if card is ready
            if not self.detect_cards(frame)[i]:
                card_names.append(None)
                continue
            
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_image = frame[y1:y2, x1:x2]
            card_name, confidence = self.card_recognizer.recognize_card(card_image)
            card_names.append(card_name)
        
        return card_names
'''
    
    print(code_example)


# Standalone test
def test_card_recognition():
    """Test card recognition with your current setup"""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    from capture.adb_screencap import ADBScreenCapture
    import config
    import time
    
    print("\n" + "="*70)
    print("CARD RECOGNITION TEST")
    print("="*70)
    
    # Check if templates exist
    templates_dir = Path('card_templates')
    if not templates_dir.exists() or len(list(templates_dir.glob('*.png'))) == 0:
        print("\n⚠️  No card templates found!")
        print("\nTo create templates:")
        print("  1. Take screenshots of individual cards in-game")
        print("  2. Crop just the card image (including artwork)")
        print("  3. Save as PNG in card_templates/ folder")
        print("  4. Name them: knight.png, fireball.png, etc.")
        print("\nOr use the template creator:")
        print("  python -c 'from vision.card_recognizer import CardTemplateCreator; ...'")
        return
    
    recognizer = CardRecognizer(method='template')
    
    print("\nStarting capture...")
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=5)
    
    try:
        capture.start()
        time.sleep(2)
        
        print("\n✅ Recognizing cards... Press 'q' to quit")
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            vis_frame = frame.copy()
            
            # Recognize each card
            for i, region_coords in enumerate(config.CARD_REGIONS):
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_image = frame[y1:y2, x1:x2]
                card_name, confidence = recognizer.recognize_card(card_image)
                
                # Draw result
                if card_name:
                    color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255)
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label = f"{card_name} ({confidence:.2f})"
                    cv2.putText(vis_frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                else:
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                    cv2.putText(vis_frame, "Unknown", (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            cv2.imshow("Card Recognition", vis_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_card_recognition()