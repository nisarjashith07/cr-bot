"""
Fast Card Name Detector using Template Matching
Integrates with FastDetector for real-time card recognition
Target: < 5ms per card slot
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import config


class CardMatcher:
    """
    Fast template-based card recognition
    Uses multiple matching methods for robustness
    """
    
    def __init__(self, templates_dir='card_templates', target_size=(80, 112)):
        """
        Args:
            templates_dir: Path to card template images
            target_size: Size to resize templates for matching (smaller = faster)
        """
        self.templates_dir = Path(templates_dir)
        self.target_size = target_size
        self.templates = {}
        self.card_names = []
        
        # Performance tracking
        self.match_times = []
        
        self._load_templates()
    
    def _load_templates(self):
        """Load and preprocess all card templates"""
        if not self.templates_dir.exists():
            print(f"⚠️  Template directory not found: {self.templates_dir}")
            print(f"   Creating directory...")
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n📝 To add card templates:")
            print(f"   1. Take screenshots of cards in-game")
            print(f"   2. Crop just the card (including border)")
            print(f"   3. Save as: {self.templates_dir}/<card_name>.png")
            print(f"   Examples: knight.png, fireball.png, mini_pekka.png")
            return
        
        # Load all PNG templates
        template_files = sorted(self.templates_dir.glob('*.png'))
        
        if not template_files:
            print(f"⚠️  No templates found in {self.templates_dir}")
            return
        
        for template_path in template_files:
            card_name = template_path.stem.lower().replace('-', '_')
            template = cv2.imread(str(template_path))
            
            if template is None:
                print(f"⚠️  Failed to load: {template_path}")
                continue
            
            # Resize to standard size for faster matching
            template_resized = cv2.resize(template, self.target_size, 
                                         interpolation=cv2.INTER_AREA)
            
            # Store multiple representations for robust matching
            self.templates[card_name] = {
                'bgr': template_resized,
                'gray': cv2.cvtColor(template_resized, cv2.COLOR_BGR2GRAY),
                'hsv': cv2.cvtColor(template_resized, cv2.COLOR_BGR2HSV)
            }
            
            self.card_names.append(card_name)
        
        if self.templates:
            print(f"✅ Loaded {len(self.templates)} card templates:")
            print(f"   {', '.join(self.card_names)}")
        else:
            print(f"⚠️  No valid templates loaded")
    
    def match_card(self, card_image: np.ndarray, method='multi') -> Tuple[Optional[str], float]:
        """
        Match a card image against templates
        
        Args:
            card_image: BGR image of card region
            method: 'fast' (BGR only), 'hsv' (color-based), 'multi' (multiple methods)
        
        Returns:
            (card_name, confidence) or (None, 0.0) if no good match
        """
        if not self.templates or card_image.size == 0:
            return None, 0.0
        
        # Ensure card is the right size
        if card_image.shape[:2] != self.target_size[::-1]:  # height, width vs width, height
            card_image = cv2.resize(card_image, self.target_size, 
                                   interpolation=cv2.INTER_AREA)
        
        if method == 'fast':
            return self._match_bgr(card_image)
        elif method == 'hsv':
            return self._match_hsv(card_image)
        else:  # 'multi'
            return self._match_multi(card_image)
    
    def _match_bgr(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Fast BGR matching using normalized correlation
        Speed: ~2-3ms per card
        """
        best_match = None
        best_score = 0.0
        
        for card_name, templates in self.templates.items():
            template = templates['bgr']
            
            # Use TM_CCOEFF_NORMED for good balance of speed and accuracy
            result = cv2.matchTemplate(card_image, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            
            if max_val > best_score:
                best_score = max_val
                best_match = card_name
        
        # Threshold for confidence
        if best_score > 0.65:  # Adjust based on testing
            return best_match, best_score
        
        return None, 0.0
    
    def _match_hsv(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        HSV-based matching (better for lighting variations)
        Speed: ~3-4ms per card
        """
        card_hsv = cv2.cvtColor(card_image, cv2.COLOR_BGR2HSV)
        
        best_match = None
        best_score = 0.0
        
        for card_name, templates in self.templates.items():
            template_hsv = templates['hsv']
            
            # Match using hue and saturation channels (ignore brightness)
            result = cv2.matchTemplate(card_hsv[:, :, :2], 
                                      template_hsv[:, :, :2], 
                                      cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            
            if max_val > best_score:
                best_score = max_val
                best_match = card_name
        
        if best_score > 0.60:
            return best_match, best_score
        
        return None, 0.0
    
    def _match_multi(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Multi-method matching (combines BGR and grayscale)
        More robust but slightly slower
        Speed: ~4-5ms per card
        """
        card_gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
        
        best_match = None
        best_score = 0.0
        scores = {}
        
        # Method 1: BGR matching
        for card_name, templates in self.templates.items():
            result = cv2.matchTemplate(card_image, templates['bgr'], 
                                      cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            scores[card_name] = max_val * 0.6  # 60% weight
        
        # Method 2: Grayscale matching (more robust to color variations)
        for card_name, templates in self.templates.items():
            result = cv2.matchTemplate(card_gray, templates['gray'], 
                                      cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            scores[card_name] += max_val * 0.4  # 40% weight
        
        # Find best combined score
        if scores:
            best_match = max(scores, key=scores.get)
            best_score = scores[best_match]
        
        if best_score > 0.60:
            return best_match, best_score
        
        return None, 0.0
    
    def match_all_cards(self, frame: np.ndarray, cards_ready: List[bool]) -> List[Optional[str]]:
        """
        Match all 4 card slots
        Only tries to match cards that are ready (from FastDetector)
        
        Args:
            frame: Full game frame
            cards_ready: List of 4 bools indicating which cards are ready
        
        Returns:
            List of 4 card names (None for cards not ready or not recognized)
        """
        h, w = frame.shape[:2]
        card_names = []
        
        for i, region_coords in enumerate(config.CARD_REGIONS):
            # Skip if card is not ready
            if not cards_ready[i]:
                card_names.append(None)
                continue
            
            # Extract card region
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_image = frame[y1:y2, x1:x2]
            
            # Match card
            card_name, confidence = self.match_card(card_image, method='multi')
            card_names.append(card_name)
        
        return card_names
    
    def get_stats(self) -> Dict:
        """Get performance statistics"""
        if not self.match_times:
            return {'avg_ms': 0, 'max_ms': 0, 'count': 0}
        
        return {
            'avg_ms': np.mean(self.match_times),
            'max_ms': np.max(self.match_times),
            'min_ms': np.min(self.match_times),
            'count': len(self.match_times),
            'templates_loaded': len(self.templates)
        }


def extract_card_templates_from_screenshot(screenshot_path: str, output_dir='card_templates'):
    """
    Helper tool to extract card templates from a screenshot
    Shows each card region and lets you name them
    
    Usage:
        from vision.card_matcher import extract_card_templates_from_screenshot
        extract_card_templates_from_screenshot('my_match_screenshot.png')
    """
    import config
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load screenshot
    frame = cv2.imread(screenshot_path)
    if frame is None:
        print(f"❌ Could not load image: {screenshot_path}")
        return
    
    h, w = frame.shape[:2]
    
    print("\n" + "="*70)
    print("CARD TEMPLATE EXTRACTOR")
    print("="*70)
    print(f"\nLoaded screenshot: {w}x{h}")
    print(f"Will extract {len(config.CARD_REGIONS)} card slots")
    print(f"Output directory: {output_path}")
    print("\n" + "="*70)
    
    # Extract each card
    for i, region_coords in enumerate(config.CARD_REGIONS):
        x1 = int(region_coords[0] * w)
        y1 = int(region_coords[1] * h)
        x2 = int(region_coords[2] * w)
        y2 = int(region_coords[3] * h)
        
        card_image = frame[y1:y2, x1:x2]
        
        # Show the card
        card_large = cv2.resize(card_image, (200, 280))
        
        print(f"\n--- Card Slot {i+1} ---")
        cv2.imshow(f"Card {i+1}", card_large)
        cv2.waitKey(100)
        
        # Ask for card name
        card_name = input(f"Enter card name (or 's' to skip, 'q' to quit): ").strip().lower()
        
        if card_name == 'q':
            print("❌ Cancelled")
            cv2.destroyAllWindows()
            return
        
        if card_name == 's' or not card_name:
            print("  Skipped")
            continue
        
        # Clean card name
        card_name = card_name.replace(' ', '_').replace('-', '_')
        
        # Save template
        output_file = output_path / f"{card_name}.png"
        cv2.imwrite(str(output_file), card_image)
        print(f"  ✅ Saved: {output_file}")
        
        cv2.destroyWindow(f"Card {i+1}")
    
    cv2.destroyAllWindows()
    print("\n" + "="*70)
    print("✅ Template extraction complete!")
    print(f"   Templates saved to: {output_path}")
    print("\nNext steps:")
    print("  1. Review the saved templates")
    print("  2. Add more templates from different matches")
    print("  3. Test with: python testing/test_detector.py --mode realtime")
    print("="*70)


def quick_capture_templates():
    """
    Quick tool to capture templates from live game
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    from capture.adb_screencap import ADBScreenCapture
    import time
    
    print("\n" + "="*70)
    print("LIVE CARD TEMPLATE CAPTURE")
    print("="*70)
    print("\nThis will capture card templates from your current match")
    print("Make sure you're IN A MATCH with cards visible!")
    print("\n" + "="*70)
    input("Press Enter when ready...")
    
    capture = ADBScreenCapture(config.ADB_DEVICE, target_fps=5)
    output_dir = Path('card_templates')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        capture.start()
        time.sleep(2)
        
        print("\n✅ Capture started!")
        print("Press 's' when you see a card you want to save")
        print("Press 'q' to quit")
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Show all card slots
            vis_frame = frame.copy()
            
            for i, region_coords in enumerate(config.CARD_REGIONS):
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_image = frame[y1:y2, x1:x2]
                
                # Draw box
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis_frame, f"Card {i+1}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(vis_frame, "Press 'S' to save card templates, 'Q' to quit", 
                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("Template Capture - Position cards in slots", vis_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save all visible cards
                print("\n📸 Saving cards...")
                for i, region_coords in enumerate(config.CARD_REGIONS):
                    x1 = int(region_coords[0] * w)
                    y1 = int(region_coords[1] * h)
                    x2 = int(region_coords[2] * w)
                    y2 = int(region_coords[3] * h)
                    
                    card_image = frame[y1:y2, x1:x2]
                    
                    # Show card
                    card_large = cv2.resize(card_image, (200, 280))
                    cv2.imshow(f"Card Slot {i+1}", card_large)
                    cv2.waitKey(100)
                    
                    card_name = input(f"  Card {i+1} name (or 's' to skip): ").strip().lower()
                    
                    if card_name and card_name != 's':
                        card_name = card_name.replace(' ', '_').replace('-', '_')
                        output_file = output_dir / f"{card_name}.png"
                        cv2.imwrite(str(output_file), card_image)
                        print(f"    ✅ Saved: {output_file}")
                    
                    cv2.destroyWindow(f"Card Slot {i+1}")
                
                print("\n✅ Cards saved! Capture more or press 'q' to quit")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("\n✅ Template capture complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Card template tools")
    parser.add_argument('--mode', choices=['test', 'extract', 'live'], 
                       default='test', help='Mode to run')
    parser.add_argument('--screenshot', type=str, 
                       help='Screenshot path for extract mode')
    
    args = parser.parse_args()
    
    if args.mode == 'live':
        quick_capture_templates()
    elif args.mode == 'extract':
        if not args.screenshot:
            print("❌ --screenshot required for extract mode")
        else:
            extract_card_templates_from_screenshot(args.screenshot)
    else:  # test
        matcher = CardMatcher()
        
        if not matcher.templates:
            print("\n⚠️  No templates loaded!")
            print("\nTo create templates, run:")
            print("  python vision/card_matcher.py --mode live")
            print("\nOr from a screenshot:")
            print("  python vision/card_matcher.py --mode extract --screenshot path/to/screenshot.png")
        else:
            print(f"\n✅ Templates loaded: {len(matcher.templates)}")
            print(f"   Cards: {', '.join(matcher.card_names)}")
            print("\nNext: Run test_detector.py to see card matching in action!")