"""
Fast Game State Detector - WITH CNN Card Name Detection + Tower Health OCR
Integrates the trained CNN classifier for accurate card recognition
Plus real-time tower health reading
Target: < 30ms per frame (including CNN inference)
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import config
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small
import torchvision.transforms as transforms
from pathlib import Path

# Try to import pytesseract
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("⚠️  pytesseract not available, using fallback elixir detection")


class ImprovedCardClassifier(nn.Module):
    """CNN model architecture (same as training)"""
    
    def __init__(self, num_cards: int, dropout=0.3):
        super().__init__()
        self.backbone = mobilenet_v3_small(pretrained=True)
        in_features = self.backbone.classifier[0].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_cards)
        )
        
    def forward(self, x):
        return self.backbone(x)


class CNNCardDetector:
    """Fast CNN-based card detector for real-time use"""
    
    def __init__(self, model_path='card_classifier_best_v2.pth'):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = None
        self.index_to_card = {}
        self.enabled = False
        
        # Try to load model
        if Path(model_path).exists():
            try:
                self._load_model(model_path)
                self.enabled = True
                print(f"✅ CNN card detector loaded from {model_path}")
            except Exception as e:
                print(f"⚠️  Failed to load CNN model: {e}")
                print("   Card names will be disabled")
        else:
            print(f"⚠️  CNN model not found: {model_path}")
            print("   Train model first: python improved_cnn_classifier.py")
    
    def _load_model(self, model_path):
        """Load trained CNN model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.num_cards = checkpoint['num_cards']
        
        # Get index to card name mapping
        card_mapping = checkpoint['card_mapping']
        self.index_to_card = card_mapping['index_to_card']
        self.index_to_card = {int(k): v for k, v in self.index_to_card.items()}
        
        # Initialize model
        self.model = ImprovedCardClassifier(self.num_cards, dropout=0.3)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((140, 100)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"   Cards: {self.num_cards}")
        print(f"   Device: {self.device}")
    
    @torch.no_grad()
    def predict_card(self, card_image: np.ndarray) -> tuple:
        """
        Predict card from image
        Returns: (card_name, confidence)
        """
        if not self.enabled or card_image.size == 0:
            return None, 0.0
        
        try:
            # Preprocess
            img_rgb = cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB)
            img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
            
            # Inference
            output = self.model(img_tensor)
            probabilities = torch.softmax(output, dim=1)
            
            # Get prediction
            confidence, pred_idx = probabilities.max(1)
            confidence = confidence.item()
            pred_idx = pred_idx.item()
            
            # Return if confidence is high enough
            if confidence > 0.7:
                card_name = self.index_to_card[pred_idx]
                return card_name, confidence
            
            return None, confidence
            
        except Exception as e:
            return None, 0.0


class TowerHealthDetector:
    """OCR-based tower health detector"""
    
    def __init__(self):
        self.enabled = TESSERACT_AVAILABLE
        if not self.enabled:
            print("⚠️  Tower health detection disabled (pytesseract not available)")
        
        # Cache for tower healths
        self.tower_health_cache = {
            'my_left_tower': None,
            'my_right_tower': None,
            'my_king_tower': None,
            'enemy_left_tower': None,
            'enemy_right_tower': None,
            'enemy_king_tower': None,
        }
        
        # Frame skip for OCR (OCR is expensive)
        self.ocr_frame_skip = 3
        self.ocr_counter = 0
    
    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image to make numbers more readable"""
        if img.size == 0:
            return img
        
        # Resize for better OCR
        h, w = img.shape[:2]
        if h < 30:
            scale = 30 / h
            img = cv2.resize(img, (int(w * scale), int(h * scale)), 
                           interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Increase contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Threshold to get white text on black background
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if needed (we want white text on black bg)
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
        
        return binary
    
    def read_tower_health(self, img: np.ndarray) -> Optional[int]:
        """Read health number from tower region"""
        if not self.enabled or img.size == 0:
            return None
        
        try:
            # Preprocess
            processed = self.preprocess_for_ocr(img)
            
            # OCR
            custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789'
            text = pytesseract.image_to_string(processed, config=custom_config)
            
            # Clean and parse
            text_clean = ''.join(filter(str.isdigit, text))
            
            if text_clean:
                health = int(text_clean)
                # Validate reasonable tower health range
                if 0 <= health <= 9999:
                    return health
            
            return None
            
        except Exception as e:
            return None
    
    def detect_all_tower_healths(self, frame: np.ndarray) -> Dict[str, Optional[int]]:
        """Detect all 6 tower healths"""
        h, w = frame.shape[:2]
        
        # Frame skipping to reduce OCR load
        self.ocr_counter += 1
        if self.ocr_counter < self.ocr_frame_skip:
            return self.tower_health_cache.copy()
        self.ocr_counter = 0
        
        # Extract and read each tower
        tower_healths = {}
        
        for tower_name, region_coords in config.TOWER_HEALTH_REGIONS.items():
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            # Ensure valid coordinates
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            
            if x2 > x1 and y2 > y1:
                tower_img = frame[y1:y2, x1:x2]
                health = self.read_tower_health(tower_img)
                
                # Use cache if OCR fails
                if health is not None:
                    tower_healths[tower_name] = health
                    self.tower_health_cache[tower_name] = health
                else:
                    tower_healths[tower_name] = self.tower_health_cache[tower_name]
            else:
                tower_healths[tower_name] = self.tower_health_cache[tower_name]
        
        return tower_healths


class FastDetector:
    """
    Fast detector with:
    1. Tesseract OCR for elixir
    2. Color/texture analysis for card validity
    3. CNN for card name recognition
    4. OCR for tower health reading
    """
    
    def __init__(self, enable_cnn=True, enable_tower_health=True):
        """
        Args:
            enable_cnn: Enable CNN card name detection (default: True)
            enable_tower_health: Enable tower health OCR (default: True)
        """
        self.last_elixir = 0
        self.frame_count = 0
        self.elixir_history = []
        self.ocr_frame_skip = 2
        self.ocr_counter = 0
        
        # Initialize CNN card detector
        self.cnn_detector = None
        if enable_cnn:
            self.cnn_detector = CNNCardDetector()
        
        # Initialize tower health detector
        self.tower_detector = None
        if enable_tower_health:
            self.tower_detector = TowerHealthDetector()
        
    def extract_game_state(self, frame: np.ndarray) -> Dict:
        """
        Fast game state extraction with CNN card names + tower health
        
        Returns:
            {
                'elixir': int (0-10),
                'cards': List[bool] (4 slots - True if READY to play),
                'card_names': List[Optional[str]] (4 card names or None),
                'card_confidences': List[float] (confidence scores),
                'tower_healths': Dict[str, Optional[int]] (6 tower healths),
                'match_state': str,
                'frame_number': int
            }
        """
        self.frame_count += 1
        
        # Basic detection
        cards_ready = self.detect_cards(frame)
        
        # Build state
        state = {
            'elixir': self.detect_elixir(frame),
            'cards': cards_ready,
            'match_state': self.detect_match_state(frame),
            'frame_number': self.frame_count
        }
        
        # Add CNN card names
        if self.cnn_detector and self.cnn_detector.enabled:
            card_names = []
            card_confidences = []
            
            h, w = frame.shape[:2]
            for i, region_coords in enumerate(config.CARD_REGIONS):
                if not cards_ready[i]:
                    card_names.append(None)
                    card_confidences.append(0.0)
                    continue
                
                # Extract card region
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                card_image = frame[y1:y2, x1:x2]
                card_name, confidence = self.cnn_detector.predict_card(card_image)
                
                card_names.append(card_name)
                card_confidences.append(confidence)
            
            state['card_names'] = card_names
            state['card_confidences'] = card_confidences
        else:
            state['card_names'] = [None, None, None, None]
            state['card_confidences'] = [0.0, 0.0, 0.0, 0.0]
        
        # Add tower healths
        if self.tower_detector and self.tower_detector.enabled:
            state['tower_healths'] = self.tower_detector.detect_all_tower_healths(frame)
        else:
            state['tower_healths'] = {
                'my_left_tower': None,
                'my_right_tower': None,
                'my_king_tower': None,
                'enemy_left_tower': None,
                'enemy_right_tower': None,
                'enemy_king_tower': None,
            }
        
        return state
    
    def detect_elixir(self, frame: np.ndarray) -> int:
        """Detect elixir using pytesseract OCR"""
        h, w = frame.shape[:2]
        
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        
        elixir_region = frame[y1:y2, x1:x2]
        
        if elixir_region.size == 0:
            return self.last_elixir
        
        # Frame skipping
        self.ocr_counter += 1
        if self.ocr_counter < self.ocr_frame_skip and self.last_elixir >= 0:
            return self.last_elixir
        self.ocr_counter = 0
        
        if TESSERACT_AVAILABLE:
            try:
                elixir_large = cv2.resize(elixir_region, (150, 80), 
                                         interpolation=cv2.INTER_CUBIC)
                gray = cv2.cvtColor(elixir_large, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
                thresh_inv = cv2.bitwise_not(thresh)
                
                custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789'
                text = pytesseract.image_to_string(thresh_inv, config=custom_config)
                text_clean = ''.join(filter(str.isdigit, text))
                
                if text_clean:
                    elixir = int(text_clean)
                    if 0 <= elixir <= 10:
                        self.elixir_history.append(elixir)
                        if len(self.elixir_history) > 3:
                            self.elixir_history.pop(0)
                        
                        smoothed = int(np.median(self.elixir_history))
                        self.last_elixir = smoothed
                        return smoothed
            except:
                pass
        
        return self._detect_elixir_fallback(elixir_region)
    
    def _detect_elixir_fallback(self, elixir_region: np.ndarray) -> int:
        """Fallback elixir detection"""
        if elixir_region.shape[0] < 30 or elixir_region.shape[1] < 30:
            elixir_region = cv2.resize(elixir_region, (80, 80))
        
        b, g, r = cv2.split(elixir_region)
        white_mask = (r > 200) & (g > 200) & (b > 200)
        
        white_pixels = np.count_nonzero(white_mask)
        total_pixels = white_mask.size
        
        if total_pixels == 0:
            return self.last_elixir
        
        white_ratio = white_pixels / total_pixels
        elixir = min(10, max(0, int(white_ratio * 45)))
        
        return elixir
    
    def detect_cards(self, frame: np.ndarray) -> List[bool]:
        """Detect which card slots have READY cards"""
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
            
            is_ready = self._is_card_ready(card_region)
            cards.append(is_ready)
        
        return cards
    
    def _is_card_ready(self, card_region: np.ndarray) -> bool:
        """Check if card is READY (not empty/greyed)"""
        if card_region.size == 0 or card_region.shape[0] < 10:
            return False
        
        hsv = cv2.cvtColor(card_region, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
        
        # Check for empty slot (uniform gradient)
        hue_std = np.std(h_channel)
        sat_std = np.std(s_channel)
        val_std = np.std(v_channel)
        
        is_very_uniform = (hue_std < 20 and sat_std < 30 and val_std < 35)
        hue_range = np.ptp(h_channel)
        is_narrow_color_range = hue_range < 40
        avg_saturation = np.mean(s_channel)
        is_medium_saturation = 40 < avg_saturation < 120
        
        if is_very_uniform and is_narrow_color_range and is_medium_saturation:
            return False
        
        # Check for greyed card (low saturation)
        saturated_pixels = np.sum(s_channel > 60)
        total_pixels = s_channel.size
        saturated_ratio = saturated_pixels / total_pixels if total_pixels > 0 else 0
        
        if saturated_ratio < 0.10:
            return False
        
        if saturated_ratio < 0.15:
            return False
        
        # Check texture
        gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_score = np.var(laplacian)
        
        if texture_score < 50:
            return False
        
        # Check brightness
        avg_brightness = np.mean(v_channel)
        if avg_brightness < 40:
            return False
        
        # Check color diversity
        if hue_std < 15:
            return False
        
        return True
    
    def detect_match_state(self, frame: np.ndarray) -> str:
        """Detect if in match or menu"""
        h, w = frame.shape[:2]
        bottom_region = frame[int(h*0.8):, :]
        
        if bottom_region.size == 0:
            return 'unknown'
        
        gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        if avg_brightness > 50:
            return 'in_match'
        else:
            return 'menu'
    
    def visualize_detection(self, frame: np.ndarray, game_state: Dict) -> np.ndarray:
        """Draw detection results with CNN card names + tower health"""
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
        
        # Draw card status with CNN names
        cv2.putText(vis_frame, "Cards (CNN):", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        card_names = game_state.get('card_names', [None] * 4)
        card_confidences = game_state.get('card_confidences', [0.0] * 4)
        
        for i, is_ready in enumerate(game_state['cards']):
            status = "●" if is_ready else "○"
            color = (0, 255, 0) if is_ready else (100, 100, 100)
            cv2.putText(vis_frame, status, (100 + i*160, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            
            # Draw card name with confidence
            if card_names[i]:
                name_display = card_names[i].replace('_', ' ').title()
                conf = card_confidences[i]
                
                # Color based on confidence
                if conf > 0.9:
                    name_color = (0, 255, 0)  # Green - high confidence
                elif conf > 0.8:
                    name_color = (0, 255, 255)  # Yellow - medium
                else:
                    name_color = (0, 165, 255)  # Orange - low
                
                cv2.putText(vis_frame, name_display, (60 + i*160, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, name_color, 1)
                cv2.putText(vis_frame, f"{conf:.2f}", (70 + i*160, 165),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            else:
                cv2.putText(vis_frame, "???", (85 + i*160, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
        
        # Draw tower healths
        tower_healths = game_state.get('tower_healths', {})
        
        # Enemy towers (top)
        y_pos = 200
        cv2.putText(vis_frame, "Enemy Towers:", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        enemy_left = tower_healths.get('enemy_left_tower')
        enemy_right = tower_healths.get('enemy_right_tower')
        enemy_king = tower_healths.get('enemy_king_tower')
        
        cv2.putText(vis_frame, f"L: {enemy_left if enemy_left else '????'}", 
                   (10, y_pos + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(vis_frame, f"K: {enemy_king if enemy_king else '????'}", 
                   (10, y_pos + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(vis_frame, f"R: {enemy_right if enemy_right else '????'}", 
                   (10, y_pos + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # My towers (bottom)
        y_pos = 350
        cv2.putText(vis_frame, "My Towers:", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        my_left = tower_healths.get('my_left_tower')
        my_right = tower_healths.get('my_right_tower')
        my_king = tower_healths.get('my_king_tower')
        
        cv2.putText(vis_frame, f"L: {my_left if my_left else '????'}", 
                   (10, y_pos + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"K: {my_king if my_king else '????'}", 
                   (10, y_pos + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"R: {my_right if my_right else '????'}", 
                   (10, y_pos + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Summary
        ready_count = sum(game_state['cards'])
        cv2.putText(vis_frame, f"Ready: {ready_count}/4", (w - 200, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # CNN status
        cnn_status = "CNN: ON" if self.cnn_detector and self.cnn_detector.enabled else "CNN: OFF"
        cv2.putText(vis_frame, cnn_status, (w - 200, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Tower OCR status
        tower_status = "Towers: ON" if self.tower_detector and self.tower_detector.enabled else "Towers: OFF"
        cv2.putText(vis_frame, tower_status, (w - 200, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Match state
        cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Draw card regions
        self._draw_debug_regions(vis_frame, game_state['cards'], card_names)
        
        # Draw tower health regions
        self._draw_tower_regions(vis_frame, tower_healths)
        
        return vis_frame
    
    def _draw_debug_regions(self, frame: np.ndarray, cards_ready: List[bool],
                           card_names: List[Optional[str]]):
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
            
            color = (0, 255, 0) if cards_ready[i] else (0, 0, 255)
            thickness = 2 if cards_ready[i] else 1
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Add card name at bottom
            if card_names[i]:
                name_short = card_names[i].replace('_', ' ')[:10]
                cv2.putText(frame, name_short, (x1 + 5, y2 + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def _draw_tower_regions(self, frame: np.ndarray, tower_healths: Dict[str, Optional[int]]):
        """Draw tower health detection regions"""
        h, w = frame.shape[:2]
        
        for tower_name, region_coords in config.TOWER_HEALTH_REGIONS.items():
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            # Ensure valid coordinates
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            
            # Color based on tower type
            if 'enemy' in tower_name:
                color = (0, 0, 255)  # Red for enemy
            else:
                color = (0, 255, 0)  # Green for friendly
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            
            # Draw health value if available
            health = tower_healths.get(tower_name)
            if health is not None:
                cv2.putText(frame, str(health), (x1 + 2, y1 - 2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)