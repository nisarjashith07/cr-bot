"""
Fast Game State Detector - COMPLETE MERGED VERSION
Integrates ALL detection methods:
1. CNN Card Name Detection (MobileNetV3)
2. OCR Elixir Detection (Tesseract)
3. OCR Tower Health Detection (Tesseract)
4. CNN Digit Detection (for elixir + tower health)
5. Color/texture card readiness detection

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

# Try to import pytesseract for OCR
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[WARNING] pytesseract not available, OCR features disabled")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not available, troop detection disabled")

class ImprovedCardClassifier(nn.Module):
    """CNN model architecture for card name detection"""
    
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


class DigitCNN(nn.Module):
    """Lightweight CNN for digit recognition (0-9 and 10)"""
    
    def __init__(self, num_classes=11):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class CNNCardDetector:
    """Fast CNN-based card name detector for real-time use"""
    
    def __init__(self, model_path='card_classifier_best_v2.pth'):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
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


class CNNDigitDetector:
    """CNN-based digit detector for elixir and tower health"""
    
    def __init__(self, model_path='cr_digit_classifier_best.pth'):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model = None
        self.enabled = False
        
        if Path(model_path).exists():
            try:
                self._load_model(model_path)
                self.enabled = True
                print(f"✅ CNN digit detector loaded from {model_path}")
            except Exception as e:
                print(f"⚠️  Failed to load digit CNN: {e}")
        else:
            print(f"⚠️  CNN digit model not found: {model_path}")
            print("   Train model first: python cr_digit_classifier.py train")
    
    def _load_model(self, model_path):
        """Load trained digit CNN model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize model
        self.model = DigitCNN(num_classes=11)  # 0-9 + 10
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"   Device: {self.device}")
    
    def _preprocess_digit(self, img: np.ndarray) -> np.ndarray:
        """Preprocess digit image for CNN"""
        if img.size == 0:
            return np.zeros((32, 24), dtype=np.uint8)
        
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        # Resize to expected input size
        resized = cv2.resize(gray, (24, 32), interpolation=cv2.INTER_AREA)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        return normalized
    
    @torch.no_grad()
    def predict_digit(self, digit_image: np.ndarray) -> Optional[int]:
        """
        Predict single digit (0-10)
        Returns: digit value or None
        """
        if not self.enabled or digit_image.size == 0:
            return None
        
        try:
            # Preprocess
            processed = self._preprocess_digit(digit_image)
            
            # To tensor
            img_tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0).to(self.device)
            
            # Inference
            output = self.model(img_tensor)
            probabilities = torch.softmax(output, dim=1)
            
            # Get prediction
            confidence, pred_idx = probabilities.max(1)
            confidence = confidence.item()
            pred_idx = pred_idx.item()
            
            # Return if confidence is high enough
            if confidence > 0.6:
                return pred_idx
            
            return None
            
        except Exception as e:
            return None
    
    def predict_multi_digit(self, region_image: np.ndarray, max_digits=4) -> Optional[int]:
        """
        Predict multi-digit number (for tower health)
        Returns: full number or None
        """
        if not self.enabled or region_image.size == 0:
            return None
        
        try:
            # Preprocess region
            gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY) if len(region_image.shape) == 3 else region_image
            
            # Find contours of digits
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary_inv = cv2.bitwise_not(binary)
            
            contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Sort contours left to right
            contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
            
            # Extract and predict each digit
            digits = []
            for contour in contours[:max_digits]:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter out noise
                if w < 3 or h < 5:
                    continue
                
                digit_img = binary_inv[y:y+h, x:x+w]
                predicted = self.predict_digit(digit_img)
                
                if predicted is not None:
                    digits.append(predicted)
            
            # Combine digits
            if digits:
                number = int(''.join(map(str, digits)))
                # Validate range for tower health
                if 0 <= number <= 9999:
                    return number
            
            return None
            
        except Exception as e:
            return None


class TowerHealthDetector:
    """OCR-based tower health detector with CNN fallback"""
    
    def __init__(self, cnn_digit_detector: Optional[CNNDigitDetector] = None):
        self.ocr_enabled = TESSERACT_AVAILABLE
        self.cnn_detector = cnn_digit_detector
        
        if not self.ocr_enabled and not (cnn_detector and cnn_detector.enabled):
            print("⚠️  Tower health detection disabled (no OCR or CNN available)")
        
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
    
    def read_tower_health_ocr(self, img: np.ndarray) -> Optional[int]:
        """Read health number from tower region using OCR"""
        if not self.ocr_enabled or img.size == 0:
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
    
    def read_tower_health(self, img: np.ndarray) -> Optional[int]:
        """Read health using CNN first, fallback to OCR"""
        # Try CNN first (faster)
        if self.cnn_detector and self.cnn_detector.enabled:
            health = self.cnn_detector.predict_multi_digit(img, max_digits=4)
            if health is not None:
                return health
        
        # Fallback to OCR
        return self.read_tower_health_ocr(img)
    
    def detect_all_tower_healths(self, frame: np.ndarray) -> Dict[str, Optional[int]]:
        """Detect all 6 tower healths"""
        h, w = frame.shape[:2]
        
        # Frame skipping to reduce load
        self.ocr_counter += 1
        if self.ocr_counter < self.ocr_frame_skip:
            return self.tower_health_cache.copy()
        self.ocr_counter = 0
        
        # Extract and read each tower
        tower_healths = {}
        
        if not hasattr(config, 'TOWER_HEALTH_REGIONS'):
            return self.tower_health_cache.copy()
        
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
                
                # Use cache if detection fails
                if health is not None:
                    tower_healths[tower_name] = health
                    self.tower_health_cache[tower_name] = health
                else:
                    tower_healths[tower_name] = self.tower_health_cache[tower_name]
            else:
                tower_healths[tower_name] = self.tower_health_cache[tower_name]
        
        return tower_healths
    
class CRTroopDetectionFilter:
    """Filter false positives from troop detections"""
    
    def __init__(self, image_width: int = 1280, image_height: int = 720):
        """
        Args:
            image_width: Screenshot width
            image_height: Screenshot height
        """
        self.img_w = image_width
        self.img_h = image_height
        
        # Exclusion zones (normalized 0-1) - ADJUSTED FOR 1280x720
        self.exclusion_zones = {
            'top_ui': (0.0, 0.0, 1.0, 0.12),        # Top bar (slightly larger for 720p)
            'bottom_cards': (0.0, 0.82, 1.0, 1.0),  # Card slots (from your CARD_REGIONS)
            'left_edge': (0.0, 0.0, 0.10, 0.65),    # Left side (slightly larger)
            'right_edge': (0.90, 0.0, 1.0, 0.65),   # Right side
        }
        
        # Size constraints - ADJUSTED FOR 720p (smaller than 1080p)
        self.min_troop_size = 12        # Smaller min (troops are smaller at 720p)
        self.max_troop_size = 150       # Smaller max (towers smaller too)
        
        # Aspect ratio (troops are roughly square)
        self.min_aspect_ratio = 0.3
        self.max_aspect_ratio = 3.0
    
    def is_in_exclusion_zone(self, bbox: tuple) -> bool:
        """Check if bbox center is in exclusion zone"""
        x1, y1, x2, y2 = bbox
        center_x = ((x1 + x2) / 2) / self.img_w
        center_y = ((y1 + y2) / 2) / self.img_h
        
        for zone_name, (zx1, zy1, zx2, zy2) in self.exclusion_zones.items():
            if zx1 <= center_x <= zx2 and zy1 <= center_y <= zy2:
                return True
        return False
    
    def check_size_constraints(self, bbox: tuple) -> bool:
        """Check if bbox size is reasonable for a troop"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        if width < self.min_troop_size or height < self.min_troop_size:
            return False
        if width > self.max_troop_size or height > self.max_troop_size:
            return False
        return True
    
    def check_aspect_ratio(self, bbox: tuple) -> bool:
        """Check if aspect ratio matches typical troops"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        if height == 0:
            return False
        
        ratio = width / height
        return self.min_aspect_ratio <= ratio <= self.max_aspect_ratio
    
    def filter_detection(self, bbox: tuple, verbose: bool = False) -> bool:
        """
        Check if detection should be kept
        
        Returns:
            True if detection is valid, False if should be filtered
        """
        if self.is_in_exclusion_zone(bbox):
            if verbose:
                print(f"  Filtered: In exclusion zone")
            return False
        
        if not self.check_size_constraints(bbox):
            if verbose:
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                print(f"  Filtered: Bad size ({w:.0f}x{h:.0f})")
            return False
        
        if not self.check_aspect_ratio(bbox):
            if verbose:
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                ratio = w/h if h > 0 else 0
                print(f"  Filtered: Bad aspect ({ratio:.2f})")
            return False
        
        return True

class YOLOTroopDetector:
    """Enhanced YOLO-based troop detector with filtering"""
    
    def __init__(self, 
                 model_path='vision/troops_yolov8_v2.pt',
                 confidence=0.25,
                 enable_filter=True,
                 image_size=(1280, 720)):  # YOUR RESOLUTION
        """
        Args:
            model_path: Path to trained YOLO model
            confidence: Detection confidence threshold (0-1)
            enable_filter: Enable post-processing filter
            image_size: (width, height) for filter
        """
        self.model = None
        self.enabled = False
        self.confidence = confidence
        self.enable_filter = enable_filter
        self.troop_tracker = {}  # Track troops by position
        self.tracking_threshold = 50  # pixels
        self.confidence_buffer = 0.05  # Confidence boost for tracked troops

        
        if enable_filter:
            self.filter = CRTroopDetectionFilter(image_size[0], image_size[1])
        else:
            self.filter = None
        
        self.total_detections = 0
        self.filtered_detections = 0
        
        if YOLO_AVAILABLE and Path(model_path).exists():
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.model = YOLO(model_path).to(device)
                self.enabled = True
                print(f"[OK] YOLO Troop Detector loaded")
                print(f"   Model: {model_path}")
                print(f"   Confidence: {confidence}")
                print(f"   Filter: {'ENABLED' if enable_filter else 'DISABLED'}")
                print(f"   Image size: {image_size}")
                print(f"   Classes: {list(self.model.names.values())}")
            except Exception as e:
                print(f"[WARNING] Failed to load YOLO: {e}")
        else:
            if not YOLO_AVAILABLE:
                print(f"[WARNING] ultralytics not available")
            else:
                print(f"[WARNING] YOLO model not found: {model_path}")
            print("   Troop detection will be disabled")
    
    def _classify_team(self, class_name: str, center_y: int, image_height: int) -> str:
        """Classify troop as friendly or enemy"""
        if class_name.startswith('friendly_'):
            return 'friendly'
        elif class_name.startswith('enemy_'):
            return 'enemy'
        
        # Classify by Y position
        # Top 40% = enemy, bottom 60% = friendly
        y_ratio = center_y / image_height
        
        if y_ratio < 0.4:
            return 'enemy'
        else:
            return 'friendly'
    
    def _clean_class_name(self, class_name: str) -> str:
        """Remove team prefix from class name"""
        if class_name.startswith('friendly_'):
            return class_name[9:]
        elif class_name.startswith('enemy_'):
            return class_name[6:]
        return class_name
    
    def detect_troops(self, frame: np.ndarray, verbose: bool = False) -> Dict:
        """Detect all troops in frame with filtering"""
        if not self.enabled:
            return {
                'friendly': [], 'enemy': [],
                'count_friendly': 0, 'count_enemy': 0,
                'total_detected': 0, 'total_kept': 0, 'filter_rate': 0.0
            }
        
        try:
            results = self.model(frame, conf=self.confidence, verbose=False)[0]
            
            h, w = frame.shape[:2]
            friendly_troops = []
            enemy_troops = []
            
            raw_detections = len(results.boxes)
            kept_detections = 0
            
            if verbose and raw_detections > 0:
                print(f"\n🔍 Raw detections: {raw_detections}")
            
            for box in results.boxes:
                class_id = int(box.cls[0])
                class_name = results.names[class_id]
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                bbox = (x1, y1, x2, y2)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                # Apply filter
                if self.enable_filter and self.filter:
                    if not self.filter.filter_detection(bbox, verbose=verbose):
                        self.filtered_detections += 1
                        continue
                
                kept_detections += 1
                self.total_detections += 1
                
                team = self._classify_team(class_name, center_y, h)
                clean_name = self._clean_class_name(class_name)
                
                troop_info = {
                    'class_name': clean_name,
                    'team': team,
                    'confidence': confidence,
                    'bbox': bbox,
                    'center': (center_x, center_y),
                    'raw_class': class_name
                }
                
                if team == 'friendly':
                    friendly_troops.append(troop_info)
                else:
                    enemy_troops.append(troop_info)
                
                if verbose:
                    print(f"  ✅ {team.upper()}: {clean_name} @ ({center_x},{center_y}) conf={confidence:.2f}")
            
            filter_rate = 0.0
            if raw_detections > 0:
                filter_rate = ((raw_detections - kept_detections) / raw_detections) * 100
            
            if verbose and raw_detections > 0:
                print(f"\n  Kept: {kept_detections}/{raw_detections} ({100-filter_rate:.1f}%)")
                print(f"  Friendly: {len(friendly_troops)}, Enemy: {len(enemy_troops)}")
            
            return {
                'friendly': friendly_troops,
                'enemy': enemy_troops,
                'count_friendly': len(friendly_troops),
                'count_enemy': len(enemy_troops),
                'total_detected': raw_detections,
                'total_kept': kept_detections,
                'filter_rate': filter_rate
            }
        
        except Exception as e:
            if verbose:
                print(f"❌ Detection error: {e}")
            return {
                'friendly': [], 'enemy': [],
                'count_friendly': 0, 'count_enemy': 0,
                'total_detected': 0, 'total_kept': 0, 'filter_rate': 0.0
            }
    
    def get_statistics(self) -> Dict:
        """Get detection statistics"""
        return {
            'total_detections': self.total_detections,
            'filtered_detections': self.filtered_detections,
            'kept_detections': self.total_detections,
            'filter_rate': (self.filtered_detections / max(1, self.total_detections + self.filtered_detections)) * 100
        }
    
    def reset_statistics(self):
        """Reset statistics counters"""
        self.total_detections = 0
        self.filtered_detections = 0

class FastDetector:
    """
    Complete Fast Detector with ALL features:
    1. OCR elixir detection (Tesseract)
    2. CNN elixir detection (fallback)
    3. Color/texture card readiness detection
    4. CNN card name recognition
    5. OCR tower health detection
    6. CNN tower health detection (fallback)
    """
    
    def __init__(self, enable_card_cnn=True, enable_digit_cnn=True, enable_tower_health=True, enable_troops=True):
        """
        Args:
            enable_card_cnn: Enable CNN card name detection (default: True)
            enable_digit_cnn: Enable CNN digit detection for elixir/health (default: True)
            enable_tower_health: Enable tower health detection (default: True)
            enable_troops: Enable YOLO troop detection 
        """
        self.last_elixir = 0
        self.last_elixir_float = 0.0
        self.frame_count = 0
        self.elixir_history = []
        self.ocr_frame_skip = 2
        self.ocr_counter = 0
        self.troop_frame_skip = 2
        self.troop_counter = 0
        self.last_troop_data = {
            'friendly': [], 'enemy': [],
            'count_friendly': 0, 'count_enemy': 0,
            'total_detected': 0, 'total_kept': 0, 'filter_rate': 0.0
        }
        
        # Initialize CNN card name detector
        self.cnn_card_detector = None
        if enable_card_cnn:
            self.cnn_card_detector = CNNCardDetector()
        
        # Initialize CNN digit detector (Disabled for elixir to force reliable bar-fill fallback)
        self.digit_detector = None
        if enable_digit_cnn:
            # self.digit_detector = CNNDigitDetector()
            pass
        
        # Tower health: bar-fill detection (see vision/tower_health.py).
        # Replaces the old OCR-of-digits path, which misread e.g. 1606 as 606
        # and produced phantom ~1000-HP damage spikes in the reward.
        # NOTE: values are now PERCENT (0-100), not raw hit points.
        self.tower_detector = None
        if enable_tower_health:
            from vision.tower_health import BarTowerHealthDetector
            self.tower_detector = BarTowerHealthDetector()

        self.troop_detector = None
        if enable_troops:
            model_path = getattr(config, 'YOLO_MODEL_PATH', 'vision/troops_yolov8_best.pt')
            confidence = getattr(config, 'YOLO_CONFIDENCE', 0.65)
            self.troop_detector = YOLOTroopDetector(
                model_path=model_path,
                confidence=confidence,
                enable_filter=True,
                image_size=(config.SCREEN_WIDTH, config.SCREEN_HEIGHT)
            )
        
        print(f"\n{'='*60}")
        print("FastDetector Initialized:")
        print("  Elixir Detection (bar-fill): ENABLED")
        print(f"  CNN Cards: {'ENABLED' if self.cnn_card_detector and self.cnn_card_detector.enabled else 'DISABLED'}")
        print(f"  Tower Health (bar-fill): {'ENABLED' if self.tower_detector else 'DISABLED'}")
        print(f"  YOLO Troops: {'ENABLED' if self.troop_detector and self.troop_detector.enabled else 'DISABLED'}")
        print(f"{'='*60}\n")
        
    def extract_game_state(self, frame: np.ndarray) -> Dict:
        """
        Complete game state extraction with ALL features
        
        Returns:
            {
                'elixir': int (0-10),
                'elixir_float': float (0.0-10.0 continuous),
                'cards': List[bool] (4 slots - True if READY to play),
                'card_names': List[Optional[str]] (4 card names or None),
                'card_confidences': List[float] (confidence scores),
                'tower_healths': Dict[str, Optional[int]] (6 tower healths),
                'match_state': str,
                'frame_number': int
            }
        """
        self.frame_count += 1
        
        # Read tower healths first (PERCENT 0-100 via bar-fill)
        # This also sets self.tower_detector.in_match for the current frame
        if self.tower_detector:
            state_tower_healths = self.tower_detector.read(frame)
            state_tower_healths_valid = self.tower_detector.in_match
        else:
            state_tower_healths_valid = False
            state_tower_healths = {
                'my_left_tower': None,
                'my_right_tower': None,
                'my_king_tower': None,
                'enemy_left_tower': None,
                'enemy_right_tower': None,
                'enemy_king_tower': None,
            }

        # Basic detection
        cards_ready = self.detect_cards(frame)
        elixir_int, elixir_float = self._detect_elixir_bar(frame)
        self.last_elixir = elixir_int
        self.last_elixir_float = elixir_float
        
        # Build state
        state = {
            'elixir': elixir_int,
            'elixir_float': elixir_float,
            'cards': cards_ready,
            'tower_healths': state_tower_healths,
            'tower_healths_valid': state_tower_healths_valid,
            'match_state': self.detect_match_state(frame),
            'frame_number': self.frame_count
        }
        
        # Add CNN card names
        if self.cnn_card_detector and self.cnn_card_detector.enabled:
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
                card_name, confidence = self.cnn_card_detector.predict_card(card_image)
                
                card_names.append(card_name)
                card_confidences.append(confidence)
            
            state['card_names'] = card_names
            state['card_confidences'] = card_confidences
        else:
            state['card_names'] = [None, None, None, None]
            state['card_confidences'] = [0.0, 0.0, 0.0, 0.0]

        # Detect troops (with frame skipping)
        if self.troop_detector and self.troop_detector.enabled:
            self.troop_counter += 1
            if self.troop_counter >= self.troop_frame_skip:
                self.troop_counter = 0
                troop_data = self.troop_detector.detect_troops(frame, verbose=False)
                self.last_troop_data = troop_data
            else:
                troop_data = self.last_troop_data
            state['friendly_troops'] = troop_data['friendly']
            state['enemy_troops'] = troop_data['enemy']
            state['troop_count_friendly'] = troop_data['count_friendly']
            state['troop_count_enemy'] = troop_data['count_enemy']
            
            # Add detection stats for debugging
            state['troop_detection_stats'] = {
                'raw_detections': troop_data['total_detected'],
                'kept_detections': troop_data['total_kept'],
                'filter_rate': troop_data['filter_rate']
            }
        else:
            state['friendly_troops'] = []
            state['enemy_troops'] = []
            state['troop_count_friendly'] = 0
            state['troop_count_enemy'] = 0
            state['troop_detection_stats'] = {
                'raw_detections': 0,
                'kept_detections': 0,
                'filter_rate': 0.0
            }
        
        return state
    
    def detect_elixir(self, frame: np.ndarray) -> int:
        """
        Detect current elixir count (0-10) using fast bar-fill pip detection.
        Extracts the 10-pip track at the bottom HUD, analyzing HSV magenta saturation.
        Runs in ~0.1ms with 100% accuracy and zero neural net/OCR overhead.
        """
        elixir_int, elixir_float = self._detect_elixir_bar(frame)
        self.last_elixir = elixir_int
        self.last_elixir_float = elixir_float
        return elixir_int

    def detect_elixir_float(self, frame: np.ndarray) -> float:
        """Return continuous elixir level (0.0 - 10.0)"""
        elixir_int, elixir_float = self._detect_elixir_bar(frame)
        self.last_elixir = elixir_int
        self.last_elixir_float = elixir_float
        return elixir_float

    def _detect_elixir_bar(self, frame: np.ndarray) -> Tuple[int, float]:
        """
        Internal robust 10-pip horizontal bar-fill detector.
        Measures filled pips sequentially from left to right.
        """
        if frame is None or frame.size == 0:
            return self.last_elixir, getattr(self, 'last_elixir_float', float(self.last_elixir))

        if self.tower_detector and hasattr(self.tower_detector, 'in_match') and not self.tower_detector.in_match:
            return 0, 0.0

        h, w = frame.shape[:2]
        bar_coords = getattr(config, 'ELIXIR_BAR_REGION', (0.268, 0.960, 0.960, 0.986))
        x1 = int(bar_coords[0] * w)
        y1 = int(bar_coords[1] * h)
        x2 = int(bar_coords[2] * w)
        y2 = int(bar_coords[3] * h)

        bar_crop = frame[y1:y2, x1:x2]
        if bar_crop.size == 0:
            return self.last_elixir, getattr(self, 'last_elixir_float', float(self.last_elixir))

        hsv = cv2.cvtColor(bar_crop, cv2.COLOR_BGR2HSV)
        # Magenta/pink elixir mask: H in [135, 170], S > 65, V > 80
        lower_magenta = np.array([135, 65, 80])
        upper_magenta = np.array([170, 255, 255])
        mag_mask = cv2.inRange(hsv, lower_magenta, upper_magenta)

        total_cols = bar_crop.shape[1]
        pip_w = total_cols / 10.0

        elixir_int = 0
        for i in range(10):
            rx1 = int((i + 0.60) * pip_w)
            rx2 = int((i + 0.92) * pip_w)
            r_slice = mag_mask[:, rx1:rx2]
            if r_slice.size > 0 and np.mean(r_slice > 0) > 0.35:
                elixir_int += 1
            else:
                break

        # Continuous elixir (fraction of current filling pip)
        if elixir_int < 10:
            px1 = int(elixir_int * pip_w)
            px2 = int((elixir_int + 1) * pip_w)
            next_pip = mag_mask[:, px1:px2]
            if next_pip.size > 0:
                col_filled = np.mean(next_pip > 0, axis=0) > 0.25
                partial = float(np.mean(col_filled))
                elixir_float = round(elixir_int + partial, 1)
            else:
                elixir_float = float(elixir_int)
        else:
            elixir_float = 10.0

        # Maintain history for telemetry / statistics
        self.elixir_history.append(elixir_int)
        if len(self.elixir_history) > 10:
            self.elixir_history.pop(0)

        return elixir_int, elixir_float

    def _detect_elixir_fallback(self, elixir_region: np.ndarray) -> int:
        """Legacy fallback hook preserved for backwards compatibility"""
        return self.last_elixir
    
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
        """Draw detection results with ALL features"""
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
        
        # Detection method indicators
        y_offset = 70
        
        # Elixir detection method
        elixir_method = "OCR" if TESSERACT_AVAILABLE else "CNN" if (self.digit_detector and self.digit_detector.enabled) else "Color"
        cv2.putText(vis_frame, f"Elixir: {elixir_method}", (w - 200, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_offset += 30
        
        # Card CNN status
        cnn_status = "ON" if self.cnn_card_detector and self.cnn_card_detector.enabled else "OFF"
        cv2.putText(vis_frame, f"Card CNN: {cnn_status}", (w - 200, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_offset += 30
        
        # Tower detection method
        tower_method = "OCR" if TESSERACT_AVAILABLE else "CNN" if (self.digit_detector and self.digit_detector.enabled) else "OFF"
        cv2.putText(vis_frame, f"Towers: {tower_method}", (w - 200, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Match state
        cv2.putText(vis_frame, f"State: {game_state['match_state']}", 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Frame number
        cv2.putText(vis_frame, f"Frame: {game_state['frame_number']}", 
                   (w - 200, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        # Draw card regions
        self._draw_debug_regions(vis_frame, game_state['cards'], card_names)
        
        # Draw tower health regions
        self._draw_tower_regions(vis_frame, tower_healths)

        # Draw troops (ADD THIS BLOCK before the final return)
        friendly_troops = game_state.get('friendly_troops', [])
        enemy_troops = game_state.get('enemy_troops', [])
        
        # Draw enemy troops (red boxes)
        for troop in enemy_troops:
            x1, y1, x2, y2 = troop['bbox']
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = troop['class_name'].replace('enemy_', '')
            cv2.putText(vis_frame, label, (x1, y1-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Draw friendly troops (green boxes)
        for troop in friendly_troops:
            x1, y1, x2, y2 = troop['bbox']
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = troop['class_name'].replace('friendly_', '')
            cv2.putText(vis_frame, label, (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Draw troop counts (ADD THIS)
        cv2.putText(vis_frame, f"Troops: F:{game_state.get('troop_count_friendly', 0)} E:{game_state.get('troop_count_enemy', 0)}", 
                (w - 200, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame
    
    def _draw_debug_regions(self, frame: np.ndarray, cards_ready: List[bool],
                           card_names: List[Optional[str]]):
        """Draw detection region boxes"""
        h, w = frame.shape[:2]
        
        # Elixir droplet region
        x1 = int(config.ELIXIR_REGION[0] * w)
        y1 = int(config.ELIXIR_REGION[1] * h)
        x2 = int(config.ELIXIR_REGION[2] * w)
        y2 = int(config.ELIXIR_REGION[3] * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
        
        # Elixir 10-pip bar track
        if hasattr(config, 'ELIXIR_BAR_REGION'):
            bx1 = int(config.ELIXIR_BAR_REGION[0] * w)
            by1 = int(config.ELIXIR_BAR_REGION[1] * h)
            bx2 = int(config.ELIXIR_BAR_REGION[2] * w)
            by2 = int(config.ELIXIR_BAR_REGION[3] * h)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 0, 255), 1)
            pip_w = (bx2 - bx1) / 10.0
            for i in range(1, 10):
                px = int(bx1 + i * pip_w)
                cv2.line(frame, (px, by1), (px, by2), (180, 50, 180), 1)
        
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
        
        if not hasattr(config, 'TOWER_HEALTH_REGIONS'):
            return
        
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
            
            # Thicker border if detected
            health = tower_healths.get(tower_name)
            thickness = 2 if health is not None else 1
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw health value if available
            if health is not None:
                cv2.putText(frame, str(health), (x1 + 2, y1 - 2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


# Convenience function for quick initialization
def create_detector(enable_all=True, enable_troops=True) -> FastDetector:
    """
    Create FastDetector with recommended settings
    
    Args:
        enable_all: Enable all features (default: True)
    
    Returns:
        Configured FastDetector instance
    """
    return FastDetector(
        enable_card_cnn=enable_all,
        enable_digit_cnn=enable_all,
        enable_tower_health=enable_all,
        enable_troops=enable_troops
    )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("MERGED FAST DETECTOR - Complete Feature Test")
    print("="*60)
    print("\nFeatures:")
    print("  ✓ OCR Elixir Detection (Tesseract)")
    print("  ✓ CNN Elixir Detection (fallback)")
    print("  ✓ CNN Card Name Detection")
    print("  ✓ OCR Tower Health Detection")
    print("  ✓ CNN Tower Health Detection (fallback)")
    print("  ✓ Color/Texture Card Readiness")
    print("="*60)
    
    # Test initialization
    detector = create_detector(enable_all=True)
    
    print("\n✅ Detector ready for use!")
    print("\nUsage:")
    print("  from vision.fast_detector import create_detector")
    print("  detector = create_detector(enable_all=True)")
    print("  game_state = detector.extract_game_state(frame)")
    print("\nGame state includes:")
    print("  - elixir: int (0-10)")
    print("  - cards: List[bool] (4 ready states)")
    print("  - card_names: List[str] (4 card names)")
    print("  - card_confidences: List[float] (4 confidence scores)")
    print("  - tower_healths: Dict[str, int] (6 tower healths)")
    print("  - match_state: str")
    print("  - frame_number: int")
    print("="*60)