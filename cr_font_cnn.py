"""
Clash Royale Digit CNN Classifier - FIXED VERSION
Now with better augmentation and regularization to prevent overfitting
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from typing import Tuple, Optional, List
import json
import random


class CRDigitCNN(nn.Module):
    """
    SIMPLIFIED CNN to prevent overfitting
    Reduced capacity = better generalization
    """
    
    def __init__(self, num_classes=11):
        super().__init__()
        
        # Simpler feature extraction (reduced channels)
        self.features = nn.Sequential(
            # Block 1: 32x24 -> 16x12
            nn.Conv2d(3, 8, 3, padding=1),  # Reduced from 16
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),  # Added spatial dropout
            
            # Block 2: 16x12 -> 8x6
            nn.Conv2d(8, 16, 3, padding=1),  # Reduced from 32
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Block 3: 8x6 -> 4x3
            nn.Conv2d(16, 32, 3, padding=1),  # Reduced from 64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )
        
        # Simpler classifier with MORE dropout
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),  # Increased from 0.3
            nn.Linear(32 * 4 * 3, 64),  # Reduced from 128
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),  # Increased from 0.2
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class CRDigitDataset(Dataset):
    """Dataset for CR digit images with optional augmentation"""
    
    def __init__(self, image_dir: str, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        
        # Find all images organized by label
        self.samples = []
        for label_dir in sorted(self.image_dir.iterdir()):
            if label_dir.is_dir() and label_dir.name.startswith('digit_'):
                label = int(label_dir.name.split('_')[1])
                for img_path in label_dir.glob('*.png'):
                    self.samples.append((str(img_path), label))
        
        print(f"Found {len(self.samples)} training samples")
        
        # Count per class
        label_counts = {}
        for _, label in self.samples:
            label_counts[label] = label_counts.get(label, 0) + 1
        print(f"Samples per digit: {label_counts}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class CRDigitCollector:
    """
    Helper to collect training data from REAL gameplay footage
    This is KEY - synthetic data doesn't work!
    """
    
    def __init__(self, output_dir='cr_digit_dataset_realistic'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create directories for each digit
        for i in range(11):
            (self.output_dir / f'digit_{i}').mkdir(exist_ok=True)
        
        self.counts = {i: 0 for i in range(11)}
    
    def save_digit(self, digit_img: np.ndarray, label: int):
        """Save a labeled digit image"""
        if label < 0 or label > 10:
            return
        
        # Resize to standard size
        digit_img = cv2.resize(digit_img, (32, 24), interpolation=cv2.INTER_CUBIC)
        
        # Save
        save_path = self.output_dir / f'digit_{label}' / f'digit_{label}_{self.counts[label]:04d}.png'
        cv2.imwrite(str(save_path), digit_img)
        self.counts[label] += 1
        
        print(f"Saved digit {label} (total: {self.counts[label]})")
    
    def collect_from_video(self, video_path: str, config_module):
        """
        Interactive tool to collect digits from REAL gameplay
        Press 0-9 to label elixir, 't' to collect tower health digits
        """
        import config as cfg
        
        cap = cv2.VideoCapture(video_path)
        paused = False
        mode = 'elixir'  # 'elixir' or 'tower'
        
        print("\n=== CR Digit Collector - REAL GAMEPLAY ===")
        print("Controls:")
        print("  SPACE: Pause/Resume")
        print("  0-9: Label current elixir digit")
        print("  t: Switch to tower health mode")
        print("  e: Switch to elixir mode")
        print("  ESC: Quit")
        print("\n⚠️  IMPORTANT: Collect from REAL gameplay, not synthetic!")
        print("Collect at least 200+ examples per digit for best results!")
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
            
            h, w = frame.shape[:2]
            
            # Extract elixir region
            x1 = int(cfg.ELIXIR_REGION[0] * w)
            y1 = int(cfg.ELIXIR_REGION[1] * h)
            x2 = int(cfg.ELIXIR_REGION[2] * w)
            y2 = int(cfg.ELIXIR_REGION[3] * h)
            elixir_img = frame[y1:y2, x1:x2]
            
            # Show ORIGINAL (not preprocessed) for labeling
            elixir_display = cv2.resize(elixir_img, (128, 96))
            
            # Show
            display = frame.copy()
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            mode_text = f"Mode: {mode.upper()}"
            cv2.putText(display, mode_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "Press digit (0-9) to label", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show collected counts
            y_offset = 100
            for digit in range(11):
                count = self.counts[digit]
                color = (0, 255, 0) if count >= 200 else (0, 165, 255) if count >= 100 else (100, 100, 100)
                cv2.putText(display, f"{digit}: {count}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 25
            
            # Show region being captured
            cv2.imshow('Elixir Region', elixir_display)
            cv2.imshow('Frame', display)
            
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord(' '):
                paused = not paused
            elif ord('0') <= key <= ord('9'):
                label = key - ord('0')
                # Save ORIGINAL image, not preprocessed
                self.save_digit(elixir_img, label)
            elif key == ord('t'):
                mode = 'tower'
                print("Switched to tower health mode")
            elif key == ord('e'):
                mode = 'elixir'
                print("Switched to elixir mode")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n=== Collection Summary ===")
        for digit, count in self.counts.items():
            status = "✅" if count >= 200 else "⚠️" if count >= 100 else "❌"
            print(f"{status} Digit {digit}: {count} samples")
        
        total = sum(self.counts.values())
        print(f"\nTotal collected: {total} samples")
        if total < 2000:
            print("⚠️  Recommendation: Collect at least 2000+ total samples (200+ per digit)")


class CRDigitTrainer:
    """Train the digit classifier with HEAVY augmentation"""
    
    def __init__(self, data_dir='cr_digit_dataset_realistic', device=None):
        self.data_dir = data_dir
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        # MUCH STRONGER augmentation to prevent overfitting
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((24, 32)),
            
            # Geometric augmentation
            transforms.RandomRotation(15),  # Increased from 5
            transforms.RandomAffine(
                degrees=0,
                translate=(0.15, 0.15),  # Random shifts
                scale=(0.85, 1.15),      # Random zoom
                shear=10                  # Random shear
            ),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            
            # Color augmentation
            transforms.ColorJitter(
                brightness=0.4,  # Increased from 0.2
                contrast=0.4,    # Increased from 0.2
                saturation=0.3,
                hue=0.1
            ),
            
            # Blur/noise augmentation
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            
            transforms.ToTensor(),
            
            # Normalization
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            
            # Random erasing (occlusion)
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15))
        ])
        
        # Validation transform (no augmentation)
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((24, 32)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.model = None
    
    def train(self, epochs=100, batch_size=32, lr=0.001, early_stopping_patience=15):
        """Train the model with early stopping"""
        print(f"\n=== Training CR Digit Classifier (IMPROVED) ===")
        print(f"Device: {self.device}")
        print(f"Augmentation: HEAVY (to prevent overfitting)")
        
        # Load dataset
        full_dataset = CRDigitDataset(self.data_dir, transform=None)
        
        if len(full_dataset) < 500:
            print(f"\n⚠️  WARNING: Only {len(full_dataset)} samples!")
            print("   Recommendation: Collect at least 2000+ samples from real gameplay")
            print("   Run: python cr_digit_classifier.py collect <gameplay_video.mp4>")
            input("\nPress Enter to continue anyway, or Ctrl+C to abort...")
        
        # Split train/val (80/20 for more validation data)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        train_indices, val_indices = torch.utils.data.random_split(
            range(len(full_dataset)), [train_size, val_size]
        )
        
        # Create datasets with different transforms
        train_dataset = torch.utils.data.Subset(
            CRDigitDataset(self.data_dir, transform=self.transform),
            train_indices.indices
        )
        val_dataset = torch.utils.data.Subset(
            CRDigitDataset(self.data_dir, transform=self.val_transform),
            val_indices.indices
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=0)
        
        # Model
        self.model = CRDigitCNN(num_classes=11).to(self.device)
        
        # Loss with label smoothing to reduce overconfidence
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer with weight decay (L2 regularization)
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        
        # Cosine annealing scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_acc = 0
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"\nTraining for up to {epochs} epochs (early stopping patience: {early_stopping_patience})")
        print("-" * 70)
        
        for epoch in range(epochs):
            # Train
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            train_acc = 100. * train_correct / train_total
            avg_train_loss = train_loss / len(train_loader)
            
            # Validate
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            val_acc = 100. * val_correct / val_total
            avg_val_loss = val_loss / len(val_loader)
            
            scheduler.step()
            
            # Print progress
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {avg_train_loss:.4f} / {train_acc:5.2f}% | "
                  f"Val: {avg_val_loss:.4f} / {val_acc:5.2f}%", end="")
            
            # Save best model based on validation loss (not accuracy)
            improved = False
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_val_acc = val_acc
                self.save_model('cr_digit_classifier_best.pth')
                print(f" ✓ BEST")
                patience_counter = 0
                improved = True
            else:
                patience_counter += 1
                print(f" (patience: {patience_counter}/{early_stopping_patience})")
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\n⏹️  Early stopping triggered after {epoch+1} epochs")
                break
            
            # Warning if overfitting
            if train_acc > val_acc + 10:
                print(f"   ⚠️  Gap too large! Train={train_acc:.1f}% Val={val_acc:.1f}%")
        
        print("-" * 70)
        print(f"\n✅ Training complete!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        print(f"Best validation loss: {best_val_loss:.4f}")
        
        if best_val_acc < 85:
            print("\n⚠️  Validation accuracy is low (<85%)")
            print("   Possible issues:")
            print("   1. Not enough training data (need 2000+ samples)")
            print("   2. Data quality issues (collect from real gameplay)")
            print("   3. Mislabeled data (double-check labels)")
        elif best_val_acc > 98:
            print("\n⚠️  Validation accuracy is suspiciously high (>98%)")
            print("   This might indicate:")
            print("   1. Data leakage or duplicate samples")
            print("   2. Synthetic data that doesn't match real gameplay")
            print("   Test on REAL gameplay to verify!")
    
    def save_model(self, path='cr_digit_classifier.pth'):
        """Save trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': 11,
        }, path)


class FastDigitPredictor:
    """
    Fast digit prediction for real-time use
    Predicts single digits OR multi-digit numbers
    """
    
    def __init__(self, model_path='cr_digit_classifier_best.pth'):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CRDigitCNN(num_classes=11).to(self.device)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Transform (NO augmentation for inference)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((24, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Fast digit predictor loaded (device: {self.device})")
    
    def _preprocess_digit(self, img: np.ndarray) -> np.ndarray:
        """Preprocess single digit region"""
        if img.size == 0:
            return img
        
        # Resize
        img = cv2.resize(img, (32, 24), interpolation=cv2.INTER_CUBIC)
        
        # Enhance contrast
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        
        # Threshold
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Back to BGR
        result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        
        return result
    
    @torch.no_grad()
    def predict_single_digit(self, digit_img: np.ndarray) -> Tuple[int, float]:
        """
        Predict a single digit (0-10)
        Returns: (digit, confidence)
        """
        if digit_img.size == 0:
            return -1, 0.0
        
        # Preprocess
        processed = self._preprocess_digit(digit_img)
        img_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        
        # Predict
        output = self.model(img_tensor)
        probs = torch.softmax(output, dim=1)
        confidence, pred = probs.max(1)
        
        return pred.item(), confidence.item()
    
    def predict_multi_digit(self, number_img: np.ndarray, max_digits=4) -> Tuple[Optional[int], float]:
        """
        Predict multi-digit number (like tower health: 2547)
        Segments the image into individual digits and predicts each
        Returns: (number, avg_confidence)
        """
        if number_img.size == 0:
            return None, 0.0
        
        # Preprocess entire image
        h, w = number_img.shape[:2]
        if h < 20:
            scale = 24 / h
            number_img = cv2.resize(number_img, (int(w * scale), int(h * scale)))
        
        gray = cv2.cvtColor(number_img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours (individual digits)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None, 0.0
        
        # Sort contours left to right
        digit_boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 5 and h > 10:  # Filter noise
                digit_boxes.append((x, y, w, h))
        
        digit_boxes.sort(key=lambda b: b[0])  # Left to right
        
        if len(digit_boxes) == 0 or len(digit_boxes) > max_digits:
            return None, 0.0
        
        # Predict each digit
        digits = []
        confidences = []
        
        for x, y, w, h in digit_boxes:
            digit_img = number_img[y:y+h, x:x+w]
            digit, conf = self.predict_single_digit(digit_img)
            
            if digit >= 0 and digit <= 9:  # Only 0-9 for multi-digit
                digits.append(digit)
                confidences.append(conf)
        
        if not digits:
            return None, 0.0
        
        # Combine digits into number
        number = int(''.join(map(str, digits)))
        avg_confidence = np.mean(confidences)
        
        return number, avg_confidence


# ============= USAGE =============

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("\n" + "="*60)
        print("Clash Royale Digit Classifier - FIXED VERSION")
        print("="*60)
        print("\nUsage:")
        print("  python cr_digit_classifier.py collect <video_path>")
        print("     Collect training data from REAL gameplay video")
        print()
        print("  python cr_digit_classifier.py train")
        print("     Train model with heavy augmentation")
        print()
        print("  python cr_digit_classifier.py test <video_path>")
        print("     Test trained model on video")
        print("="*60)
        sys.exit(1)
    
    mode = sys.argv[1]
    
    if mode == 'collect':
        if len(sys.argv) < 3:
            print("❌ Please provide video path")
            print("Example: python cr_digit_classifier.py collect my_gameplay.mp4")
            sys.exit(1)
        
        import config
        collector = CRDigitCollector(output_dir='cr_digit_dataset_realistic')
        collector.collect_from_video(sys.argv[2], config)
    
    elif mode == 'train':
        trainer = CRDigitTrainer(data_dir='cr_digit_dataset_realistic')
        trainer.train(epochs=100, batch_size=32, early_stopping_patience=15)
    
    elif mode == 'test':
        if len(sys.argv) < 3:
            print("❌ Please provide video path")
            print("Example: python cr_digit_classifier.py test my_gameplay.mp4")
            sys.exit(1)
        
        predictor = FastDigitPredictor()
        
        cap = cv2.VideoCapture(sys.argv[2])
        import config
        
        print("\n=== Testing CNN Digit Classifier ===")
        print("Press ESC to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            h, w = frame.shape[:2]
            
            # Test elixir
            x1 = int(config.ELIXIR_REGION[0] * w)
            y1 = int(config.ELIXIR_REGION[1] * h)
            x2 = int(config.ELIXIR_REGION[2] * w)
            y2 = int(config.ELIXIR_REGION[3] * h)
            elixir_img = frame[y1:y2, x1:x2]
            
            elixir, conf = predictor.predict_single_digit(elixir_img)
            
            color = (0, 255, 0) if conf > 0.8 else (0, 165, 255) if conf > 0.6 else (0, 0, 255)
            cv2.putText(frame, f"Elixir: {elixir} (conf: {conf:.2f})", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            cv2.imshow('Test', frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    else:
        print(f"❌ Unknown mode: {mode}")
        print("Valid modes: collect, train, test")