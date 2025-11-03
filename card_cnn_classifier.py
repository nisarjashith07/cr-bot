"""
CNN Card Classifier for Clash Royale
Train a lightweight model on your game asset images
Target: <5ms inference time on M4
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import json


class CardClassifier(nn.Module):
    """
    Lightweight CNN for card classification
    Based on MobileNetV3-Small for speed
    """
    
    def __init__(self, num_cards: int):
        super().__init__()
        # Use pretrained MobileNetV3 as backbone (fast and accurate)
        self.backbone = mobilenet_v3_small(pretrained=True)
        
        # Replace classifier head
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_cards)
        
    def forward(self, x):
        return self.backbone(x)


class CardDataPreprocessor:
    """
    Prepare training data from game asset images
    Simulates in-game appearance with augmentations
    """
    
    def __init__(self, assets_dir: str = "card_assets"):
        self.assets_dir = Path(assets_dir)
        self.card_mapping = {}  # card_name -> index
        self.index_to_card = {}  # index -> card_name
        
    def prepare_training_data(self, output_dir: str = "card_training_data"):
        """
        Convert game assets to training data
        Applies augmentations to simulate in-game conditions
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all card assets
        asset_files = list(self.assets_dir.glob("*.webp")) + \
                     list(self.assets_dir.glob("*.png"))
        
        if not asset_files:
            raise RuntimeError(f"No card assets found in {self.assets_dir}")
        
        print(f"Found {len(asset_files)} card assets")
        
        # Create mapping
        for idx, asset_path in enumerate(sorted(asset_files)):
            card_name = asset_path.stem.lower().replace("-", "_")
            self.card_mapping[card_name] = idx
            self.index_to_card[idx] = card_name
        
        # Save mapping
        with open(output_path / "card_mapping.json", "w") as f:
            json.dump({
                "card_to_index": self.card_mapping,
                "index_to_card": self.index_to_card
            }, f, indent=2)
        
        print("Creating training samples with augmentations...")
        
        # For each card, create augmented versions
        for asset_path in asset_files:
            card_name = asset_path.stem.lower().replace("-", "_")
            
            # Load asset
            if asset_path.suffix == ".webp":
                img = cv2.imread(str(asset_path), cv2.IMREAD_UNCHANGED)
                if img.shape[2] == 4:  # Has alpha
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            else:
                img = cv2.imread(str(asset_path))
            
            if img is None:
                print(f"⚠️  Failed to load: {asset_path}")
                continue
            
            # Create class directory
            class_dir = output_path / card_name
            class_dir.mkdir(exist_ok=True)
            
            # Generate augmented samples
            augmented_samples = self._augment_card_image(img)
            
            for i, aug_img in enumerate(augmented_samples):
                save_path = class_dir / f"{card_name}_{i:04d}.jpg"
                cv2.imwrite(str(save_path), aug_img)
            
            print(f"  ✓ {card_name}: {len(augmented_samples)} samples")
        
        print(f"\n✅ Training data prepared in: {output_path}")
        print(f"   Total cards: {len(self.card_mapping)}")
        
        return output_path
    
    def _augment_card_image(self, img: np.ndarray, num_samples: int = 50) -> List[np.ndarray]:
        """
        Create augmented versions simulating in-game conditions
        """
        augmented = []
        
        # Resize to typical in-game size
        target_size = (100, 140)
        img_resized = cv2.resize(img, target_size)
        
        for _ in range(num_samples):
            aug_img = img_resized.copy()
            
            # Random brightness adjustment
            brightness = np.random.uniform(0.7, 1.3)
            aug_img = cv2.convertScaleAbs(aug_img, alpha=brightness, beta=0)
            
            # Random contrast
            contrast = np.random.uniform(0.8, 1.2)
            aug_img = cv2.convertScaleAbs(aug_img, alpha=contrast, beta=0)
            
            # Random color shift (simulates different lighting)
            hsv = cv2.cvtColor(aug_img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] += np.random.uniform(-10, 10)  # Hue shift
            hsv[:, :, 1] *= np.random.uniform(0.8, 1.2)  # Saturation
            hsv = np.clip(hsv, 0, 255).astype(np.uint8)
            aug_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            # Random slight blur (motion blur simulation)
            if np.random.random() > 0.5:
                kernel_size = np.random.choice([3, 5])
                aug_img = cv2.GaussianBlur(aug_img, (kernel_size, kernel_size), 0)
            
            # Random noise
            if np.random.random() > 0.7:
                noise = np.random.normal(0, 5, aug_img.shape).astype(np.int16)
                aug_img = np.clip(aug_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Random slight rotation
            angle = np.random.uniform(-3, 3)
            h, w = aug_img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            aug_img = cv2.warpAffine(aug_img, M, (w, h), 
                                     borderMode=cv2.BORDER_REPLICATE)
            
            # Random crop and resize (simulates different capture positions)
            crop_factor = np.random.uniform(0.85, 1.0)
            ch = int(h * crop_factor)
            cw = int(w * crop_factor)
            y1 = np.random.randint(0, h - ch + 1)
            x1 = np.random.randint(0, w - cw + 1)
            aug_img = aug_img[y1:y1+ch, x1:x1+cw]
            aug_img = cv2.resize(aug_img, target_size)
            
            augmented.append(aug_img)
        
        return augmented


def train_card_classifier(data_dir: str = "card_training_data", 
                          epochs: int = 20,
                          batch_size: int = 32):
    """
    Train the card classifier
    """
    from torch.utils.data import DataLoader, Dataset
    from torchvision.datasets import ImageFolder
    
    print("="*70)
    print("TRAINING CARD CLASSIFIER")
    print("="*70)
    
    # Load card mapping
    mapping_path = Path(data_dir) / "card_mapping.json"
    with open(mapping_path) as f:
        mapping_data = json.load(f)
    
    num_cards = len(mapping_data['card_to_index'])
    print(f"\nTraining on {num_cards} card classes")
    
    # Transforms for training
    train_transform = transforms.Compose([
        transforms.Resize((140, 100)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    train_dataset = ImageFolder(data_dir, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=2)
    
    print(f"Loaded {len(train_dataset)} training samples")
    
    # Initialize model
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = CardClassifier(num_cards).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Training loop
    print("\nTraining...")
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        scheduler.step()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        print(f"Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%")
        
        # Save best model
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': epoch_acc,
                'num_cards': num_cards,
                'card_mapping': mapping_data
            }, 'card_classifier_best.pth')
    
    print(f"\n✅ Training complete! Best accuracy: {best_acc:.2f}%")
    print("Model saved as: card_classifier_best.pth")
    
    return model


class FastCardDetector:
    """
    Fast real-time card detection using trained CNN
    Target: <5ms per card
    """
    
    def __init__(self, model_path: str = "card_classifier_best.pth"):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.num_cards = checkpoint['num_cards']
        self.card_mapping = checkpoint['card_mapping']
        self.index_to_card = self.card_mapping['index_to_card']
        
        # Convert string keys to int
        self.index_to_card = {int(k): v for k, v in self.index_to_card.items()}
        
        # Initialize model
        self.model = CardClassifier(self.num_cards)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((140, 100)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Loaded card classifier: {self.num_cards} cards")
        print(f"   Using device: {self.device}")
    
    @torch.no_grad()
    def predict_card(self, card_image: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict card from image region
        
        Args:
            card_image: BGR numpy array of card region
            
        Returns:
            (card_name, confidence) or (None, 0.0)
        """
        if card_image.size == 0:
            return None, 0.0
        
        # Preprocess
        img_tensor = self.transform(card_image).unsqueeze(0).to(self.device)
        
        # Inference
        output = self.model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        
        # Get prediction
        confidence, pred_idx = probabilities.max(1)
        confidence = confidence.item()
        pred_idx = pred_idx.item()
        
        # Return if confidence is high enough
        if confidence > 0.5:  # Threshold
            card_name = self.index_to_card[pred_idx]
            return card_name, confidence
        
        return None, 0.0
    
    def predict_all_cards(self, frame: np.ndarray, 
                          cards_ready: List[bool]) -> List[Optional[str]]:
        """
        Predict all 4 card slots
        Only predicts cards that are marked as ready
        """
        import config
        
        h, w = frame.shape[:2]
        card_names = []
        
        for i, region_coords in enumerate(config.CARD_REGIONS):
            if not cards_ready[i]:
                card_names.append(None)
                continue
            
            # Extract card region
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_image = frame[y1:y2, x1:x2]
            card_name, confidence = self.predict_card(card_image)
            card_names.append(card_name)
        
        return card_names
    
    def benchmark_speed(self, num_iterations: int = 100):
        """
        Benchmark inference speed
        """
        import time
        
        # Create dummy image
        dummy_img = np.random.randint(0, 255, (140, 100, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(10):
            self.predict_card(dummy_img)
        
        # Benchmark
        times = []
        for _ in range(num_iterations):
            start = time.time()
            self.predict_card(dummy_img)
            times.append((time.time() - start) * 1000)
        
        avg_time = np.mean(times)
        min_time = np.min(times)
        max_time = np.max(times)
        
        print(f"\n{'SPEED BENCHMARK':^50}")
        print("="*50)
        print(f"Average inference time: {avg_time:.2f}ms")
        print(f"Min inference time: {min_time:.2f}ms")
        print(f"Max inference time: {max_time:.2f}ms")
        print(f"FPS capability: {1000/avg_time:.1f}")
        print("="*50)
        
        if avg_time < 5:
            print("✅ EXCELLENT - Fast enough for real-time!")
        elif avg_time < 10:
            print("✅ GOOD - Acceptable for real-time")
        else:
            print("⚠️  SLOW - May need optimization")


def main():
    """
    Complete training pipeline
    """
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['prepare', 'train', 'test', 'benchmark'],
                       default='prepare',
                       help='What to do')
    parser.add_argument('--assets-dir', default='card_assets',
                       help='Directory with card .webp files')
    parser.add_argument('--data-dir', default='card_training_data',
                       help='Output directory for training data')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Training epochs')
    parser.add_argument('--model-path', default='card_classifier_best.pth',
                       help='Model checkpoint path')
    
    args = parser.parse_args()
    
    if args.mode == 'prepare':
        preprocessor = CardDataPreprocessor(args.assets_dir)
        preprocessor.prepare_training_data(args.data_dir)
        
    elif args.mode == 'train':
        train_card_classifier(args.data_dir, epochs=args.epochs)
        
    elif args.mode == 'test':
        # Test on live game
        from capture.scrcpy_capture import ScrcpyCapture
        from vision.fast_detector import FastDetector
        import config
        import time
        
        detector = FastDetector(enable_card_matching=False)
        card_detector = FastCardDetector(args.model_path)
        
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
        
        try:
            capture.start()
            time.sleep(3)
            
            print("\n✅ Testing CNN card detection (press 'q' to quit)...")
            
            while True:
                frame = capture.capture_frame()
                
                # Get basic detection
                game_state = detector.extract_game_state(frame)
                
                # Add CNN predictions
                card_names = card_detector.predict_all_cards(
                    frame, game_state['cards']
                )
                game_state['card_names'] = card_names
                
                # Visualize
                vis = detector.visualize_detection(frame, game_state)
                cv2.imshow("CNN Card Detection", vis)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            capture.stop()
            cv2.destroyAllWindows()
    
    elif args.mode == 'benchmark':
        card_detector = FastCardDetector(args.model_path)
        card_detector.benchmark_speed()


if __name__ == "__main__":
    main()