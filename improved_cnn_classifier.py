"""
Improved CNN Card Classifier Training
Fixes overfitting with:
- Proper train/val split
- Stronger augmentations
- Regularization (dropout, weight decay)
- Early stopping
- More diverse training data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small
import cv2
import numpy as np
from pathlib import Path
import json
from typing import Tuple, List
import time


class ImprovedCardClassifier(nn.Module):
    """
    Lighter CNN with regularization
    """
    
    def __init__(self, num_cards: int, dropout=0.3):
        super().__init__()
        
        # Use MobileNetV3-Small as backbone
        self.backbone = mobilenet_v3_small(pretrained=True)
        
        # Get the correct input features from the last conv layer
        # MobileNetV3-Small ends with avgpool -> flatten -> classifier
        # The features layer has output of 576 (not the classifier input)
        in_features = self.backbone.classifier[0].in_features  # Should be 576
        
        # Replace entire classifier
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


class ImprovedAugmentation:
    """
    Much stronger augmentations to prevent overfitting
    Creates truly diverse training samples
    """
    
    def __init__(self, target_size=(100, 140)):
        self.target_size = target_size
    
    def augment_card_image(self, img: np.ndarray, num_samples: int = 100) -> List[np.ndarray]:
        """
        Create DIVERSE augmented versions
        """
        augmented = []
        img_resized = cv2.resize(img, self.target_size)
        
        for i in range(num_samples):
            aug_img = img_resized.copy()
            
            # 1. Strong brightness variation (0.5x to 1.5x)
            brightness = np.random.uniform(0.5, 1.5)
            aug_img = cv2.convertScaleAbs(aug_img, alpha=brightness)
            
            # 2. Strong contrast variation
            contrast = np.random.uniform(0.6, 1.4)
            aug_img = cv2.convertScaleAbs(aug_img, alpha=contrast, beta=0)
            
            # 3. Hue/Saturation shifts (simulate different lighting)
            hsv = cv2.cvtColor(aug_img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] += np.random.uniform(-20, 20)  # Hue shift
            hsv[:, :, 1] *= np.random.uniform(0.6, 1.4)  # Saturation
            hsv[:, :, 2] *= np.random.uniform(0.7, 1.3)  # Value
            hsv = np.clip(hsv, 0, 255).astype(np.uint8)
            aug_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            # 4. Random blur (motion blur simulation)
            if np.random.random() > 0.3:
                kernel_size = np.random.choice([3, 5, 7])
                aug_img = cv2.GaussianBlur(aug_img, (kernel_size, kernel_size), 0)
            
            # 5. Random noise
            if np.random.random() > 0.5:
                noise = np.random.normal(0, 10, aug_img.shape).astype(np.int16)
                aug_img = np.clip(aug_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # 6. Random rotation (-10 to +10 degrees)
            angle = np.random.uniform(-10, 10)
            h, w = aug_img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            aug_img = cv2.warpAffine(aug_img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            
            # 7. Random crop and resize (0.75 to 1.0 of original)
            crop_factor = np.random.uniform(0.75, 1.0)
            ch = int(h * crop_factor)
            cw = int(w * crop_factor)
            y1 = np.random.randint(0, h - ch + 1)
            x1 = np.random.randint(0, w - cw + 1)
            aug_img = aug_img[y1:y1+ch, x1:x1+cw]
            aug_img = cv2.resize(aug_img, self.target_size)
            
            # 8. Random horizontal flip (50% chance)
            if np.random.random() > 0.5:
                aug_img = cv2.flip(aug_img, 1)
            
            # 9. Random gamma correction
            if np.random.random() > 0.5:
                gamma = np.random.uniform(0.7, 1.3)
                inv_gamma = 1.0 / gamma
                table = np.array([((i / 255.0) ** inv_gamma) * 255 
                                 for i in range(256)]).astype("uint8")
                aug_img = cv2.LUT(aug_img, table)
            
            augmented.append(aug_img)
        
        return augmented


class CardDataset(Dataset):
    """PyTorch dataset for card images"""
    
    def __init__(self, data_dir: str, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        
        # Load all images
        for idx, class_dir in enumerate(sorted(self.data_dir.iterdir())):
            if not class_dir.is_dir():
                continue
            
            class_name = class_dir.name
            self.class_to_idx[class_name] = idx
            
            for img_path in class_dir.glob('*.jpg'):
                self.samples.append((str(img_path), idx))
        
        print(f"Loaded {len(self.samples)} samples from {len(self.class_to_idx)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img = self.transform(img)
        
        return img, label


def prepare_improved_training_data(assets_dir='card_assets', 
                                   output_dir='card_training_data_v2',
                                   samples_per_card=100):
    """
    Create training data with STRONG augmentations
    """
    assets_path = Path(assets_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find card assets
    asset_files = list(assets_path.glob('*.webp'))
    
    if not asset_files:
        raise RuntimeError(f"No card assets found in {assets_dir}")
    
    print(f"Found {len(asset_files)} card assets")
    
    # Create mapping
    card_mapping = {}
    index_to_card = {}
    
    for idx, asset_path in enumerate(sorted(asset_files)):
        card_name = asset_path.stem.lower().replace("-", "_")
        card_mapping[card_name] = idx
        index_to_card[idx] = card_name
    
    # Save mapping
    with open(output_path / "card_mapping.json", "w") as f:
        json.dump({
            "card_to_index": card_mapping,
            "index_to_card": index_to_card
        }, f, indent=2)
    
    print(f"\nCreating {samples_per_card} diverse samples per card...")
    
    augmenter = ImprovedAugmentation()
    
    for asset_path in asset_files:
        card_name = asset_path.stem.lower().replace("-", "_")
        
        # Load asset
        if asset_path.suffix == ".webp":
            img = cv2.imread(str(asset_path), cv2.IMREAD_UNCHANGED)
            if img.shape[2] == 4:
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
        augmented_samples = augmenter.augment_card_image(img, samples_per_card)
        
        for i, aug_img in enumerate(augmented_samples):
            save_path = class_dir / f"{card_name}_{i:04d}.jpg"
            cv2.imwrite(str(save_path), aug_img)
        
        print(f"  ✓ {card_name}: {len(augmented_samples)} samples")
    
    print(f"\n✅ Training data prepared in: {output_path}")
    print(f"   Total cards: {len(card_mapping)}")
    print(f"   Samples per card: {samples_per_card}")
    print(f"   Total samples: {len(card_mapping) * samples_per_card}")
    
    return output_path


def train_improved_classifier(data_dir='card_training_data_v2',
                              epochs=30,
                              batch_size=32,
                              learning_rate=0.001,
                              val_split=0.2,
                              patience=5):
    """
    Train with proper validation and early stopping
    """
    print("="*70)
    print("IMPROVED CARD CLASSIFIER TRAINING")
    print("="*70)
    
    # Load card mapping
    mapping_path = Path(data_dir) / "card_mapping.json"
    with open(mapping_path) as f:
        mapping_data = json.load(f)
    
    num_cards = len(mapping_data['card_to_index'])
    print(f"\nTraining on {num_cards} card classes")
    
    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Transforms with ADDITIONAL augmentation during training
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((140, 100)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((140, 100)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    full_dataset = CardDataset(data_dir, transform=train_transform)
    
    # Split into train/val
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Apply val transform to val dataset
    val_dataset.dataset.transform = val_transform
    
    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=2)
    
    # Model
    model = ImprovedCardClassifier(num_cards, dropout=0.3).to(device)
    
    # Loss and optimizer with weight decay (L2 regularization)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                       factor=0.5, patience=3)
    
    # Early stopping
    best_val_loss = float('inf')
    patience_counter = 0
    best_val_acc = 0.0
    
    print("\nTraining...")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Early stopping patience: {patience}")
    print()
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print progress
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'num_cards': num_cards,
                'card_mapping': mapping_data
            }, 'card_classifier_best_v2.pth')
            
            print(f"  ✓ New best model! (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered!")
                break
        
        print()
    
    print("="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved as: card_classifier_best_v2.pth")
    
    # Check for overfitting
    if train_acc > val_acc + 10:
        print("\n⚠️  WARNING: Possible overfitting detected!")
        print(f"   Train accuracy ({train_acc:.2f}%) >> Val accuracy ({val_acc:.2f}%)")
        print("   Consider:")
        print("   - More training data")
        print("   - Stronger augmentation")
        print("   - Higher dropout")
    else:
        print("\n✅ Model generalizes well!")
    
    return model


def main():
    """Complete improved training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['prepare', 'train', 'both'],
                       default='both', help='What to do')
    parser.add_argument('--assets-dir', default='card_assets',
                       help='Directory with card .webp files')
    parser.add_argument('--data-dir', default='card_training_data_v2',
                       help='Output directory for training data')
    parser.add_argument('--samples', type=int, default=100,
                       help='Samples per card (default: 100)')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    if args.mode in ['prepare', 'both']:
        print("\n" + "="*70)
        print("STEP 1: PREPARING TRAINING DATA")
        print("="*70)
        prepare_improved_training_data(
            args.assets_dir,
            args.data_dir,
            args.samples
        )
    
    if args.mode in ['train', 'both']:
        if args.mode == 'both':
            print("\n" + "="*70)
            print("STEP 2: TRAINING MODEL")
            print("="*70)
        
        train_improved_classifier(
            args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )


if __name__ == "__main__":
    main()