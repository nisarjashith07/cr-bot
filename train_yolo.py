"""
Train YOLO v8 Locally - FREE Alternative to Roboflow Training

This script trains your model on your own machine using the dataset
you exported from Roboflow. Works on Mac M4 (MPS acceleration)!

Prerequisites:
1. Export dataset from Roboflow (YOLO v8 format, ZIP download)
2. Install ultralytics: pip install ultralytics

Usage:
    python train_yolo_local.py --data path/to/data.yaml --epochs 100
"""

from ultralytics import YOLO
import argparse
from pathlib import Path
import torch


def train_yolo_local(data_yaml: str, epochs: int = 100, img_size: int = 640,
                     batch: int = 16, model_size: str = 'n'):
    """
    Train YOLO v8 model locally
    
    Args:
        data_yaml: Path to data.yaml from Roboflow export
        epochs: Number of training epochs
        img_size: Image size for training
        batch: Batch size (reduce if out of memory)
        model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large)
    """
    
    print(f"\n{'='*60}")
    print("LOCAL YOLO V8 TRAINING")
    print(f"{'='*60}")
    
    # Check if MPS (Apple Silicon) is available
    if torch.backends.mps.is_available():
        device = 'mps'
        print("✅ Using Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = 'cuda'
        print("✅ Using NVIDIA GPU (CUDA)")
    else:
        device = 'cpu'
        print("⚠️  Using CPU (slower)")
    
    print(f"\nSettings:")
    print(f"  Model: YOLOv8{model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {img_size}")
    print(f"  Batch size: {batch}")
    print(f"  Device: {device}")
    print(f"  Data: {data_yaml}")
    print(f"{'='*60}\n")
    
    # Verify data.yaml exists
    data_path = Path(data_yaml)
    if not data_path.exists():
        print(f"❌ Error: {data_yaml} not found!")
        print("\nMake sure you:")
        print("  1. Downloaded dataset from Roboflow (YOLO v8 format)")
        print("  2. Extracted the ZIP file")
        print("  3. Located the data.yaml file inside")
        return
    
    try:
        # Load pretrained YOLOv8 model
        print("📥 Loading pretrained YOLOv8 model...")
        model = YOLO(f'yolov8{model_size}.pt')
        
        print("🚀 Starting training...")
        print("\nThis will take a while. Progress will be shown below:")
        print("-" * 60)
        
        # Train the model
        results = model.train(
            data=str(data_path),
            epochs=epochs,
            imgsz=img_size,
            batch=batch,
            device=device,
            patience=20,  # Early stopping
            save=True,
            plots=True,
            verbose=True,
            # Optimization for small datasets
            close_mosaic=10,  # Disable mosaic augmentation in last 10 epochs
            amp=True if device in ['cuda', 'mps'] else False,  # Mixed precision
        )
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        
        # Find the best model
        best_model = Path('runs/detect/train/weights/best.pt')
        
        if best_model.exists():
            print(f"\n📦 Best model saved to: {best_model}")
            print(f"\nTo use in your project:")
            print(f"  cp {best_model} vision/troops_yolov8_v2.pt")
            
            # Print metrics
            print(f"\n📊 Training Results:")
            print(f"  Check: runs/detect/train/")
            print(f"    - results.png (training curves)")
            print(f"    - confusion_matrix.png")
            print(f"    - val_batch*.jpg (validation predictions)")
        else:
            print(f"\n⚠️  Model saved but not found at expected location")
            print(f"   Check: runs/detect/train/weights/")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("\nCommon issues:")
        print("  1. Out of memory → reduce batch size")
        print("  2. data.yaml path wrong → check file location")
        print("  3. Dataset corrupted → re-download from Roboflow")
        import traceback
        traceback.print_exc()


def validate_dataset(data_yaml: str):
    """
    Quick check that dataset is valid
    """
    import yaml
    
    data_path = Path(data_yaml)
    
    if not data_path.exists():
        print(f"❌ {data_yaml} not found!")
        return False
    
    with open(data_path, 'r') as f:
        data = yaml.safe_load(f)
    
    print(f"\n{'='*60}")
    print("DATASET VALIDATION")
    print(f"{'='*60}")
    
    # Check required fields
    required = ['path', 'train', 'val', 'nc', 'names']
    for field in required:
        if field not in data:
            print(f"❌ Missing required field: {field}")
            return False
    
    print(f"✅ Dataset structure valid")
    print(f"\n📁 Dataset Info:")
    print(f"  Path: {data.get('path', 'N/A')}")
    print(f"  Classes: {data.get('nc', 0)}")
    print(f"  Names: {data.get('names', [])}")
    
    # Check if image directories exist
    base_path = data_path.parent / data.get('path', '')
    train_path = base_path / data.get('train', '')
    val_path = base_path / data.get('val', '')
    
    if train_path.exists():
        train_images = list(train_path.glob('*.jpg')) + list(train_path.glob('*.png'))
        print(f"  Train images: {len(train_images)}")
    else:
        print(f"⚠️  Train path not found: {train_path}")
    
    if val_path.exists():
        val_images = list(val_path.glob('*.jpg')) + list(val_path.glob('*.png'))
        print(f"  Val images: {len(val_images)}")
    else:
        print(f"⚠️  Val path not found: {val_path}")
    
    print(f"{'='*60}\n")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Train YOLO v8 locally')
    parser.add_argument('--data', required=True, help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--batch', type=int, default=16, 
                       help='Batch size (reduce if OOM)')
    parser.add_argument('--model', type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size (n=nano, s=small, m=medium, l=large, x=xlarge)')
    parser.add_argument('--validate-only', action='store_true',
                       help='Only validate dataset, don\'t train')
    parser.add_argument('--yes', action='store_true',
                       help='Bypass interactive prompt')
    
    args = parser.parse_args()
    
    # Validate dataset first
    if not validate_dataset(args.data):
        print("\n❌ Dataset validation failed!")
        print("\nFix the issues above and try again.")
        return
    
    if args.validate_only:
        print("✅ Dataset validation complete. Ready to train!")
        return
    
    # Ask for confirmation
    print("\n" + "="*60)
    print("READY TO TRAIN")
    print("="*60)
    print(f"This will train for {args.epochs} epochs.")
    print(f"On Mac M4, this should take ~20-30 minutes for 100 epochs.")
    print("="*60)
    
    if not args.yes:
        response = input("\nContinue? (y/n): ")
        
        if response.lower() != 'y':
            print("Training cancelled.")
            return
    
    # Train
    results = train_yolo_local(
        data_yaml=args.data,
        epochs=args.epochs,
        img_size=args.img_size,
        batch=args.batch,
        model_size=args.model
    )
    
    if results:
        print("\n✅ All done! Copy the model to your project:")
        print("   cp runs/detect/train/weights/best.pt vision/troops_yolov8_v2.pt")


if __name__ == "__main__":
    main()