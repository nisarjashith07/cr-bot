"""
Test Improved CNN Card Classifier on Live Game
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import time
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_small
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector
import config


class ImprovedCardClassifier(nn.Module):
    """Same architecture as training"""
    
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


class FastCNNCardDetector:
    """
    CNN-based card detector for real-time use
    """
    
    def __init__(self, model_path='card_classifier_best_v2.pth'):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        print(f"Loading CNN model from: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.num_cards = checkpoint['num_cards']
        self.card_mapping = checkpoint['card_mapping']
        
        # Get index to card name mapping
        self.index_to_card = self.card_mapping['index_to_card']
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
        
        print(f"✅ CNN model loaded!")
        print(f"   Cards: {self.num_cards}")
        print(f"   Device: {self.device}")
        print(f"   Train accuracy: {checkpoint.get('train_acc', 'N/A'):.2f}%")
        print(f"   Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    
    @torch.no_grad()
    def predict_card(self, card_image: np.ndarray) -> tuple:
        """
        Predict card from image
        
        Returns: (card_name, confidence)
        """
        if card_image.size == 0:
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
            if confidence > 0.7:  # Confidence threshold
                card_name = self.index_to_card[pred_idx]
                return card_name, confidence
            
            return None, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0.0
    
    def predict_all_cards(self, frame: np.ndarray, cards_ready: list) -> list:
        """
        Predict all 4 card slots
        Only predicts cards marked as ready
        """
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
    
    def benchmark_speed(self, num_iterations=100):
        """Benchmark inference speed"""
        print("\n" + "="*70)
        print("SPEED BENCHMARK")
        print("="*70)
        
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
        
        print(f"Average inference: {avg_time:.2f}ms")
        print(f"Min inference: {min_time:.2f}ms")
        print(f"Max inference: {max_time:.2f}ms")
        print(f"FPS capability: {1000/avg_time:.1f}")
        print("="*70)
        
        if avg_time < 10:
            print("✅ EXCELLENT - Perfect for real-time!")
        elif avg_time < 20:
            print("✅ GOOD - Acceptable for real-time")
        else:
            print("⚠️  SLOW - May need optimization")


def test_cnn_live():
    """Test CNN card detection on live game"""
    print("\n" + "="*70)
    print("CNN CARD DETECTION - LIVE TEST")
    print("="*70)
    print("\nMake sure:")
    print("  1. You're IN A MATCH")
    print("  2. Cards are visible at bottom")
    print("  3. BlueStacks is running")
    print("="*70)
    
    input("\nPress Enter to start...")
    
    # Initialize detector
    print("\n🔧 Initializing detectors...")
    fast_detector = FastDetector(enable_card_matching=False)  # Don't use old template matching
    cnn_detector = FastCNNCardDetector('card_classifier_best_v2.pth')
    
    # Benchmark speed first
    print("\n📊 Benchmarking CNN speed...")
    cnn_detector.benchmark_speed(100)
    
    input("\nPress Enter to start live detection...")
    
    # Initialize capture
    print("\n📸 Starting scrcpy capture...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30, max_size=1280)
    
    try:
        capture.start()
        time.sleep(3)
        
        print("\n✅ Capture started!")
        print("\nControls:")
        print("  q - Quit")
        print("  s - Save screenshot")
        print("  d - Toggle debug mode")
        print("  SPACE - Pause/Resume")
        
        paused = False
        debug_mode = True
        frame_count = 0
        detection_times = []
        
        # Statistics
        card_predictions = {i: {} for i in range(4)}  # Track predictions per slot
        
        while True:
            if not paused:
                try:
                    # Capture frame
                    capture_start = time.time()
                    frame = capture.capture_frame()
                    capture_time = (time.time() - capture_start) * 1000
                    
                    # Fast detection for card ready status
                    detect_start = time.time()
                    game_state = fast_detector.extract_game_state(frame)
                    detect_time = (time.time() - detect_start) * 1000
                    
                    # CNN prediction for card names
                    cnn_start = time.time()
                    card_names = cnn_detector.predict_all_cards(frame, game_state['cards'])
                    cnn_time = (time.time() - cnn_start) * 1000
                    
                    total_time = capture_time + detect_time + cnn_time
                    detection_times.append(total_time)
                    
                    # Track predictions for statistics
                    for i, name in enumerate(card_names):
                        if name:
                            card_predictions[i][name] = card_predictions[i].get(name, 0) + 1
                    
                    # Visualize
                    vis_frame = visualize_cnn_detection(
                        frame, game_state, card_names, 
                        capture_time, detect_time, cnn_time
                    )
                    
                    # Add debug info
                    if debug_mode:
                        vis_frame = add_debug_info(vis_frame, game_state, card_names, 
                                                   card_predictions)
                    
                    cv2.imshow("CNN Card Detection", vis_frame)
                    frame_count += 1
                    
                    # Console output every 30 frames
                    if frame_count % 30 == 0:
                        print(f"\nFrame {frame_count}:")
                        print(f"  Elixir: {game_state['elixir']}/10")
                        print(f"  Cards ready: {sum(game_state['cards'])}/4")
                        print(f"  Performance: {capture_time:.1f}ms + {detect_time:.1f}ms + {cnn_time:.1f}ms = {total_time:.1f}ms")
                        
                        for i, name in enumerate(card_names):
                            if name:
                                print(f"    Slot {i+1}: {name.replace('_', ' ').title()}")
                
                except Exception as e:
                    print(f"\n⚠️  Frame error: {e}")
                    import traceback
                    traceback.print_exc()
                    time.sleep(0.1)
                    continue
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
                print(f"\n{'⏸️  PAUSED' if paused else '▶️  RESUMED'}")
            elif key == ord('d'):
                debug_mode = not debug_mode
                print(f"\nDebug mode: {'ON' if debug_mode else 'OFF'}")
            elif key == ord('s'):
                filename = f"cnn_detection_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"\n💾 Saved: {filename}")
        
        # Final statistics
        print_final_stats(detection_times, frame_count, card_predictions)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def visualize_cnn_detection(frame, game_state, card_names, 
                            capture_time, detect_time, cnn_time):
    """Visualize CNN detection results"""
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]
    
    # Draw elixir
    elixir_color = (0, 255, 0) if game_state['elixir'] >= 4 else (0, 165, 255)
    cv2.putText(vis_frame, f"Elixir: {game_state['elixir']}/10", 
               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, elixir_color, 3)
    
    # Draw performance metrics
    total_time = capture_time + detect_time + cnn_time
    perf_color = (0, 255, 0) if total_time < 50 else (0, 165, 255)
    
    cv2.putText(vis_frame, f"Total: {total_time:.1f}ms ({1000/total_time:.0f} FPS)", 
               (w - 350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, perf_color, 2)
    cv2.putText(vis_frame, f"CNN: {cnn_time:.1f}ms", 
               (w - 350, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Draw cards with names
    y_pos = 100
    cv2.putText(vis_frame, "Cards:", (10, y_pos), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    for i, (is_ready, card_name) in enumerate(zip(game_state['cards'], card_names)):
        status = "●" if is_ready else "○"
        color = (0, 255, 0) if is_ready else (100, 100, 100)
        
        cv2.putText(vis_frame, status, (100 + i*160, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        # Draw card name
        if card_name:
            name_display = card_name.replace('_', ' ').title()
            cv2.putText(vis_frame, name_display, (60 + i*160, y_pos + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        else:
            cv2.putText(vis_frame, "???", (85 + i*160, y_pos + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    # Draw card regions with labels
    for i, region_coords in enumerate(config.CARD_REGIONS):
        x1 = int(region_coords[0] * w)
        y1 = int(region_coords[1] * h)
        x2 = int(region_coords[2] * w)
        y2 = int(region_coords[3] * h)
        
        is_ready = game_state['cards'][i]
        card_name = card_names[i]
        
        color = (0, 255, 0) if is_ready else (0, 0, 255)
        thickness = 2 if is_ready else 1
        
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, thickness)
        
        if card_name:
            name_short = card_name.replace('_', ' ')[:10]
            cv2.putText(vis_frame, name_short, (x1 + 5, y2 + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return vis_frame


def add_debug_info(frame, game_state, card_names, card_predictions):
    """Add detailed debug information"""
    h, w = frame.shape[:2]
    
    # Debug panel
    y_offset = 200
    cv2.putText(frame, "=== CNN DEBUG ===", (10, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    for i in range(4):
        ready = "READY" if game_state['cards'][i] else "NOT READY"
        name = card_names[i] if card_names[i] else "???"
        color = (0, 255, 0) if game_state['cards'][i] else (100, 100, 100)
        
        text = f"Slot {i+1}: {ready:10s} - {name}"
        cv2.putText(frame, text, (10, y_offset + 25 + i*20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Show prediction confidence (most common prediction)
        if card_predictions[i]:
            most_common = max(card_predictions[i].items(), key=lambda x: x[1])
            total = sum(card_predictions[i].values())
            conf = (most_common[1] / total) * 100
            cv2.putText(frame, f"  Conf: {conf:.0f}%", (10, y_offset + 40 + i*20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
    
    return frame


def print_final_stats(detection_times, frame_count, card_predictions):
    """Print final statistics"""
    if not detection_times:
        return
    
    print("\n" + "="*70)
    print("SESSION STATISTICS")
    print("="*70)
    print(f"Frames processed: {frame_count}")
    print(f"Average total time: {np.mean(detection_times):.2f}ms")
    print(f"Average FPS: {1000/np.mean(detection_times):.1f}")
    
    print("\nCard Recognition Summary:")
    for i in range(4):
        print(f"\n  Slot {i+1}:")
        if card_predictions[i]:
            sorted_preds = sorted(card_predictions[i].items(), 
                                 key=lambda x: x[1], reverse=True)
            for card, count in sorted_preds[:3]:  # Top 3
                print(f"    {card.replace('_', ' ').title()}: {count} times")
        else:
            print(f"    No predictions")
    
    avg_time = np.mean(detection_times)
    if avg_time < 50:
        print("\n✅ EXCELLENT - Fast enough for real-time bot!")
    elif avg_time < 100:
        print("\n✅ GOOD - Acceptable for bot operation")
    else:
        print("\n⚠️  SLOW - Consider optimizations")
    
    print("="*70)


if __name__ == "__main__":
    test_cnn_live()