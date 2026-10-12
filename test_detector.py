"""
Fast Detector Test Script
Tests the CNN-based detector on real gameplay footage
Shows real-time performance metrics and accuracy
"""

import cv2
import numpy as np
import time
from pathlib import Path
import sys

# Import the fast detector
try:
    from fast_detector_cnn import FastDetector
except ImportError:
    print("❌ Error: fast_detector_cnn.py not found!")
    print("   Make sure fast_detector_cnn.py is in the same directory")
    sys.exit(1)


class DetectorTester:
    """Test suite for the fast detector"""
    
    def __init__(self):
        self.detector = None
        self.stats = {
            'total_frames': 0,
            'total_time': 0,
            'fps_history': [],
            'elixir_history': [],
            'card_detections': 0,
            'tower_detections': 0,
        }
    
    def test_video(self, video_path: str, max_frames: int = None):
        """
        Test detector on video file
        
        Args:
            video_path: Path to gameplay video
            max_frames: Max frames to process (None = all)
        """
        print("\n" + "="*70)
        print("🎮 FAST DETECTOR TEST - Real Gameplay")
        print("="*70)
        
        # Check video exists
        if not Path(video_path).exists():
            print(f"❌ Video not found: {video_path}")
            return
        
        # Initialize detector
        print("\n📦 Loading models...")
        self.detector = FastDetector(
            enable_card_cnn=True,
            enable_digit_cnn=True
        )
        
        # Check what's loaded
        card_status = "✅ LOADED" if (self.detector.card_detector and 
                                      self.detector.card_detector.enabled) else "❌ NOT FOUND"
        digit_status = "✅ LOADED" if (self.detector.digit_detector and 
                                       self.detector.digit_detector.enabled) else "❌ NOT FOUND"
        
        print(f"   Card CNN:  {card_status}")
        print(f"   Digit CNN: {digit_status}")
        
        if not (self.detector.digit_detector and self.detector.digit_detector.enabled):
            print("\n⚠️  WARNING: Digit CNN not loaded!")
            print("   Elixir and tower health detection will not work.")
            print("   Train the model first: python cr_digit_classifier.py train")
        
        # Open video
        print(f"\n🎬 Opening video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("❌ Failed to open video")
            return
        
        # Get video info
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps:.1f}")
        print(f"   Total frames: {total_frames}")
        if max_frames:
            print(f"   Testing first {max_frames} frames only")
        
        print("\n" + "="*70)
        print("🚀 STARTING TEST")
        print("="*70)
        print("\nControls:")
        print("  SPACE: Pause/Resume")
        print("  S: Save current frame screenshot")
        print("  Q/ESC: Quit")
        print("\n" + "-"*70)
        
        paused = False
        frame_times = []
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.stats['total_frames'] += 1
                
                # Check max frames
                if max_frames and self.stats['total_frames'] > max_frames:
                    break
                
                # Time the detection
                start_time = time.time()
                game_state = self.detector.extract_game_state(frame)
                detection_time = (time.time() - start_time) * 1000  # ms
                
                frame_times.append(detection_time)
                if len(frame_times) > 30:
                    frame_times.pop(0)
                
                # Update stats
                self._update_stats(game_state, detection_time)
                
                # Visualize
                vis_frame = self.detector.visualize_detection(frame, game_state)
                
                # Add performance overlay
                vis_frame = self._add_performance_overlay(vis_frame, detection_time, 
                                                          frame_times, game_state)
                
            # Show frame
            cv2.imshow('Fast Detector Test - Press Q to quit', vis_frame)
            
            # Handle keys
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord(' '):  # SPACE
                paused = not paused
                if paused:
                    print("⏸️  PAUSED")
                else:
                    print("▶️  RESUMED")
            elif key == ord('s'):  # S - save screenshot
                self._save_screenshot(vis_frame, game_state)
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print final report
        self._print_report()
    
    def _update_stats(self, game_state: dict, detection_time: float):
        """Update statistics"""
        self.stats['total_time'] += detection_time
        
        # Track FPS
        if detection_time > 0:
            fps = 1000.0 / detection_time
            self.stats['fps_history'].append(fps)
            if len(self.stats['fps_history']) > 100:
                self.stats['fps_history'].pop(0)
        
        # Track elixir
        self.stats['elixir_history'].append(game_state.get('elixir', 0))
        
        # Track card detections
        if any(game_state.get('card_names', [])):
            self.stats['card_detections'] += 1
        
        # Track tower health detections
        tower_healths = game_state.get('tower_healths', {})
        if any(v is not None for v in tower_healths.values()):
            self.stats['tower_detections'] += 1
    
    def _add_performance_overlay(self, frame: np.ndarray, detection_time: float, 
                                 frame_times: list, game_state: dict) -> np.ndarray:
        """Add performance metrics overlay"""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay box
        overlay = frame.copy()
        box_h = 140
        cv2.rectangle(overlay, (w - 320, 0), (w, box_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Performance metrics
        y_pos = 25
        x_pos = w - 310
        
        # Detection time
        time_color = (0, 255, 0) if detection_time < 30 else (0, 165, 255) if detection_time < 50 else (0, 0, 255)
        cv2.putText(frame, f"Detection: {detection_time:.1f}ms", 
                   (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, time_color, 1)
        
        # FPS
        if frame_times:
            avg_time = np.mean(frame_times)
            fps = 1000.0 / avg_time if avg_time > 0 else 0
            fps_color = (0, 255, 0) if fps > 30 else (0, 165, 255) if fps > 20 else (0, 0, 255)
            cv2.putText(frame, f"FPS: {fps:.1f}", 
                       (x_pos, y_pos + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)
        
        # Target comparison
        target_fps = 30
        target_time = 1000.0 / target_fps
        status = "✓" if detection_time < target_time else "✗"
        status_color = (0, 255, 0) if detection_time < target_time else (0, 0, 255)
        cv2.putText(frame, f"30 FPS Target: {status}", 
                   (x_pos, y_pos + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
        
        # Frame counter
        cv2.putText(frame, f"Frame: {self.stats['total_frames']}", 
                   (x_pos, y_pos + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Elixir trend (last 10 frames)
        if len(self.stats['elixir_history']) > 10:
            recent_elixir = self.stats['elixir_history'][-10:]
            elixir_trend = "↑" if recent_elixir[-1] > recent_elixir[0] else "↓" if recent_elixir[-1] < recent_elixir[0] else "→"
            cv2.putText(frame, f"Elixir trend: {elixir_trend}", 
                       (x_pos, y_pos + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 255), 1)
        
        return frame
    
    def _save_screenshot(self, frame: np.ndarray, game_state: dict):
        """Save screenshot with timestamp"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"detector_test_{timestamp}.png"
        cv2.imwrite(filename, frame)
        
        # Also save state as JSON
        import json
        state_filename = f"detector_test_{timestamp}_state.json"
        
        # Convert numpy types to Python types for JSON
        state_copy = {}
        for key, value in game_state.items():
            if isinstance(value, np.ndarray):
                state_copy[key] = value.tolist()
            elif isinstance(value, dict):
                state_copy[key] = {k: int(v) if v is not None else None 
                                  for k, v in value.items()}
            else:
                state_copy[key] = value
        
        with open(state_filename, 'w') as f:
            json.dump(state_copy, f, indent=2)
        
        print(f"📸 Saved: {filename} + {state_filename}")
    
    def _print_report(self):
        """Print final test report"""
        print("\n" + "="*70)
        print("📊 TEST REPORT")
        print("="*70)
        
        total_frames = self.stats['total_frames']
        total_time = self.stats['total_time']
        
        if total_frames == 0:
            print("No frames processed!")
            return
        
        avg_time = total_time / total_frames
        avg_fps = 1000.0 / avg_time if avg_time > 0 else 0
        
        print(f"\n⏱️  PERFORMANCE:")
        print(f"   Total frames processed: {total_frames}")
        print(f"   Average detection time: {avg_time:.2f}ms")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Target (30 FPS = 33ms): {'✅ PASS' if avg_time < 33 else '❌ FAIL'}")
        
        if self.stats['fps_history']:
            min_fps = min(self.stats['fps_history'])
            max_fps = max(self.stats['fps_history'])
            print(f"   FPS range: {min_fps:.1f} - {max_fps:.1f}")
        
        print(f"\n🎯 DETECTIONS:")
        print(f"   Card names detected: {self.stats['card_detections']} frames ({100*self.stats['card_detections']/total_frames:.1f}%)")
        print(f"   Tower health detected: {self.stats['tower_detections']} frames ({100*self.stats['tower_detections']/total_frames:.1f}%)")
        
        if self.stats['elixir_history']:
            elixir_values = [e for e in self.stats['elixir_history'] if e > 0]
            if elixir_values:
                avg_elixir = np.mean(elixir_values)
                print(f"   Average elixir: {avg_elixir:.1f}")
        
        print("\n" + "="*70)
        
        # Recommendations
        print("\n💡 RECOMMENDATIONS:")
        if avg_time > 33:
            print("   ⚠️  Detection is slower than 30 FPS target")
            print("      Consider:")
            print("      - Using smaller input resolution")
            print("      - Skipping frames (process every 2nd frame)")
            print("      - Using GPU acceleration")
        else:
            print("   ✅ Performance is excellent!")
        
        if self.stats['card_detections'] < total_frames * 0.5:
            print("   ⚠️  Low card detection rate")
            print("      - Check if card CNN model is loaded")
            print("      - Verify CARD_REGIONS in config.py")
        
        if self.stats['tower_detections'] < total_frames * 0.5:
            print("   ⚠️  Low tower health detection rate")
            print("      - Check if digit CNN model is loaded")
            print("      - Verify TOWER_HEALTH_REGIONS in config.py")
        
        print("\n" + "="*70)


def main():
    """Main test function"""
    if len(sys.argv) < 2:
        print("""
╔═══════════════════════════════════════════════════════════════╗
║           FAST DETECTOR TEST SCRIPT                           ║
╚═══════════════════════════════════════════════════════════════╝

Tests the CNN-based fast detector on real gameplay footage.

Usage:
  python test_fast_detector.py <video_path> [max_frames]

Examples:
  python test_fast_detector.py gameplay.mp4
  python test_fast_detector.py gameplay.mp4 300    # Test first 300 frames only

What it tests:
  ✓ Detection speed (FPS)
  ✓ Elixir recognition (digit CNN)
  ✓ Card name recognition (card CNN)
  ✓ Tower health recognition (digit CNN)
  ✓ Real-time performance

Required models:
  - card_classifier_best_v2.pth (for card names)
  - cr_digit_classifier_best.pth (for elixir/health)

If models are missing, run:
  python cr_digit_classifier.py train
        """)
        sys.exit(1)
    
    video_path = sys.argv[1]
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    tester = DetectorTester()
    tester.test_video(video_path, max_frames)


if __name__ == '__main__':
    main()