"""
Real-time Troop Detection Test for Clash Royale
Tests YOLO model with live gameplay

Features:
- Real-time troop detection visualization
- Detection statistics (raw detections, filtered detections, filter rate)
- Toggle between different visualization modes
- Performance monitoring
- Save screenshots with detections
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import time
import numpy as np
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector, YOLOTroopDetector
import config


def test_troop_detection_realtime():
    """
    Real-time troop detection test with comprehensive visualization
    """
    print("\n" + "="*70)
    print("YOLO TROOP DETECTION - REAL-TIME TEST")
    print("="*70)
    print("\n⚠️  Make sure:")
    print("   1. BlueStacks is running")
    print("   2. You're IN AN ACTIVE MATCH (troops on field)")
    print("   3. Model file exists: vision/troops_yolov8_v2.pt")
    print("\nThis test will show:")
    print("   • Bounding boxes around detected troops")
    print("   • Troop class names and teams")
    print("   • Detection statistics")
    print("   • Filter effectiveness")
    
    input("\nPress Enter when ready...")
    
    # Initialize components
    print("\n🔧 Initializing capture and detector...")
    capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=30)
    
    # Initialize detector with troops enabled
    detector = FastDetector(
        enable_card_cnn=True,
        enable_digit_cnn=True,
        enable_tower_health=True,
        enable_troops=True  # Enable YOLO troops
    )
    
    # Check if troop detector loaded
    if not detector.troop_detector or not detector.troop_detector.enabled:
        print("\n❌ ERROR: Troop detector failed to load!")
        print("\nPossible issues:")
        print("   1. Model file not found: vision/troops_yolov8_v2.pt")
        print("   2. ultralytics not installed: pip install ultralytics")
        print("   3. Model file corrupted")
        return
    
    print(f"✅ Troop detector loaded!")
    print(f"   Classes: {list(detector.troop_detector.model.names.values())}")
    
    try:
        print("\n🎬 Starting scrcpy stream...")
        capture.start()
        print("⏳ Waiting for stream to stabilize...")
        time.sleep(3)
        
        if not capture.is_alive():
            print("❌ Scrcpy failed to start!")
            return
        
        print("✅ Stream ready!")
        
        print("\n" + "-"*70)
        print("CONTROLS:")
        print("  q          - Quit")
        print("  SPACE      - Pause/Resume")
        print("  v          - Toggle visualization mode")
        print("  f          - Toggle filter (see raw vs filtered)")
        print("  s          - Save screenshot")
        print("  r          - Reset statistics")
        print("  +/-        - Adjust confidence threshold")
        print("-"*70)
        
        paused = False
        frame_count = 0
        detection_times = []
        
        # Visualization modes
        viz_modes = ['full', 'boxes_only', 'stats_only', 'minimal']
        viz_mode_idx = 0
        viz_mode = viz_modes[viz_mode_idx]
        
        # Filter toggle
        filter_enabled = detector.troop_detector.enable_filter
        
        print("\n🎮 Starting detection loop...")
        print(f"Initial mode: {viz_mode}")
        print(f"Filter: {'ENABLED' if filter_enabled else 'DISABLED'}")
        
        while True:
            if not paused:
                try:
                    # Capture frame
                    start_time = time.time()
                    frame = capture.capture_frame()
                    
                    if frame is None or frame.size == 0:
                        continue
                    
                    # Extract game state (includes troop detection)
                    game_state = detector.extract_game_state(frame)
                    
                    detection_time = (time.time() - start_time) * 1000
                    detection_times.append(detection_time)
                    if len(detection_times) > 30:
                        detection_times.pop(0)
                    
                    # Get troop data
                    friendly_troops = game_state.get('friendly_troops', [])
                    enemy_troops = game_state.get('enemy_troops', [])
                    stats = game_state.get('troop_detection_stats', {})
                    
                    # Create visualization
                    vis_frame = frame.copy()
                    h, w = vis_frame.shape[:2]
                    
                    # Draw based on mode
                    if viz_mode in ['full', 'boxes_only']:
                        # Draw enemy troops (red)
                        for troop in enemy_troops:
                            x1, y1, x2, y2 = troop['bbox']
                            conf = troop['confidence']
                            
                            # Box
                            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), 
                                        (0, 0, 255), 2)
                            
                            # Label
                            label = troop['class_name']
                            label_text = f"{label} {conf:.2f}"
                            
                            # Background for text
                            (tw, th), _ = cv2.getTextSize(label_text, 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(vis_frame, (x1, y1-th-4), 
                                        (x1+tw+4, y1), (0, 0, 255), -1)
                            
                            cv2.putText(vis_frame, label_text, (x1+2, y1-2),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Draw friendly troops (green)
                        for troop in friendly_troops:
                            x1, y1, x2, y2 = troop['bbox']
                            conf = troop['confidence']
                            
                            # Box
                            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), 
                                        (0, 255, 0), 2)
                            
                            # Label
                            label = troop['class_name']
                            label_text = f"{label} {conf:.2f}"
                            
                            # Background for text
                            (tw, th), _ = cv2.getTextSize(label_text,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(vis_frame, (x1, y1-th-4),
                                        (x1+tw+4, y1), (0, 255, 0), -1)
                            
                            cv2.putText(vis_frame, label_text, (x1+2, y1-2),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                    
                    # Draw statistics overlay (if not minimal mode)
                    if viz_mode != 'minimal':
                        # Semi-transparent background for stats
                        overlay = vis_frame.copy()
                        cv2.rectangle(overlay, (10, 10), (400, 240), 
                                    (0, 0, 0), -1)
                        cv2.addWeighted(overlay, 0.7, vis_frame, 0.3, 0, vis_frame)
                        
                        y_offset = 35
                        
                        # Title
                        cv2.putText(vis_frame, "TROOP DETECTION", (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        y_offset += 35
                        
                        # Counts
                        cv2.putText(vis_frame, 
                                   f"Friendly: {len(friendly_troops)}", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        y_offset += 30
                        
                        cv2.putText(vis_frame, 
                                   f"Enemy: {len(enemy_troops)}", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        y_offset += 30
                        
                        cv2.putText(vis_frame, 
                                   f"Total: {len(friendly_troops) + len(enemy_troops)}", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        y_offset += 40
                        
                        # Filter stats
                        raw = stats.get('raw_detections', 0)
                        kept = stats.get('kept_detections', 0)
                        filter_rate = stats.get('filter_rate', 0.0)
                        
                        cv2.putText(vis_frame, 
                                   f"Raw detections: {raw}", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        y_offset += 25
                        
                        cv2.putText(vis_frame, 
                                   f"Kept: {kept}", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        y_offset += 25
                        
                        filter_color = (0, 255, 0) if filter_rate < 30 else (0, 165, 255)
                        cv2.putText(vis_frame, 
                                   f"Filter rate: {filter_rate:.1f}%", 
                                   (20, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, filter_color, 1)
                    
                    # Bottom info bar
                    avg_time = sum(detection_times) / len(detection_times)
                    fps = 1000 / avg_time if avg_time > 0 else 0
                    
                    # Background for bottom bar
                    cv2.rectangle(vis_frame, (0, h-40), (w, h), (0, 0, 0), -1)
                    
                    # Info text
                    info_text = f"Frame: {frame_count} | FPS: {fps:.1f} | " \
                               f"Mode: {viz_mode.upper()} | " \
                               f"Filter: {'ON' if filter_enabled else 'OFF'} | " \
                               f"Conf: {detector.troop_detector.confidence:.2f}"
                    
                    cv2.putText(vis_frame, info_text, (10, h-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Show frame
                    cv2.imshow("Troop Detection Test", vis_frame)
                    frame_count += 1
                    
                    # Print periodic updates to console
                    if frame_count % 60 == 0:
                        print(f"\n[Frame {frame_count}]")
                        print(f"  Friendly: {len(friendly_troops)}, Enemy: {len(enemy_troops)}")
                        print(f"  Raw: {raw}, Kept: {kept}, Filter: {filter_rate:.1f}%")
                        print(f"  Avg FPS: {fps:.1f}")
                        
                        # List detected troop types
                        if friendly_troops or enemy_troops:
                            troop_types = set()
                            for t in friendly_troops + enemy_troops:
                                troop_types.add(t['class_name'])
                            print(f"  Types: {', '.join(sorted(troop_types))}")
                
                except Exception as e:
                    print(f"\n⚠️  Frame error: {e}")
                    import traceback
                    traceback.print_exc()
                    time.sleep(0.1)
                    continue
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n🛑 Quit requested")
                break
            
            elif key == ord(' '):
                paused = not paused
                status = "⏸️  PAUSED" if paused else "▶️  RESUMED"
                print(f"\n{status}")
            
            elif key == ord('v'):
                viz_mode_idx = (viz_mode_idx + 1) % len(viz_modes)
                viz_mode = viz_modes[viz_mode_idx]
                print(f"\n🎨 Visualization mode: {viz_mode.upper()}")
            
            elif key == ord('f'):
                filter_enabled = not filter_enabled
                detector.troop_detector.enable_filter = filter_enabled
                if filter_enabled and detector.troop_detector.filter:
                    print("\n✅ Filter ENABLED")
                else:
                    print("\n❌ Filter DISABLED (showing all raw detections)")
            
            elif key == ord('s'):
                filename = f"troop_detection_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"\n💾 Screenshot saved: {filename}")
            
            elif key == ord('r'):
                detector.troop_detector.reset_statistics()
                print("\n🔄 Statistics reset")
            
            elif key == ord('+') or key == ord('='):
                detector.troop_detector.confidence = min(0.9, 
                    detector.troop_detector.confidence + 0.05)
                print(f"\n📈 Confidence: {detector.troop_detector.confidence:.2f}")
            
            elif key == ord('-') or key == ord('_'):
                detector.troop_detector.confidence = max(0.1, 
                    detector.troop_detector.confidence - 0.05)
                print(f"\n📉 Confidence: {detector.troop_detector.confidence:.2f}")
    
    except KeyboardInterrupt:
        print("\n\n⏹️  Interrupted by user")
    
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Print final statistics
        if detection_times:
            print("\n" + "="*70)
            print("FINAL STATISTICS")
            print("="*70)
            
            # Get overall stats
            overall_stats = detector.troop_detector.get_statistics()
            
            print(f"Frames processed: {frame_count}")
            print(f"Avg FPS: {1000/np.mean(detection_times):.1f}")
            print(f"\nDetection stats:")
            print(f"  Total detections: {overall_stats['total_detections']}")
            print(f"  Filtered out: {overall_stats['filtered_detections']}")
            print(f"  Overall filter rate: {overall_stats['filter_rate']:.1f}%")
            
            print("\n💡 Tips:")
            if overall_stats['filter_rate'] > 50:
                print("  • High filter rate - your filter might be too aggressive")
                print("  • Try adjusting exclusion zones or size constraints")
            elif overall_stats['filter_rate'] < 10:
                print("  • Low filter rate - filter is working well!")
            
            print("\n📝 To adjust detection:")
            print("  • Confidence: +/- keys (currently {:.2f})".format(
                detector.troop_detector.confidence))
            print("  • Filter zones: Edit CRTroopDetectionFilter in fast_detector.py")
            print("  • Size constraints: Edit min_troop_size, max_troop_size")
            print("="*70)
        
        # Cleanup
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_troop_detection_realtime()