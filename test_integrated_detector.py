"""
Test FastDetector with CNN Card Detection
Shows all 3 detection systems working together:
1. Elixir detection (Tesseract OCR)
2. Card validity detection (color/texture analysis)
3. Card name detection (CNN classifier)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import time
import numpy as np
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector
import config


def test_integrated_detector():
    """Test FastDetector with full CNN integration"""
    print("\n" + "="*70)
    print("INTEGRATED DETECTOR TEST")
    print("="*70)
    print("\nThis tests all 3 detection systems:")
    print("  1. ✅ Elixir Detection (Tesseract OCR)")
    print("  2. ✅ Card Validity Detection (Color/Texture)")
    print("  3. ✅ Card Name Detection (CNN Classifier)")
    print("="*70)
    
    # Check if CNN model exists
    from pathlib import Path
    model_path = Path('card_classifier_best_v2.pth')
    
    if not model_path.exists():
        print("\n⚠️  CNN model not found!")
        print("   Expected: card_classifier_best_v2.pth")
        print("\n   Train it first:")
        print("   python improved_cnn_classifier.py --mode both")
        print("\n   Continuing without CNN (names will be disabled)...")
        time.sleep(2)
    
    print("\nMake sure:")
    print("  1. You're IN A MATCH")
    print("  2. Cards are visible at bottom")
    print("  3. BlueStacks is running")
    
    input("\nPress Enter to start...")
    
    # Initialize detector with CNN enabled
    print("\n🔧 Initializing FastDetector with CNN...")
    detector = FastDetector(enable_cnn=True)
    
    # Check what's enabled
    print("\nDetector Status:")
    print(f"  Elixir: ✅ {'Tesseract' if detector.TESSERACT_AVAILABLE else 'Fallback'}")
    print(f"  Cards: ✅ Color/Texture Analysis")
    if detector.cnn_detector and detector.cnn_detector.enabled:
        print(f"  CNN: ✅ Loaded ({detector.cnn_detector.num_cards} cards)")
    else:
        print(f"  CNN: ❌ Disabled (no model)")
    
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
        print("  p - Print detailed stats")
        print("  SPACE - Pause/Resume")
        
        paused = False
        debug_mode = True
        frame_count = 0
        detection_times = []
        elixir_times = []
        card_times = []
        cnn_times = []
        
        while True:
            if not paused:
                try:
                    # Capture frame
                    capture_start = time.time()
                    frame = capture.capture_frame()
                    capture_time = (time.time() - capture_start) * 1000
                    
                    # Time each detection component
                    # 1. Elixir
                    t1 = time.time()
                    elixir = detector.detect_elixir(frame)
                    elixir_time = (time.time() - t1) * 1000
                    elixir_times.append(elixir_time)
                    
                    # 2. Cards validity
                    t2 = time.time()
                    cards_ready = detector.detect_cards(frame)
                    card_time = (time.time() - t2) * 1000
                    card_times.append(card_time)
                    
                    # 3. Full state with CNN
                    t3 = time.time()
                    game_state = detector.extract_game_state(frame)
                    total_time = (time.time() - t3) * 1000
                    
                    # CNN time is the difference
                    cnn_time = total_time - (elixir_time + card_time)
                    if cnn_time > 0:
                        cnn_times.append(cnn_time)
                    
                    detection_times.append(total_time)
                    
                    # Visualize
                    vis_frame = detector.visualize_detection(frame, game_state)
                    
                    # Add performance overlay
                    h, w = vis_frame.shape[:2]
                    
                    y_offset = 200
                    if debug_mode:
                        cv2.putText(vis_frame, "=== PERFORMANCE ===", (10, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                        
                        cv2.putText(vis_frame, f"Capture: {capture_time:.1f}ms", 
                                   (10, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                                   (255, 255, 255), 1)
                        cv2.putText(vis_frame, f"Elixir: {elixir_time:.1f}ms", 
                                   (10, y_offset + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                                   (255, 255, 255), 1)
                        cv2.putText(vis_frame, f"Cards: {card_time:.1f}ms", 
                                   (10, y_offset + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                                   (255, 255, 255), 1)
                        cv2.putText(vis_frame, f"CNN: {cnn_time:.1f}ms", 
                                   (10, y_offset + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                                   (0, 255, 255), 1)
                        cv2.putText(vis_frame, f"TOTAL: {total_time:.1f}ms", 
                                   (10, y_offset + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                                   (0, 255, 0), 2)
                        
                        fps = 1000 / total_time if total_time > 0 else 0
                        cv2.putText(vis_frame, f"FPS: {fps:.1f}", 
                                   (10, y_offset + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                                   (0, 255, 0), 2)
                    
                    cv2.imshow("FastDetector with CNN", vis_frame)
                    frame_count += 1
                    
                    # Console output every 30 frames
                    if frame_count % 30 == 0:
                        print(f"\n--- Frame {frame_count} ---")
                        print(f"Elixir: {game_state['elixir']}/10")
                        print(f"Cards ready: {sum(game_state['cards'])}/4")
                        
                        card_names = game_state.get('card_names', [None]*4)
                        card_confs = game_state.get('card_confidences', [0.0]*4)
                        
                        for i, (ready, name, conf) in enumerate(zip(
                            game_state['cards'], card_names, card_confs)):
                            status = "✓" if ready else "✗"
                            name_str = name.replace('_', ' ').title() if name else "Unknown"
                            print(f"  [{status}] Slot {i+1}: {name_str:15s} (conf: {conf:.2f})")
                        
                        print(f"\nPerformance:")
                        print(f"  Total: {total_time:.1f}ms ({1000/total_time:.0f} FPS)")
                        print(f"  Breakdown: Elixir {elixir_time:.1f}ms + "
                              f"Cards {card_time:.1f}ms + CNN {cnn_time:.1f}ms")
                
                except Exception as e:
                    print(f"\n⚠️  Frame error: {e}")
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
                filename = f"integrated_detection_{int(time.time())}.png"
                cv2.imwrite(filename, vis_frame)
                print(f"\n💾 Saved: {filename}")
            elif key == ord('p'):
                print_detailed_stats(detection_times, elixir_times, 
                                   card_times, cnn_times, frame_count)
        
        # Final statistics
        print_final_stats(detection_times, elixir_times, card_times, 
                         cnn_times, frame_count)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def print_detailed_stats(detection_times, elixir_times, card_times, 
                        cnn_times, frame_count):
    """Print detailed performance statistics"""
    if not detection_times:
        return
    
    print("\n" + "="*70)
    print("DETAILED PERFORMANCE STATISTICS")
    print("="*70)
    
    print(f"\nFrames processed: {frame_count}")
    
    print("\nTotal Detection:")
    print(f"  Average: {np.mean(detection_times):.2f}ms")
    print(f"  Min: {np.min(detection_times):.2f}ms")
    print(f"  Max: {np.max(detection_times):.2f}ms")
    print(f"  FPS: {1000/np.mean(detection_times):.1f}")
    
    if elixir_times:
        print("\nElixir Detection:")
        print(f"  Average: {np.mean(elixir_times):.2f}ms")
        print(f"  Min: {np.min(elixir_times):.2f}ms")
        print(f"  Max: {np.max(elixir_times):.2f}ms")
    
    if card_times:
        print("\nCard Validity Detection:")
        print(f"  Average: {np.mean(card_times):.2f}ms")
        print(f"  Min: {np.min(card_times):.2f}ms")
        print(f"  Max: {np.max(card_times):.2f}ms")
    
    if cnn_times:
        print("\nCNN Card Name Detection:")
        print(f"  Average: {np.mean(cnn_times):.2f}ms")
        print(f"  Min: {np.min(cnn_times):.2f}ms")
        print(f"  Max: {np.max(cnn_times):.2f}ms")
    
    print("="*70)


def print_final_stats(detection_times, elixir_times, card_times, 
                     cnn_times, frame_count):
    """Print final session statistics"""
    if not detection_times:
        return
    
    print("\n" + "="*70)
    print("SESSION COMPLETE")
    print("="*70)
    
    avg_total = np.mean(detection_times)
    avg_elixir = np.mean(elixir_times) if elixir_times else 0
    avg_cards = np.mean(card_times) if card_times else 0
    avg_cnn = np.mean(cnn_times) if cnn_times else 0
    
    print(f"\nTotal frames: {frame_count}")
    print(f"Average FPS: {1000/avg_total:.1f}")
    print(f"\nTime breakdown:")
    print(f"  Elixir:  {avg_elixir:6.2f}ms ({avg_elixir/avg_total*100:5.1f}%)")
    print(f"  Cards:   {avg_cards:6.2f}ms ({avg_cards/avg_total*100:5.1f}%)")
    print(f"  CNN:     {avg_cnn:6.2f}ms ({avg_cnn/avg_total*100:5.1f}%)")
    print(f"  TOTAL:   {avg_total:6.2f}ms")
    
    print("\n" + "="*70)
    print("EVALUATION")
    print("="*70)
    
    if avg_total < 30:
        print("✅ EXCELLENT - Perfect for real-time bot (>30 FPS)")
    elif avg_total < 50:
        print("✅ GOOD - Suitable for real-time operation (>20 FPS)")
    elif avg_total < 100:
        print("⚠️  OK - Acceptable but could be optimized (>10 FPS)")
    else:
        print("❌ SLOW - Needs optimization (<10 FPS)")
    
    if avg_cnn > 0:
        if avg_cnn < 10:
            print("✅ CNN inference is very fast")
        elif avg_cnn < 20:
            print("✅ CNN inference is acceptable")
        else:
            print("⚠️  CNN inference is slow - consider optimization")
    
    print("="*70)


if __name__ == "__main__":
    try:
        test_integrated_detector()
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()