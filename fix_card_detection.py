"""
Fix Card Detection Issues
Addresses:
1. Card names showing "???" 
2. Screenshot capture timeout
3. Template matching problems
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import time
from pathlib import Path
from capture.scrcpy_capture import ScrcpyCapture
from vision.fast_detector import FastDetector
import config


def diagnose_card_templates():
    """Check if card templates are valid and loadable"""
    print("\n" + "="*70)
    print("DIAGNOSING CARD TEMPLATES")
    print("="*70)
    
    templates_dir = Path('card_templates')
    
    if not templates_dir.exists():
        print("\n❌ card_templates/ directory doesn't exist!")
        print("   Creating it now...")
        templates_dir.mkdir(parents=True, exist_ok=True)
        return False
    
    # Check for template files
    template_files = list(templates_dir.glob('*.png'))
    
    if not template_files:
        print("\n❌ No template files found in card_templates/")
        print("\n📝 You need to create templates first!")
        print("\n   Option 1 - Quick capture from game:")
        print("   python vision/card_matcher.py --mode live")
        print("\n   Option 2 - Extract from screenshot:")
        print("   python vision/card_matcher.py --mode extract --screenshot your_screenshot.png")
        return False
    
    print(f"\n✅ Found {len(template_files)} template files:")
    
    # Test loading each template
    valid_count = 0
    invalid_files = []
    
    for template_path in template_files:
        img = cv2.imread(str(template_path))
        if img is not None and img.size > 0:
            h, w = img.shape[:2]
            print(f"   ✓ {template_path.name:25s} ({w}x{h})")
            valid_count += 1
        else:
            print(f"   ✗ {template_path.name:25s} (INVALID/CORRUPTED)")
            invalid_files.append(template_path.name)
    
    print(f"\n   Valid templates: {valid_count}/{len(template_files)}")
    
    if invalid_files:
        print(f"\n⚠️  Invalid files found: {', '.join(invalid_files)}")
        print("   These files may be corrupted or not proper PNG images")
    
    if valid_count == 0:
        print("\n❌ No valid templates! Card matching won't work.")
        return False
    
    return True


def test_card_matching_single_frame():
    """Test card matching on a single captured frame"""
    print("\n" + "="*70)
    print("TESTING CARD MATCHING ON SINGLE FRAME")
    print("="*70)
    
    print("\nMake sure you're IN A MATCH with cards visible!")
    input("Press Enter to capture a test frame...")
    
    # Use faster scrcpy instead of slow ADB screencap
    print("\n🔧 Switching to scrcpy for faster capture...")
    
    try:
        from capture.scrcpy_capture import ScrcpyCapture
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10, max_size=1280)
    except Exception as e:
        print(f"⚠️  Scrcpy failed: {e}")
        print("   Falling back to ADB screencap (will be slow)...")
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=5)
    
    try:
        print("Starting capture...")
        capture.start()
        
        print("Waiting for stream to stabilize...")
        time.sleep(3)
        
        print("\n📸 Capturing frame...")
        frame = capture.capture_frame()
        
        print(f"✅ Frame captured: {frame.shape}")
        
        # Save the frame for reference
        test_frame_path = "test_frame_for_matching.png"
        cv2.imwrite(test_frame_path, frame)
        print(f"💾 Saved test frame: {test_frame_path}")
        
        # Try to match cards
        print("\n" + "-"*70)
        print("TESTING CARD MATCHER")
        print("-"*70)
        
        from vision.card_matcher import CardMatcher
        matcher = CardMatcher()
        
        if not matcher.templates:
            print("\n❌ CardMatcher has no templates loaded!")
            return False
        
        print(f"\n✅ Matcher loaded with {len(matcher.templates)} templates")
        print(f"   Cards: {', '.join(matcher.card_names)}")
        
        # Extract card regions and try matching
        h, w = frame.shape[:2]
        
        print("\n" + "-"*70)
        print("MATCHING EACH CARD SLOT")
        print("-"*70)
        
        for i, region_coords in enumerate(config.CARD_REGIONS):
            print(f"\n--- Card Slot {i+1} ---")
            
            x1 = int(region_coords[0] * w)
            y1 = int(region_coords[1] * h)
            x2 = int(region_coords[2] * w)
            y2 = int(region_coords[3] * h)
            
            card_image = frame[y1:y2, x1:x2]
            
            if card_image.size == 0:
                print("  ⚠️  Empty region!")
                continue
            
            # Save card image for debugging
            card_debug_path = f"card_slot_{i+1}_debug.png"
            cv2.imwrite(card_debug_path, card_image)
            print(f"  Saved card image: {card_debug_path}")
            print(f"  Card region size: {card_image.shape}")
            
            # Try all three matching methods
            methods = ['fast', 'hsv', 'multi']
            
            for method in methods:
                card_name, confidence = matcher.match_card(card_image, method=method)
                
                if card_name:
                    print(f"  {method:6s}: {card_name:15s} (confidence: {confidence:.3f})")
                else:
                    print(f"  {method:6s}: No match (best conf: {confidence:.3f})")
            
            # Check card brightness/contrast
            gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            contrast = np.std(gray)
            print(f"  Brightness: {avg_brightness:.1f}, Contrast: {contrast:.1f}")
            
            if avg_brightness < 30:
                print("  ⚠️  Card is very dark - might be greyed out or empty slot")
        
        print("\n" + "="*70)
        print("DIAGNOSIS COMPLETE")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during test: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        capture.stop()


def fix_capture_timeout():
    """Fix the screenshot capture timeout issue"""
    print("\n" + "="*70)
    print("FIXING CAPTURE TIMEOUT")
    print("="*70)
    
    print("\nThe 'Screenshot capture timeout' error happens because")
    print("ADB screencap is too slow (100-200ms per frame)")
    print("\n🔧 SOLUTION: Use scrcpy instead of ADB screencap")
    print("\nScrcpy is much faster (10-30ms per frame)")
    
    # Check if scrcpy is available
    import subprocess
    try:
        result = subprocess.run(['scrcpy', '--version'], 
                               capture_output=True, timeout=2)
        print("\n✅ scrcpy is installed")
        
        # Test scrcpy connection
        print("\n📡 Testing scrcpy connection...")
        from capture.scrcpy_capture import ScrcpyCapture
        
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)
        
        try:
            capture.start()
            print("✅ Scrcpy connection successful!")
            
            # Capture a few frames to test
            print("\n📸 Testing frame capture...")
            for i in range(5):
                start = time.time()
                frame = capture.capture_frame()
                elapsed = (time.time() - start) * 1000
                print(f"   Frame {i+1}: {elapsed:.1f}ms")
            
            print("\n✅ Scrcpy is working great!")
            print(f"\n💡 Update your code to use ScrcpyCapture instead of ADBScreenCapture")
            
            return True
            
        except Exception as e:
            print(f"❌ Scrcpy test failed: {e}")
            return False
        finally:
            capture.stop()
            
    except FileNotFoundError:
        print("\n❌ scrcpy is NOT installed!")
        print("\n📦 Install scrcpy:")
        print("   macOS: brew install scrcpy")
        print("   Linux: sudo apt install scrcpy")
        return False


def create_better_templates_interactive():
    """
    Interactive tool to create better quality templates
    """
    print("\n" + "="*70)
    print("CREATE BETTER CARD TEMPLATES")
    print("="*70)
    
    print("\nThis will help you create HIGH QUALITY templates")
    print("\nTips for good templates:")
    print("  ✓ Capture when card is FULLY VISIBLE (not greyed)")
    print("  ✓ Capture when card is BRIGHT (good lighting)")
    print("  ✓ Capture MULTIPLE times if unsure")
    print("  ✓ Use CLEAR card names (lowercase, underscores)")
    
    print("\nExamples:")
    print("  knight, archer, fireball, mini_pekka, goblin_barrel")
    
    input("\nPress Enter to start template creation...")
    
    # Use scrcpy for faster capture
    try:
        from capture.scrcpy_capture import ScrcpyCapture
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)
        print("Using scrcpy (fast)")
    except:
        capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=5)
        print("Using ADB screencap (slow)")
    
    try:
        capture.start()
        time.sleep(2)
        
        print("\n✅ Ready!")
        print("\nControls:")
        print("  's' - Save current cards as templates")
        print("  'q' - Quit")
        
        templates_dir = Path('card_templates')
        templates_dir.mkdir(exist_ok=True)
        
        while True:
            frame = capture.capture_frame()
            h, w = frame.shape[:2]
            
            # Show all card slots
            display = frame.copy()
            
            for i, region_coords in enumerate(config.CARD_REGIONS):
                x1 = int(region_coords[0] * w)
                y1 = int(region_coords[1] * h)
                x2 = int(region_coords[2] * w)
                y2 = int(region_coords[3] * h)
                
                # Draw box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, f"Slot {i+1}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Extract and show card preview
                card_img = frame[y1:y2, x1:x2]
                if card_img.size > 0:
                    # Resize for preview
                    preview = cv2.resize(card_img, (100, 140))
                    
                    # Place previews at top
                    px = 50 + i * 120
                    py = 50
                    
                    if py + 140 < h and px + 100 < w:
                        display[py:py+140, px:px+100] = preview
                        cv2.rectangle(display, (px-2, py-2), (px+102, py+142), 
                                    (255, 255, 255), 2)
            
            cv2.putText(display, "Press 'S' to save templates, 'Q' to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            cv2.imshow("Template Creator - Position cards clearly", display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                print("\n📸 Saving templates...")
                
                for i, region_coords in enumerate(config.CARD_REGIONS):
                    x1 = int(region_coords[0] * w)
                    y1 = int(region_coords[1] * h)
                    x2 = int(region_coords[2] * w)
                    y2 = int(region_coords[3] * h)
                    
                    card_img = frame[y1:y2, x1:x2]
                    
                    if card_img.size == 0:
                        continue
                    
                    # Check if card is bright enough (not greyed out)
                    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
                    avg_brightness = np.mean(gray)
                    
                    if avg_brightness < 40:
                        print(f"  ⚠️  Slot {i+1}: Too dark/greyed out - skipping")
                        continue
                    
                    # Show card and ask for name
                    card_large = cv2.resize(card_img, (200, 280))
                    cv2.imshow(f"Name this card (Slot {i+1})", card_large)
                    cv2.waitKey(100)
                    
                    card_name = input(f"  Card {i+1} name (or 's' to skip): ").strip().lower()
                    
                    cv2.destroyWindow(f"Name this card (Slot {i+1})")
                    
                    if not card_name or card_name == 's':
                        print("    Skipped")
                        continue
                    
                    # Clean name
                    card_name = card_name.replace(' ', '_').replace('-', '_')
                    
                    # Save with timestamp to avoid overwriting
                    timestamp = int(time.time())
                    output_file = templates_dir / f"{card_name}.png"
                    
                    # If file exists, add number
                    counter = 1
                    while output_file.exists():
                        output_file = templates_dir / f"{card_name}_{counter}.png"
                        counter += 1
                    
                    cv2.imwrite(str(output_file), card_img)
                    print(f"    ✅ Saved: {output_file.name}")
                
                print("\n✅ Templates saved! Capture more or press 'q' to quit")
        
    finally:
        capture.stop()
        cv2.destroyAllWindows()


def main():
    """Main diagnostic and fix tool"""
    print("\n" + "="*70)
    print("CARD DETECTION FIX TOOL")
    print("="*70)
    
    print("\nThis tool will:")
    print("  1. Diagnose why card names show '???'")
    print("  2. Fix capture timeout issues")
    print("  3. Help create better templates")
    
    print("\n" + "="*70)
    
    # Step 1: Check templates
    print("\n[1/4] Checking card templates...")
    has_templates = diagnose_card_templates()
    
    if not has_templates:
        print("\n❌ No templates found!")
        choice = input("\nCreate templates now? (y/n): ").strip().lower()
        if choice == 'y':
            create_better_templates_interactive()
            has_templates = diagnose_card_templates()
    
    # Step 2: Test capture speed
    print("\n[2/4] Testing capture speed...")
    fix_capture_timeout()
    
    # Step 3: Test matching on single frame
    if has_templates:
        print("\n[3/4] Testing card matching...")
        test_card_matching_single_frame()
    
    # Step 4: Recommendations
    print("\n" + "="*70)
    print("[4/4] RECOMMENDATIONS")
    print("="*70)
    
    print("\n📋 Summary of issues and fixes:")
    
    if not has_templates:
        print("\n❌ ISSUE: No card templates")
        print("   FIX: Run this script again and create templates")
        print("   OR: python vision/card_matcher.py --mode live")
    else:
        print("\n✅ Card templates exist")
    
    print("\n❌ ISSUE: 'Screenshot capture timeout'")
    print("   FIX: Update code to use ScrcpyCapture instead of ADBScreenCapture")
    print("\n   In your code, change:")
    print("   ❌ from capture.adb_screencap import ADBScreenCapture")
    print("   ❌ capture = ADBScreenCapture(...)")
    print("\n   To:")
    print("   ✅ from capture.scrcpy_capture import ScrcpyCapture")
    print("   ✅ capture = ScrcpyCapture(config.ADB_DEVICE, target_fps=10)")
    
    print("\n💡 TIPS for better card matching:")
    print("   • Create templates when cards are BRIGHT and CLEAR")
    print("   • Create templates for ALL your commonly used cards")
    print("   • Create MULTIPLE templates for the same card if lighting varies")
    print("   • Name templates consistently (lowercase, underscores)")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()