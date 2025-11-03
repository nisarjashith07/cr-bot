#!/usr/bin/env python3
"""
Card Detection Setup Wizard
One-click setup for card name recognition
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def print_header(text):
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70)


def print_step(number, text):
    print(f"\n📌 Step {number}: {text}")
    print("-" * 70)


def check_prerequisites():
    """Check if system is ready"""
    print_step(1, "Checking Prerequisites")
    
    issues = []
    
    # Check config
    try:
        import config
        print("✅ config.py found")
    except ImportError:
        issues.append("config.py not found")
    
    # Check vision modules
    try:
        from vision.fast_detector import FastDetector
        print("✅ fast_detector.py found")
    except ImportError:
        issues.append("vision/fast_detector.py not found")
    
    # Check capture
    try:
        from capture.adb_screencap import ADBScreenCapture
        print("✅ ADB capture available")
    except ImportError:
        issues.append("capture modules not found")
    
    # Check OpenCV
    try:
        import cv2
        print(f"✅ OpenCV installed (version {cv2.__version__})")
    except ImportError:
        issues.append("OpenCV not installed (pip install opencv-python)")
    
    # Check card_templates directory
    templates_dir = Path('card_templates')
    if templates_dir.exists():
        png_count = len(list(templates_dir.glob('*.png')))
        if png_count > 0:
            print(f"✅ card_templates/ exists ({png_count} templates found)")
        else:
            print(f"⚠️  card_templates/ exists but is empty")
    else:
        print("ℹ️  card_templates/ doesn't exist (will create)")
    
    if issues:
        print("\n❌ Issues found:")
        for issue in issues:
            print(f"   • {issue}")
        return False
    
    print("\n✅ All prerequisites met!")
    return True


def create_templates_interactive():
    """Interactive template creation"""
    print_step(2, "Create Card Templates")
    
    print("\nHow would you like to create templates?")
    print("  1. Live capture from game (recommended)")
    print("  2. Extract from screenshot")
    print("  3. Skip (I already have templates)")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        print("\n📸 Starting live capture...")
        print("\nInstructions:")
        print("  1. Make sure Clash Royale is open IN A MATCH")
        print("  2. Wait for cards to appear at bottom")
        print("  3. Press 'S' in the capture window")
        print("  4. Type card names when prompted")
        print("  5. Press 'Q' when done")
        
        input("\nPress Enter to start live capture...")
        
        from vision.card_matcher import quick_capture_templates
        quick_capture_templates()
        
    elif choice == '2':
        screenshot_path = input("\nEnter path to screenshot: ").strip()
        
        if not os.path.exists(screenshot_path):
            print(f"❌ File not found: {screenshot_path}")
            return False
        
        print("\n📸 Extracting templates from screenshot...")
        from vision.card_matcher import extract_card_templates_from_screenshot
        extract_card_templates_from_screenshot(screenshot_path)
        
    elif choice == '3':
        print("\nℹ️  Skipping template creation")
        
        # Verify templates exist
        templates_dir = Path('card_templates')
        if not templates_dir.exists() or not list(templates_dir.glob('*.png')):
            print("\n⚠️  Warning: No templates found!")
            print("   Card name detection won't work without templates")
            return False
    else:
        print("❌ Invalid choice")
        return False
    
    # Check what we created
    templates_dir = Path('card_templates')
    png_count = len(list(templates_dir.glob('*.png')))
    
    if png_count > 0:
        print(f"\n✅ You now have {png_count} card templates!")
        return True
    else:
        print("\n⚠️  No templates were created")
        return False


def test_integration():
    """Test if card detection works"""
    print_step(3, "Test Integration")
    
    print("\nWould you like to test card detection now?")
    print("  1. Yes, test now")
    print("  2. No, skip test")
    
    choice = input("\nEnter choice (1-2): ").strip()
    
    if choice == '1':
        print("\n🧪 Starting test...")
        print("\nMake sure you're IN A MATCH with cards visible!")
        input("Press Enter when ready...")
        
        # Import here to ensure templates are loaded
        from testing.test_card_matching import test_card_matching_live
        test_card_matching_live()
        
    else:
        print("\nℹ️  Skipping test")
        print("\nYou can test later with:")
        print("   python testing/test_card_matching.py --mode live")


def update_fast_detector():
    """Guide user through updating fast_detector.py"""
    print_step(4, "Update fast_detector.py")
    
    print("\nDo you want to update fast_detector.py automatically?")
    print("  1. Yes, update automatically")
    print("  2. No, I'll do it manually")
    
    choice = input("\nEnter choice (1-2): ").strip()
    
    if choice == '1':
        print("\n🔧 Updating fast_detector.py...")
        
        try:
            # Read current file
            detector_path = Path('vision/fast_detector.py')
            with open(detector_path, 'r') as f:
                content = f.read()
            
            # Check if already integrated
            if 'CardMatcher' in content:
                print("✅ fast_detector.py already has CardMatcher integration!")
                return True
            
            # Backup original
            backup_path = detector_path.with_suffix('.py.backup')
            with open(backup_path, 'w') as f:
                f.write(content)
            print(f"✅ Backup created: {backup_path}")
            
            # Add import
            if 'from vision.card_matcher import CardMatcher' not in content:
                # Find import section
                import_section = content.find('import config')
                if import_section != -1:
                    content = content[:import_section] + \
                             'from vision.card_matcher import CardMatcher\n' + \
                             content[import_section:]
                    print("✅ Added CardMatcher import")
            
            # Update __init__
            if 'self.card_matcher' not in content:
                init_section = content.find('def __init__(self):')
                if init_section != -1:
                    # Find end of __init__
                    next_def = content.find('\n    def ', init_section + 10)
                    
                    init_code = '''        
        # Card name detection
        self.enable_card_matching = True
        self.card_matcher = None
        if self.enable_card_matching:
            try:
                self.card_matcher = CardMatcher()
                if self.card_matcher.templates:
                    print(f"✅ Card matching: {len(self.card_matcher.templates)} templates")
            except Exception as e:
                print(f"⚠️  Card matching disabled: {e}")
'''
                    content = content[:next_def] + init_code + content[next_def:]
                    print("✅ Added card matcher initialization")
            
            # Write updated file
            with open(detector_path, 'w') as f:
                f.write(content)
            
            print("✅ fast_detector.py updated!")
            print(f"   Original backed up to: {backup_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error updating file: {e}")
            print("\nPlease update manually following:")
            print("   See the integration code in fast_detector_integration artifact")
            return False
    
    else:
        print("\nℹ️  Manual update required")
        print("\nFollow these steps:")
        print("  1. Open vision/fast_detector.py")
        print("  2. Add: from vision.card_matcher import CardMatcher")
        print("  3. In __init__, add: self.card_matcher = CardMatcher()")
        print("  4. Update extract_game_state to include card_names")
        print("  5. Update visualize_detection to show card names")
        print("\nSee fast_detector_integration artifact for full code")


def main():
    """Main setup wizard"""
    print_header("CARD DETECTION SETUP WIZARD")
    
    print("\nThis wizard will help you set up card name detection!")
    print("\nWhat it does:")
    print("  ✓ Checks your setup")
    print("  ✓ Creates card templates")
    print("  ✓ Tests detection")
    print("  ✓ Updates fast_detector.py")
    
    input("\nPress Enter to continue...")
    
    # Step 1: Prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please fix issues and run again.")
        return
    
    # Step 2: Create templates
    if not create_templates_interactive():
        print("\n⚠️  Template creation incomplete")
        cont = input("Continue anyway? (y/n): ").strip().lower()
        if cont != 'y':
            print("❌ Setup cancelled")
            return
    
    # Step 3: Update code
    update_fast_detector()
    
    # Step 4: Test
    test_integration()
    
    # Final summary
    print_header("SETUP COMPLETE!")
    
    print("\n🎉 Card detection is ready!")
    print("\nWhat you can do now:")
    print("  • Test: python testing/test_card_matching.py --mode live")
    print("  • Add more templates: python vision/card_matcher.py --mode live")
    print("  • Check accuracy: python testing/test_card_matching.py --mode accuracy")
    print("  • Use in bot: detector.extract_game_state(frame)['card_names']")
    
    print("\n📖 For more info, see: CARD_DETECTION_SETUP.md")
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)