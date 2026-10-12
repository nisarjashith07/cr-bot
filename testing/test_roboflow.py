"""
Test script for Roboflow Clash Royale model
Model: clash-royale-ut3g8/3
Modified to capture BlueStacks window specifically (macOS compatible)
"""

from time import sleep
import cv2
import numpy as np
from roboflow import Roboflow
import pyautogui
import subprocess
import re

# ============================================
# STEP 1: Set your API key here
# ============================================
API_KEY = "4ClrCAb8CjHIGiT8nLN6"  # Get from https://app.roboflow.com/settings/api

# Initialize Roboflow
print("🔄 Initializing Roboflow...")
rf = Roboflow(api_key=API_KEY)

# Load the specific model you mentioned
print("🔄 Loading model: clash-royale-ut3g8/3")
project = rf.workspace().project("clash-royale-troop-detection")
model = project.version(12).model

print("✅ Model loaded successfully!")
print(f"   Model ID: {model.id}")
print(f"   Model Version: {model.version}")

# ============================================
# STEP 2: BlueStacks Window Capture (macOS)
# ============================================

def find_bluestacks_window_macos():
    """Find BlueStacks window on macOS using AppleScript"""
    print("\n🔍 Searching for BlueStacks window...")
    
    # AppleScript to get window information
    script = '''
    tell application "System Events"
        set appList to name of every process whose background only is false
        set windowInfo to {}
        repeat with appName in appList
            try
                tell process appName
                    if (count of windows) > 0 then
                        repeat with w in windows
                            set end of windowInfo to {appName, name of w, position of w, size of w}
                        end repeat
                    end if
                end tell
            end try
        end repeat
        return windowInfo
    end tell
    '''
    
    try:
        result = subprocess.run(['osascript', '-e', script], 
                              capture_output=True, text=True, timeout=5)
        
        if result.returncode == 0:
            output = result.stdout.strip()
            
            # Parse the output to find BlueStacks
            # Look for BlueStacks, Clash Royale, or similar
            search_terms = ['bluestacks', 'clash royale', 'clash']
            
            print("\n📋 Looking for BlueStacks window...")
            
            # Simple parsing - look for the app in output
            if 'BlueStacks' in output or 'bluestacks' in output.lower():
                print("✅ Found BlueStacks in window list!")
                return get_bluestacks_bounds_interactive()
            else:
                print("❌ BlueStacks not found in window list")
                print("\n💡 Available applications:")
                
                # Show running apps
                app_script = '''
                tell application "System Events"
                    return name of every process whose background only is false
                end tell
                '''
                app_result = subprocess.run(['osascript', '-e', app_script],
                                          capture_output=True, text=True)
                if app_result.returncode == 0:
                    apps = app_result.stdout.strip().split(', ')
                    for app in apps[:20]:
                        print(f"   - {app}")
                
                return None
                
    except Exception as e:
        print(f"⚠️  Error getting window info: {e}")
        return get_bluestacks_bounds_interactive()


def get_bluestacks_bounds_interactive():
    """Let user manually position BlueStacks and capture its bounds"""
    print("\n" + "="*60)
    print("📍 INTERACTIVE WINDOW SETUP")
    print("="*60)
    print("\n⚠️  Please do the following:")
    print("   1. Make sure BlueStacks is visible and NOT minimized")
    print("   2. Position it where you want it")
    print("   3. Move your mouse to the TOP-LEFT corner of the BlueStacks window")
    print("\nPress Enter when your mouse is at TOP-LEFT corner...")
    input()
    
    # Countdown for top-left
    for i in range(3, 0, -1):
        print(f"   Capturing in {i}...")
        sleep(1)
    
    top_left = pyautogui.position()
    print(f"✅ Top-left: {top_left}")
    
    print("\nNow move your mouse to the BOTTOM-RIGHT corner of the BlueStacks window")
    print("Press Enter when your mouse is at BOTTOM-RIGHT corner...")
    input()
    
    # Countdown for bottom-right
    for i in range(3, 0, -1):
        print(f"   Capturing in {i}...")
        sleep(1)
    
    bottom_right = pyautogui.position()
    print(f"✅ Bottom-right: {bottom_right}")
    
    # Calculate bounds
    bounds = {
        'left': top_left[0],
        'top': top_left[1],
        'width': bottom_right[0] - top_left[0],
        'height': bottom_right[1] - top_left[1]
    }
    
    print(f"\n📏 Window bounds:")
    print(f"   Position: ({bounds['left']}, {bounds['top']})")
    print(f"   Size: {bounds['width']}x{bounds['height']}")
    
    # Save bounds for future use
    with open('bluestacks_bounds.txt', 'w') as f:
        f.write(f"{bounds['left']},{bounds['top']},{bounds['width']},{bounds['height']}")
    print("\n💾 Bounds saved to bluestacks_bounds.txt for next time!")
    
    return bounds


def load_saved_bounds():
    """Load previously saved window bounds"""
    try:
        with open('bluestacks_bounds.txt', 'r') as f:
            data = f.read().strip().split(',')
            bounds = {
                'left': int(data[0]),
                'top': int(data[1]),
                'width': int(data[2]),
                'height': int(data[3])
            }
            print("✅ Loaded saved bounds from bluestacks_bounds.txt")
            print(f"   Position: ({bounds['left']}, {bounds['top']})")
            print(f"   Size: {bounds['width']}x{bounds['height']}")
            return bounds
    except:
        return None


def capture_bluestacks_window(bounds):
    """Capture screenshot of BlueStacks window"""
    try:
        # Capture the window region
        screenshot = pyautogui.screenshot(region=(
            bounds['left'],
            bounds['top'],
            bounds['width'],
            bounds['height']
        ))
        
        # Convert to numpy array
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        return frame
        
    except Exception as e:
        print(f"❌ Error capturing window: {e}")
        return None


# ============================================
# STEP 3: Detection Functions
# ============================================

def test_from_file(image_path):
    """Test detection on a saved image file"""
    print(f"\n📸 Testing on image: {image_path}")
    
    # Predict
    result = model.predict(image_path, confidence=40, overlap=30)
    
    # Print results
    print(f"✅ Detection complete!")
    print(f"   Found {len(result.predictions)} objects")
    
    for i, pred in enumerate(result.predictions):
        print(f"\n   Object {i+1}:")
        print(f"      Class: {pred['class']}")
        print(f"      Confidence: {pred['confidence']:.2%}")
        print(f"      Position: ({pred['x']:.0f}, {pred['y']:.0f})")
        print(f"      Size: {pred['width']:.0f}x{pred['height']:.0f}")
    
    # Visualize
    result.save("detection_result.jpg")
    print(f"\n💾 Visualization saved to: detection_result.jpg")
    
    return result


def test_from_numpy(frame):
    """Test detection on numpy array (for real-time use)"""
    print(f"\n📸 Testing on numpy array (shape: {frame.shape})")
    
    # Save to temp file and predict
    temp_path = "temp_frame.jpg"
    cv2.imwrite(temp_path, frame)
    result = model.predict(temp_path, confidence=40, overlap=30)
    
    print(f"✅ Detection complete!")
    print(f"   Found {len(result.predictions)} objects")
    
    for i, pred in enumerate(result.predictions):
        print(f"   {i+1}. {pred['class']} ({pred['confidence']:.2%})")
    
    return result


def test_bluestacks_detection(use_saved_bounds=True):
    """Test detection on BlueStacks window"""
    
    # Try to load saved bounds first
    bounds = None
    if use_saved_bounds:
        bounds = load_saved_bounds()
        if bounds:
            print("\n🔄 Using saved window bounds")
            response = input("Press Enter to use saved bounds, or type 'new' to set new bounds: ")
            if response.lower() == 'new':
                bounds = None
    
    # Get bounds if not loaded
    if bounds is None:
        bounds = find_bluestacks_window_macos()
        if bounds is None:
            bounds = get_bluestacks_bounds_interactive()
    
    if bounds is None:
        print("\n⚠️  Could not get window bounds!")
        return None
    
    # Capture window
    print("\n📸 Capturing BlueStacks window...")
    frame = capture_bluestacks_window(bounds)
    
    if frame is None:
        return None
    
    print(f"✅ Captured! Size: {frame.shape}")
    
    # Save the captured frame
    cv2.imwrite("bluestacks_capture.jpg", frame)
    print("💾 Raw capture saved to: bluestacks_capture.jpg")
    
    # Run detection
    result = test_from_numpy(frame)
    
    # Draw results
    visualized = draw_predictions(frame, result)
    cv2.imwrite("bluestacks_detected.jpg", visualized)
    print(f"\n💾 Detection result saved to: bluestacks_detected.jpg")
    
    return result


def draw_predictions(frame, result):
    """Draw bounding boxes on frame"""
    vis_frame = frame.copy()
    
    for pred in result.predictions:
        # Get bounding box
        x = int(pred['x'] - pred['width'] / 2)
        y = int(pred['y'] - pred['height'] / 2)
        w = int(pred['width'])
        h = int(pred['height'])
        
        # Draw box
        color = (0, 255, 0)
        cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw label
        label = f"{pred['class']} {pred['confidence']:.2f}"
        cv2.putText(vis_frame, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return vis_frame


# ============================================
# STEP 4: Run tests
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("BLUESTACKS CLASH ROYALE DETECTION TEST (macOS)")
    print("="*60)
    
    # Test with BlueStacks window
    print("\n⚠️  Make sure BlueStacks is open with Clash Royale running!")
    input("Press Enter to continue...")
    
    test_bluestacks_detection()
    
    print("\n" + "="*60)
    print("✅ Test complete!")
    print("="*60)
    print("\n📝 Files created:")
    print("   - bluestacks_capture.jpg (raw screenshot)")
    print("   - bluestacks_detected.jpg (with detections)")
    print("   - bluestacks_bounds.txt (saved bounds for next time)")
    print("="*60)