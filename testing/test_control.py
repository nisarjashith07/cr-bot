"""
Test ADB controller
Verify taps and swipes work correctly
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import time
from control.adb_controller import ADBController
import config


def test_basic_tap():
    """Test basic tap functionality"""
    print("\n" + "="*60)
    print("Testing Basic Tap")
    print("="*60)
    
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nTapping center of screen in 3 seconds...")
    print("Watch your BlueStacks window!")
    time.sleep(3)
    
    x = controller.screen_width // 2
    y = controller.screen_height // 2
    
    print(f"Tapping at ({x}, {y})")
    controller.tap(x, y)
    
    print("✅ Did you see the tap?")


def test_multiple_taps():
    """Test rapid taps"""
    print("\n" + "="*60)
    print("Testing Multiple Taps")
    print("="*60)
    
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nTapping 5 times in different positions...")
    time.sleep(2)
    
    positions = [
        (200, 200),
        (600, 300),
        (1000, 400),
        (400, 600),
        (800, 500)
    ]
    
    for i, (x, y) in enumerate(positions, 1):
        print(f"Tap {i}/5 at ({x}, {y})")
        controller.tap(x, y, delay=0.5)
    
    print("✅ Taps completed")


def test_swipe():
    """Test swipe functionality"""
    print("\n" + "="*60)
    print("Testing Swipe")
    print("="*60)
    
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nSwiping from bottom to top in 3 seconds...")
    time.sleep(3)
    
    x = controller.screen_width // 2
    y1 = int(controller.screen_height * 0.8)
    y2 = int(controller.screen_height * 0.2)
    
    print(f"Swiping from ({x}, {y1}) to ({x}, {y2})")
    controller.swipe(x, y1, x, y2, duration_ms=500)
    
    print("✅ Did you see the swipe?")


def test_card_placement():
    """Test card drag and placement"""
    print("\n" + "="*60)
    print("Testing Card Placement")
    print("="*60)
    print("\nMake sure you're in a Clash Royale match!")
    input("Press Enter when ready...")
    
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nPlacing cards at different grid positions...")
    print("This will place card from slot 0 at various positions")
    
    test_positions = [
        (4, 1, "Middle front"),
        (2, 0, "Top left"),
        (6, 3, "Bottom right"),
    ]
    
    for grid_row, grid_col, description in test_positions:
        print(f"\nPlacing at {description} (row={grid_row}, col={grid_col})")
        print("Watch for the card placement...")
        time.sleep(2)
        
        controller.place_card_at_grid(
            card_index=0,  # First card
            grid_row=grid_row,
            grid_col=grid_col,
            grid_rows=8,
            grid_cols=4
        )
        
        time.sleep(3)  # Wait between placements
    
    print("\n✅ Card placement test completed")


def test_grid_visualization():
    """Visualize the grid system"""
    print("\n" + "="*60)
    print("Grid Visualization Test")
    print("="*60)
    
    controller = ADBController(config.ADB_DEVICE)
    
    print("\nThis will tap all grid positions to show the grid layout")
    print("Watch BlueStacks to see the grid pattern")
    input("Press Enter to start...")
    
    grid_rows = 8
    grid_cols = 4
    
    print(f"\nTapping {grid_rows}x{grid_cols} = {grid_rows * grid_cols} positions...")
    
    for row in range(grid_rows):
        for col in range(grid_cols):
            # Calculate position
            arena_top = 0.1
            arena_bottom = 0.8
            arena_height = arena_bottom - arena_top
            
            cell_height = arena_height / grid_rows
            cell_width = 1.0 / grid_cols
            
            norm_x = (col + 0.5) * cell_width
            norm_y = arena_top + (row + 0.5) * cell_height
            
            controller.tap_normalized(norm_x, norm_y)
            print(f"Tapped grid ({row}, {col})")
            time.sleep(0.2)
    
    print("✅ Grid visualization completed")


def interactive_tap():
    """Interactive mode - tap where you click"""
    print("\n" + "="*60)
    print("Interactive Tap Mode")
    print("="*60)
    print("\nClick anywhere in the terminal and enter coordinates to tap")
    print("Format: x y (e.g., '640 360')")
    print("Type 'quit' to exit")
    
    controller = ADBController(config.ADB_DEVICE)
    
    while True:
        try:
            user_input = input("\nEnter coordinates (x y) or 'quit': ").strip()
            
            if user_input.lower() == 'quit':
                break
            
            x, y = map(int, user_input.split())
            print(f"Tapping at ({x}, {y})")
            controller.tap(x, y)
            
        except ValueError:
            print("Invalid input. Use format: x y (e.g., '640 360')")
        except KeyboardInterrupt:
            break
    
    print("\n✅ Interactive mode ended")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test ADB controller")
    parser.add_argument('--test', choices=['tap', 'multi', 'swipe', 'card', 'grid', 'interactive', 'all'],
                       default='all', help='Which test to run')
    
    args = parser.parse_args()
    
    tests = {
        'tap': test_basic_tap,
        'multi': test_multiple_taps,
        'swipe': test_swipe,
        'card': test_card_placement,
        'grid': test_grid_visualization,
        'interactive': interactive_tap
    }
    
    if args.test == 'all':
        for name, test_func in tests.items():
            if name != 'interactive':  # Skip interactive in 'all' mode
                test_func()
                time.sleep(2)
    else:
        tests[args.test]()