"""
Configuration file for Clash Royale Bot
"""

# ADB Configuration
ADB_DEVICE = "127.0.0.1:5555"

# Screen Configuration
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

# MSS Capture Configuration (adjust these to match your scrcpy window)
MSS_MONITOR = {
    "top": 100,      # Y position of scrcpy window
    "left": 100,     # X position of scrcpy window  
    "width": 1280,   # Width of capture area
    "height": 720    # Height of capture area
}

# Capture Settings
TARGET_FPS = 30  # AI decision frequency
CAPTURE_FPS = 60  # Screen capture frequency
FRAME_SKIP = 2    # Process every Nth frame (60 FPS / 2 = 30 decisions/sec)

# AI Processing
AI_INPUT_SIZE = (256, 256)  # Resize frames to this for AI
USE_GPU = True  # Use M4 GPU acceleration

# Game State Detection Regions (normalized 0-1)
# These are approximate - you'll need to calibrate
ELIXIR_REGION = (0.85, 0.85, 0.95, 0.95)  # Bottom right
CARD_REGIONS = [
    (0.15, 0.85, 0.25, 0.95),  # Card 1
    (0.30, 0.85, 0.40, 0.95),  # Card 2
    (0.45, 0.85, 0.55, 0.95),  # Card 3
    (0.60, 0.85, 0.70, 0.95),  # Card 4
]
ARENA_REGION = (0.0, 0.1, 1.0, 0.8)  # Main gameplay area

# Arena Grid (for discrete action space)
GRID_ROWS = 8
GRID_COLS = 4

# RL Training Settings
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
N_STEPS = 2048
TOTAL_TIMESTEPS = 1_000_000

# Reward Weights
REWARD_TOWER_DAMAGE = 10.0
REWARD_WIN = 1000.0
REWARD_LOSS = -1000.0
REWARD_ELIXIR_EFFICIENCY = 1.0

# Logging
LOG_DIR = "logs"
MODEL_SAVE_DIR = "models"
TENSORBOARD_LOG = "tensorboard_logs"

# Debug
DEBUG_MODE = True
SHOW_CAPTURE = False  # Display captured frames
SHOW_FPS = True