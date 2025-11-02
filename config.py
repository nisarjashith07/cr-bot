"""
Configuration file for Clash Royale Bot - Scrcpy Version
"""

# ADB Configuration
ADB_DEVICE = "127.0.0.1:5555"  # BlueStacks default ADB port

# Screen Configuration
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

# Scrcpy Capture Configuration
SCRCPY_MAX_SIZE = 1280  # Max dimension (maintains aspect ratio)
SCRCPY_BIT_RATE = 8000000  # 8 Mbps
SCRCPY_MAX_FPS = 60
SCRCPY_CODEC = 'h264'  # h264 or h265

# Capture Settings
TARGET_FPS = 30  # AI decision frequency
CAPTURE_FPS = 60  # Screen capture frequency
FRAME_SKIP = 2    # Process every Nth frame (60 FPS / 2 = 30 decisions/sec)

# AI Processing
AI_INPUT_SIZE = (256, 256)  # Resize frames to this for AI
USE_GPU = True  # Use M4 GPU acceleration

# Game State Detection Regions (normalized 0-1)
# These are approximate - calibrate using test_detector.py --mode calibrate
ELIXIR_REGION = (0.88, 0.90, 0.98, 0.98)  # Much smaller, focused on the number

# Cards are at the bottom, evenly spaced
CARD_REGIONS = [
    (0.12, 0.88, 0.24, 0.98),  # Card 1 (leftmost)
    (0.29, 0.88, 0.41, 0.98),  # Card 2
    (0.46, 0.88, 0.58, 0.98),  # Card 3
    (0.63, 0.88, 0.75, 0.98),  # Card 4 (rightmost)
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

# Scrcpy Advanced Options
SCRCPY_BUFFER_SIZE = 10**8  # 100MB buffer
SCRCPY_DISPLAY_BUFFER = 0  # No display buffer (we're reading from stdout)
SCRCPY_ENCODER_NAME = None  # Use default encoder (or specify like 'OMX.qcom.video.encoder.avc')