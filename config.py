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

# Scrcpy Advanced Options
SCRCPY_BUFFER_SIZE = 10**8  # 100MB buffer
SCRCPY_DISPLAY_BUFFER = 0  # No display buffer (we're reading from stdout)
SCRCPY_ENCODER_NAME = None  # Use default encoder (or specify like 'OMX.qcom.video.encoder.avc')