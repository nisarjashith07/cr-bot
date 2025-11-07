"""
Configuration file for Clash Royale Bot - Optimized Version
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
SCRCPY_CODEC = 'h264'

# Capture Settings - OPTIMIZED FOR SPEED
TARGET_FPS = 30  # AI decision frequency (lowered from 30 for stability)
CAPTURE_FPS = 30  # Screen capture frequency (lowered from 60 to reduce load)
FRAME_SKIP = 1    # Process every frame (was 2)

# AI Processing
AI_INPUT_SIZE = (256, 256)  # Resize frames to this for AI
USE_GPU = True  # Use M4 GPU acceleration

# Game State Detection Regions (normalized 0-1)
# UPDATE THESE WITH YOUR CALIBRATED VALUES!
ELIXIR_REGION = (0.247, 0.946, 0.337, 0.985)

CARD_REGIONS = [
    (0.222, 0.820, 0.392, 0.948),  # Card 1
    (0.417, 0.820, 0.580, 0.948),  # Card 2
    (0.603, 0.820, 0.766, 0.948),  # Card 3
    (0.790, 0.820, 0.955, 0.948),  # Card 4
]

ARENA_REGION = (0.000, 0.100, 1.000, 0.806)

# Arena Boundaries in Pixels (calculated from ARENA_REGION)
ARENA_LEFT = int(ARENA_REGION[0] * SCREEN_WIDTH)    # 0
ARENA_TOP = int(ARENA_REGION[1] * SCREEN_HEIGHT)    # 72
ARENA_RIGHT = int(ARENA_REGION[2] * SCREEN_WIDTH)   # 1280
ARENA_BOTTOM = int(ARENA_REGION[3] * SCREEN_HEIGHT) # 580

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
SCRCPY_DISPLAY_BUFFER = 0  # No display buffer
SCRCPY_ENCODER_NAME = None  # Use default encoder

TOWER_HEALTH_REGIONS = {
    'my_left_tower': (0.190, 0.630, 0.280, 0.655), # ✓
    'my_right_tower': (0.720, 0.630, 0.795, 0.655), # ✓
    'my_king_tower': (0.460, 0.765, 0.555, 0.785), # ✓
    'enemy_left_tower': (0.190, 0.160, 0.285, 0.185), # ✓
    'enemy_right_tower': (0.725, 0.160, 0.805, 0.185), # ✓
    'enemy_king_tower': (0.475, 0.050, 0.555, 0.075), # ✓
}
