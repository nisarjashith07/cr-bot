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
TARGET_FPS = 15  # AI decision frequency
CAPTURE_FPS = 15  # Screen capture frequency
FRAME_SKIP = 2    # Process every 2nd frame

# AI Processing
AI_INPUT_SIZE = (256, 256)  # Resize frames to this for AI
USE_GPU = True  # Use GPU acceleration

# YOLO Troop Vision Model
# To use a custom or Roboflow YOLOv8 / YOLO11 model:
# 1. Download PyTorch weights (.pt) from Roboflow or training output
# 2. Place the file inside vision/ (e.g. vision/troops_yolo11_best.pt)
# 3. Set the filename in YOLO_MODEL_PATH below
YOLO_MODEL_PATH = "vision/troops_yolov8_best.pt"
YOLO_CONFIDENCE = 0.65  # Confidence threshold (0.0 to 1.0)

# Game State Detection Regions (normalized 0-1)
# UPDATE THESE WITH YOUR CALIBRATED VALUES!
ELIXIR_REGION = (0.247, 0.946, 0.337, 0.985)  # Droplet icon region
ELIXIR_BAR_REGION = (0.268, 0.960, 0.960, 0.986)  # 10-pip horizontal elixir bar track
CARD_REGIONS = [
    (0.222, 0.820, 0.392, 0.948),  # Card 1
    (0.417, 0.820, 0.580, 0.948),  # Card 2
    (0.603, 0.820, 0.766, 0.948),  # Card 3
    (0.790, 0.820, 0.955, 0.948),  # Card 4
]

# Updated Arena Region from calibration
ARENA_REGION = (0.04, 0.13, 0.96, 0.76)

# Arena Boundaries in Pixels (calculated from ARENA_REGION)
ARENA_LEFT = int(ARENA_REGION[0] * SCREEN_WIDTH)    # 51
ARENA_TOP = int(ARENA_REGION[1] * SCREEN_HEIGHT)    # 94
ARENA_RIGHT = int(ARENA_REGION[2] * SCREEN_WIDTH)   # 1229
ARENA_BOTTOM = int(ARENA_REGION[3] * SCREEN_HEIGHT) # 547

# Updated Arena Grid from calibration
GRID_COLS = 66
GRID_ROWS = 107
GRID_SQUARE_WIDTH = 0.015151515151515152
GRID_SQUARE_HEIGHT = 0.00588785046728972

# RL Training Settings
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
N_STEPS = 2048
TOTAL_TIMESTEPS = 1_000_000

# Tactical Macro & Elixir Pacing
MIN_ATTACK_ELIXIR = 8        # Minimum elixir required before starting an offensive push (saves elixir)
MIN_DEFENSE_ELIXIR = 3       # Emergency elixir threshold reserved for incoming threats
CARD_COOLDOWN_SECONDS = 1.5  # Minimum seconds between card deployments to prevent spamming
STEP_DELAY_SECONDS = 0.15    # Human-like pacing interval per decision cycle (~6-7 decisions/sec)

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

# UI buttons (normalized 0-1 centres), tapped via ADB so the bot works with
# the emulator window in the BACKGROUND. These replace the old BlueStacks
# keyboard shortcuts, which only worked when the window had host focus.
#
# 'play_again' / 'ok' were read off a real match-end screen (1440x2560).
# 'battle' still needs calibrating from a home-screen frame:
#     python3 vision/vision_debug.py --device <device>   (press 's' to save)
UI_BUTTONS = {
    'play_again': (0.347, 0.908),
    'ok':         (0.653, 0.908),
    'battle':     (0.504, 0.758),   # measured on the home screen
}

# Tower HEALTH BAR regions (normalized 0-1), used by vision/tower_health.py.
#
# These are NOT crops of the HP number - they span each health bar's full
# 0% -> 100% horizontal extent, so "rightmost coloured column / width" gives
# the health percentage directly. Calibrated 2026-07-23 by auto-detecting the
# coloured bars on live 1440x2560 frames; see vision/tower_health.py.
#
# Re-calibrate with:  python3 vision/vision_debug.py --device <device>
TOWER_HEALTH_REGIONS = {
    # Each region spans the bar TRACK exactly: left edge = 0% (just after the
    # level badge), right edge = 100%. Measured off full-health bars so fill %
    # is accurate across the whole range, not just when full.
    'my_left_tower':     (0.200, 0.614, 0.312, 0.634),
    'my_right_tower':    (0.722, 0.614, 0.836, 0.634),
    'my_king_tower':     (0.446, 0.750, 0.600, 0.784),
    'enemy_left_tower':  (0.198, 0.134, 0.313, 0.159),
    'enemy_right_tower': (0.722, 0.134, 0.837, 0.159),
    # Search band for the enemy king bar. Measured 2026-07-24 off an activated
    # king: the bar sits at y[0.031-0.041], x[0.445-0.589] - much higher than a
    # naive mirror of your king would suggest (CR's angled camera foreshortens
    # the top). The band gives margin above/below; tower_health.py scans it to
    # LOCATE the bar whenever the king is activated.
    'enemy_king_tower':  (0.446, 0.022, 0.600, 0.060),
}