# Autonomous Clash Royale AI Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)](https://ultralytics.com/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-RL-green.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-purple.svg)](https://stable-baselines3.readthedocs.io/)

An autonomous, vision-based Reinforcement Learning agent for **Clash Royale**, formulated as a **Partially Observable Markov Decision Process (POMDP)**. The agent perceives the screen in real-time through deep computer vision, evaluates spatial arena dynamics, and deploys cards via non-invasive background Android Debug Bridge (ADB) touch events.

---

## 📌 Features

* **Sub-30ms Real-Time Vision Pipeline**:
  * **Card Identification**: MobileNetV3 CNN (`card_classifier_best_v2.pth`) recognizing 96 cards in hand + readiness detection.
  * **Tower Health Tracking**: Color-fill HSV tracking with a **monotonic decay guard** (immune to OCR digit drops).
  * **Troop Localization**: YOLOv8 model (`troops_yolov8_best.pt`) detecting friendly and enemy troops with arena spatial filtering.
  * **Elixir Tracking**: Tesseract OCR with rolling median smoothing and digit CNN fallback.
* **Background Emulator Operation**:
  * Direct `adb shell input tap` injection with automatic resolution scaling (e.g. $1440 \times 2560$ portrait).
  * Operates completely in the background without needing emulator window focus or host key mappings.
* **Human-Aligned RL Environment (`ai/environment.py`)**:
  * **Observation Space**: Elixir, 4-card availability, card costs & one-hot IDs, 6-tower health percentages, and top 20 troop coordinates/teams.
  * **Action Space**: `MultiDiscrete([5, Rows, Cols])` — choose card 0–3 or wait, mapped across the arena grid.
  * **Tactical Reward Shaping**: Prioritizes tower damage differentials (+35 / -75), rewards troop counter-defense, and penalizes card spamming ($-4 \times \text{cost}$) and defenseless overcommitment ($\le 2$ elixir).
* **Fully Automated Match Loop (`ai/automated_train.py`)**:
  * Detects victory/defeat screens and automatically taps **"Play Again"** to chain training sessions uninterrupted.
* **Synthetic Training Generator (`generate_synthetic_dataset.py`)**:
  * Auto-generates thousands of labeled YOLO training samples by augmenting sprite crops onto arena backgrounds.

---

## 🧭 System Architecture

```
                      +---------------------------------------+
                      |    Android Emulator (BlueStacks 5)    |
                      +-------------------+-------------------+
                   H.264 Video Stream /   |   ADB Touch Events
                     Screen Capture       |  (Card Deployments & UI)
                                          v
+------------------------------------------------------------------------------------+
| 1. Capture Layer (capture/)                                                        |
|    - ScrcpyCapture: High-speed window grab via mss (~15-30+ FPS)                   |
|    - ADBScreenCapture: Direct ADB screenshot fallback                              |
+-----------------------------------------+------------------------------------------+
                                          v
+------------------------------------------------------------------------------------+
| 2. Perception & Vision Layer (vision/)                                             |
|    - FastDetector: Unified pipeline processing state in <30ms                      |
|    - MobileNetV3: In-hand card classifier & elixir readiness                       |
|    - BarTowerHealthDetector: Robust HSV health bar fill % + monotonic decay filter |
|    - YOLOv8: Friendly & enemy troop bounding boxes with spatial HUD filter         |
|    - Elixir Tracker: Digit OCR + CNN fallback                                      |
+-----------------------------------------+------------------------------------------+
                                          v
+------------------------------------------------------------------------------------+
| 3. Reinforcement Learning Environment (ai/environment.py)                          |
|    - Gymnasium MDP with MultiInputPolicy observation space                         |
|    - Tactical reward shaping (tower damage, troop kill multipliers, anti-spam)     |
|    - Automatic screenshot dataset collector (5 frames/match + JSON metadata)       |
+-----------------------------------------+------------------------------------------+
                                          v
+------------------------------------------------------------------------------------+
| 4. Policy Optimization & Automation (ai/automated_train.py)                        |
|    - Algorithm: Proximal Policy Optimization (PPO) via Stable-Baselines3           |
|    - Auto-Match Orchestrator: Match outcome detection + automatic "Play Again" tap |
|    - Background ADB execution: Zero window-focus requirements                      |
+------------------------------------------------------------------------------------+
```

---

## 🛠️ Prerequisites

1. **Operating System**: Windows 10/11 (or macOS / Linux).
2. **Android Emulator**: [BlueStacks 5](https://www.bluestacks.com/) (configured in Portrait mode with ADB enabled on port `127.0.0.1:5555`).
3. **Android Tools**: `adb` and `scrcpy` installed and available in your system `PATH`.
4. **Python**: Python 3.10 – 3.12 with PyTorch (CUDA recommended for GPU acceleration).

---

## 🚀 Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/<your-username>/clash-royale-bot.git
cd clash-royale-bot

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # On Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Install PyTorch with CUDA for NVIDIA GPUs
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Connect BlueStacks & Verify Setup

1. Launch BlueStacks 5 and open Clash Royale.
2. In BlueStacks settings: enable **Android Debug Bridge (ADB)**.
3. Verify ADB and capture:

```bash
# Connect to emulator
adb connect 127.0.0.1:5555

# Run quick connection & screen test
python main.py --mode test
```

### 3. Launch Autonomous RL Training

Trains the PPO policy continuously, playing matches, learning from tower damage/troop trades, and automatically clicking "Play Again" at match end:

```bash
python ai/automated_train.py
```

Checkpoints are saved in `models/automated/` and training statistics in `logs/automated/`.

### 4. Interactive Live Demo

Watch what the bot sees with live detection bounding boxes, health bars, and grid overlays:

```bash
python main.py --mode demo
```

*Controls during demo*:
* `q` - Quit
* `g` - Toggle arena grid overlay
* `i` - Show stream FPS & performance
* `s` - Save annotated screenshot
* `1` - `4` - Manually drop card 1–4 at center
* `SPACE` - Pause / Resume

---

## 🔬 Testing & Utility Tools

| Command | Description |
|---|---|
| `python test_detector.py` | Tests full vision pipeline (cards, health, troops, elixir) |
| `python test_tower_detection.py` | Tests the monotonic tower HP bar-fill reading system |
| `python calibrate_grid.py` | Interactive calibrator for arena coordinates & tile grid |
| `python region_finder.py` | Interactive visual calibrator for UI end-screen buttons |
| `python generate_synthetic_dataset.py --sprites sprite_library --output yolo_synthetic_dataset --num_images 4000` | Synthesizes thousands of labeled training images from sprites |
| `python train_yolo.py --data yolo_synthetic_dataset/data.yaml --epochs 50` | Retrains custom YOLO troop detection model locally |

---

## 📁 Repository Structure

```
clash-royale-bot/
├── ai/
│   ├── environment.py           # Gymnasium environment (state, action, reward shaping)
│   ├── automated_train.py       # Multi-match training loop & "Play Again" orchestrator
│   └── train.py                 # Core PPO training script & callbacks
├── capture/
│   ├── scrcpy_capture.py        # High-FPS screen grab using scrcpy & mss
│   ├── adb_screencap.py         # Direct ADB screenshot capture fallback
│   └── base_capture.py          # Abstract capture interface
├── control/
│   └── adb_controller.py        # Background touch injection via ADB
├── vision/
│   ├── fast_detector.py         # Unified CV engine (<30ms state extraction)
│   ├── tower_health.py          # Monotonic HSV health bar fill detector
│   ├── card_matcher.py          # Template-based card matcher fallback
│   ├── troops_yolov8_best.pt    # Pre-trained YOLOv8 troop model weights
│   └── hp_digits.pt             # Digit classifier model weights
├── sprite_library/              # Clean troop PNG sprites for dataset synthesis
├── config.py                    # Resolution, screen bounds, & hyperparameter settings
├── COMMANDS.md                  # Quick command reference
├── report.md                    # Project report & academic paper write-up
└── requirements.txt             # Python dependencies
```

---

## 📄 Documentation

For the complete technical paper and methodology, see [`report.md`](report.md).

---

## ⚖️ License & Disclaimer

This project is created for **academic and research purposes only** under the MIT License. Clash Royale is a registered trademark of Supercell. This project is not affiliated with, endorsed, or sponsored by Supercell.
