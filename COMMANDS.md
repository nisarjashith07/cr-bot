# Clash Royale Bot Commands

Here is a quick reference for all the important commands to run the bot, test the vision systems, or retrain the models. 

> **Important**: Always run these commands from the root directory (`clash-royale-bot`).

## 1. Setting up the Virtual Environment (venv)
Whenever you open a new terminal or restart your computer, you must activate the virtual environment and ensure your dependencies (like CUDA PyTorch) are installed.

```powershell
# 1. Activate the virtual environment
venv312\Scripts\activate

# 2. Install/Update requirements
pip install -r requirements.txt

# 3. Ensure you have the CUDA (GPU) version of PyTorch for your RTX 4050
# Note: You only need to run this once!
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 2. Running the AI (Training / Demo)
This is the main command to start the Reinforcement Learning loop. The AI will play matches automatically, tapping "Play Again" and learning from its wins and losses.

```powershell
venv312\Scripts\python.exe ai/automated_train.py
```

## 3. Retraining the YOLO Troop Vision Model
If you ever want to teach the AI to recognize new troops, simply add clean PNG sprites of those troops into the corresponding folders inside `sprite_library/`, and then run these two commands:

```powershell
# 1. Automatically generate thousands of synthetic images using your sprites
# (This creates perfectly annotated YOLO training data without manual labeling)
venv312\Scripts\python.exe generate_synthetic_dataset.py --sprites sprite_library --output yolo_synthetic_dataset --num_images 4000

# 2. Train the YOLO model on your RTX 4050
# (This will train for 50 epochs and save the best weights to runs/detect/train/weights/best.pt)
venv312\Scripts\python.exe train_yolo.py --data yolo_synthetic_dataset/data.yaml --epochs 50 --yes
```
*After training, copy `runs/detect/train.../weights/best.pt` to `vision/troops_yolov8_v2.pt`!*

## 4. Testing the Vision Systems
If you want to debug what the bot is currently "seeing" on your screen, use these testing scripts. Ensure BlueStacks is running and visible!

```powershell
# Test the complete vision pipeline (troops, tower health, elixir, cards)
venv312\Scripts\python.exe test_detector.py

# Test ONLY the monotonic tower health reading system
venv312\Scripts\python.exe test_tower_detection.py
```

## 5. Main Game Loop (Non-Training)
If you just want the bot to play using a pre-trained model (without updating its neural network or training):

```powershell
venv312\Scripts\python.exe main.py
```
