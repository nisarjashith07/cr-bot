"""
Automated Training System for Clash Royale RL Agent
Handles:
- Match outcome detection (win/loss)
- Automatic navigation back to battle by TAPPING "Play Again" via ADB
- Continuous training across multiple matches
- Statistics tracking and logging

KEY FEATURES:
- Uses environment.py (compatible with merged FastDetector)
- Detects victory/defeat from game_state and visual cues
- Taps the "Play Again" button at match end (ADB tap, no host focus needed)
- No need to return to home screen - goes directly to next match
- Tracks tower damage and match outcomes
- Saves checkpoints every N matches
"""

import os
import sys
import time
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from stable_baselines3 import PPO
# Import the compatible environment
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ai'))
from environment import ClashRoyaleEnv
from utils.logger import game_logger
import config


class MatchStateDetector:
    """
    Detects match outcomes and UI states
    """
    
    def __init__(self, debug_mode=False):
        self.debug_mode = debug_mode
        
        # WINNER text is CYAN (very bright blue-green)
        self.winner_color_range = {
            'lower': np.array([85, 80, 120]),
            'upper': np.array([105, 255, 255])
        }
        
        # Battle button - Orange/Yellow
        self.battle_button_color_range = {
            'lower': np.array([10, 100, 100]),
            'upper': np.array([35, 255, 255])
        }
        
        # Blue platform (winner's platform at bottom)
        self.blue_platform_range = {
            'lower': np.array([95, 50, 80]),
            'upper': np.array([115, 255, 255])
        }
        
        # Pink/Magenta platform (loser's platform at top)
        self.pink_platform_range = {
            'lower': np.array([140, 50, 80]),
            'upper': np.array([170, 255, 255])
        }
        
        # White text (backup detection)
        self.white_text_range = {
            'lower': np.array([0, 0, 180]),
            'upper': np.array([180, 40, 255])
        }
    
    def _debug_print(self, message):
        """Print debug message if debug mode enabled"""
        if self.debug_mode:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] {message}")
    
    def detect_match_end_screen(self, frame: np.ndarray) -> tuple:
        """
        Detect if match has ended and determine outcome using robust end screen buttons
        Returns: (is_match_ended, is_victory, is_defeat)
        """
        if frame.size == 0:
            return False, False, False
        
        h, w = frame.shape[:2]
        
        # 1. Check for Yellow "Play Again" button at x=0.35, y=0.9
        play_again_region = frame[int(h*0.87):int(h*0.93), int(w*0.25):int(w*0.45)]
        hsv_play = cv2.cvtColor(play_again_region, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv_play, np.array([15, 150, 150]), np.array([35, 255, 255]))
        yellow_ratio = cv2.countNonZero(yellow_mask) / yellow_mask.size if yellow_mask.size > 0 else 0
        
        # 2. Check for Blue "OK" button at x=0.65, y=0.9
        ok_region = frame[int(h*0.87):int(h*0.93), int(w*0.55):int(w*0.75)]
        hsv_ok = cv2.cvtColor(ok_region, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv_ok, np.array([100, 150, 150]), np.array([120, 255, 255]))
        blue_ratio = cv2.countNonZero(blue_mask) / blue_mask.size if blue_mask.size > 0 else 0
        
        # Match ends ONLY if we see BOTH solid color buttons (which never happens during a game)
        match_ended = yellow_ratio > 0.4 and blue_ratio > 0.4
        
        if not match_ended:
            return False, False, False
            
        self._debug_print("[INFO] Match end screen detected via buttons")
        
        # 3. Now that we are DEFINITELY on the end screen, we can safely check 
        # the text color without worrying about clan banners.
        text_region = frame[int(h*0.3):int(h*0.5), int(w*0.2):int(w*0.8)]
        hsv_text = cv2.cvtColor(text_region, cv2.COLOR_BGR2HSV)
        
        # Check for CYAN (Victory)
        cyan_mask = cv2.inRange(hsv_text, np.array([85, 80, 120]), np.array([105, 255, 255]))
        cyan_ratio = cv2.countNonZero(cyan_mask) / cyan_mask.size if cyan_mask.size > 0 else 0
        
        # Check for RED (Defeat)
        red_mask1 = cv2.inRange(hsv_text, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv_text, np.array([160, 100, 100]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        red_ratio = cv2.countNonZero(red_mask) / red_mask.size if red_mask.size > 0 else 0
        
        is_victory = cyan_ratio > 0.05
        is_defeat = red_ratio > 0.05
        
        if is_victory:
            self._debug_print("[OUTCOME] Visual VICTORY text detected")
        elif is_defeat:
            self._debug_print("[OUTCOME] Visual DEFEAT text detected")
        
        return True, is_victory, is_defeat


class AutomatedTrainer:
    """
    Manages automated training across multiple matches
    """
    
    def __init__(
        self,
        model_path=None,
        save_dir='models/automated',
        log_dir='logs/automated',
        matches_per_checkpoint=5
    ):
        self.model_path = model_path
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.matches_per_checkpoint = matches_per_checkpoint
        
        # Create directories
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistics
        self.stats = {
            'total_matches': 0,
            'wins': 0,
            'losses': 0,
            'total_steps': 0,
            'total_reward': 0,
            'match_history': []
        }
        
        # Load existing stats if available
        self.stats_file = self.log_dir / 'training_stats.json'
        self._load_stats()
        
        # Initialize components
        self.env = None
        self.model = None
        self.match_detector = MatchStateDetector(debug_mode=True)
        
        game_logger.log(f"Automated training initialized (Save dir: {self.save_dir}, Log dir: {self.log_dir})")
        
    def _load_stats(self):
        """Load training statistics from disk"""
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    saved_stats = json.load(f)
                    self.stats.update(saved_stats)
                game_logger.log(f"Loaded existing statistics: {self.stats['total_matches']} matches recorded")
            except Exception as e:
                game_logger.log(f"Could not load existing statistics: {e}", level="WARNING")
    
    def _save_stats(self):
        """Save training statistics to disk"""
        try:
            with open(self.stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2)
        except Exception as e:
            game_logger.log(f"Could not save statistics: {e}", level="WARNING")
    
    def initialize_model(self):
        """Initialize or load the RL model"""
        game_logger.log("Initializing RL policy and environment...")
        
        # Create environment
        self.env = ClashRoyaleEnv(
            device=config.ADB_DEVICE,
            action_type='grid',
            include_pixels=False,
            reward_shaping=True,
            render_mode='human'
        )
        
        # Restart ADB to prevent scrcpy zombie crashes from previous runs
        game_logger.log("Resetting ADB connection...", level="INFO")
        import subprocess
        subprocess.run(["adb", "kill-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        subprocess.run(["adb", "start-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["adb", "connect", config.ADB_DEVICE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        
        # Initialize environment components (capture, controller, detector)
        game_logger.log("Initializing capture and control systems...", level="INFO")
        self.env._init_components()
        
        # Load or create model
        if self.model_path and os.path.exists(self.model_path):
            game_logger.log(f"Loading pretrained model from: {self.model_path}")
            self.model = PPO.load(self.model_path, env=self.env)
        else:
            game_logger.log("Creating new PPO MultiInputPolicy model...")
            policy_kwargs = dict(
                net_arch=dict(pi=[256, 256], vf=[256, 256])
            )
            
            self.model = PPO(
                policy='MultiInputPolicy',
                env=self.env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                verbose=0,
                device='auto'
            )
        
        game_logger.log("Model initialization complete")
    
    def play_again(self) -> bool:
        """
        Trigger 'Play Again' button via ADB
        """
        game_logger.log("Initiating next match transition via Play Again...")
        
        if not self.env or not self.env.controller:
            game_logger.log("Environment not initialized", level="ERROR")
            return False
        
        try:
            game_logger.log("[ACTION] Tapping UI: 'Play Again'")
            self.env.controller.tap_ui('play_again')
            time.sleep(8)
            game_logger.log("Next match loading...")
            return True
            
        except Exception as e:
            game_logger.log(f"Error starting next match: {e}", level="ERROR")
            import traceback
            traceback.print_exc()
            return False
    
    def start_first_match(self) -> bool:
        """
        Start the very first match from the home screen by tapping 'Battle'
        """
        game_logger.log("Starting initial match from home screen...")
        
        if not self.env or not self.env.controller:
            game_logger.log("Environment not initialized", level="ERROR")
            return False
        
        try:
            game_logger.log("[ACTION] Tapping UI: 'Battle'")
            self.env.controller.tap_ui('battle')
            time.sleep(8)
            game_logger.log("Initial match loading...")
            return True
            
        except Exception as e:
            game_logger.log(f"Error starting initial match: {e}", level="ERROR")
            import traceback
            traceback.print_exc()
            return False
    
    def run_single_match(self) -> dict:
        """
        Run a single match and return statistics
        Detects match end and automatically triggers 'Play Again'
        """
        current_match_idx = self.stats['total_matches'] + 1
        game_logger.match_header(current_match_idx)
        
        # Wait for match to fully load
        game_logger.log("Waiting for arena to load completely...")
        time.sleep(3)
        
        # Reset environment (read initial state)
        obs, info = self.env.reset()
        
        match_stats = {
            'steps': 0,
            'reward': 0,
            'outcome': 'unknown',
            'max_enemy_damage': 0,
            'max_own_damage': 0
        }
        
        # Run match
        done = False
        match_end_detected = False
        consecutive_checks = 0
        
        while not done:
            # Get action from model
            action, _states = self.model.predict(obs, deterministic=False)
            
            # Execute action
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Render if human mode enabled
            self.env.render()
            
            match_stats['steps'] += 1
            match_stats['reward'] += reward
            
            own_health = info.get('own_tower_health', 300)
            enemy_health = info.get('enemy_tower_health', 300)
            
            enemy_damage = 300 - enemy_health
            own_damage = 300 - own_health
            
            if info.get('tower_healths_valid', True):
                match_stats['max_enemy_damage'] = max(match_stats['max_enemy_damage'], enemy_damage)
                match_stats['max_own_damage'] = max(match_stats['max_own_damage'], own_damage)
            
            # Periodic telemetry logging every 25 decisions
            if match_stats['steps'] % 25 == 0:
                game_logger.log(
                    f"[TELEMETRY Step {match_stats['steps']:04d}] Elixir: {info.get('elixir', 0)}/10 | "
                    f"Own Tower HP: {own_health / 3.0:.1f}% | Enemy Tower HP: {enemy_health / 3.0:.1f}% | "
                    f"Cumulative Reward: {match_stats['reward']:+.1f}"
                )
            
            # Check for match end every 5 steps after step 100
            if match_stats['steps'] > 100 and match_stats['steps'] % 5 == 0 and not match_end_detected:
                frame = self.env.capture.capture_frame()
                match_ended, is_victory, is_defeat = self.match_detector.detect_match_end_screen(frame)
                
                if match_ended:
                    consecutive_checks += 1
                    
                    if consecutive_checks >= 2:
                        match_end_detected = True
                        
                        if is_victory:
                            game_logger.log("[OUTCOME] VICTORY DETECTED (Visual Victory Banner)")
                            match_stats['outcome'] = 'victory'
                        elif is_defeat:
                            game_logger.log("[OUTCOME] DEFEAT DETECTED (Visual Defeat Banner)")
                            match_stats['outcome'] = 'defeat'
                        else:
                            if match_stats['max_enemy_damage'] > match_stats['max_own_damage']:
                                game_logger.log("[OUTCOME] VICTORY DETECTED (Higher Tower Damage Dealt)")
                                match_stats['outcome'] = 'victory'
                            elif match_stats['max_own_damage'] > match_stats['max_enemy_damage']:
                                game_logger.log("[OUTCOME] DEFEAT DETECTED (Higher Tower Damage Taken)")
                                match_stats['outcome'] = 'defeat'
                            else:
                                game_logger.log("[OUTCOME] DRAW DETECTED (Equal Tower Damage)")
                                match_stats['outcome'] = 'draw'
                            
                        game_logger.log("[ACTION] Tapping UI: 'Play Again'")
                        self.env.controller.tap_ui('play_again')
                        time.sleep(2)
                        done = True
                else:
                    consecutive_checks = 0
            
            # Safety: max 3000 steps per match (~7-8 minutes)
            if match_stats['steps'] >= 3000:
                game_logger.log("[TIMEOUT] Match timeout reached - ending match")
                match_stats['outcome'] = 'timeout'
                self.env.controller.tap_ui('play_again')
                time.sleep(2)
                done = True
        
        # Match ended - generate presentation summary
        cards_played = info.get('cards_played', 0)
        unique_cards = info.get('cards_used', [])
        game_logger.match_summary(
            match_num=current_match_idx,
            steps=match_stats['steps'],
            outcome=match_stats['outcome'],
            total_reward=match_stats['reward'],
            enemy_damage=match_stats['max_enemy_damage'],
            own_damage=match_stats['max_own_damage'],
            cards_played=cards_played,
            unique_cards=unique_cards
        )
        
        return match_stats
    
    def train(self, num_matches=100):
        """
        Main training loop - runs multiple matches automatically
        """
        game_logger.log(f"Starting automated training session (Target: {num_matches} matches)")
        
        # Initialize model
        self.initialize_model()
        
        print("\nMake sure you are at the Clash Royale home screen.")
        print("After each match the bot will automatically tap 'Play Again'.")
        input("Press Enter when ready to start initial match...")
        
        print("\nWaiting 5 seconds for emulator window...")
        for i in range(5, 0, -1):
            print(f"   {i}...")
            time.sleep(1)
        
        success = self.start_first_match()
        if not success:
            game_logger.log("Failed to start initial match", level="ERROR")
            return
        
        game_logger.log("Initial match launched - training loop running")
        
        try:
            for match_num in range(num_matches):
                match_stats = self.run_single_match()
                
                # Update statistics
                self.stats['total_matches'] += 1
                self.stats['total_steps'] += match_stats['steps']
                self.stats['total_reward'] += match_stats['reward']
                
                if match_stats['outcome'] == 'victory':
                    self.stats['wins'] += 1
                elif match_stats['outcome'] == 'defeat':
                    self.stats['losses'] += 1
                
                match_record = {
                    'match_num': self.stats['total_matches'],
                    'timestamp': datetime.now().isoformat(),
                    'outcome': match_stats['outcome'],
                    'steps': match_stats['steps'],
                    'reward': match_stats['reward'],
                    'enemy_damage': match_stats['max_enemy_damage'],
                    'own_damage': match_stats['max_own_damage']
                }
                self.stats['match_history'].append(match_record)
                self._save_stats()
                
                # Report training progress
                game_logger.training_progress(
                    current_match=self.stats['total_matches'],
                    total_matches=num_matches,
                    wins=self.stats['wins'],
                    losses=self.stats['losses'],
                    total_steps=self.stats['total_steps'],
                    avg_reward=self.stats['total_reward'] / self.stats['total_matches']
                )
                
                # Save checkpoint periodically
                if self.stats['total_matches'] % self.matches_per_checkpoint == 0:
                    checkpoint_path = self.save_dir / f"checkpoint_{self.stats['total_matches']}.zip"
                    game_logger.log(f"Saved model checkpoint: {checkpoint_path}")
                    self.model.save(str(checkpoint_path))
                
                if match_num < num_matches - 1:
                    time.sleep(3)
        
        except KeyboardInterrupt:
            game_logger.log("Training session interrupted by user", level="WARNING")
        
        finally:
            final_path = self.save_dir / f"final_{self.stats['total_matches']}.zip"
            game_logger.log(f"Saved final model: {final_path}")
            self.model.save(str(final_path))
            self._save_stats()
            
            if self.env:
                self.env.close()
            
            self._print_summary()
    
    def _print_summary(self):
        """Print final training summary"""
        win_rate = (self.stats['wins'] / self.stats['total_matches'] * 100.0) if self.stats['total_matches'] > 0 else 0.0
        avg_reward = (self.stats['total_reward'] / self.stats['total_matches']) if self.stats['total_matches'] > 0 else 0.0
        
        summary = (
            f"\n{'='*80}\n"
            f"FINAL SESSION SUMMARY\n"
            f"{'='*80}\n"
            f"Total Matches:      {self.stats['total_matches']}\n"
            f"Wins / Losses:      {self.stats['wins']} Wins / {self.stats['losses']} Losses\n"
            f"Win Rate:           {win_rate:.1f}%\n"
            f"Total Steps:        {self.stats['total_steps']:,}\n"
            f"Average Reward:     {avg_reward:.2f}\n"
            f"Model Checkpoints:  {self.save_dir}\n"
            f"Persistent Logs:    {self.log_dir}\n"
            f"{'='*80}\n"
        )
        print(summary)
        game_logger._write_file(summary)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Automated Clash Royale Training')
    parser.add_argument('--matches', type=int, default=100,
                       help='Number of matches to run (default: 100)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to existing model to continue training')
    parser.add_argument('--checkpoint-freq', type=int, default=5,
                       help='Save checkpoint every N matches (default: 5)')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = AutomatedTrainer(
        model_path=args.model,
        matches_per_checkpoint=args.checkpoint_freq
    )
    
    # Start training
    trainer.train(num_matches=args.matches)


if __name__ == "__main__":
    main()