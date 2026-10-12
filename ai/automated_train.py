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
            
        self._debug_print("🎯 Match end screen detected via buttons!")
        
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
            self._debug_print("🏆 Visual VICTORY text detected")
        elif is_defeat:
            self._debug_print("💀 Visual DEFEAT text detected")
        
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
        
        print("\n" + "="*70)
        print("AUTOMATED TRAINING SYSTEM")
        print("="*70)
        print(f"Save directory: {self.save_dir}")
        print(f"Log directory: {self.log_dir}")
        print(f"Matches per checkpoint: {self.matches_per_checkpoint}")
        
    def _load_stats(self):
        """Load training statistics from disk"""
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    saved_stats = json.load(f)
                    self.stats.update(saved_stats)
                print(f"\n📊 Loaded existing stats: {self.stats['total_matches']} matches")
            except Exception as e:
                print(f"⚠️  Could not load stats: {e}")
    
    def _save_stats(self):
        """Save training statistics to disk"""
        try:
            with open(self.stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2)
        except Exception as e:
            print(f"⚠️  Could not save stats: {e}")
    
    def initialize_model(self):
        """Initialize or load the RL model"""
        print("\n🤖 Initializing model...")
        
        # Create environment
        self.env = ClashRoyaleEnv(
            device=config.ADB_DEVICE,
            action_type='grid',
            include_pixels=False,
            reward_shaping=True,
            render_mode='human'
        )
        
        # Restart ADB to prevent scrcpy zombie crashes from previous runs
        print("🔌 Resetting ADB connection to prevent crashes...")
        import subprocess
        subprocess.run(["adb", "kill-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        subprocess.run(["adb", "start-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["adb", "connect", config.ADB_DEVICE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        
        # Initialize environment components (capture, controller, detector)
        print("🔧 Initializing capture and control systems...")
        self.env._init_components()
        
        # Load or create model
        if self.model_path and os.path.exists(self.model_path):
            print(f"📂 Loading model from: {self.model_path}")
            self.model = PPO.load(self.model_path, env=self.env)
        else:
            print("🆕 Creating new PPO model...")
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
                verbose=1,
                device='auto'
            )
        
        print("✅ Model ready")
    
    def play_again(self) -> bool:
        """
        Press "2" at match end screen to trigger "Play Again" button
        This goes directly to the next match without returning to home screen
        Returns True if successful
        """
        print("\n🔄 Starting next match (Play Again)...")
        
        if not self.env or not self.env.controller:
            print("❌ Environment not initialized")
            return False
        
        try:
            # Press "2" to trigger Play Again button
            print("  1. Tapping 'Play Again' (via ADB, works in background)...")
            self.env.controller.tap_ui('play_again')
            print("  ✓ Tapped 'Play Again'")
            
            # Wait for next match to load
            print("  2. Waiting for next match to load...")
            time.sleep(8)  # Wait for match loading
            
            print("✅ Next match should be starting")
            return True
            
        except Exception as e:
            print(f"❌ Error starting next match: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def start_first_match(self) -> bool:
        """
        Start the very first match from the home screen by tapping "Battle"
        Only used once at the beginning
        Returns True if successful
        """
        print("\n🎮 Starting first match from home screen...")
        
        if not self.env or not self.env.controller:
            print("❌ Environment not initialized")
            return False
        
        try:
            # Press '5' to start battle from home screen
            print("  1. Tapping 'Battle' (via ADB, works in background)...")
            self.env.controller.tap_ui('battle')
            print("  ✓ Tapped 'Battle'")
            
            # Wait for match to load
            print("  2. Waiting for match to load...")
            time.sleep(8)
            
            print("✅ First match should be starting")
            return True
            
        except Exception as e:
            print(f"❌ Error starting first match: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_single_match(self) -> dict:
        """
        Run a single match and return statistics
        Detects match end and automatically presses "2" to play again
        """
        print("\n" + "="*70)
        print(f"MATCH {self.stats['total_matches'] + 1}")
        print("="*70)
        
        # Wait for match to fully load
        print("⏳ Waiting for match to load completely...")
        time.sleep(3)
        
        # Reset environment (read initial state)
        print("📊 Reading initial game state...")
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
        consecutive_checks = 0  # Count consecutive match end detections
        
        while not done:
            # Get action from model
            action, _states = self.model.predict(obs, deterministic=False)
            
            # Execute action
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Render
            self.env.render()
            
            match_stats['steps'] += 1
            match_stats['reward'] += reward
            
            # Track damage from info
            own_health = info.get('own_tower_health', 300)
            enemy_health = info.get('enemy_tower_health', 300)
            
            # Calculate damage (assuming 300% total = full health)
            enemy_damage = 300 - enemy_health
            own_damage = 300 - own_health
            
            # Update max damage ONLY if the tower health readings are valid (i.e. not obscured by end screen)
            if info.get('tower_healths_valid', True):
                match_stats['max_enemy_damage'] = max(match_stats['max_enemy_damage'], enemy_damage)
                match_stats['max_own_damage'] = max(match_stats['max_own_damage'], own_damage)
            
            # Check for match end every 5 steps after step 100
            if match_stats['steps'] > 100 and match_stats['steps'] % 5 == 0 and not match_end_detected:
                
                frame = self.env.capture.capture_frame()
                match_ended, is_victory, is_defeat = self.match_detector.detect_match_end_screen(frame)
                
                if match_ended:
                    consecutive_checks += 1
                    
                    if consecutive_checks >= 2:
                        match_end_detected = True
                        
                        if is_victory:
                            print("\n🏆 VICTORY DETECTED (Visual text)!")
                            match_stats['outcome'] = 'victory'
                        elif is_defeat:
                            print("\n💀 DEFEAT DETECTED (Visual text)!")
                            match_stats['outcome'] = 'defeat'
                        else:
                            # Fallback to damage calculation if visual detection was inconclusive
                            if match_stats['max_enemy_damage'] > match_stats['max_own_damage']:
                                print("\n🏆 VICTORY DETECTED (Dealt more damage)!")
                                match_stats['outcome'] = 'victory'
                            elif match_stats['max_own_damage'] > match_stats['max_enemy_damage']:
                                print("\n💀 DEFEAT DETECTED (Took more damage)!")
                                match_stats['outcome'] = 'defeat'
                            else:
                                print("\n⚖️ DRAW DETECTED (Equal damage)!")
                                match_stats['outcome'] = 'draw'
                            
                        # Press "2" to play again
                        print("\n🎬 Tapping 'Play Again'...")
                        self.env.controller.tap_ui('play_again')
                        print("✅ Tapped 'Play Again'")
                        
                        # Give a moment for the button press to register
                        time.sleep(2)
                        done = True
                else:
                    consecutive_checks = 0
            
            # Safety: max 3000 steps per match (~7-8 minutes)
            if match_stats['steps'] >= 3000:
                print("\n⏰ Match timeout - forcing end")
                match_stats['outcome'] = 'timeout'
                
                # Still try to press "2" to continue
                print("\n🎬 Tapping 'Play Again' to continue...")
                self.env.controller.tap_ui('play_again')
                time.sleep(2)
                done = True
        
        # Match ended
        print(f"\n📊 Match ended after {match_stats['steps']} steps")
        print(f"   Outcome: {match_stats['outcome']}")
        print(f"   Reward: {match_stats['reward']:.2f}")
        print(f"   Enemy damage: {match_stats['max_enemy_damage']:.0f}/300")
        print(f"   Own damage: {match_stats['max_own_damage']:.0f}/300")
        
        return match_stats
    
    def train(self, num_matches=100):
        """
        Main training loop - runs multiple matches automatically
        """
        print("\n" + "="*70)
        print("🚀 STARTING AUTOMATED TRAINING")
        print("="*70)
        print(f"Target matches: {num_matches}")
        print(f"Current stats: {self.stats['wins']}W / {self.stats['losses']}L")
        print("\nPress Ctrl+C to stop gracefully")
        print("="*70)
        
        # Initialize model
        self.initialize_model()
        
        # Start first match
        print("\n" + "="*70)
        print("STARTING FIRST MATCH")
        print("="*70)
        print("Make sure you're at the Clash Royale home screen!")
        print("After each match the bot taps 'Play Again' automatically.")
        input("Press Enter when ready to start first match...")
        
        print("\n⏳ Waiting 5 seconds for you to switch to BlueStacks...")
        for i in range(5, 0, -1):
            print(f"   {i}...")
            time.sleep(1)
        
        print("\n🎮 Starting first match...")
        success = self.start_first_match()
        if not success:
            print("❌ Failed to start first match. Please:")
            print("  1. Ensure you're at the home screen")
            print("  2. Check UI_BUTTONS['battle'] in config.py matches the Battle button")
            print("  3. Ensure BlueStacks has focus")
            return
        
        print("✅ First match started! Beginning training...\n")
        
        try:
            for match_num in range(num_matches):
                # Run match (this will automatically press "2" at the end)
                match_stats = self.run_single_match()
                
                # Update statistics
                self.stats['total_matches'] += 1
                self.stats['total_steps'] += match_stats['steps']
                self.stats['total_reward'] += match_stats['reward']
                
                if match_stats['outcome'] == 'victory':
                    self.stats['wins'] += 1
                elif match_stats['outcome'] == 'defeat':
                    self.stats['losses'] += 1
                
                # Record match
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
                
                # Save stats
                self._save_stats()
                
                # Print progress
                win_rate = (self.stats['wins'] / self.stats['total_matches'] 
                           if self.stats['total_matches'] > 0 else 0)
                
                print("\n" + "="*70)
                print("TRAINING PROGRESS")
                print("="*70)
                print(f"Matches: {self.stats['total_matches']}/{num_matches}")
                print(f"Win rate: {win_rate:.1%} ({self.stats['wins']}W / {self.stats['losses']}L)")
                print(f"Total steps: {self.stats['total_steps']:,}")
                print(f"Avg reward: {self.stats['total_reward'] / self.stats['total_matches']:.2f}")
                print("="*70)
                
                # Save checkpoint periodically
                if self.stats['total_matches'] % self.matches_per_checkpoint == 0:
                    checkpoint_path = self.save_dir / f"checkpoint_{self.stats['total_matches']}.zip"
                    print(f"\n💾 Saving checkpoint: {checkpoint_path}")
                    self.model.save(str(checkpoint_path))
                
                # No need to call play_again() here - it's already done in run_single_match()
                # Just print a message that the next match is loading
                if match_num < num_matches - 1:
                    print("\n⏳ Next match is loading...")
                    time.sleep(3)  # Brief pause between matches
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Training interrupted by user")
        
        finally:
            # Save final model
            final_path = self.save_dir / f"final_{self.stats['total_matches']}.zip"
            print(f"\n💾 Saving final model: {final_path}")
            self.model.save(str(final_path))
            
            # Save stats
            self._save_stats()
            
            # Cleanup
            if self.env:
                self.env.close()
            
            # Print final summary
            self._print_summary()
    
    def _print_summary(self):
        """Print training summary"""
        print("\n" + "="*70)
        print("TRAINING SUMMARY")
        print("="*70)
        print(f"Total matches: {self.stats['total_matches']}")
        print(f"Wins: {self.stats['wins']}")
        print(f"Losses: {self.stats['losses']}")
        
        if self.stats['total_matches'] > 0:
            win_rate = self.stats['wins'] / self.stats['total_matches']
            avg_reward = self.stats['total_reward'] / self.stats['total_matches']
            
            print(f"Win rate: {win_rate:.1%}")
            print(f"Average reward: {avg_reward:.2f}")
            print(f"Total steps: {self.stats['total_steps']:,}")
        
        print(f"\nModels saved to: {self.save_dir}")
        print(f"Logs saved to: {self.log_dir}")
        print("="*70)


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