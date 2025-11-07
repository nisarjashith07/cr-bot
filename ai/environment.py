"""
Clash Royale Gym Environment - WITH TOWER HEALTH TRACKING
Uses the improved reward system with real tower health data
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
import time
from typing import Dict, Tuple, Optional
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from capture.scrcpy_capture import ScrcpyCapture
from control.adb_controller import ADBController
from vision.fast_detector import FastDetector
import config


class RewardCalculator:
    """
    Calculates rewards based on tower health changes
    Integrated with FastDetector's tower health tracking
    """
    
    def __init__(self):
        # Reward weights (tunable hyperparameters)
        self.REWARD_ENEMY_TOWER_DAMAGE = 15.0
        self.REWARD_OWN_TOWER_DAMAGE = -15.0
        self.REWARD_WIN = 1000.0
        self.REWARD_LOSS = -500.0
        self.REWARD_ELIXIR_ADVANTAGE = 0.5
        self.REWARD_CARD_PLACEMENT = 1.0
        self.REWARD_WASTED_ACTION = -5.0
        self.REWARD_ELIXIR_WASTE = -2.0
        self.REWARD_TIMEOUT = -100.0
        
        # State tracking
        self.last_tower_health = None
        self.last_elixir = 0
        self.elixir_leak_counter = 0
        self.cards_played = 0
        self.failed_placements = 0
    
    def calculate_reward(
        self,
        game_state: Dict,
        action_successful: bool,
        episode_steps: int,
        max_steps: int
    ) -> float:
        """
        Calculate reward based on game state changes
        
        Args:
            game_state: Current game state with tower_health dict
            action_successful: Whether the action succeeded
            episode_steps: Current step count
            max_steps: Maximum steps per episode
        
        Returns:
            Total reward for this step
        """
        reward = 0.0
        
        # ========================================
        # 1. TOWER DAMAGE REWARDS (Primary)
        # ========================================
        tower_health = game_state.get('tower_health', {})
        
        if self.last_tower_health and tower_health:
            # Enemy damage (GOOD!)
            enemy_damage = 0
            
            # King tower
            enemy_king_dmg = (
                self.last_tower_health.get('enemy_king', 100) - 
                tower_health.get('enemy_king', 100)
            )
            enemy_damage += enemy_king_dmg
            
            # Princess towers
            enemy_left_dmg = (
                self.last_tower_health.get('enemy_left', 100) -
                tower_health.get('enemy_left', 100)
            )
            enemy_right_dmg = (
                self.last_tower_health.get('enemy_right', 100) -
                tower_health.get('enemy_right', 100)
            )
            
            enemy_damage += enemy_left_dmg + enemy_right_dmg
            
            if enemy_damage > 0:
                reward += enemy_damage * self.REWARD_ENEMY_TOWER_DAMAGE
                print(f"💥 Enemy damage: {enemy_damage:.1f}% → Reward: {enemy_damage * self.REWARD_ENEMY_TOWER_DAMAGE:.1f}")
            
            # Own tower damage (BAD!)
            own_damage = 0
            
            own_king_dmg = (
                self.last_tower_health.get('own_king', 100) -
                tower_health.get('own_king', 100)
            )
            own_damage += own_king_dmg
            
            own_left_dmg = (
                self.last_tower_health.get('own_left', 100) -
                tower_health.get('own_left', 100)
            )
            own_right_dmg = (
                self.last_tower_health.get('own_right', 100) -
                tower_health.get('own_right', 100)
            )
            
            own_damage += own_left_dmg + own_right_dmg
            
            if own_damage > 0:
                reward += own_damage * self.REWARD_OWN_TOWER_DAMAGE
                print(f"🔴 Own damage: {own_damage:.1f}% → Penalty: {own_damage * self.REWARD_OWN_TOWER_DAMAGE:.1f}")
        
        # Update tower health tracker
        if tower_health:
            self.last_tower_health = {
                'own_king': tower_health.get('own_king', 100),
                'own_left': tower_health.get('own_left', 100),
                'own_right': tower_health.get('own_right', 100),
                'enemy_king': tower_health.get('enemy_king', 100),
                'enemy_left': tower_health.get('enemy_left', 100),
                'enemy_right': tower_health.get('enemy_right', 100)
            }
        
        # ========================================
        # 2. MATCH OUTCOME REWARDS
        # ========================================
        match_state = game_state.get('match_state', 'unknown')
        
        if match_state == 'victory':
            reward += self.REWARD_WIN
            print(f"🏆 VICTORY! Bonus: {self.REWARD_WIN}")
        elif match_state == 'defeat':
            reward += self.REWARD_LOSS
            print(f"💀 DEFEAT! Penalty: {self.REWARD_LOSS}")
        
        # Timeout penalty
        if episode_steps >= max_steps:
            reward += self.REWARD_TIMEOUT
            print(f"⏰ Timeout penalty: {self.REWARD_TIMEOUT}")
        
        # ========================================
        # 3. ACTION SUCCESS/FAILURE
        # ========================================
        if action_successful:
            reward += self.REWARD_CARD_PLACEMENT
            self.cards_played += 1
        else:
            reward += self.REWARD_WASTED_ACTION
            self.failed_placements += 1
        
        # ========================================
        # 4. ELIXIR MANAGEMENT
        # ========================================
        current_elixir = game_state.get('elixir', 0)
        
        # Penalize elixir leaking
        if current_elixir >= 10:
            self.elixir_leak_counter += 1
            if self.elixir_leak_counter > 3:
                reward += self.REWARD_ELIXIR_WASTE
        else:
            self.elixir_leak_counter = 0
        
        # Reward good elixir management (3-7 range)
        if 3 <= current_elixir <= 7:
            reward += self.REWARD_ELIXIR_ADVANTAGE
        
        self.last_elixir = current_elixir
        
        return reward
    
    def get_stats(self) -> Dict:
        """Get statistics about agent behavior"""
        total_actions = self.cards_played + self.failed_placements
        success_rate = (self.cards_played / total_actions) if total_actions > 0 else 0.0
        
        return {
            'cards_played': self.cards_played,
            'failed_placements': self.failed_placements,
            'success_rate': success_rate
        }
    
    def reset(self):
        """Reset for new episode"""
        self.last_tower_health = None
        self.last_elixir = 0
        self.elixir_leak_counter = 0
        self.cards_played = 0
        self.failed_placements = 0


class ClashRoyaleEnv(gym.Env):
    """
    Clash Royale Gym Environment with Tower Health Tracking
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        device=config.ADB_DEVICE,
        action_type='grid',
        include_pixels=False,
        frame_stack=1,
        reward_shaping=True,
        render_mode=None
    ):
        super().__init__()
        
        self.device = device
        self.action_type = action_type
        self.include_pixels = include_pixels
        self.frame_stack = frame_stack
        self.reward_shaping = reward_shaping
        self.render_mode = render_mode
        
        # Initialize components
        self.capture = None
        self.controller = None
        self.detector = None
        self.reward_calculator = RewardCalculator()
        
        # Game state
        self.current_state = None
        self.last_action_successful = False
        self.episode_steps = 0
        self.episode_reward = 0
        self.max_episode_steps = 1000
        
        # Define action space
        if action_type == 'grid':
            self.n_cards = 4
            self.action_space = spaces.MultiDiscrete([
                self.n_cards + 1,  # 0-3 cards, 4 = do nothing
                config.GRID_ROWS,
                config.GRID_COLS
            ])
        else:
            self.action_space = spaces.Box(
                low=np.array([0, 0, 0], dtype=np.float32),
                high=np.array([1, 1, 1], dtype=np.float32),
                dtype=np.float32
            )
        
        # Define observation space (add tower health)
        obs_dict = {
            'elixir': spaces.Discrete(11),
            'cards_available': spaces.MultiBinary(4),
            'own_tower_health': spaces.Box(low=0, high=100, shape=(3,), dtype=np.float32),
            'enemy_tower_health': spaces.Box(low=0, high=100, shape=(3,), dtype=np.float32),
        }
        
        if include_pixels:
            obs_dict['pixels'] = spaces.Box(
                low=0, high=255,
                shape=(84, 84, 3),
                dtype=np.uint8
            )
        
        self.observation_space = spaces.Dict(obs_dict)
        
        print(f"ClashRoyaleEnv initialized with Tower Health Tracking")
        print(f"  Action space: {self.action_space}")
        print(f"  Observation space: {self.observation_space}")
    
    def _init_components(self):
        """Initialize capture, controller, and detector"""
        if self.capture is None:
            print("Initializing game components...")
            
            self.capture = ScrcpyCapture(
                device=self.device,
                target_fps=config.TARGET_FPS,
                max_size=config.SCRCPY_MAX_SIZE
            )
            self.capture.start()
            time.sleep(2)
            
            self.controller = ADBController(self.device)
            self.detector = FastDetector(enable_cnn=True, enable_tower_health=True)
            
            print("✅ Components ready")
    
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self._init_components()
        
        self.episode_steps = 0
        self.episode_reward = 0
        self.reward_calculator.reset()
        
        print("Waiting for match to start...")
        
        frame = self.capture.capture_frame()
        self.current_state = self.detector.extract_game_state(frame)
        
        obs = self._get_observation(frame)
        info = self._get_info()
        
        return obs, info
    
    def step(self, action):
        """Execute action and return observation, reward, done, info"""
        self.episode_steps += 1
        
        # Execute action
        self.last_action_successful = self._execute_action(action)
        
        # Wait for action effect
        time.sleep(0.15)
        
        # Get new state
        frame = self.capture.capture_frame()
        self.current_state = self.detector.extract_game_state(frame)
        
        # Calculate reward using improved calculator
        reward = self.reward_calculator.calculate_reward(
            game_state=self.current_state,
            action_successful=self.last_action_successful,
            episode_steps=self.episode_steps,
            max_steps=self.max_episode_steps
        )
        
        self.episode_reward += reward
        
        # Check if done
        terminated = self._is_terminated()
        truncated = self.episode_steps >= self.max_episode_steps
        
        obs = self._get_observation(frame)
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _execute_action(self, action) -> bool:
        """Execute action, returns True if successful"""
        if self.action_type == 'grid':
            card_idx, grid_row, grid_col = action
            
            # Do nothing action
            if card_idx == self.n_cards:
                return False
            
            # Check if card is available
            if not self.current_state['cards'][card_idx]:
                print(f"Card {card_idx} not available")
                return False
            
            # Check elixir (estimate 3 elixir per card)
            required_elixir = 3
            if self.current_state['elixir'] < required_elixir:
                print(f"Not enough elixir ({self.current_state['elixir']} < {required_elixir})")
                return False
            
            try:
                # Press keyboard key
                keyboard_keys = ['1', '2', '3', '4']
                key_to_press = keyboard_keys[card_idx]
                
                print(f"[ACTION] Card {card_idx+1} → Grid ({grid_row}, {grid_col})")
                
                self.controller.press_key(key_to_press)
                time.sleep(0.3)
                
                # Calculate tap position
                arena_top = config.ARENA_TOP
                arena_bottom = config.ARENA_BOTTOM
                arena_left = config.ARENA_LEFT
                arena_right = config.ARENA_RIGHT
                
                cell_height = (arena_bottom - arena_top) / config.GRID_ROWS
                cell_width = (arena_right - arena_left) / config.GRID_COLS
                
                tap_x = int(arena_left + (grid_col + 0.5) * cell_width)
                tap_y = int(arena_top + (grid_row + 0.5) * cell_height)
                
                self.controller.tap(tap_x, tap_y)
                
                return True
                
            except Exception as e:
                print(f"Error executing action: {e}")
                return False
        
        return False
    
    def _get_observation(self, frame):
        """Get observation with tower health"""
        tower_health = self.current_state.get('tower_health', {})
        
        obs = {
            'elixir': self.current_state['elixir'],
            'cards_available': np.array(self.current_state['cards'], dtype=np.int8),
            'own_tower_health': np.array([
                tower_health.get('own_left', 100),
                tower_health.get('own_king', 100),
                tower_health.get('own_right', 100)
            ], dtype=np.float32),
            'enemy_tower_health': np.array([
                tower_health.get('enemy_left', 100),
                tower_health.get('enemy_king', 100),
                tower_health.get('enemy_right', 100)
            ], dtype=np.float32)
        }
        
        if self.include_pixels:
            small_frame = cv2.resize(frame, (84, 84))
            obs['pixels'] = small_frame
        
        return obs
    
    def _is_terminated(self):
        """Check if episode ended"""
        match_state = self.current_state.get('match_state', 'unknown')
        return match_state in ['victory', 'defeat']
    
    def _get_info(self):
        """Get info dict with tower health and reward stats"""
        tower_health = self.current_state.get('tower_health', {})
        reward_stats = self.reward_calculator.get_stats()
        
        return {
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'elixir': self.current_state['elixir'],
            'match_state': self.current_state.get('match_state', 'unknown'),
            'cards_available': sum(self.current_state['cards']),
            'own_tower_health': tower_health.get('own_total', 300),
            'enemy_tower_health': tower_health.get('enemy_total', 300),
            'cards_played': reward_stats['cards_played'],
            'action_success_rate': reward_stats['success_rate']
        }
    
    def render(self):
        """Render with tower health visualization"""
        if self.render_mode == 'human':
            frame = self.capture.capture_frame()
            vis_frame = self.detector.visualize_detection(frame, self.current_state)
            
            # Add episode info
            h = vis_frame.shape[0]
            cv2.putText(vis_frame, f"Step: {self.episode_steps}", 
                       (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis_frame, f"Reward: {self.episode_reward:.1f}", 
                       (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add tower health summary
            tower_health = self.current_state.get('tower_health', {})
            own_total = tower_health.get('own_total', 0)
            enemy_total = tower_health.get('enemy_total', 0)
            cv2.putText(vis_frame, f"Own: {own_total:.0f} | Enemy: {enemy_total:.0f}", 
                       (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow("Clash Royale Environment", vis_frame)
            cv2.waitKey(1)
            
        elif self.render_mode == 'rgb_array':
            frame = self.capture.capture_frame()
            return frame
    
    def close(self):
        """Cleanup"""
        print("Closing environment...")
        if self.capture:
            self.capture.stop()
        cv2.destroyAllWindows()
        
        # Print final stats
        stats = self.reward_calculator.get_stats()
        print("\n" + "="*60)
        print("EPISODE STATISTICS")
        print("="*60)
        print(f"Total steps: {self.episode_steps}")
        print(f"Total reward: {self.episode_reward:.2f}")
        print(f"Cards played: {stats['cards_played']}")
        print(f"Failed placements: {stats['failed_placements']}")
        print(f"Success rate: {stats['success_rate']:.1%}")
        print("="*60)


def test_environment():
    """Test environment with tower health tracking"""
    print("\n" + "="*70)
    print("TESTING ENVIRONMENT WITH TOWER HEALTH TRACKING")
    print("="*70)
    
    print("\nMake sure:")
    print("  1. Bluestacks is running")
    print("  2. You're in a Clash Royale match")
    print("  3. Tower health regions are configured in config.py")
    print("  4. Keyboard shortcuts 1-4 are mapped to cards")
    
    input("\nPress Enter to start test...")
    
    env = ClashRoyaleEnv(render_mode='human')
    
    try:
        obs, info = env.reset()
        print(f"\nInitial observation:")
        print(f"  Elixir: {obs['elixir']}")
        print(f"  Cards: {obs['cards_available']}")
        print(f"  Own towers: {obs['own_tower_health']}")
        print(f"  Enemy towers: {obs['enemy_tower_health']}")
        print(f"\nInfo: {info}")
        
        print("\nRunning 50 steps with random actions...")
        for step in range(50):
            action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            
            if step % 10 == 0:
                print(f"\n{'='*60}")
                print(f"Step {step}:")
                print(f"  Action: Card {action[0]}, Grid ({action[1]}, {action[2]})")
                print(f"  Reward: {reward:.2f}")
                print(f"  Cumulative: {info['episode_reward']:.2f}")
                print(f"  Elixir: {obs['elixir']}")
                print(f"  Own health: {info['own_tower_health']:.0f}/300")
                print(f"  Enemy health: {info['enemy_tower_health']:.0f}/300")
                print(f"  Success rate: {info['action_success_rate']:.1%}")
            
            if terminated or truncated:
                print(f"\n{'='*60}")
                print(f"Episode ended at step {step}")
                print(f"  Terminated: {terminated}")
                print(f"  Truncated: {truncated}")
                print(f"  Final reward: {info['episode_reward']:.2f}")
                break
            
            time.sleep(0.5)
        
        print("\n✅ Environment test completed!")
        
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()


if __name__ == "__main__":
    test_environment()