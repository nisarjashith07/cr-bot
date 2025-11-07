"""
Clash Royale Gym Environment - Modified for Bluestacks Keyboard Input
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


class ClashRoyaleEnv(gym.Env):
    """
    Clash Royale Gym Environment
    
    Uses keyboard input (1-4 keys) to select cards on Bluestacks,
    then taps a position in the arena.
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
        
        # Game state
        self.current_state = None
        self.last_tower_health = None
        self.episode_steps = 0
        self.episode_reward = 0
        self.max_episode_steps = 1000
        
        # Define action space - simplified for keyboard input
        if action_type == 'grid':
            # Action = [card_index, grid_row, grid_col]
            # card_index: 0-3 (play card), 4 (do nothing)
            self.n_cards = 4
            self.action_space = spaces.MultiDiscrete([
                self.n_cards + 1,  # 0-3 cards, 4 = do nothing
                config.GRID_ROWS,   # 0-7 rows
                config.GRID_COLS    # 0-3 cols
            ])
        else:
            # Continuous: [card_index, x, y] all in [0, 1]
            self.action_space = spaces.Box(
                low=np.array([0, 0, 0], dtype=np.float32),
                high=np.array([1, 1, 1], dtype=np.float32),
                dtype=np.float32
            )
        
        # Define observation space
        obs_dict = {
            'elixir': spaces.Discrete(11),
            'cards_available': spaces.MultiBinary(4),
        }
        
        if include_pixels:
            obs_dict['pixels'] = spaces.Box(
                low=0, high=255,
                shape=(84, 84, 3),
                dtype=np.uint8
            )
        
        self.observation_space = spaces.Dict(obs_dict)
        
        print(f"ClashRoyaleEnv initialized (Keyboard Mode)")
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
            self.detector = FastDetector()
            
            print("✅ Components ready")
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self._init_components()
        
        self.episode_steps = 0
        self.episode_reward = 0
        
        print("Waiting for match to start...")
        
        frame = self.capture.capture_frame()
        self.current_state = self.detector.extract_game_state(frame)
        
        self.last_tower_health = self.current_state.get('tower_health', {
            'own_king': 100, 'enemy_king': 100
        })
        
        obs = self._get_observation(frame)
        info = self._get_info()
        
        return obs, info
    
    def step(self, action):
        """Execute action and return observation, reward, done, info"""
        self.episode_steps += 1
        
        # Execute action
        self._execute_action(action)
        
        # Wait for action to take effect
        time.sleep(0.15)
        
        # Get new state
        frame = self.capture.capture_frame()
        self.current_state = self.detector.extract_game_state(frame)
        
        # Calculate reward
        reward = self._calculate_reward()
        self.episode_reward += reward
        
        # Check if episode is done
        terminated = self._is_terminated()
        truncated = self.episode_steps >= self.max_episode_steps
        
        obs = self._get_observation(frame)
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _execute_action(self, action):
        """
        Execute action using keyboard + tap
        
        Step 1: Press keyboard key (1-4) to select card
        Step 2: Tap position in arena
        """
        if self.action_type == 'grid':
            card_idx, grid_row, grid_col = action
            
            # Check if "do nothing" action
            if card_idx == self.n_cards:
                return
            
            # Check if card is available
            if not self.current_state['cards'][card_idx]:
                print(f"Card {card_idx} not available, skipping")
                return
            
            # Check if we have enough elixir (assume 4 elixir for now)
            required_elixir = 3
            if self.current_state['elixir'] < required_elixir:
                print(f"Not enough elixir ({self.current_state['elixir']} < {required_elixir}), skipping")
                return
            
            try:
                # Step 1: Press keyboard key to select card
                keyboard_keys = ['1', '2', '3', '4']
                key_to_press = keyboard_keys[card_idx]
                
                print(f"[DEBUG] Selecting card {card_idx} with key '{key_to_press}'")
                print(f"[DEBUG] Current elixir: {self.current_state['elixir']}")
                print(f"[DEBUG] Cards available: {self.current_state['cards']}")
                
                # Optional: Focus Bluestacks window first
                # self.controller.focus_bluestacks()
                
                self.controller.press_key(key_to_press)
                
                # IMPORTANT: Increase delay to give Bluestacks time to respond
                time.sleep(0.3)  # Increased from 0.1 to 0.3 seconds
                
                # Step 2: Convert grid position to pixel coordinates and tap
                # Get arena bounds from config
                arena_top = config.ARENA_TOP
                arena_bottom = config.ARENA_BOTTOM
                arena_left = config.ARENA_LEFT
                arena_right = config.ARENA_RIGHT
                
                # Calculate pixel position from grid
                cell_height = (arena_bottom - arena_top) / config.GRID_ROWS
                cell_width = (arena_right - arena_left) / config.GRID_COLS
                
                tap_x = int(arena_left + (grid_col + 0.5) * cell_width)
                tap_y = int(arena_top + (grid_row + 0.5) * cell_height)
                
                print(f"Tapping position: ({tap_x}, {tap_y}) [grid: {grid_row}, {grid_col}]")
                self.controller.tap(tap_x, tap_y)
                
            except Exception as e:
                print(f"Error executing action: {e}")
                import traceback
                traceback.print_exc()
        
        else:  # continuous
            card_idx, x, y = action
            card_idx = int(card_idx * self.n_cards)
            
            if card_idx >= self.n_cards:
                return
            
            if not self.current_state['cards'][card_idx]:
                return
            
            try:
                # Step 1: Select card with keyboard
                keyboard_keys = ['1', '2', '3', '4']
                self.controller.press_key(keyboard_keys[card_idx])
                time.sleep(0.1)
                
                # Step 2: Tap at continuous position
                pixel_x = int(x * self.controller.screen_width)
                pixel_y = int(y * self.controller.screen_height)
                
                self.controller.tap(pixel_x, pixel_y)
                
            except Exception as e:
                print(f"Error executing action: {e}")
    
    def _get_observation(self, frame):
        """Get current observation from game state"""
        obs = {
            'elixir': self.current_state['elixir'],
            'cards_available': np.array(self.current_state['cards'], dtype=np.int8)
        }
        
        if self.include_pixels:
            small_frame = cv2.resize(frame, (84, 84))
            obs['pixels'] = small_frame
        
        return obs
    
    def _calculate_reward(self):
        """Calculate reward for current state"""
        reward = 0.0
        
        # Tower damage reward
        current_health = self.current_state.get('tower_health', {
            'own_king': 100, 'enemy_king': 100
        })
        
        if self.last_tower_health:
            enemy_damage = (
                self.last_tower_health.get('enemy_king', 100) - 
                current_health.get('enemy_king', 100)
            )
            reward += enemy_damage * config.REWARD_TOWER_DAMAGE
            
            own_damage = (
                self.last_tower_health.get('own_king', 100) - 
                current_health.get('own_king', 100)
            )
            reward -= own_damage * config.REWARD_TOWER_DAMAGE
        
        self.last_tower_health = current_health
        
        # Match outcome rewards
        match_state = self.current_state.get('match_state', 'unknown')
        if match_state == 'victory':
            reward += config.REWARD_WIN
        elif match_state == 'defeat':
            reward += config.REWARD_LOSS
        
        # Elixir management reward
        if self.reward_shaping:
            elixir = self.current_state['elixir']
            if 3 <= elixir <= 7:
                reward += 0.01
        
        return reward
    
    def _is_terminated(self):
        """Check if episode has ended"""
        match_state = self.current_state.get('match_state', 'unknown')
        return match_state in ['victory', 'defeat']
    
    def _get_info(self):
        """Get additional info dict"""
        return {
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'elixir': self.current_state['elixir'],
            'match_state': self.current_state.get('match_state', 'unknown'),
            'cards_available': sum(self.current_state['cards'])
        }
    
    def render(self):
        """Render the environment"""
        if self.render_mode == 'human':
            frame = self.capture.capture_frame()
            vis_frame = self.detector.visualize_detection(frame, self.current_state)
            
            cv2.putText(vis_frame, f"Step: {self.episode_steps}", (10, vis_frame.shape[0] - 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis_frame, f"Reward: {self.episode_reward:.1f}", (10, vis_frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("Clash Royale Environment", vis_frame)
            cv2.waitKey(1)
            
        elif self.render_mode == 'rgb_array':
            frame = self.capture.capture_frame()
            return frame
    
    def close(self):
        """Cleanup resources"""
        print("Closing environment...")
        if self.capture:
            self.capture.stop()
        cv2.destroyAllWindows()
        print("Environment closed")


def test_environment():
    """Test the environment with random actions"""
    print("\n" + "="*70)
    print("TESTING CLASH ROYALE ENVIRONMENT (KEYBOARD MODE)")
    print("="*70)
    
    print("\nMake sure:")
    print("  1. Bluestacks is running")
    print("  2. You're in a Clash Royale match")
    print("  3. Keyboard shortcuts 1-4 are mapped to card slots")
    input("\nPress Enter to start test...")
    
    env = ClashRoyaleEnv(render_mode='human')
    
    try:
        obs, info = env.reset()
        print(f"\nInitial observation: {obs}")
        print(f"Info: {info}")
        
        print("\nRunning 50 random steps...")
        for step in range(50):
            action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            
            if step % 10 == 0:
                print(f"\nStep {step}:")
                print(f"  Action: {action} (card={action[0]}, pos=[{action[1]},{action[2]}])")
                print(f"  Reward: {reward:.3f}")
                print(f"  Elixir: {obs['elixir']}")
                print(f"  Cards available: {obs['cards_available']}")
            
            if terminated or truncated:
                print(f"\nEpisode ended at step {step}")
                print(f"  Terminated: {terminated}, Truncated: {truncated}")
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