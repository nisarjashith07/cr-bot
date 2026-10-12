"""
Clash Royale Gym Environment - ENHANCED WITH AUTOMATIC SCREENSHOT COLLECTION
Takes 5 evenly-spaced screenshots per game for YOLO training dataset

New features:
- Automatic screenshot collection (5 per episode)
- Organized by timestamp
- Quality filtering (only in-match frames)
- Metadata tracking
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
import time
from typing import Dict, Tuple, Optional
import sys
import os
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from capture.scrcpy_capture import ScrcpyCapture
from control.adb_controller import ADBController
from vision.fast_detector import FastDetector
import config

# ============================================================
# CARD DEFINITIONS (from your detector)
# ============================================================

CARD_TYPES = {
    'knight': 0, 'archers': 1, 'arrows': 2, 'baby_dragon': 3, 'balloon': 4,
    'barbarian_hut': 5, 'barbarians': 6, 'battle_ram': 7, 'bomb_tower': 8,
    'bomber': 9, 'bowler': 10, 'cannon': 11, 'cannon_cart': 12, 'clone': 13,
    'dart_goblin': 14, 'dark_prince': 15, 'earthquake': 16, 'electro_giant': 17,
    'electro_spirit': 18, 'electro_wizard': 19, 'elixir_collector': 20,
    'elixir_golem': 21, 'executioner': 22, 'fire_spirit': 23, 'fireball': 24,
    'fisherman': 25, 'flying_machine': 26, 'freeze': 27, 'furnace': 28,
    'giant': 29, 'giant_skeleton': 30, 'giant_snowball': 31, 'goblin_barrel': 32,
    'goblin_cage': 33, 'goblin_drill': 34, 'goblin_gang': 35, 'goblin_giant': 36,
    'goblin_hut': 37, 'goblins': 38, 'golem': 39, 'graveyard': 40, 'guards': 41,
    'heal_spirit': 42, 'hog_rider': 43, 'hunter': 44, 'ice_golem': 45,
    'ice_spirit': 46, 'ice_wizard': 47, 'inferno_dragon': 48, 'inferno_tower': 49,
    'lava_hound': 50, 'lightning': 51, 'lumberjack': 52, 'magic_archer': 53,
    'mega_knight': 54, 'mega_minion': 55, 'miner': 56, 'mini_pekka': 57,
    'minion_horde': 58, 'minions': 59, 'mirror': 60, 'mortar': 61,
    'mother_witch': 62, 'musketeer': 63, 'night_witch': 64, 'pekka': 65,
    'poison': 66, 'prince': 67, 'princess': 68, 'rage': 69, 'ram_rider': 70,
    'rascals': 71, 'rocket': 72, 'royal_delivery': 73, 'royal_giant': 74,
    'royal_hogs': 75, 'royal_recruits': 76, 'skeleton_army': 77,
    'skeleton_barrel': 78, 'skeleton_dragons': 79, 'skeletons': 80, 'sparky': 81,
    'spear_goblins': 82, 'tesla': 83, 'the_log': 84, 'three_musketeers': 85,
    'tombstone': 86, 'tornado': 87, 'valkyrie': 88, 'wall_breakers': 89,
    'witch': 90, 'wizard': 91, 'x_bow': 92, 'zap': 93, 'zappies': 94,
    'unknown': 95
}

NUM_CARD_TYPES = len(CARD_TYPES)

CARD_COSTS = {
    'knight': 3, 'archers': 3, 'arrows': 3, 'baby_dragon': 4, 'balloon': 5,
    'barbarian_hut': 6, 'barbarians': 5, 'battle_ram': 4, 'bomb_tower': 4,
    'bomber': 2, 'bowler': 5, 'cannon': 3, 'cannon_cart': 5, 'clone': 3,
    'dart_goblin': 3, 'dark_prince': 4, 'earthquake': 3, 'electro_giant': 8,
    'electro_spirit': 1, 'electro_wizard': 4, 'elixir_collector': 6,
    'elixir_golem': 3, 'executioner': 5, 'fire_spirit': 1, 'fireball': 4,
    'fisherman': 3, 'flying_machine': 4, 'freeze': 4, 'furnace': 4,
    'giant': 5, 'giant_skeleton': 6, 'giant_snowball': 2, 'goblin_barrel': 3,
    'goblin_cage': 4, 'goblin_drill': 4, 'goblin_gang': 3, 'goblin_giant': 6,
    'goblin_hut': 5, 'goblins': 2, 'golem': 8, 'graveyard': 5, 'guards': 3,
    'heal_spirit': 1, 'hog_rider': 4, 'hunter': 4, 'ice_golem': 2,
    'ice_spirit': 1, 'ice_wizard': 3, 'inferno_dragon': 4, 'inferno_tower': 5,
    'lava_hound': 7, 'lightning': 6, 'lumberjack': 4, 'magic_archer': 4,
    'mega_knight': 7, 'mega_minion': 3, 'miner': 3, 'mini_pekka': 4,
    'minion_horde': 5, 'minions': 3, 'mirror': 1, 'mortar': 4,
    'mother_witch': 4, 'musketeer': 4, 'night_witch': 4, 'pekka': 7,
    'poison': 4, 'prince': 5, 'princess': 3, 'rage': 2, 'ram_rider': 5,
    'rascals': 5, 'rocket': 6, 'royal_delivery': 3, 'royal_giant': 6,
    'royal_hogs': 5, 'royal_recruits': 7, 'skeleton_army': 3,
    'skeleton_barrel': 3, 'skeleton_dragons': 4, 'skeletons': 1, 'sparky': 6,
    'spear_goblins': 2, 'tesla': 4, 'the_log': 2, 'three_musketeers': 9,
    'tombstone': 3, 'tornado': 3, 'valkyrie': 4, 'wall_breakers': 2,
    'witch': 5, 'wizard': 5, 'x_bow': 6, 'zap': 2, 'zappies': 4,
    'unknown': 3
}


class ScreenshotCollector:
    """Collects 5 evenly-spaced screenshots per episode for YOLO training"""
    
    def __init__(self, output_dir: str = "training_screenshots", screenshots_per_episode: int = 5):
        """
        Args:
            output_dir: Directory to save screenshots
            screenshots_per_episode: Number of screenshots to take per episode (default: 5)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.screenshots_per_episode = screenshots_per_episode
        self.screenshots_taken = 0
        self.episode_count = 0
        self.total_screenshots = 0
        
        # Episode tracking
        self.episode_start_time = None
        self.screenshot_steps = []
        self.current_episode_screenshots = []
        
        print(f"\n{'='*60}")
        print("Screenshot Collector Initialized")
        print(f"{'='*60}")
        print(f"  Output directory: {self.output_dir}")
        print(f"  Screenshots per episode: {self.screenshots_per_episode}")
        print(f"  Total screenshots collected: {self.total_screenshots}")
        print(f"{'='*60}\n")
    
    def start_episode(self, max_steps: int):
        """Start new episode and calculate screenshot intervals"""
        self.episode_count += 1
        self.screenshots_taken = 0
        self.current_episode_screenshots = []
        self.episode_start_time = datetime.now()
        
        # Calculate evenly-spaced steps to take screenshots
        # e.g., if max_steps=1000 and screenshots=5, take at steps: 200, 400, 600, 800, 1000
        interval = max_steps // self.screenshots_per_episode
        self.screenshot_steps = [interval * (i + 1) for i in range(self.screenshots_per_episode)]
        
        print(f"\n📸 Screenshot Collector: Episode {self.episode_count}")
        print(f"   Will capture at steps: {self.screenshot_steps}")
    
    def should_capture(self, current_step: int) -> bool:
        """Check if we should capture screenshot at this step"""
        return (current_step in self.screenshot_steps and 
                self.screenshots_taken < self.screenshots_per_episode)
    
    def capture(self, frame: np.ndarray, step: int, game_state: Dict) -> bool:
        """
        Capture and save screenshot
        
        Args:
            frame: Game frame (BGR format)
            step: Current episode step
            game_state: Current game state dict
        
        Returns:
            True if screenshot was saved, False otherwise
        """
        # Quality check - only save if in match
        match_state = game_state.get('match_state', 'unknown')
        if match_state not in ['in_match', 'unknown']:
            print(f"   Skipped: Not in match (state: {match_state})")
            return False
        
        # Check if frame is too dark/empty
        if frame is not None and frame.size > 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            
            if mean_brightness < 10:
                print(f"   Skipped: Frame too dark ({mean_brightness:.1f})")
                return False
        
        # Generate filename
        timestamp = self.episode_start_time.strftime("%Y%m%d_%H%M%S")
        filename = f"ep{self.episode_count:04d}_step{step:04d}_{timestamp}_{self.screenshots_taken+1}.jpg"
        filepath = self.output_dir / filename
        
        # Save screenshot
        success = cv2.imwrite(str(filepath), frame)
        
        if success:
            self.screenshots_taken += 1
            self.total_screenshots += 1
            
            # Save metadata
            self._save_metadata(filepath, step, game_state)
            
            print(f"   📸 Screenshot {self.screenshots_taken}/{self.screenshots_per_episode} saved: {filename}")
            print(f"      Elixir: {game_state.get('elixir', 0)}, "
                  f"Cards: {sum(game_state.get('cards', []))}/4, "
                  f"Troops: {game_state.get('troop_count_friendly', 0)}+{game_state.get('troop_count_enemy', 0)}")
            
            self.current_episode_screenshots.append(str(filepath))
            return True
        else:
            print(f"   ❌ Failed to save screenshot: {filename}")
            return False
    
    def _save_metadata(self, image_path: Path, step: int, game_state: Dict):
        """Save metadata JSON alongside screenshot"""
        metadata = {
            'episode': self.episode_count,
            'step': step,
            'timestamp': datetime.now().isoformat(),
            'elixir': game_state.get('elixir', 0),
            'cards_available': sum(game_state.get('cards', [])),
            'card_names': game_state.get('card_names', []),
            'match_state': game_state.get('match_state', 'unknown'),
            'tower_healths': game_state.get('tower_healths', {}),
            'troop_count_friendly': game_state.get('troop_count_friendly', 0),
            'troop_count_enemy': game_state.get('troop_count_enemy', 0),
        }
        
        metadata_path = image_path.with_suffix('.json')
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def end_episode(self):
        """End episode silently"""
        pass
    
    def get_stats(self) -> Dict:
        """Get collection statistics"""
        return {
            'total_episodes': self.episode_count,
            'total_screenshots': self.total_screenshots,
            'screenshots_per_episode': self.screenshots_per_episode,
            'output_dir': str(self.output_dir)
        }


class TowerHealthAdapter:
    """
    Map detector tower-health keys to the environment's naming.
    Tracks the lowest seen health for each tower. If a tower vanishes (None),
    and it was previously low health (e.g. < 50%), it is considered destroyed (0.0).
    If it vanishes but was high health (like the king tower at the start), it stays 100.0.
    """
    def __init__(self):
        self.lowest_healths = {
            'own_left': 100.0, 'own_king': 100.0, 'own_right': 100.0,
            'enemy_left': 100.0, 'enemy_king': 100.0, 'enemy_right': 100.0
        }

    def convert(self, tower_healths: Dict[str, Optional[float]]) -> Dict[str, float]:
        """Convert detector percentages to environment percentages monotonically."""
        
        def process_tower(det_key: str, env_key: str) -> float:
            v = tower_healths.get(det_key)
            if v is not None:
                # Valid reading, update the lowest seen
                current = float(v)
                self.lowest_healths[env_key] = min(self.lowest_healths[env_key], current)
                return self.lowest_healths[env_key]
            else:
                # Missing reading. 
                # If we previously saw it go below 50% and now it's gone, it was destroyed.
                if self.lowest_healths[env_key] <= 50.0:
                    self.lowest_healths[env_key] = 0.0
                    return 0.0
                else:
                    # E.g. King tower before activation, or temporary glitch
                    return self.lowest_healths[env_key]

        own_left_pct = process_tower('my_left_tower', 'own_left')
        own_king_pct = process_tower('my_king_tower', 'own_king')
        own_right_pct = process_tower('my_right_tower', 'own_right')

        enemy_left_pct = process_tower('enemy_left_tower', 'enemy_left')
        enemy_king_pct = process_tower('enemy_king_tower', 'enemy_king')
        enemy_right_pct = process_tower('enemy_right_tower', 'enemy_right')

        return {
            'own_left': own_left_pct,
            'own_king': own_king_pct,
            'own_right': own_right_pct,
            'enemy_left': enemy_left_pct,
            'enemy_king': enemy_king_pct,
            'enemy_right': enemy_right_pct,
            'own_total': own_left_pct + own_king_pct + own_right_pct,
            'enemy_total': enemy_left_pct + enemy_king_pct + enemy_right_pct
        }


class RewardCalculator:
    """Enhanced reward calculator with card tracking - NO VICTORY/LOSS REWARDS"""
    
    def __init__(self):
        # Tower damage rewards (MAIN GOAL - Increased)
        self.REWARD_ENEMY_TOWER_DAMAGE = 35.0
        self.REWARD_OWN_TOWER_DAMAGE = -75.0  # HEAVILY prioritize defense!
        
        # Action rewards
        self.REWARD_CARD_PLACEMENT = 0.0
        self.REWARD_WASTED_ACTION = -2.0
        
        # Elixir management
        self.REWARD_ELIXIR_ADVANTAGE = 0.5
        self.REWARD_ELIXIR_WASTE = -3.0
        self.REWARD_OVERCOMMIT = -15.0  # Heavy penalty for spamming to 0 elixir
        
        # Strategic bonuses
        self.REWARD_CARD_VARIETY = 1.0
        self.REWARD_TIMEOUT = -50.0
        self.REWARD_TROOP_KILLED = 30.0  # Tripled reward for killing troops to heavily incentivize defense
        
        # State tracking
        self.last_tower_health = None
        self.last_elixir = 0
        self.elixir_leak_counter = 0
        self.cards_played = 0
        self.failed_placements = 0
        self.cards_used_this_episode = set()
        self.recent_card_plays = []
    
    def calculate_reward(
        self,
        game_state: Dict,
        action: tuple,
        action_successful: bool,
        episode_steps: int,
        max_steps: int,
        is_waiting: bool = False
    ) -> float:
        """Calculate reward with card awareness - EXCLUDES victory/loss rewards"""
        reward = 0.0
        
        # Tower damage rewards (MAIN LEARNING SIGNAL)
        tower_health = game_state.get('tower_health', {})

        # Only trust tower health while actually in a match. On menus and
        # match-end screens no health bars are visible, and treating that as
        # "all towers destroyed" would inject a huge bogus reward.
        health_valid = game_state.get('tower_healths_valid', True)

        if self.last_tower_health and tower_health and health_valid:
            # Enemy damage (GOOD!)
            enemy_damage = 0
            enemy_king_dmg = (self.last_tower_health.get('enemy_king', 100) - 
                            tower_health.get('enemy_king', 100))
            enemy_damage += enemy_king_dmg
            
            enemy_left_dmg = (self.last_tower_health.get('enemy_left', 100) -
                            tower_health.get('enemy_left', 100))
            enemy_right_dmg = (self.last_tower_health.get('enemy_right', 100) -
                             tower_health.get('enemy_right', 100))
            
            enemy_damage += enemy_left_dmg + enemy_right_dmg
            
            if enemy_damage > 0:
                reward += enemy_damage * self.REWARD_ENEMY_TOWER_DAMAGE
                print(f"💥 Enemy damage: {enemy_damage:.1f}% → +{enemy_damage * self.REWARD_ENEMY_TOWER_DAMAGE:.1f}")
            
            # Own damage (BAD!)
            own_damage = 0
            own_king_dmg = (self.last_tower_health.get('own_king', 100) -
                          tower_health.get('own_king', 100))
            own_damage += own_king_dmg
            
            own_left_dmg = (self.last_tower_health.get('own_left', 100) -
                          tower_health.get('own_left', 100))
            own_right_dmg = (self.last_tower_health.get('own_right', 100) -
                           tower_health.get('own_right', 100))
            
            own_damage += own_left_dmg + own_right_dmg
            
            if own_damage > 0:
                reward += own_damage * self.REWARD_OWN_TOWER_DAMAGE
                print(f"🔴 Own damage: {own_damage:.1f}% → {own_damage * self.REWARD_OWN_TOWER_DAMAGE:.1f}")
        
        if tower_health and health_valid:
            self.last_tower_health = {
                'own_king': tower_health.get('own_king', 100),
                'own_left': tower_health.get('own_left', 100),
                'own_right': tower_health.get('own_right', 100),
                'enemy_king': tower_health.get('enemy_king', 100),
                'enemy_left': tower_health.get('enemy_left', 100),
                'enemy_right': tower_health.get('enemy_right', 100)
            }
        
        # Removed the +0.5 per step reward for having troops alive. 
        # This was causing the bot to spam troops just to harvest passive points at 60 FPS!
        
        enemy_count = game_state.get('troop_count_enemy', 0)
        if hasattr(self, 'last_enemy_count'):
            troops_killed = self.last_enemy_count - enemy_count
            if troops_killed > 0:
                # Reward killing troops!
                # Efficiency multiplier: +5% reward for every drop of elixir we currently hold.
                # If we kill their push while we still have 10 elixir, it's a massive +150% reward!
                efficiency_multiplier = 1.0 + (self.last_elixir * 0.05)
                kill_reward = (troops_killed * self.REWARD_TROOP_KILLED) * efficiency_multiplier
                reward += kill_reward
                print(f"🗡️ Killed {troops_killed} enemy troops! (Efficiency: {efficiency_multiplier:.2f}x) → +{kill_reward:.1f}")
                
        self.last_enemy_count = enemy_count

        # Timeout penalty
        if episode_steps >= max_steps:
            reward += self.REWARD_TIMEOUT
        
        # Action success/failure with card tracking
        if is_waiting:
            # If the bot purposefully chose to wait, give it a tiny reward if it has low elixir,
            # or just 0 so it learns to save up.
            if self.last_elixir < 10:
                reward += 0.5  # Positive reinforcement for saving elixir!
            pass
        elif action_successful:
            reward += self.REWARD_CARD_PLACEMENT
            self.cards_played += 1
            
            # Track card usage
            if len(action) >= 1:
                card_idx = action[0]
                card_names = game_state.get('card_names', [])
                
                if card_idx < len(card_names) and card_names[card_idx]:
                    card_name = card_names[card_idx]
                    self.cards_used_this_episode.add(card_name)
                    
                    # Reward variety
                    if len(self.cards_used_this_episode) >= 3:
                        reward += self.REWARD_CARD_VARIETY
                        print(f"🎨 Card variety bonus! Used: {self.cards_used_this_episode}")
                    
                    # Track for analysis
                    card_cost = CARD_COSTS.get(card_name, 3)
                    
                    # MASSIVE SPAM PENALTY: Cost * -4.0!
                    # A 4-elixir fireball now costs -16.0 reward!
                    # It MUST kill an enemy troop (+10) or deal tower damage (+35) to break even.
                    spam_penalty = card_cost * -4.0
                    reward += spam_penalty
                    print(f"💸 Spent {card_cost} elixir on {card_name} (Spam penalty: {spam_penalty:.1f})")
                    
                    self.recent_card_plays.append({
                        'step': episode_steps,
                        'card': card_name,
                        'cost': card_cost
                    })
                    
                    if len(self.recent_card_plays) > 5:
                        self.recent_card_plays.pop(0)
            
            # Penalize overcommitting (playing cards when almost out of elixir)
            if self.last_elixir <= 2:
                reward += self.REWARD_OVERCOMMIT
                print(f"⚠️  Overcommit penalty: Spammed card at {self.last_elixir} elixir")
                
            # PENALIZE DEFENSELESSNESS: If we play a card that drops us to <3 elixir
            # while enemy troops are on the board, MASSIVE penalty!
            if enemy_count > 0 and self.last_elixir < 3:
                defenseless_penalty = -25.0
                reward += defenseless_penalty
                print(f"🚨 DEFENSELESS PENALTY: Dropped to {self.last_elixir} elixir while {enemy_count} enemy troops are alive! ({defenseless_penalty:.1f})")
                
        else:
            reward += self.REWARD_WASTED_ACTION
            self.failed_placements += 1
        
        # Elixir management
        current_elixir = game_state.get('elixir', 0)
        
        if current_elixir >= 10:
            self.elixir_leak_counter += 1
            if self.elixir_leak_counter > 3:
                reward += self.REWARD_ELIXIR_WASTE
        else:
            self.elixir_leak_counter = 0
        
        if 3 <= current_elixir <= 7:
            reward += self.REWARD_ELIXIR_ADVANTAGE
        
        self.last_elixir = current_elixir
        
        return reward
    
    def get_stats(self) -> Dict:
        """Get statistics"""
        total_actions = self.cards_played + self.failed_placements
        success_rate = (self.cards_played / total_actions) if total_actions > 0 else 0.0
        
        return {
            'cards_played': self.cards_played,
            'failed_placements': self.failed_placements,
            'success_rate': success_rate,
            'unique_cards_used': len(self.cards_used_this_episode),
            'cards_used': list(self.cards_used_this_episode)
        }
    
    def reset(self):
        """Reset for new episode"""
        self.last_tower_health = None
        self.last_elixir = 0
        self.elixir_leak_counter = 0
        self.cards_played = 0
        self.failed_placements = 0
        self.cards_used_this_episode = set()
        self.recent_card_plays = []


class ClashRoyaleEnv(gym.Env):
    """Enhanced Clash Royale Environment with Screenshot Collection"""
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        device=config.ADB_DEVICE,
        action_type='grid',
        include_pixels=False,
        frame_stack=1,
        reward_shaping=True,
        render_mode=None,
        # NEW: Screenshot collection parameters
        collect_screenshots=True,
        screenshots_per_episode=5,
        screenshot_dir='training_screenshots'
    ):
        super().__init__()
        
        self.device = device
        self.action_type = action_type
        self.include_pixels = include_pixels
        self.frame_stack = frame_stack
        self.reward_shaping = reward_shaping
        self.render_mode = render_mode
        
        # Initialize screenshot collector
        self.screenshot_collector = None
        if collect_screenshots:
            self.screenshot_collector = ScreenshotCollector(
                output_dir=screenshot_dir,
                screenshots_per_episode=screenshots_per_episode
            )
        
        self.capture = None
        self.controller = None
        self.detector = None
        self.reward_calculator = RewardCalculator()
        self.tower_health_adapter = TowerHealthAdapter()
        
        self.current_state = None
        self.current_frame = None  # Store for screenshot collection
        self.last_action_successful = False
        self.episode_steps = 0
        self.episode_reward = 0
        self.max_episode_steps = 1000
        
        # Action space
        if action_type == 'grid':
            self.n_cards = 4
            self.action_space = spaces.MultiDiscrete([
                self.n_cards + 1,
                config.GRID_ROWS,
                config.GRID_COLS
            ])
        else:
            self.action_space = spaces.Box(
                low=np.array([0, 0, 0], dtype=np.float32),
                high=np.array([1, 1, 1], dtype=np.float32),
                dtype=np.float32
            )
        
        # ENHANCED observation space with card identity
        obs_dict = {
            'elixir': spaces.Discrete(11),
            'cards_available': spaces.MultiBinary(4),
            'own_tower_health': spaces.Box(low=0, high=100, shape=(3,), dtype=np.float32),
            'enemy_tower_health': spaces.Box(low=0, high=100, shape=(3,), dtype=np.float32),
            'card_identities': spaces.Box(
                low=0, high=1,
                shape=(4, NUM_CARD_TYPES),
                dtype=np.float32
            ),
            'card_costs': spaces.Box(
                low=0, high=10,
                shape=(4,),
                dtype=np.float32
            ),
            'troop_counts': spaces.Box(
                low=0, high=50,  # Max 50 troops per side (generous upper bound)
                shape=(2,),  # [friendly_count, enemy_count]
                dtype=np.float32
            ),
            'troop_positions': spaces.Box(
                low=0, high=1,
                shape=(20, 2),  # Top 20 troops (10 friendly + 10 enemy), [x, y] normalized
                dtype=np.float32
            ),
            'troop_teams': spaces.Box(
                low=0, high=1,
                shape=(20,),  # 1 = friendly, 0 = enemy
                dtype=np.float32
            ),
        }
        
        if include_pixels:
            obs_dict['pixels'] = spaces.Box(
                low=0, high=255,
                shape=(84, 84, 3),
                dtype=np.uint8
            )
        
        self.observation_space = spaces.Dict(obs_dict)
        
        print(f"\n{'='*70}")
        print("ENHANCED ClashRoyaleEnv with Screenshot Collection")
        print(f"{'='*70}")
        print(f"Screenshots enabled: {collect_screenshots}")
        if collect_screenshots:
            print(f"  Per episode: {screenshots_per_episode}")
            print(f"  Output dir: {screenshot_dir}")
        print(f"Action space: {self.action_space}")
        print(f"{'='*70}\n")
    
    def _init_components(self):
        """Initialize components"""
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
            
            # Initialize FastDetector with card CNN enabled
            self.detector = FastDetector(
                enable_card_cnn=True,
                enable_digit_cnn=True,
                enable_tower_health=True,
                enable_troops=True
            )
            
            print("✅ Components ready with card detection enabled")
    
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self._init_components()
        
        self.episode_steps = 0
        self.episode_reward = 0
        self.reward_calculator.reset()

        # Clear tower-health smoothing/monotonic state, otherwise health stays
        # pinned at the PREVIOUS match's final values (it can never go up).
        if self.detector is not None and getattr(self.detector, 'tower_detector', None):
            self.detector.tower_detector.reset()
            
        self.tower_health_adapter = TowerHealthAdapter()
        
        # Initialize screenshot collector for new episode
        if self.screenshot_collector:
            self.screenshot_collector.start_episode(self.max_episode_steps)
        
        print("Waiting for match to start...")
        
        frame = self.capture.capture_frame()
        self.current_frame = frame
        raw_state = self.detector.extract_game_state(frame)
        self.current_state = self._adapt_game_state(raw_state)
        
        # Get observation (includes troop data)
        obs = self._get_observation(frame)
        info = self._get_info()
        
        return obs, info
    
    def _adapt_game_state(self, raw_state: Dict) -> Dict:
        """Adapt FastDetector output to Environment format"""
        adapted = raw_state.copy()
        tower_healths = raw_state.get('tower_healths', {})
        adapted['tower_health'] = self.tower_health_adapter.convert(tower_healths)
        return adapted
    
    def step(self, action):
        """Execute action and return observation, reward, done, info"""
        # Check if action is "Wait/Do nothing"
        is_waiting = False
        if self.action_type == 'grid' and action[0] == self.n_cards:
            is_waiting = True
            self.last_action_successful = True
        else:
            # Execute action
            self.last_action_successful = self._execute_action(action)
        
        # Reduced from 0.15s to 0.01s to maximize AI processing speed (FPS)
        time.sleep(0.01)
        
        # Get new state
        frame = self.capture.capture_frame()
        self.current_frame = frame
        raw_state = self.detector.extract_game_state(frame)
        self.raw_state = raw_state
        self.current_state = self._adapt_game_state(raw_state)
        
        # Check if we should take screenshot
        if self.screenshot_collector and self.screenshot_collector.should_capture(self.episode_steps):
            self.screenshot_collector.capture(frame, self.episode_steps, self.current_state)
        
        # Calculate reward
        reward = self.reward_calculator.calculate_reward(
            game_state=self.current_state,
            action=action,
            action_successful=self.last_action_successful,
            episode_steps=self.episode_steps,
            max_steps=self.max_episode_steps,
            is_waiting=is_waiting
        )
        
        self.episode_reward += reward
        
        terminated = self._is_terminated()
        truncated = self.episode_steps >= self.max_episode_steps
        
        obs = self._get_observation(frame)
        info = self._get_info()
        
        # End episode for screenshot collector
        if (terminated or truncated) and self.screenshot_collector:
            self.screenshot_collector.end_episode()
        
        return obs, reward, terminated, truncated, info


    def _get_observation(self, frame):
        """Get observation with card identity AND troop information"""
        tower_health = self.current_state.get('tower_health', {})
        
        # Extract card information
        card_names = self.current_state.get('card_names', ['unknown'] * 4)
        cards_available = self.current_state.get('cards', [False] * 4)
        
        # Convert to one-hot encodings
        card_identities = np.zeros((4, NUM_CARD_TYPES), dtype=np.float32)
        card_costs = np.zeros(4, dtype=np.float32)
        
        for i, card_name in enumerate(card_names):
            if card_name is None:
                card_name = 'unknown'
            
            card_idx = CARD_TYPES.get(card_name, CARD_TYPES['unknown'])
            card_identities[i, card_idx] = 1.0
            card_costs[i] = CARD_COSTS.get(card_name, 3.0)
        
        # Extract troop information
        friendly_troops = self.current_state.get('friendly_troops', [])
        enemy_troops = self.current_state.get('enemy_troops', [])
        
        # Troop counts
        troop_counts = np.array([
            len(friendly_troops),
            len(enemy_troops)
        ], dtype=np.float32)
        
        # Normalize troop positions and get top 20 (10 per side)
        h, w = config.SCREEN_HEIGHT, config.SCREEN_WIDTH
        troop_positions = np.zeros((20, 2), dtype=np.float32)
        troop_teams = np.zeros(20, dtype=np.float32)
        
        # Add friendly troops (first 10 slots)
        for i, troop in enumerate(friendly_troops[:10]):
            cx, cy = troop['center']
            troop_positions[i] = [cx / w, cy / h]  # Normalize to 0-1
            troop_teams[i] = 1.0  # Friendly = 1
        
        # Add enemy troops (next 10 slots)
        for i, troop in enumerate(enemy_troops[:10]):
            cx, cy = troop['center']
            troop_positions[10 + i] = [cx / w, cy / h]  # Normalize to 0-1
            troop_teams[10 + i] = 0.0  # Enemy = 0
        
        # Build observation dict
        obs = {
            'elixir': self.current_state['elixir'],
            'cards_available': np.array(cards_available, dtype=np.int8),
            'own_tower_health': np.array([
                tower_health.get('own_left', 100),
                tower_health.get('own_king', 100),
                tower_health.get('own_right', 100)
            ], dtype=np.float32),
            'enemy_tower_health': np.array([
                tower_health.get('enemy_left', 100),
                tower_health.get('enemy_king', 100),
                tower_health.get('enemy_right', 100)
            ], dtype=np.float32),
            'card_identities': card_identities,
            'card_costs': card_costs,
            'troop_counts': troop_counts,
            'troop_positions': troop_positions,
            'troop_teams': troop_teams,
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
        """Get info dict with screenshot stats"""
        tower_health = self.current_state.get('tower_health', {})
        reward_stats = self.reward_calculator.get_stats()
        
        info = {
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'elixir': self.current_state['elixir'],
            'match_state': self.current_state.get('match_state', 'unknown'),
            'cards_available': sum(self.current_state['cards']),
            'own_tower_health': tower_health.get('own_total', 300),
            'enemy_tower_health': tower_health.get('enemy_total', 300),
            'tower_healths_valid': self.current_state.get('tower_healths_valid', True),
            'cards_played': reward_stats['cards_played'],
            'action_success_rate': reward_stats['success_rate'],
            'unique_cards_used': reward_stats['unique_cards_used'],
            'cards_used': reward_stats.get('cards_used', [])
        }
        
        # Add screenshot stats if collector exists
        if hasattr(self, 'screenshot_collector') and self.screenshot_collector:
            screenshot_stats = self.screenshot_collector.get_stats()
            info['screenshots_collected'] = screenshot_stats['total_screenshots']
            info['screenshots_this_episode'] = self.screenshot_collector.screenshots_taken
        
        return info


    def _convert_to_detector_format(self, tower_health: Dict) -> Dict:
        """Convert environment format back to detector format for visualization"""
        from vision.fast_detector import FastDetector  # Import if needed
        
        # Use the adapter class constants
        PRINCESS_TOWER_MAX = 3000
        KING_TOWER_MAX = 4800
        
        return {
            'my_left_tower': int(tower_health.get('own_left', 100) * PRINCESS_TOWER_MAX / 100),
            'my_king_tower': int(tower_health.get('own_king', 100) * KING_TOWER_MAX / 100),
            'my_right_tower': int(tower_health.get('own_right', 100) * PRINCESS_TOWER_MAX / 100),
            'enemy_left_tower': int(tower_health.get('enemy_left', 100) * PRINCESS_TOWER_MAX / 100),
            'enemy_king_tower': int(tower_health.get('enemy_king', 100) * KING_TOWER_MAX / 100),
            'enemy_right_tower': int(tower_health.get('enemy_right', 100) * PRINCESS_TOWER_MAX / 100),
        }
    
    def _execute_action(self, action):
        """Execute action with card cost checking"""
        if self.action_type == 'grid':
            card_idx, grid_row, grid_col = action
            
            if card_idx == self.n_cards:
                # This should already be caught by step(), but just in case
                return True
            
            if not self.current_state['cards'][card_idx]:
                print(f"Card {card_idx} not available")
                return False
            
            # Get ACTUAL card cost
            card_names = self.current_state.get('card_names', ['unknown'] * 4)
            card_name = card_names[card_idx] if card_idx < len(card_names) else 'unknown'
            
            if card_name is None:
                card_name = 'unknown'
            
            actual_cost = CARD_COSTS.get(card_name, 3)
            
            if self.current_state['elixir'] < actual_cost:
                print(f"Not enough elixir for {card_name} (need {actual_cost}, have {self.current_state['elixir']})")
                return False
            
            try:
                print(f"[ACTION] {card_name.upper()} ({actual_cost}⚡) → Grid ({grid_row}, {grid_col})")

                # Tap the card slot, then tap the arena target. Both go through
                # ADB, so this works with the emulator window in the background
                # (no BlueStacks key mapping, no host focus required).
                #
                # Coordinates are normalized and scaled to the device's REAL
                # resolution by the controller - the old code used ARENA_* pixels
                # derived from a hardcoded 1280x720 landscape screen, which put
                # taps in the wrong place on a portrait device.
                return self.controller.place_card_at_grid(
                    card_idx, grid_row, grid_col,
                    config.GRID_ROWS, config.GRID_COLS
                )

            except Exception as e:
                print(f"Error executing action: {e}")
                return False
        
        return False
    
    def render(self):
        """Render the environment with optional overlays
        
        Returns:
            If render_mode is 'rgb_array': returns the current frame as numpy array
            If render_mode is 'human': displays frame in a window with game state overlay
            If render_mode is None: does nothing
        """
        if self.render_mode == 'rgb_array':
            return self.current_frame if self.current_frame is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
        
        elif self.render_mode == 'human':
            if self.current_frame is not None and hasattr(self, 'raw_state') and self.raw_state is not None:
                # Use the detector's rich visualization (includes troops, elixir, health)
                vis_frame = self.detector.visualize_detection(self.current_frame, self.raw_state)
                
                # Add environment specific text on top
                cv2.putText(vis_frame, f"Step: {self.episode_steps}/{self.max_episode_steps}  Reward: {self.episode_reward:.1f}", 
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                # Resize to 85% scale (much larger and easier to see)
                h, w = vis_frame.shape[:2]
                display_frame = cv2.resize(vis_frame, (int(w * 0.85), int(h * 0.85)))
                
                # Display
                cv2.imshow('Clash Royale - Training', display_frame)
                cv2.waitKey(1)
        
        # If render_mode is None, do nothing (no error)
        return None