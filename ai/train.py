"""
Training Script for Clash Royale RL Agent
Uses Stable-Baselines3 PPO algorithm
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList, CheckpointCallback, EvalCallback, BaseCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
import config

from ai.environment import ClashRoyaleEnv  # Uses the fixed version


class TensorboardCallback(BaseCallback):
    """
    Custom callback for logging additional metrics to tensorboard
    """
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.tower_damage_dealt = []
        self.tower_damage_taken = []
        self.wins = 0
        self.losses = 0
        self.total_episodes = 0
    
    def _on_step(self) -> bool:
        # Log on episode end
        if self.locals.get('dones')[0]:
            info = self.locals.get('infos')[0]
            
            self.total_episodes += 1
            
            # Get episode stats
            episode_reward = info.get('episode_reward', 0)
            episode_length = info.get('episode_steps', 0)
            
            # Tower health stats
            enemy_health = info.get('enemy_tower_health', 300)
            own_health = info.get('own_tower_health', 300)
            
            damage_dealt = 300 - enemy_health
            damage_taken = 300 - own_health
            
            # Win/loss tracking
            match_state = info.get('match_state', 'unknown')
            if match_state == 'victory':
                self.wins += 1
            elif match_state == 'defeat':
                self.losses += 1
            
            # Log to tensorboard
            self.logger.record('episode/reward', episode_reward)
            self.logger.record('episode/length', episode_length)
            self.logger.record('episode/damage_dealt', damage_dealt)
            self.logger.record('episode/damage_taken', damage_taken)
            self.logger.record('episode/own_health_remaining', own_health)
            self.logger.record('episode/enemy_health_remaining', enemy_health)
            self.logger.record('episode/wins', self.wins)
            self.logger.record('episode/losses', self.losses)
            self.logger.record('episode/win_rate', self.wins / self.total_episodes if self.total_episodes > 0 else 0)
            self.logger.record('episode/action_success_rate', info.get('action_success_rate', 0))
            
            # Print progress
            if self.total_episodes % 10 == 0:
                win_rate = self.wins / self.total_episodes if self.total_episodes > 0 else 0
                print(f"\n{'='*70}")
                print(f"Episode {self.total_episodes}")
                print(f"{'='*70}")
                print(f"Reward: {episode_reward:.2f}")
                print(f"Length: {episode_length} steps")
                print(f"Damage dealt: {damage_dealt:.0f}/300")
                print(f"Damage taken: {damage_taken:.0f}/300")
                print(f"Win rate: {win_rate:.2%} ({self.wins}W / {self.losses}L)")
                print(f"Action success: {info.get('action_success_rate', 0):.1%}")
                print(f"{'='*70}\n")
        
        return True


def make_env(rank=0, render_mode=None):
    """
    Create a single environment
    
    Args:
        rank: Unique ID for the environment
        render_mode: 'human' for visualization, None for training
    """
    def _init():
        env = ClashRoyaleEnv(
            device=config.ADB_DEVICE,
            action_type='grid',
            include_pixels=False,
            reward_shaping=True,
            render_mode=render_mode
        )
        # Wrap with Monitor for episode statistics
        env = Monitor(env, filename=None, allow_early_resets=True)
        return env
    return _init


def train(
    total_timesteps=1_000_000,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    save_freq=10000,
    eval_freq=5000,
    eval_episodes=5,
    continue_training=None,
    log_dir='logs',
    tensorboard_log='tensorboard_logs',
    model_dir='models'
):
    """
    Train the Clash Royale RL agent
    
    Args:
        total_timesteps: Total training steps
        learning_rate: Learning rate for optimizer
        n_steps: Number of steps to collect before update
        batch_size: Minibatch size for training
        n_epochs: Number of epochs for each update
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        clip_range: PPO clipping parameter
        ent_coef: Entropy coefficient (exploration)
        vf_coef: Value function coefficient
        max_grad_norm: Gradient clipping
        save_freq: Save checkpoint every N steps
        eval_freq: Evaluate every N steps
        eval_episodes: Number of episodes for evaluation
        continue_training: Path to existing model to continue training
        log_dir: Directory for logs
        tensorboard_log: Directory for tensorboard logs
        model_dir: Directory to save models
    """
    
    # Create directories
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"clash_royale_{timestamp}"
    
    print("\n" + "="*70)
    print("CLASH ROYALE RL TRAINING")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Steps per update: {n_steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Save frequency: {save_freq}")
    print(f"  Run name: {run_name}")
    print(f"\nDirectories:")
    print(f"  Logs: {log_dir}")
    print(f"  Tensorboard: {tensorboard_log}/{run_name}")
    print(f"  Models: {model_dir}")
    
    if continue_training:
        print(f"\n🔄 Continuing from: {continue_training}")
    
    print("="*70 + "\n")
    
    # Create training environment
    print("Creating training environment...")
    env = DummyVecEnv([make_env(rank=0)])
    env = VecMonitor(env, filename=os.path.join(log_dir, run_name))
    
    # Create evaluation environment
    print("Creating evaluation environment...")
    eval_env = DummyVecEnv([make_env(rank=1)])
    
    # Define policy architecture
    policy_kwargs = dict(
        net_arch=dict(
            pi=[256, 256],  # Actor network
            vf=[256, 256]   # Critic network
        ),
        activation_fn=torch.nn.ReLU
    )
    
    # Create or load model
    if continue_training and os.path.exists(continue_training):
        print(f"Loading existing model: {continue_training}")
        model = PPO.load(
            continue_training,
            env=env,
            tensorboard_log=tensorboard_log,
            device='auto'
        )
        # Update learning rate if needed
        model.learning_rate = learning_rate
    else:
        print("Creating new PPO model...")
        model = PPO(
            policy='MultiInputPolicy',
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=tensorboard_log,
            device='auto'  # Will use MPS on M4 Mac
        )
    
    print(f"\n✅ Model created")
    print(f"   Device: {model.device}")
    print(f"   Policy: {model.policy}")
    
    # Create callbacks
    callbacks = []
    
    # Checkpoint callback - save model periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=os.path.join(model_dir, run_name),
        name_prefix='checkpoint',
        save_replay_buffer=False,
        save_vecnormalize=False
    )
    callbacks.append(checkpoint_callback)
    
    # Evaluation callback - evaluate and save best model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(model_dir, run_name),
        log_path=os.path.join(log_dir, run_name),
        eval_freq=eval_freq,
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False
    )
    callbacks.append(eval_callback)
    
    # Custom tensorboard callback
    tensorboard_callback = TensorboardCallback()
    callbacks.append(tensorboard_callback)
    
    callback = CallbackList(callbacks)
    
    # Start training
    print("\n" + "="*70)
    print("🚀 STARTING TRAINING")
    print("="*70)
    print("\nMonitor progress with:")
    print(f"  tensorboard --logdir {tensorboard_log}")
    print("\nPress Ctrl+C to stop training and save\n")
    print("="*70 + "\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=run_name,
            progress_bar=True
        )
        
        # Save final model
        final_model_path = os.path.join(model_dir, f"{run_name}_final.zip")
        model.save(final_model_path)
        print(f"\n✅ Training completed!")
        print(f"   Final model saved: {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        
        # Save interrupted model
        interrupted_model_path = os.path.join(model_dir, f"{run_name}_interrupted.zip")
        model.save(interrupted_model_path)
        print(f"   Model saved: {interrupted_model_path}")
    
    finally:
        # Cleanup
        env.close()
        eval_env.close()
        
        # Print final statistics
        print("\n" + "="*70)
        print("TRAINING SUMMARY")
        print("="*70)
        print(f"Episodes completed: {tensorboard_callback.total_episodes}")
        print(f"Wins: {tensorboard_callback.wins}")
        print(f"Losses: {tensorboard_callback.losses}")
        win_rate = tensorboard_callback.wins / tensorboard_callback.total_episodes if tensorboard_callback.total_episodes > 0 else 0
        print(f"Win rate: {win_rate:.2%}")
        print("="*70 + "\n")
        
        print("📊 View training progress:")
        print(f"   tensorboard --logdir {tensorboard_log}")
        print("\n📁 Models saved in:")
        print(f"   {os.path.join(model_dir, run_name)}/")


def main():
    """Main training entry point"""
    parser = argparse.ArgumentParser(description='Train Clash Royale RL Agent')
    
    # Training parameters
    parser.add_argument('--timesteps', type=int, default=1_000_000,
                       help='Total training timesteps (default: 1M)')
    parser.add_argument('--learning-rate', type=float, default=3e-4,
                       help='Learning rate (default: 3e-4)')
    parser.add_argument('--n-steps', type=int, default=2048,
                       help='Steps before each update (default: 2048)')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size (default: 64)')
    parser.add_argument('--n-epochs', type=int, default=10,
                       help='Epochs per update (default: 10)')
    
    # Saving/loading
    parser.add_argument('--save-freq', type=int, default=10000,
                       help='Save checkpoint every N steps (default: 10000)')
    parser.add_argument('--eval-freq', type=int, default=5000,
                       help='Evaluate every N steps (default: 5000)')
    parser.add_argument('--continue', dest='continue_training', type=str,
                       help='Path to existing model to continue training')
    
    # Directories
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Log directory (default: logs)')
    parser.add_argument('--tensorboard-log', type=str, default='tensorboard_logs',
                       help='Tensorboard log directory (default: tensorboard_logs)')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Model save directory (default: models)')
    
    # Quick training presets
    parser.add_argument('--quick-test', action='store_true',
                       help='Quick test mode (10k steps, frequent saves)')
    parser.add_argument('--long-training', action='store_true',
                       help='Long training mode (10M steps)')
    
    args = parser.parse_args()
    
    # Apply presets
    if args.quick_test:
        print("🔬 Quick test mode enabled")
        args.timesteps = 10_000
        args.save_freq = 2_000
        args.eval_freq = 2_000
    
    if args.long_training:
        print("🏋️ Long training mode enabled")
        args.timesteps = 10_000_000
    
    # Start training
    train(
        total_timesteps=args.timesteps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        save_freq=args.save_freq,
        eval_freq=args.eval_freq,
        continue_training=args.continue_training,
        log_dir=args.log_dir,
        tensorboard_log=args.tensorboard_log,
        model_dir=args.model_dir
    )


if __name__ == "__main__":
    main()