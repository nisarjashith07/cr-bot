"""
Professional Game Logger for Clash Royale Autonomous AI Agent
Outputs structured, presentation-ready logs to both console and disk.
Strictly free of emojis for academic and professional presentation slides.
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List


class GameLogger:
    """
    Structured logger that writes presentation-ready text to standard output
    and simultaneously appends clean records to logs/game_logs.txt.
    """

    def __init__(self, log_dir: str = "logs", log_filename: str = "game_logs.txt"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / log_filename
        
        # Write initial session divider
        self._write_file(f"\n{'='*80}\nSESSION LOG INITIALIZED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*80}\n")

    def _write_file(self, text: str):
        """Append line to the log file."""
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass

    def log(self, message: str, level: str = "INFO"):
        """General timestamped log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] [{level.upper()}] {message}"
        print(formatted)
        self._write_file(formatted)

    def action(self, card_name: str, cost: int, elixir_before: int, grid_row: int, grid_col: int):
        """Log a tactical card deployment."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        elixir_after = max(0, elixir_before - cost)
        formatted = (
            f"[{timestamp}] [ACTION] Deploy: {card_name.upper()} "
            f"(Cost: {cost} | Elixir: {elixir_before} -> {elixir_after}) "
            f"-> Target: Grid(Row: {grid_row:02d}, Col: {grid_col:02d})"
        )
        print(formatted)
        self._write_file(formatted)

    def damage_event(self, target: str, damage_pct: float, remaining_pct: float, reward: float):
        """Log tower damage dealt or sustained."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        target_str = "ENEMY TOWER" if "enemy" in target.lower() else "FRIENDLY TOWER"
        sign = "+" if reward >= 0 else ""
        formatted = (
            f"[{timestamp}] [DAMAGE] {target_str} ({target}) took {damage_pct:.1f}% damage "
            f"(Remaining: {remaining_pct:.1f}%) | Reward: {sign}{reward:.1f}"
        )
        print(formatted)
        self._write_file(formatted)

    def defense_event(self, troops_killed: int, efficiency_mult: float, reward: float):
        """Log troop elimination during defensive counter."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        sign = "+" if reward >= 0 else ""
        formatted = (
            f"[{timestamp}] [DEFENSE] Neutralized {troops_killed} enemy troop(s) "
            f"(Efficiency Multiplier: {efficiency_mult:.2f}x) | Reward: {sign}{reward:.1f}"
        )
        print(formatted)
        self._write_file(formatted)

    def tactical_penalty(self, penalty_type: str, detail: str, penalty_val: float):
        """Log reward penalties (overcommit, card spam, defenselessness)."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = (
            f"[{timestamp}] [PENALTY] {penalty_type.upper()}: {detail} "
            f"| Reward: {penalty_val:.1f}"
        )
        print(formatted)
        self._write_file(formatted)

    def match_header(self, match_num: int):
        """Print presentation-ready match start header."""
        header = (
            f"\n{'='*80}\n"
            f"MATCH #{match_num} EXECUTION STARTED\n"
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{'='*80}"
        )
        print(header)
        self._write_file(header)

    def match_summary(self, match_num: int, steps: int, outcome: str, total_reward: float,
                      enemy_damage: float, own_damage: float, cards_played: int,
                      unique_cards: List[str]):
        """Generate structured presentation-ready match summary box."""
        duration_sec = steps / 15.0  # approximate 15 decisions/sec
        outcome_str = outcome.upper()
        cards_str = ", ".join(unique_cards) if unique_cards else "None"
        sign = "+" if total_reward >= 0 else ""

        summary = (
            f"\n{'='*80}\n"
            f"MATCH SUMMARY: MATCH #{match_num}\n"
            f"{'='*80}\n"
            f"Timestamp:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Outcome:            {outcome_str}\n"
            f"Steps Executed:     {steps} steps (~{duration_sec:.1f} seconds)\n"
            f"Total Reward:       {sign}{total_reward:.2f}\n"
            f"{'-'*80}\n"
            f"TOWER HEALTH & DAMAGE:\n"
            f"  Damage Dealt:     {enemy_damage:.1f}% / 300.0%\n"
            f"  Damage Taken:     {own_damage:.1f}% / 300.0%\n"
            f"  Damage Delta:     {enemy_damage - own_damage:+.1f}%\n"
            f"{'-'*80}\n"
            f"TACTICAL EXECUTION:\n"
            f"  Cards Deployed:   {cards_played}\n"
            f"  Unique Cards:     {len(unique_cards)} ({cards_str})\n"
            f"{'='*80}\n"
        )
        print(summary)
        self._write_file(summary)

    def training_progress(self, current_match: int, total_matches: int, wins: int,
                          losses: int, total_steps: int, avg_reward: float):
        """Print clean training progress block."""
        win_rate = (wins / current_match) * 100.0 if current_match > 0 else 0.0
        progress = (
            f"\n{'-'*80}\n"
            f"TRAINING PROGRESS REPORT: {current_match}/{total_matches} MATCHES\n"
            f"{'-'*80}\n"
            f"Record:             {wins} Wins / {losses} Losses (Win Rate: {win_rate:.1f}%)\n"
            f"Total Steps:        {total_steps:,}\n"
            f"Average Reward:     {avg_reward:.2f}\n"
            f"{'-'*80}\n"
        )
        print(progress)
        self._write_file(progress)


# Global singleton instance for easy import across modules
game_logger = GameLogger()
