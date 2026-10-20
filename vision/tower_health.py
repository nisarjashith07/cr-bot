"""
Bar-fill Tower Health Detector
==============================
Replaces the old OCR-of-tiny-digits approach, which routinely misread tower HP
(e.g. 1606 -> 606, 1226 -> 26). A single dropped digit looked like ~1000 damage
in one frame, which blew up the RL reward by tens of thousands of points.

Instead we read the *health bar* itself:

  - Each tower has a coloured HP bar: BLUE for your towers, PINK/RED for enemy.
  - Bars deplete right-to-left, so the RIGHTMOST coloured column of the bar is
    the fill level.
  - The white HP number only occludes the far-left of the bar, so it never
    hides the fill edge (until the tower is nearly dead, which floors the
    reading at ~20% -- destruction is detected by bar *absence* instead).

Output is a health PERCENT (0-100) per tower, which is exactly what the reward
function wants. It degrades gracefully (81% vs 84%) instead of catastrophically.

Robustness features:
  - median smoothing over recent frames
  - monotonic guard: tower health cannot INCREASE during a match (any upward
    jump is noise), so a single bad frame cannot manufacture fake damage
  - occlusion tolerance: a troop walking over a bar makes it vanish for a frame
    or two; we hold the last value and only declare "destroyed" after the bar
    has been missing for several consecutive frames
  - king towers only show a bar once "activated" (damaged / after a princess
    tower falls), so an absent king bar means FULL, not destroyed

Run standalone to validate/calibrate against saved frames:
    python3 vision/tower_health.py --frames path/to/frames/ --annotate
"""

from collections import deque
from typing import Dict, Optional

import cv2
import numpy as np

try:
    import config
except ImportError:  # allow running from inside vision/
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config


# How many consecutive bar-less frames before we call a princess tower destroyed
DESTROYED_AFTER_MISSING_FRAMES = 8
# Frames of history used for median smoothing
SMOOTHING_WINDOW = 5


def _bar_mask(crop_bgr: np.ndarray, team: str) -> np.ndarray:
    """Boolean mask of 'this pixel is HP-bar colour' for the given team."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros((1, 1), dtype=bool)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if team == "enemy":
        # The enemy bar is a bright PINK/MAGENTA (hue ~162-179).
        # We exclude low-hue red (h <= 8) to avoid false matches with red roofs/arena floor.
        return (h >= 162) & (h <= 179) & (s > 100) & (v > 110)
    # friendly: blue/cyan health bar
    return (h >= 98) & (h <= 124) & (s > 90) & (v > 110)


def locate_king_bar(crop_bgr: np.ndarray, team: str) -> Optional[int]:
    """Find the row (within a tall search band) where the king's bar sits."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    mask = _bar_mask(crop_bgr, team)
    row_counts = mask.sum(axis=1)
    best = int(row_counts.argmax())
    if row_counts[best] < 0.10 * mask.shape[1]:
        return None
    return best


def measure_fill(crop_bgr: np.ndarray, team: str) -> Optional[float]:
    """
    Fill % of a health bar, robust to bar border, white HP digits, and tower roofs.

    Key improvements:
      1. Peak Row Isolation: Finds the row with maximum bar color density and
         expands vertically only across contiguous rows belonging to the bar
         (typically 8-16 px tall). This completely prevents tower roofs, crowns,
         or crystals from artificially inflating the band height.
      2. White Digit Tolerance: White HP text (e.g., '2030', '1146') drawn over
         the bar has high brightness (V > 180) and low saturation (S < 70).
         Within the isolated bar band, columns covered by white text are counted
         as filled, and gap bridging prevents premature termination.
      3. Contiguous run measurement: Reads the filled length relative to track width.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if w < 4:
        return None

    color_mask = _bar_mask(crop_bgr, team)
    row_sums = color_mask.sum(axis=1)

    min_row_px = max(6, int(0.08 * w))
    if row_sums.max() < min_row_px:
        return None

    # 1. Locate peak row with highest bar color concentration
    peak_row = int(row_sums.argmax())

    # 2. Expand vertically across contiguous bar rows
    r0 = peak_row
    while r0 > 0 and row_sums[r0 - 1] >= 0.25 * row_sums[peak_row]:
        r0 -= 1
    r1 = peak_row
    while r1 < len(row_sums) - 1 and row_sums[r1 + 1] >= 0.25 * row_sums[peak_row]:
        r1 += 1

    bar_h = r1 - r0 + 1
    if bar_h < 2:
        return None

    # 3. Bar band and white HP digit detection
    bar_crop = crop_bgr[r0:r1 + 1, :]
    band_color = color_mask[r0:r1 + 1, :]

    hsv_bar = cv2.cvtColor(bar_crop, cv2.COLOR_BGR2HSV)
    white_text = (hsv_bar[:, :, 1] < 70) & (hsv_bar[:, :, 2] > 180)
    combined_mask = band_color | white_text

    col_color = band_color.sum(axis=0)
    col_comb = combined_mask.sum(axis=0)
    filled = (col_color >= 0.35 * bar_h) | (col_comb >= 0.50 * bar_h)

    idx = np.where(filled)[0]
    if idx.size < 2:
        return None

    # 4. Measure fill from first column, bridging digits and anti-aliasing
    gap_tol = max(8, int(0.25 * w))
    start = int(idx[0])
    end = start
    gap = 0
    for c in range(start + 1, w):
        if filled[c]:
            end = c
            gap = 0
        else:
            gap += 1
            if gap > gap_tol:
                break

    return float((end + 1) / w) * 100.0


def _measure_fill_rightmost(crop_bgr: np.ndarray, team: str) -> Optional[float]:
    """Raw fill measurement for one bar region."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    mask = _bar_mask(crop_bgr, team)
    cols = np.where(mask.any(axis=0))[0]
    if cols.size < 2:
        return None
    return float((cols.max() + 1) / mask.shape[1]) * 100.0


class BarTowerHealthDetector:
    """Reads all six tower healths as percentages from a game frame."""

    def __init__(self, regions: Optional[Dict[str, tuple]] = None, smooth: bool = True):
        self.regions = regions or config.TOWER_HEALTH_REGIONS
        self.smooth = smooth
        self._history: Dict[str, deque] = {k: deque(maxlen=SMOOTHING_WINDOW) for k in self.regions}
        self._last: Dict[str, Optional[float]] = {k: None for k in self.regions}
        self._missing: Dict[str, int] = {k: 0 for k in self.regions}
        self._king_activated: Dict[str, bool] = {k: False for k in self.regions}
        self._king_row: Dict[str, Optional[int]] = {k: None for k in self.regions}
        self.in_match: bool = False

    def reset(self):
        """Call at the start of every match to reset history and monotonic state."""
        for k in self.regions:
            self._history[k].clear()
            self._last[k] = None
            self._missing[k] = 0
            self._king_activated[k] = False
            self._king_row[k] = None
        self.in_match = False

    @staticmethod
    def _team_of(tower_name: str) -> str:
        return "enemy" if "enemy" in tower_name else "friendly"

    @staticmethod
    def _in_match(frame: np.ndarray) -> bool:
        """
        True during match gameplay.

        Detects the bottom elixir UI bar: either filled with magenta elixir OR
        containing the dark-blue/navy empty track slot. This avoids false negative
        drops at 0 elixir while cleanly rejecting main menus and crown victory screens.
        """
        h, w = frame.shape[:2]
        band = frame[int(0.955 * h):int(0.985 * h), int(0.25 * w):int(0.96 * w)]
        if band.size == 0:
            return False
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        magenta = (H >= 135) & (H <= 170) & (S > 80) & (V > 100)
        navy_track = (H >= 100) & (H <= 130) & (S > 50) & (V > 25) & (V < 180)
        return bool((magenta | navy_track).mean() > 0.08)

    def read(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Return {tower_name: health_percent 0-100} for all six towers.
        """
        h, w = frame.shape[:2]

        in_match = self._in_match(frame)

        # Auto-reset on entering a match
        if in_match and not self.in_match:
            for k in self.regions:
                self._history[k].clear()
                self._last[k] = None
                self._missing[k] = 0
                self._king_activated[k] = False
                self._king_row[k] = None

        self.in_match = in_match
        if not in_match:
            return {k: (v if v is not None else 100.0) for k, v in self._last.items()}

        out: Dict[str, float] = {}

        for name, (x0, y0, x1, y1) in self.regions.items():
            is_king = "king" in name
            team = self._team_of(name)

            X0, Y0 = max(0, int(x0 * w)), max(0, int(y0 * h))
            X1, Y1 = min(w, int(x1 * w)), min(h, int(y1 * h))
            crop = frame[Y0:Y1, X0:X1] if (X1 > X0 and Y1 > Y0) else None

            raw = measure_fill(crop, team) if crop is not None else None

            if raw is None:
                self._missing[name] += 1
                if is_king and not self._king_activated[name]:
                    # King towers only show a bar once activated -> absent means full HP
                    value = 100.0
                elif self._missing[name] >= DESTROYED_AFTER_MISSING_FRAMES:
                    # Missing for multiple consecutive frames -> tower is destroyed
                    value = 0.0
                else:
                    # Momentary occlusion (troops/spells) -> hold last known health
                    value = self._last[name] if self._last[name] is not None else 100.0
            else:
                self._missing[name] = 0
                if is_king:
                    self._king_activated[name] = True

                # Calibration scaling: map full track extent to 100%
                # King bars span 82% of crop width; Princess bars span 96% of crop width
                full_calib = 82.0 if is_king else 96.0
                scaled = (raw / full_calib) * 100.0

                # Undamaged tower clamp: bars near full (>= 94%) are 100.0%
                if scaled >= 94.0:
                    scaled = 100.0

                if self.smooth:
                    self._history[name].append(scaled)
                    current_est = float(np.median(self._history[name]))
                else:
                    current_est = scaled

                # Monotonic guard with deadband:
                # Discard micro-fluctuations < 2.5% to completely eliminate false downward ratcheting
                last_val = self._last[name]
                if last_val is None:
                    value = current_est
                else:
                    drop = last_val - current_est
                    if drop < 2.5:
                        # Pure optical noise/jitter - hold last solid reading
                        value = last_val
                    else:
                        # Genuine damage event
                        value = min(last_val, current_est)

            value = float(max(0.0, min(100.0, value)))
            self._last[name] = value
            out[name] = round(value, 1)

        return out


# ---------------------------------------------------------------------------
# Standalone validation / calibration
# ---------------------------------------------------------------------------
def _annotate(frame: np.ndarray, healths: Dict[str, float], regions) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    for name, (x0, y0, x1, y1) in regions.items():
        col = (0, 0, 255) if "enemy" in name else (0, 255, 0)
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        cv2.rectangle(vis, (X0, Y0), (X1, Y1), col, 2)
        short = name.replace("_tower", "").replace("enemy_", "e_").replace("my_", "")
        cv2.putText(vis, f"{short} {healths.get(name, -1):.0f}%", (X0, Y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return vis


def main():
    import argparse
    import glob
    import os

    ap = argparse.ArgumentParser(description="Validate bar-fill tower health on saved frames")
    ap.add_argument("--frames", required=True, help="directory of frame images (or a single image)")
    ap.add_argument("--annotate", action="store_true", help="write *_annotated.png next to each frame")
    args = ap.parse_args()

    paths = ([args.frames] if os.path.isfile(args.frames)
             else sorted(glob.glob(os.path.join(args.frames, "*.png"))
                         + glob.glob(os.path.join(args.frames, "*.jpg"))))
    if not paths:
        print(f"No frames found in {args.frames}")
        return

    det = BarTowerHealthDetector()
    names = list(det.regions)
    header = "frame".ljust(14) + "".join(
        f"{n.replace('_tower','').replace('enemy_','e').replace('my_','m'):>8}" for n in names)
    print(header)
    print("-" * len(header))

    for p in paths:
        frame = cv2.imread(p)
        if frame is None:
            continue
        hp = det.read(frame)
        print(os.path.basename(p)[:13].ljust(14)
              + "".join(f"{hp[n]:>8.0f}" for n in names))
        if args.annotate:
            out = os.path.splitext(p)[0] + "_annotated.png"
            cv2.imwrite(out, _annotate(frame, hp, det.regions))


if __name__ == "__main__":
    main()
