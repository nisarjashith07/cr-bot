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
DESTROYED_AFTER_MISSING_FRAMES = 3
# Frames of history used for median smoothing
SMOOTHING_WINDOW = 5


def _bar_mask(crop_bgr: np.ndarray, team: str) -> np.ndarray:
    """Boolean mask of 'this pixel is HP-bar colour' for the given team."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if team == "enemy":
        # The enemy bar is a bright PINK/MAGENTA (hue ~165-180). Deliberately do
        # NOT include the low-hue red end (h <= 8): that range matches the red
        # tower structures and the orange arena floor, which made an undamaged
        # enemy king read 81% instead of 100%. Measured on live frames, the real
        # bar sits at hue 173-177, so h >= 160 isolates it cleanly.
        return (h >= 160) & (s > 130) & (v > 140)
    # friendly: blue/cyan
    return (h >= 100) & (h <= 122) & (s > 120) & (v > 140)


def locate_king_bar(crop_bgr: np.ndarray, team: str) -> Optional[int]:
    """
    Find the row (within a tall search band) where the king's bar sits.

    Only reliable while the bar is reasonably full - which is exactly when a
    king first activates (activation happens at full HP). We require a wide run
    of bar colour so the king's dull-red robe / crown (a few stray pixels per
    row) can't be mistaken for the bar. Returns the row offset, or None.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    mask = _bar_mask(crop_bgr, team)
    row_counts = mask.sum(axis=1)
    best = int(row_counts.argmax())
    # An undamaged king's robe/crown yields <3% of the band width in pink per
    # row, so 12% cleanly rejects it while still locking onto a king that is
    # already down to ~12% HP when we first see it.
    if row_counts[best] < 0.12 * mask.shape[1]:
        return None
    return best


def measure_fill(crop_bgr: np.ndarray, team: str) -> Optional[float]:
    """
    Fill % of a health bar, robust to the bar's border and HP number.

    A depleted bar is NOT empty of colour: it has a thin coloured border all
    the way around, and the white HP number has a coloured outline. A naive
    "rightmost coloured pixel" reads ~100% until the tower is destroyed, because
    that border sits at the far-right end of the empty track. (That was the
    "stuck at 100% then jumps to 0" bug.)

    So we measure the FILLED portion, which is a solid block of colour spanning
    most of the bar's height, contiguous from the left. We:
      1. find the bar's rows (rows with a wide coloured run),
      2. mark columns "filled" only if colour covers most of the bar height
         (border-only columns have just 2-4 px; the number's outline is detached
         from the fill by empty columns),
      3. take the contiguous filled run from the left edge; its right end is the
         fill level.
    Region must be calibrated to the bar TRACK (0% at left edge, 100% at right),
    excluding the level badge.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    mask = _bar_mask(crop_bgr, team)
    h, w = mask.shape
    if w < 4:
        return None
    # rows belonging to the bar: a coloured run spanning a good part of the width
    row_wide = mask.sum(axis=1) > 0.20 * w
    bar_rows = np.where(row_wide)[0]
    if bar_rows.size == 0:
        return None
    r0, r1 = bar_rows.min(), bar_rows.max()
    bar_h = r1 - r0 + 1
    col_count = mask[r0:r1 + 1].sum(axis=0)
    filled = col_count >= 0.5 * bar_h            # solid through most of bar height
    idx = np.where(filled)[0]
    if idx.size < 2:
        return None
    # contiguous run from the first filled column, tolerating small AA gaps
    gap_tol = max(2, int(0.04 * w))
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
    """
    Raw fill measurement for one bar region.

    The region must be calibrated to span exactly the bar's 0% -> 100% extent.
    Returns percent 0-100, or None if no bar colour is present at all.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    mask = _bar_mask(crop_bgr, team)
    cols = np.where(mask.any(axis=0))[0]
    if cols.size < 2:  # nothing there (destroyed, occluded, or king not active)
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
        # Locked bar row (px offset within the search band) for king towers,
        # found the first time the king is seen activated.
        self._king_row: Dict[str, Optional[int]] = {k: None for k in self.regions}
        # False when the last frame had no health bars at all (menu / end screen)
        self.in_match: bool = False

    def reset(self):
        """Call at the start of every match, or the monotonic guard will pin
        health at the previous match's final values."""
        for k in self.regions:
            self._history[k].clear()
            self._last[k] = None
            self._missing[k] = 0
            self._king_row[k] = None
        self.in_match = False

    @staticmethod
    def _team_of(tower_name: str) -> str:
        return "enemy" if "enemy" in tower_name else "friendly"

    @staticmethod
    def _in_match(frame: np.ndarray) -> bool:
        """
        True only during actual gameplay.

        We look for the elixir bar (a wide band of magenta pips along the
        bottom). It is present every frame of a match and absent everywhere
        else. This is far more reliable than "are any tower bars visible":
        the Victory/Defeat screen shows large red and blue CROWNS that land in
        the tower-health regions and otherwise look exactly like bars, which
        used to make the detector read garbage off the win screen.
        """
        h, w = frame.shape[:2]
        band = frame[int(0.955 * h):int(0.980 * h), int(0.15 * w):int(0.98 * w)]
        if band.size == 0:
            return False
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        magenta = (H >= 135) & (H <= 165) & (S > 90) & (V > 120)
        return bool(magenta.mean() > 0.08)  # match ~0.43, menu/win < 0.01

    def read(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Return {tower_name: health_percent 0-100} for all six towers.

        Check `self.in_match` after calling: when it is False the frame had no
        health bars anywhere (menu, match-end screen, loading), and the returned
        values are stale hold-overs that must NOT be fed to the reward function.
        """
        h, w = frame.shape[:2]

        # Are we actually in a match? (elixir bar present -> yes). On menus and
        # the Victory/Defeat screen this is False, so we never read tower health
        # off crown graphics or decay towers to 0% on a menu.
        in_match = self._in_match(frame)

        # Auto-reset on ENTERING a match. Without this, the monotonic guard
        # below clamps a fresh full-health match down to the PREVIOUS match's
        # final (often destroyed = 0%) values, because _last never cleared.
        if in_match and not self.in_match:
            for k in self.regions:
                self._history[k].clear()
                self._last[k] = None
                self._missing[k] = 0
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

            if name == "enemy_king_tower":
                # Tall search band: locate the bar's row the first time the king
                # is activated (it activates at full HP, so it's easy to find),
                # lock that Y, then read fill from a thin slice there afterwards
                # (so a low-HP king with only a sliver of bar still reads right).
                if crop is None:
                    raw = None
                else:
                    if self._king_row[name] is None:
                        row = locate_king_bar(crop, team)
                        if row is not None:
                            self._king_row[name] = (Y0 + row) / h
                    if self._king_row[name] is not None:
                        ay = int(self._king_row[name] * h)
                        sl = frame[max(0, ay - 10): ay + 11, X0:X1]
                        raw = measure_fill(sl, team)
                    else:
                        raw = None
            else:
                raw = measure_fill(crop, team) if crop is not None else None

            if raw is None:
                # No bar visible this frame.
                self._missing[name] += 1
                if is_king:
                    # King bars only appear once activated -> absent means full.
                    value = self._last[name] if self._last[name] is not None else 100.0
                elif self._missing[name] >= DESTROYED_AFTER_MISSING_FRAMES:
                    value = 0.0  # gone for several frames -> destroyed
                else:
                    # probably a troop walking over the bar; hold last known
                    value = self._last[name] if self._last[name] is not None else 100.0
            else:
                self._missing[name] = 0
                if self.smooth:
                    self._history[name].append(raw)
                    value = float(np.median(self._history[name]))
                else:
                    value = raw
                # Monotonic guard: health never goes UP mid-match.
                if self._last[name] is not None:
                    value = min(value, self._last[name])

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
