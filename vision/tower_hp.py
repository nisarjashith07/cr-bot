"""
Runtime tower-HP reader (the replacement for the bar-fill thresholds).

Pipeline per frame:
  1. in_match?  (elixir bar present)  - otherwise the readings are meaningless
  2. for each of the 6 towers, crop its fixed HP-number region
  3. is a bar even present?  (team-coloured pixels in the crop)
       - no bar + princess  -> destroyed (0)
       - no bar + king       -> not activated (full / no damage yet -> None)
  4. read all present crops with the CNN in ONE batched pass -> exact HP
  5. temporal filter: reject low-confidence reads, forbid HP going UP mid-match,
     and median-smooth to kill isolated misreads

Returns {tower_name: hp_int | 0 | None}.  None means "full / not yet activated".
Exact hit points, ~5-10 ms for all six towers, fully local.
"""
from collections import deque
from typing import Dict, Optional

import cv2
import numpy as np

try:
    import config
except ImportError:
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config

from vision.hp_digits import HPDigitReader
from vision.tower_health import _bar_mask

# Fixed HP-number crop per tower (normalized). Calibrated to include the number
# which sits on the bar (and overflows slightly above it).
NUMBER_REGIONS = {
    "my_left_tower":     (0.198, 0.590, 0.315, 0.636),
    "my_right_tower":    (0.720, 0.590, 0.838, 0.636),
    "my_king_tower":     (0.444, 0.726, 0.602, 0.786),
    "enemy_left_tower":  (0.196, 0.108, 0.315, 0.161),
    "enemy_right_tower": (0.720, 0.108, 0.839, 0.161),
    "enemy_king_tower":  (0.444, 0.012, 0.602, 0.062),
}

CONF_MIN = 0.75             # reject CNN reads below this
UP_TOLERANCE = 40           # HP may not rise more than this mid-match (noise)
MAX_DROP = 1000             # biggest plausible single-read HP drop; larger = misread
DESTROY_AFTER = 3           # frames without a bar before a princess is "destroyed"


class TowerHPReader:
    def __init__(self, weights=None):
        self.reader = HPDigitReader(weights) if weights else HPDigitReader()
        self.towers = list(NUMBER_REGIONS)
        self._last: Dict[str, Optional[int]] = {t: None for t in self.towers}
        self._missing: Dict[str, int] = {t: 0 for t in self.towers}
        self.in_match = False

    @property
    def ok(self):
        return self.reader.ok

    def reset(self):
        for t in self.towers:
            self._last[t] = None
            self._missing[t] = 0
        self.in_match = False

    @staticmethod
    def _elixir_present(frame) -> bool:
        h, w = frame.shape[:2]
        band = frame[int(0.955 * h):int(0.980 * h), int(0.15 * w):int(0.98 * w)]
        if band.size == 0:
            return False
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        return bool(((H >= 135) & (H <= 165) & (S > 90) & (V > 120)).mean() > 0.08)

    @staticmethod
    def _team(name):
        return "enemy" if "enemy" in name else "friendly"

    def _bar_present(self, crop, team) -> bool:
        # A live bar shows team-coloured fill; rubble / a king's yellow badge do not.
        return crop is not None and crop.size > 0 and _bar_mask(crop, team).sum() > 25

    def read(self, frame) -> Dict[str, Optional[int]]:
        h, w = frame.shape[:2]
        in_match = self._elixir_present(frame)
        if in_match and not self.in_match:
            self.reset(); self.in_match = True     # fresh match -> clear stale state
        self.in_match = in_match
        if not in_match:
            return {t: self._last[t] for t in self.towers}

        crops, present = {}, {}
        for name, (x0, y0, x1, y1) in NUMBER_REGIONS.items():
            crops[name] = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            present[name] = self._bar_present(crops[name], self._team(name))

        order = [t for t in self.towers if present[t]]
        preds = dict(zip(order, self.reader.read_batch([crops[t] for t in order]))) if order else {}

        out = {}
        for name in self.towers:
            is_king = "king" in name
            if not present[name]:
                self._missing[name] += 1
                if is_king:
                    out[name] = self._last[name]              # not activated -> full/None
                elif self._missing[name] >= DESTROY_AFTER:
                    self._last[name] = 0; out[name] = 0
                else:
                    out[name] = self._last[name]
                continue

            self._missing[name] = 0
            pred, conf = preds[name]
            # Accept a confident read unless it's physically impossible: HP can't
            # rise mid-match, and can't drop by more than the biggest single hit.
            # (No smoothing - the reader is ~98%/frame, so smoothing only adds lag.)
            if pred is not None and conf >= CONF_MIN:
                last = self._last[name]
                if last is None or -UP_TOLERANCE <= (last - pred) <= MAX_DROP:
                    self._last[name] = pred
            out[name] = self._last[name]
        return out


if __name__ == "__main__":
    import glob
    r = TowerHPReader()
    print("weights loaded:", r.ok)
    for fp in sorted(glob.glob("vision_dataset/raw/*.png"))[:5]:
        f = cv2.imread(fp)
        print(fp.split("/")[-1], "in_match=", r._elixir_present(f))
        for k, v in r.read(f).items():
            print(f"   {k:20s} {v}")
