"""
ADB-based input controller.

BACKGROUND OPERATION
--------------------
Every input here goes through `adb shell input ...`, which injects events
directly into Android's InputManager *inside* the emulator VM. That is
independent of the host window manager, so the BlueStacks window does NOT need
to be focused, topmost, or even visible. You can train while doing other work.

What used to force the window to the front:
  - Clash Royale is a TOUCH-ONLY game; it ignores Android hardware keycodes.
    Pressing "1".."4" only worked because BlueStacks' own key-mapping feature
    intercepts HOST keyboard input and converts it to synthetic taps. That
    layer lives outside Android, so it only fires when the BlueStacks window
    has host focus.
  - So `input keyevent` is useless for playing cards. We tap the card slots
    directly instead, which needs no key mapping and no focus.

COORDINATES
-----------
All taps are computed from the device's REAL resolution (queried via `wm size`)
using normalized 0-1 regions from config.py. Never hardcode pixel sizes: the
game renders portrait (e.g. 1440x2560), not the old 1280x720 landscape guess.
"""

import subprocess
import time
from typing import Optional, Tuple

import config


class ADBController:
    """Controls the Android device via ADB. Works with the window in background."""

    def __init__(self, device: str = None):
        self.device = device or config.ADB_DEVICE
        # Sensible fallback; overwritten by the real value in _get_screen_resolution()
        self.screen_width = 1440
        self.screen_height = 2560
        self._verify_connection()

    def _verify_connection(self):
        try:
            # Auto-connect first to be robust against dropped connections
            subprocess.run(["adb", "connect", self.device], capture_output=True, timeout=5)
            
            result = subprocess.run(
                ["adb", "devices"], capture_output=True, text=True, timeout=5
            )
            
            if self.device not in result.stdout:
                # Fallback to emulator-5554 if it's available and online
                if "emulator-5554\tdevice" in result.stdout:
                    self.device = "emulator-5554"
                else:
                    raise RuntimeError(
                        f"Device {self.device} not found in `adb devices`.\n"
                        f"  - Is the emulator running?\n"
                        f"  - Try: adb connect {self.device}\n"
                        f"  - Or set ADB_DEVICE in config.py to the id shown by `adb devices`."
                    )
            print(f"ADB connected to {self.device}")
            self._get_screen_resolution()
        except FileNotFoundError:
            raise RuntimeError("ADB not found. Install with: brew install android-platform-tools")
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"ADB connection failed: {e}")

    def _get_screen_resolution(self):
        """
        Determine the device's REAL rendered resolution.

        We read it from an actual screencap rather than `wm size`, because
        `wm size` reports the physical panel geometry, which is TRANSPOSED when
        the display is rotated. On this setup `wm size` says 2560x1440 while
        frames actually render 1440x2560 portrait - trusting it sent taps to
        mirrored coordinates (Battle -> Survey button).

        Taps must use the same coordinate space as the frames we analyse, so the
        frame is the authoritative source.
        """
        # Preferred: read the PNG header of a real screenshot (w,h at bytes 16..24)
        try:
            out = subprocess.run(
                ["adb", "-s", self.device, "exec-out", "screencap", "-p"],
                capture_output=True, timeout=10,
            )
            data = out.stdout
            if len(data) > 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
                w = int.from_bytes(data[16:20], "big")
                h = int.from_bytes(data[20:24], "big")
                if w > 0 and h > 0:
                    self.screen_width, self.screen_height = w, h
                    print(f"Screen resolution: {w}x{h} (from frame)")
                    return
        except Exception as e:
            print(f"Could not size from screencap ({e}); falling back to wm size")

        # Fallback: `wm size`, normalised to portrait since the game renders portrait
        try:
            result = subprocess.run(
                ["adb", "-s", self.device, "shell", "wm", "size"],
                capture_output=True, text=True, timeout=5,
            )
            text = result.stdout
            line = None
            for marker in ("Override size:", "Physical size:"):
                if marker in text:
                    line = text.split(marker)[1].strip().split()[0]
                    if marker == "Override size:":
                        break
            if line:
                w, h = map(int, line.split("x"))
                if w > h:  # rotated: Clash Royale renders portrait
                    w, h = h, w
                    print("Note: `wm size` was landscape; transposed to portrait.")
                self.screen_width, self.screen_height = w, h
                print(f"Screen resolution: {w}x{h} (from wm size)")
            else:
                print(f"Could not parse `wm size`; using {self.screen_width}x{self.screen_height}")
        except Exception as e:
            print(f"Could not get screen resolution: {e}")
            print(f"Using default: {self.screen_width}x{self.screen_height}")

    # ------------------------------------------------------------ primitives
    def _run(self, args, timeout=2.0) -> bool:
        try:
            subprocess.run(
                ["adb", "-s", self.device, "shell", "input"] + [str(a) for a in args],
                capture_output=True, timeout=timeout,
            )
            return True
        except Exception as e:
            print(f"input {' '.join(map(str, args))} failed: {e}")
            return False

    def tap(self, x: int, y: int, delay: float = 0.0) -> bool:
        """Tap absolute device pixel coordinates. Works in background."""
        x = int(max(0, min(x, self.screen_width - 1)))
        y = int(max(0, min(y, self.screen_height - 1)))
        ok = self._run(["tap", x, y])
        if delay > 0:
            time.sleep(delay)
        return ok

    def tap_norm(self, nx: float, ny: float, delay: float = 0.0) -> bool:
        """Tap using normalized 0-1 coordinates (resolution independent)."""
        return self.tap(int(nx * self.screen_width), int(ny * self.screen_height), delay)

    # backwards-compatible alias
    def tap_normalized(self, norm_x: float, norm_y: float, delay: float = 0.0) -> bool:
        return self.tap_norm(norm_x, norm_y, delay)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 100) -> bool:
        return self._run(["swipe", int(x1), int(y1), int(x2), int(y2), int(duration_ms)])

    def swipe_norm(self, nx1: float, ny1: float, nx2: float, ny2: float,
                   duration_ms: int = 150) -> bool:
        return self.swipe(int(nx1 * self.screen_width), int(ny1 * self.screen_height),
                          int(nx2 * self.screen_width), int(ny2 * self.screen_height),
                          duration_ms)

    # --------------------------------------------------------------- gameplay
    def card_slot_center(self, card_index: int) -> Tuple[float, float]:
        """Normalized centre of a card slot, from config.CARD_REGIONS."""
        x1, y1, x2, y2 = config.CARD_REGIONS[card_index]
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def select_card(self, card_index: int, delay: float = 0.08) -> bool:
        """
        Select a card by TAPPING its slot (no keyboard, no BlueStacks key map).
        This is what makes background operation work.
        """
        if not 0 <= card_index < len(config.CARD_REGIONS):
            print(f"Invalid card index: {card_index}")
            return False
        nx, ny = self.card_slot_center(card_index)
        return self.tap_norm(nx, ny, delay)

    def arena_norm_from_grid(self, grid_row: int, grid_col: int,
                             grid_rows: int = None, grid_cols: int = None) -> Tuple[float, float]:
        """Map an arena grid cell to normalized screen coords via ARENA_REGION."""
        grid_rows = grid_rows or config.GRID_ROWS
        grid_cols = grid_cols or config.GRID_COLS
        ax1, ay1, ax2, ay2 = config.ARENA_REGION
        nx = ax1 + (grid_col + 0.5) * (ax2 - ax1) / grid_cols
        ny = ay1 + (grid_row + 0.5) * (ay2 - ay1) / grid_rows
        return nx, ny

    def place_card(self, card_index: int, norm_x: float, norm_y: float,
                   settle: float = 0.05) -> bool:
        """
        Play a card: tap its slot, then tap the arena target.
        Fully background-safe (two ADB taps, no host input).
        """
        if not self.select_card(card_index):
            return False
        if settle:
            time.sleep(settle)
        return self.tap_norm(norm_x, norm_y)

    def place_card_at_grid(self, card_index: int, grid_row: int, grid_col: int,
                           grid_rows: int = None, grid_cols: int = None) -> bool:
        """Play a card at an arena grid cell."""
        nx, ny = self.arena_norm_from_grid(grid_row, grid_col, grid_rows, grid_cols)
        return self.place_card(card_index, nx, ny)

    def drag_card(self, card_index: int, target_x: int, target_y: int) -> bool:
        """Drag a card from its slot to an absolute target (alternative to tap-tap)."""
        nx, ny = self.card_slot_center(card_index)
        return self.swipe(int(nx * self.screen_width), int(ny * self.screen_height),
                          int(target_x), int(target_y), duration_ms=200)

    # ------------------------------------------------------------------- menu
    def tap_ui(self, name: str, delay: float = 0.0) -> bool:
        """
        Tap a named UI button using normalized coords from config.UI_BUTTONS.
        Used for Battle / Play Again / OK, replacing the old keyboard shortcuts.
        """
        buttons = getattr(config, "UI_BUTTONS", {})
        if name not in buttons:
            print(f"Unknown UI button '{name}'. Known: {list(buttons)}")
            return False
        nx, ny = buttons[name]
        print(f"Tapping UI '{name}' at ({nx:.3f}, {ny:.3f})")
        return self.tap_norm(nx, ny, delay)

    def press_key(self, key: str) -> bool:
        """
        DEPRECATED for gameplay.

        Clash Royale ignores Android hardware keycodes, so this cannot select
        cards or press menu buttons. It only ever appeared to work via
        BlueStacks' host key-mapping, which requires window focus.

        Use select_card() / place_card() / tap_ui() instead.
        """
        print(
            f"press_key('{key}') is deprecated and does nothing useful for Clash Royale.\n"
            f"  Clash Royale is touch-only; use select_card()/place_card()/tap_ui() "
            f"so the bot works with the window in the background."
        )
        return False

    def press_back(self) -> bool:
        return self._run(["keyevent", "KEYCODE_BACK"])

    def press_home(self) -> bool:
        return self._run(["keyevent", "KEYCODE_HOME"])


# ---------------------------------------------------------------------------
# Self-test: proves input works with the window unfocused/backgrounded.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ADB controller background-input test")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tap-card", type=int, default=None, help="tap card slot 0-3")
    ap.add_argument("--tap-norm", nargs=2, type=float, metavar=("NX", "NY"))
    args = ap.parse_args()

    c = ADBController(args.device)
    print(f"\nDevice resolution: {c.screen_width}x{c.screen_height}")
    print("Card slot centres (normalized -> pixels):")
    for i in range(len(config.CARD_REGIONS)):
        nx, ny = c.card_slot_center(i)
        print(f"  card {i}: ({nx:.3f}, {ny:.3f}) -> "
              f"({int(nx*c.screen_width)}, {int(ny*c.screen_height)})")

    if args.tap_card is not None:
        print(f"\nTapping card slot {args.tap_card} ...")
        c.select_card(args.tap_card)
        print("Sent. It should register even with the window in the background.")
    if args.tap_norm:
        c.tap_norm(*args.tap_norm)
        print(f"Tapped normalized {args.tap_norm}")
