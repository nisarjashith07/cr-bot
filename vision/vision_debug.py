"""
Live Vision + Touch Demo
========================
One tool to SEE the bot working:

  - streams the game from the emulator over ADB
  - overlays what the vision system detects (tower health %, elixir, card slots)
  - lets you fire real card placements from THIS window

The point of the key bindings: while you're pressing keys here, the BlueStacks
window is NOT focused. Every action is sent over ADB straight into Android, so
it lands anyway. That is the proof that background control works.

Usage
-----
    python3 vision/vision_debug.py                  # live window (what you want)
    python3 vision/vision_debug.py --once           # one frame, text only, no GUI
    python3 vision/vision_debug.py --image f.png    # analyse a saved frame

Keys (in the demo window)
-------------------------
    1 2 3 4   play that card slot at the centre of your half
    left/right click  play the currently selected slot at the clicked point
    b         tap Battle          a         tap Play Again
    o         tap OK              s         save frame + annotated frame
    r         reset health tracking (call between matches)
    p         pause               q         quit
"""

import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from vision.tower_health import BarTowerHealthDetector, measure_fill


# ---------------------------------------------------------------- frame source
def grab_frame(device: str):
    """Grab one frame from the device. Returns BGR ndarray or None."""
    try:
        out = subprocess.run(
            ["adb", "-s", device, "exec-out", "screencap", "-p"],
            capture_output=True, timeout=10,
        )
        if out.returncode != 0 or len(out.stdout) < 1000:
            return None
        return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"grab_frame error: {e}")
        return None


# ------------------------------------------------------------------- overlay
def _hp_colour(pct: float):
    if pct >= 66:
        return (0, 200, 0)
    if pct >= 33:
        return (0, 200, 255)
    return (0, 0, 255)


def annotate(frame, healths, in_match, selected_slot, fps=None):
    vis = frame.copy()
    h, w = vis.shape[:2]
    scale = w / 1440.0                      # keep text readable at any resolution
    fs = 0.9 * scale
    th = max(1, int(2 * scale))

    # --- tower health bars ---
    for name, (x0, y0, x1, y1) in config.TOWER_HEALTH_REGIONS.items():
        pct = healths.get(name, 100.0)
        col = _hp_colour(pct)
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        cv2.rectangle(vis, (X0, Y0), (X1, Y1), col, th)
        short = name.replace("_tower", "").replace("enemy_", "E ").replace("my_", "MY ")
        cv2.putText(vis, f"{short} {pct:.0f}%", (X0, max(14, Y0 - int(8 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)

    # --- card slots ---
    for i, c in enumerate(config.CARD_REGIONS):
        X0, Y0, X1, Y1 = int(c[0] * w), int(c[1] * h), int(c[2] * w), int(c[3] * h)
        sel = (i == selected_slot)
        col = (0, 255, 255) if sel else (255, 200, 0)
        cv2.rectangle(vis, (X0, Y0), (X1, Y1), col, th + (1 if sel else 0))
        cv2.putText(vis, str(i + 1), (X0 + int(8 * scale), Y1 - int(8 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)

    # --- elixir regions ---
    ex = config.ELIXIR_REGION
    cv2.rectangle(vis, (int(ex[0] * w), int(ex[1] * h)),
                  (int(ex[2] * w), int(ex[3] * h)), (255, 0, 255), th)
    if hasattr(config, 'ELIXIR_BAR_REGION'):
        eb = config.ELIXIR_BAR_REGION
        cv2.rectangle(vis, (int(eb[0] * w), int(eb[1] * h)),
                      (int(eb[2] * w), int(eb[3] * h)), (255, 0, 255), th)

    # --- arena bounds (where placements can land) ---
    ax1, ay1, ax2, ay2 = config.ARENA_REGION
    cv2.rectangle(vis, (int(ax1 * w), int(ay1 * h)), (int(ax2 * w), int(ay2 * h)),
                  (120, 120, 120), 1)

    # --- status banner ---
    banner = "IN MATCH" if in_match else "NOT IN MATCH (health values ignored)"
    bcol = (0, 220, 0) if in_match else (0, 165, 255)
    y = int(40 * scale)
    cv2.putText(vis, banner, (int(20 * scale), y),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, bcol, th + 1)
    y += int(38 * scale)
    cv2.putText(vis, f"selected card: {selected_slot + 1}   keys 1-4 play | b battle | a again | q quit",
                (int(20 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, (255, 255, 255), th)
    if fps:
        y += int(32 * scale)
        cv2.putText(vis, f"{fps:.1f} fps   {w}x{h}", (int(20 * scale), y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, (200, 200, 200), th)
    return vis


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Live vision + touch demo")
    ap.add_argument("--device", default=config.ADB_DEVICE)
    ap.add_argument("--image", default=None, help="analyse a saved frame instead of live")
    ap.add_argument("--once", action="store_true", help="one frame, text only, no GUI")
    ap.add_argument("--max-width", type=int, default=560, help="display width of the window")
    args = ap.parse_args()

    det = BarTowerHealthDetector()

    # ---- static image / headless mode -------------------------------------
    if args.image or args.once:
        frame = cv2.imread(args.image) if args.image else grab_frame(args.device)
        if frame is None:
            print("No frame (is the emulator running and `adb devices` non-empty?)")
            return
        hp = det.read(frame)
        print(f"resolution : {frame.shape[1]}x{frame.shape[0]}")
        print(f"in_match   : {det.in_match}")
        for k, v in hp.items():
            print(f"  {k:20s} {v:6.1f}%")
        if args.image:
            out = os.path.splitext(args.image)[0] + "_annotated.png"
            cv2.imwrite(out, annotate(frame, hp, det.in_match, 0))
            print(f"annotated -> {out}")
        return

    # ---- live mode ---------------------------------------------------------
    from control.adb_controller import ADBController
    ctl = ADBController(args.device)

    state = {"slot": 0}

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and param["shape"]:
            dh, dw = param["shape"]
            nx, ny = mx / dw, my / dh
            print(f"place card {state['slot']+1} at ({nx:.3f}, {ny:.3f})")
            ctl.place_card(state["slot"], nx, ny)

    win = "Clash Royale - live vision + touch"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    mouse_param = {"shape": None}
    cv2.setMouseCallback(win, on_mouse, mouse_param)

    print("Live demo running. Keep BlueStacks in the BACKGROUND - "
          "actions still land, because they go over ADB.")

    paused = False
    frame = None
    last = time.time()
    fps = 0.0

    while True:
        if not paused:
            f = grab_frame(args.device)
            if f is None:
                print("no frame; retrying...")
                time.sleep(0.5)
                continue
            frame = f
            now = time.time()
            dt = now - last
            last = now
            if dt > 0:
                fps = 0.7 * fps + 0.3 * (1.0 / dt) if fps else 1.0 / dt

            hp = det.read(frame)
            vis = annotate(frame, hp, det.in_match, state["slot"], fps)

            dw = args.max_width
            dh = int(vis.shape[0] * dw / vis.shape[1])
            disp = cv2.resize(vis, (dw, dh))
            mouse_param["shape"] = (dh, dw)
            cv2.imshow(win, disp)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
            print("paused" if paused else "resumed")
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            slot = int(chr(key)) - 1
            state["slot"] = slot
            # centre of your own half
            nx = (config.ARENA_REGION[0] + config.ARENA_REGION[2]) / 2
            ny = config.ARENA_REGION[1] + (config.ARENA_REGION[3] - config.ARENA_REGION[1]) * 0.75
            print(f"playing card {slot+1} at ({nx:.3f}, {ny:.3f})")
            ctl.place_card(slot, nx, ny)
        elif key == ord("b"):
            ctl.tap_ui("battle")
        elif key == ord("a"):
            ctl.tap_ui("play_again")
        elif key == ord("o"):
            ctl.tap_ui("ok")
        elif key == ord("r"):
            det.reset()
            print("health tracking reset")
        elif key == ord("s") and frame is not None:
            ts = int(time.time())
            cv2.imwrite(f"debug_raw_{ts}.png", frame)
            print(f"saved debug_raw_{ts}.png")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
