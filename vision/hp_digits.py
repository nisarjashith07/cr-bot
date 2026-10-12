"""
Tower-HP number reader (fast, local, learned).

Replaces the brittle color-threshold bar-fill logic. A small multi-digit CNN
reads the actual HP number from a fixed per-tower crop, giving EXACT hit points.

Why this is robust where thresholds weren't: the model learns to ignore the
bar's border, the empty-track colour, and arena-skin bleed - the exact things
that broke hand-tuned masks. It trains on synthetic numbers rendered in the
real Clash Royale font (You Blockhead.ttf), so we have unlimited labelled data.

Model: SVHN-style. Input crop -> 4 digit heads, each 0-9 or "blank". Numbers are
right-aligned (e.g. 139 -> [blank,1,3,9]), so it reads 0-9999.

CLI:
    python3 vision/hp_digits.py train --steps 4000     # train, saves weights
    python3 vision/hp_digits.py selftest               # synthetic accuracy
"""
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IN_H, IN_W = 48, 160          # model input size (H, W)
N_POS = 4                     # max digits
BLANK = 10                    # class index for "no digit"
WEIGHTS = os.path.join(os.path.dirname(__file__), "hp_digits.pt")
FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "You Blockhead.ttf")

# ---------------------------------------------------------------------------
# Synthetic data: render numbers in the CR font, styled like real HP readouts
# ---------------------------------------------------------------------------
from PIL import Image, ImageDraw, ImageFont


def _label_vec(num: int):
    s = str(num)[:N_POS].rjust(N_POS, " ")
    return np.array([BLANK if c == " " else int(c) for c in s], dtype=np.int64)


def render_sample(num: int, rng: random.Random) -> np.ndarray:
    """
    Render one HP-number crop (BGR uint8, IN_H x IN_W) matched to the REAL crop
    framing: the coloured bar occupies the lower-middle band, the number sits on
    it LEFT-ALIGNED at ~half the crop height with a thin dark outline, and the
    top of the crop is arena/tower texture (noise the model must ignore).
    """
    W, H = IN_W, IN_H
    SS = 3                                    # supersample factor
    bw, bh = W * SS, H * SS

    # ---- background: bar band in the lower portion, arena above ----
    bg = np.zeros((bh, bw, 3), np.uint8)
    # arena / tower texture on top
    arena = rng.choice([(150, 175, 205), (120, 150, 195), (170, 150, 140), (110, 120, 130)])
    bg[:] = arena
    bg += np.random.randint(-15, 15, bg.shape, dtype=np.int16).astype(np.uint8)
    # the bar: a horizontal band, vertically placed in the lower-middle
    band_top = int(rng.uniform(0.30, 0.45) * bh)
    band_bot = int(rng.uniform(0.80, 0.98) * bh)
    track = rng.choice([(60, 40, 55), (55, 45, 60), (70, 52, 58)])         # dark empty track
    bg[band_top:band_bot] = track
    fillw = int(rng.uniform(0.0, 1.0) * bw)                                 # fill level
    barcol = rng.choice([(150, 40, 210), (210, 100, 60), (120, 55, 180), (200, 200, 210)])
    bg[band_top:band_bot, :fillw] = barcol
    # thin border on the track
    bg[band_top:band_top + max(1, SS), :] = barcol
    bg[band_bot - max(1, SS):band_bot, :] = barcol

    # ---- the number, left-aligned, ~half height, thin dark outline ----
    fg = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    target_h = rng.uniform(0.42, 0.62) * bh          # digit height ~ half crop
    fsz = int(target_h / 0.7)                          # font px -> glyph height
    font = ImageFont.truetype(FONT_PATH, fsz)
    t = str(num)
    tb = d.textbbox((0, 0), t, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    x = rng.uniform(0.03, 0.14) * bw - tb[0]           # left aligned, small margin
    cy = (band_top + band_bot) / 2
    y = cy - th / 2 - tb[1] + rng.uniform(-0.04, 0.04) * bh
    fill = tuple(rng.randint(235, 255) for _ in range(3)) + (255,)
    dark = rng.randint(40, 90)
    outline = (dark, dark, dark + rng.randint(0, 30), 255)   # thin dark/grey outline
    ow = max(1, int(SS * rng.uniform(0.7, 1.2)))
    for dx in range(-ow, ow + 1):
        for dy in range(-ow, ow + 1):
            if dx * dx + dy * dy <= ow * ow:
                d.text((x + dx, y + dy), t, font=font, fill=outline)
    d.text((x, y), t, font=font, fill=fill)
    fg = np.array(fg)

    a = fg[:, :, 3:4].astype(np.float32) / 255.0
    comp = fg[:, :, :3].astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
    comp = cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA)
    comp = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)

    # light augmentation
    if rng.random() < 0.5:
        comp = cv2.GaussianBlur(comp, (3, 3), 0)
    comp = comp.astype(np.float32)
    comp += rng.uniform(-12, 12)
    comp += np.random.normal(0, rng.uniform(0, 6), comp.shape)
    return np.clip(comp, 0, 255).astype(np.uint8)


def sample_number(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.35:
        return rng.randint(1, 9999)              # any (uniform-ish)
    if r < 0.7:
        return rng.randint(100, 3600)            # princess range
    return rng.randint(1000, 4824)               # king range


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _build():
    import torch.nn as nn

    class DigitNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((2, 5)),   # 6x20 -> 2x5 (MPS needs divisible sizes)
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * 5, 256), nn.ReLU(), nn.Dropout(0.3))
            self.outs = nn.ModuleList([nn.Linear(256, 11) for _ in range(N_POS)])

        def forward(self, x):
            z = self.head(self.f(x))
            return [o(z) for o in self.outs]

    return DigitNet()


def _device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _prep(bgr):
    x = cv2.resize(bgr, (IN_W, IN_H)).astype(np.float32) / 255.0
    return np.transpose(x, (2, 0, 1))


class HPDigitReader:
    """Loads trained weights and reads an HP number from a crop."""
    def __init__(self, weights=WEIGHTS):
        import torch
        self.torch = torch
        self.dev = _device()
        self.net = _build().to(self.dev)
        self.ok = False
        if os.path.exists(weights):
            self.net.load_state_dict(torch.load(weights, map_location=self.dev))
            self.net.eval()
            self.ok = True

    def read(self, crop_bgr):
        """Return (number:int, confidence:float). number is None if unreadable."""
        return self.read_batch([crop_bgr])[0]

    def read_batch(self, crops):
        """Read several crops in ONE forward pass. Returns [(number, conf), ...]."""
        if not self.ok:
            return [(None, 0.0)] * len(crops)
        import torch
        valid = [(i, c) for i, c in enumerate(crops) if c is not None and c.size > 0]
        out = [(None, 0.0)] * len(crops)
        if not valid:
            return out
        x = torch.from_numpy(np.array([_prep(c) for _, c in valid])).to(self.dev)
        with torch.no_grad():
            logits = self.net(x)                       # list of [B,11]
            probs = [torch.softmax(o, 1) for o in logits]
        for bi, (oi, _) in enumerate(valid):
            digits, confs = [], []
            for p in probs:
                c, idx = p[bi].max(0)
                digits.append(int(idx)); confs.append(float(c))
            s = "".join("" if d == BLANK else str(d) for d in digits)
            out[oi] = (None if s == "" else int(s), float(np.mean(confs)))
        return out


# ---------------------------------------------------------------------------
# Train / selftest
# ---------------------------------------------------------------------------
def _batch(rng, n):
    import torch
    xs, ys = [], []
    for _ in range(n):
        num = sample_number(rng)
        xs.append(_prep(render_sample(num, rng)))
        ys.append(_label_vec(num))
    return (torch.tensor(np.array(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.long))


def _pregen(rng, n):
    """Pre-render a pool of samples once (rendering is the bottleneck)."""
    import torch
    xs = np.empty((n, 3, IN_H, IN_W), np.float32)
    ys = np.empty((n, N_POS), np.int64)
    for i in range(n):
        num = sample_number(rng)
        xs[i] = _prep(render_sample(num, rng))
        ys[i] = _label_vec(num)
        if (i + 1) % 1000 == 0:
            print(f"    rendered {i+1}/{n}", flush=True)
    return torch.tensor(xs), torch.tensor(ys)


def train(steps=4000, bs=64, pool=9000, epochs=25):
    import torch, torch.nn as nn
    dev = _device(); net = _build().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    print(f"pre-rendering {pool} train + 1500 val samples ...", flush=True)
    Xtr, Ytr = _pregen(random.Random(0), pool)
    Xva, Yva = _pregen(random.Random(9999), 1500)
    Xva = Xva.to(dev)
    print(f"training on {dev}: {epochs} epochs over {pool} samples", flush=True)
    n = Xtr.shape[0]
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x = Xtr[idx].to(dev); y = Ytr[idx].to(dev)
            outs = net(x)
            loss = sum(lossf(outs[p], y[:, p]) for p in range(N_POS))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.stack([o.argmax(1) for o in net(Xva)], 1).cpu()
            acc = (pred == Yva).all(1).float().mean().item()
        print(f"  epoch {ep}: loss {loss.item():.3f}  val exact-acc {acc:.3f}", flush=True)
    torch.save(net.state_dict(), WEIGHTS)
    print(f"saved {WEIGHTS}", flush=True)


def selftest():
    r = HPDigitReader()
    if not r.ok:
        print("no weights; run train first"); return
    rng = random.Random(123); ok = 0; N = 300
    for _ in range(N):
        num = sample_number(rng)
        pred, _ = r.read(render_sample(num, rng))
        ok += (pred == num)
    print(f"synthetic read accuracy: {ok}/{N} = {ok/N:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 4000
        train(steps)
    elif cmd == "selftest":
        selftest()
