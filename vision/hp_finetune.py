"""
Fine-tune the HP digit reader on REAL crops.

The synthetic-pretrained model knows digit shapes but not the real crop
appearance (framing, colours, outline) - a sim-to-real gap. Fine-tuning on a
few hundred real, augmented crops closes it. Labels below were read by hand off
one match's frames (vision_dataset/crops/), covering both team colours, princess
+ king bars, and HP from 84 to 3096.

    python3 vision/hp_finetune.py
"""
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision.hp_digits import _build, _prep, _label_vec, _device, WEIGHTS, N_POS, BLANK, IN_W, IN_H

CROPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vision_dataset", "crops")

# frame -> HP, hand-labelled from match 1
LABELS = {
    "enemy_right": {**{i: 1750 for i in range(0, 7)}, **{i: 1652 for i in range(7, 14)},
                    14: 1448, **{i: 1244 for i in range(15, 26)}, **{i: 1146 for i in range(27, 31)},
                    31: 1085, **{i: 1024 for i in range(32, 42)}, 42: 288, 43: 84},
    "my_left": {**{i: 1750 for i in range(0, 17)}, **{i: 1619 for i in range(17, 20)},
                **{i: 1577 for i in range(20, 28)}, **{i: 1185 for i in range(28, 39)},
                **{i: 1054 for i in range(39, 46)}},
    "my_king": {0: 3096, 1: 3054, 2: 2844, 3: 2297, 4: 2054, 5: 1652, 6: 1568,
                **{i: 1526 for i in range(7, 46)}},
}
VAL_FRAMES = {3, 14, 24, 31, 40}          # held out for validation


def load(split):
    items = []
    for tower, fr in LABELS.items():
        for fi, hp in fr.items():
            is_val = fi in VAL_FRAMES
            if (split == "val") != is_val:
                continue
            p = os.path.join(CROPS, f"f{fi:02d}_{tower}.png")
            im = cv2.imread(p)
            if im is not None:
                items.append((im, hp))
    return items


def augment(im, rng):
    h, w = im.shape[:2]
    ang = rng.uniform(-3, 3)
    sc = rng.uniform(0.88, 1.12)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[0, 2] += rng.uniform(-0.06, 0.06) * w
    M[1, 2] += rng.uniform(-0.10, 0.10) * h
    im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    im = im.astype(np.float32)
    im = im * rng.uniform(0.82, 1.18) + rng.uniform(-22, 22)     # contrast/brightness
    if rng.random() < 0.35:
        im = cv2.GaussianBlur(im, (3, 3), 0)
    im += np.random.normal(0, rng.uniform(0, 7), im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


def batch(items, rng, bs, aug=True):
    import torch
    xs, ys = [], []
    for _ in range(bs):
        im, hp = rng.choice(items)
        if aug:
            im = augment(im, rng)
        xs.append(_prep(im)); ys.append(_label_vec(hp))
    return (torch.tensor(np.array(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.long))


def main(epochs=60, bs=64, steps_per_epoch=40):
    import torch, torch.nn as nn
    dev = _device()
    net = _build().to(dev)
    net.load_state_dict(torch.load(WEIGHTS, map_location=dev))    # start from synthetic
    opt = torch.optim.Adam(net.parameters(), 2e-4)
    lossf = nn.CrossEntropyLoss()
    rng = random.Random(0)
    tr, va = load("train"), load("val")
    print(f"train crops: {len(tr)}   val crops: {len(va)}")

    # fixed val tensors
    import torch as T
    Xv = T.tensor(np.array([_prep(im) for im, _ in va]), dtype=T.float32).to(dev)
    Yv = T.tensor(np.array([_label_vec(hp) for _, hp in va]), dtype=T.long)
    best = 0
    for ep in range(1, epochs + 1):
        net.train()
        for _ in range(steps_per_epoch):
            x, y = batch(tr, rng, bs); x, y = x.to(dev), y.to(dev)
            outs = net(x)
            loss = sum(lossf(outs[p], y[:, p]) for p in range(N_POS))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.stack([o.argmax(1) for o in net(Xv)], 1).cpu()
        acc = (pred == Yv).all(1).float().mean().item()
        if ep % 10 == 0 or ep == 1:
            print(f"  epoch {ep}: loss {loss.item():.3f}  val exact-acc {acc:.3f}")
        if acc >= best:
            best = acc
            torch.save(net.state_dict(), WEIGHTS)
    print(f"best val exact-acc {best:.3f}; saved -> {WEIGHTS}")


if __name__ == "__main__":
    main()
