"""
Сверка переноса Joglekar et al. 2018 (brain/joglekar_net.py) с сохранёнными результатами авторов.

    PYTHONPATH=. .venv/bin/python tools/joglekar_bench.py [mode=v1|s1] [curr=6.0] [seeds=1] [B=1] [cap=64]

v1: ток в V1 — эталон poprate_orig/poprate_curr_6.0_seed_*.npy (5 зёрен авторов).
s1: ток в соматосенсорную зону 2 — эталон poprate_curr_S1inp_6.9_seed_1 (нет зажигания) и 7.0_seed_2 (есть).
Мера — как в cons_analyzedata.py: пик E зоны после 300 мс минус фон 100–285 мс (Гц).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from brain.joglekar_net import AREAS, SRC, run


def resp(p: np.ndarray) -> np.ndarray:
    return p[..., 300:].max(-1) - p[..., 100:285].mean(-1)


def main(o: dict) -> None:
    mode = o.get("mode", "v1")
    curr = float(o.get("curr", 6.0 if mode == "v1" else 7.0))
    seeds = [int(s) for s in o.get("seeds", "1").split(",")]
    B = int(o.get("B", 1))
    area = 0 if mode == "v1" else AREAS.index("2")
    if mode == "v1":
        ref = np.stack([resp(np.load(SRC / f"poprate_orig/poprate_curr_6.0_seed_{s}.npy")) for s in (1, 2, 5, 10, 18)])
        refs = {"авторы 6.0 (5 зёрен)": ref.mean(0)}
        bg = np.load(SRC / "poprate_orig/poprate_curr_6.0_seed_1.npy")[:, 100:285].mean(1)
    else:
        refs = {f"авторы {c}": resp(np.load(SRC / f"poprate_curr_S1inp_{c}_seed_{s}.npy")) for c, s in (("6.9", 1), ("7.0", 2))}
        bg = np.load(SRC / "poprate_curr_S1inp_6.9_seed_1.npy")[:, 100:285].mean(1)
    np.set_printoptions(linewidth=250, precision=1, suppress=True)
    print("зоны                  ", " ".join(f"{a:>5}" for a in AREAS), flush=True)
    for k, v in refs.items():
        print(f"{k:22s}", v)
    print(f"{'фон авторов':22s}", bg)
    for s in seeds:
        t = time.time()
        p = run(s, curr, area, B=B, cap_e=int(o.get("cap", 64)))
        print(f"наш ток {curr} зерно {s} ×{B} ({time.time() - t:.0f} с)", flush=True)
        if p is None:
            continue
        for b in range(B):
            print(f"{'  пик−фон':22s}", resp(p[b]))
            print(f"{'  фон':22s}", p[b][:, 100:285].mean(1), flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
