"""
Сверка переноса Froudist-Walsh et al. 2021 (brain/froudist_wm.py) с прогоном кода авторов (~/.brain/froudist_run).

    PYTHONPATH=. .venv/bin/python tools/froudist_bench.py [ref=~/.brain/froudist_run/R_da1.5_nonoise.npy] [noise=0]

Опыт рис. 2 авторов: ток 100 пА в дендрит E1 зоны V1 с 1 по 1.4 с, 5 с; K = 2, float64.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

from brain.froudist_wm import FroudistWM


def main(o: dict) -> None:
    ref = np.load(os.path.expanduser(o.get("ref", "~/.brain/froudist_run/R_da1.5_nonoise.npy")))
    noise = float(o.get("noise", 0.0))
    m = FroudistWM(K=2, B=1, device="cuda", dtype=torch.float64, params={"std_noise": noise})
    v1 = m.areas.index("V1")
    T = ref.shape[0]
    R = np.zeros_like(ref)
    R[0] = m.R[0].cpu().numpy()
    zero = torch.zeros_like(m.R)
    for t in range(1, T):
        # Авторы: I_ext[i_t − 1] на шаге i_t; стимул — шаги [2000, 2800).
        m.I_ext.zero_()
        if int(1.0 / 0.0005) <= t - 1 < int(1.4 / 0.0005):     # как у авторов: int(1.4/dt) во float = 2799
            m.I_ext[0, v1, m.K] = m.p["stim_strength"]
        m.step(zero if noise == 0 else None)
        R[t] = m.R[0].cpu().numpy()
    d = np.abs(R - ref)
    t_, a_, q_ = np.unravel_index(d.argmax(), d.shape)
    print(f"макс. на шаге {t_} зона {m.areas[a_]} популяция {q_}: наш {R[t_, a_, q_]:.3f} авторы {ref[t_, a_, q_]:.3f}")
    print(f"макс. расхождение частот {d.max():.2e} Гц (среднее {d.mean():.2e})")
    dt = 0.5e-3
    sl = slice(int(3 / dt), int(5 / dt))
    for i, a in enumerate(m.areas):
        print(f"{a:6s} задержка E1 наш {R[sl, i, 0].mean():6.2f}  авторы {ref[sl, i, 0].mean():6.2f}")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
