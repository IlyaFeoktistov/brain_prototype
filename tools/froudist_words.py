"""
Рабочая память Froudist-Walsh (brain/froudist_wm.py) на K словах: слово A — ток в дендрит E_A зон входа, тишина,
слово B, тишина. Мера: частота E_A, E_B и прочих в лобно-теменных зонах окнами — держится ли слово избирательно
и сменяется ли тема новым словом.

    PYTHONPATH=. .venv/bin/python tools/froudist_words.py [K=32] [areas=V1] [stim=100] [on=400] [hold=2000] [da=1.5]
"""

from __future__ import annotations

import sys

import torch

from brain.froudist_wm import FroudistWM

SHOW = ["V1", "STPc", "STPi", "STPr", "TEpd", "LIP", "7A", "8l", "46d", "9/46d", "F5", "24c"]


def main(o: dict) -> None:
    K = int(o.get("K", 32))
    m = FroudistWM(K=K, B=1, device="cuda", dtype=torch.float32, params={"da_rel": float(o.get("da", 1.5))},
                    cross_full=o.get("cross") == "full")
    src = [m.areas.index(a) for a in o.get("areas", "V1").split(",")]
    stim, on, hold = float(o.get("stim", 100)), float(o.get("on", 400)), float(o.get("hold", 2000))
    A, Bw = (0, 1) if K == 2 else (3, min(17, K - 1))
    show = [m.areas.index(a) for a in SHOW]
    plan = [("покой", 1000.0, None), ("слово A", on, A), ("тишина", hold, None), ("слово B", on, Bw), ("тишина", hold, None)]
    print("окно 200 мс; по зонам: A / B / прочие, Гц")
    print(f"{'':17s}" + "".join(f"{a:>15s}" for a in SHOW))
    t, win = 0.0, 200.0
    steps = int(round(win / (m.dt_s * 1e3)))
    for name, ms, g in plan:
        m.I_ext.zero_()
        if g is not None:
            for a in src:
                m.I_ext[0, a, K + g] = stim
        done = 0.0
        while done < ms - 1e-6:
            acc = torch.zeros(m.A, K, device="cuda")
            for _ in range(steps):
                m.step()
                acc += m.R[0, :, :K]
            r = (acc / steps).cpu()
            done += win
            t += win
            rest = [k for k in range(K) if k not in (A, Bw)]
            oth = r[:, rest].mean(1) if rest else torch.zeros(m.A)
            print(f"{name:8s}{t:6.0f} мс " + "".join(f"{r[a, A]:4.1f}/{r[a, Bw]:4.1f}/{oth[a]:4.1f} " for a in show),
                  flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
