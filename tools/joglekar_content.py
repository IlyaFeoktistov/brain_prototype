"""
Содержание в рабочем пространстве Joglekar (brain/joglekar_net.py, groups/lam — колонки слов по Dehaene & Changeux 2005):
слово A — ток в свою группу зон STP, потом тишина, потом слово B. Мера по зонам: частота группы A, группы B и прочих
групп (Гц на клетку) окнами по 50 мс — зажигание содержания, удержание после слова, вытеснение новым словом.

    PYTHONPATH=. .venv/bin/python tools/joglekar_content.py [seed=8] [groups=32] [lam=0.3] [curr=10] [on=150]
        [hold=1000] [areas=STPc,STPi,STPr]
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from brain.joglekar_net import AREAS, NE, N_AREA, JoglekarNet

SHOW = ["STPc", "STPi", "STPr", "TEpd", "7A", "8l", "46d", "9/46d", "8B", "F5", "F7", "24c"]


def main(o: dict) -> None:
    G = int(o.get("groups", 32))
    net = JoglekarNet(int(o.get("seed", 8)), "cuda", 1, cap_e=int(o.get("cap", 256)), groups=G,
                      lam=float(o.get("lam", 0.3)))
    curr, on, hold = float(o.get("curr", 10.0)), float(o.get("on", 150.0)), float(o.get("hold", 1000.0))
    src = [AREAS.index(a) for a in o.get("areas", "STPc,STPi,STPr").split(",")]
    gs = NE // G
    A, Bw = 3, min(17, G - 1)
    show = [AREAS.index(a) for a in SHOW]

    def cells(g):
        return torch.cat([torch.arange(a * NE + g * gs, a * NE + (g + 1) * gs) for a in src]).cuda()

    plan = [("покой", 300.0, None), ("слово A", on, A), ("тишина", hold, None), ("слово B", on, Bw), ("тишина", hold, None)]
    win = 50.0
    print("окно 50 мс; по зонам: A / B / прочие группы, Гц", flush=True)
    print(f"{'':16s}" + "".join(f"{a:>16s}" for a in SHOW), flush=True)
    t = 0.0
    for name, ms, g in plan:
        net.inp.zero_()
        if g is not None:
            net.inp[0, cells(g)] = curr
        done = 0.0
        while done < ms - 1e-6:
            net.grec.zero_()
            for _ in range(int(round(win / (net.CHUNK * 0.1)))):
                net.run_chunk()
            done += win
            t += win
            r = net.grec[0].cpu().numpy() / gs / (win * 1e-3)          # [29, G] Гц
            oth = np.delete(r, [A, Bw], axis=1).mean(1)
            row = "".join(f"{r[a, A]:5.0f}/{r[a, Bw]:4.0f}/{oth[a]:4.1f} " for a in show)
            print(f"{name:8s}{t:6.0f} мс {row}", flush=True)
            if float(r.mean()) > 100:
                print("судорога — стоп", flush=True)
                return
    print(f"потеряно {int(net.dropped)}, опоздавших {int(net.late)}", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
