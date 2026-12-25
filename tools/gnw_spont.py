"""
Самовозгорания рабочего пространства в покое (brain/klatzmann_zone.py): rest мс шагами 5 мс; на каждое зажигание
(9/46d > 20 Гц) — что было за 200 мс до него: ток в STP, средняя L2/3 ассоциативной, самая активная плитка слова,
частота CA3 (острая волна — вспоминание в тишине?); затем гашение снятием бдительности.

    PYTHONPATH=tools:. .venv/bin/python tools/gnw_spont.py [brain=runs/learned_s1_ecker5.pt] [rest=30000]
"""

from __future__ import annotations

import sys
import time
from collections import deque

import torch

from brain.klatzmann_zone import VIG_OFF_MS, VIG_OFF_PA, configure
from brain.lkd_memory import word_tiles
from brain.mind import Mind
from bg_pfc_learn import Words


def main(o: dict) -> None:
    t0 = time.time()
    mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ecker5.pt"), configure)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    z = b.circuits["gnw"]
    pfc = z.net.areas.index("9/46d")
    a23 = b.areas["association"].layers["L23"]["E"]
    allc = torch.arange(a23.start, a23.start + a23.size, device=b.device)
    tiles = [t.to(b.device) for t in word_tiles(b, "L23")]
    ca3 = b.areas["ca3"].E
    BIN = 5.0
    hist = deque(maxlen=int(200 / BIN))
    rows = []
    with b.frozen():
        b.observe(3000.0, port.hear(None, 3000.0))
        z.vigil.fill_(-VIG_OFF_PA); b.observe(VIG_OFF_MS, port.hear(None, VIG_OFF_MS)); z.vigil.fill_(0.0)
        t = 0.0
        while t < float(o.get("rest", 30000)):
            r = b.observe(BIN, port.hear(None, BIN))
            t += BIN
            tile = torch.stack([r[x].mean() for x in tiles])
            cur = float((z.s_in - z.s_base) * z.w_in)
            row = (cur, float(r[allc].mean()), float(tile.max()), int(tile.argmax()), float(r[ca3.start:ca3.stop].mean()))
            hist.append(row)
            rows.append(row)
            if float(z.rates()[pfc]) > 20:
                h = list(hist)
                mc = max(h, key=lambda x: x[0])
                print(f"зажигание на {t / 1000:6.2f} с: за 200 мс — ток STP макс {mc[0]:.0f} пА, L2/3 макс "
                      f"{max(x[1] for x in h):.2f} Гц, плитка макс {max(x[2] for x in h):.0f} Гц (слово {max(h, key=lambda x: x[2])[3]}), "
                      f"CA3 макс {max(x[4] for x in h):.1f} Гц", flush=True)
                z.vigil.fill_(-VIG_OFF_PA); b.observe(VIG_OFF_MS, port.hear(None, VIG_OFF_MS)); z.vigil.fill_(0.0)
                t += VIG_OFF_MS
                hist.clear()
    R = torch.tensor([x[:3] + (x[4],) for x in rows])
    q = torch.quantile(R, torch.tensor([0.5, 0.99, 0.999]), dim=0)
    print("покой (медиана / 99% / 99.9%): ток STP " + " / ".join(f"{v:.0f}" for v in q[:, 0].tolist()) +
          " пА; плитка макс " + " / ".join(f"{v:.0f}" for v in q[:, 2].tolist()) +
          " Гц; CA3 " + " / ".join(f"{v:.1f}" for v in q[:, 3].tolist()) + f" Гц [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
