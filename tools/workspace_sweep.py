"""
Сила входа рабочего пространства на ходу (tools/live_sweep.py по смыслу): in_gain ступенями вверх и вниз по hold мс,
выход зоны выключен (без петли) или нет; печать каждые 250 мс — STP и лобный кластер (8l, 46d, 9/46d, 8B), Гц.

    PYTHONPATH=tools:. .venv/bin/python tools/workspace_sweep.py [gains=0,0.25,0.5,0.75,1,0.75,0.5,0.25,0] [hold=3000] [out_gain=0]
"""

from __future__ import annotations

import sys
import time

from brain.joglekar_net import AREAS, NE, N_AREA
from brain.joglekar_zone import configure
from brain.mind import Mind
from bg_pfc_learn import Words

FRONT = ["8l", "46d", "9/46d", "8B"]
STP = ["STPc", "STPi", "STPr"]


def main(o: dict) -> None:
    t0 = time.time()
    mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ecker5.pt"), configure)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    W, zone = b.areas["workspace"], b.circuits["workspace"]
    a23 = b.areas["association"].layers["L23"]["E"]
    zone.out_gain.fill_(float(o.get("out_gain", 0)))
    gains = [float(x) for x in o.get("gains", "0,0.25,0.5,0.75,1,0.75,0.5,0.25,0").split(",")]
    hold = float(o.get("hold", 3000))
    fi, si = [AREAS.index(a) for a in FRONT], [AREAS.index(a) for a in STP]
    zone.in_gain.fill_(gains[0])                  # прогрев — с первой ступенью (иначе зажигается при ×1 до лестницы)
    with b.frozen():
        b.observe(500.0, port.hear(None, 500.0))
        for g in gains:
            zone.in_gain.fill_(g)
            for k in range(int(hold / 250)):
                r = b.observe(250.0, port.hear(None, 250.0))
                e = r[W.E.start:W.E.stop].view(N_AREA, NE).mean(1).cpu()
                print(f"in_gain {g:4.2f} {k * 250 + 250:5d} мс  L2/3 {float(r[a23.start:a23.start + a23.size].mean()):5.2f}  "
                      f"STP {float(e[si].mean()):5.1f}  лобные {float(e[fi].mean()):5.1f}  все E {float(e.mean()):5.1f}",
                      flush=True)
    print(f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
