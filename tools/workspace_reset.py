"""
Гашение зажжённого рабочего пространства снятием бдительности (Klatzmann 2025): холодный старт, вход ×1; зажечь входом
×ign на 1 с, вернуть ×1; снять бдительность (vigil 0) на off мс при глубине vig_mv; 1 с после — вернулось ли к покою.

    PYTHONPATH=tools:. .venv/bin/python tools/workspace_reset.py [mvs=1,2,4] [offs=100,300] [ign=1.5]
"""

from __future__ import annotations

import sys
import time

from brain.joglekar_net import AREAS, NE, N_AREA
from brain.joglekar_zone import configure
from brain.mind import Mind
from bg_pfc_learn import Words

FRONT = ["8l", "46d", "9/46d", "8B"]


def main(o: dict) -> None:
    t0 = time.time()
    mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ecker5.pt"), configure)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    W, zone = b.areas["workspace"], b.circuits["workspace"]
    zone.out_gain.fill_(float(o.get("out_gain", 0)))
    fi = [AREAS.index(a) for a in FRONT]

    def front(ms):
        r = b.observe(ms, port.hear(None, ms))
        return float(r[W.E.start:W.E.stop].view(N_AREA, NE).mean(1)[fi].mean())

    zone.in_gain.fill_(0.0)
    with b.frozen():
        front(500.0)
        zone.in_gain.fill_(1.0)
        print(f"покой ×1: лобные {front(1000.0):.1f} Гц", flush=True)
        for mv in [float(x) for x in o.get("mvs", "1,2,4").split(",")]:
            for off in [float(x) for x in o.get("offs", "100,300").split(",")]:
                zone.in_gain.fill_(float(o.get("ign", 1.5)))
                lit = front(1000.0)
                zone.in_gain.fill_(1.0)
                lit2 = front(300.0)
                zone.vig_mv.fill_(mv)
                zone.vigil.fill_(0.0)
                during = front(off)
                zone.vigil.fill_(1.0)
                after = [front(250.0) for _ in range(4)]
                print(f"глубина {mv:g} мВ × {off:g} мс: зажгли {lit:.1f} → ×1 {lit2:.1f}; без бдительности {during:.1f}; "
                      f"после " + " ".join(f"{x:.1f}" for x in after) + " Гц", flush=True)
    print(f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
