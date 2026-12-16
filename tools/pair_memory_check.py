"""
Память пар в мозге (cfg.pair_memory, brain/lkd_memory.py): связываются ли слова, звучавшие вместе, и всплывает ли
партнёр на одно слово. Малый словесный мозг (малые колонки) с развитием, затем: отпечатки слов для прибора
Murmur → учёба пар (0,1), (2,3) — слова пары вместе, 1 с, паузы 2 с → проба: одно слово 200 мс и 1.5 с тишины —
что всплыло. Контроль — до учёбы.

    PYTHONPATH=. .venv/bin/python tools/pair_memory_check.py [reps=6] [develop=5]
"""

from __future__ import annotations

import sys
import time

import torch

from brain import flags
from brain.body import Words
from brain.config import BrainConfig
from brain.develop import develop
from brain.mind import Mind
from brain.server import Murmur

WIN = 100.0


def main(o: dict) -> None:
    t0 = time.time()
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), 1, True
    flags.configure(cfg, {"small_columns": True, "pair_memory": True})
    cfg.size = "81000"
    cfg.event_overflow = "warn"
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    z = b.circuits["pair_memory"]
    area = b.areas["pair_memory"]
    print(f"собран: {b.n:,} нейронов, память {area.E.size}+{area.I.size} [{time.time() - t0:.0f} с]", flush=True)
    develop(mind, float(o.get("develop", 5)))
    b.plasticity = False
    r = b.observe(2000.0, port.hear(None, 2000.0))
    print(f"покой: память E {float(r[area.E.slice].mean()):.2f} Гц, I {float(r[area.I.slice].mean()):.2f}; "
          f"ассоц. L2/3 {float(r[b.areas['association'].layers['L23']['E'].slice].mean()):.2f} [{time.time() - t0:.0f} с]", flush=True)
    m = Murmur(b, [])
    words = [0, 1, 2, 3]
    for w in words:                                       # отпечатки, как реплика чата
        for _ in range(2):
            rest = b.observe(300.0, port.hear(None, 300.0))
            rr = b.observe(200.0, port.hear(w, 200.0)) * 200 + b.observe(100.0, port.hear(None, 100.0)) * 100
            b.observe(300.0, port.hear(None, 300.0))
            m.learn(w, (rr / 300 - rest)[m.cells])

    from brain.lkd_memory import word_tiles
    l23 = word_tiles(b, "L23")

    def probe(tag):
        ens = lambda r: [float(r[area.E.slice][mm].mean()) for mm in z.members[:4]] + [float(r[l23[k]].mean()) for k in range(4)]
        for w in words:
            base = ens(b.observe(1500.0, port.hear(None, 1500.0)))
            during = ens(b.observe(200.0, port.hear(w, 200.0)))
            hits = {}
            for _ in range(int(1500 / WIN)):
                got = m.read(b.observe(WIN, port.hear(None, WIN)), WIN)
                if got is not None:
                    hits[got[0]] = hits.get(got[0], 0) + 1
            print(f"  {tag}: слово {w + 1} (партнёр {(w ^ 1) + 1}) — ансамбли 1–4 фон → на слове, Гц: "
                  + ", ".join(f"{k + 1}: {base[k]:.1f}→{during[k]:.1f}" for k in range(4))
                  + "; плитки L2/3 коры 1–4: " + ", ".join(f"{base[4 + k]:.1f}→{during[4 + k]:.1f}" for k in range(4))
                  + f"; всплыло после {hits or '—'}", flush=True)

    probe("до учёбы")
    b.plasticity = True
    for k in range(int(o.get("reps", 5))):
        for a, c in ((0, 1), (2, 3)):
            b.observe(1000.0, port.hear([a, c], 1000.0))
            b.observe(2000.0, port.hear(None, 2000.0))
        print(f"учёба {k + 1} [{time.time() - t0:.0f} с]", flush=True)
    b.plasticity = False
    W = z.W
    mw = lambda a, c: float(W[z.members[a]][:, z.members[c]][W[z.members[a]][:, z.members[c]] > 0].mean())
    print("вес E → E (до 2.86): " + ", ".join(f"{a + 1}→{c + 1} {mw(a, c):.2f}" for a, c in ((0, 1), (1, 0), (0, 2), (2, 3), (0, 3))), flush=True)
    probe("после учёбы")
    print(f"потеряно (спайки, LTP): {int(z.dropped)}, {int(z.stdp_dropped)} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
