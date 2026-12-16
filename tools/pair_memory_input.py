"""
Стык памяти пар (ISSUES 61): частота клеток L4 по плиткам слов и ансамблей зоны — в покое и на каждом слове.
Зона без мозга совпадает с эталоном авторов (E 1.64 / I 2.48 Гц), в мозге — E 9.3 / I 100: смотрим вход.

    PYTHONPATH=. .venv/bin/python tools/pair_memory_input.py [develop=5]
"""

from __future__ import annotations

import sys
import time

import torch

from brain import flags
from brain.body import Words
from brain.config import BrainConfig
from brain.develop import develop
from brain.lkd_memory import word_tiles
from brain.mind import Mind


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
    l4 = word_tiles(b, "L4")
    print(f"собран [{time.time() - t0:.0f} с]; слов {len(l4)}, клеток L4 на плитку {[len(x) for x in l4]}", flush=True)
    develop(mind, float(o.get("develop", 5)))
    b.plasticity = False

    def show(tag, r):
        t = [float(r[x].mean()) for x in l4]
        m = [float(r[area.E.slice][mm].mean()) for mm in z.members]
        print(f"{tag}: L4 плиток, Гц {' '.join(f'{x:.1f}' for x in t)} | ансамбли {' '.join(f'{x:.1f}' for x in m)} | "
              f"память E {float(r[area.E.slice].mean()):.2f} I {float(r[area.I.slice].mean()):.2f}", flush=True)

    show("покой", b.observe(2000.0, port.hear(None, 2000.0)))
    for w in range(len(l4)):
        show(f"слово {w + 1}", b.observe(200.0, port.hear(w, 200.0)))
        b.observe(800.0, port.hear(None, 800.0))
    print(f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
