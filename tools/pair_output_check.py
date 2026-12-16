"""
Шаг 3 цепи (память → кора, ROADMAP): держит ли выход памяти плитку L2/3 удерживаемого слова. Мозг из зон цепи,
слово 200 мс, затем 1.5 с тишины — частота плитки L2/3 слова и чужих, с выходом памяти и без (out_w = 0), при
множителях выхода.

    PYTHONPATH=. .venv/bin/python tools/pair_output_check.py [gains=0,1,3] [seed=1]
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
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), int(o.get("seed", 1)), True
    flags.configure(cfg, {"small_columns": True, "pair_memory": True})
    cfg.size, cfg.event_overflow = "81000", "warn"
    cfg.only_areas = ("association", "pair_memory")
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    develop(mind, 5.0)
    b.plasticity = False
    port = Words.of(b)
    z = b.circuits["pair_memory"]
    l23 = word_tiles(b, "L23")
    base_w = z.out_w.clone()
    words = [0, 14, 20]
    for g in [float(x) for x in o.get("gains", "0,1,3").split(",")]:
        z.out_w.copy_(base_w * g)
        acc = torch.zeros(3, 3)
        for _ in range(4):
            for i, w in enumerate(words):
                b.observe(2500.0, port.hear(None, 2500.0))
                on = b.observe(200.0, port.hear(w, 200.0))
                after = b.observe(1500.0, port.hear(None, 1500.0))
                acc[i] += torch.tensor([float(on[l23[w]].mean()), float(after[l23[w]].mean()),
                                        float(sum(after[l23[v]].mean() for v in words if v != w) / 2)])
        acc /= 4
        print(f"выход ×{g:g}: плитка слова на слове / после (0–1.5 с) / чужие после, Гц: "
              + "; ".join(f"{a:.1f} / {c:.1f} / {d:.1f}" for a, c, d in acc.tolist()) + f" [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
