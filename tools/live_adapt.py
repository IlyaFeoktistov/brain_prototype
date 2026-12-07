"""
Шаг 5 (в), цикл 6: мозг подстраивается при жизни. Сборка и адаптация как в tools/hippo_rest_adapt.py, затем
«жизнь» — life окон по 1 с: мозг слышит слова (случайное слово ON_MS, пауза до OFF_MS), вся пластичность мозга;
после каждого окна гомеостаз; пластичность торможения Vogels (cfg.vogels_areas += vogels=) — по спайкам каждый шаг
(rule=spike) или по частотам окна (rule=rate).
Каждые 10 окон — частоты EC, DG, CA3 и максимум окна 5 мс PC CA3 (судороги). В конце — опыт со словами
(tools/ca3_words.run): избирательность EC, DG, CA3.

    PYTHONPATH=tools:. .venv/bin/python tools/live_adapt.py [seed=1] [life=40] [vogels=entorhinal] [rule=spike] [reps=4]
"""

from __future__ import annotations

import random
import sys
import time

import torch

import ca3_words
import word_port
from brain.body import Words
from brain.config import BrainConfig
from brain.mind import Mind


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = seed, "small", ("words",), True
    extra = tuple(x for x in o.get("vogels", "entorhinal").split(",") if x)
    cfg.vogels_areas = tuple(cfg.vogels_areas) + extra
    # rule=spike — правило Vogels по спайкам каждый шаг (cfg.vogels_rule), rate — по частотам окна.
    cfg.vogels_rule = o.get("rule", "spike")
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    b.cfg.homeostasis = True
    b.run(2500.0, port.hear(None, 2500.0))
    for _ in range(int(o.get("adapt", 30))):
        b.homeostasis_update(b.observe(1000.0, port.hear(None, 1000.0)))
    print(f"сборка и адаптация {time.time() - t0:.0f} с; Vogels: {cfg.vogels_areas}", flush=True)
    ec, dg = b.areas["entorhinal"].E.slice, b.areas["dentate"].E.slice
    c = b.circuits["ca3"]
    pc = slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc)
    ie = [p for p in b.projections if getattr(p, "vogels", False) and p.post.name.startswith(extra)]
    rng = random.Random(seed)
    on, off = word_port.ON_MS, word_port.OFF_MS
    nw = b.cfg.words_count
    acc = torch.zeros(b.n, device=b.device)
    peak = 0.0
    for k in range(int(o.get("life", 40))):
        b.plasticity = True
        r_win = torch.zeros(b.n, device=b.device)
        t = 0.0
        while t < 1000.0:
            w = rng.randrange(nw)
            for seg, word in ((on, w), (off - on, None)):
                r = b.observe(seg, port.hear(word, seg))
                r_win += r * seg / 1000.0
                t += seg
        # Судороги — по окнам 5 мс в коротком срезе в конце окна.
        for _ in range(20):
            rr = b.observe(5.0, port.hear(None, 5.0))
            peak = max(peak, float(rr[pc].mean()))
        rates = r_win * 1000.0 / t
        b.homeostasis_update(rates)
        b.inhibitory_plasticity(rates)
        acc += rates
        if (k + 1) % 10 == 0:
            a = acc / 10
            wie = ", ".join(f"{p.name} {float(p.weight.float().mean()):.2f}" for p in ie)
            print(f"жизнь {k + 1} с: EC {float(a[ec].mean()):.2f} Гц, DG {float(a[dg].mean()):.2f}, CA3 PC "
                  f"{float(a[pc].mean()):.2f} (пик 5 мс {peak:.1f}); торможение {wie} [{time.time() - t0:.0f} с]",
                  flush=True)
            acc.zero_()
            peak = 0.0
    b.cfg.homeostasis = False
    ca3_words.run(b, port, o)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
