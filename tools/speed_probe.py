"""
На что уходит время шага мозга: 0.2 с жизни без сборки и без графа, профилировщик видеокарты раскладывает время ядер
по меткам — сети зон по отдельности и остальной шаг (кора, таламус, доставка). Весь замер ~30 с.

    PYTHONPATH=. .venv/bin/python tools/speed_probe.py [brain=runs/learned_s1_ec3swr.pt] [ms=200]
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("BRAIN_COMPILE", "0")

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from brain.mind import Mind


def main(o: dict) -> None:
    mind = Mind.load(o.get("brain", "runs/learned_s1_ec3swr.pt"))
    mind.cfg.autosave = False
    b = mind.brain
    b.plasticity = False
    for k, c in b.circuits.items():
        f = c.step

        def wrap(*a, _k=k, _f=f, **kw):
            with record_function(f"зона {_k}"):
                return _f(*a, **kw)

        c.step = wrap
    steps = int(float(o.get("ms", 200)) / b.cfg.dt_ms) // b.CHUNK
    b._chunk(False)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        t = time.time()
        for _ in range(steps):
            with record_function("шаг"):
                b._chunk(False)
        torch.cuda.synchronize()
        wall = time.time() - t
    ev = {e.key: e for e in p.key_averages()}
    total = ev["шаг"].device_time_total
    print(f"{steps * b.CHUNK} шагов: стена {wall:.1f} с, ядра видеокарты {total / 1e6:.2f} с", flush=True)
    rest = total
    for k in b.circuits:
        x = ev[f"зона {k}"].device_time_total
        rest -= x
        print(f"  зона {k}: {x / total * 100:.0f}% ядер", flush=True)
    print(f"  остальной шаг: {rest / total * 100:.0f}% ядер", flush=True)
    top = sorted((e for e in p.key_averages() if not e.key.startswith(("шаг", "зона"))),
                 key=lambda e: -e.self_device_time_total)[:12]
    for e in top:
        print(f"    {e.self_device_time_total / total * 100:4.1f}%  x{e.count:6d}  {e.key[:70]}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
