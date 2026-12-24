"""
Скорость рабочего мозга чата: секунд счёта на 1 с жизни — как загружен (CUDA-граф), раскладка шага по частям (без
графа, с синхронизацией: сети зон по отдельности и остальной шаг) и с собранным шагом (cfg.compile_step).

    PYTHONPATH=. .venv/bin/python tools/speed_probe.py [brain=runs/learned_s1_ec3swr.pt] [ms=1000] [compile=1]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.mind import Mind


def timed(b, ms: float) -> float:
    torch.cuda.synchronize()
    t = time.time()
    b.observe(ms)
    torch.cuda.synchronize()
    return (time.time() - t) / (ms / 1000.0)


def main(o: dict) -> None:
    mind = Mind.load(o.get("brain", "runs/learned_s1_ec3swr.pt"))
    mind.cfg.autosave = False
    b = mind.brain
    b.plasticity = False
    ms = float(o.get("ms", 1000))
    print(f"клеток {b.n}, шаг {b.cfg.dt_ms} мс, compile_step {b.cfg.compile_step}, сети зон {list(b.circuits)}",
          flush=True)
    b.observe(200.0)
    print(f"как загружен (граф): {timed(b, ms):.1f} с на 1 с жизни", flush=True)

    # Раскладка без графа: время каждой сети зоны в шаге и всего шага.
    spent = {k: 0.0 for k in b.circuits}
    orig = {}
    for k, c in b.circuits.items():
        orig[k] = c.step

        def wrap(*a, _k=k, _f=c.step, **kw):
            torch.cuda.synchronize()
            t0 = time.time()
            out = _f(*a, **kw)
            torch.cuda.synchronize()
            spent[_k] += time.time() - t0
            return out

        c.step = wrap
    steps = int(200 / b.cfg.dt_ms) // b.CHUNK
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(steps):
        b._chunk(False)
    torch.cuda.synchronize()
    total = time.time() - t
    n = steps * b.CHUNK
    print(f"без графа: {total / n * 1000:.2f} мс на шаг ({total / 0.2:.1f} с на 1 с жизни)", flush=True)
    for k, v in spent.items():
        print(f"  сеть {k}: {v / n * 1000:.2f} мс на шаг ({v / total * 100:.0f}%)", flush=True)
    print(f"  остальной шаг (кора, таламус, доставка): {(total - sum(spent.values())) / n * 1000:.2f} мс", flush=True)
    for k, f in orig.items():
        b.circuits[k].step = f

    if o.get("compile", "1") == "1":
        b.cfg.compile_step = True
        b.recompile()
        t = time.time()
        b.observe(200.0)
        print(f"сборка шага: {time.time() - t:.0f} с", flush=True)
        print(f"собранный шаг (граф): {timed(b, ms):.1f} с на 1 с жизни", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
