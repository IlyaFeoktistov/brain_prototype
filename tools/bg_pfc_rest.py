"""
Этап «а» (brain/bg_pfc.py): покой префронтальной петли BG в словесном мозге — частоты типов сети
Lindahl против авторов (MSN 0.01–2, FSN 10–20, SNr 20–35 Гц; Mallet 2008 — GPe 33.6, STN 14.9 Гц),
вход коры (попугаи) против частоты авторов, потери спайков, скорость шага.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_pfc_rest.py [seed=1] [warm=500] [t=2000]
"""

from __future__ import annotations

import os
import sys
import time

import torch

import word_port
from brain.body import Words


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    t0 = time.time()
    mind, b = word_port.build({"seed": seed, "size": "small"})
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    # Мозг как в опыте E1 (tools/e1_in_brain.build): разгон 2.5 с, адаптация с гомеостазом окнами
    # по 1 с (adapt=); cache= — сохранить / загрузить состояние после адаптации.
    cache = o.get("cache")
    if cache and os.path.exists(cache):
        b.load_state_dict(torch.load(cache, map_location=b.device, weights_only=False))
        print(f"мозг из {cache}", flush=True)
    elif int(o.get("adapt", 0)):
        b.cfg.homeostasis = True
        b.run(2500.0, port.hear(None, 2500.0))
        for _ in range(int(o["adapt"])):
            b.homeostasis_update(b.observe(1000.0, port.hear(None, 1000.0)))
        b.cfg.homeostasis = False
        if cache:
            torch.save(b.state_dict(), cache)
    b.plasticity = False
    z = b.circuits["bg_pfc"]
    n = z.net
    print(f"мозг собран за {time.time() - t0:.0f} с; клеток {b.n}; K входов коры: {z.cortex_k}; окно синапсов {z.max_deg}", flush=True)
    if o.get("cortex") == "poisson":
        z.poisson_cortex = True
        print("вход коры — пуассон авторов (сверка переноса)")
    warm, T = float(o.get("warm", 500)), float(o.get("t", 2000))
    b.observe(warm, port.hear(None, warm))
    torch.cuda.synchronize()
    drop0 = int(z.dropped)
    t1 = time.time()
    r = b.observe(T, port.hear(None, T))
    torch.cuda.synchronize()
    dt = time.time() - t1
    area = b.areas["bg_pfc"]
    rz = r[area.cells]                       # порядок зоны: SNr, затем M1 … ST
    rn = torch.empty_like(rz)
    rn[z.order] = rz                         # порядок сети
    print(f"{T:.0f} мс модели за {dt:.0f} с ({dt / (T / b.cfg.dt_ms) * 1000:.1f} мс на шаг мозга); потеряно спайков {int(z.dropped) - drop0} (на прогреве {drop0})")
    for p in n.pops:
        a, zz = n.off[p]
        x = rn[a:zz]
        print(f"  {p}: {float(x.mean()):6.2f} Гц (медиана {float(x.median()):5.2f}, молчат {float((x == 0).float().mean()) * 100:3.0f}%)")
    # Получатели SNr → MD (этап «б») и их окружение.
    for name in ("md", "trn_md"):
        x = r[b.areas[name].E.start:b.areas[name].E.start + b.areas[name].E.size]
        print(f"  {name}: {float(x.mean()):6.2f} Гц (молчат {float((x == 0).float().mean()) * 100:3.0f}%)")
    for name in ("prefrontal", "goal"):
        if name in b.areas and b.areas[name].layers is not None:
            e = b.areas[name].layers["L23"]["E"]
            print(f"  {name} L2/3 E: {float(r[e.start:e.start + e.size].mean()):6.2f} Гц")
    cort = r[torch.cat([s.reshape(-1) for s in z.cortex_src]).unique()]
    print(f"  пул коры: {float(cort.mean()):.2f} Гц (K под {z.cortex_rest_hz:.2f})")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
