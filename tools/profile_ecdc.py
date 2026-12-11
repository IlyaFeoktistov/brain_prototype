"""
Профиль словесного мозга на учёбе пути кора → EC (сборка tools/ec_dc.py, кэш развитого мозга): что съедает шаг —
ядра видеокарты и Python.

    PYTHONPATH=tools:. .venv/bin/python tools/profile_ecdc.py [load=runs/ecdc_s1.pt] [ms=600] [prof_ms=100]
"""

from __future__ import annotations

import cProfile
import dataclasses
import pstats
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

import ec_dc
from brain import anatomy
from brain.body import Words
from brain.config import BrainConfig
from brain.mind import Mind


def build(o: dict):
    full = anatomy.pathways

    def with_k(c):
        return [dataclasses.replace(p, k=p.k_data) if (p.src == "association" and p.dst == "entorhinal") else p
                for p in full(c)]
    anatomy.pathways = with_k
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = 1, "small", ("words",), True
    cfg.dc_paths = (ec_dc.PATH,)
    cfg.dc_rule, cfg.dc_x_tar, cfg.dc_theta_mv = "power", 0.042, 0.0
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    b.cfg.event_overflow = "warn"
    b.load_state_dict(torch.load(o.get("load", "runs/ecdc_s1.pt"), map_location=b.device, weights_only=False))
    b.plasticity = False
    return b, Words.of(b)


def main(o: dict) -> None:
    t0 = time.time()
    b, port = build(o)
    print(f"собран и загружен за {time.time() - t0:.0f} с; клеток {b.n}, синапсов {b.n_synapses}", flush=True)
    ms = float(o.get("ms", 600))
    for name, c in b.circuits.items():
        if hasattr(c, "max_deg"):
            d = c.deg[:-1].float()
            print(f"{name}: окно доставки {c.max_deg} синапсов на клетку, степень средняя {float(d.mean()):.0f}", flush=True)

    def present(w: int, t: float) -> None:
        b.dc_normalize()
        b.dc_on = True
        b.observe(t, port.hear(w, t))
        b.dc_on = False

    present(0, 200.0)
    torch.cuda.synchronize()
    t = time.time()
    present(1, ms)
    torch.cuda.synchronize()
    wall = time.time() - t
    print(f"{ms:.0f} мс модели за {wall:.1f} с → ×{wall / ms * 1000:.1f} медленнее реального; "
          f"шаг {wall / (ms / b.cfg.dt_ms) * 1000:.2f} мс", flush=True)
    for name, c in b.circuits.items():
        if hasattr(c, "syn_peak"):
            print(f"{name}: пик за подшаг — спайков {int(c.spike_peak)}, их синапсов {int(c.syn_peak)}; потеряно {float(c.dropped):.0f}",
                  flush=True)
    print(f"мозг: потеряно событий {float(b.dropped):.0f}", flush=True)
    pm = float(o.get("prof_ms", 100))
    pr = cProfile.Profile()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        pr.enable()
        present(2, pm)
        torch.cuda.synchronize()
        pr.disable()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70))
    pstats.Stats(pr).sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
