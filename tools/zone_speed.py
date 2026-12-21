"""
Сколько стоит каждая зона рабочего мозга чата: тот же мозг (флаги tools/pair_chat_check.py mem=ecker bg=1 speech=1
scale=1 ec3=1 swr=1) целиком и без одной зоны, время на 2 с жизни (без развития, после прогрева графа).

    PYTHONPATH=. .venv/bin/python tools/zone_speed.py [ms=2000]
"""

from __future__ import annotations

import sys
import time

import torch

from brain import flags
from brain.config import BrainConfig
from brain.mind import Mind

CHAIN = ("association", "ca3", "bg_pfc", "thalamus", "trn_motor", "motor")


def build(only: tuple) -> Mind:
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), 1, True
    flags.configure(cfg, {"small_columns": True, "pair_memory": False, "pair_ca3": False, "ca3_ecker": "ca3" in only,
                          "bg_words": "bg_pfc" in only, "bg_gpe_snr_diffuse": "bg_pfc" in only,
                          "speech_out": "bg_pfc" in only and "motor" in only, "bg_channel_scaling": "bg_pfc" in only})
    cfg.ec3_hold = "ca3" in only
    cfg.swr_depression = "ca3" in only
    cfg.compile_step = False
    cfg.event_overflow = "warn"
    cfg.size = "81000"
    cfg.only_areas = only
    cfg.autosave = False
    return Mind(cfg)


def main() -> None:
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    ms = float(o.get("ms", 2000))
    rows = []
    for drop in (None,) + CHAIN[:3]:
        only = tuple(a for a in CHAIN if a != drop)
        try:
            m = build(only)
        except Exception as e:                       # зона нужна другой (стык) — пишем и идём дальше
            print(f"без {drop}: не собирается ({e})", flush=True)
            continue
        b = m.brain
        b.plasticity = False
        b.observe(200.0)
        torch.cuda.synchronize()
        t = time.time()
        b.observe(ms)
        torch.cuda.synchronize()
        dt = time.time() - t
        rows.append((drop, b.n, dt))
        print(f"{'целиком' if drop is None else 'без ' + drop}: {b.n} клеток, {dt / (ms / 1000):.1f} с на 1 с жизни",
              flush=True)
        del m, b
        torch.cuda.empty_cache()
    full = rows[0][2]
    for drop, n, dt in rows[1:]:
        print(f"  {drop}: ~{(full - dt) / full * 100:.0f}% времени", flush=True)


if __name__ == "__main__":
    main()
