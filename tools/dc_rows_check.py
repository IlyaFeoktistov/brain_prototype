"""
Сверка шага блока Diehl & Cook (правило "power") на настоящем мозге: счёт по строкам выстреливших (engine._dc,
2026-12-11) против формулы по всей матрице (прежний код). Мозг — сборка ec_dc (кэш), 200 мс со словом, затем
steps вызовов _dc на спайках последнего шага; веса пути сравниваются после каждого.

    PYTHONPATH=tools:. .venv/bin/python tools/dc_rows_check.py [load=runs/ecdc_s1.pt] [steps=5]
"""

from __future__ import annotations

import math
import sys

import torch

import profile_ecdc


def main(o: dict) -> None:
    b, port = profile_ecdc.build(o)
    cfg = b.cfg
    p = b.dc[0]
    b.dc_normalize()
    b.dc_on = True
    b.observe(200.0, port.hear(0, 200.0))
    b.dc_on = False
    post = slice(p.post.start, p.post.stop)
    if not (b.spikes[post] > 0).any():
        # Чтобы правило работало: спайки части клеток поста (выдуманные, для сверки формулы).
        b.spikes[post] = (torch.rand(p.post.stop - p.post.start, device=b.device) < 0.01).float()
    dt = cfg.dt_ms
    for s in range(int(o.get("steps", 5))):
        W = p.weight.clone()
        tr = b.dc_pre.clone()
        tr.mul_(math.exp(-dt / cfg.dc_tau_pre_ms)).add_(b.spikes)
        fired = b.spikes[post]
        trace_pre = tr.index_select(0, p.pre.flatten().long()).view(p.pre.shape)
        room = (1.0 - W / (cfg.dc_cap * p.dc_mean)).clamp_(min=0.0)
        W.add_(cfg.dc_ltp * (trace_pre - cfg.dc_x_tar) * room.pow(cfg.dc_mu) * fired[:, None] * p.dc_mean)
        W.clamp_(0.0, cfg.dc_cap * p.dc_mean)
        before = p.weight.clone()
        b._dc()
        print(f"шаг {s}: выстрелило клеток поста {int((fired > 0).sum())}, изменилось весов "
              f"{int((p.weight != before).sum())}, расхождение с формулой по матрице макс "
              f"{float((p.weight - W).abs().max()):.3e}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
