"""
Подбор на ходу (одним прогоном): мозг живёт, параметр меняется каждые step мс, первую settle мс отбрасываем,
дальше меряем; проход вниз и обратно вверх — проверка, что медленные процессы не сдвигают ответ (гистерезис).
what=va — сдвиг подпора таламуса VA/VLa (cfg.nucleus_bias_mv, против GPi, которого в частичном мозге нет);
what=tc — сетка U депрессии (cfg.nucleus_stp thalamus → motor) × множитель веса таламус → моторная кора.

    PYTHONPATH=. .venv/bin/python tools/live_sweep.py [what=va] [seed=1] [mv=0,-10,...] [step=3000] [settle=1000]
    PYTHONPATH=. .venv/bin/python tools/live_sweep.py what=tc [u=0.45,0.2,0.1,0.05] [w=1,0.5,0.25,0.1]
"""

from __future__ import annotations

import sys

import torch

from brain import flags
from brain.config import BrainConfig
from brain.lkd_memory import word_tiles
from brain.mind import Mind


def main(o: dict) -> None:
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), int(o.get("seed", 1)), True
    flags.configure(cfg, {"small_columns": True, "pair_memory": False, "pair_ca3": True, "bg_words": True,
                          "bg_hippo": True, "bg_gpe_snr_diffuse": True, "speech_out": True})
    cfg.only_areas = ("association", "ca3", "bg_pfc", "thalamus", "trn_motor", "motor")
    cfg.size, cfg.event_overflow = "81000", "warn"
    if o.get("snr"):
        k, mv = o["snr"].split(":")
        cfg.speech_snr = (int(k), float(mv))
    b = Mind(cfg).brain
    th, snr = b.areas["thalamus"].E, b.areas["bg_pfc"].E
    mt = word_tiles(b, "L23", area="motor")
    n = len(mt)
    base = b.bias[th.slice].clone()
    step, settle = float(o.get("step", 3000)), float(o.get("settle", 1000))
    vals = [float(x) for x in o.get("mv", "0,-10,-20,-30,-40,-50,-60,-76").split(",")]
    b.run(1000.0, None)
    if o.get("what") == "tc":
        tc(b, th, snr, mt, n, o, step, settle)
        return
    print("сдвиг мВ | таламус Гц (группы мин–макс) | SNr | моторная L2/3 | корр. моторная—таламус", flush=True)
    for v in vals + vals[-2::-1]:
        b.bias[th.slice] = base + v
        b.run(settle, None)
        r = b.observe(step - settle, None)
        tg = torch.stack([r[th.start + torch.arange(w, th.size, n, device=r.device)].mean() for w in range(n)])
        mg = torch.stack([r[c].mean() for c in mt])
        c = float(torch.corrcoef(torch.stack([mg, tg]))[0, 1])
        print(f"{v:7.1f} | {float(tg.mean()):5.1f} ({float(tg.min()):4.1f}–{float(tg.max()):4.1f}) | "
              f"{float(r[snr.slice].mean()):4.1f} | {float(mg.mean()):5.2f} | {c:+.2f}", flush=True)


def measure(b, th, snr, mt, n, ms):
    r = b.observe(ms, None)
    tg = torch.stack([r[th.start + torch.arange(w, th.size, n, device=r.device)].mean() for w in range(n)])
    mg = torch.stack([r[c].mean() for c in mt])
    hi = tg > tg.median()
    return (f"таламус {float(tg.mean()):5.1f} ({float(tg.min()):4.1f}–{float(tg.max()):4.1f}) | моторная L2/3 "
            f"{float(r[b.areas['motor'].layers['L23']['E'].slice].mean()):5.2f}, плитки сильн./слаб. таламуса "
            f"{float(mg[hi].mean()):5.2f}/{float(mg[~hi].mean()):5.2f} | корр {float(torch.corrcoef(torch.stack([mg, tg]))[0, 1]):+.2f}")


def tc(b, th, snr, mt, n, o, step, settle):
    """Сетка: U депрессии таламус → моторная кора × множитель веса пути (обе ветви L1 и L3)."""

    ps = [p for p in b.projections if p.name.startswith("thalamus -> motor")]
    w0 = [p.weight.clone() for p in ps]
    us = [float(x) for x in o.get("u", "0.45,0.2,0.1,0.05").split(",")]
    ws = [float(x) for x in o.get("w", "1,0.5,0.25,0.1").split(",")]
    print("U | вес × | " + "таламус | моторная | корр", flush=True)
    for u in us:
        for f in ws:
            b.stp_u_cell[th.slice] = u
            for p, w in zip(ps, w0):
                p.weight.copy_(w * f)
            b.run(settle, None)
            print(f"{u:4.2f} | {f:4.2f} | " + measure(b, th, snr, mt, n, step - settle), flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
