"""
Шаг 5 (в), цикл 12: запись спайков гранулярных DG из мозга в покое — для подачи в стенд CA3 (tools/mf_detonation.py
dg=…): поджигают ли судороги CA3 сами всплески DG мозга (на стенде с независимым пуассоном покой чистый).
Окна по 5 мс (выгрузка мозга кусками CHUNK шагов) — число спайков клетки в окне; время внутри окна стенд разыгрывает.

    PYTHONPATH=tools:. .venv/bin/python tools/dg_record.py cache=runs/chat5e_s1.pt [t=10000] [out=runs/dg_rest_s1.pt]
"""

from __future__ import annotations

import sys
import time

import torch

from bg_pfc_learn import setup

BIN_MS = 5.0


def main(o: dict) -> None:
    t0 = time.time()
    b, _, port = setup(o)
    b.plasticity = False
    dg = b.areas["dentate"].E.slice
    T = float(o.get("t", 10000))
    rows = []
    for _ in range(int(T / BIN_MS)):
        r = b.observe(BIN_MS, port.hear(None, BIN_MS))
        rows.append((r[dg] * BIN_MS / 1000.0).round().to(torch.uint8).cpu())
    R = torch.stack(rows)
    pop = R.float().mean(1) * 1000.0 / BIN_MS
    out = o.get("out", "runs/dg_rest_s1.pt")
    torch.save({"counts": R, "bin_ms": BIN_MS, "cache": o["cache"]}, out)
    print(f"DG {R.shape[1]} клеток, {T / 1000:.0f} с: {float(pop.mean()):.2f} Гц, пик окна 5 мс {float(pop.max()):.1f} Гц, "
          f"CV {float(pop.std() / pop.mean()):.1f}; {out} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
