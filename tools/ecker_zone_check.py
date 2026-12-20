"""
Проверка ядра зоны CA3 Ecker (brain/ecker_zone.py: доставка по событиям, шаг мозга 0.5 мс = 5 подшагов) против
сверенного стенда (tools/ecker_bench.py): выученная матрица авторов, 10 с тишины → runs/ecker_zone_s<зерно>.npz для
tools/ecker_analyse.py. graph=1 — шаг CUDA-графом, как в мозге.

    PYTHONPATH=. .venv/bin/python tools/ecker_zone_check.py [seed=12345] [ms=10000] [graph=0]
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch
from scipy.sparse import load_npz

from brain.ecker_ca3 import N_BC, N_PC
from brain.ecker_zone import EckerZone

WMX = "/home/ifeoktistov/.brain/ecker_src/ca3net/files/wmx_sym_0.5_linear.npz"


def main(o: dict) -> None:
    seed, ms = int(o.get("seed", 12345)), float(o.get("ms", 10000))
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    area = NS(E=NS(size=N_PC, start=0, stop=N_PC), I=NS(size=N_BC, start=N_PC))
    z = EckerZone(area, 0.5, dev, torch.Generator().manual_seed(seed), [], [], None, seed)
    w = load_npz(WMX).tocoo()
    z.load_weights(w.row, w.col, w.data)
    steps = int(ms / 0.5)
    cnt_pc = torch.zeros(steps, device=dev)
    cnt_bc = torch.zeros(steps, device=dev)
    rec = torch.zeros(steps, N_PC, dtype=torch.bool, device=dev) if steps * N_PC <= 4e8 else None
    t0 = time.time()
    k_ = torch.zeros((), dtype=torch.long, device=dev)

    def one():
        _, f = z.step(None, None, None)
        cnt_pc.index_put_((k_,), f[:N_PC].sum().float())
        cnt_bc.index_put_((k_,), f[N_PC:].sum().float())
        rec.index_put_((k_,), f[:N_PC])
        k_.add_(1)

    if o.get("graph") == "1":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                one()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(100):
                one()
        for _ in range((steps - 3) // 100):
            g.replay()
    else:
        for _ in range(steps):
            one()
    torch.cuda.synchronize()
    n = int(k_) // 2 * 2
    print(f"{n * 0.5 / 1000:.1f} с модели за {time.time() - t0:.0f} с; потеряно спайков {int(z.dropped)}", flush=True)
    pc_t, pc_i = (rec[:n].nonzero().cpu().numpy() * np.array([0.5, 1])).T
    rp = (cnt_pc[:n] / N_PC / 0.5e-3).cpu().numpy().reshape(-1, 2).mean(1)
    rb = (cnt_bc[:n] / N_BC / 0.5e-3).cpu().numpy().reshape(-1, 2).mean(1)
    out = f"runs/ecker_zone_s{seed}.npz"
    np.savez(out, pc_t=pc_t, pc_i=pc_i.astype(int), rate_pc=rp, rate_bc=rb, bc_t=np.zeros(0), bc_i=np.zeros(0))
    print(f"PC {rp.mean():.3f} Гц, BC {rb.mean():.3f} Гц → {out}", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
