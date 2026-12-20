"""
Сверка переноса CA3 Ecker et al. 2022 (brain/ecker_ca3.py) с эталоном авторов: их матрица весов sym, 10 с спонтанной
сети; спайки — в runs/ecker_torch_s<зерно>.npz для анализа авторов (tools/ecker_analyse.py в их окружении Brian2).

    PYTHONPATH=. .venv/bin/python tools/ecker_bench.py [seed=12345] [ms=10000]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
from scipy.sparse import load_npz

from brain.ecker_ca3 import DT, N_PC, N_BC, EckerCA3

WMX = "/home/ifeoktistov/.brain/ecker_src/ca3net/files/wmx_sym_0.5_linear.npz"


def main(o: dict) -> None:
    seed, ms = int(o.get("seed", 12345)), float(o.get("ms", 10000))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = load_npz(WMX).tocoo()
    wt = torch.sparse_coo_tensor(np.vstack([w.row, w.col]), w.data.astype(np.float32), (N_PC, N_PC))
    net = EckerCA3(wt, dev, seed)
    steps = int(ms / DT)
    pc_t, pc_i, bc_t, bc_i = [], [], [], []
    rate_pc = torch.zeros(steps, device=dev)
    rate_bc = torch.zeros(steps, device=dev)
    t0 = time.time()
    chunk = []
    for k in range(steps):
        sp, sb = net.step()
        rate_pc[k] = sp.sum()
        rate_bc[k] = sb.sum()
        chunk.append((k, sp, sb))
        if len(chunk) == 1000 or k == steps - 1:
            for kk, a, b in chunk:
                ia = a.nonzero().squeeze(1).cpu().numpy()
                ib = b.nonzero().squeeze(1).cpu().numpy()
                pc_t.append(np.full(len(ia), kk * DT)); pc_i.append(ia)
                bc_t.append(np.full(len(ib), kk * DT)); bc_i.append(ib)
            chunk = []
        if (k + 1) % 10000 == 0:
            print(f"  {(k + 1) * DT / 1000:.0f} с модели за {time.time() - t0:.0f} с", flush=True)
    rp = (rate_pc / N_PC / (DT * 1e-3)).cpu().numpy().reshape(-1, 10).mean(1)   # как preprocess_monitors авторов
    rb = (rate_bc / N_BC / (DT * 1e-3)).cpu().numpy().reshape(-1, 10).mean(1)
    out = f"runs/ecker_torch_s{seed}.npz"
    np.savez(out, pc_t=np.concatenate(pc_t), pc_i=np.concatenate(pc_i), bc_t=np.concatenate(bc_t),
             bc_i=np.concatenate(bc_i), rate_pc=rp, rate_bc=rb)
    print(f"PC {rp.mean():.3f} Гц, BC {rb.mean():.3f} Гц; записано {out} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
