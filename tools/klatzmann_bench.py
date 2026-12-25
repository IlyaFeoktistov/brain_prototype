"""
Сверка переноса Klatzmann 2025 (brain/klatzmann_net.py) с кодом авторов (~/.brain/klatzmann/klatzmann_data.npz —
выгрузка scripts/run_ref.py): 1) производные матрицы связей; 2) пробы с шумом авторов (их ξ) — ход частот по шагам;
3) доля попаданий опыта Figure 2 (200 / 250 / 300 пА, своё зерно шума) против их кода на 200 пробах.

    PYTHONPATH=. .venv/bin/python tools/klatzmann_bench.py [B=200]
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from brain.klatzmann_net import DT, PFC, KlatzmannNet, detection, load


def main(o: dict) -> None:
    d = load()
    net = KlatzmannNet(1, "cuda")
    for k in ("j_ns", "j_as", "j_nie", "w_e_n", "w_e_a", "w_i_n", "w_i_a"):
        mine, ref = getattr(net, k).cpu().numpy(), d["ref_" + k]
        print(f"{k:6s} наиб. отн. расхождение {np.max(np.abs(mine - ref)) / max(np.max(np.abs(ref)), 1e-30):.2e}")
    print(f"fln_m  наиб. расхождение {np.max(np.abs(net.fln - d['ref_fln_m'])):.2e}")
    pfc = net.areas.index(PFC)
    for name, cur, sigma in (("det300", 300, 0.0), ("noise250_s1", 250, 5.0), ("noise300_s2", 300, 5.0)):
        ref = d[f"run_{name}_r1"]
        xi = [torch.as_tensor(d[f"run_{name}_xi_{c}"], device="cuda", dtype=torch.float64) for c in ("1", "2", "i")]
        n = KlatzmannNet(1, "cuda", sigma)
        steps = ref.shape[0] - 1
        tt = np.linspace(0, steps * DT, steps + 1)
        ext = torch.zeros(1, n.n, device="cuda", dtype=torch.float64)
        out = [n.r1[0].cpu().numpy()]
        for k in range(1, steps + 1):
            ext[0, 0] = cur if 0.1 < tt[k] <= 0.15 else 0.0
            n.step(ext, xi=(xi[0][k][None], xi[1][k][None], xi[2][k][None]))
            out.append(n.r1[0].cpu().numpy())
        out = np.array(out)
        err = np.nanmax(np.abs(out - ref))
        print(f"{name}: наиб. расхождение частот {err:.2e} Гц; 9/46d в конце {out[-1, pfc]:.2f} (авторы {ref[-1, pfc]:.2f}), "
              f"V1 макс {out[:, 0].max():.2f} ({ref[:, 0].max():.2f})")
    B = int(o.get("B", 200))
    hits = [detection(c, B, seed=c)[1] for c in (200, 250, 300)]
    print("доля попаданий 200/250/300 пА: перенос " + " / ".join(f"{h:.3f}" for h in hits) +
          f" (B={B}); код авторов " + " / ".join(f"{h:.3f}" for h in d["ref_hits"]) + " (200 проб); ноутбук 0.22 / 0.34 / 0.60 (50)")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
