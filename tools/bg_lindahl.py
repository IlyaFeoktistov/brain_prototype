"""
Стенд сети BG Lindahl & Hellgren Kotaleski 2016 — сама сеть в brain/lindahl_net.py (оттуда же её берёт
зона мозга bg_pfc); здесь — прогон с частотами и картинкой.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_lindahl.py par=~/.brain/lindahl/dump/fig1_Beta_0_10000.json \\
        seed=1 t=2000 rec=1000 nsub=10 device=cpu threads=4 out=/tmp/bgl/beta0
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

from brain.lindahl_net import DT, NET, REC, REC_OF_ID, Net, _pick_sources, _sets, _substeps  # noqa: F401


def main(opts: dict) -> None:
    torch.set_num_threads(int(opts.get("threads", 4)))
    par = json.load(open(os.path.expanduser(opts["par"])))
    seed = int(opts.get("seed", 1))
    dev = opts.get("device", "cpu")
    torch.manual_seed(seed)
    t0 = time.time()
    B = int(opts.get("B", 1))
    net = Net(par, seed, dev, int(opts.get("nsub", 10)), B=B, compile_=bool(int(opts.get("compile", 0))),
              fp32=bool(int(opts.get("fp32", 0))))
    T = float(opts.get("t", net.t_stop))
    rec0 = float(opts.get("rec", 1000.0))
    print(f"сборка {time.time() - t0:.0f} с: клеток {net.N}, входов {net.M - net.N}, синапсов {int(net.deg.sum())}, "
          f"задержка до {net.D - 1} шагов, строк {B}", flush=True)
    steps = int(round(T / DT))
    bin_ms = 5.0
    per_bin = int(round(bin_ms / DT))
    n_bins = steps // per_bin
    pop_of = torch.zeros(net.N, dtype=torch.long)
    for i, p in enumerate(net.pops):
        a, z = net.off[p]
        pop_of[a:z] = i
    onehot = torch.nn.functional.one_hot(pop_of, len(net.pops)).to(torch.float64).to(dev)
    hist = torch.zeros(n_bins, B, len(net.pops), dtype=torch.float64, device=dev)
    cnt = torch.zeros(B, net.N, dtype=torch.float64, device=dev)
    t1 = time.time()
    for k in range(steps):
        s = net.step().to(torch.float64)
        b = k // per_bin
        if b < n_bins:
            hist[b] += s @ onehot
        if k * DT >= rec0:
            cnt += s
        if k and k % int(round(500.0 / DT)) == 0:
            print(f"  {k * DT:.0f} мс, {time.time() - t1:.0f} с", flush=True)
    dur = (T - rec0) / 1000.0
    print(f"счёт {time.time() - t1:.0f} с; частоты {rec0:.0f}–{T:.0f} мс (Гц на клетку, среднее строк):", flush=True)
    rates = {}
    for i, p in enumerate(net.pops):
        a, z = net.off[p]
        r = cnt[:, a:z] / dur
        rates[p] = float(r.mean())
        row = " ".join(f"{float(x):.2f}" for x in r.mean(1)) if B > 1 else ""
        print(f"  {p}: {float(r.mean()):7.2f}  (медиана {float(r.median()):6.2f}, молчат {float((r == 0).double().mean()) * 100:4.0f}%) {row}", flush=True)
    out = opts.get("out")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        sizes = torch.tensor([net.off[p][1] - net.off[p][0] for p in net.pops], dtype=torch.float64, device=dev)
        hz = (hist.mean(1) / sizes / (bin_ms / 1000.0)).cpu()
        torch.save({"rates": rates, "hist": hz, "pops": net.pops, "bin_ms": bin_ms, "opts": opts}, out + ".pt")
        import plots
        t_ms = (torch.arange(n_bins) + 1) * bin_ms
        groups = [("стриатум", ["M1", "M2", "FS"]), ("GPe", ["GA", "GI", "GF"]), ("STN, SNr", ["ST", "SN"])]
        panels = [{"label": f"{lab}\nГц на клетку", "series": {p: hz[:, net.pops.index(p)] for p in ps if p in net.pops},
                   "smooth": 4} for lab, ps in groups]
        plots.timeline(out + ".png", t_ms, panels, title=f"BG Lindahl 2016 (порт): {os.path.basename(opts['par'])}, зерно {seed}")
        print(out + ".png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
