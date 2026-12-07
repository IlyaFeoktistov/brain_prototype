"""
Шаг 5 (б), цикл 1: CA3 в целом словесном мозге (адаптированный кэш) в покое — без пластичности и со STDP
PC → PC (вся пластичность мозга). Залпы ли у CA3, сколько теряется событий, растут ли веса.

Картинка out.png: частота PC и тормозных по окнам 5 мс, средний вес PC → PC, частоты EC и DG (вход CA3).

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_brain_rest.py cache=runs/bgpfc_kdata_s1.pt old_rec=10,-25 \
        [still=3000] [learn=6000] [out=runs/ca3_brain_rest]
"""

from __future__ import annotations

import sys
import time

import torch

from bg_pfc_learn import setup

BIN_MS = 5.0
PIECE_MS = 250.0


def main(o: dict) -> None:
    t0 = time.time()
    b, _, _ = setup(o)
    c = b.circuits["ca3"]
    area = b.areas["ca3"]
    E0 = area.E.start
    npc = c.npc
    ec, dg = b.areas["entorhinal"].E.slice, b.areas["dentate"].E.slice
    print(f"мозг из кэша: {time.time() - t0:.0f} с; STDP CA3: {c.stdp is not None}", flush=True)
    if o.get("clamp", "0") == "3":
        # Без torch.compile (шаг как есть, граф CUDA остаётся) — сверка собранного шага.
        b.cfg.compile_step = False
        b.recompile()
    if o.get("clamp", "0") == "2":
        b.recompile()
    if o.get("clamp", "0") == "1":
        # Контроль стенда ca3_ec_pattern: зажим включён, но пуст.
        b.clamp_on = True
        b.clamp_p = torch.zeros(b.n_slots, device=b.device)
        b.recompile()

    per_bin = round(BIN_MS / b.cfg.dt_ms)
    trace = {"pc": [], "in": [], "ec": [], "dg": []}
    wtrace, phases = [], []

    def piece(learn: bool):
        b.plasticity = learn
        steps = round(PIECE_MS / b.cfg.dt_ms)
        # Счёт по окнам: растр клеток зон за кусок — через observe нельзя (среднее), берём seen по шагам
        # кусками по BIN_MS.
        for _ in range(int(PIECE_MS / BIN_MS)):
            r = b.observe(BIN_MS)
            trace["pc"].append(float(r[E0:E0 + npc].mean()))
            trace["in"].append(float(r[E0 + npc:area.I.stop].mean()))
            trace["ec"].append(float(r[ec].mean()))
            trace["dg"].append(float(r[dg].mean()))
        wtrace.append(float(c.pp_weights().mean()))
        phases.append(learn)

    still, learn = float(o.get("still", 3000)), float(o.get("learn", 6000))
    dropped0 = float(c.dropped)
    for k in range(int(still / PIECE_MS)):
        piece(False)
    n = int(still / BIN_MS)
    pc = torch.tensor(trace["pc"][:n])
    print(f"без пластичности {still / 1000:.0f} с: PC {float(pc.mean()):.2f} Гц (пик окна {float(pc.max()):.1f}), "
          f"тормозные {sum(trace['in'][:n]) / n:.1f}, EC {sum(trace['ec'][:n]) / n:.2f}, DG {sum(trace['dg'][:n]) / n:.2f}; "
          f"потеряно событий CA3 {float(c.dropped) - dropped0:.0f} [{time.time() - t0:.0f} с]", flush=True)
    dropped0 = float(c.dropped)
    for k in range(int(learn / PIECE_MS)):
        piece(True)
        if (k + 1) % 4 == 0:
            m = int(PIECE_MS / BIN_MS) * 4
            pc = torch.tensor(trace["pc"][-m:])
            print(f"  со STDP {(k + 1) * PIECE_MS / 1000:.0f} с: вес PC → PC {wtrace[-1]:.4f}, PC {float(pc.mean()):.2f} Гц "
                  f"(пик {float(pc.max()):.1f}), потеряно {float(c.dropped) - dropped0:.0f}, LTP потеряно "
                  f"{float(c.stdp_dropped):.0f} [{time.time() - t0:.0f} с]", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [i * BIN_MS / 1000 for i in range(len(trace["pc"]))]
    fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, trace["pc"], lw=0.6, color="#3b6ea8"); ax[0].set_ylabel("PC CA3, Гц")
    ax[1].plot(t, trace["in"], lw=0.6, color="#a83b3b"); ax[1].set_ylabel("тормозные, Гц")
    ax[2].plot(t, trace["ec"], lw=0.6, label="EC"); ax[2].plot(t, trace["dg"], lw=0.6, label="DG")
    ax[2].set_ylabel("вход, Гц"); ax[2].legend(frameon=False)
    tw = [(i + 1) * PIECE_MS / 1000 for i in range(len(wtrace))]
    ax[3].plot(tw, wtrace, "o-", ms=3, color="#c58b2a"); ax[3].set_ylabel("вес PC → PC")
    ax[3].set_xlabel("с (STDP с " + f"{still / 1000:.0f} с)")
    for a in ax:
        a.axvline(still / 1000, color="#888", lw=0.8, ls="--")
    fig.tight_layout()
    out = o.get("out", "runs/ca3_brain_rest")
    fig.savefig(out + ".png", dpi=100)
    print(f"картинка {out}.png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
