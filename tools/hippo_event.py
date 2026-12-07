"""
Шаг 5 (б), цикл 3: с чего начинается судорожное событие гиппокампа в покое мозга из кэша (после исправления
fef0bb7). Частоты зон окнами 5 мс; у каждого события CA3 (PC > thr Гц) — время, когда каждая зона впервые
поднялась выше своего покоя ×3 в окне 300 мс до пика. Картинка out.png — ±300 мс вокруг первого события.

    PYTHONPATH=tools:. .venv/bin/python tools/hippo_event.py cache=runs/bgpfc_kdata_s1.pt old_rec=10,-25 [ms=10000]
"""

from __future__ import annotations

import sys

import torch

from bg_pfc_learn import setup

BIN = 5.0
AREAS = ("association", "prefrontal", "goal", "motor", "md", "trn_md", "entorhinal", "dentate", "ca3", "ca1", "entorhinal_vb")


def main(o: dict) -> None:
    b, _, _ = setup(o)
    c = b.circuits["ca3"]
    pc = slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc)
    sel = {}
    for n in AREAS:
        a = b.areas[n]
        sel[n] = a.layers["L23"]["E"].slice if a.layers is not None else a.E.slice
    sel["ca3"] = pc
    # SNr сети bg_pfc — первые клетки зоны (порядок зоны: SNr, затем M1 … ST).
    z = b.circuits["bg_pfc"]
    sn = b.areas["bg_pfc"].E.start
    sel["snr"] = slice(sn, sn + z.net.off["SN"][1] - z.net.off["SN"][0])
    names = list(sel)
    rows = []
    for _ in range(int(float(o.get("ms", 10000)) / BIN)):
        r = b.observe(BIN)
        rows.append([float(r[sel[n]].mean()) for n in names])
    R = torch.tensor(rows)
    base = R.median(0).values
    thr = float(o.get("thr", 20))
    k = names.index("ca3")
    peaks, i = [], 0
    while i < len(R):
        if R[i, k] > thr:
            j = i + int(torch.argmax(R[i:i + 20, k]))
            peaks.append(j)
            i = j + 60
        else:
            i += 1
    print(f"покой (медиана, Гц): " + ", ".join(f"{n} {float(base[q]):.2f}" for q, n in enumerate(names)))
    print(f"событий CA3 > {thr} Гц: {len(peaks)} за {len(R) * BIN / 1000:.0f} с")
    for p in peaks:
        lo = max(0, p - 60)
        line = []
        for q, n in enumerate(names):
            up = (R[lo:p + 1, q] > 3 * base[q] + 1.0).nonzero()
            line.append(f"{n} {int((lo + int(up[0])) - p) * BIN:+.0f}" if len(up) else f"{n} —")
        print(f"  пик {p * BIN / 1000:.2f} с (PC {float(R[p, k]):.0f} Гц); первый подъём, мс до пика: " + ", ".join(line))
    if peaks:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = peaks[0]
        lo, hi = max(0, p - 60), min(len(R), p + 60)
        t = [(x - p) * BIN for x in range(lo, hi)]
        fig, ax = plt.subplots(len(names), 1, figsize=(9, 1.3 * len(names)), sharex=True)
        for q, n in enumerate(names):
            ax[q].plot(t, R[lo:hi, q], lw=0.8)
            ax[q].set_ylabel(n, rotation=0, ha="right", fontsize=8)
        ax[-1].set_xlabel("мс от пика CA3")
        fig.tight_layout()
        out = o.get("out", "runs/hippo_event")
        fig.savefig(out + ".png", dpi=90)
        print(f"картинка {out}.png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
