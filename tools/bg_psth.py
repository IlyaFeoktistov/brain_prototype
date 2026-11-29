"""
Развёртка во времени вокруг окна пробы стенда BG (tools/bg_learn.py psth=1): Pf, D1, D2, SNr открытого и
закрытого канала, −100…+400 мс от начала окна (окно 0–100 мс), бины 10 мс. Канал «открыт» — исход пробы
(SNr канала в окне < 14 Гц). Частота — на клетку, среднее по пробам с 9-й (первые пробы — разгон сети).

    PYTHONPATH=tools:. .venv/bin/python tools/bg_psth.py /tmp/bgl/psth_thal [/tmp/bgl/psth_nothal]
"""

from __future__ import annotations

import sys

import torch

PRE, POST = 10, 40          # бинов до и после начала окна


def curves(out: str) -> dict:
    d = torch.load(out + "_psth.pt", weights_only=False)
    lg = torch.load(out + ".pt", weights_only=False)
    bins, nch, bms = d["bins"], d["nch"], d["bin_ms"]          # [T, B, 4nch]
    op = lg["open"]                                            # [trials, B, nch]
    n_grp = d["n_grp"].view(nch, 2)                            # клеток D1/D2 на канал
    sl = {"D1": [2 * c for c in range(nch)], "D2": [2 * c + 1 for c in range(nch)],
          "SNr": [2 * nch + c for c in range(nch)], "Pf": [3 * nch + c for c in range(nch)]}
    norm = {"D1": n_grp[:, 0], "D2": n_grp[:, 1], "SNr": d["sn_n"], "Pf": torch.full((nch,), float(max(d["thal_n"], 1)))}
    res = {k: {True: [], False: []} for k in sl}
    for tr, k in enumerate(d["win"]):
        b0 = k // int(round(bms / 0.1))
        if tr < 8 or b0 - PRE < 0 or b0 + POST > bins.shape[0]:
            continue
        seg = bins[b0 - PRE:b0 + POST]                         # [L, B, 4nch]
        for name, cols in sl.items():
            hz = seg[:, :, cols] / norm[name] / (bms / 1000.0)  # [L, B, nch]
            for c in range(nch):
                m = op[tr, :, c]
                for flag in (True, False):
                    sel = hz[:, m == flag, c]
                    if sel.shape[1]:
                        res[name][flag].append(sel.sum(1))
                        res[name].setdefault(("n", flag), 0)
                        res[name][("n", flag)] += sel.shape[1]
    t = (torch.arange(-PRE, POST) + 0.5) * bms
    cur = {name: {fl: torch.stack(v[fl]).sum(0) / v[("n", fl)] for fl in (True, False)} for name, v in res.items()}
    return {"t": t, "cur": cur, "n": {fl: res["D1"][("n", fl)] for fl in (True, False)}}


def main(outs: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Pf", "D1", "D2", "SNr"]
    fig, ax = plt.subplots(len(names), len(outs), figsize=(6.5 * len(outs), 10), sharex=True, squeeze=False)
    for j, out in enumerate(outs):
        r = curves(out)
        t = r["t"]
        print(f"{out}: проб-каналов открыт {r['n'][True]}, закрыт {r['n'][False]}")
        for i, nm in enumerate(names):
            a = ax[i, j]
            for fl, col in ((True, "C2"), (False, "C3")):
                a.plot(t, r["cur"][nm][fl], color=col, label="открыт" if fl else "закрыт")
            a.axvspan(0, 100, color="0.9")
            a.set_ylabel(f"{nm}, Гц")
            if i == 0:
                a.set_title(out.split("/")[-1])
                a.legend(fontsize=8)
            # сводка по отрезкам
            segs = {"до окна": (t < 0), "окно 0–50": (t >= 0) & (t < 50), "окно 50–100": (t >= 50) & (t < 100),
                    "после 100–200": (t >= 100) & (t < 200), "после 200–400": (t >= 200)}
            print(f"  {nm:4s} " + "; ".join(f"{k}: {float(r['cur'][nm][True][m].mean()):.2f}/"
                                             f"{float(r['cur'][nm][False][m].mean()):.2f}" for k, m in segs.items())
                  + "  (открыт/закрыт, Гц)")
        ax[-1, j].set_xlabel("мс от начала окна (окно — серое)")
    fig.tight_layout()
    png = outs[0] + "_psth.png"
    fig.savefig(png, dpi=90)
    print(png)


if __name__ == "__main__":
    main(sys.argv[1:])
