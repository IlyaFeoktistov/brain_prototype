"""
Сравнение условий стенда BG (A — без петли таламуса, B — петля, C — петля разомкнута на Pf → MSN):
метрики отбора канала и кредита по логам bg_learn (psth=1). Канал «открыт» — исход пробы (SNr < 14 Гц).

  - верно: доля верных на R по десяткам проб;
  - MI задача ↔ открытие (бит): насколько задача S/I/R предсказывает открытие канала, пробы 41–80 и 9–40;
  - AUC до окна: SNr канала −100…0 мс предсказывает его открытие (0.5 — никак, 1 — полностью);
  - SNr в окне: открытый/закрытый; поздняя активность D1 +100…+400 мс: закрытый − открытый;
  - кредит при дофамине (+150 мс после окна): пригодность «пре→пост» синапсов задачи у D1 открытого и
    закрытого канала (отношение открытый/закрытый; у D2 — то же);
  - веса: среднее Go/NoGo в конце относительно начала.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_ablation.py /tmp/bgl/abl_A /tmp/bgl/abl_B /tmp/bgl/abl_C
"""

from __future__ import annotations

import math
import sys

import torch

import bg_psth


def mi_bits(x: torch.Tensor, y: torch.Tensor, nx: int, ny: int) -> float:
    p = torch.zeros(nx, ny)
    for a in range(nx):
        for b in range(ny):
            p[a, b] = ((x == a) & (y == b)).float().sum()
    p /= p.sum()
    px, py = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
    m = p > 0
    return float((p[m] * torch.log2(p[m] / (px @ py)[m])).sum())


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(значение у «открытых» < значения у «закрытых») — низкий SNr до окна предсказывает открытие."""
    allv = torch.cat([pos, neg])
    r = allv.argsort().argsort().float() + 1
    rp = r[:len(pos)].sum()
    u = rp - len(pos) * (len(pos) + 1) / 2
    return 1.0 - float(u) / (len(pos) * len(neg))


def metrics(out: str) -> dict:
    lg = torch.load(out + ".pt", weights_only=False)
    op, tk, rw = lg["open"], lg["task"], lg["reward"]            # [T, B, nch], [T, B], [T, B]
    T, B, nch = op.shape
    res = {}
    acc = [float(torch.nanmean(rw[i:i + 10])) for i in range(0, T, 10)]
    res["верно по 10"] = " ".join(f"{a:.2f}" for a in acc)
    for lo, hi in ((8, min(40, T)), (40, T)):
        if hi - lo < 5:
            continue
        res[f"MI задача↔открытие {lo + 1}–{hi}"] = sum(mi_bits(tk[lo:hi].flatten(), op[lo:hi, :, c].flatten().long(), 3, 2)
                                                       for c in range(nch)) / nch
        res[f"открыто {lo + 1}–{hi}"] = float(op[lo:hi].float().mean())
    # до окна, окно, после — из развёртки
    d = torch.load(out + "_psth.pt", weights_only=False)
    bins, bms = d["bins"], d["bin_ms"]
    sn_cols = [2 * nch + c for c in range(nch)]
    pre_o, pre_c = [], []
    for tr, k in enumerate(d["win"]):
        b0 = k // int(round(bms / 0.1))
        if tr < 8 or b0 < 10:
            continue
        pre = bins[b0 - 10:b0, :, sn_cols].sum(0) / d["sn_n"] / 0.1      # [B, nch] Гц
        m = op[tr]
        pre_o.append(pre[m]); pre_c.append(pre[~m])
    res["AUC до окна (SNr → открытие)"] = auc(torch.cat(pre_o), torch.cat(pre_c))
    r = bg_psth.curves(out)
    t, cur = r["t"], r["cur"]
    w = (t >= 0) & (t < 100)
    late = (t >= 100) & (t < 400)
    res["SNr в окне откр/закр"] = f"{float(cur['SNr'][True][w].mean()):.1f}/{float(cur['SNr'][False][w].mean()):.1f}"
    res["D1 в окне откр/закр"] = f"{float(cur['D1'][True][w].mean()):.2f}/{float(cur['D1'][False][w].mean()):.2f}"
    res["D1 поздно (+100…400) закр − откр"] = float(cur["D1"][False][late].mean() - cur["D1"][True][late].mean())
    # кредит при дофамине: credit [T−1, 2, B, 2nch] — пробы 1..T−1 соответствуют исходам 0..T−2
    cr = lg["credit"]
    opp = op[:cr.shape[0]]
    for nm, j in (("D1", 0), ("D2", 1)):
        e = cr[:, 0][..., [2 * c + j for c in range(nch)]]          # пре→пост [T−1, B, nch]
        eo, ec = float(e[opp].mean()), float(e[~opp].mean())
        res[f"кредит {nm} пре→пост откр/закр"] = f"{eo:.3f}/{ec:.3f} (×{eo / max(ec, 1e-9):.2f})"
    g = lg["g_mean"]                                                 # [T, 2nch, 3]
    g0 = g[0].mean()
    res["вес Go/NoGo конец / начало"] = (f"{float(g[-1][0::2].mean() / g[0][0::2].mean()):.3f}/"
                                         f"{float(g[-1][1::2].mean() / g[0][1::2].mean()):.3f}")
    return res


def main(outs: list[str]) -> None:
    rows = {o: metrics(o) for o in outs}
    keys = list(next(iter(rows.values())).keys())
    for k in keys:
        print(f"{k:38s} " + " | ".join(
            (f"{rows[o][k]:.3f}" if isinstance(rows[o][k], float) else str(rows[o][k])) for o in outs))
    print("столбцы: " + " | ".join(o.split("/")[-1] for o in outs))


if __name__ == "__main__":
    main(sys.argv[1:])
