"""
Разложение дрейфа весов Go/NoGo стенда BG (лог bg_learn dlog=1): откуда падают веса задач.

Изменение веса группы (канал × D1/D2 × синапсы задачи S/I/R) за пробу k делится на две части:
  - окно дофамина: 100 мс от момента фазического DA за пробу k (g_da[k], в паузе пробы k+1);
  - остальное время (тоника): Δ всей пробы минус окно дофамина.
По умолчанию фазический DA приходит только после проб R (sir2_env) — окна после S/I тогда контроль: то же окно
без фазического сигнала; с da=td DA приходит на всех пробах. Окна делятся по задаче, знаку DA и тому,
открылся ли канал.
Задача пробы k — её синапсы получают след; синапсы двух других задач — контроль «без следа».

    PYTHONPATH=tools:. .venv/bin/python tools/bg_drift.py /tmp/bgl/dlog_B
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from plots import COLORS, INK, MUTED, _style

TASKS = ("S", "I", "R")


def main(out: str) -> None:
    lg = torch.load(out + ".pt", weights_only=False)
    ga = lg["g_agent"].double()            # [T, B, 2nch, 3] вес в конце пробы
    gd = lg["g_da"].double()               # [T-1, B, 2nch, 3] окно DA за пробу k (k = 0..T-2)
    task, opened, da = lg["task"], lg["open"], lg["da"].double()   # [T, B], [T, B, nch], [T, B]
    T, B, G, _ = ga.shape
    nch = G // 2
    g0 = float(lg["opts"].get("g0", 0.70))
    K = T - 1                               # пробы 0..T-2: известна и Δ всей следующей пробы, и окно DA
    dtot = ga[1:] - ga[:-1]                 # Δ за пробу k+1 (в ней — окно DA за пробу k)
    drest = dtot - gd
    is_d2 = torch.tensor([g % 2 == 1 for g in range(G)])
    ch_of = torch.tensor([g // 2 for g in range(G)])
    tk = task[:K]                           # задача пробы k

    def frac(x):                            # в % от g0
        return 100.0 * float(x) / g0

    print(f"{out}: проб {T}, агентов {B}; Δ в % от g0 = {g0}, сумма по пробам 1..{K}, среднее по агентам")
    print(f"{'':28s} {'всего':>8s} {'тоника':>8s} {'окно DA':>8s}")
    for d2, name in ((False, "Go (D1)"), (True, "NoGo (D2)")):
        m = is_d2 == d2
        s = lambda x: x[:, :, m].sum(0).mean()          # сумма по пробам, среднее по агентам, группам и задачам
        print(f"{name:28s} {frac(s(dtot)):8.2f} {frac(s(drest)):8.2f} {frac(s(gd)):8.2f}")

    # окно DA по условиям: на один синапс задачи за одно окно, % от g0
    dsign = torch.sign(da[:K])
    op = opened[:K]                          # [K, B, nch]
    print("\nокно DA, синапсы задачи пробы, среднее за одно окно (% от g0 ×1000):")
    print(f"{'условие':34s} {'n':>5s} {'Go откр':>8s} {'Go закр':>8s} {'NoGo откр':>9s} {'NoGo закр':>9s}")
    conds = []
    for k in range(3):
        tk_k = tk == k
        if bool((tk_k & (dsign != 0)).any()):       # фазический DA на пробах этой задачи (da=td — на всех)
            conds += [(f"{TASKS[k]}, DA > 0", tk_k & (dsign > 0)), (f"{TASKS[k]}, DA < 0", tk_k & (dsign < 0))]
        else:
            conds += [(f"{TASKS[k]} (нет фазического DA)", tk_k)]
    for lab, cm in conds:
        row = []
        for d2 in (False, True):
            for o_ in (True, False):
                vals = []
                for g in range(G):
                    if bool(is_d2[g]) != d2:
                        continue
                    sel = cm & (op[:, :, ch_of[g]] == o_)
                    v = gd[:, :, g, :].gather(2, tk[:, :, None]).squeeze(2)[sel]
                    vals.append(v)
                v = torch.cat(vals)
                row.append(f"{frac(v.mean()) * 1000 if v.numel() else float('nan'):8.2f}")
        print(f"{lab:34s} {int(cm.sum()):5d} " + " ".join(row))

    # тоника на одну пробу: синапсы задачи против других, по каналу открыт/закрыт в этой пробе (k+1)
    print("\nтоника за пробу (% от g0 ×1000), канал в той же пробе:")
    op1 = opened[1:]
    for d2, name in ((False, "Go"), (True, "NoGo")):
        out_ = []
        for o_ in (True, False):
            for own_ in (True, False):
                vals = []
                tk1 = task[1:]
                for g in range(G):
                    if bool(is_d2[g]) != d2:
                        continue
                    x = drest[:, :, g, :]
                    m_own = torch.nn.functional.one_hot(tk1, 3).bool()
                    sel = (op1[:, :, ch_of[g]] == o_)[:, :, None] & (m_own if own_ else ~m_own)
                    vals.append(x[sel])
                v = torch.cat(vals)
                out_.append(f"{'откр' if o_ else 'закр'}/{'задача' if own_ else 'другие'} {frac(v.mean()) * 1000:7.2f}")
        print(f"  {name:5s} " + " | ".join(out_))

    # картинка: накопленный вклад Go и NoGo (синапсы всех задач), тоника и окно DA
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    x = torch.arange(1, K + 1)
    for i, (d2, name) in enumerate(((False, "Go"), (True, "NoGo"))):
        m = is_d2 == d2
        for part, ls, lab in ((dtot, "-", "всего"), (drest, "--", "тоника"), (gd, ":", "окно DA")):
            c = part[:, :, m].mean((1, 2, 3)).cumsum(0) / g0 * 100
            ax.plot(x, c, ls, color=COLORS[i], label=f"{name}: {lab}")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("проба"); ax.set_ylabel("накопленное Δ веса, % от g0")
    ax.set_title(f"разложение дрейфа весов задач: {out.split('/')[-1]}", color=INK)
    ax.legend(fontsize=8, ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out + "_drift.png", dpi=110)
    print(out + "_drift.png")


if __name__ == "__main__":
    main(sys.argv[1])
