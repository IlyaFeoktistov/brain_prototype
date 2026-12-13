"""
Мера опыта Unal et al. 2012 на стенде PRC (Samarth et al. 2017, https://doi.org/10.1007/s00429-016-1210-4):
число клеток RS, ответивших спайком на тестовый стимул каждого места (1…9 мм), до TFS (1…25 с) и после
(81…105 с); изменение в процентах. Статья (среднее ± SEM, 5–10 зёрен): две точки (2 и 8 мм) — места TFS
+32 ± 3%, прочие +6 ± 1%; одна точка (5 мм) — −39 ± 4%, прочие +2 ± 1%; одиночный стимул — спайк у
45 ± 8% ближних RS.

    .venv/bin/python tools/prc_unal_measure.py runs/prc_bench32_full.npz [win=100] [tfs=2,8]
"""
import sys

import numpy as np

SITES = (1, 3, 5, 7, 9, 2, 4, 6, 8)
NCELL = 520


def measure(path, win=100.0):
    d = np.load(path)
    st, si, T = d["spk_t"], d["spk_id"], d["types"]
    rs = (si < NCELL) & (T[np.minimum(si, NCELL - 1)] == 1)
    out = {}
    for phase, t0 in (("pre", 1000.0), ("post", 81000.0)):
        for i, x in enumerate(SITES):
            a = t0 + 3000.0 * i
            m = rs & (st >= a) & (st < a + win)
            out[(phase, x)] = len(np.unique(si[m]))
    return out


def main():
    path = sys.argv[1]
    args = dict(a.split("=", 1) for a in sys.argv[2:])
    win = float(args.get("win", 100))
    tfs = tuple(int(v) for v in args.get("tfs", "2,8").split(","))
    r = measure(path, win)
    print(f"окно {win:.0f} мс после стимула; места TFS {tfs}")
    print(" мм   до  после   Δ%")
    dt, do = [], []
    for x in range(1, 10):
        a, b = r[("pre", x)], r[("post", x)]
        ch = 100.0 * (b - a) / a if a else float("nan")
        (dt if x in tfs else do).append((a, b))
        print(f"{x:3d} {a:5d} {b:6d} {ch:+6.1f}{'  ← TFS' if x in tfs else ''}")
    for name, g in (("места TFS", dt), ("прочие", do)):
        a, b = sum(v[0] for v in g), sum(v[1] for v in g)
        print(f"{name}: {a} → {b} ({100.0 * (b - a) / max(a, 1):+.1f}%)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(path)
    st, si, T = d["spk_t"], d["spk_id"], d["types"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    xs = np.arange(1, 10)
    ax[0].bar(xs - 0.2, [r[("pre", x)] for x in xs], 0.4, label="до TFS")
    ax[0].bar(xs + 0.2, [r[("post", x)] for x in xs], 0.4, label="после TFS")
    for x in tfs:
        ax[0].axvspan(x - 0.5, x + 0.5, color="orange", alpha=0.15)
    ax[0].set_xlabel("место теста, мм")
    ax[0].set_ylabel(f"клеток RS со спайком (окно {win:.0f} мс)")
    ax[0].set_title("Ответ RS до и после TFS (оранжевое — места TFS)")
    ax[0].legend()
    x_rs = np.loadtxt(__import__("os").path.expanduser("~/.brain/samarth/code/netsheet"))[NCELL:2 * NCELL]
    m = si < NCELL
    col = np.where(T[si[m]] == 1, "k", np.where(T[si[m]] == 3, "b", "r"))
    ax[1].scatter(st[m] / 1000.0, x_rs[si[m]], s=1, c=col)
    ax[1].set_xlabel("время, с")
    ax[1].set_ylabel("положение клетки, мм")
    ax[1].set_title("Растр: RS чёрные, PV синие, SOM красные")
    fig.tight_layout()
    png = path.replace(".npz", "_unal.png")
    fig.savefig(png, dpi=110)
    print("картинка", png)


if __name__ == "__main__":
    main()
