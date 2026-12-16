"""
Память пар (brain/lkd_memory.py) без мозга — связывание пар по протоколу статьи Litwin-Kumar & Doiron 2014
(https://doi.org/10.1038/ncomms6319): синтетические плитки L4 (8 клеток, покой 1.5 Гц, слово 30 Гц — замер мозга
2026-12-16), слова пары звучат вместе 1 с, пауза 3 с, первые 10 с без пластичности; проба — одно слово 200 мс
(пластичность выкл.), частота ансамблей 0–1.5 с после начала; клетки, общие с пробой, исключены.

    PYTHONPATH=. .venv/bin/python tools/pair_memory_iso.py [reps=10] [seed=1] [seq=0]
seq=1 — слова пары по очереди (200 мс + 200 мс, как в чате), а не вместе.
"""

from __future__ import annotations

import sys
import time

import torch

from brain.lkd_memory import LKDZone, NE, NI


class _R:
    def __init__(self, a, n):
        self.start, self.size, self.stop = a, n, a + n


class _Area:
    E, I = _R(0, NE), _R(NE, NI)


def main(o: dict) -> None:
    dev, seed, nw, nb = "cuda", int(o.get("seed", 1)), 32, 6000
    l4 = [torch.arange(5000 + 8 * w, 5008 + 8 * w) for w in range(nw)]
    l23 = [torch.arange(30 * w, 30 * w + 20) for w in range(nw)]
    z = LKDZone(_Area(), 0.5, dev, None, l4, l23, torch.full((nb,), 0.05, device=dev), seed)
    z.learn_gain = float(o.get("gain", 1))
    torch.cuda.manual_seed(seed + 100)
    t0 = time.time()

    hz = torch.full((nb,), 1.5, device=dev)
    rec_buf = torch.zeros(NE + NI, device=dev)
    graphs = {}

    def chunk():
        for _ in range(20):                                   # 10 мс
            _, f = z.step(None, None, torch.rand(nb, device=dev) < hz * 0.5e-3)
            rec_buf.add_(f.float())

    def run(ms, words=(), rec=None):
        hz.fill_(1.5)
        for w in words:
            hz[l4[w]] = 30.0
        if z.plastic not in graphs:                           # шаг в граф CUDA, как в мозге
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            saved = z.state_dict()
            with torch.cuda.stream(st):
                chunk()
            torch.cuda.current_stream().wait_stream(st)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                chunk()
            z.load_state_dict(saved)
            graphs[z.plastic] = gr
        rec_buf.zero_()
        for _ in range(int(ms / 10)):
            graphs[z.plastic].replay()
            z.advance_clock(20)
        if rec is not None:
            rec += rec_buf

    path = f"runs/pair_memory_iso_s{seed}{'_seq' if o.get('seq') == '1' else ''}_g{o.get('gain', '1')}.pt"
    if o.get("load") == "1":
        z.load_state_dict(torch.load(path))
        z.W.copy_(torch.load(path)["W"])
    else:
        z.plastic = False
        run(float(o.get("rest", 10_000)))
        z.plastic = True
        for r in range(int(o.get("reps", 10))):
            for a, c in ((0, 1), (2, 3)):
                if o.get("seq") == "1":                       # как реплика чата (WordsLife.reply)
                    for w in (a, c):
                        run(300.0); run(200.0, (w,)); run(400.0)
                    run(1500.0)
                else:
                    run(1000.0, (a, c)); run(3000.0)
            print(f"повтор {r + 1} [{time.time() - t0:.0f} с]", flush=True)
        torch.save(z.state_dict(), path)
    z.plastic = False
    W, M = z.W, z.members
    mw = lambda a, c: float(W[M[a]][:, M[c]][W[M[a]][:, M[c]] > 0].mean())
    print("вес E → E (до 2.86): " + ", ".join(f"{a + 1}→{c + 1} {mw(a, c):.2f}"
          for a, c in ((0, 0), (0, 1), (1, 0), (0, 2), (2, 3), (0, 3))), flush=True)
    sets = [set(m.tolist()) for m in M]
    trials, nb_bins = int(o.get("trials", 8)), 15
    curves = torch.zeros(4, 5, nb_bins + 15)               # проба × ансамбль × бин 100 мс (1.5 с до, 1.5 с после)
    for p in range(4):
        only = [torch.tensor(sorted(sets[k] - sets[p]) if k != p else sorted(sets[k]), dtype=torch.long, device=dev)
                for k in range(5)]
        for _ in range(trials):
            run(1000.0)
            for b in range(30):
                rec = torch.zeros(NE + NI, device=dev)
                run(100.0, (p,) if b in (15, 16) else (), rec)
                curves[p, :, b] += torch.tensor([float(rec[x].mean()) * 10 for x in only])
        curves[p] /= trials
        base, after = curves[p, :, :15].mean(1), curves[p, :, 17:].mean(1)
        print(f"проба слово {p + 1} (партнёр {(p ^ 1) + 1}) — фон → после слова (0.2–1.5 с), Гц: "
              + ", ".join(f"{k + 1}: {float(base[k]):.2f}→{float(after[k]):.2f}" for k in range(5)), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.2), sharey=True)
    t = (torch.arange(30) - 15) * 100 + 50
    for p in range(4):
        for k in range(5):
            role = "слово" if k == p else ("партнёр" if k == (p ^ 1) else ("не учён" if k == 4 else "чужой"))
            ax[p].plot(t, curves[p, k], label=f"{k + 1} {role}", lw=2 if k in (p, p ^ 1) else 1)
        ax[p].axvspan(0, 200, color="0.9")
        ax[p].set_title(f"проба: слово {p + 1}")
        ax[p].set_xlabel("мс от слова")
        ax[p].legend(fontsize=7)
    ax[0].set_ylabel("Гц ансамбля")
    fig.tight_layout()
    fig.savefig(path.replace(".pt", ".png"), dpi=90)
    print(f"потеряно (спайки, LTP): {int(z.dropped)}, {int(z.stdp_dropped)} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
