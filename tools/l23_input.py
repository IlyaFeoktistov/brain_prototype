"""
Шаг 5 (в), цикл 16: почему код слова L4 (свой 16 / чужой 0.7 Гц) не переходит в L2/3 ассоциативной (2.2 / 1.3).
Клетки L2/3 E слова — по первой половине предъявлений (как tools/ca3_words.py); их вход по связям (имя проекции:
«L4.E->E» — L4 E → L2/3 E, «I->E» — L2/3 PV → L2/3 E, …; построенные — Σ w·r_pre·τm, поле — coeff·частота) на второй
половине: слово против тишины, мВ. Так же для PV L2/3 (растут ли тормозные сильнее E).

    PYTHONPATH=tools:. .venv/bin/python tools/l23_input.py cache=runs/chat5e_s1.pt [words=4] [reps=6] [area=association]
"""

from __future__ import annotations

import sys

import torch

import word_port
from bg_pfc_learn import setup


def inputs(b, sl: slice, r: torch.Tensor) -> dict[str, torch.Tensor]:
    """Вход клеток sl по проекциям (мВ): построенные Σ w·r·τm, поле coeff·r."""
    tau = b.tau_m
    out: dict[str, torch.Tensor] = {}
    for p in b.projections:
        if getattr(p, "source", None) != "net" or not hasattr(p, "pre"):
            continue
        if p.post.start > sl.start or p.post.stop < sl.stop:
            continue
        lo, hi = sl.start - p.post.start, sl.stop - p.post.start
        pre = p.pre[lo:hi].long().clamp(max=len(r) - 1)
        v = (p.weight[lo:hi].float() * r[pre]).sum(1) / 1000.0 * tau[sl]
        out[p.name] = out.get(p.name, 0) + v
    for post, pre, coeff, _rate, _, _ in b.mean_field:
        if post.start <= sl.start and post.stop >= sl.stop:
            name = next(a.name for a in b.areas.values() if a.cells.start <= pre.start < a.cells.stop) + " (поле)"
            out[name] = out.get(name, 0) + torch.full((sl.stop - sl.start,), coeff * float(r[pre.start:pre.stop].mean()) / 1000.0,
                                                      device=b.device)
    return out


def main(o: dict) -> None:
    b, _, port = setup(o)
    b.plasticity = False
    a = b.areas[o.get("area", "association")]
    E = a.layers["L23"]["E"].slice
    PV = a.layers["L23"]["PV"].slice
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    nw, reps = int(o.get("words", 4)), int(o.get("reps", 6))
    resp = {w: [] for w in range(nw)}
    silent = []
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            resp[w].append(r / read)
            b.observe(off - 2 * read + on, port.hear(None, off - 2 * read + on))
            silent.append(b.observe(read - on, port.hear(None, read - on)))
    r0 = torch.stack(silent).mean(0)
    h = reps // 2
    base_e = r0[E]
    for w in range(nw):
        A = torch.stack([x[E] for x in resp[w][:h]])
        pick = ((A > 3 * base_e + 1.0).float().mean(0) >= 0.5).nonzero().squeeze(1)
        rw = torch.stack(resp[w][h:]).mean(0)
        print(f"слово {w}: клеток L2/3 E {len(pick)}; их частота: тишина {float(r0[E][pick].mean()):.2f}, слово "
              f"{float(rw[E][pick].mean()):.2f} Гц; L4 E — тишина {float(r0[a.layers['L4']['E'].slice].mean()):.2f}, "
              f"слово {float(rw[a.layers['L4']['E'].slice].mean()):.2f}; PV L2/3 {float(r0[PV].mean()):.2f} → "
              f"{float(rw[PV].mean()):.2f}", flush=True)
        if len(pick) == 0:
            continue
        i0, i1 = inputs(b, E, r0), inputs(b, E, rw)
        rows = sorted(((k, float(i0[k][pick].mean()), float(i1[k][pick].mean())) for k in i0), key=lambda x: -abs(x[2] - x[1]))
        tot0, tot1 = sum(x[1] for x in rows), sum(x[2] for x in rows)
        print(f"   вход клеток слова, мВ: всего {tot0:.2f} → {tot1:.2f} ({tot1 - tot0:+.2f})", flush=True)
        for k, x0, x1 in rows[:8]:
            print(f"     {k:36s} {x0:7.2f} → {x1:7.2f} ({x1 - x0:+.2f})", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
