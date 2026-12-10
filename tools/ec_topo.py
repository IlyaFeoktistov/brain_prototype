"""
Шаг 5 (в), цикл 23: топография пути смысловая кора → EC — со скольких популяций слов собирает вход клетка EC.

Клетки слова в L2/3 E ассоциативной — по ответу (как ca3_words: в ≥ ½ предъявлений выше покоя ×3 + 1 Гц), без
пластичности. По построенным пре пути association → entorhinal у каждой клетки EC — сколько пре в клетках каждого
слова; доля входа лучшего слова среди всех входов клетки от клеток слов; сколько слов задевает клетка. Недостающие
входы по месту (mf_local) идут с частотой тех же построенных пре — их состав повторяет построенный.

    PYTHONPATH=tools:. .venv/bin/python tools/ec_topo.py cache=runs/chat5l_s1.pt [reps=3]
"""

from __future__ import annotations

import sys

import torch

import word_port
from bg_pfc_learn import setup


def main(o: dict) -> None:
    b, _, port = setup(o)
    nw, reps = b.cfg.words_count, int(o.get("reps", 3))
    assoc, ec = b.areas["association"], b.areas["entorhinal"]
    l23 = assoc.layers["L23"]["E"]
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    rest = b.observe(3000.0, port.hear(None, 3000.0))
    resp = {w: [] for w in range(nw)}
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            b.observe(off - read, port.hear(None, off - read))
            resp[w].append(r / read)
    word = torch.full((b.n,), -1, dtype=torch.long, device=b.device)
    sizes = []
    for w in range(nw):
        R = torch.stack(resp[w])[:, l23.slice]
        hit = ((R > 3 * rest[l23.slice] + 1.0).float().mean(0) >= 0.5)
        idx = hit.nonzero().squeeze(1) + l23.start
        # Клетка в нескольких словах — помечается последним (их мало; считаем ниже).
        word[idx] = w
        sizes.append(int(hit.sum()))
    print(f"клеток слова в L2/3 E: {sizes} из {l23.size}")
    proj = [p for p in b.projections if p.source == "net" and hasattr(p, "pre") and p.post.start >= ec.cells.start
            and p.post.stop <= ec.cells.stop and assoc.cells.start <= int(p.pre.flatten()[0]) < assoc.cells.stop]
    for p in proj:
        pre = p.pre.long()
        lab = word[pre.clamp(max=b.n - 1)]                       # [клетки EC, k]
        cnt = torch.stack([(lab == w).sum(1) for w in range(nw)], 1).float()   # [клетки EC, слова]
        tot = cnt.sum(1)
        any_ = tot > 0
        share = (cnt.max(1).values / tot.clamp(min=1))[any_]
        touched = (cnt > 0).sum(1)[any_]
        print(f"проекция {p.name}: клеток EC {pre.shape[0]}, пре на клетку {pre.shape[1]}; пре в клетках слов в среднем "
              f"{float(tot.mean()):.1f} (ожидание при случайных {pre.shape[1] * sum(sizes) / l23.size:.1f})")
        print(f"  клеток EC с входом от клеток слов {int(any_.sum())}; слов задето: медиана {float(touched.float().median()):.0f}, "
              f"доли 1/2/3+ слов {[round(float((touched == k).float().mean()), 2) for k in (1, 2)]} "
              f"{float((touched >= 3).float().mean()):.2f}")
        q = torch.quantile(share, torch.tensor([0.1, 0.5, 0.9], device=share.device))
        print(f"  доля лучшего слова: квантили 10/50/90% {[round(float(x), 2) for x in q]}; пре лучшего слова: макс "
              f"{int(cnt.max())}, 99% {float(torch.quantile(cnt.max(1).values, 0.99)):.0f}")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
