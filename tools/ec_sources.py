"""
Шаг 5 (в), цикл 3: почему EC отвечает на любое слово одинаково — какой вход EC растёт при слове. Вход клетки EC по
источникам (как ca3_margin.rest_by_source, но по измеренным частотам): построенные синапсы — Σ w·r_pre·τm, среднее
поле — coeff·частота популяции-источника. Слово (word_port: ON_MS звучит, окно 0–READ_MS) против тишины.

По источнику: средняя прибавка входа клеток EC (мВ), её разброс по клеткам и корреляция прибавок между словами
(1 — каждое слово поднимает те же клетки, неизбирательно).

    PYTHONPATH=tools:. .venv/bin/python tools/ec_sources.py cache=runs/chat5_s1.pt [words=4] [reps=3]
"""

from __future__ import annotations

import sys

import torch

import word_port
from bg_pfc_learn import setup


def by_source(b, area, r: torch.Tensor) -> dict[str, torch.Tensor]:
    cells = area.cells
    tau = b.tau_m
    out: dict[str, torch.Tensor] = {}

    def add(name, sl, value):
        out.setdefault(name, torch.zeros(b.n_slots, device=b.device))[sl] += value

    def owner(i):
        a = next(a for a in b.areas.values() if a.cells.start <= i < a.cells.stop)
        if a.layers is not None:
            # У зон со слоями — слой и тип клетки источника (L4.E, L23.PV, …).
            for layer, group in a.layers.items():
                for kind, pop in group.items():
                    if pop.start <= i < pop.stop:
                        return f"{a.name} {layer}.{kind}"
        return a.name

    for p in b.projections:
        if p.source != "net" or p.post.start < cells.start or p.post.stop > cells.stop or not hasattr(p, "pre"):
            continue
        try:
            first = int(p.pre.flatten()[0])
        except (TypeError, AttributeError):
            continue
        pre = p.pre.long().clamp(max=len(r) - 1)
        add(owner(first), p.post.slice, (p.weight.float() * r[pre]).sum(1) / 1000.0 * tau[p.post.slice])
    for post, pre, miss, w in b.tc_missing:
        # Недостающие входы по месту (cfg.mf_local, tc_missing): события клетки с частотой её построенных пре.
        if cells.start <= post.start < cells.stop:
            pre = pre.clamp(max=len(r) - 1)
            add(owner(int(pre.flatten()[0])) + " (по месту)", post.slice,
                miss * float(w) * r[pre].mean(1) / 1000.0 * tau[post.slice])
    for post, pre, coeff, _rate, _, _ in b.mean_field:
        if cells.start <= post.start < cells.stop:
            add(owner(pre.start) + " (поле)", post.slice,
                torch.full((post.size,), coeff * float(r[pre.start:pre.stop].mean()) / 1000.0, device=b.device))
    return {k: v[cells] for k, v in out.items()}


def main(o: dict) -> None:
    b, _, port = setup(o)
    # area= — зона (по умолчанию EC); у CA3 — пирамидные (первые npc клеток E) и тормозные отдельно.
    ec = b.areas[o.get("area", "entorhinal")]
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    nw, reps = int(o.get("words", 4)), int(o.get("reps", 3))
    silent = []
    words = {w: [] for w in range(nw)}
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            words[w].append(r / read)
            b.observe(off - 2 * read + on, port.hear(None, off - 2 * read + on))
            silent.append(b.observe(read - on, port.hear(None, read - on)))
    r0 = torch.stack(silent).mean(0)
    base = by_source(b, ec, r0)
    dw = {w: {k: v - base[k] for k, v in by_source(b, ec, torch.stack(words[w]).mean(0)).items()} for w in range(nw)}
    e0 = float(r0[ec.E.slice].mean())
    print(f"{ec.name} E: тишина {e0:.2f} Гц, слово {[round(float(torch.stack(words[w]).mean(0)[ec.E.slice].mean()), 2) for w in range(nw)]}")
    groups = {"E": slice(0, ec.E.size)}
    if o.get("layer"):
        # layer= — клетки E одного слоя зоны со слоями (L23, L4, …).
        pop = ec.layers[o["layer"]]["E"]
        groups = {f"{o['layer']} E": slice(pop.start - ec.cells.start, pop.stop - ec.cells.start)}
    if ec.name in b.circuits and not o.get("layer"):
        groups["тормозные"] = slice(ec.E.size, ec.E.size + ec.I.size)
    # Опорный источник — с наибольшей средней прибавкой на слово (ref= — задать имя).
    ref_key = o.get("ref") or max(base, key=lambda k: float(sum(dw[w][k].mean() for w in range(nw))))
    for gname, E in groups.items():
      print(f" {gname}: частота тишина {float(r0[ec.cells][E].mean()):.2f} Гц, слово "
            f"{float(torch.stack([torch.stack(words[w]).mean(0) for w in range(nw)]).mean(0)[ec.cells][E].mean()):.2f}")
      for k in base:
          d = torch.stack([dw[w][k][E] for w in range(nw)])
          cs = []
          for i in range(nw):
              for j in range(i + 1, nw):
                  a, c = d[i] - d[i].mean(), d[j] - d[j].mean()
                  den = float(a.norm() * c.norm())
                  cs.append(float((a * c).sum()) / den if den > 0 else float("nan"))
          q = torch.quantile(d.flatten().float(), torch.tensor([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999], device=d.device))
          print(f"  {k:24s} прибавка по клеткам, квантили 0.1/1/10/50/90/99/99.9%: "
                + " ".join(f"{float(x):+.2f}" for x in q) + " мВ")
          if ref_key and k != ref_key:
              # Сходится ли прибавка источника с прибавкой входа коры у тех же клеток (по каждому слову).
              ref = torch.stack([dw[w][ref_key][E] for w in range(nw)])
              cc = [float(torch.corrcoef(torch.stack([ref[i], d[i]]))[0, 1]) for i in range(nw)]
              top = ref >= torch.quantile(ref.float(), 0.99, dim=1, keepdim=True)
              print(f"  {k:24s} корр. с входом «{ref_key}» по клеткам {sum(cc) / nw:+.2f}; у 1% клеток с наибольшим им "
                    f"прибавка {float(d[top].mean()):+.2f} мВ (у прочих {float(d[~top].mean()):+.2f})")
          print(f"  {k:24s} в тишине {float(base[k][E].mean()):7.2f} мВ; прибавка на слово {float(d.mean()):+6.2f} мВ "
                f"(разброс по клеткам {float(d.std(1).mean()):.2f}); корр. прибавок между словами {sum(cs) / len(cs):.2f}")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
