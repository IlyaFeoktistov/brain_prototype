"""
CHAT_PLAN шаг 5 (в), цикл 30: откуда общий подъём L2/3 ассоциативной коры на любое слово. Источник «замораживается на
покое»: его вход заменяется постоянным током покоя (тот же счёт, что ec_sources.by_source: Σ w·r_покоя·τ), т. е. ток
покоя остаётся, а слово источник больше не переносит. Мозг — развитый кэш сборки ec_dc, пластичность выкл.

Источники (freeze=): field — поле L2/3 E → L2/3 E (недостающие соседи средним полем); loop — построенные L2/3 E → L2/3 E;
feedback — обратные из prefrontal / category / goal в ассоциативную (построенные, поле, по месту); all — все три;
none — контроль.

Мера по L2/3 E и EC (6 слов × reps, окно 0–300 мс против покоя): средняя прибавка; корреляция векторов прибавки между
словами (1 — каждое слово поднимает одни и те же клетки); доля клеток, поднятых (> 1 Гц) почти любым словом (≥ 5 из 6);
доля «своих» клеток — поднятых 1–2 словами.

    PYTHONPATH=tools:. .venv/bin/python tools/l23_ablate.py freeze=none|field|loop|feedback|all [load=runs/ecdc_s1.pt]
"""

from __future__ import annotations

import sys

import torch

import profile_ecdc
import word_port

FEEDBACK = ("prefrontal", "category", "goal")


def owner_area(b, i: int) -> str:
    return next(a.name for a in b.areas.values() if a.cells.start <= i < a.cells.stop)


def freeze(b, which: set[str], r: torch.Tensor) -> list[str]:
    """Источники which → постоянный ток покоя в dc_mv клеток ассоциативной. Возвращает, что заморожено."""

    assoc = b.areas["association"]
    l23 = assoc.layers["L23"]["E"]
    tau = b.tau_m
    done = []

    def in_assoc(pop) -> bool:
        return assoc.cells.start <= pop.start < assoc.cells.stop

    def is_l23(pop) -> bool:
        return pop.start == l23.start and pop.size == l23.size

    def picked(pre_start: int, post, built: bool) -> str | None:
        src = owner_area(b, pre_start)
        if src in FEEDBACK and "feedback" in which:
            return "feedback"
        if src == "association" and l23.start <= pre_start < l23.stop and is_l23(post):
            if built and "loop" in which:
                return "loop"
            if not built and "field" in which:
                return "field"
        return None

    # построенные синапсы
    for p in b.projections:
        if p.source != "net" or not in_assoc(p.post):
            continue
        first = int(p.pre.flatten()[0])
        tag = picked(first, p.post, built=True)
        if tag is None:
            continue
        pre = p.pre.long()
        b.dc_mv[p.post.slice] += (p.weight.float() * r[pre]).sum(1) / 1000.0 * tau[p.post.slice]
        p.weight.zero_()
        done.append(f"{tag}: {p.name} (построенные)")
    # по месту (события клетки по её построенным пре)
    keep = []
    for post, pre, miss, w in b.tc_missing:
        tag = picked(int(pre.flatten()[0]), post, built=True) if in_assoc(post) else None
        if tag is None:
            keep.append((post, pre, miss, w))
            continue
        b.dc_mv[post.slice] += miss * float(w) * r[pre].mean(1) / 1000.0 * tau[post.slice]
        done.append(f"{tag}: по месту {owner_area(b, int(pre.flatten()[0]))} → {post.name}")
    b.tc_missing[:] = keep
    # поле: матрица mf_exc / mf_inh (порядок как в _build_mean_field)
    pres = sorted({(p.start, p.size) for _, p, *_ in b.mean_field})
    posts = sorted({(p.start, p.size) for p, *_ in b.mean_field})
    pi = {k: i for i, k in enumerate(pres)}
    qi = {k: i for i, k in enumerate(posts)}
    for post, pre, coeff, _rate, _, slow in b.mean_field:
        if not in_assoc(post) or slow:
            continue
        tag = picked(pre.start, post, built=False)
        if tag is None:
            continue
        q, i = qi[(post.start, post.size)], pi[(pre.start, pre.size)]
        m = b.mf_exc if coeff > 0 else b.mf_inh
        if float(m[q, i]) == 0.0:
            continue
        rate = float(r[pre.start:pre.stop].mean()) / 1000.0
        (b.dc_mv if coeff > 0 else b.dc_inh_mv)[post.slice] += float(m[q, i]) * rate
        m[q, i] = 0.0
        done.append(f"{tag}: поле {pre.name} → {post.name}")
    return done


def main(o: dict) -> None:
    b, port = profile_ecdc.build(o)
    which = {"all": {"field", "loop", "feedback"}, "none": set()}.get(o.get("freeze", "none"), {o.get("freeze")})
    nw, reps = int(o.get("words", 6)), int(o.get("reps", 4))
    rest_ms = 2000.0
    r_rest = b.observe(rest_ms, port.hear(None, rest_ms))
    for line in freeze(b, which, r_rest):
        print("  заморожено", line, flush=True)
    b.observe(1000.0, port.hear(None, 1000.0))          # переход после заморозки
    rest = b.observe(rest_ms, port.hear(None, rest_ms))
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    resp = torch.zeros(nw, b.n, device=b.device)
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            b.observe(off - read, port.hear(None, off - read))
            resp[w] += r / read / reps
    zones = {"L2/3 ассоц.": b.areas["association"].layers["L23"]["E"].slice,
             "L4 ассоц.": b.areas["association"].layers["L4"]["E"].slice,
             "EC": b.areas["entorhinal"].E.slice}
    print(f"freeze={o.get('freeze', 'none')}", flush=True)
    for name, sl in zones.items():
        rise = resp[:, sl] - rest[sl]
        c = torch.corrcoef(rise)
        off_diag = c[~torch.eye(nw, dtype=torch.bool, device=c.device)].mean()
        up = (rise > 1.0).sum(0)
        print(f"  {name:12s} покой {float(rest[sl].mean()):5.2f} Гц, прибавка {float(rise.mean()):+5.2f}; корр. прибавок "
              f"между словами {float(off_diag):+.2f}; подняты почти любым словом {float((up >= nw - 1).float().mean()):.1%}, "
              f"1–2 словами {float(((up >= 1) & (up <= 2)).float().mean()):.1%}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
