"""
Проба «учить миром» (CHAT_PLAN, 2026-12-06): учится ли словесный мозг парам «A B» сам — вся пластичность
мозга по умолчанию, учитель только предъявляет слова и даёт вкус (сладкое → VTA, Session.praise), содержимое
ответа не подставляет. Задача — пары экзамена чата (tools/chat_exam.py, cued recall).

Условия (пары из chat_exam.PAIRS, по n штук): «сладкое» — A, B, сразу сладкое sweet_ms; «без вкуса» — A, B;
«не видел» — не показывались. reps повторов вперемешку. До и после — вопрос «A ?» (chat_exam.ask): ответ
и частота популяции B в окне ответа (Гц и доля порога «сказано»). Картинка — out.png.

    PYTHONPATH=tools:. .venv/bin/python tools/world_probe.py cache=runs/bgpfc_kdata_s1.pt old_rec=10,-25 n=2 reps=8 out=runs/world_probe
"""

from __future__ import annotations

import random
import sys
import time

import torch

import chat_exam as ce
import word_port
from bg_pfc_learn import setup, sweet_raster


def body_from(b, port, seed: int, screen: int):
    """chat_exam.WordBody на готовом мозге (кэш)."""
    body = ce.WordBody.__new__(ce.WordBody)
    body.torch, body.b, body.port = torch, b, port
    vocab = list(ce.WORDS) + ["повтори", "?", ce.UNKNOWN] + [w for p in ce.PAIRS for w in p]
    body.vocab, body.index = vocab, {w: i for i, w in enumerate(vocab)}
    pops, thr = word_port.screen(b, port, screen, seed)
    body.cells = {w: pops[i] for i, w in enumerate(vocab)}
    body.thr = {w: float(thr[i]) for i, w in enumerate(vocab)}
    return body


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    b, z, port = setup(o)
    body = body_from(b, port, seed, int(o.get("screen", 4)))
    print(f"мозг и скрининг: {time.time() - t0:.0f} с", flush=True)
    n, reps, sweet_ms = int(o.get("n", 2)), int(o.get("reps", 8)), float(o.get("sweet_ms", 300))
    rng = random.Random(seed)
    order = ce.PAIRS[:]
    rng.shuffle(order)
    cond = {"сладкое": order[:n], "без вкуса": order[n:2 * n], "не видел": order[2 * n:3 * n]}

    def ask_all(tag):
        out = {}
        for k, ps in cond.items():
            for a, c in ps:
                r = body.ask(a)
                out[(a, c)] = (r["said"], r["rates"][c], body.thr[c])
                print(f"  {tag} {k}: «{a} ?» → «{r['said'] or '·'}»; {c}: {r['rates'][c]:.2f} Гц (порог {body.thr[c]:.2f})", flush=True)
        return out

    b.plasticity = False
    before = ask_all("до")
    b.plasticity = True
    trials = [(k, p) for k in ("сладкое", "без вкуса") for p in cond[k]] * reps
    rng.shuffle(trials)
    vta = b.areas["vta"].E
    for i, (k, (a, c)) in enumerate(trials):
        body.word(a)
        body.word(c)
        T = ce.SLOT_MS - 2 * ce.WORD_MS
        raster = port.hear(None, T)
        if k == "сладкое":
            raster = sweet_raster(b, T, (0.0, sweet_ms), raster)
        r = b.observe(T, raster)
        if i % 4 == 0:
            print(f"проба {i + 1}/{len(trials)} {k}: VTA после пары {float(r[vta.start:vta.start + vta.size].mean()):.1f} Гц "
                  f"[{time.time() - t0:.0f} с]", flush=True)
    b.plasticity = False
    after = ask_all("после")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    keys = [p for k in cond for p in cond[k]]
    x = range(len(keys))
    ax.bar([i - 0.2 for i in x], [before[p][1] for p in keys], 0.4, label="до", color="#9aa5b1")
    ax.bar([i + 0.2 for i in x], [after[p][1] for p in keys], 0.4, label="после", color="#3b6ea8")
    ax.scatter(list(x), [before[p][2] for p in keys], marker="_", s=400, color="#c0392b", label="порог «сказано»")
    names = {p: k for k in cond for p in cond[k]}
    ax.set_xticks(list(x), [f"{a}→{c}\n{names[(a, c)]}" for a, c in keys], fontsize=8)
    ax.set_ylabel("популяция B в окне ответа, Гц")
    ax.set_title(f"«A ?» → B: {reps} повторов, зерно {seed}")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = o.get("out", "runs/world_probe")
    fig.savefig(out + ".png", dpi=110)
    print(f"картинка {out}.png; всего {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
