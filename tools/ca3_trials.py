"""
Шаг 5 (в), цикл 9: ответ CA3 на слово — на каждое предъявление или редкими общими вспышками. Мозг из кэша, слова
по очереди (word_port: ON_MS звучит, тишина до OFF_MS), без пластичности; частоты EC, DG, PC CA3, CA1 окнами 5 мс.
По предъявлению: средняя частота PC в окне 0–READ_MS, пик окна 5 мс, доля PC со спайком. Картинка — трассы.

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_trials.py cache=runs/chat5f_s1.pt [words=6] [reps=5] [mode=chunks]
"""

from __future__ import annotations

import sys

import torch

import plots
import word_port
from bg_pfc_learn import setup

BIN = 5.0


def main(o: dict) -> None:
    b, _, port = setup(o)
    b.plasticity = False
    c = b.circuits["ca3"]
    sel = {"EC": b.areas["entorhinal"].E.slice, "DG": b.areas["dentate"].E.slice,
           "CA3 PC": slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc), "CA1": b.areas["ca1"].E.slice}
    nw, reps = int(o.get("words", 6)), int(o.get("reps", 5))
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    rest = b.observe(3000.0, port.hear(None, 3000.0))
    print(f"покой 3 с: CA3 PC {float(rest[sel['CA3 PC']].mean()):.2f} Гц", flush=True)
    if o.get("mode") == "chunks":
        # Как tools/ca3_words.py: слово ON_MS одним наблюдением, затем READ_MS − ON_MS и пауза.
        pc = sel["CA3 PC"]
        for rep in range(reps):
            for w in range(nw):
                r = b.observe(on, port.hear(w, on))[pc] * on
                r += b.observe(read - on, port.hear(None, read - on))[pc] * (read - on)
                b.observe(off - read, port.hear(None, off - read))
                print(f"слово {w} показ {rep}: CA3 PC {float(r.mean()) / read:.2f} Гц в окне", flush=True)
        return
    trace = {k: [] for k in sel}
    pc = sel["CA3 PC"]
    rows = []
    for rep in range(reps):
        for w in range(nw):
            seen = torch.zeros(pc.stop - pc.start, device=b.device)
            peak, tot = 0.0, 0.0
            for i in range(int(off / BIN)):
                word = w if i * BIN < on else None
                r = b.observe(BIN, port.hear(word, BIN))
                for k, s in sel.items():
                    trace[k].append(float(r[s].mean()))
                if i * BIN < read:
                    x = r[pc]
                    seen += (x > 0).float()
                    peak = max(peak, float(x.mean()))
                    tot += float(x.mean()) * BIN / read
            rows.append((w, tot, peak, float((seen > 0).float().mean())))
            print(f"слово {w} показ {rep}: CA3 PC {tot:.2f} Гц в окне, пик 5 мс {peak:.1f}, доля со спайком "
                  f"{rows[-1][3]:.2f}", flush=True)
    t = [i * BIN for i in range(len(trace["CA3 PC"]))]
    words_win = [(k * off, k * off + on, 0) for k in range(nw * reps)]
    out = plots.timeline(o.get("png", "runs/ca3_trials.png"), t,
                         [{"label": f"{k}, Гц", "series": {k: v}} for k, v in trace.items()], windows=words_win)
    print(out)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
