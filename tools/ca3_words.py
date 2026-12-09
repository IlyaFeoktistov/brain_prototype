"""
Шаг 5 (в), цикл 1: даёт ли слово из порта слов свою надёжную популяцию в CA3 (и по пути — в EC и DG) в словесном
мозге без пластичности. Слово звучит ON_MS (word_port), затем тишина до OFF_MS; ответ клетки — спайки в окне
0–READ_MS от начала слова. Надёжная клетка — ответ в ≥ половине предъявлений и частота в окне выше её покоя ×3;
перекрытие надёжных у разных слов. Если слово даёт свою популяцию CA3 — пары можно учить STDP CA3.

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_words.py cache=runs/chat5_s1.pt [words=6] [reps=5]
"""

from __future__ import annotations

import sys
import time

import torch

import word_port
from bg_pfc_learn import setup

ZONES = ("association", "entorhinal", "dentate", "ca3", "ca1")


def main(o: dict) -> None:
    b, _, port = setup(o)
    run(b, port, o)


def run(b, port, o: dict) -> None:
    """Опыт на готовом мозге (так же из tools/hippo_rest_adapt.py then=words — сборка с правкой путей)."""
    t0 = time.time()
    b.plasticity = False
    c = b.circuits["ca3"]
    sel = {}
    for n in ZONES:
        a = b.areas[n]
        sel[n] = a.layers["L23"]["E"].slice if a.layers is not None else a.E.slice
    sel["ca3"] = slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc)
    # Выход ассоциативной вниз (в EC и ядра) — L5 E (Area.output).
    sel["association L5"] = b.areas["association"].output.slice
    sel["association L4"] = b.areas["association"].layers["L4"]["E"].slice
    nw, reps = int(o.get("words", 6)), int(o.get("reps", 5))
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    # Покой клеток — средняя частота в тишине.
    rest = b.observe(3000.0, port.hear(None, 3000.0))
    resp = {w: [] for w in range(nw)}
    order = [w for _ in range(reps) for w in torch.randperm(nw, generator=torch.Generator().manual_seed(len(resp))).tolist()]
    for w in order:
        r = b.observe(on, port.hear(w, on)) * on
        r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
        b.observe(off - read, port.hear(None, off - read))
        resp[w].append(r / read)
    print(f"мозг и опыт: {time.time() - t0:.0f} с; слов {nw} × {reps}", flush=True)
    # CA3 PC по предъявлениям: ответ на каждое или редкие общие вспышки (шаг 5 (в), цикл 9).
    per = sorted(float(x[sel["ca3"]].mean()) for w in range(nw) for x in resp[w])
    print("CA3 PC по предъявлениям, Гц: " + " ".join(f"{x:.2f}" for x in per), flush=True)
    for n, s in sel.items():
        base = rest[s]
        rel, mean_hz = [], []
        for w in range(nw):
            R = torch.stack([x[s] for x in resp[w]])
            hit = (R > 3 * base + 1.0).float().mean(0)
            rel.append(hit >= 0.5)
            mean_hz.append(float(R.mean()))
        sizes = [int(x.sum()) for x in rel]
        over = [int((rel[i] & rel[j]).sum()) for i in range(nw) for j in range(i + 1, nw)]
        # Проверка на независимых предъявлениях: клетки слова — по первой половине предъявлений, их частота — на второй
        # половине того же слова («свой») и чужих слов («чужой»); код слова есть, если «свой» заметно выше «чужого».
        h = max(1, reps // 2)
        own, other = [], []
        for w in range(nw):
            A = torch.stack([x[s] for x in resp[w][:h]])
            pick = (A > 3 * base + 1.0).float().mean(0) >= 0.5
            if int(pick.sum()) == 0:
                continue
            own.append(float(torch.stack([x[s][pick] for x in resp[w][h:]]).mean()))
            other.append(float(torch.stack([x[s][pick] for v in range(nw) if v != w for x in resp[v][h:]]).mean()))
        held = (f"; на отложенных: свой {sum(own) / len(own):.2f} Гц, чужой {sum(other) / len(other):.2f}"
                if own else "; на отложенных: клеток нет")
        print(f"{n:12s} покой {float(base.mean()):.2f} Гц, в окне слова {sum(mean_hz) / nw:.2f}; надёжных на слово "
              f"{sizes}; общих у пар слов: среднее {sum(over) / max(1, len(over)):.1f}, макс {max(over) if over else 0}"
              + held, flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
