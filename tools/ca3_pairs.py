"""
Шаг 5 (в), цикл 2: связывается ли пара слов в CA3 мозга сама (STDP PC → PC, вся пластичность мозга). Слова A и B
звучат вместе (окно STDP авторов ~20 мс — образ у них целиком в 20 мс; последовательное «A, B» — следующий вопрос).

  1. скрининг без пластичности: каждое слово отдельно screen раз — надёжные клетки CA3 слова S_w (ответ в ≥ ½
     предъявлений, выше покоя ×3);
  2. до: подсказка A отдельно cue раз — частота клеток S_B \\ S_A (только B);
  3. учёба: пары 1 и 2 — A + B вместе ON_MS, тишина до OFF_MS, reps раз вперемешку; пара 3 — не учится (контроль);
  4. после: то же, что «до».
Пара связалась — ответ «только B» на подсказку A вырос, у контрольной — нет.

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_pairs.py cache=runs/chat5_s1.pt [reps=20] [screen=4] [cue=4]
"""

from __future__ import annotations

import random
import sys
import time

import torch

import word_port
from bg_pfc_learn import setup

PAIRS = [(0, 1), (2, 3), (4, 5)]   # третья — контроль (не учится)


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    b, _, port = setup(o)
    c = b.circuits["ca3"]
    pc = slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc)
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    reps, n_screen, n_cue = int(o.get("reps", 20)), int(o.get("screen", 4)), int(o.get("cue", 4))
    rng = random.Random(seed)

    def present(words: tuple[int, ...]) -> torch.Tensor:
        """Слова вместе ON_MS, тишина до OFF_MS; частоты PC в окне 0–READ_MS."""
        raster = sum(port.hear(w, on) for w in words).clamp(max=1.0)
        r = b.observe(on, raster) * on
        r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
        b.observe(off - read, port.hear(None, off - read))
        return (r / read)[pc]

    b.plasticity = False
    rest = b.observe(3000.0, port.hear(None, 3000.0))[pc]
    words = sorted({w for p in PAIRS for w in p})
    order = [w for _ in range(n_screen) for w in words]
    rng.shuffle(order)
    resp = {w: [] for w in words}
    for w in order:
        resp[w].append(present((w,)))
    S = {w: ((torch.stack(resp[w]) > 3 * rest + 1.0).float().mean(0) >= 0.5) for w in words}
    print(f"скрининг {time.time() - t0:.0f} с; надёжных PC на слово: " + ", ".join(f"{w}: {int(S[w].sum())}" for w in words),
          flush=True)

    def cue_all(tag):
        out = {}
        for a, bb in PAIRS:
            only_b = S[bb] & ~S[a]
            only_a = S[a] & ~S[bb]
            rs = torch.stack([present((a,)) for _ in range(n_cue)]).mean(0)
            out[(a, bb)] = (float(rs[only_b].mean()) if only_b.any() else float("nan"),
                            float(rs[only_a].mean()) if only_a.any() else float("nan"),
                            float(rs[~(S[a] | S[bb])].mean()))
            print(f"  {tag}: подсказка {a} → только-{bb} ({int(only_b.sum())} кл.) {out[(a, bb)][0]:.2f} Гц, "
                  f"только-{a} {out[(a, bb)][1]:.2f}, прочие {out[(a, bb)][2]:.2f}", flush=True)
        return out

    before = cue_all("до")
    b.plasticity = True
    w0 = float(c.pp_weights().mean())
    sched = [p for _ in range(reps) for p in PAIRS[:2]]
    rng.shuffle(sched)
    for i, p in enumerate(sched):
        present(p)
    b.plasticity = False
    # Веса внутри и между популяциями слов (PC → PC; множитель к весу авторов).
    print(f"учёба {len(sched)} предъявлений [{time.time() - t0:.0f} с]; вес PC → PC среднее {w0:.4f} → "
          f"{float(c.pp_weights().mean()):.4f}", flush=True)
    after = cue_all("после")
    for p in PAIRS:
        tag = "контроль" if p == PAIRS[-1] else "учили"
        print(f"пара {p} ({tag}): только-B на подсказку A {before[p][0]:.2f} → {after[p][0]:.2f} Гц "
              f"(прочие {before[p][2]:.2f} → {after[p][2]:.2f})", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
