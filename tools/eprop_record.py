"""
Запись входа коры слов из настоящего мозга — для учёбы e-prop по записи (упрощение «учёба по записи вместо жизни»,
docs/transfer/EPROP_TRANSFER.md): спайки клеток плиток L4 ассоциативной коры (порт слов) по шагам dt, каждое слово
порта reps раз (тишина REST — слово ON — тишина OFF, тайминги порта WordsLife), плюс отрезки тишины. Мозг не учится,
самослышание выключено — в записи только внешний вход.

    PYTHONPATH=. .venv/bin/python tools/eprop_record.py [base=runs/learned_s1_ec3swr.pt] [reps=10] [silence=20]
→ runs/eprop_rec_s<зерно>.pt: {"tiles": [клетки плитки по словам], "words": {w: [сегменты uint8 [шаги, клетки]]},
  "silence": [сегменты], "dt_ms", "on_step", "vocab"}
"""

from __future__ import annotations

import sys
import time

import torch

from brain.lkd_memory import word_tiles
from brain.mind import Mind
from brain.server import WordsLife


def main() -> None:
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    base = o.get("base", "runs/learned_s1_ec3swr.pt")
    t0 = time.time()
    mind = Mind.load(base)
    mind.cfg.autosave = False
    mind.cfg.self_hearing = False
    b = mind.brain
    b.plasticity = False
    life = WordsLife(mind)
    tiles = [t.to(b.device) for t in word_tiles(b, "L4", area="association")]
    cells = torch.cat(tiles)
    dt = mind.cfg.dt_ms
    b.record_start(cells, 5000.0)
    life._observe(100.0)                                  # прогрев: захват графа пишет лишние шаги
    b.record_take()
    reps, n_sil = int(o.get("reps", 10)), int(o.get("silence", 20))
    rest, on, off = WordsLife.REST_MS, WordsLife.ON_MS, WordsLife.OFF_MS - WordsLife.ON_MS
    print(f"мозг {base}: {b.n} клеток, плиток {len(tiles)}, клеток L4 в плитках {len(cells)}, dt {dt} мс "
          f"[{time.time() - t0:.0f} с]", flush=True)
    words: dict[int, list] = {}
    silence = []
    for k in range(n_sil):
        b.record_take()
        life._observe(1000.0)
        silence.append(b.record_take().cpu())
    print(f"тишина {n_sil} × 1 с, частота плиток {float(torch.cat(silence).float().mean()) / dt * 1000:.1f} Гц "
          f"[{time.time() - t0:.0f} с]", flush=True)
    for rep in range(reps):
        for w in range(len(tiles)):
            life._observe(rest)
            b.record_take()
            life._observe(on, w)
            life._observe(off)
            words.setdefault(w, []).append(b.record_take().cpu())
        seg = torch.stack([words[w][-1] for w in range(len(tiles))]).float()
        on_steps = int(on / dt)
        own = torch.stack([seg[w, :on_steps].sum(0)[torch.cat([torch.full((len(t),), i) for i, t in enumerate(tiles)]) == w].mean()
                           for w in range(len(tiles))]) / (on / 1000.0)
        print(f"повтор {rep + 1}: своя плитка в слове {float(own.mean()):.1f} Гц (мин {float(own.min()):.1f}) "
              f"[{time.time() - t0:.0f} с]", flush=True)
    out = o.get("out", f"runs/eprop_rec_s{mind.cfg.seed}.pt")
    torch.save({"tiles": [len(t) for t in tiles], "words": words, "silence": silence, "dt_ms": dt,
                "on_step": int(on / dt), "vocab": life.vocab, "base": base}, out)
    print(f"сохранено {out} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main()
