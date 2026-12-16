"""
Первый вопрос через чат (тот же код, что в вебе: brain/server.WordsLife.reply) с памятью пар (cfg.pair_memory):
учитель пишет пары «кошка мяукает», «собака лает» (слова по очереди, как в чате), затем спрашивает «кошка»,
«собака» и невыученное слово — печатается, что всплыло после реплики (прибор Murmur).

    PYTHONPATH=. .venv/bin/python tools/pair_chat_check.py [reps=6] [develop=5] [seed=1] [gain=1] [pair1=кошка+мяукает]
«+» — слова разом (учитель показывает два сразу); «кошка мяукает» — по очереди, как обычная фраза.
"""

from __future__ import annotations

import sys
import time

from brain import flags
from brain.config import BrainConfig
from brain.develop import develop
from brain.mind import Mind
from brain.server import WordsLife


def main(o: dict) -> None:
    t0 = time.time()
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), int(o.get("seed", 1)), True
    flags.configure(cfg, {"small_columns": True, "pair_memory": True})
    cfg.pair_memory_gain = float(o.get("gain", 1))
    cfg.size = "81000"
    cfg.event_overflow = "warn"
    cfg.save_path = f"runs/pair_chat_s{cfg.seed}.pt"
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    develop(mind, float(o.get("develop", 5)))
    life = WordsLife(mind)
    life.vocab.clear()
    from brain.server import Murmur
    seen: dict = {}
    orig = Murmur.read

    def spy(self, rates, ms):
        # Диагностика прибора: максимум z и доли клеток каждого слова за ответ.
        for w, idx in self.pick.items():
            x = float((rates[self.cells][idx] * ms / 1000.0 >= 1.0).float().mean())
            sd = max(self.var[w], 1e-6) ** 0.5
            z = (x - self.mean[w]) / sd if self.lived[w] >= 3 * self.BASE_MS / 10 else float("nan")
            old = seen.get(w, (-1e9, 0.0, 0.0))
            if z == z and z > old[0]:
                seen[w] = (z, x, self.mean[w])
        return orig(self, rates, ms)

    Murmur.read = spy

    def tell(text):
        seen.clear()
        out = life.reply(text).split("\n")
        diag = " | ".join(f"{life.vocab[w]} z{z:+.1f} доля {x:.2f} (фон {m:.2f})" for w, (z, x, m) in sorted(seen.items()))
        print(f"> {text}\n" + "\n".join(x for x in out if x.startswith("ответ")) + f"\n  прибор: {diag}", flush=True)
    b.plasticity = False
    for w in ("кошка", "мяукает", "собака", "лает", "рыба"):
        tell(w)                                          # отпечатки слов для прибора, до учёбы
    for _ in range(50):
        life.live(100.0)                                 # окнами 100 мс, как живой режим: фон прибора по окнам
    print(f"--- до учёбы [{time.time() - t0:.0f} с]", flush=True)
    tell("кошка")
    tell("собака")
    b.plasticity = True
    for k in range(int(o.get("reps", 6))):
        life.reply(o.get("pair1", "кошка+мяукает"))
        life.reply(o.get("pair2", "собака+лает"))
        print(f"учёба {k + 1} [{time.time() - t0:.0f} с]", flush=True)
    b.plasticity = False
    for _ in range(50):
        life.live(100.0)                                 # окнами 100 мс, как живой режим: фон прибора по окнам
    z = b.circuits["pair_memory"]
    print(f"--- после учёбы (потеряно спайки/LTP {int(z.dropped)}/{int(z.stdp_dropped)}) [{time.time() - t0:.0f} с]", flush=True)
    for q in ("кошка", "собака", "рыба", "кошка", "собака"):
        tell(q)
    print(f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
