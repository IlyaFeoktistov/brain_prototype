"""
Проверка прибора «бормотания» (brain/server.py Murmur) на готовом мозге — как в вебе: слова звучат (как реплика чата,
WordsLife: тишина 300 мс, слово 200, окно чтения до 300, пауза до 600) и прибор запоминает их клетки; затем — узнаёт
ли он звучащее слово (окна по 100 мс, как жизнь веба) и что печатает в тишине.

    PYTHONPATH=tools:. .venv/bin/python tools/murmur_check.py cache=runs/chat5s_s1.pt [words=3,7,12,20] [reps=3]
        [quiet=20000]
"""

from __future__ import annotations

import sys
import time

from bg_pfc_learn import setup
from brain.server import Murmur

WIN = 100.0                                            # окно жизни веба (LIVE_WINDOW_MS)
REST, ON, READ, OFF = 300.0, 200.0, 300.0, 600.0       # как WordsLife


def main(o: dict) -> None:
    t0 = time.time()
    b, _, port = setup(o)
    words = [int(x) for x in o.get("words", "3,7,12,20").split(",")]
    m = Murmur(b, [])
    cells = m.cells
    sums = {}

    def hear(w):
        rest = b.observe(REST, port.hear(None, REST))
        r = b.observe(ON, port.hear(w, ON)) * ON + b.observe(READ - ON, port.hear(None, READ - ON)) * (READ - ON)
        b.observe(OFF - READ, port.hear(None, OFF - READ))
        gain = (r / READ - rest)[cells]
        s, n = sums.get(w, (0, 0))
        sums[w] = (s + gain, n + 1)
        m.learn(w, sums[w][0] / sums[w][1])

    for _ in range(int(o.get("reps", 3))):
        for w in words:
            hear(w)
    print(f"выучено слов: {len(m.pick)}; общих клеток у пар: "
          + ", ".join(f"{a + 1}-{c + 1} {len(set(m.pick[a].tolist()) & set(m.pick[c].tolist()))}"
                      for i, a in enumerate(words) for c in words[i + 1:]), flush=True)

    def life(ms: float, word=None, tag=""):
        said_all = []
        t = 0.0
        while t < ms:
            r = b.observe(WIN, port.hear(word, WIN))
            said = m.read(r, WIN)
            if said is not None:
                said_all.append(said[0])
                print(f"{b.time_ms / 1000:8.1f} с {tag:10s} «{said[0]}» z {said[2]}  {said[1]}", flush=True)
            t += WIN
        return said_all

    life(4000.0, tag="тишина")                          # фон прибора
    hits = 0
    for w in words:
        for _ in range(2):
            got = life(ON, word=w, tag=f"слово {w + 1}")
            hits += int(f"слово {w + 1}" in got)
            life(800.0, tag="после")
    print(f"звучащее слово узнано: {hits} из {2 * len(words)}", flush=True)
    quiet = life(float(o.get("quiet", 20000)), tag="тишина")
    print(f"в тишине {float(o.get('quiet', 20000)) / 1000:.0f} с: сказано {len(quiet)} раз — "
          + ", ".join(f"{x} ×{quiet.count(x)}" for x in sorted(set(quiet))) + f" [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
