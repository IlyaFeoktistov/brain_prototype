"""
Пик памяти при создании мозга (ISSUES 59): сборка как в вебе (Mind(cfg)), фоновый поток каждые 0.2 с пишет RSS
процесса и видеопамять и снимает стек главного потока — в конце печатаются этапы по пику и функция, в которой пик
был. Запускать под потолком ОЗУ:

    systemd-run --user --scope -p MemoryMax=14G env PYTHONPATH=. .venv/bin/python tools/build_memory.py [organs=words]
        [size=small] [seed=1]
"""

from __future__ import annotations

import sys
import threading
import time
import traceback

import torch

from brain.config import BrainConfig


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def main(o: dict) -> None:
    main_id = threading.get_ident()
    samples = []
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            frame = sys._current_frames().get(main_id)
            where = ""
            if frame is not None:
                stack = [f for f in traceback.extract_stack(frame) if "/brain/" in f.filename]
                where = " ← ".join(f"{f.name}:{f.lineno}" for f in reversed(stack[-3:]))
            gpu = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            samples.append((time.time(), rss_gb(), gpu, where))
            time.sleep(0.2)

    th = threading.Thread(target=watch, daemon=True)
    t0 = time.time()
    th.start()
    from brain.mind import Mind

    cfg = BrainConfig()
    cfg.seed = int(o.get("seed", 1))
    cfg.size = o.get("size", "small")
    cfg.organs = tuple(o.get("organs", "words").split(","))
    cfg.circuit_fp32 = True
    mind = Mind(cfg)
    mind.cfg.autosave = False
    stop.set()
    th.join()
    peak_rss = max(samples, key=lambda s: s[1])
    peak_gpu = max(samples, key=lambda s: s[2])
    print(f"сборка {time.time() - t0:.0f} с; нейронов {mind.brain.n:,}", flush=True)
    print(f"пик ОЗУ {peak_rss[1]:.1f} ГБ на {peak_rss[0] - t0:.0f} с: {peak_rss[3]}", flush=True)
    if torch.cuda.is_available():
        print(f"пик видеопамяти (выделено) {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ, "
              f"зарезервировано {torch.cuda.max_memory_reserved() / 2**30:.2f} ГБ; по выборке {peak_gpu[2]:.2f} ГБ "
              f"на {peak_gpu[0] - t0:.0f} с: {peak_gpu[3]}", flush=True)
    # Ход по этапам: самые «тяжёлые» места (функция → макс. RSS / видеопамять).
    by = {}
    for t, r, g, w in samples:
        k = w.split(" ← ")[0] if w else "(вне brain/)"
        a = by.setdefault(k, [0.0, 0.0, 0])
        a[0], a[1], a[2] = max(a[0], r), max(a[1], g), a[2] + 1
    print("этап (функция:строка) — макс. ОЗУ ГБ / видеопамять ГБ / время ~с:", flush=True)
    for k, (r, g, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"  {r:5.1f} / {g:5.2f} / {n * 0.2:6.1f}  {k}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
