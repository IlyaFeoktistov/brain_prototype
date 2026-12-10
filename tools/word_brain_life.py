"""
Словесный мозг целиком, долгая жизнь (интеграционный прогон): всё, что уже собрано в мозге (порт слов, кора с ПФК,
bg_pfc, MD/TRN, гиппокамп со STDP CA3), вся пластичность мозга включена и медленный гомеостаз — как в вебе
(server.SLOW_HOMEO). Цель — не экзамен, а что происходит с зонами за минуты: дрейф, что ломается первым, как
зоны влияют друг на друга.

Сценарий (циклами до wall секунд счёта):
  покой rest мс → [учёба: пары PAIRS[:2] вместе (A + B, как tools/ca3_pairs.py) reps раз вперемешку →
  покой gap мс → проверка: каждое слово 0..5 отдельно test раз вперемешку] × …
Пара PAIRS[2] не учится (контроль). Слово звучит word_port.ON_MS, тишина до OFF_MS; ответ — окно 0–READ_MS.

Пишется (runs/<out>.pt): частоты E всех зон кусками по 100 мс; ответы клеток ключевых зон на каждое предъявление
(float16, CPU) — «свой/чужой» по времени считается потом (word_brain_life_report.py); средний вес PC → PC CA3;
потерянные события по кускам.

    PYTHONPATH=tools:. .venv/bin/python tools/word_brain_life.py cache=runs/chat5l_s1.pt [seed=1] [wall=1200]
        [homeo=slow|off] [plast=1] [out=runs/life_s1]
"""

from __future__ import annotations

import random
import sys
import time

import torch

import plots
import word_port
from brain.body import Words
from brain.server import SLOW_HOMEO, HOMEO_WINDOW_MS

PAIRS = [(0, 1), (2, 3), (4, 5)]   # третья — контроль (не учится)
CHUNK_MS = 100.0
# Зоны, у которых пишем ответ каждой клетки на каждое предъявление (L2/3 E у зон с слоями, E — у прочих).
CELL_ZONES = ("association", "entorhinal", "dentate", "ca3", "ca1", "prefrontal")


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    wall = float(o.get("wall", 1200))
    rest_ms, gap_ms = float(o.get("rest", 20000)), float(o.get("gap", 5000))
    reps, n_test = int(o.get("reps", 6)), int(o.get("test", 3))
    out = o.get("out", f"runs/life_s{seed}")
    homeo = o.get("homeo", "slow")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    mind, b = word_port.build({"seed": seed, "size": "small", "fp32": o.get("fp32", 1)})
    b.cfg.event_overflow = "warn"
    b.load_state_dict(torch.load(o["cache"], map_location=b.device, weights_only=False))
    b.plasticity = bool(int(o.get("plast", 1)))
    port = Words.of(b)
    c3 = b.circuits["ca3"]
    print(f"мозг собран и загружен за {time.time() - t0:.0f} с; клеток {b.n}; пластичность {b.plasticity}, "
          f"гомеостаз {homeo}", flush=True)

    sel = {}
    for n in CELL_ZONES:
        a = b.areas[n]
        sel[n] = a.layers["L23"]["E"].slice if a.layers is not None else a.E.slice
    sel["ca3"] = slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c3.npc)
    sel["association L4"] = b.areas["association"].layers["L4"]["E"].slice
    sel["association L5"] = b.areas["association"].output.slice

    rec = plots.Recorder(b)
    windows: list[tuple[float, float, str]] = []
    trials: list[dict] = []          # {t, phase, words, resp {зона: [клетки] f16}}
    log: list[dict] = []             # по кускам: потери событий, вес CA3
    homeo_acc = {"r": None, "ms": 0.0}
    dropped0 = [float(b.dropped) + sum(float(c.dropped) for c in b.circuits.values())]
    w_pp0 = float(c3.pp_weights().std())

    def slow_homeo(r: torch.Tensor, ms: float) -> None:
        if homeo != "slow":
            return
        homeo_acc["r"] = r * ms if homeo_acc["r"] is None else homeo_acc["r"] + r * ms
        homeo_acc["ms"] += ms
        if homeo_acc["ms"] < HOMEO_WINDOW_MS:
            return
        rates = homeo_acc["r"] / homeo_acc["ms"]
        homeo_acc["r"], homeo_acc["ms"] = None, 0.0
        step = b.cfg.homeostasis_step_mv
        b.cfg.homeostasis_step_mv = step / SLOW_HOMEO
        try:
            b.homeostasis_update(rates)
        finally:
            b.cfg.homeostasis_step_mv = step

    def chunk(words: tuple[int, ...] | None) -> torch.Tensor:
        """Прожить CHUNK_MS; words — звучащие слова (None — тишина)."""
        if words:
            raster = sum(port.hear(w, CHUNK_MS) for w in words).clamp(max=1.0)
        else:
            raster = port.hear(None, CHUNK_MS)
        r = b.observe(CHUNK_MS, raster)
        rec.add(r, CHUNK_MS)
        slow_homeo(r, CHUNK_MS)
        lost = float(b.dropped) + sum(float(c.dropped) for c in b.circuits.values())
        log.append({"t": rec.now, "lost": max(0.0, lost - dropped0[0])})
        dropped0[0] = lost
        return r

    def quiet(ms: float) -> None:
        for _ in range(int(ms // CHUNK_MS)):
            chunk(None)

    def present(words: tuple[int, ...], phase: str) -> None:
        start = rec.now
        n_on = int(word_port.ON_MS // CHUNK_MS)
        n_read = int(word_port.READ_MS // CHUNK_MS)
        n_all = int(word_port.OFF_MS // CHUNK_MS)
        acc = None
        for i in range(n_all):
            r = chunk(words if i < n_on else None)
            if i < n_read:
                acc = r.clone() if acc is None else acc + r
        acc /= n_read
        trials.append({"t": start, "phase": phase, "words": words,
                       "resp": {k: acc[s].half().cpu() for k, s in sel.items()}})
        windows.append((start, start + word_port.ON_MS, "+".join(map(str, words))))

    def status(tag: str) -> None:
        d = rec.data()
        A = d["rows"]["areas"][-50:].mean(0)          # последние 5 с
        names = d["area_names"]
        pick = ("association", "prefrontal", "entorhinal", "dentate", "ca3", "ca1", "md", "trn_md", "bg_pfc", "vta")
        txt = ", ".join(f"{n} {float(A[names.index(n)]):.2f}" for n in pick if n in names)
        lost = sum(x["lost"] for x in log[-50:])
        print(f"[{time.time() - t0:5.0f} с счёта, {rec.now / 1000:6.1f} с мозга] {tag}: {txt}; потеряно событий за 5 с "
              f"{lost:.0f}; вес PC→PC (среднее держит нормировка клетки) разброс {w_pp0:.4f} → "
              f"{float(c3.pp_weights().std()):.4f}", flush=True)

    def save() -> None:
        rec.save(out + ".pt", windows=windows, trials=trials, log=log, pairs=PAIRS, title=f"словесный мозг, зерно {seed}")

    # Покой.
    for s in range(int(rest_ms // 5000)):
        quiet(5000)
        status(f"покой {s + 1}")
    save()
    cycle = 0
    while time.time() - t0 < wall:
        cycle += 1
        sched = [p for _ in range(reps) for p in PAIRS[:2]]
        rng.shuffle(sched)
        for p in sched:
            present(p, f"учёба {cycle}")
        status(f"цикл {cycle} учёба")
        quiet(gap_ms)
        order = [w for _ in range(n_test) for w in range(6)]
        rng.shuffle(order)
        for w in order:
            present((w,), f"проверка {cycle}")
        status(f"цикл {cycle} проверка")
        save()
    save()
    plots.timeline_from(out + ".pt", smooth_k=5)
    print(f"готово: {cycle} циклов, {rec.now / 1000:.0f} с мозга за {time.time() - t0:.0f} с; {out}.pt / .png", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
