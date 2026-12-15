"""
Шаг 5 (б), цикл 3: судороги гиппокампа в покое — причинная проверка одной правкой сборки. Мозг собирается и
адаптируется в одном процессе (как tools/bg_pfc_rest.py adapt=30: разгон 2.5 с, 30 окон по 1 с с гомеостазом),
затем t мс покоя окнами 5 мс: события CA3 (PC > 10 Гц), частоты ПФК, «цели», MD, EC, DG, CA3.

drop=src:dst — без пути src → dst (проверка подозреваемого). cache= — сохранить адаптированный мозг.

    PYTHONPATH=tools:. .venv/bin/python tools/hippo_rest_adapt.py [seed=1] [drop=bg_pfc:md] [adapt=30] [t=20000] [prc=1] [diag=1]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.body import Words
from brain.config import BrainConfig
from brain.mind import Mind

BIN = 5.0


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = seed, "small", ("words",), True
    if o.get("drop"):
        # Пути собирает anatomy.apply внутри Mind — фильтр на его источнике.
        from brain import anatomy
        src, dst = o["drop"].split(":")
        full = anatomy.pathways

        def without(c):
            ps = full(c)
            kept = [p for p in ps if not (p.src == src and p.dst == dst)]
            if len(kept) == len(ps):
                raise SystemExit("путь не найден")
            print(f"без пути {src} → {dst}: путей {len(ps)} → {len(kept)}", flush=True)
            return kept
        anatomy.pathways = without
    if o.get("setk"):
        # setk=src:dst:k — у пути построено k входов (остальное до k_data — среднее поле); k = k_data — без поля.
        import dataclasses
        from brain import anatomy
        src2, dst2, k2 = o["setk"].split(":")
        full2 = anatomy.pathways

        def with_k(c):
            ps = full2(c)
            out = [dataclasses.replace(p, k=int(k2)) if (p.src == src2 and p.dst == dst2) else p for p in ps]
            print(f"путь {src2} → {dst2}: построено {k2}", flush=True)
            return out
        anatomy.pathways = with_k
    if o.get("mf_local"):
        # mf_local=имя1,имя2 — связи колонки с недостающими входами по месту (cfg.mf_local).
        cfg.mf_local = tuple(o["mf_local"].split(","))
        print(f"по месту: {cfg.mf_local}", flush=True)
    if o.get("prc") == "1":
        # Периринальная кора Samarth 2017 между ассоциативной и EC (cfg.prc_zone).
        cfg.prc_zone = True
        print("зона PRC (Samarth 2017): ассоциативная L2/3 → PRC → EC", flush=True)
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    if o.get("stdp", "1") == "0":
        # STDP CA3 выключено (обучение — только при learning; движок не включает).
        b.circuits["ca3"].follow_brain = False
        b.circuits["ca3"].learning = False
    b.cfg.homeostasis = True
    b.run(2500.0, port.hear(None, 2500.0))
    for w in range(int(o.get("adapt", 30))):
        r = b.observe(1000.0, port.hear(None, 1000.0))
        if o.get("diag") == "1":
            # diag=1 — частоты E всех зон по окну адаптации: где вспышка (переполнение таблицы событий).
            print(f"окно {w + 1}: " + " ".join(f"{n} {float(r[a.E.slice].mean()):.1f}"
                                               for n, a in b.areas.items()), flush=True)
        b.homeostasis_update(r)
    b.cfg.homeostasis = False
    b.plasticity = False
    if o.get("cache"):
        torch.save(b.state_dict(), o["cache"])
    if o.get("then") == "words":
        # Опыт со словами на этом же мозге (кэш с правкой путей в мозг по умолчанию не загрузится).
        import ca3_words
        print(f"сборка и адаптация {time.time() - t0:.0f} с", flush=True)
        ca3_words.run(b, port, o)
        return
    print(f"сборка и адаптация {time.time() - t0:.0f} с; вес PC → PC {float(b.circuits['ca3'].pp_weights().mean()):.4f}", flush=True)
    c = b.circuits["ca3"]
    sel = {"prefrontal": b.areas["prefrontal"].layers["L23"]["E"].slice, "goal": b.areas["goal"].layers["L23"]["E"].slice,
           "md": b.areas["md"].E.slice, "entorhinal": b.areas["entorhinal"].E.slice,
           "dentate": b.areas["dentate"].E.slice,
           "ca3": slice(b.areas["ca3"].E.start, b.areas["ca3"].E.start + c.npc)}
    if "perirhinal" in b.areas:
        prc = b.areas["perirhinal"]
        sel["prc_rs"] = prc.E.slice
        sel["prc_pv"] = slice(prc.I.start, prc.I.start + 60)
        sel["prc_som"] = slice(prc.I.start + 60, prc.I.start + prc.I.size)
    T = float(o.get("t", 20000))
    rows = []
    for _ in range(int(T / BIN)):
        r = b.observe(BIN, port.hear(None, BIN))
        rows.append([float(r[s].mean()) for s in sel.values()])
    R = torch.tensor(rows)
    k = list(sel).index("ca3")
    ev, i = 0, 0
    while i < len(R):
        if R[i, k] > 10:
            ev += 1
            i += 60
        else:
            i += 1
    cv = (R.std(0) / R.mean(0).clamp(min=1e-9))
    print(f"покой {T / 1000:.0f} с: событий CA3 {ev}; " + ", ".join(
        f"{n} {float(R[:, q].mean()):.2f} Гц (CV 5 мс {float(cv[q]):.1f})" for q, n in enumerate(sel)) +
        f"; потеряно событий CA3 {float(c.dropped):.0f} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
