"""
CHAT_PLAN шаг 5 (в), цикл 36: распределение частот клеток EC — покой и ответ на «своё» слово (у каждой клетки —
лучшее из words слов по второй половине предъявлений, слово выбрано по первой; без пластичности). Сравнение с данными:
EC in vivo — немногие клетки сильно (в поле / на своё понятие), прочие почти молчат.

    PYTHONPATH=tools:. .venv/bin/python tools/ec_rates.py load=runs/ecdc_sheet_s1_trained.pt [sheet=1] [words=6] [reps=6]
        [adapt=30 homeo_cell=1 save=доразвитый.pt]
"""

from __future__ import annotations

import sys

import torch

import ec_dc
import word_port
from brain.body import Words
from brain.config import BrainConfig
from brain.mind import Mind


def main(o: dict) -> None:
    import dataclasses
    from brain import anatomy
    full = anatomy.pathways
    anatomy.pathways = lambda c: [dataclasses.replace(p, k=p.k_data) if (p.src == "association" and p.dst == "entorhinal")
                                  else p for p in full(c)]
    frac, loc = anatomy.NUCLEI["entorhinal"]
    if o.get("ec_local"):
        k_ei, ei, k_ie, ie = (float(x) for x in o["ec_local"].split(","))
        anatomy.NUCLEI["entorhinal"] = (frac, (int(k_ei), ei, int(k_ie), ie) + tuple(loc[4:]))
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = 1, "small", ("words",), True
    cfg.dc_paths, cfg.dc_rule, cfg.event_capacity = (ec_dc.PATH,), "power", 0.05
    if o.get("sheet", "1") == "1":
        cfg.nucleus_sheet = (("entorhinal", 10900.0, 0.125, 0.37 / 0.84, 0.54 / 0.84),)
    m = Mind(cfg)
    m.cfg.autosave = False
    b = m.brain
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    b.load_state_dict(torch.load(o["load"], map_location=b.device, weights_only=False))
    b.plasticity = False
    ec = b.areas["entorhinal"].E.slice
    if int(o.get("adapt", 0)) > 0:
        # Доразвитие перед мерой (тишина, гомеостаз мозга); homeo_cell=1 — клеточный регулятор EC (цикл 36).
        if o.get("homeo_cell") == "1":
            b.cfg.homeostasis_cell_areas = ("entorhinal",)
        b.cfg.homeostasis = True
        for i in range(int(o["adapt"])):
            r = b.observe(1000.0, port.hear(None, 1000.0))
            b.homeostasis_update(r)
            if i % 10 == 9:
                x = r[ec]
                print(f"окно {i + 1}: EC среднее {float(x.mean()):.2f} Гц, < 0.1 Гц {float((x < 0.1).float().mean()):.1%}, "
                      f"> 5 Гц {float((x > 5).float().mean()):.1%}", flush=True)
        b.cfg.homeostasis = False
        if o.get("save"):
            torch.save(b.state_dict(), o["save"])
    nw, reps = int(o.get("words", 6)), int(o.get("reps", 6))
    rest = b.observe(10000.0, port.hear(None, 10000.0))[ec]
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    resp = torch.zeros(reps, nw, ec.stop - ec.start, device=b.device)
    for i in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            b.observe(off - read, port.hear(None, off - read))
            resp[i, w] = r[ec] / read
    h = reps // 2
    best = resp[:h].mean(0).argmax(0)                                     # своё слово клетки — по первой половине
    second = resp[h:].mean(0)
    own = second.gather(0, best[None])[0]
    q = lambda x: " ".join(f"{float(v):.2f}" for v in torch.quantile(x, torch.tensor([0.5, 0.9, 0.99, 0.999], device=x.device)))
    print(f"EC E покой 10 с: среднее {float(rest.mean()):.2f} Гц, медиана {float(rest.median()):.2f}; < 0.1 Гц "
          f"{float((rest < 0.1).float().mean()):.1%}, < 0.5 Гц {float((rest < 0.5).float().mean()):.1%}, > 5 Гц "
          f"{float((rest > 5).float().mean()):.1%}; квантили 50/90/99/99.9% {q(rest)}", flush=True)
    print(f"на своё слово (окно 0–300 мс, вторая половина): квантили 50/90/99/99.9% {q(own)} Гц; > 10 Гц "
          f"{float((own > 10).float().mean()):.2%}, > 5 Гц {float((own > 5).float().mean()):.2%}", flush=True)
    other = (second.sum(0) - own) / (nw - 1)
    loud = rest > 5.0
    print(f"громкие в покое (> 5 Гц, {int(loud.sum())}): покой {float(rest[loud].mean()):.2f}, своё слово "
          f"{float(own[loud].mean()):.2f}, чужие {float(other[loud].mean()):.2f} Гц; корр. покой ~ своё по клеткам "
          f"{float(torch.corrcoef(torch.stack([rest, own]))[0, 1]):+.2f}", flush=True)
    quiet = rest < 0.5
    up = quiet & (own > 5.0)
    print(f"тихие в покое (< 0.5 Гц, {int(quiet.sum())}): поднялись на своё слово > 5 Гц — {int(up.sum())}; их своё "
          f"{float(own[up].mean()) if up.any() else 0:.2f}, чужие {float(other[up].mean()) if up.any() else 0:.2f} Гц", flush=True)
    si = (own - other) / (own + other).clamp(min=1e-9)
    act = own > 5.0
    print(f"SI (своё − чужие)/(своё + чужие) у клеток > 5 Гц на своём: медиана {float(si[act].median()):.2f}, "
          f"доля SI > 0.5 {float((si[act] > 0.5).float().mean()):.1%}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
