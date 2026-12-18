"""
Подбор силы эфферентной копии на ходу (одним прогоном, как tools/live_sweep.py): мозг пути чата слышит себя
(cfg.self_hearing) с копией (cfg.efference_copy); множитель веса пути моторная → PV L4 меняется вниз и обратно вверх.
На каждом значении: «кошка» звучит ON_MS, потом мозг живёт live мс сам; меряется, сколько слов произносит рот и как
отвечает вход своего голоса (L4 E и PV плиток слов, которые рот произносит).

    PYTHONPATH=. .venv/bin/python tools/efference_sweep.py [seed=1] [f=0,1,3,10,30] [live=3000] [copy_syn=50:0.5]
"""

from __future__ import annotations

import sys

import torch

from brain import flags
from brain.config import BrainConfig
from brain.lkd_memory import word_tiles
from brain.mind import Mind
from brain.server import WordsLife


def main(o: dict) -> None:
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), int(o.get("seed", 1)), True
    flags.configure(cfg, {"small_columns": True, "pair_memory": False, "pair_ca3": True, "bg_words": True,
                          "bg_hippo": True, "bg_gpe_snr_diffuse": True, "speech_out": True})
    cfg.efference_pv = True                                  # копия через PV коры (anatomy, направление "efference")
    cfg.self_hearing = True
    if o.get("copy_syn"):
        k, mv = o["copy_syn"].split(":")
        cfg.efference_syn = (int(k), float(mv))
    cfg.only_areas = ("association", "ca3", "bg_pfc", "thalamus", "trn_motor", "motor")
    cfg.size, cfg.event_overflow = "81000", "warn"
    cfg.save_path = f"runs/efference_sweep_s{cfg.seed}.pt"
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    b.plasticity = False
    life = WordsLife(mind)
    life.vocab.clear()
    for w in ["кошка", "собака", "рыба"] + [f"_{i}" for i in range(11)] + ["мяукает"] + [f"_{i}" for i in range(11, 16)] \
            + ["лает"]:
        life._word(w)
    names = [w for w in life.vocab if not w.startswith("_")]
    ids = [life.vocab.index(w) for w in names]
    for w in ids:
        life.murmur.learn(w, torch.zeros(1))
    proj = next(p for p in b.projections if p.name.startswith("motor -> association"))
    w0 = proj.weight.clone()
    l4 = word_tiles(b, "L4")
    pv = word_tiles(b, "L4", kind="PV")
    mouth = life.murmur.mouth
    live = float(o.get("live", 3000))
    vals = [float(x) for x in o.get("f", "0,1,3,10,30").split(",")]
    life._observe(1000.0)
    print("множ. | слов вслух (средн. за окна 100 мс) | моторная плиток Гц | L4 E / PV сказанных, Гц | громкость", flush=True)
    gain = [1.0]
    if o.get("what") == "gain":
        # Громкость своего голоса в ушах (копия выключена): насколько надо ослабить, чтобы петля погасла.
        proj.weight.zero_()
        orig_hear = life.port.hear
        life.port.hear = lambda word, ms, voice=None, g=None: orig_hear(word, ms, None if voice is None else voice * gain[0], g)
    for f in vals + vals[-2::-1]:
        if o.get("what") == "gain":
            gain[0] = f
        else:
            proj.weight.copy_(w0 * f)
        life._observe(300.0)
        life._observe(200.0, life.vocab.index("кошка"))
        loud_n, mot, e4, p4, lv, nwin, nsaid = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
        for _ in range(int(live / 100)):
            r = life._observe(100.0)
            loud = mouth.loudness()
            said = [w for w in ids if float(loud[w]) > 0]
            loud_n += len(said)
            mot += float(torch.stack([r[mouth.tiles[w]].mean() for w in ids]).mean())
            if said:
                e4 += float(torch.stack([r[l4[w]].mean() for w in said]).mean())
                p4 += float(torch.stack([r[pv[w]].mean() for w in said]).mean())
                lv += float(torch.stack([loud[w] for w in said]).mean())
                nsaid += 1
            nwin += 1
        m = max(1, nsaid)
        print(f"{f:5.1f} | {loud_n / nwin:4.2f} | {mot / nwin:5.2f} | {e4 / m:5.2f} / {p4 / m:5.2f} | {lv / m:.2f}",
              flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
