"""
Рабочее пространство Joglekar зоной мозга (cfg.joglekar_workspace): покой зон сети против авторов (E 1.4 / I 6 Гц),
ассоциативная кора и скорость шага; затем слово-подобный толчок ассоциативной (ток в L2/3 E 150 мс) — доходит ли до STP
и лобных зон.

    PYTHONPATH=tools:. .venv/bin/python tools/workspace_check.py brain=runs/learned_s1_ecker5.pt [rest=2000] [mv=0]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.joglekar_net import AREAS, NE, NI, N_AREA
from brain.joglekar_zone import configure
from brain.mind import Mind
from bg_pfc_learn import Words

SHOW = ["V1", "2", "STPc", "STPi", "STPr", "TEpd", "7A", "8l", "46d", "9/46d", "8B", "F7", "24c"]


def main(o: dict) -> None:
    t0 = time.time()
    mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ecker5.pt"), configure)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    W = b.areas["workspace"]
    zone = b.circuits["workspace"]
    a23 = b.areas["association"].layers["L23"]["E"]
    zone.in_gain.fill_(float(o.get("in_gain", 1.0)))
    zone.out_gain.fill_(float(o.get("out_gain", 1.0)))
    print(f"собран: клеток {b.n}, зона {W.E.size}+{W.I.size} [{time.time() - t0:.0f} с]", flush=True)

    def win(ms: float, step: float = 50.0):
        rows = []
        for _ in range(int(ms / step)):
            r = b.observe(step, port.hear(None, step))
            e = r[W.E.start:W.E.stop].view(N_AREA, NE).mean(1)
            i = r[W.I.start:W.I.stop].view(N_AREA, NI).mean(1)
            rows.append((e.cpu(), i.cpu(), float(r[a23.start:a23.start + a23.size].mean())))
        return rows

    def show(title, rows):
        e = torch.stack([x[0] for x in rows]).mean(0)
        i = torch.stack([x[1] for x in rows]).mean(0)
        a = sum(x[2] for x in rows) / len(rows)
        print(f"{title}: E зон {float(e.mean()):.2f} (мин {float(e.min()):.2f}, макс {float(e.max()):.2f} — "
              f"{AREAS[int(e.argmax())]}), I {float(i.mean()):.2f} Гц; L2/3 ассоциативной {a:.2f} Гц", flush=True)
        print("   " + " ".join(f"{n}:{float(e[AREAS.index(n)]):.1f}" for n in SHOW), flush=True)

    with b.frozen():
        win(500.0)
        t1 = time.time()
        rest = win(float(o.get("rest", 2000)))
        sec = (time.time() - t1) / (float(o.get("rest", 2000)) / 1000)
        show("покой", rest)
        print(f"скорость: {sec:.1f} с на 1 с мозга; потеряно/опоздало у зоны {int(zone.dropped)}", flush=True)
        mv = float(o.get("mv", 0))
        if mv:
            cells = slice(a23.start, a23.start + a23.size)
            for k in range(int(o.get("trials", 3))):
                b.bias[cells] += mv
                on = win(150.0, 10.0)
                b.bias[cells] -= mv
                off = win(600.0, 10.0)
                print(f"проба {k}: толчок L2/3 ассоциативной {mv:g} мВ × 150 мс", flush=True)
                for t, row in enumerate(on + off):
                    if t % 5 == 4:
                        e = row[0]
                        print(f"  {(t + 1) * 10:4d} мс  L2/3 {row[2]:6.1f}  " +
                              " ".join(f"{n}:{float(e[AREAS.index(n)]):.0f}" for n in SHOW), flush=True)
                win(1000.0)
        print(f"потеряно/опоздало у зоны {int(zone.dropped)} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
