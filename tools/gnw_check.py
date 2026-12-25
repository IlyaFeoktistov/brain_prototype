"""
Рабочее пространство Klatzmann зоной мозга (cfg.klatzmann_workspace, brain/klatzmann_zone.py): покой (частоты зон,
самовозгорание), затем толчок L2/3 E ассоциативной коры mv мВ × on мс по лестнице — доля проб, где 9/46d к 350 мс
выше 20 Гц (попадание, как в Figure 2 авторов), и гашение снятием бдительности в конце пробы.

    PYTHONPATH=tools:. .venv/bin/python tools/gnw_check.py [brain=runs/learned_s1_ecker5.pt] [ladder=2,4,8]
        [on=50] [trials=10] [w_in=3000] [out_gain=1] [rest=3000]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.klatzmann_zone import VIG_OFF_MS, VIG_OFF_PA, configure
from brain.mind import Mind
from bg_pfc_learn import Words

SHOW = ["V1", "STPc", "STPi", "STPr", "TEpd", "LIP", "7a", "8l", "46d", "9/46d", "8B", "24c"]


def main(o: dict) -> None:
    t0 = time.time()
    mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ecker5.pt"), configure)
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    z = b.circuits["gnw"]
    areas = z.net.areas
    pfc = areas.index("9/46d")
    z.w_in.fill_(float(o.get("w_in", z.w_in)))
    z.out_gain.fill_(float(o.get("out_gain", 1)))
    a23 = b.areas["association"].layers["L23"]["E"]
    cells = slice(a23.start, a23.start + a23.size)

    def obs(ms):
        return b.observe(ms, port.hear(None, ms))

    def assoc(r):
        return float(r[cells].mean())

    def row():
        r = z.rates().cpu()
        return " ".join(f"{a}:{float(r[areas.index(a)]):.1f}" for a in SHOW)

    with b.frozen():
        obs(3000.0)                                      # прогрев: привыкание входа к покою этого мозга
        z.vigil.fill_(-VIG_OFF_PA); obs(VIG_OFF_MS); z.vigil.fill_(0.0)
        t1 = time.time()
        rest = float(o.get("rest", 3000))
        lit = 0
        for k in range(int(rest / 500)):
            r = obs(500.0)
            lit += float(z.rates()[pfc]) > 20
            print(f"покой {k * 500 + 500:5.0f} мс: L2/3 {assoc(r):.2f} Гц | {row()}", flush=True)
        print(f"скорость {(time.time() - t1) / rest * 1000:.1f} с на 1 с мозга; самовозгорание: {lit} окон", flush=True)
        if lit:
            z.vigil.fill_(-VIG_OFF_PA); obs(VIG_OFF_MS); z.vigil.fill_(0.0); obs(500.0)
        # Слово: средняя L2/3 ассоциативной и ток в STP (по s_in) — привязка силы входа.
        for w in range(int(o.get("words", 3))):
            base = assoc(obs(300.0))
            ss, rs = [], []
            for _ in range(12):
                r = b.observe(25.0, port.hear(w, 25.0))
                rs.append(assoc(r)); ss.append(float((z.s_in - z.s_rest) * z.w_in))
            print(f"слово {w}: L2/3 покой {base:.2f} → слово {max(rs):.2f} Гц (среднее за 300 мс {sum(rs) / len(rs):.2f}); "
                  f"ток в STP сейчас макс {max(ss):.0f} пА; 9/46d {float(z.rates()[pfc]):.1f} Гц | {row()}", flush=True)
            z.vigil.fill_(-VIG_OFF_PA); obs(VIG_OFF_MS); z.vigil.fill_(0.0); obs(700.0)
        on = float(o.get("on", 50))
        for mv in [float(x) for x in o.get("ladder", "2,4,8").split(",")]:
            hits, peaks = 0, []
            for k in range(int(o.get("trials", 10))):
                b.bias[cells] += mv
                r = obs(on)
                b.bias[cells] -= mv
                a_on = assoc(r)
                peak = 0.0
                for _ in range(int((350 - on) / 25)):
                    obs(25.0)
                    peak = max(peak, float(z.rates()[areas.index("STPi")]))
                hit = float(z.rates()[pfc]) > 20
                hits += hit
                peaks.append(peak)
                if k == 0:
                    print(f"  {mv:g} мВ проба 0: L2/3 во время толчка {a_on:.1f} Гц; на 350 мс {row()}", flush=True)
                z.vigil.fill_(-VIG_OFF_PA); obs(VIG_OFF_MS); z.vigil.fill_(0.0)
                obs(600.0)
            print(f"толчок {mv:g} мВ × {on:g} мс: попаданий {hits}/{len(peaks)}; пик STPi {sum(peaks) / len(peaks):.1f} Гц; "
                  f"9/46d после гашения {float(z.rates()[pfc]):.2f} [{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
