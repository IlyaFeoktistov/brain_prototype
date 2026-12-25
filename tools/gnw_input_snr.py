"""
Какой сигнал ассоциативной коры отделяет слово от шума покоя (вход рабочего пространства, brain/klatzmann_zone.py):
средняя L2/3 E, клетки плиток слов L2/3, самая активная плитка; окна 5 мс; отношение (пик на слово − покой) / разброс
покоя и доля окон покоя выше половины пика слова (кандидаты в ложные тревоги).

    PYTHONPATH=tools:. .venv/bin/python tools/gnw_input_snr.py [brain=runs/learned_s1_ecker5.pt] [rest=4000] [words=8]
"""

from __future__ import annotations

import sys

import torch

from brain.lkd_memory import word_tiles
from brain.mind import Mind
from bg_pfc_learn import Words


def main(o: dict) -> None:
    mind = Mind.load(o.get("brain", "runs/learned_s1_ecker5.pt"))
    mind.cfg.autosave = False
    b = mind.brain
    port = Words.of(b)
    b.plasticity = False
    a23 = b.areas["association"].layers["L23"]["E"]
    allc = torch.arange(a23.start, a23.start + a23.size, device=b.device)
    tiles = [t.to(b.device) for t in word_tiles(b, "L23")]
    tc = torch.cat(tiles)
    BIN = 5.0

    def sig(r):
        return torch.stack([r[allc].mean(), r[tc].mean(), torch.stack([r[t].mean() for t in tiles]).max()]).cpu()

    names = ["средняя L2/3", "плитки L2/3", "макс. плитка"]
    with b.frozen():
        b.observe(2000.0, port.hear(None, 2000.0))
        rest = torch.stack([sig(b.observe(BIN, port.hear(None, BIN))) for _ in range(int(float(o.get("rest", 4000)) / BIN))])
        peaks = []
        for w in range(int(o.get("words", 8))):
            b.observe(500.0, port.hear(None, 500.0))
            seq = torch.stack([sig(b.observe(BIN, port.hear(w % len(tiles), BIN))) for _ in range(int(300 / BIN))])
            peaks.append(seq.max(0).values)
        peaks = torch.stack(peaks)
    mu, sd = rest.mean(0), rest.std(0)
    print(f"плиток {len(tiles)}, клеток в плитках {len(tc)} из {len(allc)}")
    for i, n in enumerate(names):
        pk = peaks[:, i]
        fa = float((rest[:, i] > mu[i] + 0.5 * (pk.median() - mu[i])).float().mean())
        print(f"{n:14s}: покой {float(mu[i]):6.2f} ± {float(sd[i]):5.2f} Гц, пик слова медиана {float(pk.median()):6.2f} "
              f"(мин {float(pk.min()):6.2f}); (пик − покой)/разброс {float((pk.median() - mu[i]) / sd[i]):5.1f}; "
              f"окон покоя выше половины пика {fa:.4f}")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
