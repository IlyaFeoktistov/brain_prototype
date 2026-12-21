"""
Воспроизведение выученных последовательностей по подсказке (режим авторов, Bouhadjar et al. 2022, Fig. 11):
загружается сеть стенда tools/shtm_bench.py (runs/shtm_s{seed}.pt), подаётся только первый элемент каждой
последовательности (через ΔT_cue 80 мс); печатаются времена первого спайка подгрупп после подсказки — порядок.

    PYTHONPATH=. .venv/bin/python tools/shtm_replay.py [seed=1]
"""

from __future__ import annotations

import sys

import torch

from brain.shtm import SpikingTM

SEQS = [["A", "D", "B", "E"], ["F", "D", "B", "C"]]
VOCAB = ["A", "B", "C", "D", "E", "F"]


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    net = SpikingTM(seed=seed)
    net.load(torch.load(f"runs/shtm_s{seed}.pt"))
    net.replay_mode()
    dt, nE = net.dt, net.nE
    for seq in SEQS:
        net.reset()
        net.plastic = False
        ext = torch.zeros(net.M)
        ext[VOCAB.index(seq[0])] = 1.0
        first: dict[str, float] = {}
        counts: dict[str, int] = {}
        for k in range(round(80.0 / dt)):
            spk, _ = net.step(ext if k == 1 else None)
            if bool(spk.any()):
                per = spk.view(net.M, nE).sum(1)
                for m in per.nonzero(as_tuple=True)[0].tolist():
                    ch = VOCAB[m]
                    first.setdefault(ch, k * dt)
                    counts[ch] = counts.get(ch, 0) + int(per[m])
        order = sorted(first, key=first.get)
        print(f"подсказка {seq[0]}: " + " → ".join(f"{c} {first[c]:.1f} мс ({counts[c]} сп.)" for c in order)
              + f"   выучено {'-'.join(seq)}: {'да' if order[:len(seq)] == seq else 'нет'}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
