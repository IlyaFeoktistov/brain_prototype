"""
Разбор прогона tools/word_brain_life.py: по циклам проверки — код слова каждой зоны и связь пар.

  - клетки слова — по проверке первого цикла (ответ выше покоя ×3 + 1 Гц хотя бы в половине предъявлений; покой —
    средняя частота зоны в первом покое), частота «свой / чужой» — на проверке каждого цикла (в первом — та же
    выборка, поэтому завышено; смотреть с цикла 2);
  - пара (A, B): на подсказку A — частота клеток «только B» (B без A) против их же ответа на посторонние слова; учёные пары против
    контрольной (PAIRS[2]).

    PYTHONPATH=tools:. .venv/bin/python tools/word_brain_life_report.py runs/life_s1.pt
"""

from __future__ import annotations

import sys

import torch


def main(path: str) -> None:
    d = torch.load(path, weights_only=False)
    trials, pairs = d["trials"], d["pairs"]
    tests = {}
    for tr in trials:
        if tr["phase"].startswith("проверка"):
            tests.setdefault(int(tr["phase"].split()[1]), []).append(tr)
    if not tests:
        print("проверок нет")
        return
    zones = list(trials[0]["resp"])
    first = tests[min(tests)]
    print(f"циклов проверки {len(tests)}; предъявлений {len(trials)}; мозга {float(d['t_ms'][-1]) / 1000:.0f} с")
    lost = sum(x["lost"] for x in d["log"])
    print(f"потеряно событий всего {lost:.0f}")
    for z in zones:
        R0 = {w: torch.stack([tr["resp"][z].float() for tr in first if tr["words"] == (w,)]) for w in range(6)}
        allr = torch.cat(list(R0.values()))
        base = allr.median(0).values      # «покой» клетки — медиана по всем словам (ответ на чужие)
        pick = {w: ((R0[w] > 3 * base + 1.0).float().mean(0) >= 0.5) for w in range(6)}
        sizes = [int(p.sum()) for p in pick.values()]
        line = []
        for c, ts in sorted(tests.items()):
            R = {w: torch.stack([tr["resp"][z].float() for tr in ts if tr["words"] == (w,)]) for w in range(6)}
            own, oth = [], []
            for w in range(6):
                if pick[w].any():
                    own.append(float(R[w][:, pick[w]].mean()))
                    oth.append(float(torch.cat([R[v][:, pick[w]] for v in range(6) if v != w]).mean()))
            mean = float(torch.cat(list(R.values())).mean())
            line.append(f"ц{c} {sum(own) / max(1, len(own)):.2f}/{sum(oth) / max(1, len(oth)):.2f} (зона {mean:.2f})"
                        if own else f"ц{c} —")
        print(f"{z:15s} клеток слова {sizes}; свой/чужой: " + "; ".join(line))
        prs = []
        for a, bb in pairs:
            only_b = pick[bb] & ~pick[a]
            if not only_b.any():
                prs.append(f"{a}→{bb}: нет клеток")
                continue
            vals = []
            for c, ts in sorted(tests.items()):
                Ra = torch.stack([tr["resp"][z].float() for tr in ts if tr["words"] == (a,)])
                Rx = torch.stack([tr["resp"][z].float() for tr in ts if tr["words"][0] not in (a, bb)])
                vals.append(f"{float(Ra[:, only_b].mean()):.2f}/{float(Rx[:, only_b].mean()):.2f}")
            tag = "контроль" if (a, bb) == tuple(pairs[-1]) else "учили"
            prs.append(f"{a}→{bb} ({tag}, {int(only_b.sum())} кл.) " + " ".join(vals))
        print(f"{'':15s} пары, клетки только-B: на подсказку A / на посторонние слова, по циклам: " + "; ".join(prs))


if __name__ == "__main__":
    main(sys.argv[1])
