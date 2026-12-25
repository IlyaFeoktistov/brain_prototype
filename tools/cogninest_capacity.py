"""
Ёмкость языковой коры (brain/cogninest_net.py, проводка по правилам авторов): сколько слов кора «называет».
Учёба — протокол авторов (tools/cogninest_bench.train). Проверка (учёба выкл.): на каждое слово 5 мс тишины, рисунок
2 мс (как test_aud), 30 мс после — спайки клеток рисунков артикуляции M1_i в окне 4–25 мс. Слово названо, если его
рисунок артикуляции стрелял больше всех прочих (и хоть раз). Два вида вопроса:
  звук → артикуляция (A1 → M1_i: повторить услышанное),
  значение → артикуляция (V1 у слов-предметов, M1_L у слов-действий → M1_i: назвать показанное).

    PYTHONPATH=. .venv/bin/python tools/cogninest_capacity.py side=25 words=12 reps=100 [tests=3] [seed=12]
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, "tools")
from brain.cogninest_net import AREAS, CogniNet  # noqa: E402
from cogninest_bench import run_ms, train  # noqa: E402


def probe(net: CogniNet, area: str, cells, arti: torch.Tensor) -> torch.Tensor:
    """Спайки по рисункам артикуляции всех слов в окне 4–25 мс."""

    net.stim_off()
    rec, t0 = [], [0]
    run_ms(net, 5.0, rec, t0)
    net.stim(area, cells)
    run_ms(net, 2.0, rec, t0)
    net.stim_off()
    run_ms(net, 30.0, rec, t0)
    c = 0.0
    while any(net.glob_v(a) > 0.75 for a in ("AB", "PM_i")) and c < 200.0:
        run_ms(net, 0.5)
        c += 0.5
    m1i = AREAS.index("M1_i") * net.na
    hit = torch.zeros(net.na, device=net.dev)
    for t, n in rec:
        if 4 < t < 25:
            k = n[(n >= m1i) & (n < m1i + net.na)] - m1i
            hit.index_add_(0, k, torch.ones(len(k), device=net.dev))
    return hit[arti].sum(1)


def assemblies(net: CogniNet, words: int, log=print) -> None:
    """Ансамбль слова — клетки, стрелявшие в окне 4–25 мс в ≥2 из 3 повторов звука; по зонам: средний размер и
    среднее перекрытие пар слов (Жаккар). Слияние — большие ансамбли с перекрытием ~1; молчание — размер ~0."""

    aud = net.patterns["auditory"]
    sets = []
    for w in range(words):
        cnt = torch.zeros(net.n, device=net.dev)
        for _ in range(3):
            net.stim_off()
            rec, t0 = [], [0]
            run_ms(net, 5.0, rec, t0)
            net.stim("A1", aud[w])
            run_ms(net, 2.0, rec, t0)
            net.stim_off()
            run_ms(net, 30.0, rec, t0)
            c = 0.0
            while any(net.glob_v(a) > 0.75 for a in ("AB", "PM_i")) and c < 200.0:
                run_ms(net, 0.5)
                c += 0.5
            fired = torch.zeros(net.n, dtype=torch.bool, device=net.dev)
            for t, n in rec:
                if 4 < t < 25:
                    fired[n] = True
            cnt += fired.float()
        sets.append(cnt >= 2)
    S = torch.stack(sets).float()                      # слова × клетки
    for i, a in enumerate(AREAS):
        x = S[:, i * net.na:(i + 1) * net.na]
        size = x.sum(1)
        inter = x @ x.T
        union = size[:, None] + size[None, :] - inter
        j = (inter / union.clamp(min=1))[~torch.eye(words, dtype=torch.bool, device=net.dev)]
        log(f"    {a:5s} ансамбль {float(size.mean()):6.1f} кл. (от {float(size.min()):.0f} до {float(size.max()):.0f}), "
            f"перекрытие пар {float(j.mean()):.2f}")


def main(o: dict) -> None:
    side, words, reps = int(o.get("side", 25)), int(o.get("words", 12)), int(o.get("reps", 100))
    tests = int(o.get("tests", 3))
    tic = time.time()
    net = CogniNet(None, seed=int(o.get("seed", 12)), side=side, n_words=words,
                    overlap=o.get("overlap") == "1", scale_density=o.get("dense") == "1",
                    glob_abs=o.get("gabs") == "1")
    print(f"лист {side}×{side}, слов {words}, E→E {len(net.ee_pre)}, учёба {reps} на слово", flush=True)
    done = 0
    for chunk in [int(x) for x in o.get("checks", str(reps)).split(",")]:
        train(net, chunk - done, log=lambda m: None)
        done = chunk
        net.learn = False
        pt, arti = net.patterns, net.patterns["articulatory"]
        res = {}
        for kind in ("звук", "значение"):
            ok, silent = 0, 0
            for _ in range(tests):
                for w in range(words):
                    if kind == "звук":
                        area, cells = "A1", pt["auditory"][w]
                    else:
                        area, cells = ("V1", pt["visual"][w]) if w < words / 2 else ("M1_L", pt["motor"][w])
                    s = probe(net, area, cells, arti)
                    silent += float(s.max()) == 0.0
                    ok += int(s.argmax()) == w and float(s.max()) > 0
            res[kind] = (ok, silent)
        if o.get("ca") == "1":
            assemblies(net, words)
        n = tests * words
        print(f"  после {done} на слово ({time.time() - tic:.0f} с): называет по звуку {res['звук'][0]}/{n} "
              f"(молчит {res['звук'][1]}), по значению {res['значение'][0]}/{n} (молчит {res['значение'][1]})",
              flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
