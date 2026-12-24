"""
Сверка переноса языковой коры (brain/cogninest_net.py) с данными авторов cogninest.

test — проверка слухом, как test_aud (training_testing/network/testing_network.py): веса сохранения (учёба выкл.),
  на каждое слово 10 повторов: 5 мс тишины, рисунок A1 500 на 2 мс, тишина ≥ 30 мс, пока общая тормозная AB и PM_i
  > 0.75; первое предъявление — дважды. Размер ансамбля (get_ca_size, visualization_testing.py): клетки, стрелявшие
  в окне 4 < t < 25 мс больше чем в thresh повторах; среднее по 12 словам. Эталон net10 — audi_10_presentations.csv.
train — учёба с сохранения авторов (train_action_object.py): слово наугад, рисунки A1+M1_i+(V1 или M1_L; второе —
  19 случайных клеток) 500 на 8 мс, тишина ≥ 30 мс, пока общая тормозная PB и PF_i > 0.70; reps повторов на слово.

    PYTHONPATH=. .venv/bin/python tools/cogninest_bench.py mode=test net=10 [reps=10]
    PYTHONPATH=. .venv/bin/python tools/cogninest_bench.py mode=train from=0 reps=10 [then=test]
"""

from __future__ import annotations

import random
import sys
import time
from collections import Counter

import torch

from brain.cogninest_net import AREAS, CogniNet

REF = "/home/ifeoktistov/.brain/cogninest_ref/net{}.npz"
AUTHORS_NET10 = {  # audi_10_presentations.csv, среднее по 12 словам
    0: "V1:163.6 TO:0.4 AT:4.4 PF_L:3.0 PM_L:0.2 M1_L:168.2 A1:33.8 AB:30.5 PB:30.1 PF_i:17.0 PM_i:11.8 M1_i:162.9",
    1: "V1:22.2 TO:0.0 AT:2.1 PF_L:1.3 PM_L:0.0 M1_L:18.9 A1:19.0 AB:28.2 PB:28.5 PF_i:11.3 PM_i:5.6 M1_i:23.7",
    5: "V1:0.0 TO:0.0 AT:0.7 PF_L:0.3 PM_L:0.0 M1_L:0.0 A1:19.0 AB:25.2 PB:23.9 PF_i:3.7 PM_i:1.8 M1_i:0.0",
    9: "V1:0.0 TO:0.0 AT:0.1 PF_L:0.0 PM_L:0.0 M1_L:0.0 A1:17.4 AB:21.2 PB:18.5 PF_i:0.9 PM_i:0.5 M1_i:0.0",
}


def run_ms(net: CogniNet, ms: float, rec: list | None = None, t0: list | None = None) -> None:
    for _ in range(int(round(ms / net.DT))):
        s = net.step()
        if rec is not None:
            # Время спайка — метка NEST (шаг + 1) × 0.5 мс от начала предъявления, в целых мс (как в CSV).
            t0[0] += 1
            rec.append((int(t0[0] * net.DT), s.nonzero().flatten()))


def test(net: CogniNet, reps: int, log=print) -> dict:
    net.learn = False
    aud = net.patterns["auditory"]
    seen: dict = {}
    for st in range(reps):
        for p in range(len(aud)):
            for _ in range(2 if (st == 0 and p == 0) else 1):
                rec, t0 = [], [0]
                net.stim_off()
                run_ms(net, 5.0, rec, t0)
                net.stim("A1", aud[p])
                run_ms(net, 2.0, rec, t0)
                net.stim_off()
                c = 0.0
                while net.glob_v("AB") > 0.75 or net.glob_v("PM_i") > 0.75 or c < 30.0:
                    run_ms(net, 0.5, rec, t0)
                    c += 0.5
            cells = torch.cat([n for t, n in rec if 4 < t < 25]).unique().tolist() if rec else []
            for k in cells:
                seen.setdefault((p, k // net.na), Counter())[k] += 1
    out = {}
    for th in (0, 1, 5, 9):
        out[th] = " ".join(f"{a}:{sum(sum(1 for v in seen.get((p, i), {}).values() if v > th) for p in range(len(aud))) / len(aud):.1f}"
                           for i, a in enumerate(AREAS))
        log(f"  порог {th}: наш    {out[th]}")
        if th in AUTHORS_NET10:
            log(f"  порог {th}: авторы {AUTHORS_NET10[th]}")
    return out


def train(net: CogniNet, reps: int, log=print) -> None:
    net.learn = True
    pt = net.patterns
    n = len(pt["auditory"])
    count = [0] * n
    rnd = random.Random(12 + net.t)          # при учёбе частями — новый порядок у каждой части
    while any(c < reps for c in count):
        p = rnd.randrange(n)
        if count[p] >= reps:
            continue
        count[p] += 1
        net.stim_off()
        noise = sorted(rnd.sample(range(net.na), net.PATTERN))
        if p + 1 <= n / 2:
            net.stim("V1", pt["visual"][p]); net.stim("M1_L", noise)
        else:
            net.stim("V1", noise); net.stim("M1_L", pt["motor"][p])
        net.stim("A1", pt["auditory"][p]); net.stim("M1_i", pt["articulatory"][p])
        run_ms(net, 8.0)
        net.stim_off()
        c = 0.0
        while net.glob_v("PB") > 0.70 or net.glob_v("PF_i") > 0.70 or c < 30.0:
            run_ms(net, 0.5)
            c += 0.5
        if sum(count) % 24 == 0:
            log(f"  учёба: {sum(count)} предъявлений, вес E→E средний {float(net.ee_w.mean()):.5f}")


def weight_stats(net: CogniNet, ref_path: str, log=print) -> None:
    import numpy as np

    d = np.load(ref_path)
    w = d["w_weight"][d["w_model"] == "abs_synapse"]
    ours = net.ee_w.double().cpu().numpy()
    log(f"  веса E→E: наш среднее {ours.mean():.5f}, у авторов {w.mean():.5f}; "
        f"доля > 0.1: {np.mean(ours > 0.1):.4f} / {np.mean(w > 0.1):.4f}; доля < 1e-4: {np.mean(ours < 1e-4):.4f} / {np.mean(w < 1e-4):.4f}")
    log(f"  корреляция веса со своим у авторов (та же связь): {np.corrcoef(ours, w)[0, 1]:.3f}")


def main(o: dict) -> None:
    tic = time.time()
    if o.get("mode", "test") == "test":
        net = CogniNet(REF.format(o.get("net", "10")))
        test(net, int(o.get("reps", 10)))
    else:
        net = CogniNet(REF.format(o.get("from", "0")))
        train(net, int(o.get("reps", 10)))
        if "cmp" in o:
            weight_stats(net, REF.format(o["cmp"]))
        if o.get("then") == "test":
            test(net, 10)
    print(f"время {time.time() - tic:.0f} с", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
