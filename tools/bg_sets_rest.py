"""
Покой сети BG Lindahl одной (входы авторов — независимые пуассоны) при разном числе каналов (наборов):
перегревает ли SNr сама разбивка на 32 канала-слова или стык с корой (brain/bg_pfc.py, ISSUES 58).

    PYTHONPATH=. .venv/bin/python tools/bg_sets_rest.py [sets=2,32] [all=GI_SN_gaba] [scale=GI:8] [t=1500] [warm=500] [seed=1]
"""

from __future__ import annotations

import json
import sys

import torch

from brain.bg_pfc import DATA, channels
from brain.lindahl_net import DT, Net


def main(o: dict) -> None:
    spec = json.loads(open("data/anatomy/basal_ganglia/bg_pfc.json").read())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    warm, t = float(o.get("warm", 500)), float(o.get("t", 1500))
    for n in [int(x) for x in o.get("sets", "2,32").split(",")]:
        par = channels(json.loads((DATA / spec["par"]).read_text(encoding="utf-8")), n)
        par["simu"]["sim_time"] = warm + t + 10
        for kv in [x for x in o.get("scale", "").split(",") if x]:
            pop, f = kv.split(":")
            par["node"][pop]["n"] = round(int(par["node"][pop]["n"]) * float(f))   # проверка: больше клеток
        for c in [x for x in o.get("all", "").split(",") if x]:
            par["conn"][c]["rule"] = "all-all"      # проверка: эта связь без наборов
        net = Net(par, int(o.get("seed", 1)), dev, int(spec.get("nsub", 10)), B=1, compile_=True, fp32=True)
        cnt = torch.zeros(net.N, device=dev)
        for k in range(int((warm + t) / DT)):
            s = net.step()
            if k * DT >= warm:
                cnt += s[0].float()
        hz = cnt / (t * 1e-3)
        print(f"== каналов {n}")
        for p in net.pops:
            a, z = net.off[p]
            print(f"  {p}: {hz[a:z].mean():6.2f} Гц (медиана {hz[a:z].median():6.2f})")
        a, z = net.off["SN"]
        idx = torch.arange(z - a)
        per = [float(hz[a:z][idx % n == k].mean()) for k in range(n)]
        a1, z1 = net.off["M1"]
        idm = torch.arange(z1 - a1)
        m1 = [float(hz[a1:z1][idm % n == k].mean()) for k in range(n)]
        per_t, m1_t = torch.tensor(per), torch.tensor(m1)
        print(f"  SNr по каналам: мин {per_t.min():.1f}, медиана {per_t.median():.1f}, макс {per_t.max():.1f}; "
              f"M1 по каналам {m1_t.min():.2f}–{m1_t.max():.2f}; корр. {torch.corrcoef(torch.stack([per_t, m1_t]))[0, 1]:.2f}",
              flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
