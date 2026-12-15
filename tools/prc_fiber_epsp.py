"""
PRC Samarth 2017: что делает один спайк одного входного волокна (сегмента кабеля коры авторов) — ВПСП на сомах RS
его мишеней и доля RS со спайком. Нужно для стыка с мозгом: в зоне волокно = одна клетка коры мозга, и сравнение с
одноаксонным ВПСП из данных говорит, сколько аксонов несёт одно волокно авторов.

Сеть сначала стоит 900 мс без входа (переход от v_init −75 мВ), затем спайк волокна f, запись 150 мс.

    .venv/bin/python tools/prc_fiber_epsp.py [fibers=25,84,142] [fp32=0] [axons=1] [fire=all|one]

axons — аксонов в волокне (PRCNet axons, копии синапсов); fire=all — залп всех аксонов волокна (как стимуляция
авторов: при любом axons ответ должен совпасть с axons=1), fire=one — один аксон (ВПСП одной клетки коры мозга).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.prc_samarth import DT, F64, NCELL, PRCNet  # noqa: E402


def main(o: dict) -> None:
    dtype = torch.float32 if o.get("fp32") == "1" else F64
    fibers = [int(f) for f in o.get("fibers", "25,84,142").split(",")]
    A = int(o.get("axons", 1))
    for f in fibers:
        m = PRCNet("cuda", dtype, axons=A)
        sub = torch.compile(m.substep, dynamic=False)
        quiet = torch.zeros(m.n_in, dtype=torch.bool, device="cuda")
        for _ in range(round(900 / DT)):
            sub(quiet)
        v0 = m.v_r[:, 0].clone()
        vmax = v0.clone()
        fired = torch.zeros(m.nR, dtype=torch.bool, device="cuda")
        one = quiet.clone()
        if o.get("fire", "all") == "all":
            one[f * A:(f + 1) * A] = True
        else:
            one[f * A] = True
        for j in range(round(150 / DT)):
            spk = sub(one if j == 0 else quiet)
            vmax = torch.maximum(vmax, m.v_r[:, 0])
            fired |= spk[torch.as_tensor(m.rs, device="cuda")]
        net = m.net
        sel = net["aff_src"] == NCELL + f   # номера волокон авторов — после клеток
        tg = np.unique(net["aff_tgt"][sel])
        tg_rs = [m.loc[g] for g in tg if net["types"][g] == 1]
        d = (vmax - v0).cpu().numpy()
        e = d[tg_rs]
        print(f"axons {A}, {o.get('fire', 'all')}: волокно {f}: синапсов {sel.sum()}, RS-мишеней {len(tg_rs)}, вес {net['aff_w'][sel].mean():.2f}; "
              f"ВПСП RS: медиана {np.median(e):.2f} мВ, среднее {e.mean():.2f}, макс {e.max():.2f}; "
              f"RS со спайком {int(fired.sum())}; v покоя {float(v0.mean()):.2f} мВ", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
