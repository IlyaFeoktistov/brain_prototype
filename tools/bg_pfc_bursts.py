"""
Залпы зоны bg_pfc (brain/bg_pfc.py): откуда потери спайков сверх SPIKE_CAPACITY (64 за подшаг 0.1 мс).
Мозг из кэша tools/bg_pfc_rest.py; на время замера ёмкость поднята (cap=), чтобы залпы не обрезались.
Пишет число спайков сети за каждый подшаг, состав подшагов сверх 64 по типам клеток и картинку
(ряд залпов + частота пула коры по 1 мс) — /tmp/bg_pfc_bursts.png.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_pfc_bursts.py cache=runs/bgpfc_kdata_s1.pt [t=2000] [cap=4096]
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import brain.bg_pfc as bgz
import word_port
from brain.body import Words
from plots import COLORS, INK, MUTED

LIMIT = 64          # ёмкость зоны по умолчанию (bgz.SPIKE_CAPACITY) — порог «потеря»


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    bgz.SPIKE_CAPACITY = int(o.get("cap", 4096))
    mind, b = word_port.build({"seed": seed, "size": "small"})
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    b.load_state_dict(torch.load(o["cache"], map_location=b.device, weights_only=False))
    b.plasticity = False
    z = b.circuits["bg_pfc"]
    n = z.net
    T = float(o.get("t", 2000))
    nsub_total = int(round(T / 0.1)) + 16
    series = torch.zeros(nsub_total, device=b.device)
    ptr = torch.zeros(1, dtype=torch.long, device=b.device)
    in_big = torch.zeros(n.N, device=b.device)          # спайки клеток в подшагах сверх LIMIT
    cort_series = torch.zeros(nsub_total, device=b.device)   # спайки пула коры на входе (подшаг j = 0)
    cells = torch.cat([s.reshape(-1) for s in z.cortex_src]).unique()

    orig_deliver = bgz.LindahlZone._deliver_net
    orig_counts = bgz.LindahlZone.cortex_counts
    last_cort = torch.zeros(1, device=b.device)

    def deliver(self, spk, t_spk, k):
        tot = spk[0].sum().float()
        i = ptr.clamp(max=nsub_total - 1)
        series.index_copy_(0, i, tot.view(1))
        cort_series.index_copy_(0, i, last_cort)
        last_cort.zero_()
        in_big.add_(spk[0].float() * (tot > LIMIT).float())
        ptr.add_(1)
        orig_deliver(self, spk, t_spk, k)

    def counts(self, brain_spikes):
        if brain_spikes is not None:
            last_cort.copy_(brain_spikes.index_select(0, cells).float().sum().view(1))
        return orig_counts(self, brain_spikes)

    bgz.LindahlZone._deliver_net = deliver
    bgz.LindahlZone.cortex_counts = counts
    b.observe(300.0, port.hear(None, 300.0))            # прогрев после загрузки (граф с новой ёмкостью)
    series.zero_(); cort_series.zero_(); in_big.zero_(); ptr.zero_()
    r = b.observe(T, port.hear(None, T))
    torch.cuda.synchronize()
    m = int(min(int(ptr), nsub_total))
    s = series[:m].cpu().numpy()
    c = cort_series[:m].cpu().numpy()
    big = s > LIMIT
    print(f"подшагов {m}; среднее спайков сети за подшаг {s.mean():.2f}; максимум {s.max():.0f}")
    print(f"подшагов сверх {LIMIT}: {int(big.sum())}; потеряно бы {int((s[big] - LIMIT).sum())}")
    print("распределение: " + ", ".join(f">{q}: {int((s > q).sum())}" for q in (8, 16, 32, 64, 128, 256, 512)))
    tot_big = float(in_big.sum())
    if tot_big:
        print("состав подшагов сверх порога:")
        for p in n.pops:
            a, zz = n.off[p]
            x = in_big[a:zz]
            print(f"  {p}: {float(x.sum()) / tot_big * 100:5.1f}% спайков; клеток участвовало {int((x > 0).sum())} из {zz - a}")
    # Связь с корой: пул коры в подшаге j = 0 и залпы в следующие 5 мс
    sub = int(round(b.cfg.dt_ms / 0.1))
    cs = c[::sub][: m // sub]
    ss = s[: (m // sub) * sub].reshape(-1, sub).max(1)
    ahead = np.array([ss[i:i + 10].max() for i in range(len(ss) - 10)])
    if len(ahead) > 2:
        print(f"корреляция пул коры (шаг мозга) ↔ максимум залпа зоны в следующие 5 мс: {np.corrcoef(cs[:len(ahead)], ahead)[0, 1]:.2f}")
    print(f"пул коры: {float(r[cells].mean()):.2f} Гц, спайков пула за шаг мозга: среднее {cs.mean():.1f}, максимум {cs.max():.0f}")

    # Картинка: ряд максимума за 1 мс и вход пула коры за 1 мс
    per_ms = int(round(1.0 / 0.1))
    k = m // per_ms
    smax = s[: k * per_ms].reshape(k, per_ms).max(1)
    csum = c[: k * per_ms].reshape(k, per_ms).sum(1)
    t = np.arange(k)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(t, smax, color=COLORS[0], lw=0.6)
    ax[0].axhline(LIMIT, color=COLORS[7], ls="--", lw=0.8)
    ax[0].text(t[-1], LIMIT, " ёмкость 64", color=COLORS[7], va="bottom", ha="right", fontsize=8)
    ax[0].set_ylabel("спайков сети BG\nза подшаг (макс. за 1 мс)", color=INK)
    ax[1].plot(t, csum, color=COLORS[1], lw=0.6)
    ax[1].set_ylabel("спайков пула коры\nза 1 мс", color=INK)
    ax[1].set_xlabel("мс", color=MUTED)
    fig.suptitle("bg_pfc: залпы сети и вход коры", color=INK)
    fig.tight_layout()
    out = o.get("png", "/tmp/bg_pfc_bursts.png")
    fig.savefig(out, dpi=110)
    print(f"картинка: {out}")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
