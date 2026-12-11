"""
Сверка переноса x_tar блока Diehl & Cook (CHAT_PLAN шаг 5 (в), цикл 29). У авторов x_tar 0.4 лежит между следом
неактивного входа (пиксель 0 Гц — след 0) и активного (43.6 Гц — 0.87): при спайке поста неактивные входы
ослабевают, активные растут. У нас «неактивные» клетки L2/3 не молчат (покой ~2.7 Гц, след ~0.054 при τ 20 мс).

Замер: след входов клетки EC в момент её спайка (последний шаг каждого куска 5 мс), по меткам входа: клетки
предъявленного слова, клетки чужих слов, прочие клетки L2/3; на слове и в тишине. Учёба выключена (dc_ltp 0),
следы идут (dc_on).

    PYTHONPATH=tools:. .venv/bin/python tools/ec_xtar.py [load=runs/ecdc_s1.pt] [words=6] [reps=3]
"""

from __future__ import annotations

import sys

import torch

import ec_dc
import profile_ecdc
import word_port


def main(o: dict) -> None:
    b, port = profile_ecdc.build(o)
    nw, reps = int(o.get("words", 6)), int(o.get("reps", 3))
    p = b.dc[0]
    lab = ec_dc.word_cells(b, port, nw)
    L = lab[p.pre.long()]                                     # [клетки EC, входы]: метка слова входа
    b.cfg.dc_ltp = 0.0
    post = slice(p.post.start, p.post.stop)
    on, off = word_port.ON_MS, word_port.OFF_MS
    acc = {k: [0.0, 0] for k in ("слово: своё", "слово: чужие слова", "слово: прочие", "тишина: все", "тишина: слов")}

    def sample(w: int | None, ms: float) -> None:
        for _ in range(int(ms // 5)):
            b.dc_on = True
            b.observe(5.0, port.hear(w, 5.0))
            fired = (b.spikes[post] > 0).nonzero().squeeze(1)
            if fired.numel() == 0:
                continue
            tr = b.dc_pre[p.pre[fired].long()]               # [выстрелившие, входы]
            Lf = L[fired]
            if w is None:
                parts = {"тишина: все": torch.ones_like(Lf, dtype=torch.bool), "тишина: слов": Lf >= 0}
            else:
                parts = {"слово: своё": Lf == w, "слово: чужие слова": (Lf >= 0) & (Lf != w), "слово: прочие": Lf < 0}
            for k, m in parts.items():
                acc[k][0] += float(tr[m].sum())
                acc[k][1] += int(m.sum())
        b.dc_on = False

    for _ in range(reps):
        for w in range(nw):
            b.dc_normalize()
            sample(w, on)
            sample(None, off - on)
    print(f"x_tar сейчас {b.cfg.dc_x_tar}; след входа клетки EC в момент её спайка (среднее, τ {b.cfg.dc_tau_pre_ms} мс):")
    for k, (s, n) in acc.items():
        print(f"  {k:20s} {s / max(n, 1):.4f}  (входов-проб {n})", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
