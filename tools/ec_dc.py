"""
Шаг 5 (в), цикл 25: соревновательное обучение пути смысловая кора → EC — блок Diehl & Cook (engine._dc) со степенным
правилом статьи (cfg.dc_rule "power", контроль авторов — tools/diehl_cook.py rule=power, 82.4% против 82.9%).

Путь association → entorhinal строится целиком (1000 входов, без событий по месту — у них нет выученных весов) и
учится только блоком (пластичность мозга выключена, b.dc_on), сумма входов клетки EC — к исходной перед каждым словом
(engine.dc_normalize, у авторов — перед каждым образом); адаптивный порог θ клеток EC (+0.05 мВ на спайк, τ 10⁷ мс).
x_tar — та же доля следа активного входа, что у авторов: у них активный пиксель 43.6 Гц, след 0.87, x_tar 0.4 (0.46
следа); у нас клетки слова в L2/3 на своём слове 4.56 Гц (цикл 21), след 0.091 → x_tar 0.042.

Мозг собирается и развивается как кэш сборки (tools/hippo_rest_adapt.py: разгон 2.5 с, 30 окон по 1 с с гомеостазом).
До и после учёбы: (1) свой / чужой на отложенных предъявлениях (ca3_words.run, слова 0..words−1); (2) избирательность
весов пути — у каждой клетки EC сумма весов от клеток каждого слова L2/3 (клетки слова — по ответу), доля лучшего
слова и корреляция «вес от слова» между словами.

    PYTHONPATH=tools:. .venv/bin/python tools/ec_dc.py [seed=1] [train=120] [words=6] [x_tar=0.042] [rule=power]
        [theta=0.05] [homeo=off|dev] [cache=runs/ecdc_s1.pt | load=runs/ecdc_s1.pt]
"""

from __future__ import annotations

import dataclasses
import sys
import time

import torch

import ca3_words
import word_port
from brain import anatomy
from brain.body import Words
from brain.config import BrainConfig
from brain.mind import Mind

PATH = "association -> entorhinal"


def word_cells(b, port, nw: int, reps: int = 3) -> torch.Tensor:
    """Метка слова у клеток L2/3 E ассоциативной (−1 — не клетка слова); без пластичности."""
    l23 = b.areas["association"].layers["L23"]["E"]
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    rest = b.observe(2000.0, port.hear(None, 2000.0))[l23.slice]
    resp = {w: [] for w in range(nw)}
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            b.observe(off - read, port.hear(None, off - read))
            resp[w].append(r[l23.slice] / read)
    lab = torch.full((b.n,), -1, dtype=torch.long, device=b.device)
    for w in range(nw):
        hit = (torch.stack(resp[w]) > 3 * rest + 1.0).float().mean(0) >= 0.5
        lab[hit.nonzero().squeeze(1) + l23.start] = w
    return lab


def selectivity(p, lab: torch.Tensor, nw: int, tag: str) -> None:
    pre = p.pre.long().clamp(max=len(lab) - 1)
    L = lab[pre]
    W = p.weight.float()
    s = torch.stack([(W * (L == w)).sum(1) for w in range(nw)], 1)        # [клетки EC, слова]
    share = s.max(1).values / s.sum(1).clamp(min=1e-9)
    z = s - s.mean(1, keepdim=True)
    c = torch.corrcoef(z.T)
    off = c[~torch.eye(nw, dtype=torch.bool, device=c.device)]
    q = torch.quantile(share, torch.tensor([0.5, 0.9, 0.99], device=share.device))
    print(f"{tag}: вес от клеток слов — доля лучшего слова 50/90/99% {[round(float(x), 3) for x in q]}; корр. между "
          f"словами {float(off.mean()):+.3f}; вес пути среднее {float(W.mean()):.4f}, макс/среднее "
          f"{float(W.max() / W.mean()):.1f}", flush=True)


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    nw, n_train = int(o.get("words", 6)), int(o.get("train", 120))
    full = anatomy.pathways

    def with_k(c):
        return [dataclasses.replace(p, k=p.k_data) if (p.src == "association" and p.dst == "entorhinal") else p
                for p in full(c)]
    anatomy.pathways = with_k
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = seed, "small", ("words",), True
    cfg.dc_paths = (PATH,)
    cfg.dc_rule = o.get("rule", "power")
    cfg.dc_x_tar = float(o.get("x_tar", 0.042))
    # theta=0 — без θ блока: порог держит гомеостаз мозга (homeo=dev — на учёбе с шагом развития).
    cfg.dc_theta_mv = float(o.get("theta", cfg.dc_theta_mv))
    mind = Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    b.cfg.event_overflow = "warn"
    port = Words.of(b)
    p = next(q for q in b.dc if q.name == PATH)
    print(f"собран за {time.time() - t0:.0f} с; путь {PATH}: {tuple(p.pre.shape)} входов, правило {cfg.dc_rule}, "
          f"x_tar {cfg.dc_x_tar}", flush=True)
    if o.get("load"):
        # Развитый мозг той же сборки (cache= прошлого прогона).
        b.load_state_dict(torch.load(o["load"], map_location=b.device, weights_only=False))
        print(f"развитый мозг из {o['load']} [{time.time() - t0:.0f} с]", flush=True)
    else:
        b.cfg.homeostasis = True
        b.run(2500.0, port.hear(None, 2500.0))
        for _ in range(int(o.get("adapt", 30))):
            b.homeostasis_update(b.observe(1000.0, port.hear(None, 1000.0)))
        b.cfg.homeostasis = False
        print(f"развитие [{time.time() - t0:.0f} с]", flush=True)
        if o.get("cache"):
            torch.save(b.state_dict(), o["cache"])
    b.plasticity = False
    homeo = o.get("homeo", "off")

    lab = word_cells(b, port, nw)
    selectivity(p, lab, nw, "до")
    ca3_words.run(b, port, {"words": nw, "reps": 4})
    on, off = word_port.ON_MS, word_port.OFF_MS
    order = torch.randint(0, nw, (n_train,), generator=torch.Generator().manual_seed(seed)).tolist()
    for i, w in enumerate(order):
        b.dc_normalize()
        b.dc_on = True
        r = b.observe(on, port.hear(w, on)) * on
        r += b.observe(off - on, port.hear(None, off - on)) * (off - on)
        b.dc_on = False
        if homeo == "dev":
            # Гомеостаз мозга с шагом развития (engine.homeostasis_update) по частотам предъявления.
            b.cfg.homeostasis = True
            b.homeostasis_update(r / off)
            b.cfg.homeostasis = False
        if (i + 1) % 30 == 0:
            theta = (b.v_t - b.v_t_base)[b.areas["entorhinal"].E.slice]
            ec = b.areas["entorhinal"].E.slice
            print(f"учёба {i + 1}/{n_train} [{time.time() - t0:.0f} с]; θ EC среднее {float(theta.mean()):.3f}, "
                  f"макс {float(theta.max()):.2f} мВ; EC за последнее слово {float((r / off)[ec].mean()):.2f} Гц, "
                  f"DG {float((r / off)[b.areas['dentate'].E.slice].mean()):.2f}", flush=True)
            selectivity(p, lab, nw, f"  после {i + 1}")
    b.dc_normalize()
    selectivity(p, lab, nw, "после")
    ca3_words.run(b, port, {"words": nw, "reps": 4})
    print(f"всего {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
