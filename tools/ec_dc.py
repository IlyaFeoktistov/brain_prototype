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
        [theta=0.05] [homeo=off|dev] [cache=runs/ecdc_s1.pt | load=runs/ecdc_s1.pt] [save=обученный.pt] [before=0]
        [sources=1 — перед мерой после: вход своих клеток EC по источникам] [ec_local=k_ei,ei,k_ie,ie] [ec_sheet=1] [dg_pool=1] [dg_tm=0] [homeo_cell=1]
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


def sources(b, port, nw: int, reps: int = 4) -> None:
    """
    Вход своих клеток EC по источникам (ec_sources.by_source: построенные синапсы, поле, события по месту): клетки
    слова w — ответ на w выше покоя ×3 + 1 Гц в ≥ ½ первой половины предъявлений; прибавка входа к тишине (мВ) и
    частота — на второй половине, на своё слово и на чужие.
    """
    from ec_sources import by_source
    ec = b.areas["entorhinal"]
    on, read, off = word_port.ON_MS, word_port.READ_MS, word_port.OFF_MS
    silent, resp = [], {w: [] for w in range(nw)}
    for _ in range(reps):
        for w in range(nw):
            r = b.observe(on, port.hear(w, on)) * on
            r += b.observe(read - on, port.hear(None, read - on)) * (read - on)
            resp[w].append(r / read)
            b.observe(off - 2 * read + on, port.hear(None, off - 2 * read + on))
            silent.append(b.observe(read - on, port.hear(None, read - on)))
    r0 = torch.stack(silent).mean(0)
    base = by_source(b, ec, r0)
    E = slice(0, ec.E.size)
    h = reps // 2
    rest = r0[ec.E.slice]
    own_src, oth_src, own_hz, oth_hz, n_cells = {}, {}, [], [], []
    for w in range(nw):
        first = torch.stack([x[ec.E.slice] for x in resp[w][:h]])
        pick = (first > 3 * rest + 1.0).float().mean(0) >= 0.5
        if not pick.any():
            continue
        n_cells.append(int(pick.sum()))
        r_own = torch.stack(resp[w][h:]).mean(0)
        r_oth = torch.stack([x for v in range(nw) if v != w for x in resp[v][h:]]).mean(0)
        own_hz.append(float(r_own[ec.E.slice][pick].mean()))
        oth_hz.append(float(r_oth[ec.E.slice][pick].mean()))
        so, sx = by_source(b, ec, r_own), by_source(b, ec, r_oth)
        for k in base:
            own_src.setdefault(k, []).append(float((so[k] - base[k])[E][pick].mean()))
            oth_src.setdefault(k, []).append(float((sx[k] - base[k])[E][pick].mean()))
    print(f"свои клетки EC (по первой половине): {n_cells}; частота на второй половине — своё {sum(own_hz) / len(own_hz):.2f} "
          f"Гц, чужие {sum(oth_hz) / len(oth_hz):.2f}, покой {float(rest.mean()):.2f}", flush=True)
    for k in base:
        a, c = own_src[k], oth_src[k]
        print(f"  {k:28s} прибавка к тишине: своё {sum(a) / len(a):+6.2f} мВ, чужие {sum(c) / len(c):+6.2f} "
              f"(в тишине {float(base[k][E].mean()):6.2f})", flush=True)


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
    if o.get("ec_local"):
        # ec_local=k_ei,ei,k_ie,ie — местный контур EC (E → I входов и PSP мВ, I → E входов и PSP мВ), прочее — как в
        # anatomy.NUCLEI (проверка подозреваемого, цикл 31: связность Couey et al. 2013).
        k_ei, ei, k_ie, ie = (float(x) for x in o["ec_local"].split(","))
        frac, loc = anatomy.NUCLEI["entorhinal"]
        anatomy.NUCLEI["entorhinal"] = (frac, (int(k_ei), ei, int(k_ie), ie) + tuple(loc[4:]))
    cfg = BrainConfig()
    cfg.seed, cfg.size, cfg.organs, cfg.circuit_fp32 = seed, "small", ("words",), True
    if o.get("ec_sheet") == "1":
        # Местный контур EC листом (cfg.nucleus_sheet, цикл 33): плотность MEC L2 мыши, σ 125 мкм, p Couey ÷ 0.84.
        cfg.nucleus_sheet = (("entorhinal", 10900.0, 0.125, 0.37 / 0.84, 0.54 / 0.84),)
    # dg_pool= — клеток EC за входом сети Chavlis (cfg.dg_ec_pool, цикл 34).
    cfg.dg_ec_pool = int(o.get("dg_pool", cfg.dg_ec_pool))
    # dg_tm=1 — синапс EC → GC Madar/Bird (cfg.dg_ec_tm, цикл 35).
    cfg.dg_ec_tm = o.get("dg_tm", "0") == "1"
    # homeo_cell=1 — клеточный регулятор EC (cfg.homeostasis_cell_areas, цикл 36).
    if o.get("homeo_cell") == "1":
        cfg.homeostasis_cell_areas = ("entorhinal",)

    cfg.dc_paths = (PATH,)
    # ev= — ёмкость таблицы событий шага (доля синапсов; плотный контур EC даёт больше событий за шаг).
    cfg.event_capacity = float(o.get("ev", cfg.event_capacity))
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
    if o.get("before", "1") == "1":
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
    if o.get("save"):
        torch.save(b.state_dict(), o["save"])
    if o.get("sources") == "1":
        sources(b, port, nw)
    ca3_words.run(b, port, {"words": nw, "reps": 4})
    print(f"всего {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
