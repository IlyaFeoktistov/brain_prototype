"""
Шаг 5 (б): образ приходит в CA3 мозга по путям EC → CA3 и EC → DG → CA3 вместо тока авторов.

Образ — доля frac клеток EC (номера по зерну образа); предъявление — протокол авторов по времени: 20 мс образа
(клетки образа — пуассон rate Гц: у авторов клетка образа получает ток в 4 тактах из 20 по 1 мс — 200 Гц; зажим
движка clamp_p), затем 210 мс покоя; 3 образа по очереди. Мозг — словесный, адаптированный кэш.

Цикл 1 (pres без пластичности, learn=0): отвечает ли CA3 на образ EC своими клетками — надёжность (клетка
отвечает в ≥ половине предъявлений) и перекрытие образов; так же DG.
learn=1 — учёба с пластичностью мозга (STDP CA3 и пластичные пути), затем вызов подсказкой (половина клеток
образа EC) и мера авторов (окно +10 мс от начала образа, 10 мс).

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_ec_pattern.py cache=runs/bgpfc_kdata_s1.pt old_rec=10,-25 \
        [frac=0.05] [rate=200] [pres=5] [learn=0] [out=runs/ca3_ec_pattern]
"""

from __future__ import annotations

import sys
import time

import torch

from bg_pfc_learn import setup

REST_MS, NUM_PAT, BIN = 210.0, 3, 5.0
DG_REST_HZ = 0.26  # гранулярные в покое этого мозга (tools/ca3_brain_rest.py)
PAT_MS = 20.0


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else 0.0


def main(o: dict) -> None:
    t0 = time.time()
    seed = int(o.get("seed", 1))
    b, _, _ = setup(o)
    frac, rate = float(o.get("frac", 0.05)), float(o.get("rate", 200))
    pres, learn = int(o.get("pres", 5)), o.get("learn", "0") == "1"
    global PAT_MS
    # pat= — длительность образа (протокол Chavlis для DG: 500 мс при 40 Гц у 10% EC); окно меры — образ + 10 мс.
    PAT_MS = float(o.get("pat", PAT_MS))
    win = (0.0, PAT_MS + 10.0)
    quiet_dg_in = o.get("quiet_dg_in", "0") == "1"
    dg_rest = o.get("dg_rest", "0") == "1"
    ec = b.areas["entorhinal"].E
    ca3 = b.areas["ca3"]
    c = b.circuits["ca3"]
    pc = slice(ca3.E.start, ca3.E.start + c.npc)
    dg = b.areas["dentate"].E
    dgc = b.circuits["dentate"]
    dg_main = slice(dg.start, dg.start + dgc.size[dgc.names[0]])
    g = torch.Generator().manual_seed(seed + 100)
    n_pat = int(round(frac * ec.size))
    perm = torch.randperm(ec.size, generator=g)
    pats = [perm[i * n_pat:(i + 1) * n_pat] + ec.start for i in range(NUM_PAT)]
    dt = b.cfg.dt_ms
    p_step = rate * dt / 1000.0
    b.clamp_on = True
    b.recompile()
    print(f"мозг: {time.time() - t0:.0f} с; образ EC {n_pat} клеток из {ec.size} ({rate:.0f} Гц, {PAT_MS:.0f} мс); "
          f"CA3 PC {c.npc}, DG главных {dg_main.stop - dg_main.start}", flush=True)

    def present(cells: torch.Tensor | None, plastic: bool, window: tuple[float, float] = (0.0, 30.0)):
        """Предъявление: образ (или подсказка) 20 мс, покой 210; спайки PC и DG в окне window от начала."""
        b.plasticity = plastic
        out_pc = torch.zeros(c.npc, device=b.device)
        out_dg = torch.zeros(dg_main.stop - dg_main.start, device=b.device)
        # Частота клеток EC вне образа в окне: все и входные клетки DG (net ec_area).
        free = torch.ones(b.n_slots, dtype=torch.bool, device=b.device)
        free[ec.start:ec.stop] = True
        if cells is not None:
            free[cells.to(b.device)] = False
        ec_free = free[ec.start:ec.stop].nonzero(as_tuple=True)[0] + ec.start
        dg_in = dgc.ec_cells[free.index_select(0, dgc.ec_cells)]
        ec_hz = [0.0, 0.0, 0.0]
        b.clamp_mask.zero_()
        if dg_rest:
            b.clamp_mask[dg_main] = True
            b.clamp_p[dg_main] = DG_REST_HZ * dt / 1000.0
        if cells is not None:
            b.clamp_mask[cells.to(b.device)] = True
            # В тот же тензор: граф CUDA читает адрес, записанный при захвате.
            b.clamp_p.copy_(torch.where(b.clamp_mask, p_step, 0.0))
            if dg_rest:
                # Гранулярные DG — пуассон частоты покоя (вход CA3 от DG как в покое).
                b.clamp_mask[dg_main] = True
                b.clamp_p[dg_main] = DG_REST_HZ * dt / 1000.0
            if quiet_dg_in:
                # Контроль Chavlis: входные клетки DG вне образа молчат (зажим с p = 0).
                b.clamp_mask[dgc.ec_cells] = True
        t = 0.0
        while t < PAT_MS + REST_MS:
            if t >= PAT_MS:
                b.clamp_mask[ec.start:ec.stop] = False
            r = b.observe(BIN)
            if window[0] <= t < window[1]:
                out_pc += r[pc] * BIN / 1000.0
                out_dg += r[dg_main] * BIN / 1000.0
                ec_hz[0] += float(r[ec_free].mean()) * BIN / (window[1] - window[0])
                ec_hz[1] += float(r[dg_in].mean()) * BIN / (window[1] - window[0])
                if cells is not None:
                    ec_hz[2] += float(r[cells.to(b.device)].mean()) * BIN / (window[1] - window[0])
            t += BIN
        present.ec = ec_hz
        return out_pc.cpu(), out_dg.cpu()

    # покой 500 мс
    b.clamp_mask.zero_()
    b.clamp_p = torch.zeros(b.n_slots, device=b.device)
    b.observe(500)
    resp = {a: [] for a in range(NUM_PAT)}
    for p in range(pres):
        for a in range(NUM_PAT):
            resp[a].append(present(pats[a], learn, win))
            print(f"  образ {a + 1}: EC вне образа {present.ec[0]:.2f} Гц, входные DG вне образа {present.ec[1]:.2f}, "
                  f"образ {present.ec[2]:.1f}", flush=True)
        print(f"предъявление {p + 1}: спайков PC в окне образа {[int(resp[a][-1][0].sum()) for a in range(NUM_PAT)]}, "
              f"DG {[int(resp[a][-1][1].sum()) for a in range(NUM_PAT)]}; вес PC → PC {float(c.pp_weights().mean()):.4f} "
              f"[{time.time() - t0:.0f} с]", flush=True)

    # Надёжность: клетка ответила (≥ 1 спайк в окне) в ≥ половине предъявлений.
    sets = {}
    for name, k in (("PC", 0), ("DG", 1)):
        rel = []
        for a in range(NUM_PAT):
            hits = torch.stack([(x[k] > 0).float() for x in resp[a]]).mean(0)
            rel.append(hits >= 0.5)
            any_ = hits > 0
            print(f"{name}, образ {a + 1}: отвечали хоть раз {int(any_.sum())}, надёжно (≥ ½) {int(rel[-1].sum())}, "
                  f"в каждом {int((hits == 1).sum())}", flush=True)
        sets[name] = rel
        for a in range(NUM_PAT):
            for bb in range(a + 1, NUM_PAT):
                inter = int((rel[a] & rel[bb]).sum())
                print(f"  {name}: надёжные образов {a + 1} и {bb + 1} общих {inter}", flush=True)
        # Случайный уровень: те же клетки отвечали бы на любой образ — сравнить ответ на свой образ и на чужие.
    # Спайков в окне на предъявление по образам — для картинки.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, name in ((0, "PC CA3"), (1, "DG")):
        m = torch.stack([torch.stack([(x[k] > 0).float() for x in resp[a]]).mean(0) for a in range(NUM_PAT)])
        top = torch.argsort(-m.max(0).values)[:150]
        ax[k].imshow(m[:, top], aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax[k].set_yticks(range(NUM_PAT), [f"образ {a + 1}" for a in range(NUM_PAT)])
        ax[k].set_title(f"{name}: доля предъявлений с ответом (150 самых отвечающих клеток)", fontsize=9)
    fig.tight_layout()
    out = o.get("out", "runs/ca3_ec_pattern")
    fig.savefig(out + ".png", dpi=100)
    print(f"картинка {out}.png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
