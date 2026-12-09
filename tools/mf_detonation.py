"""
Шаг 5 (в), пункт 2: «условный детонатор» мшистого волокна в CA3 мозга — протокол Henze, Wittner & Buzsáki 2002
(https://doi.org/10.1038/nn887, крыса in vivo под наркозом; числа — обзор Henze & Buzsáki 2003, рис. 7,
http://buzsakilab.com/content/PDFs/Henze_Buzsaki_2003.pdf): одна гранулярная клетка пачкой; вероятность спайка её
пирамидной цели в 6 мс после спайка пачки (минус та же вероятность без пачки) — от ~0 на 1-м спайке до >80% на
4–5-м при 100 Гц; на 20–100 Гц максимум всегда к ~4-му спайку.

CA3 мозга отдельно (brain/circuit.py, фон авторов — их EC + DG в покое), мшистые — синапсами сети, как в сборке
(путь dentate → ca3 в brain/anatomy.py: k, ВПСП, спад; облегчение cfg.nucleus_fac); прочие гранулярные — пуассон
частоты покоя (ток покоя пути вычитается, как в мозге). Пробные гранулярные — по одной, пачка каждые GAP_MS,
одна клетка — раз в ~10 с (облегчение отдыхает, τ 3.3 с).

    PYTHONPATH=tools:. .venv/bin/python tools/mf_detonation.py [seed=1] [freqs=20,50,100] [trains=200]
"""

from __future__ import annotations

import math
import sys
import time
from types import SimpleNamespace

import torch

from brain import anatomy, circuit
from brain.config import BrainConfig

N_SPIKES = 5
WIN_MS = 6.0      # окно передачи Henze 2002
GAP_MS = 50.0     # между пачками разных клеток


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    freqs = [float(x) for x in o.get("freqs", "20,50,100").split(",")]
    n_trains = int(o.get("trains", 200))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    cfg = BrainConfig()
    dt = cfg.dt_ms
    path = next(p for p in anatomy.pathways(cfg) if p.src == "dentate" and p.dst == "ca3")
    fac = next(f[2:] for f in cfg.nucleus_fac if f[0] == "dentate")
    rest_hz = anatomy.RATES_HZ["dentate"]
    n_gc = anatomy.HIPPOCAMPUS_CELLS["dentate"]
    net = circuit.load(anatomy.CA3_CIRCUIT)
    n_e = anatomy.HIPPOCAMPUS_CELLS["ca3"]
    share = circuit.inhibitory_share(net)
    n_i = round(n_e * share / (1 - share))
    E = SimpleNamespace(start=0, size=n_e, stop=n_e)
    I = SimpleNamespace(start=n_e, size=n_i, stop=n_e + n_i)
    c = circuit.TypedCircuit(net, SimpleNamespace(E=E, I=I), dt, dev, gen, compact=dev.type == "cuda",
                             capacity=0.02)
    psp = float(o.get("psp", path.psp_mv))
    c.add_spike_input(torch.arange(n_gc, device=dev), path.k, psp, path.circuit_tau_ms, fac, rest_hz)
    if int(o.get("inh", 0)):
        data = circuit.load("hippocampus/mf_interneurons.json")
        c.add_spike_input_inhibitory(data["types"], data["contacts_per_granule"], rest_hz)
    npc = c.npc
    # Цели гранулярной: PC, у которых она среди k входов.
    idx = c.in_idx
    print(f"CA3: PC {npc}, мшистых входов на PC {idx.shape[1]}, гранулярных {n_gc} (покой {rest_hz} Гц), "
          f"Δg {c.in_g:.3f} нС, облегчение {fac}; шаг {dt} мс", flush=True)

    fired = torch.zeros(c.n, dtype=torch.bool, device=dev)
    zero = torch.zeros(c.n, device=dev)
    p_rest = rest_hz * dt / 1000.0

    def run(ms: float, forced: dict[int, list[int]] | None = None, t0: int = 0) -> list[torch.Tensor]:
        """Шаги; forced — {шаг от t0: [гранулярные]}; возвращает спайки PC по шагам."""
        nonlocal fired
        out = []
        for s in range(int(round(ms / dt))):
            gc = torch.rand(n_gc, device=dev, generator=gen) < p_rest
            if forced and (t0 + s) in forced:
                gc[forced[t0 + s]] = True
            _, fired = c.step(zero, fired, gc.float())
            c.advance_clock(1)
            out.append(fired[:npc].clone())
        return out

    t_start = time.time()
    run(1000.0)
    base = torch.stack(run(2000.0)).float()
    pc_hz = float(base.mean()) * 1000.0 / dt
    # Вероятность спайка PC в окне WIN_MS без пачки (покой).
    w = int(round(WIN_MS / dt))
    win = base.unfold(0, w, 1).amax(-1)
    p_base = float(win.mean())
    print(f"покой: PC {pc_hz:.2f} Гц, P(спайк в {WIN_MS:.0f} мс) {p_base:.4f}; {time.time() - t_start:.0f} с",
          flush=True)

    if o.get("dg"):
        return dg_replay(c, n_gc, gen, dev, dt, npc, o)
    if int(o.get("ei", 0)):
        ei_check(c, run, n_gc, gen, dev, dt, npc, o)
        return
    tests = torch.randperm(n_gc, generator=torch.Generator().manual_seed(seed))[:n_trains].tolist()
    gap = int(round(GAP_MS / dt))
    for f in freqs:
        isi = int(round(1000.0 / f / dt))
        span = isi * (N_SPIKES - 1) + w
        hits = torch.zeros(N_SPIKES)
        n_pairs = 0
        lat = []
        for g in tests:
            targets = (idx == g).any(1).nonzero().squeeze(1)
            if len(targets) == 0:
                continue
            forced = {isi * j: [g] for j in range(N_SPIKES)}
            seq = torch.stack(run(max(span, gap) * dt, forced)).float()[:, targets]
            for j in range(N_SPIKES):
                a = isi * j + 1   # приход через задержку сети (1 мс) — окно от следующего шага
                hits[j] += float(seq[a: a + w].amax(0).sum())
            first = seq.argmax(0)
            any_ = seq.amax(0) > 0
            lat += (first[any_] * dt).tolist()
            n_pairs += len(targets)
        prob = hits / max(n_pairs, 1) - p_base
        print(f"{f:5.0f} Гц: пар {n_pairs}; P(передачи) по спайкам пачки: " +
              " ".join(f"{float(x):.3f}" for x in prob) +
              f"; ответили {len(lat)} ({len(lat) / max(n_pairs, 1):.0%}); {time.time() - t_start:.0f} с", flush=True)
    print("данные: Henze 2002 (in vivo, 100 Гц) ~0 на 1-м → >0.8 на 4–5-м, 20–100 Гц — максимум к ~4-му; "
          "Vyleta 2016 (срез) 1-й 0.12, 3-й при 50 Гц 0.82", flush=True)


def dg_replay(c, n_gc, gen, dev, dt, npc, o) -> None:
    """
    Спайки гранулярных из записи мозга (tools/dg_record.py: числа в окнах 5 мс, время внутри окна — случайно) вместо
    пуассона; CA3 стенда — частоты PC и тормозных окнами 5 мс, события (PC > 10 Гц), картинка out.png.
    """

    rec = torch.load(o["dg"])
    counts = rec["counts"].to(dev)
    per = int(round(rec["bin_ms"] / dt))
    fired = torch.zeros(c.n, dtype=torch.bool, device=dev)
    zero = torch.zeros(c.n, device=dev)
    rows = []
    t0 = time.time()
    for b in range(counts.shape[0]):
        n = counts[b]
        # Спайк клетки — в случайном шаге окна (до двух — в разных шагах наугад).
        when = torch.randint(0, per, (2, n_gc), device=dev, generator=gen)
        acc = torch.zeros(2, device=dev)
        for s in range(per):
            gc = ((n >= 1) & (when[0] == s)) | ((n >= 2) & (when[1] == s))
            _, fired = c.step(zero, fired, gc.float())
            c.advance_clock(1)
            acc[0] += fired[:npc].float().mean()
            acc[1] += fired[npc:].float().mean()
        rows.append(acc * 1000.0 / (per * dt))
    R = torch.stack(rows).cpu()
    ev, i = 0, 0
    while i < len(R):
        if R[i, 0] > 10:
            ev += 1
            i += 60
        else:
            i += 1
    T = counts.shape[0] * rec["bin_ms"] / 1000.0
    print(f"подача DG из {o['dg']} ({T:.0f} с, DG {float(counts.float().mean()) * 1000 / rec['bin_ms']:.2f} Гц): "
          f"PC {float(R[:, 0].mean()):.2f} Гц, тормозные {float(R[:, 1].mean()):.1f}, событий CA3 {ev} "
          f"[{time.time() - t0:.0f} с]", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = torch.arange(len(R)) * rec["bin_ms"] / 1000.0
    dgp = counts.float().mean(1).cpu() * 1000.0 / rec["bin_ms"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t, R[:, 0], lw=0.6); ax[0].set_ylabel("PC CA3, Гц")
    ax[1].plot(t, R[:, 1], lw=0.6, color="firebrick"); ax[1].set_ylabel("тормозные, Гц")
    ax[2].plot(t, dgp, lw=0.6, color="tab:orange"); ax[2].set_ylabel("DG (запись), Гц"); ax[2].set_xlabel("с")
    out = o.get("out", "runs/mf_replay") + ".png"
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print(f"картинка {out}", flush=True)


def prince_ratios(n: int, isi_s: float) -> tuple[list[float], list[float]]:
    """N-й импульс к первому у моделей Prince 2021 (fig3.ipynb, контроль): EPSC ∝ p², IPSC ∝ p·q (iMF)."""
    p0e, te, ae = 0.3, 3.3, 0.15
    p0i, tpi, tqi, tai, a0, b = 0.05, 1.4, 0.8, 8.0, 0.08, 0.11
    pe, e = p0e, []
    pi, q, a, i = p0i, 1.0, a0, []
    for _ in range(n):
        e.append(pe ** 2)
        i.append(pi * q)
        pe += ae * (1 - pe)
        q -= pi * q
        pi += a * (1 - pi)
        a += b * (1 - a)
        pe = p0e + (pe - p0e) * math.exp(-isi_s / te)
        pi = p0i + (pi - p0i) * math.exp(-isi_s / tpi)
        q = 1 - (1 - q) * math.exp(-isi_s / tqi)
        a = a0 + (a - a0) * math.exp(-isi_s / tai)
    return [x / e[0] for x in e], [x / i[0] for x in i]


def ei_check(c, run, n_gc, gen, dev, dt, npc, o) -> None:
    """
    Пачка 20 Гц × 10 у доли гранулярных вместе (как стимуляция волокон в срезе у Prince 2021, рис. 3); у PC с ≥ 1
    стимулированным входом — пик проводимости возбуждения от мшистых (in_gmf) и торможения сети (g_i) в 0–25 мс
    после импульса, отношения n-го к первому — против моделей авторов (EPSC p², IPSC iMF).
    """

    share = float(o.get("share", 0.05))
    n_pulse, isi_ms = 10, 50.0
    trials = int(o.get("ei_trials", 3))
    # Свои гранулярные в каждой пробе — каждая пачка из покоя (у Prince пачки раз в 20 с, облегчение τ 3.3 с).
    order = torch.randperm(n_gc, generator=torch.Generator().manual_seed(7)).to(dev)
    m = int(share * n_gc)
    isi = int(round(isi_ms / dt))
    exc = c.g_exc[: c.n_g]
    cells = c.g_cell[: c.n_g]
    E = torch.zeros(n_pulse)
    I = torch.zeros(n_pulse)
    def g_inh():
        return torch.zeros(c.n, device=dev).index_add_(0, cells, torch.where(exc, 0.0, c.G[: c.n_g]))[targets]

    for t in range(trials):
        stim = order[t * m:(t + 1) * m]
        targets = torch.isin(c.in_idx, stim).any(1).nonzero().squeeze(1)
        forced = {isi * j: stim for j in range(n_pulse)}
        # Фон торможения до пачки (среднее за 100 мс) — пик считается над ним.
        base = torch.zeros(len(targets), device=dev)
        for _ in range(int(100 / dt)):
            run(dt)
            base += g_inh() / int(100 / dt)
        for s in range(isi * n_pulse):
            run(dt, {0: stim} if s in forced else None, 0)
            j, r = divmod(s, isi)
            if r < int(25 / dt):
                ge = c.in_gmf[targets]
                gi = g_inh() - base
                if r == 0:
                    pe, pi = torch.zeros(len(targets), device=dev), torch.zeros(len(targets), device=dev)
                pe, pi = torch.maximum(pe, ge), torch.maximum(pi, gi)
                if r == int(25 / dt) - 1:
                    E[j] += float(pe.mean()) / trials
                    I[j] += float(pi.mean()) / trials
        run(float(o.get("ei_gap", 1000)))
    er, ir = prince_ratios(n_pulse, isi_ms / 1000.0)
    print(f"пачка 20 Гц × {n_pulse}, гранулярных {m} ({share:.0%}) — свои в каждой пробе, PC-целей ~{len(targets)}, проб {trials}", flush=True)
    print(f"  пик g_e мшистых, нС: " + " ".join(f"{float(x):.2f}" for x in E), flush=True)
    print(f"  пик g_i сети, нС:    " + " ".join(f"{float(x):.2f}" for x in I), flush=True)
    print(f"  E n/1 у нас:   " + " ".join(f"{float(x / E[0]):.2f}" for x in E), flush=True)
    print(f"  E n/1 Prince:  " + " ".join(f"{x:.2f}" for x in er), flush=True)
    print(f"  I n/1 у нас:   " + " ".join(f"{float(x / max(I[0], 1e-9)):.2f}" for x in I), flush=True)
    print(f"  I n/1 Prince:  " + " ".join(f"{x:.2f}" for x in ir), flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
