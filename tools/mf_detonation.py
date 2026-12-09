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


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
