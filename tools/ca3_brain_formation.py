"""
Шаг 5 (а): формирование и вызов ансамблей в CA3 МОЗГА (brain/circuit.py: TypedCircuit, клетки зоны мозга,
шаг мозга dt, STDP PC → PC авторов) отдельно от мозга — протокол авторов током, как контроль на эталоне
(tools/ca3_formation.py: 40/65/95 предъявлений → 68.4/88.8/90.5%, авторы 59.5/87.1/87.7).

Отличия от эталона — только устройство мозга:
  - клеток: PC = HIPPOCAMPUS_CELLS["ca3"] (10 000 вместо 75 377), тормозные — по долям авторов (engine);
    вход у клетки — число авторов (вероятность × их/наших), поэтому образ — та же доля клеток: 275 ×
    10 000 / 75 377 ≈ 36 — у клетки образа столько же входов из образа, сколько у авторов (36 × p·7.5 =
    275 × p);
  - такты образа: из trainPat авторов только клетки с номером < A (A — размер образа) — у клетки те же 4
    такта из 20, в такте ~A/5 клеток (у авторов 55 из 275);
  - подсказка: клетки образа с номером < A/2 (у авторов < 138 из 275);
  - шаг 0.5 мс (такт 1 мс — 2 шага), задержка, фон и вход — как в мозге.

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_brain_formation.py [seed=1] [pres=100] [snap=40,65,95] \
        [assem=36] [out=runs/ca3_brain_formation]
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from brain import anatomy, circuit

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy" / "hippocampus" / "kopsick_formation"
GAMMA, NUM_PAT = 20, 3
AUTHORS_ASSEM, AUTHORS_PC = 275, 75377
OFFSETS = (0, 10, 20)  # окна меры от начала образа, мс; мера авторов — +10 (tools/ca3_formation.py)
PAT_MS, REST_MS = 20, 210
CURRENT_PA = 10000.0


class Stand(circuit.TypedCircuit):
    """CA3 мозга с током опыта: в мс образа фон PC — recall авторов, прочих — прежний (setExternalCurrent)."""

    pattern_mode = False

    def _background(self) -> torch.Tensor:
        if not self.pattern_mode:
            return super()._background()
        # pyr_distribution_recall: lognormal(4.0, 1.0) × U(0, 1) без потолка.
        n = self.npc
        recall = torch.exp(self.mu[:n] + 1.0 * torch.randn(n, device=self.device)) * torch.rand(n, device=self.device)
        return torch.cat([recall, self.ext[n:]])


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    pres = int(o.get("pres", 100))
    snaps = [int(x) for x in o.get("snap", "40,65,95").split(",")]
    out = o.get("out", "runs/ca3_brain_formation")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    dt = 0.5
    net = circuit.load(anatomy.CA3_CIRCUIT)
    n_e = anatomy.HIPPOCAMPUS_CELLS["ca3"]
    share = circuit.inhibitory_share(net)
    n_i = round(n_e * share / (1 - share))
    E = SimpleNamespace(start=0, size=n_e, stop=n_e)
    I = SimpleNamespace(start=n_e, size=n_i, stop=n_e + n_i)
    t0 = time.time()
    if o.get("norm"):
        net["stdp"]["CA3_Pyramidal->CA3_Pyramidal"]["normalize"] = o["norm"]
    c = Stand(net, SimpleNamespace(E=E, I=I), dt, dev, gen, compact=dev.type == "cuda", capacity=0.02)
    c.learning = True
    npc = c.npc
    A = int(o.get("assem", round(AUTHORS_ASSEM * npc / AUTHORS_PC)))
    cue = A // 2
    pat = [int(x) for x in (DATA / "trainPat.csv").read_text().split()]
    per = len(pat) // GAMMA
    slots = [[i for i in pat[j * per:(j + 1) * per] if i < A] for j in range(GAMMA)]
    per_ms = round(1.0 / dt)
    print(f"CA3 мозга: PC {npc}, тормозных {n_i}, синапсов {c.synapses:,}, PC → PC {c.n_pp:,} "
          f"(в строке ≤ {c.in_tab.shape[1]}); образ {A}, подсказка {cue}, в такте {sum(map(len, slots)) / GAMMA:.1f}; "
          f"сборка {time.time() - t0:.0f} с", flush=True)

    fired = torch.zeros(c.n, dtype=torch.bool, device=dev)
    zero = torch.zeros(c.n, device=dev)
    spikes_total = torch.zeros(len(c.names), device=dev)

    def step(extra, bins):
        nonlocal fired
        _, fired = c.step(extra, fired)
        spikes_total.index_add_(0, c.type_of, fired.float())
        c.advance_clock(1)
        if bins is not None:
            b = int((int(c.tick) - 1) * dt // 10)
            if b in bins:
                bins[b] |= fired[:npc]

    def rest(ms, bins=None):
        c.pattern_mode = False
        for _ in range(int(ms * per_ms)):
            step(zero, bins)

    def pattern(a, cue_n, bins=None):
        for j in range(GAMMA):
            c.pattern_mode = True
            cells = [A * a + i for i in slots[j] if cue_n is None or i < cue_n]
            extra = zero.clone()
            extra[torch.tensor(cells, device=dev, dtype=torch.long)] = CURRENT_PA
            for _ in range(per_ms):
                step(extra, bins)
                c.pattern_mode = False      # фон обновляется раз в 1 мс (первый шаг мс)
        c.pattern_mode = False

    def now_ms():
        return int(c.tick) * dt

    def window_bins(start_ms):
        return {int((start_ms + off) // 10): torch.zeros(npc, dtype=torch.bool, device=dev) for off in OFFSETS}

    # --- учёба ---
    train_out, w_snap = {}, {}
    rest(1000)
    print(f"покой 1 с: PC {float(spikes_total[0]) / npc:.2f} Гц; " +
          ", ".join(f"{g.replace('CA3_', '')} {float(spikes_total[i]) / c.size[g]:.1f}" for i, g in enumerate(c.names[1:], 1)),
          flush=True)
    for p in range(1, pres + 1):
        rec = p in snaps
        bins_all = []
        for a in range(NUM_PAT):
            bins = window_bins(now_ms()) if rec else None
            pattern(a, None, bins)
            rest(REST_MS, bins)
            if rec:
                bins_all.append([bins[k] for k in sorted(bins)])
        if rec:
            train_out[p] = bins_all
            w_snap[p] = c.pp_weights().cpu()
        if p % 5 == 0 or rec:
            w = c.pp_weights()
            print(f"предъявлений {p}: вес PC → PC среднее {float(w.mean()):.4f}, макс {float(w.max()):.2f}, "
                  f"у потолка {float((w >= c.wmax - 1e-6).float().mean()) * 100:.3f}%; "
                  f"спайков в окне +10 мс {[int(x[1].sum()) for x in train_out.get(p, [])]}; "
                  f"потеряно LTP {int(c.stdp_dropped)} [{time.time() - t0:.0f} с]", flush=True)

    # --- вызов ---
    ref = {int(float(r["Presentation Sets"])): float(r["Accuracy"]) for r in csv.DictReader(open(DATA / "fig4a.csv"))}
    rows = []
    for p in snaps:
        w = w_snap[p].to(dev)
        c.set_pp_weights(w / w.mean() * c.w0)           # modifyMat.ipynb: w / mean · 0.625
        c.reset_state()
        fired.zero_()
        rest(520)
        test = []
        for a in range(NUM_PAT):
            bins = window_bins(now_ms())
            pattern(a, cue, bins)
            rest(REST_MS, bins)
            test.append([bins[k] for k in sorted(bins)])
        res = {}
        for j, off in enumerate(OFFSETS):
            accs = []
            for a in range(NUM_PAT):
                tin = torch.zeros(npc); tin[A * a: A * (a + 1)] = 1
                cin = torch.zeros(npc); cin[A * a: A * a + cue] = 1
                ci = corr(tin, cin)
                co = corr(train_out[p][a][j].float().cpu(), test[a][j].float().cpu())
                accs.append((co - ci) / (1 - ci) * 100)
                if off == 10:
                    print(f"  {p}, образ {a + 1}: спайков учёбы {int(train_out[p][a][j].sum())}, вызова "
                          f"{int(test[a][j].sum())} (из образа {int(test[a][j][A * a:A * (a + 1)].sum())}); "
                          f"corr входов {ci:.3f}, выходов {co:.3f} → {accs[-1]:.1f}%", flush=True)
            res[off] = sum(accs) / NUM_PAT
        rows.append((p, res[10], ref.get(p)))
        print(f"{p} предъявлений: точность (+10 мс) {res[10]:.1f}% (авторы {ref.get(p)}%, эталон: 40→68.4, 65→88.8, "
              f"95→90.5); окна +0 {res[0]:.1f}, +20 {res[20]:.1f} [{time.time() - t0:.0f} с]", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = sorted(ref)
    ax.plot(xs, [ref[x] for x in xs], "o-", color="#c58b2a", label="авторы (рис. 4a), 75 377 PC, образ 275")
    ax.plot([40, 65, 95], [68.4, 88.8, 90.5], "^", ms=8, color="#888888", label="эталон (их сеть, наш счёт)")
    ax.plot([x[0] for x in rows], [x[1] for x in rows], "s", ms=9, color="#3b6ea8",
            label=f"CA3 мозга, {npc} PC, образ {A}, зерно {seed}")
    ax.set_xlabel("предъявлений")
    ax.set_ylabel("точность восстановления, %")
    ax.set_title("CA3 мозга: подсказка 50%")
    ax.set_ylim(-5, 100)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=110)
    print(f"картинка {out}.png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
