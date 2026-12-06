"""
Контроль авторов (шаг 5, цикл 1): формирование и вызов ансамблей в CA3 Kopsick et al. 2024 (J Comput Neurosci
52:303, https://doi.org/10.1007/s10827-024-00881-3; мышь) на эталоне tools/ca3_kopsick.py со STDP PC → PC.

Протокол — код авторов (github.com/jkopsick/simulate_formation_and_retrieval):
  учёба (formation main_*.cpp): 1000 мс покоя (фон каждую мс); затем 100 предъявлений, в каждом 3 образа по
    очереди: 20 мс образа — 20 гамма-тактов по 1 мс, в такте j 55 клеток образа (trainPat.csv, клетки
    275a + trainPat) получают 10 000 пА; фон PC в эти мс — lognormal(4.0, 1.0) × U(0, 1) без потолка
    (pyr_distribution_recall), фон прочих типов не обновляется (setExternalCurrent только PC); затем 210 мс
    фона авторов;
  снимки весов PC → PC после 40, 65, 95 предъявлений (их network40p/65p/95p.dat);
  нормировка (python_normalization_code/modifyMat.ipynb, github.com/jkopsick/cell_assembly_formation_retrieval):
    вес ← вес / среднее · 0.625;
  вызов (retrieval main_*.cpp): сеть с нуля (loadSimulation — состояние клеток новое), 520 мс фона, затем по
    очереди 3 образа: 20 мс подсказки — те же такты, но ток только клеткам образа с номером < 275a + 138
    (порча 50%), фон PC — recall; затем 210 мс фона; STDP включён (startTesting не вызывают);
  мера (computePatternReconstructionNoOverlap.m): спайки PC в окнах 10 мс, 0/1; выход учёбы — окно образа a в
    последнем предъявлении N, выход вызова — окно подсказки a; окно — второе от начала образа (+10 мс):
    trainPatStartTime/testPatStartTime в коде — параметры; по спайкам авторов (Zenodo 10870586,
    figure_3_a_data — учёба, figure_2_b_d_data — вызов 65p) их мера даёт 87.1% (рис. 4a: 87.08) только со
    сдвигом 10 мс (0 мс — −66.7%, 20 мс — −145%); вход учёбы — клетки образа,
    вход вызова — клетки подсказки; точность = (corr(выходы) − corr(входы)) / (1 − corr(входы)) · 100.
Сверка — данные рис. 4a авторов (data/anatomy/hippocampus/kopsick_formation/fig4a.csv): 40 → 59.5, 65 → 87.1,
95 → 87.7%.

    PYTHONPATH=tools:. .venv/bin/python tools/ca3_formation.py [seed=1] [pres=100] [snap=40,65,95] [out=runs/ca3_formation]
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch

from ca3_kopsick import CA3, NET

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy" / "hippocampus" / "kopsick_formation"
ASSEM, GAMMA, NUM_PAT = 275, 20, 3
OFFSETS = (0, 10, 20)  # окна меры от начала образа, мс; мера авторов — 10 (см. выше)
PAT_MS, REST_MS = 20, 210
CUE = 138             # retrieval: randPyrCell < k + 138 — порча 50%
PC = "CA3_Pyramidal"


def schedule() -> list[list[int]]:
    """Клетки (номер внутри образа) по 20 тактам: trainPat по 55 подряд."""
    pat = [int(x) for x in (DATA / "trainPat.csv").read_text().split()]
    per = len(pat) // GAMMA
    return [pat[i * per:(i + 1) * per] for i in range(GAMMA)]


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


class Run:
    def __init__(self, ca3: CA3):
        self.c = ca3
        self.pc0, self.npc = ca3.start[PC], ca3.size[PC]
        self.mu_recall = ca3.mu.clone()
        self.sig_recall = ca3.sigma.clone()
        self.sig_recall[self.pc0:self.pc0 + self.npc] = 1.0       # pyr_distribution_recall(4.0, 1.0)
        self.slots = schedule()
        self.ext = ca3.background()

    def rest(self, ms: int, bins: dict | None = None) -> None:
        for _ in range(ms):
            self.ext = self.c.background()
            self._step(bins)

    def _step(self, bins):
        fired = self.c.step(self.ext)
        if bins is not None:
            b = self.c.t // 10 - 1 if False else (self.c.t - 1) // 10        # окно 10 мс шага t − 1
            if b in bins:
                bins[b] |= fired[self.pc0:self.pc0 + self.npc]

    def pattern(self, a: int, cue: int | None, bins: dict | None = None) -> None:
        """20 мс образа a: ток 10 000 пА клеткам такта; фон PC — recall, прочих — прежний."""
        for j in range(GAMMA):
            bg = self.c.background(self.mu_recall, self.sig_recall, cap=False)
            ext = self.ext.clone()
            ext[self.pc0:self.pc0 + self.npc] = bg[self.pc0:self.pc0 + self.npc]
            cells = [ASSEM * a + i for i in self.slots[j] if cue is None or ASSEM * a + i < ASSEM * a + cue]
            ext[torch.tensor(cells, device=self.c.device) + self.pc0] = 10000.0
            self.ext = ext
            self._step(bins)
        # после такта ток клеток возвращается к фону (setExternalCurrent) — дальше фон обновляется в rest


def main(o: dict) -> None:
    seed = int(o.get("seed", 1))
    pres = int(o.get("pres", 100))
    snaps = [int(x) for x in o.get("snap", "40,65,95").split(",")]
    out = o.get("out", "runs/ca3_formation")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = json.loads(NET.read_text())
    t0 = time.time()
    c = CA3(net, seed, 1.0, dev, stdp=True)
    r = Run(c)
    w_init = c.pp_weights()
    print(f"сборка {time.time() - t0:.0f} с; вес PC → PC: среднее {float(w_init.mean()):.4f}", flush=True)

    # --- учёба ---
    train_out, w_snap = {}, {}
    r.rest(1000)
    for p in range(1, pres + 1):
        bins = {}
        if p in snaps:
            for a in range(NUM_PAT):
                for off in OFFSETS:
                    bins[(c.t + a * (PAT_MS + REST_MS) + off) // 10] = torch.zeros(r.npc, dtype=torch.bool, device=dev)
        for a in range(NUM_PAT):
            r.pattern(a, None, bins if p in snaps else None)
            r.rest(REST_MS, bins if p in snaps else None)
        if p in snaps:
            ks = sorted(bins)
            train_out[p] = [[bins[ks[a * len(OFFSETS) + j]].clone() for j in range(len(OFFSETS))] for a in range(NUM_PAT)]
            w_snap[p] = c.pp_weights().cpu()
        if p % 5 == 0 or p in snaps:
            w = c.pp_weights()
            print(f"предъявлений {p}: вес PC → PC среднее {float(w.mean()):.4f}, макс {float(w.max()):.2f}, "
                  f"у потолка {float((w >= c.wmax - 1e-6).float().mean()) * 100:.3f}%; "
                  f"спайков образов в окне +10 мс {[int(x[1].sum()) for x in train_out.get(p, [])]} [{time.time() - t0:.0f} с]", flush=True)

    # --- вызов по каждому снимку ---
    ref = {int(float(row["Presentation Sets"])): float(row["Accuracy"])
           for row in csv.DictReader(open(DATA / "fig4a.csv"))}
    rows = []
    for p in snaps:
        w = w_snap[p].to(dev)
        c.set_pp_weights(w / w.mean() * c.w0)           # modifyMat.ipynb: w / mean · 0.625
        c.reset_state()
        r.ext = c.background()
        bins = {}
        r.rest(520)
        for a in range(NUM_PAT):
            for off in OFFSETS:
                bins[(c.t + off) // 10] = torch.zeros(r.npc, dtype=torch.bool, device=dev)
            r.pattern(a, CUE, bins)
            r.rest(REST_MS, bins)
        ks = sorted(bins)
        test_all = [[bins[ks[a * len(OFFSETS) + j]] for j in range(len(OFFSETS))] for a in range(NUM_PAT)]
        for j, off in enumerate(OFFSETS):
            if off == 10:
                continue
            accs = []
            for a in range(NUM_PAT):
                tin = torch.zeros(r.npc); tin[ASSEM * a: ASSEM * (a + 1)] = 1
                cin = torch.zeros(r.npc); cin[ASSEM * a: ASSEM * a + CUE] = 1
                ci = corr(tin, cin)
                accs.append((corr(train_out[p][a][j].float().cpu(), test_all[a][j].float().cpu()) - ci) / (1 - ci) * 100)
            print(f"  окно +{off} мс: точность {sum(accs) / 3:.1f}%", flush=True)
        test_out = [x[1] for x in test_all]
        train_w = [x[1] for x in train_out[p]]
        acc = []
        for a in range(NUM_PAT):
            tin = torch.zeros(r.npc)
            tin[ASSEM * a: ASSEM * (a + 1)] = 1
            cin = torch.zeros(r.npc)
            cin[ASSEM * a: ASSEM * a + CUE] = 1
            ci = corr(tin, cin)
            co = corr(train_w[a].float().cpu(), test_out[a].float().cpu())
            acc.append((co - ci) / (1 - ci) * 100)
            print(f"  {p} предъявлений, образ {a + 1} (окно +10 мс): спайков PC учёбы {int(train_w[a].sum())}, "
                  f"вызова {int(test_out[a].sum())} (из образа {int(test_out[a][ASSEM * a:ASSEM * (a + 1)].sum())}); "
                  f"corr входов {ci:.3f}, выходов {co:.3f} → {acc[-1]:.1f}%", flush=True)
        m = sum(acc) / len(acc)
        rows.append((p, m, ref.get(p)))
        print(f"{p} предъявлений: точность {m:.1f}% (авторы {ref.get(p)}%) [{time.time() - t0:.0f} с]", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = sorted(ref)
    ax.plot(xs, [ref[x] for x in xs], "o-", color="#c58b2a", label="авторы (рис. 4a)")
    ax.plot([x[0] for x in rows], [x[1] for x in rows], "s", ms=9, color="#3b6ea8", label=f"перенос, зерно {seed}")
    ax.set_xlabel("предъявлений")
    ax.set_ylabel("точность восстановления, %")
    ax.set_title("CA3 Kopsick: образ 275, подсказка 50%")
    ax.set_ylim(-5, 100)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=110)
    print(f"картинка {out}.png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
