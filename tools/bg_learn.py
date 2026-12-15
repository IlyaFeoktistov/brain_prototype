"""
б3а (docs/transfer/PBWM_TRANSFER.md): учатся ли ворота BG по дофамину — управляющая часть задачи sir2
(O'Reilly & Frank 2006, https://doi.org/10.1162/089976606775093909; код emer/leabra examples/sir2):
«control information is all that the Matrix layer requires».

Сеть — BG Lindahl & Hellgren Kotaleski 2016 (tools/bg_lindahl.py), норма дофамина, кора «активация»
(fig1_Beta_0_10000_tuned.json), каналы как «D1 и D2» в опыте выбора авторов (tools/bg_select.py):
2 набора у M1, M2, GI, SN; M1→SN, M2→GI, GI→SN — set-set. Канал 0 — «записать», канал 1 — «выдать».

Проба: покой rest мс, затем окно 100 мс с сигналом задачи k ∈ {S, I, R} (равновероятно):
  - вход задачи: каждая MSN i канала c получает добавочный пуассон с частотой фон_i · g[b, i, k]
    (фон — C1 у D1, C2 у D2; синапсы как у её входа коры: AMPA + NMDA одними спайками,
    задержка 2.5 мс) — так авторы подают вспышку коры (rate·(amp − 1), burst3);
  - решение: канал открыт, если SNr набора за окно ниже 14 Гц (порог опыта выбора авторов);
  - награда сразу: S → открыт только 0, I → ни один, R → только 1 (1 — верно, 0 — нет);
  - дофамин — Rescorla–Wagner: DA = r − V[b, k], V += α·DA (костыль: скаляр вместо VTA/SNc, ISSUES);
  - правило — след PBWM (leabra pbwm_paths.go, DWtMatrix): метка = pre_k · n_i (n_i — спайки MSN
    в окне; у PBWM f(act_post)·act_pre), для открывшегося канала +, для закрытого −0.7 (NotGatedLR);
    Δg = lr · DA · метка; у D2 знак DA обращён, при DA > 0 и метке < 0 — ×0.1 (GateNoGoPosLR);
    g ∈ [0, gmax]. Перевод «активности» PBWM в спайки (n_i) — допущение (ISSUES 42).

task=sir (б3б) — задача sir с одной ячейкой и отложенной наградой (sir2_env.go StepSIR без второй
ячейки): S (буква из 4) — только если хранить нечего, I (буква-помеха), R — только если есть что
вспомнить; ячейка ПФК — регистр-костыль: открыт канал 0 → записана буква пробы, открыт канал 1 →
выдано содержимое до записи; награда только на R (верно — буква последнего S); дофамин только на R;
след PBWM — tr += ntr − min(1, |ntr|)·tr у весов входа пробы (Decay 1), обучение по всем следам на R;
предсказание RW обрезано PredRange 0.02–0.95 как у sir2 (pred=; pred=-1,2 — без обрезки, как до 2026-11-29).

Строки пачки — независимые агенты (свои веса g, V, случайные задачи) на одной сети.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_learn.py trials=100 B=32 seed=1 out=/tmp/bgl/learn_s1
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

from bg_lindahl import DT, Net
from bg_select import go_nogo_par
from bg_tune import oscillating
import bg_thal

PAR = "~/.brain/lindahl/dump/fig1_Beta_0_10000_tuned.json"
THRESHOLD = 14.0
WIN = 100.0
TASKS = ["S", "I", "R"]
CORRECT = torch.tensor([[1, 0], [0, 0], [0, 1]], dtype=torch.bool)   # какие каналы должны открыться
DELAY_STEPS = 25   # 2.5 мс — задержка входа коры на MSN (conn C1_M1, C2_M2)


class STDE:
    """Трёхфакторная пластичность кора → MSN — Gurney, Humphries & Redgrave 2015
    (https://doi.org/10.1371/journal.pbio.1002034; код ModelDB 184175, STDE_Shen_batch.m, make_stde_pars.m).

    Синапс (b, i, k) — вход задачи k на MSN i агента b (один пуассоновский «агрегат» на клетку и задачу).
    Пре-след S_pos (τ 20 мс) копится пре-спайками, пост-след S_neg (τ 20 мс) — спайками MSN;
    пригодности: pos += S_pos на пост-спайк, neg += S_neg·пре; обе спадают с τ 0.3 с.
    Дофамин — концентрация: тоника 3, фазический скачок φ, спад τ 20 мс; α = Нака–Раштон(DA) ≤ 1;
    коэффициенты k̂ = α·k̂_hi + (1 − α)·k̂_lo (свои у D1 и D2 — знак D2 обращается ими, а не правилом);
    dg/dt = LR·(pos·k̂_pos + neg·k̂_neg) — непрерывно, и при тонике.
    Перевод в наши единицы: вес авторов — проводимость AMPA со средним 0.4·6.8687/6 = 0.458 (потолок 5×);
    у нас g — множитель веса AMPA, g0 соответствует среднему авторов → Δg = g0/0.458 · Δg_авт;
    агрегат с частотой ρ представляет ρ/25 синапсов (частота сильного входа авторов rate_hi 25 Гц) —
    пригодность агрегата — сумма пригодностей синапсов, вес — их среднее → делим на ρ/25.
    """

    TAU_PRE = TAU_POST = 0.02      # s_stdp_elgibility.tau_pos / tau_neg, с
    TAU_ELIG = 0.3                 # tau_elig_pos = tau_elig_neg, с
    LR = 0.65                      # D1 и D2
    K_HAT = {False: (1.3, -0.4, 0.0, -0.5),     # D1: k̂_pos hi, lo, k̂_neg hi, lo
             True: (0.35, 0.3, -0.85, 0.3)}     # D2
    NK = {False: (1.2, 6.0, 1.2), True: (1.4, 1.8, 1.0)}   # NK_rho, NK_theta, NK_max
    DA_TONIC, TAU_PHI, DA_PHASIC = 3.0, 0.02, 20.0
    G_MEAN_AUTH = 0.4 * 6.8687 / 6.0
    RATE_SYN = 25.0

    def __init__(self, B: int, nC: int, is_d2: torch.Tensor, rate_pre: torch.Tensor, g0: float, dt_s: float, dev,
                 tonic0: bool = False, iino: bool = False):
        self.dt = dt_s
        # iino (phasic=iino, ISSUES 47; требует tonic0): знак дофамина читают разные рецепторы — D1-клетки меняют
        # вес только при скачке (Yagishita 2014: LTP D1 со скачком DA; Iino 2020: шипики D1 на провал не
        # отвечают), D2-клетки — только при провале (Iino et al. 2020, https://doi.org/10.1038/s41586-020-2115-1:
        # D2R ловят провал от 0.4 с и снимают торможение A2A-роста шипиков D2-SPN; тонический DA рост держит).
        # Провал длиннее скачка: τ провала 0.5 с (в срезах ловится от 0.4 с; in vivo провал при пропуске награды
        # < 1 с — нижний край), скачок — τ 20 мс авторов Gurney; концентрация DA не ниже 0.
        self.iino = iino
        self.TAU_DIP = 0.5
        sh = (B, nC, 3)
        self.s_pos, self.pos, self.neg = (torch.zeros(sh, device=dev) for _ in range(3))
        self.s_neg = torch.zeros(B, nC, device=dev)
        self.da = torch.full((B,), self.DA_TONIC, device=dev)
        pick = lambda tab, j: torch.where(is_d2, tab[True][j], tab[False][j]).to(dev)
        self.kp_hi, self.kp_lo, self.kn_hi, self.kn_lo = (pick(self.K_HAT, j) for j in range(4))
        self.rho, self.theta, self.nkmax = (pick(self.NK, j) for j in range(3))
        # tonic0 (приближение под флагом, ISSUES 45): вес меняется только при отклонении DA от тоники —
        # коэффициенты k̂(DA) − k̂(тоника). На тонике Δg = 0 точно, при скачке/провале — разность ядер Gurney.
        # Опора: PBWM (след переводится в вес только дофамином на R, README sir2), TELOS (ур. 52–54: каждое
        # слагаемое × скачок или провал), Yagishita 2014 (LTP только с DA ≤ ~1 с после STDP). Против: Fisher
        # 2017 in vivo — пара без подкрепления даёт слабую депрессию (у авторов Gurney она и есть на тонике).
        self.kp0 = self.kn0 = 0.0
        if tonic0:
            a0 = self._alpha(torch.full((1, 1), self.DA_TONIC, device=dev))
            self.kp0 = a0 * self.kp_hi + (1 - a0) * self.kp_lo          # [1, nC]
            self.kn0 = a0 * self.kn_hi + (1 - a0) * self.kn_lo
        self.scale = self.LR * dt_s * (g0 / self.G_MEAN_AUTH) / (rate_pre / self.RATE_SYN)   # [nC]
        # диагностика: суммарные вклады в пригодности «пре→пост» и «пост→пре» по типу [D1, D2]
        # (у авторов на тонике равновесие D1 при отношении ≈ 1.5: k̂_pos 0.21, k̂_neg −0.32 при DA 3)
        self.is_d2 = is_d2
        self.e_pos = torch.zeros(2, 2, device=dev)    # [покой/окно, D1/D2]
        self.e_neg = torch.zeros(2, 2, device=dev)
        self.win = 0                                   # 1 — идёт окно пробы

    def _alpha(self, da: torch.Tensor) -> torch.Tensor:
        """Доля «высокого DA» Нака–Раштон авторов: α = min(1, NK_max·d^ρ / (d^ρ + θ^ρ))."""
        nk = da.clamp(min=0.0) ** self.rho
        return (self.nkmax * nk / (nk + self.theta ** self.rho)).clamp(max=1.0)

    def step(self, g: torch.Tensor, p3: torch.Tensor | None, post: torch.Tensor,
             phi: torch.Tensor | None = None) -> torch.Tensor:
        """p3 [B, nC, 3] — пре-спайки агрегатов задач или None; post [B, nC] — спайки MSN."""
        if p3 is not None:
            self.s_pos += p3
            dn = self.s_neg[:, :, None] * p3
            self.neg += dn
            dn = dn.sum((0, 2))
            self.e_neg[self.win] += torch.stack((dn[~self.is_d2].sum(), dn[self.is_d2].sum()))
        self.s_pos -= self.s_pos * (self.dt / self.TAU_PRE)
        self.neg -= self.neg * (self.dt / self.TAU_ELIG)
        self.s_neg += post
        dp = self.s_pos * post[:, :, None]
        self.pos += dp
        dp = dp.sum((0, 2))
        self.e_pos[self.win] += torch.stack((dp[~self.is_d2].sum(), dp[self.is_d2].sum()))
        self.s_neg -= self.s_neg * (self.dt / self.TAU_POST)
        self.pos -= self.pos * (self.dt / self.TAU_ELIG)
        if phi is not None:
            self.da = self.da + phi
            if self.iino:
                self.da = self.da.clamp(min=0.0)
        if self.iino:
            tau = torch.where(self.da < self.DA_TONIC, self.TAU_DIP, self.TAU_PHI)
            self.da = self.da - (self.da - self.DA_TONIC) * (self.dt / tau)
        else:
            self.da = self.da - self.da * (self.dt / self.TAU_PHI) + self.DA_TONIC * (self.dt / self.TAU_PHI)
        a = self._alpha(self.da[:, None])                                        # [B, nC]
        kp = a * self.kp_hi + (1 - a) * self.kp_lo - self.kp0
        kn = a * self.kn_hi + (1 - a) * self.kn_lo - self.kn0
        if self.iino:
            up = (self.da > self.DA_TONIC)[:, None]                              # [B, 1]
            on = torch.where(self.is_d2[None, :], ~up, up).float()               # D1 — скачок, D2 — провал
            kp, kn = kp * on, kn * on
        return g + self.scale[:, None] * (self.pos * kp[:, :, None] + self.neg * kn[:, :, None])


def msn_channels(par: dict, keep: dict, nch: int, B: int, seed: int, dev: str):
    """Сеть Lindahl (осциллирующий режим) и MSN каналов: D1 (M1) и D2 (M2), канал c — каждая nch-я клетка.
    keep — доля фона коры C1/C2, оставленная сети (остальное подают входы задач/Pf); base — исходный фон."""
    par = oscillating(par, par["tuning"]["upp"], par["tuning"]["state"])
    net = Net(par, seed, dev, 10, B=B, compile_=True, fp32=True)
    # MSN каналов: D1 (M1) и D2 (M2), набор c — каждая вторая клетка
    cells, base, w_ampa, w_nmda, chan, is_d2 = [], [], [], [], [], []
    for pop, inp in (("M1", "C1"), ("M2", "C2")):
        a, z = net.off[pop]
        ca, cn = par["conn"][f"{inp}_{pop}_ampa"], par["conn"][f"{inp}_{pop}_nmda"]
        idx = torch.arange(a, z)
        cells.append(idx)
        r_in = float(par["node"][inp]["rate"]) / keep[inp]   # исходный фон коры
        base.append(torch.full((z - a,), r_in))
        w_ampa.append(torch.full((z - a,), float(ca["weight"]["params"])))
        w_nmda.append(torch.full((z - a,), float(cn["weight"]["params"])))
        chan.append(torch.arange(z - a) % nch)
        is_d2.append(torch.full((z - a,), pop == "M2"))
    cells, base = torch.cat(cells).to(dev), torch.cat(base).to(dev)
    w_ampa, w_nmda = torch.cat(w_ampa).to(dev), torch.cat(w_nmda).to(dev)
    chan, is_d2 = torch.cat(chan).to(dev), torch.cat(is_d2).to(dev)
    return net, cells, base, w_ampa, w_nmda, chan, is_d2


def main(o: dict) -> None:
    dev = o.get("device", "cuda")
    seed = int(o.get("seed", 1))
    B = int(o.get("B", 32))
    trials = int(o.get("trials", 100))
    rest = float(o.get("rest", 300.0))
    lr = float(o.get("lr", 0.02))
    alpha = float(o.get("alpha", 0.1))
    g0 = float(o.get("g0", 0.4))
    gmax = float(o.get("gmax", 2.0))
    torch.manual_seed(seed)
    sir = o.get("task", "ctrl") == "sir"
    nm = int(o.get("nm", 1)) if sir else 1        # полос памяти (у sir2 — 8; вывод k выдаёт память k)
    p_lo, p_hi = (float(x) for x in o.get("pred", "0.02,0.95").split(","))   # PredRange RWPred sir2 (task=sir)
    nch = 2 * nm                                 # каналы: 0..nm−1 — запись в полосу, nm..2nm−1 — вывод полосы
    par = go_nogo_par(json.load(open(os.path.expanduser(o.get("par", PAR)))), nch)
    # расписание входов коры — на всю длину прогона (в выгрузке — до sim_time 2000 мс)
    old_stop = float(par["simu"]["sim_time"])
    warm = float(o.get("warm", 1000.0))         # прогрев, мс (до проб)
    par["simu"]["sim_time"] = warm + trials * (rest + WIN) + 100.0
    for nd in par["node"].values():
        for st in nd.get("spike_setup") or []:
            if st.get("t_stop") is not None and float(st["t_stop"]) == old_stop:
                st["t_stop"] = par["simu"]["sim_time"]
    # фон 3 Гц на синапсах задач (rule=stde, taskbg=1 по умолчанию): у авторов каждый из 200 синапсов
    # весь интервал получает rate_lo 3 Гц (STDE_Shen_batch.m, RANDOM_PATTERNS / PATTERN_MATCH_*), сильные
    # в окне — 25 Гц. У нас на MSN три агрегата задач по ρ/25 синапсов (ρ = фон·pre), фон каждого —
    # ρ·3/25 Гц с весом AMPA w·g/pre. Это часть фона коры, не добавка: фон C1/C2 уменьшается так, чтобы
    # при начальном весе g0 ток тот же — доля 3 · (3/25) · g0 (pre сокращается).
    task_bg = o.get("rule", "pbwm") == "stde" and o.get("taskbg", "1") != "0"
    BG_SYN = 3.0                                   # s_pattern.rate_lo, Гц на синапс (make_stde_pars.m)
    cut = 3.0 * (BG_SYN / 25.0) * g0 if task_bg else 0.0
    # таламус каналов (thal=1, tools/bg_thal.py): вход Pf на MSN — часть глутаматного фона Lindahl; вычет —
    # вклад Pf при частоте покоя 3.66 Гц: волокна · частота · вес спайка (в долях коркового) / фон узла
    thal_on = o.get("thal", "0") in ("1", "open")
    thal_open = o.get("thal", "0") == "open"
    keep = {}
    for inp, d2 in (("C1", False), ("C2", True)):
        r0 = float(par["node"][inp]["rate"])
        c_th = (round(bg_thal.N_GLU * bg_thal.FRAC_TH[d2]) * bg_thal.PF_HZ * bg_thal.PRQ / r0) if thal_on else 0.0
        keep[inp] = 1.0 - cut - c_th
        par["node"][inp]["rate"] = r0 * keep[inp]
    if thal_on:
        print(f"таламус Pf: фон коры C1 × {keep['C1']:.3f}, C2 × {keep['C2']:.3f} (задачи и Pf)", flush=True)
    net, cells, base, w_ampa, w_nmda, chan, is_d2 = msn_channels(par, keep, nch, B, seed, dev)
    nC = cells.numel()
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    g = (g0 * 2 * torch.rand(B, nC, 3, generator=gen)).to(dev)      # начальный разброс 0..2·g0
    if "sweep" in o:   # калибровка исследования: g0 строки — linspace(a, b, B), без учёбы (lr=0)
        lo_, hi_ = (float(x) for x in o["sweep"].split(","))
        g0s = torch.linspace(lo_, hi_, B)
        g = (g0s[:, None, None] * 2 * torch.rand(B, nC, 3, generator=gen)).to(dev)
    stde_on = o.get("rule", "pbwm") == "stde"
    if stde_on:
        # начальные веса как у авторов (STDE_Shen_batch.m): среднее ± 10%, не меньше 0.5 среднего; среднее — g0
        g = g0 * (1.0 + 0.1 * torch.randn(B, nC, 3, generator=gen))
        g = torch.where(g <= 0, 0.5 * g0, g)
        if "sweep" in o:   # калибровка: среднее веса строки — linspace(a, b, B) (вес в долях g0 — g/g0), без учёбы
            g = g * (g0s / g0)[:, None, None]   # при g0 = pre: множитель веса строки g0s/pre
        g = g.to(dev)
        # вход задачи: постоянная частота агрегата фон·pre, вес AMPA = w·g/pre; начальное среднее g0 — у порога
        # открытия по устоявшимся пробам (первые ~4 пробы сеть разгоняется: без учёбы 0.00 → 0.47 → ~0.6 при
        # любом прогреве). Sweep 2026-11-29 (pre 0.67, фон синапсов задач, пробы 9–30): 0.62 → 20%, 0.644 → 55%,
        # 0.663 → 80%, 0.70 → 95% — g0 = 0.64 (без учёбы 0.59 открытий); потолок 5·g0 как у авторов
        # pre — частота агрегата в долях фона = число синапсов задачи ρ/25 (ρ = фон·pre); по умолчанию pre = g0:
        # вес спайка агрегата w·g/pre в начале равен весу синапса фона коры (у авторов все синапсы в начале
        # равны). При pre 0.43 и g0 0.67 спайк был в 1.56 раза сильнее — лишние причинные пары: «пре→пост»/
        # «пост→пре» D1 1.66–1.76, D2 1.49–1.55 при равновесии на тонике 1.45 / 1.42 → дрейф вверх; при pre = g0
        # 1.48 / 1.36 (2026-11-29). Ток при начальном весе от pre не зависит (∝ pre · g/pre = g).
        pre = float(o.get("pre", g0))
        gmax = float(o.get("gmax", 5.0 * g0))
        rate_pre = base * pre
        stde = STDE(B, nC, is_d2, rate_pre, g0, DT * 1e-3, dev, tonic0=o.get("tonic0", "0") == "1",
                    iino=o.get("phasic", "") == "iino")
        assert not stde.iino or o.get("tonic0", "0") == "1", "phasic=iino — только вместе с tonic0=1"
        lam_task = rate_pre[None, :] * (DT * 1e-3)
        lam_bg = (rate_pre * (BG_SYN / STDE.RATE_SYN) * (DT * 1e-3))[None, :, None].expand(B, nC, 3)
        if task_bg:
            print(f"фон синапсов задач {BG_SYN:.0f} Гц: агрегат {float(rate_pre.mean()) * BG_SYN / STDE.RATE_SYN:.0f} Гц × 3, "
                  f"вычет из фона коры {cut:.3f}", flush=True)
        phi_due = torch.zeros(B, device=dev)          # фазический дофамин, ждущий своего времени
        DA_DELAY = int(round(150.0 / DT))             # 150 мс после окна (DA_time 1.55 с при конце стимула 1.4 с)
        print(f"STDE: MSN {nC}, частота агрегата {float(rate_pre.mean()):.0f} Гц "
              f"(≈{float(rate_pre.mean()) / STDE.RATE_SYN:.0f} синапсов)", flush=True)

    def inject(c3: torch.Tensor) -> None:
        """Спайки агрегатов задач [B, nC, 3] на MSN: AMPA с весом w·g/pre (учится), NMDA — постоянный w."""
        slot = (net.k + DELAY_STEPS) % net.D
        net.ring[slot, 0][:, cells] += (w_ampa * (c3 * g).sum(-1) / pre).to(net.ring.dtype)
        net.ring[slot, 1][:, cells] += (w_nmda * c3.sum(-1)).to(net.ring.dtype)

    def net_step() -> torch.Tensor:
        """Шаг сети; при thal=1 — шаг Pf каналов по спайкам SNr и их вклад на MSN своего канала."""
        s_ = net.step()
        if psth["on"]:
            psth["acc"] += torch.cat([s_[:, cells].float() @ grp.T,                    # D1/D2 по каналам [B, 2nch]
                                      torch.stack([s_[:, sn[c]].float().sum(1) for c in range(nch)], 1),
                                      thal.n_spk_step if thal_on else torch.zeros(B, nch, device=dev)], 1)
            psth["k"] += 1
            if psth["k"] % PSTH_BIN == 0:
                psth["bins"].append(psth["acc"].cpu())
                psth["acc"] = torch.zeros_like(psth["acc"])
        if thal_on:
            out = thal.step(s_)
            if thal_open:   # разомкнутая петля (thal=open): MSN агента b получают Pf агента b−1 — та же статистика
                out = out.roll(1, dims=0)
            slot = (net.k + DELAY_STEPS) % net.D
            net.ring[slot, 0][:, cells] += (w_ampa * th_w * out).to(net.ring.dtype)
            net.ring[slot, 1][:, cells] += (w_nmda * th_w * bg_thal.NMDA_X * out).to(net.ring.dtype)
        return s_

    V = torch.zeros(B, 3, device=dev)
    # da=td (task=sir, ISSUES 46): критик TD по состоянию памяти на границе проб (полоса 0 пуста / держит букву);
    # DA на КАЖДОЙ пробе: δ = r + γ·V(после) − V(до). Опора: ответ дофаминовых клеток переходит с награды на
    # самый ранний предсказывающий сигнал — инструкцию отложенного ответа (Schultz, Apicella & Ljungberg 1993,
    # обезьяна, https://doi.org/10.1523/JNEUROSCI.13-03-00900.1993; TD-прочтение — Montague, Dayan &
    # Sejnowski 1996); у sir2 RWPred видит содержимое ПФК (PFCmntD). Эпизод S … R кончается на R (после R
    # ценность не подставляется), γ = 1: на пробе без смены состояния δ = 0 — дофаминовые клетки не дают
    # провала на каждое нейтральное событие (с γ < 1 был систематический провал (γ − 1)·V на каждой пробе).
    td = o.get("da", "rw") == "td"
    gamma = float(o.get("gamma", 1.0))
    Vm = torch.zeros(B, 2, device=dev)
    sn = [torch.arange(net.off["SN"][0] + c, net.off["SN"][1], nch, device=dev) for c in range(nch)]
    sn_n = torch.tensor([len(x) for x in sn], device=dev, dtype=torch.float)
    if thal_on:
        # частота коры → Pf: одна или linspace по строкам (калибровка: Pf ≈ 3.66 Гц при работающей SNr)
        tc = [float(x) for x in o.get("thal_ctx", "100").split(",")]
        ctx_hz = torch.linspace(tc[0], tc[-1], B) if len(tc) == 2 else torch.full((B,), tc[0])
        thal = bg_thal.Thal(B, nch, int(o.get("thal_n", 20)), sn, chan, is_d2, ctx_hz, DT, dev, gen)
        th_w = bg_thal.PRQ / bg_thal.U_TM          # вес на полный ресурс: спайк отдаёт U·x → PRQ при x = 1
        print(f"таламус Pf: {thal.n} клеток на канал, кора → Pf {tc} Гц, волокон Pf на MSN D1/D2 "
              f"{int(thal.nfib[~is_d2][0])}/{int(thal.nfib[is_d2][0])}, вес спайка × {bg_thal.PRQ:.2f}, "
              f"τ_rec {bg_thal.TAU_REC:.1f} мс", flush=True)
    steps_rest, steps_win = int(round(rest / DT)), int(round(WIN / DT))
    log = {k: [] for k in ("task", "open", "reward", "da", "g_mean", "msn_hz", "credit", "g_da", "g_agent")}
    dlog = o.get("dlog", "0") == "1"
    DA_SPAN = int(round(100.0 / DT))          # окно действия фазического DA (τ 20 мс → 5τ)
    # частота MSN в окне по каналу и типу: [nch, 2] (D1, D2) — проверка, спайкует ли NoGo в открытом канале
    grp = torch.stack([(chan == ch) & (is_d2 == d2) for ch in range(nch) for d2 in (False, True)]).float()  # [2nch, nC]
    # развёртка во времени (psth=1): бины 10 мс — D1/D2 по каналам (сумма спайков), SNr, Pf; начала окон
    PSTH_BIN = int(round(10.0 / DT))
    psth = {"on": False, "acc": torch.zeros(B, 4 * nch, device=dev), "k": 0, "bins": [], "win": []}
    t0 = time.time()
    # прогрев warm мс
    for _ in range(int(round(warm / DT))):
        if stde_on and task_bg:
            inject(torch.poisson(lam_bg))
        net_step()
    print(f"прогрев {time.time() - t0:.0f} с", flush=True)
    ar = torch.arange(B, device=dev)
    maint = torch.full((B,), -1, dtype=torch.long, device=dev)   # среда: буква последнего S (−1 — нет)
    reg = torch.full((B, nm), -1, dtype=torch.long, device=dev)  # полосы ПФК (костыль-регистры)
    trace = torch.zeros(B, nC, 3, device=dev)
    onehot = torch.zeros(B, 3, device=dev)
    th_log = []                               # [покой, окно открыт, окно закрыт] Гц Pf по пробам
    psth["on"] = o.get("psth", "0") == "1"
    for tr in range(trials):
        if thal_on:
            thal.n_spk.zero_()
        for j in range(steps_rest):
            c3 = None
            if stde_on and task_bg:
                c3 = torch.poisson(lam_bg)
                inject(c3)
            s = net_step()
            if stde_on and tr > 0 and "sweep" not in o:
                g = stde.step(g, c3, s[:, cells].float(),
                              phi_due if j == DA_DELAY else None).clamp(0.0, gmax)
            if dlog and stde_on and tr > 0 and j in (DA_DELAY, DA_DELAY + DA_SPAN):
                # разложение (dlog=1): вес групп [B, 2nch, 3] перед фазическим DA и через 100 мс после
                gm_ = torch.stack([g[:, (chan == ch) & (is_d2 == d2), :].mean(1) for ch in range(nch)
                                   for d2 in (False, True)], 1)
                if j == DA_DELAY:
                    g_before = gm_
                else:
                    log["g_da"].append((gm_ - g_before).cpu())
            if stde_on and tr > 0 and j == DA_DELAY:
                # кредит в момент дофамина: пригодности (пре→пост, пост→пре) синапсов задачи прошлой пробы,
                # среднее по клеткам D1/D2 канала [B, 2nch] — сравнение открытого и закрытого канала
                ep = stde.pos[ar, :, task] @ grp.T / grp.sum(1)
                en = stde.neg[ar, :, task] @ grp.T / grp.sum(1)
                log["credit"].append(torch.stack([ep, en], 0).cpu())
        if sir:
            # среда sir (sir2_env.go StepSIR, одна ячейка): S — только если хранить нечего, R — только если есть
            allowed = torch.stack([maint < 0, torch.ones_like(maint, dtype=torch.bool), maint >= 0], 1).float()
            task = torch.multinomial(allowed.cpu(), 1, generator=gen).squeeze(1).to(dev)
            letter = torch.where(task == 2, torch.full_like(task, -1), torch.randint(0, 4, (B,), generator=gen).to(dev))
        else:
            task = torch.randint(0, 3, (B,), generator=gen).to(dev)
        if stde_on:
            onehot = torch.nn.functional.one_hot(task, 3).float()
            lam = lam_task.expand(B, -1)
        else:
            rate = base[None, :] * g[ar, :, task]                       # [B, nC], Гц
            lam = rate * (DT * 1e-3)
        if thal_on:
            th_rest = thal.n_spk / thal.n / (rest / 1000.0)               # [B, nch] Гц
            thal.n_spk.zero_()
        n_msn = torch.zeros(B, nC, device=dev)
        psth["win"].append(psth["k"])
        if stde_on:
            stde.win = 1
        n_sn = torch.zeros(B, nch, device=dev)
        for _ in range(steps_win):
            c = torch.poisson(lam)
            if stde_on:   # учится только AMPA (как у авторов), NMDA — постоянный вес
                # активная задача — 25 Гц на синапс, прочие — фон 3 Гц (слабые входы окна у авторов)
                c3 = c[:, :, None] * onehot[:, None, :]
                if task_bg:
                    c3 = c3 + torch.poisson(lam_bg) * (1.0 - onehot[:, None, :])
                inject(c3)
            else:
                slot = (net.k + DELAY_STEPS) % net.D
                net.ring[slot, 0][:, cells] += (c * w_ampa).to(net.ring.dtype)
                net.ring[slot, 1][:, cells] += (c * w_nmda).to(net.ring.dtype)
            s = net_step()
            if stde_on and "sweep" not in o:
                g = stde.step(g, c3, s[:, cells].float()).clamp(0.0, gmax)
            n_msn += s[:, cells].float()
            for ch in range(nch):
                n_sn[:, ch] += s[:, sn[ch]].float().sum(1)
        sn_hz = n_sn / sn_n / (WIN / 1000.0)
        if thal_on:
            th_win = thal.n_spk / thal.n / (WIN / 1000.0)
            op_ = sn_hz < THRESHOLD
            th_log.append(torch.stack([th_rest.mean(1), (th_win * op_).sum(1) / op_.sum(1).clamp(min=1),
                                       (th_win * ~op_).sum(1) / (~op_).sum(1).clamp(min=1)], 1).cpu())   # [B, 3]
        if stde_on:
            stde.win = 0
        opened = sn_hz < THRESHOLD                                   # [B, 2]
        if "debug" in o:
            print("SNr каналов", sn_hz.tolist(), "MSN спайков", float(n_msn.sum()), flush=True)
        gate_sign = torch.where(opened[:, chan], 1.0, -0.7)          # [B, nC]
        ntr = gate_sign * n_msn                                      # метка пробы (вход задачи k = task)
        sgn = torch.where(is_d2[None, :], -1.0, 1.0)
        if sir:
            # вывод: открыт канал 1 → содержимое ячейки до записи этой пробы
            # вывод: открытые каналы вывода выдают содержимое своих полос до записи этой пробы;
            # верно — открыт хоть один и все выданные буквы = буква последнего S
            o_out = opened[:, nm:]
            agree = ((reg == maint[:, None]) | ~o_out).all(1)
            is_r = task == 2
            good = o_out.any(1) & agree
            r = torch.where(is_r, good.float(), torch.full_like(task, float("nan"), dtype=torch.float))
            m_bef = (reg[:, 0] >= 0).long()
            reg = torch.where(opened[:, :nm], letter[:, None], reg)  # запись: открыт канал полосы → буква пробы
            maint = torch.where(task == 0, letter, torch.where(is_r, torch.full_like(maint, -1), maint))
            m_aft = (reg[:, 0] >= 0).long()
            # дофамин только на R (награда — только на Recall, sir2.go ApplyReward)
            # предсказание обрезано PredRange (sir2.go #RWPred: 0.02–0.95, «single most important param! …
            # need penalty»; leabra rl.go ActFromGRWPred): снизу — ошибка всегда наказывается (DA ≤ −0.02),
            # сверху — верный ответ всегда подкрепляется (DA ≥ +0.05); у края V не учится дальше (DWtRW)
            pred = V[:, 2].clamp(p_lo, p_hi)
            da = torch.where(is_r, torch.nan_to_num(r) - pred, torch.zeros_like(pred))
            sat = ((V[:, 2] > p_hi) & (da > 0)) | ((V[:, 2] < p_lo) & (da < 0))
            V[:, 2] += alpha * torch.where(sat, torch.zeros_like(da), da)
            if td:
                da = torch.nan_to_num(r) + torch.where(is_r, 0.0, gamma * Vm[ar, m_aft]) - Vm[ar, m_bef]
                Vm[ar, m_bef] += alpha * da
            if stde_on:
                # фазический дофамин = скачок авторов (20) × ошибка предсказания; шум авторов DA_std 0.55
                # на пробу с дофамином (make_stde_pars.m); придёт через 150 мс после окна
                # шум авторов — разброс амплитуды события награды; на S/I (da=td) без шума: с долгим провалом (phasic=iino)
                # симметричный шум на каждой пробе давал провалы в 25 раз весомее скачков — NoGo рос от шума
                noise = torch.where(is_r, 0.55 * torch.randn(B, generator=gen).to(dev), torch.zeros_like(da))
                phi_due = torch.where((is_r | td) & ("nophasic" not in o), STDE.DA_PHASIC * da + noise,
                                      torch.zeros_like(da))
        if sir and not stde_on:
            # след PBWM (DWtMatrix, Decay 1): tr += ntr − min(1, |ntr|)·tr — у весов входа этой пробы
            t_old = trace[ar, :, task]
            trace[ar, :, task] = t_old + ntr - ntr.abs().clamp(max=1.0) * t_old
            # обучение по всем следам при дофамине
            mult = torch.where(is_d2[None, :, None] & (da[:, None, None] > 0) & (trace < 0), 0.1, 1.0)
            g = (g + lr * da[:, None, None] * sgn[:, :, None] * trace * mult).clamp(0.0, gmax)
        elif not sir:
            r = (opened == CORRECT.to(dev)[task]).all(1).float()
            da = r - V[ar, task]
            V[ar, task] += alpha * da
            # след PBWM: метка = pre_k · n_i, знак по тому, открылся ли канал клетки
            mult = torch.where(is_d2[None, :] & (da[:, None] > 0) & (ntr < 0), 0.1, 1.0)
            dg = lr * da[:, None] * sgn * ntr * mult
            g[ar, :, task] = (g[ar, :, task] + dg).clamp(0.0, gmax)
        log["task"].append(task.cpu()); log["open"].append(opened.cpu()); log["reward"].append(r.cpu())
        log["da"].append(da.cpu())
        log["msn_hz"].append((n_msn @ grp.T / grp.sum(1) / (WIN / 1000.0)).view(B, nch, 2).cpu())
        log["g_mean"].append(torch.stack([g[:, (chan == ch) & (is_d2 == d2), :].mean((0, 1)) for ch in range(nch)
                                          for d2 in (False, True)]).cpu())
        if dlog:
            log["g_agent"].append(torch.stack([g[:, (chan == ch) & (is_d2 == d2), :].mean(1) for ch in range(nch)
                                               for d2 in (False, True)], 1).cpu())     # [B, 2nch, 3]
        if (tr + 1) % 10 == 0:
            rr = torch.stack(log["reward"][-10:]).mean(0)
            tk = torch.stack(log["task"][-10:]); rw = torch.stack(log["reward"][-10:])
            if sir:
                op = torch.stack(log["open"][-10:]).float()
                per = " ".join(f"{TASKS[k]}: " + " ".join(f"{float(op[..., c][tk == k].mean()):.2f}" for c in range(nch)) + ";"
                               for k in range(3))
                rr = torch.nanmean(rw)
            else:
                per = " ".join(f"{TASKS[k]} {float(rw[tk == k].mean()):.2f}" for k in range(3))
            print(f"проба {tr + 1}: верно {float(rr.mean()):.2f} ({per}), SNr {float(sn_hz.mean()):.1f} Гц, "
                  f"{time.time() - t0:.0f} с", flush=True)
            if thal_on:
                tl = torch.stack(th_log[-10:]).mean(0)                       # [B, 3]
                if len(o.get("thal_ctx", "100").split(",")) == 2:
                    print("  Pf покой по строкам (кора→Pf Гц: Pf Гц): " + " ".join(
                        f"{float(c):.0f}:{float(r):.2f}" for c, r in zip(ctx_hz, tl[:, 0])), flush=True)
                tm = tl.mean(0).tolist()
                print(f"  Pf: покой {tm[0]:.2f} Гц, окно — открытый канал {tm[1]:.2f}, закрытый {tm[2]:.2f} Гц", flush=True)
            if stde_on:
                rt = (stde.e_pos.sum(0) / stde.e_neg.sum(0).clamp(min=1e-9)).tolist()
                rw = (stde.e_pos / stde.e_neg.clamp(min=1e-9)).tolist()
                sh = (stde.e_neg[1] / stde.e_neg.sum(0).clamp(min=1e-9)).tolist()
                gm = torch.stack(log["g_mean"][-1:]).view(nch, 2, 3).mean((0, 2)) / g0
                print(f"  STDE пре→пост/пост→пре: D1 {rt[0]:.2f} (покой {rw[0][0]:.2f}, окно {rw[1][0]:.2f}, доля окна "
                      f"{sh[0]:.2f}), D2 {rt[1]:.2f} (покой {rw[0][1]:.2f}, окно {rw[1][1]:.2f}, доля окна {sh[1]:.2f}); "
                      f"вес/g0: D1 {float(gm[0]):.3f}, D2 {float(gm[1]):.3f}", flush=True)
                stde.e_pos.zero_(); stde.e_neg.zero_()
    hz, op_all = torch.stack(log["msn_hz"]), torch.stack(log["open"])   # [T, B, nch, 2], [T, B, nch]
    for nm_, d2 in (("D1 (Go)", 0), ("D2 (NoGo)", 1)):
        h = hz[..., d2]
        print(f"MSN {nm_} в окне: открытый канал {float(h[op_all].mean()):.2f} Гц, "
              f"закрытый {float(h[~op_all].mean()):.2f} Гц; доля проб, где группа молчит "
              f"в открытом {float((h[op_all] == 0).float().mean()):.2f}", flush=True)
    if "sweep" in o:
        op = torch.stack(log["open"]).float().mean(0)   # [B, 2]
        for b in range(B):
            print(f"  g0 {float(g0s[b]):.3f}: открыт канал 0 {float(op[b, 0]):.2f}, канал 1 {float(op[b, 1]):.2f}")
    out = o.get("out")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        torch.save({k: torch.stack(v) for k, v in log.items() if v} | {"opts": o}, out + ".pt")
        if psth["on"]:
            torch.save({"bins": torch.stack(psth["bins"]), "win": psth["win"], "bin_ms": 10.0, "nch": nch,
                        "n_grp": grp.sum(1).cpu(), "sn_n": sn_n.cpu(), "thal_n": thal.n if thal_on else 0},
                       out + "_psth.pt")
        plot(out)


def plot(out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = torch.load(out + ".pt", weights_only=False)
    task, rew, opened, gm = d["task"], d["reward"], d["open"], d["g_mean"]
    T = rew.shape[0]
    k = 10
    sm = lambda x: torch.nn.functional.avg_pool1d(x[None, None].float(), k, 1)[0, 0]
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    ok = ~torch.isnan(rew)
    rz = torch.nan_to_num(rew)
    ax[0].plot(torch.arange(k - 1, T), sm(rz.sum(1) / ok.sum(1).clamp(min=1)), label="все", color="k")
    for i, name in enumerate(TASKS):
        m = ((task == i) & ok).float()
        if m.sum() == 0:
            continue
        frac = (rz * m).sum(1) / m.sum(1).clamp(min=1)
        ax[0].plot(torch.arange(k - 1, T), sm(frac), label=name)
    ax[0].set_ylabel("доля верных (окно 10 проб)")
    ax[0].set_ylim(0, 1.05)
    ax[0].legend()
    nch_p = opened.shape[2]
    for i, name in enumerate(TASKS):
        m = (task == i)
        for ch, ls in [(c, ("-", "--", ":", "-.")[c % 4]) for c in range(nch_p)]:
            f = (opened[:, :, ch] & m).float().sum(1) / m.float().sum(1).clamp(min=1)
            ax[1].plot(torch.arange(k - 1, T), sm(f), ls, label=f"{name}: канал {ch} открыт")
    ax[1].set_ylabel("доля открытий")
    ax[1].legend(fontsize=7, ncol=3)
    labels = [f"{'NoGo' if d2 else 'Go'} кан.{c}" for c in range(nch_p) for d2 in (False, True)]
    for j, lab in enumerate(labels):
        for i, name in enumerate(TASKS):
            ax[2].plot(gm[:, j, i], label=f"{lab} ← {name}")
    ax[2].set_ylabel("средний вес g")
    ax[2].set_xlabel("проба")
    ax[2].legend(fontsize=6, ncol=4)
    fig.suptitle("б3: ворота BG учатся по дофамину" + (f" — sir, полос {nch_p // 2} (каналы 0..{nch_p // 2 - 1} — запись, далее — вывод)"
                                                         if nch_p > 2 or "sir" in str(d["opts"]) else " (S → канал 0, I → ничего, R → канал 1)"))
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=90)
    print(out + ".png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
