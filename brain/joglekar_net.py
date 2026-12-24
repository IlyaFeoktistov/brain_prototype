"""
Крупномасштабная спайковая модель коры макаки (29 зон) с «зажиганием» — перенос кода авторов на torch (GPU).

Joglekar, Mejias, Yang & Wang (2018) Neuron 98:222–234, https://doi.org/10.1016/j.neuron.2018.02.031.
Код авторов (Brian2): https://github.com/xjwanglab/JoglekarEtAl2018_Neuron, consciousness.py (рис. 7: вход
выше порога — лобные зоны вспыхивают целиком, «всё или ничего», как глобальное рабочее пространство Dehaene–Changeux;
сосед кода — rishimodel_generatefigs_spiking.py, rate == -6: вход в соматосенсорную зону 2, 6.9 — нет, 7.0 — есть).
Данные связей: FLN и расстояния между зонами (Markov et al. 2014), иерархия по SLN — файлы авторов
(efelenMatpython.mat, subgraphWiring29.mat, hierValspython.mat; ~/.brain/joglekar_src).

Сеть: в каждой зоне 1600 возбуждающих (E) и 400 тормозных (I) LIF; синапсы — скачок потенциала V += w (мВ).
Местные связи p = 0.1, задержка 2 мс; дальние — только от E (к E и к I других зон), p = 0.1, вес × FLN × (1 + α·h)
по иерархии цели h, задержка ~ N(расстояние / 3.5 мм/мс, 10%). Шум — белый, σ 3 мВ, Эйлер–Маруяма, шаг 0.1 мс.

Перенос по смыслу (не бит в бит): проводка процедурная — связь пары «пре → пост» и её задержка задаются хэшем от
номеров пары и зерна (та же постоянная случайная сеть Бернулли с p = 0.1 и нормальными задержками, что connect(p)
и np.random.normal у авторов, но без хранения ~2.6·10⁸ синапсов). Генераторы случайных чисел свои — сверка по
статистике (частоты, кривая зажигания), не по спайкам.

Порядок шага как в Brian2: состояние (вне рефрактерности) → порог → пришедшие спайки (V += w; в рефрактерности V только
для чтения — приход теряется) → сброс выстреливших.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

SRC = Path.home() / ".brain" / "joglekar_src"

DT = 0.1                     # мс, defaultclock Brian2
N_AREA = 29
K = 400                      # I на зону; E = 4K
NE, NI = 4 * K, K
VR, VRESET, VT = -70.0, -60.0, -50.0       # мВ
TAU_E, TAU_I, TREF = 20.0, 10.0, 2.0       # мс
SIGMA = 3.0                                # мВ
MU_E, MU_I = 14.2, 14.7                    # мВ, фоновый вход
P_LOCAL, P_LONG = 0.1, 0.1
ALPHA = 4.0                                # усиление по иерархии
D_LOCAL, SPEED = 2.0, 3.5                  # мс; мм/мс
W_EE, W_II, W_IE, W_EI = 0.01, 0.075, 0.075, 0.05      # мВ: местные E→E, I→I, E→I (omegaIEsp), I→E (omegaEIsp)
MU_EE, MU_IE = 0.05, 0.19 / 4                          # мВ: дальние E→E и E→I (× FLN)
AREAS = ['V1', 'V2', 'V4', 'DP', 'MT', '8m', '5', '8l', 'TEO', '2', 'F1', 'STPc', '7A', '46d', '10', '9/46v',
         '9/46d', 'F5', 'TEpd', 'PBr', '7m', '7B', 'F2', 'STPi', 'ProM', 'F7', '8B', 'STPr', '24c']

M32 = 0xFFFFFFFF


def _h32(x: torch.Tensor) -> torch.Tensor:
    """Целочисленное перемешивание 32 бит (lowbias32, C. Wellons) на int64 с маской."""

    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & M32
    return x ^ (x >> 16)


def load_data():
    import scipy.io as sio

    hier = sio.loadmat(SRC / "hierValspython.mat")["hierVals"].ravel().astype(np.float64)
    hier = hier / hier.max()
    fln = sio.loadmat(SRC / "efelenMatpython.mat")["flnMatpython"].astype(np.float64)   # [к, от]
    dist = sio.loadmat(SRC / "subgraphWiring29.mat")["wiring"].astype(np.float64)       # мм
    return hier, fln, dist


class JoglekarNet:
    """B независимых копий сети (зёрна seed + b) одной пачкой."""

    def __init__(self, seed: int, device: str = "cuda", B: int = 1):
        self.dev = dev = torch.device(device)
        self.B = B
        hier, fln, dist = load_data()
        self.N = N = N_AREA * (NE + NI)
        self.nE = N_AREA * NE
        idx = torch.arange(N)
        is_e = idx < self.nE
        self.area = torch.where(is_e, idx // NE, (idx - self.nE) // NI).to(dev)
        self.is_e = is_e.to(dev)
        # Вес и средняя задержка по (зона пре, тип пре) → пост: [2, 29, N] (0 — пре E, 1 — пре I); 0 — нет пути.
        h = torch.tensor(hier)
        f = torch.tensor(fln)
        post_area, post_e = self.area.cpu(), is_e
        w = torch.zeros(2, N_AREA, N, dtype=torch.float64)
        for a in range(N_AREA):
            same = post_area == a
            g_post = 1.0 + ALPHA * h[post_area]                      # усиление по иерархии цели
            # пре E: местные E→E, E→I; дальние E→E, E→I × FLN[цель, источник]
            loc = torch.where(post_e, W_EE, W_IE) * (1.0 + ALPHA * h[a])
            lr = torch.where(post_e, MU_EE, MU_IE) * g_post * f[post_area, a]
            w[0, a] = torch.where(same, loc, lr)
            # пре I: только местные I→E, I→I
            w[1, a] = torch.where(same, torch.where(post_e, -W_EI, -W_II), torch.zeros(()))
        self.w = w.float().to(dev)
        dmean = torch.tensor(dist) / SPEED                            # мс [к, от]
        dm = torch.zeros(N_AREA, N, dtype=torch.float64)
        for a in range(N_AREA):
            dm[a] = torch.where(post_area == a, torch.full((), D_LOCAL, dtype=torch.float64), dmean[post_area, a])
        self.dmean = dm.float().to(dev)
        self.local = (post_area[None, :] == torch.arange(N_AREA)[:, None]).to(dev)   # [29, N]
        self.D = int(math.ceil((float(dmean.max()) * 1.5) / DT)) + 2
        self.post = torch.arange(N, device=dev, dtype=torch.long)
        self.seed = seed
        self.salt = torch.tensor([_h32(torch.tensor(seed + b + 0x5EED)).item() for b in range(B)],
                                 dtype=torch.long, device=dev)
        g = torch.Generator(device=dev).manual_seed(324823 + seed)
        self.gen = g
        self.V = VR + torch.rand(B, N, device=dev, generator=g) * (VT - VR)
        self.ref = torch.zeros(B, N, dtype=torch.long, device=dev)     # шагов рефрактерности осталось
        self.ring = torch.zeros(self.D * B * N, device=dev)
        self.t = 0
        self.tau = torch.where(self.is_e, TAU_E, TAU_I).float()
        self.mu = torch.where(self.is_e, MU_E, MU_I).float()
        self.inp = torch.zeros(B, N, device=dev)                       # внешний ток, мВ (как inputtoE1)
        # Brian2: свободна, когда timestep(t − lastspike) ≥ timestep(tref) — через 20 шагов; счётчик уменьшается в конце
        # шага, поэтому ставится 20 − 1.
        self.tref_steps = int(round(TREF / DT)) - 1

    def _targets(self, b: torch.Tensor, pre: torch.Tensor, chunk: int = 256):
        """Доставка спайков пре (пачка b) в кольцо: связь — хэш (b, pre, post) < p, задержка — хэш → нормальная."""

        N, D = self.N, self.D
        pthr = int(P_LOCAL * 2**32)   # p местных и дальних одинаковы (0.1)
        for s in range(0, len(pre), chunk):
            pb, bb = pre[s:s + chunk], b[s:s + chunk]
            key = _h32(self.salt[bb] ^ _h32(pb + 0x9E3779B9))                         # [n]
            u = _h32(key[:, None] ^ self.post[None, :])                                 # [n, N]
            pe = (pb < self.nE).long()
            a = self.area[pb]
            w = self.w[1 - pe, a]                                                       # [n, N]
            i, j = ((u < pthr) & (w != 0)).nonzero(as_tuple=True)
            # задержка (только у существующих связей): местные — 2 мс; дальние — N(m, 0.1 m), Бокс — Мюллер из хэшей
            uc = u[i, j]
            u1 = (_h32(uc ^ 0x68E31DA4).float() + 0.5) / 2**32
            u2 = _h32(uc ^ 0x1B56C4E9).float() / 2**32
            z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
            ai = a[i]
            m = self.dmean[ai, j]
            d = torch.where(self.local[ai, j], m, m * (1.0 + 0.1 * z))
            steps = torch.round(d / DT).long().clamp(1, D - 1)
            dst = (((self.t + steps) % D) * self.B + bb[i]) * N + j
            self.ring.index_add_(0, dst, w[i, j])

    def step(self) -> torch.Tensor:
        B, N = self.B, self.N
        free = self.ref == 0
        noise = torch.randn(B, N, device=self.dev, generator=self.gen)
        dv = (-(self.V - VR) + self.inp + self.mu) * (DT / self.tau) + SIGMA * math.sqrt(DT) / torch.sqrt(self.tau) * noise
        self.V = torch.where(free, self.V + dv, self.V)
        spk = (self.V > VT) & free
        slot = self.t % self.D
        arr = self.ring[slot * B * N:(slot + 1) * B * N].view(B, N)
        # Brian2: переменная клетки в рефрактерности только для чтения — пришедшие спайки не действуют (доставка после
        # порога: только что выстрелившие тоже рефрактерны). https://brian2.readthedocs.io/en/stable/user/refractoriness.html
        self.V = torch.where(free & ~spk, self.V + arr, self.V)
        arr.zero_()
        self.V = torch.where(spk, torch.full_like(self.V, VRESET), self.V)
        self.ref = torch.where(spk, torch.full_like(self.ref, self.tref_steps), (self.ref - 1).clamp(min=0))
        b, pre = spk.nonzero(as_tuple=True)
        if len(pre):
            self._targets(b, pre)
        self.t += 1
        return spk


def poprate(counts: np.ndarray, binsize_ms: int = 10) -> np.ndarray:
    """Как у авторов: спайки E зоны по 1 мс, окно 10 мс со сдвигом 1 мс, Гц на клетку. counts [29, мс]."""

    n = counts.shape[1] - binsize_ms + 1
    c = np.cumsum(np.pad(counts, ((0, 0), (1, 0))), axis=1)
    return (c[:, binsize_ms:binsize_ms + n] - c[:, :n]) * (1000.0 / binsize_ms / NE)


def run(seed: int, curr: float, area: int = 0, B: int = 1, device: str = "cuda", duration_ms: float = 550.0,
        on_ms: float = 300.0, dur_ms: float = 150.0, seizure_hz: float = 100.0):
    """Опыт consciousness.py: ток curr мВ в E зоны area с 300 по 450 мс; poprate [B, 29, 541]."""

    net = JoglekarNet(seed, device, B)
    steps = int(round(duration_ms / DT))
    t_on, t_off = int(round(on_ms / DT)), int(round((on_ms + dur_ms) / DT))
    cells = slice(area * NE, (area + 1) * NE)
    per_ms = int(round(1.0 / DT))
    counts = torch.zeros(B, N_AREA, int(duration_ms), device=net.dev)
    acc = torch.zeros(B, N_AREA, device=net.dev)
    eidx = net.area[:net.nE]
    for t in range(steps):
        if t == t_on:
            net.inp[:, cells] = curr
        if t == t_off:
            net.inp[:, cells] = 0.0
        spk = net.step()
        acc.index_add_(1, eidx, spk[:, :net.nE].float())
        if (t + 1) % per_ms == 0:
            counts[:, :, t // per_ms] = acc
            acc.zero_()
        if (t + 1) % 100 == 0 and float(counts[:, :, max(0, t // per_ms - 9):t // per_ms + 1].mean()) * 1000 / NE > seizure_hz:
            print(f"  судорога на {t * DT:.0f} мс (средняя E > {seizure_hz} Гц) — стоп", flush=True)
            return None
    return np.stack([poprate(c) for c in counts.cpu().numpy()])
