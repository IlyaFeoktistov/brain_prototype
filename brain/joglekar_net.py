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

    def __init__(self, seed: int, device: str = "cuda", B: int = 1, cap_e: int = 64, groups: int = 0, lam: float = 0.0):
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
        # [стык, не у авторов] Содержание (Dehaene & Changeux 2005, https://doi.org/10.1371/journal.pbio.0030141: в каждой
        # зоне колонки под стимулы, дальние связи — между колонками одного стимула): E зоны делится на groups групп,
        # доля lam средней силы дальних E→E — «своё к своему» (та же группа других зон, вероятность p_s = lam·p·groups,
        # полный вес), остальное — случайно, как у авторов, с весом × (1 − lam). Средний вход клетки тот же.
        self.G, self.lam = groups, lam
        lr_ee = torch.zeros(N_AREA, N_AREA, dtype=torch.float64)       # полный вес дальних E→E [к, от]
        for a in range(N_AREA):
            for m in range(N_AREA):
                if m != a:
                    lr_ee[m, a] = MU_EE * (1.0 + ALPHA * h[m]) * f[m, a]
        if groups:
            if NE % groups:
                raise ValueError(f"Joglekar: {NE} E не делится на {groups} групп")
            for a in range(N_AREA):
                lr_e = (post_area != a) & post_e
                w[0, a] = torch.where(lr_e, w[0, a] * (1.0 - lam), w[0, a])
        self.w = w.float().to(dev)
        self.lr_ee = lr_ee.float().to(dev)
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
        torch.cuda.manual_seed(324823 + seed) if dev.type == "cuda" else torch.manual_seed(324823 + seed)   # шум шага
        self.V = VR + torch.rand(B, N, device=dev, generator=g) * (VT - VR)
        self.ref = torch.zeros(B, N, dtype=torch.long, device=dev)     # шагов рефрактерности осталось
        self.t = torch.zeros((), dtype=torch.long, device=dev)
        self.dropped = torch.zeros((), dtype=torch.long, device=dev)
        self.spk = torch.zeros(B, N, dtype=torch.bool, device=dev)
        self.CHUNK = 100                                               # шагов в записи CUDA Graph (10 мс)
        self.rec = torch.zeros(B, N_AREA, self.CHUNK, device=dev)      # спайки E по зонам за шаги записи
        self._graph = None
        self.tau = torch.where(self.is_e, TAU_E, TAU_I).float()
        self.mu = torch.where(self.is_e, MU_E, MU_I).float()
        self.inp = torch.zeros(B, N, device=dev)                       # внешний ток, мВ (как inputtoE1)
        # Brian2: свободна, когда timestep(t − lastspike) ≥ timestep(tref) — через 20 шагов; счётчик уменьшается в конце
        # шага, поэтому ставится 20 − 1.
        self.tref_steps = int(round(TREF / DT)) - 1
        # Скачков на пре с запасом: E — N·p = 5800 ± 72, берём +8σ; I — 2000·p = 200 ± 13.4, +8σ (недобор — хвост
        # пространства без связей, вероятность ~1e-15).
        self.L_E = -(-int(N * P_LOCAL + 8 * math.sqrt(N * P_LOCAL * (1 - P_LOCAL))) // 64) * 64
        self.L_I = -(-int((NE + NI) * P_LOCAL + 8 * math.sqrt((NE + NI) * P_LOCAL * (1 - P_LOCAL))) // 64) * 64
        self.k_hash = _h32(torch.arange(self.L_E, device=dev) + 0x2545F491)
        self.lr1p = math.log1p(-P_LOCAL)
        # Ёмкость выстреливших за шаг 0.1 мс: фон — ~7 E и ~7 I; зрительный поток на 150 Гц (5 зон) — ~120 E; I до 500 Гц
        # в 5 зонах — ~100. Сверх — dropped (сверка смотрит счёт).
        self.CAP_I = 256 * B
        # E — ~6000 мест на спайк: доставка 64 за шаг, излишек — в очередь (старшие первыми, задержка минус возраст:
        # время прихода то же, пока очередь моложе минимальной задержки 2 мс). Опоздавшие — счёт late.
        self.CAP_E, self.NEW_E, self.Q_E = cap_e * B, max(1024, cap_e) * B, 4096 * B
        self.q_id = torch.full((self.Q_E,), B * self.nE, dtype=torch.long, device=dev)
        self.q_age = torch.zeros(self.Q_E, dtype=torch.long, device=dev)
        self.late = torch.zeros((), dtype=torch.long, device=dev)
        self.ring = torch.zeros(self.D * B * N + self.L_E, device=dev)
        self.trash = self.D * B * N + torch.arange(self.L_E, device=dev)
        self.bn = torch.arange(B * N, device=dev)
        if groups:
            self.GS = NE // groups
            self.p_s = lam * P_LOCAL * groups
            if not 0.0 < self.p_s < 1.0:
                raise ValueError(f"Joglekar: p_s = {self.p_s} вне (0, 1)")
            sp = (N_AREA - 1) * self.GS
            self.L_S = -(-int(sp * self.p_s + 8 * math.sqrt(sp * self.p_s * (1 - self.p_s)) + 8) // 64) * 64
            self.lr1p_s = math.log1p(-self.p_s)
            self.k_hash_s = _h32(torch.arange(self.L_S, device=dev) + 0x7F4A7C15)
            self.grec = torch.zeros(B, N_AREA, groups, device=dev)     # спайки E по (зона, группа) с прошлого сброса

    def _deliver(self, spk: torch.Tensor, kind: int) -> None:
        """Доставка спайков в кольцо, формы постоянны (для CUDA Graph). Цели — геометрическими скачками по своему
        пространству постов (E: все N клеток; I: 2000 клеток своей зоны): скачок ~ Geom(p) — та же проводка Бернулли
        с p = 0.1, но на спайк ~6000 (I — ~200) мест вместо N. Скачок k и задержка связи — хэш (зерно, пре, k): связи
        постоянны. Выстреливших сверх ёмкости — счёт dropped."""

        N, D, B = self.N, self.D, self.B
        if kind == 0:
            flat, cap, L, space, n0, npre = spk[:, :self.nE].reshape(-1), self.CAP_E, self.L_E, N, 0, self.nE
            S = B * npre
            new = torch.nonzero_static(flat, size=self.NEW_E, fill_value=S).squeeze(1)
            self.dropped.add_((flat.sum() - self.NEW_E).clamp(min=0))
            ids = torch.cat([self.q_id, new])
            ages = torch.cat([self.q_age, torch.zeros_like(new)])
            # Очередь старше новых и упорядочена по возрасту — сжатие с сохранением порядка (без сортировки).
            keep = torch.nonzero_static(ids < S, size=ids.numel(), fill_value=ids.numel()).squeeze(1)
            ids = torch.cat([ids, ids.new_full((1,), S)])[keep]
            ages = torch.cat([ages, ages.new_zeros(1)])[keep]
            idx, age = ids[:cap], ages[:cap]
            rest_id, rest_age = ids[cap:cap + self.Q_E], ages[cap:cap + self.Q_E]
            self.dropped.add_((ids[cap + self.Q_E:] < S).sum())
            self.q_id.copy_(rest_id)
            self.q_age.copy_(torch.where(rest_id < S, rest_age + 1, 0))
        else:
            flat, cap, L, space, n0, npre = spk[:, self.nE:].reshape(-1), self.CAP_I, self.L_I, NE + NI, self.nE, N - self.nE
            idx = torch.nonzero_static(flat, size=cap, fill_value=B * npre).squeeze(1)
            age = torch.zeros_like(idx)
            self.dropped.add_((flat.sum() - cap).clamp(min=0))
        valid = idx < B * npre
        bb = (idx // npre).clamp(max=B - 1)
        pb = n0 + idx % npre
        key = _h32(self.salt[bb] ^ _h32(pb + 0x9E3779B9))                                 # [cap]
        u = _h32(key[:, None] ^ self.k_hash[None, :L])                                      # [cap, L]
        gap = (torch.floor(torch.log((u.float() + 0.5) * 2.0**-32) / self.lr1p) + 1).clamp(max=2**20).int()
        # Сумма скачков в два уровня (блоки по 64): длинная сумма по строке плохо делится между потоками карты.
        g3 = gap.view(gap.shape[0], -1, 64)
        inner = torch.cumsum(g3, 2)
        off = torch.cumsum(inner[:, :, -1], 1) - inner[:, :, -1]
        pos = (inner + off[:, :, None]).view(gap.shape[0], -1).long() - 1
        ok = (pos < space) & valid[:, None]
        v = pos.clamp(max=space - 1)
        a = self.area[pb][:, None]
        j = v if kind == 0 else torch.where(v < NE, a * NE + v, self.nE + a * NI + (v - NE))
        w = self.w[kind, a, j]
        u1 = (_h32(u ^ 0x68E31DA4).float() + 0.5) / 2**32
        u2 = _h32(u ^ 0x1B56C4E9).float() / 2**32
        z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
        m = self.dmean[a, j]
        d = torch.where(self.local[a, j], m, m * (1.0 + 0.1 * z))
        steps = torch.round(d / DT).long().clamp(1, D - 1) - age[:, None]
        self.late.add_(((steps < 1) & ok).sum())
        dst = (((self.t + steps.clamp(min=1)) % D) * B + bb[:, None]) * N + j
        # Пустые места — в L разных ячеек хвоста кольца (не в одну: атомарные сложения в один адрес идут очередью).
        dst = torch.where(ok, dst, self.trash[None, :L])
        self.ring.index_add_(0, dst.reshape(-1), torch.where(ok, w, 0.0).reshape(-1))
        if kind == 0 and self.G:
            self._deliver_content(key, valid, bb, pb, age)

    def _deliver_content(self, key, valid, bb, pb, age) -> None:
        """Дальние E→E «своё к своему»: та же группа во всех других зонах, Бернулли p_s скачками, полный вес."""

        N, D, B, GS = self.N, self.D, self.B, self.GS
        L = self.L_S
        u = _h32(key[:, None] ^ self.k_hash_s[None, :])
        gap = (torch.floor(torch.log((u.float() + 0.5) * 2.0**-32) / self.lr1p_s) + 1).clamp(max=2**20).int()
        g3 = gap.view(gap.shape[0], -1, 64)
        inner = torch.cumsum(g3, 2)
        off = torch.cumsum(inner[:, :, -1], 1) - inner[:, :, -1]
        pos = (inner + off[:, :, None]).view(gap.shape[0], -1).long() - 1
        space = (N_AREA - 1) * GS
        ok = (pos < space) & valid[:, None]
        v = pos.clamp(max=space - 1)
        a = self.area[pb][:, None]
        k = v // GS
        ap = k + (k >= a).long()                                   # зона цели (своя пропущена)
        grp = (pb % NE) // GS
        j = ap * NE + grp[:, None] * GS + v % GS
        w = self.lr_ee[ap, a]
        u1 = (_h32(u ^ 0x68E31DA4).float() + 0.5) / 2**32
        u2 = _h32(u ^ 0x1B56C4E9).float() / 2**32
        z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
        m = self.dmean[a, j]
        steps = torch.round(m * (1.0 + 0.1 * z) / DT).long().clamp(1, D - 1) - age[:, None]
        self.late.add_(((steps < 1) & ok).sum())
        dst = (((self.t + steps.clamp(min=1)) % D) * B + bb[:, None]) * N + j
        dst = torch.where(ok, dst, self.trash[None, :L])
        self.ring.index_add_(0, dst.reshape(-1), torch.where(ok, w, 0.0).reshape(-1))

    def _step(self) -> None:
        B, N = self.B, self.N
        free = self.ref == 0
        noise = torch.randn(B, N, device=self.dev)
        dv = (-(self.V - VR) + self.inp + self.mu) * (DT / self.tau) + SIGMA * math.sqrt(DT) / torch.sqrt(self.tau) * noise
        V = torch.where(free, self.V + dv, self.V)
        spk = (V > VT) & free
        # Кольцо — только плоское, по индексам: изменение через вид в графе torch.compile копирует всё кольцо на шаг.
        cells = (self.t % self.D) * (B * N) + self.bn
        arr = self.ring.index_select(0, cells).view(B, N)
        # Brian2: переменная клетки в рефрактерности только для чтения — пришедшие спайки не действуют (доставка после
        # порога: только что выстрелившие тоже рефрактерны). https://brian2.readthedocs.io/en/stable/user/refractoriness.html
        V = torch.where(free & ~spk, V + arr, V)
        self.ring.index_fill_(0, cells, 0.0)
        self.V.copy_(torch.where(spk, torch.full_like(V, VRESET), V))
        self.ref.copy_(torch.where(spk, torch.full_like(self.ref, self.tref_steps), (self.ref - 1).clamp(min=0)))
        self._deliver(spk, 0)
        self._deliver(spk, 1)
        # Запись: спайки E по зонам за шаг.
        e = spk[:, :self.nE].float().view(B, N_AREA, NE).sum(2)
        self.rec.index_copy_(2, (self.t % self.CHUNK).view(1), e.unsqueeze(2))
        if self.G:
            self.grec.add_(spk[:, :self.nE].float().view(B, N_AREA, self.G, self.GS).sum(3))
        self.spk.copy_(spk)
        self.t.add_(1)

    def run_chunk(self) -> None:
        """CHUNK шагов (CUDA Graph на собранном шаге; без CUDA — по шагу)."""

        if self.dev.type != "cuda":
            for _ in range(self.CHUNK):
                self._step()
            return
        if self._graph is None:
            step = torch.compile(self._step, dynamic=False)
            saved = {k: v.clone() for k, v in self._state().items()}
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    for _ in range(self.CHUNK):
                        step()
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(self.CHUNK):
                    step()
            for k, v in self._state().items():
                v.copy_(saved[k])
            self._graph = g
        self._graph.replay()

    def _state(self) -> dict:
        st = {"V": self.V, "ref": self.ref, "ring": self.ring, "t": self.t, "dropped": self.dropped, "rec": self.rec,
              "q_id": self.q_id, "q_age": self.q_age, "late": self.late}
        if self.G:
            st["grec"] = self.grec
        return st


def poprate(counts: np.ndarray, binsize_ms: int = 10) -> np.ndarray:
    """Как у авторов: спайки E зоны по 1 мс, окно 10 мс со сдвигом 1 мс, Гц на клетку. counts [29, мс]."""

    n = counts.shape[1] - binsize_ms + 1
    c = np.cumsum(np.pad(counts, ((0, 0), (1, 0))), axis=1)
    return (c[:, binsize_ms:binsize_ms + n] - c[:, :n]) * (1000.0 / binsize_ms / NE)


def run(seed: int, curr: float, area: int = 0, B: int = 1, device: str = "cuda", duration_ms: float = 550.0,
        on_ms: float = 300.0, dur_ms: float = 150.0, seizure_hz: float = 100.0, cap_e: int = 64):
    """Опыт consciousness.py: ток curr мВ в E зоны area с 300 по 450 мс; poprate [B, 29, 541] (None — судорога)."""

    net = JoglekarNet(seed, device, B, cap_e)
    chunk_ms = net.CHUNK * DT
    cells = slice(area * NE, (area + 1) * NE)
    per_ms = int(round(1.0 / DT))
    counts = []
    for c in range(int(round(duration_ms / chunk_ms))):
        t_ms = c * chunk_ms
        net.inp[:, cells] = curr if on_ms <= t_ms < on_ms + dur_ms else 0.0
        net.run_chunk()
        r = net.rec.view(B, N_AREA, -1, per_ms).sum(3)
        counts.append(r.clone())
        if float(r.mean()) * 1000 / NE > seizure_hz:
            print(f"  судорога на {t_ms + chunk_ms:.0f} мс (средняя E > {seizure_hz} Гц) — стоп; потеряно {int(net.dropped)}, "
                  f"опоздавших связей {int(net.late)}", flush=True)
            return None
    if int(net.dropped) or int(net.late):
        print(f"  потеряно спайков сверх ёмкости: {int(net.dropped)}, опоздавших связей: {int(net.late)}", flush=True)
    counts = torch.cat(counts, 2).cpu().numpy()
    return np.stack([poprate(c) for c in counts])
