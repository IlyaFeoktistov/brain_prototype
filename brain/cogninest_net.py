"""
Языковая кора Пульвермюллера на torch — перенос BPAM-o-CAL (12 зон: зрение V1–TO–AT, действие M1_L–PM_L–PF_L, слух
A1–AB–PB, артикуляция M1_i–PM_i–PF_i), реализация NEST: Carriere, Dobler, Plesser, Feledyn, Tomasello, Wennekers &
Pulvermüller 2026, Cogn Neurodyn 20:48, https://doi.org/10.1007/s11571-026-10415-5; код авторов
https://github.com/MaximeCarriere/cogninest (~/.brain/cogninest_src: src/felix_exc.cpp, felix_inh.cpp, abs_synapse.h,
training_testing/network/area.py, network_building.py, config/config_training.py). Прежняя реализация — Felix
(Garagnani, Wennekers & Pulvermüller 2008; Tomasello et al. 2018, https://doi.org/10.3389/fncom.2018.00088).

Слово — распределённый ансамбль: при учёбе одновременно звучат рисунки из 19 клеток в A1 (звук), M1_i (артикуляция)
и V1 или M1_L (значение: предмет или действие); правило Хебба с порогами (Artola–Bröcher–Singer) само выращивает
ансамбль по всем 12 зонам.

Клетки (шаг 0.5 мс, как у авторов, точное интегрирование):
  E: I = k1 (Jexc·I_exc + I_inh + k2 (U − ½) + I_e);  V ← P V + (1 − P) I  (τm 5);  спайк φ = [V − magic·ω ≥ θ];
     ω ← Pa ω + (1 − Pa) α φ (τ 20, α 0.01, magic 872, θ 0.18);  ω_e ← Pe ω_e + (1 − Pe) φ (τ 30) — след для учёбы.
  I (местная, одна на E): V ← P V + (1 − P) k1 Σ w·спайк E (5×5, гаусс σ 1.42, 0.295; τ 10); в E — −500·[V]₊.
  G (общая, одна на зону): то же от всех E зоны (вес 1, τ 24); в E — −65·[V]₊.
  Шум внешних зон (A1, V1, M1_L, M1_i): пуассон 10 Гц, вес 1 (×Jexc — один приход = спайк).
Задержки: E→E 1 мс (2 шага), остальные 0.5 мс (1 шаг). Связь E→E учится каждый шаг (abs_synapse.send — и на «ложные»
спайки): пост V > θ+ (0.15): пре ω_e > θpre (0.05) → +Δ (до 0.225), иначе −Δ; θ− (0.11) < V ≤ θ+ и пре ω_e > θpre → −Δ;
Δ 0.0006, нижняя граница 1e-8. Вес приходит изменённым (учёба до доставки).
"""

from __future__ import annotations

import math

import numpy as np
import torch

AREAS = ("V1", "TO", "AT", "PF_L", "PM_L", "M1_L", "A1", "AB", "PB", "PF_i", "PM_i", "M1_i")
EXTERNAL = ("A1", "V1", "M1_L", "M1_i")
SIDE = 25
N_AREA = SIDE * SIDE


class CogniNet:
    DT = 0.5
    # felix_exc (config_training.py поверх значений по умолчанию felix_exc.cpp)
    TAU_M, TAU_ADAPT, TAU_E = 5.0, 20.0, 30.0
    K1, K2, ALPHA, THRESH, MAGIC, JEXC = 0.01, 50.0, 0.01, 0.18, 872.0, 500.0
    TAU_INH, K1_INH, TAU_GLOB, K1_GLOB = 10.0, 1.0, 24.0, 1.0
    S_INH, S_GLOB = 500.0, 65.0
    PG_HZ = 10.0
    THETA_PRE, THETA_PLUS, THETA_MINUS, DELTA, W_MAX, W_MIN = 0.05, 0.15, 0.11, 0.0006, 0.225, 1e-8

    # Проводка (area.py, network_building.py): внутри зоны E→E p 0.15·g(σ 3.2), между зонами 0.13·g(σ 9) в своей
    # системе и 0.065 между системами, маска 19×19, края замкнуты; вес E→E ~ U(0.01, 0.1); E→I маска 5×5, p 1,
    # вес 0.295·g(σ 1.42); g(d) = exp(−d²/2σ²) без нормировки (nest.spatial_distributions.gaussian2D).
    WITHIN = [("V1", "TO"), ("V1", "AT"), ("TO", "AT"), ("PF_L", "PM_L"), ("PF_L", "M1_L"), ("PM_L", "M1_L"),
              ("A1", "AB"), ("A1", "PB"), ("AB", "PB"), ("PF_i", "PM_i"), ("PF_i", "M1_i"), ("PM_i", "M1_i")]
    CROSS = [("AT", "PF_L"), ("AT", "PB"), ("AT", "PF_i"), ("PF_L", "PB"), ("PF_L", "PF_i"), ("PB", "PF_i"),
             ("TO", "PF_L"), ("AT", "PM_L"), ("AB", "PF_i"), ("PB", "PM_i")]
    K_AREA, SIG_AREA, K_WITHIN, K_CROSS, SIG_BETWEEN, MASK = 0.15, 3.2, 0.13, 0.065, 9.0, 9
    W0 = (0.01, 0.1)
    EI_W, EI_SIG, EI_MASK = 0.295, 1.42, 2
    PATTERN = 19

    def __init__(self, ref: str | None = None, device="cuda", seed: int = 12, dtype=torch.float32,
                 side: int = SIDE, n_words: int = 12, overlap: bool = False, scale_density: bool = False,
                 glob_abs: bool = False):
        # scale_density — лист больше авторского с той же плотностью кода [стык, не у авторов]: рисунок слова — та же
        # доля зоны (19 / 625), общая тормозная — средняя частота зоны (вход × 625 / клеток), иначе на большом листе
        # рисунок вчетверо реже (вход клетки от рисунка ~0.2 вместо ~0.8) и торможение вчетверо сильнее.
        # glob_abs — при scale_density общая тормозная считает число клеток, как у авторов (без деления): по средней
        # частоте лист 50×50 загорается за 10 предъявлений (runs/cogni_ca_50_12dense_early.log, ~1400 кл. на зону).
        self.overlap = overlap
        self.scale_density = scale_density
        self.dev, self.dtype = torch.device(device), dtype
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.glob_in = 1.0
        if ref is None:
            self.side, self.na = side, side * side
            if scale_density:
                self.PATTERN = round(19 * self.na / N_AREA)
                self.glob_in = 1.0 if glob_abs else N_AREA / self.na
            self.n = len(AREAS) * self.na
            self._build(seed, n_words)
        else:
            self.side, self.na = SIDE, N_AREA
            self.n = len(AREAS) * N_AREA
            self._load(ref)
        h = self.DT
        self.pv, self.pa, self.pe = math.exp(-h / self.TAU_M), math.exp(-h / self.TAU_ADAPT), math.exp(-h / self.TAU_E)
        self.pi, self.pg = math.exp(-h / self.TAU_INH), math.exp(-h / self.TAU_GLOB)
        ext = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for a in EXTERNAL:
            i = AREAS.index(a)
            ext[i * self.na:(i + 1) * self.na] = True
        self.p_pg = ext.to(dtype) * (self.PG_HZ * h * 1e-3)
        self.I_e = torch.zeros(self.n, dtype=dtype, device=self.dev)
        self.learn = True
        self.reset()

    def _load(self, path: str) -> None:
        d = np.load(path)
        ex, inh, gl = d["exc_id"], d["inhibitory_neurons_id"], d["global_inhibition_id"]
        area_of = d["exc_area"]
        if list(d["areas"]) != list(AREAS):
            raise ValueError(f"порядок зон {list(d['areas'])}")
        # Номер E: зона × 625 + номер в зоне (по возрастанию id, как area.exc[neurons] у авторов).
        e_idx = np.empty(ex.max() + 1, np.int64)
        e_idx[:] = -1
        for a in range(len(AREAS)):
            ids = np.sort(ex[area_of == a])
            if len(ids) != N_AREA:
                raise ValueError(f"зона {AREAS[a]}: {len(ids)} E")
            e_idx[ids] = a * N_AREA + np.arange(N_AREA)
        i_idx = np.full(inh.max() + 1, -1, np.int64)
        for a in range(len(AREAS)):
            ids = np.sort(inh[d["inhibitory_neurons_area"] == a])
            i_idx[ids] = a * N_AREA + np.arange(N_AREA)
        g_area = {int(g): int(a) for g, a in zip(gl, d["global_inhibition_area"])}
        s, t, r, w, m = d["w_source"], d["w_target"], d["w_receptor"], d["w_weight"], d["w_model"]
        is_e = lambda x: (x < len(e_idx)) & (e_idx[np.minimum(x, len(e_idx) - 1)] >= 0)
        is_i = lambda x: (x < len(i_idx)) & (i_idx[np.minimum(x, len(i_idx) - 1)] >= 0)
        T = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=self.dev)
        ee = (m == "abs_synapse")
        self.ee_pre, self.ee_post = T(e_idx[s[ee]]), T(e_idx[t[ee]])
        self.ee_w = T(w[ee], self.dtype)
        ei = (m == "static_synapse") & is_e(s) & is_i(t)
        self.ei_pre, self.ei_post, self.ei_w = T(e_idx[s[ei]]), T(i_idx[t[ei]]), T(w[ei], self.dtype)
        # I → E — один к одному (проверка), G ↔ E — вся зона.
        ie = (m == "static_synapse") & is_i(s) & is_e(t)
        if not (np.all(i_idx[s[ie]] == e_idx[t[ie]]) and np.all(w[ie] == -self.S_INH)):
            raise ValueError("I → E не один к одному")
        ge = (m == "static_synapse") & np.isin(s, gl) & is_e(t)
        if not (np.all(w[ge] == -self.S_GLOB)
                and np.all(np.array([g_area[int(x)] for x in s[ge]]) == e_idx[t[ge]] // N_AREA)):
            raise ValueError("G → E не своей зоны")
        self.patterns = {k: torch.as_tensor(d[f"pattern_{k}"], device=self.dev)
                         for k in ("motor", "visual", "auditory", "articulatory")}

    def _build(self, seed: int, n_words: int) -> None:
        """Проводка по правилам авторов на листе side × side (клетка i — (i // side, i % side))."""

        S, na, dev = self.side, self.na, self.dev
        g = torch.Generator(device=dev).manual_seed(seed + 1)
        r = torch.arange(-self.MASK, self.MASK + 1, device=dev)
        dx, dy = torch.meshgrid(r, r, indexing="ij")
        dx, dy = dx.flatten(), dy.flatten()
        d2 = (dx * dx + dy * dy).to(torch.float64)
        cell = torch.arange(na, device=dev)
        cx, cy = cell // S, cell % S

        def sources(off_x, off_y):
            return (((cx[:, None] + off_x[None, :]) % S) * S + (cy[:, None] + off_y[None, :]) % S)   # [цель, смещение]

        src_all = sources(dx, dy)
        pre, post, w = [], [], []

        def connect(a_src: int, a_dst: int, k: float, sig: float) -> None:
            p = k * torch.exp(-d2 / (2 * sig * sig))
            hit = torch.rand(na, len(p), generator=g, device=dev, dtype=torch.float64) < p[None, :]
            t_idx, o_idx = hit.nonzero(as_tuple=True)
            pre.append(src_all[t_idx, o_idx] + a_src * na)
            post.append(t_idx + a_dst * na)
            w.append(torch.empty(len(t_idx), device=dev, dtype=torch.float64).uniform_(*self.W0, generator=g))

        idx = {a: i for i, a in enumerate(AREAS)}
        for a in AREAS:
            connect(idx[a], idx[a], self.K_AREA, self.SIG_AREA)
        for x, y in self.CROSS:
            connect(idx[x], idx[y], self.K_CROSS, self.SIG_BETWEEN)
            connect(idx[y], idx[x], self.K_CROSS, self.SIG_BETWEEN)
        for x, y in self.WITHIN:
            connect(idx[x], idx[y], self.K_WITHIN, self.SIG_BETWEEN)
            connect(idx[y], idx[x], self.K_WITHIN, self.SIG_BETWEEN)
        self.ee_pre, self.ee_post = torch.cat(pre), torch.cat(post)
        self.ee_w = torch.cat(w).to(self.dtype)
        # E → I: своя I в центре маски 5×5, вес по расстоянию.
        q = torch.arange(-self.EI_MASK, self.EI_MASK + 1, device=dev)
        qx, qy = torch.meshgrid(q, q, indexing="ij")
        qx, qy = qx.flatten(), qy.flatten()
        ew = self.EI_W * torch.exp(-(qx * qx + qy * qy).to(torch.float64) / (2 * self.EI_SIG ** 2))
        src = sources(qx, qy)
        pre_i, post_i, w_i = [], [], []
        for a in range(len(AREAS)):
            pre_i.append(src.flatten() + a * na)
            post_i.append(cell.repeat_interleave(len(qx)) + a * na)
            w_i.append(ew.repeat(na))
        self.ei_pre, self.ei_post = torch.cat(pre_i), torch.cat(post_i)
        self.ei_w = torch.cat(w_i).to(self.dtype)
        # Рисунки слов (create_pattern.py): по 19 клеток без перекрытий в каждой из 4 внешних зон.
        # overlap — рисунки слов независимы (случайные 19 клеток, перекрытия случайны): так помещается больше слов, чем
        # 625 / 19; у авторов без перекрытий.
        if n_words * self.PATTERN > na and not self.overlap:
            raise ValueError(f"{n_words} слов × {self.PATTERN} > {na} клеток зоны")
        self.patterns = {}
        for k in ("motor", "visual", "auditory", "articulatory"):
            if self.overlap:
                self.patterns[k] = torch.stack([torch.randperm(na, generator=g, device=dev)[:self.PATTERN]
                                                for _ in range(n_words)]).sort(1).values
            else:
                perm = torch.randperm(na, generator=g, device=dev)
                self.patterns[k] = perm[:n_words * self.PATTERN].view(n_words, self.PATTERN).sort(1).values

    def reset(self) -> None:
        z = lambda: torch.zeros(self.n, dtype=self.dtype, device=self.dev)
        self.V, self.om, self.om_e, self.Vi = z(), z(), z(), z()
        self.Vg = torch.zeros(len(AREAS), dtype=self.dtype, device=self.dev)
        self.buf_e = torch.zeros(2, self.n, dtype=self.dtype, device=self.dev)   # E→E: приход через 2 шага
        self.in_i = z()        # E→I на следующий шаг
        self.in_g = torch.zeros(len(AREAS), dtype=self.dtype, device=self.dev)
        self.in_pg = z()
        self.spk = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.inh_out = z()     # [V_I]₊ прошлого шага, приходит в E через 1 шаг
        self.glob_out = torch.zeros(len(AREAS), dtype=self.dtype, device=self.dev)
        self.t = 0

    def step(self) -> torch.Tensor:
        """Один шаг 0.5 мс. Возвращает спайки E (bool)."""

        slot = self.t % 2
        I_exc = self.buf_e[slot] + self.in_pg
        self.buf_e[slot].zero_()
        I_inh = -self.S_INH * self.inh_out - self.S_GLOB * self.glob_out.repeat_interleave(self.na)
        noise = self.K2 * (torch.rand(self.n, generator=self.gen, device=self.dev, dtype=self.dtype) - 0.5)
        I_tot = self.K1 * (I_exc * self.JEXC + I_inh + noise + self.I_e)
        self.V.mul_(self.pv).add_((1.0 - self.pv) * I_tot)
        phi = (self.V - self.MAGIC * self.om) >= self.THRESH
        phf = phi.to(self.dtype)
        self.om.mul_(self.pa).add_((1.0 - self.pa) * self.ALPHA * phf)
        self.om_e.mul_(self.pe).add_((1.0 - self.pe) * phf)
        # Тормозные: вход — спайки E прошлого шага (задержка 0.5 мс).
        self.Vi.mul_(self.pi).add_((1.0 - self.pi) * self.K1_INH * self.in_i)
        self.Vg.mul_(self.pg).add_((1.0 - self.pg) * self.K1_GLOB * self.in_g)
        self.inh_out = self.Vi.clamp(min=0.0)
        self.glob_out = self.Vg.clamp(min=0.0)
        # Доставка (после обновления всех клеток шага, как у NEST при min_delay = 1 шаг).
        if self.learn:
            pre_hi = self.om_e.index_select(0, self.ee_pre) > self.THETA_PRE
            vpost = self.V.index_select(0, self.ee_post)
            up = (vpost > self.THETA_PLUS) & pre_hi
            down = ((vpost > self.THETA_PLUS) & ~pre_hi) | ((vpost <= self.THETA_PLUS) & pre_hi & (vpost > self.THETA_MINUS))
            w = self.ee_w
            w.add_(torch.where(up & (w < self.W_MAX), self.DELTA, 0.0) - torch.where(down & (w > self.W_MIN), self.DELTA, 0.0))
            w.clamp_(min=self.W_MIN)
        sp = phf.index_select(0, self.ee_pre) * self.ee_w
        self.buf_e[slot].index_add_(0, self.ee_post, sp)      # прочитается через 2 шага (слот повторится)
        self.in_i = torch.zeros_like(self.in_i).index_add_(0, self.ei_post, phf.index_select(0, self.ei_pre) * self.ei_w)
        self.in_g = phf.view(len(AREAS), self.na).sum(1) * self.glob_in
        self.in_pg = (torch.rand(self.n, generator=self.gen, device=self.dev, dtype=self.dtype) < self.p_pg).to(self.dtype)
        self.spk = phi
        self.t += 1
        return phi

    def stim(self, area: str, cells: torch.Tensor | list[int] | None, amp: float = 500.0) -> None:
        a = AREAS.index(area)
        if cells is None:
            self.I_e[a * self.na:(a + 1) * self.na] = 0.0
            return
        idx = torch.as_tensor(cells, device=self.dev).long() + a * self.na
        self.I_e[idx] = amp

    def stim_off(self) -> None:
        self.I_e.zero_()

    def glob_v(self, area: str) -> float:
        return float(self.Vg[AREAS.index(area)])
