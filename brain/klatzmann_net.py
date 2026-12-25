"""
Кора макаки 40 зонами с рецепторами NMDA/AMPA/GABA — «динамическая бифуркация» сознательного доступа; перенос кода
авторов на torch (пачка проб на GPU).

Klatzmann, Froudist-Walsh, Bliss, Theodoni, Mejías, Niu, Rapan, Palomero-Gallagher, Sergent, Dehaene & Wang (2025)
Cell Reports 44:115372, https://doi.org/10.1016/j.celrep.2025.115372. Код авторов (Brian2-единицы, numpy):
https://github.com/ulyssek/atoum (8cff5b8) — model_class.py (Model.run), template_kwargs.py (набор статьи),
final_notebooks/Figure 2 (опыт обнаружения: ток в V1 50 мс, шум 5 пА; попадание — 9/46d выше 20 Гц к 500 мс).
Данные: FLN/SLN (Markov et al. 2014) и число шипиков по зонам (иерархия) — файлы авторов; начальное состояние покоя —
их data/full_kwargs (get_full_kwargs). Всё — в ~/.brain/klatzmann/klatzmann_data.npz (выгрузка scripts/run_ref.py
из модели авторов, вместе с эталонными пробами).

Зона: две возбуждающие популяции E1, E2 (у авторов — выбор; ток стимула только в E1) и тормозная I. Синапсы — доля
открытых каналов s (NMDA τ 60 мс, AMPA 2 мс, GABA 5 мс), частота — пороговая функция тока (Abbott–Chance для E,
линейная с порогом для I), сглаженная τ_r 2 мс. Дальние связи — от E: вперёд (доля SLN) в E через AMPA, назад
(1 − SLN) в E и I, NMDA 80% (nu_fb_n); сила × z (шипики цели). Ток дальних — в пределах 0–300 пА, как у авторов.
Бдительность — добавочный ток E1 и E2 зон с номера 10 (compute_vigilance: «верхние 75%»).
Шаг Эйлера 0.5 мс; порядок шага — как у авторов (s → шум → токи → частоты; s и шум берут частоты прошлого шага).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

SRC = Path.home() / ".brain" / "klatzmann"
DATA = SRC / "klatzmann_data.npz"

# template_kwargs.py авторов (набор всех рисунков статьи); время — с, ток — пА, частота — Гц.
DT = 0.5e-3
TAU_R, TAU_A, TAU_G, TAU_N = 2e-3, 2e-3, 5e-3, 60e-3
GAMMA_N, GAMMA_A, GAMMA_G = 2 * 0.641, 2.0, 2.0
A_E, B_E, D_E = 0.5 * 0.27, 0.5 * 108.0, 2 * 0.154           # Гц/пА, Гц, с
G_I, C_1, C_0, R_0 = 4.0, 0.615, 177.0, 5.5
I_BG_E, I_BG_I = 329.4, 260.0
G_N, G_A = 1000.0, 10000.0
FLN_A, FLN_B = 1.2, 0.3
G_LR, G_LR_I = 1.5, 0.105
KAPPA, G_S = 0.90909, 0.484
Z_MIN, ZI_MIN = 0.6, 0.218
G_IE = 0.01
J_GEI, J_GII = -8800.0, -120.0
NU_FF_E, NU_FF_N, NU_FB_E, NU_FB_N = 1.0, 0.0, 0.015, 0.8
LR_MAX = 300.0
VIG_FROM = 10                                                  # compute_vigilance: vigilance_matrix[:, 10:]
PFC = "9/46d"                                                  # зона отчёта (Figure 2: pfc_area = 23)
HIT_HZ = 20.0


def load():
    d = np.load(DATA)
    return {k: d[k] for k in d.files}


class KlatzmannNet:
    """B независимых проб одной пачкой; состояние — [B, 40]."""

    def __init__(self, B: int = 1, device: str = "cuda", sigma: float = 0.0, dtype=torch.float64,
                 generator: torch.Generator | None = None):
        d = load()
        self.data = d
        self.areas = [str(a) for a in d["areas"]]
        self.n = n = len(self.areas)
        self.B, self.dev, self.dtype = B, torch.device(device), dtype
        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), device=self.dev, dtype=dtype)
        # normalize_fln: сжатие диапазона FLN (уравнение 11) и нормировка входа зоны на 1.
        with np.errstate(invalid="ignore", divide="ignore"):
            fln = FLN_A * d["fln"] ** FLN_B
            fln = np.nan_to_num((fln.T / np.nansum(fln, 1)).T)[:n, :n]
        sln = d["sln"][:n, :n]
        hier = d["hier"] / np.max(d["hier"])
        z = Z_MIN + hier * (1 - Z_MIN)
        zI = ZI_MIN + hier * (1 - ZI_MIN)
        self.fln = fln
        # compute_local_couplings (уравнения 7, 8, 10)
        self.j_ns = t(z * KAPPA * G_N * G_S)
        self.j_as = t(z * (1 - KAPPA) * G_A * G_S)
        self.j_nie = t(zI * G_IE * G_N)
        # compute_lr_couplings (уравнения 16–20): [к, от]
        w_e_n = fln * (sln * NU_FF_N * NU_FF_E + (1 - sln) * NU_FB_N * NU_FB_E)
        w_e_a = fln * (sln * (1 - NU_FF_N) * NU_FF_E + (1 - sln) * (1 - NU_FB_N) * NU_FB_E)
        w_i_n = fln * (sln * NU_FF_N * (1 - NU_FF_E) + (1 - sln) * NU_FB_N * (1 - NU_FB_E))
        w_i_a = fln * (sln * (1 - NU_FF_N) * (1 - NU_FF_E) + (1 - sln) * (1 - NU_FB_N) * (1 - NU_FB_E))
        self.w_e_n = t(G_LR * G_N * (z * w_e_n.T).T)
        self.w_e_a = t(G_LR * G_A * (z * w_e_a.T).T)
        self.w_i_n = t(G_LR_I * G_N * (zI * w_i_n.T).T)
        self.w_i_a = t(G_LR_I * G_A * (zI * w_i_a.T).T)
        self.sigma = sigma
        self.gen = generator
        self.vig_mask = torch.zeros(n, device=self.dev, dtype=dtype)
        self.vig_mask[VIG_FROM:] = 1.0
        self.reset()

    def reset(self) -> None:
        """Покой — начальное состояние авторов (их data/full_kwargs)."""

        d, B = self.data, self.B
        rep = lambda k: torch.as_tensor(d[k], device=self.dev, dtype=self.dtype).expand(B, self.n).clone()
        self.s1n, self.s2n = rep("init_s_1n_init"), rep("init_s_2n_init")
        self.s1a, self.s2a = rep("init_s_1a_init"), rep("init_s_2a_init")
        self.si = rep("init_s_i_init")
        self.r1, self.r2, self.ri = rep("init_r_init"), rep("init_r_init"), rep("init_ri_init")
        z = torch.zeros(B, self.n, device=self.dev, dtype=self.dtype)
        self.n1, self.n2, self.ni = z.clone(), z.clone(), z.clone()

    @staticmethod
    def f_e(i: torch.Tensor) -> torch.Tensor:
        x = A_E * i - B_E
        return x / (1 - torch.exp(-D_E * x))                   # уравнение 19 (в x = 0 — предел 1/D_E; у авторов nan)

    @staticmethod
    def f_i(i: torch.Tensor) -> torch.Tensor:
        return torch.relu(1 / G_I * (C_1 * i - C_0) + R_0)     # уравнение 20

    def step(self, ext1: torch.Tensor | float = 0.0, vigilance: torch.Tensor | float = 0.0, xi=None,
             ext_i: torch.Tensor | float = 0.0, ext2: torch.Tensor | float = 0.0) -> None:
        """Один шаг 0.5 мс. ext1/ext2/ext_i — внешний ток E1/E2/I, пА ([B, 40] или число); vigilance — ток бдительности
        (пА, в E1 и E2 зон с номера VIG_FROM); xi — (ξ1, ξ2, ξi) [B, 40] шума (иначе свой генератор)."""

        r1, r2, ri = self.r1.clone(), self.r2.clone(), self.ri.clone()
        s1n = self.s1n + DT * (-self.s1n / TAU_N + GAMMA_N * (1 - self.s1n) * r1)      # уравнение 3
        s2n = self.s2n + DT * (-self.s2n / TAU_N + GAMMA_N * (1 - self.s2n) * r2)
        s1a = self.s1a + DT * (-self.s1a / TAU_A + GAMMA_A * (1 - self.s1a) * r1)      # уравнение 4
        s2a = self.s2a + DT * (-self.s2a / TAU_A + GAMMA_A * (1 - self.s2a) * r2)
        si = self.si + DT * (-self.si / TAU_G + GAMMA_G * ri)                           # уравнение 5 (как у авторов)
        if xi is None:
            if self.sigma:
                xi = torch.randn(3, self.B, self.n, device=self.dev, dtype=self.dtype, generator=self.gen)
            else:
                xi = (0.0, 0.0, 0.0)
        k = self.sigma / math.sqrt(DT * TAU_A)
        # Состояние — на месте (copy_): шаг ложится в CUDA-граф мозга.
        self.n1.copy_(self.n1 + DT * (-self.n1 / TAU_A + xi[0] * k))                    # уравнение 14 (как у авторов)
        self.n2.copy_(self.n2 + DT * (-self.n2 / TAU_A + xi[1] * k))
        self.ni.copy_(self.ni + DT * (-self.ni / TAU_A + xi[2] * k))
        loc1 = self.j_ns * s1n + self.j_as * s1a + J_GEI * si
        loc2 = self.j_ns * s2n + self.j_as * s2a + J_GEI * si
        loci = self.j_nie * (s1n + s2n) + J_GII * si
        lr1 = (s1n @ self.w_e_n.T + s1a @ self.w_e_a.T).clamp(0.0, LR_MAX)
        lr2 = (s2n @ self.w_e_n.T + s2a @ self.w_e_a.T).clamp(0.0, LR_MAX)
        lri = ((s1n + s2n) @ self.w_i_n.T + (s1a + s2a) @ self.w_i_a.T).clamp(0.0, LR_MAX)
        vig = self.vig_mask * vigilance
        i1 = loc1 + lr1 + I_BG_E + self.n1 + vig + ext1
        i2 = loc2 + lr2 + I_BG_E + self.n2 + vig + ext2
        ii = loci + lri + I_BG_I + self.ni + ext_i
        self.r1.copy_(r1 + DT * (-r1 + self.f_e(i1)) / TAU_R)
        self.r2.copy_(r2 + DT * (-r2 + self.f_e(i2)) / TAU_R)
        self.ri.copy_(ri + DT * (-ri + self.f_i(ii)) / TAU_R)
        for dst, src in ((self.s1n, s1n), (self.s2n, s2n), (self.s1a, s1a), (self.s2a, s2a), (self.si, si)):
            dst.copy_(src)


def detection(cur: float, B: int = 200, device: str = "cuda", seed: int = 0, run_ms: float = 500.0,
              on_ms: float = 100.0, off_ms: float = 150.0, sigma: float = 5.0):
    """Опыт Figure 2: ток cur пА в E1 V1 при on < t ≤ off; r1 [шаги + 1, B, 40] и доля попаданий (9/46d > 20 Гц в конце)."""

    g = torch.Generator(device=device).manual_seed(seed)
    net = KlatzmannNet(B, device, sigma, generator=g)
    steps = int(round(run_ms * 1e-3 / DT))
    ext = torch.zeros(B, net.n, device=net.dev, dtype=net.dtype)
    rec = [net.r1.clone()]
    tt = np.linspace(0, run_ms * 1e-3, steps + 1)               # сетка времени авторов (set_time, set_stimulus)
    for k in range(1, steps + 1):
        ext[:, 0] = cur if on_ms * 1e-3 < tt[k] <= off_ms * 1e-3 else 0.0
        net.step(ext)
        rec.append(net.r1.clone())
    r1 = torch.stack(rec)
    hit = (r1[-1, :, net.areas.index(PFC)] > HIT_HZ).double().mean().item()
    return r1, hit
