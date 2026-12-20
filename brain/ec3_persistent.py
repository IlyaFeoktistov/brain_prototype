"""Клетка стойкой активности энторинальной коры (слой III) — перенос Jochems & Yoshida 2015.

Jochems A, Yoshida M (2015) A robust in vivo-like persistent firing supported by a hybrid of intracellular and
synaptic mechanisms. PLoS ONE 10(4): e0123799, https://doi.org/10.1371/journal.pone.0123799; код авторов (NEURON):
https://github.com/atcjochems/In-vivo-like-persistent-firing-supported-by-a-hybrid-of-intracellular-and-synaptic-mechanisms
(~/.brain/jochems_src). Клетка — sPYb из TemplatePyramidalCell.hoc: один отсек (Pospischil et al. 2008), токи hh2
(HH_traub.mod), im (IM_cortex.mod), ical (IL_gutnick.mod), cad (cadecay_destexhe.mod), ican (ICAN_destexhe.mod).
Кальций спайков открывает CAN-ток, который закрывается за десятки секунд: после короткого сильного входа клетка
сама стреляет ~5 Гц (эталон: 0.3 нА × 200 мс → 5.2 Гц до конца 60 с; 0.15 нА × 200 мс — нет; гасит только
торможение ~3 с). У крыс так держат стимул клетки LEC III (Tahvildari et al. 2008, https://doi.org/10.1152/jn.00911.2007).

Интегрирование как в NEURON при dt 0.1 мс: ворота hh2 — точная экспонента при постоянном V, im/ical/ican/cad —
cnexp (экспонента к равновесию), мембрана — неявный Эйлер (secondorder 0).
"""

from __future__ import annotations

import math

import torch

DT = 0.1                     # мс, как у авторов
CELSIUS = 36.0
AREA_CM2 = math.pi * 96e-4 * 96e-4   # L = diam = 96 мкм, ~29000 мкм²
CM = 1.0                     # мкФ/см²
# Пассивный и токи (TemplatePyramidalCell.hoc), См/см² и мВ.
G_PAS, E_PAS = 1e-5, -70.0
E_K, E_NA = -100.0, 50.0
VTRAUB, G_NA, G_K = -55.0, 0.05, 0.005
G_M, TAUMAX_M = 3e-5, 1000.0
G_CAL, CAO = 1e-4, 2.0
DEPTH_UM, TAUR_CA, CAINF = 1.0, 1000.0, 2.4e-4
# E_CAN: в ICAN_destexhe.mod en = −20, но ток объявлен ионом «n» (USEION n READ en), и NEURON подставляет
# реверсию иона по умолчанию — 0 мВ (проверено h.finitialize: en 0.0); эталон авторов считался с 0.
G_CAN, E_CAN, BETA_CAN, CAC_CAN, TAUMIN_CAN = 8.67e-6, 0.0, 2e-5, 0.75e-3, 0.1
FARADAY, R_GAS = 96485.33212, 8.314462618   # как в NEURON 9 (CODATA 2018)
V_INIT = -84.0
SPIKE_MV = 0.0               # порог счёта спайка (APCount thresh 0)

# Реверсия Ca L-тока: IL_gutnick.mod не читает cai иона (USEION ca READ eca), а берёт свою константу cai = 0.24 мкМ
# (в .cpp cai_ical) — реверсия постоянна, не падает с накоплением Ca (сверено пошагово с fadvance).
CAREV = 1e3 * R_GAS * (CELSIUS + 273.15) / (2 * FARADAY) * math.log(CAO / 2.4e-4)

TADJ_HH = 3.0 ** ((CELSIUS - 36.0) / 10)
TADJ_M = 2.3 ** ((CELSIUS - 36.0) / 10)
TADJ_CAN = 3.0 ** ((CELSIUS - 22.0) / 10)


def _vtrap(x: torch.Tensor, y: float) -> torch.Tensor:
    small = (x / y).abs() < 1e-6
    return torch.where(small, y * (1 - x / y / 2), x / torch.expm1(torch.where(small, torch.ones_like(x), x / y)))


def _exp(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x < -100, torch.zeros_like(x), torch.exp(x.clamp(max=80)))


class EC3Cells:
    """Пачка клеток sPYb; step(i_na) — ток электрода/синапсов в нА на клетку, возвращает спайки (bool)."""

    def __init__(self, n: int, device, dtype=torch.float64):
        z = lambda v: torch.full((n,), v, device=device, dtype=dtype)
        self.v = z(V_INIT)
        self.m, self.h, self.n_ = z(0.0), z(0.0), z(0.0)        # hh2: INITIAL m = h = n = 0
        self.cai = z(CAINF)
        self.mm = z(0.0)                                          # im: INITIAL m = 0
        self.ml, self.hl = z(0.0), z(0.0)                         # ical: ворота не заданы в INITIAL → 0
        a2 = BETA_CAN * (self.cai / CAC_CAN) ** 2
        self.mc = a2 / (a2 + BETA_CAN)                            # ican: m = m_inf
        self.above = torch.zeros(n, dtype=torch.bool, device=device)
        # Доля CAN-тока под ацетилхолином (мускариновый M1 открывает CAN; атропин снимает стойкую стрельбу,
        # Egorov et al. 2002, https://doi.org/10.1038/nature01171). Эталон авторов — 1 (карбахол в срезе).
        self.ach = torch.ones(n, device=device, dtype=dtype)

    def step(self, i_na: torch.Tensor) -> torch.Tensor:
        v = self.v.clone()
        # hh2 (states(): точная экспонента при постоянном V)
        v2 = v - VTRAUB
        a, b = 0.32 * _vtrap(13 - v2, 4), 0.28 * _vtrap(v2 - 40, 5)
        tau, inf = 1 / (a + b) / TADJ_HH, a / (a + b)
        self.m.copy_(self.m + (1 - _exp(-DT / tau)) * (inf - self.m))
        a, b = 0.128 * _exp((17 - v2) / 18), 4 / (1 + _exp((40 - v2) / 5))
        tau, inf = 1 / (a + b) / TADJ_HH, a / (a + b)
        self.h.copy_(self.h + (1 - _exp(-DT / tau)) * (inf - self.h))
        a, b = 0.032 * _vtrap(15 - v2, 5), 0.5 * _exp((10 - v2) / 40)
        tau, inf = 1 / (a + b) / TADJ_HH, a / (a + b)
        self.n_.copy_(self.n_ + (1 - _exp(-DT / tau)) * (inf - self.n_))
        # im (cnexp)
        x = (v + 35)
        inf = 1 / (1 + torch.exp(-x / 10))
        tau = (TAUMAX_M / TADJ_M) / (3.3 * torch.exp(x / 20) + torch.exp(-x / 20))
        self.mm.copy_(inf + (self.mm - inf) * torch.exp(-DT / tau))
        # ical (cnexp: α(1-m) - βm → равновесие α/(α+β), τ 1/(α+β))
        am = 0.055 * _vtrap(-27 - v, 3.8)
        bm = 0.94 * torch.exp((-75 - v) / 17)
        ah = 0.000457 * torch.exp((-13 - v) / 50)
        bh = 0.0065 / (torch.exp((-15 - v) / 28) + 1)
        self.ml.copy_(am / (am + bm) + (self.ml - am / (am + bm)) * torch.exp(-DT * (am + bm)))
        self.hl.copy_(ah / (ah + bh) + (self.hl - ah / (ah + bh)) * torch.exp(-DT * (ah + bh)))
        # ican (cnexp, по cai прошлого шага)
        a2 = BETA_CAN * (self.cai / CAC_CAN) ** 2
        tau = (1 / (a2 + BETA_CAN) / TADJ_CAN).clamp(min=TAUMIN_CAN)
        inf = a2 / (a2 + BETA_CAN)
        self.mc.copy_(inf + (self.mc - inf) * torch.exp(-DT / tau))
        # Проводимости (См/см²) и неявный Эйлер мембраны.
        carev = CAREV
        g_na = G_NA * self.m ** 3 * self.h
        g_k = G_K * self.n_ ** 4 + G_M * self.mm
        g_ca = G_CAL * self.ml ** 2 * self.hl
        g_can = G_CAN * self.ach * self.mc ** 2
        i_ext = i_na * 1e-6 / AREA_CM2                            # нА → мА/см²
        g_tot = G_PAS + g_na + g_k + g_ca + g_can
        e_sum = G_PAS * E_PAS + g_na * E_NA + g_k * E_K + g_ca * carev + g_can * E_CAN
        k = DT * 1e3 / CM
        v_new = (v + k * (e_sum + i_ext)) / (1 + k * g_tot)
        # cad (derivimplicit): вход только внутрь; ica — ток из BREAKPOINT до шага V (nrn_cur → nrn_state)
        ica = g_ca * (v - carev)
        drive = (-1e4 * ica / (2 * FARADAY * DEPTH_UM)).clamp(min=0)
        self.cai.copy_((self.cai + DT * (drive + CAINF / TAUR_CA)) / (1 + DT / TAUR_CA))
        self.v.copy_(v_new)
        up = v_new >= SPIKE_MV
        spk = up & ~self.above
        self.above.copy_(up)
        return spk
