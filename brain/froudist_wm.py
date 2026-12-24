"""
Распределённая рабочая память коры макаки (40 зон) с дофаминовыми воротами — перенос кода авторов на torch (GPU).

Froudist-Walsh, Bliss, Ding, …, Kennedy, Palomero-Gallagher, Wang (2021) Neuron 109:3500–3520,
https://doi.org/10.1016/j.neuron.2021.08.024. Код авторов (GPL-3.0): https://github.com/seanfw/dopamine-dist-wm,
Fig_2_3_5_Large_scale_visualWM_DA.ipynb (~/.brain/froudist_src); данные — FLN/SLN и иерархия (Markov et al. 2014),
шипики (Elston), плотность D1 (авторадиография авторов) — anatomical_data/.

[упрощение] Модель частот, не спайков: в каждой зоне избирательные возбуждающие популяции (сома + дендрит), PV
(на сому), SST (на дендрит своей популяции), VIP (тормозит SST); NMDA τ 60 мс, AMPA, GABA, адаптация, M-ток;
дальние связи — FLN^0.3 (нормированы по входу), поверхностные (SLN) — на E, глубокие — на I. Дофамин (da_rel) через
плотность D1 зоны усиливает NMDA, ослабляет PV → сома, усиливает SST → дендрит; высокий — открывает M-ток.
После стимула содержание держится в лобно-теменной коре секундами (рис. 2 авторов).

Обобщение [стык, не у авторов]: K избирательных популяций вместо 2 (слова). При K = 2 — ровно авторы. Общие цели
(PV — от всех E, SST_k — от «чужих» E, дендрит — «чужие» дальние) делят вклад «чужих» на K − 1, а PV — на K/2:
при равных частотах сумма входа та же, что у авторов.

Единицы: пА, Гц, с. Шаг Эйлера 0.5 мс, порядок обновления как у авторов (large_scale_da_model).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

SRC = Path.home() / ".brain" / "froudist_src"

# Параметры авторов (PARAMS, блокнот, ячейка 17); токи — пА.
P = dict(
    g_e_self=180.0, g_e_cross=0.0, g_pv_e=174.0, g_sst_e_self=43.5, g_sst_e_cross=43.5, g_vip_e=58.0,
    g_e_pv_min=-1.0, g_e_pv_max=-400.0, g_pv_self=-180.0, g_e_sst_min=-90.0, g_e_sst_max=-110.0, g_pv_sst=-170.0,
    g_vip_sst=-100.0, g_sst_vip=-50.0,
    tau_nmda=0.060, tau_ampa=0.002, tau_gaba=0.005, tau_gaba_dend=0.010, tau_adapt=0.1,
    gamma_nmda=1.282, gamma_gaba=2.0, gamma_ampa=5.0, ampa_frac_pv=0.2, ampa_frac=0.1, e_grad_min=0.45,
    std_noise=5.0, I_background_e=310.0, I_background_i=300.0, I_background_dend=30.0,
    c1=120.0, c2=136.24, c3=7.0, c4=0.0, c5=9.64, c6=20.0,
    g_adapt_e=-4.0, g_adapt_sst=-4.0, g_adapt_vip=-4.0,
    a_e=0.135, b_e=54.0, d_e=0.308, c_I_sst=0.132, c_I_vip=0.132, c_I_pv=0.330, r_0_sst=-33.0, r_0_vip=-33.0,
    r_0_pv=-95.0, b1=0.3, lr_e_self_dend=0.9, lr_e_cross_dend=0.1, lr_pv_e=0.31, lr_sst_e_self=0.22,
    lr_vip_e_self=0.47, lr_pv_e_fef=0.2, lr_sst_e_self_fef=0.1, lr_vip_e_self_fef=0.7,
    slope_d1occ=2.0, midpoint_d1occ=1.0, slope_nmda_da=10.0, midpoint_nmda_da=0.35, g_nmda_da=0.6,
    slope_m=14.0, midpoint_m=0.85, g_m=-500.0, mu_ee=1.45, mu_ie=2.24, stim_strength=100.0, da_rel=1.5,
    r_0_e=5.0, dt=0.0005,
)
LR_SCALE = 1000.0            # lr_targets авторов — в нА


def _sig(h, mid, slope):
    return 1.0 / (1.0 + np.exp(-slope * (h - mid)))


def load_anatomy():
    import scipy.io as sio

    d = SRC / "anatomical_data"
    sg = sio.loadmat(d / "beta_bin_hierarchy_subgraph.mat")
    sln, fln = sg["HierOrderedSLNsubgraph"].astype(np.float64), sg["HierOrderedFLNsubgraph"].astype(np.float64)
    areas = [str(r[0][0]) for r in sg["subgraph_hierarchical_order"]]
    d1 = sio.loadmat(d / "D1R_lyon_regions.mat")["D1R_lyon_regions_40"].astype(np.float64)
    spines = sio.loadmat(d / "spine_count_lyon_regions.mat")["spine_count_lyon_regions_40"].astype(np.float64)
    return sln, fln, areas, d1, spines


class FroudistWM:
    """Пачка B независимых копий; популяции [E_1..E_K сома, E_1..E_K дендрит, PV, SST_1..K, VIP_1..K]."""

    def __init__(self, K: int = 2, B: int = 1, device: str = "cuda", dtype=torch.float32, seed: int = 0,
                 params: dict | None = None, cross_full: bool = False):
        p = dict(P, **(params or {}))
        self.p, self.K, self.B = p, K, B
        self.dev, self.dt_s = torch.device(device), p["dt"]
        sln, fln, areas, d1, spines = load_anatomy()
        self.areas = areas
        A = self.A = len(areas)
        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype, device=self.dev)

        # Градиенты (prepare_connectivity).
        d1_occ = _sig(p["da_rel"], p["midpoint_d1occ"], p["slope_d1occ"])
        sg = (spines - spines.min()) / (spines - spines.min()).max()
        e_grad = p["e_grad_min"] + (1 - p["e_grad_min"]) * sg                       # [A, 1]
        d1g = np.squeeze(d1) - d1.min()
        d1g = d1g / d1g.max()                                                        # [A]
        nmda_da = 1 + p["g_nmda_da"] * _sig(d1_occ * d1g[:, None], p["midpoint_nmda_da"], p["slope_nmda_da"])
        e_pv_da = (p["g_e_pv_max"] + d1_occ * d1g * (p["g_e_pv_min"] - p["g_e_pv_max"])) / p["g_e_pv_min"]
        e_sst_da = (p["g_e_sst_min"] + d1_occ * d1g * (p["g_e_sst_max"] - p["g_e_sst_min"])) / p["g_e_sst_min"]
        m_da = _sig(d1_occ * d1g, p["midpoint_m"], p["slope_m"])[:, None]
        fs = fln ** p["b1"]
        fs = fs / fs.sum(1, keepdims=True)
        W_sup, W_deep = fs * sln, fs * (1 - sln)

        self.e_grad, self.nmda_da, self.m_da = t(e_grad), t(nmda_da), t(m_da)       # [A, 1]
        self.e_pv_da, self.e_sst_da = t(e_pv_da)[:, None], t(e_sst_da)[:, None]     # [A, 1]
        # Дальние к E (дендриты) и к I, токи на s_E: [A, A] — строки по цели.
        self.W_e = t(e_grad * p["mu_ee"] * W_sup)                                   # × nmda_da для NMDA
        self.W_i = t(p["mu_ie"] * e_grad * W_deep)
        fef = np.zeros((A, 1))
        for a in ("8m", "8l"):
            fef[areas.index(a)] = 1.0
        self.fef = t(fef)

        # Разбивка дальнего тока по целям для K популяций-источников (lr_targets авторов, обобщённые).
        # cross_full: каждое чужое слово тормозит (SST) и подпитывает дендрит в полную силу пары авторов — соревнование
        # слов как в паре; иначе вклад чужих делится на K − 1 (сумма входа как у авторов).
        cross = 1.0 / max(K - 1, 1)
        cross_inh = 1.0 if cross_full else cross        # только торможение: SST_k от чужих E
        eye = torch.eye(K, dtype=dtype, device=self.dev)
        off = 1.0 - eye
        self.lr_dend = (p["lr_e_self_dend"] * eye + p["lr_e_cross_dend"] * cross * off) * LR_SCALE   # [src, dst]
        pv_share = 2.0 / K

        def lr_i(pv, sst, vip):
            # [src K] → PV (1), SST_K, VIP_K
            return (torch.cat([torch.full((K, 1), pv * pv_share, dtype=dtype, device=self.dev),
                               sst * eye, vip * eye], 1) * LR_SCALE)
        self.lr_i = lr_i(p["lr_pv_e"], p["lr_sst_e_self"], p["lr_vip_e_self"])
        self.lr_i_fef = lr_i(p["lr_pv_e_fef"], p["lr_sst_e_self_fef"], p["lr_vip_e_self_fef"])

        # Местные связи [to, from] по популяциям; индексы.
        self.iE, self.iD = slice(0, K), slice(K, 2 * K)
        self.iPV, self.iS, self.iV = 2 * K, slice(2 * K + 1, 3 * K + 1), slice(3 * K + 1, 4 * K + 1)
        NP = self.NP = 4 * K + 1
        J = torch.zeros(NP, NP, dtype=dtype, device=self.dev)
        E, S, V, PV = list(range(K)), list(range(2 * K + 1, 3 * K + 1)), list(range(3 * K + 1, 4 * K + 1)), 2 * K
        for k in range(K):
            J[E[k], E[k]] = p["g_e_self"]
            for l in range(K):
                if l != k:
                    J[E[l], E[k]] = p["g_e_cross"] * cross
                    J[S[l], E[k]] = p["g_sst_e_cross"] * cross_inh
            J[PV, E[k]] = p["g_pv_e"] * pv_share
            J[S[k], E[k]] = p["g_sst_e_self"]
            J[V[k], E[k]] = p["g_vip_e"]
            # Имена авторов g_X_Y — «к X от Y» (J[to, from]).
            J[E[k], PV] = p["g_e_pv_min"]
            J[PV, S[k]] = p["g_pv_sst"] * pv_share
            J[V[k], S[k]] = p["g_vip_sst"]
            J[S[k], V[k]] = p["g_sst_vip"]
        J[PV, PV] = p["g_pv_self"]
        self.J_exc, self.J_gaba = J.clamp(min=0), J.clamp(max=0)
        ampa = torch.full((NP,), p["ampa_frac"], dtype=dtype, device=self.dev)
        ampa[PV] = p["ampa_frac_pv"]
        self.ampa, self.nmda = ampa, 1 - ampa
        g_adapt = torch.zeros(NP, dtype=dtype, device=self.dev)
        g_adapt[self.iE], g_adapt[self.iS], g_adapt[self.iV] = p["g_adapt_e"], p["g_adapt_sst"], p["g_adapt_vip"]
        g_m = torch.zeros(NP, dtype=dtype, device=self.dev)
        g_m[self.iE] = p["g_m"]
        self.adapt = g_adapt + g_m * self.m_da                                     # [A, NP]
        I0 = torch.zeros(NP, dtype=dtype, device=self.dev)
        I0[self.iE], I0[self.iD] = p["I_background_e"], p["I_background_dend"]
        I0[2 * K:] = p["I_background_i"]
        self.I0 = I0
        self.noise_on = torch.ones(NP, dtype=dtype, device=self.dev)
        self.noise_on[self.iD] = 0.0

        z = lambda: torch.zeros(B, A, NP, dtype=dtype, device=self.dev)
        self.R = z()
        self.R[:, :, self.iE] = p["r_0_e"]
        self.R[:, :, 2 * K:] = p["r_0_e"]
        self.s_nmda, self.s_ampa, self.s_gaba, self.s_gaba_d, self.s_adapt, self.I_noise = z(), z(), z(), z(), z(), z()
        self.I_ext = z()

    def fI(self, I):
        p, K = self.p, self.K
        r = torch.zeros_like(I)
        x = p["a_e"] * I[..., self.iE] - p["b_e"]
        r[..., self.iE] = x / (1 - torch.exp(-p["d_e"] * x))
        r[..., self.iPV] = (p["c_I_pv"] * I[..., self.iPV] + p["r_0_pv"]).clamp(min=0)
        r[..., self.iS] = (p["c_I_sst"] * I[..., self.iS] + p["r_0_sst"]).clamp(min=0)
        r[..., self.iV] = (p["c_I_vip"] * I[..., self.iV] + p["r_0_vip"]).clamp(min=0)
        return r

    def step(self, eta: torch.Tensor | None = None) -> None:
        p, K, dt = self.p, self.K, self.dt_s
        if eta is None:
            # Общий генератор (собственный в записи CUDA Graph требует регистрации): зерно — torch.manual_seed.
            eta = torch.randn(self.R.shape, device=self.dev, dtype=self.R.dtype)
        # Состояние — на месте (шаг пишется в CUDA Graph мозга: новые тензоры ломали бы перенос состояния).
        self.I_noise.copy_(self.I_noise - self.I_noise * (dt / p["tau_ampa"]) + eta * self.noise_on * (
            math.sqrt(p["tau_ampa"] * p["std_noise"] ** 2) * math.sqrt(dt) / p["tau_ampa"]))
        sE_n, sE_a = self.s_nmda[..., self.iE], self.s_ampa[..., self.iE]          # [B, A, K]
        # Дальние: к дендритам E (поверхностные), к I (глубокие; в FEF — своя разбивка).
        lr_n_e = torch.einsum("ij,bjk->bik", self.W_e * self.nmda_da, sE_n) @ self.lr_dend * self.nmda[self.iD]
        lr_a_e = torch.einsum("ij,bjk->bik", self.W_e, sE_a) @ self.lr_dend * self.ampa[self.iD]
        dn = torch.einsum("ij,bjk->bik", self.W_i, sE_n) * self.nmda_da
        da = torch.einsum("ij,bjk->bik", self.W_i, sE_a)
        lr_n_i = (dn @ self.lr_i) * (1 - self.fef) + (dn @ self.lr_i_fef) * self.fef
        lr_a_i = (da @ self.lr_i) * (1 - self.fef) + (da @ self.lr_i_fef) * self.fef
        lr_n_i = lr_n_i * self.nmda[2 * K:]
        lr_a_i = lr_a_i * self.ampa[2 * K:]
        I_lr = torch.zeros_like(self.R)
        I_lr[..., self.iD] = lr_n_e + lr_a_e
        I_lr[..., 2 * K:] = lr_n_i + lr_a_i
        # Местные.
        I_loc = (self.nmda * self.nmda_da * self.e_grad) * (self.s_nmda @ self.J_exc.T) \
            + (self.ampa * self.e_grad) * (self.s_ampa @ self.J_exc.T)
        I_gaba = self.s_gaba @ self.J_gaba.T
        I_gaba[..., self.iE] = I_gaba[..., self.iE] * self.e_pv_da
        I_gaba_d = p["g_e_sst_min"] * self.e_sst_da * self.s_gaba_d[..., self.iS]  # на дендрит E_k от SST_k
        # Дендрит → сома.
        I_exc_d = I_loc[..., self.iD] + I_lr[..., self.iD] + self.I0[self.iD] + self.I_ext[..., self.iD] \
            + self.I_noise[..., self.iD]
        beta = p["c5"] * torch.exp(-I_gaba_d / p["c6"])
        I_sd = p["c1"] * torch.tanh((I_exc_d + p["c3"] * I_gaba_d + p["c4"]) / beta) + p["c2"]
        I_tot = I_loc + I_gaba + self.I0 + self.I_ext + self.I_noise + I_lr + self.adapt * self.s_adapt
        I_tot[..., self.iE] = I_tot[..., self.iE] + I_sd
        r_new = self.R + dt * self.fI(I_tot) / p["tau_ampa"] - dt * self.R / p["tau_ampa"]
        r_new[..., self.iD] = 0.0
        self.R.copy_(r_new)
        E = self.R[..., self.iE]
        self.s_nmda[..., self.iE] += dt * (-self.s_nmda[..., self.iE] / p["tau_nmda"]
                                          + p["gamma_nmda"] * (1 - self.s_nmda[..., self.iE]) * E)
        self.s_ampa[..., self.iE] += dt * (-self.s_ampa[..., self.iE] / p["tau_ampa"] + p["gamma_ampa"] * E)
        Ir = self.R[..., 2 * K:]
        self.s_gaba[..., 2 * K:] += dt * (-self.s_gaba[..., 2 * K:] / p["tau_gaba"] + p["gamma_gaba"] * Ir)
        self.s_gaba_d[..., 2 * K:] += dt * (-self.s_gaba_d[..., 2 * K:] / p["tau_gaba_dend"] + p["gamma_gaba"] * Ir)
        self.s_adapt += dt * (-self.s_adapt / p["tau_adapt"] + self.R)
