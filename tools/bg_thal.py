"""
Таламус каналов для стенда BG (tools/bg_learn.py, thal=1): петля «SNr канала → Pf канала → MSN канала».

Функция петли — TELOS (Brown, Bullock & Grossberg 2004, https://doi.org/10.1016/j.neunet.2003.08.006,
гипотеза 7): таламус открытого канала возбуждает MSN своего канала — адресный учительский сигнал для следа
(у нас — пригодности STDE Gurney 2015). Путь: CM/Pf получает «массивную» ГАМК-проекцию GPi/SNr и иннервирует
стриатум, D1 и D2 (Smith et al. 2014, https://doi.org/10.3389/fnsys.2014.00005).

Клетка Pf — AdEx таламокортикальной клетки Destexhe 2009 (https://arxiv.org/abs/0809.0654, вид — модель):
C 1 мкФ/см² × 20000 мкм² = 200 пФ, g_L 0.05 мСм/см² → 10 нСм, E_L −60 мВ (= сброс), Δ 2.5 мВ, V_T −50 мВ,
a 40 нСм, b 0, τ_w 600 мс (отдача после торможения), рефрактерность 2.5 мс; спайк — V ≥ 0 мВ.
Синапсы — экспонента проводимости:
  - кора → Pf: возбуждение E 0 мВ, τ 5 мс, 6 нСм на спайк (Destexhe 2009, сеть: g_e 6 нСм, τ_e 5 мс);
    вход — пуассонов агрегат частоты ctx_hz (подбирается: Pf в стенде с работающей SNr ≈ 3.66 Гц —
    частота Pf крысы в покое, 3.66 ± 0.37 Гц, https://pubmed.ncbi.nlm.nih.gov/18823953/);
  - SNr → Pf: E −85 мВ, задержка 5 мс, τ 5 мс; одна клетка SNr своего канала на клетку Pf (Kumaravelu,
    Brocker & Grill 2016, ModelDB 206232, крыса — допущение ISSUES 44); заряд альфа-синапса авторов
    (пик 0.112·0.3 мСм/см² = 0.67·g_L при тех же удельных C и g_L у клетки Rubin & Terman) → экспонента
    той же площади: 0.67·10 нСм·e = 18.2 нСм.
Pf → MSN своего канала: n_D1 ≈ 84·0.371 = 31, n_D2 ≈ 84·0.260 = 22 волокон на MSN (84 глутаматных волокна
Humphries 2009 — агрегат Lindahl; доля таламических синапсов VGluT2/(VGluT1+VGluT2): D1 31.8/(31.8+53.9),
D2 21.4/(21.4+60.8), крыса, Huerta-Ocampo et al. 2014, https://doi.org/10.1007/s00429-013-0601-z).
Вес спайка — корковый × Pr·Q таламуса / Pr·Q коры = (0.72·7.4)/(0.42·6.8) ≈ 1.87 (мышь, срезы, Ding, Peterson
& Surmeier 2008, https://doi.org/10.1523/JNEUROSCI.0435-08.2008); депрессия Цодыкса U = Pr 0.72, τ_rec из
PPR 0.85 на 50 мс (там же): 1 − U·e^(−50/τ) = 0.85 → τ_rec ≈ 31.9 мс; NMDA × 2.66/1.60 (NMDA/AMPA Pf и коры,
мышь, Ellender et al. 2013, https://doi.org/10.1113/jphysiol.2012.245233). Синапсы Pf → MSN не учатся.
"""

from __future__ import annotations

import math

import torch

# AdEx TC (Destexhe 2009)
C_M, G_L, E_L, DELTA, V_T, A_W, B_W, TAU_W = 200.0, 10.0, -60.0, 2.5, -50.0, 40.0, 0.0, 600.0
V_PEAK, T_REF = 0.0, 2.5
E_EXC, TAU_EXC, W_CTX = 0.0, 5.0, 6.0
E_SNR, TAU_SNR, DELAY_SNR = -85.0, 5.0, 5.0
W_SNR = 0.67 * G_L * math.e          # нСм: та же площадь, что у альфа-синапса Kumaravelu (τ 5 мс)
PF_HZ = 3.66                          # частота Pf в покое, крыса
FRAC_TH = {False: 31.8 / (31.8 + 53.9), True: 21.4 / (21.4 + 60.8)}   # D1, D2
N_GLU = 84                            # глутаматных волокон агрегата Humphries 2009
PRQ = (0.72 * 7.4) / (0.42 * 6.8)     # вес спайка Pf относительно коры
U_TM = 0.72
TAU_REC = -50.0 / math.log(0.15 / U_TM)
NMDA_X = 2.66 / 1.60


class Thal:
    """Pf каналов: [B, nch, n] клеток AdEx; спайки SNr канала → торможение; спайки → MSN канала (агрегат)."""

    def __init__(self, B: int, nch: int, n: int, sn: list[torch.Tensor], chan: torch.Tensor, is_d2: torch.Tensor,
                 ctx_hz: torch.Tensor, dt: float, dev, gen: torch.Generator):
        """ctx_hz [B] — частота агрегата коры → Pf по строкам пачки (калибровка — разная по строкам)."""
        self.B, self.nch, self.n, self.dt, self.dev = B, nch, n, dt, dev
        sh = (B, nch, n)
        self.V = torch.full(sh, E_L, device=dev)
        self.w = torch.zeros(sh, device=dev)
        self.ge = torch.zeros(sh, device=dev)
        self.gi = torch.zeros(sh, device=dev)
        self.ref = torch.zeros(sh, device=dev)
        self.x = torch.ones(sh, device=dev)          # ресурс Цодыкса клетки Pf (общий для её синапсов на MSN)
        self.lam_ctx = (ctx_hz.to(dev) * dt * 1e-3)[:, None, None].expand(sh).contiguous()
        # SNr → Pf: каждой клетке Pf — одна случайная клетка SNr своего канала (индекс в общем векторе спайков)
        self.src_snr = torch.stack([sn[c][torch.randint(0, len(sn[c]), (n,), generator=gen).to(dev)]
                                    for c in range(nch)])                      # [nch, n]
        self.d_snr = int(round(DELAY_SNR / dt))
        self.buf = torch.zeros(self.d_snr + 1, B, nch, n, device=dev)
        self.kb = 0
        # Pf → MSN: матрица числа волокон [nch·n, nC] (волокна MSN — случайные клетки Pf его канала)
        nC = chan.numel()
        nfib = torch.where(is_d2, round(N_GLU * FRAC_TH[True]), round(N_GLU * FRAC_TH[False])).to(dev)
        M = torch.zeros(nch * n, nC, device=dev)
        for i0 in range(0, nC, 4096):
            idx = torch.arange(i0, min(nC, i0 + 4096), device=dev)
            k = int(nfib[idx].max())
            pick = torch.randint(0, n, (idx.numel(), k), generator=gen).to(dev)
            keep = (torch.arange(k, device=dev)[None, :] < nfib[idx, None]).float()
            rows = chan[idx, None] * n + pick
            M.index_put_((rows.flatten(), idx[:, None].expand(-1, k).flatten()), keep.flatten(), accumulate=True)
        self.M = M
        self.nfib = nfib.float()
        self.e_l = E_L
        self.dec_e, self.dec_i = math.exp(-dt / TAU_EXC), math.exp(-dt / TAU_SNR)
        self.n_spk = torch.zeros(B, nch, device=dev)

    def step(self, s_all: torch.Tensor) -> torch.Tensor:
        """s_all [B, N] — спайки сети этого шага. Возвращает вклад Pf на MSN [B, nC] (в долях спайка, U·x)."""
        # торможение SNr с задержкой
        self.buf[self.kb] = s_all[:, self.src_snr].float()
        self.kb = (self.kb + 1) % (self.d_snr + 1)
        self.gi = self.gi * self.dec_i + W_SNR * self.buf[self.kb]
        self.ge = self.ge * self.dec_e + W_CTX * torch.poisson(self.lam_ctx)
        V, w = self.V, self.w
        Ve = torch.minimum(V, torch.full_like(V, V_PEAK))
        dV = (-G_L * (V - E_L) + G_L * DELTA * torch.exp((Ve - V_T) / DELTA) - w
              - self.ge * (V - E_EXC) - self.gi * (V - E_SNR)) / C_M
        act = self.ref <= 0
        V = torch.where(act, V + self.dt * dV, torch.full_like(V, E_L))
        w = w + self.dt * (A_W * (V - E_L) - w) / TAU_W
        self.ref = (self.ref - self.dt).clamp(min=0.0)
        spk = V >= V_PEAK
        V = torch.where(spk, torch.full_like(V, E_L), V)
        w = w + B_W * spk.float()
        self.ref = torch.where(spk, torch.full_like(self.ref, T_REF), self.ref)
        self.V, self.w = V, w
        # Цодыкс (депрессия): выход спайка U·x, x −= U·x; восстановление к 1 с τ_rec
        self.x = self.x + (1.0 - self.x) * (self.dt / TAU_REC)
        sf = spk.float()
        out = sf * U_TM * self.x
        self.x = self.x - out
        self.n_spk += sf.sum(2)
        self.n_spk_step = sf.sum(2)
        return out.view(self.B, -1) @ self.M                                  # [B, nC]
