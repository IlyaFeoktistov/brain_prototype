"""
Память последовательностей на спайках — перенос Bouhadjar, Wouters, Diesmann & Tetzlaff 2022, «Sequence learning,
prediction, and replay in networks of spiking neurons», PLoS Comput Biol 18(6): e1010233,
https://doi.org/10.1371/journal.pcbi.1010233; код авторов — Zenodo 6929658 (~/.brain/bouhadjar_src: NEST 3.0, нейрон
nestml_models/iaf_psc_exp_nonlineardendrite.nestml, параметры experiments/sequence_learning_and_prediction/
parameters_space.py), правило синапса stdsp — уравнения (1)–(3) и таблицы 1–2 статьи.

Устройство: M подгрупп по n_E возбуждающих (элемент последовательности = подгруппа), на подгруппу одна тормозная
(победитель-забирает-всё: после ~ρ = 20 первых спайков гасит остальных). Возбуждающая клетка — интегратор с утечкой
и дендритом: вход E → E идёт на дендрит (альфа-ток τ 5 мс, задержка 2 мс); выше θ_dAP — плато I_dAP на τ_dAP
(дендритный спайк): клетка «предсказана», с внешним входом стреляет раньше прочих и выигрывает. Синапсы E → E —
прочность P (зрелость): вес W при P ≥ θ_P, иначе 0; P растёт по STDP (после пресинапса за Δt_min…Δt_max), падает на
каждом спайке пресинапса, рост сдерживается гомеостазом по частоте дендритных спайков клетки.

Счёт — сетка 0.1 мс, точные пропагаторы линейной части (как NEST), CPU или GPU.
"""

from __future__ import annotations

import math

import torch


def psp_to_psc(psp_mv: float, tau_m: float, tau_s: float, r_m: float) -> float:
    """Амплитуда тока (пА) для пика ПСП psp_mv у LIF с экспоненциальным током (helper.psp_max_2_psc_max авторов)."""

    return psp_mv / (r_m * tau_s / (tau_s - tau_m) * ((tau_m / tau_s) ** (-tau_m / (tau_m - tau_s))
                                                      - (tau_m / tau_s) ** (-tau_s / (tau_m - tau_s))))


# Параметры — experiments/sequence_learning_and_prediction/parameters_space.py авторов (набор I).
P = dict(
    M=6, n_E=150, pattern_size=20, connection_prob=0.2,
    C_m=250.0, tau_m=10.0, V_th=20.0, t_ref=10.0, tau_syn1=2.0, tau_syn2=5.0, tau_syn3=1.0,
    I_p=200.0, tau_dAP=60.0, theta_dAP=59.0,
    inh_C_m=250.0, inh_tau_m=5.0, inh_V_th=15.0, inh_t_ref=2.0, inh_tau_syn_ex=0.5,
    J_EX_psp=22.0, J_EI_psp=-40.0, J_IE_psp=1.2 * 15.0 / 20.0,
    convergence=5, p_min=0.0, p_max=8.0,
    th_perm=10.0, tau_plus=20.0, d_ee=2.0, lambda_plus=0.08, zt=1.0, lambda_h=0.014, lambda_minus=0.0015,
    Pmax=20.0, dt_min=4.0,
    DeltaT=40.0, DeltaT_seq=100.0, excitation_start=30.0, idend_record_time=8.0,
    dt=0.1,
)
P["Wmax"] = 1.1 * P["theta_dAP"] / P["convergence"]          # 12.98 пА — вес зрелого синапса
P["dt_max"] = 2 * P["DeltaT"]                                  # Δt_max = 2ΔT (таблица 2)


class SpikingTM:
    def __init__(self, p: dict | None = None, seed: int = 1, device: str = "cpu", tau_h: float | None = None):
        p = dict(P, **(p or {}))
        self.p, self.dev = p, torch.device(device)
        g = torch.Generator().manual_seed(seed)
        M, nE = p["M"], p["n_E"]
        N = M * nE
        self.N, self.M, self.nE = N, M, nE
        dt = p["dt"]
        self.dt = dt
        self.tau_h = tau_h if tau_h is not None else 440.0
        r_e = p["tau_m"] / p["C_m"]
        r_i = p["inh_tau_m"] / p["inh_C_m"]
        self.J_EX = psp_to_psc(p["J_EX_psp"], p["tau_m"], p["tau_syn1"], r_e)
        self.J_EI = psp_to_psc(p["J_EI_psp"], p["tau_m"], p["tau_syn3"], r_e)
        self.J_IE = psp_to_psc(p["J_IE_psp"], p["inh_tau_m"], p["inh_tau_syn_ex"], r_i)
        # E → E: фиксированная входящая степень K = p·N без автапсов и повторов (conn_dict_ee авторов).
        K = int(p["connection_prob"] * N)
        conn = torch.zeros(N, N, dtype=torch.bool)                 # [пост, пре]
        for i in range(N):
            cand = torch.randperm(N - 1, generator=g)[:K]
            cand = cand + (cand >= i).long()
            conn[i, cand] = True
        self.conn = conn.to(self.dev)
        self.Pmin = (torch.rand(N, N, generator=g) * (p["p_max"] - p["p_min"]) + p["p_min"]).to(self.dev) * self.conn
        self.Pm = self.Pmin.clone()                                # прочность, начально = Pmin (set_min_synaptic_strength)
        # Точные пропагаторы: возбуждающая [V, I1, y1, y2(дендрит), I3], тормозная [V, Iex].
        tm, t1, t2, t3, C = p["tau_m"], p["tau_syn1"], p["tau_syn2"], p["tau_syn3"], p["C_m"]
        A = torch.tensor([[-1 / tm, 1 / C, 0, 1 / C, 1 / C],
                          [0, -1 / t1, 0, 0, 0],
                          [0, 0, -1 / t2, 0, 0],
                          [0, 0, 1, -1 / t2, 0],
                          [0, 0, 0, 0, -1 / t3]], dtype=torch.float64)
        self.PE = torch.linalg.matrix_exp(A * dt).float().to(self.dev)
        ti, ts, Ci = p["inh_tau_m"], p["inh_tau_syn_ex"], p["inh_C_m"]
        Ai = torch.tensor([[-1 / ti, 1 / Ci], [0, -1 / ts]], dtype=torch.float64)
        self.PI = torch.linalg.matrix_exp(Ai * dt).float().to(self.dev)
        self.alpha_in = math.e / t2                                # вход альфа-ядра: y1 += w·e/τ (пик тока = w)
        self.reset()

    def reset(self) -> None:
        N, M, dev = self.N, self.M, self.dev
        self.xe = torch.zeros(N, 5, device=dev)
        self.xi = torch.zeros(M, 2, device=dev)
        self.ref_e = torch.zeros(N, dtype=torch.long, device=dev)
        self.ref_i = torch.zeros(M, dtype=torch.long, device=dev)
        self.dap = torch.zeros(N, dtype=torch.long, device=dev)    # шагов плато осталось
        self.active = torch.zeros(N, dtype=torch.bool, device=dev)
        self.z = torch.zeros(N, device=dev)                        # след дендритных спайков (τ_h)
        self.x = torch.zeros(N, device=dev)                        # след пресинапса (τ+)
        self.last_pre = torch.full((N,), -1e9, device=dev)         # время последнего спайка, мс
        self.d_ee = round(self.p["d_ee"] / self.dt)
        self.ring = torch.zeros(self.d_ee, N, device=dev)          # пресинаптические спайки E в пути к дендритам
        self.pending: list[tuple[int, torch.Tensor, torch.Tensor]] = []   # (шаг, постсинапс, z) — потенциация через d_ee
        self.ie_prev = torch.zeros(M, device=dev)                  # спайки E подгрупп прошлого шага → тормозные (0.1 мс)
        self.ei_prev = torch.zeros(M, device=dev)                  # спайки тормозных прошлого шага → E
        self.t_step = 0
        self.plastic = True

    def replay_mode(self) -> None:
        """Режим воспроизведения авторов (experiments/stimulus_timing_analysis/replay.py, helper.derived_parameters):
        порог сомы ×0.25 (5 мВ), порог дендрита ×0.7 (41.3 пА), вход E → I с ρ на n_E (тормозная — по всей подгруппе);
        внешний вход и вес зрелых синапсов — прежние. Плато одно поднимает клетку выше порога — цепочка идёт сама."""

        p = self.p
        p["V_th"] *= 0.25
        p["theta_dAP"] *= 0.7
        r_i = p["inh_tau_m"] / p["inh_C_m"]
        self.J_IE = psp_to_psc(1.2 * p["inh_V_th"] / self.nE, p["inh_tau_m"], p["inh_tau_syn_ex"], r_i)
        self.plastic = False

    def state(self) -> dict:
        return {"Pm": self.Pm.cpu(), "Pmin": self.Pmin.cpu(), "conn": self.conn.cpu()}

    def load(self, st: dict) -> None:
        self.Pm, self.Pmin, self.conn = (st[k].to(self.dev) for k in ("Pm", "Pmin", "conn"))

    @property
    def weights(self) -> torch.Tensor:
        return (self.Pm >= self.p["th_perm"]).float() * self.p["Wmax"] * self.conn

    def step(self, ext: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Шаг 0.1 мс; ext — [M] внешних спайков подгрупп (прибывают в этот шаг). Спайки E [N] и начала плато [N]."""

        p, dt = self.p, self.dt
        nE = self.nE
        t = self.t_step * dt
        # Линейная часть.
        self.xe = self.xe @ self.PE.T
        self.xi = self.xi @ self.PI.T
        # Пришедшие входы: внешний (I1), дендритный E → E (y1, задержка d_ee), тормозной (I3), E → I (Iex).
        if ext is not None:
            self.xe[:, 1] += ext.repeat_interleave(nE) * self.J_EX
        k = self.t_step % self.d_ee
        arr = self.ring[k]
        if bool(arr.any()):
            self.xe[:, 2] += (self.weights @ arr) * self.alpha_in
        self.xe[:, 4] += self.ei_prev.repeat_interleave(nE) * self.J_EI
        self.xi[:, 1] += self.ie_prev * self.J_IE
        # Дендритный спайк (обновление NESTML: порог по току дендрита, плато I_p на τ_dAP).
        i_d = self.xe[:, 3]
        start = (i_d > p["theta_dAP"]) & ~self.active
        going = self.active & (self.dap > 0)
        ending = self.active & (self.dap == 0)
        self.dap = torch.where(start, torch.full_like(self.dap, round(p["tau_dAP"] / dt)), self.dap)
        self.dap = torch.where(going, self.dap - 1, self.dap)
        self.active = (self.active | start) & ~ending
        self.xe[:, 3] = torch.where(self.active, torch.full_like(i_d, p["I_p"]), torch.where(ending, 0.0 * i_d, i_d))
        self.z.mul_(math.exp(-dt / self.tau_h)).add_(start.float())
        # Сома: порог и рефрактерность (на рефрактерности V = сброс, плато снято, ток дендрита 0).
        free = self.ref_e == 0
        spk = free & (self.xe[:, 0] > p["V_th"])
        self.ref_e = torch.where(spk, torch.full_like(self.ref_e, round(p["t_ref"] / dt)),
                                 torch.where(free, self.ref_e, self.ref_e - 1))
        hold = spk | ~free
        self.xe[:, 0] = torch.where(hold, 0.0 * self.xe[:, 0], self.xe[:, 0])
        self.xe[:, 3] = torch.where(hold, 0.0 * self.xe[:, 3], self.xe[:, 3])
        self.active = self.active & ~hold
        self.dap = torch.where(hold, 0 * self.dap, self.dap)
        # Тормозные.
        free_i = self.ref_i == 0
        spk_i = free_i & (self.xi[:, 0] > p["inh_V_th"])
        self.ref_i = torch.where(spk_i, torch.full_like(self.ref_i, round(p["inh_t_ref"] / dt)),
                                 torch.where(free_i, self.ref_i, self.ref_i - 1))
        self.xi[:, 0] = torch.where(spk_i | ~free_i, 0.0 * self.xi[:, 0], self.xi[:, 0])
        self.ie_prev = spk.float().view(self.M, nE).sum(1)
        self.ei_prev = spk_i.float()
        # Спайки E — в кольцо задержки к дендритам.
        self.ring[k] = spk.float()
        # Пластичность stdsp (уравнения (1)–(3)): след пресинапса, депрессия на пресинапсе, потенциация через d_ee.
        self.x.mul_(math.exp(-dt / p["tau_plus"]))
        if self.plastic:
            self._plasticity(spk, t)
        self.x.add_(spk.float())
        self.last_pre = torch.where(spk, torch.full_like(self.last_pre, t), self.last_pre)
        self.t_step += 1
        return spk, start

    def _plasticity(self, spk: torch.Tensor, t: float) -> None:
        p = self.p
        pm = p["Pmax"]
        if bool(spk.any()):
            pre = spk.nonzero(as_tuple=True)[0]
            # Депрессия: каждый спайк пресинапса j — P_ij −= λ− · Pmax (y_i = 1) у всех его постсинапсов.
            self.Pm[:, pre] -= p["lambda_minus"] * pm * self.conn[:, pre]
            self.pending.append((self.t_step + self.d_ee, spk.nonzero(as_tuple=True)[0], self.z[spk].clone(), t))
        # Потенциация и гомеостаз — в момент t_i + d_ee (по следу пресинапса на этот момент).
        while self.pending and self.pending[0][0] == self.t_step:
            _, post, z_post, t_post = self.pending.pop(0)
            lag = t_post - self.last_pre + p["d_ee"]               # до ближайшего предшествующего спайка пресинапса
            ok = ((lag > p["dt_min"]) & (lag < p["dt_max"])).float()     # [пре]
            dP = (p["lambda_plus"] * pm * self.x[None, :]
                  + p["lambda_h"] * pm * (p["zt"] - z_post)[:, None]) * ok[None, :]
            self.Pm[post] += dP * self.conn[post]
        self.Pm = torch.maximum(torch.minimum(self.Pm, torch.full_like(self.Pm, pm)), self.Pmin) * self.conn
