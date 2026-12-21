"""
Ядро памяти последовательностей Bouhadjar et al. 2022 (как brain/shtm.py) — без ветвлений Python и .item(), чтобы
жить внутри графа CUDA зоны мозга: доставка E → E по выстрелившим (не плотным умножением), пластичность stdsp — по
столбцам выстреливших пресинапсов и строкам постсинапсов (через d_ee), зрелость (P ≥ θ_P) — только у тронутых строк и
столбцов. Матрицы [N + 1, N + 1]: строка и столбец N — пустышка для дополнения списков выстреливших.
Сверка с brain/shtm.py — tools/shtm_bench.py core=1 (опыт авторов, набор I).
"""

from __future__ import annotations

import math

import torch

from brain.shtm import P as AUTHORS, psp_to_psc

MAX_FIRED = 256          # выстреливших E за подшаг 0.1 мс (больше — потеря, счёт dropped)


class SeqCore:
    def __init__(self, M: int, n_E: int, seed: int, device, p: dict | None = None):
        p = dict(AUTHORS, **(p or {}))
        self.p, self.dev = p, torch.device(device)
        dev = self.dev
        g = torch.Generator().manual_seed(seed)
        N = M * n_E
        self.N, self.M, self.nE = N, M, n_E
        dt = p["dt"]
        self.dt = dt
        r_e = p["tau_m"] / p["C_m"]
        r_i = p["inh_tau_m"] / p["inh_C_m"]
        self.J_EX = psp_to_psc(p["J_EX_psp"], p["tau_m"], p["tau_syn1"], r_e)
        self.J_EI = psp_to_psc(p["J_EI_psp"], p["tau_m"], p["tau_syn3"], r_e)
        self.J_IE = psp_to_psc(p["J_IE_psp"], p["inh_tau_m"], p["inh_tau_syn_ex"], r_i)
        # E → E: входящая степень K = p·N (у авторов p·M·n_E), без автапсов; [пост, пре] + пустышки.
        K = int(p["connection_prob"] * N)
        conn = torch.zeros(N + 1, N + 1, dtype=torch.bool)
        for i in range(N):
            cand = torch.randperm(N - 1, generator=g)[:K]
            conn[i, cand + (cand >= i).long()] = True
        self.conn = conn.to(dev)
        self.Pmin = ((torch.rand(N + 1, N + 1, generator=g) * (p["p_max"] - p["p_min"]) + p["p_min"]).to(dev)
                     * self.conn)
        self.Pm = self.Pmin.clone()
        self.mature = (self.Pm >= p["th_perm"]) & self.conn
        tm, t1, t2, t3, C = p["tau_m"], p["tau_syn1"], p["tau_syn2"], p["tau_syn3"], p["C_m"]
        A = torch.tensor([[-1 / tm, 1 / C, 0, 1 / C, 1 / C], [0, -1 / t1, 0, 0, 0], [0, 0, -1 / t2, 0, 0],
                          [0, 0, 1, -1 / t2, 0], [0, 0, 0, 0, -1 / t3]], dtype=torch.float64)
        self.PE = torch.linalg.matrix_exp(A * dt).float().to(dev)
        ti, ts, Ci = p["inh_tau_m"], p["inh_tau_syn_ex"], p["inh_C_m"]
        self.PI = torch.linalg.matrix_exp(torch.tensor([[-1 / ti, 1 / Ci], [0, -1 / ts]], dtype=torch.float64)
                                          * dt).float().to(dev)
        self.alpha_in = math.e / t2
        self.d_ee = round(p["d_ee"] / dt)
        self.k_x = math.exp(-dt / p["tau_plus"])
        self.tau_h = 440.0
        self.k_z = math.exp(-dt / self.tau_h)
        self.n_ref = round(p["t_ref"] / dt)
        self.n_ref_i = round(p["inh_t_ref"] / dt)
        self.n_dap = round(p["tau_dAP"] / dt)
        self.sub_of = torch.arange(N, device=dev) // n_E
        self.reset()

    def reset(self) -> None:
        N, M, dev = self.N, self.M, self.dev
        self.xe = torch.zeros(N, 5, device=dev)
        self.xi = torch.zeros(M, 2, device=dev)
        self.ref_e = torch.zeros(N, dtype=torch.long, device=dev)
        self.ref_i = torch.zeros(M, dtype=torch.long, device=dev)
        self.dap = torch.zeros(N, dtype=torch.long, device=dev)
        self.active = torch.zeros(N, dtype=torch.bool, device=dev)
        self.z = torch.zeros(N + 1, device=dev)
        self.x = torch.zeros(N + 1, device=dev)
        self.last_pre = torch.full((N + 1,), -1e9, device=dev)
        self.ring_idx = torch.full((self.d_ee, MAX_FIRED), N, dtype=torch.long, device=dev)
        self.ring_z = torch.zeros(self.d_ee, MAX_FIRED, device=dev)
        self.ring_t = torch.zeros(self.d_ee, device=dev)
        self.ie_prev = torch.zeros(M, device=dev)
        self.ei_prev = torch.zeros(M, device=dev)
        self.tick = torch.zeros((), dtype=torch.long, device=dev)
        self.t_ms = torch.zeros((), device=dev)
        self.dropped = torch.zeros((), dtype=torch.long, device=dev)

    def substep(self, ext: torch.Tensor, learn: bool, bias_pa: torch.Tensor | None = None):
        """Шаг 0.1 мс; ext [M] — внешние спайки подгрупп; bias_pa [N] — добавочный ток (толчок), пА за шаг (в I1)."""

        p, N = self.p, self.N
        # Состояние — только на месте (copy_): граф CUDA при повторе читает те же тензоры, переприсваивание теряет шаг.
        self.xe.copy_(self.xe @ self.PE.T)
        self.xi.copy_(self.xi @ self.PI.T)
        self.xe[:, 1] += ext.index_select(0, self.sub_of) * self.J_EX
        if bias_pa is not None:
            self.xe[:, 1] += bias_pa
        k = (self.tick % self.d_ee).view(1)
        arr = self.ring_idx.index_select(0, k).squeeze(0)                 # пресинапсы, выстрелившие d_ee назад
        self.xe[:, 2] += (self.mature[:N].index_select(1, arr).float().sum(1)) * p["Wmax"] * self.alpha_in
        self.xe[:, 4] += self.ei_prev.index_select(0, self.sub_of) * self.J_EI
        self.xi[:, 1] += self.ie_prev * self.J_IE
        i_d = self.xe[:, 3]
        start = (i_d > p["theta_dAP"]) & ~self.active
        going = self.active & (self.dap > 0)
        ending = self.active & (self.dap == 0)
        self.dap.copy_(torch.where(start, torch.full_like(self.dap, self.n_dap), torch.where(going, self.dap - 1, self.dap)))
        self.active.copy_((self.active | start) & ~ending)
        self.xe[:, 3] = torch.where(self.active, torch.full_like(i_d, p["I_p"]), torch.where(ending, 0.0 * i_d, i_d))
        self.z[:N] = self.z[:N] * self.k_z + start.float()
        free = self.ref_e == 0
        spk = free & (self.xe[:, 0] > p["V_th"])
        self.ref_e.copy_(torch.where(spk, torch.full_like(self.ref_e, self.n_ref), torch.where(free, self.ref_e, self.ref_e - 1)))
        hold = spk | ~free
        self.xe[:, 0] = torch.where(hold, 0.0 * self.xe[:, 0], self.xe[:, 0])
        self.xe[:, 3] = torch.where(hold, 0.0 * self.xe[:, 3], self.xe[:, 3])
        self.active.copy_(self.active & ~hold)
        self.dap.copy_(torch.where(hold, 0 * self.dap, self.dap))
        free_i = self.ref_i == 0
        spk_i = free_i & (self.xi[:, 0] > p["inh_V_th"])
        self.ref_i.copy_(torch.where(spk_i, torch.full_like(self.ref_i, self.n_ref_i),
                                     torch.where(free_i, self.ref_i, self.ref_i - 1)))
        self.xi[:, 0] = torch.where(spk_i | ~free_i, 0.0 * self.xi[:, 0], self.xi[:, 0])
        self.ie_prev.copy_(torch.zeros_like(self.ie_prev).index_add_(0, self.sub_of, spk.float()))
        self.ei_prev.copy_(spk_i.float())
        fired = torch.nonzero_static(spk, size=MAX_FIRED, fill_value=N).squeeze(1)
        self.dropped.add_((spk.sum() - MAX_FIRED).clamp(min=0))
        self.x.mul_(self.k_x)
        if learn:
            self._plastic(fired, k)
        # Кольцо: выстрелившие этого шага (доставка и потенциация через d_ee).
        self.ring_idx.index_copy_(0, k, fired.view(1, -1))
        self.ring_z.index_copy_(0, k, self.z.index_select(0, fired).view(1, -1))
        self.ring_t.index_copy_(0, k, self.t_ms.view(1))
        self.x.index_add_(0, fired, (fired < N).float())
        self.last_pre.index_copy_(0, fired, torch.where(fired < N, self.t_ms.expand_as(fired).float(),
                                                         self.last_pre.index_select(0, fired)))
        self.tick.add_(1)
        self.t_ms.add_(self.dt)
        return spk

    def _plastic(self, fired: torch.Tensor, k: torch.Tensor) -> None:
        p, N = self.p, self.N
        pm = p["Pmax"]
        # Потенциация и гомеостаз постсинапсов, выстреливших d_ee назад (строки), по следу пресинапсов на сейчас.
        post = self.ring_idx.index_select(0, k).squeeze(0)
        zp = self.ring_z.index_select(0, k).squeeze(0)
        t_post = self.ring_t.index_select(0, k)
        lag = t_post - self.last_pre + p["d_ee"]
        ok = ((lag > p["dt_min"]) & (lag < p["dt_max"])).float()                      # [N + 1] пресинапсы
        rows = self.Pm.index_select(0, post)
        dP = (p["lambda_plus"] * pm * self.x[None, :] + p["lambda_h"] * pm * (p["zt"] - zp)[:, None]) * ok[None, :]
        rows = torch.minimum(torch.maximum(rows + dP * self.conn.index_select(0, post),
                                           self.Pmin.index_select(0, post)), torch.full_like(rows, pm))
        rows = rows * self.conn.index_select(0, post)
        live = (post < N)[:, None]
        self.Pm.index_copy_(0, post, torch.where(live, rows, self.Pm.index_select(0, post)))
        self.mature.index_copy_(0, post, (self.Pm.index_select(0, post) >= p["th_perm"]) & self.conn.index_select(0, post))
        # Депрессия по столбцам выстреливших сейчас пресинапсов.
        cols = self.Pm.index_select(1, fired)
        cols = torch.maximum(cols - p["lambda_minus"] * pm * self.conn.index_select(1, fired).float(),
                             self.Pmin.index_select(1, fired)) * self.conn.index_select(1, fired)
        livec = (fired < N)[None, :]
        self.Pm.index_copy_(1, fired, torch.where(livec, cols, self.Pm.index_select(1, fired)))
        self.mature.index_copy_(1, fired, (self.Pm.index_select(1, fired) >= p["th_perm"]) & self.conn.index_select(1, fired))
