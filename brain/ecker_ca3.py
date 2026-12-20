"""
CA3 Ecker et al. 2022 — острые волны, рябь и спонтанный повтор выученного (перенос с кода авторов).

Ecker, Bagi, Vértes, … , Káli (2022) eLife 11:e71850, https://doi.org/10.7554/eLife.71850 (клетки подогнаны под
записи срезов CA3 мыши). Код авторов: https://github.com/KaliLab/ca3net, scripts/spw_network.py (режим sym);
перенос — построчно, docs/transfer/ECKER_CA3_TRANSFER.md.

Сеть: 8000 пирамидных (PC) и 150 корзинчатых (BC) клеток AdExpIF; синапсы — двуэкспонентные проводимости с пиком,
нормированным к 1; PC → PC — матрица весов STDP авторов; фон — мшистые волокна, свой пуассон 15 Гц на каждую PC.
Интегрирование — как Brian2 «exponential_euler» авторов: на шаге уравнение линейно по своей переменной с
коэффициентами по текущему состоянию (экспонента AdExp — в свободном члене), шаг 0.1 мс.
"""

from __future__ import annotations

import math

import torch

DT = 0.1                         # мс, шаг Brian2 по умолчанию (у авторов не менялся)

N_PC, N_BC = 8000, 150
P_PC, P_BC = 0.1, 0.25           # вероятности связей PC → BC и BC → PC / BC → BC

# Синапсы: подъём / спад, мс (у авторов ссылки: Guzman 2016, Vyleta 2016, Bartos 2002, Lee 2014).
RISE = {"pc_e": 1.3, "pc_mf": 0.65, "pc_i": 0.3, "bc_e": 1.0, "bc_i": 0.25}
DECAY = {"pc_e": 9.5, "pc_mf": 5.4, "pc_i": 3.3, "bc_e": 4.1, "bc_i": 1.2}
# Задержки, мс: PC → PC 2.2 (Guzman 2016), BC → PC 1.1, PC → BC 0.9, BC → BC 0.6.
DELAY = {"pc_e": 2.2, "pc_i": 1.1, "bc_e": 0.9, "bc_i": 0.6}
E_EXC, E_INH = 0.0, -70.0        # мВ
RATE_MF = 15.0                   # Гц, мшистые волокна
# Веса, нС (sym, optimization/optimize_network.py авторов).
W_PC_I, W_BC_E, W_BC_I, W_PC_MF = 0.65, 0.85, 5.0, 19.15

# AdExpIF PC (переподогнано Szabolcs Káli): нС, мс, мВ, пА.
PC = dict(g_leak=4.31475791937223, tau_mem=41.7488927175169, v_rest=-75.1884554193901, v_reset=-29.738747396665072,
          theta=-24.4255910105977, t_ref=5.96326930945599, delta_t=4.2340696257631, a=-0.274347065652738,
          b=206.841448096415, tau_w=84.9358017225512)
BC = dict(g_leak=7.51454086502288, tau_mem=15.773412296065, v_rest=-74.74167987795019, v_reset=-64.99190523539687,
          theta=-57.7092044103536, t_ref=1.15622717832178, delta_t=4.58413312063091, a=3.05640210724374,
          b=0.916098931234532, tau_w=178.581099914024)


def peak_norm(rise: float, decay: float) -> float:
    """Множитель, нормирующий пик двуэкспонентной проводимости к 1 (как norm_* у авторов)."""

    tp = (decay * rise) / (decay - rise) * math.log(decay / rise)
    return 1.0 / (math.exp(-tp / decay) - math.exp(-tp / rise))


class Pop:
    """Популяция AdExpIF: v, w, рефрактерность; шаг — экспоненциальный Эйлер (как Brian2)."""

    def __init__(self, n: int, par: dict, device: torch.device):
        self.n, self.p = n, par
        self.cm = par["tau_mem"] * par["g_leak"]                 # пФ (мс · нС)
        self.th = par["theta"] + 5.0 * par["delta_t"]            # порог спайка авторов
        self.ref_steps = par["t_ref"] / DT
        self.v = torch.full((n,), par["v_rest"], device=device)
        self.w = torch.zeros(n, device=device)
        self.ref = torch.zeros(n, device=device)                 # оставшаяся рефрактерность, мс

    def step(self, g_e: torch.Tensor, g_i: torch.Tensor) -> torch.Tensor:
        p = self.p
        v, w = self.v, self.w
        # dv/dt = A + B·v: B = −(gL + gE + gI)/C, A = (gL·Er + gL·ΔT·exp((v−θ)/ΔT) − w + gE·E_e + gI·E_i)/C.
        expo = torch.exp(((v - p["theta"]) / p["delta_t"]).clamp(max=20.0))
        b_ = -(p["g_leak"] + g_e + g_i) / self.cm
        a_ = (p["g_leak"] * p["v_rest"] + p["g_leak"] * p["delta_t"] * expo - w + g_e * E_EXC + g_i * E_INH) / self.cm
        v_new = -a_ / b_ + (v + a_ / b_) * torch.exp(b_ * DT)
        # dw/dt = (a·(v − Er) − w)/τw — по старому v (Brian2 считает все переменные по состоянию начала шага).
        w_inf = p["a"] * (v - p["v_rest"])
        w_new = w_inf + (w - w_inf) * math.exp(-DT / p["tau_w"])
        free = self.ref <= 0.0
        # На месте (copy_): шаг повторяется CUDA-графом мозга, переприсваивание атрибута читало бы состояние захвата.
        v = torch.where(free, v_new, v)                          # «unless refractory»: v стоит
        ref = (self.ref - DT).clamp(min=0.0)
        spk = free & (v > self.th)
        self.v.copy_(torch.where(spk, torch.full_like(v, p["v_reset"]), v))
        self.w.copy_(w_new + spk.float() * p["b"])
        self.ref.copy_(torch.where(spk, torch.full_like(ref, p["t_ref"]), ref))
        return spk


class Syn:
    """Двуэкспонентная проводимость клеток: dg/dt = (x − g)/τr, dx/dt = −x/τd; спайк добавляет norm·w к x."""

    def __init__(self, n: int, kind: str, device: torch.device):
        self.g = torch.zeros(n, device=device)
        self.x = torch.zeros(n, device=device)
        self.tr, self.td = RISE[kind], DECAY[kind]
        self.norm = peak_norm(self.tr, self.td)
        self.kr, self.kd = math.exp(-DT / self.tr), math.exp(-DT / self.td)

    def step(self) -> None:
        # Точное решение линейной пары на шаге при x из начала шага (экспоненциальный Эйлер Brian2 по переменным).
        x0 = self.x.clone()
        self.g.copy_(x0 + (self.g - x0) * self.kr)
        self.x.mul_(self.kd)

    def add(self, val: torch.Tensor) -> None:
        self.x.add_(self.norm * val)


class Delay:
    """Кольцо спайков источника: задержка d шагов."""

    def __init__(self, n: int, steps: int, device: torch.device):
        self.buf = torch.zeros(steps, n, device=device)
        self.i = 0

    def push_pop(self, spk: torch.Tensor) -> torch.Tensor:
        out = self.buf[self.i].clone()
        self.buf[self.i] = spk.float()
        self.i = (self.i + 1) % self.buf.shape[0]
        return out


def _rand_csr(n_post: int, n_pre: int, p: float, w: float, g: torch.Generator, device) -> torch.Tensor:
    m = (torch.rand(n_post, n_pre, generator=g) < p).float() * w
    return m.to_sparse_csr().to(device)


class EckerCA3:
    def __init__(self, w_pc: torch.Tensor, device: torch.device, seed: int = 12345):
        """w_pc — плотная или разреженная [пре, пост] матрица весов PC → PC, нС (как wmx авторов)."""

        self.device = dev = device
        g = torch.Generator().manual_seed(seed)
        self.gen = torch.Generator(device=dev).manual_seed(seed + 1)
        self.pc, self.bc = Pop(N_PC, PC, dev), Pop(N_BC, BC, dev)
        self.pc_e, self.pc_mf, self.pc_i = Syn(N_PC, "pc_e", dev), Syn(N_PC, "pc_mf", dev), Syn(N_PC, "pc_i", dev)
        self.bc_e, self.bc_i = Syn(N_BC, "bc_e", dev), Syn(N_BC, "bc_i", dev)
        self.W_pp = w_pc.t().to_sparse_csr().to(dev) if not w_pc.is_sparse_csr else w_pc
        self.W_pi = _rand_csr(N_PC, N_BC, P_BC, W_PC_I, g, dev)     # BC → PC
        self.W_ip = _rand_csr(N_BC, N_PC, P_PC, W_BC_E, g, dev)     # PC → BC
        self.W_ii = _rand_csr(N_BC, N_BC, P_BC, W_BC_I, g, dev)     # BC → BC
        steps = {k: round(v / DT) for k, v in DELAY.items()}
        self.d_pp, self.d_ip = Delay(N_PC, steps["pc_e"], dev), Delay(N_PC, steps["bc_e"], dev)
        self.d_pi, self.d_ii = Delay(N_BC, steps["pc_i"], dev), Delay(N_BC, steps["bc_i"], dev)
        self.p_mf = RATE_MF * DT * 1e-3
        self.mf_extra = None                    # доп. вход мшистых [N_PC] частота, Гц (стык со словами)

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Порядок Brian2: обновление состояний → пороги/сброс → синапсы (с задержкой).
        for s in (self.pc_e, self.pc_mf, self.pc_i, self.bc_e, self.bc_i):
            s.step()
        spk_pc = self.pc.step(self.pc_e.g + self.pc_mf.g, self.pc_i.g)
        spk_bc = self.bc.step(self.bc_e.g, self.bc_i.g)
        pp = self.d_pp.push_pop(spk_pc)
        ip = self.d_ip.push_pop(spk_pc)
        pi = self.d_pi.push_pop(spk_bc)
        ii = self.d_ii.push_pop(spk_bc)
        # Без проверки «есть ли спайки»: она синхронизирует GPU на каждом шаге.
        self.pc_e.add((self.W_pp @ pp.unsqueeze(1)).squeeze(1))
        self.bc_e.add((self.W_ip @ ip.unsqueeze(1)).squeeze(1))
        self.pc_i.add((self.W_pi @ pi.unsqueeze(1)).squeeze(1))
        self.bc_i.add((self.W_ii @ ii.unsqueeze(1)).squeeze(1))
        p = self.p_mf if self.mf_extra is None else (RATE_MF + self.mf_extra) * DT * 1e-3
        mf = torch.rand(N_PC, generator=self.gen, device=self.device) < p
        self.pc_mf.add(mf.float() * W_PC_MF)
        return spk_pc, spk_bc
