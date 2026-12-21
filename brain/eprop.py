"""
e-prop (Bellec et al. 2020, Nat Commun 11:3625, https://doi.org/10.1038/s41467-020-17236-y) — перенос кода авторов
(github.com/IGITUGraz/eligibility_propagation, Figure_3_and_S7_e_prop_tutorials: models.EligALIF,
tutorial_evidence_accumulation_with_alif.py) на torch. Сверка — tools/eprop_bench.py, docs/transfer/EPROP_TRANSFER.md.

Сеть ALIF (часть клеток с адаптивным порогом), шаг 1 мс. Обучение онлайн, только вперёд во времени:
- у синапса i → j след пригодности e_ji(t) = ψ_j(t) (ε^v_i(t) − β_j ε^a_ji(t)) — из того, что знают пре и пост;
- у клетки j сигнал обучения L_j(t) — ошибка выхода через обратные веса (random e-prop: случайные B, Lillicrap 2016 —
  УПРОЩЕНИЕ: адресная ошибка клетке, у мозга не установлена);
- вес меняется по сумме L_j(t) · ē_ji(t) (ē — след, сглаженный постоянной выхода), как в hardcoded-варианте авторов
  (уравнения (4), (25) статьи). Регуляризация частоты — по несглаженному следу (как autodiff-вариант авторов).
"""

from __future__ import annotations

import math

import torch


class EpropALIF:
    """Рекуррентная сеть ALIF авторов (EligALIF) с онлайн-e-prop и выходом-считывателем (числа — по умолчанию авторов)."""

    def __init__(self, n_in: int, n_regular: int, n_adaptive: int, n_out: int, seed: int, device="cpu",
                 tau_v: float = 20.0, tau_a: float = 2000.0, thr: float = 0.6, n_ref: int = 5,
                 dampening: float = 0.3, tau_out: float = 20.0, feedback: str = "random"):
        g = torch.Generator().manual_seed(seed)
        self.dev = torch.device(device)
        n_rec = n_regular + n_adaptive
        self.n_in, self.n_rec, self.n_out = n_in, n_rec, n_out
        self.alpha = math.exp(-1.0 / tau_v)
        self.rho = math.exp(-1.0 / tau_a)
        beta_a = 1.7 * (1 - self.rho) / (1 - math.exp(-1.0 / tau_v))      # эвристика авторов
        self.beta = torch.cat([torch.zeros(n_regular), torch.full((n_adaptive,), beta_a)]).to(self.dev)
        self.thr, self.n_ref, self.damp = thr, n_ref, dampening
        self.kappa = math.exp(-1.0 / tau_out)
        self.w_in = (torch.randn(n_in, n_rec, generator=g) / math.sqrt(n_in)).to(self.dev)
        self.w_rec = (torch.randn(n_rec, n_rec, generator=g) / math.sqrt(n_rec)).to(self.dev)
        self.diag = torch.eye(n_rec, dtype=torch.bool, device=self.dev)
        lim = math.sqrt(6.0 / (n_rec + n_out))                                # glorot_uniform (tf.get_variable)
        self.w_out = ((torch.rand(n_rec, n_out, generator=g) * 2 - 1) * lim).to(self.dev)
        self.B = (torch.randn(n_rec, n_out, generator=g).to(self.dev) if feedback == "random" else None)

    def w_rec_eff(self) -> torch.Tensor:
        return self.w_rec.masked_fill(self.diag, 0.0)

    def run(self, x: torch.Tensor, window: int, target: torch.Tensor | None, reg_f0: float = 0.01,
            reg_c: float = 1.0, learn: bool = True):
        """
        x [B, T, n_in] — входные спайки; выход считается по последним window шагам (класс target [B]).
        Возвращает (логиты окна [B, window, n_out], спайки [B, T, n_rec], градиенты {in, rec, out} или None).
        """

        Bn, T, _ = x.shape
        dev, nr = self.dev, self.n_rec
        w_in, w_rec, w_out = self.w_in, self.w_rec_eff(), self.w_out
        v = torch.zeros(Bn, nr, device=dev)
        b = torch.zeros(Bn, nr, device=dev)
        z = torch.zeros(Bn, nr, device=dev)
        r = torch.zeros(Bn, nr, device=dev)
        fz = torch.zeros(Bn, nr, device=dev)
        rc = torch.zeros(Bn, nr, device=dev)                                   # счётчик рефрактерности для ψ
        psi_prev = torch.zeros(Bn, nr, device=dev)
        beta = self.beta
        if learn:
            ev_in = torch.zeros(Bn, self.n_in, device=dev)                     # ε^v входов (по пре)
            ev_rec = torch.zeros(Bn, nr, device=dev)
            ea_in = torch.zeros(Bn, self.n_in, nr, device=dev)                 # ε^a (пре × пост)
            ea_rec = torch.zeros(Bn, nr, nr, device=dev)
            eb_in = torch.zeros_like(ea_in)                                    # ē — след, сглаженный выходом
            eb_rec = torch.zeros_like(ea_rec)
            se_in = torch.zeros_like(ea_in)                                    # Σ_t e(t) — для регуляризации
            se_rec = torch.zeros_like(ea_rec)
            g_in = torch.zeros(self.n_in, nr, device=dev)
            g_rec = torch.zeros(nr, nr, device=dev)
            g_out = torch.zeros(nr, self.n_out, device=dev)
            ev_in_prev = ev_rec_prev = None
        logits, spikes = [], []
        for t in range(T):
            z_prev = z
            b = self.rho * b + z_prev
            v = self.alpha * v + x[:, t] @ w_in + z_prev @ w_rec - z_prev * self.thr
            vs = (v - (self.thr + beta * b)) / self.thr
            refr = r > 0
            z = ((vs > 0) & ~refr).float()
            r = (r + self.n_ref * z - 1).clamp(0, self.n_ref)
            fz = self.kappa * fz + (1 - self.kappa) * z
            spikes.append(z)
            lo = None
            if t >= T - window:
                lo = fz @ w_out
                logits.append(lo)
            if learn:
                rc = torch.where(z_prev > 0, torch.full_like(rc, self.n_ref - 1), (rc - 1).clamp(min=0))
                psi = self.damp / self.thr * (1 - vs.abs()).clamp(min=0) * (rc <= 0).float()
                # ε^a(t) = (ρ − β ψ(t−1)) ε^a(t−1) + ψ(t−1) ε^v(t−1); ε^v(t) = α ε^v(t−1) + пре(t).
                if ev_in_prev is not None:
                    k = (self.rho - beta * psi_prev)[:, None, :]
                    ea_in = k * ea_in + psi_prev[:, None, :] * ev_in_prev[:, :, None]
                    ea_rec = k * ea_rec + psi_prev[:, None, :] * ev_rec_prev[:, :, None]
                ev_in = self.alpha * ev_in + x[:, t]
                ev_rec = self.alpha * ev_rec + z_prev
                e_in = psi[:, None, :] * (ev_in[:, :, None] - beta * ea_in)
                e_rec = (psi[:, None, :] * (ev_rec[:, :, None] - beta * ea_rec)).masked_fill(self.diag, 0.0)
                eb_in = self.kappa * eb_in + (1 - self.kappa) * e_in
                eb_rec = self.kappa * eb_rec + (1 - self.kappa) * e_rec
                se_in += e_in
                se_rec += e_rec
                if lo is not None:
                    # Сигнал обучения: dE/dz̄ = (softmax − цель) · Bᵀ / (B · window) — кросс-энтропия, среднее окна.
                    err = (torch.softmax(lo, -1) - torch.nn.functional.one_hot(target, self.n_out).float()) / (Bn * window)
                    L = err @ (self.B if self.B is not None else w_out).T
                    g_in += torch.einsum("bj,bij->ij", L, eb_in)
                    g_rec += torch.einsum("bj,bij->ij", L, eb_rec)
                    g_out += fz.T @ err
                psi_prev, ev_in_prev, ev_rec_prev = psi, ev_in.clone(), ev_rec.clone()
        z_all = torch.stack(spikes, 1)
        grads = None
        if learn:
            # Регуляризация частоты авторов (simple): Σ_j c (⟨z_j⟩ − f0)², сигнал — 2c(⟨z_j⟩ − f0)/(B·T) по следу e.
            av = z_all.mean((0, 1))
            Lreg = 2 * reg_c * (av - reg_f0) / (Bn * T)
            g_in += torch.einsum("j,bij->ij", Lreg, se_in)
            g_rec += torch.einsum("j,bij->ij", Lreg, se_rec)
            grads = {"in": g_in, "rec": g_rec, "out": g_out}
        return torch.stack(logits, 1), z_all, grads


class Adam:
    """Adam как tf.train.AdamOptimizer (β1 0.9, β2 0.999, ε 1e-8) — оптимизатор авторов поверх градиентов e-prop."""

    def __init__(self, params: dict, lr: float):
        self.p, self.lr, self.t = params, lr, 0
        self.m = {k: torch.zeros_like(v) for k, v in params.items()}
        self.s = {k: torch.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict) -> None:
        self.t += 1
        lr_t = self.lr * math.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for k, g in grads.items():
            self.m[k].mul_(0.9).add_(0.1 * g)
            self.s[k].mul_(0.999).add_(0.001 * g * g)
            self.p[k].sub_(lr_t * self.m[k] / (self.s[k].sqrt() + 1e-8))
