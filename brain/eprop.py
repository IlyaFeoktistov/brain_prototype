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
        x [B, T, n_in] — входные спайки. Цель — либо класс target [B] на последних window шагах (опыт авторов), либо
        target [B, T] — класс на каждом шаге, −1 — шаг без цели (window тогда не используется).
        Возвращает (логиты [B, window, n_out] либо [B, T, n_out], спайки [B, T, n_rec], градиенты {in, rec, out} или None).
        Кросс-энтропия — среднее по всем шагам с целью (как у авторов — среднее окна).
        """

        Bn, T, _ = x.shape
        per_step = target is not None and target.dim() == 2
        if per_step:
            n_lab = max(int((target >= 0).sum()), 1)
            lab_t = (target >= 0).any(0).tolist()                              # шаги с целью — без синхронизации в цикле
        else:
            n_lab = Bn * window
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
            if per_step or t >= T - window:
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
                tg = target[:, t] if per_step else target
                if lo is not None and (not per_step or lab_t[t]):
                    # Сигнал обучения: dE/dz̄ = (softmax − цель) · Bᵀ / n_lab — кросс-энтропия, среднее шагов с целью:
                    # «ожидал − пришло» у выхода.
                    has = (tg >= 0).float()[:, None]
                    err = (torch.softmax(lo, -1) - torch.nn.functional.one_hot(tg.clamp(min=0), self.n_out).float()) * has / n_lab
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


    def run_sum(self, x: torch.Tensor, target: torch.Tensor, reg_f0: float = 0.01, reg_c: float = 1.0,
                learn: bool = True, chunk: int = 128, state: dict | None = None):
        """
        То же, что run с целью по шагам [B, T], но градиент собран после прогона — ТОЧНО тот же (сверка
        tools/eprop_words.py check=1): веса меняются только в конце пачки, поэтому Σ_t L(t)·ē(t) = Σ_s e(s)·W(s), где
        W(s) = (1−κ) Σ_{t≥s} κ^{t−s} L(t) + L_reg — обратный фильтр сигнала обучения; e(s) = ψ(s)(ε^v(s) − β ε^a(s)), а
        Σ_s W ψ β ε^a — через обратную рекурсию R(r) = M(r+1) + (ρ − βψ(r+1)) R(r+1), M = ψW. Итог — одно умножение
        матриц ε^vᵀ · G вместо следов пре × пост на каждом шаге (у 1631 входа — ×20 по памяти).
        state — состояние сети на начало (v, b, z, r, rc, fz из прошлого вызова: кора живёт непрерывно, как зона в
        мозге); конечное — в self.last_state. Следы пригодности с прошлого вызова не переносятся (усечение по времени).
        Возвращает (логиты [B, T, n_out], спайки [B, T, n_rec], градиенты или None).
        """

        Bn, T, _ = x.shape
        dev, nr = self.dev, self.n_rec
        w_rec, beta = self.w_rec_eff(), self.beta
        # Вход всех шагов — кусками по времени (x может быть uint8: пачка 32 × 5.7 с × 1631 во float32 — 1.2 ГБ).
        I = torch.cat([x[:, t0:t0 + chunk].float() @ self.w_in for t0 in range(0, T, chunk)], 1)
        st = state or {}
        v, b, z, r, rc = (st[k].clone() if k in st else torch.zeros(Bn, nr, device=dev) for k in ("v", "b", "z", "r", "rc"))
        z0 = z.clone()
        zs = torch.empty(Bn, T, nr, device=dev)
        psis = torch.empty(Bn, T, nr, device=dev)
        for t in range(T):
            z_prev = z
            b = self.rho * b + z_prev
            v = self.alpha * v + I[:, t] + z_prev @ w_rec - z_prev * self.thr
            vs = (v - (self.thr + beta * b)) / self.thr
            z = ((vs > 0) & ~(r > 0)).float()
            r = (r + self.n_ref * z - 1).clamp(0, self.n_ref)
            zs[:, t] = z
            if learn:
                rc = torch.where(z_prev > 0, torch.full_like(rc, self.n_ref - 1), (rc - 1).clamp(min=0))
                psis[:, t] = self.damp / self.thr * (1 - vs.abs()).clamp(min=0) * (rc <= 0).float()
        # fz(t) = κ fz(t−1) + (1−κ) z(t) — фильтр по времени разом (рекурсия по кускам — дешёвая, [B, nr]).
        fz = torch.empty_like(zs)
        f = st["fz"].clone() if "fz" in st else torch.zeros(Bn, nr, device=dev)
        for t in range(T):
            f = self.kappa * f + (1 - self.kappa) * zs[:, t]
            fz[:, t] = f
        self.last_state = {"v": v, "b": b, "z": z, "r": r, "rc": rc, "fz": f}
        logits = fz @ self.w_out
        if not learn:
            return logits, zs, None
        has = (target >= 0).float()[..., None]
        n_lab = max(float(has.sum()), 1.0)
        err = (torch.softmax(logits, -1) - torch.nn.functional.one_hot(target.clamp(min=0), self.n_out).float()) * has / n_lab
        L = err @ (self.B if self.B is not None else self.w_out).T            # [B, T, nr]
        av = zs.mean((0, 1))
        Lreg = 2 * reg_c * (av - reg_f0) / (Bn * T)
        W = torch.empty_like(L)
        acc = torch.zeros(Bn, nr, device=dev)
        for t in range(T - 1, -1, -1):
            acc = self.kappa * acc + (1 - self.kappa) * L[:, t]
            W[:, t] = acc
        M = psis * (W + Lreg)
        R = torch.zeros_like(M)
        for t in range(T - 2, -1, -1):
            R[:, t] = M[:, t + 1] + (self.rho - beta * psis[:, t + 1]) * R[:, t + 1]
        G = M - beta * psis * R                                                # [B, T, nr]
        # ε^v входов и рекурренции — фильтр α по времени; градиент — Σ_{b,t} ε^v ⊗ G кусками по времени.
        g_in = torch.zeros(self.n_in, nr, device=dev)
        g_rec = torch.zeros(nr, nr, device=dev)
        ev_in = torch.zeros(Bn, self.n_in, device=dev)
        ev_rec = torch.zeros(Bn, nr, device=dev)
        z_prev = z0
        for t0 in range(0, T, chunk):
            t1 = min(t0 + chunk, T)
            E_in = torch.empty(Bn, t1 - t0, self.n_in, device=dev)
            E_rec = torch.empty(Bn, t1 - t0, nr, device=dev)
            for t in range(t0, t1):
                ev_in = self.alpha * ev_in + x[:, t].float()
                ev_rec = self.alpha * ev_rec + z_prev
                E_in[:, t - t0] = ev_in
                E_rec[:, t - t0] = ev_rec
                z_prev = zs[:, t]
            Gc = G[:, t0:t1].reshape(-1, nr)
            g_in += E_in.reshape(-1, self.n_in).T @ Gc
            g_rec += E_rec.reshape(-1, nr).T @ Gc
        g_out = fz.reshape(-1, nr).T @ err.reshape(-1, self.n_out)
        return logits, zs, {"in": g_in, "rec": g_rec.masked_fill(self.diag, 0.0), "out": g_out}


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
