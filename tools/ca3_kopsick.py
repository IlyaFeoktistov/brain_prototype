"""
Эталон CA3 Kopsick et al. 2024 на torch — их сеть целиком, как в CARLsim6
feat/ca3net (контроль переноса; запускать их код нельзя: setupNetwork на
~10⁸ синапсов PC → PC съел всю ОЗУ, 2026-11-19).

Сеть — data/anatomy/hippocampus/ca3_kopsick.json (tools/ca3_kopsick_extract.py из
кода авторов). Счёт повторяет ядро CARLsim6 ветки feat/ca3net с флагами
авторов (JK_CA3_SNN, CSTP_DOUBLES; snn_gpu_module.cu, snn_manager.cpp):

  за 1 мс по порядку (SNN::advSimStep):
  1. спад STP каждой связи (Эйлер за 1 мс): u ×(1 − 1/τ_u), x += (1 − x)/τ_x;
     спад проводимости синапса ×(1 − 1/τ_d) (у каждой связи свой τ_d);
  2. выстрелившие на прошлом шаге — спайки этого шага (findFiring);
  3. доставка (задержка 1 мс): u⁺ = u + U(1 − u⁻), x⁺ = x − u⁺x⁻,
     Δg = вес × g × u⁺x⁻/U (u⁻, x⁻ — до спада этого шага, как в ядре);
  4. фон: каждой клетке lognormal(μ, σ своего типа) × U(0, 1) пА, ≤ 10 000;
  5. мембрана: 5 подшагов RK4 по 0.2 мс, Izhikevich 2007 (9 параметров),
     ток I = фон − g_AMPA·(v − 0) − g_GABAa·(v + 70) — по v начала подшага;
     v > vpeak → спайк, v = c, u += d; спайк на последнем подшаге —
     рефрактерность 1 мс (v держится c, u не меняется); v ≥ −90.

Отличие от ядра: проводимость у CARLsim хранится на каждом синапсе и при
спайке ЗАМЕНЯЕТСЯ новым приростом (setAMPASynGValue), здесь — сумма по
связи у получателя (прирост добавляется). Разница — остаток прошлого спайка
той же пары (e^(−ISI/τ_d), при ISI ≥ 50 мс и τ_d ≤ 9 мс < 0.4%).
STDP PC → PC (setESTDP у авторов; stdp=True) — по ядру CARLsim6 feat/ca3net (GPU, авторы считали на GPU):
  - вес на синапс; доставка Δg × вес/вес₀ (вес₀ — начальный вес связи, у авторов 0.625);
  - за 1 мс (simTime = t): выстрелившие получают t_post = t (resetFiredNeuron) и сразу LTP
    (kernel_findFiring → updateLTP): по входящим пластичным синапсам Δ += A₊·e^(−(t − t_прихода)/τ₊) при
    t − t_прихода > 0 (приходы этой мс ещё не учтены); затем доставка этой мс (задержка 1), t_прихода = t,
    LTD (generatePostSynapticSpike): Δ += A₋·e^(−(t − t_post)/τ₋) при t − t_post ≥ 0 — знак «+»: у авторов
    A₋ > 0, правило симметричное (ExpCurve(0.053, 20, 0.053, 20)); вклад при Δt/τ < 25;
  - раз в 1000 мс (wtANDwtChangeUpdateInterval_ по умолчанию; stdpScaleFactor 1, wtChangeDecay 0):
    вес += Δ, вес ∈ [0, потолок связи], Δ = 0 (updateSynapticWeights).

    PYTHONPATH=. .venv/bin/python tools/ca3_kopsick.py [ms=2000] [seed=1] [skip=100] [scale=1.0]

scale < 1 — меньше клеток с той же вероятностью связи (только для отладки
скрипта: меньше входов на клетку — другая динамика). degree=1 — вероятность
÷ scale: у клетки столько же входов, сколько у авторов (проверка, держит ли
покой CA3 размером с наш).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

NET = Path(__file__).resolve().parent.parent / "data" / "anatomy" / "hippocampus" / "ca3_kopsick.json"

# Частоты модели авторов в покое (Kopsick et al. 2024, табл. 3, «Model
# Firing Rate», Гц, среднее ± s.d.).
PAPER_HZ = {"CA3_Pyramidal": (0.42, 0.63), "CA3_Axo_Axonic": (19.17, 1.43), "CA3_Basket": (8.2, 3.22),
            "CA3_BC_CCK": (0.49, 0.65), "CA3_Bistratified": (14.08, 1.32), "CA3_Ivy": (1.40, 1.03),
            "CA3_MFA_ORDEN": (1.04, 1.02), "CA3_QuadD_LM": (5.70, 0.95)}

SUBSTEPS = 5
E_AMPA, E_GABAA = 0.0, -70.0


class CA3:
    def __init__(self, net: dict, seed: int, scale: float, device: torch.device, degree: bool = False,
                 stdp: bool = False):
        self.device = device
        gen = torch.Generator(device=device).manual_seed(seed)
        self.gen = gen
        groups = net["groups"]
        self.names = list(groups)
        sizes = [max(1, round(groups[n]["cells"] * scale)) for n in self.names]
        self.start = dict(zip(self.names, torch.tensor([0] + sizes[:-1]).cumsum(0).tolist()))
        self.size = dict(zip(self.names, sizes))
        n = self.n = sum(sizes)

        def per_cell(key):
            return torch.cat([torch.full((self.size[g],), float(groups[g][key])) for g in self.names]).to(device)

        self.C, self.k, self.vr, self.vt = per_cell("C"), per_cell("k"), per_cell("vr"), per_cell("vt")
        self.a, self.b, self.vpeak, self.c, self.d = per_cell("a"), per_cell("b"), per_cell("vpeak"), per_cell("c"), per_cell("d")
        self.ref = per_cell("refractory_ms").long()
        self.mu, self.sigma = per_cell("background_mu"), per_cell("background_sigma")
        self.cap = float(net["background_cap_pa"])
        self.type_of = torch.cat([torch.full((self.size[g],), i, dtype=torch.long) for i, g in enumerate(self.names)]).to(device)

        # Слоты STP: по связи и пресинаптической клетке; слоты проводимости:
        # по связи и получателю.
        links = net["links"]
        stp_pre, stp_U, stp_iu, stp_ix, stp_scale = [], [], [], [], []
        g_cell, g_decay, g_exc = [], [], []
        stp_off, g_off = [], []
        s_total = g_total = 0
        for link in links:
            pre, post = link["pre"], link["post"]
            npre, npost = self.size[pre], self.size[post]
            stp_off.append(s_total)
            g_off.append(g_total)
            stp_pre.append(torch.arange(npre) + self.start[pre])
            stp_U.append(torch.full((npre,), link["U"]))
            stp_iu.append(torch.full((npre,), 1.0 / link["tau_u_ms"]))
            stp_ix.append(torch.full((npre,), 1.0 / link["tau_x_ms"]))
            stp_scale.append(torch.full((npre,), link["weight"] * link["g"] / link["U"]))
            g_cell.append(torch.arange(npost) + self.start[post])
            g_decay.append(torch.full((npost,), 1.0 - 1.0 / link["tau_d_ms"]))
            g_exc.append(torch.full((npost,), groups[pre]["excitatory"]))
            s_total += npre
            g_total += npost
        cat = lambda xs, dt=None: torch.cat(xs).to(device=device, dtype=dt or xs[0].dtype)
        self.stp_pre, self.stp_U, self.stp_iu, self.stp_ix = cat(stp_pre), cat(stp_U), cat(stp_iu), cat(stp_ix)
        self.stp_scale = cat(stp_scale)
        self.g_cell, self.g_decay, self.g_exc = cat(g_cell), cat(g_decay), cat(g_exc)
        self.links, self.g_off = links, g_off

        # Связи: Бернулли на каждую пару (connectRandom: drand48() < p, себя
        # тоже может). Строим по кускам пресинаптических клеток — синапсы
        # сразу упорядочены по пре (CSR), у синапса: слот проводимости и
        # слот STP.
        t0 = time.time()
        rows_g, rows_s, counts = [], [], torch.zeros(n, dtype=torch.long, device=device)
        by_pre = {}
        for i, link in enumerate(links):
            by_pre.setdefault(link["pre"], []).append(i)
        self.synapses = 0
        for g in self.names:
            npre = self.size[g]
            mine = by_pre.get(g, [])
            budget = 40_000_000
            width = sum(self.size[links[i]["post"]] for i in mine) or 1
            chunk = max(1, budget // width)
            for lo in range(0, npre, chunk):
                hi = min(npre, lo + chunk)
                pre_parts, g_parts, s_parts = [], [], []
                for i in mine:
                    link = links[i]
                    npost = self.size[link["post"]]
                    p = min(1.0, link["p"] / scale) if degree else link["p"]
                    mask = torch.rand((hi - lo, npost), generator=gen, device=device) < p
                    pre_l, post_l = mask.nonzero(as_tuple=True)
                    del mask
                    pre_l = pre_l + lo
                    pre_parts.append(pre_l)
                    g_parts.append((post_l + g_off[i]).int())
                    s_parts.append((pre_l + stp_off[i]).int())
                pre_l = torch.cat(pre_parts)
                order = torch.sort(pre_l, stable=True).indices
                rows_g.append(torch.cat(g_parts)[order])
                rows_s.append(torch.cat(s_parts)[order])
                counts[self.start[g] + lo:self.start[g] + hi] += torch.bincount(pre_l, minlength=hi)[lo:hi]
        self.syn_g = torch.cat(rows_g)
        self.syn_s = torch.cat(rows_s)
        del rows_g, rows_s
        self.out_count = counts
        self.out_start = torch.cumsum(counts, 0) - counts
        self.synapses = int(self.syn_g.numel())
        print(f"сеть: клеток {n}, синапсов {self.synapses:,}, сборка {time.time() - t0:.1f} с; "
              f"GPU {torch.cuda.memory_allocated() / 2**30:.2f} ГБ" if device.type == "cuda" else "", flush=True)

        # Состояние (CARLsim: v = vr, u = 0; STP u = 0, x = 1).
        self.v = self.vr.clone()
        self.u = torch.zeros(n, device=device)
        self.ref_c = torch.zeros(n, dtype=torch.long, device=device)
        self.cur_spike = torch.zeros(n, dtype=torch.bool, device=device)
        self.su = torch.zeros_like(self.stp_U)
        self.sx = torch.ones_like(self.stp_U)
        self.G = torch.zeros_like(self.g_decay)
        self.t = 0
        self.last_spike = torch.full((n,), -10**9, dtype=torch.long, device=device)   # INT_MAX авторов — «не было»
        self.stdp = None
        if stdp:
            self._init_stdp(net)

    # ------------------------------------------------------------------
    # STDP PC → PC (setESTDP авторов, generateCONFIGStateSTP.h: ExpCurve(0.0529829545454545, 20, 0.0529829545454545, 20))

    def _init_stdp(self, net: dict) -> None:
        dev = self.device
        PC = "CA3_Pyramidal"
        li = next(i for i, l in enumerate(self.links) if l["pre"] == PC and l["post"] == PC)
        link = self.links[li]
        st = net.get("stdp", {}).get("CA3_Pyramidal->CA3_Pyramidal") or {
            "a_plus": 0.0529829545454545, "tau_plus_ms": 20.0, "a_minus": 0.0529829545454545, "tau_minus_ms": 20.0}
        self.a_plus, self.inv_tp = st["a_plus"], 1.0 / st["tau_plus_ms"]
        self.a_minus, self.inv_tm = st["a_minus"], 1.0 / st["tau_minus_ms"]
        self.w0, self.wmax = float(link["weight"]), float(link["weight_max"])
        g0, npc, pc0 = self.g_off[li], self.size[PC], self.start[PC]
        self.pp_g0, self.pc0, self.npc = g0, pc0, npc
        # Синапс PC → PC: его слот проводимости — в диапазоне слотов связи (у получателя-PC).
        S = self.synapses
        self.is_pp = torch.zeros(S, dtype=torch.bool, device=dev)
        chunk = 20_000_000
        in_count = torch.zeros(npc, dtype=torch.long, device=dev)
        for lo in range(0, S, chunk):
            sg = self.syn_g[lo:lo + chunk].long()
            m = (sg >= g0) & (sg < g0 + npc)
            self.is_pp[lo:lo + chunk] = m
            in_count += torch.bincount(sg[m] - g0, minlength=npc)
        # Входящие синапсы PC → PC каждой PC (CSR по получателю) — для LTP на спайк поста.
        self.in_ptr = torch.cumsum(in_count, 0) - in_count
        self.in_count = in_count
        n_pp = int(in_count.sum())
        self.in_syn = torch.empty(n_pp, dtype=torch.int32, device=dev)
        cursor = self.in_ptr.clone()
        for lo in range(0, S, chunk):
            m = self.is_pp[lo:lo + chunk]
            syn = m.nonzero(as_tuple=True)[0] + lo
            if not syn.numel():
                continue
            post = self.syn_g.index_select(0, syn).long() - g0
            order = torch.sort(post, stable=True).indices
            post, syn = post[order], syn[order]
            cnt = torch.bincount(post, minlength=npc)
            first = torch.cumsum(cnt, 0) - cnt
            rank = torch.arange(len(post), device=dev) - first.index_select(0, post)
            self.in_syn[cursor.index_select(0, post) + rank] = syn.int()
            cursor += cnt
        self.n_pp = n_pp
        # Вес на синапс — множитель к весу связи (1 у всех; у PC → PC = вес/вес₀) и накопитель Δ (в весе).
        self.wm = torch.ones(S, device=dev)
        self.dw = torch.zeros(S, device=dev)
        never = -10**9
        self.last_post = torch.full((self.n,), never, dtype=torch.long, device=dev)
        self.last_arr = torch.full((self.n,), never, dtype=torch.long, device=dev)
        self.stdp = True
        print(f"STDP PC → PC: синапсов {n_pp:,}, вес {self.w0} (потолок {self.wmax}); "
              f"GPU {torch.cuda.memory_allocated() / 2**30:.2f} ГБ" if dev.type == "cuda" else "", flush=True)

    def pp_weights(self) -> torch.Tensor:
        """Веса синапсов PC → PC (у авторов wt), в порядке синапсов."""
        return self.wm[self.is_pp] * self.w0

    def set_pp_weights(self, w: torch.Tensor) -> None:
        self.wm[self.is_pp] = w / self.w0

    def reset_state(self) -> None:
        """Состояние как при загрузке сохранённой сети у авторов (loadSimulation): клетки, STP, проводимости,
        времена спайков и накопитель — с нуля; связи и веса — те же."""
        self.v = self.vr.clone()
        self.u.zero_()
        self.ref_c.zero_()
        self.cur_spike.zero_()
        self.su.zero_()
        self.sx.fill_(1.0)
        self.G.zero_()
        self.t = 0
        self.last_spike.fill_(-10**9)
        if self.stdp:
            self.dw.zero_()
            self.last_post.fill_(-10**9)
            self.last_arr.fill_(-10**9)

    def background(self, mu: torch.Tensor | None = None, sigma: torch.Tensor | None = None,
                   cap: bool = True) -> torch.Tensor:
        """Фон авторов: lognormal(μ, σ) × U(0, 1) пА каждой клетке (потолок)."""
        mu = self.mu if mu is None else mu
        sigma = self.sigma if sigma is None else sigma
        ext = torch.exp(mu + sigma * torch.randn(self.n, generator=self.gen, device=self.device))
        ext = ext * torch.rand(self.n, generator=self.gen, device=self.device)
        return ext.clamp(max=self.cap) if cap else ext

    def _ltp(self, fired: torch.Tensor) -> None:
        """LTP: выстрелившие PC — по входящим синапсам PC → PC, Δt = t − t_прихода > 0."""
        pcs = fired[self.pc0:self.pc0 + self.npc].nonzero(as_tuple=True)[0]
        if not pcs.numel():
            return
        cnt = self.in_count.index_select(0, pcs)
        total = int(cnt.sum())
        if not total:
            return
        base = torch.repeat_interleave(self.in_ptr.index_select(0, pcs), cnt, output_size=total)
        offs = torch.arange(total, device=self.device) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt, output_size=total)
        syn = self.in_syn.index_select(0, base + offs).long()
        pre = torch.searchsorted(self.out_start, syn, right=True) - 1
        dt = (self.t - self.last_arr.index_select(0, pre)).float()
        ok = (dt > 0) & (dt * self.inv_tp < 25.0)
        self.dw.index_add_(0, syn, torch.where(ok, self.a_plus * torch.exp(-dt * self.inv_tp), 0.0))

    def _ltd(self, syn: torch.Tensor) -> None:
        """LTD (у авторов — тоже «+»): приход пре по синапсам PC → PC, Δt = t − t_post ≥ 0."""
        pp = self.is_pp.index_select(0, syn)
        post = self.syn_g.index_select(0, syn).long() - self.pp_g0 + self.pc0
        post = torch.where(pp, post, 0)
        dt = (self.t - self.last_post.index_select(0, post)).float()
        ok = pp & (dt >= 0) & (dt * self.inv_tm < 25.0)
        self.dw.index_add_(0, syn, torch.where(ok, self.a_minus * torch.exp(-dt * self.inv_tm), 0.0))

    def _update_weights(self) -> None:
        """updateSynapticWeights: вес += Δ, [0, потолок], Δ = 0 — только PC → PC."""
        w = (self.wm * self.w0 + self.dw).clamp(0.0, self.wmax) / self.w0
        self.wm = torch.where(self.is_pp, w, self.wm)
        self.dw.zero_()

    def step(self, ext: torch.Tensor | None = None) -> torch.Tensor:
        # 1. Спад STP и проводимостей.
        u_prev, x_prev = self.su, self.sx
        u = u_prev * (1.0 - self.stp_iu)
        x = x_prev + (1.0 - x_prev) * self.stp_ix
        self.G.mul_(self.g_decay)

        # 2. Спайки шага — выстрелившие при прошлом счёте мембраны; kernel_findFiring с JK_CA3_SNN
        #    (snn_gpu_module.cu 846–870): спайк засчитывается, только если с прошлого засчитанного прошло
        #    больше Izh_ref мс (или его не было) — иначе выброшен (не доставляется, не пишется).
        ok = (self.t - self.last_spike) > self.ref
        fired = self.cur_spike & ok
        self.cur_spike.zero_()
        self.last_spike = torch.where(fired, self.t, self.last_spike)
        if self.stdp:
            # resetFiredNeuron: t_post = t, затем LTP (updateLTP) по приходам до этой мс.
            self.last_post = self.last_spike
            self._ltp(fired)

        # 3. Доставка: STP по слотам выстреливших пре, прирост g по синапсам.
        spiked = fired.index_select(0, self.stp_pre)
        u_new = torch.where(spiked, u + self.stp_U * (1.0 - u_prev), u)
        x_new = torch.where(spiked, x - u_new * x_prev, x)
        eff = u_new * x_prev * self.stp_scale
        self.su, self.sx = u_new, x_new
        idx = fired.nonzero(as_tuple=True)[0]
        if idx.numel():
            cnt = self.out_count.index_select(0, idx)
            total = int(cnt.sum())
            if total:
                base = torch.repeat_interleave(self.out_start.index_select(0, idx), cnt, output_size=total)
                offs = torch.arange(total, device=self.device) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt, output_size=total)
                syn = base + offs
                val = eff.index_select(0, self.syn_s.index_select(0, syn).long())
                if self.stdp:
                    val = val * self.wm.index_select(0, syn)
                    self._ltd(syn)
                self.G.index_add_(0, self.syn_g.index_select(0, syn).long(), val)
        if self.stdp:
            self.last_arr = torch.where(fired, self.t, self.last_arr)

        g_e = torch.zeros(self.n, device=self.device).index_add_(0, self.g_cell, torch.where(self.g_exc, self.G, 0.0))
        g_i = torch.zeros(self.n, device=self.device).index_add_(0, self.g_cell, torch.where(self.g_exc, 0.0, self.G))

        # 4. Фон: lognormal × U(0, 1), потолок (или ток опыта ext).
        if ext is None:
            ext = self.background()

        # 5. Мембрана: 5 подшагов RK4.
        h = 1.0 / SUBSTEPS
        inv_c = 1.0 / self.C
        for j in range(SUBSTEPS):
            last = j == SUBSTEPS - 1
            v, uu = self.v, self.u
            current = ext - g_e * (v - E_AMPA) - g_i * (v - E_GABAA)

            def fv(vv, ww):
                return (self.k * (vv - self.vr) * (vv - self.vt) - ww + current) * inv_c * h

            def fu(vv, ww):
                return self.a * (self.b * (vv - self.vr) - ww) * h

            k1, l1 = fv(v, uu), fu(v, uu)
            k2, l2 = fv(v + k1 / 2, uu + l1 / 2), fu(v + k1 / 2, uu + l1 / 2)
            k3, l3 = fv(v + k2 / 2, uu + l2 / 2), fu(v + k2 / 2, uu + l2 / 2)
            k4, l4 = fv(v + k3, uu + l3), fu(v + k3, uu + l3)
            v_next = v + (k1 + 2 * k2 + 2 * k3 + k4) / 6
            spike = v_next > self.vpeak
            v_next = torch.where(spike, self.c, v_next)
            u_next = uu + torch.where(spike, self.d, 0.0) + (l1 + 2 * l2 + 2 * l3 + l4) / 6
            v_next = v_next.clamp(min=-90.0)

            refr = self.ref_c > 0
            if last:
                v_next = torch.where(refr, self.c, v_next)
                self.ref_c = torch.where(refr, self.ref_c - 1, torch.where(spike, self.ref, self.ref_c))
            else:
                v_next = torch.where(refr, v, v_next)
            self.u = torch.where(refr, uu, u_next)
            self.v = v_next
            self.cur_spike |= spike & ~refr
        self.t += 1
        if self.stdp and self.t % 1000 == 0:
            self._update_weights()
        return fired


def main() -> None:
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    ms = int(opts.get("ms", 2000))
    seed = int(opts.get("seed", 1))
    skip = int(opts.get("skip", 100))
    scale = float(opts.get("scale", 1.0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = json.loads(NET.read_text())
    ca3 = CA3(net, seed, scale, device, degree=opts.get("degree", "0") == "1")
    counts = torch.zeros(ca3.n, device=device)
    early = torch.zeros(ca3.n, device=device)
    t0 = time.time()

    def report(t_ms: int, final: bool = False) -> None:
        span = max(1, t_ms - skip)
        print(f"--- {t_ms} мс ({time.time() - t0:.0f} с), частоты {skip}–{t_ms} мс" + (" ИТОГ" if final else ""), flush=True)
        for i, g in enumerate(ca3.names):
            mask = ca3.type_of == i
            hz = counts[mask] / (span / 1000.0)
            paper = PAPER_HZ[g]
            silent = float((hz == 0).float().mean())
            print(f"  {g:18s} {float(hz.mean()):7.2f} ± {float(hz.std()):5.2f} Гц  (статья {paper[0]:.2f} ± {paper[1]:.2f}); "
                  f"молчат {silent:.0%}", flush=True)

    for t in range(ms):
        fired = ca3.step()
        if t >= skip:
            counts += fired
        if t < 500:
            early += fired
        if (t + 1) % 250 == 0 and t + 1 < ms:
            report(t + 1)
    report(ms, final=True)
    print("первые 500 мс (окно покоя авторов):")
    for i, g in enumerate(ca3.names):
        mask = ca3.type_of == i
        print(f"  {g:18s} {float((early[mask] / 0.5).mean()):7.2f} Гц")


if __name__ == "__main__":
    main()
