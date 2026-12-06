"""
Префронтальная петля базальных ганглиев в мозге (CHAT_PLAN шаг 4, CHAT_REVISION п. 3а, этап «а»):
сеть BG Lindahl & Hellgren Kotaleski 2016 целиком (eNeuro, https://doi.org/10.1523/ENEURO.0156-16.2016;
код авторов — github.com/mickelindahl/bgmodel 1.0.0; данные — крыса) на клетках зоны мозга bg_pfc.
Сама сеть — brain/lindahl_net.py (тот же код, что у стенда tools/bg_lindahl.py, сверен с авторами:
docs/PBWM_TRANSFER.md, б1); здесь — стык с мозгом.

Зачем отдельная петля: у приматов BG — параллельные петли, у ПФК своя — ПФК → хвостатое → GPi/SNr → MD →
ПФК (Alexander, DeLong & Strick 1986, https://doi.org/10.1146/annurev.ne.09.030186.002041, обзор
анатомии обезьян; выход BG в ПФК через SNr/GPi → MD — Middleton & Strick 2002,
https://doi.org/10.1093/cercor/12.9.926, вирусная трассировка, обезьяны). BG мозга (striatum_d1 … gpi →
thalamus) — моторная петля, её не трогаем.

Стык:
  - клетки: SNr авторов — главные клетки зоны (area.E, выход), остальные 7 типов — места area.I подряд в
    порядке сети авторов (M1, M2, FS, GA, GI, GF, ST);
  - вход коры: у авторов каждый вход коры (C1 → D1, C2 → D2, CF → FSI, CS → STN) — свой пуассон-попугай
    1-1 к клетке с частотой покоя. Здесь попугай — сумма спайков K случайных клеток коры мозга
    (L2/3 и L5 E — кортикостриарные клетки, Shepherd 2013, https://doi.org/10.1038/nrn3469, обзор; зоны —
    ПФК и смысловая: хвостатое получает вход дорсолатеральной ПФК и ассоциативной коры, Selemon &
    Goldman-Rakic 1985, https://doi.org/10.1523/JNEUROSCI.05-03-00776.1985, обезьяны). K = частота
    входа авторов / частота покоя пула [стык: K выведено так, чтобы в покое вход был как у авторов];
    спайки прошлого шага мозга — в первом подшаге (как EC → зубчатая, brain/dg_chavlis.py);
  - частота входа авторов — среднее их расписания в состоянии «активация» (fig1, бета: фон × 0.975
    ± размах, подобранный их процедурой — tools/bg_tune.py); сам ритм 20 Гц не переносим: вход идёт от
    коры мозга со своей динамикой;
  - прочие входы авторов (EA → GPe TA, EI → GPe TI, EF → GF, ES → SNr — вход вне коры) — их пуассон
    с постоянной частотой, как у авторов;
  - дофамин — норма авторов (tata_dop = 0) [заглушка: связь с VTA мозга — этап «в», ISSUES];
  - вход мозга в мВ (ext_mv: вещества и пр.) клеткам сети не идёт — путей в зону нет [стык].

Шаг без синхронизаций с процессором (пишется в CUDA Graph): спайки сети — плотным списком постоянной
ёмкости (nonzero_static), синапсы выстреливших — окном max_deg, лишние — в фиктивный синапс с весом 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from brain.lindahl_net import DT, Net, _substeps

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy"

CORTEX_INPUTS = ("C1", "C2", "CF", "CS")
# Спайков сети за подшаг 0.1 мс, не больше: в покое ~2 (MSN 9492 × ~0.5 Гц, FSI 200 × 15, GPe 165 × 40,
# STN 49 × 10, SNr 94 × 30 Гц → ~1.6 за 0.1 мс); с запасом на залпы. Сверх — счётчик dropped.
SPIKE_CAPACITY = 64


def channels(par: dict, n: int) -> dict:
    """Каналы действий (наборы) по get_input_Go_NoGo авторов (other_scenario=True) — как стенд
    (tools/bg_select.go_nogo_par): n наборов у M1, M2, GI, SN, C1, C2; M1→SN, M2→GI, GI→SN — set-set."""

    for p in ("M1", "M2", "GI", "SN", "C1", "C2"):
        par["node"][p]["n_sets"] = n
    for p in ("FS", "GA", "ST"):
        par["node"][p]["n_sets"] = 1
    for c in ("M1_SN_gaba", "M2_GI_gaba", "GI_SN_gaba"):
        par["conn"][c]["rule"] = "set-set"
    return par


def load_par(net: dict) -> dict:
    par = json.loads((DATA / net["par"]).read_text(encoding="utf-8"))
    return channels(par, int(net["channels"]))


def mean_rate(node: dict) -> float:
    """Средняя частота входа авторов: среднее их расписания (spike_setup) по времени; нет — node.rate."""

    setup = node.get("spike_setup") or []
    if not setup:
        return float(node["rate"])
    s = setup[0]
    times, rates = [float(t) for t in s["times"]], [float(r) for r in s["rates"]]
    if len(times) < 2:
        return rates[0]
    spans = [b - a for a, b in zip(times[:-1], times[1:])]
    return sum(r * d for r, d in zip(rates[:-1], spans)) / sum(spans)


class LindahlZone:
    """
    Сеть авторов на клетках зоны: SNr — area.E, остальные типы — area.I. step(вход мВ, спайки зоны
    прошлого шага, все спайки мозга прошлого шага) → (v, спайки шага) в порядке клеток зоны.
    """

    def __init__(self, net: dict, area, dt: float, device: torch.device, generator: torch.Generator,
                 cortex_cells: torch.Tensor):
        self.area, self.device, self.dt = area, device, dt
        self.substeps = round(dt / DT)
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"BG Lindahl: шаг мозга {dt} мс не кратен шагу авторов {DT} мс")
        par = load_par(net)
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=generator.device))
        dev = str(device)
        self.net = n = Net(par, seed, dev, int(net.get("nsub", 10)), B=1)
        sa, sz = n.off["SN"]
        if sz != n.N:
            raise ValueError("BG Lindahl: SNr должна быть последней популяцией сети")
        if area.E.size != sz - sa or area.I.size != sa or area.I.start != area.E.stop:
            raise ValueError(f"BG Lindahl: нужно {sz - sa} SNr и {sa} прочих подряд, в зоне {area.E.size} и {area.I.size}")
        self.n = n.N
        # Порядок зоны: SNr, затем остальные (номера сети 0 … sa−1).
        self.order = torch.cat([torch.arange(sa, sz), torch.arange(0, sa)]).to(device)

        # --- входы коры: попугай i = сумма спайков K клеток коры ---
        g = torch.Generator().manual_seed(seed + 1)
        self.cortex_rest_hz = rest_hz = float(net["cortex_rest_hz"])
        pool = cortex_cells.cpu()
        self.cortex_k = {}
        in_cells, in_idx = [], []
        for p in CORTEX_INPUTS:
            a, z = n.in_off[p]
            k = max(1, round(mean_rate(par["node"][p]) / rest_hz))
            self.cortex_k[p] = k
            pick = torch.randint(0, len(pool), (z - a, k), generator=g)
            in_cells.append(pool[pick])
            in_idx.append(torch.arange(a, z) - n.N)
        self.cortex_src = [c.to(device) for c in in_cells]          # [n_in, K] номера клеток мозга
        self.cortex_dst = [i.to(device) for i in in_idx]            # номера входов (от 0 = первый вход)
        # прочие входы — постоянный пуассон авторов
        rate = torch.zeros(n.M - n.N, dtype=torch.float64)
        for p in n.inputs:
            if p in CORTEX_INPUTS:
                continue
            a, z = n.in_off[p]
            rate[a - n.N: z - n.N] = mean_rate(par["node"][p])
        self.lam_other = (rate * (DT * 1e-3)).to(device)[None, :]
        # Сверка переноса (poisson_cortex = True): вход коры — пуассон авторов с той же средней
        # частотой вместо клеток мозга; частоты сети должны совпасть со стендом tools/bg_lindahl.py.
        rate_c = torch.zeros(n.M - n.N, dtype=torch.float64)
        for p in CORTEX_INPUTS:
            a, z = n.in_off[p]
            rate_c[a - n.N: z - n.N] = mean_rate(par["node"][p])
        self.lam_cortex = (rate_c * (DT * 1e-3)).to(device)[None, :]
        self.poisson_cortex = False
        self.n_in = n.M - n.N

        # --- доставка спайков сети без синхронизаций: окно max_deg синапсов на выстрелившую ---
        deg = n.deg[: n.N]
        self.max_deg = int(deg.max())
        n_syn = n.tgt.numel()
        # фиктивный синапс n_syn: вес 0, статический (ячейка Цодыкса n_stp), цель 0, задержка 1
        n.tgt = torch.cat([n.tgt, torch.zeros(1, dtype=n.tgt.dtype, device=n.tgt.device)])
        n.w = torch.cat([n.w, torch.zeros(1, dtype=n.w.dtype, device=n.w.device)])
        n.dl = torch.cat([n.dl, torch.ones(1, dtype=n.dl.dtype, device=n.dl.device)])
        n.rc = torch.cat([n.rc, torch.zeros(1, dtype=n.rc.dtype, device=n.rc.device)])
        n.stp_id = torch.cat([n.stp_id, torch.full((1,), n.n_stp, dtype=n.stp_id.dtype, device=n.stp_id.device)])
        self.dummy = n_syn
        self.ptr = torch.cat([n.ptr[: n.N], torch.zeros(1, dtype=n.ptr.dtype, device=n.ptr.device)])
        self.deg = torch.cat([deg, torch.zeros(1, dtype=deg.dtype, device=deg.device)])
        self.ar = torch.arange(self.max_deg, device=device)
        self.dropped = torch.zeros(1, dtype=torch.long, device=device)
        self.k = torch.zeros(1, dtype=torch.long, device=device)
        self.v = torch.zeros(self.n, device=device)
        self.v.copy_(n.V[0, self.order].float())

    # ------------------------------------------------------------------

    STATE = ("V", "u", "gs", "ring")

    def state_dict(self) -> dict:
        n = self.net
        out = {k: getattr(n, k).clone() for k in self.STATE}
        out.update({f"stp_{k}": n.stp[k].clone() for k in ("x", "y", "u", "last")})
        out["k"] = self.k.clone()
        out["dropped"] = self.dropped.clone()
        return out

    def load_state_dict(self, state: dict) -> None:
        n = self.net
        for k in self.STATE:
            getattr(n, k).copy_(state[k])
        for k in ("x", "y", "u", "last"):
            n.stp[k].copy_(state[f"stp_{k}"])
        self.k.copy_(state["k"])
        self.dropped.copy_(state["dropped"])
        self.v.copy_(n.V[0, self.order].float())

    # ------------------------------------------------------------------

    def _deliver_net(self, spk: torch.Tensor, t_spk: torch.Tensor, k: torch.Tensor) -> None:
        """Как Net._deliver (сеть), но без синхронизаций: выстрелившие — nonzero_static, синапсы — окно
        max_deg, лишние места окна — фиктивный синапс (вес 0)."""

        n = self.net
        fired = torch.nonzero_static(spk[0], size=SPIKE_CAPACITY, fill_value=n.N).squeeze(1)
        self.dropped.add_((spk[0].sum() - SPIKE_CAPACITY).clamp(min=0))
        start = self.ptr.index_select(0, fired)
        deg = self.deg.index_select(0, fired)
        j = start[:, None] + self.ar[None, :]
        j = torch.where(self.ar[None, :] < deg[:, None], j, self.dummy).reshape(-1)
        bj = torch.zeros_like(j)
        self._deliver_events(j, bj, t_spk, k)

    def _deliver_events(self, j, bj, t_spk, k) -> None:
        # Net._net_deliver с k-тензором (в графе k меняется на карте). Синапс Цодыкса —
        # tsodyks_connection.h NEST 2.2.2 181–211, как у стенда.
        n = self.net
        S, B, N, D = n.stp, 1, n.N, n.D
        sidx = n.stp_id[j]
        real = sidx < n.n_stp
        fac, rec, psc, U = S["fac"][sidx], S["rec"][sidx], S["psc"][sidx], S["U"][sidx]
        h = t_spk - S["last"][sidx, bj]
        Puu = torch.where(fac == 0, torch.zeros_like(h), torch.exp(-h / fac.clamp(min=1e-30)))
        Pyy = torch.exp(-h / psc)
        Pzz = torch.exp(-h / rec)
        Pxy = ((Pzz - 1.0) * rec - (Pyy - 1.0) * psc) / (psc - rec)
        Pxz = 1.0 - Pzz
        x, y, u = S["x"][sidx, bj], S["y"][sidx, bj], S["u"][sidx, bj]
        z = 1.0 - x - y
        u = u * Puu
        x = x + Pxy * y + Pxz * z
        y = y * Pyy
        u = u + U * (1.0 - u)
        dy = u * x
        # фиктивная ячейка n_stp пишется многими местами окна — её состояние не используется
        S["x"].index_put_((sidx, bj), torch.where(real, x - dy, S["x"][sidx, bj]))
        S["y"].index_put_((sidx, bj), torch.where(real, y + dy, S["y"][sidx, bj]))
        S["u"].index_put_((sidx, bj), torch.where(real, u, S["u"][sidx, bj]))
        S["last"].index_put_((sidx, bj), torch.where(real, t_spk.expand_as(h), S["last"][sidx, bj]))
        val = torch.where(real, n.w[j] * dy, n.w[j])
        slot = (k + n.dl[j]) % D
        flat = ((slot * 6 + n.rc[j]) * B + bj) * N + n.tgt[j]
        n.ring.view(-1).index_add_(0, flat, val.to(n.ring.dtype))

    def _deliver_inputs(self, cin: torch.Tensor, k: torch.Tensor) -> None:
        """Как Net._deliver (входы): все синапсы входов разом, 1-1, статические."""

        n = self.net
        N, D = n.N, n.D
        slot = (k + n.in_dl) % D
        base = (slot * 6 + n.in_rc) * N + n.in_tgt
        val = cin[0, n.in_src].to(torch.float64) * n.in_w
        n.ring.view(-1).index_add_(0, base, val.to(n.ring.dtype))

    def cortex_counts(self, brain_spikes: torch.Tensor) -> torch.Tensor:
        """Спайки попугаев коры за прошлый шаг мозга [1, входов]."""

        cin = torch.zeros(1, self.n_in, dtype=torch.float64, device=self.device)
        s = brain_spikes.to(torch.float64)
        for src, dst in zip(self.cortex_src, self.cortex_dst):
            cin[0, dst] = s[src].sum(1)
        return cin

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor,
             brain_spikes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Шаг мозга: substeps шагов авторов (Net.step); спайки коры прошлого шага мозга — в первом."""

        n = self.net
        cortex = self.cortex_counts(brain_spikes)
        spikes = torch.zeros(n.N, dtype=torch.bool, device=self.device)
        for j in range(self.substeps):
            V, u, gs, spk = _substeps(n.P, n.V, n.u, n.gs, n.izh, n.erev, n.dopf, n.nact, n.sact, n.dec,
                                      n.nsub, DT / n.nsub)
            slot = self.k % n.D
            ring_slot = n.ring.index_select(0, slot).squeeze(0)
            n.gs.copy_(gs + ring_slot.to(gs.dtype))
            n.ring.index_fill_(0, slot, 0.0)
            n.V.copy_(V)
            n.u.copy_(u)
            t_now = (self.k + 1).to(torch.float64) * DT
            cin = torch.poisson(self.lam_other.expand(1, -1))
            if self.poisson_cortex:
                cin = cin + torch.poisson(self.lam_cortex)
            elif j == 0:
                cin = cin + cortex
            self._deliver_inputs(cin, self.k)
            self._deliver_net(spk, t_now, self.k)
            self.k.add_(1)
            spikes |= spk[0]
        out = spikes.index_select(0, self.order)
        self.v.copy_(n.V[0].index_select(0, self.order).float())
        return self.v, out
