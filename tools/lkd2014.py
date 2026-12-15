"""
Эталон на torch: сеть Litwin-Kumar & Doiron 2014 (Nat Commun 5:5319, https://doi.org/10.1038/ncomms6319) —
образование и поддержание ансамблей STDP по напряжению (Clopath et al. 2010) и тормозной пластичностью (Vogels et
al. 2011). Перенос построчно по коду авторов (lk.zuckermaninstitute.columbia.edu, litwin-kumar_doiron_formation_2014,
sim.jl; копия ~/.brain/ext/lkd2014_dl). Кандидат временной памяти пар (ROADMAP «Дальше» 2; ISSUES — заменить на
EC → DG → CA3).

Отличия от sim.jl (векторизация по клеткам шага): у авторов клетки шага обходятся по очереди, и пластичность клетки
с меньшим номером успевает изменить веса до спайков следующих в том же шаге; здесь все правки шага — после спайков
шага, в порядке авторов (iSTDP, LTD, LTP). Нормировка, стимулы, внешние пуассоновские входы, ошибка авторов «cc < Ne»
(клетка Ne по динамике — тормозная, по синапсам — возбуждающая) — как у них.

Протокол статьи (Methods): 20 стимулов по очереди, +8 кГц внешнего входа клеткам ансамбля на 1 с, паузы 3 с, каждый
20 раз; первые 10 с без STDP.

    .venv/bin/python tools/lkd2014.py trained=1 T=4000            # спонтанная активность обученной сети авторов
    .venv/bin/python tools/lkd2014.py pairs=1 ...                  # (дальше) связывание пар
"""

from __future__ import annotations

import math
import sys
import time

import h5py
import numpy as np
import torch

SRC = "/home/ifeoktistov/.brain/ext/lkd2014_dl/src/litwin-kumar_doiron_formation_2014/trained.h5"

# weightpars()
NE, NI = 4000, 1000
JEE0, JEI0, JIE, JII, P = 2.86, 48.7, 1.27, 16.2, 0.2
# sim(): мембрана
TAUE, TAUI, VLEAKE, VLEAKI, DELTATHE, C = 20.0, 20.0, -70.0, -62.0, 2.0, 300.0
EREV, IREV, VTH0, ATH, TAUTH, VRE, TAUREF = 0.0, -75.0, -52.0, 10.0, 30.0, -60.0, 1.0
AW, BW, TAUW = 4.0, 0.805, 150.0
# синапсы и внешний вход
TAUER, TAUED, TAUIR, TAUID = 1.0, 6.0, 0.5, 2.0
REX, RIX = 4.5, 2.25                    # кГц
JEEMIN, JEEMAX, JEIMIN, JEIMAX = 1.78, 21.4, 48.7, 243.0
JEX, JIX = 1.78, 1.27
# STDP по напряжению
ALTD, ALTP, THLTD, THLTP, TAUU, TAUV, TAUX = 0.0008, 0.0014, -70.0, -49.0, 10.0, 7.0, 15.0
# iSTDP
TAUY, ETA, R0 = 20.0, 1.0, 0.003
DT, VPEAK, DTNORM = 0.1, 20.0, 20.0


class Net:
    def __init__(self, weights_post_pre: torch.Tensor, members: list[torch.Tensor], device: str, seed: int = 1):
        self.dev = device
        self.g = torch.Generator(device=device).manual_seed(seed)
        n = NE + NI
        self.n = n
        self.W = weights_post_pre.t().contiguous().to(device)          # [до, после], как weights[i, j] у авторов
        self.mask = self.W > 0
        self.members = [m.to(device) for m in members]
        idx = torch.arange(n, device=device)
        self.e_syn = idx < NE                       # «cc <= Ne» — возбуждающий синапс
        self.e_dyn = idx < NE - 1                   # «cc < Ne» — динамика E (ошибка авторов: клетка Ne — как I)
        self.v = VRE + (VTH0 - VRE) * torch.rand(n, device=device, generator=self.g)
        self.rx = torch.where(self.e_dyn, REX, RIX).to(device).float()
        self.rx_base = self.rx.clone()
        self.nextx = torch.empty(n, device=device).exponential_(generator=self.g) / self.rx
        self.sumwee0 = self.W[:NE, :NE].sum(0)      # вход клетки E от E в начале — для нормировки
        self.nee = self.mask[:NE, :NE].sum(0).clamp(min=1)
        z = lambda: torch.zeros(n, device=device)
        self.xer, self.xed, self.xir, self.xid = z(), z(), z(), z()
        self.inE_prev, self.inI_prev = z(), z()
        self.vth = torch.full((n,), VTH0, device=device)
        self.wad = torch.full((n,), AW * (VRE - VLEAKE), device=device)
        self.last = torch.full((n,), -100.0, device=device)
        self.ytr = z()
        self.u, self.vv, self.x = z(), z(), z()
        self.t = 0.0
        self.step_i = 0
        self.stdp_on = False

    def stimulate(self, pop: int, khz: float) -> None:
        self.rx[self.members[pop]] += khz

    def step(self) -> torch.Tensor:
        self.step_i += 1
        t = DT * self.step_i
        self.t = t
        W = self.W
        if self.step_i % round(DTNORM / DT) == 0:
            # Нормировка входов E → E: сдвиг всех ненулевых на (сумма − исходная)/число, затем границы.
            wee = W[:NE, :NE]
            m = self.mask[:NE, :NE]
            shift = (wee.sum(0) - self.sumwee0) / self.nee
            wee.sub_(shift[None, :] * m).clamp_(min=JEEMIN, max=JEEMAX).mul_(m)
        self.ytr -= DT * self.ytr / TAUY
        # Внешние пуассоновские входы (все пришедшие к моменту t — в прошлый шаг, как у авторов).
        add = torch.zeros(self.n, device=self.dev)
        due = t > self.nextx
        while bool(due.any()):
            add += due.float()
            self.nextx += due * torch.empty(self.n, device=self.dev).exponential_(generator=self.g) / self.rx
            due = t > self.nextx
        self.inE_prev += add * torch.where(self.e_dyn, JEX, JIX)
        self.xer += -DT * self.xer / TAUER + self.inE_prev
        self.xed += -DT * self.xed / TAUED + self.inE_prev
        self.xir += -DT * self.xir / TAUIR + self.inI_prev
        self.xid += -DT * self.xid / TAUID + self.inI_prev
        e = self.e_dyn
        v = self.v
        self.vth = torch.where(e, self.vth + DT * (VTH0 - self.vth) / TAUTH, self.vth)
        self.wad = torch.where(e, self.wad + DT * (AW * (v - VLEAKE) - self.wad) / TAUW, self.wad)
        self.u = torch.where(e, self.u + DT * (v - self.u) / TAUU, self.u)
        self.vv = torch.where(e, self.vv + DT * (v - self.vv) / TAUV, self.vv)
        self.x = torch.where(e, self.x - DT * self.x / TAUX, self.x)
        free = t > self.last + TAUREF
        ge = (self.xed - self.xer) / (TAUED - TAUER)
        gi = (self.xid - self.xir) / (TAUID - TAUIR)
        syn = ge * (EREV - v) / C + gi * (IREV - v) / C
        dve = (VLEAKE - v + DELTATHE * torch.exp(((v - self.vth) / DELTATHE).clamp(max=50.0))) / TAUE + syn - self.wad / C
        dvi = (VLEAKI - v) / TAUI + syn
        v = torch.where(free, v + DT * torch.where(e, dve, dvi), v)
        spk = free & torch.where(e, v > VPEAK, v > VTH0)
        self.wad = torch.where(spk & e, self.wad + BW, self.wad)
        v = torch.where(spk, torch.full_like(v, VRE), v)
        self.v = v
        self.last = torch.where(spk, torch.full_like(v, t), self.last)
        self.ytr += spk.float()
        self.x = torch.where(spk & e, self.x + 1.0 / TAUX, self.x)
        self.vth = torch.where(spk & e, torch.full_like(v, VTH0 + ATH), self.vth)
        ids = spk.nonzero().squeeze(1)
        inE = torch.zeros(self.n, device=self.dev)
        inI = torch.zeros(self.n, device=self.dev)
        if ids.numel():
            rows = W[ids]
            exc = self.e_syn[ids]
            inE = rows[exc].sum(0)
            inI = rows[~exc].sum(0)
        if self.stdp_on and ids.numel():
            se = ids[e[ids]]
            si = ids[~e[ids]]
            # iSTDP: спайк E — растут её тормозные входы на след I; спайк I — его выходы на E: η(след E − 2 r0 τy).
            if se.numel():
                blk = W[NE:, se]
                blk.add_(ETA * self.ytr[NE:, None] * self.mask[NE:, se]).clamp_(max=JEIMAX).mul_(self.mask[NE:, se])
                W[NE:, se] = blk
            si = si[si >= NE]
            if si.numel():
                blk = W[si, :NE]
                blk.add_(ETA * (self.ytr[None, :NE] - 2 * R0 * TAUY) * self.mask[si, :NE])
                blk.clamp_(min=JEIMIN, max=JEIMAX).mul_(self.mask[si, :NE])
                W[si, :NE] = blk
            # LTD: спайк E — её выходы на E с u > θ_LTD ослабевают на A_LTD (u − θ_LTD).
            se = se[se < NE]
            if se.numel():
                dep = ALTD * (self.u[None, :NE] - THLTD).clamp(min=0.0)
                blk = W[se, :NE]
                m = self.mask[se, :NE]
                blk.sub_(dep * m).clamp_(min=JEEMIN).mul_(m)
                W[se, :NE] = blk
        if self.stdp_on:
            # LTP: у E с v > θ_LTP и v̄ > θ_LTD входы E растут на dt A_LTP x_пре (v − θ_LTP)(v̄ − θ_LTD).
            post = (e & (self.v > THLTP) & (self.vv > THLTD)).nonzero().squeeze(1)
            post = post[post < NE]
            if post.numel():
                gain = DT * ALTP * (self.v[post] - THLTP) * (self.vv[post] - THLTD)
                m = self.mask[:NE, post]
                blk = W[:NE, post]
                blk.add_(self.x[:NE, None] * gain[None, :] * m).clamp_(max=JEEMAX).mul_(m)
                W[:NE, post] = blk
        self.inE_prev, self.inI_prev = inE, inI
        return spk


def load_trained(device: str):
    f = h5py.File(SRC, "r")
    W = torch.tensor(f["data/weights"][()], dtype=torch.float32)        # [после, до]
    P = f["data/popmembers"][()]                                         # [300, 20], с 1, −1 — пусто
    members = [torch.tensor(P[:, k][P[:, k] > 0] - 1, dtype=torch.long) for k in range(P.shape[1])]
    return W, members


def new_network(n_pop: int, seed: int):
    """simnew() авторов: веса до обучения (p 0.2, jee0/jie/jei0/jii), ансамбли — каждая E с вероятностью 0.05."""

    g = torch.Generator().manual_seed(seed)
    n = NE + NI
    W = torch.zeros(n, n)                                               # [после, до]
    W[:NE, :NE] = JEE0
    W[NE:, :NE] = JIE                                                   # E → I
    W[:NE, NE:] = JEI0                                                  # I → E
    W[NE:, NE:] = JII
    W *= (torch.rand(n, n, generator=g) < P).float()
    W.fill_diagonal_(0.0)
    members = [(torch.rand(NE, generator=g) < 0.05).nonzero().squeeze(1) for _ in range(n_pop)]
    return W, members


def pairs(o: dict) -> None:
    """
    Связывание пар (кандидат памяти пар, ROADMAP «Дальше» 2): необученная сеть, ансамбли 0+1 и 2+3 стимулируются
    вместе по протоколу статьи (+8 кГц, 1 с, паузы 3 с; первые 10 с без STDP), затем проба — один ансамбль слабым
    стимулом статьи (+2 кГц, 500 мс, STDP выкл.): частота партнёра против чужих ансамблей, клетки общие с пробой —
    исключены.
    """

    dev = o.get("device", "cpu")
    reps = int(o.get("reps", 10))
    W, members = new_network(4, int(o.get("seed", 1)))
    net = Net(W, members, dev, seed=int(o.get("seed", 1)))
    t0 = time.time()

    def run(ms: float, rec=None):
        for _ in range(round(ms / DT)):
            spk = net.step()
            if rec is not None:
                rec += spk.float()

    run(10_000.0)                                                       # переходные без STDP
    net.stdp_on = True
    for r in range(reps):
        for a, b in ((0, 1), (2, 3)):
            net.stimulate(a, 8.0)
            net.stimulate(b, 8.0)
            run(1000.0)
            net.stimulate(a, -8.0)
            net.stimulate(b, -8.0)
            run(3000.0)
        print(f"повтор {r + 1}/{reps} [{time.time() - t0:.0f} с]", flush=True)
    net.stdp_on = False
    sets = [set(m.tolist()) for m in members]
    w = net.W
    def mean_w(a, b):
        ia, ib = members[a].to(dev), members[b].to(dev)
        blk = w[ia][:, ib]
        return float(blk[blk > 0].mean())
    print("средний вес E → E (до 2.86): " + ", ".join(f"{a}→{b} {mean_w(a, b):.2f}"
          for a, b in ((0, 0), (0, 1), (1, 0), (0, 2), (2, 3), (0, 3))), flush=True)
    for probe in range(4):
        rec = torch.zeros(NE + NI, device=dev)
        trials = int(o.get("trials", 5))
        for _ in range(trials):
            run(1000.0)
            net.stimulate(probe, 2.0)
            run(500.0, rec)
            net.stimulate(probe, -2.0)
        hz = rec / (trials * 0.5)
        out = []
        for k in range(4):
            only = torch.tensor(sorted(sets[k] - sets[probe]), dtype=torch.long, device=dev) if k != probe else members[k].to(dev)
            out.append(f"{k}: {float(hz[only].mean()):.2f}")
        partner = probe ^ 1
        print(f"проба {probe} (партнёр {partner}) — частота ансамблей, Гц: " + ", ".join(out), flush=True)
    print(f"[{time.time() - t0:.0f} с]", flush=True)


def main(o: dict) -> None:
    torch.set_num_threads(int(o.get("threads", 2)))
    if o.get("pairs") == "1":
        return pairs(o)
    dev = o.get("device", "cpu")
    W, members = load_trained(dev)
    net = Net(W, members, dev, seed=int(o.get("seed", 1)))
    T = float(o.get("T", 4000))
    steps = round(T / DT)
    bins = int(T / 10)
    counts = torch.zeros(bins, 20, device=dev)
    sizes = torch.tensor([len(m) for m in members], device=dev, dtype=torch.float)
    member_of = torch.zeros(20, NE + NI, device=dev)
    for k, m in enumerate(net.members):
        member_of[k, m] = 1.0
    nE = torch.zeros((), device=dev)
    nI = torch.zeros((), device=dev)
    t0 = time.time()
    for s in range(steps):
        spk = net.step().float()
        nE += spk[:NE].sum()
        nI += spk[NE:].sum()
        counts[min(int(s * DT / 10), bins - 1)] += member_of @ spk
    rate_e = float(nE) / NE / (T / 1000)
    rate_i = float(nI) / NI / (T / 1000)
    pr = counts / sizes / 0.01                                           # Гц ансамбля по окнам 10 мс
    base = pr.mean(0)
    up = (pr > base * 3 + 5).float()
    print(f"обученная сеть авторов, {T / 1000:.1f} с: E {rate_e:.2f} Гц, I {rate_i:.2f} Гц; "
          f"ансамбль в окне 10 мс выше 3×среднего+5 Гц: {float(up.mean()) * 100:.1f}% окон, "
          f"макс. частота ансамбля {float(pr.max()):.0f} Гц [{time.time() - t0:.0f} с]", flush=True)
    np.save(o.get("out", "runs/lkd_trained_pr.npy"), pr.cpu().numpy())


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
