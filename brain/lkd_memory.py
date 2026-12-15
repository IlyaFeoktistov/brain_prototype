"""
Память пар — УПРОЩЕНИЕ (флаг cfg.pair_memory; ISSUES 61, «заменить на»: гиппокамп EC → DG → CA3 своим кодом):
корковая сеть с ансамблями Litwin-Kumar & Doiron 2014 (Nat Commun 5:5319, https://doi.org/10.1038/ncomms6319; код
авторов litwin-kumar_doiron_formation_2014, sim.jl — числа и уравнения отсюда; эталон tools/lkd2014.py). Ансамбли
складываются STDP по напряжению (Clopath et al. 2010) с тормозной пластичностью (Vogels et al. 2011) из
совместной активности и сами всплывают в покое — слова, звучавшие вместе, связываются и вспоминаются.

Стык с мозгом (своё, не из статьи — [подобрано], ISSUES 61):
  - ансамбль слова — клетки E зоны, каждая с вероятностью 0.05 на слово (как ансамбли авторов);
  - вход — K_IN клеток L4 E ассоциативной коры с плиток своих слов (порт слов, engine wiring="words"); спайк входа
    — как внешний вход авторов (JEX), K_IN подобран так, чтобы звучащее слово (~30 Гц клеток плитки) давало
    ансамблю ~+6 кГц — как стимул протокола авторов (+8 кГц);
  - выход — клетки L2/3 E плитки слова получают K_OUT спайков-входов от клеток его ансамбля по PSP_OUT мВ;
  - пластичность — когда у мозга включена пластичность (follow_brain); нормировка входов E → E — каждые 20 мс вне
    графа шага (advance_clock).
Шаг 0.1 мс — 5 подшагов на шаг мозга, плотными операциями фиксированной формы (шаг записывается в граф CUDA).
Отличия от sim.jl: внешний пуассон — число приходов за подшаг (тот же процесс); пластичность шага — после спайков
шага всеми клетками сразу (у авторов — по очереди клеток в шаге); границы весов — после суммы правок шага.
"""

from __future__ import annotations

import math

import torch

# sim.jl, weightpars()
NE, NI = 4000, 1000
JEE0, JEI0, JIE, JII, P = 2.86, 48.7, 1.27, 16.2, 0.2
TAUE, TAUI, VLEAKE, VLEAKI, DELTATHE, C = 20.0, 20.0, -70.0, -62.0, 2.0, 300.0
EREV, IREV, VTH0, ATH, TAUTH, VRE, TAUREF = 0.0, -75.0, -52.0, 10.0, 30.0, -60.0, 1.0
AW, BW, TAUW = 4.0, 0.805, 150.0
TAUER, TAUED, TAUIR, TAUID = 1.0, 6.0, 0.5, 2.0
REX, RIX = 4.5, 2.25
JEEMIN, JEEMAX, JEIMIN, JEIMAX = 1.78, 21.4, 48.7, 243.0
JEX, JIX = 1.78, 1.27
ALTD, ALTP, THLTD, THLTP, TAUU, TAUV, TAUX = 0.0008, 0.0014, -70.0, -49.0, 10.0, 7.0, 15.0
TAUY, ETA, R0 = 20.0, 1.0, 0.003
DT, VPEAK, DTNORM = 0.1, 20.0, 20.0
PMEMBER = 0.05

# Стык с мозгом [подобрано, ISSUES 61]
K_IN = 200          # входов от клеток L4 своих слов: слово ~30 Гц × 200 ≈ 6 кГц ≈ стимул авторов (+8 кГц)
K_OUT = 40          # входов у клетки L2/3 плитки от её ансамбля
PSP_OUT = 0.4       # мВ на вход (E → E L2/3 человека 0.37 мВ, Campagnola et al. 2022)


class LKDZone:
    follow_brain = True

    def __init__(self, area, dt: float, device, generator: torch.Generator, word_l4: list[torch.Tensor],
                 word_l23: list[torch.Tensor], decay_m: torch.Tensor, seed: int):
        self.area, self.device, self.dt = area, device, dt
        self.substeps = round(dt / DT)
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"память пар: шаг мозга {dt} мс не кратен шагу авторов {DT} мс")
        if area.E.size != NE or area.I.size != NI or area.I.start != area.E.stop:
            raise ValueError(f"память пар: нужно {NE} E и {NI} I подряд, в зоне {area.E.size} и {area.I.size}")
        n = self.n = NE + NI
        g = torch.Generator().manual_seed(seed * 7907 + 61)
        W = torch.zeros(n, n)                                   # [до, после], как weights[i, j] у авторов
        W[:NE, :NE] = JEE0
        W[:NE, NE:] = JIE
        W[NE:, :NE] = JEI0
        W[NE:, NE:] = JII
        W *= (torch.rand(n, n, generator=g) < P).float()
        W.fill_diagonal_(0.0)
        self.W = W.to(device)
        self.mask = (self.W > 0).float()
        self.sumwee0 = self.W[:NE, :NE].sum(0)
        self.nee = (self.mask[:NE, :NE].sum(0)).clamp(min=1)
        idx = torch.arange(n, device=device)
        self.e_dyn = idx < NE - 1                               # «cc < Ne» у авторов (клетка Ne — динамика I)
        self.e_syn = (idx < NE).float()
        self.jx = torch.where(self.e_dyn, JEX, JIX)
        self.rx = torch.where(self.e_dyn, REX, RIX).float()
        # Ансамбли слов и вход: клетка E — член слова с вероятностью 0.05; входы — случайные клетки L4 плиток её слов.
        n_words = len(word_l4)
        member = torch.rand(n_words, NE, generator=g) < PMEMBER
        self.members = [member[w].nonzero().squeeze(1).to(device) for w in range(n_words)]
        src = torch.full((NE, K_IN), -1, dtype=torch.long)
        for c in range(NE):
            ws = member[:, c].nonzero().squeeze(1)
            if len(ws) == 0:
                continue
            pick_w = ws[torch.randint(0, len(ws), (K_IN,), generator=g)]
            for j, w in enumerate(pick_w.tolist()):
                pool = word_l4[w]
                src[c, j] = int(pool[torch.randint(0, len(pool), (1,), generator=g)])
        keep = src >= 0
        self.in_post = torch.arange(NE)[:, None].expand(NE, K_IN)[keep].to(device)
        self.in_pre = src[keep].to(device)
        # Выход: у клетки L2/3 плитки слова K_OUT входов от членов его ансамбля.
        outs_src, outs_dst = [], []
        for w in range(n_words):
            mem = self.members[w].cpu()
            tgt = word_l23[w].cpu()
            if len(mem) == 0 or len(tgt) == 0:
                continue
            pick = mem[torch.randint(0, len(mem), (len(tgt), K_OUT), generator=g)]
            outs_src.append(pick.reshape(-1))
            outs_dst.append(tgt[:, None].expand(len(tgt), K_OUT).reshape(-1))
        self.out_src = torch.cat(outs_src).to(device) if outs_src else torch.zeros(0, dtype=torch.long, device=device)
        self.out_dst = torch.cat(outs_dst).to(device) if outs_dst else torch.zeros(0, dtype=torch.long, device=device)
        # Вход в мВ у клетки мозга за шаг: PSP / доля шага в мембране (dv = вход · decay_m).
        self.out_w = PSP_OUT / decay_m[self.out_dst].clamp(min=1e-6)
        self.n_brain = decay_m.numel()
        self.drive_buf = torch.zeros(self.n_brain, device=device)
        z = lambda: torch.zeros(n, device=device)
        gd = torch.Generator(device=device).manual_seed(seed * 7907 + 62)
        self.v = VRE + (VTH0 - VRE) * torch.rand(n, device=device, generator=gd)
        self.vth = torch.full((n,), VTH0, device=device)
        self.wad = torch.full((n,), AW * (VRE - VLEAKE), device=device)
        self.ref = z()
        self.xer, self.xed, self.xir, self.xid = z(), z(), z(), z()
        self.inE, self.inI = z(), z()
        self.ytr, self.u, self.vv, self.x = z(), z(), z(), z()
        self.dropped = torch.zeros(1, device=device)
        self.plastic = True
        self._norm_ms = 0.0

    @property
    def learning(self) -> bool:
        return self.plastic

    @learning.setter
    def learning(self, on: bool) -> None:
        self.plastic = bool(on)

    def _substep(self, ext: torch.Tensor) -> torch.Tensor:
        e = self.e_dyn
        arrivals = torch.poisson(self.rx * DT)
        self.inE += arrivals * self.jx + ext
        self.xer += -DT * self.xer / TAUER + self.inE
        self.xed += -DT * self.xed / TAUED + self.inE
        self.xir += -DT * self.xir / TAUIR + self.inI
        self.xid += -DT * self.xid / TAUID + self.inI
        v = self.v
        self.ytr -= DT * self.ytr / TAUY
        self.vth = torch.where(e, self.vth + DT * (VTH0 - self.vth) / TAUTH, self.vth)
        self.wad = torch.where(e, self.wad + DT * (AW * (v - VLEAKE) - self.wad) / TAUW, self.wad)
        self.u = torch.where(e, self.u + DT * (v - self.u) / TAUU, self.u)
        self.vv = torch.where(e, self.vv + DT * (v - self.vv) / TAUV, self.vv)
        self.x = torch.where(e, self.x - DT * self.x / TAUX, self.x)
        free = self.ref <= 0
        ge = (self.xed - self.xer) / (TAUED - TAUER)
        gi = (self.xid - self.xir) / (TAUID - TAUIR)
        syn = ge * (EREV - v) / C + gi * (IREV - v) / C
        dve = (VLEAKE - v + DELTATHE * torch.exp(((v - self.vth) / DELTATHE).clamp(max=30.0))) / TAUE + syn - self.wad / C
        dvi = (VLEAKI - v) / TAUI + syn
        v = torch.where(free, v + DT * torch.where(e, dve, dvi), v)
        spk = free & torch.where(e, v > VPEAK, v > VTH0)
        self.wad = torch.where(spk & e, self.wad + BW, self.wad)
        self.v = torch.where(spk, torch.full_like(v, VRE), v)
        self.ref = torch.where(spk, torch.full_like(v, TAUREF), self.ref - DT)
        sf = spk.float()
        self.ytr += sf
        self.x = torch.where(spk & e, self.x + 1.0 / TAUX, self.x)
        self.vth = torch.where(spk & e, torch.full_like(v, VTH0 + ATH), self.vth)
        W = self.W
        exc = sf * self.e_syn
        inh = sf - exc
        self.inE = exc @ W
        self.inI = inh @ W
        if self.plastic:
            se = (sf * e.float())[:NE]
            si = inh[NE:]
            m_ie = self.mask[NE:, :NE]
            blk = W[NE:, :NE]
            blk += ETA * (self.ytr[NE:, None] * se[None, :] + si[:, None] * (self.ytr[None, :NE] - 2 * R0 * TAUY))
            W[NE:, :NE] = blk.clamp(JEIMIN, JEIMAX) * m_ie
            gain = DT * ALTP * (self.v[:NE] - THLTP) * (self.vv[:NE] - THLTD)
            gain = gain * (e[:NE] & (self.v[:NE] > THLTP) & (self.vv[:NE] > THLTD)).float()
            ltd = ALTD * (self.u[:NE] - THLTD).clamp(min=0.0)
            ee = W[:NE, :NE] - se[:, None] * ltd[None, :] + self.x[:NE, None] * gain[None, :]
            W[:NE, :NE] = ee.clamp(JEEMIN, JEEMAX) * self.mask[:NE, :NE]
        return spk

    def step(self, inp: torch.Tensor, own: torch.Tensor, spikes: torch.Tensor):
        """Шаг мозга: вход — спайки клеток L4 слов прошлого шага (в первом подшаге); выход — v и спайки зоны."""

        ext = torch.zeros(self.n, device=self.device)
        ext[:NE].index_add_(0, self.in_post, spikes[self.in_pre].float() * JEX)
        fired = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for k in range(self.substeps):
            fired |= self._substep(ext if k == 0 else torch.zeros_like(ext))
        # Выход в кору: вход клеток L2/3 плиток на следующий шаг мозга (engine.circuit_drive).
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[self.out_src].float() * self.out_w)
        return self.v.clamp(max=VPEAK), fired

    def drive(self) -> torch.Tensor:
        return self.drive_buf

    def advance_clock(self, steps: int) -> None:
        """Нормировка входов E → E каждые 20 мс (у авторов — dtnormalize), вне графа шага."""

        self._norm_ms += steps * self.dt
        if self._norm_ms < DTNORM:
            return
        self._norm_ms = 0.0
        ee = self.W[:NE, :NE]
        shift = (ee.sum(0) - self.sumwee0) / self.nee
        self.W[:NE, :NE] = (ee - shift[None, :] * self.mask[:NE, :NE]).clamp(JEEMIN, JEEMAX) * self.mask[:NE, :NE]

    def state_dict(self) -> dict:
        return {k: getattr(self, k).clone() for k in ("W", "v", "vth", "wad", "ref", "xer", "xed", "xir", "xid",
                                                       "inE", "inI", "ytr", "u", "vv", "x")}

    def load_state_dict(self, state: dict) -> None:
        for k, val in state.items():
            if hasattr(self, k):
                getattr(self, k).copy_(val.to(self.device))


def word_tiles(brain, layer: str) -> list[torch.Tensor]:
    """Клетки E слоя ассоциативной коры по плиткам слов порта (та же раскладка, что engine wiring="words")."""

    sensor = next(x for x in brain.sensors if x.name == "words")
    area = brain.areas[sensor.area]
    spec = next(a for a in brain.cfg.areas if a.name == sensor.area)
    pop = area.layers[layer]["E"]
    xy = brain._sheet_place(spec, area, pop)
    side = float(xy.max()) + 1e-6
    grid = math.ceil(math.sqrt(sensor.cols))
    tile = (xy[:, 0] / side * grid).long().clamp(max=grid - 1) + grid * (xy[:, 1] / side * grid).long().clamp(max=grid - 1)
    cells = torch.arange(pop.size, device=xy.device) + pop.start
    return [cells[tile == w] for w in range(sensor.cols)]
