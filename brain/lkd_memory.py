"""
Память пар — УПРОЩЕНИЕ (флаг cfg.pair_memory; ISSUES 61, «заменить на»: гиппокамп EC → DG → CA3 своим кодом):
корковая сеть с ансамблями Litwin-Kumar & Doiron 2014 (Nat Commun 5:5319, https://doi.org/10.1038/ncomms6319; код
авторов litwin-kumar_doiron_formation_2014, sim.jl — числа и уравнения отсюда; эталон tools/lkd2014.py). Ансамбли
складываются STDP по напряжению (Clopath et al. 2010) с тормозной пластичностью (Vogels et al. 2011) из
совместной активности и сами всплывают в покое — слова, звучавшие вместе, связываются и вспоминаются.

Стык с мозгом (своё, не из статьи — [подобрано], ISSUES 61):
  - ансамбль слова — клетки E зоны, каждая с вероятностью 0.05 на слово (как ансамбли авторов);
  - вход — как стимул авторов: прибавка к частоте пуассоновского внешнего входа клетки (rx += кГц, по JEX).
    От плитки L4 каждого своего слова у клетки K_IN входов; прибавка — K_IN × частота плитки (сглажена TAU_IN).
    Звучащее слово (плитка ~30 Гц, замер 2026-12-16) даёт +8 кГц — стимул протокола авторов, покой
    (0–2.6 Гц) — +0–0.7 кГц. Не сами спайки L4: в малом мозге на плитку 2–15 клеток, и 200 входов повторяли одну
    клетку ~25 раз — её спайк бил по всему ансамблю разом, зона перегревалась (E 11, I 100 Гц против 1.6 / 2.5 у
    авторов; ISSUES 61). В коре вход ансамбля собирают тысячи независимых клеток — пуассон по частоте плитки;
  - выход — клетки L2/3 E плитки слова получают K_OUT спайков-входов от клеток его ансамбля по PSP_OUT мВ;
  - пластичность — когда у мозга включена пластичность (follow_brain); нормировка входов E → E — каждые 20 мс вне
    графа шага (advance_clock).
Шаг 0.1 мс — 5 подшагов на шаг мозга, плотными операциями фиксированной формы (шаг записывается в граф CUDA:
состояние обновляется только на месте — copy_/+=; присваивание нового тензора граф не видит, при повторе он читает
застывшее состояние записи — так было до 2026-12-16: I зоны ~100 Гц в мозге при 2.5 у авторов).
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
K_IN = 267          # входов от плитки L4 каждого своего слова: слово ~30 Гц × 267 = 8 кГц — стимул авторов (sim.jl
                    # стимул +8 кГц даёт ансамблю 33 Гц; при делении 200 входов между словами клетки было +2.8 кГц,
                    # ансамбль ~11 Гц — Clopath не учит, 2026-12-16)
K_OUT = 40          # входов у клетки L2/3 плитки от её ансамбля
PSP_OUT = 0.4       # мВ на вход (E → E L2/3 человека 0.37 мВ, Campagnola et al. 2022)
K_SPK, K_LTP = 64, 640   # запас спайков и клеток с LTP на подшаг 0.1 мс (покой ~1 спайк, LTP ~60–100; при паре слов LTP > 256 — 41 тыс. потерь за учёбу; переполнение — self.dropped)
TAU_TRACE = 2000.0  # мс, след слова: вход растёт за TAU_IN, спадает за TAU_TRACE — услышанное держится ~2 с, как
                    # фонологическая кратковременная память (Baddeley, Thomson & Buchanan 1975, человек,
                    # https://doi.org/10.1016/S0022-5371(75)80045-4: удерживается то, что проговаривается за ~2 с);
                    # гиппокамп связывает события в окне секунд (BTSP, Bittner et al. 2017, мышь,
                    # https://doi.org/10.1126/science.aan3846). При 1 с слова чата (через 0.9 с) почти не
                    # перекрывались: самосвязи 2.9 → 18, пары — как чужие (стенд ритма чата, 2026-12-16) [упрощение]
LEARN_GAIN = 1.0    # множитель всех правил (Clopath LTP/LTD, Vogels): ускорение учёбы — гиппокамп связывает пару с 1–2
                    # раз (BTSP), сеть авторов — за десятки секунд совместной активности; баланс правил и нормировка
                    # авторов сохраняются [упрощение, ISSUES 61]; у зоны — cfg.pair_memory_gain
TRACE_ON = 0.015    # кГц: в память идёт только сильный вход (слово ~30 Гц), не шум покоя (1–3 Гц, одиночный спайк
                    # плитки из 8 клеток — скачок ~6 Гц): без порога след держал шум — ансамбли в покое 10 Гц, а
                    # прямой шум плитки (267 входов следуют за 9 клетками) качал ансамбль целиком — ложные вспышки в
                    # покое, прибор не отличал их от вспомненного (2026-12-16). В покое — фон авторов [упрощение]
HOLD_RATE = 0.03    # кГц: удерживаемое слово — как звучащее (плитка ~30 Гц, замер мозга 2026-12-16)
TAU_IN = 50.0       # мс, сглаживание частоты плитки L4: пачка T-тока одной клетки (3 спайка) даёт ~7 Гц < TRACE_ON, слово
                    # 200 мс × 30 Гц — 29 Гц (при 20 мс пачка шума запускала след, 2026-12-16) [подобрано: слово ≫ τ ≫ пачка]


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
        # Ансамбли слов и вход: клетка E — член слова с вероятностью 0.05; от каждого своего слова — K_IN входов.
        n_words = len(word_l4)
        member = torch.rand(n_words, NE, generator=g) < PMEMBER
        self.members = [member[w].nonzero().squeeze(1).to(device) for w in range(n_words)]
        # Число входов клетки от каждого слова и плитки L4 (частота плитки = спайки / клеток / шаг).
        cnt = member.t().float() * K_IN                         # полный стимул от каждого своего слова
        self.in_count = cnt.to(device)                          # [NE, слов]
        self.tile_cells = torch.cat([t.cpu() for t in word_l4]).to(device)
        self.tile_of = torch.cat([torch.full((len(t),), w) for w, t in enumerate(word_l4)]).to(device)
        self.tile_n = torch.tensor([max(len(t), 1) for t in word_l4], dtype=torch.float32, device=device)
        self.tile_rate = torch.zeros(n_words, device=device)    # кГц на клетку плитки, сглаженная
        self.trace = torch.zeros(n_words, device=device)        # след слова (TAU_TRACE)
        self.extra = torch.zeros(n, device=device)              # прибавка к rx, кГц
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
        self.dropped = torch.zeros(1, device=device)            # переполнение запаса спайков (движок предупреждает)
        self.stdp_dropped = torch.zeros(1, device=device)       # переполнение запаса LTP (как CA3, circuit.py)
        self.plastic = True
        self.learn_gain = LEARN_GAIN
        self._norm_ms = 0.0

    @property
    def learning(self) -> bool:
        return self.plastic

    @learning.setter
    def learning(self, on: bool) -> None:
        self.plastic = bool(on)

    def _substep(self) -> torch.Tensor:
        e = self.e_dyn
        arrivals = torch.poisson((self.rx + self.extra) * DT)
        self.inE += arrivals * self.jx
        self.xer += -DT * self.xer / TAUER + self.inE
        self.xed += -DT * self.xed / TAUED + self.inE
        self.xir += -DT * self.xir / TAUIR + self.inI
        self.xid += -DT * self.xid / TAUID + self.inI
        v = self.v
        self.ytr -= DT * self.ytr / TAUY
        self.vth.copy_(torch.where(e, self.vth + DT * (VTH0 - self.vth) / TAUTH, self.vth))
        self.wad.copy_(torch.where(e, self.wad + DT * (AW * (v - VLEAKE) - self.wad) / TAUW, self.wad))
        self.u.copy_(torch.where(e, self.u + DT * (v - self.u) / TAUU, self.u))
        self.vv.copy_(torch.where(e, self.vv + DT * (v - self.vv) / TAUV, self.vv))
        self.x.copy_(torch.where(e, self.x - DT * self.x / TAUX, self.x))
        free = self.ref <= 0
        ge = (self.xed - self.xer) / (TAUED - TAUER)
        gi = (self.xid - self.xir) / (TAUID - TAUIR)
        syn = ge * (EREV - v) / C + gi * (IREV - v) / C
        dve = (VLEAKE - v + DELTATHE * torch.exp(((v - self.vth) / DELTATHE).clamp(max=30.0))) / TAUE + syn - self.wad / C
        dvi = (VLEAKI - v) / TAUI + syn
        v = torch.where(free, v + DT * torch.where(e, dve, dvi), v)
        spk = free & torch.where(e, v > VPEAK, v > VTH0)
        self.wad.copy_(torch.where(spk & e, self.wad + BW, self.wad))
        self.v.copy_(torch.where(spk, torch.full_like(v, VRE), v))
        self.ref.copy_(torch.where(spk, torch.full_like(v, TAUREF), self.ref - DT))
        sf = spk.float()
        self.ytr += sf
        self.x.copy_(torch.where(spk & e, self.x + 1.0 / TAUX, self.x))
        self.vth.copy_(torch.where(spk & e, torch.full_like(v, VTH0 + ATH), self.vth))
        W = self.W
        # Только строки/столбцы выстреливших клеток — как sim.jl (цикл по спайкам); запас K_SPK фиксирован ради графа.
        val, idx = torch.topk(sf, K_SPK)
        on = val > 0
        self.dropped += (sf.sum() - on.sum()).clamp(min=0)
        is_e = idx < NE
        rows = W[idx]
        self.inE.copy_((rows * (on & is_e).float()[:, None]).sum(0))
        self.inI.copy_((rows * (on & ~is_e).float()[:, None]).sum(0))
        if self.plastic:
            on_e = (on & is_e & e[idx]).float()
            on_i = (on & ~is_e).float()
            pre_e = idx.clamp(max=NE - 1)
            pre_i = idx.clamp(min=NE)
            # Vogels: спайк E (после) — столбец от I растёт на ytr(I); спайк I (до) — строка к E на ytr(E) − 2 r0 τy.
            col = W[NE:, pre_e] + self.learn_gain * ETA * self.ytr[NE:, None] * on_e[None, :]
            W[NE:, pre_e] = torch.where(on_e[None, :] > 0, col.clamp(JEIMIN, JEIMAX) * self.mask[NE:, pre_e], W[NE:, pre_e])
            row = W[pre_i, :NE] + self.learn_gain * ETA * on_i[:, None] * (self.ytr[None, :NE] - 2 * R0 * TAUY)
            W[pre_i, :NE] = torch.where(on_i[:, None] > 0, row.clamp(JEIMIN, JEIMAX) * self.mask[pre_i, :NE], W[pre_i, :NE])
            # Clopath: LTD — строка выстрелившей E (до); LTP — столбцы E (после) выше порогов v и v̄.
            ltd = self.learn_gain * ALTD * (self.u[:NE] - THLTD).clamp(min=0.0)
            row = W[pre_e, :NE] - on_e[:, None] * ltd[None, :]
            W[pre_e, :NE] = torch.where(on_e[:, None] > 0, row.clamp(JEEMIN, JEEMAX) * self.mask[pre_e, :NE], W[pre_e, :NE])
            gain = self.learn_gain * DT * ALTP * (self.v[:NE] - THLTP) * (self.vv[:NE] - THLTD)
            gain = gain * (e[:NE] & (self.v[:NE] > THLTP) & (self.vv[:NE] > THLTD)).float()
            gv, post = torch.topk(gain, K_LTP)
            self.stdp_dropped += ((gain > 0).sum() - (gv > 0).sum()).clamp(min=0)
            col = W[:NE, post] + self.x[:NE, None] * gv[None, :]
            W[:NE, post] = torch.where(gv[None, :] > 0, col.clamp(JEEMIN, JEEMAX) * self.mask[:NE, post], W[:NE, post])
        return spk

    @torch.compiler.disable
    def step(self, inp: torch.Tensor, own: torch.Tensor, spikes: torch.Tensor):
        # Вне torch.compile: Triton не собирает слитое ядро шага (PassManager::run failed, 2026-12-16); ядра всё
        # равно пишутся в граф CUDA шага мозга — скорость как на стенде tools/pair_memory_iso.py.
        """Шаг мозга: вход — частота плиток L4 слов (прибавка к пуассону, как стимул авторов); выход — v и спайки."""

        now = torch.zeros_like(self.tile_rate).index_add_(0, self.tile_of, spikes[self.tile_cells].float())
        now = now / self.tile_n / self.dt                       # кГц
        self.tile_rate += (now - self.tile_rate) * (self.dt / TAU_IN)
        strong = self.tile_rate * (self.tile_rate > TRACE_ON).float()
        self.trace.copy_(torch.maximum(strong, self.trace * math.exp(-self.dt / TAU_TRACE)))
        # Удержание: пока след выше порога — полный вход слова, как звучащее (стойкая активность задержки ровная —
        # Funahashi, Bruce & Goldman-Rakic 1989, обезьяна, ПФК, https://doi.org/10.1152/jn.1989.61.2.331), затем
        # выкл. С затухающим следом второе слово торможением гасило первое — пара не связывалась (стенд, 2026-12-16).
        held = (self.trace > TRACE_ON).float() * HOLD_RATE
        self.extra[:NE] = self.in_count @ torch.maximum(self.tile_rate * (self.tile_rate > TRACE_ON).float(), held)
        fired = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for _ in range(self.substeps):
            fired |= self._substep()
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
                                                       "inE", "inI", "ytr", "u", "vv", "x", "tile_rate", "trace")}

    def load_state_dict(self, state: dict) -> None:
        for k, val in state.items():
            if hasattr(self, k):
                getattr(self, k).copy_(val.to(self.device))


def word_tiles(brain, layer: str, area: str | None = None, kind: str = "E", group: bool = False):
    """Клетки слоя ассоциативной коры по плиткам слов порта (та же раскладка, что engine wiring="words");
    area — другая зона коры с той же раскладкой плиток (речевая моторная кора при cfg.speech_out); kind — тип клеток
    слоя (E, PV…); group — вместо списка плиток слово каждой клетки (вне плиток −1)."""

    sensor = next(x for x in brain.sensors if x.name == "words")
    name = area or sensor.area
    area = brain.areas[name]
    spec = next(a for a in brain.cfg.areas if a.name == name)
    pop = area.layers[layer][kind]
    xy = brain._sheet_place(spec, area, pop)
    # Сторона листа — по E слоя (все типы на одном квадрате, _sheet_place): у малой популяции максимум места меньше.
    side = float(brain._sheet_place(spec, area, area.layers[layer]["E"]).max()) + 1e-6
    grid = math.ceil(math.sqrt(sensor.cols))
    tile = (xy[:, 0] / side * grid).long().clamp(min=0, max=grid - 1) \
        + grid * (xy[:, 1] / side * grid).long().clamp(min=0, max=grid - 1)
    if group:
        return torch.where(tile < sensor.cols, tile, torch.full_like(tile, -1))
    cells = torch.arange(pop.size, device=xy.device) + pop.start
    return [cells[tile == w] for w in range(sensor.cols)]
