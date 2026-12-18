"""
Зона с типами клеток по готовой модели: CA3 Kopsick et al. 2024 (J Comput
Neurosci, https://doi.org/10.1007/s10827-024-00881-3; сеть — код авторов,
data/anatomy/hippocampus/ca3_kopsick.json, разбор — tools/ca3_kopsick_extract.py,
docs/transfer/CA3_TRANSFER.md). 8 типов клеток (пирамидные + 7 тормозных), клетки
Izhikevich 2007 (9 параметров), 51 связь со своими проводимостью, временем
спада и Tsodyks–Markram, фон по типу. Без специфичности типов сеть CA3
неустойчива (Kopsick et al. 2023, https://doi.org/10.1007/s12559-021-09954-2)
— у нас прежний CA3 «E + 10% I» был двустабилен (CHAT_PLAN шаг 3, циклы 3–4).

Зубчатая — та же сеть зоны: 4 типа Dyhrfjeld-Johnsen et al. 2007, без фона
авторов, HIPP — AdEx (data/anatomy/hippocampus/dg_dyhrfjeld.json, tools/dg_extract.py).

Счёт — как в эталоне tools/ca3_kopsick.py (ядро CARLsim6 feat/ca3net),
перенесённый на шаг мозга dt (0.5 мс):
  - спад STP по связи: u ×(1 − dt/τ_u), x += (1 − x)·dt/τ_x;
  - спад проводимости ×(1 − dt/τ_d) — тот же заряд, что ×(1 − 1/τ_d) за 1 мс у
    CARLsim (сумма ряда × шаг = τ_d);
  - задержка 1 мс (delay_ms связей) — round(1/dt) шагов мозга;
  - доставка: u⁺ = u + U(1 − u⁻), x⁺ = x − u⁺x⁻, Δg = вес × g × u⁺x⁻/U;
  - фон lognormal(μ, σ типа) × U(0, 1) пА, потолок, новый каждую 1 мс;
  - мембрана: RK4 подшагами ≤ 0.2 мс, ток = фон − g_AMPA(v − 0) − g_GABAa(v + 70)
    + вход мозга; спайк при v > vpeak → v = c, u += d; рефрактерность 1 мс
    после спайка на последнем подшаге шага (как в ядре CARLsim).

Связи: вероятность авторов × (клеток получателя у авторов / у нас) — у
клетки столько же входов, сколько у авторов (проверено эталоном: 10 000
клеток с числом входов авторов держат тот же покой, 6c25b0b).

Вход мозга (пути DG → CA3, EC → CA3 и их среднее поле, вещества) приходит в
мВ движка — «ток в мВ покоя» LIF-клетки, у которой вес пути = измеренный
ВПСП / пик (engine._psp_peak). Перевод в пА — множителем типа, при котором
пик ВПСП клетки Izhikevich в покое тот же (set_input_gain): вес пути по-прежнему
означает измеренный ВПСП.

Шаг без синхронизаций с процессором (пишется в CUDA Graph): события —
плотным списком постоянной ёмкости (EventTable движка).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy"

# Реверсия AMPA / ГАМК-А у авторов (CARLsim6: 0 и −70 мВ).
E_AMPA, E_GABAA = 0.0, -70.0
# Подшаг RK4 у авторов — 0.2 мс (5 на 1 мс); у нас — не длиннее.
RK4_MAX_MS = 0.2
# Нижняя граница v у CARLsim (−90 мВ).
V_FLOOR = -90.0
# Сглаживание частоты источника недостающих входов (как у недостающих
# таламических, cfg.tc_missing_tau_ms) [допущение].
MISSING_TAU_MS = 50.0


def largest_remainder(total: int, weights: list[float]) -> list[int]:
    """Целые доли total пропорционально weights (сумма ровно total)."""

    s = sum(weights)
    raw = [total * w / s for w in weights]
    out = [int(math.floor(r)) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - out[i]))[: total - sum(out)]:
        out[i] += 1
    return out


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def principal(net: dict) -> str:
    """
    Главный тип сети (главные клетки зоны, area.E): поле «principal» или
    единственный возбуждающий тип (CA3 Kopsick).
    """

    if "principal" in net:
        return net["principal"]

    exc = [g for g, x in net["groups"].items() if x["excitatory"]]

    if len(exc) != 1:
        raise ValueError("сеть зоны: возбуждающих типов несколько — укажите principal")
    return exc[0]


def inhibitory_share(net: dict) -> float:
    """
    Доля клеток сети не главного типа — для AreaSpec.local_inhibitory: они
    стоят на местах area.I (у CA3 — тормозные, у зубчатой ещё и мшистые).
    """

    groups = net["groups"]
    total = sum(g["cells"] for g in groups.values())
    return 1.0 - groups[principal(net)]["cells"] / total


class TypedCircuit:
    """
    Сеть зоны по данным авторов на клетках зоны мозга: главные (area.E) —
    главный тип сети (principal), места area.I — остальные типы по долям
    авторов (тормозные и, у зубчатой, мшистые). Состояние клеток (v, u) —
    своё; мозг видит их спайки и v.
    """

    def __init__(self, net: dict, area, dt: float, device: torch.device, generator: torch.Generator,
                 compact: bool, capacity: float):
        self.area = area
        self.device = device
        self.dt = dt
        groups = net["groups"]
        main = principal(net)
        rest = [g for g in groups if g != main]

        # Клеток по типам: главные — area.E, остальные — area.I по долям авторов.
        sizes = {main: area.E.size}
        sizes.update(zip(rest, largest_remainder(area.I.size, [groups[g]["cells"] for g in rest])))
        self.names = [main] + rest
        self.size = sizes
        offsets = [0]
        for g in self.names[:-1]:
            offsets.append(offsets[-1] + sizes[g])
        self.start = dict(zip(self.names, offsets))
        self.n = n = area.E.size + area.I.size
        self.first = area.E.start

        if area.I.start != area.E.stop:
            raise ValueError("сеть зоны: E и I зоны должны идти подряд")

        def per_cell(key):
            return torch.cat([torch.full((sizes[g],), float(groups[g][key])) for g in self.names]).to(device)

        # Тип с моделью AdEx (Brette & Gerstner 2005; поле model: "adex"):
        # C dv/dt = −gL(v − EL) + gL·ΔT·exp((v − VT)/ΔT) − w + I, τw dw/dt =
        # a(v − EL) − w — то же, что u Izhikevich при a = 1/τw, b = a_AdEx,
        # vr = EL; k = 0 (квадратичного члена нет). У Izhikevich gL = 0.
        for g in self.names:
            x = groups[g]
            if x.get("model") == "adex":
                x.setdefault("k", 0.0)
                x.setdefault("vt", x["VT"])
            else:
                x.setdefault("gL", 0.0)
                x.setdefault("EL", 0.0)
                x.setdefault("VT", 0.0)
                x.setdefault("deltaT", 1.0)
        self.gL, self.EL, self.VT, self.dT = per_cell("gL"), per_cell("EL"), per_cell("VT"), per_cell("deltaT")
        self.C, self.k, self.vr, self.vt = per_cell("C"), per_cell("k"), per_cell("vr"), per_cell("vt")
        self.a, self.b, self.vpeak = per_cell("a"), per_cell("b"), per_cell("vpeak")
        self.c, self.d = per_cell("c"), per_cell("d")
        # Фон авторов (lognormal по типу) — у сети, подобранной на покой без
        # входных зон (CA3 Kopsick); у сети без фона (зубчатая Hippocampome)
        # весь вход — пути мозга.
        self.has_background = all("background_mu" in groups[g] for g in self.names)
        if self.has_background:
            self.mu, self.sigma = per_cell("background_mu"), per_cell("background_sigma")
        self.cap = float(net["background_cap_pa"])
        # Разброс фона вокруг его среднего (диагностика стыка, tools/ca3_margin.py
        # bgvar=): 1 — фон авторов; среднее (E[lognormal × U(0,1)] =
        # e^(μ+σ²/2)/2) не меняется.
        self.bg_scale = 1.0
        if self.has_background:
            self.bg_mean = torch.exp(self.mu + self.sigma ** 2 / 2) / 2
        self.type_of = torch.cat([torch.full((sizes[g],), i, dtype=torch.long) for i, g in enumerate(self.names)]).to(device)
        # Шаги мозга на 1 мс (фон и задержка авторов — по 1 мс).
        self.per_ms = max(1, round(1.0 / dt))
        refractory = per_cell("refractory_ms")
        self.ref_ms = refractory
        # Проверка ядра CARLsim6 feat/ca3net (JK_CA3_SNN, kernel_findFiring): спайк засчитывается, только
        # если с прошлого засчитанного прошло больше refractory_ms (у сети авторов CA3; поле spike_ref_check).
        self.spike_ref_check = bool(net.get("spike_ref_check", False))
        self.ref_steps = torch.round(refractory / dt).clamp(min=1).to(torch.int32)
        self.substeps = max(1, math.ceil(dt / RK4_MAX_MS - 1e-9))

        # Слоты STP (связь × пресинаптическая клетка) и проводимости (связь ×
        # получатель).
        links = net["links"]
        delays = {int(link["delay_ms"]) for link in links}
        if len(delays) != 1:
            raise ValueError("сеть зоны: задержки связей разные — нужна очередь по задержкам")
        self.delay_steps = max(1, round(delays.pop() / dt))
        stp_pre, stp_U, stp_iu, stp_ix, stp_scale = [], [], [], [], []
        g_cell, g_decay, g_exc = [], [], []
        # Топография (поле bins у сети, axon_profile у типов — зубчатая,
        # Morgan & Soltesz 2008): построенные синапсы — с вероятностью пары у
        # авторов на том же расстоянии по длине зоны (доля общих источников
        # — их), недостающие до числа входов по данным — независимыми
        # событиями своей клетки (_missing_step).
        self.topo = "bins" in net and all("axon_profile" in groups[g] for g in self.names)
        stp_link, g_link = [], []
        stp_off, g_off = [], []
        s_total = g_total = 0

        for link in links:
            pre, post = link["pre"], link["post"]
            npre, npost = sizes[pre], sizes[post]
            stp_off.append(s_total)
            g_off.append(g_total)
            stp_pre.append(torch.arange(npre) + self.start[pre])
            stp_U.append(torch.full((npre,), link["U"]))
            stp_iu.append(torch.full((npre,), dt / link["tau_u_ms"]))
            stp_ix.append(torch.full((npre,), dt / link["tau_x_ms"]))
            # Входов у клетки по данным больше, чем клеток-источников у нас:
            # связь со всеми, сила × недостающая доля (средний вход тот же)
            # [своё: при малой популяции-источнике].
            factor = 1.0 if self.topo else max(1.0, self._p(link, groups, sizes))
            stp_scale.append(torch.full((npre,), link["weight"] * link["g"] / link["U"] * factor))
            stp_link.append(torch.full((npre,), len(stp_link), dtype=torch.long))
            g_link.append(torch.full((npost,), len(g_link), dtype=torch.long))
            g_cell.append(torch.arange(npost) + self.start[post])
            g_decay.append(torch.full((npost,), 1.0 - dt / link["tau_d_ms"]))
            g_exc.append(torch.full((npost,), bool(groups[pre]["excitatory"])))
            s_total += npre
            g_total += npost

        # Фиктивные ячейки в конце: на них указывают пустые места списка событий.
        self.dummies = 1024

        def cat(xs, dtype=torch.float32, pad=0.0):
            return torch.cat(xs + [torch.full((self.dummies,), pad)]).to(device=device, dtype=dtype)

        self.stp_pre = cat(stp_pre, torch.long, n)
        self.stp_U = cat(stp_U, pad=1.0)
        self.stp_iu = cat(stp_iu)
        self.stp_ix = cat(stp_ix)
        self.stp_scale = cat(stp_scale)
        self.n_stp = s_total
        self.g_cell = cat(g_cell, torch.long, n)
        self.g_decay = cat(g_decay)
        self.g_exc = cat(g_exc, torch.bool, False)
        self.n_g = g_total
        self.stp_link = cat(stp_link, torch.long, len(links))
        self.g_link = torch.cat(g_link).to(device)
        self.link_pre = torch.tensor([self.names.index(link["pre"]) for link in links], device=device)
        self.link_npre = torch.tensor([float(sizes[link["pre"]]) for link in links], device=device)
        self.link_scale = torch.tensor([link["weight"] * link["g"] / link["U"] for link in links], device=device)
        self.n_links = len(links)
        self.type_sizes = torch.tensor([float(sizes[g]) for g in self.names], device=device)
        # Недостающих входов на слот проводимости (связь × получатель).
        missing = torch.zeros(g_total, device=device)

        if self.topo:
            bins = int(net["bins"])
            bin_of = {g: (torch.arange(sizes[g], device=device) * bins // sizes[g]) for g in self.names}
            profile = {g: torch.tensor(groups[g]["axon_profile"], device=device) for g in self.names}
            centre = (len(profile[self.names[0]]) - 1) // 2
            offsets = torch.arange(bins, device=device)
            # S[b] — сумма профиля по всем местам источника для получателя в b.
            reach = {g: profile[g][(offsets[None, :] - offsets[:, None]) + centre].sum(1) for g in self.names}
            self.link_A = []
            for i, link in enumerate(links):
                pre = link["pre"]
                conv = link["p"] * groups[pre]["cells"]
                # Вероятность пары у авторов: A × профиль(смещение); A — чтобы у
                # клетки было conv входов (их клеток источника на место × S).
                self.link_A.append(conv / (groups[pre]["cells"] / bins * float(reach[pre].mean())))
            self._bins, self._bin_of, self._profile, self._centre, self._reach = bins, bin_of, profile, centre, reach

        # Синапсы: случайно с вероятностью авторов × (их клеток получателя /
        # наших) — у клетки число входов авторов; по пресинаптической клетке.
        keys, syn_g, syn_s = [], [], []
        by_pre: dict[str, list[int]] = {}
        for i, link in enumerate(links):
            by_pre.setdefault(link["pre"], []).append(i)

        for g in self.names:
            npre = sizes[g]
            mine = by_pre.get(g, [])
            width = sum(sizes[links[i]["post"]] for i in mine) or 1
            chunk = max(1, 40_000_000 // width)

            for lo in range(0, npre, chunk):
                hi = min(npre, lo + chunk)

                for i in mine:
                    link = links[i]
                    npost = sizes[link["post"]]

                    if self.topo:
                        shift = self._bin_of[g][lo:hi, None] - self._bin_of[link["post"]][None, :] + self._centre
                        p = (self.link_A[i] * self._profile[g][shift]).clamp(max=1.0)
                    else:
                        p = min(1.0, self._p(link, groups, sizes))
                    mask = torch.rand((hi - lo, npost), generator=generator, device=device) < p
                    pre_l, post_l = mask.nonzero(as_tuple=True)
                    del mask
                    pre_l = pre_l + lo
                    keys.append(pre_l + self.start[g])
                    if self.topo:
                        missing.index_add_(0, post_l + g_off[i], torch.full_like(post_l, -1, dtype=torch.float32))
                    syn_g.append((post_l + g_off[i]).int())
                    syn_s.append((pre_l + stp_off[i]).int())

        if self.topo:
            # Недостающие: входов у клетки по данным (у края зоны — меньше, как у
            # авторов: conv × S[место] / среднее S) минус построенные.
            for i, link in enumerate(links):
                pre, post = link["pre"], link["post"]
                conv = link["p"] * groups[pre]["cells"]
                target = conv * self._reach[pre][self._bin_of[post]] / self._reach[pre].mean()
                missing[g_off[i]: g_off[i] + sizes[post]] += target
            self.g_missing = missing.clamp(min=0.0)
        else:
            self.g_missing = missing
        # Частота типа (спайков на клетку за шаг), сглажена, — для недостающих.
        self.rate_decay = 1.0 - dt / MISSING_TAU_MS

        keys = torch.cat(keys)
        self.synapses = len(keys)
        pad_g = torch.arange(self.dummies, device=device, dtype=torch.int32) + g_total
        pad_s = torch.arange(self.dummies, device=device, dtype=torch.int32) + s_total
        self.syn_g = torch.cat(syn_g + [pad_g]).long()
        self.syn_s = torch.cat(syn_s + [pad_s]).long()

        from brain.engine import EventTable

        # Строки таблицы — клетки зоны (n — фиктивная, пустое место списка).
        self.table = EventTable(keys, n + 1, self.synapses, self.dummies)
        del keys
        self.compact = compact

        if compact:
            # Ёмкость списка событий шага — доля синапсов, как у мозга
            # (cfg.event_capacity).
            self.table.prepare_compact(max(32768, int(self.synapses * capacity)), n, 1)
        # Выстреливших за шаг — не больше (остальные в dropped); при покое
        # CA3 ~10 спайков на шаг.
        self.max_fired = min(n, 4096)
        self.stdp = None
        self.in_state = False
        self.inh_state = False
        self.learning = False
        self.follow_brain = False
        if net.get("stdp"):
            self._init_stdp(net, links, g_off)
        self.reset_state()
        # мВ входа мозга → пА (set_input_gain; до вызова — 1) и вход мозга
        # при частотах покоя источников, мВ (set_rest_input; до вызова — 0).
        self.gain = torch.ones(n, device=device)
        self.rest_mv = torch.zeros(n, device=device)
        # Слова от плиток коры (память пар на CA3, brain/word_ca3.py; cfg.pair_ca3) — подключает движок.
        self.words = None
        self.encode_scale = None      # множитель передачи синапсов на время учёбы (память пар на CA3)

    def _init_stdp(self, net: dict, links: list, g_off: list) -> None:
        """
        STDP PC → PC авторов (setESTDP, ExpCurve; поле stdp сети) по ядру CARLsim6 feat/ca3net, как в эталоне
        tools/ca3_kopsick.py (контроль авторов воспроизведён: 40/65/95 предъявлений → 68.4/88.8/90.5% против
        59.5/87.1/87.7, CHAT_PLAN шаг 5):
          - вес на синапс (множитель wm к весу связи, начальный 1 = вес авторов 0.625), потолок связи;
          - время t — шаг доставки (у CARLsim спайк засчитан и доставлен в одну мс: наш шаг прихода
            соответствует их мс спайка, у пре и у поста одинаково); выстрелившие PC — t_post = t, затем LTP по
            входящим: Δ += A₊·e^(−(t − t_прихода)/τ₊) при t − t_прихода > 0; затем доставка, у её синапсов LTD:
            Δ += A₋·e^(−(t − t_post)/τ₋) при t − t_post ≥ 0 (у авторов A₋ > 0 — симметричное правило); вклад при
            Δt/τ < 25; ближайший сосед (последние времена);
          - вес += Δ раз в update_ms (CARLsim по умолчанию 1000 мс) — advance_clock, вне графа CUDA.
        Учится, когда learning (движок ставит = пластичность мозга, follow_brain).
        """

        main = self.names[0]
        key = f"{main}->{main}"
        st = net["stdp"][key]
        li = next(i for i, link in enumerate(links) if link["pre"] == main and link["post"] == main)
        dev, npc = self.device, self.size[main]
        self.a_plus, self.inv_tp = float(st["a_plus"]), 1.0 / float(st["tau_plus_ms"])
        self.a_minus, self.inv_tm = float(st["a_minus"]), 1.0 / float(st["tau_minus_ms"])
        self.update_ms = float(st["update_ms"])
        # Нормировка входов клетки после каждого обновления весов (поле normalize: "cell"; нет — как у авторов на
        # учёбе, без нормировки). У авторов вес / среднее · 0.625 — один раз перед вызовом (modifyMat.ipynb); в
        # живом мозге «перед вызовом» нет: сохранение суммарного веса входов клетки — гетеросинаптический баланс
        # (Royer & Paré 2003, https://doi.org/10.1038/nature01530, миндалина крысы). Множитель на клетку —
        # относительные веса (записанный образ) те же, среднее входов PC → PC — начальное.
        self.normalize = st.get("normalize")
        self.w0, self.wmax = float(links[li]["weight"]), float(links[li]["weight_max"])
        self.pp_g0, self.npc = g_off[li], npc
        total = self.synapses + self.dummies
        sg = self.syn_g
        self.is_pp = (sg >= self.pp_g0) & (sg < self.pp_g0 + npc)
        # Входящие синапсы PC → PC каждой PC — строки ширины max_in (пусто — фиктивный синапс), строка npc —
        # пустая (на неё указывают пустые места списка выстреливших).
        syn = self.is_pp.nonzero(as_tuple=True)[0]
        post = sg.index_select(0, syn) - self.pp_g0
        order = torch.sort(post, stable=True).indices
        post, syn = post[order], syn[order]
        cnt = torch.bincount(post, minlength=npc)
        width = int(cnt.max())
        first = torch.cumsum(cnt, 0) - cnt
        rank = torch.arange(len(post), device=dev) - first.index_select(0, post)
        self.in_tab = torch.full((npc + 1, width), self.synapses, dtype=torch.int32, device=dev)
        self.in_tab[post, rank] = syn.int()
        del syn, post, order, rank
        self.n_pp = int(cnt.sum())
        # Выстреливших PC за шаг в LTP — не больше (остальные в stdp_dropped); покой CA3 — единицы на шаг.
        self.ltp_cap = min(npc, 512)
        self.wm = torch.ones(total, device=dev)
        self.dw = torch.zeros(total, device=dev)
        self.stdp = st
        self.follow_brain = True
        self.clock_ms = 0.0
        self.clock_hook = None              # пластичность на шкале секунд (BTSP, brain/word_ca3.py) — каждый кусок

    def add_spike_input(self, pre_cells: torch.Tensor, k: int, psp_mv: float, tau_ms: float,
                        fac: tuple | None, rest_hz: float) -> None:
        """
        Вход клеток другой зоны синапсами сети (PathwaySpec.circuit_synapses) — на главные клетки: у каждой k
        случайных источников; проводимость AMPA (реверсия 0), спад tau_ms; Δg — при которой ВПСП клетки модели из
        покоя (v = vr, u = 0) = psp_mv (бисекция тем же RK4); облегчение fac = (p0, a, τ мс, степень) — множитель
        (p/p0)^степень по p до прибавки, p += a(1 − p) на спайк, p → p0 с τ (Prince et al. 2021, models.eMF_synapses).
        Фон авторов уже несёт этот вход в покое (их сеть без входных зон): средний ток пути при частоте покоя
        rest_hz вычитается из тока клетки. Задержка — 1 мс (как связи сети).
        """

        dev, npc = self.device, self.size[self.names[0]]
        n_pre = len(pre_cells)
        self.npc_in = npc
        g = torch.Generator(device=dev).manual_seed(int(n_pre) * 7919 + k)
        k = min(k, n_pre)
        self.in_pre_cells = pre_cells
        self.in_idx = torch.argsort(torch.rand(npc, n_pre, generator=g, device=dev), dim=1)[:, :k].contiguous()
        self.in_decay = 1.0 - self.dt / tau_ms
        # Δg на спайк (нС): ВПСП главной клетки из покоя = psp_mv.
        self.in_g = self._unit_conductance(psp_mv, tau_ms)
        p0, a, tau_f, expo = fac if fac is not None else (1.0, 0.0, 1.0, 0.0)
        self.in_fac = (float(p0), float(a), math.exp(-self.dt / float(tau_f)), float(expo))
        # Средний множитель облегчения в покое (пуассон rest_hz): p в стационаре E[p] из p̄ = p0 + (p̄(1−a) + a − p0)·
        # e^(−ISI/τ) при среднем ISI — достаточно для вычитания покоя [приближение].
        isi = 1000.0 / max(rest_hz, 1e-6)
        e = math.exp(-isi / float(tau_f)) if fac is not None else 0.0
        p_bar = (p0 * (1 - e) + a * e) / (1 - (1 - a) * e) if fac is not None else 1.0
        mult_rest = (p_bar / p0) ** expo if fac is not None else 1.0
        g_rest = k * rest_hz / 1000.0 * self.in_g * mult_rest * tau_ms
        self.in_rest_pa = g_rest * (0.0 - float(self.vr[0])) if g_rest > 0 else 0.0
        self.in_state = True
        print(f"сеть зоны: вход синапсами — {k} на клетку, Δg {self.in_g:.3f} нС (ВПСП {psp_mv} мВ), "
              f"ток покоя {self.in_rest_pa:.1f} пА вычитается", flush=True)
        self._reset_spike_input()

    def add_spike_input_inhibitory(self, spec: dict, contacts_per_pre: float, rest_hz: float) -> None:
        """
        Те же клетки-источники (add_spike_input — раньше) синапсами сети на тормозные типы (мшистые волокна → тормозные
        CA3, data/anatomy/hippocampus/mf_interneurons.json): у источника ~contacts_per_pre тормозных клеток (по одному
        синапсу) — у клетки k = contacts_per_pre × источников / тормозных случайных источников. Синапс — Tsodyks–
        Markram по типу клетки, как связи сети (CARLsim: u = u⁻(1 − dt/τ_u), x → 1 с τ_x, на спайк u⁺ = u + U(1 − u⁻),
        x⁺ = x − u⁺x, Δg = g·u⁺x⁻/U); состояние на пару (тип, источник); спад g — τ_d типа; AMPA, задержка как у
        add_spike_input. Средний ток покоя пути (пуассон rest_hz, стационар Tsodyks–Markram прогоном) вычитается:
        фон авторов уже несёт вход DG в покое.
        """

        if not self.in_state:
            raise ValueError("add_spike_input_inhibitory: сначала add_spike_input (общие источники и задержка)")
        dev, n_pre = self.device, len(self.in_pre_cells)
        npc = self.size[self.names[0]]
        n_inh = self.n - npc
        k = max(1, min(n_pre, round(contacts_per_pre * n_pre / n_inh)))
        g = torch.Generator(device=dev).manual_seed(int(n_pre) * 104729 + k)
        cells, typ, U, iu, ix, scale, dec = [], [], [], [], [], [], []
        types = [t for t in self.names[1:] if t in spec]
        for ti, t in enumerate(types):
            first = int((self.type_of == self.names.index(t)).nonzero()[0])
            m = self.size[t]
            p = spec[t]
            cells.append(torch.arange(first, first + m, device=dev))
            typ.append(torch.full((m,), ti, dtype=torch.long, device=dev))
            U.append(p["U"]); iu.append(self.dt / p["tau_u_ms"]); ix.append(self.dt / p["tau_x_ms"])
            scale.append(p["g"] / p["U"]); dec.append(torch.full((m,), 1.0 - self.dt / p["tau_d_ms"], device=dev))
        self.inh_cells = torch.cat(cells)
        self.inh_type = torch.cat(typ)
        self.inh_decay = torch.cat(dec)
        self.inh_U = torch.tensor(U, device=dev)[:, None]
        self.inh_iu = torch.tensor(iu, device=dev)[:, None]
        self.inh_ix = torch.tensor(ix, device=dev)[:, None]
        self.inh_scale = torch.tensor(scale, device=dev)[:, None]
        self.inh_idx = torch.argsort(torch.rand(len(self.inh_cells), n_pre, generator=g, device=dev), dim=1)[:, :k].contiguous()
        # Ток покоя: средний Δg на спайк при пуассоне rest_hz (прогон 200 с на CPU, float64) × частота × τ_d × (0 − vr).
        rest = []
        gen = torch.Generator().manual_seed(1)
        for ti, t in enumerate(types):
            p = spec[t]
            u, x, tot, n_sp = 0.0, 1.0, 0.0, 0
            steps = int(200_000 / self.dt)
            fire = (torch.rand(steps, generator=gen, dtype=torch.float64) < rest_hz * self.dt / 1000.0).nonzero().squeeze(1)
            last = 0
            for s in fire.tolist():
                gap = s - last
                u_dec = u * (1.0 - self.dt / p["tau_u_ms"]) ** gap
                x = 1.0 - (1.0 - x) * (1.0 - self.dt / p["tau_x_ms"]) ** gap
                u_new = u_dec + p["U"] * (1.0 - u)   # как в step: прибавка по u до спада (CARLsim)
                tot += u_new * x * p["g"] / p["U"]
                x -= u_new * x
                u, last, n_sp = u_new, s, n_sp + 1
            mean_dg = tot / max(n_sp, 1)
            rest.append(k * rest_hz / 1000.0 * mean_dg * p["tau_d_ms"])
        g_rest = torch.tensor(rest, device=dev)[self.inh_type]
        self.inh_rest_pa = g_rest * (0.0 - self.vr[self.inh_cells])
        self.inh_state = True
        print(f"сеть зоны: вход на тормозные синапсами — {k} на клетку ({len(self.inh_cells)} клеток, "
              f"{contacts_per_pre} контактов на источник), ток покоя {float(self.inh_rest_pa.mean()):.1f} пА вычитается",
              flush=True)
        self._reset_spike_input()

    def _inh_input_step(self, arrived: torch.Tensor) -> torch.Tensor:
        """Проводимость входа на тормозные за шаг (нС) по Tsodyks–Markram типа; arrived — пришедшие спайки источников."""
        u = self.inh_su * (1.0 - self.inh_iu)
        x = self.inh_sx + (1.0 - self.inh_sx) * self.inh_ix
        a = arrived[None, :]
        u_new = torch.where(a, u + self.inh_U * (1.0 - self.inh_su), u)
        eff = torch.where(a, u_new * self.inh_sx * self.inh_scale, 0.0)
        self.inh_sx.copy_(torch.where(a, x - u_new * self.inh_sx, x))
        self.inh_su.copy_(u_new)
        per_cell = eff[self.inh_type[:, None], self.inh_idx].sum(1)
        self.inh_g.mul_(self.inh_decay).add_(per_cell)
        return self.inh_g

    def _reset_spike_input(self) -> None:
        dev, npc = self.device, self.size[self.names[0]]
        self.in_gmf = torch.zeros(npc, device=dev)
        self.in_p = torch.full((len(self.in_pre_cells),), self.in_fac[0], device=dev)
        self.in_queue = torch.zeros(max(1, self.delay_steps - 1), len(self.in_pre_cells), dtype=torch.bool, device=dev)
        self.in_arrived = torch.zeros(len(self.in_pre_cells), dtype=torch.bool, device=dev)
        if getattr(self, "inh_state", False):
            nt = self.inh_U.shape[0]
            self.inh_su = torch.zeros(nt, len(self.in_pre_cells), device=dev)
            self.inh_sx = torch.ones(nt, len(self.in_pre_cells), device=dev)
            self.inh_g = torch.zeros(len(self.inh_cells), device=dev)

    def _unit_conductance(self, psp_mv: float, tau_ms: float) -> float:
        """Δg, при которой ВПСП главной клетки модели из покоя = psp_mv (бисекция, float64)."""
        i = 0
        names = ("C", "k", "vr", "vt", "a", "b", "gL", "EL", "VT", "dT")
        saved = {x: getattr(self, x) for x in names}
        for x in names:
            setattr(self, x, saved[x][i:i + 1].double())
        h = self.dt / self.substeps

        def peak(g0: float) -> float:
            v, u, gg, top = self.vr.clone(), torch.zeros_like(self.vr), g0, 0.0
            for _ in range(int(10 * tau_ms / self.dt) + 200):
                for _ in range(self.substeps):
                    v, u = self._membrane(v, u, -gg * (v - E_AMPA), h)
                top = max(top, float(v - self.vr))
                gg *= 1.0 - self.dt / tau_ms
            return top

        lo, hi = 0.0, 1.0
        while peak(hi) < psp_mv:
            hi *= 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if peak(mid) < psp_mv else (lo, mid)
        for x in names:
            setattr(self, x, saved[x])
        return 0.5 * (lo + hi)

    def _spike_input_step(self, brain_spikes: torch.Tensor) -> torch.Tensor:
        """Проводимость входа синапсами на главные клетки за шаг (нС)."""
        spk = brain_spikes.index_select(0, self.in_pre_cells) > 0
        if self.delay_steps > 1:
            slot = self.tick % self.in_queue.shape[0]
            arrived = self.in_queue.index_select(0, slot).squeeze(0)
            self.in_queue.index_copy_(0, slot, spk[None])
        else:
            arrived = spk
        self.in_arrived = arrived
        p0, a, decay, expo = self.in_fac
        p = p0 + (self.in_p - p0) * decay
        mult = (p / p0) ** expo if expo else torch.ones_like(p)
        self.in_p.copy_(p + arrived * a * (1.0 - p))
        hit = torch.where(arrived, mult, 0.0)
        self.in_gmf.mul_(self.in_decay).add_(hit[self.in_idx].sum(1) * self.in_g)
        return self.in_gmf

    def pp_weights(self) -> torch.Tensor:
        """Веса синапсов PC → PC (как wt у авторов)."""
        return self.wm[self.is_pp] * self.w0

    def set_pp_weights(self, w: torch.Tensor) -> None:
        self.wm[self.is_pp] = w / self.w0

    def advance_clock(self, steps: int) -> None:
        """
        Прожито steps шагов (вызывает движок между кусками графа или опыт): на каждой границе update_ms —
        вес += Δ, [0, потолок], Δ = 0 (updateSynapticWeights CARLsim). У движка граница — с точностью до
        куска графа (CHUNK шагов, 5 мс из 1000).
        """

        if self.stdp is None:
            return
        if self.clock_hook is not None:
            self.clock_hook(steps)
        before = self.clock_ms
        self.clock_ms += steps * self.dt
        if int(self.clock_ms // self.update_ms + 1e-9) > int(before // self.update_ms + 1e-9):
            w = (self.wm * self.w0 + self.dw).clamp(0.0, self.wmax) / self.w0
            self.wm.copy_(torch.where(self.is_pp, w, self.wm))
            self.dw.zero_()
            if self.normalize == "cell":
                self._normalize_cells()

    def _normalize_cells(self) -> None:
        """Входящие PC → PC каждой PC — к среднему множителю 1 (вес авторов 0.625), потолок связи."""
        rows = self.in_tab[: self.npc].long()
        real = rows < self.synapses
        w = self.wm.index_select(0, rows.reshape(-1)).view_as(rows)
        mean = (w * real).sum(1, keepdim=True) / real.sum(1, keepdim=True).clamp(min=1)
        w = (w / mean.clamp(min=1e-6)).clamp(max=self.wmax / self.w0)
        flat, ok = rows.reshape(-1), real.reshape(-1)
        self.wm.index_copy_(0, flat[ok], w.reshape(-1)[ok])

    @staticmethod
    def _p(link: dict, groups: dict, sizes: dict) -> float:
        """
        Вероятность связи у нас: авторов × (их клеток получателя / наших) —
        у клетки столько же входов, сколько у авторов (их вероятность × их
        клеток источника) при тех же долях типов. Больше 1 — входов по
        данным больше, чем у нас клеток источника.
        """

        return link["p"] * groups[link["post"]]["cells"] / sizes[link["post"]]

    # ------------------------------------------------------------------

    def reset_state(self) -> None:
        n, dev = self.n, self.device
        self.v = self.vr.clone()
        self.u = torch.zeros(n, device=dev)
        self.ref = torch.zeros(n, dtype=torch.int32, device=dev)
        self.su = torch.zeros(self.n_stp + self.dummies, device=dev)
        self.sx = torch.ones(self.n_stp + self.dummies, device=dev)
        self.G = torch.zeros(self.n_g + self.dummies, device=dev)
        # Очередь спайков на задержку: спайк шага s доставляется на шаге
        # s + delay_steps; движок отдаёт спайки прошлого шага — в очереди
        # delay_steps − 1 шагов (у CARLsim спайк 1-й мс доставляется во 2-й).
        self.queue = torch.zeros(max(1, self.delay_steps - 1), n, dtype=torch.bool, device=dev)
        self.ext = torch.zeros(n, device=dev)
        self.tick = torch.zeros(1, dtype=torch.long, device=dev)
        self.dropped = torch.zeros(1, device=dev)
        self.type_rate = torch.zeros(len(self.names), device=dev)
        # Времена — в шагах (int64: float32 теряет 0.5 мс после ~2 ч жизни); «не было» — далёкое прошлое.
        never = -(1 << 40)
        self.last_spike = torch.full((n,), never, dtype=torch.long, device=dev)
        self.stdp_dropped = torch.zeros(1, device=dev)
        if self.stdp is not None:
            # Шаг последнего спайка поста и прихода пре (строка n — «не было», для пустых мест).
            self.last_post = torch.full((n + 1,), never, dtype=torch.long, device=dev)
            self.last_arr = torch.full((n + 1,), never, dtype=torch.long, device=dev)
            self.dw.zero_()
        if self.in_state:
            self._reset_spike_input()

    STATE = ("v", "u", "ref", "su", "sx", "G", "queue", "ext", "tick", "type_rate", "last_spike")
    STDP_STATE = ("wm", "dw", "last_post", "last_arr")
    INPUT_STATE = ("in_gmf", "in_p", "in_queue")
    INH_INPUT_STATE = ("inh_su", "inh_sx", "inh_g")

    def _state_keys(self) -> tuple:
        return (self.STATE + (self.STDP_STATE if self.stdp is not None else ())
                + (self.INPUT_STATE if self.in_state else ())
                + (self.INH_INPUT_STATE if self.inh_state else ()))

    def state_dict(self) -> dict:
        return {k: getattr(self, k).clone() for k in self._state_keys()}

    def load_state_dict(self, state: dict) -> None:
        # Сохранённое до STDP (без весов и времён) — остальное как при сборке.
        for k in self._state_keys():
            if k in state:
                getattr(self, k).copy_(state[k])

    # ------------------------------------------------------------------

    def _missing_step(self, arrived: torch.Tensor, u: torch.Tensor, x: torch.Tensor) -> None:
        """
        Недостающие входы (топография): у каждого слота — свой пуассон с
        частотой популяции-источника (сглажена MISSING_TAU_MS), прирост g —
        средняя по источникам связи сила спайка сейчас (Tsodyks–Markram:
        (u + U(1 − u))·x). Независимые события — без лишнего общего входа
        (так же недостающие таламические, van Albada, Helias & Diesmann 2015,
        https://doi.org/10.1371/journal.pcbi.1004490).
        """

        dev = self.device
        counts = torch.zeros(len(self.names), device=dev).index_add_(0, self.type_of, arrived.float())
        self.type_rate.mul_(self.rate_decay).add_(counts / self.type_sizes * (1.0 - self.rate_decay))
        now = (u + self.stp_U * (1.0 - u)) * x
        eff = torch.zeros(self.n_links + 1, device=dev).index_add_(0, self.stp_link, now)[: self.n_links]
        eff = eff / self.link_npre * self.link_scale
        lam = self.g_missing * self.type_rate.index_select(0, self.link_pre).index_select(0, self.g_link)
        self.G[: self.n_g] += torch.poisson(lam) * eff.index_select(0, self.g_link)

    def _membrane(self, v, u, current, h):
        """Один подшаг RK4 Izhikevich 2007 (ток — по v начала подшага, как у CARLsim)."""

        inv_c = h / self.C

        def fv(vv, ww):
            adex = self.gL * (self.EL - vv + self.dT * torch.exp(((vv - self.VT) / self.dT).clamp(max=10.0)))
            return (self.k * (vv - self.vr) * (vv - self.vt) + adex - ww + current) * inv_c

        def fu(vv, ww):
            return self.a * (self.b * (vv - self.vr) - ww) * h

        k1, l1 = fv(v, u), fu(v, u)
        k2, l2 = fv(v + k1 / 2, u + l1 / 2), fu(v + k1 / 2, u + l1 / 2)
        k3, l3 = fv(v + k2 / 2, u + l2 / 2), fu(v + k2 / 2, u + l2 / 2)
        k4, l4 = fv(v + k3, u + l3), fu(v + k3, u + l3)
        return v + (k1 + 2 * k2 + 2 * k3 + k4) / 6, u + (l1 + 2 * l2 + 2 * l3 + l4) / 6

    def set_input_gain(self, tau_m: torch.Tensor, tau_syn: torch.Tensor) -> None:
        """
        пА на 1 мВ входа мозга по клеткам: пик ВПСП клетки Izhikevich в покое
        от тока c·S(t) равен пику LIF-клетки мозга от S(t) (S — ток единичного
        веса в мВ: скачок τm/τsyn, спад τsyn — engine._psp_peak). Малым
        сигналом от покоя (v = vr, u = 0) тем же RK4. Вызывает движок, когда
        знает τm и τsyn клеток зоны.
        """

        # float64: отклик малого сигнала (~10⁻⁴ мВ) у v ≈ −70 мВ в float32
        # теряется в округлении (у клеток с большой ёмкостью — до нуля).
        dt = self.dt
        sl = slice(self.first, self.first + self.n)
        tau_m, tau_syn = tau_m[sl].double(), tau_syn[sl].double()
        steps = int(10 * float(torch.maximum(tau_m, tau_syn).max()) / dt) + 1
        # LIF мозга: пик от S.
        S = tau_m / tau_syn
        zeros = torch.zeros(self.n, device=self.device, dtype=torch.float64)
        v_lif, peak_lif = zeros.clone(), zeros.clone()
        decay = torch.exp(-dt / tau_syn)
        # Izhikevich: малый ток eps·S пА, отклик линеен.
        eps = 1e-2
        params = {k: getattr(self, k) for k in ("C", "k", "vr", "vt", "a", "b", "gL", "EL", "VT", "dT")}

        for k, x in params.items():
            setattr(self, k, x.double())
        v, u = self.vr.clone(), zeros.clone()
        peak_iz = zeros.clone()
        h = dt / self.substeps

        for _ in range(steps):
            v_lif = v_lif + (S - v_lif) * dt / tau_m
            peak_lif = torch.maximum(peak_lif, v_lif)
            current = eps * S

            for _ in range(self.substeps):
                v, u = self._membrane(v, u, current, h)
            peak_iz = torch.maximum(peak_iz, (v - self.vr) / eps)
            S = S * decay

        for k, x in params.items():
            setattr(self, k, x)

        if bool((peak_iz <= 0).any()):
            raise ValueError("сеть зоны: нет отклика клетки на малый ток — множитель входа не посчитать")
        self.gain = (peak_lif / peak_iz).float()

    def set_rest_input(self, rest_mv: torch.Tensor, scale: str = "psp") -> None:
        """
        Вход мозга клеткам зоны при частотах покоя источников (мВ движка).
        Фон авторов (lognormal по типу) подобран под покой CA3 без EC и DG —
        он и есть весь внешний вход клетки в покое (их сеть не имеет входных
        зон). Явные пути мозга поверх него дали бы вход дважды (PC +22 мВ ≈
        +380 пА — сеть горела, все типы 30–390 Гц); поэтому в клетку идёт вход
        мозга минус rest_mv — так же внешний вход колонок Potjans в мозге —
        «всё внешнее минус явные пути» (Schmidt et al. 2018; engine.
        _external_minus_modeled). scale — масштаб отклонения: "psp" —
        множитель по пику ВПСП (set_input_gain), "authors" — в долях фона
        авторов (BrainConfig.circuit_input_scale).
        """

        if self.has_background:
            # Без фона авторов вход мозга идёт целиком (rest_mv остаётся 0).
            self.rest_mv.copy_(rest_mv[self.first: self.first + self.n])
            if scale == "authors":
                # Отклонение входа мозга от покоя — в долях фона авторов:
                # фон × (вход / вход покоя − 1). Фон авторов — весь вход EC и
                # DG в покое (Kopsick et al., препринт
                # https://doi.org/10.1101/2024.03.27.586909, Methods), а явный
                # путь, собранный из чисел крысы и другой мишени (EC → CA3: 3600
                # × 0.1 мВ), в покое давал PC 358 пА при всём фоне 84 пА — часть
                # больше целого (CHAT_PLAN шаг 3, циклы 31–32). Доли путей — по
                # их вкладу в покой (сумма 1), у каждой клетки — свой фон
                # (тормозные — свой тип); при частотах покоя прибавка 0,
                # колебания и спайки пути сохраняются.
                live = self.rest_mv > 1e-6
                self.gain = torch.where(live, self.bg_mean / self.rest_mv.clamp(min=1e-6), self.gain)

    # ------------------------------------------------------------------

    def _background(self) -> torch.Tensor:
        """Фон авторов на 1 мс: lognormal(μ, σ типа) × U(0, 1) пА, потолок."""
        fresh = torch.exp(self.mu + self.sigma * torch.randn(self.n, device=self.device))
        fresh = (fresh * torch.rand(self.n, device=self.device)).clamp(max=self.cap)
        if self.bg_scale != 1.0:
            fresh = self.bg_mean + (fresh - self.bg_mean) * self.bg_scale
        return fresh

    def _ltp(self, arrived: torch.Tensor, t: torch.Tensor) -> None:
        """LTP: засчитанные PC — по входящим PC → PC, Δt = t − t_прихода > 0 (приходы шага ещё не учтены)."""
        npc = self.npc
        pc = arrived[:npc]
        pcs = torch.nonzero_static(pc, size=self.ltp_cap, fill_value=npc).squeeze(1)
        self.stdp_dropped.add_((pc.sum() - self.ltp_cap).clamp(min=0))
        rows = self.in_tab.index_select(0, pcs).long().reshape(-1)
        pre = self.stp_pre.index_select(0, self.syn_s.index_select(0, rows))
        dt = (t - self.last_arr.index_select(0, pre)).float() * self.dt
        ok = (dt > 0) & (dt * self.inv_tp < 25.0)
        self.dw.index_add_(0, rows, torch.where(ok, self.a_plus * torch.exp(-dt * self.inv_tp), 0.0))

    def _ltd(self, syn: torch.Tensor, t: torch.Tensor) -> None:
        """LTD (у авторов тоже «+»): приход пре по синапсам PC → PC, Δt = t − t_post ≥ 0."""
        pp = self.is_pp.index_select(0, syn)
        post = torch.where(pp, self.syn_g.index_select(0, syn) - self.pp_g0, self.n)
        dt = (t - self.last_post.index_select(0, post)).float() * self.dt
        ok = pp & (dt >= 0) & (dt * self.inv_tm < 25.0)
        self.dw.index_add_(0, syn, torch.where(ok, self.a_minus * torch.exp(-dt * self.inv_tm), 0.0))

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor,
             brain_spikes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Шаг dt. ext_mv — вход мозга клеткам зоны (мВ движка), fired_prev —
        спайки клеток зоны прошлого шага (brain_spikes — всех клеток мозга, здесь не нужны). Возвращает (v, спайки шага).
        """

        dev = self.device
        # 1. Спад STP и проводимостей.
        u = self.su * (1.0 - self.stp_iu)
        x = self.sx + (1.0 - self.sx) * self.stp_ix
        self.G.mul_(self.g_decay)

        # 2. Задержка: спайки delay_steps шагов назад.
        if self.delay_steps > 1:
            slot = self.tick % self.queue.shape[0]
            arrived = self.queue.index_select(0, slot).squeeze(0)
            self.queue.index_copy_(0, slot, fired_prev[None])
        else:
            arrived = fired_prev

        # 3. Доставка: STP по слотам выстреливших пре (u⁻, x⁻ — до спада
        # шага, как в ядре CARLsim), прирост g по синапсам.
        spiked = torch.cat([arrived, torch.zeros(1, dtype=torch.bool, device=dev)]).index_select(0, self.stp_pre)
        u_new = torch.where(spiked, u + self.stp_U * (1.0 - self.su), u)
        x_new = torch.where(spiked, x - u_new * self.sx, x)
        eff = u_new * self.sx * self.stp_scale
        self.su.copy_(u_new)
        self.sx.copy_(x_new)
        fired = torch.nonzero_static(arrived, size=self.max_fired, fill_value=self.n).squeeze(1)
        self.dropped.add_((arrived.sum() - self.max_fired).clamp(min=0))

        learn = self.stdp is not None and self.learning
        if learn:
            # Шаг прихода; засчитанные PC этого шага — t_post и LTP до доставки (как у CARLsim).
            t_now = self.tick
            arrived_pad = torch.cat([arrived, torch.zeros(1, dtype=torch.bool, device=dev)])
            self.last_post.copy_(torch.where(arrived_pad, t_now, self.last_post))
            self._ltp(arrived, t_now)

        if self.compact:
            syn, _ = self.table.compact(fired, self.dropped)
        else:
            syn, _ = self.table.events(fired)
        val = eff.index_select(0, self.syn_s.index_select(0, syn))
        if self.stdp is not None:
            val = val * self.wm.index_select(0, syn)
        if learn and self.encode_scale is not None:
            # Запись: ацетилхолин подавляет рекуррентные PC → PC (Hasselmo 2006, https://doi.org/10.1016/j.conb.2006.09.002;
            # карбахол — на 70–90%, Hasselmo, Schnell & Barkai 1995, https://doi.org/10.1523/JNEUROSCI.15-07-05249.1995,
            # крыса, срез CA3). Упрощение: уровень ACh — по учёбе зоны, не по новизне (ISSUES 61).
            val = val * self.encode_scale.index_select(0, syn)
        self.G.index_add_(0, self.syn_g.index_select(0, syn), val)
        if learn:
            self._ltd(syn, t_now)
            self.last_arr.copy_(torch.where(arrived_pad, t_now, self.last_arr))

        if self.topo:
            self._missing_step(arrived, u, x)
        live = self.G[: self.n_g]
        cells = self.g_cell[: self.n_g]
        exc = self.g_exc[: self.n_g]
        g_e = torch.zeros(self.n, device=dev).index_add_(0, cells, torch.where(exc, live, 0.0))
        g_i = torch.zeros(self.n, device=dev).index_add_(0, cells, torch.where(exc, 0.0, live))

        if self.in_state:
            # Вход синапсами сети (мшистые волокна → пирамидные): проводимость AMPA главным клеткам.
            g_e = torch.cat([g_e[: self.npc_in] + self._spike_input_step(brain_spikes), g_e[self.npc_in:]])
            if self.inh_state:
                # Те же источники на тормозные (мшистые волокна → тормозные CA3, Tsodyks–Markram по типу).
                g_e = g_e.index_add(0, self.inh_cells, self._inh_input_step(self.in_arrived))

        # 4. Фон: lognormal × U(0, 1), потолок; новый каждую 1 мс.
        if self.has_background:
            self.ext.copy_(torch.where(self.tick % self.per_ms == 0, self._background(), self.ext))
        # Вход мозга — сверх его величины при частотах покоя источников: фон
        # авторов — уже весь внешний вход клетки в покое.
        drive = self.ext + (ext_mv - self.rest_mv) * self.gain
        if self.in_state:
            drive = torch.cat([drive[: self.npc_in] - self.in_rest_pa, drive[self.npc_in:]])
            if self.inh_state:
                drive = drive.index_add(0, self.inh_cells, -self.inh_rest_pa)

        if self.words is not None:
            drive = drive + self.words.current(brain_spikes)

        # 5. Мембрана: подшаги RK4; рефрактерность — с прошлого шага.
        h = self.dt / self.substeps
        spikes = torch.zeros(self.n, dtype=torch.bool, device=dev)
        refr = self.ref > 0
        v, uu = self.v, self.u

        for j in range(self.substeps):
            # Выстрелившая в этом шаге клетка до конца шага стоит в сбросе (v
            # = c, u не меняется): один спайк — одно u += d. У CARLsim спайк
            # возможен в каждом подшаге 1 мс, d прибавляется за каждый, а
            # спайк считается один — с отрицательным d (HIPP Hippocampome,
            # −58 пА) клетка от этого залипала на 700–1000 Гц (CHAT_PLAN
            # шаг 3, цикл 6); при покое CA3 двойных спайков за шаг нет.
            hold = refr | spikes
            current = drive - g_e * (v - E_AMPA) - g_i * (v - E_GABAA)
            v_next, u_next = self._membrane(v, uu, current, h)
            spike = (v_next > self.vpeak) & ~hold
            v_next = torch.where(spike, self.c, v_next).clamp(min=V_FLOOR)
            u_next = u_next + torch.where(spike, self.d, 0.0)

            if j == self.substeps - 1:
                v_next = torch.where(refr, self.c, v_next)
            else:
                v_next = torch.where(refr, v, v_next)
            v_next = torch.where(spikes, self.c, v_next)
            uu = torch.where(hold, uu, u_next)
            v = v_next
            spikes |= spike

        # Рефрактерность 1 мс — после спайка в любом подшаге (у CARLsim — на
        # последнем подшаге 1 мс; у нас шаг 0.5 мс, спайк в начале шага иначе
        # давал второй через 0.5 мс).
        self.ref.copy_(torch.where(refr, self.ref - 1, torch.where(spikes, self.ref_steps, self.ref)))

        if self.spike_ref_check:
            # JK_CA3_SNN: спайк ближе refractory_ms к прошлому засчитанному не засчитан (мембрана уже сброшена).
            spikes = spikes & ((self.tick - self.last_spike).float() * self.dt > self.ref_ms)
            self.last_spike.copy_(torch.where(spikes, self.tick, self.last_spike))

        if self.words is not None:
            self.words.output(spikes)
        self.v.copy_(v)
        self.u.copy_(uu)
        self.tick.add_(1)
        return self.v, spikes
