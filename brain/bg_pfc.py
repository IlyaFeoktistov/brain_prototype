"""
Префронтальная петля базальных ганглиев в мозге (CHAT_PLAN шаг 4, CHAT_REVISION п. 3а, этап «а»):
сеть BG Lindahl & Hellgren Kotaleski 2016 целиком (eNeuro, https://doi.org/10.1523/ENEURO.0156-16.2016;
код авторов — github.com/mickelindahl/bgmodel 1.0.0; данные — крыса) на клетках зоны мозга bg_pfc.
Сама сеть — brain/lindahl_net.py (тот же код, что у стенда tools/bg_lindahl.py, сверен с авторами:
docs/transfer/PBWM_TRANSFER.md, б1); здесь — стык с мозгом.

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
  - дофамин в свойствах клеток — норма авторов (tata_dop = 0) [заглушка: тонус клеток от VTA мозга — ISSUES 51];
  - этап «в»: синапсы кора → MSN (C1 → D1, C2 → D2, только AMPA — как у авторов правила) — у каждой пары
    «клетка коры — MSN» свой вес-множитель g (1 — вес авторов), учится по STDE Gurney, Humphries & Redgrave
    2015 (класс Stde ниже); дофамин — концентрация в стриатуме от спайков VTA мозга.
  - вход мозга в мВ (ext_mv: вещества и пр.) клеткам сети не идёт — путей в зону нет [стык].

Шаг без синхронизаций с процессором (пишется в CUDA Graph): спайки сети — плотным списком постоянной
ёмкости (nonzero_static), синапсы выстреливших — плотным списком SYN_CAPACITY, лишние — в фиктивный синапс с
весом 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from brain.lindahl_net import DT, Net, _substeps

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy"

CORTEX_INPUTS = ("C1", "C2", "CF", "CS")
# Пластичные входы коры (этап «в»): вход авторов → популяция MSN, D2 ли.
PLASTIC_INPUTS = {"C1": ("M1", False), "C2": ("M2", True)}


class Stde:
    """
    Трёхфакторное правило кора → MSN: Gurney, Humphries & Redgrave 2015 (PLoS Biol,
    https://doi.org/10.1371/journal.pbio.1002034; код ModelDB 184175 — STDE_Shen_batch.m, make_stde_pars.m;
    перенос сверен с рис. 7 — tools/gurney_stde.py, тот же порядок шагов). Модель: срезы и данные Shen et al.
    2008 (мышь), правило — феноменологическое.

    Синапс (i, k) — k-я клетка коры входа i (вход i — 1-1 к своей MSN). Пре-след S_pos клетки коры (τ 20 мс),
    пост-след S_neg MSN (τ 20 мс); пригодности: pos += S_pos на пост-спайк, neg += S_neg на пре-спайк, обе
    спадают с τ 0.3 с; дофамин DA → доля «высокого» α = min(1, NK_max·DA^ρ/(DA^ρ + θ^ρ)); k̂ = α·k̂_hi +
    (1 − α)·k̂_lo (свои у D1 и D2); dg/dt = LR·(pos·k̂_pos + neg·k̂_neg); g ∈ [0, 5·среднее авторов].
    Вес авторов — проводимость AMPA, среднее 0.4·6.8687/6 = 0.458; у нас g — множитель веса входа Lindahl
    (1 — вес авторов), поэтому Δg_нашего = Δg_авторов / 0.458; потолок 5.

    Дофамин: у авторов DA — концентрация без единиц, тоника 3, фазический скачок φ 20, спад к тонике с
    τ 20 мс. Здесь DA даёт VTA мозга: спайк каждой клетки VTA прибавляет q, концентрация спадает к 0 с той же
    τ; q выбран так, чтобы покой VTA (anatomy.RATES_HZ, 4.5 Гц наяву — Grace & Bunney 1984) давал тонику
    авторов: q = 3 / (4.5 Гц · 0.02 с) [стык: масштаб — по норме авторов]. Скачок авторов 20 — ~0.6
    добавочного спайка на клетку VTA разом. Дофамин VTA, а не SNc: SNc в мозге нет [стык].
    """

    TAU_PRE = TAU_POST = 0.02      # s_stdp_elgibility.tau_pos / tau_neg, с (make_stde_pars.m)
    TAU_ELIG = 0.3                 # tau_elig_pos = tau_elig_neg, с
    LR = 0.65                      # D1 и D2
    K_HAT = {False: (1.3, -0.4, 0.0, -0.5),     # D1: k̂_pos hi, lo, k̂_neg hi, lo
             True: (0.35, 0.3, -0.85, 0.3)}     # D2
    NK = {False: (1.2, 6.0, 1.2), True: (1.4, 1.8, 1.0)}   # NK_rho, NK_theta, NK_max
    DA_TONIC, TAU_DA = 3.0, 0.02
    G_MEAN_AUTH = 0.4 * 6.8687 / 6.0
    G_MAX = 5.0

    def __init__(self, src: torch.Tensor, post: torch.Tensor, d2: bool, dt_s: float, device):
        self.src, self.post, self.dt = src, post, dt_s          # src [n_i, K] — номер в пуле; post [n_i] — MSN
        sh = src.shape
        self.g = torch.ones(sh, device=device)
        self.pos = torch.zeros(sh, device=device)
        self.neg = torch.zeros(sh, device=device)
        self.s_neg = torch.zeros(sh[0], device=device)
        self.kp_hi, self.kp_lo, self.kn_hi, self.kn_lo = self.K_HAT[d2]
        self.rho, self.theta, self.nkmax = self.NK[d2]
        self.scale = self.LR * dt_s / self.G_MEAN_AUTH

    def alpha(self, da: torch.Tensor) -> torch.Tensor:
        nk = da.clamp(min=0.0) ** self.rho
        return (self.nkmax * nk / (nk + self.theta ** self.rho)).clamp(max=1.0)

    def step(self, s_pos: torch.Tensor, pre: torch.Tensor, post: torch.Tensor, da: torch.Tensor) -> None:
        """s_pos, pre — пре-след и пре-спайки пула (уже с этим шагом); post — спайки MSN сети [N]; da [1]."""

        pre_ik = pre.index_select(0, self.src.reshape(-1)).view_as(self.g)
        self.neg.add_(self.s_neg[:, None] * pre_ik)
        self.neg.mul_(1.0 - self.dt / self.TAU_ELIG)
        p = post.index_select(0, self.post).to(self.g.dtype)
        self.s_neg.add_(p)
        sp = s_pos.index_select(0, self.src.reshape(-1)).view_as(self.g)
        self.pos.add_(sp * p[:, None])
        self.s_neg.mul_(1.0 - self.dt / self.TAU_POST)
        self.pos.mul_(1.0 - self.dt / self.TAU_ELIG)
        a = self.alpha(da)
        kp = a * self.kp_hi + (1 - a) * self.kp_lo
        kn = a * self.kn_hi + (1 - a) * self.kn_lo
        self.g.add_((self.pos * kp + self.neg * kn) * self.scale).clamp_(0.0, self.G_MAX)

    STATE = ("g", "pos", "neg", "s_neg")

# Спайков сети за подшаг 0.1 мс, не больше: в покое ~2 (MSN 9492 × ~0.5 Гц, FSI 200 × 15, GPe 165 × 40,
# STN 49 × 10, SNr 94 × 30 Гц → ~1.6 за 0.1 мс); с запасом на залпы (пик на словах — 23, profile_ecdc). Сверх — dropped.
SPIKE_CAPACITY = 128
# Синапсов выстреливших за подшаг, не больше: в покое ~1.6 спайка × ~673 синапса (средняя степень) ≈ 1.1·10³;
# пик на словах 18 881 (tools/profile_ecdc.py, 3 с); 32 768 — ×1.7 запаса (цена шага растёт с ёмкостью). Плотный список вместо окна 64 × max_deg
# (157·10³ мест, почти все — фиктивные): те же синапсы в том же порядке. Сверх — счётчик dropped, пик — syn_peak.
SYN_CAPACITY = 1 << 15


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
    par = channels(par, int(net["channels"]))
    if net.get("gpe_snr_diffuse"):
        # [упрощение, cfg.bg_gpe_snr_diffuse] GPe → SNr без наборов: при 32 каналах набор GPe — 3–4 клетки (ISSUES 58).
        par["conn"]["GI_SN_gaba"]["rule"] = "all-all"
    return par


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
                 cortex_cells: torch.Tensor, vta_cells: torch.Tensor | None = None, vta_rest_hz: float = 4.5,
                 word_tiles: list[torch.Tensor] | None = None, hippo_words: list[torch.Tensor] | None = None,
                 hippo_share: float = 0.25, hippo_rest_hz: float = 0.42, channel_rate: bool = True,
                 channel_scaling: bool = False):
        self.area, self.device, self.dt = area, device, dt
        self.hippo_rest_hz = hippo_rest_hz
        self.substeps = round(dt / DT)
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"BG Lindahl: шаг мозга {dt} мс не кратен шагу авторов {DT} мс")
        par = load_par(net)
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=generator.device))
        dev = str(device)
        fast = bool(net.get("fp32", False))         # cfg.circuit_fp32 — ускорение под флагом
        self.net = n = Net(par, seed, dev, int(net.get("nsub", 10)), B=1, compile_=fast, fp32=fast)
        sa, sz = n.off["SN"]
        if sz != n.N:
            raise ValueError("BG Lindahl: SNr должна быть последней популяцией сети")
        if area.E.size != sz - sa or area.I.size != sa or area.I.start != area.E.stop:
            raise ValueError(f"BG Lindahl: нужно {sz - sa} SNr и {sa} прочих подряд, в зоне {area.E.size} и {area.I.size}")
        self.n = n.N
        # Кольцо задержек — плоское хранилище, n.ring [D, 6, 1, N] — его вид (стенд и сохранение как прежде). Шаг
        # пишет и читает только плоское: изменение через вид в графе torch.compile копирует всё кольцо (6.6·10⁶) на шаг.
        self.ring = n.ring.reshape(-1).clone()
        n.ring = self.ring.view(n.ring.shape)
        self.slot_cells = torch.arange(6 * n.N, device=device)
        # Порядок зоны: SNr, затем остальные (номера сети 0 … sa−1).
        self.order = torch.cat([torch.arange(sa, sz), torch.arange(0, sa)]).to(device)

        # --- входы коры: попугай i = сумма спайков K клеток коры ---
        g = torch.Generator().manual_seed(seed + 1)
        self.cortex_rest_hz = rest_hz = float(net["cortex_rest_hz"])
        pool = cortex_cells.cpu()
        # Каналы слов (cfg.bg_words): вход C1/C2 канала — клетки L2/3 плитки своего слова (кортикостриарная
        # проекция топографична: Selemon & Goldman-Rakic 1985, обезьяна); вход i идёт в MSN i, канал MSN i — i mod n
        # (наборы авторов, lindahl_net._sets). Пул — плитки подряд после общего пула.
        tile_off = None
        if word_tiles is not None:
            tiles = [t.cpu() for t in word_tiles]
            n_ch = int(net["channels"])
            if len(tiles) != n_ch:
                raise ValueError(f"BG Lindahl: каналов {n_ch}, плиток слов {len(tiles)}")
            base = len(pool)
            pool = torch.cat([pool] + tiles)
            sizes = torch.tensor([len(t) for t in tiles])
            tile_off = base + torch.cumsum(sizes, 0) - sizes
        # Гиппокамп → стриатум (cfg.bg_hippo): субикулум/CA1 → прилежащее ядро (Britt et al. 2012,
        # https://doi.org/10.1016/j.neuron.2012.09.040, мышь), сильнее на D1 (MacAskill et al. 2012,
        # https://doi.org/10.1038/nn.3269, мышь) [сверить по статье]. Упрощение: образ слова CA3 прямо (без CA1 и
        # субикулума) и в стриатум ПФК-петли (не в отдельное вентральное). Доля входа C1 канала в покое —
        # hippo_share [оценка: у прилежащего ядра 4 главных возбуждающих входа — ПФК, гиппокамп, миндалина,
        # таламус]; кора даёт остальное — покой входа как у авторов.
        hip_off = None
        if hippo_words is not None and tile_off is not None:
            hw = [t.cpu() for t in hippo_words]
            base = len(pool)
            pool = torch.cat([pool] + hw)
            hsizes = torch.tensor([len(t) for t in hw])
            hip_off = base + torch.cumsum(hsizes, 0) - hsizes
        self.cortex_k = {}
        in_cells, in_idx, pool_index = [], [], []
        # Вход канала по частоте (channel_rate, cfg.bg_channel_rate): у авторов (сценарий Go/NoGo) каждый вход
        # C1/C2 — свой независимый пуассон с частотой набора; канал несёт частоту, не общие спайки. Плитка слова в
        # малом мозге — 32 клетки, а MSN берёт K ≈ 159 входов, поэтому прямые спайки плитки дают всем MSN канала
        # один и тот же вход: в покое плитки 2.1–3.8 Гц, MSN каналов 0.1–8.9 Гц, SNr молчащих каналов 42–55 Гц
        # (норма 20–35; tools/pair_chat_check.py rest_only=1, runs/bg_rest_ch_s1.log, 2026-12-17). Здесь вход —
        # пуассон с частотой K × (доля спайков плитки за шаг, сглаженная τ RATE_TAU_MS) у каждого входа свой
        # [стык: в мозге популяция канала — тысячи клеток, общие колебания малы; τ 50 мс — как вход памяти
        # пар, brain/lkd_memory.py]. Учёба кора → MSN (Stde) по-прежнему видит спайки клеток пула.
        rate_dst, rate_ch, rate_k, rate_kh = [], [], [], []
        self.channel_rate = bool(channel_rate and tile_off is not None)
        for p in CORTEX_INPUTS:
            a, z = n.in_off[p]
            k = max(1, round(mean_rate(par["node"][p]) / rest_hz))
            self.cortex_k[p] = k
            if tile_off is not None and p in ("C1", "C2"):
                ch = torch.arange(z - a) % n_ch
                if hip_off is not None and p == "C1":
                    k = max(1, round((1.0 - hippo_share) * mean_rate(par["node"][p]) / rest_hz))
                    kh = max(1, round(hippo_share * mean_rate(par["node"][p]) / hippo_rest_hz))
                    self.cortex_k[p] = (k, kh)
                pick = tile_off[ch][:, None] + (torch.rand(z - a, k, generator=g) * sizes[ch][:, None]).long()
                rate_dst.append(torch.arange(a, z) - n.N)
                rate_ch.append(ch)
                rate_k.append(torch.full((z - a,), float(k)))
                rate_kh.append(torch.full((z - a,), float(kh) if hip_off is not None and p == "C1" else 0.0))
                if hip_off is not None and p == "C1":
                    pick = torch.cat([pick, hip_off[ch][:, None]
                                      + (torch.rand(z - a, kh, generator=g) * hsizes[ch][:, None]).long()], 1)
            else:
                pick = torch.randint(0, len(pool) if tile_off is None else int(tile_off[0]), (z - a, k), generator=g)
            in_cells.append(pool[pick])
            pool_index.append(pick)
            in_idx.append(torch.arange(a, z) - n.N)
        self._pool_index = pool_index
        self.cortex_src = [c.to(device) for c in in_cells]          # [n_in, K] номера клеток мозга
        self.cortex_dst = [i.to(device) for i in in_idx]            # номера входов (от 0 = первый вход)
        if self.channel_rate:
            # Прямая сумма спайков — только для входов вне каналов (CF, CS); C1/C2 — пуассон по частоте плитки.
            self.cortex_direct = [p not in ("C1", "C2") for p in CORTEX_INPUTS]
            self.rate_dst = torch.cat(rate_dst).to(device)
            self.rate_ch = torch.cat(rate_ch).to(device)
            self.rate_k = torch.cat(rate_k).to(device, torch.float64)
            self.rate_kh = torch.cat(rate_kh).to(device, torch.float64)
            self.tile_cells = torch.cat(tiles).to(device)
            self.tile_of = torch.repeat_interleave(torch.arange(n_ch), sizes).to(device)
            self.tile_size = sizes.to(device, torch.float64)
            self.tile_frac = torch.zeros(n_ch, dtype=torch.float64, device=device)
            self.hip_frac = torch.zeros(n_ch, dtype=torch.float64, device=device)
            self.hip_cells = None
            if hip_off is not None:
                self.hip_cells = torch.cat(hw).to(device)
                self.hip_of = torch.repeat_interleave(torch.arange(n_ch), hsizes).to(device)
                self.hip_size = hsizes.to(device, torch.float64)
            import math
            self.rate_keep = math.exp(-dt / self.RATE_TAU_MS)
            # Масштаб входа кора → MSN канала (cfg.bg_channel_scaling): множитель частоты плитки, гомеостаз ведёт
            # среднюю частоту плитки × множитель к частоте покоя, под которую взяты K (cortex_rest_hz).
            self.channel_gain = torch.ones(n_ch, dtype=torch.float64, device=device)
        else:
            self.cortex_direct = [True] * len(CORTEX_INPUTS)
        self.channel_scaling = bool(channel_scaling and self.channel_rate)
        self.queue = None                  # очередь речи (cfg.speech_queue) — enable_queue


        # --- этап «в»: пластичные синапсы кора → MSN (Stde), дофамин от VTA мозга ---
        self.pool = pool.to(device)
        self.learning = False             # движок ставит = мозг.plasticity перед прогоном (граф — по ключу)
        # Учится ли зона вместе с мозгом: net["learn"] (по умолчанию нет — на покое правило дрейфует,
        # ISSUES 51); False — опыт сам ставит learning (tools/bg_pfc_learn.py).
        self.follow_brain = bool(net.get("learn", False))
        self.stde, self.plastic_dst = {}, {}
        self.vta = vta_cells.to(device) if vta_cells is not None else None
        self.da = torch.full((1,), Stde.DA_TONIC, device=device)
        self.da_q = Stde.DA_TONIC / (vta_rest_hz * Stde.TAU_DA)   # на спайк клетки VTA (доля ядра · N)
        self.s_pre = torch.zeros(len(pool), device=device)
        ampa = n.in_rc == 0
        for idx, p in enumerate(CORTEX_INPUTS):
            if p not in PLASTIC_INPUTS or self.vta is None:
                continue
            a, z = n.in_off[p]
            # MSN входа i — цель его синапса AMPA (вход 1-1)
            sel = ampa & (n.in_src >= a - n.N) & (n.in_src < z - n.N)
            post = torch.empty(z - a, dtype=torch.long, device=device)
            post[n.in_src[sel] - (a - n.N)] = n.in_tgt[sel]
            self.stde[p] = Stde(self._pool_index[idx].to(device), post, PLASTIC_INPUTS[p][1], dt * 1e-3, device)
            self.plastic_dst[p] = (a - n.N, z - n.N)
        # синапсы входов AMPA пластичных входов — вес учится (NMDA — как у авторов, без правила)
        self.in_learned = torch.zeros_like(n.in_src, dtype=torch.bool)
        for p, (a, z) in self.plastic_dst.items():
            self.in_learned |= ampa & (n.in_src >= a) & (n.in_src < z)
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
        self.ar_syn = torch.arange(SYN_CAPACITY, device=device)
        self.syn_peak = torch.zeros(1, dtype=torch.long, device=device)
        self.spike_peak = torch.zeros(1, dtype=torch.long, device=device)
        self.dropped = torch.zeros(1, dtype=torch.long, device=device)
        self.k = torch.zeros(1, dtype=torch.long, device=device)
        self.v = torch.zeros(self.n, device=device)
        self.v.copy_(n.V[0, self.order].float())

    # ------------------------------------------------------------------

    STATE = ("V", "u", "gs", "ring")
    RATE_TAU_MS = 50.0          # сглаживание частоты плитки для входа канала (channel_rate)

    def state_dict(self) -> dict:
        n = self.net
        out = {k: getattr(n, k).clone() for k in self.STATE}
        out.update({f"stp_{k}": n.stp[k].clone() for k in ("x", "y", "u", "last")})
        out["k"] = self.k.clone()
        out["dropped"] = self.dropped.clone()
        out["da"], out["s_pre"] = self.da.clone(), self.s_pre.clone()
        if self.channel_rate:
            out["tile_frac"], out["hip_frac"] = self.tile_frac.clone(), self.hip_frac.clone()
            out["channel_gain"] = self.channel_gain.clone()
        for p, r in self.stde.items():
            out.update({f"stde_{p}_{k}": getattr(r, k).clone() for k in Stde.STATE})
        if self.queue is not None:
            out.update({f"queue_{k}": v for k, v in self.queue.state_dict().items()})
        return out

    def load_state_dict(self, state: dict) -> None:
        n = self.net
        for k in self.STATE:
            getattr(n, k).copy_(state[k])
        for k in ("x", "y", "u", "last"):
            n.stp[k].copy_(state[f"stp_{k}"])
        self.k.copy_(state["k"])
        self.dropped.copy_(state["dropped"])
        # Состояния до этапа «в» (кэши мозга) — без правила: веса авторов, следы пусты.
        if self.channel_rate and "tile_frac" in state:
            self.tile_frac.copy_(state["tile_frac"])
            self.hip_frac.copy_(state["hip_frac"])
            if "channel_gain" in state:
                self.channel_gain.copy_(state["channel_gain"])
        if self.queue is not None and "queue_w" in state:
            self.queue.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("queue_")})
        if "da" in state:
            self.da.copy_(state["da"])
            self.s_pre.copy_(state["s_pre"])
        for p, r in self.stde.items():
            for k in Stde.STATE:
                if f"stde_{p}_{k}" in state:
                    getattr(r, k).copy_(state[f"stde_{p}_{k}"])
        self.v.copy_(n.V[0, self.order].float())

    # ------------------------------------------------------------------

    def _deliver_net(self, spk: torch.Tensor, t_spk: torch.Tensor, k: torch.Tensor) -> None:
        """Как Net._deliver (сеть), но без синхронизаций: выстрелившие — nonzero_static, синапсы — окно
        max_deg, лишние места окна — фиктивный синапс (вес 0)."""

        n = self.net
        fired = torch.nonzero_static(spk[0], size=SPIKE_CAPACITY, fill_value=n.N).squeeze(1)
        self.spike_peak.copy_(torch.maximum(self.spike_peak, spk[0].sum()))
        self.dropped.add_((spk[0].sum() - SPIKE_CAPACITY).clamp(min=0))
        start = self.ptr.index_select(0, fired)
        deg = self.deg.index_select(0, fired)
        # Синапсы выстреливших подряд: место pos принадлежит клетке owner (первая, у которой csum > pos).
        csum = torch.cumsum(deg, 0)
        total = csum[-1:]
        self.syn_peak.copy_(torch.maximum(self.syn_peak, total))
        self.dropped.add_((total - SYN_CAPACITY).clamp(min=0))
        owner = torch.searchsorted(csum, self.ar_syn, right=True).clamp(max=SPIKE_CAPACITY - 1)
        j = start.index_select(0, owner) + self.ar_syn - (csum - deg).index_select(0, owner)
        j = torch.where(self.ar_syn < total, j, self.dummy)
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
        self.ring.index_add_(0, flat, val.to(self.ring.dtype))

    def _deliver_inputs(self, cin: torch.Tensor, k: torch.Tensor, extra: torch.Tensor | None = None) -> None:
        """Как Net._deliver (входы): все синапсы входов разом, 1-1, статические. extra [1, входов] —
        прибавка выученных весов (Σ (g − 1)·спайк) к синапсам AMPA пластичных входов."""

        n = self.net
        N, D = n.N, n.D
        slot = (k + n.in_dl) % D
        base = (slot * 6 + n.in_rc) * N + n.in_tgt
        c = cin[0, n.in_src]
        if extra is not None:
            c = c + torch.where(self.in_learned, extra[0, n.in_src], 0.0)
        val = c.to(torch.float64) * n.in_w
        self.ring.index_add_(0, base, val.to(self.ring.dtype))

    # Шаг масштаба входа канала за окно гомеостаза при силе 1 (развитие): доля логарифма ошибки. 0.5 — сходится за
    # ~5 окон развития (как сдвиг фона мозга, homeostasis_avg_windows 5) [своё: скорость ускоренного развития];
    # пределы — ×0.25…×4 [своё: регулятор в упоре — диагноз, feedback-self-regulation].
    SCALE_STEP = 0.5
    SCALE_RANGE = (0.25, 4.0)

    def enable_queue(self, motor_tiles: list[torch.Tensor], mem_groups: list[torch.Tensor] | None = None,
                     l4_tiles: list[torch.Tensor] | None = None) -> None:
        """Очередь речи GODIVA между плитками и каналами (cfg.speech_queue, brain/speech_queue.py)."""

        from brain.speech_queue import SpeechQueue

        if not self.channel_rate:
            raise ValueError("очередь речи — только при каналах-словах с входом по частоте (bg_words, bg_channel_rate)")
        self.queue = SpeechQueue(self.tile_frac.numel(), motor_tiles, self.dt, self.cortex_rest_hz, self.device,
                                 mem_groups, l4_tiles)

    def homeostasis_update(self, rates: torch.Tensor, strength: float = 1.0) -> None:
        """Масштабирование синапсов кора → MSN канала по средним частотам окон (rates — средние мозга, Гц)."""

        if not self.channel_scaling:
            return
        n_ch = self.channel_gain.numel()
        tile = torch.zeros(n_ch, dtype=torch.float64, device=self.device).index_add_(
            0, self.tile_of, rates.index_select(0, self.tile_cells).to(torch.float64)) / self.tile_size
        drive = tile * self.channel_gain
        step = self.SCALE_STEP * strength * torch.log((self.cortex_rest_hz + 0.5) / (drive + 0.5))
        self.channel_gain.mul_(torch.exp(step)).clamp_(*self.SCALE_RANGE)

    def cortex_counts(self, brain_spikes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Спайки попугаев коры за прошлый шаг мозга [1, входов] и прибавка выученных весов (или None)."""

        cin = torch.zeros(1, self.n_in, dtype=torch.float64, device=self.device)
        s = brain_spikes.to(torch.float64)
        for src, dst, direct in zip(self.cortex_src, self.cortex_dst, self.cortex_direct):
            if direct:
                cin[0, dst] = s[src].sum(1)
        if self.channel_rate:
            # Доля спайков плитки (и образа CA3) за шаг, сглаженная; вход i — пуассон K_i × доля своего канала.
            n_ch = self.tile_frac.numel()
            f = torch.zeros(n_ch, dtype=torch.float64, device=self.device).index_add_(
                0, self.tile_of, s.index_select(0, self.tile_cells)) / self.tile_size
            self.tile_frac.mul_(self.rate_keep).add_(f * (1.0 - self.rate_keep))
            lam = self.rate_k * (self.tile_frac * self.channel_gain).index_select(0, self.rate_ch)
            if self.hip_cells is not None:
                fh = torch.zeros(n_ch, dtype=torch.float64, device=self.device).index_add_(
                    0, self.hip_of, s.index_select(0, self.hip_cells)) / self.hip_size
                self.hip_frac.mul_(self.rate_keep).add_(fh * (1.0 - self.rate_keep))
                lam = lam + self.rate_kh * self.hip_frac.index_select(0, self.rate_ch)
            if self.queue is not None:
                # Очередь речи (cfg.speech_queue, brain/speech_queue.py): вход C1/C2 канала — клетки выбора GODIVA;
                # плитка и образ CA3 идут в план очереди, в канал напрямую — нет.
                per_s = self.dt * 1e-3
                hz = self.queue.step(self.tile_frac * self.channel_gain / per_s,
                                     self.hip_frac / per_s if self.hip_cells is not None else None, s)
                rest = self.rate_k * self.cortex_rest_hz + self.rate_kh * self.hippo_rest_hz   # вход покоя, Гц
                lam = rest * per_s * (hz / self.cortex_rest_hz).index_select(0, self.rate_ch)
            cin[0].index_copy_(0, self.rate_dst, torch.poisson(lam))
        if not self.stde:
            return cin, None
        extra = torch.zeros(1, self.n_in, dtype=torch.float64, device=self.device)
        sp = s.index_select(0, self.pool)
        for p, r in self.stde.items():
            a, z = self.plastic_dst[p]
            pre = sp.index_select(0, r.src.reshape(-1)).view(r.src.shape)
            extra[0, a:z] = ((r.g.to(torch.float64) - 1.0) * pre).sum(1)
        return cin, extra

    def _learn(self, brain_spikes: torch.Tensor, spikes: torch.Tensor) -> None:
        """Шаг правила (Stde): пре — спайки пула прошлого шага мозга (те, что доставлены), пост — спайки
        сети за этот шаг; дофамин — от спайков VTA прошлого шага."""

        dt = self.dt * 1e-3
        if self.vta is not None:
            vta = brain_spikes.index_select(0, self.vta).float().mean()
            self.da.add_(self.da_q * vta).mul_(1.0 - dt / Stde.TAU_DA)
        if not (self.learning and self.stde):
            return
        pre = brain_spikes.index_select(0, self.pool).float()
        self.s_pre.add_(pre).mul_(1.0 - dt / Stde.TAU_PRE)
        for r in self.stde.values():
            r.step(self.s_pre, pre, spikes, self.da)

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor,
             brain_spikes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Шаг мозга: substeps шагов авторов (Net.step); спайки коры прошлого шага мозга — в первом."""

        n = self.net
        cortex, extra = self.cortex_counts(brain_spikes)
        spikes = torch.zeros(n.N, dtype=torch.bool, device=self.device)
        for j in range(self.substeps):
            V, u, gs, spk = n._sub(n.P, n.V, n.u, n.gs, n.izh, n.erev, n.dopf, n.nact, n.sact, n.dec,
                                   n.nsub, DT / n.nsub)
            slot = self.k % n.D
            at = slot * (6 * n.N) + self.slot_cells
            ring_slot = self.ring.index_select(0, at).view(6, 1, n.N)
            n.gs.copy_(gs + ring_slot.to(gs.dtype))
            self.ring.index_fill_(0, at, 0.0)
            n.V.copy_(V)
            n.u.copy_(u)
            t_now = (self.k + 1).to(torch.float64) * DT
            cin = torch.poisson(self.lam_other.expand(1, -1))
            if self.poisson_cortex:
                cin = cin + torch.poisson(self.lam_cortex)
            elif j == 0:
                cin = cin + cortex
            self._deliver_inputs(cin, self.k, extra if (j == 0 and not self.poisson_cortex) else None)
            self._deliver_net(spk, t_now, self.k)
            self.k.add_(1)
            spikes |= spk[0]
        self._learn(brain_spikes, spikes)
        out = spikes.index_select(0, self.order)
        self.v.copy_(n.V[0].index_select(0, self.order).float())
        return self.v, out
