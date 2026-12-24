"""
CA3 Ecker et al. 2022 зоной мозга (cfg.ca3_ecker) — память слов со спонтанным повтором (острые волны).

Ядро — сеть авторов (brain/ecker_ca3.py, сверена с их Brian2: tools/ecker_bench.py, docs/transfer/ECKER_CA3_TRANSFER.md):
8000 PC и 150 BC AdExpIF, двуэкспонентные проводимости, фон мшистых волокон 15 Гц. Отличия зоны от стенда:
  - доставка PC → PC по событиям (таблица исходящих, выстрелившие — nonzero_static): шаг ложится в CUDA-граф
    мозга и не умножает всю матрицу 6.4·10⁶ на шаге с 1–3 спайками;
  - веса PC → PC учатся в сети правилом авторов (scripts/stdp.py, sym; ×0.62 авторов внесено в A, wmax и начальный
    вес — правило аддитивное, итог тот же), пока мозг учится; гетеросинаптическая нормировка входа клетки до
    NORM_NS — вне графа, раз в кусок (без неё блок выученного слова — судорога, tools/ecker_words.py);
  - стык со словами [упрощение, ISSUES 61]: слово — группа GROUP PC (как поле места у авторов); пока плитка L4
    слова звучит или удерживается (логика памяти пар, brain/word_ca3.py), его клетки получают добавочные мшистые
    волокна MF_WORD_HZ; выход — K_OUT входов клеткам L2/3 плитки слова от клеток его группы (как память пар).
"""

from __future__ import annotations

import math

import torch

from brain.ecker_ca3 import (BC, DELAY, DT, N_BC, N_PC, P_BC, P_PC, PC, RATE_MF, W_BC_E, W_BC_I, W_PC_I, W_PC_MF,
                             Pop, Syn)
from brain.ec3_persistent import DT as EC3_DT, EC3Cells
from brain.lkd_memory import HOLD_RATE, K_OUT, PSP_OUT, TAU_IN, TAU_TRACE, TRACE_ON

# Правило авторов (scripts/stdp.py, sym) с их множителем 0.62: нС.
SCALE = 0.62
WMAX = 20.0 * SCALE
A_STDP = 4e-3 * 20.0 * SCALE
TAU_STDP = 62.5                  # мс
W_INIT = 0.1 * SCALE
P_PP = 0.1
# Вход клетки PC → PC (гетеросинаптическая нормировка), нС [подобрано под частоту острых волн]: у клеток места авторов
# в среднем 225, но размазан по дорожке, а у клетки слова весь — в своей группе: при 225 события 2.7/с и в мозге
# ~40% тишины, ответы на вопросы тонут в чужом повторе (runs/ecker_chat2_s1.log). Стенд tools/ecker_words.py
# (runs/ecker_norm_sweep_s1.log): ≤ 180 — событий нет, 190 — 0.7/с по 83 мс, 200 — 2.1/с, 212 — 2.4/с. Наяву в
# покое острые волны ~0.5–2/с (Buzsáki 2015, https://doi.org/10.1002/hipo.22488) → 190 на стенде. В мозге учёба
# наяву собирает вход клетки в своей паре плотнее (76% против 58% на стенде) — при 190 в тишине 7.7 события/с
# (runs/ecker_chat3_s1.log). Масштаб выученных весов на мозге (runs/ecker_wscale_s1.log): ×0.85 — 3.5/с, ×0.8 —
# 0.6/с и ответы 5/5, ×0.75 — событий нет → 190 × 0.8 = 152. Учёба при 152 собирает пару ещё плотнее: 3.4/с
# (runs/ecker_chat4_s1.log); её веса ×0.95 — 0.9/с, ×0.9 — 0.05/с (runs/ecker4_wscale_s1.log) → 152 × 0.95 = 144.
# Порог крутой и сдвигается учёбой — долг: саморегуляция частоты (острые волны ослабляют свои синапсы, Norimoto
# 2018, https://doi.org/10.1126/science.aao0702). Сила события от нормировки не зависит (~100 Гц, ~9 спайков на
# клетку; у живых 1–2) — свойство «слово = группа», долг.
NORM_NS = 144.0
GROUP = 125                      # PC на слово: 32 слова — половина сети (у авторов 50% — клетки места)
# Добавочные мшистые волокна клеткам звучащего слова, Гц [подобрано]: группа — 19.3 Гц, как клетки места авторов в
# поле (20 Гц, generate_spike_train.py); 60 → 8.5, 100 → 13.6, 200 → 24 Гц, прочие 0.3 (ядро зоны, 2026-12-20).
MF_WORD_HZ = 150.0
# Ослабление PC → PC, пока слово звучит или удерживается (вовлечённость: ацетилхолин выше, тета; острые волны —
# в спокойствии, наяву при деле почти нет — Buzsáki 2015; ACh подавляет их — Vandecasteele et al. 2014) [подобрано]:
# порог спонтанных событий резкий (нормировка ≤ 180 нС — нет, 190 — 0.7/с, tools/ecker_words.py), ×0.9 (~171 нС)
# — ниже порога; вспоминание по подсказке держится на мшистых звучащего слова. Без него в ответ вклинивался повтор
# чужой пары («собака» → «лает собака мяукает кошка», runs/ecker_abl_hip_s1.log).
ENGAGE_SUPPRESSION = 0.1
# Удержание слова клетками стойкой активности EC III (brain/ec3_persistent.py, Jochems & Yoshida 2015; cfg.ec3_hold):
# вход клетки — ток, пропорциональный частоте плитки слова (слово ~30 Гц → 0.3 нА: эталон держит после 0.3 нА × 200 мс,
# не держит после 0.15; шум покоя 1–3 Гц — 0.01–0.03 нА); 20 клеток на слово. Удерживаемое слово подаёт своей группе
# PC добавочные волокна MF_HOLD_HZ × (частота EC III / 5.2 Гц) [подобрано: группа ~8.5 Гц, слабее звучащего 19; при 35
# кошка→мяукает через 5 с за повтор 0.55 против 2.2 разом, runs/ec3_diag2_s1.log].
EC3_PER_WORD = 20
EC3_IN_NA = 0.3
EC3_HOLD_HZ = 5.2
TAU_EC3 = 200.0                  # мс, сглаживание частоты группы EC III (20 клеток × 5 Гц — ~20 спайков за окно)
MF_HOLD_HZ = 60.0
# Саморегуляция частоты острых волн вместо нормировки входа (cfg.swr_depression): каждая острая волна ослабляет синапсы
# (NMDA-зависимое долговременное ослабление; без волн его нет; частота волн 0.48/с наивные — 0.88/с после новой
# обстановки) — Norimoto et al. 2018, https://doi.org/10.1126/science.aao0702. Здесь: спайк PC во время события
# умножает все входы PC → PC клетки на exp(−SWR_DEPRESSION) — чем чаще волны, тем сильнее ослабление, частота сходится
# сама; ослабление общее для входов клетки — общему слову делить нечего (нормировка 144 нС сжимала кошка→пьёт до 1.06).
# Только в покое при пластичности (ACh низкий: rest_mode, как сон после учёбы у Norimoto); STDP в покое молчит.
# [подобрано: судорога ~100 Гц за 1 с ослабляет вход вдвое (0.007), обычное событие ~9 спайков на клетку — на ~4%;
# у мышей те же −20–30% — за часы сна, у нас сжатие времени]. Не сделано: сильные синапсы (грибовидные шипики)
# у авторов не уменьшаются.
SWR_DEPRESSION = 0.005
SWR_TAU_FAST, SWR_TAU_SLOW = 5.0, 2000.0     # мс: частота популяции PC в событии и фон
SWR_FACTOR, SWR_MIN_HZ = 3.0, 2.0            # событие: частота PC выше фона ×3 и не ниже 2 Гц на клетку
MAX_FIRED = 256                  # выстреливших PC за подшаг 0.1 мс (больше — потеря, счёт dropped)
# Доставка PC → PC без учёбы — одним сбором на шаг мозга (все подшаги шага: задержка 2.2 мс длиннее шага 0.5 мс, их
# приходы известны в начале шага). Ёмкость — выстреливших за шаг: в тишине пик 26 за 0.5 мс (runs/tmp/ca3_peaks.py,
# 15 с, 2026-12-24); залп группы слова — до 125–250; сверх — счёт dropped. Было 5 × 256 мест на шаг, почти все пустые.
MAX_FIRED_STEP = 512


class Words:
    """Слова зоны: группы PC, вход по плиткам L4 (удержание как у памяти пар), выход в L2/3 плиток."""

    def __init__(self, n_words: int, word_l4, word_l23, decay_m: torch.Tensor, seed: int, dev, trace_ms: float,
                 ec3_hold: bool = False):
        g = torch.Generator().manual_seed(seed * 7907 + 64)
        if n_words * GROUP > N_PC:
            raise ValueError(f"CA3 Ecker: {n_words} слов × {GROUP} > {N_PC} PC")
        perm = torch.randperm(N_PC, generator=g)
        self.pattern = GROUP
        self.members = [perm[w * GROUP:(w + 1) * GROUP].to(dev) for w in range(n_words)]
        self.word_of = torch.full((N_PC,), n_words, dtype=torch.long)
        for w, m in enumerate(self.members):
            self.word_of[m.cpu()] = w
        self.word_of = self.word_of.to(dev)
        self.tile_cells = torch.cat([t.cpu() for t in word_l4]).to(dev)
        self.tile_of = torch.cat([torch.full((len(t),), w) for w, t in enumerate(word_l4)]).to(dev)
        self.tile_n = torch.tensor([max(len(t), 1) for t in word_l4], dtype=torch.float32, device=dev)
        self.tile_rate = torch.zeros(n_words, device=dev)
        self.trace = torch.zeros(n_words, device=dev)
        self.on_pad = torch.zeros(n_words + 1, device=dev)
        self.trace_ms = trace_ms
        self.kick = torch.zeros(N_PC, device=dev)          # электрод опыта: клетки с 1 — один пачечный вход MF
        self.ec3_hold = ec3_hold
        self.hold_pad = torch.zeros(n_words + 1, device=dev)   # удержание слова EC III (доля от 5.2 Гц)
        self.hold_cell = torch.zeros(N_PC, device=dev)
        self.sound_pad = torch.zeros(n_words + 1, device=dev)  # слово звучит сейчас (без удержания)
        if ec3_hold:
            self.ec3 = EC3Cells(n_words * EC3_PER_WORD, dev, dtype=torch.float32)
            self.ec3_word = torch.arange(n_words, device=dev).repeat_interleave(EC3_PER_WORD)
            self.ec3_rate = torch.zeros(n_words, device=dev)    # кГц на клетку группы, сглажено TAU_EC3
            # ACh для CAN: 1 — запоминание (зона учится), 0 — покой/вопросы; ach_gate — граница события (опыт ставит 0
            # на ≥ 3 с: стойкая стрельба гаснет, проверено на клетке: 3 с — 0 Гц, ≤ 1 с — держит).
            self.ach_gate = torch.ones((), device=dev)
        src, dst = [], []
        for w in range(n_words):
            tgt = word_l23[w].cpu()
            if len(tgt) == 0:
                continue
            pick = self.members[w].cpu()[torch.randint(0, GROUP, (len(tgt), K_OUT), generator=g)]
            src.append(pick.reshape(-1))
            dst.append(tgt[:, None].expand(len(tgt), K_OUT).reshape(-1))
        self.out_src = torch.cat(src).to(dev)
        self.out_dst = torch.cat(dst).to(dev)
        self.out_w = PSP_OUT / decay_m[self.out_dst].clamp(min=1e-6)
        self.drive_buf = torch.zeros(decay_m.numel(), device=dev)

    def active(self, spikes: torch.Tensor, dt: float) -> torch.Tensor:
        """Доля «слово звучит или удерживается» по клеткам PC (0/1) — по сглаженной частоте плитки L4."""

        now = torch.zeros_like(self.tile_rate).index_add_(0, self.tile_of, spikes[self.tile_cells].float())
        now = now / self.tile_n / dt
        self.tile_rate += (now - self.tile_rate) * (dt / TAU_IN)
        strong = self.tile_rate * (self.tile_rate > TRACE_ON).float()
        self.trace.copy_(torch.maximum(strong, self.trace * math.exp(-dt / self.trace_ms)))
        if not self.ec3_hold:
            self.on_pad[:-1] = ((strong > 0) | (self.trace > TRACE_ON)).float()
            return self.on_pad.index_select(0, self.word_of)
        # EC III: звучащее — по своей частоте, удерживаемое — по стойкой стрельбе клеток слова.
        # Только сильный вход (слово выше TRACE_ON): после границы клетка ~6 с «заряжена» (CAN закрывается медленно) и
        # поджигается от 0.05 нА — фон плитки и отголоски повтора (1–10 Гц) поджигали «кошку» во время «собаки»
        # (runs/ec3_diag_s1.log; клетка: граница 3 с + 0.05 нА 1 с → 5.2 Гц, 6 с → 0).
        i_na = EC3_IN_NA * strong.index_select(0, self.ec3_word) / HOLD_RATE
        spk = torch.zeros_like(i_na)
        for _ in range(round(dt / EC3_DT)):
            spk += self.ec3.step(i_na).float()
        now = torch.zeros_like(self.ec3_rate).index_add_(0, self.ec3_word, spk) / EC3_PER_WORD / dt
        self.ec3_rate += (now - self.ec3_rate) * (dt / TAU_EC3)
        self.hold_pad[:-1] = self.ec3_rate / (EC3_HOLD_HZ * 1e-3)
        self.hold_cell.copy_(self.hold_pad.index_select(0, self.word_of))
        self.on_pad[:-1] = ((strong > 0) | (self.hold_pad[:-1] > 0.5)).float()
        self.sound_pad[:-1] = (strong > 0).float()
        return self.sound_pad.index_select(0, self.word_of)

    def output(self, fired_pc: torch.Tensor) -> None:
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired_pc[self.out_src].float() * self.out_w)


class EckerZone:
    def __init__(self, area, dt: float, device: torch.device, generator: torch.Generator, word_l4, word_l23,
                 decay_m: torch.Tensor, seed: int, trace_ms: float = TAU_TRACE, ach_suppression: float = 0.0,
                 ec3_hold: bool = False, swr_depression: bool = False):
        if area.E.size != N_PC or area.I.size != N_BC or area.I.start != area.E.stop:
            raise ValueError(f"CA3 Ecker: нужно {N_PC} PC и {N_BC} BC подряд, в зоне {area.E.size} и {area.I.size}")
        self.area, self.device, self.dt = area, device, dt
        self.substeps = round(dt / DT)
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"CA3 Ecker: шаг мозга {dt} мс не кратен {DT} мс")
        dev = device
        self.n, self.first, self.npc = N_PC + N_BC, area.E.start, N_PC
        g = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator,
                                                            device=generator.device)))
        self.pc, self.bc = Pop(N_PC, PC, dev), Pop(N_BC, BC, dev)
        self.pc_e, self.pc_mf, self.pc_i = Syn(N_PC, "pc_e", dev), Syn(N_PC, "pc_mf", dev), Syn(N_PC, "pc_i", dev)
        self.bc_e, self.bc_i = Syn(N_BC, "bc_e", dev), Syn(N_BC, "bc_i", dev)
        # Тормозные и PC → BC — плотные малые матрицы (150 клеток), свои случайные связи с вероятностями авторов.
        self.W_pi = ((torch.rand(N_PC, N_BC, generator=g) < P_BC).float() * W_PC_I).to(dev)
        self.W_ip = ((torch.rand(N_BC, N_PC, generator=g) < P_PC).float() * W_BC_E).to(dev)
        # PC → BC по событиям: строки выстреливших [N_PC + 1, N_BC] (пустышка N_PC — нули) вместо плотного умножения
        # 150 × 8000 на каждом подшаге (~5% шага мозга, профиль runs/tmp/prof_c.py). Те же связи и веса.
        self.W_ip_rows = torch.cat([self.W_ip.t(), torch.zeros(1, N_BC, device=dev)]).contiguous()
        self.W_ii = ((torch.rand(N_BC, N_BC, generator=g) < P_BC).float() * W_BC_I).to(dev)
        # PC → PC: таблица исходящих [N_PC + 1, D] (последняя строка и хвосты — пустышка N_PC, вес 0) и входящих —
        # места в плоских весах [N_PC + 1, Din].
        conn = torch.rand(N_PC, N_PC, generator=g) < P_PP
        conn.fill_diagonal_(False)
        rows, cols = conn.nonzero(as_tuple=True)
        del conn
        self._build_table(rows, cols, torch.full((len(rows),), W_INIT))
        # Задержки: кольца номеров выстреливших PC (PC → PC) и векторов спайков (прочее).
        self.d_pp = round(DELAY["pc_e"] / DT)
        self.ring_pp = torch.full((self.d_pp, MAX_FIRED), N_PC, dtype=torch.long, device=dev)
        self.d_ip, self.d_pi, self.d_ii = (round(DELAY[k] / DT) for k in ("bc_e", "pc_i", "bc_i"))
        if not 0 < self.d_ip < self.d_pp:
            raise ValueError("CA3 Ecker: PC → BC читает кольцо PC → PC — нужна задержка короче")
        if self.substeps > self.d_pp:
            raise ValueError("CA3 Ecker: сбор PC → PC на шаг — шаг мозга длиннее задержки PC → PC")
        self.ring_ip = torch.zeros(self.d_ip, N_PC, device=dev)  # не используется (PC → BC из ring_pp); для старых сохранений
        self.sub_ar = torch.arange(self.substeps, device=dev)
        self.ones_fired = torch.ones(1, MAX_FIRED, device=dev)
        self.ring_pi = torch.zeros(self.d_pi, N_BC, device=dev)
        self.ring_ii = torch.zeros(self.d_ii, N_BC, device=dev)
        self.tick = torch.zeros((), dtype=torch.long, device=dev)
        self.a_pre = torch.zeros(N_PC + 1, device=dev)
        self.a_post = torch.zeros(N_PC + 1, device=dev)
        self.k_stdp = math.exp(-DT / TAU_STDP)
        self.learning = False
        self.follow_brain = True
        # Запись при подавленных рекуррентных PC → PC (ацетилхолин: Hasselmo, Schnell & Barkai 1995 — карбахол на
        # 70–90%; острые волны при ACh подавлены — Vandecasteele et al. 2014, https://doi.org/10.1073/pnas.1411233111):
        # без него повтор выученной пары (~100 Гц) совпадал со звучащим словом другой пары и STDP их связывал
        # (кошка→собака 3.7 нС против 5 внутри пары, runs/ecker_chat_s1.log). Упрощение, как у CA3 Kopsick: уровень
        # ACh — по учёбе зоны, не по новизне (ISSUES 61).
        self.encode_scale = 1.0 - float(ach_suppression)
        self.engage_scale = torch.ones((), device=device)       # 1 − ENGAGE_SUPPRESSION, пока слово звучит/держится
        self.dropped = torch.zeros((), dtype=torch.long, device=dev)
        self.stdp_dropped = torch.zeros((), dtype=torch.long, device=dev)
        self.words = Words(len(word_l4), word_l4, word_l23, decay_m, seed, dev, trace_ms, ec3_hold) if word_l4 else None
        self.fired = torch.zeros(self.n, dtype=torch.bool, device=dev)
        self.v = torch.cat([self.pc.v, self.bc.v])
        self.pc_rate_ms = torch.zeros((), device=dev)          # для отчёта: спайков PC за прошлый шаг мозга
        self.swr_depression = bool(swr_depression)
        self.rest_mode = torch.zeros((), device=dev)           # 1 — покой при пластичности (ACh низкий), см. SWR_DEPRESSION
        self.swr_fast = torch.zeros((), device=dev)            # частота PC, Гц на клетку (τ SWR_TAU_FAST)
        self.swr_slow = torch.full((), 1.0, device=dev)        # её фон (τ SWR_TAU_SLOW)
        self.swr_cnt = torch.zeros(N_PC + 1, device=dev)       # спайков клетки в событиях с прошлого advance_clock
        self.swr_spikes = torch.zeros((), device=dev)          # для отчёта: спайков PC в событиях (копится)

    def _build_table(self, rows: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor) -> None:
        """Таблицы PC → PC: исходящие [N_PC + 1, D] (пустышка N_PC, вес 0) и места входящих [N_PC + 1, Din]."""

        dev = self.device
        o = torch.argsort(rows * N_PC + cols)
        rows, cols, vals = rows[o], cols[o], vals[o].float()
        deg = torch.bincount(rows, minlength=N_PC)
        D = int(deg.max())
        slot = torch.arange(len(rows)) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
        post = torch.full((N_PC + 1, D), N_PC, dtype=torch.long)
        post[rows, slot] = cols
        w = torch.zeros(N_PC + 1, D)
        w[rows, slot] = vals
        self.D = D
        self.out_post = post.to(dev)
        # Индекс доставки: пустые места (строка-пустышка выстреливших сверх числа и хвосты коротких строк) — в D разных
        # фиктивных ячеек, а не все в N_PC: сотни тысяч атомарных сложений в один адрес шли очередью — 5 ядер по 0.3 мс,
        # ~47% шага мозга (профиль runs/tmp/prof.py, 2026-12-24). Веса пустых мест 0 — сумма та же.
        spread = N_PC + torch.arange(D).expand(N_PC + 1, D)
        self.out_dst = torch.where(post == N_PC, spread, post).to(dev)
        self.x_pp = torch.zeros(N_PC + D, device=dev)
        self.x_step = torch.zeros(self.substeps * (N_PC + D), device=dev)
        self.w = w.reshape(-1).to(dev)                       # плоские веса, нС
        pos = rows * D + slot
        indeg = torch.bincount(cols, minlength=N_PC)
        order = torch.argsort(cols, stable=True)
        islot = torch.arange(len(cols)) - torch.repeat_interleave(torch.cumsum(indeg, 0) - indeg, indeg)
        inpos = torch.full((N_PC + 1, int(indeg.max())), N_PC * D, dtype=torch.long)   # пустышка — место строки N_PC
        inpos[cols[order], islot] = pos[order]
        self.in_pos = inpos.to(dev)
        self.in_pre = self.in_pos // D

    def load_weights(self, rows, cols, vals) -> None:
        """Матрица PC → PC извне (сверка: выученная матрица авторов, нС)."""

        self._build_table(torch.as_tensor(rows).long(), torch.as_tensor(cols).long(), torch.as_tensor(vals))

    # ------------------------------------------------------------------

    def _deliver_step(self) -> torch.Tensor:
        """PC → PC всех подшагов шага одним сбором (без учёбы: веса за шаг не меняются) — [substeps, N_PC]."""

        S, W = self.substeps, N_PC + self.D
        flat = self.ring_pp.index_select(0, (self.tick + self.sub_ar) % self.d_pp).reshape(-1)
        valid = flat < N_PC
        pos = torch.nonzero_static(valid, size=MAX_FIRED_STEP, fill_value=flat.numel()).squeeze(1)
        self.dropped.add_((valid.sum() - MAX_FIRED_STEP).clamp(min=0))
        cell = torch.cat([flat, flat.new_full((1,), N_PC)])[pos]
        sub = (pos // MAX_FIRED).clamp(max=S - 1)
        dst = self.out_dst[cell] + (sub * W)[:, None]
        self.x_step.zero_()
        self.x_step.index_add_(0, dst.reshape(-1), self.w.view(-1, self.D)[cell].reshape(-1))
        return self.x_step.view(S, W)[:, :N_PC]

    def _substep(self, mf_p: torch.Tensor, learn: bool, x_pp: torch.Tensor | None = None) -> torch.Tensor:
        for s in (self.pc_e, self.pc_mf, self.pc_i, self.bc_e, self.bc_i):
            s.step()
        spk_pc = self.pc.step(self.pc_e.g + self.pc_mf.g, self.pc_i.g)
        spk_bc = self.bc.step(self.bc_e.g, self.bc_i.g)
        fired = torch.nonzero_static(spk_pc, size=MAX_FIRED, fill_value=N_PC).squeeze(1)
        self.dropped.add_((spk_pc.sum() - MAX_FIRED).clamp(min=0))
        # Индекс кольца — тензором через index_select/index_copy_: ring[i] с 0-мерным i делает .item() (ломает граф).
        i = (self.tick % self.d_pp).view(1)
        if x_pp is None:
            arrived = self.ring_pp.index_select(0, i).squeeze(0)
            # PC → PC по событиям: строки пришедших (вес на момент прихода).
            self.x_pp.zero_()
            self.x_pp.index_add_(0, self.out_dst[arrived].reshape(-1), self.w.view(-1, self.D)[arrived].reshape(-1))
            x_pp = self.x_pp[:N_PC]
        # PC → BC: выстрелившие d_ip подшагов назад — из того же кольца (до записи текущих).
        ip = self.ring_pp.index_select(0, ((self.tick - self.d_ip) % self.d_pp).view(1)).squeeze(0)
        self.ring_pp.index_copy_(0, i, fired.view(1, -1))
        if learn and self.swr_depression:
            # Покой при пластичности: рекуррентные как наяву (engage_scale), запись — по encode_scale.
            r = self.rest_mode
            self.pc_e.add(x_pp * (self.encode_scale * (1.0 - r) + self.engage_scale * r))
        else:
            self.pc_e.add(x_pp * (self.encode_scale if learn else self.engage_scale))
        # Сумма строк — умножением на единицы (cuBLAS): .sum(0) сливался с шагом клеток в ядро, которое Triton не
        # собирает в режиме учёбы (PassManager::run failed, 2026-12-24).
        self.bc_e.add((self.ones_fired @ self.W_ip_rows[ip]).squeeze(0))
        for ring, d, spk in ((self.ring_pi, self.d_pi, spk_bc), (self.ring_ii, self.d_ii, spk_bc)):
            j = (self.tick % d).view(1)
            out = ring.index_select(0, j).squeeze(0)
            ring.index_copy_(0, j, spk.float().view(1, -1))
            if ring is self.ring_pi:
                self.pc_i.add(self.W_pi @ out)
            else:
                self.bc_i.add(self.W_ii @ out)
        mf = torch.rand(N_PC, device=self.device) < mf_p
        self.pc_mf.add(mf.float() * W_PC_MF)
        if learn:
            self._stdp(fired)
            if self.swr_depression:
                hz = spk_pc.float().mean() * (1000.0 / DT)
                self.swr_fast.mul_(math.exp(-DT / SWR_TAU_FAST)).add_(hz * (1.0 - math.exp(-DT / SWR_TAU_FAST)))
                in_ev = (self.swr_fast > torch.clamp(self.swr_slow * SWR_FACTOR, min=SWR_MIN_HZ)).float()
                # Фон — только вне событий (иначе судорога поднимает порог сама себе).
                k = (1.0 - math.exp(-DT / SWR_TAU_SLOW)) * (1.0 - in_ev)
                self.swr_slow.add_((hz - self.swr_slow) * k)
                e = spk_pc.float() * (in_ev * self.rest_mode)
                self.swr_cnt[:N_PC].add_(e)
                self.swr_spikes.add_(e.sum())
        self.tick.add_(1)
        return torch.cat([spk_pc, spk_bc])

    def _stdp(self, fired: torch.Tensor) -> None:
        """Правило авторов по спайкам без задержки (как их stdp.py): пре — w += A_post; пост — w += A_pre."""

        self.a_pre.mul_(self.k_stdp)
        self.a_post.mul_(self.k_stdp)
        ok = (fired < N_PC).float()
        if self.swr_depression:
            ok = ok * (1.0 - self.rest_mode)                 # покой: STDP молчит (см. SWR_DEPRESSION)
        if self.words is not None and self.words.ec3_hold:
            # Запись — только при ацетилхолине (Hasselmo 2006, https://doi.org/10.1016/j.conb.2006.09.002): на границе
            # события (ach_gate 0) STDP молчит. Правило авторов только усиливает, и 3 с границы раздавали вес случайным
            # совпадениям по всей сети: учёба по очереди — средний вес PC → PC 0.161 против 0.091 разом, пара ×4
            # слабее и ниже порога острой волны (runs/ec3_full_s1.log).
            ok = ok * self.words.ach_gate
        w2 = self.w.view(-1, self.D)
        rows = w2[fired]
        upd = (rows + self.a_post[self.out_post[fired]]).clamp(0.0, WMAX)
        live = (self.out_post[fired] != N_PC) & (fired < N_PC)[:, None]
        w2[fired] = torch.where(live, upd, rows)
        self.a_pre.index_add_(0, fired, ok * A_STDP)
        pos = self.in_pos[fired]
        old = self.w[pos]
        new = (old + self.a_pre[self.in_pre[fired]]).clamp(0.0, WMAX)
        livep = (pos != N_PC * self.D) & (fired < N_PC)[:, None]
        self.w[pos] = torch.where(livep, new, old)
        self.a_post.index_add_(0, fired, ok * A_STDP)

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor, brain_spikes: torch.Tensor):
        learn = self.learning
        base = RATE_MF * DT * 1e-3
        if self.words is not None:
            if self.words.ec3_hold:
                self.words.ec3.ach.copy_(self.words.ach_gate * float(learn))
            on = self.words.active(brain_spikes, self.dt)
            self.engage_scale.copy_(1.0 - ENGAGE_SUPPRESSION * self.words.on_pad[:-1].max())
            mf_p = base + on * (MF_WORD_HZ * DT * 1e-3)
            if self.words.ec3_hold:
                mf_p = mf_p + self.words.hold_cell * (MF_HOLD_HZ * DT * 1e-3)
            mf_p = torch.maximum(mf_p, self.words.kick)      # электрод: вход MF на первом подшаге
        else:
            mf_p = torch.full((N_PC,), base, device=self.device)
        fired = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        x_step = None if learn else self._deliver_step()
        for k in range(self.substeps):
            fired |= self._substep(mf_p, learn, None if x_step is None else x_step[k])
            if k == 0 and self.words is not None:
                mf_p = torch.where(self.words.kick > 0, base + 0 * mf_p, mf_p)
        if self.words is not None:
            self.words.kick.zero_()
            self.words.output(fired[:N_PC])
        self.fired.copy_(fired)
        self.v[:N_PC] = self.pc.v
        self.v[N_PC:] = self.bc.v
        return self.v, self.fired

    def drive(self) -> torch.Tensor:
        return self.words.drive_buf if self.words is not None else self._no_drive

    @property
    def _no_drive(self) -> torch.Tensor:
        return torch.zeros((), device=self.device)

    def advance_clock(self, steps: int) -> None:
        """Вне графа, когда зона училась: гетеросинаптическая нормировка входа клетки PC → PC до NORM_NS."""

        if self.swr_depression:
            # Вместо нормировки — ослабление от острых волн (SWR_DEPRESSION) по накопленным спайкам клеток в событиях.
            self.w.mul_(torch.exp(-SWR_DEPRESSION * self.swr_cnt[self.out_post.reshape(-1)]))
            self.swr_cnt.zero_()
            return
        tot = torch.zeros(N_PC + 1, device=self.device).index_add_(0, self.out_post.reshape(-1), self.w)
        fac = (NORM_NS / tot.clamp(min=1e-9)).clamp(max=1.0)
        fac[N_PC] = 1.0
        self.w.mul_(fac[self.out_post.reshape(-1)])

    # ------------------------------------------------------------------

    def _tensors(self) -> dict:
        t = {"w": self.w, "a_pre": self.a_pre, "a_post": self.a_post, "tick": self.tick, "ring_pp": self.ring_pp,
             "ring_ip": self.ring_ip, "ring_pi": self.ring_pi, "ring_ii": self.ring_ii, "dropped": self.dropped}
        if self.swr_depression:
            t.update({"swr_fast": self.swr_fast, "swr_slow": self.swr_slow, "swr_cnt": self.swr_cnt})
        for name, p in (("pc", self.pc), ("bc", self.bc)):
            t.update({f"{name}_v": p.v, f"{name}_w": p.w, f"{name}_ref": p.ref})
        for name in ("pc_e", "pc_mf", "pc_i", "bc_e", "bc_i"):
            s = getattr(self, name)
            t.update({f"{name}_g": s.g, f"{name}_x": s.x})
        if self.words is not None:
            t.update({"tile_rate": self.words.tile_rate, "trace": self.words.trace})
            if self.words.ec3_hold:
                e = self.words.ec3
                t.update({f"ec3_{k}": getattr(e, k) for k in ("v", "m", "h", "n_", "cai", "mm", "ml", "hl", "mc", "above")})
                t.update({"ec3_rate": self.words.ec3_rate, "ach_gate": self.words.ach_gate})
        return t

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self._tensors().items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in self._tensors().items():
            if k in state:
                v.copy_(state[k])
