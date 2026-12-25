"""
Очередь речи (cfg.speech_queue) — [упрощение] слой плана и слой выбора GODIVA между плитками слов L2/3 и каналами BG.

Competitive queuing: план держит все слова высказывания сразу, с градиентом силы (первое — сильнее), выбор — одно
самое сильное (победитель забирает всё), выбранное гасит своё место в плане, сказанное гасит свой выбор — и
выбирается следующее. В записях ПФК обезьяны план последовательности параллельный, с градиентом по порядку, и
выбранный элемент гаснет (Averbeck et al. 2002, https://doi.org/10.1073/pnas.202479499, обезьяна, рисование фигур).
Уравнения — модель речи GODIVA, IFS (Bohland, Bullock & Guenther 2010, https://doi.org/10.1162/jocn.2009.21306;
код Civier et al. 2013, update_IFS.m, new_IFS.m — ~/.brain/godiva_src/Extended-GODIVA), без изменений:

    dp = −A_p p + (B − p)(f(p) + 0.4 u) − p (Σ_{j≠i} f(p_j) + 10 [c − 3]₊²)        f(p) = [p − 0.01]₊
    dc = −A_c c + (B − c)([p − 0.51]₊ + c₊²) − c (Σ_{j≠i} c_j₊² + 15 S)

A_p 0.1, A_c 1, B 5; единица времени 150 мс (GODIVA2ms). Стык с мозгом (не у авторов, [стык]):
- u — вход плана: превышение частоты плитки L2/3 слова (× масштаб канала) над покоем канала сверх IN_THR_HZ, в
  долях IN_SCALE_HZ, плюс образ слова CA3 (bg_hippo) так же; у авторов u — готовый градиент высказывания;
- S — «сказано»: громкость моторной плитки слова, как у рта (сглаживание 0.5 с, от 10 до 15 Гц, brain/body.Mouth),
  со следом SUPP_TAU_MS; у авторов — подавление выхода DIVA после слога;
- выход: вход C1/C2 канала BG — частота клеток выбора-победителя, покой канала + OUT_HZ × [c − 3]₊/(B − 3); кора и CA3 в канал напрямую больше
  не идут (клетки выбора — корковые, IFS/пре-SMA, проецируются в стриатум).
Часть 2 (cfg.speech_queue_recall): порядок плана — из памяти. При чтении план получает градиент первичности сам (первое
слово пары в 2 раза сильнее: стенд runs/tmp/godiva_seq.py), ансамбли CA3 слов учат его рисунок (outstar); в чате вход
плана — только от вызванных ансамблей CA3 через выученный рисунок: любое слово пары загружает план в выученном порядке.
Заменить на: план и выбор спайковыми популяциями ПФК (рабочая память с градиентом, торможение выбранного).
"""

from __future__ import annotations

import math

import torch


class SpeechQueue:
    A_P, A_C, B = 0.1, 1.0, 5.0      # new_IFS.m, default_IFS.mat
    UNIT_MS = 150.0                  # GODIVA2ms (global_parameters.m)
    # [стык, подбор] Порог и масштаб входа плана: покой плитки 2–4 Гц, всплески тишины до ~10; услышанное слово
    # 30–50 Гц, ожидаемое партнёром 15–30 (tools/order_trace.py, runs/order_trace_ep_ch_s1.log) → u ~0.25–1.
    IN_THR_HZ = 6.0
    IN_SCALE_HZ = 40.0
    # Ансамбль слова CA3: у памяти пар покой 0.42, вспомненное 2–3 Гц (config bg_hippo); у CA3 Ecker покой 0.3,
    # удерживаемое ~8.5, звучащее ~19 Гц (brain/ecker_zone.py MF_WORD_HZ) [стык, подбор по одному замеру].
    HIP_THR_HZ = 5.0                 # покой групп 1–3 Гц: при 2 план набирался из шума (runs/order_trace_qr_s1.log)
    HIP_SCALE_HZ = 15.0
    WIN = 3.0                        # победитель: c > 3 стирает план (10 [c − 3]₊², update_IFS.m)
    OUT_HZ = 40.0                    # частота выбранного — как у услышанного слова в плитке
    SUPP_TAU_MS = 300.0              # след «сказано» — дольше гашения выбора до нуля (стенд runs/tmp/godiva_ifs.py)
    # [стык, подбор] outstar CA3 → план: τ записи — за чтение пары (~1 с активного ансамбля) рисунок наполовину;
    # усиление вспоминания — вход верхнего слова ~1 (как у авторов градиент нормирован к 1) при активности CA3 ~0.5.
    L4_THR_HZ = 5.0                  # [стык, подбор] L4 плитки: звучащее слово ~15–30 Гц, покой 1–3
    L4_SCALE_HZ = 20.0
    FLUSH_TAU_MS = 100.0             # гашение плана на границе [оценка: стойкая стрельба гаснет за доли секунды]
    LEARN_TAU_MS = 1000.0
    REC_GAIN = 2.0
    # Рабочая память темы (cfg.speech_wm, brain/froudist_wm.py — Froudist-Walsh 2021, K слов): услышанное слово (L4
    # плитки, как вход плана при записи) — ток в дендрит E_k зон STP (верхняя височная — ближе всех к слуху среди 40 зон
    # модели), до WM_IN_PA (стимул авторов 100 пА); удерживаемое (E_k лобных зон) — вход плана при вспоминании, только
    # пока звучит реплика собеседника (ворота — L4 любого слова): на обращение мозг отвечает темой, сам не болтает.
    # Стирание — на границе события (провал ACh): импульс WM_ERASE_PA на PV всех зон (стенд runs/tmp/fw_erase.py:
    # 400 пА × 200 мс гасит удерживаемое 29.5 → 0.6 Гц, 100–200 пА — нет; стирание общим импульсом — Compte et al. 2000,
    # https://doi.org/10.1093/cercor/10.9.910).
    WM_AREAS_IN = ("STPc", "STPi", "STPr")
    WM_AREAS_OUT = ("46d", "9/46d", "9/46v", "8B", "9", "F5", "45A", "24c")
    WM_IN_PA = 100.0
    WM_HELD_HZ, WM_FULL_HZ = 5.0, 25.0        # [стык] фон E_k ~0.4, удерживаемое 20–37 Гц
    WM_GAIN = 1.0                             # [стык, подбор] вход плана — как у вызванной памяти (~1)
    WM_ERASE_PA = 400.0
    # Ворота хода: план высказывания набирается, пока звучит реплика собеседника, и сразу после неё — в разговоре
    # ответ планируется ещё во время чужой реплики, пауза между репликами ~200 мс (Levinson & Torreira 2015,
    # https://doi.org/10.3389/fpsyg.2015.00731; Stivers et al. 2009, https://doi.org/10.1073/pnas.0903616106, 10 языков).
    # Без ворот план (самовозбуждение 5p против распада 0.1p) набирался из любой спонтанной вспышки ансамбля CA3 после
    # сказанного — рот болтал и цеплял чужую пару (runs/age_wm1b_s1.log: «кошка» → кошка мяукает собака).
    # След ворот — как след «сказано»; открыты, пока след выше TURN_THR (~0.7 с после конца слова) [стык, оценка].
    TURN_TAU_MS = 300.0
    TURN_THR = 0.1
    SUB = 4                          # подшаги Эйлера на шаг мозга (шаг 0.5 мс = 0.0033 единицы; стенд — 0.001)
    MOUTH_TAU_MS, ON_HZ, FULL_HZ = 500.0, 10.0, 15.0    # как brain/body.Mouth

    def __init__(self, n_ch: int, motor_tiles: list[torch.Tensor], dt_ms: float, rest_hz: float, device,
                 mem_groups: list[torch.Tensor] | None = None, l4_tiles: list[torch.Tensor] | None = None):
        self.dt_ms, self.rest_hz = dt_ms, rest_hz
        z = lambda: torch.zeros(n_ch, dtype=torch.float64, device=device)
        self.p, self.c, self.s, self.motor = z(), z(), z(), z()
        self.motor_cells = torch.cat([t.to(device) for t in motor_tiles])
        sizes = torch.tensor([len(t) for t in motor_tiles])
        self.motor_of = torch.repeat_interleave(torch.arange(n_ch), sizes).to(device)
        self.motor_size = sizes.to(device, torch.float64)
        # Ансамбли слов CA3 (номера клеток мозга) — источник outstar; частота сглажена как вход канала (50 мс).
        self.mem_cells = None
        if mem_groups is not None:
            self.mem_cells = torch.cat([g.to(device) for g in mem_groups])
            ms = torch.tensor([len(g) for g in mem_groups])
            self.mem_of = torch.repeat_interleave(torch.arange(len(mem_groups)), ms).to(device)
            self.mem_size = ms.to(device, torch.float64)
            self.mem_hz = torch.zeros(len(mem_groups), dtype=torch.float64, device=device)
            self.mem_keep = math.exp(-dt_ms / 50.0)
        # Плитки L4 слов — вход плана при записи (услышанное, без ожиданий коры).
        self.l4_cells = None
        if l4_tiles is not None:
            self.l4_cells = torch.cat([t.to(device) for t in l4_tiles])
            ls = torch.tensor([len(t) for t in l4_tiles])
            self.l4_of = torch.repeat_interleave(torch.arange(len(l4_tiles)), ls).to(device)
            self.l4_size = ls.to(device, torch.float64)
            self.l4_hz = torch.zeros(len(l4_tiles), dtype=torch.float64, device=device)
        self.w = torch.zeros(n_ch, n_ch, dtype=torch.float64, device=device)   # CA3 слова → план (outstar)
        # Вход плана от словаря (cfg.nemo_lexicon, WordsLife.show): доля блока PHON слова, 0–1 — названное словарём
        # по значению; как у авторов GODIVA u — готовый градиент высказывания (ворота хода не нужны: называние
        # начинает сам мозг, когда видит предмет, а не в ответ на реплику).
        self.ext = torch.zeros(n_ch, dtype=torch.float64, device=device)
        self.wm = None                   # рабочая память темы (cfg.speech_wm) — enable_wm
        self.wm_ordered = False          # cfg.speech_wm_ordered: тема входит в план через выученный рисунок (w)
        self.ach = None                  # ACh границы события (CA3 Ecker words.ach_gate: 0 — граница) — attach
        self.recall = False              # cfg.speech_queue_recall: вход плана при вспоминании — от CA3 по w
        self.encoding = False            # запись (чтение) — движок ставит = мозг.plasticity; encode_override — опыт
        self.encode_override = None
        self.turn = torch.zeros((), dtype=torch.float64, device=device)    # след реплики собеседника (ворота хода)
        self.turn_keep = math.exp(-dt_ms / self.TURN_TAU_MS)
        self.speaking = torch.zeros((), dtype=torch.float64, device=device)   # рот говорит (max громкости со следом)
        self.k = dt_ms / self.UNIT_MS
        self.motor_keep = math.exp(-dt_ms / self.MOUTH_TAU_MS)
        self.s_keep = math.exp(-dt_ms / self.SUPP_TAU_MS)

    def enable_wm(self) -> None:
        from brain.froudist_wm import FroudistWM

        n = self.p.numel()
        self.wm = FroudistWM(K=n, B=1, device=self.p.device, dtype=torch.float32)
        if abs(self.wm.dt_s * 1e3 - self.dt_ms) > 1e-9:
            raise ValueError(f"рабочая память: шаг {self.wm.dt_s * 1e3} мс, у мозга {self.dt_ms}")
        a = self.wm.areas
        self.wm_in = torch.tensor([a.index(x) for x in self.WM_AREAS_IN], device=self.p.device)
        self.wm_out = torch.tensor([a.index(x) for x in self.WM_AREAS_OUT], device=self.p.device)
        self.wm_held = torch.zeros(n, dtype=torch.float64, device=self.p.device)

    def _turn_gate(self) -> torch.Tensor | float:
        if self.l4_cells is None:
            return 1.0
        return ((self.turn - self.TURN_THR) / (1.0 - self.TURN_THR)).clamp(0.0, 1.0) * (1.0 - self.speaking)

    def state_dict(self) -> dict:
        return {k: getattr(self, k).clone() for k in ("p", "c", "s", "motor", "w")}

    def load_state_dict(self, st: dict) -> None:
        for k, v in st.items():
            getattr(self, k).copy_(v)

    def step(self, tile_hz: torch.Tensor, hip_hz: torch.Tensor | None, spikes: torch.Tensor) -> torch.Tensor:
        """Шаг мозга: частоты плиток (× масштаб канала) и образа CA3, Гц; спайки мозга прошлого шага.
        Возвращает частоту входа каналов BG, Гц."""

        u = ((tile_hz - self.rest_hz - self.IN_THR_HZ).clamp(min=0.0) / self.IN_SCALE_HZ)
        a = None
        if self.mem_cells is not None:
            mh = torch.zeros_like(self.mem_hz).index_add_(0, self.mem_of, spikes.index_select(0, self.mem_cells)
                                                          .to(torch.float64)) / self.mem_size / (self.dt_ms * 1e-3)
            self.mem_hz.mul_(self.mem_keep).add_(mh * (1.0 - self.mem_keep))
            n = min(self.mem_hz.numel(), u.numel())
            a = torch.zeros_like(u)
            a[:n] = ((self.mem_hz[:n] - self.HIP_THR_HZ) / self.HIP_SCALE_HZ).clamp(0.0, 1.0)
        elif hip_hz is not None:
            a = ((hip_hz - self.HIP_THR_HZ) / self.HIP_SCALE_HZ).clamp(0.0, 1.0)     # активность ансамбля CA3 слова
        if self.l4_cells is not None:
            lh = torch.zeros_like(self.l4_hz).index_add_(0, self.l4_of, spikes.index_select(0, self.l4_cells)
                                                         .to(torch.float64)) / self.l4_size / (self.dt_ms * 1e-3)
            self.l4_hz.mul_(self.mem_keep if self.mem_cells is not None else 0.99).add_(
                lh * (1.0 - (self.mem_keep if self.mem_cells is not None else 0.99)))
        m = torch.zeros_like(self.motor).index_add_(0, self.motor_of, spikes.index_select(0, self.motor_cells)
                                                     .to(torch.float64)) / self.motor_size / (self.dt_ms * 1e-3)
        self.motor.mul_(self.motor_keep).add_(m * (1.0 - self.motor_keep))
        loud = ((self.motor - self.ON_HZ) / (self.FULL_HZ - self.ON_HZ)).clamp(0.0, 1.0)
        self.s.mul_(self.s_keep).add_(loud * (1.0 - self.s_keep))
        s_now = torch.maximum(self.s, loud)
        if self.l4_cells is not None:
            # Свой ход закрывает ворота: пока рот говорит любое слово, свой голос не продлевает след реплики, а план не
            # пополняется (у авторов план загружен до начала высказывания). Иначе CA3, слыша свой голос (до 70 Гц),
            # через хвост ворот (0.05–0.1) снова набирал сказанное — рот повторял слово по кругу, и оно переходило в
            # следующий вопрос (runs/order_trace_turn_s2.log: на «мяукает» план уже держал «кошка» 4.8).
            self.speaking = s_now.max()
            heard_now = ((self.l4_hz - self.L4_THR_HZ) / self.L4_SCALE_HZ).clamp(0.0, 1.0).max() * (1.0 - self.speaking)
            self.turn.copy_(torch.maximum(self.turn * self.turn_keep, heard_now))
        gate = 1.0
        if self.recall and a is not None:
            if self.encoding:
                if self.l4_cells is not None:
                    # Запись — от услышанного (L4): в L2/3 уже есть ожидание коры (e-prop поднимает партнёра на
                    # первом слове), и план получал партнёра дважды — рисунок с обратным градиентом
                    # (runs/order_trace_qr_s1.log: кошка 0.23 < мяукает 0.38).
                    u = ((self.l4_hz - self.L4_THR_HZ).clamp(min=0.0) / self.L4_SCALE_HZ)
                # Запись (ацетилхолин высок — вход от чувств, Hasselmo 2006): план — от услышанного, выбор закрыт
                # (у авторов ворота таламуса закрыты до начала высказывания, update_IFS.m thalGate); ансамбль CA3
                # каждого слова учит рисунок плана — outstar Гроссберга: dw = a (p/B − w) / τ (Grossberg 1978;
                # список → градиент первичности, Grossberg & Pearson 2008, https://doi.org/10.1037/a0012973).
                gate = 0.0
                self.w.add_((self.dt_ms / self.LEARN_TAU_MS) * a[:, None] * (self.p[None, :] / self.B - self.w))
            else:
                # Вспоминание: вход плана — только от памяти, вызванной словом (ансамбли CA3 × выученный рисунок), и
                # только в ворота хода (реплика собеседника и ~0.7 с после; свой голос ворота не открывает).
                u = self.REC_GAIN * (a[None, :] @ self.w)[0] * self._turn_gate()
        elif a is not None:
            u = u + a

        if self.wm is not None and self.l4_cells is not None:
            wm = self.wm
            # Свой голос в тему не идёт: во время собственной речи слуховая кора подавляет ответ на свой голос
            # (Eliades & Wang 2008, https://doi.org/10.1038/nature06910, мартышки) — вход слова гасится, пока рот его
            # говорит (s_now: громкость рта со следом «сказано»).
            drive = (((self.l4_hz - self.L4_THR_HZ) / self.L4_SCALE_HZ).clamp(0.0, 1.0) * (1.0 - s_now)).float()
            wm.I_ext.zero_()
            wm.I_ext[0, self.wm_in, wm.K:2 * wm.K] = self.WM_IN_PA * drive[None, :]
            if self.ach is not None:
                wm.I_ext[0, :, wm.iPV] = self.WM_ERASE_PA * (1.0 - self.ach)
            wm.step()
            e_out = wm.R[0].index_select(0, self.wm_out)[:, :wm.K].mean(0).double()
            self.wm_held.copy_(((e_out - self.WM_HELD_HZ) / (self.WM_FULL_HZ - self.WM_HELD_HZ)).clamp(0.0, 1.0))
            if self.recall and not self.encoding:
                # Ответ на обращение: удерживаемая тема — вход плана в те же ворота хода (реплика собеседника; свой ход
                # закрывает). Прежде ворота темы открывало любое слышимое слово, и своё «мяукает» впускало тему «кошка»
                # обратно в план после стирания (runs/order_trace_gap_s2.log).
                held = self.wm_held
                if self.wm_ordered:
                    # Тема — через тот же выученный рисунок, что ансамбли CA3 (cfg.speech_wm_ordered): удерживаемое
                    # слово загружает план своей пары в выученном порядке, а не само себя. Напрямую тема «мяукает»
                    # (~1) перебивала «кошка» из рисунка (0.43 × REC_GAIN) — рот сначала повторял подсказку:
                    # «мяукает» → «мяукает кошка» 8/8, порядок 16/32 (runs/prof_s1.log). У GODIVA вход плана — готовый
                    # градиент высказывания (Bohland et al. 2010), рабочая память ПФК держит последовательность с
                    # градиентом по порядку (Averbeck et al. 2002), а не одно слово.
                    held = self.REC_GAIN * (held[None, :] @ self.w)[0]
                u = u + self.WM_GAIN * held * self._turn_gate()
        u = u + self.ext
        if self.ach is not None:
            # Граница события (провал ACh, read: 3 с между предложениями): план гаснет — стойкая активность рабочей
            # памяти держится на мускариновом CAN-токе, как у EC III (Jochems & Yoshida 2015; ec3_persistent.py).
            # Без этого план прошлого предложения давил новое: «собака» 1.87 против 4.9 у первого, градиент
            # переворачивался (runs/order_trace_qr2_s1.log). Одно гашение сверху проигрывало самовозбуждению (рост
            # ~1.7% за шаг против 0.5%, runs/order_trace_qr4_s1.log) — при провале ACh снята и сама самоподдержка.
            self.p.mul_(1.0 - (1.0 - self.ach) * (self.dt_ms / self.FLUSH_TAU_MS))
        hold = self.ach if self.ach is not None else 1.0    # самоподдержка плана (CAN) — только при ACh
        p, c, B = self.p, self.c, self.B
        k = self.k / self.SUB
        for _ in range(self.SUB):
            fp = (p - 0.01).clamp(min=0.0)
            fc = c.clamp(min=0.0) ** 2
            dp = -self.A_P * p + (B - p) * (fp * hold + 0.4 * u) - p * (fp.sum() - fp + 10.0 * (c - 3.0).clamp(min=0.0) ** 2)
            dc = -self.A_C * c + (B - c) * ((p - 0.51).clamp(min=0.0) * gate + fc) - c * (fc.sum() - fc + 15.0 * s_now)
            p.add_(k * dp).clamp_(0.0, B)
            c.add_(k * dc).clamp_(0.0, B)
        # Наружу — только победитель (c > 3, где он уже стирает своё место в плане): у авторов выбор порогово
        # входит в SSM (update_SSM.m: [c − 0.5]₊², триггер — SSMo > 4). Выход от любого c открывал канал при c 1.4, рот
        # гасил выбор раньше, чем тот стирал план, — слово звучало без конца (runs/order_trace_q_s1.log).
        return self.rest_hz + self.OUT_HZ * (c - self.WIN).clamp(min=0.0) / (B - self.WIN)


def memory_groups(brain) -> list[torch.Tensor] | None:
    """Ансамбли слов CA3 (Ecker или память пар) — номера клеток мозга; None, если памяти слов нет."""

    ca3 = brain.circuits.get("ca3")
    words = getattr(ca3, "words", None)
    if words is None:
        return None
    return [m + ca3.first for m in words.members]


def boundary_ach(brain) -> torch.Tensor | None:
    """Тензор ACh границы события у памяти слов (CA3 Ecker с удержанием EC III) или None."""

    words = getattr(brain.circuits.get("ca3"), "words", None)
    ach = getattr(words, "ach_gate", None)
    # Без удержания EC III — свой сигнал границы (ставят WordsLife.read и teach): тот же провал ACh на границе.
    return ach if ach is not None else torch.ones((), device=brain.device)


def attach(brain, recall: bool = False, wm: bool = False, wm_ordered: bool = False) -> None:
    """Включить очередь у собранного (загруженного) мозга: клеток не прибавляет, шаг пересобирается.
    wm — рабочая память темы (Froudist-Walsh 2021) поверх очереди."""

    from brain.lkd_memory import word_tiles

    brain.cfg.speech_queue = True
    brain.cfg.speech_queue_recall = recall
    z = brain.circuits["bg_pfc"]
    z.enable_queue(word_tiles(brain, "L23", area="motor"), memory_groups(brain), word_tiles(brain, "L4"))
    z.queue.recall = recall
    z.queue.ach = boundary_ach(brain)
    if wm:
        brain.cfg.speech_wm = True
        z.queue.enable_wm()
        brain.cfg.speech_wm_ordered = wm_ordered
        z.queue.wm_ordered = wm_ordered
    brain.recompile()


def teach(life, pairs: list[tuple[str, str]], times: int, log=None) -> None:
    """Выучить только рисунок очереди (outstar CA3 → план) чтением пар: слова по очереди, как WordsLife.read, граница
    события 3 с (провал ACh); прочий мозг без пластичности — поверх обученного (мозг уже знает пары)."""

    z = life.brain.circuits["bg_pfc"]
    q = z.queue
    q.encode_override = True
    try:
        for _ in range(times):
            for x, y in pairs:
                life._hear(life.vocab.index(x))
                life._hear(life.vocab.index(y))
                if q.ach is not None:
                    q.ach.fill_(0.0)
                life._observe(life.BOUNDARY_MS)
                if q.ach is not None:
                    q.ach.fill_(1.0)
    finally:
        q.encode_override = None
    if log is not None:
        for x, y in pairs:
            ix, iy = life.vocab.index(x), life.vocab.index(y)
            log(f"рисунок очереди: {x} → [{float(q.w[ix, ix]):.2f} {float(q.w[ix, iy]):.2f}], "
                f"{y} → [{float(q.w[iy, ix]):.2f} {float(q.w[iy, iy]):.2f}]")
