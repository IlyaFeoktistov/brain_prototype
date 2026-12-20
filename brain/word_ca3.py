"""
Память пар на CA3 Kopsick — УПРОЩЕНИЕ стыка (cfg.pair_ca3, ISSUES 61): CA3 мозга (brain/circuit.py, сеть Kopsick et al.
2024, https://doi.org/10.1007/s10827-024-00881-3, мышь; STDP PC → PC авторов) получает слова прямо от плиток L4
ассоциативной коры, минуя EC и DG (они пока слова не различают, ISSUES 53), и отдаёт их в L2/3 плиток.

Зачем вместо памяти пар Litwin-Kumar & Doiron: та держит ансамбли, но не восполняет образ — вспомненный партнёр горит
3.5 Гц против 17–20 у звучащего, а у человека вспомненное горит почти как воспринятое (Gelbard-Sagiv et al. 2008,
человек, https://doi.org/10.1126/science.1164685). CA3 авторов восполняет образ по половине подсказки (85% у нас
против 87.7% у авторов, tools/ca3_brain_formation.py).

Стык:
  - слово — образ из PATTERN клеток PC (доля авторов: 275 из 75 377 → 36 из 10 000; у клетки образа столько же
    входов из образа, сколько у авторов); образы слов не пересекаются (у авторов — подряд, без перекрытия);
  - вход — ток авторов 10 000 пА («детонатор»; биологически мшистые волокна DG, Henze, Wittner & Buzsáki 2002,
    https://doi.org/10.1038/nn888): клетка образа на шаге получает его с вероятностью частота·dt, частота — плитки L4
    своего слова (сглажена, порог и удержание ~2 с — как у памяти пар, brain/lkd_memory.py); пара «кошка+мяукает» —
    один образ из двух половин, вопрос «кошка» — подсказка 50% (опыт авторов);
  - выход — как у памяти пар: K_OUT входов по PSP_OUT мВ у клетки L2/3 плитки от клеток образа.
"""

from __future__ import annotations

import math

import torch

from brain.lkd_memory import HOLD_RATE, K_OUT, PSP_OUT, TAU_IN, TAU_TRACE, TRACE_ON

AUTHORS_ASSEM, AUTHORS_PC = 275, 75377   # образ авторов и число их PC (tools/ca3_brain_formation.py)
CURRENT_PA = 10000.0                      # ток клетки образа у авторов (formation main_*.cpp)


class WordCA3:
    def __init__(self, c, word_l4: list[torch.Tensor], word_l23: list[torch.Tensor], decay_m: torch.Tensor,
                 seed: int, trace_ms: float = TAU_TRACE, pattern: int = 0):
        self.c, self.device, self.dt = c, c.device, c.dt
        self.trace_decay = math.exp(-self.dt / trace_ms)           # удержание слова: держится ~0.66·trace_ms
        dev = self.device
        npc = c.size[c.names[0]]
        self.pattern = pattern if pattern > 0 else max(1, round(AUTHORS_ASSEM * npc / AUTHORS_PC))
        n_words = len(word_l4)
        if n_words * self.pattern > npc:
            raise ValueError(f"память пар CA3: {n_words} слов × {self.pattern} клеток > {npc} PC")
        g = torch.Generator().manual_seed(seed * 7907 + 63)
        perm = torch.randperm(npc, generator=g)
        self.members = [perm[w * self.pattern:(w + 1) * self.pattern].to(dev) for w in range(n_words)]
        self.word_of = torch.full((c.n,), n_words, dtype=torch.long)
        for w, m in enumerate(self.members):
            self.word_of[m.cpu()] = w
        self.word_of = self.word_of.to(dev)
        # Частота плиток L4 слов (как у памяти пар).
        self.tile_cells = torch.cat([t.cpu() for t in word_l4]).to(dev)
        self.tile_of = torch.cat([torch.full((len(t),), w) for w, t in enumerate(word_l4)]).to(dev)
        self.tile_n = torch.tensor([max(len(t), 1) for t in word_l4], dtype=torch.float32, device=dev)
        self.tile_rate = torch.zeros(n_words, device=dev)
        self.trace = torch.zeros(n_words, device=dev)
        self.rate_pad = torch.zeros(n_words + 1, device=dev)          # последнее место — клетки вне образов
        self.heard_pad = torch.zeros(n_words + 1, device=dev)         # слово звучит (сильный вход), не удерживается
        self.btsp_on = False
        self.btsp_probe = None
        self.force = torch.zeros(c.n, device=dev)
        # Электрод опыта (tools/pair_chat_check.py kick=): клетки с 1 получают ток авторов на один шаг, затем сброс.
        # Тензором, а не подменой метода: шаг мозга собран torch.compile.
        self.kick = torch.zeros(c.n, device=dev)
        # Выход: у клетки L2/3 плитки слова K_OUT входов от клеток его образа (номера клеток мозга).
        src, dst = [], []
        for w in range(n_words):
            tgt = word_l23[w].cpu()
            if len(tgt) == 0:
                continue
            pick = self.members[w].cpu()[torch.randint(0, self.pattern, (len(tgt), K_OUT), generator=g)]
            src.append(pick.reshape(-1))
            dst.append(tgt[:, None].expand(len(tgt), K_OUT).reshape(-1))
        self.out_src = torch.cat(src).to(dev)
        self.out_dst = torch.cat(dst).to(dev)
        self.out_w = PSP_OUT / decay_m[self.out_dst].clamp(min=1e-6)
        self.drive_buf = torch.zeros(decay_m.numel(), device=dev)
        print(f"память пар CA3: {n_words} слов по {self.pattern} PC, выход {K_OUT} × {PSP_OUT} мВ", flush=True)

    def current(self, spikes: torch.Tensor) -> torch.Tensor:
        """Ток клеткам CA3 на шаг (пА): ток авторов клеткам образа звучащего или удерживаемого слова."""

        now = torch.zeros_like(self.tile_rate).index_add_(0, self.tile_of, spikes[self.tile_cells].float())
        now = now / self.tile_n / self.dt                                     # кГц
        self.tile_rate += (now - self.tile_rate) * (self.dt / TAU_IN)
        strong = self.tile_rate * (self.tile_rate > TRACE_ON).float()
        self.trace.copy_(torch.maximum(strong, self.trace * self.trace_decay))
        held = (self.trace > TRACE_ON).float() * HOLD_RATE
        self.rate_pad[:-1] = torch.maximum(strong, held)
        self.heard_pad[:-1] = (strong > 0).float()
        p = self.rate_pad.index_select(0, self.word_of) * self.dt
        self.force.copy_(torch.maximum((torch.rand(self.c.n, device=self.device) < p).float(), self.kick) * CURRENT_PA)
        self.kick.zero_()
        return self.force

    def enable_btsp(self, tau_et_ms: float, tau_is_ms: float, rate: float) -> None:
        """BTSP PC → PC (cfg.ca3_btsp), форма Milstein et al. 2021: след пре ET — частота клетки, сглаженная τ tau_et_ms,
        в долях ET_HZ (не больше 1); инструктор поста IS — подскок до 1, когда слово клетки зазвучало (плато), спад
        τ tau_is_ms; вес += rate·(потолок − вес)·q(ET·IS)·Δt, q — порог BTSP_THETA и линейно до 1. Считается в
        advance_clock (вне графа)."""

        c, dev = self.c, self.device
        self.btsp_on = True
        self.tau_et, self.tau_is, self.btsp_rate = tau_et_ms, tau_is_ms, rate
        # Нормировка следа: удерживаемое слово в CA3 стреляет ~8–10 Гц (runs/seq_btsp_diag_s1.log, 2026-12-18), фон PC
        # ~0.5–1 Гц. Порог совпадения 0.3: у входов от фона совпадение ≤ 0.1, у удерживаемого слова при звучании
        # следующего — 0.5–0.9 [подобрано]. Без порога тысячи фоновых входов съедали прирост пары при нормировке клетки.
        self.btsp_et_hz, self.btsp_theta = 10.0, 0.3
        self.btsp_probe = None          # [макс. совпадение от образов, от фона, макс. след Гц] — для диагностики
        self.et = torch.zeros(c.n + 1, device=dev)                   # место n — пустые места таблицы входов
        self.is_ = torch.zeros(c.npc + 1, device=dev)
        self.cue_prev = torch.zeros(c.npc, device=dev)
        self.btsp_cap = min(c.npc, 1024)
        c.clock_hook = self.btsp

    def btsp(self, steps: int) -> None:
        c = self.c
        ms = steps * self.dt
        npc = c.npc
        spiked = (c.last_post[:npc] > c.tick - steps).float()            # спайк дошёл за кусок (≤ 1 за 5 мс; ведёт STDP)
        self.et[:npc] += (spiked * (1000.0 / ms) - self.et[:npc]) * (1.0 - math.exp(-ms / self.tau_et))
        cue = self.heard_pad.index_select(0, self.word_of[:npc])
        onset = (cue > 0) & (self.cue_prev == 0)                         # слово клетки зазвучало — плато
        self.cue_prev.copy_(cue)
        self.is_[:npc] = torch.where(onset, 1.0, self.is_[:npc] * math.exp(-ms / self.tau_is))
        posts = torch.nonzero_static(self.is_[:npc] > 0.05, size=self.btsp_cap, fill_value=npc).squeeze(1)
        rows = c.in_tab.index_select(0, posts).long()
        inst = self.is_.index_select(0, posts)[:, None].expand_as(rows).reshape(-1)
        rows = rows.reshape(-1)
        pre = c.stp_pre.index_select(0, c.syn_s.index_select(0, rows))
        w = c.wm.index_select(0, rows) * c.w0
        x = (self.et.index_select(0, pre) / self.btsp_et_hz).clamp(max=1.0) * inst
        if self.btsp_probe is not None:
            # Диагностика (tools/pair_chat_check.py): наибольшее совпадение у входов от клеток образов слов и от фона.
            wpad = torch.cat([self.word_of, self.word_of.new_full((1,), len(self.members))])
            inw = wpad.index_select(0, pre) < len(self.members)
            self.btsp_probe[0] = max(self.btsp_probe[0], float(torch.where(inw, x, 0.0).max()))
            self.btsp_probe[1] = max(self.btsp_probe[1], float(torch.where(inw, 0.0, x).max()))
            self.btsp_probe[2] = max(self.btsp_probe[2], float(self.et[:self.c.npc].max()))
        q = ((x - self.btsp_theta) / (1.0 - self.btsp_theta)).clamp(min=0.0)
        dw = self.btsp_rate * (c.wmax - w).clamp(min=0.0) * q * (ms / 1000.0)
        c.dw.index_add_(0, rows, dw)

    def output(self, fired: torch.Tensor) -> None:
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[self.out_src].float() * self.out_w)

    def drive(self) -> torch.Tensor:
        return self.drive_buf
