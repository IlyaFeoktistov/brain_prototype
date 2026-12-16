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
                 seed: int):
        self.c, self.device, self.dt = c, c.device, c.dt
        dev = self.device
        npc = c.size[c.names[0]]
        self.pattern = max(1, round(AUTHORS_ASSEM * npc / AUTHORS_PC))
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
        self.force = torch.zeros(c.n, device=dev)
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
        self.trace.copy_(torch.maximum(strong, self.trace * math.exp(-self.dt / TAU_TRACE)))
        held = (self.trace > TRACE_ON).float() * HOLD_RATE
        self.rate_pad[:-1] = torch.maximum(strong, held)
        p = self.rate_pad.index_select(0, self.word_of) * self.dt
        self.force.copy_((torch.rand(self.c.n, device=self.device) < p).float() * CURRENT_PA)
        return self.force

    def output(self, fired: torch.Tensor) -> None:
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[self.out_src].float() * self.out_w)

    def drive(self) -> torch.Tensor:
        return self.drive_buf
