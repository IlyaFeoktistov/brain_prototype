"""
Зона памяти последовательностей слов (cfg.seq_memory): ядро Bouhadjar et al. 2022 (brain/seq_core.py, перенос сверен —
docs/transfer/BOUHADJAR_SHTM_TRANSFER.md), подгруппа — слово порта.

Стык со словами:
- вход — плитки L4 слов: начало звучания слова (сглаженная частота плитки выше TRACE_ON, как у CA3 Ecker) пишет слово
  в тета-буфер;
- тета-буфер — УПРОЩЕНИЕ (флаг seq_memory, заменить на буфер нейронами: удержание EC III/ПФК с последеполяризацией,
  Lisman & Idiart 1995, https://doi.org/10.1126/science.7878473; Jensen & Lisman 1996,
  https://doi.org/10.1101/lm.3.2-3.279): слова, услышанные за HOLD_MS, в каждом тета-цикле (THETA_MS) подаются
  подгруппам по порядку звучания с шагом SLOT_MS — последовательность секунд сжата в окно STDP сети (ΔT авторов 40 мс);
- толчок — после элементов буфера общий подпороговый вход на все клетки (неспецифический таламус в фазе тета): сам
  ниже порога, с плато предсказанных — выше; выстреливают клетки предсказанного следующего слова;
- выход — спайки подгруппы → L2/3 плитки слова (как выход CA3 Ecker), оттуда каналы BG и рот.
"""

from __future__ import annotations

import math

import torch

from brain.ecker_zone import K_OUT, PSP_OUT, TAU_IN, TRACE_ON
from brain.seq_core import SeqCore
from brain.shtm import psp_to_psc

N_E = 150                # клеток на подгруппу (авторы)
THETA_MS = 125.0         # тета 8 Гц (Buzsáki 2002, https://doi.org/10.1016/S0896-6273(02)00586-X)
SLOT_MS = 40.0           # шаг элементов в цикле — ΔT авторов (сеть настроена на него; τ_h 440 мс)
CAP = 3                  # слов в буфере: 3 × 40 мс + толчок укладываются в 125 мс
HOLD_MS = 2000.0         # слово в буфере [подобрано: дольше паузы между словами реплики 0.6–0.9 с, короче границы 3 с]
PROBE_MV = 15.0          # толчок, ПСП мВ [подобрано: плато даёт +8 мВ при пороге 20 — 12 < толчок < 20]


class SeqZone:
    def __init__(self, area, dt: float, device, generator, word_l4, word_l23, decay_m, seed: int):
        n_words = len(word_l4)
        self.core = SeqCore(n_words, N_E, seed, device)
        c = self.core
        if area.E.size != c.N or area.I.size != n_words or area.I.start != area.E.stop:
            raise ValueError(f"память последовательностей: нужно {c.N} E и {n_words} I подряд, в зоне "
                             f"{area.E.size} и {area.I.size}")
        self.area, self.dt, self.device = area, dt, torch.device(device)
        dev = self.device
        self.substeps = round(dt / c.dt)
        self.n, self.first = c.N + n_words, area.E.start
        self.n_words = n_words
        g = torch.Generator().manual_seed(seed * 7919 + 17)
        # Вход: плитки L4.
        self.tile_cells = torch.cat([t.to(dev) for t in word_l4])
        self.tile_of = torch.cat([torch.full((len(t),), w, dtype=torch.long) for w, t in enumerate(word_l4)]).to(dev)
        self.tile_n = torch.tensor([max(len(t), 1) for t in word_l4], dtype=torch.float32, device=dev)
        self.tile_rate = torch.zeros(n_words, device=dev)
        self.on_prev = torch.zeros(n_words, dtype=torch.bool, device=dev)
        self.last_on = torch.full((n_words,), -1e9, device=dev)
        # Толчок — ток I1 (τ 2 мс) с пиком ПСП PROBE_MV.
        p = c.p
        self.J_probe = psp_to_psc(PROBE_MV, p["tau_m"], p["tau_syn1"], p["tau_m"] / p["C_m"])
        self.theta_steps = round(THETA_MS / c.dt)
        self.slot_steps = round(SLOT_MS / c.dt)
        # Выход: каждой клетке L2/3 плитки слова — K_OUT случайных клеток его подгруппы, ПСП PSP_OUT.
        src, dst = [], []
        for w in range(n_words):
            tgt = word_l23[w].cpu()
            if len(tgt) == 0:
                continue
            pick = w * N_E + torch.randint(0, N_E, (len(tgt), K_OUT), generator=g)
            src.append(pick.reshape(-1))
            dst.append(tgt[:, None].expand(len(tgt), K_OUT).reshape(-1))
        self.out_src = torch.cat(src).to(dev)
        self.out_dst = torch.cat(dst).to(dev)
        self.out_w = PSP_OUT / decay_m[self.out_dst].clamp(min=1e-6)
        self.drive_buf = torch.zeros(decay_m.numel(), device=dev)
        self.v = torch.zeros(self.n, device=dev)
        self.fired = torch.zeros(self.n, dtype=torch.bool, device=dev)
        self.learning = False
        self.follow_brain = True
        self.probes = torch.zeros((), device=dev)               # для отчёта: толчков
        self.items = torch.zeros(n_words, device=dev)            # для отчёта: подач слов из буфера
        self.on_ms = torch.zeros(n_words, device=dev)            # для отчёта: время, когда слово «звучит», мс
        self.onsets = torch.zeros(n_words, device=dev)           # для отчёта: начал звучания

    @property
    def dropped(self) -> torch.Tensor:
        return self.core.dropped

    def _inputs(self, brain_spikes: torch.Tensor) -> None:
        now = torch.zeros_like(self.tile_rate).index_add_(0, self.tile_of, brain_spikes[self.tile_cells].float())
        now = now / self.tile_n / self.dt
        self.tile_rate += (now - self.tile_rate) * (self.dt / TAU_IN)
        on = self.tile_rate > TRACE_ON
        onset = on & ~self.on_prev
        self.last_on.copy_(torch.where(onset, self.core.t_ms.expand_as(self.last_on), self.last_on))
        self.on_ms += on.float() * self.dt
        self.onsets += onset.float()
        self.on_prev.copy_(on)

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor, brain_spikes: torch.Tensor):
        c = self.core
        self._inputs(brain_spikes)
        learn = self.learning
        fired = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for _ in range(self.substeps):
            # Буфер: слова за HOLD_MS, до CAP последних, по порядку звучания; слот s цикла — слово ранга s, затем толчок.
            held = (c.t_ms - self.last_on) < HOLD_MS
            key = torch.where(held, self.last_on, torch.full_like(self.last_on, -1e18))
            pos = torch.empty_like(self.tile_of[:self.n_words]).scatter_(
                0, torch.argsort(key, descending=True), torch.arange(self.n_words, device=self.device))
            chosen = held & (pos < CAP)
            n_items = chosen.sum()
            rank = n_items - 1 - pos
            phase = c.tick % self.theta_steps
            start = (phase % self.slot_steps) == 0
            slot = phase // self.slot_steps
            ext = (start & chosen & (rank == slot)).float()
            probe = (start & (slot == n_items) & (n_items > 0)).float()
            self.items += ext
            self.probes += probe
            spk = c.substep(ext, learn, probe * self.J_probe)
            fired[:c.N] |= spk
        fired[c.N:] = c.ei_prev > 0
        self.fired.copy_(fired)
        self.v[:c.N] = c.xe[:, 0]
        self.v[c.N:] = c.xi[:, 0]
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[:c.N][self.out_src].float() * self.out_w)
        return self.v, self.fired

    def drive(self) -> torch.Tensor:
        return self.drive_buf

    def advance_clock(self, steps: int) -> None:
        pass

    def state_dict(self) -> dict:
        c = self.core
        return {"Pm": c.Pm[c.conn].clone(), "tile_rate": self.tile_rate.clone(), "last_on": self.last_on.clone(),
                "t_ms": c.t_ms.clone(), "tick": c.tick.clone()}

    def load_state_dict(self, st: dict) -> None:
        c = self.core
        c.Pm[c.conn] = st["Pm"].to(c.Pm.device)
        c.mature.copy_((c.Pm >= c.p["th_perm"]) & c.conn)
        for k in ("tile_rate", "last_on"):
            getattr(self, k).copy_(st[k])
        c.t_ms.copy_(st["t_ms"])
        c.tick.copy_(st["tick"])
