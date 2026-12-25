"""
Рабочее пространство коры — 40 зон Klatzmann et al. 2025 зоной мозга (cfg.klatzmann_workspace, зона «gnw»).

Ядро — перенос модели авторов (brain/klatzmann_net.py; сверен с их кодом: пробы с их шумом совпадают до 1e-11 Гц,
доля обнаружения 0.19 / 0.50 / 0.63 против 0.23 / 0.53 / 0.64 — tools/klatzmann_bench.py). Шаг модели 0.5 мс = шаг
мозга, один шаг модели на шаг мозга.

Стык [упрощение, флаг klatzmann_workspace]:
- популяции → клетки: у каждой зоны модели CELLS_E клеток E1, столько же E2 и CELLS_I клеток I; клетка стреляет
  пуассоном с частотой своей популяции (модель — среднее поле спайковой сети, Wong & Wang 2006; клетки зоны мозга —
  её выборка). Клетки нужны мозгу и приборам: спайки, выход, карта в вебе;
- вход — частота клеток L2/3 E ассоциативной коры (по спайкам шага) открывает AMPA-синапс авторов (уравнение 4,
  τ 2 мс) в E1 зон IN_AREAS (верхняя височная полисенсорная кора — ассоциативная височная у Markov 2014), сила W_IN пА
  на единицу s от отклонения s от своего медленного среднего (привыкание, TAU_BASE) — покой модели как у авторов;
- выход — клетки L2/3 E префронтальной коры мозга (в цепи чата её нет — ассоциативной: обратная проекция лобных зон
  в верхнюю височную) получают по K_OUT спайков-входов от клеток E1/E2 лобных зон модели (OUT_AREAS), по PSP_MV;
- бдительность — ток авторов (compute_vigilance: E1 и E2 зон с номера 10), vigil пА, по умолчанию 0. Зажжённое
  состояние у авторов держится «до конца пробы или пока не снят сигнал бдительности»; снятие VIG_OFF_PA на VIG_OFF_MS
  гасит его в 100% проб (перенос, 40 проб: 20 пА × 100 мс или 40 × 25 мс; 10 пА — нет). Кто снимает бдительность в
  живом мозге (ствол, центральный таламус) — долг; пока снимает опыт в конце пробы (tools/awareness_probe.py).
"""

from __future__ import annotations

import torch

from brain.klatzmann_net import I_BG_E, TAU_A, GAMMA_A, DT, KlatzmannNet

CELLS_E, CELLS_I = 50, 25
IN_AREAS = ("STPc", "STPi", "STPr")
OUT_AREAS = ("8m", "8l", "46d", "10", "9/46v", "9/46d", "8B", "9", "24c", "F7")
# Сила входа ассоциативной коры, пА на единицу s AMPA [привязка к событию, tools/gnw_check.py, runs/gnw_word_s1.log]:
# услышанное слово поднимает среднюю L2/3 E ассоциативной с ~2.8 до ~5 Гц на пике — при 3000 это 25–37 пА в STP. Порог
# зажигания из STP на модели (ток 50 мс, 200 проб): 100 пА — 0%, 150 — 57%, 300 — 91%. Ясно услышанное слово — ясный
# стимул (~90% у авторов) → пик ~300 пА → ×9. У авторов дальний AMPA вперёд G·gA·z·FLN ≈ 1.5·10⁴·z·FLN (FLN ≤ 1):
# 27000 — больше любой их связи; средняя частота L2/3 разбавлена (слово — плитка, а не вся кора) — долг: вход от
# клеток плиток.
W_IN = 27000.0
K_OUT = 40
PSP_MV = 0.37                    # E → E L2/3 человека (Campagnola et al. 2022, https://doi.org/10.1126/science.abj5861)
VIG_OFF_PA, VIG_OFF_MS = 40.0, 50.0
# Привыкание входа: ток — от отклонения s от его медленного среднего (τ TAU_BASE), а не от постоянного покоя — отклик
# на изменение, не на уровень (адаптация к фону в слуховой коре: Ulanovsky et al. 2003,
# https://doi.org/10.1038/nn1032). Без него при W_IN сдвиг покоя мозга (2.6 → 3.0–3.9 Гц) — 40–136 пА постоянного
# тока у порога, рабочее пространство зажигалось само (runs/gnw_word2_s1.log). τ 2 с [подобрано: дольше слова и фразы].
TAU_BASE = 2.0
# Сглаживание частоты входа, с: 1759 клеток L2/3 стоят за височную кору из миллионов — их пуассоновский шум конечного
# размера (покой 2.7 Гц: ±0.56 Гц в окне 5 мс по Пуассону, измерено ±0.67 — tools/gnw_input_snr.py) при W_IN — броски
# ~100 пА в STP против шума модели 5 пА: самовозгорание в 5–7 из 20 проб (runs/ignition_gnw2_s1.pt). Усреднение по
# времени заменяет недостающие клетки (дисперсия ∝ 1/(N·T)); слово длится ~300 мс. τ 20 мс [подобрано: шум ~×1/3].
TAU_IN = 0.02


class KlatzmannZone:
    follow_brain = False

    def __init__(self, area, dt: float, device, generator: torch.Generator, assoc_l23, out_l23, decay_m: torch.Tensor,
                 assoc_rest_hz: float):
        dev = torch.device(device)
        if abs(dt - DT * 1e3) > 1e-9:
            raise ValueError(f"Klatzmann: шаг мозга {dt} мс, у модели {DT * 1e3} мс")
        # Шум — генератор карты по умолчанию (свой генератор в CUDA-графе мозга не пишется).
        self.net = net = KlatzmannNet(1, str(dev), sigma=5.0, dtype=torch.float32)
        n = net.n
        if area.E.size != 2 * CELLS_E * n or area.I.size != CELLS_I * n or area.I.start != area.E.stop:
            raise ValueError(f"Klatzmann: нужно {2 * CELLS_E * n} E и {CELLS_I * n} I подряд, в зоне "
                             f"{area.E.size} и {area.I.size}")
        self.area, self.device, self.dt = area, dev, dt
        self.n_cells = area.E.size + area.I.size
        # Клетка → (популяция, зона): E1 зоны a — a·CELLS_E…, E2 — после всех E1, I — после E.
        a_e = torch.arange(n, device=dev).repeat_interleave(CELLS_E)
        self.cell_area = torch.cat([a_e, a_e, torch.arange(n, device=dev).repeat_interleave(CELLS_I)])
        self.cell_pop = torch.cat([torch.zeros(n * CELLS_E, dtype=torch.long, device=dev),
                                   torch.ones(n * CELLS_E, dtype=torch.long, device=dev),
                                   torch.full((n * CELLS_I,), 2, dtype=torch.long, device=dev)])
        # Вход
        self.assoc = assoc_l23.to(dev)
        self.in_mask = torch.zeros(n, device=dev)
        for a in IN_AREAS:
            self.in_mask[net.areas.index(a)] = 1.0
        self.s_in = torch.zeros((), device=dev)
        s_rest = GAMMA_A * assoc_rest_hz * TAU_A / (1 + GAMMA_A * assoc_rest_hz * TAU_A)   # равновесие уравнения 4
        self.w_in = torch.tensor(W_IN, device=dev)
        self.s_rest = s_rest
        self.s_base = torch.tensor(s_rest, device=dev)    # медленное среднее входа (привыкание)
        self.r_in = torch.tensor(assoc_rest_hz, device=dev)  # сглаженная частота входа, Гц
        # Выход
        g = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator,
                                                            device=generator.device)))
        pool = torch.cat([torch.cat([torch.arange(i * CELLS_E, (i + 1) * CELLS_E),
                                     n * CELLS_E + torch.arange(i * CELLS_E, (i + 1) * CELLS_E)])
                          for i in (net.areas.index(a) for a in OUT_AREAS)])
        tgt = out_l23.cpu()
        self.out_src = pool[torch.randint(0, len(pool), (len(tgt), K_OUT), generator=g)].reshape(-1).to(dev)
        self.out_dst = tgt[:, None].expand(len(tgt), K_OUT).reshape(-1).to(dev)
        self.out_w = PSP_MV / decay_m[self.out_dst].clamp(min=1e-6)
        self.drive_buf = torch.zeros(decay_m.numel(), device=dev)
        self.in_gain = torch.ones((), device=dev)          # множители входа и выхода (тензоры: без пересборки графа)
        self.out_gain = torch.ones((), device=dev)
        self.vigil = torch.zeros((), device=dev)           # ток бдительности, пА
        self.v = torch.full((self.n_cells,), -70.0, device=dev)
        self.fired = torch.zeros(self.n_cells, dtype=torch.bool, device=dev)
        self.dropped = torch.zeros((), device=dev)
        self.learning = False

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor, brain_spikes: torch.Tensor):
        net = self.net
        r = brain_spikes[self.assoc].float().mean() / (DT)                       # Гц на клетку за шаг
        self.r_in.copy_(self.r_in + (r - self.r_in) * (DT / TAU_IN))
        r = self.r_in
        self.s_in.copy_(self.s_in + DT * (-self.s_in / TAU_A + GAMMA_A * (1 - self.s_in) * r))
        self.s_base.copy_(self.s_base + (self.s_in - self.s_base) * (DT / TAU_BASE))
        ext1 = (self.in_mask * (self.w_in * self.in_gain * (self.s_in - self.s_base)))[None]
        net.step(ext1, self.vigil)
        rates = torch.stack([net.r1[0], net.r2[0], net.ri[0]])                  # [3, 40] Гц
        p = rates[self.cell_pop, self.cell_area].clamp(min=0) * DT
        fired = torch.rand(self.n_cells, device=self.device) < p
        self.fired.copy_(fired)
        self.v.copy_(torch.where(fired, 0.0, -70.0))
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[self.out_src].float() * (self.out_w * self.out_gain))
        return self.v, self.fired

    def drive(self) -> torch.Tensor:
        return self.drive_buf

    def rates(self) -> torch.Tensor:
        """Частоты E1 по зонам модели (Гц) — для приборов."""
        return self.net.r1[0]

    def _tensors(self) -> dict:
        n = self.net
        return {k: getattr(n, k) for k in ("s1n", "s2n", "s1a", "s2a", "si", "r1", "r2", "ri", "n1", "n2", "ni")} | \
            {"s_in": self.s_in, "s_base": self.s_base, "r_in": self.r_in}

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self._tensors().items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in self._tensors().items():
            if k in state:
                v.copy_(state[k])


def configure(cfg) -> None:
    """Правка конфига для Mind.load_extended: зона «gnw» поверх обученного мозга (бюджет коры прежний)."""

    import copy

    from brain import anatomy

    if cfg.only_areas:
        cfg.only_areas = tuple(cfg.only_areas) + ("gnw",)
    cfg.klatzmann_workspace = True
    full = copy.copy(cfg)
    full.areas, full.pathways = (), ()
    anatomy.apply(full)
    cfg.size = str(int(cfg.total_neurons) + anatomy.area_sizes(full)["gnw"])


def sources(b) -> list[tuple[str, slice]]:
    """Источники замера по зонам модели (клетки E1 и E2 зоны) — для приборов."""

    from brain.klatzmann_net import load

    areas = [str(a) for a in load()["areas"]]
    n, E = len(areas), b.areas["gnw"].E
    out = []
    for i, a in enumerate(areas):
        idx = torch.cat([torch.arange(E.start + i * CELLS_E, E.start + (i + 1) * CELLS_E),
                         torch.arange(E.start + (n + i) * CELLS_E, E.start + (n + i + 1) * CELLS_E)])
        out.append((f"gnw:{a}", idx))
    return out
