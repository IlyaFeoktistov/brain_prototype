"""
Рабочее пространство коры — 29 зон Joglekar et al. 2018 зоной мозга (cfg.joglekar_workspace).

Ядро — перенос сети авторов (brain/joglekar_net.py, сверен с их данными: tools/joglekar_bench.py, ISSUES 64):
29 зон коры макаки × (1600 E + 400 I) LIF, дальние связи по FLN (Markov 2014) и иерархии, «зажигание» — вход
выше порога поджигает лобные зоны целиком (Joglekar, Mejias, Yang & Wang 2018, https://doi.org/10.1016/j.neuron.2018.02.031).
Шаг сети 0.1 мс, как у авторов: substeps шагов сети на шаг мозга, всё — в графе шага мозга.

Стык [упрощение, флаг joglekar_workspace]:
- вход — клетки E зон STPc, STPi, STPr (верхняя височная полисенсорная кора — ассоциативная височная по Markov 2014)
  получают по K_IN спайков-входов от случайных клеток L2/3 E ассоциативной коры мозга (корково-корковые пути — из
  L2/3), скачок PSP_MV на спайк, как синапсы авторов (V += w). Вход покоя ассоциативной коры (цель L2/3) вычтен из
  фона авторов MU_E этих клеток — покой зоны как у авторов;
- выход — клетки L2/3 E префронтальной коры мозга (в цепи чата её нет — L2/3 E ассоциативной: обратная проекция
  лобных зон в верхнюю височную) получают по K_OUT спайков-входов от клеток E лобных зон сети
  (OUT_AREAS: латеральная префронтальная и лобные поля глаз), по PSP_MV. Дальше — пути мозга (ПФК → BG, таламус).
Задержки стыка — один шаг мозга (у авторов дальние 5–20 мс, ~3.5 мм/мс) — долг.
Реализация проводки — зерно SEED (костыль ISSUES 64: на большинстве зёрен лобный кластер авторов разгоняется сам).
"""

from __future__ import annotations

import torch

from brain.joglekar_net import AREAS, DT, MU_E, NE, NI, N_AREA, TAU_E, JoglekarNet, load_data

SEED = 8                         # ISSUES 64: чистая реализация проводки (стенд runs/joglekar_v1_seeds.log)
IN_AREAS = ("STPc", "STPi", "STPr")
OUT_AREAS = ("8m", "8l", "46d", "10", "9/46v", "9/46d", "8B", "24c", "F7")
# Входов у клетки и PSP: E → E L2/3 человека 0.37 мВ (Campagnola et al. 2022, https://doi.org/10.1126/science.abj5861),
# 40 входов — как выход памяти пар (brain/lkd_memory.py K_OUT). Сверка по порогу: ответ ассоциативной коры на слово
# +20 Гц даёт 40 × 0.37 × 20 Гц × τ 20 мс ≈ 5.9 мВ среднего тока — у порога зажигания авторов (7.0 мВ от зоны 2).
K_IN, K_OUT = 40, 40
PSP_MV = 0.37
# Бдительность (Klatzmann et al. 2025, Cell Rep 44:115372, https://doi.org/10.1016/j.celrep.2025.115372; код
# github.com/ulyssek/atoum): зажжённое лобно-теменное состояние устойчиво «до конца пробы или пока не снят сигнал
# бдительности» — слабый добавочный ток всем популяциям ассоциативных зон (верхние 75% по иерархии). Здесь ток — часть
# фона авторов (при vigil = 1 всё как у авторов); vigil = 0 снимает VIG_MV [подобрано на ходу: tools/workspace_sweep.py].
VIG_TOP = 0.75
VIG_MV = 2.0
CAP_E = 64                       # мест доставки E за шаг сети (излишек — очередь, joglekar_net.py)


class JoglekarZone:
    follow_brain = False

    def __init__(self, area, dt: float, device, generator: torch.Generator, assoc_l23, pfc_l23, decay_m: torch.Tensor,
                 assoc_rest_hz: float):
        dev = torch.device(device)
        if area.E.size != N_AREA * NE or area.I.size != N_AREA * NI or area.I.start != area.E.stop:
            raise ValueError(f"Joglekar: нужно {N_AREA * NE} E и {N_AREA * NI} I подряд, в зоне {area.E.size} и {area.I.size}")
        self.substeps = round(dt / DT)
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"Joglekar: шаг мозга {dt} мс не кратен {DT} мс")
        self.area, self.device, self.dt = area, dev, dt
        # Сеть ставит своё зерно шума карты — состояние генератора мозга вернуть.
        rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else torch.get_rng_state()
        self.net = net = JoglekarNet(SEED, str(dev), 1, cap_e=CAP_E)
        if dev.type == "cuda":
            torch.cuda.set_rng_state(rng, dev)
        else:
            torch.set_rng_state(rng)
        g = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator,
                                                            device=generator.device)))
        # Вход: клетка E зон IN_AREAS ← K_IN случайных клеток L2/3 E ассоциативной коры.
        self.in_dst = torch.cat([torch.arange(AREAS.index(a) * NE, (AREAS.index(a) + 1) * NE) for a in IN_AREAS]).to(dev)
        src = assoc_l23.cpu()
        self.in_src = src[torch.randint(0, len(src), (len(self.in_dst), K_IN), generator=g)].to(dev)
        # Вход покоя вычтен из фона авторов: K_IN × PSP × частота × τ_E.
        net.mu[self.in_dst] -= K_IN * PSP_MV * assoc_rest_hz * TAU_E * 1e-3
        # Выход: клетка L2/3 E префронтальной коры ← K_OUT случайных клеток E лобных зон сети (номер внутри сети).
        out_pool = torch.cat([torch.arange(AREAS.index(a) * NE, (AREAS.index(a) + 1) * NE) for a in OUT_AREAS])
        tgt = pfc_l23.cpu()
        self.out_src = out_pool[torch.randint(0, len(out_pool), (len(tgt), K_OUT), generator=g)].reshape(-1).to(dev)
        self.out_dst = tgt[:, None].expand(len(tgt), K_OUT).reshape(-1).to(dev)
        # Вход мозга — ток (мВ), dv = вход × decay_m: скачок PSP_MV за шаг.
        self.out_w = PSP_MV / decay_m[self.out_dst].clamp(min=1e-6)
        self.drive_buf = torch.zeros(decay_m.numel(), device=dev)
        self.v = net.V[0]
        self.fired = torch.zeros(net.N, dtype=torch.bool, device=dev)
        self.learning = False
        self.in_gain = torch.ones((), device=dev)         # множители входа и выхода (тензоры: без пересборки графа)
        self.out_gain = torch.ones((), device=dev)        # — для замеров
        hier = torch.tensor(load_data()[0])
        assoc = (hier.argsort().argsort() >= round((1.0 - VIG_TOP) * N_AREA)).to(dev)   # верхние 75% иерархии
        self.vig_cells = assoc[net.area].float()                                       # все клетки этих зон, E и I
        self.vigil = torch.ones((), device=dev)
        self.vig_mv = torch.tensor(VIG_MV, device=dev)

    @property
    def dropped(self) -> torch.Tensor:
        return self.net.dropped + self.net.late

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor, brain_spikes: torch.Tensor):
        net = self.net
        jump = brain_spikes[self.in_src].float().sum(1) * (PSP_MV * self.in_gain)
        free = net.ref[0, self.in_dst] == 0
        net.V[0].index_add_(0, self.in_dst, torch.where(free, jump, 0.0))
        net.inp[0].copy_(self.vig_cells * ((self.vigil - 1.0) * self.vig_mv))
        fired = torch.zeros_like(self.fired)
        for _ in range(self.substeps):
            net._step()
            fired |= net.spk[0]
        self.fired.copy_(fired)
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, fired[self.out_src].float() * (self.out_w * self.out_gain))
        return self.v, self.fired

    def drive(self) -> torch.Tensor:
        return self.drive_buf

    def _tensors(self) -> dict:
        n = self.net
        return {"V": n.V, "ref": n.ref, "ring": n.ring, "t": n.t, "q_id": n.q_id, "q_age": n.q_age,
                "dropped": n.dropped, "late": n.late}

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self._tensors().items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in self._tensors().items():
            if k in state:
                v.copy_(state[k])


def configure(cfg) -> None:
    """Правка конфига для Mind.load_extended: рабочее пространство поверх обученного мозга. Зона вне колонок —
    размер мозга растёт на её клетки, бюджет коры прежний (прежние зоны того же размера)."""

    import copy

    from brain import anatomy

    if cfg.only_areas:
        cfg.only_areas = tuple(cfg.only_areas) + ("workspace",)
    cfg.joglekar_workspace = True
    full = copy.copy(cfg)
    full.areas, full.pathways = (), ()
    anatomy.apply(full)
    cfg.size = str(int(cfg.total_neurons) + anatomy.area_sizes(full)["workspace"])


def sources(b) -> list[tuple[str, slice]]:
    """Источники замера по 29 зонам сети (E каждой зоны) — для приборов (tools/awareness_probe.py)."""

    E = b.areas["workspace"].E
    return [(f"ws:{a}", slice(E.start + i * NE, E.start + (i + 1) * NE)) for i, a in enumerate(AREAS)]
