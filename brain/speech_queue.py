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
    HIP_THR_HZ = 1.0                 # образ CA3: покой 0.42, вспомненное 2–3 Гц (config bg_hippo)
    HIP_SCALE_HZ = 4.0
    WIN = 3.0                        # победитель: c > 3 стирает план (10 [c − 3]₊², update_IFS.m)
    OUT_HZ = 40.0                    # частота выбранного — как у услышанного слова в плитке
    SUPP_TAU_MS = 300.0              # след «сказано» — дольше гашения выбора до нуля (стенд runs/tmp/godiva_ifs.py)
    SUB = 4                          # подшаги Эйлера на шаг мозга (шаг 0.5 мс = 0.0033 единицы; стенд — 0.001)
    MOUTH_TAU_MS, ON_HZ, FULL_HZ = 500.0, 10.0, 15.0    # как brain/body.Mouth

    def __init__(self, n_ch: int, motor_tiles: list[torch.Tensor], dt_ms: float, rest_hz: float, device):
        self.dt_ms, self.rest_hz = dt_ms, rest_hz
        z = lambda: torch.zeros(n_ch, dtype=torch.float64, device=device)
        self.p, self.c, self.s, self.motor = z(), z(), z(), z()
        self.motor_cells = torch.cat([t.to(device) for t in motor_tiles])
        sizes = torch.tensor([len(t) for t in motor_tiles])
        self.motor_of = torch.repeat_interleave(torch.arange(n_ch), sizes).to(device)
        self.motor_size = sizes.to(device, torch.float64)
        self.k = dt_ms / self.UNIT_MS
        self.motor_keep = math.exp(-dt_ms / self.MOUTH_TAU_MS)
        self.s_keep = math.exp(-dt_ms / self.SUPP_TAU_MS)

    def state_dict(self) -> dict:
        return {k: getattr(self, k).clone() for k in ("p", "c", "s", "motor")}

    def load_state_dict(self, st: dict) -> None:
        for k, v in st.items():
            getattr(self, k).copy_(v)

    def step(self, tile_hz: torch.Tensor, hip_hz: torch.Tensor | None, spikes: torch.Tensor) -> torch.Tensor:
        """Шаг мозга: частоты плиток (× масштаб канала) и образа CA3, Гц; спайки мозга прошлого шага.
        Возвращает частоту входа каналов BG, Гц."""

        u = ((tile_hz - self.rest_hz - self.IN_THR_HZ).clamp(min=0.0) / self.IN_SCALE_HZ)
        if hip_hz is not None:
            u = u + (hip_hz - self.HIP_THR_HZ).clamp(min=0.0) / self.HIP_SCALE_HZ
        m = torch.zeros_like(self.motor).index_add_(0, self.motor_of, spikes.index_select(0, self.motor_cells)
                                                     .to(torch.float64)) / self.motor_size / (self.dt_ms * 1e-3)
        self.motor.mul_(self.motor_keep).add_(m * (1.0 - self.motor_keep))
        loud = ((self.motor - self.ON_HZ) / (self.FULL_HZ - self.ON_HZ)).clamp(0.0, 1.0)
        self.s.mul_(self.s_keep).add_(loud * (1.0 - self.s_keep))
        s_now = torch.maximum(self.s, loud)

        p, c, B = self.p, self.c, self.B
        k = self.k / self.SUB
        for _ in range(self.SUB):
            fp = (p - 0.01).clamp(min=0.0)
            fc = c.clamp(min=0.0) ** 2
            dp = -self.A_P * p + (B - p) * (fp + 0.4 * u) - p * (fp.sum() - fp + 10.0 * (c - 3.0).clamp(min=0.0) ** 2)
            dc = -self.A_C * c + (B - c) * ((p - 0.51).clamp(min=0.0) + fc) - c * (fc.sum() - fc + 15.0 * s_now)
            p.add_(k * dp).clamp_(0.0, B)
            c.add_(k * dc).clamp_(0.0, B)
        # Наружу — только победитель (c > 3, где он уже стирает своё место в плане): у авторов выбор порогово
        # входит в SSM (update_SSM.m: [c − 0.5]₊², триггер — SSMo > 4). Выход от любого c открывал канал при c 1.4, рот
        # гасил выбор раньше, чем тот стирал план, — слово звучало без конца (runs/order_trace_q_s1.log).
        return self.rest_hz + self.OUT_HZ * (c - self.WIN).clamp(min=0.0) / (B - self.WIN)


def attach(brain) -> None:
    """Включить очередь у собранного (загруженного) мозга: клеток не прибавляет, шаг пересобирается."""

    from brain.lkd_memory import word_tiles

    brain.cfg.speech_queue = True
    brain.circuits["bg_pfc"].enable_queue(word_tiles(brain, "L23", area="motor"))
    brain.recompile()
