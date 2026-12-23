"""
Кора слов e-prop (Bellec et al. 2020, Nat Commun 11:3625, https://doi.org/10.1038/s41467-020-17236-y) зоной мозга
(cfg.eprop_cortex): рекуррентная сеть ALIF авторов (brain/eprop.py), выученная предсказывать следующее слово
(tools/eprop_words.py, docs/transfer/EPROP_TRANSFER.md). Шаг 4а — веса из учёбы по записи (cfg.eprop_weights), в мозге
не учится.

Стык со словами:
- вход — спайки клеток плиток L4 ассоциативной коры (порт слов) в том же порядке, что в записи (tools/eprop_record.py);
  шаг сети 1 мс, как у авторов и в учёбе: спайк за любой из полушагов мозга (dt 0.5 мс) — вход шага сети;
- выход — считыватель авторов (фильтрованные спайки × w_out, τ 20 мс) ток в L2/3 плитки ожидаемого слова:
  out_mv мВ на единицу выхода, только положительная часть (выходной нейрон под порогом молчит).
  УПРОЩЕНИЕ (флаг eprop_cortex): выход общий на все клетки плитки, знак веса у клетки любой (без закона Дейла);
  заменить на: проекцию клеток зоны на L2/3 синапсами (возбуждение напрямую, торможение — через PV плитки).
"""

from __future__ import annotations

import torch

from brain.eprop import Adam, EpropALIF


class EpropZone:
    def __init__(self, area, dt: float, device, word_l4, word_l23, n_slots: int, weights: str, out_mv: float):
        dev = torch.device(device)
        d = torch.load(weights, map_location=dev)
        n_in, nr = d["w_in"].shape
        n_out = d["w_out"].shape[1]
        self.in_cells = torch.cat([t.to(dev) for t in word_l4])
        if len(self.in_cells) != n_in:
            raise ValueError(f"кора e-prop: весам нужно {n_in} клеток L4 плиток, в мозге {len(self.in_cells)} — "
                             f"веса учены на другом мозге ({weights})")
        if area.E.size != nr or area.I.start != area.E.stop:
            raise ValueError(f"кора e-prop: нужно {nr} клеток E (места I зоны — после них, молчат), в зоне {area.E.size}")
        n_cells = area.E.size + area.I.size
        net = EpropALIF(n_in, nr // 2, nr // 2, n_out, 0, device=dev)
        net.w_in, net.w_rec, net.w_out, net.B = d["w_in"], d["w_rec"], d["w_out"], d["B"]
        self.net, self.area, self.device, self.dt = net, area, dev, dt
        self.w_rec = net.w_rec_eff()
        self.n = nr
        self.every = max(1, round(1.0 / dt))                                    # полушагов мозга на шаг сети
        self.n_words = len(word_l23)
        # Выход: клетка L2/3 плитки слова w ← выход w (последний выход сети — «тишина», в мозг не идёт).
        self.out_dst = torch.cat([t.to(dev) for t in word_l23])
        self.out_word = torch.cat([torch.full((len(t),), w, dtype=torch.long) for w, t in enumerate(word_l23)]).to(dev)
        self.out_mv = torch.tensor(float(out_mv), device=dev)                    # тензор: меняется без пересборки графа
        self.drive_buf = torch.zeros(n_slots, device=dev)
        self.v_state = torch.zeros(nr, device=dev)
        self.b = torch.zeros(nr, device=dev)
        self.z = torch.zeros(nr, device=dev)
        self.r = torch.zeros(nr, device=dev)
        self.fz = torch.zeros(nr, device=dev)
        self.acc = torch.zeros(n_in, device=dev)
        self.tick = torch.zeros((), dtype=torch.long, device=dev)
        self.expect = torch.zeros(n_out, device=dev)                            # для отчёта: выход сети
        self.expect_sum = torch.zeros(n_out, device=dev)                        # для отчёта: сумма выхода по шагам сети
        self.expect_n = torch.zeros((), device=dev)
        self.v = torch.full((n_cells,), -70.0, device=dev)
        self.fired = torch.zeros(n_cells, dtype=torch.bool, device=dev)
        self.learning = False
        self.follow_brain = False

    @property
    def dropped(self) -> torch.Tensor:
        return torch.zeros((), device=self.device)

    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor, brain_spikes: torch.Tensor):
        net = self.net
        self.acc.copy_(torch.maximum(self.acc, brain_spikes[self.in_cells].float()))
        self.tick += 1
        do = (self.tick % self.every) == 0
        # Шаг сети авторов (EpropALIF.run, без учёбы) — считается всегда, применяется на шаге сети (граф CUDA).
        z_prev = self.z
        b = net.rho * self.b + z_prev
        v = net.alpha * self.v_state + self.acc @ net.w_in + z_prev @ self.w_rec - z_prev * net.thr
        vs = (v - (net.thr + net.beta * b)) / net.thr
        z = ((vs > 0) & ~(self.r > 0)).float()
        r = (self.r + net.n_ref * z - 1).clamp(0, net.n_ref)
        fz = net.kappa * self.fz + (1 - net.kappa) * z
        for cur, new in ((self.b, b), (self.v_state, v), (self.z, z), (self.r, r), (self.fz, fz)):
            cur.copy_(torch.where(do, new, cur))
        self.acc.mul_((~do).float())
        self.expect.copy_(self.fz @ net.w_out)
        self.expect_sum += self.expect * do
        self.expect_n += do.float()
        self.fired[:self.n].copy_((z > 0) & do)
        # Мембрана для показа (мВ): порог сети → −50, покой → −70.
        self.v[:self.n].copy_(-70.0 + 20.0 * self.v_state / (net.thr + net.beta * self.b))
        self.drive_buf.zero_()
        self.drive_buf.index_add_(0, self.out_dst, self.out_mv * self.expect[self.out_word].clamp(min=0.0))
        return self.v, self.fired

    def learn_from(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
        """
        Шаг 4б: доучивание в мозге. x [T, n_in] — живой вход L4 за прошедший поток (шаг 1 мс), y [T] — следующее слово
        в окнах перед словами (−1 — без цели), как на стенде (tools/eprop_words.py batch). Градиент e-prop — тот же,
        что онлайн (EpropALIF.run_sum, сверено до 3e-7), но собран, когда следующее слово уже прозвучало; веса
        меняются на месте (граф шага видит новые). Сеть прогоняется с нулевого состояния, как пробы стенда.
        УПРОЩЕНИЕ (флаг eprop_cortex): метки — из мира (какое слово звучало), заменить на: ошибку из L4 услышанного.
        Возвращает потерю (кросс-энтропия по окнам с целью).
        """

        net = self.net
        if not hasattr(self, "opt") or self.opt.lr != lr:
            self.opt = Adam({"in": net.w_in, "rec": net.w_rec, "out": net.w_out}, lr=lr)
        lo, _, g = net.run_sum(x[None].to(self.device), y[None].to(self.device))
        m = y.to(self.device) >= 0
        ce = float(torch.nn.functional.cross_entropy(lo[0][m], y.to(self.device)[m]))
        self.opt.step(g)
        self.w_rec.copy_(net.w_rec_eff())
        return ce

    def drive(self) -> torch.Tensor:
        return self.drive_buf

    def advance_clock(self, steps: int) -> None:
        pass

    def state_dict(self) -> dict:
        n = self.net
        return {"w_in": n.w_in.clone(), "w_rec": n.w_rec.clone(), "w_out": n.w_out.clone(), "B": n.B.clone(),
                **{k: getattr(self, k).clone() for k in ("v_state", "b", "z", "r", "fz", "acc", "tick")}}

    def load_state_dict(self, st: dict) -> None:
        n = self.net
        for k in ("w_in", "w_rec", "w_out", "B"):
            getattr(n, k).copy_(st[k])
        self.w_rec.copy_(n.w_rec_eff())
        for k in ("v_state", "b", "z", "r", "fz", "acc", "tick"):
            getattr(self, k).copy_(st[k])
