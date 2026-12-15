"""
Стенд PRC: сеть Samarth et al. 2017 (Brain Struct Funct 222:183, https://doi.org/10.1007/s00429-016-1210-4)
на torch (GPU) — перенос кода авторов (github.com/cyneuro/Amygdala, theta_network/code_archive/
source_material/Paired; копия — ~/.brain/samarth/code). Спецификация и расхождения статьи с кодом —
docs/transfer/PRC_TRANSFER.md. Эталон — тот же код в NEURON (tools/prc_neuron_net.py).

Перенос повторяет численную схему NEURON 9 (fixed step, secondorder 0), как в сгенерированном nocmodl C:
  - шаг 0.01 мс: события с t ≤ t + dt/2 → NET_RECEIVE с точным временем события; токи при v (ионные —
    с dI/dV численно, как NEURON); неявный Эйлер по дереву отсеков (Hines); состояния при новом v и
    t + dt: линейные — точной экспонентой (cnexp), нелинейные уравнения синапса — явным Эйлером по
    порядку из Newglu.cpp; порядок механизмов — как регистрация (ahp и c берут cai до пула);
  - ток Newglu/NewgluNP считается в DERIVATIVE → подаётся на следующем шаге, явно, dI/dV = 0, и
    NEURON суммирует NONSPECIFIC_CURRENT i, iampa, inmda → 2·(iampa + inmda) (так в коде авторов);
  - TABLE в mod-файлах — те же таблицы с линейной интерполяцией (usetable 1);
  - узлы нулевой площади на концах сомы — последовательным сопротивлением (точно для неявного Эйлера);
    порог RS — v(1) сомы, т. е. напряжение этого узла;
  - кабель коры (NC.hoc: пассивный, 10 мм, 201 сегмент) линеен и стационарен → ответ на импульс
    IClamp считается один раз, «спайки» сегментов (переход 0 мВ) — по наложению ответов.
Сеть — сохранённые матрицы авторов (netsheet, connsheet, affconns), одно зерно.

Запуск (протокол parnetX2.hoc целиком или до tstop):
    .venv/bin/python tools/prc_bench.py tstop=1100 out=runs/prc_bench_1100.npz
Модель сети — brain/prc_samarth.py (общая с мозгом); здесь — кабель, протокол, запись.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.prc_samarth import DT, F64, LENGTH, NCELL, NSEG, PRCNet, area, rh  # noqa: E402

CODE = os.path.expanduser("~/.brain/samarth/code")

# ---------------------------------------------------------------- кабель коры
def cable_unit_response(dev, n_steps=3000):
    """Ответ кабеля NC.hoc на IClamp 20 нА × 0.3 мс в каждом сегменте: [сегмент стимула] → шаг перехода 0 мВ
    у каждого сегмента (−1 — нет). Кабель: L 10 мм, Ø 3, nseg 201, cm 0.25, Ra 150, g 4e-4, e −80; покой −80."""
    L, d = LENGTH * 1000 / NSEG, 3.0
    A = area(L, d)
    C = 0.25 * A * 1e3 / DT           # нФ/мс = мкСм
    gl = 4e-4 * A * 1e6               # мкСм
    ga = 1.0 / (2 * rh(L, d))         # мкСм между соседними узлами
    n = NSEG
    M = np.zeros((n, n))
    for i in range(n):
        M[i, i] = C + gl + ga * ((i > 0) + (i < n - 1))
        if i > 0:
            M[i, i - 1] = -ga
        if i < n - 1:
            M[i, i + 1] = -ga
    Minv = torch.tensor(np.linalg.inv(M), dtype=F64, device=dev)
    # отклонение от покоя u = v + 80: (C/dt + gl + A) u_new = C/dt·u + I_inj; стимул в сегменте s
    I = torch.zeros(n, n, dtype=F64, device=dev)
    u = torch.zeros(n, n, dtype=F64, device=dev)   # [стимул, сегмент]
    cross = torch.full((n, n), -1, dtype=torch.long, device=dev)
    above = torch.zeros(n, n, dtype=torch.bool, device=dev)
    for k in range(n_steps):
        tmid = k * DT + DT / 2
        amp = 20.0 if tmid < 0.3 else 0.0     # IClamp: del ≤ t < del + dur на середине шага
        I.zero_()
        I.diagonal().fill_(amp)
        u = (C * u + I) @ Minv.T
        ab = (u - 80.0) > 0.0
        new = ab & ~above & (cross < 0)
        cross[new] = k
        above = ab
        if k > 100 and not bool(ab.any()):
            break
    return cross   # [стимул, сегмент]: шаг k, на конце которого v > 0 (спайк в t = (k+1)·dt от начала стимула)


def protocol(tstop):
    """parnetX2.hoc: тест 1,3,5,7,9,2,4,6,8 мм (1…25 с), TFS 2 и 8 мм с 30 с, тест 81…105 с.
    Возврат: список (время начала импульса, мм)."""
    ev = []
    for t0, xs in ((1000, (1, 3, 5, 7, 9, 2, 4, 6, 8)), (81000, (1, 3, 5, 7, 9, 2, 4, 6, 8))):
        for i, xm in enumerate(xs):
            ev.append((t0 + 3000 * i, xm))
    # train(x, 20, 30000, 30, 1000/1500, 8, 8): 30 серий с периодом 1500 мс, в серии 8 импульсов по 125 мс
    for xm in (2, 8):
        for s in range(30):
            t_s = 30000 + s * 1500.0
            for p in range(8):
                ev.append((t_s + p * 125.0, xm))
    return sorted(e for e in ev if e[0] < tstop)


def seg_of(xm):
    """IClamp($1/LENGTH) на кабеле nseg 201 — узел сегмента int(x·nseg)."""
    return min(int(xm / LENGTH * NSEG), NSEG - 1)


# ---------------------------------------------------------------- стенд: сеть + кабель + протокол
class PRC(PRCNet):
    STEPS_PER_GRAPH = 500

    def __init__(self, dev="cuda", compile_=True, dtype=F64, background=False, bg_rs_hz=None, net=None):
        super().__init__(dev, dtype, net=net, background=background, bg_rs_hz=bg_rs_hz)
        self.stim = True
        self.cable = cable_unit_response(dev)
        self.in_buf = torch.zeros(self.STEPS_PER_GRAPH, NSEG, dtype=torch.bool, device=dev)
        self.rec_buf = torch.zeros(self.STEPS_PER_GRAPH, NCELL, dtype=torch.bool, device=dev)
        self.vrec_ids = None
        self.fused = None
        self.compile_ = compile_ and dev == "cuda"
        self.graph = None
        self.use_graph = True
        self.nancheck = False

    def _step(self):
        kb = torch.remainder(self.k, self.STEPS_PER_GRAPH)
        spk = self.substep(self.in_buf.index_select(0, kb.view(1))[0])
        self.rec_buf.index_copy_(0, kb.view(1), spk.view(1, -1))
        if self.vrec_ids is not None:
            self.vrec_buf.index_copy_(0, kb.view(1),
                                      torch.cat([self.v_r[:, 0], self.v_i[:, 0]])[self.vrec_ids].view(1, -1))

    def _ensure(self):
        pass

    def set_vrec(self, gids):
        """Запись v сомы (0.5) — как в эталоне NEURON."""
        self._ensure()
        idx = [self.loc[g] if self.net["types"][g] == 1 else self.nR + self.loc[g] for g in gids]
        self.vrec_ids = torch.tensor(idx, dtype=torch.long, device=self.dev)
        self.vrec_buf = torch.zeros(self.STEPS_PER_GRAPH, len(gids), dtype=self.ft, device=self.dev)

    def run(self, tstop, log=True, shift=0.0):
        self._ensure()
        n_steps = int(round(tstop / DT))
        # вход коры: шаги переходов
        pulses = [(t0 - shift, xm) for t0, xm in protocol(tstop + shift)] if self.stim else []  # shift — для отладки
        on = {}
        for t0, xm in pulses:
            k0 = int(round(t0 / DT))
            on.setdefault(k0, []).append(seg_of(xm))
        inp = {}   # шаг → набор сегментов
        cab = self.cable.cpu().numpy()
        for k0, segs in on.items():
            for s in segs:
                for seg in np.where(cab[s] >= 0)[0]:
                    inp.setdefault(k0 + int(cab[s, seg]), set()).add(int(seg))
        spikes_t, spikes_id, vtr = [], [], []
        P = self.STEPS_PER_GRAPH
        t_wall = time.time()
        for c0 in range(0, n_steps, P):
            buf = np.zeros((P, NSEG), dtype=bool)
            for kk in range(c0, min(c0 + P, n_steps)):
                for seg in inp.get(kk, ()):
                    buf[kk - c0, seg] = True
            self.in_buf.copy_(torch.tensor(buf, device=self.dev))
            n = min(P, n_steps - c0)
            snap = self._snapshot() if self.nancheck else None
            if self.dev == "cuda" and n == P and self.use_graph:
                self._replay()
            else:
                for _ in range(n):
                    self._step()
            if self.nancheck and not self._finite():
                self._find_bad(snap, c0, n)
                raise RuntimeError(f"нефинитное состояние в куске с {c0 * DT:.2f} мс")
            rb = self.rec_buf[:n].nonzero().cpu().numpy()
            spikes_t.append((c0 + rb[:, 0] + 1) * DT)
            spikes_id.append(rb[:, 1])
            for kk, segs in sorted(inp.items()):
                if c0 <= kk < c0 + n:
                    for seg in sorted(segs):
                        spikes_t.append(np.array([(kk + 1) * DT]))
                        spikes_id.append(np.array([NCELL + seg]))
            if self.vrec_ids is not None:
                vtr.append(self.vrec_buf[:n].cpu().numpy())
            self.rec_buf.zero_()
            if log and (c0 // P) % 20 == 0:
                el = time.time() - t_wall
                print(f"  t {c0 * DT:8.0f} мс, {el:6.1f} с", flush=True)
        wall = time.time() - t_wall
        st, si = np.concatenate(spikes_t), np.concatenate(spikes_id)
        o = np.lexsort((si, st))
        return st[o], si[o], (np.concatenate(vtr) if vtr else None), wall

    def _replay(self):
        if self.fused is None:
            self.fused = torch.compile(self._step, fullgraph=True, dynamic=False) if self.compile_ else self._step
        if self.graph is None:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            # прогрев: копия состояния, чтобы шаги прогрева не шли в счёт
            snap = self._snapshot()
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.fused()
            torch.cuda.current_stream().wait_stream(side)
            self._restore(snap)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                for _ in range(self.STEPS_PER_GRAPH):
                    self.fused()
            self._restore(snap)
            self.rec_buf.zero_()
        self.graph.replay()

    def _finite(self):
        return all(bool(torch.isfinite(getattr(self, n)).all()) for n in self.STATE
                   if getattr(self, n).is_floating_point())

    def _find_bad(self, snap, c0, n):
        """Отладка (nancheck=1): откат к началу куска, шаги по одному до первой нефинитной величины."""
        torch.save({"snap": {k: v.cpu() for k, v in snap.items()}, "c0": c0}, "runs/prc_nan_snap.pt")
        self._restore(snap)
        self.rec_buf.zero_()
        prev = self._snapshot()
        for j in range(n):
            self._step()
            bad = [nm for nm in self.STATE if getattr(self, nm).is_floating_point()
                   and not bool(torch.isfinite(getattr(self, nm)).all())]
            big = (self.v_r.abs() > 150).any() or (self.v_i.abs() > 150).any()
            if bad or big:
                print(f"шаг {c0 + j} (t {(c0 + j) * DT:.2f} мс): нефинитны {bad}, |v|>150: {bool(big)}")
                for nm in (bad or ["v_r", "v_i"]):
                    x = getattr(self, nm)
                    m = ~torch.isfinite(x) | (x.abs() > 150 if nm in ("v_r", "v_i") else torch.zeros_like(x, dtype=torch.bool))
                    idx = m.nonzero()[:8].cpu().numpy()
                    print(f"  {nm} {tuple(x.shape)}: плохих {int(m.sum())}, первые индексы {idx.tolist()}")
                    for ii in idx[:4]:
                        t = tuple(int(q) for q in ii)
                        print(f"    {t}: было {float(prev[nm][t]):.6g}, стало {float(x[t]):.6g}")
                # все величины этих клеток за шаг до поломки
                cells = {int(ii[0]) for nm in (bad or ["v_r"]) for ii in
                         (~torch.isfinite(getattr(self, nm))).nonzero()[:4].cpu().numpy()}
                for nm in self.STATE:
                    x = prev[nm]
                    if x.is_floating_point() and x.dim() >= 1 and x.shape[0] == self.v_r.shape[0]:
                        for c in sorted(cells)[:2]:
                            print(f"    до: {nm}[{c}] = {x[c].cpu().numpy().ravel()[:6]}")
                return
            prev = self._snapshot()
        print("в пошаговом повторе поломки нет (разница графа и пошагового счёта)")

    def _state_names(self):
        return list(self.STATE) + ["ring", "hist", "k"]

    def _snapshot(self):
        return {n: getattr(self, n).clone() for n in self._state_names()}

    def _restore(self, snap):
        for n, v in snap.items():
            cur = getattr(self, n)
            if cur.shape == v.shape:
                cur.copy_(v)
            setattr(self, n, cur)


def main():
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    tstop = float(args.get("tstop", 1100))
    out = args.get("out", f"runs/prc_bench_{int(tstop)}.npz")
    dev = args.get("device", "cuda")
    dtype = torch.float32 if args.get("fp32", "0") == "1" else F64
    # far=0 — без дальних RS → RS (|dx| > 1 мм), x2=0 — ток Newglu ×1 (диагностика синхронии)
    net = None
    if args.get("far", "1") == "0":
        from brain.prc_samarth import load_net
        net = load_net()
        T, x = net["types"], net["x"]
        rs = T == 1
        far = rs[:, None] & rs[None, :] & (np.abs(x[:, None] - x[None, :]) > 1.0)
        net["W"] = np.where(far, 0.0, net["W"])
    # bg=1 — фон авторов «in vivo» (PRCNet background, опыты рис. 5); stim=0 — без протокола (покой)
    m = PRC(dev=dev, compile_=args.get("compile", "1") == "1", dtype=dtype, background=args.get("bg", "0") == "1",
            bg_rs_hz=float(args["bg_rs_hz"]) if "bg_rs_hz" in args else None, net=net)
    if args.get("x2", "1") == "0":
        m.glu_sum = 1.0
    m.stim = args.get("stim", "1") == "1"
    m.plastic = args.get("plastic", "1") == "1"   # plastic=0 — без правила весов (диагностика)
    m.use_graph = args.get("graph", "1") == "1"
    m.nancheck = args.get("nancheck", "0") == "1"
    st, si, vtr, wall = m.run(tstop, shift=float(args.get("shift", 0)))
    T = m.net["types"]
    print(f"tstop {tstop} мс за {wall:.1f} с ({wall / tstop * 1000:.2f} с на 1 с модели)")
    cells = si < NCELL
    for name, tp in (("RS", 1), ("PV", 3), ("SOM", 4)):
        mm = cells & (T[np.minimum(si, NCELL - 1)] == tp)
        print(f"{name}: {mm.sum()} спайков, {len(np.unique(si[mm]))} клеток, "
              f"{mm.sum() / (T == tp).sum() / tstop * 1000:.2f} Гц")
    print(f"кора: {(~cells).sum()} спайков, сегментов {len(np.unique(si[~cells]))}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, spk_t=st, spk_id=si, types=T, wall=wall)
    print("сохранено", out)


if __name__ == "__main__":
    main()
