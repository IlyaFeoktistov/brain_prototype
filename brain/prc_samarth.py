"""
Периринальная кора (поле 36) по Samarth, Ball, Unal, Paré & Nair 2017 (Brain Struct Funct 222:183,
https://doi.org/10.1007/s00429-016-1210-4; КРЫСА) — перенос кода авторов на torch: github.com/cyneuro/Amygdala,
theta_network/code_archive/source_material/Paired (коммит cbe1a0e). Спецификация, расхождения статьи и кода —
docs/transfer/PRC_TRANSFER.md. Сеть — сохранённые матрицы авторов (data/anatomy/cortex/prc_samarth: netsheet, connsheet,
affconns), одно зерно: 400 RS (7 отсеков), 60 PV, 60 SOM (по 3 отсека), 201 входное волокно коры.

Численная схема — как NEURON 9 (fixed step 0.01 мс, secondorder 0), как в сгенерированном nocmodl C:
  - события с t ≤ t + dt/2 → NET_RECEIVE с точным временем; токи при v (ионные — с dI/dV численно);
    неявный Эйлер по дереву отсеков (Hines); состояния при новом v: линейные — точной экспонентой (cnexp),
    нелинейные уравнения синапса — явным Эйлером по порядку из Newglu.cpp;
  - ток Newglu/NewgluNP считается в DERIVATIVE → подаётся на следующем шаге, явно, и NEURON суммирует
    NONSPECIFIC_CURRENT i, iampa, inmda → 2·(iampa + inmda) (так в коде авторов);
  - TABLE в mod-файлах — те же таблицы с линейной интерполяцией (usetable 1);
  - узлы нулевой площади на концах сомы — последовательным сопротивлением; порог RS — v(1) сомы.
Сверка (tools/prc_bench.py против tools/prc_neuron_net.py, 1.1 с): те же 99 клеток, спайки ±0.05 мс (float64),
±0.12 мс (float32).

PRCNet.substep(вход [201] bool) → спайки клеток [520] bool — один шаг 0.01 мс. Вход — «спайки» волокон коры
(у авторов — сегменты кабеля NC.hoc, у мозга — клетки коры), доставка по affconns с задержками авторов.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data" / "anatomy" / "cortex" / "prc_samarth"
DT = 0.01            # мс, parnetX2.hoc
CELSIUS = 30.0       # parnetX2.hoc
V_INIT = -75.0       # parnetX2.hoc
RA = 150.0           # Ом·см, все клетки
NCELL = 520
NSEG = 201           # волокон коры (кабель NC.hoc: nseg 201)
LENGTH = 10.0        # мм, поле
F64 = torch.float64
# ---------------------------------------------------------------- таблицы NEURON (TABLE ... FROM lo TO hi WITH n)
class Tab:
    def __init__(self, fn, lo, hi, n, dev, ft):
        # как nocmodl: _dx = (hi − lo)/n, x накапливается _x += _dx (не lo + i·dx — особые точки
        # формул, например vm = −18 у alphafun в c.mod, иначе попадают в узел точно → деление на 0)
        dx = (hi - lo) / n
        xs, xv = [], float(lo)
        for _ in range(n + 1):
            xs.append(xv)
            xv += dx
        with np.errstate(all="ignore"):
            self.t = torch.tensor(fn(np.array(xs, dtype=np.float64)), dtype=ft, device=dev)
        self.lo, self.mfac, self.n = lo, 1.0 / dx, n

    def __call__(self, x):
        xi = (x - self.lo) * self.mfac
        xi = xi.clamp(0.0, float(self.n))
        i = xi.floor().clamp(max=self.n - 1)
        th = xi - i
        i = i.long()
        return self.t[i] + th * (self.t[i + 1] - self.t[i])


def rh(L, d):
    """Сопротивление половины сегмента длиной L (мкм), Ø d (мкм), МОм."""
    return RA * (L / 2 * 1e-4) / (math.pi * (d * 1e-4 / 2) ** 2) / 1e6


def area(L, d):
    return math.pi * d * L * 1e-8  # см²


def nernst_ca(cai, cao):
    R, F = 8.31446261815324, 96485.33212331001  # NEURON 9
    return 1000.0 * R * (CELSIUS + 273.15) / (2 * F) * math.log(cao / cai)


# ---------------------------------------------------------------- загрузка сети авторов
def load_net(path=DATA):
    path = Path(path)
    ns = np.loadtxt(path / "netsheet")
    types = ns[:NCELL].astype(int)
    x = ns[NCELL:2 * NCELL]
    c = np.loadtxt(path / "connsheet")
    W, D = c[:NCELL], c[NCELL:]
    a = np.loadtxt(path / "affconns")
    n = len(a) // 5
    affloc, affid, afftarg, affwt, affdel = a.reshape(5, n)
    # parnetX2.hoc connaffs: srcid = NCELL + (affloc − L/NSEG/2)/(L/NSEG), целая часть
    srcid = NCELL + (affloc - LENGTH / NSEG / 2) / (LENGTH / NSEG)
    srcid = srcid - np.fmod(srcid, 1)
    return dict(types=types, x=x, W=W, D=D, aff_src=srcid.astype(int), aff_tgt=afftarg.astype(int),
                aff_w=affwt, aff_d=affdel, aff_loc=affloc)

# ---------------------------------------------------------------- сеть
class PRCNet:
    """Сеть авторов: состояние на устройстве dev, тип чисел dtype (float64 — точно; float32 — ускорение)."""

    def __init__(self, dev="cuda", dtype=F64, net=None, axons=1, background=False, bg_rs_hz=None):
        # axons — аксонов в одном волокне авторов: волокно = сегмент кабеля стимуляции, его спайк — залп пучка
        # аксонов. axons > 1 — у каждого аксона своя копия синапса волокна с весом и шагами пластичности /axons
        # (Ca синапса от веса не зависит — Jnmda от g_n): при залпе всех аксонов сумма копий — прежний синапс.
        # Вход [NSEG·axons], аксон a волокна s — номер s·axons + a. 1 — сеть авторов как есть.
        # background — фон авторов «in vivo» (опыты рис. 5 статьи: «random uncorrelated synaptic inputs … so that
        # they would fire at an average of ~0.6 Hz, as seen in vivo (Collins et al. 1999)»): в коде Paired
        # закомментирован в template_PRC*.hoc — у каждой клетки NetStim (noise 0.5) → Exp2Syn(0.5) на соме,
        # τ 4/10 мс, E 0 мВ; RS 0.25 Гц, вес 0.006 мкСм; PV 0.75 Гц, 0.008; SOM 0.5 Гц, 0.008 (BG_*).
        self.dev, self.ft = dev, dtype
        self.background = bool(background)
        # bg_rs_hz — частота событий фона RS вместо 0.25 Гц шаблона (вес тот же): числа шаблона дают RS 0 Гц (NEURON,
        # tools/prc_neuron_bg.py), статья — ~0.6 Гц; авторы подстраивали фон частотой (SOM: «1000/0.5 //1000/0.75»)
        if bg_rs_hz is not None:
            self.BG = dict(PRCNet.BG, RS=(float(bg_rs_hz), PRCNet.BG["RS"][1]))
        self.axons = int(axons)
        self.n_in = NSEG * self.axons
        net = load_net() if net is None else net
        self.net = net
        T = net["types"]
        self.rs = np.where(T == 1)[0]
        self.pv = np.where(T == 3)[0]
        self.som = np.where(T == 4)[0]
        nR, nP, nS = len(self.rs), len(self.pv), len(self.som)
        self.nR, self.nI = nR, nP + nS
        # локальные номера: RS — свой ряд; PV и SOM — общий ряд интернейронов (PV первыми)
        loc = np.zeros(NCELL, dtype=int)
        loc[self.rs] = np.arange(nR)
        loc[self.pv] = np.arange(nP)
        loc[self.som] = nP + np.arange(nS)
        self.loc = loc
        t = lambda a: torch.tensor(a, dtype=self.ft, device=dev)
        ti = lambda a: torch.tensor(a, dtype=torch.long, device=dev)

        # --- RS: 0 сома, 1 ствол, 2 Apicaldend1, 3–5 Apicaldend2 (nseg 3), 6 базальный
        geo = [(20, 10), (400, 5), (300, 3.5), (100, 3.5), (100, 3.5), (100, 3.5), (400, 5)]
        self.r_par = [-1, 0, 1, 1, 3, 4, 0]
        gax = [0.0,
               1 / (rh(20, 10) + rh(400, 5)),   # ствол(0) — сома(1): узел нулевой площади
               1 / rh(300, 3.5),                # ветвь 1 (0) — ствол(0.5) = узел ствола
               1 / rh(100, 3.5),                # ветвь 2, сегм. 1 — ствол(0.5)
               1 / (2 * rh(100, 3.5)), 1 / (2 * rh(100, 3.5)),
               1 / (rh(400, 5) + rh(20, 10))]   # базальный(1) — сома(0)
        self.r_gax = gax
        self.r_A = t([area(L, d) for L, d in geo])
        self.r_C = 0.9 * self.r_A * 1e3                       # нФ
        self.r_v1w = (1 / rh(20, 10), 1 / rh(400, 5))         # v(1) сомы = взвеш. среднее
        dens = lambda soma, dend, basal=None: t([soma] + [dend] * 5 + [dend if basal is None else basal])
        self.r_gleak, self.r_eleak = dens(1.585e-5, 1.585e-5), -78.0
        self.r_gna = dens(0.8, 0.028)
        self.r_gkd = dens(1e-4, 0.00129, 0.00131)
        self.r_gcal = dens(0.029, 0.0005)
        self.g_ahp, self.g_c, self.g_h2, self.g_a = 0.00028, 0.0108, 1.1e-5, 0.0001
        # --- PV, SOM: 0 сома, 1 dend1 (soma(1)), 2 dend2 (soma(0))
        self.i_par = [-1, 0, 0]
        self.i_gax = [0.0, 1 / (rh(10, 10) + rh(150, 5)), 1 / (rh(10, 10) + rh(150, 5))]
        self.i_A = t([area(10, 10), area(150, 5), area(150, 5)])
        isPV = np.arange(self.nI) < nP
        cm = np.where(isPV, 1.2, 1.6)
        self.i_C = t(cm)[:, None] * self.i_A[None, :] * 1e3
        self.i_gleak = t(np.where(isPV, 5.7e-5, 5e-5))[:, None].expand(-1, 3).contiguous()
        self.i_eleak = t(np.where(isPV, -82.6, -67.0))[:, None].expand(-1, 3).contiguous()
        self.i_gna = t(np.stack([np.where(isPV, 0.1, 0.005), np.where(isPV, 0.05, 0.0042),
                                 np.where(isPV, 0.05, 0.0042)], 1))
        self.i_gkdr = torch.full((self.nI, 3), 0.002, dtype=self.ft, device=dev)
        self.ENA, self.EK, self.EH = 55.0, -90.0, -20.0
        self.rs_t = torch.tensor(self.rs, dtype=torch.long, device=dev)
        self.int_t = torch.tensor(np.concatenate([self.pv, self.som]), dtype=torch.long, device=dev)
        self._tables()
        self._synapses(net)
        self._state()
        if self.background:
            self._background()
        self.plastic = True                     # правило весов Ca NMDA/mGluR (S.3); у авторов — всегда
        # NEURON у авторов суммирует NONSPECIFIC_CURRENT i, iampa, inmda (i = iampa + inmda) → ток Newglu ×2 (так в коде
        # авторов, PRC_TRANSFER); 1.0 — только диагностика (стенд x2=0)
        self.glu_sum = 2.0
        self.i_ext_r = self.i_ext_i = None      # ток в сому извне, нА (None — нет)

    # ------------------------------------------------------------ таблицы механизмов
    def _tables(self):
        dev, ft = self.dev, self.ft
        e = np.exp
        sh1 = sh2 = 15.0
        self.kd_a = Tab(lambda v: -0.17 * 0.036 * (v - 13 + sh1) / (e((v - 13 + sh1) / -20) - 1), -150, 150, 500, dev, ft)
        self.kd_b = Tab(lambda v: 0.17 * 0.0108 * (v - 23 + sh2) / (e((v - 23 + sh2) / 12) - 1), -150, 150, 500, dev, ft)
        self.a_minf = Tab(lambda v: 1 / (1 + e((v + 46.9) / -14.1)), -150, 150, 500, dev, ft)
        self.a_taum = Tab(lambda v: 0 + 0.3 + 0.2 * e(-v / 27), -150, 150, 500, dev, ft)
        self.a_hinf = Tab(lambda v: 1 / (1 + e((v + 79.1) / 9.3)), -150, 150, 500, dev, ft)
        self.a_tauh = Tab(lambda v: 14 + e(v / 30), -150, 150, 500, dev, ft)
        self.c_logca = Tab(lambda c: 40 * np.log10(1000 * c), 0.00005, 0.01, 1000, dev, ft)
        self.c_alpha = Tab(lambda vm: (-0.00642 * vm - 0.1152) / (e((vm + 18) / -12) - 1), -150, 150, 500, dev, ft)
        self.c_beta = Tab(lambda vm: 1.7 * e((vm + 152) / -30), -150, 150, 500, dev, ft)
        self.cal_h2 = Tab(lambda c: 0.001 / (0.001 + c), 0, 0.01, 1000, dev, ft)
        self.cal_alp = Tab(lambda v: 15.69 * (-1.0 * v + 81.5) / (e((-1.0 * v + 81.5) / 10.0) - 1.0), -150, 150, 500, dev, ft)
        self.cal_bet = Tab(lambda v: 0.29 * e(-v / 10.86), -150, 150, 500, dev, ft)
        self.cal_alpmt = Tab(lambda v: e(0.0378 * 2 * (v - (-25))), -150, 150, 500, dev, ft)
        self.cal_betmt = Tab(lambda v: e(0.0378 * 2 * 0.1 * (v - (-25))), -150, 150, 500, dev, ft)
        self.h_minf = Tab(lambda v: 1 / (1 + e((v + 74.2) / 9.78)) ** 1.36, -150, 150, 500, dev, ft)
        self.h_taum = Tab(lambda v: 0.51 / (e((v - 1.7) / 10) + e((v + 340) / -52)), -150, 150, 500, dev, ft)
        self.h_minfs = Tab(lambda v: 1 / (1 + e((v + 72.83) / 15.9)) ** 58.5, -150, 150, 500, dev, ft)
        self.h_taums = Tab(lambda v: 5.6 / (e((v - 17) / 14) + e((v + 260) / -43)), -150, 150, 500, dev, ft)

    # ------------------------------------------------------------ кинетика (функции v)
    def kd_rates(self, v):
        a, b = self.kd_a(v), self.kd_b(v)
        return a / (a + b), 1 / (a + b)

    @staticmethod
    def na_rates(v):
        va, vb = v + 25, v - 2
        # na.mod: защита особых точек у авторов закомментирована (:if (fabs(va)<1e-04)); в float64 точного попадания
        # нет, в float32 v = −25 или +2 мВ ровно бывает → 0/0 = NaN (в мозге и в стенде 110 с) → предел формулы
        # x/(eˣᐟᵏ − 1) → k там, где знаменатель ровно 0 (в float64 не срабатывает — счёт тот же).
        da, db = torch.exp(-va / 9.3) - 1, torch.exp(vb / 6) - 1
        ma = torch.where(da == 0, torch.full_like(va, 0.2816 * 9.3), -0.2816 * va / da)
        mb = torch.where(db == 0, torch.full_like(vb, 0.2464 * 6.0), 0.2464 * vb / db)
        ha = 0.098 * torch.exp(-(v + 40.1) / 20)
        hb = 1.4 / (torch.exp(-(v + 10.1) / 10) + 1)
        return ma / (ma + mb), 1 / (ma + mb), ha / (ha + hb), 1 / (ha + hb)

    @staticmethod
    def nai_rates(v):
        ma, mb = 2.1 * torch.exp((v + 18.5) / 11.75), 2.1 * torch.exp(-(v + 18.5) / 27)
        ha, hb = 0.045 * torch.exp(-(v + 29) / 33), 0.045 * torch.exp((v + 29) / 12.2)
        return ma / (ma + mb), 1 / (ma + mb), ha / (ha + hb), 1 / (ha + hb)

    @staticmethod
    def kdri_rates(v):
        a, b = 0.15 * torch.exp((v + 19) / 10.67), 0.15 * torch.exp(-(v + 19) / 42.68)
        return a / (a + b), 1 / (a + b)

    def c_rates(self, v, cai):
        vm = v + self.c_logca(cai)
        va = (vm + 18).abs()
        vm = torch.where(va < 0.05, vm + 0.1, vm)
        a, b = self.c_alpha(vm), self.c_beta(vm)
        tau = 1 / (a + b)
        return a / (a + b), torch.where(tau > 1.1, tau, torch.full_like(tau, 1.1))

    @staticmethod
    def ahp_rates(cai):
        a = 1.3e13 * cai ** 4
        return a / (a + 0.005), 1 / (a + 0.005)

    def cal_rates(self, v):
        qt = 5.0 ** ((CELSIUS - 25) / 10)
        a = self.cal_alp(v)
        b = 1 / (a + self.cal_bet(v))
        tau = self.cal_betmt(v) / (qt * 0.1 * (1 + self.cal_alpmt(v)))
        return a * b, torch.clamp(tau, min=0.2 / qt)

    def cal_i(self, v, m, cai):
        """ical (мА/см²) на единицу g: m²·h2(cai)·ghk(v)."""
        KTF = (25.0 / 293.15) * (CELSIUS + 273.15)
        f = KTF / 2
        nu = v / f
        ef = torch.where(nu.abs() < 1e-4, 1 - nu / 2, nu / (torch.exp(nu) - 1))
        ghk = -f * (1.0 - (cai / 2.0) * torch.exp(nu)) * ef
        return m * m * self.cal_h2(cai) * ghk

    # ------------------------------------------------------------ синапсы
    def _synapses(self, net):
        dev = self.dev
        T, W, D = net["types"], net["W"], net["D"]
        rows = []   # (группа, post gid, pre gid (≥ NCELL — сегмент коры), узел-код, initW, delay, L1, L2, L3)
        # connectcells: цель i, источник j по возрастанию
        for i in range(NCELL):
            for j in range(NCELL):
                w = W[i, j]
                if w == 0:
                    continue
                ti, tj = T[i], T[j]
                if ti == 3 and tj == 1:
                    rows.append(("NP", i, j, 1, w, D[i, j], 0, 0, 0))
                elif ti == 1 and tj == 1:
                    rows.append(("G", i, j, 5, w, D[i, j], 9.0, 0.005, 0.25))
                elif tj == 3 and ti == 1:
                    rows.append(("GA", i, j, 0, w, D[i, j], 0, 0, 0))
                elif tj == 4 and ti == 1:
                    rows.append(("SR", i, j, 4, w, D[i, j], 0, 0, 0))   # Apicaldend2(0.5) — средний сегмент
                elif tj == 1 and ti == 4:
                    rows.append(("NP", i, j, 1, w, D[i, j], 0, 0, 0))
                elif tj == 4 and ti == 3:
                    rows.append(("GA", i, j, 0, w, D[i, j], 0, 0, 0))
        A = self.axons
        for src, tg, w, d in zip(net["aff_src"], net["aff_tgt"], net["aff_w"], net["aff_d"]):
            for a in range(A):
                pre = NCELL + (src - NCELL) * A + a
                if T[tg] == 3:
                    rows.append(("NP", tg, pre, 1, w / A, d, 0, 0, 0))
                elif T[tg] == 1:
                    # L3 — при (w − initW), масштаб веса в нём уже есть; L1, L2 — абсолютные шаги → /A
                    rows.append(("G", tg, pre, 2, w / A, d, 2.0 / A, 0.1 / A, 0.5))
        order = {"G": 0, "NP": 1, "GA": 2, "SR": 3}
        rows.sort(key=lambda r: order[r[0]])   # устойчивая: внутри группы — порядок создания
        g = np.array([order[r[0]] for r in rows])
        self.n_g = [int((g == k).sum()) for k in range(4)]
        self.syn_post = np.array([r[1] for r in rows])
        self.syn_pre = np.array([r[2] for r in rows])
        self.syn_node_code = np.array([r[3] for r in rows])
        # плоский номер узла: RS — loc·7 + узел; интернейроны — 7·nR + loc·3 + узел
        post = self.syn_post
        isRS = T[post] == 1
        flat = np.where(isRS, self.loc[post] * 7 + self.syn_node_code,
                        7 * self.nR + self.loc[post] * 3 + self.syn_node_code)
        t = lambda a: torch.tensor(np.asarray(a, dtype=np.float64), dtype=self.ft, device=dev)
        self.syn_node = torch.tensor(flat, dtype=torch.long, device=dev)
        self.syn_w0 = t([r[4] for r in rows])
        d = np.array([r[5] for r in rows], dtype=np.float64)
        dslot = np.ceil(d / DT - 0.5).astype(np.int64)
        self.S = int(dslot.max()) + 2
        self.syn_dslot = torch.tensor(dslot, dtype=torch.long, device=dev)
        self.syn_doff = torch.tensor(d - dslot * DT, dtype=F64, device=dev)
        self.syn_pre_t = torch.tensor(self.syn_pre, dtype=torch.long, device=dev)
        # События: синапсы от клеток — кольцо [S, синапсов от клеток] (запись при спайке пре); синапсы волокон — из
        # истории входа [S, NSEG·axons] по своей задержке (у копий аксонов одна задержка — кольцо на каждую копию
        # заняло бы S × 15 266 × axons: 1.2 ГБ при 35). Момент события тот же: вход шага k → синапс на шаге k + 1 + dslot.
        aff = self.syn_pre >= NCELL
        self.cell_syn = torch.tensor(np.where(~aff)[0], dtype=torch.long, device=dev)
        self.aff_syn = torch.tensor(np.where(aff)[0], dtype=torch.long, device=dev)
        self.cell_pre = self.syn_pre_t[self.cell_syn]
        self.cell_dslot = self.syn_dslot[self.cell_syn]
        self.aff_in = self.syn_pre_t[self.aff_syn] - NCELL
        self.aff_dslot = self.syn_dslot[self.aff_syn]
        nG, nNP = self.n_g[0], self.n_g[1]
        self.L1 = t([r[6] for r in rows[:nG]])
        self.L2 = t([r[7] for r in rows[:nG]])
        self.L3 = t([r[8] for r in rows[:nG]])
        # eCa: дендриты RS (есть cal) — Нернст при 30 °C; дендрит интернейрона — значение NEURON по умолчанию
        eca_rs = nernst_ca(5e-5, 2.0)
        eca_i = 132.4579341637009
        nGN = nG + nNP
        self.eca = t(np.where(T[post[:nGN]] == 1, eca_rs, eca_i))

    # ------------------------------------------------------------ начальное состояние (finitialize)
    def _state(self):
        dev, nR, nI = self.dev, self.nR, self.nI
        z = lambda *s: torch.zeros(*s, dtype=self.ft, device=dev)
        self.v_r = torch.full((nR, 7), V_INIT, dtype=self.ft, device=dev)
        self.v_i = torch.full((nI, 3), V_INIT, dtype=self.ft, device=dev)
        v = self.v_r
        self.kd_m = self.kd_rates(v)[0]
        mi, _, hi, _ = self.na_rates(v)
        self.na_m, self.na_h = mi, hi
        self.cal_m = self.cal_rates(v)[0]
        self.cai = torch.full((nR,), 5e-5, dtype=self.ft, device=dev)   # сома; дендриты — 5e-5 всегда
        vs, cs = v[:, 0], self.cai
        self.a_m, self.a_h = self.a_minf(vs), self.a_hinf(vs)
        self.ahp_m = self.ahp_rates(cs)[0]
        self.c_m = self.c_rates(vs, cs)[0]
        self.h_m, self.h_ms = self.h_minf(vs), self.h_minfs(vs)
        mi, _, hi, _ = self.nai_rates(self.v_i)
        self.nai_m, self.nai_h = mi, hi
        self.kdri_n = self.kdri_rates(self.v_i)[0]
        self.ical_node = z(nR, 7)
        # синапсы
        nG, nNP, nGA, nSR = self.n_g
        nGN = nG + nNP
        self.nGN = nGN
        w0 = self.syn_w0
        self.s_r_n, self.s_r_a = z(nGN), z(nGN)
        self.s_can = torch.full((nGN,), 50e-6, dtype=self.ft, device=dev)
        self.s_cam = torch.full((nGN,), 0.05, dtype=self.ft, device=dev)
        self.s_cae = torch.full((nGN,), 120.0, dtype=self.ft, device=dev)
        self.s_m = z(nGN)
        q0 = 0.525 * (0 + 0.13) / (0 + 0.47)
        self.s_h = torch.full((nGN,), q0 / (q0 + 0.05), dtype=self.ft, device=dev)
        self.s_Am5, self.s_Bm5 = z(nGN), z(nGN)
        self.s_wn, self.s_wm = w0[:nGN] / 2, w0[:nGN] / 2
        self.s_w = w0[:nGN].clone()
        self.s_t0 = torch.full((nGN,), -1.0, dtype=F64, device=dev)
        self.s_D = torch.ones(nGN, dtype=self.ft, device=dev)
        self.s_tlast = torch.full((nGN,), -1e30, dtype=F64, device=dev)
        self.s_D1, self.s_D2 = torch.ones(nGN, dtype=self.ft, device=dev), torch.ones(nGN, dtype=self.ft, device=dev)
        self.s_tsyn = torch.zeros(nGN, dtype=F64, device=dev)
        self.s_fac = torch.ones(nGN, dtype=self.ft, device=dev)
        self.s_i = z(nGN)                      # ток с прошлого шага (DERIVATIVE)
        self.s_U = torch.cat([torch.zeros(nG, dtype=self.ft, device=dev),
                              torch.full((nNP,), 0.4, dtype=self.ft, device=dev)])
        self.s_tauD = torch.cat([torch.full((nG,), 75.0 if False else 50.0, dtype=self.ft, device=dev),
                                 torch.full((nNP,), 50.0, dtype=self.ft, device=dev)])
        self.s_plastic = torch.cat([torch.ones(nG, dtype=torch.bool, device=dev),
                                    torch.zeros(nNP, dtype=torch.bool, device=dev)])
        self.s_wmax, self.s_wmin = 2.0 * w0[:nGN], 0.2 * w0[:nGN]
        nGB = nGA + nSR
        self.nGB = nGB
        self.b_A = z(6, nGB)                   # Aa, Ba, Ab, Bb, Ag, Bg
        self.b_gaba = z(nGB)
        self.b_D = torch.ones(nGB, dtype=self.ft, device=dev)
        self.b_told = torch.full((nGB,), 0.0, dtype=F64, device=dev)
        self.b_F = torch.ones(nGB, dtype=self.ft, device=dev)
        self.b_tsyn = torch.zeros(nGB, dtype=F64, device=dev)
        self.b_fac = torch.ones(nGB, dtype=self.ft, device=dev)
        self.b_fac6 = torch.tensor([self._factor(2.0, 25.0), self._factor(50.0, 500.0), self._factor(175.0, 200.0)],
                                   dtype=self.ft, device=dev).repeat_interleave(2)
        self.b_dec6 = torch.exp(-DT / torch.tensor([2.0, 25.0, 50.0, 500.0, 175.0, 200.0], dtype=self.ft, device=dev))
        self.b_somrs = torch.cat([torch.zeros(nGA, dtype=torch.bool, device=dev),
                                  torch.ones(nSR, dtype=torch.bool, device=dev)])
        # события
        nsyn = nGN + nGB
        self.nsyn = nsyn
        self.ring = torch.zeros(self.S, len(self.cell_syn), dtype=torch.bool, device=dev)
        self.syn_cols = torch.arange(len(self.cell_syn), device=dev)
        self.hist = torch.zeros(self.S, self.n_in, dtype=torch.bool, device=dev)
        self.k = torch.zeros((), dtype=torch.long, device=dev)
        self.flag_r = (self._v_soma1() > -10.0)
        self.flag_i = (self.v_i[:, 0] > 0.0)

    BG = {"RS": (0.25, 0.006), "PV": (0.75, 0.008), "SOM": (0.5, 0.008)}   # Гц, мкСм — template_PRC*.hoc
    BG_NOISE = 0.5

    def _background(self):
        """Фон авторов (закомментирован в template_PRC*.hoc): NetStim → Exp2Syn на соме каждой клетки. Порядок —
        RS (nR), затем интернейроны (PV, SOM). NetStim с noise: интервал (1 − noise)·I + noise·I·Exp(1); первое
        событие — noise·I·Exp(1) (start 0). Генератор — torch (у авторов MCellRan4 на клетку): совпадение по
        статистике, не бит в бит."""
        dev = self.dev
        nP, nS = len(self.pv), len(self.som)
        hz = np.concatenate([np.full(self.nR, self.BG["RS"][0]), np.full(nP, self.BG["PV"][0]),
                             np.full(nS, self.BG["SOM"][0])])
        w = np.concatenate([np.full(self.nR, self.BG["RS"][1]), np.full(nP, self.BG["PV"][1]),
                            np.full(nS, self.BG["SOM"][1])])
        self.bg_I = torch.tensor(1000.0 / hz, dtype=F64, device=dev)
        self.bg_inc = torch.tensor(w * self._factor(4.0, 10.0), dtype=self.ft, device=dev)
        self.bg_dec = torch.exp(-DT / torch.tensor([4.0, 10.0], dtype=self.ft, device=dev))
        n = len(hz)
        self.bg_A = torch.zeros(2, n, dtype=self.ft, device=dev)     # A (τ1), B (τ2); g = B − A
        e = -torch.log(torch.rand(n, dtype=F64, device=dev).clamp(min=1e-300))
        self.bg_next = self.BG_NOISE * self.bg_I * e
        self.bg_node = torch.cat([torch.arange(self.nR, device=dev) * 7,           # сома RS — узел 0 из 7
                                  7 * self.nR + torch.arange(self.nI, device=dev) * 3])   # сома интернейрона — 0 из 3
        self.STATE = PRCNet.STATE + ("bg_A", "bg_next")

    def _v_soma1(self):
        a, b = self.r_v1w
        return (self.v_r[:, 0] * a + self.v_r[:, 1] * b) / (a + b)

    @staticmethod
    def _factor(t1, t2):
        tp = (t1 * t2) / (t2 - t1) * math.log(t2 / t1)
        return 1.0 / (-math.exp(-tp / t1) + math.exp(-tp / t2))

    # ------------------------------------------------------------ Hines
    @staticmethod
    def _hines(d, b, par, gax):
        """d, b [N, n]; симметричная матрица: диагональ d, вне диагонали −gax[i] между i и par[i]."""
        d, b = d.clone(), b.clone()
        n = d.shape[1]
        for i in range(n - 1, 0, -1):
            p, g = par[i], gax[i]
            f = g / d[:, i]
            d[:, p] = d[:, p] - g * f
            b[:, p] = b[:, p] + f * b[:, i]
        x = [None] * n
        x[0] = b[:, 0] / d[:, 0]
        for i in range(1, n):
            x[i] = (b[:, i] + gax[i] * x[par[i]]) / d[:, i]
        return torch.stack(x, 1)

    # ------------------------------------------------------------ один шаг
    STATE = ("v_r", "v_i", "kd_m", "na_m", "na_h", "cal_m", "cai", "a_m", "a_h", "ahp_m", "c_m", "h_m", "h_ms",
             "nai_m", "nai_h", "kdri_n", "s_r_n", "s_r_a", "s_can", "s_cam", "s_cae", "s_m", "s_h", "s_Am5",
             "s_Bm5", "s_wn", "s_wm", "s_w", "s_t0", "s_D", "s_tlast", "s_D1", "s_D2", "s_tsyn", "s_fac", "s_i",
             "b_A", "b_gaba", "b_D", "b_told", "b_F", "b_tsyn", "b_fac", "flag_r", "flag_i")

    def substep(self, inp):
        """Шаг 0.01 мс с обновлением состояния на месте (адреса постоянны — для графа CUDA).
        inp — «спайки» аксонов волокон коры [NSEG·axons] bool в этом шаге; возврат — спайки клеток [NCELL] bool."""
        keep = {n: getattr(self, n) for n in self.STATE}
        out = self._step_body(inp)
        for n, buf in keep.items():
            new = getattr(self, n)
            if new is not buf:
                buf.copy_(new)
                setattr(self, n, buf)
        return out

    def _step_body(self, inp):
        k = self.k
        t = k.to(F64) * DT
        nG, nNP, nGA, nSR = self.n_g
        nGN = self.nGN
        # 1) события (t_ev ≤ t + dt/2), NET_RECEIVE с точным временем
        slot = torch.remainder(k, self.S)
        ev = torch.zeros(self.nsyn, dtype=torch.bool, device=self.dev)
        ev = ev.index_copy(0, self.cell_syn, self.ring.index_select(0, slot.view(1))[0])
        self.ring.index_fill_(0, slot.view(1), False)
        ev = ev.index_copy(0, self.aff_syn, self.hist[torch.remainder(k - 1 - self.aff_dslot, self.S), self.aff_in])
        tev = t + self.syn_doff
        e1, te1 = ev[:nGN], tev[:nGN]
        # Newglu / NewgluNP
        self.s_t0 = torch.where(e1, te1, self.s_t0)
        Dn = 1 - (1 - self.s_D * (1 - self.s_U)) * torch.exp((te1 - self.s_tlast).to(self.ft) / -self.s_tauD)
        self.s_D = torch.where(e1, Dn, self.s_D)
        self.s_tlast = torch.where(e1, te1, self.s_tlast)
        f5 = self._factor(100.0, 400.0)
        self.s_Am5 = torch.where(e1, self.s_Am5 + f5 * self.s_D, self.s_Am5)
        self.s_Bm5 = torch.where(e1, self.s_Bm5 + f5 * self.s_D, self.s_Bm5)
        pl = e1 & self.s_plastic
        D1 = 1 - (1 - self.s_D1) * torch.exp(-(te1 - self.s_tsyn).to(self.ft) / 25.0)
        D2 = 1 - (1 - self.s_D2) * torch.exp(-(te1 - self.s_tsyn).to(self.ft) / 25.0)
        self.s_fac = torch.where(pl, D1 * D2, self.s_fac)
        self.s_D1 = torch.where(pl, D1 * 0.5, self.s_D1)
        self.s_D2 = torch.where(pl, D2 * 0.5, self.s_D2)
        self.s_tsyn = torch.where(e1, te1, self.s_tsyn)
        if self.background:
            # NetStim → Exp2Syn: событие с t ≤ t + dt/2 (NET_RECEIVE: A += w·factor, B += w·factor)
            fire = self.bg_next <= t + DT / 2
            self.bg_A = self.bg_A + fire.to(self.ft)[None, :] * self.bg_inc[None, :]
            e = -torch.log(torch.rand_like(self.bg_next).clamp(min=1e-300))
            step = (1 - self.BG_NOISE) * self.bg_I + self.BG_NOISE * self.bg_I * e
            self.bg_next = torch.where(fire, self.bg_next + step, self.bg_next)
        # gabaDexp / gabaDexpSOMRS (U = 0 → D = 1)
        e2, te2 = ev[nGN:], tev[nGN:]
        w2 = self.syn_w0[nGN:]
        inc = w2 * (0.25 / (self.b_gaba + 0.25))
        self.b_A = torch.where(e2[None, :], self.b_A + self.b_fac6[:, None] * inc[None, :], self.b_A)
        self.b_told = torch.where(e2, te2, self.b_told)
        Fn = 1 + (self.b_F - 1) * torch.exp(-(te2 - self.b_tsyn).to(self.ft) / 20.0)
        sr = e2 & self.b_somrs
        self.b_fac = torch.where(sr, Fn, self.b_fac)
        self.b_F = torch.where(sr, torch.clamp(Fn * 1.2, max=3.0), self.b_F)
        self.b_tsyn = torch.where(sr, te2, self.b_tsyn)

        # 2) токи при v (мА/см² · площадь → нА; См/см² → мкСм)
        vr, vi = self.v_r, self.v_i
        Ar = self.r_A * 1e6
        g_r = self.r_gleak + self.r_gna * self.na_m ** 3 * self.na_h + self.r_gkd * self.kd_m ** 3
        i_r = (self.r_gleak * (vr - self.r_eleak) + self.r_gna * self.na_m ** 3 * self.na_h * (vr - self.ENA)
               + self.r_gkd * self.kd_m ** 3 * (vr - self.EK))
        cai_n = torch.cat([self.cai[:, None], torch.full_like(vr[:, 1:], 5e-5)], 1)
        ic0 = self.r_gcal * self.cal_i(vr, self.cal_m, cai_n)
        ic1 = self.r_gcal * self.cal_i(vr + 0.001, self.cal_m, cai_n)
        ical = ic0
        i_r = i_r + ic0
        g_r = g_r + (ic1 - ic0) / 0.001
        vs = vr[:, 0]
        gs = (self.g_a * self.a_m ** 3 * self.a_h + self.g_ahp * self.ahp_m ** 2 + self.g_c * self.c_m ** 2)
        gh = self.g_h2 * (self.h_m + self.h_ms)
        i_soma = gs * (vs - self.EK) + gh * (vs - self.EH)
        i_r = torch.cat([(i_r[:, 0] + i_soma)[:, None], i_r[:, 1:]], 1)
        g_r = torch.cat([(g_r[:, 0] + gs + gh)[:, None], g_r[:, 1:]], 1)
        I_r, G_r = i_r * Ar, g_r * Ar
        if self.i_ext_r is not None:
            # ток в сому извне (зона мозга: вещества и прочие входы мозга), нА, деполяризующий
            I_r = torch.cat([(I_r[:, 0] - self.i_ext_r)[:, None], I_r[:, 1:]], 1)
        gna_i = self.i_gna * self.nai_m ** 3 * self.nai_h
        gk_i = self.i_gkdr * self.kdri_n ** 4
        Ai = self.i_A[None, :] * 1e6
        I_i = (self.i_gleak * (vi - self.i_eleak) + gna_i * (vi - self.ENA) + gk_i * (vi - self.EK)) * Ai
        G_i = (self.i_gleak + gna_i + gk_i) * Ai
        if self.i_ext_i is not None:
            I_i = torch.cat([(I_i[:, 0] - self.i_ext_i)[:, None], I_i[:, 1:]], 1)
        # синапсы: Newglu/NP — явно, ×2; GABA — неявно
        v_flat = torch.cat([vr.reshape(-1), vi.reshape(-1)])
        vb = v_flat[self.syn_node[nGN:]]
        ga = self.b_A[1] - self.b_A[0]
        gb = self.b_A[3] - self.b_A[2]
        self.b_gaba = self.b_A[5] - self.b_A[4]
        gA, gB = 0.1 * ga * self.b_fac, 0.002 * gb * self.b_fac
        ib = gA * (vb + 75.0) + gB * (vb + 92.0)
        nN = vr.numel() + vi.numel()
        Isyn = torch.zeros(nN, dtype=self.ft, device=self.dev)
        Gsyn = torch.zeros(nN, dtype=self.ft, device=self.dev)
        Isyn = Isyn.index_add(0, self.syn_node[:nGN], self.glu_sum * self.s_i)
        Isyn = Isyn.index_add(0, self.syn_node[nGN:], ib)
        Gsyn = Gsyn.index_add(0, self.syn_node[nGN:], gA + gB)
        if self.background:
            # Exp2Syn на соме (узел 0), i = g·(v − 0), неявно (dI/dV = g, как BREAKPOINT в NEURON)
            gbg = self.bg_A[1] - self.bg_A[0]
            Isyn = Isyn.index_add(0, self.bg_node, gbg * v_flat[self.bg_node])
            Gsyn = Gsyn.index_add(0, self.bg_node, gbg)
        nr = vr.numel()
        I_r = I_r + Isyn[:nr].view_as(vr)
        G_r = G_r + Gsyn[:nr].view_as(vr)
        I_i = I_i + Isyn[nr:].view_as(vi)
        G_i = G_i + Gsyn[nr:].view_as(vi)

        # 3) неявный Эйлер: (C/dt + G + оси) Δv = −I − оси·v
        def solve(v, C, G, I, par, gax):
            ax = torch.zeros_like(v)
            dg = torch.zeros_like(v)
            for i in range(1, v.shape[1]):
                p, g = par[i], gax[i]
                cur = g * (v[:, i] - v[:, p])
                ax[:, i] = ax[:, i] + cur
                ax[:, p] = ax[:, p] - cur
                dg[:, i] = dg[:, i] + g
                dg[:, p] = dg[:, p] + g
            d = C / DT + G + dg
            return v + self._hines(d, -I - ax, par, gax)

        vr_n = solve(vr, self.r_C[None, :], G_r, I_r, self.r_par, self.r_gax)
        vi_n = solve(vi, self.i_C, G_i, I_i, self.i_par, self.i_gax)
        self.v_r, self.v_i = vr_n, vi_n
        tn = t + DT

        # 4) состояния при новом v (порядок регистрации механизмов)
        ex = lambda x, inf, tau: x + (1.0 - torch.exp(-DT / tau)) * (inf - x)
        self._syn_state(vr_n, vi_n, ical, tn)
        # GABA: затухание
        self.b_A = self.b_A * self.b_dec6[:, None]
        if self.background:
            self.bg_A = self.bg_A * self.bg_dec[:, None]
        vs = vr_n[:, 0]
        m, tm = self.a_minf(vs), self.a_taum(vs)
        self.a_m = ex(self.a_m, m, tm)
        self.a_h = ex(self.a_h, self.a_hinf(vs), self.a_tauh(vs))
        m, tm = self.ahp_rates(self.cai)
        self.ahp_m = ex(self.ahp_m, m, tm)
        m, tm = self.c_rates(vs, self.cai)
        self.c_m = ex(self.c_m, m, tm)
        tau = 100.0
        self.cai = self.cai + (1.0 - math.exp(-DT / tau)) * (tau * (-0.0005 * ical[:, 0]) + 5e-5 - self.cai)
        self.h_m = ex(self.h_m, self.h_minf(vs), self.h_taum(vs))
        self.h_ms = ex(self.h_ms, self.h_minfs(vs), self.h_taums(vs))
        m, tm = self.kd_rates(vr_n)
        self.kd_m = ex(self.kd_m, m, tm)
        m, tm = self.kdri_rates(vi_n)
        self.kdri_n = ex(self.kdri_n, m, tm)
        m, tm = self.cal_rates(vr_n)
        self.cal_m = ex(self.cal_m, m, tm)
        mi, tmi, hi, thi = self.na_rates(vr_n)
        self.na_m, self.na_h = ex(self.na_m, mi, tmi), ex(self.na_h, hi, thi)
        mi, tmi, hi, thi = self.nai_rates(vi_n)
        self.nai_m, self.nai_h = ex(self.nai_m, mi, tmi), ex(self.nai_h, hi, thi)

        # 5) пороги: RS — v(1) сомы, −10 мВ; PV/SOM — сома, 0 мВ
        ar = self._v_soma1() > -10.0
        ai = vi_n[:, 0] > 0.0
        sp_r = ar & ~self.flag_r
        sp_i = ai & ~self.flag_i
        self.flag_r, self.flag_i = ar, ai
        spk = torch.zeros(NCELL + self.n_in, dtype=torch.bool, device=self.dev)
        spk[self.rs_t] = sp_r
        spk[self.int_t] = sp_i
        spk[NCELL:] = inp
        mask = spk[self.cell_pre]
        rows = torch.remainder(k + 1 + self.cell_dslot, self.S)
        self.ring[rows, self.syn_cols] = self.ring[rows, self.syn_cols] | mask
        self.hist.index_copy_(0, torch.remainder(k, self.S).view(1), inp.view(1, -1))
        self.k += 1
        return spk[:NCELL]

    def _syn_state(self, vr, vi, ical, t):
        """Newglu/NewgluNP — state() из Newglu.cpp, тот же порядок."""
        nGN = self.nGN
        node = self.syn_node[:nGN]
        v = torch.cat([vr.reshape(-1), vi.reshape(-1)])[node]
        icn = torch.cat([ical.reshape(-1), torch.zeros(vi.numel(), dtype=self.ft, device=self.dev)])[node]
        self.s_Am5 = self.s_Am5 * math.exp(-DT / 100.0)
        self.s_Bm5 = self.s_Bm5 * math.exp(-DT / 400.0)
        act = self.s_t0 > 0
        dtl = t - self.s_t0
        on_n = (act & (dtl < 16.7650)).to(self.ft)
        on_a = (act & (dtl < 1.4210)).to(self.ft)
        on_m = (act & (dtl < 100.0)).to(self.ft)
        # Destexhe: r += (1 − exp(−dt(αon + β)))·(αon/(αon + β) − r)
        an, bn = 0.2659 * on_n, 0.008
        aa, ba = 3.8142 * on_a, 0.1429
        self.s_r_n = self.s_r_n + (1 - torch.exp(-DT * (an + bn))) * (an / (an + bn) - self.s_r_n)
        self.s_r_a = self.s_r_a + (1 - torch.exp(-DT * (aa + ba))) * (aa / (aa + ba) - self.s_r_a)
        cam, can, cae = self.s_cam, self.s_can, self.s_cae
        gbar_n = (1.2 / (1.0 + 1.4 * torch.exp(-0.4 * cam))) * 1e-3
        g_n = gbar_n * self.s_r_n * self.s_fac
        sv = 1 / (1 + 0.33 * torch.exp(-0.13 * v))
        w0 = self.syn_w0[:nGN]
        inmda = w0 * g_n * v * sv
        g_a = 1e-3 * self.s_r_a * self.s_fac
        iampa = self.s_w * g_a * v
        self.s_i = iampa + inmda
        Afactor = 1.0 / (2 * 96485.0 * 4.0 / 3.0 * 3.141592 * (1.8172 / 2.0) ** 3) * 1e6
        Jnmda = -0.024 * Afactor * 0.13 * g_n * (v - self.eca) * sv * 1e3
        Jpmcan = 0.04 * can ** 2 / (0.1 ** 2 + can ** 2)
        Jncxn = 0.04 * can ** 4 / (1.0 ** 4 + can ** 4)
        Jleak = 0.1 * 0.05 ** 4 / (0.05 ** 4 + 0.1 ** 4)
        can = can + DT * (Jnmda + Jleak - Jpmcan - Jncxn)
        IP3 = 0.25 * (self.s_Bm5 - self.s_Am5)
        Q = 0.525 * (IP3 + 0.13) / (IP3 + 0.47)
        minf = (IP3 / (IP3 + 0.13)) * (cam / (cam + 0.6))
        taum = 1 / (0.1e-3 + 0.42 * cam)
        hinf = Q / (Q + cam)
        tauh = 1 / (0.015 * (Q + cam))
        m = self.s_m + (1 - torch.exp(-DT / taum)) * (minf - self.s_m)
        h = self.s_h + (1 - torch.exp(-DT / tauh)) * (hinf - self.s_h)
        Jip3r = (15.0 * m ** 3 * h ** 3 + 0.0021) * (cae - cam)
        Jvgcc = -6e5 * icn * on_m
        Jpmcam = 0.04 * cam ** 2 / (0.1 ** 2 + cam ** 2)
        Jncxm = 0.04 * cam ** 4 / (1.0 ** 4 + cam ** 4)
        Jserca = 13.0 * cam ** 2 / (0.2 ** 2 + cam ** 2)
        Jsoc = -0.03 * 100.0 ** 4 / (100.0 ** 4 + cae ** 4) * (v - self.eca)
        Jin = 0.00412 * (Jvgcc + Jsoc)
        Jout = Jpmcam + Jncxm
        cam_n = cam + DT * (0.0095 * (Jin - Jout) + 0.00280899 * (Jip3r - Jserca) + 0.006 * can)
        cae_n = cae + DT * (0.015873 * (Jserca - Jip3r))
        nG = self.n_g[0]
        if self.plastic:
            eta = lambda c: 0.001 / ((0.1 / (0.1 / 10000 + c * c * c)) + 1)
            cG, mG = can[:nG], cam_n[:nG]
            dth, pth = 0.5, 0.7
            mid = (dth + pth) / 2
            omN = torch.where(cG < dth, torch.zeros_like(cG),
                              torch.where(cG < pth,
                                          -torch.sqrt(torch.clamp(((pth - dth) / 2) ** 2 - (cG - mid) ** 2, min=0.0)),
                                          1 / (1 + 50 * torch.exp(-50 * (cG - pth)))))
            omM = torch.where(mG < 1.5, torch.zeros_like(mG), -1 / (1 + 50 * torch.exp(-50 * (mG - 1.5))))
            wG, w0G = self.s_w[:nG], w0[:nG]
            wn = self.s_wn[:nG] + DT * eta(cG) * (self.L1 * omN - self.L3 * (wG - w0G))
            wm = self.s_wm[:nG] + DT * eta(mG / 4.0) * (self.L2 * omM - self.L3 * (wG - w0G))
            w = torch.clamp(wn + wm, min=self.s_wmin[:nG], max=self.s_wmax[:nG])
            self.s_wn = torch.cat([wn, self.s_wn[nG:]])
            self.s_wm = torch.cat([wm, self.s_wm[nG:]])
            self.s_w = torch.cat([w, self.s_w[nG:]])
        self.s_can, self.s_cam, self.s_cae, self.s_m, self.s_h = can, cam_n, cae_n, m, h


    # ------------------------------------------------------------ состояние
    def state_dict(self) -> dict:
        return {n: getattr(self, n).clone() for n in self.STATE + ("ring", "hist", "k")}

    def load_state_dict(self, state: dict) -> None:
        for n in self.STATE + ("ring", "hist", "k"):
            if n in state:
                getattr(self, n).copy_(state[n])


# ---------------------------------------------------------------- зона мозга
# Входное сопротивление клеток модели в покое, МОм (табл. 2 статьи; эталон NEURON: 312 / 352 / 400) — перевод
# входа мозга в мВ в ток сомы [своё: перевод единиц, как у зубчатой Chavlis].
R_IN_MOHM = {"RS": 311.9, "PV": 351.5, "SOM": 400.4}


class PRCZone:
    """
    Периринальная кора на клетках зоны мозга: RS — area.E (400), PV и SOM — area.I (60 + 60) подряд, в порядке
    номеров авторов. step(вход мВ, спайки зоны прошлого шага, все спайки мозга прошлого шага) → (v сом, спайки шага).

    Стык с мозгом:
      - 201 входное волокно авторов (связи у 110) — по axons клеток коры мозга (net["cortex"]: зоны и слои), случайные, каждая —
        аксон со своей копией синапсов волокна (PRCNet axons); их спайки прошлого шага мозга — в первом подшаге, дальше — affconns авторов (веса, задержки 2…21 мс);
      - выход — спайки RS (area.E, пути мозга PRC → EC);
      - вход мозга в мВ — ток в сому: мВ / R_in клетки в покое;
      - пластичность синапсов авторов — по пластичности мозга (follow_brain).
    Подшаг 0.01 мс собран torch.compile (dtype float32 — ускорение под флагом cfg.circuit_fp32; сверка float32 со
    стендом: те же клетки, спайки ±0.12 мс). Шаг зоны — вне сборки шага мозга (иначе 50 подшагов разворачиваются
    в одну сборку), но в его графе CUDA.
    """

    follow_brain = True

    def __init__(self, net: dict, area, dt: float, device: torch.device, generator: torch.Generator,
                 cortex_cells: torch.Tensor, fp32: bool = False, compile_: bool = True, axons: int = 1):
        self.area, self.device, self.dt = area, device, dt
        self.substeps = max(1, round(dt / DT))
        if abs(self.substeps * DT - dt) > 1e-9:
            raise ValueError(f"PRC Samarth: шаг мозга {dt} мс не кратен шагу авторов {DT} мс")
        dtype = torch.float32 if fp32 else F64
        self.net = m = PRCNet(device, dtype, axons=axons)
        nR, nI = m.nR, m.nI
        if area.E.size != nR or area.I.size != nI or area.I.start != area.E.stop:
            raise ValueError(f"PRC Samarth: нужно {nR} RS и {nI} PV + SOM подряд, в зоне {area.E.size} и {area.I.size}")
        self.n = nR + nI
        # клетки коры — только аксонам волокон со связями (у авторов связи есть у 110 сегментов кабеля из 201);
        # cortex_cells — перемешанный пул, берутся первые
        used = np.unique(m.net["aff_src"]) - NCELL
        slots = (used[:, None] * m.axons + np.arange(m.axons)[None, :]).reshape(-1)
        if len(cortex_cells) < len(slots):
            raise ValueError(f"PRC Samarth: клеток коры {len(cortex_cells)}, аксонов волокон со связями {len(slots)} "
                             f"({len(used)} × {m.axons})")
        self.cortex = cortex_cells[:len(slots)].to(device=device, dtype=torch.long)
        self.slots = torch.tensor(slots, dtype=torch.long, device=device)
        self.inp = torch.zeros(m.n_in, dtype=torch.bool, device=device)
        # порядок зоны: RS по номеру авторов, затем PV, затем SOM — тот же, что строки v_r и v_i
        self.order = torch.tensor(np.concatenate([m.rs, m.pv, m.som]), dtype=torch.long, device=device)
        g_in = np.concatenate([np.full(nR, 1.0 / R_IN_MOHM["RS"]), np.full(len(m.pv), 1.0 / R_IN_MOHM["PV"]),
                               np.full(len(m.som), 1.0 / R_IN_MOHM["SOM"])])   # мкСм
        self.gain = torch.tensor(g_in, dtype=dtype, device=device)
        m.i_ext_r = torch.zeros(nR, dtype=dtype, device=device)
        m.i_ext_i = torch.zeros(nI, dtype=dtype, device=device)
        self.quiet = torch.zeros(m.n_in, dtype=torch.bool, device=device)
        self.v = torch.cat([m.v_r[:, 0], m.v_i[:, 0]]).float()
        self.dropped = torch.zeros(1, device=device)
        self.learning = True
        self._sub = m.substep
        if compile_ and torch.device(device).type == "cuda":
            self._sub = torch.compile(m.substep, dynamic=False)

    @property
    def learning(self) -> bool:
        return self.net.plastic

    @learning.setter
    def learning(self, on: bool) -> None:
        self.net.plastic = bool(on)

    def state_dict(self) -> dict:
        return self.net.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state)
        m = self.net
        self.v.copy_(torch.cat([m.v_r[:, 0], m.v_i[:, 0]]))

    @torch._dynamo.disable
    def step(self, ext_mv: torch.Tensor, fired_prev: torch.Tensor,
             brain_spikes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.net
        inp = self.inp.index_copy(0, self.slots, brain_spikes.index_select(0, self.cortex) > 0)
        i_ext = ext_mv.to(m.ft) * self.gain
        m.i_ext_r.copy_(i_ext[: m.nR])
        m.i_ext_i.copy_(i_ext[m.nR:])
        spk = torch.zeros(NCELL, dtype=torch.bool, device=self.device)
        for j in range(self.substeps):
            spk |= self._sub(inp if j == 0 else self.quiet)
        self.v.copy_(torch.cat([m.v_r[:, 0], m.v_i[:, 0]]))
        return self.v, spk.index_select(0, self.order)
