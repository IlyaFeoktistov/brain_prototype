"""
Порт опыта рис. 7 Gurney, Humphries & Redgrave 2015 (https://doi.org/10.1371/journal.pbio.1002034;
код ModelDB 184175 — ~/.brain/ext/gurney2015/src/KG_2015_ModeldB: STDE_Shen_batch.m, make_stde_pars.m,
make_msns_in_channel.m). Проверка переноса правила STDE (tools/bg_learn.py rule=stde) до BG:
на тонике (фазы случайных образов) веса и ответ плоские, всплеск DA — рост у сильных входов,
провал DA — у D1 спад, у D2 рост (статья, рис. 7).

Одна MSN (Ижикевич с дофамином, Humphries 2009), N = 200 входов AMPA+NMDA (учится AMPA) и 200 GABA.
Проба 2.4 с: фон 1 с (все 3 Гц), «значимость» 0.4 с (50 сильных 25 Гц с корреляцией 0.1, прочие 3 Гц),
фон 1 с; дофамин — скачок в 1.55 с. Фазы (make_stde_pars.m, make_msns_in_channel.m): случайные 15,
образ + всплеск 40, случайные 30, образ + провал 30, случайные 40. В «случайных» сильные — новый
случайный набор каждой пробы; в «образ» — постоянный.

Перенесено по коду (не по описанию), с расхождениями:
  - в коде переменная alpha (коэф. D2 по k, 0.032) перезаписывается корреляцией входов (alpha_lo 0)
    в первой же пробе — у D2 k = k0 во время опыта; так и перенесено;
  - phi в фазах «случайные» не сбрасывается между пробами: шум DA (σ 0.55) копится (phi += шум
    каждую пробу) — блуждание; так и перенесено;
  - make_spikes в архиве ModelDB нет; коррелированные пуассоны — MIP (Kuhn, Aertsen & Rotter 2003,
    https://doi.org/10.1162/089976603321043702): мать с вероятностью p/c, каждая копия берёт спайк
    с вероятностью c (попарная корреляция c, частота p) — допущение, ISSUES 43.

Параметры: corr= — корреляция сильных входов (по умолчанию 0.1, как в коде; 0 — как в тексте статьи),
counts= — пробы по фазам (по умолчанию как в коде 15,40,30,30,40; на рис. 7 — 15,40,30,40,30).
Печатает спайки за пробу, в окне значимости и отношение вкладов «пре→пост»/«пост→пре» по фазам.

    PYTHONPATH=tools:. .venv/bin/python tools/gurney_stde.py runs=10 corr=0 counts=15,40,30,40,30 out=/tmp/gurney/fig7
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from numba import njit

DT = 1e-4
PHASES = (8, 6, 8, 7, 8)           # RANDOM_PATTERNS, PATTERN_MATCH_WITH_PHASIC_DA, RANDOM, ..._DA_DIP, RANDOM
COUNTS = (15, 40, 30, 30, 40)      # make_msns_in_channel.m trial_counts(1..5)


@njit(cache=True)
def make_spikes(n, lt, p, c):
    """MIP (Kuhn 2003): c = 0 — независимые Бернулли p; иначе мать p/c, копия с вероятностью c."""
    out = np.zeros((n, lt), dtype=np.float64)
    if c <= 0.0:
        for j in range(n):
            for t in range(lt):
                if np.random.random() < p:
                    out[j, t] = 1.0
        return out
    pm = p / c
    for t in range(lt):
        if np.random.random() < pm:
            for j in range(n):
                if np.random.random() < c:
                    out[j, t] = 1.0
    return out


@njit(cache=True)
def run(seed, d2, perm_strong, gauss_init, alpha_hi, counts, sal):
    np.random.seed(seed)
    N = 200
    n_strong = 50
    rate_hi, rate_lo = 25.0, 3.0              # alpha_hi (корреляция сильных) — параметр, в коде 0.1
    half = 1.0                        # sal — окно значимости, с (у авторов salience_time 0.4)
    # STDE (make_stde_pars.m)
    tau_pos = tau_neg = 0.02
    tau_el = 0.3
    if d2:
        kph, kpl, knh, knl = 0.35, 0.3, -0.85, 0.3
        nk_rho, nk_theta, nk_max = 1.4, 1.8, 1.0
    else:
        kph, kpl, knh, knl = 1.3, -0.4, 0.0, -0.5
        nk_rho, nk_theta, nk_max = 1.2, 6.0, 1.2
    LR = 0.65
    da_phasic, da_tonic, tau_phi, da_lo, da_std = 20.0, 3.0, 0.02, 0.0, 0.55
    phi_max, phi_rho, phi_theta = 1.2, 1.8, 4.5
    tau_hab = 20.0
    # MSN Ижикевич + DA (STDE_Shen_batch.m)
    k0, a, b, c, vr0, vpeak = 1.0, 0.01, -20.0, -55.0, -80.0, 40.0
    C, vt, d0 = 15.2294, -29.7303, 90.9096
    KIR, LCA = 0.0289, 0.3308
    cD1, cD2 = 6.3, 0.215
    alpha_k = 0.032
    Egaba, Enmda, Eampa = -60.0, 0.0, 0.0
    psp = 6.8687
    ts_a, ts_n, ts_g = 6.0, 160.0, 4.0
    g_a_mean = 0.4 * psp / ts_a
    g_n_mean = 0.4 * (psp / 2.0) / ts_n
    g_g_mean = 0.4 * (psp / 1.4) / ts_g
    Mg = 1.0
    ms_dt = 1000.0 * DT
    dt_C = ms_dt / C
    E_a, E_n, E_g = np.exp(-ms_dt / ts_a), np.exp(-ms_dt / ts_n), np.exp(-ms_dt / ts_g)
    # веса: среднее ± 10%, ≤ 0 → 0.5 среднего
    ga = g_a_mean + 0.1 * g_a_mean * gauss_init[0]
    gn = g_n_mean + 0.1 * g_n_mean * gauss_init[1]
    gg = g_g_mean + 0.1 * g_g_mean * gauss_init[2]
    for j in range(N):
        if ga[j] <= 0: ga[j] = 0.5 * g_a_mean
        if gn[j] <= 0: gn[j] = 0.5 * g_n_mean
        if gg[j] <= 0: gg[j] = 0.5 * g_g_mean
    g_max = 5.0 * g_a_mean
    DA = da_tonic
    D1 = phi_max * DA ** phi_rho / (DA ** phi_rho + phi_theta ** phi_rho)
    if d2:
        vr, d, k = vr0, d0, k0 * (1 - alpha_k * D1)
    else:
        vr, d, k = vr0 * (1 + D1 * KIR), d0 * (1 - D1 * LCA), k0
    D1f = 1 + cD1 * D1
    D2f = 1 - cD2 * D1
    V, u = vr, 0.0
    S_neg = 0.0
    S_pos = np.zeros(N)
    pos = np.zeros(N)
    neg = np.zeros(N)
    Ga = Gn = Gg = 0.0
    lh = int(round(half / DT)) + 1      # length(0:dt:half_period)
    ls = int(round(sal / DT)) + 1
    lt = 2 * lh + ls
    da_time = int(round((1.15 + sal) / DT)) - 1  # i == da_time (MATLAB с 1): 150 мс после окна, у авторов 1.55 с
    n_tr = 0
    for c_ in counts:
        n_tr += c_
    g_hist = np.zeros((n_tr, N))
    n_spk = np.zeros(n_tr)
    n_sal = np.zeros(n_tr)                # спайки в окне значимости (0.4 с)
    e_pos = np.zeros(n_tr)                # вклад в след «пре→пост» за пробу (сумма по синапсам)
    e_neg = np.zeros(n_tr)                # вклад «пост→пре»
    is_strong_hist = np.zeros((n_tr, N))
    tr_all = 0
    for ph in range(5):
        ttype = PHASES[ph]
        phi = 0.0                        # switch в начале фазы: у всех пяти phi = 0, кроме 6 (da_phasic)
        if ttype == 6:
            phi = da_phasic
        for trial in range(1, counts[ph] + 1):
            # входы глутамата
            T = np.zeros((N, lt))
            T[:, :lh] = make_spikes(N, lh, rate_lo * DT, 0.0)
            st = make_spikes(n_strong, ls, rate_hi * DT, alpha_hi)
            wk = make_spikes(N - n_strong, ls, rate_lo * DT, 0.0)
            allT = np.vstack((st, wk))
            if ttype == 8:
                pr = np.random.permutation(N)
            else:
                pr = perm_strong
            for j in range(N):
                T[j, lh:lh + ls] = allT[pr[j]]
                is_strong_hist[tr_all, j] = 1.0 if pr[j] < n_strong else 0.0
            T[:, lh + ls:] = make_spikes(N, lh, rate_lo * DT, 0.0)
            # входы GABA (без корреляции, свой случайный набор)
            Gs = np.zeros((N, lt))
            Gs[:, :lh] = make_spikes(N, lh, rate_lo * DT, 0.0)
            st = make_spikes(n_strong, ls, rate_hi * DT, 0.0)
            wk = make_spikes(N - n_strong, ls, rate_lo * DT, 0.0)
            allT = np.vstack((st, wk))
            prg = np.random.permutation(N)
            for j in range(N):
                Gs[j, lh:lh + ls] = allT[prg[j]]
            Gs[:, lh + ls:] = make_spikes(N, lh, rate_lo * DT, 0.0)
            da_noise = da_std * np.random.randn()
            nsp = 0
            for i in range(lt):
                for j in range(N):
                    S_pos[j] += T[j, i]
                    S_pos[j] -= S_pos[j] * (DT / tau_pos)
                    neg[j] += S_neg * T[j, i]
                    e_neg[tr_all] += S_neg * T[j, i]
                    neg[j] -= neg[j] * (DT / tau_el)
                sa = 0.0; sn = 0.0; sg = 0.0
                for j in range(N):
                    if T[j, i] > 0:
                        sa += ga[j]; sn += gn[j]
                    if Gs[j, i] > 0:
                        sg += gg[j]
                Ga = (Ga + sa) * E_a
                Gn = (Gn + sn) * E_n
                Gg = (Gg + sg) * E_g
                B = 1.0 / (1.0 + (Mg / 3.57) * np.exp(-V * 0.062))
                I_n = B * Gn * (Enmda - V)
                if not d2:
                    I_n *= D1f
                I_a = Ga * (Eampa - V)
                if d2:
                    I_a *= D2f
                I_g = Gg * (Egaba - V)
                I = I_g + I_n + I_a
                V = V + dt_C * (k * (V - vr) * (V - vt) - u + I)
                u = u + ms_dt * a * (b * (V - vr) - u)
                if V >= vpeak:
                    V = c
                    u = u + d
                    nsp += 1
                    if lh <= i < lh + ls:
                        n_sal[tr_all] += 1
                    S_neg += 1.0
                    for j in range(N):
                        pos[j] += S_pos[j]
                        e_pos[tr_all] += S_pos[j]
                S_neg -= S_neg * (DT / tau_neg)
                for j in range(N):
                    pos[j] -= pos[j] * (DT / tau_el)
                if ttype == 6:
                    phi = da_phasic * np.exp(-trial / tau_hab)
                if ttype == 7:
                    phi = -da_phasic * np.exp(-trial / tau_hab)
                if i == da_time:
                    phi = phi + da_noise
                    DA = DA + phi
                DA = DA - DA * (DT / tau_phi) + da_tonic * (DT / tau_phi)
                if DA <= da_lo:
                    al = 0.0
                else:
                    nk1 = (DA - da_lo) ** nk_rho
                    al = nk_max * nk1 / (nk1 + nk_theta ** nk_rho)
                if al > 1.0:
                    al = 1.0
                if DA <= 0:
                    D1 = 0.0
                else:
                    D1 = phi_max * DA ** phi_rho / (DA ** phi_rho + phi_theta ** phi_rho)
                if d2:
                    k = k0 * (1 - 0.0 * D1)      # alpha перезаписан корреляцией входов (0) — как в коде
                    D2f = 1 - cD2 * D1
                else:
                    vr = vr0 * (1 + D1 * KIR)
                    d = d0 * (1 - D1 * LCA)
                    D1f = 1 + cD1 * D1
                kp = al * kph + (1 - al) * kpl
                kn = al * knh + (1 - al) * knl
                for j in range(N):
                    ga[j] += LR * (pos[j] * kp + neg[j] * kn) * DT
                    if ga[j] < 0: ga[j] = 0.0
                    if ga[j] > g_max: ga[j] = g_max
            g_hist[tr_all] = ga
            n_spk[tr_all] = nsp
            tr_all += 1
    return g_hist, n_spk, is_strong_hist, n_sal, e_pos, e_neg


def main(o: dict) -> None:
    runs = int(o.get("runs", 10))
    out = o.get("out", "/tmp/gurney/fig7")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    corr = float(o.get("corr", 0.1))                  # s_pattern.alpha_hi в make_stde_pars.m; в тексте статьи корреляции нет
    sal = float(o.get("sal", 0.4))                    # окно значимости, с (salience_time авторов 0.4)
    counts = tuple(int(x) for x in o.get("counts", ",".join(map(str, COUNTS))).split(","))
    rng = np.random.default_rng(int(o.get("seed", 0)))
    perm = rng.permutation(200)                       # общий для всех MSN канала (make_msns_in_channel.m)
    res = {}
    for typ in ("D1", "D2"):
        G, S, ST = [], [], []
        for r in range(runs):
            t0 = time.time()
            g, s, st, sl, ep, en = run(r + 1 + (runs if typ == "D2" else 0), typ == "D2", perm,
                           rng.standard_normal((3, 200)), corr, counts, sal)
            G.append(g); S.append(s); ST.append(st)
            print(f"{typ} прогон {r + 1}: спайков на пробу по фазам "
                  + " ".join(f"{s[a:b].mean():.1f}" for a, b in zip(np.cumsum((0,) + counts[:-1]), np.cumsum(counts)))
                  + "; в окне значимости " + " ".join(f"{sl[a:b].mean():.1f}" for a, b in zip(np.cumsum((0,) + counts[:-1]), np.cumsum(counts)))
                  + "; пре→пост/пост→пре " + " ".join(f"{ep[a:b].sum() / max(en[a:b].sum(), 1e-9):.2f}" for a, b in zip(np.cumsum((0,) + counts[:-1]), np.cumsum(counts)))
                  + f", {time.time() - t0:.0f} с", flush=True)
        res[typ] = (np.array(G), np.array(S), np.array(ST))
    np.savez(out + ".npz", perm=perm, counts=np.array(counts), **{f"{t}_{k}": v for t, (G, S, ST) in res.items()
                                         for k, v in zip(("g", "spk", "strong"), (G, S, ST))})
    plot(out, perm)


def plot(out: str, perm) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(out + ".npz")
    strong = perm < 50
    counts = tuple(d["counts"]) if "counts" in d else COUNTS
    marks = np.cumsum(counts)
    names = ["случайные", "образ + всплеск DA", "случайные", "образ + провал DA", "случайные"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for col, typ in enumerate(("D1", "D2")):
        G, S = d[f"{typ}_g"], d[f"{typ}_spk"]
        ax[0, col].plot(S.mean(0), color="k")
        ax[0, col].set_title(f"{typ}: спайков за пробу (среднее {S.shape[0]} прогонов)")
        ax[1, col].plot(G[:, :, strong].mean((0, 2)), label="сильные образа (50)")
        ax[1, col].plot(G[:, :, ~strong].mean((0, 2)), label="прочие (150)")
        ax[1, col].set_title(f"{typ}: средний вес AMPA")
        ax[1, col].legend(fontsize=8)
        for a_ in ax[:, col]:
            for m in marks[:-1]:
                a_.axvline(m, color="r", ls="-.", lw=0.8)
        for i, nm in enumerate(names):
            ax[0, col].text(marks[i] - counts[i] / 2, ax[0, col].get_ylim()[1] * 0.95, nm, ha="center", fontsize=7)
        ax[1, col].set_xlabel("проба")
    fig.suptitle("Порт рис. 7 Gurney, Humphries & Redgrave 2015 (STDE), ModelDB 184175")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=90)
    print(out + ".png")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
