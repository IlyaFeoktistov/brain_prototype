"""
б4а (docs/archive/CHAT_PLAN.md шаг 4, PBWM_TRANSFER): учатся ли ворота BG управлению E1 — писать слово в текущую
позицию, когда пришло слово, и читать текущую позицию, когда идёт «повторяю», — без сигналов учителя S/R.
Правило — временное PBWM (ISSUES 48): след + метка «открыт/нет», RW-дофамин на событиях чтения.

Сеть — BG Lindahl & Hellgren Kotaleski 2016 (bg_learn.msn_channels), каналы: 0..P−1 — запись позиции k,
P..2P−1 — чтение позиции k. Вход Matrix (у PBWM — CtrlInput; в E1 — популяции коры и счётчик позиции):
признаки F = 2 + P — «пришло слово», «повторяю» (состояние задачи после «повтори»), позиция k (счётчик E1).
MSN i получает пуассон с частотой фон_i · Σ_f x_f · g[b, i, f] — сумма входов активных признаков (как
сумма входов Matrix у PBWM); g учится.

Эпизод: фраза из L ∈ {2, …, P} слов (буквы из 4); событие записи t: признаки {слово, позиция t}; затем
события чтения t: {повторяю, позиция t}. Проба = покой rest + окно 100 мс, канал открыт — SNr < 14 Гц.
  - запись: открытый канал записи k кладёт слово пробы в ячейку k (регистр-костыль, как в sir);
  - чтение: открытые каналы чтения выдают содержимое своих ячеек; верно — открыт хоть один и все выданные
    = слово фразы на позиции t; награда на каждом слове ответа (учитель слышит каждое слово — допущение;
    в sir2 награда на каждом Recall);
  - дофамин RW только на чтении, предсказание обрезано PredRange 0.02–0.95 (sir2);
  - след PBWM (DWtMatrix, Decay 1): tr += x_f·(ntr − min(1, |ntr|)·tr), метка ntr = ±спайки MSN в окне
    (+ открылся канал клетки, −0.7 — нет), Δg = lr·DA·знак·tr, у D2 знак DA обращён, GateNoGoPosLR 0.1.
Ячейки между эпизодами не стираются (старое содержимое — источник ошибок, как в sir).

    PYTHONPATH=tools:. .venv/bin/python tools/bg_phrase.py trials=200 B=32 seed=1 out=/tmp/bgl/phr_s1
"""

from __future__ import annotations

import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bg_learn import DELAY_STEPS, PAR, THRESHOLD, WIN, msn_channels
from bg_lindahl import DT
from bg_select import go_nogo_par
from plots import COLORS, INK, _style

NLET = 4


def main(o: dict) -> None:
    dev = o.get("device", "cuda")
    seed = int(o.get("seed", 1))
    B = int(o.get("B", 32))
    P = int(o.get("p", 3))
    trials = int(o.get("trials", 200))
    rest = float(o.get("rest", 300.0))
    # port=2 (по умолчанию, сверка 2026-12-01 с кодом авторов, PBWM_TRANSFER «Сверка переноса»): активность MSN
    # в следе — доля от самой активной клетки слоя (0..1, как act Leabra / ract Axon), GateNoGoPosLR 1 (так в
    # sir2.go, 0.1 — лишь значение по умолчанию), мягкие границы веса (Leabra WtFromDWt, SoftBound true),
    # диапазон веса [0, 2·g0] — начальный вес в середине, как WtInit.Mean 0.5 при весе 0..1; lr 0.04 (sir2
    # MatrixPath Lrate). port=1 — прежний перенос (сырые счёты спайков, 0.1, жёсткий упор, lr 0.02).
    port = int(o.get("port", 2))
    # GateNoGoPosLR: sir2 — 1, leabra по умолчанию — 0.1 (опция nogo_pos= — для диагностики угасания записи)
    nogo_pos = float(o.get("nogo_pos", 1.0 if port >= 2 else 0.1))
    lr = float(o.get("lr", 0.04 if port >= 2 else 0.02))
    alpha = float(o.get("alpha", 0.1))
    p_lo, p_hi = (float(x) for x in o.get("pred", "0.02,0.95").split(","))
    torch.manual_seed(seed)
    # gates=2 (по умолчанию): BG решает «писать сейчас / читать сейчас» (каналы 0/1, признаки «слово /
    # повторяю»), позицию выбирает счётчик (ячейки позиции → реле MD позиции, шаг 4а); gates=pos — каналы
    # «запись k / чтение k» и признак позиции (первый вариант: не учится — PBWM_TRANSFER б4а)
    by_pos = o.get("gates", "2") == "pos"
    F, nch = (2 + P, 2 * P) if by_pos else (2, 2)
    # g0 на признак: суммарный вход в начале пробы как у sir с одним признаком (g0 0.4, б3а). gates=2 — на
    # пробе активен один признак → 0.4; gates=pos — два (задача + позиция) → 0.2. При 0.2 и gates=2 ворота
    # не открываются ни разу за 120 проб (SNr 24 Гц, 2026-11-30).
    g0 = float(o.get("g0", 0.2 if by_pos else 0.4))
    gmax = float(o.get("gmax", 2.0 * g0 if port >= 2 else 2.0))
    par = go_nogo_par(json.load(open(os.path.expanduser(o.get("par", PAR)))), nch)
    old_stop = float(par["simu"]["sim_time"])
    warm = float(o.get("warm", 1000.0))
    par["simu"]["sim_time"] = warm + trials * (rest + WIN) + 100.0
    for nd in par["node"].values():
        for st in nd.get("spike_setup") or []:
            if st.get("t_stop") is not None and float(st["t_stop"]) == old_stop:
                st["t_stop"] = par["simu"]["sim_time"]
    net, cells, base, w_ampa, w_nmda, chan, is_d2 = msn_channels(par, {"C1": 1.0, "C2": 1.0}, nch, B, seed, dev)
    nC = cells.numel()
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    # начальный разброс: sir2 MatrixPath WtInit.Var 0.1 при Mean 0.5 (randx.Uniform — Mean ± Var) → g0·(1 ± 0.2);
    # port 1 — прежний 0..2·g0 (разброс ±100%, в 5 раз шире авторского)
    spread = 0.2 if port >= 2 else 1.0
    g = (g0 * (1.0 + spread * (2 * torch.rand(B, nC, F, generator=gen) - 1))).to(dev)
    sn = [torch.arange(net.off["SN"][0] + c, net.off["SN"][1], nch, device=dev) for c in range(nch)]
    sn_n = torch.tensor([len(x) for x in sn], device=dev, dtype=torch.float)
    steps_rest, steps_win = int(round(rest / DT)), int(round(WIN / DT))
    sgn = torch.where(is_d2[None, :], -1.0, 1.0)
    grp = torch.stack([(chan == ch) & (is_d2 == d2) for ch in range(nch) for d2 in (False, True)]).float()
    ar = torch.arange(B, device=dev)

    def upd(w: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """Шаг веса: port 2 — мягкие границы Leabra (рост ×(1 − w/gmax), спад ×w/gmax), port 1 — упор."""
        if port >= 2:
            dw = torch.where(dw > 0, dw * (1.0 - w / gmax), dw * (w / gmax))
        return (w + dw).clamp(0.0, gmax)
    t0 = time.time()
    for _ in range(int(round(warm / DT))):
        net.step()
    print(f"стенд фразы: P {P}, признаков {F}, каналов {nch}, MSN {nC}; прогрев {time.time() - t0:.0f} с", flush=True)

    # среда: у агента — фраза, длина, фаза (0 — запись, 1 — чтение), шаг t
    def new_phrase(mask: torch.Tensor) -> None:
        n = int(mask.sum())
        if n == 0:
            return
        phrase[mask] = torch.randint(0, NLET, (n, P), generator=gen).to(dev)
        length[mask] = torch.randint(2, P + 1, (n,), generator=gen).to(dev)
        phase[mask] = 0
        step[mask] = 0

    phrase = torch.zeros(B, P, dtype=torch.long, device=dev)
    length = torch.zeros(B, dtype=torch.long, device=dev)
    phase = torch.zeros(B, dtype=torch.long, device=dev)
    step = torch.zeros(B, dtype=torch.long, device=dev)
    new_phrase(torch.ones(B, dtype=torch.bool, device=dev))
    reg = torch.full((B, P), -1, dtype=torch.long, device=dev)
    trace = torch.zeros(B, nC, F, device=dev)
    V = torch.zeros(B, device=dev)
    # rwpred=1 — RWPred sir2 (leabra rl.go: ActFromGRWPred, ActFromGRWDa, DWtRW; sir2.go ConnectLayers ctrl/pfcMntD/
    # pfcOutD → RWPred, RWPath Lrate 0.02, WtInit 0): предсказание награды — линейная сумма входов, обрезанная
    # PredRange; DA = r − pred только в событие награды; dw = lrate·DA·s, без роста у верхнего края (Ge > Act, DA > 0)
    # и без спада у нижнего. Входы: CtrlInput — признаки задачи x; pfcMntD — содержимое ячеек (позиция × буква,
    # что держит рабочая память); pfcOutD — выданное открытыми воротами чтения (позиция × буква). rwpred=0 —
    # прежнее одно число V без контекста (долг из сверки переноса 2026-12-01).
    rwpred = o.get("rwpred", "1") == "1"   # по умолчанию — как sir2 (2026-12-02)
    rp_lr = float(o.get("rp_lr", 0.02))
    S = F + 2 * P * NLET
    w_rp = torch.zeros(B, S, device=dev)
    # масштаб входа (leabra layer.go GScaleFromAvgAct, act.go SLayActScale): Ge = Σ_p GScale_p·Σ w·s, GScale_p =
    # Rel_p/ΣRel · 1/round(ActAvg_p·N_p) при полной связности. Три проекции RWPath с Rel 1 → по 1/3; CtrlInput —
    # одна активная из F (ActAvg адаптивна → 1/1); PFC — ActAvg.Init 0.2 Fixed (sir2.go .PFC) → 1/round(0.2·P·NLET).
    # dW этим не масштабируется (DWtRW: lrate·DA·sn.Act). Без масштаба предсказание менялось в ~3–6 раз быстрее.
    sc_pfc = 1.0 / max(1, round(0.2 * P * NLET))
    gsc = torch.cat([torch.full((F,), 1.0), torch.full((2 * P * NLET,), sc_pfc)]).to(dev) / 3.0
    log = {k: [] for k in ("phase", "pos", "open", "reward", "da", "g_mean",
                                                "dgw_read", "dgw_spoke")}
    for tr in range(trials):
        for _ in range(steps_rest):
            net.step()
        x = torch.zeros(B, F, device=dev)
        x[ar, phase] = 1.0                                     # 0 — «пришло слово», 1 — «повторяю»
        if by_pos:
            x[ar, 2 + step] = 1.0                              # позиция счётчика
        word = phrase[ar, step]
        rate = base[None, :] * (g * x[:, None, :]).sum(-1)    # [B, nC], Гц
        lam = rate * (DT * 1e-3)
        n_msn = torch.zeros(B, nC, device=dev)
        n_sn = torch.zeros(B, nch, device=dev)
        for _ in range(steps_win):
            c = torch.poisson(lam)
            slot = (net.k + DELAY_STEPS) % net.D
            net.ring[slot, 0][:, cells] += (c * w_ampa).to(net.ring.dtype)
            net.ring[slot, 1][:, cells] += (c * w_nmda).to(net.ring.dtype)
            s = net.step()
            n_msn += s[:, cells].float()
            for ch in range(nch):
                n_sn[:, ch] += s[:, sn[ch]].float().sum(1)
        sn_hz = n_sn / sn_n / (WIN / 1000.0)
        opened = sn_hz < THRESHOLD                            # [B, 2P]
        is_read = phase == 1
        if by_pos:
            o_w, o_r = opened[:, :P], opened[:, P:]
        else:   # счётчик адресует открытые ворота в позицию step
            at = torch.nn.functional.one_hot(step, P).bool()
            o_w, o_r = at & opened[:, :1], at & opened[:, 1:]
        # чтение: выданное — содержимое открытых ячеек до записи этой пробы; верно — хоть одно и все = слову
        agree = ((reg == word[:, None]) | ~o_r).all(1)
        good = o_r.any(1) & agree
        # на записи учитель слышит лишнее слово (gates=2): заговорил во время фразы — ошибка (r 0), молчал — нет
        # события награды; в первом варианте (gates=pos) награда только на чтении
        # spoke=0 — как sir2 (sir2.go ApplyReward: «only reward on recall trials!»): на записи награды нет вовсе.
        # Наказание за слово во время фразы — своё [нет у авторов]; дофамин общий, и в той же пробе он бьёт по
        # открытым воротам записи (диагностика угасания записи, 2026-12-02)
        spoke = o_r.any(1) & ~is_read & (not by_pos) & (o.get("spoke", "1") != "0")
        r = torch.where(is_read, good.float(), torch.where(spoke, 0.0, float("nan")))
        rew = is_read | spoke
        if rwpred:
            mnt = torch.nn.functional.one_hot(reg.clamp(min=0), NLET).float() * (reg >= 0).float()[..., None]
            outp = mnt * o_r.float()[..., None]
            s_rp = torch.cat([x, mnt.flatten(1), outp.flatten(1)], 1)       # [B, S]
            rp_ge = (gsc * w_rp * s_rp).sum(1)
            rp_pred = rp_ge.clamp(p_lo, p_hi)
        # запись: открытый канал записи кладёт слово пробы (на чтении слова нет — ячейка стирается)
        reg = torch.where(o_w, torch.where(is_read, -1, word)[:, None], reg)
        if rwpred:
            pred, ge = rp_pred, rp_ge
        else:
            pred, ge = V.clamp(p_lo, p_hi), V
        da = torch.where(rew, torch.nan_to_num(r) - pred, torch.zeros_like(pred))
        sat = ((ge > pred) & (da > 0)) | ((ge < pred) & (da < 0))
        da_l = torch.where(sat, torch.zeros_like(da), da)
        if rwpred:
            w_rp += rp_lr * da_l[:, None] * s_rp
        else:
            V += alpha * da_l
        gate_sign = torch.where(opened[:, chan], 1.0, -0.7)
        act = n_msn / n_msn.amax(1, keepdim=True).clamp(min=1.0) if port >= 2 else n_msn
        ntr = gate_sign * act                                  # [B, nC]
        xa = x[:, None, :]
        trace = trace + xa * (ntr[:, :, None] - ntr.abs().clamp(max=1.0)[:, :, None] * trace)
        mult = torch.where(is_d2[None, :, None] & (da[:, None, None] > 0) & (trace < 0),
                           nogo_pos, 1.0)
        g_prev = g
        g = upd(g, lr * da[:, None, None] * sgn[:, :, None] * trace * mult)
        # разложение сдвига входа «слово» у клеток канала записи (Go − NoGo) по событиям: чтение / «заговорил»
        if not by_pos:
            dgw = (g - g_prev)[:, :, 0]
            net_w = (dgw * ((chan == 0) & ~is_d2).float()).sum(1) / max(1, int(((chan == 0) & ~is_d2).sum())) \
                - (dgw * ((chan == 0) & is_d2).float()).sum(1) / max(1, int(((chan == 0) & is_d2).sum()))
            log["dgw_read"].append((net_w * is_read.float()).cpu())
            log["dgw_spoke"].append((net_w * spoke.float()).cpu())
        # ach_decay (AChDecay PBWM, pbwm_paths.go DWtMatrix: tr −= min(1, ACh·AChDecay)·tr): ACh от холинергических
        # интернейронов в событие награды сбрасывает след — иначе старый след признака получает кредит на каждой
        # следующей награде. У sir2 AChDecay 0; в стриатуме CIN дают паузу на награду и её предвестники (Aosaki
        # et al. 1994, https://doi.org/10.1523/JNEUROSCI.14-06-03969.1994) — ACh = 1 в событие награды.
        ach_dk = float(o.get("ach_decay", 0.0))
        if ach_dk > 0:
            trace = trace * (1.0 - min(1.0, ach_dk) * rew.float())[:, None, None]
        # nogate (NoGateLRate PCore Axon, коммит 9f9a0183 2023, DWtSynMatrix: если слой стриатума не открыл ни
        # одного канала, dw = NoGateLRate · ACh · rn.SpkMax · sn.CaSpkD — без дофамина, у D1 и D2 одинаково;
        # «иначе BG не открывает ворот и учиться нечему»). Сдвиг абсолютный — у авторов не умножается на LRate:
        # NoGateLRate 0.005 (examples/pcore/params.go, «0.005 lowest that works») при начальном весе Matrix
        # SWt.Init.Mean 0.5 → 1% веса за пробу у самой активной клетки; у нас вес в единицах g0 → ng·g0/0.5.
        # Активность клетки — доля от самой активной клетки слоя (ract = GeIntMax / layer max — так авторы
        # нормируют в 09ab1fe7, DWtSynMatrix); SpkMax у Axon тоже 0..1. ACh — на каждой пробе: у авторов ACh
        # даёт слой RSalienceACh = max(награда, активность входных слоёв) (layer_compute.go, 9f9a0183) — значимый
        # стимул поднимает ACh и без награды; у нас на каждой пробе стимул (слово или «повторяю»), ACh = 1. Пауза
        # холинергических интернейронов на условный стимул — Aosaki et al. 1994 (ссылка у ach_decay). Вход — признак x (sn.CaSpkD активного признака = 1). Первый перенос (0.05·lr на счёт спайков) давал
        # сдвиг в ~30 раз меньше — ошибка масштаба (2026-12-01).
        ng = float(o.get("nogate", 0.0))
        if ng > 0:
            none = (~opened.any(1)).float()                      # [B] слой не открыл ни одного канала
            ract = n_msn / n_msn.amax(1, keepdim=True).clamp(min=1.0)
            g = upd(g, ng * (g0 / 0.5) * none[:, None, None] * ract[:, :, None] * x[:, None, :])
        log["phase"].append(phase.cpu()); log["pos"].append(step.cpu()); log["open"].append(opened.cpu())
        log["reward"].append(r.cpu()); log["da"].append(da.cpu())
        log["g_mean"].append(torch.stack([g[:, (chan == ch) & (is_d2 == d2), :].mean((0, 1)) for ch in range(nch)
                                          for d2 in (False, True)]).cpu())   # [2nch, F]
        # шаг среды
        step = step + 1
        to_read = (phase == 0) & (step >= length)
        phase = torch.where(to_read, 1, phase)
        step = torch.where(to_read, 0, step)
        done = (phase == 1) & (step >= length) & ~to_read
        new_phrase(done)
        if (tr + 1) % 10 == 0:
            print(f"проба {tr + 1}: " + summary(log, P, 10) + f", SNr {float(sn_hz.mean()):.1f} Гц, "
                  f"MSN {float(n_msn.mean()) / (WIN / 1000.0):.2f} Гц (активных {float((n_msn > 0).float().mean()):.2f}), "
                  f"g {float(g.mean()):.3f}, "
                  + (f"Δ(Go−NoGo) записи: чтение {float(torch.stack(log['dgw_read'][-10:]).sum(0).mean()):+.4f}, "
                     f"«заговорил» {float(torch.stack(log['dgw_spoke'][-10:]).sum(0).mean()):+.4f}, " if log["dgw_read"] else "")
                  + f"{time.time() - t0:.0f} с", flush=True)
    out = o.get("out")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        torch.save({k: torch.stack(v) for k, v in log.items() if v} | {"opts": o}, out + ".pt")
        # выученные веса входов (для ворот E1, tools/e1_bg_gate.py): g [B, nC, F] и раскладка клеток
        torch.save({"g": g.cpu(), "chan": chan.cpu(), "is_d2": is_d2.cpu(), "base": base.cpu(), "opts": o},
                   out + "_g.pt")
        plot(out)


def rates(log: dict, P: int, n: int | None = None) -> dict:
    """Доли открытий за последние n проб. gates=pos (2P каналов): нужный канал / чужой той же группы /
    канал другой группы; gates=2: «писать» и «читать» на событиях записи и чтения."""
    sl = slice(-n, None) if n else slice(None)
    ph, pos = torch.stack(log["phase"][sl]), torch.stack(log["pos"][sl])
    op = torch.stack(log["open"][sl]).float()                 # [T, B, nch]
    rw = torch.stack(log["reward"][sl])
    res = {"верно": float(torch.nanmean(rw[ph == 1]))}
    if op.shape[2] == 2:
        for k, nm in ((0, "зап"), (1, "чт")):
            m = ph == k
            res[f"{nm}: писать"] = float(op[..., 0][m].mean())
            res[f"{nm}: читать"] = float(op[..., 1][m].mean())
        return res
    own = op.gather(2, (pos + ph * P)[..., None]).squeeze(2)  # нужный канал
    grp_sum = torch.where(ph[..., None] == 0, op[..., :P], op[..., P:]).sum(2)
    oth_sum = torch.where(ph[..., None] == 0, op[..., P:], op[..., :P]).sum(2)
    for k, nm in ((0, "зап"), (1, "чт")):
        m = ph == k
        res[f"{nm}: свой"] = float(own[m].mean())
        res[f"{nm}: чужой"] = float(((grp_sum - own) / (P - 1))[m].mean())
        res[f"{nm}: др."] = float((oth_sum / P)[m].mean())
    return res


def summary(log: dict, P: int, n: int) -> str:
    return ", ".join(f"{k} {v:.2f}" for k, v in rates(log, P, n).items())


def plot(out: str) -> None:
    d = torch.load(out + ".pt", weights_only=False)
    P = int(d["opts"].get("p", 3))
    T = d["phase"].shape[0]
    W = 20
    lg0 = {k: list(d[k]) for k in ("phase", "pos", "open", "reward")}
    keys = list(rates(lg0, P).keys())
    half = (len(keys) - 1) // 2
    ys = {k: [] for k in keys}
    xs = []
    lg = {k: list(d[k]) for k in ("phase", "pos", "open", "reward")}
    for t in range(W, T + 1, 5):
        sub = {k: v[t - W:t] for k, v in lg.items()}
        r = rates(sub, P)
        xs.append(t)
        for k in keys:
            ys[k].append(r[k])
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(xs, ys["верно"], color=COLORS[0])
    ax[0].set_ylabel(f"верно на чтении (окно {W} проб)"); ax[0].set_ylim(0, 1)
    for i, k in enumerate(keys[1:1 + half]):
        ax[1].plot(xs, ys[k], color=COLORS[i], label=k)
    ax[1].set_ylabel("открыт, события записи"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1)
    for i, k in enumerate(keys[1 + half:]):
        ax[2].plot(xs, ys[k], color=COLORS[i], label=k)
    ax[2].set_ylabel("открыт, события чтения"); ax[2].legend(fontsize=8); ax[2].set_ylim(0, 1)
    ax[2].set_xlabel("проба")
    for a in ax:
        _style(a)
    fig.suptitle(f"б4а: ворота E1 учатся (PBWM) — {os.path.basename(out)}", color=INK)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=100)
    print(out + ".png")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
