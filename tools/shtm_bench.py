"""
Стенд переноса памяти последовательностей Bouhadjar et al. 2022 (brain/shtm.py) на опыте авторов: набор I
{A,D,B,E}, {F,D,B,C}, ΔT 40 мс, 85 эпизодов. Ошибка — как helper.compute_prediction_performance авторов: в окне 9 мс
от начала предпоследнего элемента (B) подгруппа «предсказана», если ≥ 0.5·ρ её клеток в плато; ошибка — расстояние
выхода до цели (подгруппа последнего элемента). Эталон авторов (5 зёрен, данные Zenodo 6929658): ошибка < 0.01 с
эпизода 22–30, после учёбы на последний элемент отвечают 13–15% клеток подгруппы, ложных предсказаний 0.

    PYTHONPATH=. .venv/bin/python tools/shtm_bench.py [seed=1] [episodes=85] [device=cpu]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.shtm import SpikingTM

SEQS = [["A", "D", "B", "E"], ["F", "D", "B", "C"]]
VOCAB = ["A", "B", "C", "D", "E", "F"]


def main(o: dict) -> None:
    torch.set_num_threads(2)
    core = o.get("core") == "1"
    if core:
        # Ядро для мозга (brain/seq_core.py, без ветвлений Python) — сверка с переносом brain/shtm.py.
        from brain.seq_core import SeqCore

        net = SeqCore(6, 150, int(o.get("seed", 1)), o.get("device", "cpu"))
        zero = torch.zeros(6, device=net.dev)
        net.step = lambda e: (net.substep(zero if e is None else e.to(net.dev), True), None)
        net.state = lambda: {"Pm": net.Pm[:-1, :-1].cpu(), "Pmin": net.Pmin[:-1, :-1].cpu(),
                             "conn": net.conn[:-1, :-1].cpu()}
    else:
        net = SpikingTM(seed=int(o.get("seed", 1)), device=o.get("device", "cpu"))
    p = net.p
    dt, nE, M = net.dt, net.nE, net.M
    episodes = int(o.get("episodes", 85))
    t0 = time.time()
    # Расписание авторов (__compute_timing_external_inputs): начало 30 мс, элементы через ΔT, последовательности через ΔT_seq.
    sched, rec = [], []
    t = p["excitation_start"]
    for ep in range(episodes + 1):
        for s, seq in enumerate(SEQS):
            for i, ch in enumerate(seq):
                if i:
                    t += p["DeltaT"]
                sched.append((round(t / dt), VOCAB.index(ch)))
                if i == len(seq) - 2:
                    rec.append((ep, s, t))
            t += p["DeltaT_seq"]
    t_end = t + p["DeltaT"] * 2
    ext_at = {}
    for st, sp in sched:
        ext_at.setdefault(st + 1, []).append(sp)                    # задержка EX 0.1 мс
    # Мультиметр авторов (model.py, idend_eval): одна точка на эпизод — через idend_record_time (8 мс) после начала
    # предпоследнего элемента; к ней клетки B уже выстрелили (плато сброшено), предсказанные E/C — в плато.
    rec_win = {}
    for ep, s, tr in rec:
        rec_win.setdefault(round((tr + p["idend_record_time"]) / dt), []).append((ep, s))
    resp_win = {}
    for ep, s, tr in rec:
        for k in range(round((tr + p["DeltaT"]) / dt) + 1, round((tr + 2 * p["DeltaT"]) / dt)):
            resp_win.setdefault(k, []).append((ep, s))
    dap_seen = {(ep, s): torch.zeros(net.N, dtype=torch.bool) for ep, s, _ in rec}
    active = {(ep, s): 0 for ep, s, _ in rec}
    ext = torch.zeros(M)
    for k in range(round(t_end / dt)):
        ev = ext_at.get(k)
        if ev:
            ext.zero_()
            for sp in ev:
                ext[sp] = 1.0
            spk, _ = net.step(ext)
        else:
            spk, _ = net.step(None)
        for key in rec_win.get(k, ()):
            dap_seen[key] |= (net.xe[:, 3] > p["I_p"] - 1.0).cpu()
        for key in resp_win.get(k, ()):
            active[key] += int(spk.sum())
        if k % round(20_000 / dt) == 0 and k:
            print(f"  {k * dt / 1000:.0f} с модели [{time.time() - t0:.0f} с]", flush=True)
    rows = []
    for ep in range(episodes + 1):
        err, fp, act = 0.0, 0.0, 0.0
        for s, seq in enumerate(SEQS):
            cnt = dap_seen[(ep, s)].view(M, nE).sum(1)
            target = torch.zeros(M)
            tgt = VOCAB.index(seq[-1])
            target[tgt] = 1
            out = torch.zeros(M)
            for m in range(M):
                if m != tgt and cnt[m] >= 0.5 * p["pattern_size"]:
                    out[m] = 1
            if cnt[tgt] >= 0.5 * p["pattern_size"]:
                out[tgt] = 1
            err += float(((out - target) ** 2).sum().sqrt()) / len(SEQS)
            fp += float((out - target).clamp(min=0).sum()) / len(SEQS)
            act += active[(ep, s)] / nE / len(SEQS)
        rows.append((ep, err, fp, act))
    torch.save(net.state(), f"runs/shtm{'_core' if core else ''}_s{o.get('seed', 1)}.pt")        # выученная сеть — для воспроизведения
    conv = next((ep for ep, e, _, _ in rows if e < 0.01), None)
    for ep, e, f, a in rows:
        if ep % 5 == 0 or ep == episodes:
            print(f"  эпизод {ep:3d}: ошибка {e:.2f}, ложные {f:.2f}, активных в ответе {a:.2f}", flush=True)
    print(f"сходится с эпизода {conv} (авторы 22–30); активных в конце {rows[-1][3]:.2f} (авторы 0.13–0.15) "
          f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
