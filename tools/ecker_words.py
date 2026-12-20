"""
Шаг 2 переноса CA3 Ecker (docs/transfer/ECKER_CA3_TRANSFER.md): слова вместо дорожки. Слово — группа PC (как поле
места у авторов), опыт — чат: пары звучат вместе, клетки звучащих слов — пуассон 20 Гц (в поле у авторов), прочие —
0.1 Гц (вне поля). Веса PC → PC — правило авторов (scripts/stdp.py, sym: всё со всем, аддитивно, τ 62.5 мс,
A 4·10⁻³·wmax, wmax 20 нС, начальный 0.1 нС, связи p 0.1, ×0.62). Затем сеть авторов в тишине: рождаются ли события
сами и какие слова в них.

    PYTHONPATH=. .venv/bin/python tools/ecker_words.py [seed=1] [reps=16] [group=125] [ms=10000]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from brain.ecker_ca3 import DT, N_PC, EckerCA3

WORDS = ["кошка", "собака", "рыба", "мяукает", "лает"]
IN_HZ, OUT_HZ = 20.0, 0.1                    # в поле / вне поля (generate_spike_train.py авторов)
TAUP = TAUM = 62.5                           # мс
WMAX = 20.0                                  # нС (2e-8 См)
AP = AM = 4e-3 * WMAX
W_INIT, SCALE, P_CONN = 0.1, 0.62, 0.1


def experience(reps: int, word_ms: float = 1000.0, gap_ms: float = 1000.0) -> list[tuple[float, float, list[int]]]:
    """Опыт (начало, конец, слова): по разу каждое слово, затем пары кошка+мяукает и собака+лает по очереди."""

    ev, t = [], 1000.0
    for w in range(len(WORDS)):
        ev.append((t, t + word_ms, [w])); t += word_ms + gap_ms
    for _ in range(reps):
        for pair in ([0, 3], [1, 4]):
            ev.append((t, t + word_ms, pair)); t += word_ms + gap_ms
    return ev, t + 1000.0


def spikes(ev, t_end: float, groups: list[torch.Tensor], g: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Пуассоновские спайки всех PC: фон 0.1 Гц, клетки звучащих слов 20 Гц; сортированы по времени."""

    ts, ids = [], []
    n_bg = torch.poisson(torch.full((N_PC,), OUT_HZ * t_end / 1000.0), generator=g).long()
    for i in range(N_PC):
        k = int(n_bg[i])
        if k:
            ts.append(torch.rand(k, generator=g).numpy() * t_end); ids.append(np.full(k, i))
    for a, b, ws in ev:
        for w in ws:
            cells = groups[w]
            n = torch.poisson(torch.full((len(cells),), IN_HZ * (b - a) / 1000.0), generator=g).long()
            for c, k in zip(cells.tolist(), n.tolist()):
                if k:
                    ts.append(a + torch.rand(k, generator=g).numpy() * (b - a)); ids.append(np.full(k, c))
    t, i = np.concatenate(ts), np.concatenate(ids)
    o = np.argsort(t, kind="stable")
    # Рефрактерность генератора авторов (helper.refractoriness, 5 мс) — у пуассона 20 Гц почти не влияет; не берём.
    return t[o], i[o]


def stdp(t: np.ndarray, i: np.ndarray, dev: torch.device, g: torch.Generator) -> torch.Tensor:
    """Правило авторов по событиям: пре — A_pre += Ap, w += A_post; пост — A_post += Am, w += A_pre; клип [0, wmax]."""

    mask = (torch.rand(N_PC, N_PC, generator=g) < P_CONN)
    mask.fill_diagonal_(False)
    mask = mask.to(dev)
    W = torch.where(mask, torch.full((N_PC, N_PC), W_INIT, device=dev), torch.zeros(N_PC, N_PC, device=dev))
    a_pre = torch.zeros(N_PC, device=dev)
    a_post = torch.zeros(N_PC, device=dev)
    last = 0.0
    tt = torch.tensor(t, device=dev)
    ii = torch.tensor(i, device=dev)
    # Окно 1 мс: спайки внутри — одно обновление следов (ошибка ≪ τ 62.5 мс).
    edges = np.searchsorted(t, np.arange(0.0, t[-1] + 1.0, 1.0))
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        if a == b:
            continue
        now = float(t[a])
        dec = float(np.exp(-(now - last) / TAUP))
        a_pre.mul_(dec); a_post.mul_(dec); last = now
        cells = ii[a:b]
        # Как пре: строки выстреливших получают A_post (следы постов до прибавки своих спайков).
        W[cells] = torch.where(mask[cells], (W[cells] + a_post).clamp(0.0, WMAX), W[cells])
        a_pre.index_add_(0, cells, torch.full((len(cells),), AP, device=dev))
        # Как пост: столбцы выстреливших получают A_pre (уже со спайками этого окна — порядок Brian «пре, затем пост»).
        W[:, cells] = torch.where(mask[:, cells], (W[:, cells] + a_pre[:, None]).clamp(0.0, WMAX), W[:, cells])
        a_post.index_add_(0, cells, torch.full((len(cells),), AM, device=dev))
    return W * SCALE


def main(o: dict) -> None:
    t0 = time.time()
    seed, reps, gsize, ms = int(o.get("seed", 1)), int(o.get("reps", 16)), int(o.get("group", 125)), float(o.get("ms", 10000))
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N_PC, generator=g)
    groups = [perm[w * gsize:(w + 1) * gsize] for w in range(32)]
    ev, t_end = experience(reps)
    t, i = spikes(ev, t_end, groups, g)
    print(f"опыт {t_end / 1000:.0f} с, спайков {len(t):,} [{time.time() - t0:.0f} с]", flush=True)
    W = stdp(t, i, dev, g)
    if o.get("norm"):
        # Гетеросинаптическая нормировка (Chistiakova et al. 2014, https://doi.org/10.1177/1073858414529829): сумма
        # входа клетки, выросшая выше norm нС, сводится к norm; norm = 225 — средний вход клетки места авторов.
        tot = W.sum(0)
        W = W * (float(o["norm"]) / tot).clamp(max=1.0)[None, :]
    gi = [x.to(dev) for x in groups]

    print(f"вход клетки слова, нС: {float(W[:, gi[0]].sum(0).mean()):.0f} (авторы: клетка места 225)", flush=True)

    def blk(a, b):
        m = W[gi[a]][:, gi[b]]
        return float(m[m > 0].mean())
    print("веса, нС (средний ненулевой): " + ", ".join(
        f"{WORDS[a]}→{WORDS[b]} {blk(a, b):.2f}" for a, b in ((0, 0), (0, 3), (0, 1), (2, 2), (1, 4))) +
          f"; слово→не-слово {float(W[gi[0]][:, perm[32 * gsize:].to(dev)][W[gi[0]][:, perm[32 * gsize:].to(dev)] > 0].mean()):.2f}"
          if 32 * gsize < N_PC else "", flush=True)
    net = EckerCA3(W.to_sparse(), dev, seed)
    steps = int(ms / DT)
    word_of = torch.full((N_PC,), -1, device=dev, dtype=torch.long)
    for w, c in enumerate(gi):
        word_of[c] = w
    counts = torch.zeros(int(ms), 33, device=dev)          # спайки по 1 мс: 32 слова + не-слова
    for k in range(steps):
        sp, _ = net.step()
        idx = sp.nonzero().squeeze(1)
        wv = word_of[idx]
        counts[int(k * DT)].index_add_(0, torch.where(wv < 0, 32, wv), torch.ones(len(idx), device=dev))
    c = counts.cpu().numpy()
    tot = c.sum(1) / N_PC * 1000.0                          # Гц популяции по 1 мс
    print(f"сеть в тишине {ms / 1000:.0f} с: PC {tot.mean():.2f} Гц [{time.time() - t0:.0f} с]", flush=True)
    # События: частота популяции, сглаженная 20 мс, ≥ 2 Гц не короче 260 мс (slice_high_activity авторов) — и
    # короткие (≥ 30 мс), чтобы видеть и малые вспышки.
    sm = np.convolve(tot, np.ones(20) / 20, mode="same")
    hi = sm >= 2.0
    ev_t, k = [], 0
    while k < len(hi):
        if hi[k]:
            a = k
            while k < len(hi) and hi[k]:
                k += 1
            if k - a >= 30:
                ev_t.append((a, k))
        k += 1
    rates = c / np.array([gsize] * 32 + [max(1, N_PC - 32 * gsize)]) * 1000.0
    if ev_t:
        ins = np.array([rates[a:b, [0, 1, 3, 4]].max(1).mean() for a, b in ev_t])
        dur = np.array([b - a for a, b in ev_t])
        print(f"событий ≥ 30 мс: {len(ev_t)} ({len(ev_t) / (ms / 1000):.1f}/с), длительность {dur.mean():.0f} мс, "
              f"клетки группы в событии {ins.mean():.0f} Гц (~{ins.mean() * dur.mean() / 1000:.1f} спайка на событие)",
              flush=True)
    else:
        print("событий нет", flush=True)
    for a, b in ev_t[:30]:
        r = rates[a:b].mean(0)
        top = np.argsort(-r[:32])[:4]
        print(f"  {a:5d}–{b:5d} мс: " + ", ".join(f"{WORDS[w] if w < len(WORDS) else '_' + str(w)} {r[w]:.1f}"
                                                for w in top) + f" | не-слова {r[32]:.1f} Гц", flush=True)
    np.savez(f"runs/ecker_words_s{seed}{o.get('tag', '')}.npz", counts=c, events=np.array(ev_t))


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
