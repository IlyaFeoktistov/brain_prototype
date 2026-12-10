"""
Эталон: соревновательное обучение спайковой сети Diehl & Cook 2015 (Front Comput Neurosci 9:99,
https://doi.org/10.3389/fncom.2015.00099), перенос построчно по коду авторов (Brian 1,
https://github.com/peter-u-diehl/stdp-mnist, локально ~/.brain/ext/diehl_cook) — до переноса правила на путь
смысловая кора → EC (CHAT_PLAN шаг 5 (в), цикл 24).

Сеть авторов (Diehl&Cook_spiking_MNIST.py, Diehl&Cook_MNIST_random_conn_generator.py):
  - вход 784 пуассона, частота = пиксель / 8 · intensity (intensity 2; если за образ < 5 спайков E — intensity + 1
    и образ заново после покоя 150 мс); образ 350 мс, покой 150 мс; шаг 0.5 мс, Эйлер;
  - E (n_e): dv/dt = ((−65 − v) + ge·(−v) + gi·(−100 − v)) / 100 мс; ge спад 1 мс, gi — 2 мс; порог
    v > θ − 20 + (−52) мВ и timer > 5 мс; сброс v = −65, θ += 0.05 мВ (учёба), timer = 0; рефрактерность 5 мс;
    timer: у Brian 1 «dtimer/dt = 100.0 : ms» — величины в СИ, 100 с за секунду: порог открыт сразу после
    рефрактерности 5 мс (timer=100, по умолчанию); порты на Brian 2 пишут «dtimer/dt = 0.1 : second» — 50 мс (timer=0.1);
    θ спадает с τ 10⁷ мс; θ₀ 20 мВ;
  - I (n_e): dv/dt = ((−60 − v) + ge·(−v) + gi·(−85 − v)) / 10 мс; порог −40, сброс −45, рефрактерность 2 мс;
  - X → E все ко всем, вес U(0, 1)·0.3 + 0.003, задержка U(0, 10) мс на синапс; E → I один к одному 10.4; I → E все,
    кроме своей, 17; задержек E ↔ I нет;
  - STDP X → E (wmin 0, wmax 1): спайк пре (по приходу) — pre = 1, w −= 0.0001·post1; спайк пост — w += 0.01 · pre ·
    post2 (до спайка), post1 = post2 = 1; τ pre 20, post1 20, post2 40 мс. В коде pre = 1 (ближайший сосед), в
    статье «след растёт на 1» — перенос по коду. Следы — ленивые (время последнего события, точная экспонента);
    приход пре (вклад в ge и правило пре) — с задержкой синапса (Brian 1 stdp.py: задержка аксонная — пре после
    задержки, пост сразу);
  - перед каждым образом (учёба) — сумма входных весов каждой E = 78.
Оценка: класс нейрона — по наибольшему среднему ответу; ответ сети — класс с наибольшей средней частотой своих.

Правила: в выложенном коде — «пре и пост» (выше, rule=code); в статье числа 82.9 / 87.0 / 91.9 / 95.0% — степенное
правило (rule=power): на спайк пост Δw = η (x_pre − x_tar)(w_max − w)^μ, след пре растёт на 1 при приходе; η 0.01, x_tar
0.4, μ 0.2, τ пре 20 мс — неиспользуемые в коде параметры авторов (nu_ee_post, STDP_offset, exp_ee_post, tc_pre_ee).

Итог (2026-12-10): веса авторов 400 E — 91.37% (авторы 91.56%); rule=power, 100 E, 40 000 — 82.43% (статья 82.9%) —
контроль воспроизведён; rule=code, 100 E, 40 000 — 65–68% (у авторов чисел нет; около половины нейронов с шумными полями).

Контроли авторов:
  test  — веса авторов (weights/, 400 E), 10 000 тестовых, классы по тем же тестовым (демо readme) → 91.56%;
  train — n_e=100, 40 000 учебных, rule=power, затем классы по учебным и проверка на тестовых → 82.9% (статья).

    .venv/bin/python tools/diehl_cook.py mode=test [n=10000]
    .venv/bin/python tools/diehl_cook.py mode=train n_e=100 rule=power timer=0.1 [n=40000] [assign=10000] [test=10000]
"""

from __future__ import annotations

import gzip
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

REF = Path.home() / ".brain/ext/diehl_cook"
MNIST = Path.home() / ".brain/mnist"
DT = 0.5
STEPS_ON, STEPS_REST = 700, 300
DMAX = 22   # задержки 0–10 мс → 0–20 шагов; приход не раньше следующего шага (+1) — круг буфера 22
NDELAY = 21
QCAP = 200_000   # приходов на слот очереди (входных спайков за шаг × n_e с запасом)


def load_mnist(kind: str) -> tuple[np.ndarray, np.ndarray]:
    pre = "train" if kind == "train" else "t10k"
    with gzip.open(MNIST / f"{pre}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64)
    with gzip.open(MNIST / f"{pre}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    return x, y


def from_list(path: Path, shape: tuple[int, int]) -> np.ndarray:
    a = np.load(path, allow_pickle=True)
    m = np.zeros(shape)
    m[a[:, 0].astype(int), a[:, 1].astype(int)] = a[:, 2]
    return m


@njit(cache=True)
def run_example(rates, W, delay, theta, st, learn, steps_on, steps_rest, seed, timer_rate, power):
    """
    Один образ steps_on шагов с входом rates (Гц) и покой steps_rest без входа. st — состояние (словарь массивов
    упакован в кортеж). Возвращает число спайков E за время образа по нейронам.
    """
    (ve, ge_e, gi_e, timer, ref_e, vi, ge_i, gi_i, ref_i, q_i, q_j, q_n, t_pre, t_post, clock, x_pre) = st
    n_in, n_e = W.shape
    counts = np.zeros(n_e)
    np.random.seed(seed)
    spk_e = np.zeros(n_e, np.bool_)
    spk_i = np.zeros(n_e, np.bool_)
    for s in range(steps_on + steps_rest):
        t = clock[0]
        slot = int(t / DT + 0.5) % DMAX
        # Приход задержанных входов этого шага (очередь синапсов (i, j) на слот): ge_e += w; STDP пре по приходу —
        # pre = 1, w −= 0.0001·post1.
        for m in range(q_n[slot]):
            i = q_i[slot, m]
            j = q_j[slot, m]
            ge_e[j] += W[i, j]
            if learn:
                if power:
                    # Степенное правило статьи: след пре растёт на 1 (x_pre — значение на момент t_pre).
                    x_pre[i, j] = x_pre[i, j] * np.exp(-(t - t_pre[i, j]) / 20.0) + 1.0
                    t_pre[i, j] = t
                else:
                    t_pre[i, j] = t
                    w = W[i, j] - 0.0001 * np.exp(-(t - t_post[j]) / 20.0)
                    W[i, j] = w if w > 0.0 else 0.0
        q_n[slot] = 0
        # Состояние (Эйлер), затем порог и сброс; спайки прошлого шага уже прибавлены в g.
        for j in range(n_e):
            if ref_e[j] > 0.0:
                ve[j] = -65.0
                ref_e[j] -= DT
            else:
                ve[j] += DT * ((-65.0 - ve[j]) + ge_e[j] * (-ve[j]) + gi_e[j] * (-100.0 - ve[j])) / 100.0
            ge_e[j] -= DT * ge_e[j] / 1.0
            gi_e[j] -= DT * gi_e[j] / 2.0
            timer[j] += timer_rate * DT
            if learn:
                theta[j] -= DT * theta[j] / 1e7
            spk_e[j] = ve[j] > theta[j] - 20.0 - 52.0 and timer[j] > 5.0
            if spk_e[j]:
                ve[j] = -65.0
                timer[j] = 0.0
                ref_e[j] = 5.0
                if learn:
                    theta[j] += 0.05
                if s < steps_on:
                    counts[j] += 1
        for j in range(n_e):
            if ref_i[j] > 0.0:
                vi[j] = -45.0
                ref_i[j] -= DT
            else:
                vi[j] += DT * ((-60.0 - vi[j]) + ge_i[j] * (-vi[j]) + gi_i[j] * (-85.0 - vi[j])) / 10.0
            ge_i[j] -= DT * ge_i[j] / 1.0
            gi_i[j] -= DT * gi_i[j] / 2.0
            spk_i[j] = vi[j] > -40.0
            if spk_i[j]:
                vi[j] = -45.0
                ref_i[j] = 2.0
        # Распространение: E → своя I (10.4), I → все E, кроме своей (17).
        n_i_spk = 0
        for j in range(n_e):
            if spk_i[j]:
                n_i_spk += 1
        for j in range(n_e):
            if spk_e[j]:
                ge_i[j] += 10.4
            if n_i_spk > 0:
                gi_e[j] += 17.0 * (n_i_spk - (1 if spk_i[j] else 0))
        # Вход: пуассон; спайк пре — в очередь прихода каждого синапса по его задержке.
        if s < steps_on:
            for i in range(n_in):
                r = rates[i]
                if r > 0.0 and np.random.random() < r * DT / 1000.0:
                    for j in range(n_e):
                        k = (slot + 1 + delay[i, j]) % DMAX
                        m = q_n[k]
                        q_i[k, m] = i
                        q_j[k, m] = j
                        q_n[k] = m + 1
        # STDP пост: w += 0.01 · pre · post2before.
        if learn:
            for j in range(n_e):
                if spk_e[j]:
                    p2 = np.exp(-(t - t_post[j]) / 40.0)
                    for i in range(n_in):
                        dtp = t - t_pre[i, j]
                        if power:
                            # Δw = η (x_pre − x_tar)(w_max − w)^μ: η 0.01, x_tar 0.4, μ 0.2 (nu_ee_post, STDP_offset,
                            # exp_ee_post кода авторов); для всех входов клетки, след без прихода — 0.
                            xp = x_pre[i, j] * np.exp(-dtp / 20.0) if dtp < 1e8 else 0.0
                            room = 1.0 - W[i, j]
                            w = W[i, j] + 0.01 * (xp - 0.4) * (room if room > 0.0 else 0.0) ** 0.2
                            W[i, j] = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
                        elif dtp >= 0.0:
                            w = W[i, j] + 0.01 * np.exp(-dtp / 20.0) * p2
                            W[i, j] = w if w < 1.0 else 1.0
                    t_post[j] = t
        clock[0] = t + DT
    return counts


def new_state(n_in: int, n_e: int):
    return (np.full(n_e, -105.0), np.zeros(n_e), np.zeros(n_e), np.zeros(n_e), np.zeros(n_e),
            np.full(n_e, -100.0), np.zeros(n_e), np.zeros(n_e), np.zeros(n_e),
            np.zeros((DMAX, QCAP), np.int64), np.zeros((DMAX, QCAP), np.int64), np.zeros(DMAX, np.int64),
            np.full((n_in, n_e), -1e9), np.full(n_e, -1e9), np.zeros(1), np.zeros((n_in, n_e)))


POWER = [False]   # rule=power — степенное правило статьи (82.9 / 87.0 / 91.9 / 95.0% получены им)
TIMER_RATE = [100.0]   # мс таймера за мс: Brian 1 в СИ — 100.0 = 100 с/с (порог после рефрактерности 5 мс); порты Brian 2 — 0.1


STATS = {"spikes": 0.0, "repeats": 0, "n": 0, "wins": None}


def present(x, W, delay, theta, st, learn, seed) -> np.ndarray:
    intensity = 2.0
    while True:
        STATS["repeats"] += 1
        if learn:
            W *= 78.0 / W.sum(0, keepdims=True)
        c = run_example(x / 8.0 * intensity, W, delay, theta, st, learn, STEPS_ON, STEPS_REST, seed, TIMER_RATE[0], POWER[0])
        seed += 1
        if c.sum() >= 5:
            STATS["n"] += 1
            STATS["spikes"] += c.sum()
            if STATS["wins"] is None or len(STATS["wins"]) != len(c):
                STATS["wins"] = np.zeros(len(c))
            STATS["wins"][c.argmax()] += 1
            return c
        intensity += 1.0


def assign(resp: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rate = np.stack([resp[labels == k].mean(0) if (labels == k).any() else np.zeros(resp.shape[1])
                     for k in range(10)])
    return rate.argmax(0)


def predict(resp: np.ndarray, cls: np.ndarray) -> np.ndarray:
    s = np.stack([resp[:, cls == k].mean(1) if (cls == k).any() else np.zeros(len(resp)) for k in range(10)], 1)
    return s.argmax(1)


def responses(x, W, delay, theta, st, seed, tag):
    out = np.zeros((len(x), W.shape[1]))
    t0 = time.time()
    for k in range(len(x)):
        out[k] = present(x[k], W, delay, theta, st, False, seed + 7919 * k)
        if (k + 1) % 2000 == 0:
            print(f"  {tag}: {k + 1}/{len(x)} [{time.time() - t0:.0f} с]", flush=True)
    return out


def main(o: dict) -> None:
    seed = int(o.get("seed", 0))
    rng = np.random.default_rng(seed)
    mode = o.get("mode", "test")
    TIMER_RATE[0] = float(o.get("timer", 100.0))
    POWER[0] = o.get("rule", "code") == "power"
    xt, yt = load_mnist("test")
    if mode == "test":
        n_e = 400
        W = from_list(REF / "weights/XeAe.npy", (784, n_e))
        theta = np.load(REF / "weights/theta_A.npy") * 1000.0      # В → мВ
        delay = rng.integers(0, NDELAY, size=(784, n_e))
        st = new_state(784, n_e)
        n = int(o.get("n", 10000))
        resp = responses(xt[:n], W, delay, theta, st, seed, "тест")
        cls = assign(resp, yt[:n])   # как демо readme: классы по тем же тестовым
        acc = (predict(resp, cls) == yt[:n]).mean()
        print(f"веса авторов, {n} тестовых: точность {100 * acc:.2f}% (авторы 91.56%); спайков E на образ "
              f"{resp.sum(1).mean():.1f}", flush=True)
        return
    n_e = int(o.get("n_e", 100))
    x, y = load_mnist("train")
    W = rng.random((784, n_e)) * 0.3 + 0.003     # (U + 0.01) · 0.3 у авторов
    theta = np.full(n_e, 20.0)
    delay = rng.integers(0, NDELAY, size=(784, n_e))
    st = new_state(784, n_e)
    n = int(o.get("n", 40000))
    t0 = time.time()
    order = np.arange(n) % 60000
    for k in range(n):
        present(x[order[k]], W, delay, theta, st, True, seed + 104729 * k)
        if (k + 1) % 1000 == 0:
            w = STATS["wins"]
            print(f"учёба {k + 1}/{n} [{time.time() - t0:.0f} с]; θ среднее {theta.mean():.2f} мВ, "
                  f"вес макс {W.max():.2f}; спайков E на образ {STATS['spikes'] / STATS['n']:.1f}, предъявлений на "
                  f"образ {STATS['repeats'] / STATS['n']:.2f}, победителей {int((w > 0).sum())} (у лучшего "
                  f"{w.max() / w.sum():.2f})", flush=True)
            STATS.update(spikes=0.0, repeats=0, n=0, wins=None)
    np.savez(o.get("out", f"runs/diehl_cook_{n_e}_{n}.npz"), W=W, theta=theta)
    na, nt = int(o.get("assign", 10000)), int(o.get("test", 10000))
    ra = responses(x[:na], W, delay, theta, st, seed + 1, "классы")
    cls = assign(ra, y[:na])
    rt = responses(xt[:nt], W, delay, theta, st, seed + 2, "тест")
    acc = (predict(rt, cls) == yt[:nt]).mean()
    print(f"n_e {n_e}, учёба {n}: точность {100 * acc:.2f}% на {nt} тестовых (классы по {na} учебным); "
          f"классов у нейронов {np.bincount(cls, minlength=10).tolist()}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
