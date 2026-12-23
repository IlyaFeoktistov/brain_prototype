"""
Шаг 3 переноса e-prop (docs/transfer/EPROP_TRANSFER.md): отдельная кора слов учится предсказывать следующее слово
по записи входа из мозга (упрощение «учёба по записи вместо жизни»: ответ L4 на слово записан одиночно, фраза —
склейка записанных слов; заменить на: учёбу в мозге, флаг зоны).

Вход — спайки клеток плиток L4 ассоциативной коры (tools/eprop_record.py, runs/eprop_rec_s1.pt), шаг 0.5 мс → 1 мс
(спайк в любом из двух полушагов). Сеть — ALIF авторов (brain/eprop.py, random e-prop). Выход — какое слово придёт
следующим (32 слова порта + «тишина» — фраза кончилась); цель стоит в последние WIN мс паузы после слова, до прихода
следующего: ошибка «ожидал − пришло» (softmax − пришедшее слово).

Фразы (экзамен ступени): A → B (кошка мяукает, собака лает, _4 _5, _6 _7) и A → B / A → C по контексту
(_0 рыба _1, _2 рыба _3). Учёба — повторы записи 0..R−2, проверка — последний повтор (другие спайки того же слова).

    PYTHONPATH=. .venv/bin/python tools/eprop_words.py [seed=1] [device=cuda] [iters=1000] [batch=32]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from brain.eprop import Adam, EpropALIF

PHRASES = ["кошка мяукает", "собака лает", "_4 _5", "_6 _7", "_0 рыба _1", "_2 рыба _3"]
LEAD, WIN = 300, 200            # тишина перед фразой (мс); окно цели — последние WIN мс паузы после слова


def load(paths: str):
    """Одна или несколько записей одного мозга через запятую — повторы слов и тишина склеиваются."""

    ds = [torch.load(p) for p in paths.split(",")]
    d = ds[0]
    assert all(x["tiles"] == d["tiles"] and x["base"] == d["base"] for x in ds), "записи разных мозгов"
    vocab = list(d["vocab"]) + [f"w{i}" for i in range(len(d["vocab"]), len(d["tiles"]))]
    to1 = lambda s: s.view(-1, 2, s.shape[-1]).amax(1)                # 0.5 мс → 1 мс
    words = {w: [to1(s) for x in ds for s in x["words"][w]] for w in d["words"]}
    silence = torch.cat([to1(s) for x in ds for s in x["silence"]])
    own = torch.cat([torch.full((n,), i) for i, n in enumerate(d["tiles"])])
    return vocab, words, silence, own


def psth(segs, reps, own, bin_ms=5):
    """Частота плитки по времени [T, плитки] (доля спайков за 1 мс) — по учебным повторам и клеткам плитки, бины bin_ms."""

    st = torch.stack([segs[r] for r in reps]).float().mean(0)          # [T, C]
    n_t = own.max() + 1
    tile = torch.zeros(st.shape[0], int(n_t)).index_add_(1, own, st) / torch.bincount(own).float()
    T = tile.shape[0] // bin_ms * bin_ms
    tile[:T] = tile[:T].view(-1, bin_ms, tile.shape[1]).mean(1).repeat_interleave(bin_ms, 0)
    return tile


def cell_gain(words, silence, reps, own):
    """
    Множитель клетки: её частота по учебной записи (все слова учебных повторов + тишина) / средняя её плитки. В тишине
    909 из 1631 клеток молчат, 10% клеток дают 56% спайков, частоты клеток в плитке устойчивы между повторами
    (корр. 0.65) — без множителя сеть учится на клетках, которые в жизни молчат (23.12: пересборка 32 Гц, запись 6 Гц).
    """

    tot = silence.float().sum(0) + sum(segs[r].float().sum(0) for segs in words.values() for r in reps)
    tile = torch.zeros(int(own.max()) + 1).index_add_(0, own, tot) / torch.bincount(own).float()
    return tot / tile[own].clamp(min=1e-9)


def resample(rng, rate, own, gain):
    """
    Новые спайки клеток L4 по Пуассону: ход плитки во времени × множитель клетки (упрощение уровня данных: клетка =
    пуассоновский источник; точное время спайков и их согласованность выброшены, характер клетки — сохранён). Иначе кора запоминает сами спайки
    двух записанных повторов (23.12: учебная запись 0.93 против проверочной 0.45, смешивание повторов по клеткам — то же).
    """

    p = (rate[:, own] * gain).clamp(max=1.0)
    g = torch.Generator(device=p.device).manual_seed(int(rng.randint(2 ** 31)))   # на устройстве данных (GPU)
    return (torch.rand(p.shape, generator=g, device=p.device) < p).to(torch.uint8)


def mix(rng, segs, reps, jitter):
    """
    Слово из записи. Учёба (jitter > 0): каждая клетка L4 берёт свой ряд спайков из случайного учебного повтора, весь
    отрезок сдвинут на ±jitter мс — спайки настоящие, но сочетание новое (с двумя повторами кора иначе запоминает
    сами спайки: 23.12 учебная запись 0.93 против проверочной 0.45). Проверка (jitter 0, один повтор) — запись как есть.
    """

    if jitter == 0 and len(reps) == 1:
        return segs[reps[0]]
    st = torch.stack([segs[r] for r in reps])                          # [R, T, C]
    pick = torch.from_numpy(rng.randint(len(reps), size=st.shape[2])).to(st.device)
    out = st[pick, :, torch.arange(st.shape[2], device=st.device)].T   # [T, C]
    if jitter:
        out = torch.roll(out, int(rng.randint(-jitter, jitter + 1)), 0)
    return out


def batch(rng, phrases, words, silence, reps, n_word, B, dev, jitter=0, rates=None, own=None, gain=None, real_frac=0.0,
          label_silence=False, n_phr=1, gap=(300, 1500), last=None):
    """
    Пачка: тишина LEAD мс, затем n_phr фраз подряд с паузами gap мс (случайно) — кора живёт непрерывно, как зона в
    мозге: адаптация ALIF (τ 2 с) несёт след прошлой фразы через паузу (23.12: с нулевого состояния на стенде 0.93,
    в мозге 0.57). Слово — сегмент записи (звучит 200 мс, пауза 400 мс); цель — следующее слово в последние WIN мс
    паузы. Последняя фраза пачки — из phrases (по кругу), прежние — случайные. Возвращает x, y, виды последней фразы,
    начала последней фразы (шаг).
    """

    seg = next(iter(words.values()))[0].shape[0]
    L = max(len(p) for p in phrases)
    T = LEAD + n_phr * L * seg + (n_phr - 1) * gap[1]
    x = torch.zeros(B, T, silence.shape[1], dtype=torch.uint8, device=silence.device)
    y = torch.full((B, T), -1, dtype=torch.long)
    kinds = rng.randint(len(phrases), size=B) if last is None else np.full(B, last)
    starts = []
    if silence.shape[0] <= T:                                           # короткая запись тишины — по кругу
        silence = silence.repeat(T // silence.shape[0] + 2, 1)
    for b, k in enumerate(kinds):
        s0 = rng.randint(silence.shape[0] - T)
        x[b] = silence[s0:s0 + T]                                       # фон тишины, паузы и хвост
        t = LEAD
        seq = [int(rng.randint(len(phrases))) for _ in range(n_phr - 1)] + [int(k)]
        for j, kk in enumerate(seq):
            if label_silence:
                # Тишина перед фразой — цель «тишина» в окне WIN, как у прочих окон: иначе в покое кора «ждёт» слово
                # (23.12, зерно 2: логит слова в тишине до 3.0 при 3.8 у верного ожидания). Вся тишина целью
                # перетягивает учёбу: 0.43 — всегда «тишина» (23.12).
                y[b, t - WIN:t] = n_word
            if j == len(seq) - 1:
                starts.append(t)
            for i, w in enumerate(phrases[kk]):
                t0 = t + i * seg
                use_rs = rates is not None and (real_frac == 0 or rng.rand() >= real_frac)
                x[b, t0:t0 + seg] = (resample(rng, rates[w][rng.randint(len(rates[w]))], own, gain) if use_rs
                                     else mix(rng, words[w], reps, jitter))
                nxt = phrases[kk][i + 1] if i + 1 < len(phrases[kk]) else n_word   # n_word — «тишина»
                y[b, t0 + seg - WIN:t0 + seg] = nxt
            t += len(phrases[kk]) * seg + (rng.randint(gap[0], gap[1] + 1) if j < len(seq) - 1 else 0)
    return x.to(dev), y.to(dev), kinds, starts


def live_windows(y):
    """Окна с целью в метках потока [T]: (конец, цель) — по сплошным отрезкам одной метки."""

    yy = y.tolist()
    out, t = [], 0
    while t < len(yy):
        if yy[t] < 0:
            t += 1
            continue
        e = t
        while e < len(yy) and yy[e] == yy[t]:
            e += 1
        out.append((e, yy[t]))
        t = e
    return out


def live_exam(net, streams, dev):
    """
    Живые потоки из мозга (tools/eprop_brain.py keep=) подряд без сброса, как живёт зона в мозге: прогон дважды,
    счёт по второму (состояние прогрето). Возвращает (доля верных окон со словом, их число, доля верных окон «тишина»).
    """

    xs = torch.cat([x for x, _ in streams]).to(dev)
    x = torch.cat([xs, xs])[None]
    lo, _, _ = net.run_sum(x, torch.full((1, x.shape[1]), -1, device=dev), learn=False)
    t, nw = len(xs), net.n_out - 1
    word, sil = [], []
    for xi, y in streams:
        for e, c in live_windows(y):
            (sil if c == nw else word).append(int(lo[0, t + e - WIN:t + e].mean(0).argmax()) == c)
        t += len(xi)
    return float(np.mean(word)), len(word), float(np.mean(sil))


def exam(net, phrases, names, words, silence, rep, n_word, dev, rng, n=8, rates=None, own=None, gain=None, n_phr=1):
    """По каждой фразе n проб (перед ней n_phr − 1 случайных фраз): доля окон, где ожидание = следующее слово.
    Все пробы — одной пачкой (один прогон сети)."""

    seg = next(iter(words.values()))[0].shape[0]
    got = [batch(rng, phrases, words, silence, [rep], n_word, 1, dev, rates=rates, own=own, gain=gain,
                 n_phr=n_phr, last=k) for k in range(len(phrases)) for _ in range(n)]
    x, y = torch.cat([g[0] for g in got]), torch.cat([g[1] for g in got])
    st = [g[3][0] for g in got]
    lo, _, _ = net.run_sum(x, y, learn=False)
    rows, ok_all = [], []
    for k, p in enumerate(phrases):
        js = range(k * n, (k + 1) * n)
        ok, preds = [], []
        for i in range(len(p)):
            ends = [st[j] + i * seg + seg for j in js]
            win = torch.stack([lo[j, e - WIN:e].mean(0) for j, e in zip(js, ends)])
            pred = win.argmax(-1)
            tgt = torch.stack([y[j, e - 1] for j, e in zip(js, ends)])
            ok.append(float((pred == tgt).float().mean()))
            preds.append(names[int(pred.mode().values)])
        ok_all += ok
        rows.append(" ".join(names[w] for w in p) + ": " + " ".join(f"{v:.2f}" for v in ok)
                    + "   ждёт: " + " ".join(preds))
    return float(np.mean(ok_all)), rows


def main() -> None:
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    seed = int(o.get("seed", 1))
    dev = o.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.set_num_threads(int(o.get("threads", 2)))
    rng = np.random.RandomState(seed)
    rng_exam = np.random.RandomState(1000 + seed)                   # проверка не сбивает поток учёбы
    vocab, words, silence, own = load(o.get("rec", "runs/eprop_rec_s1.pt"))
    n_reps = len(words[0])
    train = list(range(max(n_reps - 1, 1)))
    test = n_reps - 1
    names = vocab + ["тишина"]
    n_phr = int(o.get("stream", 2))              # фраз в пробе подряд (кора живёт непрерывно, как в мозге)
    data = o.get("data", "tile_rep")
    if data == "poisson":                         # сглаженный ход плитки, средний по учебным повторам (бины 5 мс)
        rates = {w: [psth(segs, train, own)] for w, segs in words.items()}
    elif data == "tile_rep":
        # Ход плитки одного учебного повтора с шагом 1 мс: общие всплески плитки сохранены (в записи разброс счёта
        # плитки за 1 мс 1.5 × среднего против 1.1 у Пуассона), какие клетки стреляют — заново. С гладким ходом
        # (poisson) 23.12: потеря учёбы 0.16, а на записи 0.41–0.82.
        rates = {w: [psth(segs, [r], own, bin_ms=1) for r in train] for w, segs in words.items()}
    else:
        rates = None
    # Доля слов на настоящих спайках (клетки смешаны по учебным повторам, сдвиг ±jitter): одна пересборка оставляет
    # разрыв «пересборка 0.88 / запись 0.62» (23.12), одни записи — запоминание спайков (0.93 / 0.45).
    gain = cell_gain(words, silence, train, own)
    # Данные — на устройство сети: пересборка и склейка пачки на GPU (на CPU поток из 2 фраз — ~40 с/повтор, 23.12).
    words = {w: [sg.to(dev) for sg in segs] for w, segs in words.items()}
    silence, own, gain = silence.to(dev), own.to(dev), gain.to(dev)
    if rates is not None:
        rates = {w: [r.to(dev) for r in rs] for w, rs in rates.items()}
    phrases = [[vocab.index(w) for w in p.split()] for p in PHRASES]
    n_word = len(vocab)
    nr = int(o.get("n_rec", 200))
    net = EpropALIF(silence.shape[1], nr // 2, nr // 2, n_word + 1, seed, device=dev,
                    feedback=o.get("feedback", "random"))
    # Начальный масштаб входа: у авторов 40 входов по 40 Гц, здесь 1631 клетка L4 по 1.4 Гц (тишина) — веса 1/√n_in
    # сеть не будят (0 Гц); ×2.5 даёт ~10 Гц покоя = цель регуляризации частоты авторов (замер 23.12: ×2 → 5, ×3 → 18 Гц).
    net.w_in *= float(o.get("in_scale", 2.5))
    live_tr, live_te = [], []
    if "live_train" in o:
        # Живые потоки мозга (вход L4 при включённой зоне — с петлёй «ожидание → L2/3 → L4»): часть пачки учёбы, последние
        # live_hold — проверка. Запись L4 одиночных слов не знает, как живой мозг отвечает на слово в потоке
        # (23.12: стенд 0.96, живой вход 0.86/0.71, в мозге 0.71/0.86).
        ls = torch.load(o["live_train"])
        hold = int(o.get("live_hold", 6))
        live_tr, live_te = ls[:-hold], ls[-hold:]
        print(f"живые потоки: учёба {len(live_tr)}, проверка {len(live_te)}", flush=True)
    if "init" in o:                              # продолжение учёбы с сохранённой коры (Adam — заново)
        d = torch.load(o["init"])
        net.w_in, net.w_rec, net.w_out, net.B = (d[k].to(dev).clone() for k in ("w_in", "w_rec", "w_out", "B"))
    opt = Adam({"in": net.w_in, "rec": net.w_rec, "out": net.w_out}, lr=float(o.get("lr", 0.005)))
    B, t0 = int(o.get("batch", 32)), time.time()
    if "eval" in o:                              # проверка сохранённой коры: n проб на фразу на проверочном повторе
        d = torch.load(o["eval"])
        net.w_in, net.w_rec, net.w_out, net.B = (d[k].to(dev) for k in ("w_in", "w_rec", "w_out", "B"))
        acc, rows = exam(net, phrases, names, words, silence, test, n_word, dev, rng_exam, n=int(o.get("n", 32)),
                         n_phr=n_phr)
        print(f"{o['eval']} (повтор учёбы {d.get('iter', '?')}): ожидание верно {acc:.2f} на повторе {test}")
        if "live" in o:
            # Живой вход L4 из мозга (tools/eprop_brain.py live=1): фразы подряд одним потоком, состояние не сбрасывается.
            live = torch.load(o["live"])
            to1 = lambda a: a[: len(a) // 2 * 2].view(-1, 2, a.shape[-1]).amax(1)
            xs, wins = [], []
            t = 0
            for p, rec in live:
                x1 = to1(rec)
                ws = [vocab.index(q) for q in p.split()]
                for i in range(len(ws)):
                    e = t + LEAD + (i + 1) * 600
                    wins.append((e, ws[i + 1] if i + 1 < len(ws) else n_word, p))
                xs.append(x1)
                t += len(x1)
            x = torch.cat(xs)[None].to(dev)
            lo, _, _ = net.run_sum(x, torch.full((1, x.shape[1]), -1, device=dev), learn=False)
            ok = [int(lo[0, e - WIN:e].mean(0).argmax()) == nxt for e, nxt, _ in wins]
            print(f"живой вход L4 ({len(live)} фраз подряд): ожидание верно {np.mean(ok):.2f} ({len(ok)} окон)")
        for r in rows:
            print("   " + r)
        return
    if o.get("check") == "1":                     # градиент после прогона = онлайн-e-prop (brain/eprop.py run)
        x, y, _, _ = batch(rng, phrases, words, silence, train, n_word, 3, dev)
        _, z1, g1 = net.run(x.float(), 0, y)
        _, z2, g2 = net.run_sum(x, y)
        print(f"спайки совпали: {bool((z1 == z2).all())}, частота {float(z1.mean()) * 1000:.1f} Гц")
        for k in g1:
            print(f"градиент {k}: макс. отн. расхождение {float((g1[k] - g2[k]).abs().max() / g1[k].abs().max()):.2e}")
        return
    print(f"вход {silence.shape[1]} клеток L4, повторов записи {n_reps} (учёба {train}, проверка {test}), "
          f"сеть {nr} ALIF, {dev}", flush=True)
    ce_hist = []
    carry_state = None
    for it in range(int(o.get("iters", 1000)) + 1):
        if it % int(o.get("exam_every", 50)) == 0:
            acc, rows = exam(net, phrases, names, words, silence, test, n_word, dev, rng_exam, n_phr=n_phr)
            acc_tr, _ = exam(net, phrases, names, words, silence, train[0], n_word, dev, rng_exam, n=4, n_phr=n_phr)
            acc_rs = (exam(net, phrases, names, words, silence, train[0], n_word, dev, rng_exam, n=4, rates=rates, own=own, n_phr=n_phr,
                           gain=gain)[0] if rates is not None else float("nan"))
            lv = (" живые подряд: слова {:.2f} ({} окон), тишина {:.2f}; учебные слова {:.2f}".format(
                *live_exam(net, live_te, dev), live_exam(net, live_tr, dev)[0]) if live_te else "")
            print(f"повтор {it}: ожидание верно {acc:.2f} (на учебной записи {acc_tr:.2f}, на пересборке {acc_rs:.2f})"
                  f"{lv} [{time.time() - t0:.0f} с]", flush=True)
            if it % 100 == 0:
                torch.save({"w_in": net.w_in, "w_rec": net.w_rec, "w_out": net.w_out, "B": net.B, "phrases": PHRASES,
                            "iter": it}, f"runs/eprop_words_s{seed}{o.get('tag', '')}.pt")
                for r in rows:
                    print("   " + r, flush=True)
            if acc >= float(o.get("stop", 0.95)):
                print(f"ГОТОВО на повторе {it}", flush=True)
                for r in rows:
                    print("   " + r, flush=True)
                break
        x, y, _, _ = batch(rng, phrases, words, silence, train, n_word, B, dev, jitter=int(o.get("jitter", 5)), n_phr=n_phr,
                         rates=rates, own=own, gain=gain, real_frac=float(o.get("real", 0.5)),
                         label_silence=o.get("silence", "1") == "1")
        if live_tr:
            # Доля пачки — живые потоки (целиком, со своими метками; длина ≤ потока стенда, хвост — тишина без цели).
            k = int(round(B * float(o.get("live_frac", 0.25))))
            for j, i in enumerate(rng.randint(len(live_tr), size=k)):
                xi, yi = live_tr[i]
                n = min(len(xi), x.shape[1])
                x[j], y[j] = 0, -1
                x[j, :n], y[j, :n] = xi[:n].to(dev), yi[:n].to(dev)
        # carry=1: каждое место пачки — непрерывная жизнь коры (состояние переходит из пачки в пачку), как зона в
        # мозге. С нуля (23.12): живые потоки с нулевого состояния — слова 0.94, те же подряд — 0.65 (адаптация τ 2 с
        # копится, сеть 15–17 Гц против 10 Гц цели).
        lo, z, g = net.run_sum(x, y, state=carry_state)
        if o.get("carry", "0") == "1":
            carry_state = net.last_state
        m = y >= 0
        ce = float(torch.nn.functional.cross_entropy(lo[m], y[m]))
        ce_hist.append(ce)
        if it % 5 == 0:
            print(f"   учёба {it}: потеря {np.mean(ce_hist[-5:]):.3f}, |g| in {float(g['in'].abs().mean()):.1e} "
                  f"rec {float(g['rec'].abs().mean()):.1e} out {float(g['out'].abs().mean()):.1e}", flush=True)
        opt.step(g)
        if it % 25 == 0:
            print(f"   частота сети {float(z.mean()) * 1000:.1f} Гц", flush=True)
    torch.save({"w_in": net.w_in, "w_rec": net.w_rec, "w_out": net.w_out, "B": net.B, "phrases": PHRASES, "iter": it},
               f"runs/eprop_words_s{seed}{o.get('tag', '')}.pt")


if __name__ == "__main__":
    main()
