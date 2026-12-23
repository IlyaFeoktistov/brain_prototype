"""
Шаг 4а переноса e-prop: кора слов зоной в мозге (cfg.eprop_cortex, brain/eprop_zone.py) поверх обученного мозга
(Mind.load_extended), веса — из учёбы по записи. Мозг не учится, самослышание выключено.

Меры (по каждому предъявлению):
- ожидание зоны (argmax выхода в конце паузы после слова) = следующее слово — сверка со стендом (tools/eprop_words.py);
- L2/3 плитки ожидаемого слова в последние 200 мс паузы (до его звучания) против прочих плиток; контроль — тот же
  мозг с выходом зоны 0 мВ (out=0 в том же прогоне, по очереди);
- тишина: частота L2/3 плиток в покое с выходом и без.

    PYTHONPATH=. .venv/bin/python tools/eprop_brain.py [base=runs/learned_s1_ec3swr.pt] [weights=...] [out_mv=1] [reps=3]
        [learn=N lr=0.001 save=...] [keep=живые.pt measure=0]  — сначала N потоков доучивания в мозге (шаг 4б), потом замер
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from brain.lkd_memory import word_tiles
from brain.mind import Mind
from brain.server import WordsLife

sys.path.insert(0, "tools")
from eprop_words import PHRASES  # noqa: E402

WIN = 200.0


def eprop_configure(o: dict):
    """Правка конфига для Mind.load_extended: зона e-prop поверх обученного мозга (веса o['weights'])."""

    def configure(cfg):
        # Зона e-prop — 200 клеток вне колонок: бюджет коры (размер − ядра) не должен измениться, иначе прежние зоны
        # соберутся другого размера и выученное не перенести.
        import copy

        from brain import anatomy

        if cfg.only_areas:
            cfg.only_areas = tuple(cfg.only_areas) + ("eprop",)
        cfg.eprop_cortex = True
        # 200 E + места I зоны (минимум 2) — столько прибавить к размеру (сдвиг коры на 2 клетки меняет плитки).
        full = copy.copy(cfg)
        full.areas, full.pathways = (), ()
        anatomy.apply(full)
        cfg.size = str(int(cfg.total_neurons) + anatomy.area_sizes(full)["eprop"])
        cfg.eprop_weights = o.get("weights", cfg.eprop_weights)
        cfg.eprop_out_mv = float(o.get("out_mv", 1.0))

    return configure


def main() -> None:
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    t0 = time.time()

    mind = Mind.load_extended(o.get("base", "runs/learned_s1_ec3swr.pt"), eprop_configure(o))
    mind.cfg.autosave = False
    mind.cfg.self_hearing = False
    b = mind.brain
    b.plasticity = False
    life = WordsLife(mind)
    zone = b.circuits["eprop"]
    out_mv = float(zone.out_mv)
    l23 = word_tiles(b, "L23")
    n_w = len(l23)
    tile_of = torch.cat([torch.full((len(t),), w) for w, t in enumerate(l23)])
    tile_n = torch.bincount(tile_of).float()
    b.record_start(torch.cat(l23), 5000.0)
    dt = mind.cfg.dt_ms
    print(f"мозг + зона eprop: {b.n} клеток, L2/3 плиток {len(tile_of)}, выход {out_mv} мВ [{time.time() - t0:.0f} с]",
          flush=True)

    def tile_hz(seg):                                     # [шаги, клетки] → Гц по плиткам
        return torch.zeros(n_w).index_add_(0, tile_of, seg.float().sum(0).cpu()) / tile_n / (len(seg) * dt / 1000)

    life._observe(100.0)
    b.record_take()
    if o.get("live") == "1":
        # Живой вход L4 во время фраз (как в опыте ниже) — для сравнения с записью и прогона стендом.
        l4 = torch.cat(word_tiles(b, "L4"))
        b.record_start(l4, 8000.0)
        vocab_ = life.vocab + [f"w{i}" for i in range(len(life.vocab), len(l23))]
        out = []
        for rep in range(int(o.get("reps", 3))):
            for p in PHRASES:
                b.record_take()
                life._observe(WordsLife.REST_MS)
                for w in p.split():
                    life._observe(WordsLife.ON_MS, vocab_.index(w))
                    life._observe(WordsLife.OFF_MS - WordsLife.ON_MS)
                out.append((p, b.record_take().cpu()))
                life._observe(WordsLife.REST_MS)
        torch.save(out, "runs/eprop_live_l4.pt")
        print(f"записано {len(out)} фраз → runs/eprop_live_l4.pt [{time.time() - t0:.0f} с]", flush=True)
        return
    if o.get("check") == "1":
        # Сверка зоны в мозге со стендом: вход L4 и спайки зоны пишутся с нулевого состояния зоны, запись входа
        # прогоняется сетью стенда (EpropALIF.run_sum) — спайки должны совпасть.
        from brain.eprop import EpropALIF

        l4 = torch.cat(word_tiles(b, "L4"))
        zc = torch.arange(b.areas["eprop"].E.start, b.areas["eprop"].E.stop, device=b.device)
        b.record_start(torch.cat([l4, zc]), 8000.0)
        life._observe(10.0)
        last = b.record_take()[-1:].cpu()                     # первый шаг зоны после обнуления видит спайки этого шага
        for k in ("v_state", "b", "z", "r", "fz", "acc", "tick"):
            getattr(zone, k).zero_()
        life._observe(300.0)
        for w in (0, 14, 1, 20):
            life._observe(WordsLife.ON_MS, w)
            life._observe(WordsLife.OFF_MS - WordsLife.ON_MS)
        rec = b.record_take().cpu()
        n = zone.net
        net = EpropALIF(len(l4), n.n_rec // 2, n.n_rec // 2, n.n_out, 0)
        net.w_in, net.w_rec, net.w_out, net.B = (t.cpu() for t in (n.w_in, n.w_rec, n.w_out, n.B))
        # Зона на шаге мозга k видит спайки шага k − 1 (выход зон — до обновления спайков мозга): вход шага сети m —
        # шаги мозга 2m − 1 и 2m, спайк зоны шага сети m — на шаге мозга 2m + 1.
        rin = torch.cat([last, rec])[:, :len(l4)]
        m = (len(rec) - 1) // 2
        x = rin[:2 * m].view(m, 2, -1).amax(1).float()
        zb = rec[1:1 + 2 * m, len(l4):].view(m, 2, -1).amax(1).float()
        _, zs, _ = net.run_sum(x[None], torch.full((1, m), -1), learn=False)
        zs = zs[0]
        bad = (zs != zb).any(1)
        first = int(bad.float().argmax()) if bool(bad.any()) else -1
        print(f"сверка: шагов сети {m}, спайков зоны в мозге {int(zb.sum())}, на стенде {int(zs.sum())}, "
              f"несовпавших {int((zs != zb).sum())}, первое расхождение на шаге {first}", flush=True)
        return
    vocab = life.vocab + [f"w{i}" for i in range(len(life.vocab), n_w)]
    names = vocab + ["тишина"]
    phrases = [[vocab.index(w) for w in p.split()] for p in PHRASES]
    rest, on, off = WordsLife.REST_MS, WordsLife.ON_MS, WordsLife.OFF_MS - WordsLife.ON_MS
    if int(o.get("learn", 0)) > 0:
        # Шаг 4б: доучивание зоны в живом мозге. Поток как на стенде (tools/eprop_words.py batch, stream=2): тишина
        # LEAD, две случайные фразы с паузой 300–1500 мс; вход L4 пишется, после потока — шаг e-prop (EpropZone.learn_from).
        from eprop_words import LEAD

        rng = np.random.RandomState(int(o.get("seed", 1)))
        l4 = torch.cat(word_tiles(b, "L4"))
        lr = float(o.get("lr", 0.001))
        seg = int(WordsLife.OFF_MS)
        ces = []
        keep = [] if "keep" in o else None                # живые потоки (вход L4, метки) — для учёбы стенда по записи
        b.record_start(l4, 12000.0)                       # граф шага пересобирается один раз
        for it in range(int(o["learn"])):
            b.record_take()
            y, t = [], 0

            def lab(n, v=-1):
                y.extend([v] * int(n))

            life._observe(float(LEAD - WIN))
            lab(LEAD - WIN)
            for j in range(2):
                p = phrases[rng.randint(len(phrases))]
                if j:
                    g = int(rng.randint(300, 1501))
                    life._observe(float(g - WIN))
                    lab(g - WIN)
                life._observe(float(WIN))
                lab(WIN, n_w)                             # окно перед фразой — цель «тишина», как label_silence
                for i, w in enumerate(p):
                    life._observe(on, w)
                    life._observe(off - WIN)
                    lab(seg - WIN)
                    life._observe(WIN)
                    lab(WIN, p[i + 1] if i + 1 < len(p) else n_w)
            rec = b.record_take()
            x = rec[: len(rec) // 2 * 2].view(-1, 2, rec.shape[-1]).amax(1)    # 0.5 мс → 1 мс, как запись стенда
            yy = torch.tensor(y[: len(x)] + [-1] * max(0, len(x) - len(y)), dtype=torch.long)
            if keep is not None:
                keep.append((x.cpu(), yy))
            if lr > 0:
                ces.append(zone.learn_from(x, yy, lr))
            else:
                ces.append(float("nan"))
            if it % 5 == 4:
                print(f"доучивание {it + 1}: потеря {np.mean(ces[-5:]):.3f} [{time.time() - t0:.0f} с]", flush=True)
        if keep is not None:
            torch.save(keep, o["keep"])
            print(f"записано {len(keep)} потоков → {o['keep']}", flush=True)
            if o.get("measure", "1") == "0":
                return
        b.record_start(torch.cat(l23), 5000.0)
        b.record_take()
        if "save" in o:
            n = zone.net
            torch.save({"w_in": n.w_in, "w_rec": n.w_rec, "w_out": n.w_out, "B": n.B, "phrases": PHRASES,
                        "iter": f"мозг +{o['learn']}"}, o["save"])
    win = int(WIN / dt)
    for mode in (["вкл", "выкл"] if out_mv > 0 else ["выкл"]):
        zone.out_mv.fill_(out_mv if mode == "вкл" else 0.0)
        sil = []
        for _ in range(3):
            b.record_take()
            life._observe(1000.0)
            sil.append(tile_hz(b.record_take()))
        sil = torch.stack(sil)
        print(f"[выход {mode}] тишина: L2/3 плиток {float(sil.mean()):.2f} Гц, самая частая {float(sil.max()):.2f}, "
              f"выход зоны макс {float(zone.expect[:n_w].max()):.2f} [{time.time() - t0:.0f} с]", flush=True)
        ok, ranks, gap, rows = [], [], [], []
        ok_w, ok_s = [], []                               # окна со словом / «тишина» после последнего слова
        for rep in range(int(o.get("reps", 3))):
            for p in phrases:
                life._observe(rest)
                row = []
                for i, w in enumerate(p):
                    b.record_take()
                    life._observe(on, w)
                    life._observe(off - WIN)
                    zone.expect_sum.zero_()
                    zone.expect_n.zero_()
                    life._observe(WIN)                    # окно: среднее выхода за WIN мс до следующего слова, как на стенде
                    seg = b.record_take()
                    nxt = p[i + 1] if i + 1 < len(p) else n_w
                    pred = int((zone.expect_sum / zone.expect_n.clamp(min=1)).argmax())
                    ok.append(pred == nxt)
                    (ok_w if nxt < n_w else ok_s).append(pred == nxt)
                    row.append(names[pred])
                    if nxt < n_w:
                        hz = tile_hz(seg[-win:])
                        others = torch.cat([hz[:nxt], hz[nxt + 1:]])
                        ranks.append(int((others >= hz[nxt]).sum()))
                        gap.append(float(hz[nxt] - others.mean()))
                rows.append(" ".join(names[w] for w in p) + " → ждёт: " + " ".join(row))
                life._observe(rest)
        print(f"[выход {mode}] ожидание зоны верно {np.mean(ok):.2f} ({len(ok)} окон: слова {np.mean(ok_w):.2f} из "
              f"{len(ok_w)}, тишина {np.mean(ok_s):.2f}); L2/3 ожидаемой плитки до "
              f"звучания: первая среди плиток в {np.mean([r == 0 for r in ranks]):.2f}, выше прочих на "
              f"{np.mean(gap):+.2f} Гц (мин {min(gap):+.2f}) [{time.time() - t0:.0f} с]", flush=True)
        for r in rows[:len(phrases)]:
            print("   " + r, flush=True)


if __name__ == "__main__":
    main()
