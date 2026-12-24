"""
Где теряется порядок речи (ISSUES 63): на вопрос «кошка» рот говорит «мяукает кошка», а учили «кошка мяукает».
Тот же чат, что в экзамене возраста (tools/age_exam.py, WordsLife.reply), но по окнам 50 мс (кусок, после которого
обновляется рот) пишутся звенья речевого пути для слов пары: кора L2/3 плитки → SNr канала (провал = ворота открыты)
→ таламус VA/VLa канала → моторная плитка L2/3 → команда рта (сглаженная, Гц). По каждому предъявлению — время
первого перехода звена за порог для вопроса и для партнёра: какое звено первым ставит партнёра раньше эха.

    PYTHONPATH=. .venv/bin/python tools/order_trace.py [brain=runs/learned_s1_ec3swr.pt] [eprop=веса] [asks=1]
        [pairs=кошка:мяукает,собака:лает] [plot=runs/order_trace.png]
"""

from __future__ import annotations

import sys

import torch

from brain.lkd_memory import word_tiles
from brain.mind import Mind
from brain.server import WordsLife


def main(o: dict) -> None:
    if "eprop" in o:
        sys.path.insert(0, "tools")
        from eprop_brain import eprop_configure

        mind = Mind.load_extended(o.get("brain", "runs/learned_s1_ec3swr.pt"), eprop_configure({"weights": o["eprop"]}))
    else:
        mind = Mind.load(o.get("brain", "runs/learned_s1_ec3swr.pt"))
    mind.cfg.autosave = False
    if o.get("queue") == "1":
        from brain.speech_queue import attach

        attach(mind.brain, recall=o.get("recall") == "1", wm=o.get("wm") == "1")  # очередь речи GODIVA
        if o.get("turn") == "0":
            mind.brain.circuits["bg_pfc"].queue.TURN_THR = -1e9      # абляция ворот хода
            mind.brain.recompile()
    b = mind.brain
    life = WordsLife(mind)
    mouth = life.murmur.mouth
    l23 = word_tiles(b, "L23")
    mt = mouth.tiles
    snr0, n_snr = b.areas["bg_pfc"].E.start, b.areas["bg_pfc"].E.size
    th0, n_th = b.areas["thalamus"].E.start, b.areas["thalamus"].E.size
    n_ch = len(l23)
    dev = b.device
    snr_idx = [snr0 + torch.arange(w, n_snr, n_ch, device=dev) for w in range(n_ch)]
    th_idx = [th0 + torch.arange(w, n_th, n_ch, device=dev) for w in range(n_ch)]
    ep = b.areas.get("eprop")
    zb = b.circuits["bg_pfc"]
    ia = b.areas["bg_pfc"].I.start
    pops = {q: torch.arange(ia + a, ia + z, device=dev) for q, (a, z) in zb.net.off.items() if q != "SN"}
    pops["SN"] = torch.arange(snr0, snr0 + n_snr, device=dev)
    pop_tr: list[dict] = []
    m1a, m1z = zb.net.off["M1"]
    d1_idx = [ia + torch.arange(m1a + w, m1z, n_ch, device=dev) for w in range(n_ch)]

    trace: list[dict] = []
    orig_update = mouth.update

    def spy(rates, ms):
        orig_update(rates, ms)
        trace.append({"cx": [float(rates[t].mean()) for t in l23], "snr": [float(rates[i].mean()) for i in snr_idx],
                      "th": [float(rates[i].mean()) for i in th_idx], "mot": [float(rates[t].mean()) for t in mt],
                      "hz": mouth.hz.tolist()})
        q = zb.queue
        if q is not None:
            trace[-1]["qp"], trace[-1]["qc"] = q.p.tolist(), q.c.tolist()
            trace[-1]["hip"] = (q.mem_hz.tolist() + [0.0] * n_ch)[:n_ch] if q.mem_cells is not None else [0.0] * n_ch
            trace[-1]["gate"] = [float(q._turn_gate())] * n_ch
        pop_tr.append({q: float(rates[i].mean()) for q, i in pops.items()})
        pop_tr[-1]["d1"] = [float(rates[i].mean()) for i in d1_idx]

    mouth.update = spy
    for _ in range(30):
        life.live(100.0)
    pairs = [tuple(p.split(":")) for p in o.get("pairs", "кошка:мяукает,собака:лает").split(",")]
    if int(o.get("teach", 0)) and zb.queue is not None:
        # Учить только рисунок очереди (outstar CA3 → план): слова пар по очереди, как при чтении, граница 3 с;
        # остальной мозг без пластичности.
        zb.queue.encode_override = True
        for _ in range(int(o["teach"])):
            for x, y in pairs:
                ix, iy = life.vocab.index(x), life.vocab.index(y)
                q = zb.queue
                life._hear(ix)
                top = sorted(range(n_ch), key=lambda w: -float(q.p[w]))[:4]
                print("    после 1-го, план (верх 4): " + ", ".join(
                    f"{life.vocab[w] if w < len(life.vocab) else w} {float(q.p[w]):.2f}" for w in top)
                      + "; L4 (верх 4): " + ", ".join(f"{life.vocab[w] if w < len(life.vocab) else w} "
                      f"{float(q.l4_hz[w]):.0f}" for w in sorted(range(n_ch), key=lambda w: -float(q.l4_hz[w]))[:4]),
                      flush=True)
                p1 = (float(q.p[ix]), float(q.p[iy]), float(q.l4_hz[ix]) if q.l4_cells is not None else 0.0)
                life._hear(iy)
                p2 = (float(q.p[ix]), float(q.p[iy]), float(q.mem_hz[ix]), float(q.mem_hz[iy]))
                top = sorted(range(n_ch), key=lambda w: -float(q.p[w]))[:4]
                print("    план целиком (верх 4): " + ", ".join(
                    f"{life.vocab[w] if w < len(life.vocab) else w} {float(q.p[w]):.2f}" for w in top), flush=True)
                print(f"  запись {x} {y}: план после 1-го [{p1[0]:.2f} {p1[1]:.2f}] (L4 {p1[2]:.0f} Гц), после 2-го "
                      f"[{p2[0]:.2f} {p2[1]:.2f}], CA3 групп {p2[2]:.1f}/{p2[3]:.1f} Гц", flush=True)
                ach = zb.queue.ach
                if ach is not None:
                    ach.fill_(0.0)                     # граница события, как в WordsLife.read
                life._observe(life.BOUNDARY_MS)
                if ach is not None:
                    ach.fill_(1.0)
        zb.queue.encode_override = None
        w = zb.queue.w
        for x, y in pairs:
            ix, iy = life.vocab.index(x), life.vocab.index(y)
            print(f"рисунок очереди: {x} → план [{x} {float(w[ix, ix]):.2f}, {y} {float(w[ix, iy]):.2f}]; "
                  f"{y} → план [{x} {float(w[iy, ix]):.2f}, {y} {float(w[iy, iy]):.2f}]", flush=True)
    print(f"каналов {n_ch}, SNr {n_snr} (~{n_snr // n_ch}/канал), таламус {n_th}, плитка моторной {len(mt[0])};"
          f" e-prop {'есть' if ep is not None else 'нет'}", flush=True)
    rest_hz = {k: torch.tensor([r[k] for r in trace]).mean(0) for k in ("cx", "snr", "th", "mot")}
    # Пороги перехода звена: кора/таламус/моторная — фон тишины + 3 Гц; SNr — провал ниже 60% фона канала.
    thr = {"cx": lambda w, x: x > rest_hz["cx"][w] + 3.0, "snr": lambda w, x: x < 0.6 * rest_hz["snr"][w],
           "th": lambda w, x: x > rest_hz["th"][w] + 3.0, "mot": lambda w, x: x > rest_hz["mot"][w] + 3.0,
           "hz": lambda w, x: x > mouth.ON_HZ}
    shots = []
    for _ in range(int(o.get("asks", 1))):
        for x, y in pairs:
            for a, p in ((x, y), (y, x)):
                if o.get("gap") == "1" and zb.queue is not None and zb.queue.ach is not None:
                    # Как в разговоре экзамена: граница события 3 с перед вопросом (план и тема гаснут).
                    zb.queue.ach.fill_(0.0)
                    life.live(3000.0)
                    zb.queue.ach.fill_(1.0)
                trace.clear()
                pop_tr.clear()
                txt = life.reply(a)
                said = next((ln.split(":", 1)[1].strip() for ln in txt.split("\n") if ln.startswith("ответ")), "")
                wa, wp = life.vocab.index(a), life.vocab.index(p)
                first = {}
                for k in thr:
                    for w, nm in ((wa, "вопрос"), (wp, "партнёр")):
                        t = next((i * 50 for i, r in enumerate(trace) if thr[k](w, r[k][w])), None)
                        first[(k, nm)] = t
                shots.append((a, p, said, [dict(r) for r in trace], wa, wp))
                # Время от начала реплики: 0–300 мс покой, 300–500 слово, …1100 конец слова, далее 1500 мс ответа.
                row = " | ".join(f"{k} {first[(k, 'вопрос')]}/{first[(k, 'партнёр')]}" for k in thr)
                print(f"«{a}» → {said}   первый переход, мс (вопрос/партнёр): {row}", flush=True)
                for k_ in range(6, 12):
                    wins = slice(k_, k_ + 2)
                    av = lambda key, src: [sum(r[key][w] for r in src[wins]) / 2 for w in range(n_ch)]
                    cx_, d1_, sn_ = av("cx", trace), av("d1", pop_tr), av("snr", trace)
                    nm = [life.vocab[w] if w < len(life.vocab) else f"#{w}" for w in range(n_ch)]
                    print(f"   окно {k_ * 50}–{k_ * 50 + 100} мс, каналы (кора/D1/SNr): " + "  ".join(
                        f"{nm[w]} {cx_[w]:.0f}/{d1_[w]:.0f}/{sn_[w]:.0f}" for w in range(n_ch)), flush=True)
                for q in pops:
                    print(f"   BG {q:4s}: " + " ".join(f"{r[q]:4.0f}" for r in pop_tr[::2]), flush=True)
                for k in ("cx", "hip", "gate", "qp", "qc", "snr", "th", "mot", "hz") if zb.queue is not None else ("cx", "snr", "th", "mot", "hz"):
                    s = lambda w: " ".join(f"{r[k][w]:4.1f}" if k[0] in "qhg" else f"{r[k][w]:4.0f}" for r in trace[::2])
                    print(f"   {k:3s} {a:8s}: {s(wa)}\n   {k:3s} {p:8s}: {s(wp)}", flush=True)
    if o.get("plot", "runs/order_trace.png"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        keys = ("cx", "hip", "gate", "qp", "qc", "hz") if zb.queue is not None else ("cx", "snr", "th", "mot", "hz")
        fig, ax = plt.subplots(len(keys), len(shots), figsize=(3.2 * len(shots), 2.0 * len(keys)), squeeze=False)
        for j, (a, p, said, tr, wa, wp) in enumerate(shots):
            t = [i * 50 for i in range(len(tr))]
            for i, k in enumerate(keys):
                ax[i][j].plot(t, [r[k][wa] for r in tr], label=f"вопрос {a}")
                ax[i][j].plot(t, [r[k][wp] for r in tr], label=f"партнёр {p}")
                ax[i][j].axvspan(300, 500, color="0.9")
                ax[i][j].axvline(1100, color="0.6", lw=0.5)
                if j == 0:
                    ax[i][j].set_ylabel(k)
            ax[0][j].set_title(f"«{a}» → {said}", fontsize=8)
            ax[0][j].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(o.get("plot", "runs/order_trace.png"), dpi=80)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
