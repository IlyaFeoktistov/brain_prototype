"""
Первый вопрос через чат (тот же код, что в вебе: brain/server.WordsLife.reply) с памятью пар (cfg.pair_memory):
учитель пишет пары «кошка мяукает», «собака лает» (слова по очереди, как в чате), затем спрашивает «кошка»,
«собака» и невыученное слово — печатается, что всплыло после реплики (прибор Murmur).

    PYTHONPATH=. .venv/bin/python tools/pair_chat_check.py [reps=6] [develop=5] [seed=1] [gain=3] [pair1=кошка+мяукает] [only=association,pair_memory]
«+» — слова разом (учитель показывает два сразу); «кошка мяукает» — по очереди, как обычная фраза.
"""

from __future__ import annotations

import sys
import time

import torch

from brain import flags
from brain.config import BrainConfig
from brain.develop import develop
from brain.mind import Mind
from brain.server import WordsLife


def main(o: dict) -> None:
    t0 = time.time()
    cfg = BrainConfig()
    cfg.organs, cfg.seed, cfg.circuit_fp32 = ("words",), int(o.get("seed", 1)), True
    ecker = o.get("mem") == "ecker"                          # CA3 Ecker 2022 со спонтанным повтором (brain/ecker_zone.py)
    ca3 = o.get("mem") in ("ca3", "ecker")                  # память пар на CA3 Kopsick (brain/word_ca3.py) или Ecker
    bg = o.get("bg") == "1"                                # каналы BG — слова (шаг 4, cfg.bg_words)
    flags.configure(cfg, {"small_columns": True, "pair_memory": not ca3, "pair_ca3": ca3 and not ecker,
                          "ca3_ecker": ecker, "bg_words": bg,
                          "bg_hippo": bg and o.get("hippo") == "1" and not ecker,   # с Ecker вспомненное идёт через кору
                          "bg_gpe_snr_diffuse": bg and o.get("diffuse", "1") == "1",
                          "speech_out": bg and o.get("speech") == "1",
                          "bg_channel_scaling": bg and o.get("scale") == "1",
                          "seq_memory": o.get("seq") == "1"})   # seq=1 — память последовательностей слов (порядок)
    cfg.pair_memory_gain = float(o.get("gain", cfg.pair_memory_gain))
    cfg.pair_ca3_gain = float(o.get("ca3_gain", cfg.pair_ca3_gain))
    cfg.bg_channel_rate = o.get("rate", "1") == "1"       # rate=0 — прежний прямой вход плиток в каналы BG
    cfg.self_hearing = o.get("hear") == "1"               # мозг слышит себя: голос рта в порт слов (body.Mouth)
    cfg.efference_copy = o.get("copy") == "1"              # эфферентная копия: вход своего слова глушится, пока рот его говорит
    cfg.efference_gain = float(o.get("copy_gain", cfg.efference_gain))
    cfg.pair_ca3_trace_ms = float(o.get("hold", cfg.pair_ca3_trace_ms))   # τ удержания слова в CA3, мс
    if o.get("compile") == "0":
        cfg.compile_step = False                             # шаг без torch.compile (сверка: не артефакт ли сборки)
    cfg.swr_depression = o.get("swr") == "1"              # острые волны ослабляют синапсы вместо нормировки (rest=мс покоя)
    cfg.ec3_hold = o.get("ec3") == "1"                    # удержание слова EC III (стойкая активность), с mem=ecker
    cfg.pair_ca3_pattern = int(o.get("pattern", 0))         # клеток в образе слова CA3 (0 — доля авторов)
    cfg.ca3_btsp = o.get("btsp") == "1"                    # BTSP в CA3: связывание слов по очереди (окно секунд)
    cfg.btsp_rate = float(o.get("btsp_rate", cfg.btsp_rate))
    cfg.va_current_off = o.get("va") == "0"                # va=0 — без подобранного тока VA (он против GPi)
    if o.get("snr"):
        k_, mv_ = o["snr"].split(":")
        cfg.speech_snr = (int(k_), float(mv_))                 # SNr → VA/VLa: входов и PSP (речевой выход)
    if o.get("only"):
        cfg.only_areas = tuple(o["only"].split(","))         # мозг из зон цепи (ROADMAP «Порядок сборки»)
    # Зона seq — с заданным числом клеток (4832) вычитается из бюджета размера: бюджет больше на неё, прочие зоны прежние.
    cfg.size = str(81000 + (4832 if o.get("seq") == "1" else 0))
    cfg.event_overflow = "warn"
    cfg.save_path = f"runs/pair_chat_s{cfg.seed}.pt"
    # learned=1: мозг после учёбы сохраняется в runs/learned_s<зерно>.pt; есть файл — грузится, учёба пропускается.
    import os
    learned_path = f"runs/learned_s{cfg.seed}{o.get('tag', '')}.pt"
    loaded = o.get("learned") == "1" and os.path.exists(learned_path)
    if o.get("base"):
        # base=<файл>: обученный мозг + зоны этого запуска (флаги и бюджет размера отсюда); учится только новое
        # (learn_new=0 — учится всё). Прежние зоны не переучиваются.
        def extend(c):
            c.seq_memory, c.size, c.only_areas = cfg.seq_memory, cfg.size, cfg.only_areas
        mind = Mind.load_extended(o["base"], extend)
        new_areas = [nm for nm in mind.brain.areas if nm not in __import__("torch").load(
            o["base"], map_location="cpu", weights_only=False, mmap=True)["config"]["only_areas"]]
        if o.get("learn_new", "1") == "1":
            mind.brain.learn_only = set(new_areas)
        print(f"поверх {o['base']}: новые зоны {new_areas}, учится {'только новое' if o.get('learn_new', '1') == '1' else 'всё'}",
              flush=True)
        loaded = False
    else:
        mind = Mind.load(learned_path) if loaded else Mind(cfg)
    mind.cfg.autosave = False
    b = mind.brain
    print(f"{'загружен ' + learned_path if loaded else 'собран'}: {b.n:,} нейронов, зоны {', '.join(b.areas)} "
          f"[{time.time() - t0:.0f} с]", flush=True)
    if not loaded and not o.get("base"):
        develop(mind, float(o.get("develop", 5)))
    if o.get("rest_only") == "1":
        r = b.observe(3000.0, None)
        for name, a in b.areas.items():
            print(f"  покой {name}: E {float(r[a.E.slice].mean()):.2f} Гц", flush=True)
        if "bg_pfc" in b.areas:
            # Покой BG по типам сети Lindahl против авторов (как tools/bg_pfc_rest.py) и разброс SNr по каналам.
            z = b.circuits["bg_pfc"]
            rz = r[b.areas["bg_pfc"].cells]
            rn = torch.empty_like(rz)
            rn[z.order] = rz
            for p in z.net.pops:
                a_, zz = z.net.off[p]
                x = rn[a_:zz]
                print(f"  BG {p}: {float(x.mean()):6.2f} Гц (медиана {float(x.median()):5.2f}, молчат "
                      f"{float((x == 0).float().mean()) * 100:3.0f}%)", flush=True)
            a = b.areas["bg_pfc"].E
            from brain.lkd_memory import word_tiles
            n_ch = len(word_tiles(b, "L23"))
            ch = torch.stack([r[a.start + torch.arange(w, a.size, n_ch, device=r.device)].mean() for w in range(n_ch)])
            print(f"  SNr по {n_ch} каналам: мин {float(ch.min()):.1f}, медиана {float(ch.median()):.1f}, "
                  f"макс {float(ch.max()):.1f} Гц; норма авторов 20–35 (Lindahl 2016, Mallet 2008)", flush=True)
            # По каналам: частота плитки L2/3 (вход C1/C2), MSN D1 канала (набор i mod n сети), SNr канала.
            tl = word_tiles(b, "L23")
            a1, z1 = z.net.off["M1"]
            m1 = rn[a1:z1]
            m1ch = torch.stack([m1[w::n_ch].mean() for w in range(n_ch)])
            print("  канал: плитка L2/3 / MSN D1 / SNr, Гц; размер плитки "
                  f"{len(tl[0])} клеток", flush=True)
            for w in range(n_ch):
                print(f"    {w:2d}: {float(r[tl[w]].mean()):5.2f} / {float(m1ch[w]):5.2f} / {float(ch[w]):5.1f}", flush=True)
            x = torch.stack([m1ch, ch])
            if getattr(z, "channel_scaling", False):
                gn = z.channel_gain
                print(f"  масштаб входа каналов: мин {float(gn.min()):.2f}, медиана {float(gn.median()):.2f}, макс "
                      f"{float(gn.max()):.2f}", flush=True)
            print(f"  корреляция MSN D1 — SNr по каналам {float(torch.corrcoef(x)[0, 1]):+.2f}", flush=True)
            if o.get("rest2") == "1":
                # Второе окно покоя: разброс плиток — постоянный (клетки плитки разные) или колебания во времени?
                r2 = b.observe(3000.0, None)
                t1 = torch.stack([r[c].mean() for c in tl])
                t2 = torch.stack([r2[c].mean() for c in tl])
                ch2 = torch.stack([r2[a.start + torch.arange(w, a.size, n_ch, device=r2.device)].mean()
                                   for w in range(n_ch)])
                print(f"  окно 2: корр. плиток с окном 1 {float(torch.corrcoef(torch.stack([t1, t2]))[0, 1]):+.2f}, "
                      f"SNr каналов {float(torch.corrcoef(torch.stack([ch, ch2]))[0, 1]):+.2f}; SNr мин "
                      f"{float(ch2.min()):.1f}, медиана {float(ch2.median()):.1f}", flush=True)
                # Частота каждой клетки плиток: постоянная ли разница клеток (корр. клеток между окнами).
                cells = torch.cat(list(tl))
                print(f"  клетки плиток: корр. частот между окнами {float(torch.corrcoef(torch.stack([r[cells], r2[cells]]))[0, 1]):+.2f}, "
                      f"разброс плиток σ {float(t1.std()):.2f} Гц против пуассона σ "
                      f"{float((t1.mean() / (len(tl[0]) * 3.0)).sqrt()):.2f}", flush=True)
            cort = r[torch.cat([s.reshape(-1) for s in z.cortex_src]).unique()]
            print(f"  пул коры: {float(cort.mean()):.2f} Гц (K под {z.cortex_rest_hz:.2f}); пик синапсов за подшаг "
                  f"{int(z.syn_peak)}, спайков {int(z.spike_peak)}", flush=True)
            if "thalamus" in b.areas and "motor" in b.areas:
                th = b.areas["thalamus"].E
                tg = torch.stack([r[th.start + torch.arange(w, th.size, n_ch, device=r.device)].mean() for w in range(n_ch)])
                mt = word_tiles(b, "L23", area="motor")
                mg = torch.stack([r[c].mean() for c in mt])
                print(f"  таламус VA/VLa по словам: мин {float(tg.min()):.1f}, медиана {float(tg.median()):.1f}, макс "
                      f"{float(tg.max()):.1f} Гц; корр. с SNr канала {float(torch.corrcoef(torch.stack([tg, ch]))[0, 1]):+.2f}",
                      flush=True)
                print(f"  моторная L2/3 по плиткам слов: мин {float(mg.min()):.2f}, медиана {float(mg.median()):.2f}, "
                      f"макс {float(mg.max()):.2f} Гц; корр. с таламусом {float(torch.corrcoef(torch.stack([mg, tg]))[0, 1]):+.2f}",
                      flush=True)
        return
    life = WordsLife(mind)
    life.vocab.clear()
    from brain.server import Murmur
    from brain.server import Murmur
    seen: dict = {}
    orig = Murmur.read

    def spy(self, rates, ms):
        # Диагностика прибора: максимум z и доли клеток каждого слова за ответ.
        if getattr(self, "tiles", None) is not None:
            # Моторная кора: z самого прибора (счёт спайков плитки), «доля» — частота плитки, Гц.
            out = orig(self, rates, ms)
            for w, z in getattr(self, "last_z", {}).items():
                old = seen.get(w, (-1e9, 0.0, 0.0))
                if z > old[0]:
                    seen[w] = (z, float(rates[self.cells][self.tiles[w]].mean()), self.mean.get(w, 0.0))   # весь словарь рта
            return out
        for w, idx in self.pick.items():
            x = float((rates[self.cells][idx] * ms / 1000.0 >= 1.0).float().mean())
            p_ = min(max(self.mean[w], 1.0 / self.CELLS), 1.0 - 1.0 / self.CELLS)
            sd = (p_ * (1.0 - p_) / len(idx)) ** 0.5
            z = (x - self.mean[w]) / sd if self.lived[w] >= 3 * self.BASE_MS / 10 else float("nan")
            old = seen.get(w, (-1e9, 0.0, 0.0))
            if z == z and z > old[0]:
                seen[w] = (z, x, self.mean[w])
        return orig(self, rates, ms)

    Murmur.read = spy

    from brain.lkd_memory import word_tiles
    l23 = word_tiles(b, "L23")
    if o.get("far") == "1":
        # Шаг 3 (память → кора): пары на далёких плитках (сетка 6×6): кошка 0, собака 1, мяукает 14, лает 20.
        for k, w in enumerate(["кошка", "собака", "рыба"] + [f"_{i}" for i in range(11)] + ["мяукает"]
                              + [f"_{i}" for i in range(11, 16)] + ["лает"]):
            life._word(w)
    cortex: dict = {}
    memr: dict = {}
    snr: dict = {}
    thal: dict = {}
    mot: dict = {}
    speech = bg and o.get("speech") == "1"
    if speech:
        mtiles = word_tiles(b, "L23", area="motor")
        th0, n_th = b.areas["thalamus"].E.start, b.areas["thalamus"].E.size
        print(f"речь: таламус VA/VLa {n_th} клеток (~{n_th // len(l23)} на слово), плитка моторной L2/3 "
              f"{len(mtiles[0])} клеток", flush=True)
    if bg:
        snr0, n_snr = b.areas["bg_pfc"].E.start, b.areas["bg_pfc"].E.size
        n_ch = len(l23)
        print(f"BG: {n_ch} каналов, SNr {n_snr} клеток (~{n_snr // n_ch} на канал)", flush=True)
    if ca3:
        cc = b.circuits["ca3"]
        zm, m0 = cc.words, cc.first
        if o.get("norm") == "0":
            cc.normalize = None                          # без нормировки клетки (у авторов — одна, перед вызовом)
    else:
        zm = b.circuits["pair_memory"]
        m0 = zm.area.E.start
    orig_read = Murmur.read

    seqr: dict = {}
    seq0 = b.areas["seq"].E.start if "seq" in b.areas else None

    def spy2(self, rates, ms):
        for w in self.pick:
            if seq0 is not None:
                seqr.setdefault(w, []).append(float(rates[seq0 + w * 150: seq0 + (w + 1) * 150].mean()))
            cortex.setdefault(w, []).append(float(rates[l23[w]].mean()))
            memr.setdefault(w, []).append(float(rates[m0 + zm.members[w]].mean()))
            if bg:
                snr.setdefault(w, []).append(float(rates[snr0 + torch.arange(w, n_snr, n_ch, device=rates.device)].mean()))
            if speech:
                thal.setdefault(w, []).append(float(rates[th0 + torch.arange(w, n_th, n_ch, device=rates.device)].mean()))
                mot.setdefault(w, []).append(float(rates[mtiles[w]].mean()))
        return spy(self, rates, ms)

    Murmur.read = spy2

    dump = []                                            # окна ответа: моторные плитки по окнам (wins=1)

    def tell(text):
        cortex.clear()
        memr.clear()
        snr.clear()
        thal.clear()
        mot.clear()
        seen.clear()
        seqr.clear()
        out = life.reply(text).split("\n")
        if o.get("wins") == "1":
            dump.append((text, {life.vocab[w]: list(v) for w, v in mot.items() if not life.vocab[w].startswith("_")}))
        diag = " | ".join(f"{life.vocab[w]} z{z:+.1f} доля {x:.2f} (фон {m:.2f})" for w, (z, x, m) in sorted(seen.items()))
        ctx = " | ".join(f"{life.vocab[w]} {sum(v) / len(v):.1f}" for w, v in sorted(cortex.items()) if not life.vocab[w].startswith("_"))
        print(f"> {text}\n" + "\n".join(x for x in out if x.startswith("ответ")) + f"\n  прибор: {diag}"
              + f"\n  кора L2/3 плиток в ответе, Гц: {ctx}"
              + ("\n  seq подгруппы в ответе, Гц: " + " | ".join(
                  f"{life.vocab[w]} {sum(v) / len(v):.1f}" for w, v in sorted(seqr.items())
                  if not life.vocab[w].startswith("_")) if seqr else "")
              + "\n  ансамбли памяти в ответе, Гц: " + " | ".join(
                  f"{life.vocab[w]} {sum(v) / len(v):.1f}" for w, v in sorted(memr.items()) if not life.vocab[w].startswith("_"))
              + ("\n  SNr каналов слов в ответе, Гц: " + " | ".join(
                  f"{life.vocab[w]} {sum(v) / len(v):.1f}" for w, v in sorted(snr.items()) if not life.vocab[w].startswith("_"))
                 if bg else "")
              + ("".join(f"\n  {t}, Гц: " + " | ".join(
                  f"{life.vocab[w]} {sum(v) / len(v):.1f}" for w, v in sorted(d.items()) if not life.vocab[w].startswith("_"))
                  for t, d in (("таламус VA/VLa групп слов", thal), ("моторная L2/3 плиток слов", mot))) if speech else ""),
              flush=True)
    b.plasticity = False
    for w in ("кошка", "мяукает", "собака", "лает", "рыба"):
        tell(w)                                          # отпечатки слов для прибора, до учёбы
    for _ in range(50):
        life.live(100.0)                                 # окнами 100 мс, как живой режим: фон прибора по окнам
    print(f"--- до учёбы [{time.time() - t0:.0f} с]", flush=True)
    tell("кошка")
    tell("собака")
    def wsum():
        # Средний вес E → E (пВ·…, как у авторов): внутри ансамбля, к партнёру, к чужому слову; потолок JEEMAX 21.4.
        if ecker:
            # Таблица исходящих зоны: вес PC → PC по парам групп слов, нС; потолок авторов ×0.62.
            from brain.ecker_zone import WMAX
            from brain.ecker_ca3 import N_PC
            pre = torch.arange(cc.out_post.shape[0], device=cc.w.device)[:, None].expand_as(cc.out_post).reshape(-1)
            post = cc.out_post.reshape(-1)
            ok = post < N_PC
            pre, post, w = pre[ok], post[ok], cc.w[ok]
            word = torch.cat([cc.words.word_of, torch.full((1,), -1, device=w.device)])
            def m(a, c):
                sel = (word[pre] == a) & (word[post] == c)
                return float(w[sel].mean()) if bool(sel.any()) else float("nan")
            tot = torch.zeros(N_PC + 1, device=w.device).index_add_(0, post, w)
            ids = {x: i for i, x in enumerate(life.vocab)}
            # Слова сводки — из пар опыта (pair1 «A+B», pair2 «B+C» или «C+D»): A, B и первое слово pair2, если оно другое.
            import re as re_
            p1 = re_.split(r"[+ ]", o.get("pair1", "кошка+мяукает"))
            p2 = re_.split(r"[+ ]", o.get("pair2", "собака+лает"))
            na, nb = p1[0], p1[1]
            nc = p2[1] if p2[0] == nb else p2[0]
            k_, mj, so = ids.get(na), ids.get(nb), ids.get(nc)
            if None in (k_, mj, so):
                return "веса: слов пар ещё нет в словаре"
            return (f"веса {na}→{na} {m(k_, k_):.2f}, {na}→{nb} {m(k_, mj):.2f}, {nb}→{na} {m(mj, k_):.2f}, "
                    f"{nb}→{nc} {m(mj, so):.2f}, {na}→{nc} {m(k_, so):.2f}, все {float(w.mean()):.3f} нС, вход клетки "
                    f"{na} {float(tot[cc.words.members[k_]].mean()):.0f}, {nb} {float(tot[cc.words.members[mj]].mean()):.0f} нС, "
                    f"потолок {WMAX:.1f}")
        if ca3:
            syn = cc.is_pp.nonzero(as_tuple=True)[0]
            pre = cc.stp_pre[cc.syn_s[syn]]
            post = cc.g_cell[cc.syn_g[syn]]
            w = cc.wm[syn] * cc.w0
            word = cc.words.word_of
            def m(a, c):
                sel = (word[pre] == a) & (word[post] == c)
                return float(w[sel].mean()) if bool(sel.any()) else float("nan")
            ids = {life.vocab[x]: x for x in zm_ids}
            k_, mj, so = ids["кошка"], ids["мяукает"], ids["собака"]
            return (f"веса кошка→кошка {m(k_, k_):.3f}, кошка→мяукает {m(k_, mj):.3f}, мяукает→кошка {m(mj, k_):.3f}, "
                    f"кошка→собака {m(k_, so):.3f}, все PC→PC {float(w.mean()):.3f}, потолок {cc.wmax}")
        from brain.lkd_memory import NE
        W = zm.W[:NE, :NE]
        def m(a, c):
            blk = W[zm.members[a]][:, zm.members[c]]
            msk = zm.mask[:NE, :NE][zm.members[a]][:, zm.members[c]]
            return float(blk.sum() / msk.sum().clamp(min=1))
        ids = {life.vocab[w]: w for w in zm_ids}
        k_, mj, so = ids["кошка"], ids["мяукает"], ids["собака"]
        return (f"веса кошка→кошка {m(k_, k_):.1f}, кошка→мяукает {m(k_, mj):.1f}, мяукает→кошка {m(mj, k_):.1f}, "
                f"кошка→собака {m(k_, so):.1f}, фон E→E {float(W.sum() / zm.mask[:NE, :NE].sum()):.2f}")
    zm_ids = [w for w in range(len(life.vocab)) if not life.vocab[w].startswith("_")]

    def seq_report():
        # Память последовательностей (зона seq): зрелых синапсов между подгруппами слов (пре → пост), подачи и толчки.
        sz = b.circuits["seq"]
        core = sz.core
        nE = core.nE
        names = [x for x in life.vocab if not x.startswith("_")]
        ids = {x: i for i, x in enumerate(life.vocab)}
        mat = core.mature[:core.N, :core.N]
        parts = []
        for a in names:
            for c_ in names:
                n_ = int(mat[ids[c_] * nE:(ids[c_] + 1) * nE, ids[a] * nE:(ids[a] + 1) * nE].sum())
                if n_:
                    parts.append(f"{a}→{c_} {n_}")
        items = " ".join(f"{x} {int(sz.items[ids[x]])}" for x in names)
        items += "; начал/звучит с: " + " ".join(f"{x} {int(sz.onsets[ids[x]])}/{float(sz.on_ms[ids[x]]) / 1e3:.0f}"
                                                for x in names)
        return (f"seq: зрелых синапсов {', '.join(parts) or 'нет'}; подач {items}; толчков {int(sz.probes)}; "
                f"потеряно {int(core.dropped)}")
    print(f"до учёбы: {wsum()}", flush=True)
    bw = getattr(cc, "words", None) if ca3 else None
    if bw is not None and getattr(bw, "ec3_hold", False) and not loaded:
        for _ in range(100):
            life.live(100.0)     # 10 с тишины: кальций EC III после вопросов спадает, иначе клетка загорается с ACh учёбы
    b.plasticity = True
    more = int(o.get("more", 0))                         # more=N: доучить загруженный мозг ещё N повторов
    for k in range(more if loaded else int(o.get("reps", 6))):
        if bw is not None and getattr(bw, "btsp_on", False):
            bw.btsp_probe = [0.0, 0.0, 0.0]
        for pair in (o.get("pair1", "кошка+мяукает"), o.get("pair2", "собака+лает")):
            if " " in pair and o.get("gap"):
                # По очереди с паузой gap мс между словами (опыт «A, пауза, B»).
                a_, b_ = pair.split(" ", 1)
                life.reply(a_)
                for _ in range(int(float(o["gap"]) / 100)):
                    life.live(100.0)
                life.reply(b_)
            else:
                life.reply(pair)
            if bw is not None and getattr(bw, "ec3_hold", False):
                # Граница события: ACh спадает на 3 с — стойкая стрельба EC III гаснет, пары не цепляются друг к другу.
                print(f"  EC III после «{pair}», Гц: " + " | ".join(
                    f"{life.vocab[w]} {float(bw.ec3_rate[w]) * 1e3:.1f}" for w in zm_ids), flush=True)
                bw.ach_gate.fill_(0.0)
                for i_ in range(30):
                    life.live(100.0)
                    if i_ % 10 == 9:
                        print(f"    граница {i_ / 10 + 0.1:.0f} с: EC III " + " | ".join(
                            f"{life.vocab[w]} {float(bw.ec3_rate[w]) * 1e3:.1f}" for w in zm_ids)
                            + " ; плитка L4 " + " | ".join(
                            f"{life.vocab[w]} {float(bw.tile_rate[w]) * 1e3:.1f}" for w in zm_ids), flush=True)
                bw.ach_gate.fill_(1.0)
        probe = (f" | BTSP совпадение: от образов {bw.btsp_probe[0]:.3f}, от фона {bw.btsp_probe[1]:.3f}, "
                 f"след макс. {bw.btsp_probe[2]:.1f} Гц") if bw is not None and getattr(bw, "btsp_probe", None) is not None else ""
        print(f"учёба {k + 1}: {wsum()}{probe} [{time.time() - t0:.0f} с]", flush=True)
        if "seq" in b.circuits:
            print("  " + seq_report(), flush=True)
        if str(k + 1) in o.get("probe", "").split(","):
            b.plasticity = False
            tell("кошка")
            b.plasticity = True
    if o.get("rest") and ecker and getattr(cc, "swr_depression", False):
        # Покой после учёбы при пластичности (ACh низкий, как сон после учёбы у Norimoto 2018): острые волны сами
        # ослабляют синапсы, частота событий сходится. По секундам: спайков PC в событиях, веса пары.
        cc.rest_mode.fill_(1.0)
        for s_ in range(int(float(o["rest"]) / 1000)):
            sp0 = float(cc.swr_spikes)
            for _ in range(10):
                life.live(100.0)
            print(f"  покой {s_ + 1} с: спайков PC в событиях {float(cc.swr_spikes) - sp0:.0f}; {wsum()}", flush=True)
        cc.rest_mode.fill_(0.0)
    b.plasticity = False
    if o.get("learned") == "1" and (not loaded or more):
        if loaded:
            learned_path = learned_path.replace(".pt", f"_m{more}.pt")
        mind.save(learned_path)
        print(f"сохранён {learned_path}", flush=True)
    for _ in range(50):
        life.live(100.0)                                 # окнами 100 мс, как живой режим: фон прибора по окнам
    z = b.circuits["ca3" if ca3 else "pair_memory"]
    print(f"--- после учёбы (потеряно спайки/LTP {int(z.dropped)}/{int(z.stdp_dropped)}) [{time.time() - t0:.0f} с]", flush=True)
    # Абляции экзамена (ablate=ca3_out,hippo_bg,copy,order): какая способность пропадает без части.
    abl = set(filter(None, o.get("ablate", "").split(",")))
    if "ca3_out" in abl:
        cc.words.out_w.zero_()                       # память → кора: выход CA3 в L2/3 плиток
    if "hippo_bg" in abl and "bg_pfc" in b.circuits:
        b.circuits["bg_pfc"].rate_kh.zero_()         # гиппокамп → стриатум (вход D1 канала)
    if "hear" in abl:
        cfg.self_hearing = mind.cfg.self_hearing = False   # не слышит себя
    if "copy" in abl:
        cfg.efference_copy = mind.cfg.efference_copy = False
    if o.get("wscale") and ecker:
        cc.w.mul_(float(o["wscale"]))                 # веса PC → PC выученного мозга × (как нормировка × wscale)
        print(f"веса PC → PC × {o['wscale']}", flush=True)
    if abl:
        print(f"абляции: {', '.join(sorted(abl))}", flush=True)
    questions = tuple(o["ask"].split(",")) if o.get("ask") else ("кошка", "собака", "рыба", "кошка", "собака")
    for q in (tuple(reversed(questions)) if "order" in abl else questions):
        tell(q)
    if o.get("kick") and ca3:
        # Порог зажигания выученного ансамбля: толчок k клеток образа «кошка» током авторов на один шаг (как
        # случайный синхронный залп нескольких PC, с которого начинается острая волна CA3 — de la Prida et al. 2006,
        # https://doi.org/10.1523/JNEUROSCI.4277-05.2006 [сверить]); смотрим ансамбли «кошка» и «мяукает» 0.5 с.
        bw_ = cc.words
        ids = {life.vocab[x]: x for x in zm_ids}
        kc, km, ks = ids["кошка"], ids["мяукает"], ids["собака"]
        gk = torch.Generator().manual_seed(5)
        for k in [int(x) for x in o["kick"].split(",")]:
            for rep in range(3):
                for _ in range(10):
                    life.live(100.0)                     # 1 с тишины до толчка
                memr.clear()
                if k > 0:
                    m_ = bw_.members[kc]
                    bw_.kick[m_[torch.randperm(len(m_), generator=gk)[:k].to(m_.device)]] = 1.0
                for _ in range(5):
                    life.live(100.0)
                row = " | ".join(f"{n_} " + " ".join(f"{v:4.1f}" for v in memr.get(w_, []))
                                 for n_, w_ in (("кошка", kc), ("мяукает", km), ("собака", ks)))
                print(f"  толчок {k:2d} кл., проба {rep + 1}: ансамбли по 100 мс, Гц: {row}", flush=True)
    # Этап 3 «сам вспоминает»: тишина, прибор пишет всплывшее (все слова выше порога за окно 100 мс).
    quiet = float(o.get("quiet", 20_000))
    events = []
    memr.clear()
    snr.clear()
    mot.clear()
    cortex.clear()
    for k in range(int(quiet / 100)):
        life.live(100.0)
        if life.murmur.above:
            events.append((k * 100, tuple(life.murmur.above)))
    if quiet > 0:
        # Сам вспоминает? Ансамбли памяти (и SNr, моторная) по окнам 100 мс тишины: всплески выученных слов.
        for name, d in (("кора L2/3 плиток", cortex), ("ансамбли памяти", memr), ("SNr каналов", snr),
                        ("моторная плиток", mot)):
            parts = []
            for w, v in sorted(d.items()):
                if life.vocab[w].startswith("_") or not v:
                    continue
                t = torch.tensor(v)
                hi = int((t > 5.0).sum()) if name != "SNr каналов" else int((t < 10.0).sum())
                parts.append(f"{life.vocab[w]} ср {float(t.mean()):.1f} макс {float(t.max()):.1f} "
                             f"{'окон <10 Гц' if name == 'SNr каналов' else 'окон >5 Гц'} {hi}")
            print(f"  тишина, {name}: " + " | ".join(parts), flush=True)
        if bg:
            # Откуда провал SNr канала в тишине: корр. по окнам с корой плитки и с ансамблем памяти (вход D1).
            parts = []
            for w in sorted(snr):
                if life.vocab[w].startswith("_") or len(snr[w]) < 3:
                    continue
                s_ = torch.tensor(snr[w])
                cc_ = float(torch.corrcoef(torch.stack([s_, torch.tensor(cortex[w])]))[0, 1])
                cm_ = float(torch.corrcoef(torch.stack([s_, torch.tensor(memr[w])]))[0, 1])
                parts.append(f"{life.vocab[w]} кора {cc_:+.2f} память {cm_:+.2f}")
            print("  тишина, корр. SNr канала по окнам: " + " | ".join(parts), flush=True)
            zb = b.circuits["bg_pfc"]
            if getattr(zb, "channel_scaling", False):
                print("  масштаб входа каналов: " + " | ".join(
                    f"{life.vocab[w]} {float(zb.channel_gain[w]):.2f}" for w in sorted(snr)
                    if not life.vocab[w].startswith("_")), flush=True)
    print(f"--- тишина {quiet / 1000:.0f} с: всплыло {len(events)} раз: "
          + ", ".join(f"{t / 1000:.1f} с {'+'.join(w)}" for t, w in events[:40]), flush=True)
    if dump:
        import json
        with open(f"runs/speech_wins_s{cfg.seed}.json", "w") as f:
            json.dump(dump, f, ensure_ascii=False)
    print(f"[{time.time() - t0:.0f} с]", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
