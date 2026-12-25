"""
Признаки сознания замером (docs/archive/CHAT_PLAN.md «Цель с 2026-12-14»): спонтанная активность и PCI.

PCI — индекс сложности возмущения (Casali et al. 2013, человек, TMS-ЭЭГ, https://doi.org/10.1126/scitranslmed.3006294):
толчок по коре → значимый ответ источников во времени (матрица 0/1) → сложность Лемпеля–Зива, нормированная на
энтропию матрицы. Порог человека 0.31 (Casarotto et al. 2016, https://doi.org/10.1002/ana.24779) сюда
не переносится (другие источники и методика) — смысл имеет только разница состояний одного мозга. Здесь источник — популяция E зоны (k частей по номеру клетки: шаблон пространства
вместо ~10³ источников ЭЭГ), толчок — сдвиг покоя E доли клеток одной зоны на pulse_ms (как импульс TMS ~0.3 мс
поднимает многие клетки разом; длительность — один кусок движка 5 мс), окно ответа 0–300 мс, бины 5 мс, как у Casali.
Значимость — порог по фону: максимум |z| перед толчками (по всем источникам и бинам), 99-й перцентиль бутстрепа (Casali:
бутстреп фона, α = 0.01).

    PYTHONPATH=tools:. .venv/bin/python tools/awareness_probe.py cache=runs/chat5s_s1.pt | brain=runs/learned_s1_ecker5.pt [target=association]
        [frac=0.3] [mv=40] [trials=20] [parts=4] [states=wake,sleep,wake] [workspace=1 | gnw=1]

Воспламенение (ladder=5,10,20,40 — лестница силы толчка, мВ; Dehaene, Sergent & Changeux 2003,
https://doi.org/10.1073/pnas.1332574100; Dehaene & Changeux 2005, https://doi.org/10.1371/journal.pbio.0030141): на
каждой ступени — охват (зон с ответом) и поздняя поддержанная активность 200–400 мс; окно ответа 500 мс. Воспламенение —
скачок охвата и позднего ответа между соседними ступенями без массовых событий; плавный рост — не воспламенение.

states — по очереди в одном мозге: бодрствование / сон (аденозин, переключатель VLPO) / снова бодрствование —
замер обязан различать состояния и возвращаться после сна (иначе меряет размер сети, а не состояние).
"""

from __future__ import annotations

import math
import sys
import time

import torch

from bg_pfc_learn import setup

BIN = 5.0
PRE, POST, GAP = 300.0, 300.0, 400.0


def lz76(s: list[int]) -> int:
    """Сложность Лемпеля–Зива 1976 (алгоритм Kaspar & Schuster 1987) — число слов разбора."""
    n = len(s)
    if n < 2:
        return n
    c, l, i, k, kmax = 1, 1, 0, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            kmax = max(k, kmax)
            i += 1
            if i == l:
                c += 1
                l += kmax
                if l + 1 > n:
                    break
                i, k, kmax = 0, 1, 1
            else:
                k = 1
    return c


def pci(sig: torch.Tensor) -> float:
    """PCI Casali 2013: источники по убыванию числа значимых бинов, столбцы по времени → LZc · log2 L / (L · H(p))."""
    order = sig.sum(1).argsort(descending=True)
    m = sig[order]
    seq = [int(x) for x in m.t().reshape(-1).tolist()]
    L = len(seq)
    p = sum(seq) / L
    if p in (0.0, 1.0):
        return 0.0
    h = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return lz76(seq) * math.log2(L) / (L * h)


def main(o: dict) -> None:
    t0 = time.time()
    if "brain" in o:
        # Нынешний мозг (файл Mind, как у экзамена возраста), а не кэш старого маленького мозга.
        from brain.mind import Mind
        from bg_pfc_learn import Words

        if o.get("gnw", "0") == "1":
            # Рабочее пространство Klatzmann 2025 зоной поверх обученного мозга (cfg.klatzmann_workspace).
            from brain.klatzmann_zone import configure as gnw_configure
            mind = Mind.load_extended(o["brain"], gnw_configure)
        elif o.get("workspace", "0") == "1":
            # Рабочее пространство Joglekar 2018 зоной поверх обученного мозга (cfg.joglekar_workspace).
            from brain.joglekar_zone import configure
            mind = Mind.load_extended(o["brain"], configure)
        else:
            mind = Mind.load(o["brain"])
        mind.cfg.autosave = False
        b = mind.brain
        port = Words.of(b)
    else:
        b, _, port = setup(o)
    b.plasticity = False
    parts = int(o.get("parts", 4))
    names = list(b.areas)
    src = []
    for n in names:
        if n == "gnw":
            from brain.klatzmann_zone import sources as gnw_sources
            src += [(nm, idx.to(b.device)) for nm, idx in gnw_sources(b)]
            continue
        if n == "workspace":
            # Зоны сети Joglekar — отдельными источниками (охват считается по ним).
            from brain.joglekar_zone import sources
            src += sources(b)
            continue
        E = b.areas[n].E
        step = max(1, E.size // parts)
        for q in range(parts):
            a = E.start + q * step
            z = E.start + E.size if q == parts - 1 else a + step
            if z > a:
                src.append((f"{n}.{q}", slice(a, z)))
    target = o.get("target", "association")
    TE = b.areas[target].E
    frac = float(o.get("frac", 0.3))
    ladder = [float(x) for x in o.get("ladder", o.get("mv", "40")).split(",")]
    post_ms = 500.0 if "ladder" in o else POST       # поздний ответ воспламенения — 200–400 мс
    g = torch.Generator().manual_seed(7)
    hit = TE.start + torch.randperm(TE.size, generator=g)[: int(frac * TE.size)].to(b.device)
    trials = int(o.get("trials", 20))
    gnw = b.circuits.get("gnw")
    from brain.klatzmann_zone import VIG_OFF_MS, VIG_OFF_PA
    pulse = float(o.get("pulse_ms", BIN))

    def window(ms: float) -> torch.Tensor:
        rows = []
        for _ in range(int(ms / BIN)):
            r = b.observe(BIN, port.hear(None, BIN))
            rows.append(torch.stack([r[s].mean() for _, s in src]))
        return torch.stack(rows, 1).cpu()           # [источник, бин]

    aden = b.chemistry_names.index("adenosine")
    half = b.cfg.adenosine_half
    # Состояние — занятость рецепторов аденозина (переключатель VLPO, tools/sleep_switch.py: 0.05 — бодрствование,
    # 0.9 — сон), держится каждый бин: аденозин за секунды не меняется.
    OCC = {"wake": 0.05, "sleep": 0.9}
    occ = {"x": OCC["wake"]}

    def obs(ms: float) -> torch.Tensor:
        b.chemistry[aden] = occ["x"] * half / (1.0 - occ["x"])
        return b.observe(ms, port.hear(None, ms))

    def window(ms: float) -> torch.Tensor:
        rows = []
        for _ in range(int(ms / BIN)):
            r = obs(BIN)
            rows.append(torch.stack([r[s].mean() for _, s in src]))
        return torch.stack(rows, 1).cpu()           # [источник, бин]

    def asleep() -> bool:
        return b.level("galanin") > b.level("noradrenaline")

    def probe(state: str, mv: float) -> dict:
        pres, posts = [], []
        for _ in range(trials):
            pres.append(window(PRE))
            b.bias[hit] += mv
            r = obs(pulse)
            b.bias[hit] -= mv
            first = torch.stack([r[s].mean() for _, s in src]).cpu()[:, None]
            posts.append(torch.cat([first, window(post_ms - pulse)], 1))
            if gnw is not None:
                # Конец пробы — снятие бдительности (Klatzmann 2025: зажжённое держится, пока она не снята).
                gnw.vigil.fill_(-VIG_OFF_PA)
                obs(VIG_OFF_MS)
                gnw.vigil.fill_(0.0)
            obs(GAP)
        PRE_ = torch.stack(pres)                     # [проба, источник, бин]
        POST_ = torch.stack(posts)
        # z по своему фону каждого источника (разные базовые частоты зон сопоставимы).
        mu = PRE_.mean((0, 2))[:, None]
        sg = PRE_.std((0, 2))[:, None].clamp(min=1e-6)
        resp = (POST_.mean(0) - mu) / sg * math.sqrt(trials)
        # Порог: бутстреп фона — максимум |z| по всем источникам и бинам, 99-й перцентиль (Casali: α = 0.01).
        gb = torch.Generator().manual_seed(11)
        maxes = []
        for _ in range(500):
            idx = torch.randint(0, PRE_.shape[0], (trials,), generator=gb)
            z = (PRE_[idx].mean(0) - mu) / sg * math.sqrt(trials)
            maxes.append(float(z.abs().max()))
        thr = sorted(maxes)[int(0.99 * len(maxes))]
        sig = (resp.abs() > thr).int()
        zone = lambda i: src[i][0].rsplit(".", 1)[0]
        early = sorted({zone(i) for i in range(len(src)) if sig[i, : int(20 / BIN)].any()})
        hitz = sorted({zone(i) for i in range(len(src)) if sig[i].any()})
        late = sorted({zone(i) for i in range(len(src)) if sig[i, int(150 / BIN): int(300 / BIN)].any()})
        late_ign = sorted({zone(i) for i in range(len(src)) if sig[i, int(200 / BIN): int(400 / BIN)].any()})
        # Стереотипность: доля значимых бинов, где ответили > половины источников разом.
        sync = float((sig.float().mean(0) > 0.5).float().mean())
        value = pci(sig[:, : int(POST / BIN)])          # PCI — в окне Casali 0–300 мс
        print(f"[{state}] толчок {target}: {len(hit)} E × {mv:g} мВ × {pulse:g} мс, проб {trials}; порог |z| {thr:.1f}\n"
              f"[{state}] 0–20 мс (локальность толчка): зон {len(early)}: {' '.join(early)}\n"
              f"[{state}] всего значимых бинов {int(sig.sum())} из {sig.numel()} ({float(sig.float().mean()):.3f}); "
              f"зон с ответом {len(hitz)}: {' '.join(hitz)}\n"
              f"[{state}] поздний ответ 150–300 мс: зон {len(late)}: {' '.join(late)}\n"
              f"[{state}] разом > половины источников: {sync:.3f} бинов\n"
              f"[{state}] PCI {value:.3f} [{time.time() - t0:.0f} с]", flush=True)
        det = None
        if gnw is not None:
            # Обнаружение по пробам (Klatzmann 2025, Figure 2; пустые пробы — mv 0): попадание — 9/46d в 200–400 мс
            # выше 10 Гц при тишине до толчка (до — горело: проба занята самовозгоранием, не в счёт).
            ip = [i for i, (nm, _) in enumerate(src) if nm == "gnw:9/46d"][0]
            gi = [i for i, (nm, _) in enumerate(src) if nm.startswith("gnw:")]
            late_t = POST_[:, :, int(200 / BIN): int(400 / BIN)].mean(2)
            quiet = PRE_[:, ip, -int(100 / BIN):].mean(1) < 5.0
            got = (late_t[:, ip] > 10.0) & quiet
            nz = (late_t[:, gi] > 10.0).sum(1).float()
            det = {"quiet": int(quiet.sum()), "hits": int(got.sum()),
                   "zones_hit": float(nz[got].mean()) if got.any() else 0.0}
            print(f"[{state}] обнаружение: тихих до толчка {det['quiet']}/{trials}, попаданий {det['hits']} "
                  f"({det['hits'] / max(det['quiet'], 1):.2f}); зон модели горит в 200–400 мс у попаданий "
                  f"{det['zones_hit']:.1f}", flush=True)
        return {"state": state, "mv": mv, "resp": resp, "sig": sig, "pci": value, "zones": len(hitz), "det": det,
                "pre_trials": PRE_, "post_trials": POST_,
                "late": len(late_ign), "frac": float(sig.float().mean()), "sync": sync}

    results = []
    with b.frozen():
        for state in o.get("states", "wake").split(","):
            occ["x"] = OCC[state]
            for _ in range(int(float(o.get("settle", 3000)) / 500)):
                obs(500.0)                           # переход в состояние
            if gnw is not None:
                # Прогрев кончается снятием бдительности (зажжённое при переходе — до опыта).
                gnw.vigil.fill_(-VIG_OFF_PA); obs(VIG_OFF_MS); gnw.vigil.fill_(0.0); obs(500.0)
            rest = window(2000.0)
            m, sd = rest.mean(1), rest.std(1)
            on = m > 0.05
            # Массовые события покоя: доля бинов, где > половины живых источников выше 3× своего среднего.
            mass = float(((rest[on] > 3 * m[on, None]).float().mean(0) > 0.5).float().mean())
            print(f"[{state}] сон={asleep()}; покой 2 с: источников {len(src)}, живых {int(on.sum())}; "
                  f"средняя E {float(m.mean()):.2f} Гц; CV 5 мс (медиана) {float((sd / m.clamp(min=1e-9))[on].median()):.2f}; "
                  f"массовых событий {mass:.3f} бинов", flush=True)
            ign = [probe(state, mv) for mv in ladder]
            for r in ign:
                r["rest"] = rest
            results += ign
            if len(ign) > 1:
                print(f"[{state}] ВОСПЛАМЕНЕНИЕ, лестница силы толчка {target}:", flush=True)
                for r in ign:
                    print(f"[{state}]   {r['mv']:5g} мВ: зон с ответом {r['zones']:3d}, поздний 200–400 мс "
                          f"{r['late']:3d}, значимых бинов {r['frac']:.3f}, разом {r['sync']:.3f}, PCI {r['pci']:.3f}"
                          + (f"; попаданий {r['det']['hits']}/{r['det']['quiet']} тихих" if r.get("det") else ""),
                          flush=True)
                print(f"[{state}]   прирост охвата по ступеням: " + ", ".join(
                    f"{a['mv']:g}→{c['mv']:g}: {c['zones'] - a['zones']:+d} зон, поздний {c['late'] - a['late']:+d}"
                    for a, c in zip(ign, ign[1:])), flush=True)
    torch.save({"src": [n for n, _ in src], "results": results}, o.get("out", "runs/awareness_probe.pt"))


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
