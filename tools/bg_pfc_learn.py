"""
Этап «в» шага 4 (brain/bg_pfc.py, Stde): обучение синапсов кора → MSN префронтальной петли BG по дофамину VTA
мозга (правило Gurney, Humphries & Redgrave 2015, https://doi.org/10.1371/journal.pbio.1002034).

Мозг — адаптированный кэш (tools/bg_pfc_rest.py cache=…); пластичность мозга выключена, учится только зона
(z.follow_brain = False), чтобы видеть одно правило.

mode=rest — покой T мс с обучением: средние веса D1/D2, разброс, дофамин, частоты MSN по секундам. Ждём
плоские веса (у авторов на тонике рис. 7 — плато).

mode=pair — опыт по Reynolds, Hyland & Wickens 2001 (https://doi.org/10.1038/35092560, крыса in vivo:
стимуляция дофаминовых клеток вслед за корковым входом усиливает кортикостриарный синапс): слово A
(word_on мс), с sweet_at мс от начала слова — сладкое sweet_ms мс (вход sweet → VTA мозга); слово B — то же
без сладкого; пары вперемешку, пауза gap. До и после — пробы (обучение выключено): частота MSN D1/D2
в окне слова, сумма весов синапсов от клеток пула, отвечающих на слово. Ждём: у A вес D1 растёт, у B — нет.

    PYTHONPATH=tools:. .venv/bin/python tools/bg_pfc_learn.py cache=runs/bgpfc_kdata_s1.pt mode=rest t=3000
    PYTHONPATH=tools:. .venv/bin/python tools/bg_pfc_learn.py cache=runs/bgpfc_kdata_s1.pt mode=pair pairs=10
"""

from __future__ import annotations

import sys
import time

import torch

import word_port
from brain.body import Words


def setup(o: dict):
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    mind, b = word_port.build({"seed": seed, "size": "small", "fp32": o.get("fp32", 1), "mf_local": o.get("mf_local", "")})
    b.cfg.event_overflow = "warn"
    b.load_state_dict(torch.load(o["cache"], map_location=b.device, weights_only=False))
    b.plasticity = False
    # Кэш собран до правки рецепторов дофамина (anatomy.RECEPTORS, 2026-12-06: D1 +10 → +7, D2 −25 → −7 мВ);
    # фон клеток (с поправками гомеостаза) — из кэша. old_rec=10,-25 — пересчитать фон так, чтобы при
    # тоническом дофамине вход клеток не изменился (как NUCLEUS_BIAS_MV в анатомии).
    if o.get("old_rec"):
        i = b.chemistry_names.index("dopamine")
        lvl = 4.5 * b.cfg.dopamine_tau_ms / 1000.0
        occ = lvl / (lvl + b.cfg.dopamine_half)
        for name, old in zip(("striatum_d1", "striatum_d2"), (float(x) for x in o["old_rec"].split(","))):
            E = b.areas[name].E.slice
            b.bias[E] += (old - b.receptor_mv[i, E]) * occ
    z = b.circuits["bg_pfc"]
    z.follow_brain = False
    return b, z, Words.of(b)


def sweet_raster(b, ms: float, on: tuple[float, float] | None, base: torch.Tensor) -> torch.Tensor:
    """Добавить к растру base вкус сладкого 50 Гц в окне on (мс от начала), как Session.praise."""
    if on is None:
        return base
    i = [s.name for s in b.sensors].index("sweet")
    off, size = b.sensor_offsets[i], b.sensors[i].size
    a, z = (round(x / b.cfg.dt_ms) for x in on)
    p = 50.0 * b.cfg.dt_ms / 1000.0
    base[a:z, off:off + size] = (torch.rand(z - a, size, device=base.device) < p).float()
    return base


def weights(z) -> dict:
    out = {}
    for p, r in z.stde.items():
        out[p] = (float(r.g.mean()), float(r.g.std()))
    return out


def msn_rates(z, r: torch.Tensor, b) -> dict:
    area = b.areas["bg_pfc"]
    rz = r[area.cells]
    rn = torch.empty_like(rz)
    rn[z.order] = rz
    n = z.net
    return {p: float(rn[slice(*n.off[p])].mean()) for p in ("M1", "M2", "SN")}


def rest(o: dict) -> None:
    b, z, port = setup(o)
    z.learning = bool(int(o.get("learn", 1)))
    T = float(o.get("t", 3000))
    vta = b.areas["vta"].E
    t0 = time.time()
    for s in range(int(T // 1000)):
        da = []
        r = torch.zeros(b.n, device=b.device)
        for _ in range(10):
            r += b.observe(100.0, port.hear(None, 100.0)) / 10
            da.append(float(z.da))
        w = weights(z)
        m = msn_rates(z, r, b)
        v = float(r[vta.start:vta.start + vta.size].mean())
        print(f"{s + 1} с: D1 g {w['C1'][0]:.4f} ± {w['C1'][1]:.4f}, D2 g {w['C2'][0]:.4f} ± {w['C2'][1]:.4f}; "
              f"DA {min(da):.2f}–{max(da):.2f}; VTA {v:.2f} Гц; MSN D1 {m['M1']:.2f}, D2 {m['M2']:.2f}, SNr {m['SN']:.1f} "
              f"[{time.time() - t0:.0f} с]", flush=True)


def responsive(b, z, port, w: int, n: int = 3, on: float = 400.0) -> torch.Tensor:
    """Частоты клеток пула на слово w минус тишина (n проб) — для выбора «клеток слова»."""
    r_on = torch.zeros(len(z.pool), device=b.device)
    r_off = torch.zeros_like(r_on)
    for _ in range(n):
        r_on += b.observe(on, port.hear(w, on))[z.pool] / n
        r_off += b.observe(600.0, port.hear(None, 600.0))[z.pool] / n
    return r_on - r_off


def word_weight(z, cells: torch.Tensor) -> dict:
    """Средний вес синапсов, чей пре — клетка из cells (маска пула), по входу."""
    out = {}
    for p, r in z.stde.items():
        m = cells[r.src]
        out[p] = float(r.g[m].mean()) if m.any() else float("nan")
    return out


def probe(b, z, port, w: int, n: int, on: float) -> dict:
    acc = {"M1": 0.0, "M2": 0.0, "SN": 0.0}
    for _ in range(n):
        m = msn_rates(z, b.observe(on, port.hear(w, on)), b)
        b.observe(800.0, port.hear(None, 800.0))
        for k in acc:
            acc[k] += m[k] / n
    return acc


def pair(o: dict) -> None:
    b, z, port = setup(o)
    A, B = int(o.get("a", 0)), int(o.get("b", 1))
    on, s_at, s_ms, gap = (float(o.get(k, d)) for k, d in
                           (("word_on", 400), ("sweet_at", 200), ("sweet_ms", 300), ("gap", 800)))
    t0 = time.time()
    z.learning = False
    sel = {w: responsive(b, z, port, w, on=on) for w in (A, B)}
    cells = {w: sel[w] > 2.0 for w in (A, B)}          # клетки пула, поднявшиеся на слово > 2 Гц
    for w in (A, B):
        print(f"клеток пула на слово {w}: {int(cells[w].sum())} (из {len(z.pool)}), общих {int((cells[A] & cells[B]).sum())}")
    before = {w: probe(b, z, port, w, 3, on) for w in (A, B)}
    wb = {w: word_weight(z, cells[w]) for w in (A, B)}
    print(f"до: {before}; веса {wb} [{time.time() - t0:.0f} с]", flush=True)
    z.learning = True
    gen = torch.Generator().manual_seed(int(o.get("seed", 1)))
    order = [A] * int(o.get("pairs", 10)) + [B] * int(o.get("pairs", 10))
    order = [order[i] for i in torch.randperm(len(order), generator=gen)]
    for i, w in enumerate(order):
        T = on + gap
        raster = port.hear(None, T)
        raster[: round(on / b.cfg.dt_ms)] = port.hear(w, on)
        if w == A:
            raster = sweet_raster(b, T, (s_at, s_at + s_ms), raster)
        da = []
        for c in range(int(T // 100)):
            b.observe(100.0, raster[c * round(100 / b.cfg.dt_ms):(c + 1) * round(100 / b.cfg.dt_ms)])
            da.append(float(z.da))
        ww = {x: word_weight(z, cells[x]) for x in (A, B)}
        print(f"проба {i + 1} слово {w}{' + сладкое' if w == A else ''}: DA макс {max(da):.1f}; "
              f"веса A D1 {ww[A]['C1']:.4f} D2 {ww[A]['C2']:.4f}, B D1 {ww[B]['C1']:.4f} D2 {ww[B]['C2']:.4f}; "
              f"все {weights(z)} [{time.time() - t0:.0f} с]", flush=True)
    z.learning = False
    after = {w: probe(b, z, port, w, 3, on) for w in (A, B)}
    print(f"после: {after}")
    print(f"было: {before}")


if __name__ == "__main__":
    o = dict(kv.split("=", 1) for kv in sys.argv[1:])
    {"rest": rest, "pair": pair}[o.get("mode", "rest")](o)
