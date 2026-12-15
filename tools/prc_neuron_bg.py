"""Эталон PRC: фон авторов «in vivo» на одиночных клетках Samarth et al. 2017 в NEURON.

Фон — закомментированный блок template_PRC*.hoc (код Paired): NetStim (noise 0.5, у авторов MCellRan4(1000·(id+1)), здесь Random123,
negexp(1)) → NetCon(вес) → Exp2Syn(0.5) на соме, τ 4/10 мс. Статья (опыты рис. 5): RS с фоном ~0.6 Гц.
Здесь — клетки без сети: частота и ВПСП одного события (сверка переноса в brain/prc_samarth.py background).
    ~/.brain/nrnenv/bin/python tools/prc_neuron_bg.py [tstop=20000] [n=5] [rs_hz=0.25]
"""
import os
import sys

import numpy as np

CODE = os.path.expanduser('~/.brain/samarth/code')
os.chdir(CODE)
from neuron import h  # noqa: E402

h.load_file('stdrun.hoc')
for f in ('template_PRC.hoc', 'template_PRC_FS.hoc', 'template_PRC_SOM.hoc'):
    h.load_file(f)
h.celsius, h.dt, h.v_init = 30, 0.01, -75

args = dict(a.split('=', 1) for a in sys.argv[1:])
tstop, n = float(args.get('tstop', 20000)), int(args.get('n', 5))
BG = {'RS': (h.PRC, float(args.get('rs_hz', 0.25)), 0.006), 'PV': (h.FastSpikingCell, 0.75, 0.008), 'SOM': (h.SOMCell, 0.5, 0.008)}

keep = []
rec = {}
for name, (mk, hz, w) in BG.items():
    for i in range(n):
        c = mk()
        r = h.Random()
        r.Random123(1000 * (i + 1))   # у авторов MCellRan4 — NEURON 9 для NetStim требует Random123
        r.negexp(1)
        syn = h.Exp2Syn(c.soma(0.5))
        syn.tau1, syn.tau2 = 4, 10
        ns = h.NetStim()
        ns.number, ns.interval, ns.noise, ns.start = 1e30, 1000 / hz, 0.5, 0
        ns.noiseFromRandom(r)
        nc = h.NetCon(ns, syn, 0, 0, w)
        ev = h.Vector()
        nc.record(ev)
        thr = -10 if name == 'RS' else 0
        sd = h.NetCon(c.soma(0.5)._ref_v, None, sec=c.soma)
        sd.threshold = thr
        sp = h.Vector()
        sd.record(sp)
        v = h.Vector().record(c.soma(0.5)._ref_v)
        keep += [c, r, syn, ns, nc, sd]
        rec.setdefault(name, []).append((ev, sp, v))
tv = h.Vector().record(h._ref_t)
h.finitialize(h.v_init)
h.continuerun(tstop)
t = np.array(tv)
for name, rows in rec.items():
    n_ev = sum(len(e) for e, _, _ in rows)
    n_sp = sum(((np.array(s) > 1000)).sum() for _, s, _ in rows)
    # ВПСП: первое событие после 1 с без спайка — подъём за 60 мс от значения в момент события
    amps = []
    for e, s, v in rows:
        v = np.array(v)
        for te in np.array(e):
            if te < 1000 or te > tstop - 100:
                continue
            k0 = np.searchsorted(t, te)
            k1 = np.searchsorted(t, te + 60)
            amps.append(v[k0:k1].max() - v[k0])
    print(f'{name}: событий фона {n_ev / n / tstop * 1000:.2f} Гц, спайков {n_sp / n / (tstop - 1000) * 1000:.2f} Гц, '
          f'ВПСП события: медиана {np.median(amps):.2f} мВ, макс {np.max(amps):.2f}', flush=True)
