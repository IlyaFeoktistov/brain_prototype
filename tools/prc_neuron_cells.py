"""Эталон PRC: клетки Samarth et al. 2017 (doi 10.1007/s00429-016-1210-4) в NEURON по коду авторов.

Код авторов: github.com/cyneuro/Amygdala, theta_network/code_archive/source_material/Paired
(копия и собранные механизмы — ~/.brain/samarth/code). Запуск:
    ~/.brain/nrnenv/bin/python tools/prc_neuron_cells.py
Мера — табл. 2 статьи (покой, Rin, τ при −100 пА, как на рис. 1A) и f–I (вставка рис. 1A).
"""
import os

import numpy as np

CODE = os.path.expanduser('~/.brain/samarth/code')
os.chdir(CODE)  # NEURON подхватывает x86_64/ собранных механизмов из текущей папки
from neuron import h  # noqa: E402

h.load_file('stdrun.hoc')
for f in ('template_PRC.hoc', 'template_PRC_FS.hoc', 'template_PRC_SOM.hoc'):
    h.load_file(f)
h.celsius = 30   # parnetX2.hoc
h.dt = 0.01      # parnetX2.hoc (10 мкс)
h.v_init = -75   # parnetX2.hoc


def run(cell, amp_nA, t_on=1000., dur=500., tstop=1800.):
    st = h.IClamp(cell.soma(0.5))
    st.delay, st.dur, st.amp = t_on, dur, amp_nA
    v = h.Vector().record(cell.soma(0.5)._ref_v)
    t = h.Vector().record(h._ref_t)
    nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
    nc.threshold = -10
    sp = h.Vector()
    nc.record(sp)
    h.finitialize(h.v_init)
    h.continuerun(tstop)
    return np.array(t), np.array(v), np.array(sp), t_on, dur


TABLE2 = {'RS': (-77.62, 311.9, 53.1), 'PV': (-82.6, 351.5, 21.), 'SOM': (-67., 400.4, 32.)}
for name, mk in (('RS', h.PRC), ('PV', h.FastSpikingCell), ('SOM', h.SOMCell)):
    cell = mk()
    t, v, sp, t0, dur = run(cell, -0.1)
    rest = v[(t > t0 - 50) & (t < t0)].mean()
    vss = v[(t > t0 + dur - 50) & (t < t0 + dur)].mean()
    rin = (vss - rest) / -0.1  # мВ/нА = МОм
    seg = (t >= t0) & (t < t0 + dur)
    dv = v[seg] - vss
    k = np.argmax(np.abs(dv) < abs(dv[0]) / np.e)
    tau = t[seg][k] - t0
    fi = []
    for amp in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        _, _, sp, t0_, dur_ = run(cell, amp)
        fi.append(((sp >= t0_) & (sp < t0_ + dur_)).sum() / (dur_ / 1000.))
    r = TABLE2[name]
    print(f'{name}: покой {rest:.2f} мВ (статья {r[0]}), Rin {rin:.1f} МОм ({r[1]}), '
          f'τ {tau:.1f} мс ({r[2]}); f–I 50..400 пА: ' + ' '.join(f'{x:.0f}' for x in fi) + ' Гц')
