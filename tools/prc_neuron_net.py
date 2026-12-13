"""Эталон PRC: вся сеть Samarth et al. 2017 (doi 10.1007/s00429-016-1210-4) в NEURON по коду авторов.

Код авторов (github.com/cyneuro/Amygdala, .../source_material/Paired; копия — ~/.brain/samarth/code)
берётся как есть: parnetX2.hoc исполняется до строки запуска ({pc.timeout(0)}), меняется только
tstop (у авторов 110000). Сеть — сохранённые матрицы connsheet/affconns, протокол — «две точки».
Сохраняет: спайки всех клеток и сегментов коры, трассы сомы нескольких клеток, can/cam/w
нескольких синапсов кора → RS и RS → RS.

    ~/.brain/nrnenv/bin/python tools/prc_neuron_net.py --tstop 1100 --out runs/prc_ref_1100.npz
"""
import argparse
import os
import re
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--tstop', type=float, default=1100.)
ap.add_argument('--out', default='runs/prc_ref.npz')
args = ap.parse_args()
out = os.path.abspath(args.out)

CODE = os.path.expanduser('~/.brain/samarth/code')
os.chdir(CODE)
from neuron import h  # noqa: E402

src = open('parnetX2.hoc').read()
head = src[:src.index('{pc.timeout(0)}')]          # всё до запуска — без изменений
head, n = re.subn(r'\ntstop = 110000', f'\ntstop = {args.tstop}', head)
assert n == 1, 'tstop авторов не найден'
h(head)

N = int(h.NCELL)
types = np.array([h.types.x[i] for i in range(N)], dtype=int)
rec = {}
t_vec = h.Vector().record(h._ref_t, h.vdt)
pick = {'RS': [int(i) for i in np.where(types == 1)[0][::50]],
        'PV': [int(i) for i in np.where(types == 3)[0][::15]],
        'SOM': [int(i) for i in np.where(types == 4)[0][::15]]}
vs = {}
for name, ids in pick.items():
    for i in ids:
        vs[i] = h.Vector().record(h.pc.gid2cell(i).soma(0.5)._ref_v, h.vdt)
syn_rec = []
for i in pick['RS']:
    cell = h.pc.gid2cell(i)
    for j in range(int(cell.synlist.count())):
        s = cell.synlist.o(j)
        if s.hname().startswith('Newglu['):
            syn_rec.append((i, s.source, h.Vector().record(s._ref_w, h.vdt),
                            h.Vector().record(s._ref_can, h.vdt), h.Vector().record(s._ref_cam, h.vdt)))
            if sum(1 for r in syn_rec if r[0] == i) >= 2:
                break

h('{pc.timeout(0)}')
h('{pc.set_maxstep(10)}')
t0 = time.time()
h.stdinit()
h.pc.psolve(args.tstop)
wall = time.time() - t0
print(f'tstop {args.tstop} мс за {wall:.1f} с ({wall / args.tstop * 1000:.2f} с на 1 с модели)')

spk_t = np.array(h.tvec)
spk_id = np.array(h.idvec, dtype=int)
np.savez_compressed(
    out, spk_t=spk_t, spk_id=spk_id, types=types, t=np.array(t_vec),
    v_ids=np.array(list(vs)), v=np.array([np.array(v) for v in vs.values()]),
    syn_post=np.array([r[0] for r in syn_rec]), syn_pre=np.array([r[1] for r in syn_rec]),
    syn_w=np.array([np.array(r[2]) for r in syn_rec]), syn_can=np.array([np.array(r[3]) for r in syn_rec]),
    syn_cam=np.array([np.array(r[4]) for r in syn_rec]), wall=wall)
cells = spk_id < N
for name, tp in (('RS', 1), ('PV', 3), ('SOM', 4)):
    m = cells & (types[np.minimum(spk_id, N - 1)] == tp)
    print(f'{name}: {m.sum()} спайков, {len(np.unique(spk_id[m]))} клеток')
print(f'кора: {(~cells).sum()} спайков, сегментов {len(np.unique(spk_id[~cells]))}')
print('сохранено', out)
