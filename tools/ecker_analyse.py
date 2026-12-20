"""
Анализ спайков переноса CA3 Ecker (tools/ecker_bench.py) функциями авторов: события высокой активности, повтор
(байесовское декодирование по полям места), частоты, рябь. Запуск — в окружении авторов с Brian2:

    ~/.brain/ecker_venv/bin/python tools/ecker_analyse.py runs/ecker_torch_s12345.npz
"""

import os
import sys

import numpy as np

SRC = os.path.expanduser("~/.brain/ecker_src/ca3net/scripts")
sys.path.insert(0, SRC)
os.environ.setdefault("MPLBACKEND", "Agg")

from detect_oscillations import analyse_rate, ripple, gamma  # noqa: E402
from detect_replay import replay_linear, slice_high_activity  # noqa: E402

d = np.load(sys.argv[1])
rate_pc, rate_bc = d["rate_pc"], d["rate_bc"]
slice_idx = slice_high_activity(rate_pc, th=2, min_len=260)
print("события высокой активности:", len(slice_idx), slice_idx)
pf = os.path.join(SRC, "..", "files", "PFstarts_0.5_linear.pkl")
replay, res = replay_linear(d["pc_t"], d["pc_i"], slice_idx, pf, N=30)
n_sig = sum(1 for v in res.values() if v.get("significance") == 1) if isinstance(res, dict) else 0
print("повтор:", "обнаружен" if not np.isnan(replay) else "нет", f"(значимых событий {n_sig} из {len(slice_idx)})")
m_pc, _, _, _, f_pc, p_pc = analyse_rate(rate_pc, 1000., slice_idx)
m_bc, _, _, _, f_bc, p_bc = analyse_rate(rate_bc, 1000., slice_idx)
print(f"PC {m_pc:.3f} Гц, BC {m_bc:.3f} Гц")
print("рябь PC: %.1f Гц, мощность %.1f; BC: %.1f Гц, мощность %.1f" % (*ripple(f_pc, p_pc, slice_idx), *ripple(f_bc, p_bc, slice_idx)))
print("гамма PC: %.1f Гц, мощность %.1f" % gamma(f_pc, p_pc, slice_idx))
