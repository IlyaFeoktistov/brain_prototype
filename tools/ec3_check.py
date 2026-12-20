"""Сверка клетки EC III (brain/ec3_persistent.py) с эталоном Jochems & Yoshida 2015 (~/.brain/jochems_tools/fig1.py).
Эталон NEURON: 0.15 нА × 2 с → 317 спайков за 60 с (11.2 Гц в 5–10 с, далее 5.2); 0.3 × 200 мс → 293; 0.15 × 200 → 3;
0.5 × 200 → 301; 0.3 × 500 → 304."""
import sys, torch
from brain.ec3_persistent import EC3Cells, DT
cases = [(0.15, 2000), (0.3, 200), (0.15, 200), (0.5, 200), (0.3, 500)]
ref = [317, 293, 3, 301, 304]
T = float(sys.argv[1]) if len(sys.argv) > 1 else 60000
c = EC3Cells(len(cases), "cpu")
amp = torch.tensor([a for a, _ in cases], dtype=torch.float64)
end = torch.tensor([5000 + d for _, d in cases], dtype=torch.float64)
cnt = torch.zeros(len(cases)); win = torch.zeros(len(cases), int(T // 5000))
for k in range(int(T / DT)):
    t = k * DT
    i = torch.where((t >= 5000) & (t < end), amp, torch.zeros_like(amp))
    s = c.step(i)
    cnt += s; win[:, int(t // 5000)] += s
for j, (a, d) in enumerate(cases):
    print(f"{a} нА × {d} мс: спайков {int(cnt[j])} (эталон {ref[j]}), Гц по 5 с: {' '.join(f'{x/5:.1f}' for x in win[j].tolist())}")
