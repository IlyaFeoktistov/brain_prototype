"""
Сводка профиля способностей по прогонам экзамена (tools/age_exam.py, строки «ПРОФИЛЬ …: k/n»): по каждой строке —
сумма успехов по всем логам и 95% интервал Уилсона (Wilson 1927, https://doi.org/10.1080/01621459.1927.10502953);
у строки CDC — возраст каждого прогона.

    python3 tools/profile_sum.py runs/prof_s1.log runs/prof_s2.log ...
"""

from __future__ import annotations

import math
import re
import sys


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main(paths: list[str]) -> None:
    rows: dict[str, list] = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            m = re.match(r"ПРОФИЛЬ (.+?): (.+)$", line.strip())
            if m:
                rows.setdefault(m.group(1), []).append(m.group(2))
    for name, vals in rows.items():
        frac = [v for v in vals if re.fullmatch(r"\d+/\d+", v)]
        if frac:
            k = sum(int(v.split("/")[0]) for v in frac)
            n = sum(int(v.split("/")[1]) for v in frac)
            lo, hi = wilson(k, n)
            print(f"  {name}: {k}/{n} = {k / max(n, 1):.2f} [{lo:.2f}–{hi:.2f}]  (по прогонам: {' '.join(frac)})")
        else:
            print(f"  {name}: {' '.join(vals)}")
    print(f"прогонов: {len(paths)}")


if __name__ == "__main__":
    main(sys.argv[1:])
