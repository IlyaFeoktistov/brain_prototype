"""
Стенд «себя» на словаре NEMO (roles=True): мир подслушанных разговоров (Oshima-Takane 1988,
https://doi.org/10.1017/S0305000900012356 — «я/ты» дети учат из речи, обращённой не к ним). Мама и папа говорят друг
с другом и с ребёнком («нейро»); о ком речь: говорящий — «я/меня», к кому обращаются — «ты/тебя», третий — имя.
Мир показывает, о ком речь (VISUAL), что он делает (MOTOR) и его роль в разговоре (ROLE).

    PYTHONPATH=. .venv/bin/python tools/nemo_self_bench.py [n=600] [every=100] [seed=0] [addr=0.3]
"""

from __future__ import annotations

import random
import sys

import torch

from brain.nemo_lex import NOUN, PHON, ROLE, VISUAL, MOTOR, NemoLex

PEOPLE = ["мама", "папа", "нейро"]
CHILD = 2
ACTS = [("ем", "ешь", "ест"), ("сплю", "спишь", "спит"), ("играю", "играешь", "играет"), ("зовут", "зовут", None)]
PRON = {("я", 0): "я", ("я", 3): "меня", ("ты", 0): "ты", ("ты", 3): "тебя"}
NOUNS = PEOPLE + ["я", "ты", "меня", "тебя"]
VERBS = sorted({v for a in ACTS for v in a if v})


def scene(rnd: random.Random, addr_child: float) -> tuple[str, str, int, int, int | None]:
    while True:
        s = rnd.choice([0, 1])                                   # говорят только взрослые: ребёнок слушает
        a = CHILD if rnd.random() < addr_child else 1 - s
        r = rnd.choice([s, a, 3 - s - a])
        act = rnd.randrange(len(ACTS))
        if r == s:
            noun, form, role = PRON[("я", 3 if act == 3 else 0)], 0, 0
        elif r == a:
            noun, form, role = PRON[("ты", 3 if act == 3 else 0)], 1, 1
        else:
            if act == 3:
                continue                                       # «маму зовут» — другая форма, пропуск
            noun, form, role = PEOPLE[r], 2, None
        return noun, ACTS[act][form], r, act, role


def main(o: dict) -> None:
    n, every = int(o.get("n", 600)), int(o.get("every", 100))
    rnd = random.Random(int(o.get("seed", 0)))
    lex = NemoLex(len(NOUNS), len(VERBS), seed=int(o.get("seed", 0)), roles=True)
    # NemoLex: VISUAL — блок на существительное, MOTOR — на глагол; заняты первые len(PEOPLE) и len(ACTS).
    for i in range(1, n + 1):
        noun, verb, r, act, role = scene(rnd, float(o.get("addr", 0.3)))
        lex.parse_scene(NOUNS.index(noun), len(NOUNS) + VERBS.index(verb), r, act, role)
        if i % every:
            continue
        words = NOUNS + VERBS

        def top(x: torch.Tensor, k: int = 3) -> str:
            v, j = x.topk(k)
            return " ".join(f"{words[int(b)]} {float(f):.2f}" for f, b in zip(v, j) if f > 0.05)

        names = [top(lex.speak_from({VISUAL: p}), 2) for p in range(3)]
        und = {w: lex.understand(NOUNS.index(w)) for w in ("я", "тебя", "нейро")}
        und_s = "; ".join(f"{w}→роль {u[ROLE][0]:.2f}/{u[ROLE][1]:.2f} кто {' '.join(f'{u[VISUAL][p]:.2f}' for p in range(3))}"
                          for w, u in und.items())
        me = top(lex.speak_from({VISUAL: CHILD, ROLE: 0}))
        print(f"{i}: имена [{' | '.join(names)}]; понимание {und_s}; о себе говоря → {me}", flush=True)


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
