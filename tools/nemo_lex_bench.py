"""
Ёмкость словаря NEMO на GPU (brain/nemo_lex.py): случайные предложения «существительное глагол» до тех пор, пока все
слова не называются по значению (протокол train_experiment_randomized авторов). Сверка с кодом авторов
(~/.brain/nemo_driver/lex_cap.py, LEX_n 10⁴): 5+5 слов — 130 предложений, 10+10 — 290.

    PYTHONPATH=. .venv/bin/python tools/nemo_lex_bench.py nouns=25 max=3000 [lex_n=100000] [explicit=1] [stop=0] [every=10] [seed=0]
"""

from __future__ import annotations

import sys
import time

import torch

from brain.nemo_lex import NemoLex


def main(o: dict) -> None:
    nn = int(o.get("nouns", 5))
    nv = int(o.get("verbs", nn))
    every, mx = int(o.get("every", 10)), int(o.get("max", 2000))
    net = NemoLex(nn, nv, lex_n=int(o.get("lex_n", 100000)), seed=int(o.get("seed", 0)),
                  lex_explicit=o.get("explicit") == "1")
    tic = time.time()
    print(f"слов {nn}+{nv}, зона словаря {net.n['NOUN']} ({'явная' if net.explicit['NOUN'] else 'ленивая'}), память {torch.cuda.memory_allocated() / 2**30:.2f} ГБ",
          flush=True)
    for i in range(1, mx + 1):
        net.train_random_sentence()
        if i % every == 0:
            res = [net.test_word(w) for w in range(net.lex_size)]
            ok = sum(r == w for r, w in enumerate(res))
            print(f"  предложений {i}: называет {ok}/{net.lex_size} (не-ансамбль {res.count(None)}) "
                  f"хранится {net.w['NOUN']}+{net.w['VERB']} кл. ({time.time() - tic:.0f} с)", flush=True)
            if ok == net.lex_size and o.get("stop", "1") == "1":
                break


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
