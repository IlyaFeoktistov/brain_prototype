"""
Словарь мозга на ансамблях NEMO (brain/nemo_lex.py — Mitropolsky & Papadimitriou 2023, https://arxiv.org/abs/2306.15364)
— зона под флагом cfg.nemo_lexicon (упрощение: k-cap вместо спайков, заданные блоки звука и значения).

Стык с мозгом:
- звук слова → блок PHON (готовый код слова, как порт слов brain/body.Words: VisionSystemDummy у Spaun); слова сверх
  мест порта (cfg.words_count) спайковый мозг не слышит, словарь их учит;
- значение — блок VISUAL (предмет) или MOTOR (действие): мир показывает то, что называет (родитель называет предмет,
  который ребёнок видит, — Yu & Smith 2012, https://doi.org/10.1016/j.cognition.2012.06.016); у словесного мозга глаза
  и тела нет, значение приходит готовым кодом;
- предложение «существительное глагол» учит словарь шагом авторов (parse_sentence: значения обоих слов включены,
  слова звучат по очереди);
- назвать — значение → NOUN/VERB → PHON (как у авторов testIndexedWord); выход PHON в речь — пока прибор (долг).

Состояние — файл рядом с мозгом (.nemo.pt): веса, хранимые клетки, словарь, генераторы.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import torch

from brain.nemo_lex import MOTOR, NOUN, PHON, VERB, VISUAL, NemoLex

LEXICON_50 = Path("data/learning/lexicon/words50.txt")


def lexicon(path: Path = LEXICON_50) -> tuple[list[str], list[str]]:
    nouns, verbs = [], []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("сущ:"):
            nouns = ln.split(":", 1)[1].split()
        elif ln.startswith("глаг:"):
            verbs = ln.split(":", 1)[1].split()
    return nouns, verbs


class NemoWords:
    # Мест на часть речи: блоки PHON/VISUAL/MOTOR заданы (упрощение), их число — память, не ум. 32 + 32 ≥ вехи «около
    # 50 слов» с запасом; ёмкость зоны словаря 10⁵ клеток — 50 слов держит 48–49/50, 100 — 92/100
    # (docs/transfer/NEMO_TRANSFER.md, tools/nemo_lex_bench.py).
    PER_POS = 32

    def __init__(self, path: Path | None, device, seed: int = 0):
        self.path = path
        self.nouns: list[str] = []
        self.verbs: list[str] = []
        self.sentences = 0
        self.lex = NemoLex(self.PER_POS, self.PER_POS, seed=seed, device=str(device))
        if path is not None and path.exists():
            self.load()

    # --- словарь ---
    def _index(self, word: str, pos: list[str], other: list[str]) -> int | None:
        if word in other:
            return None                          # слово уже другой частью речи — блок значения не тот
        if word not in pos:
            if len(pos) >= self.PER_POS:
                return None
            pos.append(word)
        return pos.index(word)

    def hear_sentence(self, noun: str, verb: str) -> bool:
        """Мир называет предмет и действие, которые показывает: «noun verb.» — шаг учёбы словаря."""

        i = self._index(noun, self.nouns, self.verbs)
        j = self._index(verb, self.verbs, self.nouns)
        if i is None or j is None:
            return False
        self.lex.parse_sentence(i, self.PER_POS + j)
        self.sentences += 1
        return True

    def read(self, text: str) -> tuple[int, int]:
        """Предложения из двух слов — «существительное глагол» (как у авторов); прочие словарь не учат.
        (выучено, пропущено)."""

        done = skip = 0
        for sent in re.split(r"[.!?…\n]+", text):
            toks = re.findall(r"[а-яёa-z]+", sent.lower())
            if not toks or sent.lstrip().startswith("#"):
                continue
            if len(toks) == 2 and self.hear_sentence(*toks):
                done += 1
            else:
                skip += 1
        return done, skip

    def world(self, n: int, nouns: list[str], verbs: list[str], rnd: random.Random) -> None:
        """n предложений мира из случайных пар (как train_random_sentence у авторов)."""

        for _ in range(n):
            self.hear_sentence(rnd.choice(nouns), rnd.choice(verbs))

    # --- назвать ---
    @torch.no_grad()
    def name(self, word: str) -> str | None:
        """Значение слова → какое слово звучит в PHON (None — смесь, не ансамбль)."""

        if word in self.nouns:
            w = self.nouns.index(word)
        elif word in self.verbs:
            w = self.PER_POS + self.verbs.index(word)
        else:
            return None
        out = self.lex.test_word(w)
        if out is None:
            return None
        return self.nouns[out] if out < self.PER_POS and out < len(self.nouns) else \
            self.verbs[out - self.PER_POS] if 0 <= out - self.PER_POS < len(self.verbs) else None

    @torch.no_grad()
    def say_blocks(self, word: str, floor: float = 0.25) -> dict[str, float]:
        """Значение слова → блоки PHON с долей победителей ≥ floor: {слово: доля} — выход словаря в план речи."""

        if word in self.nouns:
            w = self.nouns.index(word)
        elif word in self.verbs:
            w = self.PER_POS + self.verbs.index(word)
        else:
            return {}
        self.lex.test_word(w)
        k = self.lex.k[PHON]
        cnt = torch.bincount(self.lex.winners[PHON] // k, minlength=2 * self.PER_POS).float() / k
        out = {}
        for i in (cnt >= floor).nonzero().squeeze(1).tolist():
            name = self.nouns[i] if i < len(self.nouns) else \
                self.verbs[i - self.PER_POS] if 0 <= i - self.PER_POS < len(self.verbs) else None
            if name is not None:
                out[name] = float(cnt[i])
        return out

    def named(self) -> tuple[list[str], int]:
        """Слова, которые мозг называет по значению, и сколько всего слышал."""

        known = self.nouns + self.verbs
        return [w for w in known if self.name(w) == w], len(known)

    def summary(self) -> str:
        ok, total = self.named()
        return f"словарь NEMO: по значению называет {len(ok)}/{total} (предложений {self.sentences})"

    # --- файл ---
    def save(self) -> None:
        """Связи разреженно: номера ненулевых (Бернулли p — ~5%) и веса только у усиленных (у прочих 1)."""

        if self.path is None:
            return
        x = self.lex
        W = {}
        for (s, d), w in x.W.items():
            blk = w[:x.w[s], :x.w[d]]
            flat = blk.reshape(-1)
            nz = flat.nonzero().squeeze(1)
            val = flat[nz]
            up = (val != 1.0).nonzero().squeeze(1)
            W[f"{s}>{d}"] = (tuple(blk.shape), nz.int().cpu(), up.int().cpu(), val[up].cpu())
        torch.save({"nouns": self.nouns, "verbs": self.verbs, "sentences": self.sentences, "W": W, "w": x.w,
                    "g": x.g.get_state(), "rnd": x.rnd.getstate(), "np": x.np.bit_generator.state}, self.path)

    def load(self) -> None:
        d = torch.load(self.path, map_location="cpu", weights_only=False)
        x = self.lex
        self.nouns, self.verbs, self.sentences = d["nouns"], d["verbs"], d["sentences"]
        for a, wa in d["w"].items():
            x._grow(a, wa)
            x.w[a] = wa
        for (s, t) in list(x.W):
            shape, nz, up, val = d["W"][f"{s}>{t}"]
            flat = torch.zeros(shape[0] * shape[1], device=x.dev)
            vals = torch.ones(len(nz), device=x.dev)
            vals[up.long().to(x.dev)] = val.to(x.dev)
            flat[nz.long().to(x.dev)] = vals
            # Хвост (ещё не стрелявшие клетки ленивой зоны) у авторов не хранится — нули, как при создании.
            full = torch.zeros(x.cap[s], x.cap[t], device=x.dev)
            full[:shape[0], :shape[1]] = flat.view(shape)
            x.W[(s, t)] = full
        x.g.set_state(d["g"])
        x.rnd.setstate(d["rnd"])
        x.np.bit_generator.state = d["np"]
        for a in (PHON, VISUAL, MOTOR, NOUN, VERB):
            x.winners[a], x.fixed[a] = None, False
