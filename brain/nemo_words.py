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

from brain.nemo_lex import MOTOR, NOUN, PHON, ROLE, VERB, VISUAL, NemoLex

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
        # roles: зона ROLE и понимание (слово → значение) для «себя» (cfg.nemo_self); homeo — гомеостаз весов словаря
        # (без него новые уроки стирали старые слова: 49 → 44, с ним 50 → 50 на 2 зёрнах).
        self.lex = NemoLex(self.PER_POS, self.PER_POS, seed=seed, device=str(device), roles=True, homeo=True)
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

    # --- «себя» (cfg.nemo_self): подслушанные разговоры, Oshima-Takane 1988 ---
    PEOPLE = ("мама", "папа")
    ACTS = (("ем", "ешь", "ест"), ("сплю", "спишь", "спит"), ("играю", "играешь", "играет"), ("зовут", "зовут", None))
    SPEAKER, ADDRESSEE = 0, 1                  # блоки ROLE

    def overhear(self, n: int, name: str, rnd: random.Random, addr_child: float = 0.3) -> None:
        """n фраз мира: говорят только взрослые (мама, папа) — друг другу или ребёнку (name); о ком речь: говорящий —
        «я/меня», к кому обращаются — «ты/тебя», третий — имя (у «зовут» — только «меня/тебя зовут»). Мир показывает
        лицо (у имени), роль (у местоимения — значение местоимения роль, не лицо: дейксис) и действие."""

        people = list(self.PEOPLE) + [name]
        for _ in range(n):
            s = rnd.randrange(2)
            a = 2 if rnd.random() < addr_child else 1 - s
            r = rnd.choice([s, a, 3 - s - a])
            act = rnd.randrange(len(self.ACTS))
            if r == s:
                noun, form, role = ("меня" if act == 3 else "я"), 0, self.SPEAKER
            elif r == a:
                noun, form, role = ("тебя" if act == 3 else "ты"), 1, self.ADDRESSEE
            elif act == 3:
                continue
            else:
                noun, form, role = people[r], 2, None
            i = self._index(noun, self.nouns, self.verbs)
            j = self._index(self.ACTS[act][form], self.verbs, self.nouns)
            base = self.ACTS[act][2] or self.ACTS[act][0]
            m = self._index(base, self.verbs, self.nouns)          # блок действия — у формы третьего лица
            vis = self._index(people[r], self.nouns, self.verbs)
            if None in (i, j, m, vis):
                continue
            self.lex.parse_scene(i, self.PER_POS + j, vis, m, role)
            self.sentences += 1

    def _phon(self, x: torch.Tensor, floor: float) -> dict[str, float]:
        out = {}
        for i in (x >= floor).nonzero().squeeze(1).tolist():
            name = self.nouns[i] if i < len(self.nouns) else \
                self.verbs[i - self.PER_POS] if 0 <= i - self.PER_POS < len(self.verbs) else None
            if name is not None:
                out[name] = float(x[i])
        return out

    @torch.no_grad()
    def addressed(self, words: list[str]) -> float:
        """Насколько реплика — обо мне: сильнейшая роль «к кому обращаются» у понятых слов (услышанное «ты/тебя» в
        реплике, обращённой ко мне, — это я: точка зрения слушающего)."""

        best = 0.0
        for w in words:
            if w in self.nouns:
                best = max(best, float(self.lex.understand(self.nouns.index(w))[ROLE][self.ADDRESSEE]))
        return best

    @torch.no_grad()
    def about_me(self, name: str, floor: float = 0.25, name_gain: float = 0.7) -> dict[str, float]:
        """Высказывание о себе, когда говорю я: роль «говорящий» → «я», моё лицо → имя; градиент плана (GODIVA): роль
        первой, имя слабее (name_gain [подбор: только порядок «я» → имя])."""

        out = self._phon(self.lex.speak_from({ROLE: self.SPEAKER}), floor)
        if name in self.nouns:
            for w, f in self._phon(self.lex.speak_from({VISUAL: self.nouns.index(name)}), floor).items():
                out[w] = max(out.get(w, 0.0), name_gain * f)
        return out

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

        # Формы одного слова (лексемы: «ем/ешь/ест», «я/меня», «ты/тебя») делят одно значение — по значению называется
        # одна из них; в словаре ребёнка это одно слово (опросник CDI считает лексемы).
        groups = [set(a) - {None} for a in self.ACTS] + [{"я", "меня"}, {"ты", "тебя"}]
        lexemes: list[set[str]] = []
        for w in self.nouns + self.verbs:
            g = next((x for x in groups if w in x), {w})
            if g not in lexemes:
                lexemes.append(g)
        ok = []
        for g in lexemes:
            if any(self.name(w) in g for w in g if w in self.nouns or w in self.verbs):
                ok.append("/".join(w for w in sorted(g) if w in self.nouns or w in self.verbs))
        return ok, len(lexemes)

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
