"""
Словарь на ансамблях — NEMO, Mitropolsky & Papadimitriou 2023, «The Architecture of a Biologically Plausible Language
Organ», https://arxiv.org/abs/2306.15364 (код авторов: github.com/dmitropolsky/assemblies, learner.py + brain.py,
копия ~/.brain/nemo_src). Перенос на torch/GPU построчно по brain.py: зоны словаря «ленивые», как у авторов — хранятся
только когда-либо стрелявшие клетки, для прочих n − w входы новых кандидатов выбираются из хвоста биномиального
распределения (k выборок усечённого нормального выше квантиля (n − w − k)/(n − w)); lex_explicit=True — зона целиком
(плотные матрицы, проверка приближения).

Устройство (как у авторов):
- зоны: PHON (звук слова, явная: блок k=100 клеток на слово), VISUAL (предмет, блок на существительное), MOTOR
  (действие, блок на глагол) — заданы; NOUN и VERB (словарь, n клеток, k=50) — учатся;
- шаг: вход клетки = сумма весов от победителей источников; победители — k клеток с наибольшим входом (k-cap —
  торможение зоны; при равенстве — раньше стрелявшая, heapq.nlargest); закреплённая зона (activate) не меняется;
- связи: Бернулли p=0.05, вес 1; хеббово усиление w *= 1+β на парах (победитель источника, новый победитель цели),
  β = 0.06; нормировки нет;
- учёба: предложение «существительное глагол» — VISUAL и MOTOR слов включены, по слову: PHON слова → project_star
  (1 раз PHON/VISUAL/MOTOR → NOUN, VERB; 2 раза с рекуррентой и обратно в PHON);
- проверка: VISUAL (или MOTOR) слова → NOUN (VERB) → PHON; названо, если ≥75% победителей PHON — блок слова.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from scipy.stats import binom, truncnorm

PHON, VISUAL, MOTOR, NOUN, VERB = "PHON", "VISUAL", "MOTOR", "NOUN", "VERB"
ROLE = "ROLE"       # [не у авторов] роль в разговоре: блок 0 — тот, кто говорит, 1 — к кому обращаются (roles=True)

# Пары (источник, цель), по которым идёт проекция у авторов (project_star, testIndexedWord) — только их храним.
PAIRS = [(PHON, NOUN), (PHON, VERB), (VISUAL, NOUN), (MOTOR, VERB), (NOUN, NOUN), (VERB, VERB), (NOUN, PHON),
         (VERB, PHON)]


class NemoLex:
    def __init__(self, num_nouns: int, num_verbs: int, lex_n: int = 100000, lex_k: int = 50, phon_k: int = 100,
                 ctx_k: int = 100, p: float = 0.05, beta: float = 0.06, proj_rounds: int = 2, seed: int = 0,
                 device: str = "cuda", lex_explicit: bool = False, cap: int = 4096, roles: bool = False,
                 homeo: bool = False):
        self.dev = torch.device(device)
        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        self.rnd = random.Random(seed)
        self.np = np.random.default_rng(seed)
        self.p = p
        self.num_nouns, self.num_verbs = num_nouns, num_verbs
        self.lex_size = num_nouns + num_verbs
        self.beta, self.proj_rounds = beta, proj_rounds
        self.n = {PHON: self.lex_size * phon_k, VISUAL: num_nouns * ctx_k, MOTOR: num_verbs * ctx_k,
                  NOUN: lex_n, VERB: lex_n}
        self.k = {PHON: phon_k, VISUAL: ctx_k, MOTOR: ctx_k, NOUN: lex_k, VERB: lex_k}
        # [не у авторов] roles: зона ROLE (2 блока) → NOUN, и обратные проекции NOUN → VISUAL/ROLE (понимание: слово →
        # значение) — учатся тем же Хеббом, пока значение включено миром. Без roles — ровно как у авторов.
        self.roles = roles
        # Гомеостаз (Papadimitriou et al. 2020, https://doi.org/10.1073/pnas.2001893117: «through plasticity — gigantic
        # synaptic weights after a long time… homeostasis through renormalization»; в NEMO у Dabagia et al. 2023,
        # https://arxiv.org/abs/2306.03812, входные веса нейрона после раунда нормируются): после каждого предложения
        # входные веса клетки от каждой зоны — к их числу (средний вес 1, как у ленивого хвоста). В коде авторов нет —
        # без него словарь после новых уроков терял старые слова (зерно 1: 49 → 44, tools/nemo_self_bench.py).
        self.homeo = homeo
        self.homeo_targets = (NOUN, VERB)    # зоны словаря; выход в PHON — как у авторов (нормировка его делила «я»
        #                                     между «я/меня» и «ем/сплю», tools/nemo_self_bench.py)
        self.pairs = list(PAIRS)
        if roles:
            self.n[ROLE], self.k[ROLE] = 2 * ctx_k, ctx_k
            self.pairs += [(ROLE, NOUN), (NOUN, VISUAL), (NOUN, ROLE)]
        self.explicit = {a: True for a in self.n}
        if not lex_explicit:
            self.explicit[NOUN] = self.explicit[VERB] = False
        # w — число хранимых клеток (у явной зоны — все), cap — выделено памяти.
        self.w = {a: (self.n[a] if self.explicit[a] else 0) for a in self.n}
        self.cap = {a: (self.n[a] if self.explicit[a] else cap) for a in self.n}
        self.W = {}
        for s, d in self.pairs:
            self.W[(s, d)] = self._bern(self.cap[s], self.cap[d])
            if not self.explicit[s]:
                self.W[(s, d)][self.w[s]:] = 0.0
            if not self.explicit[d]:
                self.W[(s, d)][:, self.w[d]:] = 0.0
        self.winners: dict[str, torch.Tensor | None] = {a: None for a in self.n}
        self.fixed = {a: False for a in self.n}
        self.plastic = True

    def _bern(self, *shape) -> torch.Tensor:
        return (torch.rand(*shape, generator=self.g, device=self.dev) < self.p).float()

    def _grow(self, area: str, need: int) -> None:
        if need <= self.cap[area]:
            return
        new = max(need, 2 * self.cap[area])
        for (s, d), w in list(self.W.items()):
            if s == area or d == area:
                r = new if s == area else w.shape[0]
                c = new if d == area else w.shape[1]
                x = torch.zeros(r, c, device=self.dev)
                x[:w.shape[0], :w.shape[1]] = w
                self.W[(s, d)] = x
        self.cap[area] = new

    # --- основа (brain.py) ---
    def activate(self, area: str, index: int) -> None:
        k = self.k[area]
        self.winners[area] = torch.arange(index * k, (index + 1) * k, device=self.dev)
        self.fixed[area] = True

    def project(self, proj: dict[str, list[str]]) -> None:
        srcs_of: dict[str, list[str]] = {}
        for s, ds in proj.items():
            for d in ds:
                srcs_of.setdefault(d, []).append(s)
        for s in proj:
            if self.winners[s] is None:
                raise ValueError(f"проекция из зоны без ансамбля: {s}")
        new = {d: self._project_into(d, srcs) for d, srcs in srcs_of.items()}
        for d, w in new.items():
            self.winners[d] = w

    def _project_into(self, d: str, srcs: list[str]) -> torch.Tensor:
        wd, k = self.w[d], self.k[d]
        if self.fixed[d]:
            new, nfirst = self.winners[d], 0
        else:
            prev = torch.zeros(wd, device=self.dev)
            for s in srcs:
                prev += self.W[(s, d)].index_select(0, self.winners[s])[:, :wd].sum(0)
            sizes = [len(self.winners[s]) for s in srcs]
            total_k = sum(sizes)
            if not self.explicit[d]:
                eff_n = self.n[d] - wd
                if eff_n <= k:
                    raise RuntimeError(f"зона {d} мала для {k} новых победителей")
                alpha = binom.ppf((eff_n - k) / eff_n, total_k, self.p)
                mu = total_k * self.p
                std = math.sqrt(total_k * self.p * (1.0 - self.p))
                cand = (mu + truncnorm.rvs((alpha - mu) / std, np.inf, scale=std, size=k,
                                           random_state=self.np)).round(0)
                cand = np.minimum(cand, total_k)
                allin = torch.cat([prev, torch.as_tensor(cand, dtype=torch.float32, device=self.dev)])
            else:
                allin = prev
            # k наибольших, при равенстве — меньший номер (heapq.nlargest устойчив).
            order = torch.sort(allin, descending=True, stable=True).indices[:k]
            new = order.clone()
            nfirst = 0
            if not self.explicit[d]:
                first_in = []
                for i in range(k):
                    if int(order[i]) >= wd:
                        first_in.append(float(allin[order[i]]))
                        new[i] = wd + nfirst
                        nfirst += 1
                if nfirst:
                    self._add_cells(d, srcs, sizes, total_k, first_in)
        if self.plastic and self.beta > 0:
            c = new
            for s in srcs:
                w = self.W[(s, d)]
                r = self.winners[s]
                w[r[:, None], c[None, :]] *= 1.0 + self.beta
        return new

    def _add_cells(self, d: str, srcs: list[str], sizes: list[int], total_k: int, first_in: list[float]) -> None:
        """Новые клетки цели: вход каждой (число связей) делится по источникам случайным выбором слотов, связи от
        победителей источника — ровно столько, от прочих клеток — Бернулли p; связи остальных зон к ним и их ко всем —
        Бернулли p (brain.py project_into, хвост)."""

        wd, m = self.w[d], len(first_in)
        self._grow(d, wd + m)
        edges = np.cumsum([0] + sizes)
        split = np.zeros((m, len(srcs)), dtype=int)
        for i, x in enumerate(first_in):
            idx = self.np.choice(total_k, int(x), replace=False)
            split[i] = np.histogram(idx, bins=edges)[0]
        cols = slice(wd, wd + m)
        for j, s in enumerate(srcs):
            W = self.W[(s, d)]
            ws = self.w[s]
            W[:ws, cols] = self._bern(ws, m)
            win = self.winners[s]
            W[win, cols] = 0.0
            nw = len(win)
            for i in range(m):
                pick = win[torch.as_tensor(self.np.choice(nw, int(split[i, j]), replace=False), device=self.dev,
                                           dtype=torch.long)]
                W[pick, wd + i] = 1.0
        for (s, dd), W in self.W.items():
            if dd == d and s not in srcs:
                W[:self.w[s], cols] = self._bern(self.w[s], m)
        self.w[d] = wd + m
        for (s, o), W in self.W.items():
            if s == d:
                W[cols, :self.w[o]] = self._bern(m, self.w[o])

    def explicit_index(self, area: str, min_overlap: float = 0.75) -> int | None:
        w = self.winners[area]
        k = self.k[area]
        blocks = torch.bincount(w // k, minlength=self.n[area] // k)
        i = int(blocks.argmax())
        return i if blocks[i] >= min_overlap * k else None

    # --- обучение (learner.py) ---
    def project_star(self) -> None:
        pm = {PHON: [NOUN, VERB]}
        if self.winners[MOTOR] is not None:
            pm[MOTOR] = [VERB]
        if self.winners[VISUAL] is not None:
            pm[VISUAL] = [NOUN]
        if self.roles and self.winners[ROLE] is not None:
            pm[ROLE] = [NOUN]
        self.project(pm)
        pm[NOUN] = [PHON, NOUN]
        pm[VERB] = [PHON, VERB]
        if self.roles:
            # Понимание: ансамбль слова учит связь к включённому значению (зона значения закреплена — не меняется).
            pm[NOUN] += [a for a in (VISUAL, ROLE) if self.winners[a] is not None]
        for _ in range(self.proj_rounds):
            self.project(pm)

    def clear_context(self) -> None:
        self.winners[VISUAL] = self.winners[MOTOR] = None
        if self.roles:
            self.winners[ROLE] = None

    def parse_sentence(self, noun: int, verb: int) -> None:
        """verb — индекс слова (num_nouns … lex_size − 1), как у авторов."""

        self.activate(VISUAL, noun)
        self.activate(MOTOR, verb - self.num_nouns)
        self.activate(PHON, noun)
        self.project_star()
        self.activate(PHON, verb)
        self.project_star()
        self.clear_context()
        self._homeostasis()

    @torch.no_grad()
    def _homeostasis(self) -> None:
        if not self.homeo:
            return
        for (s, d), W in self.W.items():
            if d not in self.homeo_targets:
                continue
            blk = W[:self.w[s], :self.w[d]]
            tot = blk.sum(0)
            cnt = (blk != 0).sum(0).float()
            blk.mul_(torch.where(tot > 0, cnt / tot.clamp(min=1e-9), torch.ones_like(tot)))

    def train_random_sentence(self) -> None:
        noun = self.rnd.randint(0, self.num_nouns - 1)
        verb = self.rnd.randint(self.num_nouns, self.lex_size - 1)
        self.parse_sentence(noun, verb)

    @torch.no_grad()
    def test_word(self, w: int) -> int | None:
        plastic = self.plastic
        self.plastic = False
        self.fixed[PHON] = False
        if w < self.num_nouns:
            self.activate(VISUAL, w)
            ctx, lex = VISUAL, NOUN
        else:
            self.activate(MOTOR, w - self.num_nouns)
            ctx, lex = MOTOR, VERB
        self.project({ctx: [lex]})
        self.project({lex: [PHON]})
        out = self.explicit_index(PHON)
        self.clear_context()
        self.plastic = plastic
        return out

    # --- [не у авторов] сцена с явными значениями и понимание (roles=True, brain/nemo_words.py «себя») ---
    def parse_scene(self, noun: int, verb: int, visual: int, motor: int, role: int | None) -> None:
        """Предложение «noun verb» (номера слов PHON), пока мир показывает: VISUAL visual (кто), MOTOR motor (что
        делает), ROLE role (роль того, о ком речь: 0 — говорящий, 1 — к кому обращаются, None — третье лицо). Формы
        одного действия («ем/ешь/ест») — разные слова с одним блоком MOTOR."""

        # Значение местоимения — роль в разговоре, не лицо (дейксис): лицо при «я/ты» каждый раз другое, и общий блок
        # лица склеивал все ансамбли NOUN в один (tools/nemo_self_bench.py: пересечение 46–50 из 50).
        if role is None:
            self.activate(VISUAL, visual)
        else:
            self.activate(ROLE, role)
        self.activate(MOTOR, motor)
        self.activate(PHON, noun)
        self.project_star()
        self.activate(PHON, verb)
        self.project_star()
        self.clear_context()
        self._homeostasis()

    def _blocks(self, area: str) -> torch.Tensor:
        k = self.k[area]
        return torch.bincount(self.winners[area] // k, minlength=self.n[area] // k).float() / k

    @torch.no_grad()
    def speak_from(self, ctx: dict[str, int]) -> torch.Tensor:
        """Значения ctx (зона → блок) → NOUN → PHON; доля победителей PHON в блоке каждого слова."""

        plastic, self.plastic = self.plastic, False
        self.fixed[PHON] = False
        for a, i in ctx.items():
            self.activate(a, i)
        self.project({a: [NOUN] for a in ctx})
        self.project({NOUN: [PHON]})
        out = self._blocks(PHON)
        self.clear_context()
        self.plastic = plastic
        return out

    @torch.no_grad()
    def understand(self, word: int) -> dict[str, torch.Tensor]:
        """Услышанное слово → NOUN → значение: доли блоков VISUAL и ROLE (понимание, обратные проекции)."""

        plastic, self.plastic = self.plastic, False
        self.activate(PHON, word)
        self.project({PHON: [NOUN]})
        for a in (VISUAL, ROLE):
            self.fixed[a] = False
        self.project({NOUN: [VISUAL, ROLE]})
        out = {a: self._blocks(a) for a in (VISUAL, ROLE)}
        self.fixed[PHON] = False
        self.clear_context()
        self.plastic = plastic
        return out
