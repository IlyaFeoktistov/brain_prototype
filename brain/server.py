"""
Веб-интерфейс анатомического мозга — главный ввод: разговор, уроки и
наблюдение.

    python -m brain.server            # http://localhost:8000

Мозг не загружается сам: в интерфейсе сначала выбирают сохранённый или
создают новый (размер — число нейронов, клетки делятся между зонами сами,
anatomy.area_sizes).

Разговор — через мир, как в мессенджере (brain/session.py): реплика
человека появляется на экране мира, мозг читает её глазом и печатает ответ
рукой; «верно» / «неверно» — вкус-награда. Уроки — учитель мира
(brain/teacher.py). Мозг живёт в одном рабочем потоке (видеокарта).

Наблюдение не тормозит сеть: спайки забираются раз в ~50 мс реального
времени одним снимком (engine.on_chunk), карточки клеток и синапсов
читаются рядом с потоком мозга, только по запросу.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import Future
from pathlib import Path
import os
import queue
import threading
import time

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from brain import anatomy, flags, neuron, places
from brain.config import BRAINS, BrainConfig, brain_path
from brain.presets import PRESETS
from brain.engine import KINDS
from brain.mind import Mind, describe_saved
from brain.session import Session
from brain.teacher import Teacher
from brain.view import Sight
from brain.world import ROWS


WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
STATUS_SECONDS = 0.5
# Глаз и рука (brain/view.py) — снимок раз в столько секунд (~5 Гц).
VIEW_SECONDS = 0.2
# Жизнь в тишине (флаг в интерфейсе): мозг живёт окнами по столько мс.
LIVE_WINDOW_MS = 100.0
# Медленный гомеостаз живого мозга (галка в вебе, «обычный» режим): тот же регулятор,
# что при развитии (engine.homeostasis_update), но в SLOW_HOMEO раз медленнее.
# Развитие — ускоренный режим: 30 с модельного времени ~ сутки настоящей подстройки
# (масштабирование синапсов и собственная возбудимость — 24–48 ч, Turrigiano et al.
# 1998, https://doi.org/10.1038/36103) → 24 ч / 30 с = 2880 [своё: сопоставление
# «развитие ≈ сутки»]. За сессию в вебе сдвиг — доли мВ: правильность, а не «доделка».
SLOW_HOMEO = 2880.0
HOMEO_WINDOW_MS = 1000.0

# Системы мозга для показа (порядок срезов в микроскопе); зона без системы —
# «прочее».
SYSTEMS = (
    ("Кора", ("visual", "letters", "auditory", "association", "prefrontal", "goal", "category", "limbic",
              "motor", "premotor", "hand")),
    ("Таламус", ("lgn", "mgn", "md", "thalamus", "vl_cb", "trn", "trn_mgn", "trn_md", "trn_motor")),
    ("Слуховой ствол", ("cn", "vnll", "ic")),
    ("Взгляд", ("colliculus",)),
    ("Базальные ганглии", ("striatum_d1", "striatum_d2", "fsi", "gpe", "stn", "gpi")),
    ("Гиппокамп", ("entorhinal", "dentate", "ca3", "ca1")),
    ("Мозжечок", ("granule", "purkinje", "dcn", "io")),
    ("Миндалина и награда", ("amygdala", "cea", "vta", "lhb")),
    ("Модуляторы и сон", ("lc", "raphe", "nbm", "orexin", "vlpo", "scn", "dmh")),
)


class Murmur:
    """
    «Бормотание» — прибор, не выход мозга (ISSUES 58: речевого выхода у мозга пока нет; заменить на речевую моторную
    кору с выбором слова петлёй ПФК — BG — таламус). Как электрод у человека, читающий клетки понятий (Quiroga et
    al. 2005, https://doi.org/10.1038/nature03687): когда слово звучит в чате, прибор запоминает CELLS самых
    избирательных к нему клеток L2/3 E ассоциативной коры (прибавка к тишине на это слово минус средняя прибавка на
    другие услышанные — как отбор клеток понятий по ответу); в тишине смотрит, какая доля этих клеток выстрелила за
    окно, и сравнивает с фоном того же слова (скользящие среднее и разброс, τ BASE_MS). Выше фона на Z_SAID разбросов —
    слово «на уме», печатается в «Мысли». На мозг прибор не действует. Знает только услышанные слова; отпечатки — в
    памяти сервера (после перезапуска слова надо сказать снова).
    По месту (плитка порта) читать нельзя: в L4 слово на своей плитке, но в L2/3 расходится пятном шире плитки
    (σ связей ~125 мкм против плитки ~75 мкм) и слабо — пятно на слово +2 разброса (tools/murmur_check.py, 2026-12-15).
    """

    BASE_MS = 10_000.0     # память фона слова: 10 с — дольше любого слова, короче смены состояния (сон)
    Z_SAID = 6.0           # выше фона на 6 биномиальных разбросов: шум 40 клеток памяти — до z 4.3 (клетки коррелированы), вспомненный партнёр — z 16 (2026-12-16) [подобрано, ISSUES 58]
    CELLS = 40             # клеток на слово, как у считывания порта слов (ISSUES 31) [подобрано]
    # Речевой выход (cfg.speech_out): прибор читает рот (brain/body.Mouth) — слово сказано, пока его громкость > 0.

    def __init__(self, brain, vocab: list[str]):
        self.vocab = vocab
        self.mouth = None
        sensor = next(x for x in brain.sensors if x.name == "words")
        pop = brain.areas[sensor.area].layers["L23"]["E"]
        self.tiles = None
        if getattr(brain.cfg, "speech_out", False) and "motor" in brain.areas:
            # Речевой выход (cfg.speech_out): прибор — электрод на «рот», плитки слов речевой моторной коры L2/3.
            # Слово мозг выбрал сам (BG → таламус → моторная кора); у каждого слова своя плитка, отпечатки не нужны.
            from brain.body import Mouth

            self.mouth = Mouth(brain)
            self.cells = torch.arange(brain.n, device=brain.device)
            self.tiles = self.mouth.tiles
        elif getattr(brain.cfg, "pair_ca3", False) and "ca3" in brain.circuits \
                and getattr(brain.circuits["ca3"], "words", None) is not None:
            # Память пар на CA3 (brain/word_ca3.py): прибор читает пирамидные CA3, как клетки понятий у Quiroga.
            mem = brain.areas["ca3"].E
            self.cells = torch.arange(mem.start, mem.stop, device=brain.device)
        elif "pair_memory" in brain.areas:
            # С памятью пар (упрощение вместо гиппокампа, ISSUES 61) прибор читает её клетки E — как клетки понятий
            # медиальной височной доли у Quiroga. L2/3 коры отвечает на любое слово широким пятном: отобранные там
            # клетки стреляли на 55–75% после чужих слов, фон прибора раздувался, ничего не печаталось (2026-12-16).
            mem = brain.areas["pair_memory"].E
            self.cells = torch.arange(mem.start, mem.stop, device=brain.device)
        else:
            self.cells = torch.arange(pop.start, pop.start + pop.size, device=brain.device)
        self.device = brain.device
        self.gains: dict[int, torch.Tensor] = {}          # слово → средняя прибавка клеток L2/3 E к тишине
        self.pick: dict[int, torch.Tensor] = {}           # слово → его CELLS клеток (номера внутри L2/3)
        self.mean: dict[int, float] = {}
        self.var: dict[int, float] = {}
        self.lived: dict[int, float] = {}
        self.above: list[str] = []

    def name(self, w: int) -> str:
        return self.vocab[w] if w < len(self.vocab) else f"слово {w + 1}"

    def learn(self, w: int, gain: torch.Tensor) -> None:
        """Слово w прозвучало: прибавка клеток L2/3 E к тишине — средняя по услышанному (WordsLife.reply)."""

        self.gains[w] = gain.to(self.device)
        if self.tiles is not None:
            # Моторная кора: слово — его плитка (Murmur.__init__), отбирать клетки не нужно.
            for v in self.gains:
                self.pick[v] = self.tiles[v]
                self.mean.setdefault(v, 0.0)
                self.var.setdefault(v, 0.0)
                self.lived.setdefault(v, 0.0)
            return
        for v, g in self.gains.items():
            others = [x for u, x in self.gains.items() if u != v]
            sel = g - torch.stack(others).mean(0) if others else g
            self.pick[v] = sel.topk(min(self.CELLS, sel.numel())).indices
            self.mean.setdefault(v, 0.0)
            self.var.setdefault(v, 0.0)
            self.lived.setdefault(v, 0.0)

    def read(self, rates: torch.Tensor, ms: float):
        """Окно жизни: (слово, выбор — топ-4 [слово, доля его клеток], z) или None."""

        self.above = []
        if self.tiles is not None:
            return self._read_speech(rates, ms)
        if not self.pick:
            return None
        thr = self.Z_SAID
        fired = (rates[self.cells] * ms / 1000.0 >= 1.0).float()
        a = min(1.0, ms / self.BASE_MS)
        share, z = {}, {}
        for w, idx in self.pick.items():
            x = float(fired[idx].mean())
            share[w] = x
            if self.lived[w] >= 3 * self.BASE_MS / 10:
                # Шум — как у CELLS независимых клеток (биномиальный от средней доли), не по колебаниям фона: у
                # выученных слов фон включает их же вспышки в тишине, разброс раздувался, и прибор глох ровно на
                # вспомненном («лает» 55% при фоне 24% — z 0.8, 2026-12-16).
                p = min(max(self.mean[w], 1.0 / self.CELLS), 1.0 - 1.0 / self.CELLS)
                z[w] = (x - self.mean[w]) / (p * (1.0 - p) / len(idx)) ** 0.5
            # Фон — только по окнам без слова «на уме»: иначе сами события раздувают разброс.
            if w not in z or z[w] < thr:
                d = x - self.mean[w]
                self.mean[w] += a * d
                self.var[w] = (1 - a) * (self.var[w] + a * d * d)
            self.lived[w] += ms
        # Все слова выше порога за окно (по убыванию z): эхо вопроса сильнее вспомненного — по одному лучшему
        # партнёр не виден (2026-12-16: «собака» z 6.3, «лает» z 4.0 — печаталось только «собака»).
        self.last_z = z
        self.above = [self.name(w) for w in sorted(z, key=z.get, reverse=True) if z[w] >= thr]
        if not z:
            return None
        best = max(z, key=z.get)
        if z[best] < thr:
            return None
        top = sorted(share, key=share.get, reverse=True)[:4]
        return self.name(best), [[self.name(w), round(share[w], 3)] for w in top], round(z[best], 1)

    def _read_speech(self, rates: torch.Tensor, ms: float):
        """Рот: слова, которые он сейчас произносит (громкость > 0); команда обновляется в WordsLife._observe."""

        # Весь словарь мозга (у слова своя плитка рта): после загрузки сохранённого мозга выученный партнёр печатается
        # и без того, чтобы его сначала произнесли в чате.
        known = [w for w, x in enumerate(self.vocab) if not x.startswith("_") and w < len(self.tiles)]
        hz = {w: float(self.mouth.hz[w]) for w in known}
        if not hz:
            return None
        self.last_z = hz
        loud = self.mouth.loudness()
        self.above = [self.name(w) for w in sorted(hz, key=hz.get, reverse=True) if float(loud[w]) > 0.0]
        if not self.above:
            return None
        top = sorted(hz, key=hz.get, reverse=True)[:4]
        best = top[0]
        return self.name(best), [[self.name(w), round(hz[w], 1)] for w in top], round(hz[best], 1)


class WordsLife:
    """
    Жизнь мозга без глаза (cfg.organs без "eye", словесный мозг): окно за
    окном мозг слушает тишину порта слов (brain/body.Words). Экрана мира нет —
    поля экрана пустые, чтобы веб показывал пустую строку.

    Реплика в чат — слова по очереди звучат в порту (как на стендах tools/word_port.py: 200 мс слово, окно чтения
    0–300 мс, пауза до 600 мс; перед словом 300 мс тишины — покой). Ответ — где слово прошло: частота зон цепочки
    кора → гиппокамп в окне слова против тишины и узнаёт ли зона слово среди слышанных — это прибор (как
    электрод у Quiroga et al. 2005, https://doi.org/10.1038/nature03687), не решение мозга: прибавка к тишине
    сравнивается косинусом со средней прибавкой каждого слышанного слова. Словарь (слово → номер в порту, по
    порядку первого раза) — в файле рядом с мозгом (.words.json); отпечатки слов — только в памяти сервера.
    """

    ON_MS, READ_MS, OFF_MS, REST_MS = 200.0, 300.0, 600.0, 300.0
    ANSWER_MS, ANSWER_WIN = 1500.0, 100.0   # тишина после реплики, в которой ловится ответ, и окно прибора
    MAX_WORDS = 8           # слов за реплику: каждое ~0.9 с модели (~8 с на карте)
    ZONES = (("кора L4", "association", "L4"), ("кора L2/3", "association", "L23"), ("EC", "entorhinal", None),
             ("DG", "dentate", None), ("CA3", "ca3", None), ("CA1", "ca1", None))

    def __init__(self, mind):
        from brain.body import Words

        self.mind = mind
        self.brain = mind.brain
        # Чат — вспоминание, чтение (read) — запись: пластичность включается только на время чтения. С пластичностью
        # CA3 в режиме записи — PC → PC ослаблены ацетилхолином (encode_scale, Hasselmo 2006,
        # https://doi.org/10.1016/j.conb.2006.09.002), по подсказке партнёр не всплывает: загруженный «чат-память»
        # в вебе отвечал «кошка» → «кошка», с выключенной — «мяукает кошка» с первой реплики (runs/warm_test3.py).
        self.brain.plasticity = False
        self.port = Words.of(self.brain) if "words" in mind.cfg.organs else None
        self.line, self.gaze, self.pointer = "", 0.0, None
        self.halt = False
        self.vocab_path = Path(mind.cfg.save_path).with_suffix(".words.json")
        self.vocab: list[str] = []
        if self.vocab_path.exists():
            import json
            self.vocab = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        self.prints: dict[str, dict[int, tuple[torch.Tensor, int]]] = {}
        self.zones = []
        b = self.brain
        for title, name, layer in self.ZONES:
            a = b.areas.get(name)
            if a is None:
                continue
            if a.layers is not None:
                cells = a.layers[layer or "L23"]["E"].slice
            elif name == "ca3" and "ca3" in b.circuits:
                cells = slice(a.E.start, a.E.start + b.circuits["ca3"].npc)   # пирамидные (как tools/ca3_words.py)
            else:
                cells = a.E.slice
            self.zones.append((title, cells))
        self.on_murmur = None
        self.murmur = Murmur(self.brain, self.vocab) if self.port is not None else None
        self.murmur_book: dict[int, tuple[torch.Tensor, int]] = {}
        self._nemo = None

    @property
    def nemo(self):
        """Словарь NEMO (cfg.nemo_lexicon), лениво: файл рядом с мозгом (.nemo.pt)."""

        if not getattr(self.mind.cfg, "nemo_lexicon", False):
            return None
        if self._nemo is None:
            from brain.nemo_words import NemoWords

            path = Path(self.mind.cfg.save_path).with_suffix(".nemo.pt") if getattr(self.mind.cfg, "autosave", True) \
                else None
            self._nemo = NemoWords(path, self.brain.device, seed=int(getattr(self.mind.cfg, "seed", 0)))
        return self._nemo

    VOICE_MS = 50.0         # кусок жизни, после которого рот обновляет команду (и голос, если мозг себя слышит)

    def _observe(self, ms: float, word=None) -> torch.Tensor:
        """Прожить ms, пока звучит word (None — тишина): кусками VOICE_MS, рот обновляется после каждого; с
        cfg.self_hearing его голос звучит в те же уши. Частоты всех клеток за ms."""

        mouth = self.murmur.mouth if self.murmur is not None else None
        if mouth is None:
            return self.brain.observe(ms, self.port.hear(word, ms))
        cfg = self.mind.cfg
        hear_self = getattr(cfg, "self_hearing", False)
        copy = getattr(cfg, "efference_copy", False)
        total, t = None, 0.0
        while t < ms - 1e-6:
            d = min(self.VOICE_MS, ms - t)
            r = self.brain.observe(d, self.port.hear(word, d, mouth.loudness() if hear_self else None,
                                                     mouth.copy_gain(cfg.efference_gain) if copy else None))
            mouth.update(r, d)
            total = r * d if total is None else total + r * d
            t += d
        return total / ms

    def live(self, ms: float) -> str:
        rates = self._observe(ms) if self.port is not None else self.brain.observe(ms, None)
        if self.murmur is not None and getattr(self.mind.cfg, "murmur", True):
            said = self.murmur.read(rates, ms)
            if said is not None and self.on_murmur is not None:
                self.on_murmur(*said)
        return ""

    def _word(self, word: str) -> int:
        if word not in self.vocab:
            if len(self.vocab) >= self.port.cfg.words_count:
                raise ValueError(f"в порту слов {self.port.cfg.words_count} мест — все заняты: {' '.join(self.vocab)}")
            import json
            self.vocab.append(word)
            self.vocab_path.write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")
        return self.vocab.index(word)

    def _hear(self, w: int | list[int], after=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Покой (тишина REST_MS) и ответ в окне чтения, частоты всех клеток. after(частоты окна, мс) — вызывается
        на тишине после слова окнами ANSWER_WIN (прибор ответа: рот может заговорить сразу по концу слова)."""

        rest = self._observe(self.REST_MS)
        r = self._observe(self.ON_MS, w) * self.ON_MS
        if after is None:
            r += self._observe(self.READ_MS - self.ON_MS) * (self.READ_MS - self.ON_MS)
            self._observe(self.OFF_MS - self.READ_MS)
            return rest, r / self.READ_MS
        t = self.ON_MS
        while t < self.OFF_MS - 1e-6:
            d = min(self.ANSWER_WIN, self.OFF_MS - t)
            x = self._observe(d)
            if t < self.READ_MS:
                r += x * min(d, self.READ_MS - t)
            after(x, d)
            t += d
        return rest, r / self.READ_MS

    REST_AFTER_READ_MS = 15_000.0   # покой после чтения с swr_depression: частота событий сходится за ~10–15 с
    BOUNDARY_MS = 3000.0     # граница между предложениями при чтении: провал ACh — стойкая стрельба EC III гаснет

    def read(self, text: str) -> str:
        """Чтение: предложения по очереди, слова предложения звучат одно за другим (как реплика), память учится
        (b.plasticity); между предложениями — граница события (у EC III — провал ACh 3 с, cfg.ec3_hold), иначе тишина
        той же длины. Знаки препинания отбрасываются, слова сверх мест порта — пропускаются (в отчёте)."""

        import re

        if self.port is None:
            return "у этого мозга нет порта слов (орган «слова») — читать нечем"
        b = self.brain
        z = b.circuits.get("ca3")
        words_z = getattr(z, "words", None)
        hold = words_z is not None and getattr(words_z, "ec3_hold", False)
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        heard, skipped, n_sent = 0, set(), 0
        b.plasticity = True
        try:
            for ln in lines:
                for sent in re.split(r"[.!?…]+", ln):
                    toks = re.findall(r"[а-яёa-z]+", sent.lower())
                    if not toks:
                        continue
                    for tok in toks:
                        if self.halt:
                            return f"чтение прервано: {n_sent} предложений, {heard} слов"
                        try:
                            w = self._word(tok)
                        except ValueError:
                            skipped.add(tok)
                            continue
                        self._hear(w)
                        heard += 1
                    n_sent += 1
                    q = getattr(b.circuits.get("bg_pfc"), "queue", None)
                    q_ach = q.ach if q is not None and (not hold or q.ach is not words_z.ach_gate) else None
                    if hold:
                        words_z.ach_gate.fill_(0.0)
                    if q_ach is not None:
                        q_ach.fill_(0.0)                 # граница и для плана очереди речи (brain/speech_queue.py)
                    self._observe(self.BOUNDARY_MS)
                    if hold:
                        words_z.ach_gate.fill_(1.0)
                    if q_ach is not None:
                        q_ach.fill_(1.0)
            if getattr(z, "swr_depression", False):
                # Покой после чтения (как сон после учёбы, Norimoto 2018): острые волны сами ослабляют синапсы, судорога
                # выученного сходится к редким событиям (cfg.swr_depression, runs/ec3_swr_s1.log).
                z.rest_mode.fill_(1.0)
                try:
                    self._observe(self.REST_AFTER_READ_MS)
                finally:
                    z.rest_mode.fill_(0.0)
        finally:
            b.plasticity = False
        out = f"прочитано {n_sent} предложений, {heard} слов; словарь порта {len(self.vocab)}/{self.port.cfg.words_count}"
        if skipped:
            out += f"; мест в порту нет — пропущено {len(skipped)}: {' '.join(sorted(skipped)[:20])}"
            if self.nemo is not None:
                out += " (словарь NEMO их учит)"
        if self.nemo is not None:
            done, skip = self.nemo.read(text)
            self.nemo.save()
            out += f"\nсловарь NEMO: учился на {done} предложениях «предмет действие» (прочих {skip}); " + \
                self.nemo.summary().split(": ", 1)[1]
        return out

    SHOW_MS = 600.0          # мир показывает предмет столько, сколько звучит слово с паузой (OFF_MS)

    def show(self, word: str, gain: float = 1.0) -> tuple[dict[str, float], list[str]]:
        """Мир показывает значение слова (предмет / действие); словарь называет его (PHON), названное — вход плана
        очереди речи (cfg.speech_queue) пока предмет виден, дальше рот говорит сам. ({слово PHON: доля}, сказанное
        ртом за показ и ANSWER_MS после). gain — усиление входа словаря в план (0 — абляция)."""

        if self.nemo is None:
            raise ValueError("словарь NEMO выключен — флаг «словарь на ансамблях NEMO»")
        q = getattr(self.brain.circuits.get("bg_pfc"), "queue", None)
        if q is None or self.murmur is None or self.murmur.mouth is None:
            raise ValueError("назвать вслух — нужны очередь речи (speech_queue) и рот (speech_out)")
        blocks = self.nemo.say_blocks(word)
        said: list[str] = []
        q.ext.zero_()
        for name, frac in blocks.items():
            if name in self.vocab and self.vocab.index(name) < q.ext.numel():
                q.ext[self.vocab.index(name)] = gain * frac           # слова без места в порту рту не сказать (долг)
        t = 0.0
        try:
            while t < self.SHOW_MS + self.ANSWER_MS - 1e-6:
                if t >= self.SHOW_MS:
                    q.ext.zero_()
                r = self._observe(self.ANSWER_WIN)
                self.murmur.read(r, self.ANSWER_WIN)
                said += [x for x in self.murmur.above if x not in said]
                t += self.ANSWER_WIN
        finally:
            q.ext.zero_()
        return blocks, said

    SELF_WORDS = ("я", "меня", "ты", "тебя")

    def overhear(self, n: int) -> str:
        """Урок «Разговоры» (cfg.nemo_self): n фраз взрослых друг другу и ребёнку — словарь учит «я/ты» и имя. Слова
        себя получают место в порту (мозг их слышит), чтобы рот мог их сказать."""

        import random

        if self.nemo is None or not getattr(self.mind.cfg, "nemo_self", False):
            raise ValueError("нужны флаги «словарь на ансамблях NEMO» и «себя в словаре»")
        name = self.mind.cfg.self_name
        self.nemo.overhear(n, name, random.Random(self.nemo.sentences))
        self.nemo.save()
        for w in (*self.SELF_WORDS, name):
            try:
                self._word(w)
            except ValueError:
                pass                                    # мест в порту нет — понимать будет, сказать нет
        und = {w: self.nemo.addressed([w]) for w in ("я", "тебя", name)}
        return (f"{self.nemo.summary()}; «к кому обращаются» у слов: "
                + ", ".join(f"{w} {x:.2f}" for w, x in und.items())
                + "; о себе: " + " ".join(f"{w} {f:.2f}" for w, f in self.nemo.about_me(name).items()))

    def _self_plan(self, words: list[str]) -> tuple[float, dict[str, float]]:
        """Реплика обо мне (cfg.nemo_self) → вход плана речи: «я» и имя, сила — насколько реплика обо мне."""

        if self.nemo is None or not getattr(self.mind.cfg, "nemo_self", False):
            return 0.0, {}
        a = self.nemo.addressed(words)
        if a < 0.5:
            return a, {}
        return a, {w: a * f for w, f in self.nemo.about_me(self.mind.cfg.self_name).items()}

    def lexicon(self, n: int) -> str:
        """Урок «Словарь» (cfg.nemo_lexicon): мир n раз называет случайную пару «предмет действие» из 50 слов вехи
        30 мес (data/learning/lexicon/words50.txt), показывая её. Учит только словарь NEMO — шаг k-cap, вне времени
        спайкового мозга (упрощение: 50 слов не помещаются в порт)."""

        import random

        from brain.nemo_words import lexicon

        if self.nemo is None:
            raise ValueError("словарь NEMO выключен — флаг «словарь на ансамблях NEMO»")
        nouns, verbs = lexicon()
        self.nemo.world(n, nouns, verbs, random.Random(self.nemo.sentences))
        self.nemo.save()
        return self.nemo.summary()

    def reply(self, text: str) -> str:
        if self.port is None:
            return "у этого мозга нет порта слов (орган «слова») — слово подать некуда"
        words = text.lower().split()[: self.MAX_WORDS]
        out = []
        said: list[str] = []
        speaking = self.murmur is not None and getattr(self.mind.cfg, "murmur", True)

        def listen(r, ms):
            # Ответ — всё, что всплыло после конца последнего слова реплики (рот с очередью речи начинает сразу:
            # прибор с 600 мс после слова терял первое сказанное, runs/order_trace_q_s1.log, 2026-12-24).
            self.murmur.read(r, ms)
            for x in self.murmur.above:
                if x not in said:
                    said.append(x)

        for i, word in enumerate(words):
            if "+" in word:
                # «кошка+мяукает» — слова звучат разом (учитель показывает два сразу, как ребёнку: видит кошку и
                # слышит «мяу»); память пар связывает одновременное (ISSUES 61). Отпечатки прибора — по одиночным.
                ids = [self._word(x) for x in word.split("+") if x]
                self._hear(ids)
                out.append(f"«{word}» — слова {', '.join(str(i + 1) for i in ids)} порта разом")
                continue
            w = self._word(word)
            rest, resp = self._hear(w, listen if speaking and i == len(words) - 1 else None)
            heard = 1 + max((self.prints.get(t, {}).get(w, (None, 0))[1] for t, _ in self.zones), default=0)
            out.append(f"«{word}» — слово {w + 1} порта, слышит {heard}-й раз")
            for title, cells in self.zones:
                r0, r1 = float(rest[cells].mean()), float(resp[cells].mean())
                gain = (resp[cells] - rest[cells]).float()
                book = self.prints.setdefault(title, {})
                guess = ""
                others = {v: p for v, (p, _) in book.items()}
                if len(others) >= 2:
                    sims = {v: float(torch.nn.functional.cosine_similarity(gain, p, dim=0)) for v, p in others.items()}
                    best = max(sims, key=sims.get)
                    second = max((x for v, x in sims.items() if v != best), default=0.0)
                    mark = "✓" if best == w else "✗"
                    guess = f"  {mark} похоже на «{self.vocab[best]}» ({sims[best]:+.2f}, следующее {second:+.2f})"
                elif w not in book:
                    guess = "  (узнавание — когда зона слышала хотя бы 2 слова)"
                old, n = book.get(w, (torch.zeros_like(gain), 0))
                book[w] = ((old * n + gain) / (n + 1), n + 1)
                out.append(f"  {title:9s} {r0:5.2f} → {r1:5.2f} Гц{guess}")
            if self.murmur is not None:
                gain = (resp - rest)[self.murmur.cells].float()
                old, n = self.murmur_book.get(w, (torch.zeros_like(gain), 0))
                self.murmur_book[w] = ((old * n + gain) / (n + 1), n + 1)
                self.murmur.learn(w, self.murmur_book[w][0])
        if len(text.split()) > self.MAX_WORDS:
            out.append(f"(прозвучали первые {self.MAX_WORDS} слов)")
        q = getattr(self.brain.circuits.get("bg_pfc"), "queue", None)
        me, plan = self._self_plan(words) if speaking and q is not None else (0.0, {})
        if plan:
            # Обо мне («ты/тебя» в реплике собеседника): «я» и имя — вход плана, пока длится показ (SHOW_MS).
            q.ext.zero_()
            for w, x in plan.items():
                if w in self.vocab and self.vocab.index(w) < q.ext.numel():
                    q.ext[self.vocab.index(w)] = x
            out.append(f"обо мне ({me:.2f}): план " + " ".join(f"{w} {x:.2f}" for w, x in plan.items()))
        if speaking:
            # Ответ: после реплики мозг ANSWER_MS живёт в тишине; слова, всплывшие выше своего фона (прибор
            # Murmur — электрод, не речь, ISSUES 58), — ответ. С памятью пар (cfg.pair_memory) всплывает связанное.
            t = 0.0
            while t < self.ANSWER_MS:
                if plan and t >= self.SHOW_MS:
                    q.ext.zero_()
                r = self._observe(self.ANSWER_WIN)
                self.murmur.read(r, self.ANSWER_WIN)
                for word in self.murmur.above:
                    if word not in said:
                        said.append(word)
                t += self.ANSWER_WIN
            if plan:
                q.ext.zero_()
            out.append("ответ (всплыло после реплики): " + (" ".join(said) if said else "— молчит"))
        return "\n".join(out)


class BrainHost:
    """Мозг в своём потоке и рассылка событий всем вкладкам."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue] = set()
        self.jobs: queue.Queue = queue.Queue()
        self.busy: str | None = None
        # «Стоп» для долгих работ потока мозга (развитие): проверяется после каждого окна.
        self.stopping = threading.Event()
        self.closing = False
        # Живой режим по умолчанию включён: мозг живёт сам (смотрит на экран,
        # время идёт), а не стоит до реплики; BRAIN_LIVE=0 — выключить
        # (например, чтобы не занимать видеокарту).
        self.live = os.environ.get("BRAIN_LIVE", "1") != "0"
        self.mind: Mind | None = None
        # Медленный (биологический) гомеостаз у готового мозга — по галке, по умолчанию выкл.
        self.slow_homeo = False
        self._homeo_counts: torch.Tensor | None = None
        self._homeo_ms = 0.0
        self.session: Session | None = None
        self.teacher: Teacher | None = None
        self.sight: Sight | None = None
        self._last_status = 0.0
        self._last_view = 0.0
        # Пик дофамина с начала фиксации (лента фиксаций).
        self._dopamine = 0.0

    # ==============================================================
    # РАССЫЛКА
    # ==============================================================

    def emit(self, message: dict) -> None:
        if self.loop is None:
            return

        def put():
            for client in list(self.clients):
                if client.qsize() < 500:
                    client.put_nowait(message)

        self.loop.call_soon_threadsafe(put)

    def info(self, text: str) -> None:
        self.emit({"type": "info", "text": text})

    def _on_chunk(self, fired, time_ms: float) -> None:
        # Снимок «кто стрелял» уже прорежен движком (watch_seconds).
        self.emit({"type": "spikes", "t": time_ms, "chunks": [fired.tolist()]})
        self._dopamine = max(self._dopamine, self.mind.brain.occupancy("dopamine"))

        if self.sight is not None:
            self.sight.add(fired)

            if time.perf_counter() - self._last_view > VIEW_SECONDS:
                self._last_view = time.perf_counter()
                self.emit(self.sight.snapshot())

        if time.perf_counter() - self._last_status > STATUS_SECONDS:
            self.emit(self.status())

    def _fixation(self, gaze: float, typed: str | None = None) -> None:
        """
        Лента фиксаций: слово под взглядом (или напечатанная буква) и пик
        дофамина за фиксацию — насколько выше занятости в покое.
        """

        s = self.session
        brain = self.mind.brain
        word, letter = typed or "", 0

        if typed is None:
            # Слово, на которое пришлась точка взгляда (px от начала строки).
            start = 0

            for part in s.line.split(" "):
                end = start + len(part)

                if part and s.screen.width(s.line[:end]) >= gaze:
                    word = part
                    letter = next(i for i in range(len(part)) if s.screen.width(s.line[:start + i + 1]) >= gaze)
                    break
                start = end + 1

        self.emit({"type": "fixation", "t": brain.time_ms, "word": word, "letter": letter, "typed": typed is not None,
                   "dopamine": self._dopamine - (self._rest("dopamine") or 0.0)})
        self._dopamine = brain.occupancy("dopamine")

    def _typed(self, char: str) -> None:
        """Нажатие руки: символ, из чего выбирала (топ-4 клавиши по доле клеток) и в ответ ли."""

        s = self.session
        shares = s.shares.cpu()
        top = shares.topk(min(4, len(shares)))
        choices = [[s.keyboard.type(int(k)), round(float(v), 3)] for v, k in zip(top.values, top.indices)]
        self.emit({"type": "typed", "char": char})
        self.emit({"type": "press", "t": self.mind.brain.time_ms, "char": char, "reply": s.replying, "choices": choices})
        self._fixation(s.gaze, typed=char)
        self.screen()

    def _murmur(self, word: str, choices: list, z: float) -> None:
        """Бормотание словесного мозга (WordsLife.murmur): слово «на уме» в тишине — в «Мысли», как нажатие руки."""

        # Речевой выход (Murmur.tiles): мерка — сглаженная частота моторной плитки, Гц, а не z против фона.
        speech = getattr(self.session.murmur, "tiles", None) is not None
        self.emit({"type": "press", "t": self.mind.brain.time_ms, "char": word, "reply": False, "choices": choices,
                   "hz" if speech else "z": z})

    def _saccade(self, before: float, gaze: float) -> None:
        self._fixation(before)
        self.screen()

    def watch(self) -> None:
        """Спайки забираются только для открытых вкладок."""

        if self.mind is not None:
            self.mind.brain.on_chunk = self._on_chunk if self.clients else None

    def screen(self) -> None:
        if self.session is not None:
            s = self.session
            self.emit({"type": "screen", "line": s.line, "gaze": s.gaze, "pointer": s.pointer})

    # ==============================================================
    # СОСТОЯНИЕ ДЛЯ ИНТЕРФЕЙСА
    # ==============================================================

    def anatomy(self) -> dict:
        brain = self.mind.brain
        system = {name: title for title, names in SYSTEMS for name in names}
        order = {name: i for i, (_, names) in enumerate(SYSTEMS) for name in names}

        def area(a) -> dict:
            cells = a.cells
            return {
                "name": a.name,
                "title": a.title,
                "system": system.get(a.name, "Прочее"),
                "layered": a.layers is not None,
                "start": cells.start,
                "size": cells.stop - cells.start,
                # Популяции зоны (слои колонки или главные и тормозные ядра).
                "populations": [
                    {"label": label, "start": p.start, "size": p.size,
                     "kind": "PV" if label.split(".")[-1] == "I" and a.layers is not None else label.split(".")[-1]}
                    for label, p in a.populations
                ],
            }

        areas = sorted(brain.areas.values(), key=lambda a: (order.get(a.name, 99), a.name))
        sizes: dict[str, int] = {}

        for p in brain.projections:
            sizes[p.name] = sizes.get(p.name, 0) + (getattr(p, "n_synapses", None) or p.weight.numel())

        return {
            "type": "anatomy",
            "device": str(brain.device),
            "neurons": brain.n,
            "synapses": brain.synapse_count(),
            "systems": [title for title, _ in SYSTEMS] + ["Прочее"],
            # Клавиатура мира по рядам (порядок клавиш — как у руки).
            "keyboard": list(ROWS),
            "areas": [area(a) for a in areas],
            "pathways": [
                {"src": p.src, "dst": p.dst, "plastic": p.plastic, "modulator": p.modulator if p.plastic else None,
                 "synapses": sizes.get(p.name or f"{p.src} -> {p.dst}", 0)}
                for p in self.mind.cfg.pathways
            ],
        }

    def status(self) -> dict:
        self._last_status = time.perf_counter()

        if self.mind is None:
            return {"type": "status", "loaded": False, "busy": self.busy, "live": self.live,
                    "homeostasis": self.slow_homeo}

        brain = self.mind.brain

        return {
            "type": "status",
            "loaded": True,
            "busy": self.busy,
            "live": self.live,
            "homeostasis": self.slow_homeo,
            "developDoneS": float(getattr(self.mind.cfg, "develop_done_s", 0.0)),
            "developTargetS": float(getattr(self.mind.cfg, "develop_target_s", 0.0)),
            "homeoShiftMv": float(brain.homeo_shift.abs().mean()) if getattr(brain, "homeo_shift", None) is not None else 0.0,
            "brain": Path(self.mind.cfg.save_path).name,
            "timeMs": brain.time_ms,
            "hour": brain.hour(),
            # Спит, когда выброс VLPO (галанин) больше норадреналина LC.
            "asleep": brain.level("galanin") > brain.level("noradrenaline"),
            "chemistry": [
                {"name": name, "level": brain.level(name), "occupancy": brain.occupancy(name), "rest": self._rest(name)}
                for name in brain.chemistry_names
            ],
        }

    def _rest(self, name: str) -> float | None:
        """
        Занятость рецепторов наяву в покое: ядро стреляет со своей частотой
        записи (anatomy.RATES_HZ), уровень — спайков на клетку за τ. С ней
        лицо сравнивает текущую: выше покоя — выброс, ниже — провал.
        Аденозина в покое нет — он копится весь день.
        """

        nucleus = self.mind.brain.MODULATORS.get(name)
        cfg = self.mind.cfg
        if nucleus is None or nucleus not in anatomy.RATES_HZ:
            return None
        level = anatomy.RATES_HZ[nucleus] * getattr(cfg, f"{name}_tau_ms") / 1000.0

        return level / (level + getattr(cfg, f"{name}_half"))

    def brains(self) -> dict:
        files = sorted(BRAINS.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True) if BRAINS.exists() else []
        current = Path(self.mind.cfg.save_path).name if self.mind is not None else None

        # Только мозги нового формата (старые этим кодом не открываются).
        items = [d for d in (describe_saved(p) for p in files) if not d["old"]]
        presets = [{"name": p.name, "title": p.title, "ready": not p.missing(), "seeds": p.seeds()} for p in PRESETS.values()]
        small = BrainConfig()
        flags.configure(small, {"small_columns": True})
        return {"type": "brains", "current": current, "items": items,
                "minNeurons": anatomy.min_size(), "minNeuronsSmall": anatomy.min_size(small),
                "presets": presets, "flags": flags.describe()}

    def flag_state(self) -> dict:
        """С чем собран текущий мозг и что включено на ходу (из его конфига — сохраняется в файле)."""

        cfg = self.need().cfg
        return {"preset": cfg.preset, "seed": cfg.seed, "neurons": self.mind.brain.n, "flags": flags.describe(cfg)}

    def switch(self, key: str, on: bool) -> dict:
        flags.switch(self.need(), key, on)
        self.info(f"флаг «{flags.BY_KEY[key].title}»: {'вкл' if on else 'выкл'}")
        return self.flag_state()

    # ==============================================================
    # РАБОЧИЙ ПОТОК
    # ==============================================================

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="brain", daemon=True)
        self.thread.start()

    def _attach(self) -> None:
        overflow = os.environ.get("BRAIN_EVENT_OVERFLOW")
        if overflow:
            # Сохранённый мозг несёт свою настройку; переменная веба — сильнее
            # (BrainConfig.event_overflow).
            self.mind.cfg.event_overflow = overflow
            self.mind.brain.cfg.event_overflow = overflow
        if "eye" not in self.mind.cfg.organs:
            # Мозг без глаза (словесный): живёт, слушая тишину порта слов;
            # экрана мира, руки и уроков у него нет.
            self.session = WordsLife(self.mind)
            self.session.on_murmur = self._murmur
            self.sight = None
            self.teacher = None
        else:
            self.session = Session(self.mind)
            self.session.on_typed = self._typed
            self.session.on_saccade = self._saccade
            self.sight = Sight(self.session)
            self.teacher = Teacher(self.session, report=self.info)
        self.watch()
        self.emit(self.anatomy())
        self.screen()

    def _run(self) -> None:
        while True:
            try:
                job = self.jobs.get(timeout=0.0 if self.live and self.mind else 1.0)
            except queue.Empty:
                if self.mind is not None and self.live:
                    # Жизнь в тишине: мозг смотрит на экран и живёт. Без неё
                    # мозг стоит — время мозга идёт, только пока считаются
                    # нейроны (ответ, урок, жизнь в тишине).
                    try:
                        t0 = self.mind.brain.time_ms
                        self.session.live(LIVE_WINDOW_MS)
                        if self.slow_homeo:
                            self._slow_homeostasis(self.mind.brain.time_ms - t0)
                    except Exception as error:  # noqa: BLE001 — поток мозга не должен умирать молча
                        # Мозг на паузу, причина — в разговор; реплики и уроки
                        # по-прежнему принимаются.
                        import traceback

                        traceback.print_exc()
                        self.live = False
                        self.info(f"Мозг остановлен: {error}")
                        self.emit(self.status())
                continue

            if job is None:
                break

            self._execute(*job)

    def _slow_homeostasis(self, ms: float) -> None:
        """
        Медленный гомеостаз: спайки окон жизни копятся до HOMEO_WINDOW_MS, затем
        engine.homeostasis_update с шагом homeostasis_step_mv / SLOW_HOMEO.
        """

        b = self.mind.brain
        if ms <= 0:
            return
        counts = b.counts[: b.n].float()
        self._homeo_counts = counts.clone() if self._homeo_counts is None else self._homeo_counts + counts
        self._homeo_ms += ms
        if self._homeo_ms < HOMEO_WINDOW_MS:
            return
        rates = self._homeo_counts * (1000.0 / self._homeo_ms)
        self._homeo_counts, self._homeo_ms = None, 0.0
        step = b.cfg.homeostasis_step_mv
        b.cfg.homeostasis_step_mv = step / SLOW_HOMEO
        try:
            b.homeostasis_update(rates)
        finally:
            b.cfg.homeostasis_step_mv = step

    def submit(self, fn, label: str) -> Future:
        """Выполнить fn() в потоке мозга."""

        future: Future = Future()
        self.jobs.put((fn, future, label))
        return future

    def _execute(self, fn, future: Future, label: str) -> None:
        # «Стоп», нажатый до начала работы (или по прошлой), к ней не относится.
        if not self.closing:
            self.stopping.clear()
        self.busy = label
        self.emit(self.status())

        mind = self.mind
        try:
            result = fn()
            if self.mind is not mind:
                self._attach()
            future.set_result(result)
        except Exception as error:  # noqa: BLE001 — вернуть вызывающему, мозг жив
            from brain.develop import Stopped

            if self.mind is not mind and self.mind is not None:
                # Новый мозг уже сохранён (собран, ISSUES 60) — подключить и при ошибке развития.
                try:
                    self._attach()
                except Exception:  # noqa: BLE001
                    pass
            self.info(f"{error}" if isinstance(error, Stopped) else f"Ошибка: {error}")
            future.set_exception(error)
        finally:
            self.busy = None
            self.emit(self.status())
            self.emit(self.brains())

    def need(self) -> Mind:
        if self.mind is None:
            raise RuntimeError("мозг не выбран")
        return self.mind

    # ==============================================================
    # ДЕЙСТВИЯ (в потоке мозга)
    # ==============================================================

    def say(self, text: str) -> str:
        """Реплика человека — на экран мира; ответ — что напечатала рука."""

        self.need()
        s = self.session
        if isinstance(s, WordsLife):
            if text.lower().startswith("покажи "):
                # Мир показывает значение слова (флаг словаря NEMO): мозг называет вслух (WordsLife.show).
                word = text.split(None, 1)[1].strip().lower()
                blocks, said = s.show(word)
                return (f"мир показывает «{word}»; словарь: "
                        + (" ".join(f"{x} {f:.2f}" for x, f in blocks.items()) or "— не ансамбль")
                        + "\nответ (сказал ртом): " + (" ".join(said) or "— молчит"))
            return s.reply(text)
        s.line, s.gaze = text + " ", 0.0
        self.screen()
        answer = s.reply(text)
        self.screen()
        return answer

    def lesson(self, kind: str, n: int, text: str, first: int, last: int) -> str:
        self.need()
        if isinstance(self.session, WordsLife):
            # Мозг со словами: чтение текста или курса data/learning/course (шаги «word»: слова, фразы, факты).
            s = self.session
            s.halt = False
            if kind == "read":
                return "\n".join(s.read(text) for _ in range(max(1, n)))
            if kind == "lexicon":
                return s.lexicon(max(1, n))
            if kind == "overhear":
                return s.overhear(max(1, n))
            if kind == "course":
                files = sorted(Path("data/learning/course").glob("*.txt"))
                parts = []
                for f in files:
                    num = int(f.name[:2])
                    body = f.read_text(encoding="utf-8")
                    if first <= num <= last and "# шаг: word" in body:
                        for _ in range(max(1, n)):
                            parts.append(f"{f.stem}: {s.read(body)}")
                return "\n".join(parts) or "в выбранных уроках нет шагов со словами"
            raise ValueError(f"урок «{kind}» — у мозга с глазом; у мозга со словами — «Прочитать текст», «Курс» и «Словарь»")
        if self.teacher is None:
            raise ValueError("уроки — у мозга с глазом и рукой")
        t, s = self.teacher, self.session
        s.halt = False

        if kind == "letters":
            t.letters(n)
        elif kind == "babble":
            t.babble(n)
        elif kind == "copy":
            t.copy(n)
        elif kind == "course":
            t.course(n, first, last)
        elif kind == "read":
            t.read(text)
        else:
            raise ValueError(f"нет урока {kind}")

        self.screen()
        return f"урок «{kind}» окончен"

    def _letter_groups(self, letter: str):
        """Выученные буквы и группы клеток зоны букв (L4 E, по 20 на букву у
        ямки, ранг по расстоянию до ямки % числа букв — разметка tools/letters_us.py)."""

        mind = self.need()
        chosen = PRESETS.get(mind.cfg.preset)
        letters = chosen.letters if chosen else ""
        if not letters:
            raise ValueError("зона букв этого мозга не учена — нужен мозг из пресета «working»")
        if letter not in letters:
            raise ValueError(f"буква «{letter}» не училась; выученные: {letters}")
        b = mind.brain
        L4 = b.areas["letters"].layers["L4"]["E"]
        near = (b.field_cols[L4.name] - b.cfg.fovea_col).abs().argsort()[: 20 * len(letters)].to(b.device)
        group = torch.arange(len(near), device=b.device) % len(letters)
        return letters, near + L4.start, group

    def _letter_show(self, letter: str, cells, teach: torch.Tensor | None = None) -> torch.Tensor:
        """Буква 350 мс по центру ямки (взгляд держит стенд, не двухолмие), потом
        пустой экран 150 мс; teach — клетки, которые учитель заставляет стрелять
        (cfg.teacher_hz), с правилом учёбы пути V1 → буквы. Возвращает спайки cells."""

        b, s = self.mind.brain, self.session
        if isinstance(s, WordsLife):
            raise ValueError("буквы — у мозга с глазом")
        show_ms, rest_ms = 350.0, 150.0
        s.line, s.pointer = letter, None
        s.gaze = s.screen.width(letter) / 2
        self.screen()
        if teach is not None:
            b.teach_pop.zero_()
            b.teach_pop[cells] = True
            b.teach_target.zero_()
            b.teach_target[teach] = True
            b.teach_on = b.us_on = True
        try:
            count = b.observe(show_ms, s._view(show_ms))[cells] * (show_ms / 1000.0)
        finally:
            b.teach_on = b.us_on = False
        s.line, s.gaze = "", 0.0
        b.observe(rest_ms, s._blank(rest_ms))
        self.screen()
        return count

    def show_letter(self, letter: str) -> dict:
        """
        Сценарий «Покажи букву»: ответ — группа клеток зоны букв с наибольшим
        числом спайков за показ; молчат все — «не вижу».
        """

        letters, cells, group = self._letter_groups(letter)
        count = self._letter_show(letter, cells)
        spikes = {c: int(round(float(count[group == k].sum()))) for k, c in enumerate(letters)}
        best = max(spikes, key=spikes.get)
        return {"letter": letter, "seen": best if spikes[best] > 0 else "", "spikes": spikes}

    def correct_letter(self, shown: str, right: str) -> dict:
        """
        «Нет, это буква right»: тот же показ буквы shown, учитель заставляет
        стрелять группу right, правило Urbanczik & Senn (cfg.us_*) меняет веса
        пути V1 → буквы — как одна учебная проба tools/letters_us.py. Учитель —
        зажим кодом (ISSUES 7): так в мозг приходит названная буква, пока нет
        пути «слово → вид буквы» сверху.
        """

        letters, cells, group = self._letter_groups(right)
        if shown not in letters:
            raise ValueError(f"буква «{shown}» не училась; выученные: {letters}")
        path = next(p for p in self.mind.brain.projections if p.name == "visual -> letters")
        w0 = path.weight.clone()
        self._letter_show(shown, cells, teach=cells[group == letters.index(right)])
        changed = float((path.weight - w0).abs().mean() / w0.mean())
        return {"shown": shown, "right": right, "changed": changed}

    def health(self, ms: float) -> dict:
        """Частоты ядер и слоёв колонок в покое против записей у бодрствующих."""

        brain = self.need().brain

        with brain.frozen():
            rates = brain.observe(ms)

        targets = {layer: dict(zip(KINDS, v)) for layer, *v in self.mind.cfg.column_target_hz}
        nuclei, columns = [], []

        for name, area in brain.areas.items():
            if area.layers is None:
                nuclei.append({"name": name, "title": area.title, "hz": float(rates[area.E.slice].mean()),
                               "target": anatomy.RATES_HZ.get(name)})
            else:
                columns.append({"name": name, "title": area.title, "layers": [
                    {"layer": layer, "kind": kind, "hz": float(rates[pop.slice].mean()),
                     "target": targets.get(layer, {}).get(kind)}
                    for layer, group in area.layers.items() for kind, pop in group.items()
                ]})

        return {"ms": ms, "nuclei": nuclei, "columns": columns}

    def load(self, name: str) -> str:
        if self.mind is not None and self.mind.cfg.autosave:
            self.mind.save()

        self.mind = Mind.load(name)
        return self.mind.cfg.save_path

    def new(self, name: str, neurons: int, preset: str | None = None, seed: int = 1,
            chosen_flags: dict[str, bool] | None = None, organs: list[str] | None = None,
            develop_s: float = 0.0) -> str:
        """Новый мозг: голый заданного размера или по пресету (brain/presets.py, размер — пресета);
        зерно и флаги (brain/flags.py) — в конфиг, он сохраняется с мозгом. develop_s > 0 —
        развитие при создании (brain/develop.py): develop_s с гомеостаза на тишине сдвигают
        фон клеток под собранную анатомию (у пресета — вместо сохранённых сдвигов)."""

        chosen = PRESETS[preset] if preset else None
        chosen_flags = {k: v for k, v in (chosen_flags or {}).items() if v}
        if chosen and chosen_flags.get("small_columns"):
            raise ValueError("малые колонки — только у голого мозга: подгонки пресета посчитаны на колонках 20 тыс.")
        if chosen and chosen.missing(seed, develop=develop_s > 0):
            raise ValueError(f"у пресета «{chosen.name}» нет файлов для зерна {seed} (в репозитории — только зерно 1)")

        if self.mind is not None and self.mind.cfg.autosave:
            self.mind.save()

        if organs is not None:
            unknown = set(organs) - set(anatomy.ORGAN_AREAS)
            if unknown or not organs:
                raise ValueError(f"органы: {', '.join(sorted(unknown)) or 'ни одного не выбрано'}")
            if chosen and "eye" not in organs:
                raise ValueError(f"пресет «{chosen.name}» подогнан под зрительный путь — нужен глаз")

        cfg = chosen.config(seed) if chosen else BrainConfig()
        if organs is not None:
            cfg.organs = tuple(o for o in anatomy.ORGAN_AREAS if o in organs)
        cfg.seed = int(seed)
        cfg.preset = chosen.name if chosen else ""
        flags.configure(cfg, chosen_flags)
        if not chosen:
            cfg.size = str(int(neurons))
        cfg.save_path = str(brain_path(name if name.endswith(".pt") else name + ".pt"))

        if Path(cfg.save_path).exists():
            raise ValueError(f"мозг {Path(cfg.save_path).name} уже есть")

        # Переменная веба BRAIN_EVENT_OVERFLOW — уже при сборке и развитии (иначе первый
        # залп развития роняет создание; _attach применяет её только после).
        overflow = os.environ.get("BRAIN_EVENT_OVERFLOW")
        if overflow:
            cfg.event_overflow = overflow
        from brain.develop import BUDGET_S

        if develop_s > BUDGET_S:
            raise ValueError(f"развитие не больше {BUDGET_S:.0f} с (ускоренный гомеостаз ≈ сутки подстройки)")
        # Собрал — сразу сохранил (ISSUES 60): прерванное развитие не теряет сборку. Развитие — отдельным шагом,
        # кусками с сохранением; «стоп» ставит его на паузу, «продолжить развитие» — с того же места.
        self.busy = "сборка мозга"
        self.emit(self.status())
        if chosen:
            mind = chosen.build(seed, cfg=cfg, develop_s=develop_s, develop_now=False)
        else:
            mind = Mind(cfg)
        mind.cfg.develop_done_s = 0.0
        mind.cfg.develop_target_s = float(develop_s)
        flags.after_build(mind)
        mind.save()
        self.info(f"мозг {Path(cfg.save_path).name} собран и сохранён"
                  + (f"; развитие {develop_s:.0f} с — можно остановить и продолжить позже" if develop_s > 0 else ""))
        self.mind = mind
        if develop_s > 0:
            self._develop(mind, float(develop_s))
        return cfg.save_path

    # Сколько секунд модели развития между сохранениями мозга (ISSUES 60): потеря при обрыве — не больше куска.
    DEVELOP_CHUNK_S = 10.0

    def _develop(self, mind: Mind, target_s: float, label: str = "развитие") -> float:
        """
        Развитие до target_s с модели всего (cfg.develop_done_s — уже прожито), кусками по DEVELOP_CHUNK_S с
        сохранением мозга после каждого. «Стоп» (stopping) — пауза: прожитые окна засчитываются, мозг сохраняется,
        исключения нет — мозг остаётся текущим. Возвращает прожитое за этот вызов, с.
        """

        from brain.develop import WARM_MS, WINDOW_MS, Stopped, develop

        start = mind.cfg.develop_done_s
        while mind.cfg.develop_done_s < target_s - 1e-6:
            done = mind.cfg.develop_done_s
            chunk = min(self.DEVELOP_CHUNK_S, target_s - done)
            windows = [0]

            def progress(w: int, n: int, rates) -> None:
                windows[0] = w + 1
                self.busy = f"{label}: {done + w + 1:.0f} из {target_s:.0f} с"
                self.emit(self.status())

            stopped = False
            try:
                # Прогрев — только в самом начале развития (после сборки), дальше мозг уже живёт.
                develop(mind, chunk, warm_ms=WARM_MS if done == 0 else 0.0, on_window=progress,
                        stop=self.stopping.is_set)
            except Stopped:
                stopped = True
            mind.cfg.develop_done_s = done + windows[0] * WINDOW_MS / 1000.0
            mind.save()
            if stopped:
                self.info(f"развитие на паузе: прожито {mind.cfg.develop_done_s:.0f} из {target_s:.0f} с, мозг сохранён "
                          "— «продолжить развитие» в меню")
                break
        return mind.cfg.develop_done_s - start

    def develop_more(self, seconds: float | None = None) -> dict:
        """
        Продолжить развитие (seconds=None — до заданного при создании, cfg.develop_target_s) или доразвить ещё
        seconds с; всего не больше develop.BUDGET_S на мозг. Кусками с сохранением, «стоп» — пауза (_develop).
        """

        from brain.develop import BUDGET_S

        mind = self.need()
        done = mind.cfg.develop_done_s
        target = getattr(mind.cfg, "develop_target_s", 0.0) if seconds is None else done + float(seconds)
        target = min(target, BUDGET_S)
        if target - done < 1.0:
            raise ValueError(f"развивать нечего: прожито {done:.0f} с из {'заданных ' + format(target, '.0f') if seconds is None else 'бюджета ' + format(BUDGET_S, '.0f')} с"
                             + ("" if seconds is None else " — дальше только медленный гомеостаз"))
        if seconds is not None:
            mind.cfg.develop_target_s = max(getattr(mind.cfg, "develop_target_s", 0.0), target)
        lived = self._develop(mind, target, "доразвитие" if seconds is not None else "развитие")
        return {"developed": lived, "done": mind.cfg.develop_done_s, "budget": BUDGET_S,
                "target": mind.cfg.develop_target_s}

    def save(self) -> str:
        return str(self.need().save())

    def shutdown(self) -> None:
        if self.session is not None:
            self.session.halt = True
        self.closing = True
        self.stopping.set()

        self.jobs.put(None)
        self.thread.join(timeout=60)

        if self.thread.is_alive():
            # Поток мозга ещё работает (запись гигабайтов, развитие): своя запись сейчас
            # снимет мозг посреди шага — прежний файл остаётся как был.
            print("сервер: поток мозга не закончил за 60 с — автосохранение пропущено", flush=True)
            return
        if self.mind is not None and self.mind.cfg.autosave:
            self.mind.save()


host = BrainHost()


@asynccontextmanager
async def lifespan(app: FastAPI):
    host.loop = asyncio.get_running_loop()
    host.start()
    yield
    host.shutdown()


app = FastAPI(lifespan=lifespan)


class Say(BaseModel):
    text: str


class Praise(BaseModel):
    good: bool


class Flag(BaseModel):
    enabled: bool


class Load(BaseModel):
    name: str


class New(BaseModel):
    name: str
    neurons: int
    preset: str | None = None
    seed: int = 1
    flags: dict[str, bool] = {}
    # Органы мозга (BrainConfig.organs): None — как в сборке по умолчанию.
    organs: list[str] | None = None
    # Развитие при создании, с (brain/develop.py); 0 — без развития.
    develop: float = 0.0


class Switch(BaseModel):
    key: str
    enabled: bool


class Lesson(BaseModel):
    kind: str
    n: int = 50
    text: str = ""
    first: int = 1
    last: int = 99


async def _run(fn, label: str):
    future = host.submit(fn, label)

    try:
        return await asyncio.wrap_future(future)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(400, str(error)) from error


async def _read(fn):
    """Чтение мозга рядом с его потоком (карточки): сеть не ждёт."""

    if host.mind is None:
        raise HTTPException(400, "мозг не выбран")

    try:
        return await asyncio.to_thread(fn, host.mind.brain)
    except IndexError as error:
        raise HTTPException(404, str(error)) from error


@app.post("/api/say")
async def say(body: Say) -> dict:
    text = body.text.strip()

    if not text:
        raise HTTPException(400, "пустая реплика")

    return {"text": await _run(lambda: host.say(text), "отвечает")}


@app.post("/api/praise")
async def praise(body: Praise) -> dict:
    await _run(lambda: host.need() and host.session.praise(body.good), "вкус")
    return {"ok": True}


@app.post("/api/lesson")
async def lesson(body: Lesson) -> dict:
    text = await _run(lambda: host.lesson(body.kind, body.n, body.text, body.first, body.last), f"урок: {body.kind}")
    return {"text": text}


class Letter(BaseModel):
    letter: str


@app.post("/api/letter")
async def show_letter(body: Letter) -> dict:
    return await _run(lambda: host.show_letter(body.letter.strip().lower()), "смотрит на букву")


class Correction(BaseModel):
    shown: str
    right: str


@app.post("/api/letter/correct")
async def correct_letter(body: Correction) -> dict:
    return await _run(lambda: host.correct_letter(body.shown.strip().lower(), body.right.strip().lower()),
                      "учит букву")


class Phrase(BaseModel):
    phrase: str


# Сценарий «Запомни и повтори» — отдельный блок E1 (tools/e1_recall.py:
# счётчик позиции, ячейки слов, ворота BG, реле MD), ещё НЕ в мозге
# (перенос — шаг 4 docs/archive/CHAT_PLAN.md). Считается на CPU в своём потоке,
# мозг в вебе живёт дальше; одна фраза ~5 мин (15 с времени блока, шаг 0.1 мс).
_e1_lock = threading.Lock()


def _e1_recall(phrase: str) -> dict:
    import sys
    tools = str(Path(__file__).resolve().parent.parent / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import e1_recall

    if not _e1_lock.acquire(blocking=False):
        raise ValueError("блок E1 уже повторяет другую фразу")
    try:
        return e1_recall.main({"phrase": phrase, "threads": "2"})
    finally:
        _e1_lock.release()


@app.post("/api/repeat")
async def repeat(body: Phrase) -> dict:
    try:
        return await asyncio.to_thread(_e1_recall, body.phrase.strip().upper())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/stop")
async def stop() -> dict:
    if host.session is not None:
        host.session.halt = True
    # Долгая работа потока мозга (развитие) — прервать после текущего окна.
    if host.busy:
        host.stopping.set()
    return {"ok": True}


@app.post("/api/live")
async def live(body: Flag) -> dict:
    host.live = body.enabled
    host.emit(host.status())
    return {"live": host.live}


@app.post("/api/homeostasis")
async def homeostasis(body: Flag) -> dict:
    """Медленный (биологический) гомеостаз готового мозга; ускоренный — только развитие при создании."""

    host.slow_homeo = body.enabled
    host._homeo_counts, host._homeo_ms = None, 0.0
    host.emit(host.status())
    return {"homeostasis": host.slow_homeo}


class Develop(BaseModel):
    # None — продолжить развитие до заданного при создании (после паузы); число — доразвить ещё столько с.
    seconds: float | None = None


@app.post("/api/develop")
async def develop_more(body: Develop) -> dict:
    """Продолжить развитие (seconds не задан) или доразвить готовый мозг; бюджет 30 с на мозг; «стоп» — пауза."""

    return await _run(lambda: host.develop_more(body.seconds), "развитие" if body.seconds is None else "доразвитие")


@app.get("/api/health")
async def health(ms: float = 500.0) -> dict:
    return await _run(lambda: host.health(ms), "здоровье")


@app.get("/api/places")
async def cell_places() -> dict:
    """Места клеток для карты нейронов (brain/places.py)."""

    return await _read(places.places)


@app.get("/api/summary")
async def summary() -> dict:
    return await _read(neuron.summary)


@app.get("/api/neuron/{index}")
async def neuron_card(index: int) -> dict:
    return await _read(lambda brain: neuron.describe(brain, index))


@app.get("/api/synapse/{sid}")
async def synapse_card(sid: int) -> dict:
    return await _read(lambda brain: neuron.synapse(brain, sid))


@app.get("/api/sizes")
async def sizes(neurons: int, small: bool = False) -> dict:
    cfg = BrainConfig()
    flags.configure(cfg, {"small_columns": small})
    total = anatomy.total_for(max(1, neurons), cfg)
    return {"neurons": neurons, "total": total, "min": anatomy.min_size(cfg)}


@app.get("/api/flags")
async def flag_state() -> dict:
    if host.mind is None:
        raise HTTPException(400, "мозг не выбран")
    return host.flag_state()


@app.post("/api/flag")
async def switch(body: Switch) -> dict:
    return await _run(lambda: host.switch(body.key, body.enabled), "флаг")


@app.post("/api/load")
async def load(body: Load) -> dict:
    return {"brain": await _run(lambda: host.load(body.name), "загрузка")}


@app.post("/api/new")
async def new(body: New) -> dict:
    name = body.name.strip()

    if not name:
        raise HTTPException(400, "нужно имя")

    return {"brain": await _run(lambda: host.new(name, body.neurons, body.preset, body.seed, body.flags,
                                                     body.organs, body.develop),
                                "новый мозг")}


@app.post("/api/save")
async def save() -> dict:
    return {"brain": await _run(host.save, "сохранение")}


@app.websocket("/ws")
async def socket(ws: WebSocket) -> None:
    await ws.accept()
    outbox: asyncio.Queue = asyncio.Queue()
    host.clients.add(outbox)
    host.watch()
    await ws.send_json(host.brains())
    await ws.send_json(host.status())

    if host.mind is not None:
        await ws.send_json(host.anatomy())
        host.screen()

    async def sender():
        while True:
            await ws.send_json(await outbox.get())

    task = asyncio.create_task(sender())

    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
        host.clients.discard(outbox)
        host.watch()


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
else:
    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse("<p>Интерфейс не собран: <code>cd web && npm install && npm run build</code></p>")


def main() -> None:
    import uvicorn

    config = uvicorn.Config(app, host=os.environ.get("BRAIN_HOST", "127.0.0.1"),
                            port=int(os.environ.get("BRAIN_PORT", "8000")))
    server = uvicorn.Server(config)
    handle_exit = server.handle_exit

    def on_exit(sig, frame) -> None:
        # Ctrl+C: uvicorn сначала ждёт открытые запросы (создание мозга с развитием —
        # минуты), а lifespan (host.shutdown) — после них. Флаг «стоп» — сразу.
        host.closing = True
        host.stopping.set()
        if host.session is not None:
            host.session.halt = True
        handle_exit(sig, frame)

    server.handle_exit = on_exit
    try:
        server.run()
    except KeyboardInterrupt:
        pass  # uvicorn повторяет сигнал после остановки — как uvicorn.run


if __name__ == "__main__":
    main()
