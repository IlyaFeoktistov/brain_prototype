"""
Возраст мозга по вехам развития речи (CDC «Learn the Signs. Act Early.», 2022: веха — то, что умеют ≥75% детей к
возрасту; Zubler et al. 2022, https://doi.org/10.1542/peds.2021-052138; страницы https://www.cdc.gov/act-early/milestones/).
Все вехи речи (раздел CDC «Language/Communication») и памяти, которые можно предъявить словами, — проверяются, включая
«я/мы», своё имя и вопросы; книга и картинка — показом значения (словарь NEMO, WordsLife.show); прочие (жесты, указание,
инструкции, артикуляция) — «не предъявить», не в плюс и не в минус. Возраст — старшая полоса, у которой пройдены все проверяемые вехи, считая младшие.
Ответы — тем же кодом, что в вебе (brain/server.WordsLife.reply), пластичность выключена (чат — вспоминание);
веха «с одного раза» учит копию в памяти (файл мозга не меняется).

    PYTHONPATH=. .venv/bin/python tools/age_exam.py brain=чат-по-очереди.pt [pairs=кошка:мяукает,собака:лает]
        [new=рыба:плывёт] [asks=8 [talk_asks=]] [seed=1] [eprop=веса коры e-prop] [queue=1 [recall=1 teach=2 [wm=1 [wmo=1]] [turn=0]]]
        [self=600 — «себя»: урок «Разговоры» (cfg.nemo_self), нужен nemo=] [name=нейро — имя, которым мозг зовут] [say_gain=0 — абляция входа словаря в план речи]
        [nemo=900 — словарь NEMO (cfg.nemo_lexicon): урок «Словарь» на 900 предложений, словарь вехи 30 мес — сколько
        слов из 50 называет по значению]
"""

from __future__ import annotations

import sys

from brain.mind import Mind
from brain.server import WordsLife


DIALOG_GAP_MS = 3000.0      # тишина перед разговором: прошлая тема гаснет


HISTORY: list[tuple[list[str], list[str]]] = []      # (реплика собеседника, сказанное мозгом) за весь экзамен


def answer(life: WordsLife, word: str) -> list[str]:
    out = [x for x in life.reply(word).split("\n") if x.startswith("ответ")]
    said = out[0].split(":", 1)[1].strip() if out else ""
    said = [] if said.startswith("—") else said.split()
    HISTORY.append((word.split(), said))
    return said


def used_not_echo(words: set[str]) -> list[str]:
    """Слова из words, которые мозг сказал сам (не повтор той же реплики собеседника)."""

    return sorted({w for asked, said in HISTORY for w in said if w in words and w not in asked})


SELF_WORDS = {"я", "мне", "меня", "мной", "мы", "нас", "нам", "мой", "моя", "моё"}      # CDC 30 мес: «I», «me», «we»
QUESTION_WORDS = {"кто", "что", "где", "почему", "зачем", "куда", "когда"}               # CDC 36 мес: who/what/where/why


def main(o: dict) -> None:
    if "eprop" in o:
        # Кора слов e-prop (tools/eprop_brain.py) поверх того же мозга: ожидание следующего слова → L2/3 плиток.
        sys.path.insert(0, "tools")
        from eprop_brain import eprop_configure

        mind = Mind.load_extended(o.get("brain", "чат-по-очереди.pt"), eprop_configure({"weights": o["eprop"]}))
    else:
        mind = Mind.load(o.get("brain", "чат-по-очереди.pt"))
    mind.cfg.autosave = False
    if "seed" in o:
        # Зерно прогона: шум мозга (генератор движка, общий torch) и порядок вопросов — свои у каждого зерна. Повтор
        # бит в бит не обещан: атомарные сложения на GPU недетерминированы, сеть хаотична — итог мерится долей по
        # многим пробам и зёрнам (tools/profile_sum.py), а не одним прогоном.
        import random

        import torch

        sd = int(o["seed"])
        mind.brain.generator.manual_seed(sd * 1_000_003 + 17)
        torch.manual_seed(sd)
        random.seed(sd)
    if o.get("queue") == "1":
        from brain.speech_queue import attach

        attach(mind.brain, recall=o.get("recall") == "1", wm=o.get("wm") == "1",
               wm_ordered=o.get("wmo") == "1")              # wmo=1 — тема в план через выученный порядок  # очередь речи GODIVA (cfg.speech_queue[_recall])
        if o.get("turn") == "0":
            # Абляция ворот хода: вход плана при вспоминании открыт всегда (как до 2026-12-24 вечера).
            mind.brain.circuits["bg_pfc"].queue.TURN_THR = -1e9
            mind.brain.recompile()
    if int(o.get("nemo", 0)):
        mind.cfg.nemo_lexicon = True
    if int(o.get("self", 0)):
        mind.cfg.nemo_self = True                 # «себя»: урок «Разговоры» после словаря (нужен nemo=)
        mind.cfg.self_name = o.get("name", "нейро")
    life = WordsLife(mind)
    from pathlib import Path

    # Экзамен файл мозга не меняет: новые слова реплик и чтения — в словарь-копию.
    life.vocab_path = Path("runs/tmp") / (Path(o.get("brain", "чат-по-очереди.pt")).stem + ".exam.words.json")
    life.vocab_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(p.split(":")) for p in o.get("pairs", "кошка:мяукает,собака:лает").split(",")]
    asks = int(o.get("asks", 8))          # 8 кругов × 4 вопроса = 32 пробы: доля с разбросом, не 8 проб
    for _ in range(30):
        life.live(100.0)                                   # 3 с тишины после загрузки: фон прибора
    if int(o.get("teach", 0)):
        # Рисунок очереди (cfg.speech_queue_recall) учится чтением тех же пар, прочий мозг не учится.
        from brain.speech_queue import teach

        teach(life, pairs, int(o["teach"]), log=lambda m: print(m, flush=True))

    def gap() -> None:
        # Конец разговора — граница события, как между предложениями при чтении (провал ACh: план очереди и рабочая
        # память темы гаснут); без очереди — просто тишина.
        q = getattr(life.brain.circuits.get("bg_pfc"), "queue", None)
        ach = getattr(q, "ach", None)
        if ach is not None:
            ach.fill_(0.0)
        life.live(DIALOG_GAP_MS)
        if ach is not None:
            ach.fill_(1.0)

    log, any_word, partner, ordered, both, clean = [], 0, 0, 0, 0, 0
    pair_of = {w: i for i, pr in enumerate(pairs) for w in pr}
    produced: set[str] = set()
    # Пары спрашиваются в обе стороны: «3+ слова» — по всему словарю мозга, не только по первым словам пар.
    for _ in range(asks):
        for a, b, first, second in [(x, y, x, y) for x, y in pairs] + [(y, x, x, y) for x, y in pairs]:
            # Каждый вопрос — отдельный разговор (граница gap, как в «разговоре в 2 обмена»): без неё прошлые ответы
            # копились, и к 5-му вопросу рот говорил все 4 слова (runs/prof_s1.log: без чужой пары 1/32).
            gap()
            said = answer(life, a)
            log.append(f"  «{a}» → {' '.join(said) or '— молчит'}")
            any_word += bool(said)
            produced.update(w for w in said if w != a)
            if b in said:
                partner += 1
                clean += not any(pair_of.get(w, pair_of[a]) != pair_of[a] for w in said)   # без слов чужой пары
                if a in said:
                    both += 1
                    ordered += said.index(first) < said.index(second)     # порядок, как учили
    n = asks * 2 * len(pairs)

    # Веха 36 мес «разговор в 2 обмена» (CDC: «talks with you in conversation using at least two back-and-forth
    # exchanges»): обмен 1 — слово пары, обмен 2 — нейтральная реплика (незнакомое слово без пары); ответ на теме —
    # слов этой пары больше, чем слов чужих пар. Без контекста прошлого обмена ответ на «а» один и тот же для всех тем —
    # на теме не больше половины. Перед каждым разговором — тишина (прошлая тема гаснет).
    neutral = o.get("neutral", "а")

    def on_topic(said: list[str], topic: int) -> bool:
        mine = sum(1 for w in said if pair_of.get(w) == topic)
        other = sum(1 for w in said if w in pair_of and pair_of[w] != topic)
        return mine > other

    talk, talks = 0, 0

    gap()
    ctrl = answer(life, neutral)
    log.append(f"  контроль: «{neutral}» без разговора → {' '.join(ctrl) or '— молчит'}")
    for _ in range(int(o.get("talk_asks", asks))):
        for x, y in pairs:
            for first in (x, y):
                gap()
                said1 = answer(life, first)
                said2 = answer(life, neutral)
                ok = on_topic(said2, pair_of[first])
                talk += ok
                talks += 1
                log.append(f"  разговор: «{first}» → {' '.join(said1) or '— молчит'}; «{neutral}» → "
                           f"{' '.join(said2) or '— молчит'} {'✓' if ok else '✗'}")
    vocab = sum(1 for w in life.vocab if not w.startswith("_"))
    cap = life.port.cfg.words_count
    vocab_note = f"словарь {vocab}, мест в порту {cap}"
    total = 50
    shown: dict[bool, list[bool]] = {False: [], True: []}      # показ: предмет (False) / действие (True) → назвал ли
    if life.nemo is not None:
        # Словарь — слова, которые мозг называет по значению (значение → ансамбль → звук), а не длина списка.
        print(life.lexicon(int(o["nemo"])), flush=True)
        if int(o.get("self", 0)):
            # Разговоры до замера словаря: словарь — то, что мозг знает после всех уроков.
            print("разговоры: " + life.overhear(int(o["self"])), flush=True)
        ok, total = life.nemo.named()
        okw = {x for g in ok for x in g.split("/")}
        miss = [w for w in life.nemo.nouns + life.nemo.verbs if w not in okw]
        vocab = len(ok)
        vocab_note = f"NEMO называет по значению {vocab}/{total}" + (f", нет: {' '.join(miss)}" if miss else "")
        q = getattr(life.brain.circuits.get("bg_pfc"), "queue", None)
        if q is not None and life.murmur is not None and life.murmur.mouth is not None:
            # Вслух: мир показывает предмет/действие, названное словарём идёт в план речи, рот говорит. Рту доступны
            # только слова с местом в порту (моторная плитка и канал BG у слова).
            from brain.nemo_words import lexicon

            shownable = set(sum(lexicon(), []))               # показать можно предмет и действие, не «я/ты»
            spoken = [w for w in life.vocab if w in okw and w in shownable]
            right = 0
            for w in spoken:
                gap()
                blocks, said = life.show(w, float(o.get("say_gain", 1.0)))   # say_gain=0 — абляция входа словаря
                right += bool(said) and said[0] == w
                shown[life.nemo.verbs.count(w) > 0].append(bool(said) and said[0] == w)
                log.append(f"  показ {w}: словарь {' '.join(f'{x} {f:.2f}' for x, f in blocks.items()) or '—'}; "
                           f"рот → {' '.join(said) or '— молчит'} {'✓' if said and said[0] == w else '✗'}")
            vocab_note += f"; вслух первым словом {right}/{len(spoken)} (слов с местом в порту)"

    # Веха «с одного раза»: новая пара — одно прочтение (как в вебе «Прочитать текст»: пластичность и покой после).
    na, nb = o.get("new", "рыба:плывёт").split(":")
    fresh = None
    if len([w for w in life.vocab]) < cap:
        life.read(f"{na} {nb}.")
        said = answer(life, na)
        fresh = nb in said
        log.append(f"  после одного «{na} {nb}.»: «{na}» → {' '.join(said) or '— молчит'}")

    # Своё имя (CDC 36 мес): «как тебя зовут» → имя, которым мозг зовут (name=; не учено — не скажет).
    my_name = o.get("name", "нейро")
    gap()
    said_name = answer(life, "как тебя зовут")
    log.append(f"  «как тебя зовут» → {' '.join(said_name) or '— молчит'} (имя «{my_name}»)")

    def most(xs: list[bool]) -> bool:
        return bool(xs) and sum(xs) >= (3 * len(xs) + 3) // 4

    def shown_note(xs: list[bool]) -> str:
        return f"{sum(xs)}/{len(xs)} вслух" if xs else "нет показа (нужны словарь NEMO, очередь речи и рот)"

    self_used, asked_q = used_not_echo(SELF_WORDS), used_not_echo(QUESTION_WORDS)
    need = (3 * n + 3) // 4                                 # «большинство»: ≥ 3/4 вопросов
    rows = [
        (12, "зовёт особым словом → на знакомое слово отвечает словом", any_word >= need, f"{any_word}/{n}"),
        (15, "смотрит на названный предмет, пробует 1–2 слова → вспоминает партнёра", partner >= need,
         f"{partner}/{n}"),
        (18, "пробует 3+ слова → 3+ разных слова не эхом", len(produced) >= 3, ", ".join(sorted(produced)) or "—"),
        (24, "два слова вместе → пара в выученном порядке (в обе стороны вопроса — порядок пары)", both > 0 and ordered >= need, f"по порядку {ordered}/{n}"),
        (30, "около 50 слов", vocab >= 50, vocab_note),
        (30, "два слова с действием («собачка бежит») → «A B» по порядку", both > 0 and ordered >= need,
         f"по порядку {ordered}/{n}"),
        (30, "называет предмет, когда показывают и спрашивают «что это?»", most(shown[False]), shown_note(shown[False])),
        (30, "говорит «я», «мне», «мы» (не эхом)", bool(self_used), ", ".join(self_used) or "ни разу"),
        (36, "говорит, какое действие на картинке", most(shown[True]), shown_note(shown[True])),
        (36, "называет своё имя, когда спрашивают", my_name in said_name, " ".join(said_name) or "молчит"),
        (36, "задаёт вопросы «кто», «что», «где», «почему» (не эхом)", bool(asked_q), ", ".join(asked_q) or "ни разу"),
        (36, "учится слову с одного раза (Carey & Bartlett 1978)", bool(fresh),
         "нет мест в порту" if fresh is None else ("да" if fresh else "нет")),
        (36, "разговор в 2 обмена → на нейтральную реплику ответ на теме прошлого обмена", talk >= (3 * talks + 3) // 4,
         f"на теме {talk}/{talks}"),
    ]
    skipped = ["12: машет «пока», понимает «нет»", "15: следует жесту, указывает", "18: одношаговое указание",
               "24: показывает в книге и части тела, жесты", "36: говорит понятно (слова — готовые коды, артикуляции нет)"]
    print("\n".join(log))
    age = 0
    for band in sorted({r[0] for r in rows}):
        if not all(r[2] for r in rows if r[0] == band):
            break
        age = band
    for months, text, ok, note in rows:
        print(f"  {months:2d} мес  {'✓' if ok else '✗'}  {text} ({note})")
    print("  не предъявить чатом: " + "; ".join(skipped))
    # Профиль способностей — итог экзамена: доля успехов k/n по строке (сводка зёрен — tools/profile_sum.py).
    # Строки без теста — «нет теста»: способность не измерена (не ноль и не плюс). Возраст CDC — одна строка.
    profile = [
        ("ассоциация (слово → партнёр)", partner, n),
        ("избирательность (партнёр без слов чужой пары)", clean, n),
        ("последовательность (пара по порядку)", ordered, n),
        ("словарь по значению (NEMO, упрощение)", vocab, total if life.nemo is not None else 50),
        ("называние вслух (показ → рот)", sum(shown[False]) + sum(shown[True]), len(shown[False]) + len(shown[True])),
        ("рабочая память (тема прошлого обмена)", talk, talks),
        ("слово с одного раза", int(bool(fresh)), 0 if fresh is None else 1),
        ("местоимения о себе (правило роли, упрощение)", int(bool(self_used)) + int(my_name in said_name), 2),
        ("вопросы (метапознание)", int(bool(asked_q)), 1),
        ("композиция новых фраз", None, None),
        ("обобщение", None, None),
        ("предсказание и переучивание (A→B, затем A→C)", None, None),
    ]
    for name, k, m in profile:
        print(f"ПРОФИЛЬ {name}: " + ("нет теста" if k is None else f"{k}/{m}"))
    print(f"ПРОФИЛЬ вехи речи CDC (возраст): {age}")
    print(f"ВОЗРАСТ ПО ВЕХАМ РЕЧИ: {age} мес" + (" (ни одна полоса не пройдена)" if age == 0 else "")
          + " — без зрения, слуха звуков и тела")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
