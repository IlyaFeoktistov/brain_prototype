"""
Флаги мозга для веба: что можно включить при создании и что — на ходу.

Два вида (не смешивать — иначе мозг нельзя воспроизвести из его файла):
  «проводка» — задаёт сборку (связи, клетки, их число); только при
    создании. Значение хранится в конфиге мозга (cfg, сохраняется в файле
    мозга), поэтому у загруженного мозга видно, с чем он собран;
  «на ходу» — меняет работу уже собранной сети; переключается в любой
    момент, состояние тоже в cfg (сохраняется с мозгом).

Упрощения (временные замены настоящих блоков мозга) — флаги с полем replace: что их заменит; в вебе — своя группа,
по кусочкам заменяются настоящей корой (ISSUES «Костыли», строка «Заменить на»).

У каждого флага — статус отладки (что о нём известно по замерам) и где
разобран. Флаги — опыты, не механизм по умолчанию: по умолчанию всё как в
пресете «рабочий».
"""

from __future__ import annotations

from dataclasses import dataclass

# Колонка коры при флаге «малые колонки» — не меньше этого числа клеток:
# ниже в слое остаются единицы клеток каждого типа. Это НЕ по данным:
# min_column_neurons 20 000 выбран потому, что в малых зонах (400–950 клеток)
# почти весь вход — средний ток вместо соседей и сеть идёт пачками
# (brain/config.py); 1000 клеток — тот же режим, только позволяет собрать
# мозг поменьше (ядра по данным остаются своего размера, ~99 тыс.).
SMALL_COLUMN = 1000

# Зоны пути чата (флаг chat_chain, ROADMAP «Порядок сборки»): кора слов → память CA3 → BG → таламус VA/VLa → речевая
# моторная кора; размеры зон — как в целом мозге того же размера (cfg.only_areas).
CHAT_CHAIN = ("association", "ca3", "bg_pfc", "thalamus", "trn_motor", "motor")

# Зона, где подобранный ток таламуса VA/VLa (cfg.nucleus_bias_mv) гонит руку.
VA_AREA = "thalamus"


@dataclass(frozen=True)
class Flag:
    key: str
    title: str
    kind: str          # "wiring" — только при создании; "runtime" — на ходу
    status: str        # "debugged" | "partial" | "not_debugged" | "not_data"
    note: str          # что известно по замерам
    where: str         # где разобран
    # Упрощение (временная замена, docs/CONSCIOUSNESS_EXAM.md «Принцип»): каким настоящим блоком мозга заменить.
    # Пусто — флаг не упрощение (опыт или настоящий блок).
    replace: str = ""
    # Докуда проверен (три ступени, не смешивать): "bench" — работает на стенде (своя сверка зоны / опыт вне мозга);
    # "brain" — встроен и не ломает общий режим мозга; "exam" — прошёл экзамен-чат (функция подтверждена, ≥ 2 зерна).
    # Пусто — не проверялся ступенями.
    stage: str = ""
    # Какой опыт снимет упрощение (докажет, что настоящий блок справляется без него) — у упрощений обязательно.
    remove_test: str = ""


FLAGS: tuple[Flag, ...] = (
    Flag("small_columns", "малые колонки коры (меньше 20 000 клеток)", "wiring", "not_data",
         "Позволяет мозг меньше ~320 тыс. нейронов (до ~110 тыс.: ядра по данным своего размера). "
         "В малой колонке почти весь вход — средний ток вместо соседей, сеть идёт пачками; "
         "подгонки фона посчитаны на колонках 20 тыс. — с пресетом нельзя.",
         "brain/config.py min_column_neurons"),
    Flag("map_ee_sheet", "E→E руки по расстоянию на листе (σ Campagnola)", "wiring", "partial",
         "Вместо «k ближайших» — связи L2/3 руки по расстоянию. Без тока VA ложных нажатий 0.1–0.3/с "
         "вместо 4–5; с током VA залпы таламуса всё равно дают 12–15/с. Гомеостаз пресета подобран без него.",
         "docs/archive/DESIGN.md, ISSUES 21–24"),
    Flag("column_built_shares", "доли тормозных типов среди построенных (ровно Potjans)", "wiring", "partial",
         "Проводка колонки ровно Potjans (×0.99–1.03), но рабочая точка мозга под неё не согласована: "
         "у предела гомеостаза 28% клеток, рука жмёт ~8/с.",
         "docs/ISSUES.md 25"),
    Flag("nmda_chariker", "NMDA по Chariker 2016 (без блока магнием, τ 80 мс)", "wiring", "not_debugged",
         "Флаг опыта V1 (модель Chariker, Shapley & Young 2016); в мозге целиком не проверялся.",
         "brain/config.py nmda_chariker"),
    Flag("dendrite_coincidence", "дендрит — детектор совпадений (плато от ~15 синапсов за 5 мс)", "runtime", "partial",
         "Убирает постоянное плато ветвей моторных зон (100% → 0%). Гомеостаз пресета подобран без него — "
         "с ним частоты моторных зон ниже целей; свой гомеостаз есть только вне пресета.",
         "docs/ISSUES.md 26, DESIGN «Аудит веток дендрита»"),
    Flag("circuit_fp32", "быстрые сети зон (BG префронтальной петли во float32)", "wiring", "debugged",
         "Сеть Lindahl зоны bg_pfc во float32 + compile вместо float64: шаг мозга 16.7 → 7.4 мс. "
         "Сверка на одном входе: 8 типов клеток в пределах 1.5% от float64.",
         "brain/config.py circuit_fp32"),
    Flag("va_current_off", "выключить подобранный ток таламуса VA (+83 мВ)", "runtime", "not_debugged",
         "Ток VA держит таламус и гонит карту руки залпами — отсюда шум клавиш в чате. Без него VA молчит, "
         "но рука всё равно жмёт ~9–12/с от VLp, если не включён флаг E→E руки; моторные зоны ниже целей.",
         "docs/ISSUES.md 23"),
    Flag("murmur", "«бормотание»: слово «на уме» в «Мыслях» (прибор)", "runtime", "partial",
         "Электрод, не речь: в тишине печатает услышанное в чате слово, чьи 40 клеток L2/3 поднялись выше фона "
         "на 4 разброса. Узнаёт звучащее слово 7/8; в тишине без памяти не всплывает ничего. Только у мозга со словами.",
         "docs/ISSUES.md 58, docs/VALIDATION.md «Прибор бормотания»",
         replace="речевая моторная кора (зона Брока) с выбором слова петлёй ПФК — базальные ганглии — таламус"),
    Flag("pair_memory", "память пар: ансамбли Litwin-Kumar & Doiron 2014 между словами", "wiring", "not_debugged",
         "Слова, звучавшие вместе, связываются в ансамбли STDP (как у авторов) и сами всплывают в тишине — их видно "
         "в «Мыслях», и они идут ответом в чат. Эталон: на весах авторов ансамбли всплывают сами; в мозге — первый "
         "запуск. Только у мозга со словами.",
         "brain/lkd_memory.py, docs/ISSUES.md 61",
         replace="гиппокамп EC → DG → CA3 своим кодом (связывание пары с одного раза, повторы в покое)"),
    Flag("pair_ca3", "память пар на CA3 Kopsick: слова от плиток коры, мимо EC/DG", "wiring", "not_debugged",
         "Пара слов, звучавших вместе, записывается STDP авторов в CA3 одним образом; слово-вопрос — половина "
         "образа, CA3 восполняет вторую (опыт авторов: 85%). Вместо памяти пар Litwin-Kumar & Doiron — та "
         "вспоминает партнёра слабо (3.5 Гц). Только у мозга со словами и CA3.",
         "brain/word_ca3.py, docs/ISSUES.md 61",
         replace="гиппокамп EC → DG → CA3 своим кодом (кора → EC → DG → CA3 вместо прямого входа плиток)",
         stage="exam",
         remove_test="EC → DG → CA3 своим кодом: «кошка» → «кошка мяукает» на 2 зёрнах без прямого входа плиток"),
    Flag("ca3_ecker", "CA3 Ecker 2022: острые волны и спонтанный повтор выученного (вместо Kopsick)", "wiring",
         "not_debugged",
         "Сеть авторов (8000 PC, 150 BC, сверена с их Brian2: повтор 8/8, рябь ~190 Гц). Слово — группа 125 PC от "
         "плитки L4, учёба — STDP авторов в сети, вход клетки нормируется как у их клеток места. Kopsick в малом "
         "мозге сам не вспоминает. Только с портом слов.",
         "brain/ecker_zone.py, docs/transfer/ECKER_CA3_TRANSFER.md, docs/ISSUES.md 61",
         replace="гиппокамп EC → DG → CA3 своим кодом; CA1 и выход в кору",
         stage="bench",
         remove_test="в тишине сам повторяет выученные пары с частотой 0.5–2/с при CA3 из EC → DG → CA3 без прямого входа плиток; чат после учёбы не хуже прежнего на 2 зёрнах"),
    Flag("bg_words", "выбор слова: каналы BG ПФК — слова (вход — плитки L2/3)", "wiring", "not_debugged",
         "У базальных ганглиев Lindahl по каналу на слово, вход канала — клетки L2/3 его плитки. Активное слово должно "
         "снимать торможение SNr своего канала. Первый шаг речевого выхода. Только у мозга со словами и bg_pfc.",
         "brain/bg_pfc.py, docs/ISSUES.md 58",
         replace="выбор слова петлёй ПФК — BG — таламус с выходом в речевую моторную кору",
         stage="exam",
         remove_test="выбор слова петлёй ПФК — BG без каналов «по слову»: звучащее/вспомненное слово открывает свои ворота, чужие закрыты"),
    Flag("bg_hippo", "гиппокамп → стриатум: образ слова CA3 на вход D1 канала", "wiring", "not_debugged",
         "Вспомненное слово открывает ворота BG прямо из гиппокампа (субикулум → прилежащее ядро), а не через "
         "кору, где оно почти не видно. Нужны bg_words и pair_ca3.",
         "brain/bg_pfc.py, docs/ISSUES.md 58",
         replace="CA3 → CA1 → субикулум → вентральный стриатум своим кодом",
         stage="exam",
         remove_test="CA3 → CA1 → субикулум → стриатум: вспомненное слово открывает канал при выключенном прямом входе"),
    Flag("bg_gpe_snr_diffuse", "GPe → SNr без каналов (при каналах-словах BG)", "wiring", "partial",
         "В зоне BG 111 клеток GPe: при 32 каналах-словах на канал 3–4 клетки, SNr в покое 54 Гц вместо 20–35. "
         "Связь GPe → SNr «все ко всем» возвращает 30 Гц; непрямой путь теряет избирательность по каналу. Нужен bg_words.",
         "brain/bg_pfc.py, tools/bg_sets_rest.py, docs/ISSUES.md 58",
         replace="GPe в масштабе каналов (сотни клеток на канал, топографичная проекция GPe → SNr)",
         stage="brain",
         remove_test="GPe в масштабе каналов (топографичный GPe → SNr): SNr покоя 20–35 Гц и выбор по каналу"),
    Flag("bg_channel_scaling", "масштаб входа каналов BG: сила кора → MSN под среднюю частоту плитки слова",
         "wiring", "partial",
         "Плитка слова — 32 клетки, их частоты постоянно разные: горячие плитки сами приоткрывают свой канал в покое "
         "(SNr 9–12 Гц вместо 20–35), и в тишине «всплывают» слова. Масштабирование синапсов (Turrigiano 1998) "
         "в гомеостазе мозга ведёт вход каждого канала к частоте покоя: SNr покоя мин 9 → 18 Гц, чат чистый на "
         "2 зёрнах. Нужен bg_words.",
         "brain/bg_pfc.py LindahlZone.homeostasis_update, docs/ISSUES.md 58",
         replace="канал стриатума от тысяч клеток коры (разброс малых выборок усредняется сам)",
         stage="exam",
         remove_test="канал стриатума от тысяч клеток коры (крупные плитки): SNr покоя всех каналов 20–35 Гц без масштаба"),
    Flag("speech_out", "речевой выход: SNr канала слова → таламус VA/VLa → плитка слова в моторной коре", "wiring",
         "not_debugged",
         "Выбранное BG слово растормаживает свою группу таламуса, та поднимает плитку слова в речевой моторной коре — "
         "слово выходит из мозга, а не читается прибором из памяти. Топография по слову точнее настоящей. Нужен bg_words.",
         "brain/anatomy.py, brain/engine.py _word_pre, docs/ISSUES.md 58",
         replace="речевая моторная кора с артикуляцией (Bouchard 2013) и грубой топографией петли BG — таламус — кора",
         stage="exam",
         remove_test="артикуляция и грубая топография петли: ответ мозга читается с «рта» без плиток по слову"),
    Flag("self_hearing", "мозг слышит себя: голос рта возвращается в уши (порт слов)", "runtime", "not_debugged",
         "Рот (brain/body.Mouth) — громкость слова из сглаженной частоты его моторной плитки (0.5 с, от 10 до 15 Гц); "
         "голос идёт в те же рецепторы, что и чужой. Нужен speech_out.",
         "brain/body.py Mouth, brain/server.py WordsLife._observe, docs/ISSUES.md 50",
         replace="артикуляция и слуховой путь (ухо → улитка → слуховая кора) вместо рецепторов слова",
         stage="exam",
         remove_test="ухо → слуховая кора: свой голос узнаётся как слово без порта слов"),
    Flag("efference_copy", "эфферентная копия речи: пока рот говорит слово, вход этого слова глушится (до ×0.1)",
         "runtime", "partial",
         "Без копии мозг, слышащий себя, идёт вразнос: сказанное возвращается как услышанное, говорит все слова, "
         "память связывает всё со всем. Копия на входе слуха (порт = ухо и ствол), избирательно к своему слову. "
         "Через PV коры не вышло: плитка слова меньше радиуса торможения. Нужны speech_out и self_hearing.",
         "brain/body.py Mouth.copy_gain, brain/config.py efference_*, docs/ISSUES.md 50",
         replace="копия моторной команды в слуховой ствол и кору нейронами (Schneider 2018 — выучиваемое подавление ожидаемого звука)",
         stage="exam",
         remove_test="выученное подавление ожидаемого звука (Schneider 2018) нейронами: без копии чат не идёт вразнос"),
    Flag("ca3_btsp", "BTSP в памяти пар CA3: слова, сказанные по очереди, связываются (окно секунд)", "wiring",
         "not_debugged",
         "STDP CA3 авторов видит только перекрытие удержания (~0.5 с) — пара по очереди не выучивается. BTSP: след "
         "клетки (1.7 с) × сигнал звучащего слова (0.4 с), рост к потолку (Bittner 2017, Milstein 2021). Нужен pair_ca3.",
         "brain/word_ca3.py WordCA3.btsp, brain/config.py btsp_*, docs/ISSUES.md 61",
         replace="BTSP в CA1/CA3 гиппокампа по данным: плато от входа EC, вход — EC → DG → CA3",
         stage="bench"),
    Flag("chat_chain", "мозг только из зон пути чата (кора, CA3, BG, таламус VA/VLa, моторная кора)", "wiring",
         "partial",
         "Собирается только путь чата, как в опытах (tools/pair_chat_check.py only=...): ×5 быстрее целого мозга, "
         "размеры зон те же. Без GPi подпор VA сдвигается (cfg.speech_va_shift_mv). Для речи включить вместе: "
         "pair_ca3, bg_words, bg_hippo, bg_gpe_snr_diffuse, bg_channel_scaling, speech_out; органы — только слова.",
         "brain/flags.py CHAT_CHAIN, ROADMAP «Порядок сборки»",
         replace="целый мозг (все зоны, GPi речевой петли вместе с SNr)",
         stage="brain",
         remove_test="целый мозг: чат-экзамен на всех зонах проходит так же"),
    Flag("prc_zone", "периринальная кора Samarth 2017 (между ассоциативной и EC)", "wiring", "partial",
         "Перенос сверен с NEURON (залпы ~1 Гц — свойство модели авторов). В мозге без фона авторов молчит; мозг "
         "с ней ~×10 медленнее.",
         "docs/ISSUES.md 54, docs/transfer/PRC_TRANSFER.md",
         stage="bench"),
)
BY_KEY = {f.key: f for f in FLAGS}


def value(cfg, key: str) -> bool:
    if key == "small_columns":
        return cfg.min_column_neurons < 20000
    if key == "map_ee_sheet":
        return "hand" in cfg.map_ee_sheet
    if key == "chat_chain":
        return tuple(getattr(cfg, "only_areas", ())) == CHAT_CHAIN
    return bool(getattr(cfg, key))


def configure(cfg, flags: dict[str, bool]) -> None:
    """Флаги до сборки (все виды) — в конфиг."""

    for key, on in flags.items():
        if key not in BY_KEY:
            raise ValueError(f"нет флага {key}")
        if key == "small_columns":
            cfg.min_column_neurons = SMALL_COLUMN if on else 20000
        elif key == "map_ee_sheet":
            cfg.map_ee_sheet = ("hand",) if on else ()
        elif key == "chat_chain":
            cfg.only_areas = CHAT_CHAIN if on else ()
        else:
            setattr(cfg, key, bool(on))


def va_bias_mv(cfg) -> float:
    return dict(cfg.nucleus_bias_mv).get(VA_AREA, 0.0)


def after_build(mind) -> None:
    """После сборки нового мозга: флаги на ходу, которые меняют состояние (ток VA)."""

    if mind.cfg.va_current_off:
        b = mind.brain
        b.bias[b.areas[VA_AREA].E.slice] -= va_bias_mv(mind.cfg)


def switch(mind, key: str, on: bool) -> None:
    """Переключить флаг на ходу у собранного мозга."""

    flag = BY_KEY.get(key)
    if flag is None:
        raise ValueError(f"нет флага {key}")
    if flag.kind != "runtime":
        raise ValueError(f"«{flag.title}» задаёт проводку — только при создании мозга")
    cfg, b = mind.cfg, mind.brain
    if bool(getattr(cfg, key)) == on:
        return
    if key == "dendrite_coincidence":
        cfg.dendrite_coincidence = on
        b.set_dendrite_coincidence(on)
    elif key == "murmur":
        cfg.murmur = on
    elif key == "va_current_off":
        cfg.va_current_off = on
        b.bias[b.areas[VA_AREA].E.slice] += -va_bias_mv(cfg) if on else va_bias_mv(cfg)


def describe(cfg=None) -> list[dict]:
    """Флаги для веба; с cfg — значения у этого мозга (с чем он собран и что включено)."""

    return [{"key": f.key, "title": f.title, "kind": f.kind, "status": f.status, "note": f.note, "where": f.where,
             "replace": f.replace, "stage": f.stage, "removeTest": f.remove_test,
             **({"value": value(cfg, f.key)} if cfg is not None else {})} for f in FLAGS]
