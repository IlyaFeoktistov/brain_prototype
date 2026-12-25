"""
Анатомический мозг (флаг BrainConfig.anatomy; docs/MODEL.md §1–2):
кора — колонки по слоям (cfg.layers), гиппокамп — из нейронов, подкорковые
цепи — каждая целиком по данным: таламус с ретикулярным ядром и реле
органов чувств, базальные ганглии с STN и быстрыми тормозными стриатума,
ядра модуляторов (дофамин, норадреналин, серотонин, ацетилхолин, орексин),
миндалина (базолатеральная и центральная), мозжечок (гранулярные,
Пуркинье, ядра, нижняя олива).

Каждое ядро — главные клетки (у тормозных ядер их выход — со знаком «−» в
путях); числа — частоты, PSP, пейсмейкеры — с источником. Где число не
найдено — «[сверить]» или «[не измерено]».

Частоты in vivo (бодрствование) для стенда — RATES_HZ.
"""

from __future__ import annotations

from brain.config import AreaSpec, PathwaySpec

# Частоты покоя у бодрствующих, Гц (стенд anatomy_bench).
RATES_HZ = {
    # Реле таламуса: тоническая частота наяву ~10 Гц (Swadlow & Gusev 2001 —
    # VB кролика; LGN мыши — Niell & Stryker 2010 [сверить]).
    "lgn": 10.0, "mgn": 10.0, "thalamus": 15.0, "vl_cb": 15.0, "md": 10.0,
    # Слуховой ствол: T-звёздчатые клетки кохлеарного ядра в тишине ~10–30
    # Гц, нижнее двухолмие наяву ~5–10 Гц [сверить по бодрствующим].
    "cn": 20.0, "ic": 8.0,
    # VNLL в тишине — спонтанная частота [сверить; у кошки и крысы — единицы
    # и десятки Гц по типам клеток].
    "vnll": 10.0,
    # Зрительный сектор ретикулярного ядра наяву — 45 ± 16 Гц (макака, 36
    # клеток, McAlonan, Cavanaugh & Wurtz 2006,
    # https://doi.org/10.1523/JNEUROSCI.5602-05.2006). Прочие секторы — ~10–30
    # Гц (Steriade 2005 [сверить]).
    "trn": 45.0, "trn_mgn": 15.0, "trn_md": 15.0, "trn_motor": 15.0,
    # Базальные ганглии (бодрствующая крыса/мышь; сводка — Lindahl &
    # Hellgren Kotaleski 2016, Table 1): MSN ~0.5, FSI ~15, GPe ~40, STN
    # ~15, SNr/GPi ~60 Гц. Человек — только при болезни Паркинсона (операции,
    # микроэлектроды; Du et al. 2018,
    # https://doi.org/10.1016/j.neulet.2018.06.021): STN 44.2 ± 7.6, GPi
    # 80.9 ± 9.6, VL таламуса 26.7 ± 5.0 Гц — частоты болезни, не нормы.
    "striatum_d1": 0.5, "striatum_d2": 0.5, "fsi": 15.0, "gpe": 40.0, "stn": 15.0, "gpi": 60.0,
    # Модуляторы: VTA ~4.5 (Grace & Bunney 1984), LC ~2 наяву (Aston-Jones &
    # Bloom 1981), шов ~2 (Jacobs & Fornal 1999), ядро Мейнерта ~5 (Hangya
    # et al. 2015), орексин ~3 (Lee, Hassani & Jones 2005).
    "vta": 4.5, "lc": 2.0, "raphe": 2.0, "nbm": 5.0, "orexin": 3.0,
    # Миндалина: базолатеральная — главные клетки <1 Гц (Paré & Gaudreau
    # 1996), центральная ~5 [сверить].
    "amygdala": 0.5, "cea": 5.0,
    # Мозжечок: Пуркинье простые спайки ~50, ядра ~30, олива ~1 Гц
    # (Häusser & Clark 1997; Raman et al. 2000; Lang et al. 1999).
    "purkinje": 50.0, "dcn": 30.0, "io": 1.0,
    # Гиппокамп наяву (Mizuseki & Buzsáki 2013): CA1 ~1.5, CA3 ~1, зубчатая
    # — редко, ~0.3 Гц; энторинальная L2/3 ~2 [сверить]. Гранулярные клетки
    # мозжечка — редко, ~0.5 (Chadderton, Margrie & Häusser 2004). VLPO наяву
    # ~1, во сне 5–10 (Szymusiak et al. 1998).
    "ca1": 1.5, "ca3": 1.0, "dentate": 0.3, "entorhinal": 2.0, "granule": 0.5, "vlpo": 1.0,
    # Глубокие слои энторинальной (V–VI) редки: у активных клеток медиана
    # 0.4 Гц, половина клеток молчит (19 из 37), у неподвижных с фиксацией
    # головы — медиана 0.1; поверхностные — 2.4 Гц (КРЫСА, юкстаклеточно —
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC4092364). У человека отдельно
    # по слою V данных нет. Цель популяции 0.5 — по активным [сверить]; Va и Vb
    # пока одинаково.
    "entorhinal_va": 0.5, "entorhinal_vb": 0.5,
    # Промежуточный слой верхнего двухолмия при фиксации — единицы Гц до
    # залпа саккады (Munoz & Wurtz 1995 [сверить число]).
    "colliculus": 5.0,
    # Часы: SCN днём ~6–10 Гц, ночью ~1–3 (Meijer et al. 1998, грызуны
    # in vivo) — к 8 ч утра (рождение мозга) середина, ~6 [сверить]; DMH —
    # ~5 [не найдено, сверить].
    "scn": 6.0, "dmh": 5.0,
    # Латеральная уздечка наяву — десятки Гц у обезьяны (Matsumoto &
    # Hikosaka 2007) — 20 [сверить].
    "lhb": 20.0,
}

# Частоты в медленном сне, Гц (переключатель сна, стенды sleep_switch и
# sleep_fit): VLPO 5–10 (Szymusiak et al. 1998); LC ~вдвое реже, чем наяву
# (Aston-Jones & Bloom 1981), шов — тоже (Jacobs & Fornal 1999); орексин
# почти молчит (Lee, Hassani & Jones 2005); холинергические Мейнерта в
# медленном сне редки (Lee et al. 2005 [сверить число]).
SLEEP_RATES_HZ = {"vlpo": 7.0, "lc": 1.0, "raphe": 1.0, "orexin": 0.1, "nbm": 0.5}


# Местный контур ядра: (доля местных тормозных, (входов E → I, ВПСП мВ,
# входов I → E, ТПСП мВ, входов I → I, ТПСП мВ, частота тормозных Гц[,
# входов E → E, ВПСП мВ — местное возбуждение главных, если есть])). Чего нет в таблице — у
# ядра местных тормозных нет (0): GPe, GPi/SNr, STN, стриатум (его быстрые
# тормозные — своя зона fsi), ретикулярное, VLPO, SCN, центральная
# миндалина, Пуркинье, ядра мозжечка, олива, LC, шов, Мейнерт, орексин, DMH
# — главные клетки или сами тормозные (знак выхода — в путях), или
# местного торможения в данных нет [сверить шов и LC — там есть ГАМК-клетки].
NUCLEI = {
    # Реле таламуса: местные тормозные ~25% клеток у приматов (Arcelli et
    # al. 1997), ТПСП на реле ~1–2 мВ (Cox, Zhou & Sherman 1998 [сверить]).
    **{name: (0.25, (20, 1.0, 20, -1.5, 10, -1.0, 10.0)) for name in ("lgn", "mgn", "md", "thalamus", "vl_cb")},
    # VTA: ~35% ГАМК-клеток (Nair-Roberts et al. 2008), тормозят дофаминовые
    # [величины сверить].
    "vta": (0.35, (10, 0.5, 20, -1.0, 10, -1.0, 15.0)),
    # Базолатеральная миндалина: ~20% тормозных (McDonald 1985), корзинчатые
    # → главные ~1 мВ (Woodruff & Sah 2007 [сверить]).
    "amygdala": (0.20, (30, 1.0, 30, -1.0, 10, -1.0, 10.0)),
    # Гиппокамп: тормозных ~10% (Freund & Buzsáki 1996); пирамидная →
    # тормозная — крупные ВПСП (Gulyás et al. 1993), корзинчатая →
    # пирамидная ~1.5 мВ (Miles et al. 1996), у пирамидной клетки сотни
    # тормозных связей, ~1700 тормозных синапсов (Megías et al. 2001) —
    # 200 связей; PV-корзинчатая получает до ~16 тыс. возбуждающих синапсов,
    # в основном от местных пирамидных (Gulyás et al. 1999) — ~2000 связей:
    # торможение сразу следует за возбуждением (с 50 входами рекуррентная
    # петля CA3 уходила в «горящее» состояние). Зубчатая: тормозных ~2%
    # гранулярных [сверить], мшистые волокна бьют в основном по тормозным
    # (Acsády et al. 1998) — разреженность кода от этого, а не от «целевой
    # активности».
    # CA3 — сеть Kopsick et al. 2024 с типами клеток (CA3_CIRCUIT), местный
    # контур — внутри неё.
    "ca1": (0.10, (2000, 1.0, 200, -1.5, 20, -1.0, 15.0)),
    # Слой II EC: звёздчатые связаны друг с другом только через тормозные (Couey et al. 2013,
    # https://doi.org/10.1038/nn.3310, крыса, >600 пар), сеть Solanka, van Rossum & Nolan 2015 (github.com/MattNolanLab/
    # ei-attractor) — сильное обратное торможение, равномерная плотность I → E 0.1. Входов E → I и I → E 150 (было 30;
    # число по функции, CHAT_PLAN шаг 5 (в), циклы 14, 19: код слова в EC ×1.53 → ×1.61) [подбор в диапазоне].
    # PSP — Couey et al. 2013 (https://doi.org/10.1038/nn.3310, крыса, взрослые > P21): звёздчатая → FS 1.67 мВ, FS →
    # звёздчатая −0.54 мВ; входов E ↔ I — листом по месту (cfg.nucleus_sheet: p Couey в профиле σ 125 мкм, Huang et al.
    # 2024), k здесь — только без листа (CHAT_PLAN шаг 5 (в), циклы 32–33).
    "entorhinal": (0.20, (150, 1.67, 150, -0.54, 10, -1.0, 15.0)),
    # Слой V: сильное возбуждение, слабое торможение — обратно слою II
    # (Jones & Woodhall 2005, обзор, https://pmc.ncbi.nlm.nih.gov/articles/PMC1665486);
    # числа контура — как у поверхностной: гипотеза. У человека в передней EC
    # тормозных (GAD1) ~10% всех нейронов, PV — больше в средних и глубоких
    # слоях (https://pmc.ncbi.nlm.nih.gov/articles/PMC13674983) — по слою V
    # отдельно доли нет; проверить 10–20% [сверить].
    **{name: (0.20, (30, 1.0, 30, -1.5, 10, -1.0, 15.0)) for name in ("entorhinal_va", "entorhinal_vb")},
    # Зубчатая — сеть с типами клеток (DG_CIRCUIT), местный контур — внутри неё.
    # Двухолмие, промежуточный слой: местные ГАМК-клетки ~30% (Mize 1992
    # [сверить]).
    "colliculus": (0.30, (20, 1.0, 20, -1.0, 10, -1.0, 10.0)),
    # Клетки Гольджи держат гранулярный код редким (Eccles 1967; Brickley et
    # al. 1996 — тоническое торможение): их ~1 на 400 гранулярных, но
    # каждая — на сотнях клеток [сверить]; ~4 входа на гранулярную.
    "granule": (0.01, (50, 0.5, 4, -2.0, 0, 0.0, 8.0)),
    # Вентральное кохлеарное ядро: тормозные (глицин) — L-звёздчатые (местные,
    # узкополосные, их большинство) и D-звёздчатые (широкополосные, ~10%;
    # Ngodup et al. 2020; доля — cfg.cn_d_stellate), и вход клубочковых клеток
    # DCN; доля тормозных среди всех клеток VCN ~10–15% [сверить: знаменателя
    # в данных нет]. Сумма: 10 входов × −1 мВ ≈ суммарный ТПСП мультиполярных
    # при оптической активации всех глициновых −7.6 ± 3.1 мВ (Xie & Manis
    # 2014). Выход D-звёздчатых тоже местный по полосе — долг (у них он
    # широкий).
    "cn": (0.15, (10, 1.0, 10, -1.0, 5, -1.0, 20.0)),
    # Нижнее двухолмие: ГАМК-клеток ~25% (Oliver et al. 1994; Merchán et
    # al. 2005), местные связи [величины сверить]. Местное возбуждение
    # главных есть, но слабее местного торможения: карты входов вдоль
    # изочастотной оси, E:I суммарного заряда 0.38 (P13–15) → ~0.1 (P19–22,
    # 3.9 / 37.8 пКл; Sturm, Nguyen & Kandler 2014, мышь): 4 × 0.5 мВ против
    # 20 × −1 мВ торможения [сверить число и ВПСП].
    "ic": (0.25, (20, 1.0, 20, -1.0, 10, -1.0, 10.0, 4, 0.5)),
}


# Сети CA3 и зубчатой (brain/circuit.py) — файлы в data/.
CA3_CIRCUIT = "hippocampus/ca3_kopsick.json"
DG_CIRCUIT = "hippocampus/dg_chavlis.json"
# CA3 Ecker et al. 2022 — спонтанный повтор выученного (brain/ecker_zone.py; cfg.ca3_ecker): 8000 PC, 150 BC.
CA3_ECKER_CIRCUIT = "hippocampus/ca3_ecker.json"
# Память последовательностей слов Bouhadjar et al. 2022 (brain/seq_zone.py; cfg.seq_memory): 32 × (150 E + 1 I).
SEQ_CIRCUIT = "memory/seq_bouhadjar.json"
# Кора слов e-prop Bellec et al. 2020 (brain/eprop_zone.py; cfg.eprop_cortex): 200 ALIF, предсказывает следующее слово.
EPROP_CIRCUIT = "cortex/eprop_bellec.json"
# Периринальная кора Samarth 2017 (brain/prc_samarth.py; cfg.prc_zone).
PRC_CIRCUIT = "cortex/prc_samarth.json"
# Рабочее пространство коры Joglekar et al. 2018 (brain/joglekar_zone.py; cfg.joglekar_workspace): 29 зон × 2000 LIF.
WORKSPACE_CIRCUIT = "cortex/joglekar_workspace.json"
# Рабочее пространство Klatzmann et al. 2025 (brain/klatzmann_zone.py; cfg.klatzmann_workspace): 40 зон частотами.
GNW_CIRCUIT = "cortex/klatzmann_gnw.json"
# Память пар — упрощение (brain/lkd_memory.py; cfg.pair_memory).
PAIR_MEMORY_CIRCUIT = "memory/lkd2014.json"
# Префронтальная петля BG (brain/bg_pfc.py): SNr авторов и прочих клеток сети (Lindahl 2016, сеть 10 000).
BG_PFC_CIRCUIT = "basal_ganglia/bg_pfc.json"
BG_PFC_CELLS = (94, 9906)


def _circuit_inhibitory(name: str) -> float:
    """Доля тормозных клеток сети авторов (у ядра — местные тормозные)."""

    from brain import circuit

    return circuit.inhibitory_share(circuit.load(name))


def _nucleus(name, title, share=0.0, **kw) -> AreaSpec:
    """Ядро: главные клетки E и местный контур по данным (NUCLEI), без обучаемых связей внутри."""

    fraction, local = NUCLEI.get(name, (0.0, ()))
    return AreaSpec(name, title, share, local_inhibitory=fraction, local_psp=local, **kw)


# Доли колонок и ядер (AreaSpec.share) — из прежней схемы [сверить]: у
# колонок они действуют только сверх min_column_neurons (в small все колонки
# по 20 тыс.); у ядер с cells число клеток — по данным.
def areas(cfg) -> list[AreaSpec]:
    return [
        # ---- кора (колонки по слоям; BrainConfig.layered_areas) ----
        AreaSpec("auditory", "слуховая кора (A1)", 0.10),
        # Связь E → E слоя 2/3 смысловой коры учится [сверить: у остальных
        # колонок она не учится, правило — дофамин, а у путей коры — STDP
        # сразу; из прежней схемы].
        AreaSpec("association", "ассоциативная височная кора (смысл слов)", 0.66, ee_plastic=True,
                 inhibition_adapts=True),
        AreaSpec("prefrontal", "префронтальная кора", 0.10),
        AreaSpec("motor", "речевая моторная кора / зона Брока", 0.05),
        AreaSpec("goal", "префронтальная кора: цель", 0.04, inhibition_adapts=True),
        AreaSpec("limbic", "поясная и островковая кора (чувства)", 0.04),
        # ---- ядра ----
        _nucleus("vta", "дофаминовое ядро (VTA)", 0.005),
        _nucleus("amygdala", "базолатеральная миндалина", 0.01),
        AreaSpec("category", "височный полюс", 0.02),
        # Привыкание голубого пятна — α2-ауторецептор (химия, RECEPTORS), не
        # адаптация клеток.
        _nucleus("lc", "голубое пятно (норадреналин)", 0.005, adapt_b=0.0),
        # Переключатель сна (Saper 2001): VLPO (сон) и ядра бодрствования
        # тормозят друг друга.
        _nucleus("vlpo", "VLPO гипоталамуса (сон)", 0.003),
        _nucleus("scn", "супрахиазматическое ядро (суточные часы)", 0.003),
        # Шипиковые клетки стриатума — без адаптации [сверить: у MSN есть
        # медленные K-токи (Kv1, Kir), их сила здесь не выведена].
        _nucleus("striatum_d1", "стриатум D1 («иди»)", 0.005, adapt_b=0.0),
        _nucleus("striatum_d2", "стриатум D2 («стой»)", 0.005, adapt_b=0.0),
        _nucleus("gpe", "бледный шар, наружный (GPe)", 0.003),
        _nucleus("gpi", "бледный шар, внутренний (GPi)", 0.003),
        _nucleus("thalamus", "таламус VA/VLa (вход GPi) → премоторная кора", 0.005),
        # ---- гиппокамп (клеток — HIPPOCAMPUS_CELLS) ----
        # Периринальная кора (поле 36) — сеть Samarth et al. 2017 целиком (КРЫСА, https://doi.org/10.1007/s00429-016-1210-4;
        # код авторов github.com/cyneuro/Amygdala; brain/prc_samarth.py): 400 RS с дендритами, Ca-пластичность
        # NMDA/mGluR, 60 PV, 60 SOM, вход — 201 клетка L2/3 ассоциативной коры. Сверена со своим кодом в NEURON
        # (те же клетки, ±0.05 мс). Только при cfg.prc_zone.
        *([AreaSpec("perirhinal", "периринальная кора (поле 36)", cells=400, circuit=PRC_CIRCUIT,
                    local_inhibitory=_circuit_inhibitory(PRC_CIRCUIT))] if cfg.prc_zone else []),
        # Память пар — УПРОЩЕНИЕ вместо гиппокампа (ISSUES 61): сеть ансамблей Litwin-Kumar & Doiron 2014
        # (https://doi.org/10.1038/ncomms6319), стык — плитки слов ассоциативной коры (brain/lkd_memory.py). Только при
        # cfg.pair_memory и порте слов.
        *([AreaSpec("pair_memory", "память пар (упрощение: ансамбли Litwin-Kumar & Doiron 2014)", cells=4000,
                    circuit=PAIR_MEMORY_CIRCUIT, local_inhibitory=_circuit_inhibitory(PAIR_MEMORY_CIRCUIT))]
          if cfg.pair_memory and "words" in cfg.organs else []),
        _nucleus("entorhinal", "энторинальная кора (вход гиппокампа)", cells=HIPPOCAMPUS_CELLS["entorhinal"]),
        # Зубчатая — сеть Chavlis, Petrantonakis & Poirazi 2017 целиком (КРЫСА,
        # https://doi.org/10.1002/hipo.22675; ModelDB 206372; brain/dg_chavlis.py):
        # 2000 гранулярных с дендритами и NMDA, 100 корзинчатых (кластеры —
        # конкурентное торможение, механизм редкой активности), 80 мшистых, 40
        # HIPP, шум авторов; вход — 400 клеток EC мозга на синапсы авторов.
        # Сверена с их кодом (Brian 1): 4.65% активных гранулярных против
        # 4.55%. Прежняя сборная сеть (Dyhrfjeld-Johnsen 2007 + Hippocampome)
        # молчала или стреляла залпами — гранулярные были клонами с общим
        # входом (CHAT_PLAN шаг 3, циклы 6–35).
        AreaSpec("dentate", "зубчатая извилина", cells=HIPPOCAMPUS_CELLS["dentate"], circuit=DG_CIRCUIT,
                 local_inhibitory=_circuit_inhibitory(DG_CIRCUIT)),
        # CA3 — сеть Kopsick et al. 2024 (МЫШЬ, Hippocampome.org; код авторов,
        # https://doi.org/10.1007/s10827-024-00881-3): 8 типов клеток, 51
        # связь, клетки Izhikevich, проводимости и STP по связи, фон по типу
        # (brain/circuit.py, docs/transfer/CA3_TRANSFER.md). Прежний CA3 «E + 10% I»
        # был двустабилен (молчал или горел 17 Гц, CHAT_PLAN шаг 3); без
        # специфичности типов сеть CA3 неустойчива (Kopsick et al. 2023).
        # Пирамидных — HIPPOCAMPUS_CELLS, тормозных — по долям авторов.
        # Коллатерали PC → PC — внутри сети, STDP авторов (setESTDP, симметричное,
        # вес раз в 1000 мс; учится при пластичности мозга) [долг: окно у
        # человека — Testa-Silva et al. 2010, https://doi.org/10.3389/fnsyn.2010.00012].
        # cfg.ca3_ecker: CA3 Ecker et al. 2022 (8000 PC, 150 BC; острые волны и повтор выученного) вместо Kopsick.
        (AreaSpec("ca3", "CA3 гиппокампа (Ecker 2022)", cells=8000, circuit=CA3_ECKER_CIRCUIT,
                  local_inhibitory=_circuit_inhibitory(CA3_ECKER_CIRCUIT)) if getattr(cfg, "ca3_ecker", False) else
         AreaSpec("ca3", "CA3 гиппокампа", cells=HIPPOCAMPUS_CELLS["ca3"], circuit=CA3_CIRCUIT,
                  local_inhibitory=_circuit_inhibitory(CA3_CIRCUIT))),
        # cfg.seq_memory: память последовательностей слов Bouhadjar et al. 2022 (brain/seq_zone.py) — порядок слов.
        *([AreaSpec("seq", "память последовательностей слов (Bouhadjar 2022)", cells=4800, circuit=SEQ_CIRCUIT,
                    local_inhibitory=_circuit_inhibitory(SEQ_CIRCUIT))] if getattr(cfg, "seq_memory", False) else []),
        # cfg.eprop_cortex: кора слов e-prop (Bellec 2020, brain/eprop_zone.py) — ожидание следующего слова.
        *([AreaSpec("eprop", "кора слов e-prop (Bellec 2020)", cells=200, circuit=EPROP_CIRCUIT,
                    local_inhibitory=0.0)] if getattr(cfg, "eprop_cortex", False) else []),
        # cfg.joglekar_workspace: рабочее пространство коры (Joglekar 2018, 29 зон макаки) — воспламенение.
        *([AreaSpec("workspace", "рабочее пространство коры (Joglekar 2018, 29 зон)", cells=46400,
                    circuit=WORKSPACE_CIRCUIT, local_inhibitory=_circuit_inhibitory(WORKSPACE_CIRCUIT))]
          if getattr(cfg, "joglekar_workspace", False) else []),
        # cfg.klatzmann_workspace: рабочее пространство коры (Klatzmann 2025, 40 зон) — зажигание и гашение бдительностью.
        *([AreaSpec("gnw", "рабочее пространство коры (Klatzmann 2025, 40 зон)", cells=4000, circuit=GNW_CIRCUIT,
                    local_inhibitory=_circuit_inhibitory(GNW_CIRCUIT))] if getattr(cfg, "klatzmann_workspace", False) else []),
        _nucleus("ca1", "CA1 гиппокампа", cells=HIPPOCAMPUS_CELLS["ca1"]),
        # ---- зрение и рука (колонки) ----
        # V1 — простые клетки L4 (вход сетчатки) и сложные L2/3 (Hubel &
        # Wiesel 1962).
        AreaSpec("visual", "первичная зрительная кора V1", 0.24),
        # Детекторы букв (V4 / LO): признаки не врождённые — их выучивает
        # чтение (Dehaene et al. 2010). Окно STDP 20 мс — как в зрительной коре
        # in vivo (Meliza & Dan 2006).
        AreaSpec("letters", "V4 / LO: детекторы букв", 0.1, stdp_tau_plus=20.0, stdp_ltp_rise=0.0,
                 stdp_tau_minus=20.0),
        AreaSpec("hand", "моторная кора руки", 0.045),
        # Гранулярный слой мозжечка: клеток во много раз больше, чем входов,
        # у каждой ~4 мшистых волокна (Eccles 1967), стреляет, когда активны
        # 2+ входа (Chadderton et al. 2004).
        _nucleus("granule", "мозжечок: гранулярные клетки", 0.2),
        # ---- таламус ----
        # Реле органов чувств: клеток — сколько рецепторов (один к одному).
        _nucleus("lgn", "латеральное коленчатое тело (реле зрения)", cells=2 * cfg.retina_rows * cfg.retina_cols),
        # Слуховой ствол: волокно нерва → кохлеарное ядро → нижнее двухолмие
        # → MGN; клеток — как волокон, место клетки — полоса улитки.
        _nucleus("cn", "кохлеарное ядро (T-звёздчатые)", cells=cfg.sensory_size),
        _nucleus("ic", "нижнее двухолмие", cells=cfg.sensory_size),
        # Вентральное ядро латеральной петли: почти все клетки тормозные
        # (глицин, ГАМК — Saint Marie et al. 1997, кошка), тонотопия (Merchán &
        # Berbel 1996); вход — CN, выход — торможение IC (главный внешний
        # тормозной вход IC вместе с DNLL). Популяция E здесь — сами
        # проекционные тормозные клетки (знак — в пути). DNLL — бинауральный
        # (вход — верхняя олива), с одним ухом не строится.
        _nucleus("vnll", "вентральное ядро латеральной петли (торможение IC)", cells=cfg.sensory_size),
        _nucleus("mgn", "медиальное коленчатое тело (реле слуха)", cells=cfg.sensory_size),
        _nucleus("md", "медиодорсальное ядро таламуса (реле ПФК)", 0.003),
        # Моторный таламус — две части с разным входом (Uno et al. 1978;
        # Percheron et al. 1996; Sakai et al. 1996, примат): VA/VLa — вход
        # GPi, выход в премоторную кору (зона «thalamus»); VLp — вход ядер
        # мозжечка, выход в первичную моторную. Доля VLp [сверить].
        _nucleus("vl_cb", "таламус VLp (вход мозжечка) → моторная кора", 0.0025),
        # Ретикулярное ядро — только тормозные (ГАМК), тормозят реле. Оно
        # разделено на секторы по модальностям: зрительный сектор связан с
        # LGN и V1, слуховой — с MGN и слуховой корой и т. д. (Guillery &
        # Harting 2003; Pinault 2004).
        _nucleus("trn", "ретикулярное ядро: зрительный сектор", 0.00075),
        _nucleus("trn_mgn", "ретикулярное ядро: слуховой сектор", 0.00075),
        _nucleus("trn_md", "ретикулярное ядро: сектор MD (ПФК)", 0.00075),
        _nucleus("trn_motor", "ретикулярное ядро: моторный сектор", 0.00075),
        # ---- базальные ганглии ----
        # Быстрые тормозные стриатума — 1–2% клеток (Tepper et al. 2010).
        _nucleus("fsi", "стриатум: быстрые тормозные (PV)", 0.001),
        # STN — пейсмейкер ~10 Гц в срезе (Bevan & Wilson 1999).
        _nucleus("stn", "субталамическое ядро", 0.002, autonomous_hz=10.0),
        # ---- модуляторы ----
        # Шов — серотонин, пейсмейкер ~1–2 Гц (Vandermaelen & Aghajanian 1983).
        _nucleus("raphe", "дорсальное ядро шва (серотонин)", 0.002, autonomous_hz=1.5),
        _nucleus("nbm", "базальное ядро Мейнерта (ацетилхолин)", 0.002),
        # Орексин — латеральный гипоталамус, держит бодрствование (сам по
        # себе стреляет — Eggermann et al. 2003).
        _nucleus("orexin", "латеральный гипоталамус (орексин)", 0.002, autonomous_hz=3.0),
        # ---- миндалина, награда, часы ----
        # Центральное ядро — тормозные клетки, выход миндалины.
        _nucleus("cea", "центральное ядро миндалины (выход)", 0.002),
        # Латеральная уздечка — «хуже ожидаемого» (Matsumoto & Hikosaka 2007).
        _nucleus("lhb", "латеральная уздечка (хуже ожидаемого)", 0.002),
        # Дорсомедиальный гипоталамус — выход суточных часов к узлу сна
        # (Chou et al. 2003; Aston-Jones et al. 2001).
        _nucleus("dmh", "дорсомедиальный гипоталамус (часы → бодрствование)", 0.002),
        # Верхнее двухолмие, промежуточный слой: карта целей саккады — клетка
        # стоит в своём месте поля зрения, её залп ведёт взгляд туда (Robinson
        # 1972; амплитуда — средний вектор выстреливших, Lee, Rohrer & Sparks
        # 1988). Клеток — по 4 на столбец сетчатки.
        _nucleus("colliculus", "верхнее двухолмие (куда посмотреть)", cells=4 * cfg.retina_cols),
        # Дорсальная премоторная кора, «зона Экснера» (BA 6, основание
        # средней лобной извилины): буква → движение руки при письме —
        # её поражение даёт аграфию при сохранном чтении (Exner 1881;
        # Roux et al. 2009 — стимуляция у человека; Planton et al. 2013 —
        # метаанализ письма). Агранулярная колонка (как BA 6).
        AreaSpec("premotor", "премоторная кора, зона Экснера (буква → движение руки)", 0.045, ee_plastic=True,
                 inhibition_adapts=True),
        # ---- мозжечок ----
        # Пуркинье — пейсмейкеры ~40–50 Гц в срезе (Raman & Bean 1999);
        # ядра мозжечка ~10–20 (Raman et al. 2000); олива ~1 Гц.
        _nucleus("purkinje", "мозжечок: клетки Пуркинье", 0.01, autonomous_hz=45.0),
        _nucleus("dcn", "ядра мозжечка", 0.003, autonomous_hz=15.0),
        _nucleus("io", "нижняя олива (лазающие волокна)", 0.002, autonomous_hz=1.0),
        # ---- выход гиппокампа (в конце списка: номера прежних клеток те же) ----
        # Слой V энторинальной — два звена: Vb принимает обратный сигнал CA1 и
        # субикулума и передаёт его в Va и в поверхностные II/III; Va — главный
        # выход EC в кору и подкорку (Ohara et al. 2018,
        # https://pubmed.ncbi.nlm.nih.gov/29972772; обзор — Witter et al. 2017,
        # https://doi.org/10.3389/fnsys.2017.00046). Субикулума нет — CA1 прямо в Vb.
        _nucleus("entorhinal_vb", "энторинальная кора, слой Vb (вход из CA1)",
                 cells=HIPPOCAMPUS_CELLS["entorhinal_vb"]),
        _nucleus("entorhinal_va", "энторинальная кора, слой Va (выход в кору)",
                 cells=HIPPOCAMPUS_CELLS["entorhinal_va"]),
        # ---- префронтальная петля базальных ганглиев (brain/bg_pfc.py) ----
        # Сеть Lindahl & Hellgren Kotaleski 2016 целиком (10 000 клеток авторов, 8 типов): выход —
        # SNr (главные клетки зоны), прочие типы — места тормозных. Вход — клетки L2/3 и L5 ПФК и
        # смысловой коры (внутри сети); выход в MD — этап «б». Зона последней — клетки прочих
        # зон не сдвигаются.
        AreaSpec("bg_pfc", "базальные ганглии префронтальной петли (Lindahl 2016)", cells=BG_PFC_CELLS[0],
                 circuit=BG_PFC_CIRCUIT, local_inhibitory=BG_PFC_CELLS[1] / sum(BG_PFC_CELLS)),
    ]


def _path(src, dst, k, psp, direction="", **kw) -> PathwaySpec:
    """Путь с весом из PSP (мВ; знак — знак синапса), без отдельного торможения."""

    return PathwaySpec(src, dst, k=k, psp_mv=psp, direction=direction, **kw)


def _mid_thalamic(src: str, dst: str) -> list[PathwaySpec]:
    """
    MD → гранулярная префронтальная кора (dlPFC, поля 9/46): метка от MD —
    в глубоком слое III и в слое IV, у макаки (Giguère & Goldman-Rakic 1988,
    https://doi.org/10.1002/cne.902770202 [сверить DOI]; ещё слой I — у нас
    его нет); таламические окончания на PV — только в средней зоне, слои 3–4
    (Melchitzky, Sesack & Lewis 1999, https://doi.org/10.1002/(SICI)1096-9861(19990524)408:1<11::AID-CNE2>3.0.CO;2-T
    [сверить DOI]); у мыши MD сильнее всего возбуждает пирамидные L2/3 и PV
    L3 (Delevich et al. 2015, https://doi.org/10.1523/JNEUROSCI.4565-14.2015;
    Collins et al. 2018, https://doi.org/10.1016/j.neuron.2018.03.024).
    L3 — тела L2/3 E и PV L2/3 (отдельного L3 в колонке нет), L4 — E и PV,
    как у сенсорного реле. Доля L3 : L4 не мерена — поровну [сверить]; число
    входов и ВПСП — доза сенсорного таламуса (engine._thalamic_path; для
    MD → dlPFC не найдены), делится на оба слоя. Было — только L4: общий
    вход MD гнал L4, поле L4 → L2/3 раздавало его колонке (CHAT_PLAN циклы
    28–29).
    """

    return [
        _path(src, dst, 20, 0.6, "thalamic"),
        _path(src, dst, 20, 0.6, "thalamic_l3pv", name=f"{src} -> {dst} (L3)"),
    ]


def _motor_thalamic(src: str, dst: str, word_map: bool = False) -> list[PathwaySpec]:
    """
    Моторный таламус → агранулярная и дисгранулярная моторная кора: не в
    L4, как у сенсорного реле, а в L1 (верхушечные дендриты L2/3 — ветки
    дендрита) и L3 (тела L2/3); в L5 — меньше (макака: терминали VA/VL
    сильнее всего в L1, затем L3 и L5 — McFarland & Haber 2002,
    https://doi.org/10.1523/JNEUROSCI.22-18-08117.2002; поверхностные и
    глубокие проекции по ядрам — Nakano et al. 1992,
    https://doi.org/10.1016/0168-0102(92)90093-R). Доля L1 : L3 не мерена —
    поровну [сверить]; L5 — без входа (доли нет). Число входов и сила —
    engine._thalamic_path: одна таламическая доза клетки на все сходящиеся
    ядра.
    """

    return [
        _path(src, dst, 20, 0.6, "thalamic_l1", name=f"{src} -> {dst} (L1)", word_map=word_map),
        _path(src, dst, 20, 0.6, "thalamic_l3", name=f"{src} -> {dst} (L3)", word_map=word_map),
    ]


def pathways(cfg) -> list[PathwaySpec]:
    out = [
        # GPi → таламус VA/VL: крупные окончания с многими синапсами (Bodor et
        # al. 2008 — 8.5 синапса на окончание у SNr → таламус; у GPi не
        # мерено); моносинаптический IPSP 1.6 мс (Uno, Ozawa & Yoshida 1978,
        # кошка); только ГАМК-А, депрессирует на 10 и 40 Гц, вход GPi — у 32
        # из 42 клеток VA/VL (Koster & Sherman 2024, мышь; PPR и амплитуды не
        # приведены). Сходимость, амплитуда, коэффициент депрессии не найдены
        # [сверить: 30 по −2 мВ] — при 60 Гц GPi ~70 мВ торможения, подбор
        # держит VA/VL фоном ~+55 мВ.
        _path("gpi", "thalamus", 30, -2.0),
        # SNr префронтальной петли (зона bg_pfc) → MD — ворота рабочей памяти (CHAT_PLAN шаг 4, этап «б»).
        # Анатомия: у макаки SNr моносинаптически (<5 мс) тормозит почти все реле ростролатерального MD,
        # идущие в ПФК (Tanibuchi, Kitano & Jinnai 2009, https://doi.org/10.1152/jn.91287.2008, электрофизиология).
        # Числа — модель таламокортикальной клетки VM мыши по данным (Cavarretta & Jaeger 2023,
        # https://doi.org/10.1523/ENEURO.0237-23.2023, код github.com/FrancescoCavarretta/BGMT, sim.py):
        # 25 терминалей SNr на клетку (ЭМ + морфология; Bodor et al. 2008) по 4.8 нС (IPSC 47 пА,
        # Edgerton & Jaeger 2014), RTN — 400 по 0.7 нС; кинетика у обоих одна (ГАМК-А, τ 14 мс, −81 мВ).
        # Для MD приматов сходимость и амплитуда не найдены — берём VM мыши [сверить]. Сила — [своё:
        # перевод единиц], как TRN → TRN: отношение суммарных проводимостей SNr : RTN = 120 : 280 нС
        # к нашему TRN → MD (20 × 1.5 мВ = 30 мВ) — 12.9 мВ на 25 входов, по −0.51 мВ. Депрессии нет
        # (у авторов модели тоже; в срезах путь депрессирует — Edgerton & Jaeger 2014) [долг].
        *([_path("bg_pfc", "md", 25, -0.51)] if cfg.bg_pfc_to_md else []),
        # Речевой выход (cfg.speech_out, упрощение): SNr канала слова → своя группа VA/VLa. Числа — как SNr → MD
        # выше (Cavarretta & Jaeger 2023, VM мыши: 25 терминалей SNr по IPSC 47 пА) [сверить для VA/VLa].
        *([_path("bg_pfc", "thalamus", *getattr(cfg, "speech_snr", (25, -0.51)), word_map=True)]
          if getattr(cfg, "speech_out", False) else []),
        # Моторный таламус → речевая моторная кора — в L1 и L3 (_motor_thalamic); при речевом выходе — по словам.
        *_motor_thalamic("thalamus", "motor", word_map=getattr(cfg, "speech_out", False)),
        # Копия речи через PV коры (cfg.efference_pv, выключено — на малом листе не глушит): моторная плитка слова →
        # PV L4 плитки того же слова.
        *([_path("motor", "association", *getattr(cfg, "efference_syn", (50, 0.5)), "efference", word_map=True)]
          if getattr(cfg, "efference_pv", False) else []),
        # Смысл → базолатеральная миндалина — путь коры (0.15 мВ), учится
        # дофамином.
        _path("association", "amygdala", 50, 0.15, plastic=True),
        # V1 → буквы: обучаемый путь по данным (входов и PSP — как у всех
        # путей коры, engine._cortical_path), с картой поля (окно 12 px — поле
        # V4 в 2–3 раза шире поля V1, Dehaene et al. 2005).
        PathwaySpec("visual", "letters", k=100, plastic=True, modulator="hebbian", retinotopic=12.0,
                    direction="ff", learned=True),
        # Мшистые волокна из V1 (через мост) → гранулярные клетки: 2 из
        # зрительной коры, по одному из премоторной и моторной руки
        # (cortex_chain). Синапс мшистого волокна на гранулярной клетке —
        # крупный: клетке нужны 2–3 совпавших входа из ~4 (Chadderton,
        # Margrie & Häusser 2004) — ~7 мВ [сверить]; окно 6 px — местное
        # сочетание.
        _path("visual", "granule", 2, 7.0, retinotopic=6.0),
    ]
    # ---- таламус (Sherman & Guillery 2006) ----
    # L6 → реле: много слабых облегчающихся входов (модуляторы; ~30–50%
    # синапсов клетки реле — Van Horn, Erişir & Sherman 2000); L6 → TRN —
    # в 2–3 раза сильнее (Golshani, Liu & Jones 2001). Реле → TRN —
    # коллатерали; TRN → реле — ГАМК: IPSP от одного нейрона PGN (зрительный
    # сектор TRN) 0.5–1.9 мВ, полуширина 10–50 мс (хорёк, срез, парные записи
    # — Kim & McCormick 1998, https://doi.org/10.1523/JNEUROSCI.18-22-09500.1998).
    # Входов TRN на клетку реле не мерено: F-терминали (местные ГАМК —
    # интернейроны и TRN вместе) — 30.9% синапсов клетки реле (кошка, ЭМ —
    # Van Horn, Erişir & Sherman 2000, https://doi.org/10.1002/(SICI)1096-9861(20000124)416:4<509::AID-CNE7>3.0.CO;2-H)
    # [20 — сверить]. Петля зрительного сектора — по карте поля: аксон TRN
    # ветвится местно, с ограниченным расхождением (крыса — Pinault &
    # Deschênes 1998, https://doi.org/10.1002/(SICI)1096-9861(19980209)391:2<180::AID-CNE3>3.0.CO;2-Z;
    # кошка — Uhlrich et al. 1991, https://doi.org/10.1152/jn.1991.65.6.1528).
    # Прочие секторы (MGN, MD, моторный таламус) — по карте ядра в обе стороны
    # (PathwaySpec.topographic): аксон клетки TRN ветвится компактно —
    # плотное ядро 5–63 × 10⁶ мкм³, ~4000 бутонов, в одном ядре (крыса —
    # Pinault & Deschênes 1998, выше) — при объёме ядра порядка 1 мм³
    # [оценка, сверить] это 0.5–6% ядра. В модели сектор TRN мал (у MD 208
    # клеток при 20 входах на клетку), самое местное без повторов — круг из
    # 20 клеток (topographic 1, ~10% сектора). Случайная проводка давала общий
    # тормозной удар всем клеткам MD и ритм петли ~20 Гц (корреляция пар MD
    # 0.12 в окнах 5 мс); местная в обе стороны — 0.005–0.024 при тех же
    # частотах, у MD бодрствующих мышей 0.004–0.010 (IBL, tools/md_sync_data.py;
    # CHAT_PLAN шаг 3, цикл 24). Местная только в одну сторону ритм не снимает.
    relays = [("visual", "lgn"), ("auditory", "mgn"), ("prefrontal", "md"), ("goal", "md"), ("motor", "thalamus"), ("motor", "vl_cb")]
    sector = {"lgn": "trn", "mgn": "trn_mgn", "md": "trn_md", "thalamus": "trn_motor", "vl_cb": "trn_motor"}

    for cortex, relay in relays:
        out += [
            _path(cortex, relay, 50, 0.3, "ct"),
            _path(cortex, sector[relay], 50, 0.7, "ct"),
        ]

    for relay, trn in sector.items():
        mapped = relay if relay == "lgn" else ""
        local = 0.0 if mapped else 1.0
        out += [
            _path(relay, trn, 20, 1.5, mapped=mapped, topographic=local),
            _path(trn, relay, 20, -1.5, mapped=mapped, topographic=local),
        ]

    # Торможение внутри TRN (сектор MD): у клетки TRN 47 тормозных партнёров
    # TRN (сеть Iavarone et al. 2023, https://doi.org/10.1016/j.celrep.2023.112200,
    # VPL ↔ TRN мыши, в бодрствовании асинхронна; статистика её SONATA,
    # Zenodo https://doi.org/10.5281/zenodo.7562911: 0.88 нС × 1.5 синапса на
    # связь, ГАМК-А −80 мВ, спад 8 мс), местно. Сила — [своё: перевод единиц]:
    # заряд связи TRN → TRN у них ~0.49 заряда связи реле → TRN (2.8 нС × 1.5,
    # AMPA 1.7 мс, реверсия 0; клетка ~−60 мВ) — от нашего MD → TRN 1.5 мВ это
    # −0.74 мВ. Без связей внутри TRN петля MD ↔ TRN держала ритм ~20 Гц
    # (корр. пар MD 0.029, у мышей наяву 0.004–0.010), ПФК его усиливала и
    # раскачивала EC → DG → CA3; с ними — корр. MD 0.003, залпов CA3 нет на 3
    # зёрнах (CHAT_PLAN шаг 3, цикл 41). Депрессии у пути нет (у Iavarone U
    # 0.41, восстановление 0.38 с) [долг]; электрических синапсов TRN (~28
    # партнёров) нет — по данным они синхронизируют [долг]; другие секторы TRN
    # — без связей внутри [долг].
    # Тот же блок — во всех секторах TRN из cfg.trn_intra_sectors (общий
    # механизм ретикулярного ядра; цикл 42): у зрительного — по карте поля
    # LGN (mapped), у прочих — местно по кругу.
    for trn in dict.fromkeys(sector.values()):
        if trn in getattr(cfg, "trn_intra_sectors", ("trn_md",)):
            mapped = "lgn" if trn == "trn" else ""
            out.append(_path(trn, trn, 47, -0.74, mapped=mapped, topographic=0.0 if mapped else 1.0))

    # Реле ПФК: MD → ПФК — в L3 и L4 одной дозой (_mid_thalamic); MD → цель —
    # в L4, как вход таламуса (слой не сверен).
    out += [
        *_mid_thalamic("md", "prefrontal"),
        _path("md", "goal", 20, 0.6, "thalamic"),
    ]
    # ---- базальные ганглии (Gerfen & Surmeier 2011; Lindahl & Hellgren
    # Kotaleski 2016 — сводка числа входов и PSP [сверить по таблице]) ----
    # Кора (L5) → FSI — сильно (Mallet et al. 2005), FSI → MSN — крупные IPSP
    # (Koós & Tepper 1999); кора → STN — «гиперпрямой» путь (Nambu et al.
    # 2002); STN → GPe, GPi; GPe → STN, GPi, FSI (Mallet et al. 2012).
    for cortex in ("prefrontal", "motor"):
        out += [
            _path(cortex, "fsi", 50, 1.0),
            _path(cortex, "stn", 50, 0.5),
        ]
    # Входов и PSP — по измерениям, собранным в модели Lindahl & Hellgren
    # Kotaleski 2016 (eNeuro; параметры — github mickelindahl/bgmodel);
    # проводимости пересчитаны в PSP на пассивной мембране получателя
    # (ёмкость, утечка, реверсия ГАМК — оттуда же): D1 → GPi/SNr ~500
    # входов по 2.2 мВ (Connelly et al. 2010), D2 → GPe ~500 по 2.2 (Sims et
    # al. 2008), STN → GPe 30 по 3.5 (Hanson & Jaeger 2002), GPe → GPe 25 по
    # 1.2 (Sims 2008), GPe → GPi/SNr 32 крупных перисоматических (Connelly
    # 2010), STN → GPi/SNr 30 (Shen & Johnson 2006). У этих двух — сильная
    # кратковременная депрессия (Tsodyks: U 0.2 / 0.35, восстановление ~1 /
    # 0.8 с): ~27 и ~15 мВ — первый спайк после тишины, а при частотах in
    # vivo (GPe 40, STN 15 Гц) синапс устаёт до ~12% и ~19% — 3.3 и 2.9 мВ.
    # Кратковременная депрессия — cfg.nucleus_stp, PSP — первого спайка.
    # GPe → STN в модели не измерено — 20 по 1 мВ
    # [сверить по Baufreton et al. 2009]; FSI → MSN — крупные IPSP (Koós &
    # Tepper 1999), ~10 входов (Lindahl: 11–16).
    out += [
        _path("fsi", "striatum_d1", 16, -1.5),
        _path("fsi", "striatum_d2", 11, -1.5),
        _path("striatum_d1", "gpi", 500, -2.2),
        _path("striatum_d2", "gpe", 500, -2.2),
        _path("stn", "gpe", 30, 3.5),
        _path("stn", "gpi", 30, 15.3),  # первый спайк: 2.9 / 0.19 (nucleus_stp)
        _path("gpe", "gpe", 25, -1.2, name="gpe: коллатерали"),
        _path("gpe", "gpi", 32, -27.5),  # первый спайк: 3.3 / 0.12 (nucleus_stp)
        _path("gpe", "stn", 20, -1.0),
        _path("gpe", "fsi", 10, -1.0),
    ]
    # Таламус VA/VL → рука (как моторная кора): «давай» из базальных ганглиев.
    out += _motor_thalamic("thalamus", "hand")
    # ---- модуляторы ----
    # Ядро Мейнерта: вход — ПФК и миндалина (Zaborszky et al. 1997);
    # орексин → LC, Мейнерт (Hagan et al. 1999; Eggermann et al. 2001); VLPO
    # тормозит орексин и шов (Sherin et al. 1998).
    out += [
        _path("prefrontal", "nbm", 30, 0.5),
        _path("cea", "nbm", 20, -0.5),
        _path("orexin", "lc", 20, 1.0),
        _path("orexin", "nbm", 20, 1.0),
        _path("vlpo", "orexin", 20, -1.0),
        _path("vlpo", "raphe", 20, -1.0),
        _path("prefrontal", "raphe", 20, 0.5),
    ]
    # ---- часы → узел сна (Saper, Scammell & Lu 2005) ----
    # SCN → (субпаравентрикулярная зона) → DMH; DMH → LC (Aston-Jones et
    # al. 2001), глутаматом → орексин, ГАМК → VLPO (Chou et al. 2003). PSP
    # [сверить]; прежний прямой SCN → LC (вес 3, подбирался) убран.
    out += [
        _path("scn", "dmh", 20, 1.0),
        _path("dmh", "lc", 20, 0.5),
        _path("dmh", "orexin", 20, 0.5),
        _path("dmh", "vlpo", 20, -1.0),
    ]
    # ---- награда ----
    # Уздечка → RMTg (ГАМК) → VTA — одним путём со знаком «−» (Jhou et al.
    # 2009); базальные ганглии → уздечка (через бледный шар, Hong &
    # Hikosaka 2008) — выход GPi. ПФК → VTA (Carr & Sesack 2000). PSP
    # [сверить].
    out += [
        _path("lhb", "vta", 20, -1.0),
        _path("gpi", "lhb", 20, 0.5),
        _path("prefrontal", "vta", 30, 0.3),
    ]
    # ---- коллатерали внутри тормозных ядер ----
    # MSN → MSN (Taverna, Ilijic & Surmeier 2008; числа входов — Lindahl &
    # Hellgren Kotaleski 2016): D1→D1 ~364, D1→D2 ~84, D2→D1 ~393, D2→D2
    # ~504, ТПСП ~0.5 мВ [сверить]; FSI → FSI ~9 (Gittis et al. 2010), ~1 мВ
    # [сверить].
    out += [
        _path("striatum_d1", "striatum_d1", 50, -0.5, k_data=364, name="striatum_d1: коллатерали"),
        _path("striatum_d1", "striatum_d2", 50, -0.5, k_data=84),
        _path("striatum_d2", "striatum_d1", 50, -0.5, k_data=393),
        _path("striatum_d2", "striatum_d2", 50, -0.5, k_data=504, name="striatum_d2: коллатерали"),
        _path("fsi", "fsi", 9, -1.0, name="fsi: коллатерали"),
    ]
    # ---- переключатель сна (Saper, Chou & Scammell 2001) ----
    # VLPO (ГАМК, галанин) тормозит ядра бодрствования синапсами — LC, шов,
    # орексин (Sherin et al. 1998); обратно ядра бодрствования тормозят VLPO
    # не синапсом, а веществом — норадреналин, серотонин, ацетилхолин
    # (Gallopin et al. 2000; рецепторы — RECEPTORS). Орексин возбуждает шов
    # (Brown et al. 2001), как LC и Мейнерт.
    out += [
        _path("vlpo", "lc", 20, -1.0),
        _path("orexin", "raphe", 20, 1.0),
    ]
    # ---- гиппокамп (Amaral, Ishizuka & Claiborne 1990; сводка — Rolls
    # 2013; входы CA1 — Megías et al. 2001) ----
    # Входов на клетку (k_data) и единичный ВПСП: EC → гранулярная ~4000
    # по ~0.1 мВ (McNaughton, Barnes & Andersen 1981); мшистые волокна → CA3
    # ~46 крупных «детонаторов» по ~9.6 мВ (Vyleta, Borges-Merjane & Jonas 2016; сильно облегчаются);
    # EC → CA3 ~3600 по ~0.1 [сверить]; CA3 → CA1 (Шаффер) ~20 тыс. по 0.13
    # (Sayer, Friedlander & Redman 1990); EC слой III → CA1 ~1700 по ~0.1
    # [сверить]. Вход коры в EC и выход CA1 в кору — как пути коры (0.15 мВ),
    # входов [не найдено, сверить]. Запись эпизода — пластичность при
    # ацетилхолине бодрствования (Hasselmo 2006), как было.
    # Прямое торможение (k_data_inhibitory): входы путей идут и на местные
    # тормозные клетки — они в тонусе (~15 Гц наяву) ещё до того, как
    # пирамиды проснутся; без этого рекуррентная петля CA3 (72 мВ на 1 Гц)
    # убегала из 0 в 400 Гц раньше, чем тормозные доходили до порога, а
    # покоя ~1 Гц не было ни при каком фоне. Доля синапсов пути на
    # тормозных (Takács et al. 2012, электронная микроскопия): Шаффер 7.1%,
    # EC в lacunosum-moleculare 9.2%; на одну тормозную клетку — 9
    # пирамидных (тормозных ~10%): Шаффер 20000 × 0.071/0.929 × 9 ≈ 13.8
    # тыс. — сходится с ~15 тыс. возбуждающих синапсов PV-клетки CA1
    # (Gulyás et al. 1999: 16.3 тыс., из них ГАМК 6.4%). EC → CA1 1700 ×
    # 0.092/0.908 × 9 ≈ 1550; EC → CA3 — та же доля [сверить]: 3600 → 3300.
    # Мшистые волокна: тонких окончаний на тормозные в 10 раз больше, чем
    # крупных на пирамиды (Acsády et al. 1998) — 46 × 10 × 9 ≈ 4100 [часть
    # — на тормозные хилуса, сверить]. PSP на тормозной: Шаффер и EC — как
    # на пирамидной [сверить]; одиночный тонкий мшистый синапс — 0.3 мВ
    # [сверить; облегчения, как у «детонатора», нет — Tóth et al. 2000].
    out += [
        # Из слоя III (ff_l3): периринальная и парагиппокампальная → EC у макаки — прямая проекция, клетки начала
        # преимущественно в слое III, окончания в I–III (Suzuki & Amaral 1994,
        # https://doi.org/10.1523/JNEUROSCI.14-03-01856.1994). Было из L5: код слова в L5 — ~43 клетки на слово
        # против 250–350 в L2/3, EC отвечала на любое слово одинаково (CHAT_PLAN шаг 5 (в), цикл 3).
        # 100 построено, 900 — среднее поле (одна прибавка от общей частоты коры, код слова не виден). Все 1000
        # построены — ответа CA3 на слово нет, но слово изредка поджигает общую вспышку CA3 (CHAT_PLAN шаг 5 (в),
        # циклы 8–9) — не внесено.
        *([] if cfg.prc_zone else [_path("association", "entorhinal", 100, 0.15, "ff_l3", k_data=1000, topographic=1.5)]),
        # cfg.prc_zone: вход EC — из периринальной (слой III PRC → EC I–III, Suzuki & Amaral 1994, выше), числа —
        # прежнего пути (100 построено, 1000 по 0.15 мВ) [сверить: входов PRC на клетку EC у приматов не найдено];
        # недостающие 900 — по частоте PRC из RATES_HZ (нет — 1 Гц по умолчанию, ISSUES).
        *([_path("perirhinal", "entorhinal", 100, 0.15, k_data=1000)] if cfg.prc_zone else []),
        # ПФК → EC снят: чисел по данным нет, 46 → EC у макаки очень редкий (Insausti & Amaral 2008; ISSUES 36), а путь
        # 50 построено / 500 по 0.15 мВ поднимал всю EC на любое слово (+1.0 мВ, CHAT_PLAN шаг 5 (в), цикл 18): без него
        # код слова в EC чище (свой / чужой ×1.43 → ×1.53), гиппокамп без вспышек. Было:
        #   _path("prefrontal", "entorhinal", 50, 0.15, k_data=500),
        # EC → зубчатая — синапсы сети Chavlis (brain/dg_chavlis.py): на 12
        # дистальных ветвей гранулярных и на HIPP по матрицам авторов, не путь
        # мозга. EC → корзинчатые у авторов нет (путь цикла 34 снят).
        # Мшистые волокна на пирамидные — синапсами сети CA3 (circuit_synapses): в масштабе фона авторов
        # (circuit_input_scale) 1 мВ детонатора делился на весь вход покоя клетки (~27 мВ от EC) — ~3 пА, CA3 не
        # отвечала на слово (CHAT_PLAN шаг 5 (в), цикл 4). Спад EPSC мшистого синапса ~6 мс (Jonas, Major &
        # Sakmann 1993, https://doi.org/10.1113/jphysiol.1993.sp019959, крыса, срез [сверить DOI и число]).
        # Выключено: так CA3 отвечает на слово, но и в покое судороги (11 за 20 с, PC 5.5 Гц) — у нас одна
        # гранулярная бьёт ~230 пирамидных (46 × 10 000 / 2000) против ~15 у крысы: ветвление ×15 при малой DG
        # (CHAT_PLAN шаг 5 (в), цикл 5).
        # Сходимость при малой DG — по ветвлению: у крысы гранулярная — ~15 PC CA3 (Amaral, Ishizuka & Claiborne
        # 1990 [сверить]); 15 × 2000 / 10 000 = 3 входа на PC (у крысы 46 из ~1 млн гранулярных; в событии активен
        # ~1 вход на PC — 46 × ~2%; у нас 3 × ~15% активных на слово ≈ 0.45).
        # Сила синапса — одиночный ВПСП одного мшистого бутона на пирамидную 9.6 ± 2.4 мВ (крыса, срез, парная
        # запись бутон → PC; Vyleta, Borges-Merjane & Jonas 2016, https://doi.org/10.7554/eLife.17977; человека
        # нет). Было 1 мВ со ссылкой на Henze 2002, где такого числа нет: пачка 100 Гц не разряжала PC (передача ~0
        # на всех 5 спайках). С 9.6 мВ стенд tools/mf_detonation.py даёт «условный детонатор» Henze, Wittner &
        # Buzsáki 2002 (https://doi.org/10.1038/nn887, крыса in vivo): 100 Гц — 0.01/0.06/0.47/0.97/0.92 по спайкам
        # пачки (у них ~0 → >0.8 к 4–5-му); 50 Гц — 0.01…0.47 (срез Vyleta: 1-й 0.12, 3-й 0.82 — без фона и
        # торможения). С 9.6 мВ и прежней веткой на тормозные (путь мозга, 4100 × 0.3 мВ без облегчения) CA3 мозга
        # судорожила (CHAT_PLAN шаг 5 (в), цикл 10).
        # Ветка на тормозные — синапсами сети (data/anatomy/hippocampus/mf_interneurons.json): ~130 тормозных клеток CA3
        # на гранулярную (Acsády et al. 1998), Tsodyks–Markram «DG Granule → тип» по Hippocampome (Moradi et al. 2022).
        # Стенд tools/mf_detonation.py ei=1 (пачка 20 Гц у 1% гранулярных): торможение в PC растёт к 3-му импульсу
        # ×2.5 и спадает, как iMF Prince 2021 (×5.8 к 4-му), торможение/возбуждение к 10-му 0.39 (Prince 0.37).
        # НЕ В СБОРКЕ (долг): в мозге с 9.6 мВ и этой веткой CA3 судорожит чаще — 17 за 20 с, раз в ~1.3 с; перед
        # залпом 0.5–1 с нарастают колебания тормозных ~10 Гц; DG мозга — общими всплесками, не пуассоном стенда
        # (CHAT_PLAN шаг 5 (в), цикл 11, runs/ca3_rest_mfinh.png). В сборке — прежние 1 мВ и ветка путём мозга:
        #   _path("dentate", "ca3", 3, 9.6, circuit_synapses=True, circuit_tau_ms=6.0,
        #         circuit_inhibitory="hippocampus/mf_interneurons.json"),
        _path("dentate", "ca3", 3, 1.0, k_data_inhibitory=4100, psp_inhibitory_mv=0.3,
              circuit_synapses=True, circuit_tau_ms=6.0),
        _path("entorhinal", "ca3", 200, 0.1, k_data=3600, plastic=True, modulator="acetylcholine",
              k_data_inhibitory=3300, psp_inhibitory_mv=0.1),
        _path("ca3", "ca1", 200, 0.13, k_data=20000, plastic=True, modulator="acetylcholine", ach_suppressed=True,
              k_data_inhibitory=13800, psp_inhibitory_mv=0.13),
        _path("entorhinal", "ca1", 200, 0.1, k_data=1700, k_data_inhibitory=1550, psp_inhibitory_mv=0.1),
        # Рекуррентные коллатерали CA3 — внутри сети CA3 (AreaSpec.circuit).
    ]
    # ---- миндалина (LeDoux 2000; Paré et al. 2004) ----
    # Базолатеральная → центральная; центральная (ГАМК) → LC, VTA, Мейнерт.
    out += [
        _path("amygdala", "cea", 30, 1.0),
        _path("cea", "lc", 20, -0.8),
        _path("cea", "vta", 20, -0.8),
        _path("amygdala", "prefrontal", 30, 0.4, "lateral"),
    ]
    # ---- мозжечок (Ito 1984; Marr 1969; Albus 1971) ----
    # Параллельные волокна → Пуркинье: очень много слабых (~0.05 мВ
    # [сверить]); Пуркинье → ядра — крупные IPSP (сходятся ~40 на клетку
    # ядра, спад IPSC ~2.5 мс; Person & Raman 2012), ~2 мВ [сверить] у
    # первого спайка; при частоте Пуркинье in vivo (~50 Гц) синапс устаёт на
    # ~60% (Telgkamp & Raman 2002) — 0.8 мВ (без этого торможение ядер было
    # ~80 мВ, и подбор навешивал на ядра +89 мВ фона; депрессия —
    # cfg.nucleus_stp, PSP пути — первого спайка 2.0 мВ); олива →
    # Пуркинье — одно лазающее
    # волокно, сложный спайк; ядра → таламус VA/VL → моторная кора.
    out += [
        # Учится по лазающему волокну (modulator "climbing", engine.
        # chemical_plasticity): LTD при совпадении с ним, слабая LTP без
        # него (Ito 1989; Coesmans et al. 2004).
        _path("granule", "purkinje", 1000, 0.05, plastic=True, modulator="climbing"),
        _path("purkinje", "dcn", 40, -2.0),  # первый спайк: 0.8 / 0.4 (nucleus_stp)
        _path("io", "purkinje", 1, 10.0),
        # Ядра мозжечка → VLp (мозжечковая часть моторного таламуса,
        # Asanuma et al. 1983), не в часть с входом GPi.
        _path("dcn", "vl_cb", 20, 1.0),
        *_motor_thalamic("vl_cb", "hand"),
        *_motor_thalamic("vl_cb", "motor"),
        # Коллатерали мшистых волокон — к ядрам мозжечка (Eccles 1967):
        # ядра возбуждает тот же вход, что гранулярные клетки (PSP
        # [сверить]).
        _path("premotor", "dcn", 20, 0.5),
        _path("hand", "dcn", 20, 0.5),
        _path("visual", "dcn", 20, 0.5),
        _path("dcn", "io", 10, -1.0),
        # Олива — сравнение: «что увидел» (зрительная кора → претектум /
        # мезодиэнцефальное соединение → олива) и «что делал» (моторная
        # кора → красное ядро → олива); ядра мозжечка гасят ожидаемое
        # (De Zeeuw et al. 1998). PSP [сверить].
        _path("letters", "io", 20, 0.5),
        _path("premotor", "io", 20, 0.5),
    ]
    out += cortex_chain(cfg)
    # ---- взгляд (Hikosaka, Takikawa & Kawagoe 2000) ----
    # Карту двухолмия даёт сетчатка (боковое зрение, BrainConfig.sensors);
    # V1 L5 → двухолмие (Lund 1975) — engine._v1_to_colliculus, по месту в
    # поле относительно взгляда. Лобное
    # глазное поле (здесь — ПФК) → двухолмие (Sommer & Wurtz 2000); выход
    # базальных ганглиев (SNr) тонически тормозит двухолмие, снятие
    # торможения отпускает саккаду (Hikosaka & Wurtz 1983); копия саккады —
    # двухолмие → MD → лобная кора (Sommer & Wurtz 2002). PSP [сверить].
    out += [
        _path("prefrontal", "colliculus", 50, 0.3),
        _path("gpi", "colliculus", 20, -1.5),
        _path("colliculus", "md", 20, 0.5),
    ]
    # ---- выход гиппокампа в кору через слой V энторинальной ----
    # Прежде было CA1 → смысловая прямо (200 входов по 0.15 мВ, «не найдено»):
    # каждый всплеск CA3 через него поднимал всю кору на секунды (CHAT_PLAN
    # шаг 3, цикл 2). По анатомии: CA1 и субикулум → Vb (у макаки окончания —
    # в V–VI, Witter et al. 2021, https://pmc.ncbi.nlm.nih.gov/articles/PMC8933866);
    # Vb → Va, II, III (крыса, Ohara et al. 2018); Va → кора. Числа входов на
    # клетку не измерены ни для одного звена — гипотезы [сверить]:
    # - CA1 → Vb: 200 по 0.15 мВ. Ориентиры (КРЫСА): оптогенетика CA1 —
    #   медиана ВПСП 0.45 мВ в Vb, 0.62 в Va (ответ группы аксонов,
    #   https://pmc.ncbi.nlm.nih.gov/articles/PMC7605420); «предположительно
    #   одиночные» 0.29 / 0.45 мВ — проверить диапазон 0.3–0.5;
    # - Vb → Va: 50 по 0.15;
    # - Vb → II/III: 50 по 0.15; у макаки 56% проекций глубоких слоёв — на
    #   звёздчатые и пирамидные, 44% — на стволы дендритов интернейронов:
    #   ветка на тормозные 50 × 44/56 × (E/I 4) ≈ 157 входов по 0.15;
    # - Va → смысловая (височная ассоциативная) и височный полюс: 200 по 0.15.
    #   У макаки выход EC L5 сильный в височный полюс и рострально-полисенсорную
    #   STS, умеренный в TE и теменную (Muñoz & Insausti 2005,
    #   https://pubmed.ncbi.nlm.nih.gov/16190892); в какой слой коры — данных нет
    #   (сейчас — как путь ядра). Запись следа памяти в кору — на пути Va →
    #   смысловая (пластичность при ацетилхолине, как была у прямого пути).
    out += [
        _path("ca1", "entorhinal_vb", 200, 0.15),
        _path("entorhinal_vb", "entorhinal_va", 50, 0.15),
        _path("entorhinal_vb", "entorhinal", 50, 0.15, k_data_inhibitory=157, psp_inhibitory_mv=0.15),
        _path("entorhinal_va", "association", 200, 0.15, plastic=True, modulator="acetylcholine",
              ach_suppressed=True),
        _path("entorhinal_va", "category", 200, 0.15),
    ]
    return out


# Кора целиком (docs/MODEL.md §1–2): чтение — сетчатка → LGN → V1 → буквы →
# смысл → ПФК и цель; письмо — смысл → буквы (правописание: лексический путь
# в обе стороны, Rapcsak & Beeson 2004) → зона Экснера → рука (Planton et
# al. 2013). Все связи коры учатся (STDP), число входов и PSP — по данным
# (engine._cortical_path: 21% входа клетки — из других зон, Markov 2011;
# PSP 0.15 мВ). Направления по слоям — Felleman & Van Essen 1991: прямой
# (ff) — к высшей ступени, обратный (fb) — к низшей, боковой — равные.
LEARNED_CORTEX = (
    # чтение
    ("letters", "association", "ff"),
    ("auditory", "association", "ff"),
    ("association", "prefrontal", "ff"), ("prefrontal", "association", "fb"),
    ("association", "goal", "ff"), ("goal", "association", "fb"),
    ("association", "category", "ff"), ("category", "association", "fb"),
    ("limbic", "association", "fb"),
    ("association", "motor", "lateral"),
    # письмо
    ("association", "letters", "fb"),
    ("letters", "premotor", "ff"), ("prefrontal", "premotor", "fb"),
    ("premotor", "hand", "fb"), ("hand", "premotor", "ff"),
    # речь: копия команды речевой моторной коры — в слуховую (внутренняя
    # речь без уха: слуховая кора при проговаривании про себя активна, ухо
    # молчит — Tian & Poeppel 2010; Wilson et al. 2004), и дорсальный путь
    # слух → речевая моторная (повторение, дугообразный пучок — Hickok &
    # Poeppel 2007). Учатся по совпадению, когда сказанное вслух слышно.
    ("motor", "auditory", "fb"), ("auditory", "motor", "ff"),
)

# Пути коры прежней схемы между теми же зонами (веса подбирались под
# стенды) — заменяются LEARNED_CORTEX.
REPLACED_CORTEX = {(s, d) for s, d, _ in LEARNED_CORTEX}
REPLACED_OLD = {("striatum_d1", "gpi"), ("striatum_d2", "gpe"), ("gpe", "gpi"), ("scn", "lc"),
                          # гиппокамп — по данным (pathways)
                          ("association", "entorhinal"), ("prefrontal", "entorhinal"), ("entorhinal", "dentate"),
                          ("dentate", "ca3"), ("entorhinal", "ca3"), ("ca3", "ca1"), ("entorhinal", "ca1"),
                          ("ca1", "entorhinal_vb"), ("entorhinal_vb", "entorhinal_va"),
                          ("entorhinal_vb", "entorhinal"), ("entorhinal_va", "association"),
                          ("entorhinal_va", "category")}


def cortex_chain(cfg) -> list[PathwaySpec]:
    out = [
        PathwaySpec(src, dst, k=1, plastic=True, modulator="hebbian", direction=direction, learned=True)
        for src, dst, direction in LEARNED_CORTEX
    ]
    # Кора → стриатум: в стриатум проецирует вся кора (из L5; Kemp & Powell
    # 1970; McGeorge & Faull 1989). У клетки стриатума ~5–10 тыс. корковых
    # синапсов, почти каждый — от своего аксона, ВПСП единичного входа ~0.1–
    # 0.3 мВ (Kincaid, Zheng & Wilson 1998 [сверить величину]) — 0.2;
    # недостающее — фон ядра. Учатся по трём факторам: D1 — от дофамина, D2 —
    # от его провала (Reynolds & Wickens 2002; Shen et al. 2008).
    for src in ("association", "goal", "motor", "premotor", "hand"):
        out += [
            _path(src, "striatum_d1", 50, 0.2, plastic=True),
            _path(src, "striatum_d2", 50, 0.2, plastic=True, modulator="dopamine_d2"),
        ]
    # Моторный таламус: VA → премоторная (Jones 2007), как VL → M1; L6
    # премоторной и руки → своё реле и ретикулярное (Sherman & Guillery).
    out += [
        *_motor_thalamic("thalamus", "premotor"),
        _path("premotor", "thalamus", 50, 0.3, "ct"),
        _path("premotor", "trn_motor", 50, 0.7, "ct"),
        _path("hand", "thalamus", 50, 0.3, "ct"),
        _path("hand", "vl_cb", 50, 0.3, "ct"),
        _path("hand", "trn_motor", 50, 0.7, "ct"),
        # Гиперпрямой путь и вход быстрых тормозных стриатума — от моторной
        # коры, как от ПФК (Nambu et al. 2002; Mallet et al. 2005).
        _path("premotor", "stn", 50, 0.5),
        _path("premotor", "fsi", 50, 1.0),
    ]
    # Кора → мост → мшистые волокна → гранулярные клетки (копия команды;
    # Schmahmann & Pandya 1997): у гранулярной клетки ~4 мшистых волокна
    # (Eccles 1967) — 2 из зрительной коры (буква), по одному из премоторной
    # и моторной руки; клетке нужны 2 совпавших (Chadderton et al. 2004).
    out += [
        _path("premotor", "granule", 1, 7.0),
        _path("hand", "granule", 1, 7.0),
    ]
    return out


# Рецепторы (вещество, зона[:тип], мВ при полной занятости). Знак — по
# данным, величина [не измерено в наших единицах]:
# - ацетилхолин: никотиновые возбуждают VIP (Fu et al. 2014; Letzkus et al.
#   2011), мускариновые M1 деполяризуют пирамидные клетки (McCormick & Prince
#   1986) и SOM (Kawaguchi 1997; Fanselow et al. 2008; Chen, Sugihara & Sur
#   2015) — без этого SOM в покое молчат (вход E → SOM слабый и облегчающийся,
#   при 1–2 Гц почти не действует), и VIP, которых тормозят в основном SOM,
#   горят 20–47 Гц (VIP ⊣ SOM ⊣ VIP); величина как у VIP [сверить];
# - серотонин: 5-HT1A гиперполяризуют пирамидные клетки ПФК (Araneda &
#   Andrade 1991);
# - орексин возбуждает LC и Мейнерт (Hagan et al. 1999; Eggermann et al. 2001);
# - VLPO тормозят норадреналин (α2), ацетилхолин (мускариновые) и у
#   большинства клеток серотонин, гистамин — нет (Gallopin et al. 2000):
#   обратная ветвь переключателя сна. Величина [сверить по статье];
# - аденозин (A1) тормозит орексиновые клетки (Liu & Gao 2007 — через вход,
#   без сдвига потенциала покоя; у нас — током клетки) и холинергические
#   базального мозга (Arrigoni et al. 2006); A2A деполяризует часть клеток
#   VLPO (Gallopin et al. 2005), A1 гиперполяризует LC (Regenold & Illes
#   1990) — единицы мВ [сверить].
# Ацетилхолин на таламус — проводимостью K⁺ (cfg.receptor_conductance,
# g / g_L при полной занятости; g_L = 1 / R_вх):
# - TRN: открывает K⁺ (M2) на 1–4 нС — гиперполяризация (McCormick & Prince
#   1986, https://doi.org/10.1038/319402a0, морская свинка, срез); R_вх TRN
#   166 ± 54 МОм → g_L ≈ 6 нС (крыса, срез, PMC31198) — середина 2.5 / 6 ≈ 0.4;
# - реле (LGN, MGN — и все реле модели): медленная деполяризация закрытием
#   K⁺ на 2–15 нС, клетка уходит из пачек в одиночные спайки (McCormick &
#   Prince 1987, https://doi.org/10.1113/jphysiol.1987.sp016774, морская
#   свинка и кошка, срез); R_вх 42 ± 18 МОм → g_L ≈ 24 нС (морская свинка,
#   Jahnsen & Llinás 1984, https://doi.org/10.1113/jphysiol.1984.sp015320) —
#   середина 8 / 24 ≈ −0.33. Быстрый никотиновый ответ и ранняя
#   гиперполяризация реле — не введены.
# Источник ACh в модели — ядро Мейнерта; у реле таламуса наяву главный —
# ствол (PPT/LDT), его в модели нет (ISSUES).
# - TRN: норадреналин (α1) и серотонин (5-HT2) закрывают K⁺ на 1–5 нС —
#   медленная деполяризация, одиночные спайки вместо пачек (McCormick & Wang
#   1991, https://doi.org/10.1113/jphysiol.1991.sp018791, морская свинка и
#   кошка, срез) — середина 3 / 6 ≈ −0.5. [своё: перекрытие] оба закрывают
#   один и тот же калиевый ток — вместе не больше одного полного ответа:
#   по −0.25 (перекрытие ответов в статье не мерено).
RECEPTOR_CONDUCTANCE = (
    *(("acetylcholine", trn, 0.4) for trn in ("trn", "trn_mgn", "trn_md", "trn_motor")),
    *((m, trn, -0.25) for m in ("noradrenaline", "serotonin") for trn in ("trn", "trn_mgn", "trn_md", "trn_motor")),
    *(("acetylcholine", relay, -0.33) for relay in ("lgn", "mgn", "md", "thalamus", "vl_cb")),
)

RECEPTORS = (
    # Дофамин в стриатуме — D1 возбуждают «иди», D2 тормозят «стой» (Gerfen &
    # Surmeier 2011). Величина — Planert, Berger & Silberberg 2013
    # (https://doi.org/10.1371/journal.pone.0057054, срезы мыши, DA 60 мкМ ≈
    # насыщение): D1 — покой +7.0 ± 7.3 мВ около −60 мВ (n 10), спайков на
    # ступеньку 3.67 → 5.07; D2 — реобаза без изменений, спайков 3.27 → 1.91
    # (−42%), сдвиг покоя отдельно не дан. D2 −7 мВ [стык: у D2 по данным
    # снижение возбудимости, не сдвиг покоя; модуль как у D1]. Прежние +10 /
    # −25 мВ (не по данным) замыкали петлю DA↓ → D2 → GPi → уздечка → VTA с
    # усилением > 1: VTA гасла за 3 с покоя (2026-12-06, tools/bg_pfc_learn.py).
    # Фон ядер (NUCLEUS_BIAS_MV) пересчитан так, чтобы при тоническом дофамине
    # (занятость 0.584) вход клеток не изменился: D1 +3·0.584, D2 −18·0.584.
    # α2-ауторецепторы — норадреналин тормозит голубое пятно
    # (Aghajanian 1977), привыкание к серии неожиданностей.
    ("dopamine", "striatum_d1", 7.0),
    ("dopamine", "striatum_d2", -7.0),
    ("noradrenaline", "lc", -40.0),
    ("acetylcholine", ":VIP", 5.0),
    ("acetylcholine", ":SOM", 5.0),
    ("acetylcholine", "", 2.0),
    ("serotonin", "prefrontal", -3.0),
    ("serotonin", "goal", -3.0),
    ("orexin", "lc", 10.0),
    ("orexin", "nbm", 5.0),
    ("noradrenaline", "vlpo", -5.0),
    ("serotonin", "vlpo", -5.0),
    ("acetylcholine", "vlpo", -5.0),
    ("adenosine", "orexin", -5.0),
    ("adenosine", "nbm", -5.0),
    ("adenosine", "vlpo", 5.0),
    ("adenosine", "lc", -5.0),
)


# [согласовано с частотами in vivo] 2026-10-15. Оба набора пишут скрипты
# подбора сами (anatomy.write_fitted), руками не править.
# NUCLEUS_BIAS_MV — фон каждого ядра, мВ: постоянный ток вместо входов
# ствола и коры, которых в модели нет. Подбор — tools/anatomy_fit.py
# (весь мозг small, шаг 0.5 мс, частоты наяву RATES_HZ), кроме узла сна
# (VLPO, LC, шов, орексин, Мейнерт): он двустабилен, его подбирает
# tools/sleep_fit.py по двум состояниям — наяву (RATES_HZ) и в
# медленном сне (SLEEP_RATES_HZ).
# COLUMN_EXTERNAL_POP — множитель внешнего фона колонки (вход из мозга вне
# модели, Potjans минус явные пути) по зоне, слою и типу клетки; подбор —
# anatomy_fit под column_target_hz. Внешний фон L2/3 и L5 ушёл почти в 0 —
# вероятно двойной учёт (вход Potjans уже содержит таламус и другие зоны,
# у нас они явные) — разобрать. Выше нормы: PV L2/3 (~40 против 6.4).
NUCLEUS_BIAS_MV = (
    ('lc', 20.3),
    ('vlpo', 18.56),
    ('raphe', -3.33),
    ('nbm', 14.79),
    ('orexin', -1.07),
    ('vta', 28.68),
    ('amygdala', 9.7),
    ('scn', -5.98),
    ('striatum_d1', 21.02),
    ('striatum_d2', 18.44),
    ('gpe', 65.17),
    ('gpi', 167.73),
    ('thalamus', 76.17),
    ('granule', 6.12),
    ('lgn', 60.52),
    ('mgn', 24.17),
    ('md', 23.98),
    ('trn', 29.22),
    ('trn_mgn', 12.61),
    ('trn_md', 12.59),
    ('trn_motor', -5.27),
    ('fsi', 34.1),
    ('stn', 27.66),
    ('cea', 15.51),
    ('lhb', 13.28),
    ('dmh', 13.19),
    ('colliculus', 33.84),
    ('purkinje', 14.93),
    ('dcn', 54.26),
    ('io', 2.85),
    ('cn', 12.17),
    ('ic', 10.93),
    ('vnll', 10.17),
    ('vl_cb', 13.83),
    ('entorhinal', 4.19),
    ('ca3', -0.33),
    ('ca1', -3.66),
)
# (зона, слой, тип клетки, множитель внешнего фона)
COLUMN_EXTERNAL_POP = (
    ('auditory', 'L23', 'E', 0.458), ('auditory', 'L23', 'PV', 0.0),
    ('auditory', 'L4', 'E', 0.0), ('auditory', 'L4', 'PV', 0.0),
    ('auditory', 'L5', 'E', 2.042), ('auditory', 'L5', 'PV', 0.229),
    ('auditory', 'L6', 'E', 1.086), ('auditory', 'L6', 'PV', 2.319),
    ('association', 'L23', 'E', 2.849), ('association', 'L23', 'PV', 0.203),
    ('association', 'L4', 'E', 2.428), ('association', 'L4', 'PV', 0.625),
    ('association', 'L5', 'E', 1.957), ('association', 'L5', 'PV', 2.8),
    ('association', 'L6', 'E', 1.301), ('association', 'L6', 'PV', 3.282),
    ('prefrontal', 'L23', 'E', 0.173), ('prefrontal', 'L23', 'PV', 0.0),
    ('prefrontal', 'L4', 'E', 0.0), ('prefrontal', 'L4', 'PV', 0.0),
    ('prefrontal', 'L5', 'E', 0.458), ('prefrontal', 'L5', 'PV', 0.0),
    ('prefrontal', 'L6', 'E', 1.111), ('prefrontal', 'L6', 'PV', 0.219),
    ('motor', 'L23', 'E', 0.01), ('motor', 'L23', 'PV', 0.0),
    ('motor', 'L4', 'E', 0.0), ('motor', 'L4', 'PV', 0.0),
    ('motor', 'L5', 'E', 1.977), ('motor', 'L5', 'PV', 0.387),
    ('motor', 'L6', 'E', 1.222), ('motor', 'L6', 'PV', 0.993),
    ('goal', 'L23', 'E', 0.17), ('goal', 'L23', 'PV', 0.0),
    ('goal', 'L4', 'E', 0.0), ('goal', 'L4', 'PV', 0.0),
    ('goal', 'L5', 'E', 0.458), ('goal', 'L5', 'PV', 0.0),
    ('goal', 'L6', 'E', 1.106), ('goal', 'L6', 'PV', 0.439),
    ('limbic', 'L23', 'E', 3.737), ('limbic', 'L23', 'PV', 3.882),
    ('limbic', 'L5', 'E', 2.247), ('limbic', 'L5', 'PV', 2.948),
    ('limbic', 'L6', 'E', 1.435), ('limbic', 'L6', 'PV', 3.213),
    ('category', 'L23', 'E', 3.274), ('category', 'L23', 'PV', 0.14),
    ('category', 'L4', 'E', 1.958), ('category', 'L4', 'PV', 0.907),
    ('category', 'L5', 'E', 2.051), ('category', 'L5', 'PV', 2.343),
    ('category', 'L6', 'E', 1.393), ('category', 'L6', 'PV', 2.951),
    ('visual', 'L23', 'E', 2.923), ('visual', 'L23', 'PV', 0.13),
    ('visual', 'L4', 'E', 0.015), ('visual', 'L4', 'PV', 0.006),
    ('visual', 'L5', 'E', 1.82), ('visual', 'L5', 'PV', 0.362),
    ('visual', 'L6', 'E', 1.33), ('visual', 'L6', 'PV', 2.129),
    ('letters', 'L23', 'E', 1.378), ('letters', 'L23', 'PV', 0.006),
    ('letters', 'L4', 'E', 2.149), ('letters', 'L4', 'PV', 0.003),
    ('letters', 'L5', 'E', 1.668), ('letters', 'L5', 'PV', 0.01),
    ('letters', 'L6', 'E', 1.254), ('letters', 'L6', 'PV', 0.227),
    ('hand', 'L23', 'E', 0.007), ('hand', 'L23', 'PV', 0.0),
    ('hand', 'L4', 'E', 0.0), ('hand', 'L4', 'PV', 0.0),
    ('hand', 'L5', 'E', 2.061), ('hand', 'L5', 'PV', 0.001),
    ('hand', 'L6', 'E', 1.229), ('hand', 'L6', 'PV', 0.004),
    ('premotor', 'L23', 'E', 0.0), ('premotor', 'L23', 'PV', 0.0),
    ('premotor', 'L5', 'E', 1.976), ('premotor', 'L5', 'PV', 0.001),
    ('premotor', 'L6', 'E', 1.12), ('premotor', 'L6', 'PV', 0.003),
)


def format_fitted(bias, pop) -> str:
    """Найденные числа — текстом для anatomy.py: ядро на строку, слой зоны на строку."""

    lines = ["NUCLEUS_BIAS_MV = ("]
    lines += [f"    ({name!r}, {round(mv, 2)})," for name, mv in bias]
    lines += [")", "# (зона, слой, тип клетки, множитель внешнего фона)", "COLUMN_EXTERNAL_POP = ("]
    rows: dict = {}

    for area, layer, kind, gain in pop:
        rows.setdefault((area, layer), []).append(f"({area!r}, {layer!r}, {kind!r}, {round(gain, 3)}),")

    lines += ["    " + " ".join(row) for row in rows.values()]
    lines.append(")")

    return "\n".join(lines) + "\n"


def write_fitted(bias, pop) -> str:
    """Заменить NUCLEUS_BIAS_MV и COLUMN_EXTERNAL_POP в этом файле найденными."""

    from pathlib import Path

    path = Path(__file__)
    text = path.read_text(encoding="utf-8")
    start = text.index("NUCLEUS_BIAS_MV = ")
    tail = text.index("COLUMN_EXTERNAL_POP = ")
    # Конец — закрывающая скобка в начале строки (или конец однострочной записи).
    end = text.index("\n)\n", tail) + 3 if text[tail:].startswith("COLUMN_EXTERNAL_POP = (\n") else text.index("\n", tail) + 1
    path.write_text(text[:start] + format_fitted(bias, pop) + text[end:], encoding="utf-8")

    return str(path)


# Клеток зон гиппокампа: не доля старого мозга, а столько, чтобы построенные
# связи были разреженными, как в данных. Коллатерали CA3: у клетки ~6000
# связей (Amaral 1990) на ~300 тыс. CA3 у крысы — ~2% (в парах мыши ~1%,
# Guzman et al. 2016); строится 200 → 10 000 клеток дают 2%. При 288 клетках
# одна клетка задевала 70% CA3 синапсом ×√30 — одиночный спайк разжигал всё
# (tools/hippo_onset.py). Так же — чтобы местные тормозные связи строились,
# а не заменялись средним полем: при 31 тормозной клетке CA3 и CA1 169 из
# 200 тормозных входов пирамидной шли полем (~−76 мВ тонуса), и подбор
# уравновешивал его фоном +77 / +106 мВ — хрупкий баланс двух огромных
# токов. CA1 — 10 000 (тормозных 10% — все 200 входов I → E строятся);
# зубчатая — 2000 гранулярных, как у Chavlis 2017 (сеть авторов целиком, их
# матрицы связей); у крысы гранулярных ~3.3 на пирамидную CA3 (1 млн против
# ~300 тыс.; Dyhrfjeld-Johnsen 2007, Amaral 1990) — к 10 000 CA3 нужно ~33
# тыс.; рост 2000 → 20 000 — отдельный опыт [долг]. Тормозные и мшистые —
# числа авторов (data/anatomy/hippocampus/dg_chavlis.json).
# энторинальная — 10 000 (200 её входов в зубчатую, CA3, CA1 — ~2%, при 256
# клетках было 78%).
# Глубоких слоёв EC (V+VI) у человека в 1.31 раза меньше, чем поверхностных
# (II+III): 3.25 млн против 4.24 (средние стереологии, сводка
# https://pmc.ncbi.nlm.nih.gov/articles/PMC7304525, табл. 3; у крысы 1.12).
# Слой V делится на Va и Vb поровну [сверить: доля Va/Vb не найдена].
HIPPOCAMPUS_CELLS = {"ca3": 10000, "ca1": 10000, "dentate": 2000, "entorhinal": 10000,
                     "entorhinal_va": round(10000 / 1.31 / 2), "entorhinal_vb": round(10000 / 1.31 / 2)}


# STDP гиппокампа человека — измерения по клеткам (Testa-Silva et al. 2010,
# https://doi.org/10.3389/fnsyn.2010.00012, рис. 6 — снято с рисунка,
# точность ~±1 мс, ±3%): срезы, пациенты 20–66 лет, пирамидные клетки (поле
# не указано), 40–50 пар по 0.14 Гц. Δt — пост минус пре (по первому спайку
# поста); в паре 2 спайка поста через 10 мс, у одной клетки — 1. (Δt мс,
# спайков поста, изменение наклона ВПСП). Проверено только от −130 до +10
# мс. Подгонка — tools/stdp_fit_human.py.
HUMAN_HIPPOCAMPUS_STDP = (
    (4.9, 2, 1.51), (9.6, 2, 0.75), (9.6, 2, 0.65),
    (-9.8, 2, 0.51), (-9.8, 2, 0.25), (-34.9, 2, 0.76),
    (-74.4, 2, 0.18), (-74.4, 1, 0.11),
    (-84.5, 2, -0.72), (-119.0, 2, -0.72), (-129.0, 2, -0.22),
)
# Пар в протоколе (там же: 40–50).
HUMAN_HIPPOCAMPUS_STDP_PAIRINGS = 45

# STDP коры человека — средние по интервалам (Verhoog et al. 2013,
# https://doi.org/10.1523/JNEUROSCI.3158-13.2013, PMC6618441, рис. 2D — 30-мс
# интервалы, рис. 2E — 5-мс у перехода; снято с рисунка 640 px, точность
# ~±2 мс, ±3–5%): височная кора, пирамидные клетки, 31 человек 18–65 лет,
# здоровая ткань при операциях; 50 пар по 0.14 Гц, 1 спайк поста; Δt — от
# начала ВПСП до начала спайка поста (+ — пре раньше). (Δt центр мс, среднее
# изменение наклона ВПСП, SEM). Переход знака — +6.6…+8.6 мс (там же, текст).
# Правило обратно грызуньему: пре раньше поста ≥ +10 мс — LTD.
HUMAN_CORTEX_STDP = (
    (-131.0, -0.01, 0.02), (-100.0, 0.09, 0.04), (-70.0, 0.10, 0.07), (-40.0, 0.18, 0.12),
    (-2.5, 0.38, 0.10), (2.5, 0.40, 0.22), (7.5, -0.01, 0.13), (12.5, -0.52, 0.02),
    (17.5, -0.08, 0.03), (55.0, -0.11, 0.03),
)
HUMAN_CORTEX_STDP_PAIRINGS = 50
# Дофамин меняет знак у +10 мс (Louth et al. 2021,
# https://doi.org/10.3389/fncel.2021.668980): кора человека, слой 5,
# пирамидные клетки, 75 пар по 0.14 Гц, 1 спайк поста — без дофамина
# −21.3 ± 7.4% (n 7), с дофамином 20 мкМ +21.8 ± 4.2% (n 8).
HUMAN_CORTEX_STDP_DOPAMINE = ((10.0, 75, -0.213, 0.074, 7), (10.0, 75, 0.218, 0.042, 8))

# Клетка и кальций там же (Verhoog et al. 2013, табл. 1, рис. 4–7; пирамидные
# клетки височной коры человека, срезы): покой −68.4 мВ; ВПСП 7.9 мВ,
# наклон 2.6 мВ/мс, спад 34.2 мс (стимуляция в 100–150 мкм от сомы); после
# спайка — следовая деполяризация (ADP) 16.6 мВ, 62.2 мс, площадь 513.7
# мВ·мс. Нифедипин (блок L-типа) уменьшает кальций дендрита от одного спайка
# до 72% (2.9 → 2.1 %ΔG/R, n 7), ADP — до 88% по амплитуде и 79% по площади
# (n 9). Спад кальциевого сигнала с Fluo-4 100 мкМ ~190 мс (рис. 5B, снято с
# рисунка) — краситель его затягивает, свободный кальций спадает быстрее.
HUMAN_CORTEX_CELL = dict(rest_mv=-68.4, epsp_mv=7.9, epsp_slope=2.6, epsp_decay_ms=34.2,
                         adp_mv=16.6, adp_ms=62.2, adp_area=513.7, ap_ca_ltype=1.0 - 2.1 / 2.9,
                         nif_adp_amplitude=0.88, nif_adp_area=0.79)
# Проверка слухового пути, не параметр: тон 2 кГц, 90 дБ, ухо напротив —
# первая волна у нижнего двухолмия человека через ~6.5 мс (приход по
# латеральной петле, совпадает с волной V стволовых потенциалов; Møller &
# Jannetta 1982, операции, https://doi.org/10.1016/0013-4694(82)90137-7).
HUMAN_IC_LATENCY_MS = 6.5

# Опыты для проверки правила вне подгонки (там же): (что, интервалы мс,
# изменение, SEM, n). «нифедипин» — блок L-типа во время пар; «MK801» — блок
# NMDA поста; «без ADP» — ADP погашен током (−600…−1000 пА, 100 мс, через 2
# мс после спайка); «контроль» — те же интервалы без вмешательства.
HUMAN_CORTEX_STDP_TESTS = (
    ("контроль", (-15.0, 5.0), 0.210, 0.070, 10),
    ("нифедипин", (-15.0, 5.0), -0.164, 0.035, 5),
    ("MK801", (-15.0, 5.0), -0.057, 0.042, 5),
    ("нифедипин", (8.0, 15.0), -0.195, 0.086, 5),
    ("контроль", (-30.0, -10.0), 0.239, 0.079, 9),
    ("без ADP", (-30.0, -10.0), 0.008, 0.063, 9),
)


def save_fit(name: str, bias, pop) -> str:
    """
    Фон диагностического режима (обход, не норма) — в ~/.brain/fits/<имя>.json,
    не в этот файл: здесь — фон мозга без обходов.
    """

    import json

    from brain.config import BRAIN_HOME

    path = BRAIN_HOME / "fits" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"bias": [list(b) for b in bias], "pop": [list(p) for p in pop]}, ensure_ascii=False), encoding="utf-8")

    return str(path)


def use_fit(cfg, name: str) -> None:
    """Взять фон из ~/.brain/fits/<имя>.json (save_fit) вместо чисел этого файла;
    нет там — копия в репозитории data/presets/fits (brain/presets.py)."""

    import json

    from brain.presets import preset_file

    data = json.loads(preset_file(f"fits/{name}.json").read_text(encoding="utf-8"))
    cfg.nucleus_bias_mv = tuple(tuple(b) for b in data["bias"])
    cfg.column_gain_external_pop = tuple(tuple(p) for p in data["pop"])


def nucleus_cells(spec) -> tuple[int, int]:
    """Главных и местных тормозных клеток ядра с числом клеток по данным (AreaSpec.cells)."""

    fraction = spec.local_inhibitory
    return spec.cells, (max(2, round(spec.cells * fraction / (1.0 - fraction))) if fraction < 1 else 2)


# Ядра без числа клеток по данным — доля от этого постоянного масштаба, а не
# от размера мозга: клетки ядра и входы из него не меняются с размером, и
# один подобранный фон годится всем мозгам (растёт только кора). [замер]
# доля от размера мозга давала зрительному TRN 10 клеток в мозге подбора и
# 118 в мозге из веба — клетка LGN получала 10 и 20 входов торможения, и
# фон, подобранный на одном, глушил LGN на другом (0.1 Гц вместо 7).
# Число — размер, при котором ядра стояли в мозге-минимуме из веба
# (масштаб модели, не число клеток у человека).
NUCLEUS_SCALE = 273_666

# Ядра, чей покой задан данными (engine: cfg.relay_rest_mv), — подбор фона
# (tools/anatomy_fit.py) их не трогает: частота должна получаться от входов.
DATA_REST = ("lgn",)


def area_sizes(cfg) -> dict[str, int]:
    """
    Клеток в каждой зоне при размере мозга cfg.total_neurons. Ядра с числом
    клеток по данным (реле — по рецепторам органа, гиппокамп — по
    разреженности связей) — столько; прочие ядра — своей долей от
    NUCLEUS_SCALE (не от размера мозга); всё остальное — колонкам коры по их долям, но колонка не меньше
    min_column_neurons (в малой зоне почти весь вход — ток недостающих
    соседей). Доли (AreaSpec.share) — из прежней схемы [сверить: площади зон
    коры человека, напр. HCP-MMP — Glasser et al. 2016,
    https://doi.org/10.1038/nature18933].
    """

    if getattr(cfg, "only_areas", ()):
        # Мозг из выбранных зон: каждая зона — того же размера, что в целом мозге того же cfg.size (стык тот же).
        from dataclasses import replace as _replace

        full = _replace(cfg, only_areas=(), areas=(), pathways=())
        apply(full)
        sizes = area_sizes(full)
        return {a.name: sizes[a.name] for a in cfg.areas}

    total = cfg.total_neurons
    every = sum(a.share for a in cfg.areas) or 1.0
    out = {}

    for a in cfg.areas:
        if a.name in cfg.layered_areas:
            continue

        out[a.name] = sum(nucleus_cells(a)) if a.cells > 0 else max(10, int(NUCLEUS_SCALE * a.share / every))

    cortex = [a for a in cfg.areas if a.name in cfg.layered_areas]
    budget = max(0, total - sum(out.values()))
    shares = sum(a.share for a in cortex) or 1.0

    for a in cortex:
        out[a.name] = max(cfg.min_column_neurons, int(budget * a.share / shares))

    return out


def total_for(size: int, cfg=None) -> int:
    """Сколько клеток получится у мозга размера size (колонки не меньше min_column_neurons)."""

    from dataclasses import replace as _replace

    from brain.config import BrainConfig

    probe = _replace(cfg or BrainConfig(), size=str(int(size)))
    if not probe.areas:
        apply(probe)
    return sum(area_sizes(probe).values())


def min_size(cfg=None) -> int:
    """
    Наименьший мозг: ядра по данным и каждая колонка коры на нижней границе.
    Меньший размер даёт тот же мозг; больший — колонкам коры по долям (итог
    чуть больше размера, пока мелкие колонки на нижней границе).
    """

    return total_for(1, cfg)


# Зоны органов (cfg.organs). Глаз — сетчатка → LGN → V1 → буквы, его сектор
# TRN и карта взгляда (двухолмие); ухо — слуховой ствол → MGN → A1 и его
# сектор TRN; рука — карта руки, зона Экснера (буква → движение), моторный
# таламус VLp с сектором TRN и мозжечок (у нас он учит только движения руки).
# Таламус VA/VLa и базальные ганглии остаются: это ворота рабочей памяти.
ORGAN_AREAS = {
    "eye": ("lgn", "visual", "letters", "trn", "colliculus"),
    "ear": ("cn", "ic", "vnll", "mgn", "trn_mgn", "auditory"),
    "hand": ("hand", "premotor", "vl_cb", "trn_motor", "granule", "purkinje", "dcn", "io"),
    # Порт слов — только рецепторы (BrainConfig.sensors), своих зон нет.
    "words": (),
}


def apply(cfg) -> None:
    """Собрать анатомический мозг: зоны, пути, вещества и рецепторы, согласованный фон.
    Зоны органов, которых нет в cfg.organs, и все их пути не строятся."""

    unknown = set(cfg.organs) - set(ORGAN_AREAS)
    if unknown:
        raise ValueError(f"нет органа {', '.join(sorted(unknown))}")
    gone = {a for organ, names in ORGAN_AREAS.items() if organ not in cfg.organs for a in names}
    if cfg.only_areas:
        # Сборка по одной зоне: всё, кроме перечисленного, — как зоны отсутствующих органов.
        gone |= {a.name for a in areas(cfg)} - set(cfg.only_areas)
    cfg.areas = [a for a in areas(cfg) if a.name not in gone]
    cfg.pathways = [p for p in pathways(cfg) if p.src.split(":")[0].strip() not in gone
                    and p.dst.split(":")[0].strip() not in gone]
    receptors = []

    for substance, target, mv in RECEPTORS:
        if target.startswith(":"):
            receptors += [(substance, f"{area}{target}", mv) for area in cfg.layered_areas]
        elif target == "":
            receptors += [(substance, area, mv) for area in cfg.layered_areas]
        else:
            receptors.append((substance, target, mv))

    cfg.receptors = tuple(r for r in receptors if r[1].split(":")[0] not in gone)
    cfg.receptor_conductance = tuple(r for r in RECEPTOR_CONDUCTANCE if r[1] not in gone) if cfg.thalamic_ach else ()

    if not cfg.nucleus_bias_mv:
        cfg.nucleus_bias_mv = NUCLEUS_BIAS_MV

    if not cfg.column_gain_external_pop:
        cfg.column_gain_external_pop = COLUMN_EXTERNAL_POP
