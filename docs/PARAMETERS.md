# Параметры модели

Почему у модели такие числа. Одна таблица на всё — без копий в других документах; в коде у числа — короткий
комментарий «почему так» и ссылка сюда или на источник.

Статус параметра (метка в комментарии у поля):
- **данные** — измерено (вид указан в комментарии); межвидовой пересчёт — только по измеренному отношению;
- **подбор** — подобрано под измерение человека/животного (под какое — в комментарии);
- **регулятор** — задаёт гомеостаз модели;
- **предположение** — данных нет или не сверено ([сверить], [долг], «по смыслу») — долг;
- **обоснование без ссылки**, **нет комментария** — долг документации;
- **флаг**, **техническое** — включатели механизмов и устройство счёта.

Таблица ниже собирается из кода (`tools/params_doc.py`) — руками не править: правится комментарий у поля в
brain/config.py, затем перезапуск скрипта. Числа анатомии (пути, частоты покоя, рецепторы) — brain/anatomy.py,
таблица путей — docs/MODEL.md §5. Параметры встроенных сетей опубликованных моделей — docs/transfer/.

<!-- params:begin -->
Собрано tools/params_doc.py из brain/config.py: 287 полей — данные 134, предположение 94, флаг 20, обоснование без ссылки 17, техническое 13, регулятор 5, подбор 4.
Комментарий «почему так» — в коде у поля (строка указана); статус — по меткам комментария.

| Поле | Значение | Статус | Ссылки из комментария | config.py |
|---|---|---|---|---|
| `device` | `os.environ.get("BRAIN_DEVICE", "auto")` | техническое |  | 209 |
| `compile_step` | `os.environ.get("BRAIN_COMPILE", "1") == "1"` | техническое |  | 212 |
| `procedural_wiring` | `False` | флаг |  | 216 |
| `path_delays` | `False` | флаг | Caminiti et al. 2013; Campagnola 2022; Swadlow 1995 | 223 |
| `delay_local_ms` | `1.0` | предположение | Caminiti et al. 2013; Campagnola 2022; Swadlow 1995 | 224 |
| `delay_cortical_ms` | `6.0` | предположение | Caminiti et al. 2013; Campagnola 2022; Swadlow 1995 | 225 |
| `delay_thalamocortical_ms` | `2.0` | предположение | Caminiti et al. 2013; Campagnola 2022; Swadlow 1995 | 226 |
| `delay_subcortical_ms` | `2.0` | предположение | Caminiti et al. 2013; Campagnola 2022; Swadlow 1995 | 227 |
| `seed` | `42` | техническое |  | 229 |
| `dt_ms` | `0.5` | обоснование без ссылки |  | 233 |
| `max_spike_fraction` | `0.02` | техническое |  | 235 |
| `event_capacity` | `0.02` | техническое |  | 240 |
| `circuit_input_scale` | `"authors"` | обоснование без ссылки |  | 246 |
| `circuit_fp32` | `False` | флаг |  | 251 |
| `bg_pfc_to_md` | `False` | флаг |  | 256 |
| `event_overflow` | `os.environ.get("BRAIN_EVENT_OVERFLOW", "error")` | техническое |  | 260 |
| `min_spike_table` | `2000` | техническое |  | 262 |
| `size` | `os.environ.get("BRAIN_SIZE", "small")` | техническое |  | 267 |
| `areas` | `field(default_factory=list)` | техническое |  | 268 |
| `organs` | `("eye", "ear", "hand")` | техническое |  | 272 |
| `words_count` | `32` | обоснование без ссылки |  | 278 |
| `words_receptors` | `20` | обоснование без ссылки |  | 279 |
| `words_k` | `10` | обоснование без ссылки |  | 280 |
| `words_psp_mv` | `2.0` | обоснование без ссылки |  | 281 |
| `words_hz` | `40.0` | обоснование без ссылки |  | 282 |
| `pathways` | `field(default_factory=list)` | техническое |  | 283 |
| `column_e_tau_m` | `19.6` | данные |  | 292 |
| `pv_tau_m` | `13.0` | данные | Bakos et al. 2025; https://doi.org/10.1371/journal.pbio.3003549 | 297 |
| `som_tau_m` | `18.4` | данные | Bakos et al. 2025; https://doi.org/10.1371/journal.pbio.3003549 | 298 |
| `vip_tau_m` | `17.7` | данные | Bakos et al. 2025; https://doi.org/10.1371/journal.pbio.3003549 | 299 |
| `lamp5_tau_m` | `20.0` | данные | Bakos et al. 2025; https://doi.org/10.1371/journal.pbio.3003549 | 300 |
| `column_e_gap_mv` | `18.2` | данные |  | 302 |
| `pv_gap_mv` | `17.0` | данные |  | 303 |
| `som_gap_mv` | `21.1` | данные |  | 304 |
| `vip_gap_mv` | `16.1` | данные |  | 305 |
| `lamp5_gap_mv` | `16.4` | данные |  | 306 |
| `column_gap_sd_mv` | `(4.0, 6.7, 11.0, 10.6, 8.0)` | данные | Buzsáki & Mizuseki 2014 | 314 |
| `e_adaptation_index` | `0.034` | данные |  | 319 |
| `column_e_adaptation_index` | `0.097` | данные |  | 320 |
| `pv_adaptation_index` | `0.041` | данные |  | 321 |
| `som_adaptation_index` | `0.033` | данные |  | 322 |
| `vip_adaptation_index` | `0.060` | данные |  | 323 |
| `lamp5_adaptation_index` | `0.051` | данные |  | 324 |
| `local_links` | `( ("E", "PV", 0.42, 0.27), ("E", "SOM", 0.30, 0.09), ("E"…` | предположение | Campagnola et al. 2022; Oláh et al. 2007; Oláh et al. 2009; Pfeffer 2013 | 340 |
| `lamp5_tau_syn` | `100.0` | данные | Oláh 2007 | 355 |
| `lamp5_desens_tau_s` | `206.0` | данные | Karayannis et al. 2010 | 362 |
| `lamp5_desens_u` | `0.41` | данные | Karayannis et al. 2010 | 363 |
| `nmda` | `False` | флаг | Hunt et al. 2023; Jahr & Stevens 1990 | 373 |
| `nmda_share_at_rest` | `0.23` | данные | Hunt et al. 2023; Jahr & Stevens 1990 | 374 |
| `nmda_inh_ratio` | `1.65` | данные | Lisman et al. 2008; Shapley & Young 2016; https://doi.org/10.1016/j.tins.2008.02.005; https://doi.org/10.1523/JNEUROSCI.2603-16.2016 | 381 |
| `nmda_chariker` | `False` | флаг | Shapley & Young 2016 | 388 |
| `nmda_tau_ms` | `20.0` | данные | Shapley & Young 2016 | 389 |
| `mg_mm` | `1.0` | данные | Shapley & Young 2016 | 390 |
| `mean_field_tau_ms` | `50.0` | данные |  | 394 |
| `sigma_ei_um` | `99.0` | данные |  | 399 |
| `sigma_ie_um` | `96.0` | данные |  | 400 |
| `sigma_ii_um` | `131.0` | данные |  | 401 |
| `sigma_ee_um` | `124.6` | данные |  | 402 |
| `column_geometry` | `True` | флаг |  | 406 |
| `column_stp` | `( ("E", "E", 0.4, 100.0, 100.0), ("E", "PV", 0.45, 80.0, …` | данные | Campagnola 2022; Kapfer et al. 2007; Markram et al. 1998; Silberberg & Markram 2007; Tsodyks & Markram 1997 | 417 |
| `min_column_neurons` | `20000` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 448 |
| `layered_areas` | `( "auditory", "association", "prefrontal", "motor", "goal…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 450 |
| `map_areas` | `("visual", "letters", "hand")` | данные | Alonso & Martinez 1998; Binzegger 2004; Hubel & Wiesel 1962; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 459 |
| `map_ee_sheet` | `()` | подбор | Binzegger 2004; DESIGN 2026; Holmgren et al. 2003; Potjans & Diesmann 2014; Seeman et al. 2018; Thomson & Lamy 2007; https://doi.org/10.1113/jphysiol.2003.044784; https://doi.org/10.7554/eLife.37349 | 471 |
| `agranular_areas` | `("limbic", "premotor")` | данные | Beul & Hilgetag 2015; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 474 |
| `thin_l4_areas` | `("motor", "hand")` | предположение | Amunts et al. 1999; Binzegger 2004; García-Cabezas & Barbas 2014; Potjans & Diesmann 2014; Thomson & Lamy 2007; Yamawaki et al. 2014 | 482 |
| `thin_l4_share` | `0.05` | предположение | Amunts et al. 1999; Binzegger 2004; García-Cabezas & Barbas 2014; Potjans & Diesmann 2014; Thomson & Lamy 2007; Yamawaki et al. 2014 | 483 |
| `learned_cap_psp` | `10.0` | данные | Binzegger 2004; Lefort et al. 2009; Potjans & Diesmann 2014; Song et al. 2005; Thomson & Lamy 2007 | 487 |
| `interareal_weight_sigma` | `0.0` | данные | Binzegger 2004; Planert et al. 2025; Potjans & Diesmann 2014; Song et al. 2005; Thomson & Lamy 2007 | 494 |
| `interareal_share` | `0.21` | данные | Binzegger 2004; Markov et al. 2011; Potjans & Diesmann 2014; Schmidt et al. 2018; Thomson & Lamy 2007 | 499 |
| `column_cells` | `( ("L23", 20683, 5834), ("L4", 21915, 5479), ("L5", 4850,…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 501 |
| `layer_interneurons` | `( ("L23", 0.19, 0.10, 0.49, 0.22), ("L4", 0.32, 0.32, 0.2…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 508 |
| `column_kinds` | `("E", "PV")` | данные | Binzegger 2004; Campagnola 2022; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 521 |
| `column_built_shares` | `False` | флаг | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 528 |
| `column_contacts_on` | `True` | флаг | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 541 |
| `column_contacts_ee` | `( ("L23", "L23", 2.8), ("L4", "L23", 4.5), ("L4", "L4", 3…` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 542 |
| `column_contacts_ee_default` | `2.8` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 545 |
| `column_contacts_ei` | `3.0` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 546 |
| `column_contacts_ie` | `(("PV", 3.1), ("SOM", 3.6))` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 547 |
| `column_contacts_ie_default` | `2.59` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 548 |
| `column_contacts_ii` | `2.59` | данные | Binzegger 2004; Feldmeyer et al. 1999; Feldmeyer et al. 2002; Feldmeyer et al. 2006; Markram et al. 1997; Molnár et al. 2016; Potjans & Diesmann 2014; Schneider-Mizell et al. 2025; Thomson & Lamy 2007 | 549 |
| `column_probability` | `( (0.101, 0.169, 0.044, 0.082, 0.032, 0.0, 0.008, 0.0), (…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 552 |
| `ee_psp_mv` | `0.15` | данные | Binzegger 2004; Feldmeyer et al. 2002; Fetz 1991; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 567 |
| `l4_to_l23_psp_mv` | `0.7` | данные | Binzegger 2004; Feldmeyer et al. 2002; Fetz 1991; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 568 |
| `layer_ee_psp_mv` | `(("L23", 0.37), ("L4", 0.18), ("L5", 0.14))` | данные | Binzegger 2004; Feldmeyer et al. 2002; Fetz 1991; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 569 |
| `column_ee_probability_human` | `(("L4", "L4", 0.007),)` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 573 |
| `column_ee_human_skip` | `()` | данные | Binzegger 2004; Binzegger et al. 2004; Potjans & Diesmann 2014; Shapley & Young 2016; Thomson & Lamy 2007; https://doi.org/10.1523/JNEUROSCI.2603-16.2016 | 580 |
| `column_ee_partners_l23` | `0.27` | предположение | Binzegger 2004; DeFelipe et al. 2002; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 587 |
| `layer_ei_psp_mv` | `( ("L23", 0.93, 0.09, 0.56, 0.30), ("L4", 0.45, 0.05, 0.6…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 593 |
| `inhibitory_psp_mv` | `( ("PV", -0.21, -0.88, -0.25, -0.27, -0.25), ("SOM", -0.1…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 600 |
| `external_inputs` | `( ("L23", 1600, 1500), ("L4", 2100, 1900), ("L5", 2000, 1…` | данные | Binzegger 2004; Potjans & Diesmann 2014; Schmidt et al. 2018; Thomson & Lamy 2007 | 609 |
| `external_rate_hz` | `2.0` | данные | Binzegger 2004; Potjans & Diesmann 2014; Quyen et al. 2016; Thomson & Lamy 2007 | 614 |
| `potjans_tau_m` | `10.0` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 619 |
| `potjans_tau_syn` | `0.5` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 620 |
| `potjans_gap_mv` | `15.0` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 621 |
| `column_gain_external` | `(1.0, 0.634, 0.548, 0.484, 0.5)` | данные | Billeh et al. 2020; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 628 |
| `column_gain_from_e` | `(1.0, 1.0, 1.0, 1.0)` | данные | Billeh et al. 2020; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 629 |
| `column_gain_to_e` | `(1.0, 1.0, 1.0, 1.0)` | данные | Billeh et al. 2020; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 630 |
| `column_gain_ii` | `1.0` | данные | Billeh et al. 2020; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 631 |
| `column_gain_external_pop` | `()` | данные | Billeh et al. 2020; Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 635 |
| `nucleus_bias_mv` | `()` | данные | Binzegger 2004; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 640 |
| `column_target_hz` | `( ("L23", 2.6, 6.4, 4.7, 6.5, 3.5), ("L4", 1.4, 6.4, 3.1,…` | предположение | Binzegger 2004; Kannan et al. 2022; Kock & Sakmann 2009; Potjans & Diesmann 2014; Quyen et al. 2016; Thomson & Lamy 2007; Yu et al. 2019 | 649 |
| `gaba_reversal_mv` | `-74.0` | данные | Binzegger 2004; Gulledge & Stuart 2003; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 656 |
| `ipsp_holding_mv` | `-55.0` | данные | Binzegger 2004; Gulledge & Stuart 2003; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 657 |
| `ampa_reversal_mv` | `0.0` | данные | Binzegger 2004; Hestrin et al. 1990; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 660 |
| `epsp_holding_mv` | `-70.0` | данные | Binzegger 2004; Hestrin et al. 1990; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 661 |
| `pathway_directions` | `( ("auditory", "association", "ff"), ("letters", "associa…` | данные | Binzegger 2004; Essen 1991; Markov et al. 2014; Potjans & Diesmann 2014; Thomson & Lamy 2007 | 667 |
| `e_tau_m` | `20.0` | предположение |  | 681 |
| `e_tau_syn` | `5.0` | предположение |  | 682 |
| `relay_rest_mv` | `-63.0` | предположение | Chen & Regehr 2000; Crunelli et al. 1987; Molnár et al. 2021; https://doi.org/10.1016/S0896-6273(00)00166-5; https://doi.org/10.1093/texcom/tgab020; https://doi.org/10.1113/jphysiol.1987.sp016697; https://pmc.ncbi.nlm.nih.gov/articles/PMC6762305/ | 696 |
| `relay_ampa_tau_ms` | `2.0` | предположение | Chen & Regehr 2000; Crunelli et al. 1987; Molnár et al. 2021; https://doi.org/10.1016/S0896-6273(00)00166-5; https://doi.org/10.1093/texcom/tgab020; https://doi.org/10.1113/jphysiol.1987.sp016697; https://pmc.ncbi.nlm.nih.gov/articles/PMC6762305/ | 697 |
| `relay_v_t_mv` | `None` | данные | Paz et al. 2007; https://doi.org/10.1523/JNEUROSCI.4677-06.2007 | 703 |
| `homeostasis` | `False` | флаг | Rutherford & Turrigiano 1999; Turrigiano et al. 1998; https://doi.org/10.1038/36103; https://doi.org/10.1038/9165 | 716 |
| `homeostasis_step_mv` | `0.5` | подбор | Rutherford & Turrigiano 1999; Turrigiano et al. 1998; https://doi.org/10.1038/36103; https://doi.org/10.1038/9165 | 717 |
| `homeostasis_avg_windows` | `5` | подбор | Rutherford & Turrigiano 1999; Turrigiano et al. 1998; https://doi.org/10.1038/36103; https://doi.org/10.1038/9165 | 718 |
| `homeostasis_max_mv` | `10.0` | подбор | Rutherford & Turrigiano 1999; Turrigiano et al. 1998; https://doi.org/10.1038/36103; https://doi.org/10.1038/9165 | 719 |
| `homeostasis_scope` | `"population"` | данные | Buzsáki & Mizuseki 2014; Hengen et al. 2016; https://doi.org/10.1016/j.cell.2016.01.046; https://doi.org/10.1038/nrn3687 | 730 |
| `homeostasis_cell_areas` | `("entorhinal",)` | данные | Hengen et al. 2016; https://doi.org/10.1016/j.cell.2016.01.046 | 735 |
| `e_delta_t` | `2.0` | данные | Hengen et al. 2016; https://doi.org/10.1016/j.cell.2016.01.046 | 736 |
| `e_adapt_tau` | `150.0` | предположение |  | 739 |
| `e_adapt_b` | `1.0` | предположение |  | 740 |
| `i_tau_m` | `10.0` | предположение |  | 741 |
| `i_tau_syn` | `5.0` | предположение |  | 742 |
| `v_rest` | `-70.0` | предположение |  | 743 |
| `v_threshold` | `-50.0` | предположение |  | 744 |
| `v_reset` | `-58.0` | предположение |  | 745 |
| `refractory_ms` | `2.0` | предположение |  | 746 |
| `thalamic_t_current` | `True` | флаг | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 752 |
| `t_gt_ratio` | `2.0` | предположение | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 753 |
| `t_et_mv` | `120.0` | предположение | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 754 |
| `t_vh_mv` | `-60.0` | предположение | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 755 |
| `t_tau_rec_ms` | `100.0` | предположение | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 756 |
| `t_tau_inact_ms` | `20.0` | предположение | Jahnsen & Llinás 1984; Sherman & Rinzel 2000 | 757 |
| `t_h_half_mv` | `-81.0` | предположение | Hughes et al. 1999; Huguenard & McCormick 1992; Huguenard & Prince 1989; https://doi.org/10.1152/jn.1992.68.4.1373; https://pubmed.ncbi.nlm.nih.gov/10358120/; https://pubmed.ncbi.nlm.nih.gov/2607443/ | 768 |
| `t_h_slope_mv` | `4.0` | предположение | Hughes et al. 1999; Huguenard & McCormick 1992; Huguenard & Prince 1989; https://doi.org/10.1152/jn.1992.68.4.1373; https://pubmed.ncbi.nlm.nih.gov/10358120/; https://pubmed.ncbi.nlm.nih.gov/2607443/ | 769 |
| `triad_ratio` | `0.53` | предположение | Neuro 2024 | 775 |
| `background_rate_hz` | `1000.0` | предположение |  | 779 |
| `background_weight` | `0.1` | предположение |  | 780 |
| `stdp_tau_plus` | `13.5` | предположение | Bi & Poo 1998; Froemke & Dan 2002; Miller & Abbott 2000; Testa-Silva et al. 2010; Verhoog et al. 2013; https://doi.org/10.1038/416433a; https://doi.org/10.1038/78829; https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998; https://doi.org/10.1523/JNEUROSCI.3158-13.2013; https://doi.org/10.3389/fnsyn.201 | 805 |
| `stdp_ltp_rise` | `0.0` | предположение | Bi & Poo 1998; Froemke & Dan 2002; Miller & Abbott 2000; Testa-Silva et al. 2010; Verhoog et al. 2013; https://doi.org/10.1038/416433a; https://doi.org/10.1038/78829; https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998; https://doi.org/10.1523/JNEUROSCI.3158-13.2013; https://doi.org/10.3389/fnsyn.201 | 806 |
| `stdp_tau_minus` | `34.5` | предположение | Bi & Poo 1998; Froemke & Dan 2002; Miller & Abbott 2000; Testa-Silva et al. 2010; Verhoog et al. 2013; https://doi.org/10.1038/416433a; https://doi.org/10.1038/78829; https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998; https://doi.org/10.1523/JNEUROSCI.3158-13.2013; https://doi.org/10.3389/fnsyn.201 | 807 |
| `stdp_a_plus` | `0.010` | предположение | Bi & Poo 1998; Froemke & Dan 2002; Miller & Abbott 2000; Testa-Silva et al. 2010; Verhoog et al. 2013; https://doi.org/10.1038/416433a; https://doi.org/10.1038/78829; https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998; https://doi.org/10.1523/JNEUROSCI.3158-13.2013; https://doi.org/10.3389/fnsyn.201 | 808 |
| `stdp_a_minus` | `0.010 * 51.0 / 103.0` | предположение | Bi & Poo 1998; Froemke & Dan 2002; Miller & Abbott 2000; Testa-Silva et al. 2010; Verhoog et al. 2013; https://doi.org/10.1038/416433a; https://doi.org/10.1038/78829; https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998; https://doi.org/10.1523/JNEUROSCI.3158-13.2013; https://doi.org/10.3389/fnsyn.201 | 809 |
| `stdp_ltd_weight_dependent` | `True` | флаг | Bi & Poo 1998; Bi & Turrigiano 2000 | 814 |
| `heterosynaptic_conservation` | `True` | флаг | Chistiakova et al. 2014; Royer & Paré 2003 | 817 |
| `clopath_paths` | `()` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 831 |
| `clopath_rest_mv` | `-70.6` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 832 |
| `clopath_a_ltd` | `14e-5` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 833 |
| `clopath_a_ltp` | `8e-5` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 834 |
| `clopath_theta_minus_mv` | `-70.6` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 835 |
| `clopath_theta_plus_mv` | `-45.3` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 836 |
| `clopath_tau_minus_ms` | `10.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 837 |
| `clopath_tau_plus_ms` | `7.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 838 |
| `clopath_tau_x_ms` | `15.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 839 |
| `clopath_u_ref2` | `60.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 840 |
| `clopath_tau_ubar_ms` | `1000.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 841 |
| `clopath_spike_mv` | `29.4` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 842 |
| `clopath_spike_ms` | `2.0` | предположение | Clopath et al. 2010; Sjöström et al. 2001; https://doi.org/10.1038/nn.2479 | 843 |
| `clopath_ref_tau_ms` | `0.0` | данные | Rioult & Bear 1996; https://doi.org/10.1038/381526a0 | 850 |
| `dc_paths` | `()` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 864 |
| `dc_ltd` | `0.001` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 865 |
| `dc_ltp` | `0.1` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 866 |
| `dc_cap` | `10.0` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 867 |
| `dc_tau_pre_ms` | `20.0` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 868 |
| `dc_tau_post1_ms` | `20.0` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 869 |
| `dc_tau_post2_ms` | `40.0` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 870 |
| `dc_theta_mv` | `0.05` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 871 |
| `dc_theta_tau_ms` | `1e7` | данные | Diehl & Cook 2015; https://doi.org/10.3389/fncom.2015.00099; https://github.com/peter-u-diehl/stdp-mnist | 872 |
| `dc_rule` | `"code"` | данные |  | 880 |
| `dc_x_tar` | `0.4` | данные |  | 881 |
| `dc_mu` | `0.2` | данные |  | 882 |
| `us_paths` | `()` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 903 |
| `us_eta` | `0.03` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 904 |
| `us_max_khz` | `0.174` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 905 |
| `us_center_mv` | `3.75` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 906 |
| `us_slope_mv` | `0.25` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 907 |
| `us_tau_pre_ms` | `20.0` | данные | Barber & Gerstner 2006; DESIGN 2026; Urbanczik & Senn 2014; https://doi.org/10.1016/j.neuron.2013.11.030; https://doi.org/10.1162/neco.2006.18.6.1318 | 908 |
| `us_phi_paths` | `( ("letters: L4.E->E", 0.2054, 4.0, 1.5), ("letters -> as…` | обоснование без ссылки |  | 922 |
| `field_input` | `()` | данные | Horton & Hoyt 1991; Rayner 1998; https://doi.org/10.1001/archopht.1991.01080060080030; https://doi.org/10.1037/0033-2909.124.3.372 | 937 |
| `teacher_hz` | `40.0` | данные | Horton & Hoyt 1991; Rayner 1998; https://doi.org/10.1001/archopht.1991.01080060080030; https://doi.org/10.1037/0033-2909.124.3.372 | 938 |
| `eligibility_tau` | `1000.0` | данные | Yagishita et al. 2014 | 941 |
| `plasticity_period_ms` | `50.0` | обоснование без ссылки |  | 944 |
| `vogels_areas` | `("letters",)` | предположение | Barth & Poulet 2012; D'amour & Froemke 2015; Vogels et al. 2011 | 950 |
| `inhibitory_target_hz` | `1.0` | предположение | Barth & Poulet 2012; D'amour & Froemke 2015; Vogels et al. 2011 | 951 |
| `inhibitory_rate` | `20.0` | предположение | Barth & Poulet 2012; D'amour & Froemke 2015; Vogels et al. 2011 | 952 |
| `vogels_cap` | `4.0` | предположение | Barth & Poulet 2012; D'amour & Froemke 2015; Vogels et al. 2011 | 953 |
| `vogels_nucleus_cap` | `4.0` | предположение |  | 956 |
| `vogels_rule` | `"rate"` | данные | https://brian2.readthedocs.io/en/stable/examples/frompapers.Vogels_et_al_2011.html | 962 |
| `vogels_tau_ms` | `20.0` | данные | https://brian2.readthedocs.io/en/stable/examples/frompapers.Vogels_et_al_2011.html | 963 |
| `vogels_eta` | `1.0 / 300.0` | данные | https://brian2.readthedocs.io/en/stable/examples/frompapers.Vogels_et_al_2011.html | 964 |
| `dendrite_branches` | `4` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 978 |
| `dendrite_threshold_mv` | `10.0` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 979 |
| `dendrite_slope_mv` | `2.0` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 980 |
| `dendrite_gain` | `2.0` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 981 |
| `dendrite_soma_mv` | `4.0` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 982 |
| `dendrite_tau_ms` | `100.0` | предположение | Antic et al. 2010; Harvey & Svoboda 2007; Major et al. 2013 | 983 |
| `dendrite_coincidence` | `False` | флаг | Major et al. 2008; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3240414/ | 997 |
| `va_current_off` | `False` | флаг |  | 1000 |
| `preset` | `""` | обоснование без ссылки |  | 1003 |
| `develop_done_s` | `0.0` | регулятор |  | 1007 |
| `dendrite_window_ms` | `5.0` | регулятор |  | 1008 |
| `dendrite_count_threshold` | `15.0` | регулятор |  | 1009 |
| `dendrite_count_slope` | `2.0` | регулятор |  | 1010 |
| `nucleus_stp` | `( ("gpe", "gpi", 0.2, 1000.0), ("stn", "gpi", 0.35, 800.0…` | предположение | Connelly et al. 2010; Kotaleski 2016; Lee & Sherman 2008; Shen & Johnson 2006; Stoelzel et al. 2008; Stratford 1996; Telgkamp & Raman 2002; Tsodyks & Markram 1997; https://doi.org/10.1152/jn.90391.2008; https://doi.org/10.1523/JNEUROSCI.4726-07.2008 | 1032 |
| `nucleus_fac` | `( ("dentate", "ca3.E", 0.3, 0.15, 3300.0, 2.0), )` | предположение | Boudreau & Ferster 2005; Cimenser & Miller 2014; Dittman & Regehr 1998; Prince et al. 2021; Wittner & Buzsáki 2002; https://doi.org/10.1038/nn887; https://doi.org/10.1371/journal.pcbi.1009435; https://doi.org/10.1371/journal.pone.0106046; https://doi.org/10.1523/JNEUROSCI.1445-05.2005; https://doi.o | 1062 |
| `nucleus_ca` | `( ("lgn", "visual", 0.85, 84.0, 0.03, 3.0), )` | предположение | Boudreau & Ferster 2005; Cimenser & Miller 2014; Dittman & Regehr 1998; Prince et al. 2021; Wittner & Buzsáki 2002; https://doi.org/10.1038/nn887; https://doi.org/10.1371/journal.pcbi.1009435; https://doi.org/10.1371/journal.pone.0106046; https://doi.org/10.1523/JNEUROSCI.1445-05.2005; https://doi.o | 1065 |
| `thalamic_psp_mv` | `2.38` | данные | Bruno & Sakmann 2006; Lewis & Connors 2007; https://doi.org/10.1126/science.1124593 | 1074 |
| `tc_missing_independent` | `True` | флаг | DESIGN 2026; Helias & Diesmann 2015; Sedigh-Sarvestani et al. 2019; https://doi.org/10.1371/journal.pcbi.1004490; https://doi.org/10.7554/eLife.41925 | 1088 |
| `mf_independent` | `()` | данные | Helias & Diesmann 2015; https://doi.org/10.1371/journal.pcbi.1004490 | 1096 |
| `mf_local` | `("association: L4.E->E", "association->entorhinal")` | данные | Campagnola et al. 2022; Helias & Diesmann 2015 | 1105 |
| `trn_intra_sectors` | `("trn_md",)` | данные | Iavarone et al. 2023 | 1111 |
| `tc_missing_tau_ms` | `50.0` | данные | Iavarone et al. 2023 | 1112 |
| `background_mode` | `"independent"` | предположение | Arroyo et al. 2018; Billeh et al. 2020; Briggs & Usrey 2007; DESIGN 2026; Markov 2011; Markov et al. 2011; Potjans & Diesmann 2014; Tan et al. 2014; https://doi.org/10.1016/j.neuron.2007.01.034; https://doi.org/10.1016/j.neuron.2018.08.009; https://doi.org/10.1016/j.neuron.2020.01.040; https://doi.o | 1140 |
| `background_scale` | `1.0` | данные | DESIGN 2026 | 1144 |
| `background_areas` | `("visual",)` | данные | DESIGN 2026 | 1145 |
| `tonic_inh_g` | `()` | данные | DESIGN 2026 | 1150 |
| `background_shared` | `1.0` | данные | DESIGN 2026 | 1151 |
| `background_patch_px` | `4.0` | обоснование без ссылки |  | 1154 |
| `background_fast_ms` | `20.0` | обоснование без ссылки |  | 1157 |
| `background_slow_ms` | `2000.0` | обоснование без ссылки |  | 1158 |
| `background_gray` | `( ("L23", 534 / 1606), ("L4", 353 / 2111), ("L5", 389 / 1…` | данные | Binzegger 2004; Potjans & Diesmann 2014 | 1165 |
| `lgn_l6` | `(0.0, 20, 85.0)` | данные | Binzegger 2004; Potjans & Diesmann 2014 | 1168 |
| `thalamic_pv_ratio` | `2.0` | данные | Binzegger 2004; Potjans & Diesmann 2014 | 1169 |
| `inh_gain_per_spike` | `0.004` | предположение | Vogels 2011 | 1174 |
| `inh_gain_tau_ms` | `10000.0` | предположение | Vogels 2011 | 1175 |
| `dopamine_tau_ms` | `1000.0` | предположение |  | 1185 |
| `dopamine_half` | `3.2` | предположение |  | 1186 |
| `noradrenaline_tau_ms` | `2000.0` | предположение |  | 1188 |
| `noradrenaline_half` | `4.0` | предположение |  | 1189 |
| `galanin_tau_ms` | `2000.0` | данные | Saper 2001 | 1192 |
| `galanin_half` | `4.0` | данные | Saper 2001 | 1193 |
| `serotonin_tau_ms` | `1000.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1200 |
| `serotonin_half` | `2.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1201 |
| `acetylcholine_tau_ms` | `200.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1202 |
| `acetylcholine_half` | `1.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1203 |
| `orexin_tau_ms` | `5000.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1204 |
| `orexin_half` | `15.0` | предположение | Hangya et al. 2015; Hassani & Jones 2005; Jacobs & Fornal 1999 | 1205 |
| `adenosine_tau_ms` | `18 * 3600 * 1000.0` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1213 |
| `adenosine_sleep_tau_ms` | `4 * 3600 * 1000.0` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1214 |
| `adenosine_basal_hz` | `0.07` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1215 |
| `adenosine_sleep_basal_hz` | `0.0` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1216 |
| `adenosine_half` | `0.21` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1217 |
| `sleep_compression` | `20.0` | предположение | Attwell & Laughlin 2001; Beersma & Borbély 1984; Borbély 1982; Nádasdy 1999 | 1218 |
| `receptors` | `()` | обоснование без ссылки |  | 1221 |
| `receptor_conductance` | `()` | регулятор |  | 1226 |
| `thalamic_ach` | `False` | флаг |  | 1230 |
| `e_k_mv` | `-100.0` | данные | McCormick & Prince 1987; https://doi.org/10.1113/jphysiol.1987.sp016774 | 1234 |
| `ach_suppression` | `0.8` | данные | Hasselmo 1995 | 1237 |
| `birth_hour` | `8.0` | предположение |  | 1241 |
| `scn_peak_hour` | `14.0` | предположение |  | 1242 |
| `scn_mv` | `45.0` | предположение |  | 1243 |
| `sensory_size` | `2048` | данные | Spoendlin & Schrott 1989; https://doi.org/10.1016/0378-5955(89)90056-7 | 1253 |
| `cochlea_bands` | `64` | данные | Spoendlin & Schrott 1989; https://doi.org/10.1016/0378-5955(89)90056-7 | 1254 |
| `cochlea_low_hz` | `100.0` | данные | Spoendlin & Schrott 1989; https://doi.org/10.1016/0378-5955(89)90056-7 | 1255 |
| `cochlea_high_hz` | `8000.0` | данные | Spoendlin & Schrott 1989; https://doi.org/10.1016/0378-5955(89)90056-7 | 1256 |
| `cochlea_speech_db` | `65.0` | данные | Pearsons et al. 1977 | 1258 |
| `cochlea_smooth_ms` | `2.5` | данные | Moore 2012; Plomp 1964 | 1261 |
| `cochlea_max_hz` | `250.0` | данные | Sachs & Abbas 1974 | 1264 |
| `cochlea_adapt_ms` | `40.0` | данные | Westerman & Smith 1984 | 1267 |
| `cochlea_onset` | `1.5` | данные | Westerman & Smith 1984 | 1268 |
| `brainstem_links` | `( ("nerve", "cn.E", 6, 0, 2.0), ("nerve", "cn.I", 4, 1, 2…` | предположение | Cao & Oertel 2010; Golding & Oertel 1998; Ngodup et al. 2020 | 1280 |
| `cn_d_stellate` | `(0.105, 10)` | данные | Ngodup et al. 2020; Oertel et al. 1990 | 1303 |
| `k_sensory` | `20` | обоснование без ссылки |  | 1307 |
| `a1_thalamic_bands` | `5` | обоснование без ссылки |  | 1311 |
| `relay_local_inhibition` | `False` | флаг |  | 1316 |
| `nucleus_sheet` | `(("entorhinal", 10900.0, 0.125, 0.37 / 0.84, 0.54 / 0.84),)` | данные | Couey et al. 2013; Gatome et al. 2010; Huang et al. 2024; Naumann et al. 2016; https://doi.org/10.1002/cne.23865; https://doi.org/10.1016/j.neuroscience.2010.06.048; https://doi.org/10.1038/nn.3310):; https://doi.org/10.7554/eLife.92854 | 1326 |
| `dg_ec_pool` | `1` | данные | ModelDB 2063 | 1331 |
| `dg_ec_tm` | `False` | флаг | Bird et al. 2024; Madar et al. 2019 | 1335 |
| `prc_zone` | `False` | флаг | Samarth et al. 2017; Suzuki & Amaral 1994; https://doi.org/10.1007/s00429-016-1210-4; https://doi.org/10.1523/JNEUROSCI.14-03-01856.1994 | 1342 |
| `prc_axons` | `35` | данные | Fetz 1991; Potjans & Diesmann 2014; https://doi.org/10.1093/cercor/bhs358 | 1350 |
| `retina_rows` | `16` | данные | Rayner 1998 | 1359 |
| `retina_cols` | `56` | данные | Rayner 1998 | 1360 |
| `retina_center_px` | `0.7` | предположение | Kuffler 1953 | 1365 |
| `retina_surround_px` | `1.5` | предположение | Kuffler 1953 | 1366 |
| `retina_rate_hz` | `150.0` | предположение | Kuffler 1953 | 1367 |
| `retina_maintained_hz` | `16.0` | данные | Tailby et al. 2007; Troy & Lee 1994; https://resolve.cambridge.org/core/journals/visual-neuroscience/article/steady-discharges-of-macaque-retinal-ganglion-cells/5159E0D1C6487EF8EF4928EE0F14305E | 1374 |
| `relay_driver_psp_mv` | `8.0` | данные | Reppas & Reid 1999; Sherman & Guillery 1998 | 1378 |
| `fovea_col` | `28.0` | обоснование без ссылки |  | 1381 |
| `v1_colliculus` | `(20, 0.5)` | предположение |  | 1384 |
| `saccade_share` | `0.05` | предположение | Keller 1974; Sparks 1978 | 1388 |
| `periphery_scale` | `4` | предположение | Curcio & Allen 1990; Perry & Cowey 1984 | 1394 |
| `periphery_fields` | `4` | предположение | Curcio & Allen 1990; Perry & Cowey 1984 | 1395 |
| `fixation_ms` | `225.0` | данные | Rayner 1998 | 1397 |
| `saccade_ms` | `30.0` | данные | Rayner 1998 | 1398 |
| `hand_cells` | `8` | предположение |  | 1400 |
| `save_path` | `os.environ.get("BRAIN_SAVE", str(BRAINS / "brain.pt"))` | техническое |  | 1405 |
| `autosave` | `True` | техническое |  | 1406 |
<!-- params:end -->
