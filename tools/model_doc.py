"""
Таблицы docs/MODEL.md (зоны, пути) — из спецификации анатомии (brain/anatomy.py через anatomy.apply), чтобы
описание модели не расходилось с кодом. Мозг не строится — только спецификация.

    .venv/bin/python tools/model_doc.py [organs=words] [size=small]
"""

from __future__ import annotations

import sys
from pathlib import Path

from brain import anatomy
from brain.config import BrainConfig

DOC = Path(__file__).resolve().parent.parent / "docs" / "MODEL.md"


def put(doc: str, tag: str, lines: list[str]) -> str:
    begin, end = f"<!-- {tag}:begin -->", f"<!-- {tag}:end -->"
    block = "\n".join([begin, *lines, end])
    if begin in doc:
        return doc[:doc.index(begin)] + block + doc[doc.index(end) + len(end):]
    raise SystemExit(f"в MODEL.md нет метки {begin}")


def cell(x) -> str:
    return "" if x in (None, "", 0, 0.0, False, ()) else str(x).replace("|", "/")


def main(o: dict) -> None:
    cfg = BrainConfig()
    cfg.size = o.get("size", "small")
    cfg.organs = tuple(o.get("organs", "words").split(","))
    anatomy.apply(cfg)
    rates = getattr(anatomy, "RATES_HZ", {})
    layered = set(cfg.layered_areas)
    sheets = {x[0] for x in getattr(cfg, "nucleus_sheet", ())}
    zones = [f"Сборка: organs={','.join(cfg.organs)}, size={cfg.size} — зон {len(cfg.areas)}, путей {len(cfg.pathways)} "
             f"(tools/model_doc.py).", "",
             "| Зона | Что это | Устройство | Доля клеток | Частота покоя (цель), Гц | Пейсмейкер, Гц |",
             "|---|---|---|---|---|---|"]
    for a in cfg.areas:
        kind = ("колонка по слоям" if a.name in layered else
                f"сеть «{a.circuit}»" if a.circuit else "ядро листом" if a.name in sheets else "ядро")
        zones.append(f"| `{a.name}` | {cell(a.title)} | {kind} | {cell(a.share)} | {cell(rates.get(a.name))} | "
                     f"{cell(a.autonomous_hz)} |")
    paths = ["| Откуда | Куда | Направление | k (построено / по данным) | ВПСП, мВ | Мишень | Пластичность |",
             "|---|---|---|---|---|---|---|"]
    for p in cfg.pathways:
        k = f"{p.k}" + (f" / {p.k_data}" if p.k_data and p.k_data != p.k else "")
        plast = (p.modulator or "STDP") if p.plastic else ""
        paths.append(f"| `{p.src}` | `{p.dst}` | {cell(p.direction)} | {k} | {cell(p.psp_mv)} | {cell(p.post_type)} | "
                     f"{plast} |")
    doc = DOC.read_text()
    doc = put(doc, "zones", zones)
    doc = put(doc, "paths", paths)
    DOC.write_text(doc)
    print(f"зон {len(cfg.areas)}, путей {len(cfg.pathways)}")


if __name__ == "__main__":
    main(dict(kv.split("=", 1) for kv in sys.argv[1:]))
