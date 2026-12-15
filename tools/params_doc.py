"""
Таблица параметров docs/PARAMETERS.md — из кода, чтобы числа и их происхождение не расходились с моделью.

Источник один: поля BrainConfig (brain/config.py) и комментарий над ними (группа полей под одним комментарием
делит его) плюс заголовок раздела (между линиями «# ----») — у раздела часто общий источник. Статус — по меткам в комментарии:
- «предположение» — [сверить…], [не измерено…], [долг…], [своё], «по смыслу», «из прежней схемы»;
- «подбор» — «подобран…», [подобрано…];
- «данные» — есть ссылка (DOI/URL, «Автор ГГГГ») или набор данных (Allen, synphys, ModelDB, код авторов);
- «регулятор» — «гомеостаз»/«регулятор» без ссылки;
- «обоснование без ссылки» — комментарий «почему» есть, источника нет;
- «нет комментария» — долг документации;
- «флаг» (bool), «техническое» (устройство, размер, ёмкости таблиц).

    .venv/bin/python tools/params_doc.py          # переписать раздел между метками в docs/PARAMETERS.md
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "brain" / "config.py"
DOC = ROOT / "docs" / "PARAMETERS.md"
BEGIN, END = "<!-- params:begin -->", "<!-- params:end -->"

REF = re.compile(r"(doi\.org/\S+|https?://\S+|[A-ZА-ЯÁ-Ž][\w'’\-]+(?: (?:et al\.|&|и) ?[\w'’\-]*)*,? (?:19|20)\d\d)")
DATASET = re.compile(r"Allen|synphys|patch-seq|ModelDB|Potjans|Table \d|Fig\. ?\d|код авторов|cyneuro|github\.com")
TECH = {"device", "compile_step", "save_path", "size", "seed", "event_overflow", "event_capacity", "min_spike_table",
        "max_spike_fraction", "areas", "pathways", "organs", "autosave"}
GUESS = re.compile(r"\[(сверить|не измерено|долг|своё|предположение)|по смыслу|из прежней схемы|на старом мозге", re.I)
TUNED = re.compile(r"подобран", re.I)
REGUL = re.compile(r"гомеостаз|регулятор", re.I)


def status(name: str, kind: str, comment: str) -> str:
    if name in TECH:
        return "техническое"
    if kind == "bool":
        return "флаг"
    if not comment:
        return "нет комментария"
    if GUESS.search(comment):
        return "предположение"
    if TUNED.search(comment):
        return "подбор"
    if REF.search(comment) or DATASET.search(comment):
        return "данные"
    if REGUL.search(comment):
        return "регулятор"
    return "обоснование без ссылки"


def fields() -> list[tuple[str, str, str, str, int]]:
    src = CONFIG.read_text()
    lines = src.split("\n")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BrainConfig")
    out, comment, header = [], "", ""
    prev_end = cls.body[0].lineno - 1
    for node in cls.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            prev_end = getattr(node, "end_lineno", prev_end)
            continue
        block = [l.strip()[1:].strip() for l in lines[prev_end:node.lineno - 1] if l.strip().startswith("#")]
        sep = [i for i, b in enumerate(block) if set(b) <= set("-")]
        if sep:
            # Заголовок раздела (между линиями) — свой; комментарий поля — после последней линии.
            header = " ".join(b for b in block[sep[0] + 1:sep[-1]] if not set(b) <= set("-")) or header
            block = block[sep[-1] + 1:]
            comment = ""
        if block:
            comment = " ".join(block)
        value = ast.get_source_segment(src, node.value) if node.value is not None else ""
        value = " ".join(value.split())
        if len(value) > 60:
            value = value[:57] + "…"
        text = comment + " " + header if comment else ""
        refs = sorted(set(m.group(0).rstrip(".,;)") for m in REF.finditer(text)))
        kind = ast.get_source_segment(src, node.annotation) or ""
        out.append((node.target.id, value, status(node.target.id, kind, text.strip()), "; ".join(refs)[:300], node.lineno))
        prev_end = node.end_lineno
    return out


def main() -> None:
    rows = fields()
    count: dict[str, int] = {}
    for r in rows:
        count[r[2]] = count.get(r[2], 0) + 1
    body = [BEGIN,
            f"Собрано tools/params_doc.py из brain/config.py: {len(rows)} полей — "
            + ", ".join(f"{k} {v}" for k, v in sorted(count.items(), key=lambda x: -x[1])) + ".",
            "Комментарий «почему так» — в коде у поля (строка указана); статус — по меткам комментария.",
            "",
            "| Поле | Значение | Статус | Ссылки из комментария | config.py |",
            "|---|---|---|---|---|"]
    for name, value, st, refs, line in rows:
        v = value.replace("|", "\\|")
        body.append(f"| `{name}` | `{v}` | {st} | {refs.replace('|', '/')} | {line} |")
    body.append(END)
    doc = DOC.read_text()
    if BEGIN in doc:
        doc = doc[:doc.index(BEGIN)] + "\n".join(body) + doc[doc.index(END) + len(END):]
    else:
        doc = doc.rstrip("\n") + "\n\n" + "\n".join(body) + "\n"
    DOC.write_text(doc)
    print(f"полей {len(rows)}: {count}")


if __name__ == "__main__":
    main()
