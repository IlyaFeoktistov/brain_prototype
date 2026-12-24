from __future__ import annotations

from pathlib import Path
import os
import threading
import time
import zipfile

import json

import torch

from brain import anatomy
from brain.config import BrainConfig, brain_path
from brain.engine import SpikingBrain


FORMAT_VERSION = 2
# Записи мозгов по очереди (поток мозга и автосохранение при остановке сервера).
_SAVE_LOCK = threading.Lock()


def meta(path: Path) -> Path:
    """Файл описания мозга: рядом с файлом мозга, «имя.pt.json»."""

    return Path(path).with_suffix(Path(path).suffix + ".json")


def describe_saved(path: Path) -> dict:
    """Что известно о сохранённом мозге без его загрузки; old — другой формат."""

    path = Path(path)
    info = {"name": path.name, "megabytes": round(path.stat().st_size / 2**20), "modified": path.stat().st_mtime}

    try:
        data = json.loads(meta(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {**info, "old": True}

    return {**info, **data, "old": data.get("version") != FORMAT_VERSION}


def _compile_default() -> bool:
    """Собранный шаг (cfg.compile_step) — настройка запуска, не мозга: опыты выключали его при сборке, выключенное
    сохранялось в файл и замедляло каждую загрузку в 1.85 раза (tools/speed_probe.py: 11.7 → 6.3 с на 1 с жизни,
    2026-12-24). BRAIN_COMPILE=0 — выключить."""

    import os

    return os.environ.get("BRAIN_COMPILE", "1") == "1"


class Mind:
    """
    Мозг целиком: конфигурация + синапсы + состояние нейронов. Всё
    сохраняется в один файл, поэтому прогресс обучения не теряется между
    запусками. Мозг — анатомический (docs/MODEL.md §1–2): колонки коры, ядра и
    пути по данным; поведение — только из цепей, без решений кода.
    """

    def __init__(self, cfg: BrainConfig):
        self.cfg = cfg

        # Новый мозг: зоны и пути по данным (загруженный их уже имеет).
        if not cfg.areas:
            anatomy.apply(cfg)

        self.brain = SpikingBrain(cfg)

    # ==============================================================
    # SAVE / LOAD
    # ==============================================================

    def save(self, path: str | None = None) -> Path:
        target = brain_path(path or self.cfg.save_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Своё имя временного файла у каждой записи и замок: две записи в один
        # .tmp сразу (поток мозга и автосохранение при остановке сервера, когда
        # запись гигабайтов дольше ожидания потока) склеивались в битый архив.
        tmp = target.with_suffix(f"{target.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")

        with _SAVE_LOCK:
            torch.save(
                {
                    "version": FORMAT_VERSION,
                    "saved_at": time.time(),
                    "config": self.cfg.to_dict(),
                    "brain": self.brain.state_dict(),
                },
                tmp,
            )
            # Проверка до подмены: оглавление архива читается (дёшево — только конец файла).
            try:
                zipfile.ZipFile(tmp).close()
            except zipfile.BadZipFile as error:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"сохранение {target.name} не прошло проверку ({error}); старый файл не тронут") from error
            # Атомарно: старое сохранение не портится,
            # если процесс упадёт посреди записи.
            tmp.replace(target)
        # Описание рядом (формат, размер) — список мозгов не читает гигабайты.
        meta(target).write_text(json.dumps({
            "version": FORMAT_VERSION, "size": self.cfg.size, "neurons": self.brain.n,
            "synapses": self.brain.synapse_count(), "timeMs": self.brain.time_ms, "saved": time.time(),
        }, ensure_ascii=False), encoding="utf-8")

        return target

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "Mind":
        path = brain_path(path)
        # mmap: массивы читаются с диска по мере копирования в мозг, а не
        # целиком в ОЗУ (файл 3.4 ГБ на мозг 388 тыс. — лишняя копия и своп).
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )

        if state.get("version") != FORMAT_VERSION:
            raise ValueError(
                f"Неизвестная версия сохранения: {state.get('version')}"
            )

        cfg = BrainConfig.from_dict(state["config"])
        cfg.save_path = str(path)
        cfg.compile_step = _compile_default()

        if device:
            cfg.device = device

        mind = cls(cfg)
        mind.brain.load_state_dict(state["brain"])

        return mind

    @classmethod
    def load_extended(cls, path: str, configure, device: str | None = None) -> "Mind":
        """
        Обученный мозг + новые зоны: конфиг из файла правит configure(cfg) (флаги новых зон, бюджет размера), мозг
        собирается заново, выученное прежних зон переносится по номерам клеток. Проводка прежних зон при той же
        затравке и том же устройстве та же — это проверяется (синапс в синапс), иначе ошибка. Новые зоны — как
        после сборки (без развития). Учить заново прежнее не нужно — только новое.
        """

        path = brain_path(path)
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if state.get("version") != FORMAT_VERSION:
            raise ValueError(f"Неизвестная версия сохранения: {state.get('version')}")
        cfg = BrainConfig.from_dict(state["config"])
        cfg.compile_step = _compile_default()
        if device:
            cfg.device = device
        old_names = [a.name for a in cfg.areas]
        configure(cfg)
        cfg.areas, cfg.pathways = (), ()                  # зоны и пути — заново по анатомии с новыми флагами
        mind = cls(cfg)
        b = mind.brain
        old = state["brain"]
        dyn = old["dynamic"]
        added = [nm for nm in b.areas if nm not in old_names]
        if [nm for nm in b.areas if nm in old_names] != old_names:
            raise ValueError(f"прежние зоны {old_names} собрались не все или не в том порядке: {list(b.areas)}")
        # Номер прежней клетки → новый: прежние зоны по порядку, затем служебные места (пустышки) после клеток.
        n_old = len(old["homeostasis"]["homeo_shift"]) if old.get("homeostasis") else b.n - sum(
            b.areas[nm].cells.stop - b.areas[nm].cells.start for nm in added)
        slots_old = n_old + b.DUMMY_NEURONS
        parts = [torch.arange(b.areas[nm].cells.start, b.areas[nm].cells.stop) for nm in old_names]
        idx = torch.cat(parts + [torch.arange(b.n, b.n_slots)])
        if len(idx) != slots_old:
            raise ValueError(f"клеток прежних зон {len(idx)} против {slots_old} в файле")
        idx = idx.to(b.device)
        syn = old["synapses"]
        pre = idx[syn["net_pre"].to(b.device).long()]
        if pre.shape != b.net_pre.shape or not torch.equal(pre, b.net_pre.long()):
            raise ValueError("проводка прежних зон не совпала с файлом (другая затравка, устройство или анатомия)")
        fresh = b._snapshot()
        out = {}
        for name, value in dyn.items():
            if name.startswith("circuit:"):
                out[name] = value
                continue
            cur = fresh[name]
            value = value.to(cur.device)
            k = value.shape[0] // slots_old if value.dim() and value.shape[0] % slots_old == 0 else 0
            if k and cur.shape[0] == b.n_slots * k:
                # По клетке (k = 1) или по веткам дендрита клетки (k веток подряд).
                cur = cur.clone().view(b.n_slots, k, *cur.shape[1:])
                cur[idx] = value.view(slots_old, k, *value.shape[1:]).to(cur.dtype)
                cur = cur.reshape(b.n_slots * k, *cur.shape[2:])
            elif value.shape == cur.shape:
                cur = value
            else:
                raise ValueError(f"состояние {name}: {tuple(value.shape)} в файле, {tuple(cur.shape)} в мозге")
            out[name] = cur
        for name, value in fresh.items():
            out.setdefault(name, value)                   # сети новых зон — как после сборки
        homeo = {}
        for k, v in (old.get("homeostasis") or {}).items():
            full = torch.zeros(b.n, device=b.device)
            full[idx[:n_old]] = v.to(b.device)
            homeo[k] = full
        b.load_state_dict({"dynamic": out, "time_ms": old["time_ms"], "homeostasis": homeo,
                           "synapses": {**syn, "net_pre": b.net_pre.clone()}, "generator": old["generator"]})
        cfg.save_path = str(path)
        return mind

