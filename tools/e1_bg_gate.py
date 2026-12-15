"""
б4б (docs/archive/CHAT_PLAN.md шаг 4, PBWM_TRANSFER): E1 без учителя S/R — когда писать и когда читать, решают
ворота BG Lindahl (2 канала «писать / читать», tools/bg_phrase.py gates=2), веса входов выучены в стенде
фразы (правило PBWM + AChDecay, ISSUES 48) и перенесены (строка агента b стенда → испытание b).

E1 — сеть E1Net (tools/e1_in_brain.py) на синтетических словах, как e1_recall: слово — 20 клеток по 40 Гц
200 мс, иначе 2 Гц; счётчик позиции и «повтори» (сброс счётчика) — по расписанию учителя (ISSUES 28).
Позицию выбирает стриатум E1 совпадением «позиция k И сигнал задачи» (подбор, ISSUES 29/38); сигнал задачи
записи S и чтения R теперь не от учителя, а от ворот: в начале каждого периода (слово i или чтение k) BG
делает пробу (покой 300 мс + окно 100 мс) со входами «пришло слово» (период записи со словом) и
«повторяю» (период чтения) и решает: открыт «писать» → S на такте 0–300 мс периода, открыт «читать» → R весь
период. Костыль связки: BG — отдельная сеть со своим временем, проба BG «мгновенна» для E1 (ISSUES 49).

Проверка — как e1_recall: вывод по позициям (верно / молчит после конца), ответ во время записи.

    PYTHONPATH=tools:. .venv/bin/python tools/e1_bg_gate.py g=/tmp/bgl/phr2a_s1b_g.pt B=16 seed=1
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

from bg_learn import DELAY_STEPS, PAR, THRESHOLD, WIN, msn_channels
from bg_lindahl import DT as BDT
from bg_select import go_nogo_par
from e1_bg import NWORD
from e1_in_brain import LMAX, READS, REPEATS, T, E1Net
from e1_slot import DT, P

WORDS = "АБВГД"


class Gates:
    """Ворота BG Lindahl на 2 канала с выученными весами входов g [B, nC, 2] (признаки «слово», «повторяю»)."""

    def __init__(self, gfile: str, B: int, seed: int, dev: str, n_dec: int, warm: float = 1000.0,
                 rest: float = 300.0):
        d = torch.load(gfile, weights_only=False)
        o = d["opts"]
        par = go_nogo_par(json.load(open(os.path.expanduser(o.get("par", PAR)))), 2)
        # Входы коры — ровно на время BG: прогрев + n_dec проб (покой + окно), как в bg_phrase. Не «с запасом»:
        # oscillating() (bg_tune) режет фон на полупериоды ритма по всему sim_time — при 1e9 мс ~4e7 генераторов
        # на вход, ~20 ГБ ОЗУ, WSL падал по OOM (2026-11-30).
        old_stop = float(par["simu"]["sim_time"])
        par["simu"]["sim_time"] = warm + n_dec * (rest + WIN) + 100.0
        for nd in par["node"].values():
            for st in nd.get("spike_setup") or []:
                if st.get("t_stop") is not None and float(st["t_stop"]) == old_stop:
                    st["t_stop"] = par["simu"]["sim_time"]
        self.net, self.cells, self.base, self.w_ampa, self.w_nmda, self.chan, self.is_d2 = msn_channels(
            par, {"C1": 1.0, "C2": 1.0}, 2, B, seed, dev)
        assert torch.equal(self.chan.cpu(), d["chan"]) and torch.equal(self.is_d2.cpu(), d["is_d2"]), "раскладка клеток"
        self.g = d["g"][:B].to(dev)
        self.sn = [torch.arange(self.net.off["SN"][0] + c, self.net.off["SN"][1], 2, device=dev) for c in range(2)]
        self.steps_rest, self.steps_win = int(round(rest / BDT)), int(round(WIN / BDT))
        self.B, self.dev = B, dev
        for _ in range(int(round(warm / BDT))):
            self.net.step()

    def decide(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 2] — признаки пробы. Покой + окно; возвращает открыт ли канал [B, 2] (SNr < 14 Гц)."""
        net = self.net
        for _ in range(self.steps_rest):
            net.step()
        lam = self.base[None, :] * (self.g * x[:, None, :]).sum(-1) * (BDT * 1e-3)
        n_sn = torch.zeros(self.B, 2, device=self.dev)
        for _ in range(self.steps_win):
            c = torch.poisson(lam)
            slot = (net.k + DELAY_STEPS) % net.D
            net.ring[slot, 0][:, self.cells] += (c * self.w_ampa).to(net.ring.dtype)
            net.ring[slot, 1][:, self.cells] += (c * self.w_nmda).to(net.ring.dtype)
            s = net.step()
            for ch in range(2):
                n_sn[:, ch] += s[:, self.sn[ch]].float().sum(1)
        hz = n_sn / torch.tensor([len(x) for x in self.sn], device=self.dev) / (WIN / 1000.0)
        self.last_hz = hz
        return hz < THRESHOLD


def main(o: dict) -> None:
    dev = o.get("device", "cuda")
    seed = int(o.get("seed", 1))
    B = int(o.get("B", 16))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    gates = Gates(o["g"], B, seed, dev, n_dec=(LMAX + REPEATS * READS) * int(o.get("bg_only", 1)),
                  warm=float(o.get("warm", 1000.0)), rest=float(o.get("rest", 300.0)))   # проба BG — в начале каждого периода
    print(f"ворота BG готовы за {time.time() - t0:.0f} с", flush=True)
    if "bg_only" in o:   # замер ворот без E1: та же последовательность проб, n фраз подряд (без пластичности)
        n_ph = int(o["bg_only"])
        length = torch.where(torch.arange(B, device=dev) % 2 == 0, LMAX, LMAX - 1)
        seq = [("w", i) for i in range(LMAX)] + [("r", k) for _ in range(REPEATS) for k in range(READS)]
        for f in range(n_ph):
            row_w, row_r, hz_all = [], [], []
            for kind, i in seq:
                word_on = torch.full((B,), kind == "w", device=dev) & (torch.tensor(i if kind == "w" else 0) < length)
                x = torch.stack([word_on.float(), torch.full((B,), float(kind == "r"), device=dev)], 1)
                op = gates.decide(x).float()
                hz_all.append(gates.last_hz)
                if kind == "w":
                    m = i < length
                    row_w.append(f"сл{i + 1} писать {float(op[m, 0].mean()):.2f} читать {float(op[m, 1].mean()):.2f}")
                else:
                    row_r.append(op)
            r = torch.stack(row_r)
            print(f"фраза {f + 1}: " + ", ".join(row_w) + f"; «повторяю»: писать {float(r[..., 0].mean()):.2f}, "
                  f"читать {float(r[..., 1].mean()):.2f}; SNr {float(torch.stack(hz_all).mean()):.1f} Гц", flush=True)
        return
    phrase = torch.randint(0, P, (B, LMAX), generator=gen).to(dev)
    length = torch.where(torch.arange(B, device=dev) % 2 == 0, LMAX, LMAX - 1)
    net = E1Net(LMAX, s_mode="gate", B=B, dev=dev)
    net.r_mode = "gate"
    net.s_enable[:] = False
    net.r_enable[:] = False
    ar = torch.arange(B, device=dev)
    ans_read = torch.zeros(REPEATS, READS, B, P, device=dev)
    ans_write = torch.zeros(LMAX, B, P, device=dev)
    dec = []                                     # (вид, номер, открыт [B, 2])
    pi_seen = -1
    t0 = time.time()
    for step in range(int(round(net.total / DT))):
        t = step * DT
        pi = net.pi
        while pi + 1 < len(net.periods) and t >= net.periods[pi + 1][0]:
            pi += 1
        p0, kind, idx = net.periods[pi]
        if t >= p0 and pi != pi_seen:
            pi_seen = pi
            word_on = torch.full((B,), kind == "w", device=dev) & ((idx if kind == "w" else 0) < length)
            x = torch.stack([word_on.float(), torch.full((B,), float(kind == "r"), device=dev)], 1)
            op = gates.decide(x)
            net.s_enable, net.r_enable = op[:, 0], op[:, 1]
            dec.append((kind, idx, op.cpu()))
        ph = t - p0 if t >= p0 else -1.0
        wr = torch.full((B, P), 2.0, device=dev)
        if kind == "w" and 0 <= ph < 200:
            m = idx < length
            wr[ar[m], phrase[m, idx]] = 40.0
        wc = torch.poisson(wr * NWORD * 1e-3 * DT)
        a = net.step(t, wc)
        if kind == "r" and 0 <= ph < 300:
            ans_read[idx[0], idx[1]] += a
        if kind == "w" and 0 <= ph < 600:
            ans_write[idx] += a
    ans_read = ans_read / 40 / 0.3
    ans_write = ans_write / 40 / 0.6
    print(f"E1 с воротами BG: {B} испытаний, длины {length.tolist()}, {time.time() - t0:.0f} с", flush=True)
    for kind_, nm, ch in (("w", "запись", 0), ("r", "чтение", 1)):
        ops = torch.stack([d[2] for d in dec if d[0] == kind_])
        print(f"  ворота на периодах «{nm}»: писать {float(ops[..., 0].float().mean()):.2f}, "
              f"читать {float(ops[..., 1].float().mean()):.2f}")
    leak = ans_write.max(2).values > 10
    print(f"  ответ во время записи: «сказал» в {int(leak.sum())}/{leak.numel()} окнах")
    th = 10.0
    for r in range(REPEATS):
        ok = torch.ones(B, dtype=torch.bool, device=dev)
        line = []
        for k in range(READS):
            a = ans_read[r, k]
            said = a > th
            right = (said.sum(1) == 1) & (a.argmax(1) == phrase[:, min(k, LMAX - 1)]) & (k < length)
            silent = ~said.any(1) & (k >= length)
            good = right | silent
            ok &= good
            line.append(f"поз. {k + 1}: {int((good & (k < length)).sum())}/{int((k < length).sum())}"
                        f" (молчит после конца {int((good & (k >= length)).sum())}/{int((k >= length).sum())})")
        print(f"  вывод {r + 1}: " + "; ".join(line) + f" → фраза целиком {int(ok.sum())}/{B}", flush=True)
    for b in range(B):
        outs = []
        for r in range(REPEATS):
            w = ""
            for k in range(READS):
                a = ans_read[r, k, b]
                w += WORDS[int(a.argmax())] if (a > th).sum() == 1 else ("·" if (a > th).sum() == 0 else "?")
            outs.append(w)
        print(f"    {''.join(WORDS[x] for x in phrase[b, :length[b]].tolist()):3s} → " + " | ".join(outs))


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
