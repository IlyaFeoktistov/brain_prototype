"""
Сверка переноса e-prop (brain/eprop.py) с кодом авторов — опыт рис. 3 (накопление свидетельств, ALIF, random e-prop).

    PYTHONPATH=. .venv/bin/python tools/eprop_bench.py check=1            # градиенты онлайн-e-prop = автодифф той же сети
    PYTHONPATH=. .venv/bin/python tools/eprop_bench.py seed=1 [device=cpu] # учёба до ошибки 0.07 (авторы: 200–500 повторов,
                                                                           #  наш прогон их кода — 542, runs/eprop_fig3_random.log)
Задача — generate_click_task_data авторов (tools.py): 7 подсказок слева/справа по 100 мс через 150 мс, пауза, в последние
150 мс — сигнал «ответь»; ответ — какой стороны подсказок больше.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch

from brain.eprop import Adam, EpropALIF

N_IN, N_CUES, T_CUE, T_INT, RECALL = 40, 7, 100, 150, 150
SEQ = T_INT * 7 + 1200
F0 = 40.0 / 1000.0


def click_task(rng: np.random.RandomState, batch: int):
    """generate_click_task_data авторов (p_group 0.3, 4 группы входов по 10: лево, право, «ответь», шум f0/4)."""

    n_ch = N_IN // 4
    pc = np.array([0.3, 0.7], dtype=np.float32)
    idx = rng.choice([0, 1], batch)
    probs = np.stack([pc[idx], pc[1 - idx]], 1)
    cues = np.stack([rng.choice([0, 1], N_CUES, p=probs[b]) for b in range(batch)])
    p = np.zeros((batch, SEQ, N_IN))
    silence = T_INT - T_CUE
    for b in range(batch):
        for k in range(N_CUES):
            c = cues[b, k]
            p[b, silence + k * T_INT: silence + k * T_INT + T_CUE, c * n_ch:(c + 1) * n_ch] = F0
    p[:, -RECALL:, 2 * n_ch:3 * n_ch] = F0
    p[:, :, 3 * n_ch:] = F0 / 4.0
    x = (p > rng.rand(*p.shape)).astype(np.float32)
    target = (cues.sum(1) > N_CUES // 2).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(target)


def autodiff_grads(net: EpropALIF, x, target, reg_f0=0.01, reg_c=1.0):
    """Та же сеть автодиффом с остановкой градиента по спайкам рекурренции и сброса (autodiff-вариант авторов)."""

    class Spike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, vs):
            ctx.save_for_backward(vs)
            return (vs > 0).float()

        @staticmethod
        def backward(ctx, dy):
            (vs,) = ctx.saved_tensors
            return dy * (1 - vs.abs()).clamp(min=0) * net.damp

    class RandFB(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fz, w):
            ctx.save_for_backward(fz)
            return fz @ w

        @staticmethod
        def backward(ctx, dy):
            (fz,) = ctx.saved_tensors
            return dy @ net.B.T, fz.T @ dy

    w_in = net.w_in.clone().requires_grad_()
    w_rec = net.w_rec.clone().requires_grad_()
    w_out = net.w_out.clone().requires_grad_()
    Bn, T, _ = x.shape
    nr = net.n_rec
    v = torch.zeros(Bn, nr); b = torch.zeros(Bn, nr); z = torch.zeros(Bn, nr); zl = torch.zeros(Bn, nr)
    r = torch.zeros(Bn, nr); fz = torch.zeros(Bn, nr)
    wr = w_rec.masked_fill(net.diag, 0.0)
    zs, los = [], []
    for t in range(T):
        zs_ = z.detach()
        b = net.rho * b + zl
        v = net.alpha * v + x[:, t] @ w_in + zs_ @ wr - zs_ * net.thr
        vs = (v - (net.thr + net.beta * b)) / net.thr
        refr = r > 0
        zn = torch.where(refr, torch.zeros_like(v), Spike.apply(vs))
        z, zl = zn, zn
        r = (r + net.n_ref * z.detach() - 1).clamp(0, net.n_ref)
        fz = net.kappa * fz + (1 - net.kappa) * z
        zs.append(z)
        if t >= T - RECALL:
            los.append(RandFB.apply(fz, w_out))
    lo = torch.stack(los, 1)
    loss_cls = torch.nn.functional.cross_entropy(lo.reshape(-1, net.n_out), target[:, None].expand(-1, RECALL).reshape(-1))
    av = torch.stack(zs, 1).mean((0, 1))
    loss = loss_cls + (reg_c * (av - reg_f0) ** 2).sum()
    loss.backward()
    return {"in": w_in.grad, "rec": w_rec.grad.masked_fill(net.diag, 0.0), "out": w_out.grad}


def main() -> None:
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    seed = int(o.get("seed", 1))
    torch.manual_seed(seed)
    torch.set_num_threads(int(o.get("threads", 2)))
    dev = o.get("device", "cpu")
    rng = np.random.RandomState(seed)
    if o.get("check") == "1":
        net = EpropALIF(N_IN, 50, 50, 2, seed)
        x, y = click_task(rng, 4)
        _, z, g = net.run(x, RECALL, y)
        ga = autodiff_grads(net, x, y)
        for k in g:
            rel = float((g[k] - ga[k]).abs().max() / ga[k].abs().max())
            print(f"градиент {k}: макс. отн. расхождение {rel:.2e} (масштаб {float(ga[k].abs().max()):.2e})")
        print(f"частота сети {float(z.mean()) * 1000:.1f} Гц")
        return
    net = EpropALIF(N_IN, 50, 50, 2, seed, device=dev)
    opt = Adam({"in": net.w_in, "rec": net.w_rec, "out": net.w_out}, lr=0.005)
    batch, t0 = int(o.get("batch", 32)), time.time()
    errs = []
    for it in range(int(o.get("iters", 2000))):
        if it % 10 == 0:
            x, y = click_task(rng, batch)
            lo, z, _ = net.run(x.to(dev), RECALL, y.to(dev), learn=False)
            err = float((lo.mean(1).argmax(-1).cpu() != y).float().mean())
            errs.append(err)
            print(f"повтор {it}: ошибка {np.mean(errs[-1:]):.3f}, частота {float(z.mean()) * 1000:.1f} Гц "
                  f"[{time.time() - t0:.0f} с]", flush=True)
            if it > 0 and err < 0.07:
                es = []
                for _ in range(8):
                    x, y = click_task(rng, batch)
                    lo, _, _ = net.run(x.to(dev), RECALL, y.to(dev), learn=False)
                    es.append(float((lo.mean(1).argmax(-1).cpu() != y).float().mean()))
                print(f"  проверка 8 пачек: {np.mean(es):.3f}", flush=True)
                if np.mean(es) < 0.07:
                    print(f"ГОТОВО: ошибка < 0.07 на повторе {it} (авторы: 200–500; их код у нас — 542) "
                          f"[{time.time() - t0:.0f} с]", flush=True)
                    return
        x, y = click_task(rng, batch)
        _, _, g = net.run(x.to(dev), RECALL, y.to(dev))
        opt.step(g)
    print("не сошлось за отведённые повторы", flush=True)


if __name__ == "__main__":
    main()
