"""Train the GRU residual ensemble on teacher labels.

usage: python scripts/train.py --data round0 [round1 ...] --out models/ensemble.pt
       [--arch gru|mlp] [--members 5] [--epochs 6] [--mask none|no_partner|no_wrench]
"""
import argparse, time
import numpy as np
import torch, torch.nn as nn
from _common import DATA, MODELS
from bimanual import config as C
from bimanual.learn import ResidualNet, Ensemble, K_HIST, FEAT_DIM, feature_mask

torch.set_num_threads(2)


def load(names):
    Xs, Ys, Ws, Ls = [], [], [], []
    for n in names:
        d = np.load(f"{DATA}/{n}.npz")
        Xs.append(d["X"]); Ys.append(d["Y"]); Ws.append(d["W"]); Ls.append(d["L"])
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ws), np.concatenate(Ls)


def build_padded(X, L, k):
    """Front-pad every episode with k-1 copies of its first row; return padded array and
    for every original sample the start index of its window."""
    parts, starts, off = [], [], 0
    o = 0
    for l in L:
        ep = X[o:o + l]; o += l
        pad = np.repeat(ep[:1], k - 1, 0)
        parts.append(np.concatenate([pad, ep]))
        starts.append(off + np.arange(l))
        off += l + k - 1
    return np.concatenate(parts), np.concatenate(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["round0"])
    ap.add_argument("--out", default=f"{MODELS}/ensemble.pt")
    ap.add_argument("--arch", default="gru")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--k", type=int, default=K_HIST)
    ap.add_argument("--mask", default="none")
    ap.add_argument("--stride", type=int, default=2, help="subsample steps per epoch")
    ap.add_argument("--aux_w", type=float, default=0.2)
    a = ap.parse_args()

    X, Y, W, L = load(a.data)
    mask = feature_mask(a.mask)
    X = X * mask
    n_ep = len(L)
    rng = np.random.default_rng(0)
    val_eps = set(rng.choice(n_ep, max(2, n_ep // 10), replace=False).tolist())
    ep_id = np.repeat(np.arange(n_ep), L)
    x_mu = X.mean(0); x_sd = X.std(0) + 1e-3
    w_mu = W.mean(0); w_sd = W.std(0) + 1e-3
    Xn = ((X - x_mu) / x_sd).astype(np.float32)
    Yn = np.clip(Y / np.tile(C.DTAU_MAX, 2), -0.95, 0.95).astype(np.float32)
    Wn = ((W - w_mu) / w_sd).astype(np.float32)
    Xp, starts = build_padded(Xn, L, a.k)
    is_val = np.isin(ep_id, list(val_eps))
    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0][::5]
    ar = np.arange(a.k)
    Xp_t = torch.from_numpy(Xp)

    def batch(ix):
        w = torch.from_numpy(starts[ix][:, None] + ar[None])
        return Xp_t[w], torch.from_numpy(Yn[ix]), torch.from_numpy(Wn[ix])

    nets, t0 = [], time.time()
    for m in range(a.members):
        torch.manual_seed(1000 + m)
        net = ResidualNet(a.arch, k=a.k)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = a.epochs * (len(tr_idx) // a.stride // 512)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        mrng = np.random.default_rng(m)
        it = 0
        for ep in range(a.epochs):
            perm = mrng.permutation(tr_idx)[: len(tr_idx) // a.stride]
            net.train()
            for b in range(0, len(perm) - 511, 512):
                xb, yb, wb = batch(perm[b:b + 512])
                r, aux = net(xb)
                loss = nn.functional.mse_loss(r, yb) + a.aux_w * nn.functional.mse_loss(aux, wb)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); sched.step(); it += 1
            net.eval()
            with torch.no_grad():
                vl, n = 0.0, 0
                for b in range(0, len(va_idx), 2048):
                    xb, yb, wb = batch(va_idx[b:b + 2048])
                    r, _ = net(xb); vl += ((r - yb) ** 2).mean().item() * len(xb); n += len(xb)
                var = float((Yn[va_idx] ** 2).mean())
            print(f"member {m} epoch {ep} train {loss.item():.4f} val {vl/n:.5f} "
                  f"(R2 {1 - vl/n/var:.3f})  {time.time()-t0:.0f}s", flush=True)
        nets.append(net)

    # offline epistemic-spread statistics on validation (closed-loop calibration is in calibrate_gate.py)
    with torch.no_grad():
        xb, _, wb = batch(va_idx[:20000])
        rs = torch.stack([n(xb)[0] for n in nets])
        sig = rs.std(0).mean(1).numpy()
    stats = dict(x_mu=x_mu.astype(np.float32), x_sd=x_sd.astype(np.float32), w_mu=w_mu, w_sd=w_sd,
                 sig0=float(np.percentile(sig, 95)), inn0=1.0, k=a.k, mask=a.mask, data=a.data)
    Ensemble(nets, stats).save(a.out)
    print("saved", a.out, "sig0(95%)", stats["sig0"])


if __name__ == "__main__":
    main()
