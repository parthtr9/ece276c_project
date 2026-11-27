"""Learned residual: features, privileged-teacher data generation, GRU ensemble,
uncertainty gate, and the residual controllers A1 (ungated) / A2 (gated)."""
import os
import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .controllers import ComputedTorque, Teacher
from .geom import rot_err

K_HIST = 32
FEAT_DIM = 2 * 41 + 6
OUT_DIM = 14
AUX_DIM = 12


# ----------------------------------------------------------------- features
def features(env, obs, k):
    refs, (pd, _, _) = env.ref_at(k)
    f = []
    for i in range(2):
        qd, dqd, _ = refs[i]
        f += [obs["q"][i], obs["dq"][i], obs["tau"][i], obs["w"][i],
              obs["q"][i] - qd, obs["dq"][i] - dqd]
    f += [obs["box_p"] - pd, rot_err(obs["box_R"], np.eye(3))]
    return np.concatenate(f).astype(np.float32)


class History:
    def __init__(self, k=K_HIST, dim=FEAT_DIM):
        self.buf = np.zeros((k, dim), np.float32)
        self.n = 0

    def push(self, x):
        if self.n == 0:
            self.buf[:] = x
        else:
            self.buf[:-1] = self.buf[1:]
            self.buf[-1] = x
        self.n += 1
        return self.buf


# ----------------------------------------------------------------- model
class ResidualNet(nn.Module):
    def __init__(self, arch="gru", hidden=96, k=K_HIST, in_dim=FEAT_DIM):
        super().__init__()
        self.arch = arch
        if arch == "gru":
            self.enc = nn.GRU(in_dim, hidden, batch_first=True)
            z_dim = hidden
        elif arch == "split":      # ablation "no partner": one GRU per arm, own-arm inputs only
            own = 41 + 6
            self.enc = nn.ModuleList([nn.GRU(own, hidden, batch_first=True) for _ in range(2)])
            self.head = nn.ModuleList([nn.Sequential(nn.Linear(hidden + own, 128), nn.ELU(),
                                                     nn.Linear(128, 128), nn.ELU()) for _ in range(2)])
            self.out = nn.ModuleList([nn.Linear(128, 7) for _ in range(2)])
            self.aux = nn.ModuleList([nn.Linear(128, 6) for _ in range(2)])
            return
        elif arch == "mlp":        # ablation: MLP on the flattened history
            self.enc = nn.Sequential(nn.Linear(k * in_dim, 256), nn.ELU(), nn.Linear(256, hidden), nn.ELU())
            z_dim = hidden
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(nn.Linear(z_dim + in_dim, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU())
        self.out = nn.Linear(128, OUT_DIM)
        self.aux = nn.Linear(128, AUX_DIM)

    @staticmethod
    def _own(x, i):
        return torch.cat([x[..., 41 * i:41 * i + 41], x[..., 82:88]], dim=-1)

    def forward(self, x):            # x: (B, k, D) normalized
        if self.arch == "split":
            rs, auxs = [], []
            for i in range(2):
                xi = self._own(x, i)
                _, h = self.enc[i](xi)
                hc = self.head[i](torch.cat([h[-1], xi[:, -1]], 1))
                rs.append(torch.tanh(self.out[i](hc))); auxs.append(self.aux[i](hc))
            return torch.cat(rs, 1), torch.cat(auxs, 1)
        if self.arch == "gru":
            _, h = self.enc(x)
            z = h[-1]
        else:
            z = self.enc(x.flatten(1))
        hcat = self.head(torch.cat([z, x[:, -1]], dim=1))
        return torch.tanh(self.out(hcat)), self.aux(hcat)   # residual / DTAU_MAX ,  next wrench (normalized)


class Ensemble:
    def __init__(self, nets, stats):
        self.nets = nets
        self.stats = stats
        for n in self.nets:
            n.eval()
        self.mu = torch.tensor(stats["x_mu"]); self.sd = torch.tensor(stats["x_sd"])

    @torch.no_grad()
    def predict(self, hist):
        x = (torch.from_numpy(hist)[None] - self.mu) / self.sd
        outs, auxs = zip(*[n(x) for n in self.nets])
        r = torch.cat(outs).numpy()          # (M, 14) in units of DTAU_MAX
        a = torch.cat(auxs).numpy()
        return r, a

    def save(self, path):
        torch.save(dict(states=[n.state_dict() for n in self.nets], stats=self.stats,
                        arch=self.nets[0].arch), path)

    @staticmethod
    def load(path, n_models=None):
        d = torch.load(path, weights_only=False)
        nets = []
        for s in d["states"][:n_models]:
            n = ResidualNet(d["arch"], k=int(d["stats"].get("k", K_HIST))); n.load_state_dict(s); nets.append(n)
        return Ensemble(nets, d["stats"])


# ----------------------------------------------------------------- controllers
class ResidualController(ComputedTorque):
    """tau = tau_CT + alpha_t * DTAU_MAX * tanh(g(h_t))   (Eq. 1 of the proposal)."""

    def __init__(self, env, ens, gated=False, u0=1.0, s=0.1, every=2, alpha_tau=0.05,
                 feat_mask=None, gate_mode="both", **kw):
        super().__init__(env, **kw)
        self.gate_mode = gate_mode     # "both": max(spread, innovation) ; "sigma": spread only
        self.ens, self.gated, self.u0, self.s, self.every = ens, gated, u0, s, every
        self.name = "A2" if gated else "A1"
        self.sig0 = ens.stats["sig0"]; self.inn0 = ens.stats["inn0"]
        self.w_mu, self.w_sd = ens.stats["w_mu"], ens.stats["w_sd"]
        self.a_alpha = C.DT * every / (alpha_tau + C.DT * every)
        self.feat_mask = feat_mask
        self.reset()

    def reset(self):
        super().reset()
        self.hist = History(k=int(self.ens.stats.get("k", K_HIST)))
        self.r = [np.zeros(7), np.zeros(7)]
        self.alpha = 1.0
        self.w_pred = None
        self.u = 0.0
        self.inn_f = 0.0
        self.gate_log = []

    def __call__(self, obs, k):
        tau_b1 = super().__call__(obs, k)
        x = features(self.env, obs, k)
        if self.feat_mask is not None:
            x = x * self.feat_mask
        h = self.hist.push(x)
        if k % self.every == 0:
            r, a = self.ens.predict(h)
            mean = r.mean(0)
            self.r = [mean[:7] * C.DTAU_MAX, mean[7:] * C.DTAU_MAX]
            sig = float(r.std(0).mean())
            w_now = (np.concatenate(obs["w"]) - self.w_mu) / self.w_sd
            inn = 0.0 if self.w_pred is None else float(np.linalg.norm(w_now - self.w_pred) / np.sqrt(AUX_DIM))
            # low-pass the innovation: single noisy wrench samples should not trip the gate
            self.inn_f = inn if self.w_pred is None else (1 - self.a_alpha) * self.inn_f + self.a_alpha * inn
            self.gate_log.append((sig, self.inn_f))
            self.u = sig / self.sig0 if self.gate_mode == "sigma" else max(sig / self.sig0, self.inn_f / self.inn0)
            # warm-up: the gate is only active once the history window is real data
            # (calibration also excludes these steps)
            if self.gated and self.hist.n > self.hist.buf.shape[0]:
                a_t = 1.0 / (1.0 + np.exp(-(self.u0 - self.u) / self.s))
                self.alpha = (1 - self.a_alpha) * self.alpha + self.a_alpha * a_t
            self.w_pred = a.mean(0)
        return [tau_b1[i] + self.alpha * self.r[i] for i in range(2)]


# ----------------------------------------------------------------- data generation
class OU:
    def __init__(self, rng, sigma, theta=5.0):
        self.rng, self.sigma, self.theta = rng, np.asarray(sigma), theta
        self.x = np.zeros_like(self.sigma)

    def __call__(self):
        self.x += -self.theta * self.x * C.DT + self.sigma * np.sqrt(2 * self.theta * C.DT) * self.rng.normal(size=self.x.shape)
        return self.x


def collect_episode(env, params, seed, student=None, beta=None, noise=1.0):
    """Run one episode with a behaviour policy and record (features, teacher residual,
    next wrench). Behaviour: B1 + beta * teacher_residual + OU noise, or B1 + student."""
    from .controllers import ComputedTorque
    rng = np.random.default_rng(seed + 12345)
    b1 = ComputedTorque(env); te = Teacher(env)
    obs = env.reset(params, seed=seed)
    b1.reset(); te.reset()
    if student is not None:
        student.reset()
    if beta is None:
        beta = float(rng.uniform(0, 1))
    ou = OU(rng, noise * np.tile([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25], 2))
    N = env.n_steps
    X = np.zeros((N, FEAT_DIM), np.float32); Y = np.zeros((N, OUT_DIM), np.float32)
    W = np.zeros((N, AUX_DIM), np.float32)
    for k in range(N):
        tb = b1(obs, k)
        tt = te(obs, k)
        X[k] = features(env, obs, k)
        Y[k] = np.concatenate([tt[0] - tb[0], tt[1] - tb[1]])
        if student is not None:
            ts = student(obs, k)
            cmd = [ts[i] for i in range(2)]
        else:
            cmd = [tb[i] + beta * (tt[i] - tb[i]) for i in range(2)]
        n = ou()
        cmd = [cmd[0] + n[:7], cmd[1] + n[7:]]
        obs = env.step(cmd)
        W[k] = np.concatenate(obs["w"])
        if not np.all(np.isfinite(obs["_true"]["box_p"])):
            X, Y, W = X[:k], Y[:k], W[:k]
            break
    return X, Y, W


def windows(X, k=K_HIST):
    """Index helper: for each t returns the history window X[t-k+1 : t+1] (front-padded)."""
    pad = np.repeat(X[:1], k - 1, axis=0)
    Xp = np.concatenate([pad, X], 0)
    idx = np.arange(len(X))[:, None] + np.arange(k)[None]
    return Xp, idx


def feature_mask(kind="none"):
    """Ablation masks over the 88-d feature vector (per arm: q dq tau w e de = 7 7 7 6 7 7)."""
    m = np.ones(FEAT_DIM, np.float32)
    if kind == "none":
        return m
    if kind == "no_wrench":
        for i in range(2):
            m[41 * i + 21: 41 * i + 27] = 0
    else:
        raise ValueError(kind)
    return m
