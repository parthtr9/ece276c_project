"""Episode rollout + metric computation."""
import time
import numpy as np

from . import config as C
from .env import internal_force
from .geom import tilt_deg


def rollout(env, ctrl, params, seed, record=False, hook=None):
    obs = env.reset(params, seed=seed)
    ctrl.reset()
    N = env.n_steps
    log = dict(t=np.zeros(N), tilt=np.zeros(N), pos_err=np.zeros(N), squeeze=np.zeros(N),
               f_int=np.zeros(N), lat=np.zeros(N), box_p=np.zeros((N, 3)), alpha=np.ones(N))
    failed = False
    for k in range(N):
        t0 = time.perf_counter()
        taus = ctrl(obs, k)
        log["lat"][k] = time.perf_counter() - t0
        if hook is not None:
            taus = hook(env, obs, k, taus)
        obs = env.step(taus)
        st = obs["_true"]
        _, (pd, _, _) = env.ref_at(min(k + 1, N - 1))
        ph = [st["box_p"] + st["box_R"] @ g for g in (np.array([-C.HANDLE_X, 0, 0]), np.array([C.HANDLE_X, 0, 0]))]
        sq, fi = internal_force(st["wrench"], st["box_p"], ph)
        log["t"][k] = obs["t"]; log["tilt"][k] = tilt_deg(st["box_R"])
        log["pos_err"][k] = np.linalg.norm(st["box_p"] - pd) * 1e3
        log["squeeze"][k] = sq; log["f_int"][k] = fi; log["box_p"][k] = st["box_p"]
        log["alpha"][k] = getattr(ctrl, "alpha", 1.0)
        if not np.all(np.isfinite(st["box_p"])) or log["pos_err"][k] > 300:
            failed = True
            for key in ("tilt", "pos_err", "f_int"):
                log[key][k:] = log[key][k]
            break
    log["sat"] = env.sat_events
    log["failed"] = failed
    return log


def metrics(log, step_time=None):
    m = dict(
        tilt_rms=float(np.sqrt(np.mean(log["tilt"] ** 2))),
        tilt_peak=float(np.max(log["tilt"])),
        pos_rms=float(np.sqrt(np.mean(log["pos_err"] ** 2))),
        fint_rms=float(np.sqrt(np.mean(log["f_int"] ** 2))),
        fint_peak=float(np.max(log["f_int"])),
        sat=int(log["sat"]),
        lat_ms=float(np.mean(log["lat"]) * 1e3),
        failed=bool(log["failed"]),
    )
    if step_time is not None:
        m.update(settling(log, step_time))
    return m


def settling(log, t_step, t_end=4.5, band=0.02):
    """2% settling of the box position error after the payload step, measured during the
    hold phase [t_step, t_end]. Band is relative to the step-induced deviation."""
    t = log["t"]
    e = np.convolve(log["pos_err"], np.ones(5) / 5, mode="same")   # ~20 ms smoothing
    w = (t >= t_step) & (t <= t_end)
    tt, ee = t[w], e[w]
    e_final = np.mean(ee[tt > t_end - 0.3])
    e_pre = np.mean(e[(t > t_step - 0.3) & (t < t_step)])
    peak = np.max(np.abs(ee - e_final))
    tol = max(band * peak, 0.2)       # never tighter than 0.2 mm (residual-jitter floor)
    outside = np.where(np.abs(ee - e_final) > tol)[0]
    ts = (tt[outside[-1]] - t_step) if len(outside) else 0.0
    return dict(settle_s=float(ts), step_peak_mm=float(np.max(ee)), step_ss_mm=float(e_final),
                step_pre_mm=float(e_pre))
