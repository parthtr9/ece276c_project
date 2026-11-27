"""Render a rollout to an animated GIF (headless TinyRenderer), for the project video.

usage: python scripts/render.py --method A2 --scenario S4 --seed 0 --out results/A2_S4.gif"""
import argparse
import numpy as np
from PIL import Image
import pybullet as p
from _common import MODELS, RESULTS
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="A2")
    ap.add_argument("--scenario", default="S4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=f"{MODELS}/ensemble.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--size", type=int, default=360)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from bimanual.env import BimanualEnv, sample_params
    from bimanual.controllers import ComputedTorque, SlotineLiObject, Teacher
    from bimanual.learn import Ensemble, ResidualController
    from bimanual.rollout import rollout
    env = BimanualEnv()
    mk = {"B1": lambda: ComputedTorque(env), "B2": lambda: SlotineLiObject(env), "Oracle": lambda: Teacher(env),
          "A1": lambda: ResidualController(env, Ensemble.load(a.model)),
          "A2": lambda: ResidualController(env, Ensemble.load(a.model), gated=True)}
    ctrl = mk[a.method]()
    s = 900000 + 1000 * int(a.scenario[1]) + a.seed
    par = sample_params(np.random.default_rng(s), a.scenario)
    frames = []
    every = int(round(240 / a.fps))
    view = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.4], 1.7, 25, -22, 0, 2)
    proj = p.computeProjectionMatrixFOV(50, 1.0, 0.05, 5)

    def hook(env_, obs, k, taus):
        if k % every == 0:
            img = p.getCameraImage(a.size, a.size, view, proj, renderer=p.ER_TINY_RENDERER,
                                   physicsClientId=env_.sim)[2]
            frames.append(Image.fromarray(np.reshape(img, (a.size, a.size, 4))[:, :, :3].astype(np.uint8)))
        return taus

    rollout(env, ctrl, par, s, hook=hook)
    out = a.out or f"{RESULTS}/{a.method}_{a.scenario}_seed{a.seed}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000 // a.fps, loop=0)
    print("saved", out, len(frames), "frames")


if __name__ == "__main__":
    main()
