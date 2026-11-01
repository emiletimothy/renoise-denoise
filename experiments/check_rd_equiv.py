"""predict_rd equivalence test + ckpt config dump (cluster only).

For each --env/--ckpt pair: reset a real env, build an n_obs_steps obs
window, compare policy.predict_action()['action_pred'] with the
predict_rd(init=None, s=0) trajectory (both after torch.manual_seed(0)).
Assert max |diff| < 1e-4.

    python -m experiments.check_rd_equiv --pairs \
        pusht:ckpt/pusht.ckpt,pusht:ckpt/pusht_cnn.ckpt
"""

import argparse

import numpy as np
import torch

from experiments.r1_pusht_demo import (
    make_env, get_obs, predict_rd, load_policy)


def check(env_name, ckpt, device):
    policy, cfg = load_policy(ckpt, device)
    obs_eef_target = True
    try:
        obs_eef_target = bool(cfg.task.obs_eef_target)
    except Exception:
        pass
    attrs = {k: getattr(policy, k, None) for k in
             ("horizon", "n_obs_steps", "n_action_steps",
              "obs_as_local_cond", "obs_as_global_cond", "obs_as_cond",
              "oa_step_convention", "pred_action_steps_only",
              "num_inference_steps")}
    print(f"\n=== {env_name} {ckpt}\n    cfg={attrs} "
          f"Da={policy.action_dim} task={cfg.task.name}", flush=True)
    env = make_env(env_name, 0)
    Do = int(policy.normalizer['obs'].params_dict['scale'].numel())
    obs = get_obs(env_name, env.reset(), Do, obs_eef_target)
    if hasattr(env, 'close'):
        env.close()
    o = torch.from_numpy(
        np.stack([obs] * policy.n_obs_steps)[None]).float().to(device)
    torch.manual_seed(0)
    ref = policy.predict_action({'obs': o})['action_pred']
    torch.manual_seed(0)
    traj_n, n_steps = predict_rd(policy, {'obs': o}, None, 0.0, None)
    pred = policy.normalizer['action'].unnormalize(traj_n)
    if ref.shape != pred.shape:
        pred = pred[:, :ref.shape[1]]
    diff = (ref - pred).abs().max().item()
    ok = diff < 1e-4
    print(f"    n_steps={n_steps} action_pred {tuple(ref.shape)} "
          f"pred {tuple(pred.shape)} max|diff|={diff:.3e} "
          f"{'OK' if ok else 'FAIL'}", flush=True)
    return attrs, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True,
                    help="comma list of env:ckpt_path")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    all_ok = True
    for p in args.pairs.split(","):
        env_name, ckpt = p.split(":", 1)
        attrs, ok = check(env_name, ckpt, args.device)
        all_ok = all_ok and ok
        if attrs.get("horizon") is not None and attrs["horizon"] < 12 \
                and ckpt.endswith("_cnn.ckpt"):
            print("    !!! CNN horizon < 12 — experiment B needs longer")
            all_ok = False
    print("\nALL OK" if all_ok else "\nFAILURES PRESENT")


if __name__ == "__main__":
    main()
