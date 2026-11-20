"""r3 robotics: regimes where RD should matter.

exp=budget   — fixed NFE/env-step budget B: a plan costing N NFE can be
               issued every ceil(N/B) steps. replan (N=100) vs RD
               warm-start (N = RD steps for s). Models throughput.
exp=longchunk — CNN ckpts, each plan's full tail executed open-loop
               (n_exec = T - off actions) instead of n_action_steps, so
               a stale plan costs real time.

One JSON row per rollout is appended to
{out}/{exp}_{env}_shard{K}.jsonl (under results/robotics/r3/ so the full-report
root glob does not pick it up). Videos + stored actions only for
seed 100000 -> {out}/media/{exp}_{env}_{tag}_{arm}.mp4.

    python -m experiments.r3_robot --exp budget --env pusht \
        --ckpt ckpt/pusht.ckpt --update-step 60 --impulse 100 \
        --budgets 20,10,5 --s-list 0.2,0.4,0.6,0.8 --out results/robotics/r3
"""

import argparse
import collections
import json
import math
import os
import re

import numpy as np
import torch

from experiments.r1_pusht_demo import (
    make_env, disturb, get_obs, render_frame, check_success, env_action,
    shift_traj, predict_rd, rd_n_steps, exec_offset, lift_cube_z,
    load_policy)

FPS = 10


def obs_tensor(obs_deque, device):
    return torch.from_numpy(
        np.stack(list(obs_deque))[None]).float().to(device)


class Episode:
    """Env + obs deque + score tracking shared by both experiments."""

    def __init__(self, env_name, policy, seed, device, obs_eef_target,
                 video_path=None, abs_action=False):
        self.env_name = env_name
        self.env = make_env(env_name, seed, abs_action)
        self.Do = int(
            policy.normalizer['obs'].params_dict['scale'].numel())
        obs = get_obs(env_name, self.env.reset(), self.Do, obs_eef_target)
        policy.reset()
        self.obs_deque = collections.deque(
            [obs] * policy.n_obs_steps, maxlen=policy.n_obs_steps)
        self.device = device
        self.obs_eef_target = obs_eef_target
        self.score = 0.0
        self.t = 0
        self.t_lift = None
        self.cube_z0 = lift_cube_z(self.env) if env_name == "lift" else 0.0
        self.writer = None
        if video_path:
            import imageio.v2 as imageio
            os.makedirs(os.path.dirname(video_path), exist_ok=True)
            self.writer = imageio.get_writer(video_path, fps=FPS)

    def step(self, a):
        raw, reward, done, info = self.env.step(env_action(self.env_name, a))
        self.obs_deque.append(
            get_obs(self.env_name, raw, self.Do, self.obs_eef_target))
        if self.env_name == "pusht":
            self.score = max(self.score, float(reward))
        elif self.env_name == "lift":
            dz = lift_cube_z(self.env) - self.cube_z0
            self.score = max(self.score, dz)
            if self.t_lift is None and dz >= 0.04:
                self.t_lift = self.t
        self.t += 1
        if self.writer is not None:
            frame = render_frame(self.env_name, self.env)
            if frame is not None:
                self.writer.append_data(frame)
        return done

    def close(self):
        if self.env_name == "blockpush":
            try:
                self.score = float(self.env._compute_goal_distance(
                    self.env._compute_state()))
            except Exception:
                pass
        if self.writer is not None:
            self.writer.close()
        if hasattr(self.env, 'close'):
            self.env.close()


def unnorm(policy, a_norm):
    return policy.normalizer['action'].unnormalize(
        a_norm[None, None])[0, 0].cpu().numpy()


def jump_at(actions, idx, dims=None):
    if idx is None or idx <= 0 or idx >= len(actions):
        return None
    a = np.asarray(actions[idx])[:dims]
    b = np.asarray(actions[idx - 1])[:dims]
    return float(np.linalg.norm(a - b))


# ------------------------------------------------------------- exp A

def rollout_budget(policy, env_name, seed, arm, s, budget,
                   update_step, impulse, max_steps, device,
                   video_path, obs_eef_target, abs_action=False):
    """Fixed NFE/step budget. plan NFE N -> issue every ceil(N/budget)
    steps. Rows past the horizon end hold the last action.

    arm: 'replan' (fresh, N=100), 'rd' (warm-start, N=rd_n_steps(s)),
         'vanilla' (fresh every n_action_steps, budget=None).
    The first plan at t=0 is a free fresh plan for every arm.
    """
    ep = Episode(env_name, policy, seed, device, obs_eef_target,
                 video_path, abs_action)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    off = exec_offset(policy)
    T = policy.horizon
    if arm == "vanilla":
        interval, N = policy.n_action_steps, policy.num_inference_steps
    else:
        N = policy.num_inference_steps if arm == "replan" \
            else rd_n_steps(policy, s)
        interval = max(1, math.ceil(N / budget))

    actions, plan_ts, plan_nfe = [], [], []
    traj_n, issue_t, k = None, None, 0
    last_a = None
    held_steps = 0
    react_idx = None  # action idx of first post-disturbance plan
    done, t = False, 0
    while not done and t < max_steps:
        if t == update_step and impulse:
            disturb(env_name, ep.env, rng, impulse, "relocate")

        if traj_n is None or k >= interval:
            obs_t = obs_tensor(ep.obs_deque, device)
            if arm == "rd" and traj_n is not None:
                init = shift_traj(traj_n, min(t - issue_t, T - 1))
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             init, s, gen)
            else:
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             None, 0.0, gen)
            plan_ts.append(t)
            plan_nfe.append(n_steps)
            issue_t, k = t, 0
            # first plan guaranteed to see the post-disturbance obs
            if react_idx is None and t > update_step:
                react_idx = t

        row = off + k
        if row < T:
            last_a = unnorm(policy, traj_n[0, row])
        else:
            held_steps += 1  # past horizon end: repeat the last action
        a = last_a
        actions.append(a.tolist())
        k += 1
        done = ep.step(a)
        t += 1

    success = check_success(env_name, ep.env, done)
    ep.close()
    return dict(arm=arm, s=s, budget=budget, interval=interval,
                n_exec=interval, plan_ts=plan_ts, plan_nfe=plan_nfe,
                total_nfe=int(sum(plan_nfe)), actions=actions,
                steps=t, success=success, score=ep.score,
                t_lift=ep.t_lift, react_idx=react_idx,
                held_steps=held_steps,
                reaction_jump=jump_at(
                    actions, react_idx, 3 if env_name == "lift" else None))


# ------------------------------------------------------------- exp B

def rollout_longchunk(policy, env_name, seed, arm, s,
                      update_step, impulse, max_steps, device,
                      video_path, obs_eef_target, abs_action=False,
                      react_delay=1):
    """Open-loop execution of the whole plan tail (n_exec = T - off).
    r2 protocol: disturb at U, both arms react at R=U+react_delay with
    post-disturbance obs; afterwards fresh plans every n_exec.

    arm: 'replan', 'rd' (s in (0,1]), 'nodist_full' (no disturbance,
         n_exec = T-off), 'nodist_default' (no disturbance,
         n_exec = n_action_steps).
    """
    ep = Episode(env_name, policy, seed, device, obs_eef_target,
                 video_path, abs_action)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    off = exec_offset(policy)
    T = policy.horizon
    disturbed = arm not in ("nodist_full", "nodist_default")
    n_exec = policy.n_action_steps if arm == "nodist_default" \
        else T - off
    react_step = update_step + react_delay if disturbed else None

    actions, plan_ts, plan_nfe = [], [], []
    updates = []
    traj_n, k = None, 0
    done, t = False, 0
    while not done and t < max_steps:
        if disturbed and t == update_step:
            disturb(env_name, ep.env, rng, impulse, "relocate")

        if disturbed and t == react_step:
            obs_t = obs_tensor(ep.obs_deque, device)
            if arm == "rd" and traj_n is not None:
                assert off + k < T, (
                    f"rd arm at R={react_step}: no un-executed tail "
                    f"(off={off}, k={k}, T={T})")
                init = shift_traj(traj_n, min(k, T - 1))
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             init, s, gen)
                updates.append(dict(t=t, n_steps=n_steps, s=s,
                                    reaction=True))
            else:
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             None, 0.0, gen)
                updates.append(dict(t=t, n_steps=n_steps, s=0.0,
                                    reaction=True))
            plan_ts.append(t)
            plan_nfe.append(n_steps)
            k = 0

        if traj_n is None or k >= n_exec:
            obs_t = obs_tensor(ep.obs_deque, device)
            traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                         None, 0.0, gen)
            updates.append(dict(t=t, n_steps=n_steps, s=0.0,
                                reaction=False))
            plan_ts.append(t)
            plan_nfe.append(n_steps)
            k = 0

        a = unnorm(policy, traj_n[0, off + k])
        actions.append(a.tolist())
        k += 1
        done = ep.step(a)
        t += 1

    success = check_success(env_name, ep.env, done)
    ep.close()
    return dict(arm=arm, s=s, budget=None, interval=n_exec,
                n_exec=n_exec, plan_ts=plan_ts, plan_nfe=plan_nfe,
                total_nfe=int(sum(plan_nfe)), actions=actions,
                updates=updates, steps=t, success=success,
                score=ep.score, t_lift=ep.t_lift,
                react_idx=react_step if disturbed else None,
                reaction_jump=jump_at(
                    actions, react_step,
                    3 if env_name == "lift" else None))


# ------------------------------------------------------------- driver

def save_row(out_dir, exp, env_name, shard, row, keep_actions):
    path = os.path.join(out_dir, f"{exp}_{env_name}_shard{shard}.jsonl")
    row = dict(row)
    if not keep_actions:
        row.pop("actions", None)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def run_cell(policy, exp, env_name, seed, args, base):
    keep = (seed in args.video_seeds)
    tag = f"seed{seed}"
    # per-seed disturbance step, shared across arms in this cell
    U = args.update_step
    if args.update_jitter:
        U += int(np.random.default_rng(seed + 7).integers(
            args.update_jitter))
    if exp == "longchunk":
        # R must land strictly inside a plan so the rd arms have a
        # stale tail to warm-start from
        n_exec = policy.horizon - exec_offset(policy)
        if (U + args.react_delay) % n_exec == 0:
            U += 1
    for run in cell_runs(policy, exp, args):
        arm, s, budget = run
        arm_tag = arm if arm in ("replan", "vanilla",
                                 "nodist_full", "nodist_default") \
            else f"{arm}_s{int(round(s * 100))}"
        btag = f"_b{budget:g}" if budget is not None else ""
        vid = (os.path.join(args.out, "media",
                            f"{exp}_{env_name}_{tag}{btag}_{arm_tag}.mp4")
               if keep else None)
        if exp == "budget":
            res = rollout_budget(policy, env_name, seed, arm, s, budget,
                                 U, args.impulse,
                                 args.max_steps, args.device, vid,
                                 args.obs_eef_target, args.abs_action)
        else:
            res = rollout_longchunk(policy, env_name, seed, arm, s,
                                    U, args.impulse,
                                    args.max_steps, args.device, vid,
                                    args.obs_eef_target, args.abs_action,
                                    args.react_delay)
        for k in ("arm", "s", "budget"):
            res.pop(k, None)
        react_idx = res.pop("react_idx", None)
        row = dict(base, arm=arm_tag, s=s, budget=budget,
                   update_step_eff=U, react_delay=args.react_delay,
                   react_latency=(react_idx - U
                                  if react_idx is not None else None),
                   **res)
        save_row(args.out, exp, env_name, args.shard, row, keep)
        print(f"{env_name} {exp} seed={seed} b={budget} {arm_tag}: "
              f"{res['steps']} steps success={res['success']} "
              f"score={res['score']:.3g} nfe={res['total_nfe']}",
              flush=True)


def cell_runs(policy, exp, args):
    """(arm, s, budget) triples for one seed cell."""
    if exp == "budget":
        yield "vanilla", None, None
        for b in args.budgets:
            yield "replan", 0.0, b
            for s in args.s_list:
                yield "rd", s, b
    else:
        yield "nodist_full", None, None
        yield "nodist_default", None, None
        yield "replan", 0.0, None
        for s in args.s_list:
            yield "rd", s, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["budget", "longchunk"])
    ap.add_argument("--env", required=True,
                    choices=["pusht", "blockpush", "lift"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--update-step", type=int, required=True)
    ap.add_argument("--update-jitter", type=int, default=0,
                    help="per-seed uniform jitter added to update_step "
                         "(same for all arms in a cell)")
    ap.add_argument("--react-delay", type=int, default=1,
                    help="longchunk: steps between disturbance and the "
                         "reaction plan (>=2 so n_obs_steps obs are all "
                         "post-disturbance)")
    ap.add_argument("--impulse", type=float, required=True)
    ap.add_argument("--budgets", default="20,10,5")
    ap.add_argument("--s-list", default="0.2,0.4,0.6,0.8",
                    help="budget: RD arms; longchunk: adds 1.0 if given")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--num-seeds", type=int, default=50)
    ap.add_argument("--video-seeds", default="100000",
                    help="comma list of seeds that get mp4s + stored "
                         "actions")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.budgets = [float(x) for x in
                    re.split(r"[,;]", args.budgets) if x]
    args.s_list = [float(x) for x in
                   re.split(r"[,;]", args.s_list) if x]
    args.video_seeds = {int(x) for x in
                        re.split(r"[,;]", args.video_seeds) if x}

    policy, cfg = load_policy(args.ckpt, args.device)
    args.obs_eef_target = True
    args.abs_action = False
    try:
        args.obs_eef_target = bool(cfg.task.obs_eef_target)
    except Exception:
        pass
    try:
        args.abs_action = bool(cfg.task.env_runner.get('abs_action', False))
    except Exception:
        pass

    seeds = list(range(args.seed, args.seed + args.num_seeds))
    seeds = seeds[args.shard::args.num_shards]
    os.makedirs(args.out, exist_ok=True)
    base = dict(exp=args.exp, env=args.env, ckpt=args.ckpt,
                magnitude=args.impulse, update_step=args.update_step)

    for seed in seeds:
        run_cell(policy, args.exp, args.env, seed, args,
                 dict(base, seed=seed))


if __name__ == "__main__":
    main()
