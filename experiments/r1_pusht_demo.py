"""R-demo: PushT rollout with a mid-episode disturbance.

Arm A (replan): at step T_UPDATE the block is shoved; the policy replans
fresh (full-noise chunk) every n_action_steps — standard diffusion policy.

Arm B (rd): same seed, replay the same committed actions to reach an
identical state at T_UPDATE, shove identically, then RD-update: renoise the
REMAINDER of the in-flight action chunk to level s and denoise under the
post-disturbance observation. Continuity of plan vs. fresh replan.

Outputs: per-arm mp4 + actions.jsonl (jerk analysis offline).

    python -m experiments.r1_pusht_demo --ckpt ckpt/pusht.ckpt \
        --update-step 60 --s 0.6 --out results/r1_demo
"""

import argparse
import collections
import json
import os
import re

import numpy as np
import torch


# ------------------------------------------------------------- rd sample

def rd_conditional_sample(policy, cond_data, cond_mask, init_chunk, s,
                          cond=None, generator=None):
    """Partial-renoise: noise init_chunk to the s-quantile of the inference
    schedule, denoise the tail. s=1 returns init_chunk unchanged; s=0 =
    fresh plan. Matches DiffusionTransformerLowdimPolicy.conditional_sample.
    """
    model = policy.model
    scheduler = policy.noise_scheduler
    scheduler.set_timesteps(policy.num_inference_steps)
    timesteps = scheduler.timesteps

    if init_chunk is None:
        traj = torch.randn(size=cond_data.shape, dtype=cond_data.dtype,
                           device=cond_data.device, generator=generator)
        run_ts = timesteps
    elif s >= 1.0:
        return init_chunk.clone(), 0
    else:
        t_idx = int(round(s * (len(timesteps) - 1)))
        t_start = timesteps[t_idx]
        traj = scheduler.add_noise(
            init_chunk,
            torch.randn(init_chunk.shape, dtype=init_chunk.dtype,
                        device=init_chunk.device, generator=generator),
            t_start)
        run_ts = timesteps[timesteps <= t_start]

    for t in run_ts:
        traj[cond_mask] = cond_data[cond_mask]
        model_output = model(traj, t, cond)
        traj = scheduler.step(model_output, t, traj,
                              generator=generator).prev_sample
    traj[cond_mask] = cond_data[cond_mask]
    return traj, len(run_ts)


@torch.no_grad()
def predict_rd(policy, obs_dict, init_chunk_n=None, s=0.0, generator=None):
    """predict_action with optional partial-renoise initial chunk (must be in
    NORMALIZED action space, shape (B, n_exec, Da))."""
    assert 'obs' in obs_dict
    nobs = policy.normalizer['obs'].normalize(obs_dict['obs'])
    B, _, Do = nobs.shape
    To = policy.n_obs_steps
    T = policy.horizon
    Da = policy.action_dim
    device, dtype = policy.device, policy.dtype

    cond = None
    if policy.obs_as_cond:
        cond = nobs[:, :To]
        shape = (B, policy.n_action_steps if policy.pred_action_steps_only
                 else T, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
    else:
        # inpainting: obs occupies the Da: channels of the first To rows
        cond_data = torch.zeros(size=(B, T, Da + Do), device=device,
                                dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        cond_data[:, :To, Da:] = nobs[:, :To]
        cond_mask[:, :To, Da:] = True

    # executed actions live at [off : off + n_action_steps] of the horizon
    off = 0 if policy.pred_action_steps_only else To - 1
    if init_chunk_n is not None:
        pad = torch.zeros_like(cond_data)
        pad[:, off:off + init_chunk_n.shape[1], :Da] = init_chunk_n
        init_chunk_n = pad

    nsample, n_steps = rd_conditional_sample(
        policy, cond_data, cond_mask, init_chunk_n, s,
        cond=cond, generator=generator)
    naction = nsample[:, off:off + policy.n_action_steps, :Da]
    action = policy.normalizer['action'].unnormalize(naction)
    return action, naction, n_steps


# ------------------------------------------------------------- rollout

def load_policy(ckpt_path, device):
    import hydra
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=None,
                         map_location='cpu')
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.model
    try:
        use_ema = bool(cfg.training.use_ema)
    except Exception:
        use_ema = False
    ema_model = getattr(workspace, "ema_model", None)
    if use_ema and ema_model is not None:
        policy = ema_model
    policy.to(device).eval()
    policy.num_inference_steps = cfg.policy.num_inference_steps
    return policy, cfg


def shove(env, rng, impulse=120.0):
    ang = rng.uniform(0, 2 * np.pi)
    v = np.array([np.cos(ang), np.sin(ang)]) * impulse
    env.block.velocity = tuple(v.tolist())


def rollout(policy, env_kwargs, seed, update_step, arm, s,
            max_steps, device, video_path, fps=10):
    """Roll out the policy. At ``update_step`` the block is shoved.

    replan: vanilla loop — exhausted chunks are regenerated from scratch.
    rd: at the update, the un-executed tail of the in-flight chunk is
    renoised to ``s`` and denoised under the post-shove observation —
    immediate adaptation without discarding the committed plan.
    """
    import imageio.v2 as imageio
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv as PushTEnv

    env = PushTEnv(**env_kwargs)
    env.seed(seed)
    obs = env.reset()
    policy.reset()
    # keypoints env returns obs ∥ obs_mask; the policy consumes obs[:Do]
    Do = int(policy.normalizer['obs'].params_dict['scale'].numel())
    obs_deque = collections.deque([obs[:Do]] * policy.n_obs_steps,
                                maxlen=policy.n_obs_steps)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    actions, updates = [], []
    writer = imageio.get_writer(video_path, fps=fps)
    pending = None  # (normalized action chunk, ptr)

    done = False
    t = 0
    while not done and t < max_steps:
        if t == update_step:
            shove(env, rng)
            if arm == "rd" and pending is not None and \
                    pending[1] < pending[0].shape[1]:
                remaining = pending[0][:, pending[1]:]
                obs_t = torch.from_numpy(
                    np.stack(list(obs_deque))[None]).float().to(device)
                _, chunk, n_steps = predict_rd(policy, {'obs': obs_t},
                                               remaining, s, gen)
                updates.append(dict(t=t, n_steps=n_steps, s=s))
                pending = (chunk, 0)

        if pending is None or pending[1] >= pending[0].shape[1]:
            obs_t = torch.from_numpy(
                np.stack(list(obs_deque))[None]).float().to(device)
            _, chunk, n_steps = predict_rd(policy, {'obs': obs_t},
                                           None, 0.0, gen)
            if t >= update_step:
                updates.append(dict(t=t, n_steps=n_steps, s=0.0))
            pending = (chunk, 0)

        a_norm = pending[0][0, pending[1]]
        pending = (pending[0], pending[1] + 1)
        a = policy.normalizer['action'].unnormalize(
            a_norm[None, None])[0, 0].cpu().numpy()
        obs, reward, done, info = env.step(a)
        obs_deque.append(obs[:Do])
        actions.append(a.tolist())
        writer.append_data(env.render(mode='rgb_array'))
        t += 1

    writer.close()
    return actions, updates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--update-step", type=int, default=60)
    ap.add_argument("--s", type=float, default=0.6)
    ap.add_argument("--s-list", default=None,
                    help=";-separated sweep; overrides --s (rd arm runs per value)")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    s_list = [args.s] if args.s_list is None else [
        float(v) for v in re.split(r"[,;]", args.s_list) if v]
    os.makedirs(args.out, exist_ok=True)
    policy, cfg = load_policy(args.ckpt, args.device)
    env_kwargs = dict(render_size=96)

    vid = os.path.join(args.out, "replan.mp4")
    actions, updates = rollout(
        policy, env_kwargs, args.seed, args.update_step, "replan",
        0.0, args.max_steps, args.device, vid)
    with open(os.path.join(args.out, "replan.json"), "w") as f:
        json.dump(dict(arm="replan", s=0.0, update_step=args.update_step,
                       actions=actions, updates=updates), f)
    print(f"replan: {len(actions)} steps -> {vid}")

    for s in s_list:
        tag = f"rd_s{int(round(s * 100))}"
        vid = os.path.join(args.out, f"{tag}.mp4")
        actions, updates = rollout(
            policy, env_kwargs, args.seed, args.update_step, "rd",
            s, args.max_steps, args.device, vid)
        with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
            json.dump(dict(arm="rd", s=s, update_step=args.update_step,
                           actions=actions, updates=updates), f)
        print(f"{tag}: {len(actions)} steps -> {vid}")


if __name__ == "__main__":
    main()
