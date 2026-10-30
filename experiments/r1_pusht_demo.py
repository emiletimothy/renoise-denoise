"""RD robotics: mid-episode disturbance -> fresh replan vs plan continuation.

Envs (--env):
  pusht      PushTKeypointsEnv — 2-D pusher, 20-dim keypoint obs, 2-dim act.
  blockpush  BlockPushMultimodal — pybullet, two blocks/two targets, 16-dim obs.
  lift       robomimic Lift (robosuite) — 7-DoF Panda, 19-dim obs, 7-dim act.

At --update-step the manipulated object is kicked with a random-direction
impulse of magnitude --impulse.
  Arm replan: vanilla loop — the exhausted chunk is re-denoised from scratch.
  Arm rd: the un-executed tail of the in-flight chunk is renoised to level s
  and denoised under the post-disturbance observation.

Grid: every (seed, impulse) cell runs replan + each value in --s-list.
Outputs: {out}/r{digits}_{env}_seed{S}__imp{I}/{replan,rd_sXX}.{json,mp4}
Sharding: --shard/--num-shards slice the (seed, impulse) product.

    python -m experiments.r1_pusht_demo --env pusht --ckpt ckpt/pusht.ckpt \
        --update-step 60 --seed 100000 --s 0.6 --out results/r1_demo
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


# ------------------------------------------------------------- env adapters

def make_env(env_name, seed):
    if env_name == "pusht":
        from diffusion_policy.env.pusht.pusht_keypoints_env import (
            PushTKeypointsEnv)
        env = PushTKeypointsEnv(render_size=96)
        env.seed(seed)
        return env
    if env_name == "blockpush":
        from diffusion_policy.env.block_pushing.block_pushing_multimodal \
            import BlockPushMultimodal
        env = BlockPushMultimodal(control_frequency=10.0, shared_memory=False,
                                  seed=seed, abs_action=False)
        return env
    if env_name == "lift":
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils
        import robosuite
        from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import (
            RobomimicLowdimWrapper)
        obs_keys = ['object', 'robot0_eef_pos', 'robot0_eef_quat',
                    'robot0_gripper_qpos']
        ObsUtils.initialize_obs_modality_mapping_from_dict(
            {'low_dim': obs_keys})
        ctrl = robosuite.load_controller_config(
            default_controller="OSC_POSE")
        ctrl['control_delta'] = False  # absolute actions (dataset convention)
        env_meta = dict(
            env_name="Lift", type=EnvUtils.EnvType.ROBOSUITE_TYPE,
            env_kwargs=dict(
                robots="Panda", has_renderer=False,
                has_offscreen_renderer=True, use_camera_obs=False,
                ignore_done=False, use_object_obs=True,
                reward_shaping=False, control_freq=20,
                camera_names="agentview", camera_heights=224,
                camera_widths=224, controller_configs=ctrl))
        raw = EnvUtils.create_env_from_metadata(
            env_meta=env_meta, render=False, render_offscreen=True,
            use_image_obs=False)
        env = RobomimicLowdimWrapper(env=raw, obs_keys=obs_keys)
        env.seed(seed)
        return env
    raise ValueError(env_name)


def disturb(env_name, env, rng, impulse, mode="kick"):
    """kick: random-direction velocity impulse on the object.
    relocate: teleport the goal — the target for blockpush, the object
    otherwise — a true condition update the plan must reroute around.
    """
    ang = rng.uniform(0, 2 * np.pi)
    v = np.array([np.cos(ang), np.sin(ang)]) * impulse
    if mode == "kick":
        if env_name == "pusht":
            env.block.velocity = tuple(v.tolist())
        elif env_name == "blockpush":
            env._pybullet_client.resetBaseVelocity(
                env._block_ids[0], linearVelocity=[v[0], v[1], 0.0],
                angularVelocity=[0.0, 0.0, 0.0])
        elif env_name == "lift":
            sim = env.env.env.sim
            addr = sim.model.get_joint_qvel_addr("cube_joint0")
            sim.data.qvel[addr:addr + 3] = (v[0], v[1], 0.0)
            sim.forward()
    elif mode == "relocate":
        # displace the goal/object by `impulse` units in a random direction
        if env_name == "pusht":
            env.block.position = tuple(
                (np.array(env.block.position) + v).tolist())
        elif env_name == "blockpush":
            tx, ty, tz = env._pybullet_client.getBasePositionAndOrientation(
                env._target_ids[0])[0]
            env._pybullet_client.resetBasePositionAndOrientation(
                env._target_ids[0], [tx + v[0], ty + v[1], tz],
                [0, 0, 0, 1])
        elif env_name == "lift":
            sim = env.env.env.sim
            addr = sim.model.get_joint_qpos_addr("cube_joint0")
            sim.data.qpos[addr] += v[0]
            sim.data.qpos[addr + 1] += v[1]
            sim.forward()
    else:
        raise ValueError(mode)


def get_obs(env_name, raw, Do, obs_eef_target=True):
    """Flatten raw env obs to the policy's Do-dim observation vector."""
    if env_name == "blockpush":
        raw = np.concatenate([v for k, v in raw.items() if k != "rgb"])
        if not obs_eef_target:
            raw = raw.copy()
            raw[8:10] = 0.0
    return np.asarray(raw, dtype=np.float64)[:Do]


def render_frame(env_name, env):
    try:
        if env_name == "pusht":
            return env.render(mode='rgb_array')
        if env_name == "blockpush":
            return env._render_camera((224, 224))
        if env_name == "lift":
            return env.render(mode='rgb_array')
    except Exception:
        return None


def check_success(env_name, env, done):
    try:
        if env_name == "pusht":
            return bool(done)
        if env_name == "blockpush":
            return bool(env.succeeded())
        if env_name == "lift":
            return bool(env.env.env._check_success())
    except Exception:
        pass
    return bool(done)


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


def rollout(policy, env_name, seed, impulse, update_step, arm, s,
            max_steps, device, video_path, obs_eef_target, mode="kick",
            fps=10):
    """Roll out the policy. At ``update_step`` the object is kicked.

    replan: vanilla loop — exhausted chunks are regenerated from scratch.
    rd: at the update, the un-executed tail of the in-flight chunk is
    renoised to ``s`` and denoised under the post-shove observation.
    """
    import imageio.v2 as imageio

    env = make_env(env_name, seed)
    Do = int(policy.normalizer['obs'].params_dict['scale'].numel())
    obs = get_obs(env_name, env.reset(), Do, obs_eef_target)
    policy.reset()
    obs_deque = collections.deque([obs] * policy.n_obs_steps,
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
            disturb(env_name, env, rng, impulse, mode)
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
        raw, reward, done, info = env.step(a)
        obs_deque.append(get_obs(env_name, raw, Do, obs_eef_target))
        actions.append(a.tolist())
        frame = render_frame(env_name, env)
        if frame is not None:
            writer.append_data(frame)
        t += 1

    writer.close()
    env.close() if hasattr(env, 'close') else None
    success = check_success(env_name, env, done)
    return dict(actions=actions, updates=updates,
                steps=t, success=success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="pusht",
                    choices=["pusht", "blockpush", "lift"])
    ap.add_argument("--disturb", default="kick",
                    choices=["kick", "relocate"],
                    help="kick: velocity impulse; relocate: displace the "
                         "goal/object by `impulse` units (condition update)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--update-step", type=int, default=60)
    ap.add_argument("--s", type=float, default=0.6)
    ap.add_argument("--s-list", default=None,
                    help=";-separated sweep; overrides --s")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--seed-list", default=None,
                    help=";-separated seeds; overrides --seed")
    ap.add_argument("--impulse", type=float, default=120.0)
    ap.add_argument("--impulse-list", default=None,
                    help=";-separated impulses; overrides --impulse")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    split = lambda v: [float(x) for x in re.split(r"[,;]", v) if x]
    s_list = [args.s] if args.s_list is None else split(args.s_list)
    seeds = [args.seed] if args.seed_list is None else \
        [int(v) for v in re.split(r"[,;]", args.seed_list) if v]
    impulses = [args.impulse] if args.impulse_list is None else \
        split(args.impulse_list)

    cells = [(sd, im) for sd in seeds for im in impulses]
    cells = cells[args.shard::args.num_shards]

    policy, cfg = load_policy(args.ckpt, args.device)
    obs_eef_target = True
    try:
        obs_eef_target = bool(cfg.task.obs_eef_target)
    except Exception:
        pass

    for seed, impulse in cells:
        tag = (f"r1_{args.env}_{args.disturb}_seed{seed}__imp{impulse:g}"
               if args.disturb != "kick" else
               f"r1_{args.env}_seed{seed}__imp{impulse:g}")
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        base = dict(env=args.env, seed=seed, impulse=impulse,
                    update_step=args.update_step)

        actions = {}
        vid = os.path.join(out_dir, "replan.mp4")
        res = rollout(policy, args.env, seed, impulse, args.update_step,
                      "replan", 0.0, args.max_steps, args.device, vid,
                      obs_eef_target, args.disturb)
        with open(os.path.join(out_dir, "replan.json"), "w") as f:
            json.dump(dict(base, arm="replan", s=0.0, **res), f)
        print(f"{tag}/replan: {res['steps']} steps "
              f"success={res['success']}", flush=True)

        for s in s_list:
            arm = f"rd_s{int(round(s * 100))}"
            vid = os.path.join(out_dir, f"{arm}.mp4")
            res = rollout(policy, args.env, seed, impulse, args.update_step,
                          "rd", s, args.max_steps, args.device, vid,
                          obs_eef_target, args.disturb)
            with open(os.path.join(out_dir, f"{arm}.json"), "w") as f:
                json.dump(dict(base, arm="rd", s=s, **res), f)
            print(f"{tag}/{arm}: {res['steps']} steps "
                  f"success={res['success']}", flush=True)


if __name__ == "__main__":
    main()
