"""RD robotics: mid-episode disturbance -> fresh replan vs plan continuation.

Envs (--env):
  pusht      PushTKeypointsEnv — 2-D pusher, 20-dim keypoint obs, 2-dim act.
  blockpush  BlockPushMultimodal — pybullet, two blocks/two targets, 16-dim obs.
  lift       robomimic Lift (robosuite) — 7-DoF Panda, 19-dim obs, 7-dim act.

Protocol (r2): at t=--update-step U the disturbance is applied. Both arms
keep executing the in-flight chunk for --react-delay steps so the obs deque
fills with post-disturbance frames. At t=R=U+react_delay BOTH arms react:
  Arm replan: fresh denoise from noise (s=0), n_action_steps executed.
  Arm rd: the in-flight trajectory is shifted left by the executed count k,
  edge-padded, renoised to level s, and denoised under the new observation.
After t=R both arms run the identical vanilla loop (fresh replan whenever
the n_action_steps chunk is exhausted).

Grid: every (seed, impulse) cell runs replan + each value in --s-list.
Outputs: {out}/robotics/r2/r2_{env}_{disturb}_seed{S}__imp{I}/{replan,rd_sXX}.{json,mp4}
Sharding: --shard/--num-shards slice the (seed, impulse) product.

    python -m experiments.r1_pusht_demo --env pusht --ckpt ckpt/pusht.ckpt \
        --update-step 60 --seed 100000 --s 0.6 --out results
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
                          cond=None, generator=None, model_kw=None):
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
        model_output = model(traj, t, **model_kw) \
            if model_kw is not None else model(traj, t, cond)
        traj = scheduler.step(model_output, t, traj,
                              generator=generator).prev_sample
    traj[cond_mask] = cond_data[cond_mask]
    return traj, len(run_ts)


@torch.no_grad()
def predict_rd(policy, obs_dict, init_chunk_n=None, s=0.0, generator=None):
    """predict_action with optional partial-renoise warm start.

    init_chunk_n: full-horizon action trajectory in NORMALIZED space,
    shape (B, T, Da) — e.g. the previous plan shifted left by the number
    of executed actions and edge-padded. It is embedded into the
    cond_data layout (action channels; the obs channels keep cond_data's
    values in the inpainting case).

    Returns (traj_n, n_steps): the full normalized action trajectory
    (B, T, Da) and the number of denoising steps actually run.
    """
    assert 'obs' in obs_dict
    nobs = policy.normalizer['obs'].normalize(obs_dict['obs'])
    B, _, Do = nobs.shape
    To = policy.n_obs_steps
    T = policy.horizon
    Da = policy.action_dim
    device, dtype = policy.device, policy.dtype

    cond = None
    model_kw = None
    if getattr(policy, 'obs_as_local_cond', False):  # UNet local cond
        local_cond = torch.zeros(size=(B, T, Do), device=device,
                                 dtype=dtype)
        local_cond[:, :To] = nobs[:, :To]
        cond_data = torch.zeros(size=(B, T, Da), device=device,
                                dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        model_kw = dict(local_cond=local_cond)
    elif getattr(policy, 'obs_as_global_cond', False):  # UNet global cond
        global_cond = nobs[:, :To].reshape(B, -1)
        shape = (B, policy.n_action_steps if policy.pred_action_steps_only
                 else T, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        model_kw = dict(global_cond=global_cond)
    elif getattr(policy, 'obs_as_cond', False):  # transformer cond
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

    # executed action is at `off`; everything from `off` to the horizon end
    # is the un-executed plan tail (the editable state for RD)
    if init_chunk_n is not None:
        n = min(init_chunk_n.shape[1], cond_data.shape[1])
        init = cond_data.clone()  # keeps the obs channels for inpainting
        init[:, :n, :Da] = init_chunk_n[:, :n]
        init_chunk_n = init

    nsample, n_steps = rd_conditional_sample(
        policy, cond_data, cond_mask, init_chunk_n, s,
        cond=cond, generator=generator, model_kw=model_kw)
    return nsample[..., :Da], n_steps


def exec_offset(policy):
    """Row of the (B, T, Da) normalized plan holding the first executed
    action: transformer = To-1; UNet = To-1 (oa_step_convention) or To;
    pred_action_steps_only policies emit only the action block (row 0)."""
    if getattr(policy, 'pred_action_steps_only', False):
        return 0
    if hasattr(policy, 'oa_step_convention'):  # DiffusionUnetLowdimPolicy
        return policy.n_obs_steps - 1 if policy.oa_step_convention \
            else policy.n_obs_steps
    return policy.n_obs_steps - 1


def rd_n_steps(policy, s):
    """Number of denoise steps rd_conditional_sample would run for s."""
    scheduler = policy.noise_scheduler
    scheduler.set_timesteps(policy.num_inference_steps)
    ts = scheduler.timesteps
    if s >= 1.0:
        return 0
    t_start = ts[int(round(s * (len(ts) - 1)))]
    return int((ts <= t_start).sum())


def lift_cube_z(env):
    """Cube z in world frame from the robosuite sim."""
    sim = env.env.env.sim
    body_id = getattr(env.env.env, 'cube_body_id', None)
    if body_id is None:
        body_id = sim.model.body_name2id('cube_main')
    return float(sim.data.body_xpos[body_id][2])


# ------------------------------------------------------------- env adapters

def make_env(env_name, seed, abs_action=False):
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
                                  seed=seed, abs_action=abs_action)
        return env
    if env_name == "lift":
        import robomimic.utils.env_utils as EnvUtils
        from robomimic.envs.env_base import EnvType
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
            env_name="Lift", type=EnvType.ROBOSUITE_TYPE,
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
    Returns a dict describing the displacement actually applied.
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
            # free joint -> mujoco-py returns a (start, end) range
            addr = sim.model.get_joint_qvel_addr("cube_joint0")[0]
            sim.data.qvel[addr:addr + 3] = (v[0], v[1], 0.0)
            sim.forward()
        return dict(mode=mode, velocity=v.tolist())
    elif mode == "relocate":
        # displace the goal/object by `impulse` units in a random direction
        if env_name == "pusht":
            # keep the block inside the walls ([100,400]^2 accepts the
            # first of up to 20 directions) and away from the agent
            pos = np.array(env.block.position, dtype=np.float64)
            agent = np.array(env.agent.position, dtype=np.float64)
            new = None
            for _ in range(20):
                a = rng.uniform(0, 2 * np.pi)
                cand = pos + impulse * np.array([np.cos(a), np.sin(a)])
                if (cand >= 100).all() and (cand <= 400).all() and \
                        np.linalg.norm(cand - agent) >= 80:
                    new = cand
                    break
            if new is None:
                new = np.clip(pos + v, 100.0, 400.0)
            env.block.position = tuple(new.tolist())
            env.space.reindex_shapes_for_body(env.block)
            env.block.velocity = (0.0, 0.0)
            return dict(mode=mode, delta=(new - pos).tolist(),
                        block_pos=new.tolist())
        elif env_name == "blockpush":
            # the obs reads env._target_poses (cached), not the bullet body —
            # update both so the policy actually sees the moved goal.
            # _reset_target_poses samples x = 0.4 ± 0.12 ± 0.005 but only
            # y = 0.2 ± 0.0075 — too narrow to move a target at all, so y is
            # widened by ±5 cm (mildly off the training distribution); x
            # stays in-distribution, and the target keeps >= MIN_TARGET_DIST
            # (0.12) from target 2.
            from diffusion_policy.env.block_pushing.utils.pose3d import (
                Pose3d)
            X_LO, X_HI = 0.4 - 0.125, 0.4 + 0.125
            Y_LO, Y_HI = 0.15, 0.25
            MIN_TARGET_DIST = 0.12
            tp = env._target_poses[0]
            other = env._target_poses[1].translation[:2]
            pos = np.array(tp.translation, dtype=np.float64)
            new = None
            for _ in range(20):
                a = rng.uniform(0, 2 * np.pi)
                cand = pos + impulse * np.array([np.cos(a), np.sin(a), 0.0])
                if X_LO <= cand[0] <= X_HI and Y_LO <= cand[1] <= Y_HI and \
                        np.linalg.norm(cand[:2] - other) >= MIN_TARGET_DIST:
                    new = cand
                    break
            if new is None:
                cand = pos + np.array([v[0], v[1], 0.0])
                new = np.array([np.clip(cand[0], X_LO, X_HI),
                                np.clip(cand[1], Y_LO, Y_HI), pos[2]])
            env._target_poses[0] = Pose3d(rotation=tp.rotation,
                                          translation=new)
            tx, ty, tz = env._pybullet_client.getBasePositionAndOrientation(
                env._target_ids[0])[0]
            env._pybullet_client.resetBasePositionAndOrientation(
                env._target_ids[0],
                [new[0], new[1], tz], [0, 0, 0, 1])
            return dict(mode=mode, delta=(new - pos).tolist(),
                        target_pos=new.tolist())
        elif env_name == "lift":
            sim = env.env.env.sim
            addr = sim.model.get_joint_qpos_addr("cube_joint0")[0]
            sim.data.qpos[addr] += v[0]
            sim.data.qpos[addr + 1] += v[1]
            sim.forward()
            return dict(mode=mode, delta=v.tolist())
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
            return bool(env.succeeded)  # @property
        if env_name == "lift":
            return bool(env.env.env._check_success())
    except Exception as e:
        print(f"warning: check_success({env_name}) failed: {e!r} "
              f"-- falling back to done={done}")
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


def env_action(env_name, a):
    """Robomimic abs-action ckpts emit pos(3)+rot6d(6)+gripper(1); the env
    takes axis-angle — same undo as RobomimicLowdimRunner, but via scipy
    (pytorch3d isn't installed). rot6d = first two matrix rows, Gram-Schmidt
    (pytorch3d rotation_6d_to_matrix convention)."""
    if env_name != "lift" or a.shape[-1] != 10:
        return a
    from scipy.spatial.transform import Rotation
    a1, a2 = a[3:6], a[6:9]
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - b1.dot(a2) * b1
    b2 = b2 / np.linalg.norm(b2)
    m = np.stack([b1, b2, np.cross(b1, b2)], axis=0)
    return np.concatenate([a[:3], Rotation.from_matrix(m).as_rotvec(), a[9:]])


def shift_traj(traj_n, k):
    """Shift a (B, T, Da) normalized plan left by the k executed actions,
    edge-padding the tail with the last action. k == 0 returns it as is."""
    if k <= 0:
        return traj_n
    return torch.cat([traj_n[:, k:],
                      traj_n[:, -1:].expand(-1, k, -1)], dim=1)


def rollout(policy, env_name, seed, impulse, update_step, arm, s,
            max_steps, device, video_path, obs_eef_target, mode="kick",
            react_delay=1, abs_action=False, fps=10):
    """Roll out the policy. The disturbance lands at ``update_step``; both
    arms react at ``react_step = update_step + react_delay`` once the obs
    deque holds post-disturbance frames.

    replan: fresh denoise from noise at the reaction, then the vanilla loop.
    rd: the in-flight plan, shifted past the executed prefix and
    edge-padded, is renoised to ``s`` and denoised under the new obs.
    """
    import imageio.v2 as imageio

    env = make_env(env_name, seed, abs_action)
    Do = int(policy.normalizer['obs'].params_dict['scale'].numel())
    obs = get_obs(env_name, env.reset(), Do, obs_eef_target)
    policy.reset()
    obs_deque = collections.deque([obs] * policy.n_obs_steps,
                                maxlen=policy.n_obs_steps)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    react_step = update_step + react_delay
    # index of the executed action inside the (B, T, Da) plan
    off = exec_offset(policy)

    actions, updates = [], []
    disturb_info = None
    writer = imageio.get_writer(video_path, fps=fps)
    pending = None  # (normalized plan traj (B, T, Da), executed count k)

    done = False
    t = 0
    while not done and t < max_steps:
        if t == update_step:
            disturb_info = disturb(env_name, env, rng, impulse, mode)

        if t == react_step:
            obs_t = torch.from_numpy(
                np.stack(list(obs_deque))[None]).float().to(device)
            # RD needs an un-executed tail beyond the executed prefix — not
            # an unexhausted n_action_steps chunk (BlockPush executes 1/step)
            if arm == "rd" and pending is not None and \
                    off + pending[1] < pending[0].shape[1]:
                init = shift_traj(pending[0], pending[1])
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             init, s, gen)
                updates.append(dict(t=t, n_steps=n_steps, s=s,
                                    reaction=True))
            else:
                traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                             None, 0.0, gen)
                updates.append(dict(t=t, n_steps=n_steps, s=0.0,
                                    reaction=True))
            pending = (traj_n, 0)

        if pending is None or pending[1] >= policy.n_action_steps:
            obs_t = torch.from_numpy(
                np.stack(list(obs_deque))[None]).float().to(device)
            traj_n, n_steps = predict_rd(policy, {'obs': obs_t},
                                         None, 0.0, gen)
            updates.append(dict(t=t, n_steps=n_steps, s=0.0,
                                reaction=False))
            pending = (traj_n, 0)

        a_norm = pending[0][0, off + pending[1]]
        pending = (pending[0], pending[1] + 1)
        a = policy.normalizer['action'].unnormalize(
            a_norm[None, None])[0, 0].cpu().numpy()
        raw, reward, done, info = env.step(env_action(env_name, a))
        obs_deque.append(get_obs(env_name, raw, Do, obs_eef_target))
        actions.append(a.tolist())
        frame = render_frame(env_name, env)
        if frame is not None:
            writer.append_data(frame)
        t += 1

    writer.close()
    success = check_success(env_name, env, done)  # before close (pybullet)
    env.close() if hasattr(env, 'close') else None
    return dict(actions=actions, updates=updates,
                steps=t, success=success,
                disturb_info=disturb_info, react_step=react_step)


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
    ap.add_argument("--react-delay", type=int, default=1,
                    help="steps between the disturbance and the reaction "
                         "(>=1 so the obs deque holds post-disturbance "
                         "frames)")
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

    if args.react_delay < 1:
        ap.error("--react-delay must be >= 1")

    cells = [(sd, im) for sd in seeds for im in impulses]
    cells = cells[args.shard::args.num_shards]

    policy, cfg = load_policy(args.ckpt, args.device)
    obs_eef_target = True
    abs_action = False
    try:
        obs_eef_target = bool(cfg.task.obs_eef_target)
    except Exception:
        pass
    try:
        abs_action = bool(cfg.task.env_runner.get('abs_action', False))
    except Exception:
        pass

    for seed, impulse in cells:
        tag = f"r2_{args.env}_{args.disturb}_seed{seed}__imp{impulse:g}"
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        base = dict(env=args.env, seed=seed, impulse=impulse,
                    update_step=args.update_step,
                    react_delay=args.react_delay)

        actions = {}
        vid = os.path.join(out_dir, "replan.mp4")
        res = rollout(policy, args.env, seed, impulse, args.update_step,
                      "replan", 0.0, args.max_steps, args.device, vid,
                      obs_eef_target, args.disturb, args.react_delay,
                      abs_action)
        with open(os.path.join(out_dir, "replan.json"), "w") as f:
            json.dump(dict(base, arm="replan", s=0.0, **res), f)
        print(f"{tag}/replan: {res['steps']} steps "
              f"success={res['success']}", flush=True)

        for s in s_list:
            arm = f"rd_s{int(round(s * 100))}"
            vid = os.path.join(out_dir, f"{arm}.mp4")
            res = rollout(policy, args.env, seed, impulse, args.update_step,
                          "rd", s, args.max_steps, args.device, vid,
                          obs_eef_target, args.disturb, args.react_delay,
                          abs_action)
            with open(os.path.join(out_dir, f"{arm}.json"), "w") as f:
                json.dump(dict(base, arm="rd", s=s, **res), f)
            print(f"{tag}/{arm}: {res['steps']} steps "
                  f"success={res['success']}", flush=True)


if __name__ == "__main__":
    main()
