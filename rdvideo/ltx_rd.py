"""Renoise-denoise editing on top of LTX-Video.

Mechanics: ``prepare_latents`` computes
``latents = t0 * noise + (1 - t0) * media_latents`` with ``t0 = timesteps[0]``,
then the denoise loop runs the remaining schedule. So RD at preservation ``s``
= start the schedule at ``sigma = 1 - s`` with the source as ``media_items``.

Sigma convention in this codebase: 1.0 = pure noise, 0 = clean.

- ``generate``      : from-scratch generation (sigma schedule from cfg)
- ``rd_edit``       : media_items + truncated timesteps -> partial-renoise edit
- ``swap_edit``     : two-stage call = naive mid-trajectory condition swap
                      (stage 1 denoises c_old to sigma_swap in latent space;
                      stage 2 continues under c_new with prepare_latents
                      patched to a pass-through so the partial latent isn't
                      re-noised)
- ``field_edit``    : per-segment noise field via conditioning_items
                      (per-segment ConditioningItem strengths)
"""

import contextlib
import os

import torch
import torch.nn.functional as F
import yaml
from einops import rearrange
from huggingface_hub import hf_hub_download


# ---------------------------------------------------------------- loading

def load_pipeline(config_path, device="cuda"):
    """Replicates inference.py's bootstrap, minus the prompt enhancer models."""
    from ltx_video.inference import (create_ltx_video_pipeline,
                                     create_latent_upsampler)
    from ltx_video.pipelines.pipeline_ltx_video import LTXMultiScalePipeline

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["prompt_enhancement_words_threshold"] = 0  # skip Florence/Llama models

    ckpt = cfg["checkpoint_path"]
    if not os.path.isfile(ckpt):
        ckpt = hf_hub_download(repo_id="Lightricks/LTX-Video", filename=ckpt)
    ups = cfg.get("spatial_upscaler_model_path")
    if ups and not os.path.isfile(ups):
        ups = hf_hub_download(repo_id="Lightricks/LTX-Video", filename=ups)

    vp = create_ltx_video_pipeline(
        ckpt_path=ckpt,
        precision=cfg["precision"],
        text_encoder_model_name_or_path=cfg["text_encoder_model_name_or_path"],
        sampler=cfg.get("sampler"),
        device=device,
        enhance_prompt=False,
    )
    pipeline = LTXMultiScalePipeline(
        vp, latent_upsampler=create_latent_upsampler(ups, device)
    ) if cfg.get("pipeline_type") == "multi-scale" else vp
    return pipeline, cfg


def inner(pipeline):
    return getattr(pipeline, "video_pipeline", pipeline)


# ------------------------------------------------------------ plumbing

def _steps_below(schedule, sigma):
    """Schedule steps (descending) at or below ``sigma``; always returns at
    least the smallest step so a denoise pass always runs."""
    ts = [t for t in schedule if t <= sigma]
    return ts if ts else schedule[-1:]


def _steps_above(schedule, sigma):
    """Schedule steps strictly above the largest step <= sigma."""
    below = _steps_below(schedule, sigma)
    return [t for t in schedule if t > below[0]]


@contextlib.contextmanager
def _no_renoise(vp):
    """prepare_latents -> pass-through for caller-provided latents. Lets a
    partial trajectory continue without compounding noise (swap stage 2)."""
    orig = vp.prepare_latents

    def patched(latents=None, media_items=None, **kw):
        if latents is not None:
            return latents
        return orig(latents=latents, media_items=media_items, **kw)

    vp.prepare_latents = patched
    try:
        yield
    finally:
        vp.prepare_latents = orig


@contextlib.contextmanager
def _renoise_sigma(vp, sigma):
    """prepare_latents -> noise media_items at exactly ``sigma``, decoupling
    the renoise level from the (discrete) denoise timestep grid. Required
    for the distilled model, whose ``allowed_inference_steps`` rejects any
    timestep outside its 8-step schedule."""
    orig = vp.prepare_latents

    def patched(*a, **kw):
        # only when actually renoising caller-provided media; second-pass
        # latent refinement calls prepare_latents with latents= and must
        # keep its own timestep
        media = kw.get("media_items", a[1] if len(a) > 1 else None)
        if media is not None:
            if "timestep" in kw:
                kw["timestep"] = sigma
            elif len(a) > 2:
                a = (a[0], a[1], sigma) + a[3:]
        return orig(*a, **kw)

    vp.prepare_latents = patched
    try:
        yield
    finally:
        vp.prepare_latents = orig


def _call_vp(vp, cfg, prompt, timesteps, seed, device,
             height, width, num_frames, frame_rate=24,
             media_items=None, latents=None, conditioning_items=None,
             output_type="pt", no_renoise=False, renoise_sigma=None):
    kw = dict(
        prompt=prompt,
        negative_prompt=cfg.get("negative_prompt", ""),
        timesteps=timesteps,
        guidance_scale=cfg["first_pass"]["guidance_scale"],
        stg_scale=cfg["first_pass"].get("stg_scale", 0),
        rescaling_scale=cfg["first_pass"].get("rescaling_scale", 1),
        skip_block_list=cfg["first_pass"].get("skip_block_list"),
        decode_timestep=cfg.get("decode_timestep", 0.0),
        decode_noise_scale=cfg.get("decode_noise_scale"),
        stochastic_sampling=cfg.get("stochastic_sampling", False),
        height=height, width=width, num_frames=num_frames,
        frame_rate=frame_rate,
        generator=torch.Generator(device=device).manual_seed(seed),
        media_items=media_items, latents=latents,
        conditioning_items=conditioning_items,
        output_type=output_type, is_video=True,
        vae_per_channel_normalize=True,
    )
    with contextlib.ExitStack() as stack:
        if no_renoise:
            stack.enter_context(_no_renoise(vp))
        if renoise_sigma is not None:
            stack.enter_context(_renoise_sigma(vp, renoise_sigma))
        return vp(**kw).images


# ------------------------------------------------------------- operations

def generate(pipeline, cfg, prompt, seed, device, height, width, num_frames,
             frame_rate=24, output_type="pt"):
    """From-scratch generation through the (multi-scale) pipeline config."""
    kw = _base_ms_kwargs(cfg, height, width, num_frames, seed, device,
                         frame_rate, output_type)
    kw.update(prompt=prompt)
    return pipeline(**kw).images


def _base_ms_kwargs(cfg, height, width, num_frames, seed, device, frame_rate,
                    output_type):
    return dict(
        downscale_factor=cfg.get("downscale_factor", 0.6666666),
        first_pass=cfg["first_pass"], second_pass=cfg.get("second_pass", {}),
        prompt=None,
        negative_prompt=cfg.get("negative_prompt", ""),
        output_type=output_type, height=height, width=width,
        num_frames=num_frames, frame_rate=frame_rate,
        generator=torch.Generator(device=device).manual_seed(seed),
        is_video=True, vae_per_channel_normalize=True,
    )


def _resize_media(media, h, w):
    """media_items (b,c,f,H,W) -> spatially resize to first-pass dims."""
    b, c, f, H, W = media.shape
    if (H, W) == (h, w):
        return media
    m = rearrange(media, "b c f h w -> (b f) c h w")
    m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return rearrange(m, "(b f) c h w -> b c f h w", f=f)


def _first_pass_dims(cfg, vp, height, width):
    """Replicates LTXMultiScalePipeline's first-pass dims computation."""
    df = cfg.get("downscale_factor", 0.6666666)
    vs = vp.vae_scale_factor
    w = int(width * df)
    w -= w % vs
    h = int(height * df)
    h -= h % vs
    return h, w


def rd_edit(pipeline, cfg, video_media, prompt_new, s,
            seed, device, height, width, num_frames, frame_rate=24,
            multiscale=True):
    """Partial-renoise edit at preservation ``s`` (1=keep source, 0=regen)."""
    sigma = 1.0 - s
    if sigma >= 1.0:
        # s=0: media would be fully noised == regeneration under c_new, and
        # prepare_latents asserts timestep < 1.0 when media is provided.
        return generate(pipeline, cfg, prompt_new, seed, device,
                        height, width, num_frames, frame_rate)
    if multiscale:
        vp = inner(pipeline)
        fh, fw = _first_pass_dims(cfg, vp, height, width)
        video_media = _resize_media(video_media, fh, fw)
        fp = dict(cfg["first_pass"])
        fp["timesteps"] = _steps_below(fp["timesteps"], sigma)
        kw = _base_ms_kwargs(cfg, height, width, num_frames, seed, device,
                             frame_rate, output_type="pt")
        kw["first_pass"] = fp
        kw.update(prompt=prompt_new, media_items=video_media)
        with _renoise_sigma(vp, sigma):
            return pipeline(**kw).images
    sched = cfg["first_pass"]["timesteps"]
    ts = _steps_below(sched, sigma)
    return _call_vp(inner(pipeline), cfg, prompt_new, ts, seed, device,
                    height, width, num_frames, frame_rate,
                    media_items=video_media, renoise_sigma=sigma)


def swap_edit(pipeline, cfg, prompt_old, prompt_new, sigma_swap,
              seed, device, height, width, num_frames, frame_rate=24):
    """Naive mid-trajectory condition swap: denoise from full noise under
    ``prompt_old`` down to ``sigma_swap`` (in latent space), then continue
    under ``prompt_new``."""
    vp = inner(pipeline)
    sched = cfg["first_pass"]["timesteps"]

    hi = _steps_above(sched, sigma_swap)
    if not hi:
        # swap before any c_old denoising == regenerate under c_new
        return _call_vp(vp, cfg, prompt_new, sched, seed, device,
                        height, width, num_frames, frame_rate)
    lat = _call_vp(vp, cfg, prompt_old, hi, seed, device,
                   height, width, num_frames, frame_rate,
                   output_type="latent")

    lo = _steps_below(sched, sigma_swap)
    return _call_vp(vp, cfg, prompt_new, lo, seed, device,
                    height, width, num_frames, frame_rate,
                    latents=lat, no_renoise=True)


def field_edit(pipeline, cfg, conditioning_items, prompt_new,
               seed, device, height, width, num_frames, frame_rate=24,
               sigma=None):
    """Per-segment noise field: ``conditioning_items`` are pre-built
    ConditioningItem objects (media + media_frame_number + strength).
    Remaining regions denoise from ``sigma`` (default: full schedule)."""
    vp = inner(pipeline)
    sched = cfg["first_pass"]["timesteps"]
    ts = sched if sigma is None else _steps_below(sched, sigma)
    return _call_vp(vp, cfg, prompt_new, ts, seed, device,
                    height, width, num_frames, frame_rate,
                    conditioning_items=conditioning_items)
