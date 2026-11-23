"""Renoise-denoise on FLUX.1-dev.

Convention of the paper's Algorithm 1: s is the noise level, Y = (1-s) X + s eps,
s = 0 keeps X and s = 1 regenerates. X is FLUX's packed VAE latent.

FluxImg2ImgPipeline's ``strength`` indexes the resolution-shifted schedule (at
512 px, strength 0.6 starts at noise level 0.75), so we mix at exactly s and
denoise through the generation schedule's points below s. The Euler step copies
FluxPipeline's (bf16 state, fp32 update); ``check_equivalence`` compares the two.
"""

import numpy as np
import torch

REPO = "black-forest-labs/FLUX.1-dev"
RENOISE_SEED_OFFSET = 1_000_000  # keeps the renoising noise apart from source noise


class FluxRD:
    def __init__(self, repo=REPO, size=512, steps=28, guidance=3.5,
                 device="cuda", dtype=torch.bfloat16):
        from diffusers import FluxPipeline
        # text encoders go to the GPU first; the transformer follows once they are freed
        self.pipe = FluxPipeline.from_pretrained(repo, torch_dtype=dtype)
        for m in (self.pipe.text_encoder, self.pipe.text_encoder_2, self.pipe.vae):
            m.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.tr, self.vae = self.pipe.transformer, self.pipe.vae
        self.device, self.dtype = device, dtype
        self.size, self.steps, self.guidance = size, steps, guidance
        self.vsf = self.pipe.vae_scale_factor
        self.lh = 2 * (size // (self.vsf * 2))            # unpacked latent side
        self.img_ids = self.pipe._prepare_latent_image_ids(
            1, self.lh // 2, self.lh // 2, device, dtype)
        self.schedule = self._schedule()                  # descending, ends at 0
        self._emb = {}

    def _schedule(self):
        """FluxPipeline's noise levels for ``steps`` steps at this size."""
        from diffusers.pipelines.flux.pipeline_flux import calculate_shift
        cfg = self.pipe.scheduler.config
        mu = calculate_shift((self.lh // 2) ** 2, cfg.get("base_image_seq_len", 256),
                             cfg.get("max_image_seq_len", 4096),
                             cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15))
        n = self.steps
        self.pipe.scheduler.set_timesteps(
            sigmas=np.linspace(1.0, 1 / n, n), mu=mu, device=self.device)
        return self.pipe.scheduler.sigmas.clone().to(self.device)  # float32, n + 1

    def sigmas_from(self, s):
        """[s] followed by the schedule points below s."""
        s = float(s)
        below = self.schedule[self.schedule < s - 1e-6]
        return torch.cat([torch.tensor([s], dtype=torch.float32, device=self.device), below])

    @torch.no_grad()
    def encode_prompts(self, prompts):
        for p in prompts:
            if p not in self._emb:
                self._emb[p] = self.pipe.encode_prompt(
                    prompt=p, prompt_2=None, device=self.device,
                    num_images_per_prompt=1, max_sequence_length=512)

    def drop_text_encoders(self):
        """Free T5 and CLIP after encoding, then load the transformer (fits a 40 GB GPU)."""
        self.pipe.text_encoder = self.pipe.text_encoder_2 = None
        torch.cuda.empty_cache()
        self.tr.to(self.device)

    def noise(self, seed):
        """Packed N(0, I) latent, the same draw as FluxPipeline.prepare_latents."""
        from diffusers.utils.torch_utils import randn_tensor
        g = torch.Generator("cpu").manual_seed(int(seed))
        e = randn_tensor((1, 16, self.lh, self.lh), generator=g,
                         device=torch.device(self.device), dtype=self.dtype)
        return self.pipe._pack_latents(e, 1, 16, self.lh, self.lh)

    def renoise_eps(self, seed):
        return self.noise(RENOISE_SEED_OFFSET + int(seed))

    @torch.no_grad()
    def decode(self, lat):
        z = self.pipe._unpack_latents(lat, self.size, self.size, self.vsf)
        z = z / self.vae.config.scaling_factor + self.vae.config.shift_factor
        img = self.vae.decode(z.to(self.vae.dtype), return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")[0]

    @torch.no_grad()
    def velocity(self, lat, sigma, prompt):
        pe, pooled, tids = self._emb[prompt]
        t = (sigma * 1000).reshape(1).expand(lat.shape[0]).to(lat.dtype)
        guid = torch.full([1], self.guidance, device=self.device,
                          dtype=torch.float32).expand(lat.shape[0])
        with self.tr.cache_context("cond"):
            return self.tr(hidden_states=lat, timestep=t / 1000, guidance=guid,
                           pooled_projections=pooled, encoder_hidden_states=pe,
                           txt_ids=tids, img_ids=self.img_ids,
                           joint_attention_kwargs=None, return_dict=False)[0]

    @torch.no_grad()
    def integrate(self, lat, sigmas, prompt, record=False):
        """Euler steps along ``sigmas`` (descending to 0).
        Returns the final latent, the first velocity and, with ``record``, the trajectory."""
        traj = [(float(sigmas[0]), lat)] if record else None
        v0 = None
        for i in range(len(sigmas) - 1):
            v = self.velocity(lat, sigmas[i], prompt)
            if v0 is None:
                v0 = v
            lat = (lat.to(torch.float32) + (sigmas[i + 1] - sigmas[i]) * v).to(v.dtype)
            if record:
                traj.append((float(sigmas[i + 1]), lat))
        return lat, v0, traj

    def generate(self, prompt, seed, record=False):
        return self.integrate(self.noise(seed), self.schedule, prompt, record)

    def rd_edit(self, x, prompt_new, s, eps):
        """Algorithm 1: Y = (1-s) X + s eps, then denoise from s under c'.
        Returns X', Y, the first velocity v(Y, s, c') and the NFEs used."""
        y = ((1 - s) * x.to(torch.float32) + s * eps.to(torch.float32)).to(self.dtype)
        sig = self.sigmas_from(s)
        out, v0, _ = self.integrate(y, sig, prompt_new)
        return out, y, v0, len(sig) - 1

    def x1_hat(self, y, s, v):
        """Clean-sample prediction y - s v (the paper's x + (1-t) v at t = 1-s)."""
        return y.to(torch.float32) - s * v.to(torch.float32)

    def swap_edit(self, src_traj, prompt_new, sigma_swap):
        """Naive conditioning swap: continue the source's own trajectory from the largest
        schedule point at or below ``sigma_swap`` under c'. sigma_swap = 1 regenerates
        from the source's initial noise."""
        idx = next(i for i, (sg, _) in enumerate(src_traj) if sg <= sigma_swap + 1e-6)
        sg, lat = src_traj[idx]
        sig = self.schedule[idx:]
        out, _, _ = self.integrate(lat, sig, prompt_new)
        return out, sg, len(sig) - 1


@torch.no_grad()
def check_equivalence(rd, prompt, seed):
    """Max |difference| between our sampler and diffusers' FluxPipeline from the same noise."""
    ref = rd.pipe(prompt_embeds=rd._emb[prompt][0], pooled_prompt_embeds=rd._emb[prompt][1],
                  height=rd.size, width=rd.size, num_inference_steps=rd.steps,
                  guidance_scale=rd.guidance, latents=rd.noise(seed), output_type="latent").images
    ours, _, _ = rd.generate(prompt, seed)
    return (ref.float() - ours.float()).abs().max().item()
