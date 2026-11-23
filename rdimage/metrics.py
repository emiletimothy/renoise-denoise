"""Image metrics against the source: CLIP ViT-L/14 similarity to c' and c, LPIPS (AlexNet),
DINOv2-base cosine distance and pixel MSE."""

import numpy as np
import torch


class ImageMetrics:
    def __init__(self, device="cuda"):
        import lpips
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.dev = device
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        self.cproc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
        self.dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self._text = {}

    @torch.no_grad()
    def text(self, prompt):
        if prompt not in self._text:
            ti = self.cproc(text=[prompt], return_tensors="pt", padding=True, truncation=True).to(self.dev)
            t = self.clip.get_text_features(**ti)
            self._text[prompt] = t / t.norm(dim=-1, keepdim=True)
        return self._text[prompt]

    @torch.no_grad()
    def feats(self, img):
        c = self.clip.get_image_features(**self.cproc(images=[img], return_tensors="pt").to(self.dev))
        d = self.dino(**self.dproc(images=[img], return_tensors="pt").to(self.dev)).pooler_output
        px = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        return dict(clip=c / c.norm(dim=-1, keepdim=True), dino=d / d.norm(dim=-1, keepdim=True),
                    px=px.permute(2, 0, 1)[None].to(self.dev))

    @torch.no_grad()
    def __call__(self, img, src, c_new, c0):
        """``src`` is ``feats(source image)``."""
        f = self.feats(img)
        return dict(
            clip_t_new=float(f["clip"] @ self.text(c_new).T),
            clip_t_old=float(f["clip"] @ self.text(c0).T),
            lpips=float(self.lp(f["px"] * 2 - 1, src["px"] * 2 - 1)),
            dino_dist=float(1 - (f["dino"] * src["dino"]).sum()),
            pix_mse=float(((f["px"] - src["px"]) ** 2).mean()))
