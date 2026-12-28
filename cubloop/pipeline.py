"""Assemblage de la boucle complète : image -> description -> image.

    pipe = LoopPipeline(device, captioner_ckpt=..., clip_ckpt=..., ldm_ckpt=..., vae_ckpt=..., judge_ckpt=...)
    seqs, beams, sims = pipe.describe(images)                  # beam search + rerank CLIP-CUB
    best, all_imgs, sims = pipe.generate(clip_tokens, n=4)     # diffusion + rerank CLIP-CUB
"""

import torch

from .diffusion import GaussianDiffusion, make_guided_eps_fn
from .models.captioner import load_captioner
from .models.clip_cub import load_clip
from .models.common import pm1_to_u8
from .models.conditioning import TextConditioner
from .models.decoding import beam_search, greedy_decode, to_clip_tokens
from .models.unet import load_unet
from .models.vae import load_vae
from .utils.misc import autocast_ctx


class LoopPipeline:
    def __init__(self, device, captioner_ckpt=None, clip_ckpt=None, ldm_ckpt=None, vae_ckpt=None, judge_ckpt=None,
                 attr_ckpt=None, amp=True, vocab_fingerprint=None):
        self.device = device
        self.amp = amp
        self.captioner = load_captioner(captioner_ckpt, device) if captioner_ckpt else None
        self.clip = load_clip(clip_ckpt, device) if clip_ckpt else None
        self.judge = load_clip(judge_ckpt, device) if judge_ckpt else None
        self.attr = None
        if attr_ckpt:
            from .models.evaluators import load_attr_classifier
            self.attr = load_attr_classifier(attr_ckpt, device)
        self.unet = self.vae = self.diffusion = self.conditioner = None
        if ldm_ckpt:
            self.unet, ck = load_unet(ldm_ckpt, device)
            self.scale_factor = float(ck["scale_factor"])
            self.diffusion = GaussianDiffusion(ck.get("T", 1000), ck.get("schedule", "scaled_linear"), device)
            self.max_len = ck.get("max_len", 32)
            if self.clip is None:
                raise ValueError("la diffusion a besoin de CLIP-CUB (clip_ckpt) pour encoder le texte")
            self.conditioner = TextConditioner(self.clip)
        if vae_ckpt:
            self.vae = load_vae(vae_ckpt, device)
        if vocab_fingerprint:
            for name, m in (("captioner", self.captioner), ("clip", self.clip), ("judge", self.judge)):
                fp = getattr(m, "vocab_fingerprint", None) if m is not None else None
                if fp and fp != vocab_fingerprint:
                    raise ValueError(f"{name} n'utilise pas le même vocabulaire que les données")

    def amp_ctx(self):
        return autocast_ctx(self.device, self.amp)

    # ---------------------------------------------------------------- image -> texte
    @torch.no_grad()
    def describe(self, images, beam=5, rerank=True, length_penalty=0.6, max_len=32):
        """Retourne (meilleure séquence (B, T), toutes les séquences du beam (B, K, T), similarités CLIP (B, K))."""
        images = images.to(self.device)
        with self.amp_ctx():
            if beam <= 1:
                seqs = greedy_decode(self.captioner, images, max_len)
                return seqs, seqs.unsqueeze(1), None
            beams, scores = beam_search(self.captioner, images, beam=beam, max_len=max_len,
                                        length_penalty=length_penalty)
        B, K, T = beams.shape
        sims = None
        best = torch.zeros(B, dtype=torch.long, device=self.device)
        if rerank and self.clip is not None:
            with self.amp_ctx():
                txt = self.clip.encode_text(to_clip_tokens(beams.view(B * K, T), max_len)).view(B, K, -1)
                img = self.clip.encode_image(images)
            sims = (txt * img[:, None]).sum(-1).float()
            best = sims.argmax(1)
        return beams[torch.arange(B, device=self.device), best], beams, sims

    # ---------------------------------------------------------------- texte -> image
    @torch.no_grad()
    def generate(self, clip_tokens, n=4, guidance=4.0, steps=25, sampler="dpmpp2m", seed=0, rerank=True,
                 decode_chunk=16, spacing="karras"):
        """clip_tokens (B, L) au format CLIP ([<bos>] mots [<eos>] <pad>). Retourne
        (meilleure image par description (B, 3, H, W) uint8, toutes (B, n, 3, H, W) uint8, similarités (B, n))."""
        clip_tokens = clip_tokens.to(self.device)
        B = clip_tokens.size(0)
        with self.amp_ctx():
            cond = self.conditioner(clip_tokens)
        cond = {k: v.repeat_interleave(n, dim=0) for k, v in cond.items()}
        uncond = self.conditioner.null(B * n, clip_tokens.size(1), self.device)
        eps_fn = make_guided_eps_fn(self.unet, cond, uncond, guidance, self.amp_ctx)
        C, S = self.unet.cfg["in_ch"], self.unet.cfg["latent_size"]
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        z = self.diffusion.sample(eps_fn, (B * n, C, S, S), steps=steps, sampler=sampler, generator=g,
                                  device=self.device, spacing=spacing)
        imgs = []
        for s in range(0, z.size(0), decode_chunk):
            with self.amp_ctx():
                imgs.append(pm1_to_u8(self.vae.decode(z[s:s + decode_chunk] / self.scale_factor)))
        imgs = torch.cat(imgs)
        H = imgs.shape[-1]
        all_imgs = imgs.view(B, n, 3, H, H)
        sims = None
        best_idx = torch.zeros(B, dtype=torch.long, device=self.device)
        if rerank and n > 1:
            with self.amp_ctx():
                ie = self.clip.encode_image(imgs).view(B, n, -1)
                te = self.clip.encode_text(clip_tokens)
            sims = (ie * te[:, None]).sum(-1).float()
            best_idx = sims.argmax(1)
        return all_imgs[torch.arange(B, device=self.device), best_idx], all_imgs, sims

    # ---------------------------------------------------------------- évaluation
    @torch.no_grad()
    def judge_image(self, images):
        with self.amp_ctx():
            return self.judge.encode_image(images.to(self.device))

    @torch.no_grad()
    def judge_text(self, clip_tokens):
        with self.amp_ctx():
            return self.judge.encode_text(clip_tokens.to(self.device))

    @torch.no_grad()
    def attributes(self, images):
        with self.amp_ctx():
            return torch.sigmoid(self.attr(images.to(self.device)).float())
