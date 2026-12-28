"""Diffusion gaussienne (DDPM) dans l'espace latent du VAE.

Bruitage (fixe) :      z_t = sqrt(alpha_bar_t) z_0 + sqrt(1 - alpha_bar_t) eps
Objectif :             le U-Net prédit eps, perte MSE pondérée par Min-SNR-gamma (Hang et al., 2023)
Guidance sans classifieur : eps = eps(z_t, vide) + w (eps(z_t, texte) - eps(z_t, vide))
Échantillonnage :      DDIM (= Euler en paramétrisation sigma) ou DPM-Solver++(2M), 20 à 50 pas.
"""

import math

import torch


def make_alphas_cumprod(T=1000, schedule="scaled_linear"):
    if schedule == "scaled_linear":   # celui de Stable Diffusion
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T, dtype=torch.float64) ** 2
    elif schedule == "linear":
        betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    elif schedule == "cosine":       # Nichol & Dhariwal
        s = 0.008
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        ac = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    else:
        raise ValueError(schedule)
    return torch.cumprod(1.0 - betas, dim=0)


class GaussianDiffusion:
    def __init__(self, T=1000, schedule="scaled_linear", device="cpu"):
        self.T = T
        self.schedule = schedule
        ac = make_alphas_cumprod(T, schedule)
        self.alphas_cumprod = ac.float().to(device)
        self.sqrt_ac = ac.sqrt().float().to(device)
        self.sqrt_1mac = (1 - ac).sqrt().float().to(device)
        self.snr = (ac / (1 - ac)).float().to(device)
        self.sigmas_k = ((1 - ac) / ac).sqrt().float().to(device)   # sigma au sens de Karras / k-diffusion

    def q_sample(self, z0, t, noise):
        a = self.sqrt_ac[t].view(-1, *([1] * (z0.ndim - 1)))
        b = self.sqrt_1mac[t].view(-1, *([1] * (z0.ndim - 1)))
        return a * z0 + b * noise

    def loss_weights(self, t, min_snr_gamma=5.0):
        if not min_snr_gamma or min_snr_gamma <= 0:
            return torch.ones_like(self.snr[t])
        snr = self.snr[t]
        return torch.clamp(snr, max=min_snr_gamma) / snr     # pondération Min-SNR pour la prédiction de eps

    def training_loss(self, eps_pred, noise, t, min_snr_gamma=5.0):
        mse = (eps_pred.float() - noise.float()).pow(2).flatten(1).mean(1)
        return (self.loss_weights(t, min_snr_gamma) * mse).mean()

    # ------------------------------------------------------------------ échantillonnage
    @torch.no_grad()
    def timesteps(self, steps, spacing="karras", device="cpu", rho=7.0):
        """Pas de temps décroissants. 'karras' resserre les pas près des faibles bruits (Karras et al., 2022)."""
        if spacing == "uniform":
            ts = torch.linspace(self.T - 1, 0, steps, device=device).round().long()
        else:
            smin, smax = self.sigmas_k[0].item(), self.sigmas_k[-1].item()
            ramp = torch.linspace(0, 1, steps, device=device)
            sig = (smax ** (1 / rho) + ramp * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
            log_all = self.sigmas_k.log().to(device)
            ts = (log_all[None, :] - sig.log()[:, None]).abs().argmin(dim=1)
        return torch.unique_consecutive(ts)

    def sample(self, eps_fn, shape, steps=25, sampler="dpmpp2m", generator=None, device="cpu", x_T=None,
               spacing="karras"):
        """eps_fn(x_vp, t_tensor) -> eps (la guidance est gérée dans eps_fn). Retourne z_0 (latent non mis à l'échelle)."""
        ts = self.timesteps(steps, spacing, device)
        sigmas = torch.cat([self.sigmas_k[ts], torch.zeros(1, device=device)])
        if x_T is None:
            x = torch.randn(shape, generator=generator, device=device) * sigmas[0]
        else:
            x = x_T * sigmas[0]
        old_denoised, t_prev = None, None
        for i, t in enumerate(ts.tolist()):
            s, s_next = sigmas[i], sigmas[i + 1]
            x_in = x / torch.sqrt(1.0 + s ** 2)                      # entrée du réseau en convention VP
            eps = eps_fn(x_in, torch.full((shape[0],), t, device=device, dtype=torch.long)).float()
            denoised = x - s * eps                                    # estimation de z_0
            if sampler == "ddim" or s_next == 0:
                x = denoised + s_next * eps if sampler == "ddim" else denoised
            elif sampler == "dpmpp2m":
                t_cur, t_next = -torch.log(s), -torch.log(s_next)
                h = t_next - t_cur
                if old_denoised is None:
                    x = (s_next / s) * x - torch.expm1(-h) * denoised
                else:
                    r = (t_cur - t_prev) / h
                    d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
                    x = (s_next / s) * x - torch.expm1(-h) * d
                t_prev = t_cur
            else:
                raise ValueError(sampler)
            old_denoised = denoised
        return x


def make_guided_eps_fn(unet, cond, uncond, guidance, amp_ctx):
    """cond / uncond : dicts {ctx (B, L, D), mask (B, L), pooled (B, D)}. Guidance sans classifieur."""

    def eps_fn(x, t):
        with amp_ctx():
            if guidance == 1.0 or uncond is None:
                return unet(x, t, cond["ctx"], cond["mask"], cond["pooled"]).float()
            x2 = torch.cat([x, x])
            t2 = torch.cat([t, t])
            ctx = torch.cat([uncond["ctx"], cond["ctx"]])
            mask = torch.cat([uncond["mask"], cond["mask"]])
            pooled = torch.cat([uncond["pooled"], cond["pooled"]])
            e_u, e_c = unet(x2, t2, ctx, mask, pooled).float().chunk(2)
        return e_u + guidance * (e_c - e_u)

    return eps_fn
