"""Latent diffusion over WINK patch embeddings.

The latent is the existing learned PatchEmbed output, not a VAE. PatchEmbed and
PatchHead are the encoder/decoder and are trained jointly with the denoiser,
mirroring DagoBERT's CandleEmbedding/CandleHead design.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tardits.modules.core import cd_conjugate, cd_mul

from wink.modules.diffusion import EPS, DiffusionConfig, GaussianDiffusion


class LatentGaussianDiffusion(GaussianDiffusion):
    """DDPM/DDIM in the patch-latent space.

    Phase A trains x0 prediction only. Epsilon/v prediction needs a latent head
    and is a separate phase; asking for it here fails loudly.
    """

    def __init__(self, config: DiffusionConfig):
        if config.space != "latent":
            raise ValueError("LatentGaussianDiffusion requires diffusion.space='latent'")
        if config.prediction == "epsilon":
            raise ValueError("latent epsilon prediction is not implemented yet")
        if config.prediction not in {"x0", "v"}:
            raise ValueError(f"unknown latent prediction {config.prediction!r}")
        if config.prediction == "v" and not config.latent_head:
            raise ValueError("latent v prediction requires diffusion.latent_head=True")
        super().__init__(config)

    @staticmethod
    def _complex_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        diff = a - b
        return (diff.real ** 2 + diff.imag ** 2).mean()

    @staticmethod
    def _cd_rotor_loss(
        h_pred: torch.Tensor, h_target: torch.Tensor, level: int
    ) -> torch.Tensor:
        """Cayley-Dickson rotor alignment: h_pred * conj(h_target) -> identity."""
        prod = cd_mul(
            h_pred, cd_conjugate(h_target, level=level), level=level
        )
        target_real = torch.zeros_like(prod.real)
        target_real[..., 0] = 1.0
        return F.mse_loss(prod.real, target_real) + F.mse_loss(
            prod.imag, torch.zeros_like(prod.imag)
        )

    @staticmethod
    def _unit_rms(h: torch.Tensor) -> torch.Tensor:
        norm = h.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        return h / (norm + EPS)

    def loss(
        self,
        model: torch.nn.Module,
        x0: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if getattr(model, "cond_channels", 0) > 0:
            raise ValueError(
                "latent v0.2 supports additive/rotor class conditioning, not channel planes"
            )
        h0 = model.encode_image(x0, y)
        if self.config.latent_unit_rms and getattr(model, "latent_norm", None) is not None:
            raise ValueError(
                "latent_unit_rms and model.latent_norm='hyper_rms' are both active; "
                "disable latent_unit_rms"
            )
        if self.config.latent_unit_rms:
            h0 = self._unit_rms(h0)
        if noise is None:
            noise = torch.randn_like(h0)
        h_t = self.q_sample(h0, t, noise)
        h_feat = model.forward_latent(
            h_t, t, y,
            rotor_before=self.config.latent_rotor_order == "before",
            final_norm=self.config.latent_final_norm == "denoiser",
        )
        s1, s2 = self._a(t)
        if self.config.prediction == "v":
            v_hat = model.latent_head(h_feat)
            v_target = s1 * noise - s2 * h0
            latent_mse = self._complex_mse(v_hat, v_target)
            latent_loss = latent_mse
            h0_hat = s1 * h_t - s2 * v_hat
        else:
            h0_hat = h_feat
            latent_mse = self._complex_mse(h0_hat, h0)
            if self.config.latent_loss_type == "rotor":
                latent_loss = self._cd_rotor_loss(
                    h0_hat, h0, self.config.level if hasattr(self.config, "level")
                    else getattr(model.config, "level", 1)
                )
            else:
                latent_loss = latent_mse
        x0_hat = model.decode_latent(
            h0_hat, apply_norm=self.config.latent_final_norm == "decoder"
        )
        data_per = F.mse_loss(x0_hat, x0, reduction="none").mean(dim=(1, 2, 3))
        if self.config.loss_mix == "alpha_bar":
            data_w = s1.squeeze(-1).squeeze(-1).squeeze(-1) ** 2
        else:
            data_w = torch.ones_like(data_per)
        loss = (
            self.config.latent_loss_weight * latent_loss
            + self.config.data_loss_weight * (data_w * data_per).mean()
        )
        return loss, {
            "loss": loss.detach(),
            "x0_mse": data_per.mean().detach(),
            "latent_mse": latent_mse.detach(),
            "latent_loss": latent_loss.detach(),
            "data_loss": data_per.mean().detach(),
            "data_w": data_w.mean().detach(),
        }

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        shape: tuple[int, int, int, int],
        y: torch.Tensor | None = None,
        steps: int | None = None,
        eta: float | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        guidance: float = 1.0,
    ) -> torch.Tensor:
        """Sample in latent space and decode once at the end."""
        if steps is None:
            steps = self.config.sampler_steps
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if eta is None:
            eta = 1.0 if self.config.sampler == "ddpm" else self.config.eta
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        if guidance < 0.0:
            raise ValueError(f"guidance must be >= 0, got {guidance}")

        if getattr(model, "cond_channels", 0) > 0:
            raise ValueError(
                "latent v0.2 supports additive/rotor class conditioning, not channel planes"
            )
        if device is None:
            device = next(model.parameters()).device
        device = torch.device(device)
        batch = shape[0]
        t_len = model.num_patches
        n_embd = model.config.n_embd
        hd = model.hyper_dim

        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))

        def randn(shape_: tuple[int, ...]) -> torch.Tensor:
            return torch.randn(
                shape_,
                dtype=torch.complex64,
                generator=generator,
                device=device,
            )

        h = randn((batch, t_len, n_embd, hd))
        times = torch.linspace(
            self.config.timesteps - 1, 0, steps, device=device
        ).long()

        for i, t_curr_t in enumerate(times):
            t_curr = int(t_curr_t.item())
            if t_curr == 0:
                # The previous DDIM update with t_next=0 already produced x0.
                # Calling the denoiser at t=0 again re-conditions clean h0 and
                # visibly collapses samples to a patch grid.
                break
            t_batch = torch.full(
                (batch,), t_curr, device=device, dtype=torch.long
            )
            kw = dict(
                rotor_before=self.config.latent_rotor_order == "before",
                final_norm=self.config.latent_final_norm == "denoiser",
            )
            if guidance != 1.0 and y is not None:
                feat_cond = model.forward_latent(h, t_batch, y, **kw)
                feat_null = model.forward_latent(h, t_batch, None, **kw)
                feat = feat_null + guidance * (feat_cond - feat_null)
            else:
                feat = model.forward_latent(h, t_batch, y, **kw)

            t_next = int(times[i + 1].item())
            s1, s2 = self._a(t_batch)
            if self.config.prediction == "v":
                v_hat = model.latent_head(feat)
                h0 = s1 * h - s2 * v_hat
                eps = s1 * v_hat + s2 * h
            else:
                h0 = feat
                eps = (h - s1 * h0) / (s2 + EPS)
            s1n = self.sqrt_alpha_bar[t_next]
            ab_t = s1 * s1
            ab_n = s1n * s1n
            sigma2 = eta * (1.0 - ab_n) / (1.0 - ab_t + EPS) * (
                1.0 - ab_t / (ab_n + EPS)
            )
            sigma2 = torch.where(sigma2 > 0.0, sigma2, torch.zeros_like(sigma2))
            h = torch.sqrt(ab_n) * h0 + torch.sqrt(1.0 - ab_n - sigma2) * eps
            if eta > 0.0:
                h = h + torch.sqrt(sigma2) * randn(h.shape)

        return model.decode_latent(
            h, apply_norm=self.config.latent_final_norm == "decoder"
        )


def build_diffusion(config: DiffusionConfig) -> torch.nn.Module:
    """Instantiate the pixel or latent diffusion wrapper from config.space."""
    if config.space == "latent":
        return LatentGaussianDiffusion(config)
    return GaussianDiffusion(config)
