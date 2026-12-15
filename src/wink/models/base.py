"""Shared image-transformer base and config.

Only the block factory differs between the hyper and RAT denoisers; everything
else (patch embedding, 2D position, class conditioning, time rotor, head) is
shared so the attention comparison is controlled.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from tardits.modules import HyperLinear, HyperRMSNorm
from wink.modules.diffusion import (
    AdditiveTimeEmbedding,
    ClassRotorEmbedding,
    TimeRotorEmbedding,
)
from wink.modules.patchify import (
    FactorizedPositionEmbedding,
    Patchify,
    Unpatchify,
)


@dataclass
class ImageModelConfig:
    level: int = 1
    image_size: int = 28
    in_channels: int = 1
    patch_size: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_layer: int = 4
    dropout: float = 0.0
    num_classes: int = 0
    # Optional learned text prefix. `text_vocab_size > 0` makes `y` a tensor of
    # token ids (0 = null) instead of class labels. This is a fixed-length
    # prefix, not a tokenizer; the text model produces the ids.
    text_vocab_size: int = 0
    text_max_len: int = 0
    # Optional frozen external text features, shape [text_vocab_size, feature_dim].
    # They are projected through one HyperLinear into n_embd; token 0 is null.
    text_features: str = ""
    # Optional per-dataset prompt ids, e.g. a character-level tokenization of
    # zero..nine. Each row must be exactly text_max_len long; token 0 is null.
    text_prompts: list[list[int]] = field(default_factory=list)
    # "additive" adds a learned class code to every patch token; "channel"
    # appends a one-hot class plane; "rotor" multiplies every token by a
    # per-class hypercomplex rotor (null class = identity).
    class_conditioning: str = "additive"
    # Extra input channels used by "channel" conditioning; set equal to
    # num_classes for a one-hot plane.
    cond_channels: int = 0
    time_conditioning: str = "rotor"  # rotor | additive | rotor+additive | none
    # "learned2d" is the additive row+col table; "row_rope" is vertical GyRoPE
    # inside RAT; "rope2d" is sequential row+col GyRoPE inside Hyper; "none"
    # disables explicit positions.
    pos_embed: str = "learned2d"  # learned2d | row_rope | rope2d | none
    # Add a HyperLinear latent head for epsilon/v prediction. Off for x0 and
    # for all pixel checkpoints, so existing state dicts stay compatible.
    latent_head: bool = False
    # Order of the two independent isometries in closed-set conditioning.
    # "before" = class rotor then time rotor; "after" = time rotor then class
    # rotor. In H+ the axes are separate, so these do not commute.
    class_rotor_order: str = "before"  # before | after
    # Normalize the PatchEmbed clean latent. "none" keeps the historical
    # diffusion-level latent_unit_rms switch; "hyper_rms" uses the shared
    # per-token HyperRMSNorm and replaces that global unit-RMS.
    latent_norm: str = "none"  # none | hyper_rms

    def __post_init__(self) -> None:
        if self.level < 1:
            raise ValueError(f"level must be >= 1, got {self.level}")
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}")
        if self.in_channels <= 0:
            raise ValueError(
                f"in_channels must be positive, got {self.in_channels}"
            )
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size})"
            )
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.n_embd <= 0 or self.n_head <= 0:
            raise ValueError(
                f"n_embd and n_head must be positive, got "
                f"n_embd={self.n_embd}, n_head={self.n_head}"
            )
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head "
                f"({self.n_head})"
            )
        if self.latent_norm not in {"none", "hyper_rms"}:
            raise ValueError(
                f"unknown latent_norm {self.latent_norm!r}; "
                "expected 'none' or 'hyper_rms'"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.num_classes < 0:
            raise ValueError(
                f"num_classes must be >= 0, got {self.num_classes}"
            )
        if self.text_vocab_size < 0 or self.text_max_len < 0:
            raise ValueError("text_vocab_size and text_max_len must be >= 0")
        if (self.text_vocab_size == 0) != (self.text_max_len == 0):
            raise ValueError(
                "text_vocab_size and text_max_len must either both be 0 "
                "or both be > 0"
            )
        if self.text_vocab_size > 0 and self.num_classes > 0:
            raise ValueError(
                "text prefix and class conditioning are separate modes; "
                "set num_classes=0 when text_vocab_size > 0"
            )
        if self.text_features:
            if self.text_vocab_size <= 0 or self.text_max_len <= 0:
                raise ValueError("text_features requires a text prefix config")
        if self.text_prompts:
            if self.text_vocab_size <= 0 or self.text_max_len <= 0:
                raise ValueError("text_prompts requires a text prefix config")
            if not self.text_prompts:
                raise ValueError("text_prompts must not be empty")
            for row in self.text_prompts:
                if len(row) != self.text_max_len:
                    raise ValueError(
                        "every text_prompts row must have text_max_len entries"
                    )
                if any(not 0 <= int(tok) < self.text_vocab_size for tok in row):
                    raise ValueError("text_prompts token id out of range")
        if self.cond_channels < 0:
            raise ValueError(
                f"cond_channels must be >= 0, got {self.cond_channels}"
            )
        if self.cond_channels > 0 and self.num_classes == 0:
            raise ValueError("cond_channels > 0 requires num_classes > 0")
        if self.class_conditioning == "channel" and self.cond_channels == 0:
            raise ValueError("class_conditioning='channel' requires cond_channels > 0")
        if self.class_conditioning not in {"additive", "channel", "rotor"}:
            raise ValueError(
                f"unknown class_conditioning {self.class_conditioning!r}; "
                "expected 'additive', 'channel' or 'rotor'"
            )
        if self.time_conditioning not in {
            "rotor",
            "additive",
            "rotor+additive",
            "none",
        }:
            raise ValueError(
                f"unknown time_conditioning {self.time_conditioning!r}; "
                "expected 'rotor', 'additive', 'rotor+additive' or 'none'"
            )
        if self.pos_embed not in {"learned2d", "row_rope", "rope2d", "none"}:
            raise ValueError(
                f"unknown pos_embed {self.pos_embed!r}; "
                "expected 'learned2d', 'row_rope', 'rope2d' or 'none'"
            )

    @property
    def hyper_dim(self) -> int:
        return 2 ** (self.level - 1)

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def input_patch_dim(self) -> int:
        return (
            self.in_channels + self.cond_channels
        ) * self.patch_size * self.patch_size

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size


class PatchEmbed(nn.Module):
    """[B, P, C*p*p] real -> [B, P, n_embd, hyper_dim] complex."""

    def __init__(self, patch_dim: int, n_embd: int, level: int):
        super().__init__()
        self.patch_dim = int(patch_dim)
        self.n_embd = int(n_embd)
        self.level = int(level)
        self.hyper_dim = 2 ** (level - 1)
        self.proj = nn.Linear(patch_dim, n_embd * self.hyper_dim * 2)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        x = self.proj(patches)
        b, p, _ = x.shape
        pairs = x.view(b, p, self.n_embd, self.hyper_dim, 2)
        return torch.view_as_complex(pairs.contiguous())


class PatchHead(nn.Module):
    """[B, P, n_embd, hyper_dim] complex -> [B, P, C*p*p] real."""

    def __init__(self, n_embd: int, patch_dim: int, level: int):
        super().__init__()
        self.n_embd = int(n_embd)
        self.patch_dim = int(patch_dim)
        self.level = int(level)
        self.hyper_dim = 2 ** (level - 1)
        self.lin = nn.Linear(
            n_embd * self.hyper_dim * 2, patch_dim, bias=False
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h.real, h.imag], dim=-1)
        flat = x.flatten(start_dim=-2)
        return self.lin(flat)


class ClassEmbedding(nn.Module):
    """Learned complex class code added to every patch token."""

    def __init__(self, num_classes: int, n_embd: int, level: int):
        super().__init__()
        self.num_classes = int(num_classes)
        self.n_embd = int(n_embd)
        self.hyper_dim = 2 ** (level - 1)
        self.weight = nn.Parameter(
            torch.empty(
                num_classes, n_embd, self.hyper_dim, dtype=torch.complex64
            )
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            std = 1.0 / math.sqrt(2.0)
            real = torch.randn_like(self.weight.real) * std
            imag = torch.randn_like(self.weight.imag) * std
            self.weight.copy_(torch.complex(real, imag))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y is None:
            raise ValueError("class labels are required when num_classes > 0")
        y = y.long()
        if y.min().item() < 0 or y.max().item() >= self.num_classes:
            raise ValueError(
                f"class labels must be in [0, {self.num_classes}), "
                f"got [{y.min().item()}, {y.max().item()}]"
            )
        return self.weight[y].unsqueeze(1)  # [B, 1, C, hyper_dim]


class TextPrefixEmbedding(nn.Module):
    """Learned token ids -> complex prefix tokens.

    One token per prompt for the first experiment; ``text_max_len`` exists so
    multi-token prompts can share the same plumbing. There is no tokenizer here:
    the caller supplies ids, and 0 is the null token.
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        n_embd: int,
        level: int,
        feature_path: str = "",
    ):
        super().__init__()
        if vocab_size < 1 or max_len < 1:
            raise ValueError("vocab_size and max_len must be >= 1")
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.n_embd = int(n_embd)
        self.hyper_dim = 2 ** (level - 1)
        self.feature_mode = bool(feature_path)
        if self.feature_mode:
            payload = torch.load(feature_path, map_location="cpu", weights_only=False)
            features = payload["features"].detach().to(torch.complex64)
            if features.ndim != 2 or features.shape[0] != vocab_size:
                raise ValueError(
                    f"text feature table must be [{vocab_size}, dim], "
                    f"got {tuple(features.shape)}"
                )
            self.feature_dim = int(features.shape[1])
            self.register_buffer("features", features, persistent=False)
            self.proj = HyperLinear(self.feature_dim, n_embd, level=level)
            self.embed = None
        else:
            self.feature_dim = 0
            self.embed = nn.Parameter(
                torch.empty(vocab_size, n_embd, self.hyper_dim, dtype=torch.complex64)
            )
            self.proj = None
        self._reset_parameters(level)

    def _reset_parameters(self, level: int) -> None:
        with torch.no_grad():
            std = 1.0 / math.sqrt(2.0**level)
            params = [] if self.feature_mode else [self.embed]
            for param in params:
                real = torch.randn_like(param.real) * std
                imag = torch.randn_like(param.imag) * std
                param.copy_(torch.complex(real, imag))

    def forward(self, ids: torch.Tensor | None, batch: int, device) -> torch.Tensor:
        if ids is None:
            ids = torch.zeros(batch, self.max_len, dtype=torch.long, device=device)
        else:
            ids = ids.long()
            if ids.ndim == 1:
                if self.max_len == 1 and ids.shape[0] == batch:
                    ids = ids.unsqueeze(1)
                elif ids.shape[0] == self.max_len:
                    # One prompt shared by the whole sampling batch.
                    ids = ids.unsqueeze(0).expand(batch, -1)
                else:
                    raise ValueError(
                        f"text ids must be [B, {self.max_len}], [B] for "
                        f"max_len=1, or [{self.max_len}] for a shared prompt; "
                        f"got {tuple(ids.shape)}"
                    )
            if ids.ndim != 2 or ids.shape[0] != batch or ids.shape[1] != self.max_len:
                raise ValueError(
                    f"text ids must be [B, {self.max_len}], [B] for max_len=1, "
                    f"or [{self.max_len}] for a shared prompt; got {tuple(ids.shape)}"
                )
            if ids.min().item() < 0 or ids.max().item() >= self.vocab_size:
                raise ValueError(
                    f"text ids must be in [0, {self.vocab_size}), got "
                    f"[{ids.min().item()}, {ids.max().item()}]"
                )
        if self.feature_mode:
            # [B, L, feature_dim] -> [B, L, feature_dim, 1] -> HyperLinear
            out = self.proj(self.features[ids].unsqueeze(-1)).unsqueeze(2)
        else:
            out = self.embed[ids].unsqueeze(2)  # [B, L, 1, C, hd]
        return out.squeeze(2)


class ImageTransformerBase(nn.Module):
    """Patch-based complex denoiser; subclasses only build the blocks."""

    arch = "base"

    def __init__(self, config: ImageModelConfig):
        super().__init__()
        self.config = config
        self.level = config.level
        self.hyper_dim = config.hyper_dim
        self.num_patches = config.num_patches
        self.grid_size = config.grid_size
        self.patch_dim = config.patch_dim
        self.input_patch_dim = config.input_patch_dim

        self.patchify = Patchify(config.patch_size)
        self.patch_embed = PatchEmbed(
            self.input_patch_dim, config.n_embd, config.level
        )
        self.latent_norm = (
            HyperRMSNorm(config.n_embd, level=config.level)
            if config.latent_norm == "hyper_rms"
            else None
        )
        self.pos_embed = (
            FactorizedPositionEmbedding(
                self.grid_size,
                self.grid_size,
                config.n_embd,
                config.level,
            )
            if config.pos_embed == "learned2d"
            else None
        )
        self.text_embed = (
            TextPrefixEmbedding(
                config.text_vocab_size,
                config.text_max_len,
                config.n_embd,
                config.level,
                feature_path=config.text_features,
            )
            if config.text_vocab_size > 0
            else None
        )
        if config.class_rotor_order not in {"before", "after"}:
            raise ValueError(
                f"unknown class_rotor_order {config.class_rotor_order!r}; "
                "expected 'before' or 'after'"
            )
        self.class_rotor_order = config.class_rotor_order
        self.class_conditioning = config.class_conditioning
        self.cond_channels = config.cond_channels
        self.class_embed = (
            ClassEmbedding(config.num_classes, config.n_embd, config.level)
            if config.num_classes > 0 and config.class_conditioning == "additive"
            else None
        )
        self.class_rotor = (
            ClassRotorEmbedding(config.num_classes, config.n_embd, config.level)
            if config.num_classes > 0 and config.class_conditioning == "rotor"
            else None
        )
        self.time_rotor = (
            TimeRotorEmbedding(config.n_embd, config.level)
            if "rotor" in config.time_conditioning
            else None
        )
        self.time_additive = (
            AdditiveTimeEmbedding(config.n_embd, config.level)
            if "additive" in config.time_conditioning
            else None
        )

        self.blocks = self._build_blocks(config)
        self.ln_f = HyperRMSNorm(config.n_embd, level=config.level)
        self.head = PatchHead(config.n_embd, self.patch_dim, config.level)
        self.latent_head = (
            HyperLinear(config.n_embd, config.n_embd, level=config.level)
            if config.latent_head
            else None
        )
        self.unpatchify = Unpatchify(
            config.patch_size, config.image_size, config.in_channels
        )

    def _build_blocks(self, config: ImageModelConfig) -> nn.ModuleList:
        raise NotImplementedError

    def _add_cond_plane(self, x: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        if self.cond_channels <= 0:
            return x
        batch = x.shape[0]
        plane = torch.zeros(
            batch, self.config.num_classes, x.shape[-2], x.shape[-1],
            device=x.device, dtype=x.dtype,
        )
        if y is not None:
            valid = y >= 0
            if valid.any():
                codes = F.one_hot(
                    y[valid].long(), self.config.num_classes
                ).to(x.dtype)
                plane[valid] = codes[:, :, None, None]
        return torch.cat([x, plane], dim=1)

    def encode_image(
        self, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Image -> clean patch latent, before position/class/time conditioning."""
        if x.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(x.shape)}")
        h = self.patch_embed(self.patchify(self._add_cond_plane(x, y)))
        if self.latent_norm is not None:
            h = self.latent_norm(h)
        return h

    def forward_latent(
        self,
        h: torch.Tensor,
        timesteps: torch.Tensor,
        y: torch.Tensor | None = None,
        rotor_before: bool = False,
        final_norm: bool = False,
    ) -> torch.Tensor:
        """Denoise a patch latent; no patchify and no decode.

        The time rotor lives here (one rotor, not one in q_sample and one here).
        Text prefixes are deliberately unsupported in latent mode for v0.2.
        """
        if self.text_embed is not None:
            raise ValueError("latent diffusion does not support a text prefix yet")
        if h.ndim != 4:
            raise ValueError(f"expected [B, T, C, hd], got {tuple(h.shape)}")
        if timesteps.ndim != 1 or timesteps.shape[0] != h.shape[0]:
            raise ValueError(
                "timesteps must be [B] matching the latent; got "
                f"{tuple(timesteps.shape)} for batch {h.shape[0]}"
            )
        if rotor_before and self.time_rotor is not None:
            h = self.time_rotor(h, timesteps)
        if self.pos_embed is not None:
            h = h + self.pos_embed().unsqueeze(0)
        if self.class_embed is not None and y is not None:
            valid = y >= 0
            if valid.any():
                code = self.class_embed(y.clamp(min=0))
                mask = valid.view(-1, 1, 1, 1).to(code.dtype)
                h = h + code * mask
        # Two independent rotors; their order is a real parameterization
        # question for H+. Keep their learned axes separate.
        if self.class_rotor_order == "before":
            if self.class_rotor is not None:
                h = self.class_rotor(h, y)
            if not rotor_before and self.time_rotor is not None:
                h = self.time_rotor(h, timesteps)
        else:
            if not rotor_before and self.time_rotor is not None:
                h = self.time_rotor(h, timesteps)
            if self.class_rotor is not None:
                h = self.class_rotor(h, y)
        if self.time_additive is not None:
            h = h + self.time_additive(timesteps)
        for block in self.blocks:
            if hasattr(block, "sa"):
                block.sa.image_start = 0
            h = block(h)
        if final_norm:
            h = self.ln_f(h)
        return h

    def decode_latent(
        self, h: torch.Tensor, apply_norm: bool = True
    ) -> torch.Tensor:
        if apply_norm:
            h = self.ln_f(h)
        return self.unpatchify(self.head(h))

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(x.shape)}")
        if timesteps.ndim != 1 or timesteps.shape[0] != x.shape[0]:
            raise ValueError(
                "timesteps must be [B] and match the images; got "
                f"{tuple(timesteps.shape)} for batch {x.shape[0]}"
            )
        h_img = self.patch_embed(self.patchify(self._add_cond_plane(x, y)))
        if self.pos_embed is not None:
            h_img = h_img + self.pos_embed().unsqueeze(0)

        text_len = 0
        if self.text_embed is not None:
            text = self.text_embed(y, x.shape[0], x.device)
            text_len = text.shape[1]
            h = torch.cat([text, h_img], dim=1)
        else:
            h = h_img

        if self.class_embed is not None and y is not None:
            valid = y >= 0
            if valid.any():
                code = self.class_embed(y.clamp(min=0))
                mask = valid.view(-1, 1, 1, 1).to(code.dtype)
                h = h + code * mask
        # Time is a property of the noisy image, not of clean text tokens.
        if text_len:
            h_img = h[:, text_len:]
        else:
            h_img = h
        if self.class_rotor_order == "before":
            if self.class_rotor is not None:
                h_img = self.class_rotor(h_img, y)
            if self.time_rotor is not None:
                h_img = self.time_rotor(h_img, timesteps)
        else:
            if self.time_rotor is not None:
                h_img = self.time_rotor(h_img, timesteps)
            if self.class_rotor is not None:
                h_img = self.class_rotor(h_img, y)
        if self.time_additive is not None:
            h_img = h_img + self.time_additive(timesteps)
        if text_len:
            h = torch.cat([h[:, :text_len], h_img], dim=1)
        else:
            h = h_img

        for block in self.blocks:
            # The block owns the attention module; tell it where the image
            # tokens start so image-only position rotors never touch text.
            if hasattr(block, "sa"):
                block.sa.image_start = text_len
            h = block(h)
        if text_len:
            h = h[:, text_len:]
        h = self.ln_f(h)
        return self.unpatchify(self.head(h))

    def get_num_params(self) -> int:
        total = 0
        for param in self.parameters():
            if param.requires_grad:
                total += param.numel() * (2 if param.is_complex() else 1)
        return total

    def save_checkpoint(
        self, filepath: str, state_dict: dict[str, torch.Tensor] | None = None
    ) -> None:
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        checkpoint = {
            "format_version": 1,
            "arch": self.arch,
            "config": asdict(self.config),
            "model_state_dict": self.state_dict() if state_dict is None else state_dict,
        }
        torch.save(checkpoint, filepath)

    @classmethod
    def load_from_checkpoint(
        cls, filepath: str, device: str | torch.device = "cpu"
    ) -> "ImageTransformerBase":
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"checkpoint not found: {filepath}")
        checkpoint = torch.load(
            filepath, map_location=device, weights_only=False
        )
        config = ImageModelConfig(**checkpoint["config"])
        model = cls(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        return model
