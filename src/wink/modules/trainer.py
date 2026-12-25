"""Diffusion trainer: deterministic batches, step checkpoints, sample grids."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from tardits.modules.optim import SGraDeMom

from wink.modules.diffusion import GaussianDiffusion
from wink.modules.logging import ConsoleLogger, save_image_grid

EPS = 1e-8


@dataclass
class TrainerConfig:
    batch_size: int = 64
    max_iters: int = 3000
    # Resume the step counter from a preloaded checkpoint's step. Optimizer
    # state is not stored in WINK checkpoints; weights/EMA are.
    initial_step: int = 0
    seed: int = 1337
    eval_interval: int = 250
    eval_iters: int = 20
    learning_rate: float = 2e-4
    # Kept for old YAMLs; SGraDeMom does not use weight decay.
    weight_decay: float = 0.0
    momentum: float = 0.9
    gamma_max: float = 1.0
    checkpoint_dir: str = ""
    save_interval: int = 500
    sample_interval: int = 500
    sample_count: int = 16
    torch_threads: int = 8
    # EMA of the weights is cheap and usually improves diffusion samples. 0
    # disables it; 0.999 is the default for the extended MNIST runs.
    ema_decay: float = 0.0
    # Replace a fraction of training class labels with a null label so the
    # model learns an unconditional branch for classifier-free guidance.
    class_dropout: float = 0.0
    # "constant" preserves the short-run recipe; "cosine" decays from
    # learning_rate to min_lr over max_iters for the longer runs.
    lr_schedule: str = "constant"
    min_lr: float = 0.0
    # DagoBERT-style timestep sampling. "beta" favours low t, so the model
    # sees less noise / more data structure per step.
    timestep_sampling: str = "uniform"  # uniform | beta
    timestep_beta_a: float = 1.0
    timestep_beta_b: float = 2.2

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {self.max_iters}")
        if not 0 <= self.initial_step < self.max_iters:
            raise ValueError(
                f"initial_step must be in [0, max_iters), got {self.initial_step}"
            )
        if self.eval_interval < 1:
            raise ValueError(
                f"eval_interval must be >= 1, got {self.eval_interval}"
            )
        if self.eval_iters < 1:
            raise ValueError(f"eval_iters must be >= 1, got {self.eval_iters}")
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if self.weight_decay < 0:
            raise ValueError(
                f"weight_decay must be non-negative, got {self.weight_decay}"
            )
        if self.momentum < 0:
            raise ValueError(f"momentum must be >= 0, got {self.momentum}")
        if self.sample_count < 1:
            raise ValueError(
                f"sample_count must be >= 1, got {self.sample_count}"
            )
        if self.torch_threads < 1:
            raise ValueError(
                f"torch_threads must be >= 1, got {self.torch_threads}"
            )
        if not 0.0 <= self.class_dropout < 1.0:
            raise ValueError(
                f"class_dropout must be in [0, 1), got {self.class_dropout}"
            )
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(
                f"ema_decay must be in [0, 1), got {self.ema_decay}"
            )
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError(
                f"unknown lr_schedule {self.lr_schedule!r}; "
                "expected 'constant' or 'cosine'"
            )
        if not 0.0 <= self.min_lr <= self.learning_rate:
            raise ValueError(
                f"min_lr must be in [0, learning_rate], got {self.min_lr}"
            )
        if self.timestep_sampling not in {"uniform", "beta"}:
            raise ValueError(
                f"unknown timestep_sampling {self.timestep_sampling!r}; "
                "expected 'uniform' or 'beta'"
            )
        if self.timestep_beta_a <= 0 or self.timestep_beta_b <= 0:
            raise ValueError("timestep_beta_a/b must be positive")


class Trainer:
    def __init__(
        self,
        config: TrainerConfig,
        model: nn.Module,
        diffusion: GaussianDiffusion,
        train_dataset,
        val_dataset,
        loggers=None,
        raw_model: nn.Module | None = None,
        rank: int = 0,
    ):
        self.config = config
        self.model = model
        self.raw_model = raw_model if raw_model is not None else getattr(model, "module", model)
        self.rank = int(rank)
        self.diffusion = diffusion
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = next(self.raw_model.parameters()).device
        self.optimizer = SGraDeMom(
            self.raw_model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
        )
        self.step = int(config.initial_step)
        self.loggers = list(loggers) if (loggers is not None and self.rank == 0) else []

        self.ema_model = None
        if config.ema_decay > 0:
            self.ema_model = copy.deepcopy(self.raw_model)
            for param in self.ema_model.parameters():
                param.requires_grad_(False)
            self.ema_model.eval()

        # Data-order and noise RNGs are separate and arch-independent, so two
        # archs with the same seed see the same images and the same noise.
        # Each DDP rank draws its own batches; gradient all-reduce makes the
        # effective batch world_size * batch_size.
        offset = self.rank * 1000
        self._train_gen = torch.Generator().manual_seed(int(config.seed) + offset)
        self._val_gen = torch.Generator().manual_seed(int(config.seed) + 1 + offset)
        self._noise_gen = torch.Generator(device=self.device).manual_seed(
            int(config.seed) + 2 + offset
        )

    def _collate(self, dataset, indices: torch.Tensor, train: bool = False):
        if hasattr(dataset, "images"):
            x0 = dataset.images[indices]
            labels = dataset.labels[indices]
        else:
            batch = [dataset[int(i)] for i in indices]
            x0 = torch.stack([item[0] for item in batch])
            labels = torch.stack([item[1] for item in batch])
        if self.raw_model.config.text_vocab_size > 0:
            # Text-prefix mode. If a prompt table is present, numeric dataset
            # labels index it directly; otherwise labels map to ids 1..N.
            if self.raw_model.config.text_prompts:
                table = torch.tensor(
                    self.raw_model.config.text_prompts, dtype=torch.long
                )
                y = table[labels]
            else:
                y = labels + 1
            null_id = 0
        elif self.raw_model.config.num_classes > 0:
            y = labels
            null_id = -1
        else:
            y = None
            null_id = -1
        if y is not None and train and self.config.class_dropout > 0:
            drop = torch.rand(y.shape, generator=self._train_gen) < self.config.class_dropout
            y = y.clone()
            y[drop] = null_id
        return x0.to(self.device), (y.to(self.device) if y is not None else None)

    def get_batch(self, split: str):
        dataset = self.train_dataset if split == "train" else self.val_dataset
        generator = self._train_gen if split == "train" else self._val_gen
        indices = torch.randint(
            len(dataset), (self.config.batch_size,), generator=generator
        )
        return self._collate(dataset, indices, train=split == "train")

    def _set_lr(self) -> float:
        if self.config.lr_schedule == "cosine":
            import math

            progress = min(1.0, self.step / max(1, self.config.max_iters))
            lr = self.config.min_lr + 0.5 * (
                self.config.learning_rate - self.config.min_lr
            ) * (1.0 + math.cos(math.pi * progress))
        else:
            lr = self.config.learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _sample_t(self, batch: int) -> torch.Tensor:
        if self.config.timestep_sampling == "beta":
            dist = torch.distributions.Beta(
                float(self.config.timestep_beta_a),
                float(self.config.timestep_beta_b),
            )
            u = dist.sample((batch,)).to(self.device)
            return (u * (self.diffusion.timesteps - 1)).long().clamp(
                0, self.diffusion.timesteps - 1
            )
        return torch.randint(
            0,
            self.diffusion.timesteps,
            (batch,),
            generator=self._noise_gen,
            device=self.device,
        )

    def _sample_noise(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._noise_gen, device=self.device)

    def _project_gamma(self) -> None:
        """Keep every RAT ``|gamma|`` on the decay ball after an optimizer step."""
        cap = float(self.config.gamma_max)
        if cap <= 0.0:
            return
        with torch.no_grad():
            for module in self.model.modules():
                gamma = getattr(module, "gamma", None)
                if not isinstance(gamma, torch.nn.Parameter):
                    continue
                norm = torch.linalg.vector_norm(gamma, dim=-1, keepdim=True)
                scale = torch.where(
                    norm > cap,
                    cap / (norm + EPS),
                    torch.ones_like(norm),
                )
                gamma.mul_(scale)

    def _train_step(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x0, y = self.get_batch("train")
        t = self._sample_t(x0.shape[0])
        if getattr(self.diffusion.config, "space", "pixel") == "latent":
            noise = torch.randn(
                (
                    x0.shape[0],
                    self.raw_model.num_patches,
                    self.raw_model.config.n_embd,
                    self.raw_model.hyper_dim,
                ),
                generator=self._noise_gen,
                device=self.device,
                dtype=torch.complex64,
            )
        else:
            noise = self._sample_noise(tuple(x0.shape))
        loss, metrics = self.diffusion.loss(self.model, x0, t, y, noise)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if (
            dist.is_available()
            and dist.is_initialized()
            and not isinstance(
                self.model, torch.nn.parallel.DistributedDataParallel
            )
        ):
            # Latent DDP path: synchronize all raw-model gradients manually.
            world = dist.get_world_size()
            for param in self.raw_model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(world)
        self.optimizer.step()
        self._project_gamma()
        self._update_ema()
        return loss.detach(), metrics

    def _update_ema(self) -> None:
        if self.ema_model is None:
            return
        # Warm up the decay: a fixed 0.999 would keep the random initialisation
        # in the average for the first few thousand steps and sample as black
        # images. This is the standard (1 + step) / (10 + step) ramp.
        decay = min(
            float(self.config.ema_decay),
            (1.0 + self.step) / (10.0 + self.step),
        )
        with torch.no_grad():
            for ema_param, param in zip(
                self.ema_model.parameters(), self.raw_model.parameters()
            ):
                ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        self.model.eval()
        out: dict[str, float] = {}
        for split_idx, split in enumerate(("train", "val")):
            dataset = self.train_dataset if split == "train" else self.val_dataset
            base = int(self.config.seed) + 1_000_003 + self.step * 10_007 + split_idx
            data_gen = torch.Generator().manual_seed(base)
            noise_gen = torch.Generator(device=self.device).manual_seed(base)
            losses = []
            x0_losses = []
            latent_losses = []
            data_losses = []
            for _ in range(self.config.eval_iters):
                indices = torch.randint(
                    len(dataset), (self.config.batch_size,), generator=data_gen
                )
                x0, y = self._collate(dataset, indices)
                t = torch.randint(
                    0,
                    self.diffusion.timesteps,
                    (x0.shape[0],),
                    generator=noise_gen,
                    device=self.device,
                )
                if getattr(self.diffusion.config, "space", "pixel") == "latent":
                    noise = torch.randn(
                        (
                            x0.shape[0],
                            self.raw_model.num_patches,
                            self.raw_model.config.n_embd,
                            self.raw_model.hyper_dim,
                        ),
                        generator=noise_gen,
                        device=self.device,
                        dtype=torch.complex64,
                    )
                else:
                    noise = torch.randn(
                        x0.shape, generator=noise_gen, device=self.device
                    )
                loss, metrics = self.diffusion.loss(self.model, x0, t, y, noise)
                losses.append(loss.item())
                x0_losses.append(metrics["x0_mse"].item())
                if "latent_loss" in metrics:
                    latent_losses.append(metrics["latent_loss"].item())
                if "data_loss" in metrics:
                    data_losses.append(metrics["data_loss"].item())
            out[f"{split}_loss"] = float(torch.tensor(losses).mean())
            out[f"{split}_x0_mse"] = float(torch.tensor(x0_losses).mean())
            if latent_losses:
                out[f"{split}_latent_loss"] = float(torch.tensor(latent_losses).mean())
            if data_losses:
                out[f"{split}_data_loss"] = float(torch.tensor(data_losses).mean())
        self.model.train()
        return out

    @torch.no_grad()
    def _sample_grid(self, step: int) -> str | None:
        config = self.raw_model.config
        count = int(self.config.sample_count)
        y = None
        if config.num_classes > 0:
            y = (
                torch.arange(count, device=self.device) % config.num_classes
            ).long()
        elif config.text_vocab_size > 1:
            # Token 0 is null; cycle the learned prompts for the grid.
            ids = torch.arange(count, device=self.device) % (
                len(config.text_prompts) if config.text_prompts
                else config.text_vocab_size - 1
            )
            if config.text_prompts:
                table = torch.tensor(config.text_prompts, dtype=torch.long)
                y = table[ids]
            else:
                y = (ids + 1).long()
        if self.rank != 0:
            return None
        sample_model = self.ema_model if self.ema_model is not None else self.raw_model
        sample_model.eval()
        images = self.diffusion.sample(
            sample_model,
            (count, config.in_channels, config.image_size, config.image_size),
            y=y,
            steps=self.diffusion.config.sampler_steps,
            seed=int(self.config.seed),
            device=self.device,
        )
        self.model.train()
        if not self.config.checkpoint_dir:
            return None
        path = os.path.join(
            self.config.checkpoint_dir, f"samples_step_{step:06d}.png"
        )
        save_image_grid(images, path)
        return path

    def save_checkpoint(self, step: int, name: str | None = None) -> str:
        if not self.config.checkpoint_dir:
            return ""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        filename = name or f"step_{step:06d}.pt"
        path = os.path.join(self.config.checkpoint_dir, filename)
        state = self.ema_model.state_dict() if self.ema_model is not None else None
        if self.rank != 0:
            return ""
        self.raw_model.save_checkpoint(path, state_dict=state)
        # Resume payload: the sampling weights remain in model_state_dict (EMA);
        # raw weights, optimizer momentum, EMA and step are extra.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        payload["raw_model_state_dict"] = self.raw_model.state_dict()
        payload["optimizer_state_dict"] = self.optimizer.state_dict()
        payload["step"] = int(self.step)
        if self.ema_model is not None:
            payload["ema_model_state_dict"] = self.ema_model.state_dict()
        torch.save(payload, path)
        return path

    def run(self) -> None:
        torch.set_num_threads(int(self.config.torch_threads))
        self.model.train()
        for logger in self.loggers:
            logger.on_train_start(self)

        while self.step < self.config.max_iters:
            self._set_lr()
            if self.step % self.config.eval_interval == 0:
                losses = self.estimate_loss()
                for logger in self.loggers:
                    logger.on_eval(self, losses)

            if (
                self.config.checkpoint_dir
                and self.config.save_interval > 0
                and self.step > 0
                and self.step % self.config.save_interval == 0
            ):
                path = self.save_checkpoint(self.step)
                for logger in self.loggers:
                    logger.on_checkpoint(self, path)

            if (
                self.config.sample_interval > 0
                and self.step > 0
                and self.step % self.config.sample_interval == 0
            ):
                path = self._sample_grid(self.step)
                if path:
                    for logger in self.loggers:
                        logger.on_sample(self, path)

            loss, _ = self._train_step()
            for logger in self.loggers:
                logger.on_step(self, loss)
            self.step += 1

        losses = self.estimate_loss()
        for logger in self.loggers:
            logger.on_eval(self, losses)

        if self.config.checkpoint_dir:
            path = self.save_checkpoint(self.step, name="final.pt")
            for logger in self.loggers:
                logger.on_checkpoint(self, path)

        sample_path = self._sample_grid(self.step)
        if sample_path:
            for logger in self.loggers:
                logger.on_sample(self, sample_path)

        for logger in self.loggers:
            logger.on_train_end(self, losses)
