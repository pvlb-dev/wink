"""`wtrain` — train a WINK diffusion denoiser from a YAML config."""

from __future__ import annotations

import os
import random
from argparse import ArgumentParser

import numpy as np
import torch
import torch.distributed as dist
import yaml

from tardits.modules import get_device
from wink.models import ImageModelConfig, available_archs, build_model, resolve_arch
from wink.modules import (
    ConsoleLogger,
    DataConfig,
    DiffusionConfig,
    GaussianDiffusion,
    MLFlowConfig,
    MLFlowLogger,
    Trainer,
    TrainerConfig,
    load_dataset,
)


def _build_loggers(mlflow_config: MLFlowConfig):
    loggers = [ConsoleLogger()]
    if mlflow_config.experiment:
        loggers.append(MLFlowLogger(mlflow_config))
    return loggers


def main() -> None:
    parser = ArgumentParser(description="Train a WINK complex-valued image diffusion model")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="examples/configs/mnist_rat.yaml",
        help="Path to the YAML config",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Load model weights from a WINK checkpoint before training",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from a WINK checkpoint (model, EMA, optimizer, step)",
    )
    parser.add_argument(
        "--arch",
        "-a",
        type=str,
        default=None,
        help=f"Override the model family ({' | '.join(available_archs())})",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ.get("RANK", local_rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        device = get_device(cfg.get("device", "auto"))

    seed = cfg.get("seed", None)
    if seed is not None:
        seed = int(seed) + rank * 1000
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    model_cfg = dict(cfg["model"])
    config_arch = model_cfg.pop("arch", None)
    arch = resolve_arch(args.arch or config_arch, model_cfg.get("level", 1))
    model_conf = ImageModelConfig(**model_cfg)

    diffusion_conf = DiffusionConfig(**cfg.get("diffusion", {}))
    trainer_conf = TrainerConfig(**cfg.get("trainer", {}))
    mlflow_conf = MLFlowConfig(**cfg.get("mlflow", {}))
    data_conf = DataConfig(**cfg.get("data", {}))

    train_dataset = load_dataset(data_conf, train=True)
    val_dataset = load_dataset(data_conf, train=False)

    raw_model = build_model(arch, model_conf).to(device)
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(
            resume.get("raw_model_state_dict", resume["model_state_dict"])
        )
        if rank == 0:
            print(f"resuming from {args.resume} (step {resume.get('step', '?')})")
    if args.init_checkpoint:
        init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(init["model_state_dict"])
        if rank == 0:
            print(f"initialized from {args.init_checkpoint} (step {init.get('step', '?')})")
    diffusion = GaussianDiffusion(diffusion_conf).to(device)
    model = raw_model
    if distributed and diffusion_conf.space == "latent":
        # Latent loss calls encode_image/forward_latent/decode_latent, which are
        # not reachable through DDP.forward. Run the raw module and all-reduce
        # gradients manually in Trainer._train_step instead.
        if rank == 0:
            print("DDP: latent path uses manual gradient all-reduce")
    elif distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model, device_ids=[local_rank], output_device=local_rank
        )

    if rank == 0:
        print(
            f"{type(raw_model).__name__} | level {model_conf.level} | "
            f"{model_conf.n_layer} layers | {raw_model.get_num_params()} params | "
            f"device {device} | world_size {world_size}"
        )
        print(
            f"data: {len(train_dataset)} train / {len(val_dataset)} val | "
            f"{model_conf.num_patches} patch tokens"
        )

    loggers = _build_loggers(mlflow_conf)
    trainer = Trainer(
        config=trainer_conf,
        model=model,
        diffusion=diffusion,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        loggers=loggers,
        raw_model=raw_model,
        rank=rank,
    )
    if resume is not None:
        trainer.step = int(resume.get("step", trainer.step))
        if "optimizer_state_dict" in resume:
            trainer.optimizer.load_state_dict(resume["optimizer_state_dict"])
        if trainer.ema_model is not None and "ema_model_state_dict" in resume:
            trainer.ema_model.load_state_dict(resume["ema_model_state_dict"])
        if rank == 0:
            print(f"resumed optimizer/EMA at step {trainer.step}")
    trainer.run()

    if distributed:
        dist.barrier()
        dist.destroy_process_group()

    if rank == 0 and trainer_conf.checkpoint_dir:
        print(f"checkpoints in {os.path.abspath(trainer_conf.checkpoint_dir)}")


if __name__ == "__main__":
    main()
