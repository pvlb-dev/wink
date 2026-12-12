# 2026-12-12 — MNIST 16×16 latent, CPU

Smallest regular-fit test of the latent path: MNIST resized to 16×16, patch 4
→ 16 tokens, RAT 4L × 64, 5k steps, batch 64, CPU.

## Result

- val x0-MSE **0.0460**
- latent sampler produces recognizable digits after 5k steps
- runtime **13.5 min on CPU**

![MNIST latent 16 5k](../assets/mnist_latent16_5k.png)

This is a regular fit, not overfit: 60k MNIST images, class-conditional,
latent x0 diffusion with the same `PatchEmbed → latent → PatchHead` path.

## Why it matters

The latent implementation can fit a real dataset on CPU. The CIFAR-16 failure is
therefore not a broken encoder/decoder or a broken sampler path; it is specific
to the harder 3-channel CIFAR distribution / capacity / objective.

LR here was 1e-3 and worked. LR is not the first suspect.

Config: [mnist_rat_latent_w64_16_rowrope_5k.yaml](../experiments/configs/mnist_rat_latent_w64_16_rowrope_5k.yaml)
