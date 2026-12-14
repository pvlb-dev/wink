# 2026-12-15 — latent noise was real-valued: the mean collapse

Gemini found the missing piece and the code confirms it.

## The bug

Latent targets `h0 = PatchEmbed(x0)` are `complex64`. But the latent noise was
created as `float32` in two places:

- `Trainer._train_step` and `Trainer.estimate_loss` (`src/wink/modules/trainer.py`)
- `LatentGaussianDiffusion.sample` (`src/wink/modules/latent_diffusion.py`)

So `q_sample(h0, t, noise)` produced:

```text
h_t.real = s1 * h0.real + s2 * noise
h_t.imag = s1 * h0.imag          # no noise at all
```

During training the imaginary channel was never noised; the denoiser could read
it directly. At sampling, the starting latent had `imag = 0`, so the same model
had no signal there and produced the dataset mean. This explains both the falling
val x0 and the mean samples.

## Proof

The **old H2 MSE 10k checkpoint**, trained with the float-noise bug, sampled with
the corrected complex sampler noise immediately produces recognizable digits:

![H2 10k old checkpoint, complex sampler noise](../assets/mnist/mnist_h2_mse_10k_complexnoise_fix.png)

The old float-noise sample for the same checkpoint was mean-like (see the
C-vs-H 10k report).

## Fix

`torch.randn(..., dtype=torch.complex64)` for latent training and sampling noise.
For complex64, real and imaginary each have variance 0.5, so E|z|^2 = 1.

All previous latent experiments are confounded by this bug and must be re-run.
The old checkpoints are still useful for testing the sampler fix, but new
training should use the corrected noise.

## Remaining Gemini notes

- `h0.std` / inter-sample variance should be logged to detect joint encoder
  collapse.
- `_cd_rotor_loss` vs `_unit_rms` remains worth checking after the retrain.
