# 2026-12-15 — complex noise fixed, MSE latent loss works

Follow-up to the complex-noise dtype bug. Both runs now use complex64 noise in
training and sampling; latent loss is **MSE**, not `cd_rotor_loss`.

## Result

| arm | level | params | val x0 @10k | val latent | val data |
|---|---:|---:|---:|---:|---:|
| H2 | 2 | 480,774 | 0.0127 | 0.0093 | 0.0127 |
| C | 1 | 490,730 | 0.0278 | 0.0104 | 0.0278 |

C produces fairly readable digit shapes. H is still visibly blurry and mean-like — not a clean success. The earlier "both clear" reading was too optimistic.

H2:

![H2 MSE fixed noise](../assets/mnist/mnist_h2_mse_fixednoise_10k.png)

C:

![C MSE fixed noise](../assets/mnist/mnist_c_mse_fixednoise_10k.png)

## Comparison

With the same complex-noise fix, `cd_rotor_loss` runs still collapsed to mean-like
samples (H2 val 0.0138, C val 0.0253). Switching only the latent loss to MSE improves the samples, but H remains blurry and mean-like. So the **rotor loss is the remaining mean-collapse trigger**
in this unit-RMS latent setup — consistent with Gemini's note about
`cd_rotor_loss` vs per-element norm.

The earlier H2 MSE checkpoint trained with the float-noise bug also sampled
digits once the sampler noise was fixed. Both lines of evidence agree.

All pre-fix latent experiments are invalid due to the noise bug. The proper
baseline from here is complex noise + MSE.

Both runs `rc=0`, 22.5 min wall, no FID.
