# 2026-12-23 — H2 MSE: global unit-RMS vs HyperRMSNorm, 10k

One Kaggle notebook, both T4s, H2, complex-noise MSE latent loss, 10k.
Only the latent normalization differs.

| norm | params | val x0 | val latent | val data |
|---|---:|---:|---:|---:|
| global `latent_unit_rms` | 480,774 | 0.0127 | 0.0093 | 0.0127 |
| per-token `HyperRMSNorm` | 480,838 | 0.0122 | 0.0105 | 0.0122 |

## Samples

Global unit-RMS:

![unit RMS](../assets/mnist/mnist_h2_unitrms_mse_10k.png)

HyperRMSNorm:

![hyper RMS](../assets/mnist/mnist_h2_hyperrms_mse_10k.png)

## Reading

HyperRMSNorm gives slightly better pixel x0, slightly worse latent MSE, and
**visibly sharper digit-like samples**. The global unit-RMS run is blurrier.
Both still produce digit-shaped output, but HyperRMS is the better visual result.

This is consistent with the activation/outlier argument: a global scalar over all
tokens is dominated by sparse interference hotspots and compresses the rest.
`HyperRMSNorm` normalizes per token and keeps the remaining tokens' scale.

No rotor loss in this ablation. Rotor-loss + HyperRMSNorm remains the next clean
test. No FID.
