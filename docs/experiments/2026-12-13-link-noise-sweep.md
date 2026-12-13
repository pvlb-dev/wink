# 2026-12-13 — timestep noise sweep, H2 latent 10k

One Kaggle notebook, two T4s: flipped Beta(2.2, 1) on cuda:0, Beta(4, 1) on
cuda:1. Both H2, 10k, class-rotor before time rotor, `cd_rotor_loss`.

## Result

| sampling | mean t | val x0 | val latent | val data |
|---|---:|---:|---:|---:|
| uniform | 0.50 | 0.0108 | 0.0014 | 0.0108 |
| Beta(1, 2.2) | 0.31 | 0.0088 | 0.0015 | 0.0088 |
| **anti-Beta(2.2, 1)** | 0.69 | 0.0096 | 0.0016 | 0.0096 |
| **Beta(4, 1)** | 0.80 | **0.0065** | 0.0011 | **0.0065** |

More high-t sampling keeps lowering the data/x0 loss.

## Samples

Anti-Beta:

![anti-beta](../assets/mnist/mnist_h2_anti_beta_10k.png)

Beta(4,1):

![more noise](../assets/mnist/mnist_h2_more_noise_10k.png)

## Reading

- Anti-Beta does **not** visibly escape the mean; it adds high-frequency speckle,
  not digit structure.
- Beta(4,1) has the **best val** and the **worst-looking** samples: darker,
  noisier, no digits.
- The lower x0 with more noise is the mean solution being fit at high t, not a
  better generative model.

So the anti-beta hypothesis is not confirmed. Timestep distribution alone moves
the loss, not the sample quality.

Both runs `rc=0`, ~23 min wall, no FID.
