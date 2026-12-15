# 2026-12-15 — fixed complex noise + rotor loss, H2/C

One Kaggle notebook, both T4s, complex64 noise in training and sampler,
`latent_loss_type: rotor`, class-rotor before time rotor, 10k.

| arm | val x0 | val latent | samples |
|---|---:|---:|---|
| H2 | 0.0138 | 0.0017 | mean-like, blurry |
| C | 0.0253 | 0.0030 | mean-like/noisy |

![H2 rotor fixed noise](../assets/mnist/mnist_h2_rotor_fixednoise_10k.png)

![C rotor fixed noise](../assets/mnist/mnist_c_rotor_fixednoise_10k.png)

Neither is a clean digit sample. H is especially mean-like at lower val x0.
This is the direct rotor-loss counterpart to the MSE fixed-noise run.
