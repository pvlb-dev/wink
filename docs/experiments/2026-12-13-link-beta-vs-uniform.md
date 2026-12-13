# 2026-12-13 — Beta timestep sampling vs uniform, H2 latent 10k

One Kaggle notebook, both T4s: uniform on cuda:0, Beta(1, 2.2) on cuda:1.
Both level 2, w64/h16, class-rotor before time rotor, `cd_rotor_loss`, 10k.
`latent_loss` and `data_loss` are now logged separately.

## Result

| sampling | val x0 | val latent | val data | wall |
|---|---:|---:|---:|---:|
| uniform | 0.0108 | 0.0014 | 0.0108 | 23.8 min |
| Beta(1, 2.2) | **0.0088** | 0.0015 | **0.0088** | 23.2 min |

Beta improves the data term and total val, but **not** the samples.

## Samples

Uniform:

![uniform](../assets/mnist/mnist_h2_rotor_uniform_10k.png)

Beta:

![beta](../assets/mnist/mnist_h2_rotor_beta_10k.png)

## Reading

Beta makes the model see more low-t / data-like examples. The data loss drops, but
the sampler output becomes **more mean/noisy**, not more digit-like. Uniform still
has vaguely digit-shaped blobs; Beta collapses harder.

This is another confirmation that the x0/data loss is not tracking sample quality
for the latent path. Beta timestep sampling alone does not fix the mean collapse.

Both runs completed `rc=0`; no FID.
