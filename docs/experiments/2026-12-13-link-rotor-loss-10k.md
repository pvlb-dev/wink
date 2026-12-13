# 2026-12-13 — rotor latent loss, H and C, 10k

One Kaggle notebook, both T4s: H2 on cuda:0, C on cuda:1, `cd_rotor_loss` for
latent x0. Both processes exited 0; wall time 22.8 min.

## Result

| arm | level | params | latent loss | val x0 @10k | previous MSE val |
|---|---:|---:|---|---:|---:|
| H2 | 2 | 480,774 | cd_rotor_loss | **0.0108** | 0.0168 |
| C | 1 | 490,730 | cd_rotor_loss | **0.0229** | 0.0366 |

The rotor loss improves val x0-MSE for both arms.

## Samples

H2 rotor:

![H2 rotor](../assets/mnist/mnist_h2_rotor_10k.png)

C rotor:

![C rotor](../assets/mnist/mnist_c_rotor_10k.png)

## Honest reading

- val x0 improves with the rotor loss
- **sample quality gets worse**, not better: H2 becomes mean-like/noisy, C loses
  the cleaner digits of the MSE run
- this is another confirmation that val x0-MSE is not a quality metric for the
  latent path
- `cd_rotor_loss` alone does not fix the mean collapse

The notebook's `pip install` emitted a dependency error, but training continued;
both runs completed and saved checkpoints.
