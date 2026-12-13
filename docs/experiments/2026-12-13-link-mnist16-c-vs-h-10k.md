# 2026-12-13 — MNIST-16 latent: C vs H, 10k

Parameter-matched C (level 1) and H (level 2) runs, both class-rotor with
`class_rotor_order: before`, row-GyRoPE, latent x0.

| arm | level | n_embd | n_head | params | val x0 @10k |
|---|---:|---:|---:|---:|---:|
| C | 1 | 92 | 23 | 490,730 | 0.0366 |
| H | 2 | 64 | 16 | 480,774 | **0.0168** |

- batch 64, 10k steps, lr 1e-3, EMA 0.999, CPU
- segmented 500 steps, 4 threads

## Samples

C (level 1):

![C 10k](../assets/mnist/mnist_c_10k.png)

H (level 2):

![H 10k](../assets/mnist/mnist_h2_before_10k.png)

## Reading

- H has the **lower val x0-MSE** (0.0168 vs 0.0366)
- C has the **visually cleaner digits** at 10k
- This is the same pattern as the CIFAR latent runs: val x0-MSE is not tracking
  sample quality in this path.
- Both are latent 16×16, so this is not yet the pixel 28×28 JS-toy replication.

## Caveat

The JS toy is pixel 28×28 with **channel class planes**. This run is latent 16×16
with a **class rotor**; the class conditioning paths are not identical.
