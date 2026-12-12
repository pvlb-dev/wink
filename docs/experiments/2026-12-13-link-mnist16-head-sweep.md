# 2026-12-13 — MNIST-16 latent head sweep (partial)

CPU-only head sweep at fixed `n_embd=64`, 4 layers, 16×16 MNIST, latent x0.
h16 completed 5k; h8/h32 stalled after 2k in the sequential runner, so they are
only comparable at the 2k checkpoint.

| heads | params | status | val x0 |
|---:|---:|---|---:|
| 8 | 243,713 | stopped at 2k | 0.0631 @2k |
| 16 | 241,665 | completed 5k | **0.0460 @5k** |
| 32 | 240,641 | stopped at 2k | 0.0689 @2k |

At 2k all three produce recognizable digits; there is no obvious visual head-count
advantage. More heads do not add parameters (240–244k); they change head size and
the RAT gamma geometry.

![h8/h16/h32 at 2k](../assets/mnist/mnist16_latent_h8_2k.png)

The h8/h32 runs did not complete, so this is **not** a final head-sweep verdict.
