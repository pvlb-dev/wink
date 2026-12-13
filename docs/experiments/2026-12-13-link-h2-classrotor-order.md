# 2026-12-13 — H class-rotor order, 200-step diagnostic

MNIST 16×16 latent, **level 2 / quaternion**, `n_embd=64`, `n_head=16`, 4 layers,
`class_conditioning: rotor`; Class- and Time-Rotor have **separate learned axes**.

## Why this run exists

- 500-step foreground attempts hit the 590 s command timeout (not a model hang).
- The `after` run was never started because it was chained after `before` with `&&`.
- A 200-step run is short enough to finish in one command.

## Result

| order | val x0 @200 |
|---|---:|
| `class_rotor → time_rotor` | 0.1736 |
| `time_rotor → class_rotor` | 0.1750 |

Samples at 200 are still mean-like; no meaningful order effect is visible yet.
This is a **200-step diagnostic**, not a 5k conclusion.

- before: [samples](../assets/mnist/mnist_h2_classrotor_before_200.png)
- after: [samples](../assets/mnist/mnist_h2_classrotor_after_200.png)

## Next

Full 5k for both orders, segmented to stay under the command timeout.
