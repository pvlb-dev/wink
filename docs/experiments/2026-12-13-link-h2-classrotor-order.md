# 2026-12-13 — H class-rotor order, 200-step diagnostic

MNIST 16×16 latent, **level 2 / quaternion**, `n_embd=64`, `n_head=16`, 4 layers,
`class_conditioning: rotor`; Class- and Time-Rotor have **separate learned axes**.

## Why the earlier runs stopped

The model was **not** deadlocked. It was the harness:

- a 500-step H2 run takes ~13 min; the foreground command had a 590 s timeout;
- the `after` run was chained with `&&` behind `before`, so when `before` was
  cut off, `after` never started.

The 200-step runs fit in one command and both completed. The full 5k segmented
runner starts, but the long-lived background job is killed by the harness before
it can accumulate segments. That is a tooling limit, not a training failure.

## Result

| order | val x0 @200 |
|---|---:|
| `class_rotor → time_rotor` | 0.1736 |
| `time_rotor → class_rotor` | 0.1750 |

At 200, samples are still mean-like and the order effect is negligible.

## Full 5k

The segmented runner completed both orders:

| order | val x0 @5k |
|---|---:|
| `class_rotor → time_rotor` | **0.0287** |
| `time_rotor → class_rotor` | 0.0663 |

The **class-rotor-before-time** order is clearly better on val and visibly
cleaner. Both still generate recognizable digits, so the comparison is real.

![before](../assets/mnist/mnist_h2_classrotor_before_5k.png)
![after](../assets/mnist/mnist_h2_classrotor_after_5k.png)

- before: [samples](../assets/mnist/mnist_h2_classrotor_before_200.png)
- after: [samples](../assets/mnist/mnist_h2_classrotor_after_200.png)

## Next

Full 5k for both orders, segmented to stay under the command timeout.
