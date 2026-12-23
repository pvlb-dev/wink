# 2026-12-23 — SGraDeMom, HyperRMSNorm, rotor loss, 10k

WINK/link switched from AdamW to tardits `SGraDeMom` (SGD+momentum, no weight
decay). LR sweep on H2 MSE+HyperRMS, 2k:

| LR | val x0 @2k |
|---:|---:|
| 0.003 | 0.1776 |
| **0.01** | **0.1319** |
| 0.03 | 0.1497 |
| 0.1 | 0.1757 |

Rotor-loss run at LR 0.01, HyperRMSNorm, complex noise, H2/C, 10k:

| arm | val x0 | samples |
|---|---:|---|
| H2 | 0.1733 | noisy/grid, no digits |
| C | 0.1737 | noisy/grid, no digits |

![H2 SGraDeMom rotor](../assets/mnist/mnist_h2_sgrademom_rotor_10k.png)
![C SGraDeMom rotor](../assets/mnist/mnist_c_sgrademom_rotor_10k.png)

The optimizer/LR change is not converged in this rotor run; values are far worse
than the AdamW HyperRMS+MSE baseline. This is not a valid verdict on rotor loss
alone. The next control must be HyperRMS+MSE with the same SGraDeMom/LR setup.
