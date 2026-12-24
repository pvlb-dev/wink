# 2026-12-24 — SGraDeMom MSE control, H2/C 10k

Same optimizer/LR (SGraDeMom, LR 0.01), HyperRMSNorm, complex noise, H2/C.
Only the latent loss differs from the rotor run.

| arm | val x0 @10k | samples |
|---|---:|---|
| H2 | 0.0368 | noisy/grid, weak digit structure |
| C | 0.0607 | fuzzier but more digit-like |

H2:

![H2](../assets/mnist/mnist_h2_sgrademom_mse_10k.png)

C:

![C](../assets/mnist/mnist_c_sgrademom_mse_10k.png)

## Reading

- SGraDeMom control is much better than the rotor run (0.0368/0.0607 vs
  0.1733/0.1737) under the same optimizer/LR.
- H still has the lower pixel x0 but visibly worse samples than C. The H-specific
  quality gap persists.
- No class-rotor ablation yet. Current H2 is quaternion, C is complex; both use
  class_rotor_order=before.
