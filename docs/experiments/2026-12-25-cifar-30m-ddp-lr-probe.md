# 2026-12-25 — CIFAR 30M L2 DDP SGraDeMom LR probe

One 30M L2 model via `torchrun`, two T4s, effective batch 128. Probe budget 2k.

## lr=0.004

- 2k steps completed: **69.7 min**
- val x0 @2k: **0.1283**
- samples at 2k: early noise/grid-like textures

![lr0004 2k](../assets/cifar10/cifar_rat_30m_ddp_lr0004_2k.png)

## lr=0.01

The second arm did not progress past its start: the kernel was canceled while it
was at step 0. No lr=0.01 result.

The probe kernel is `CANCEL_ACKNOWLEDGED`. No 26k run was started.
