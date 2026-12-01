# 2026-12-01 — Hyper position: sequential row+col GyRoPE

Hyper had no relative decay and no GyRoPE; it inherited the additive learned
row+column table from the shared image base. This replaces that table with two
GyRoPE rotors applied to q/k:

```text
q' = col_rope(row_rope(q))
k' = col_rope(row_rope(k))
```

The same two rotor modules are used for q and k; v is untouched. There is no
addition, no pre-multiplied rotor table, and no factorized input embedding.

## Protocol

CIFAR-10, 32×32×3, 4×4 patches (64 tokens), additive class code, 4 layers,
`n_embd=96`, `n_head=48`, 547k params. 10k steps, batch 64, constant lr 1e-3,
T=200 linear, x0, EMA 0.999, DDIM 50, seed 1337.

| arm | position |
|---|---|
| table | learned complex row table + column table, added |
| **rope2d** | sequential row rotor then column rotor on q/k |
| none | no explicit position |
| rope2d level2 | same 2D rotors, quaternion level 2 |

## Result

| model | params | val x0-MSE | FID |
|---|---:|---:|---:|
| hyper, table | 547k | 0.0325 | 138.05 |
| **hyper, rope2d** | **547k** | **0.0328** | **134.74** |
| hyper, no position | 547k | 0.0445 | 266.99 |
| hyper, rope2d level2 | 1.09M | 0.0333 | 134.62 |

- 2D GyRoPE is **3.31 FID** better than the additive table.
- No position is catastrophic (266.99); unlike RAT, Hyper has no relative decay
  to fall back on.
- Level 2 is a **tie** with level 1 at this size (134.62 vs 134.74); no level-2
  win here.

<p align="center">
<img src="../assets/cifar10/cifar_hyper_w96_4l_table_16.png" alt="hyper learned 2D table" width="32%">
<img src="../assets/cifar10/cifar_hyper_w96_4l_rope2d_16.png" alt="hyper sequential 2D GyRoPE" width="32%">
<img src="../assets/cifar10/cifar_hyper_w96_4l_nopos_16.png" alt="hyper no position" width="32%">
</p>

Left: learned table. Middle: 2D GyRoPE. Right: no position. The no-position
samples are a patch mosaic; the table has more flat cells than 2D GyRoPE.

## RAT comparison at the same budget

RAT with the row-only rotor:

| model | params | val | FID |
|---|---:|---:|---:|
| RAT, row GyRoPE, seed 1 | 547k | 0.0322 | 148.52 |
| RAT, row GyRoPE, seed 2 | 547k | 0.0328 | 144.48 |
| RAT, learned table, seed 1 | 547k | 0.0323 | 149.86 |
| RAT, learned table, seed 2 | 547k | 0.0337 | 154.99 |
| RAT, row GyRoPE level2 | 1.09M | 0.0315 | 138.15 |

**Hyper wins at this parameter/budget point**: 134.74 vs 144.48–148.52 for RAT
level 1, and 134.62 vs 138.15 for level 2. The earlier CIFAR RAT-vs-hyper
comparison was confounded by Hyper having no proper position mechanism.

## Caveats

- Hyper arms are one seed; RAT has two level-1 seeds. FID noise is a few points.
- 10k steps, 0.55M/1.09M params; not the 12.5M scale.
- Level 2 is a tie for Hyper at this size; it may separate at larger width/depth.
- The comparison is now position-appropriate for both architectures, but not
  compute-matched across attention types beyond equal step/batch.

## Artifacts

- FID JSON: [`2026-12-01-hyper-rat-position-fid.json`](2026-12-01-hyper-rat-position-fid.json)
- Kaggle: `pavelburda/wink-hyper-position`
- Samples: `docs/assets/cifar10/cifar_hyper_w96_4l_{table,rope2d,nopos}_16.png`
  and `cifar_hyper_w96_4l_rope2d_l2_16.png`.
