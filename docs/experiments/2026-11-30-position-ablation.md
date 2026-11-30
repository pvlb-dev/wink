# 2026-11-30 — CIFAR-10 position ablation: vertical-row GyRoPE

Small controlled test of the row-only GyRoPE idea: apply the tardits GyRoPE rotor
to q/k using **only the patch row index** as the position. Columns are left to
RAT's bidirectional decay/order. This replaces the learned additive row+column
table.

## Protocol

CIFAR-10, 32×32×3, 4×4 patches (64 tokens), class-conditional additive class
code, RAT level 1, 4 layers, `n_embd=96`, `n_head=48`, 547,585 params.

- 10,000 steps, batch 64, constant lr 1e-3, AdamW
- T=200 linear, x0 prediction, EMA 0.999
- DDIM 50, 10k fake / 10k real FID
- seed 1337, final checkpoint
- Tesla T4, fp32

Three arms, identical except position:

| arm | position |
|---|---|
| learned | learned complex row table + learned column table, added |
| row_rope | GyRoPE on q/k, position = row index only |
| none | no explicit position; RAT decay only |

Configs:

- [`cifar10_rat_w96_4l.yaml`](configs/cifar10_rat_w96_4l.yaml)
- [`cifar10_rat_w96_4l_rowrope.yaml`](configs/cifar10_rat_w96_4l_rowrope.yaml)
- [`cifar10_rat_w96_4l_nopos.yaml`](configs/cifar10_rat_w96_4l_nopos.yaml)

## Result

| position | val x0-MSE | FID |
|---|---:|---:|
| learned row+col | 0.0323 | 149.86 |
| **row GyRoPE** | **0.0322** | **148.52** |
| none | 0.0338 | 174.49 |

- Explicit position matters: removing it costs **+24.6 FID**.
- Row GyRoPE is **1.34 FID better** (−0.9%) than the learned table, with a
  marginally better val.
- The improvement is small and one seed. It is evidence that vertical rotary is
  viable, not proof that it is the final answer.
- Train wall: 9.9 min learned, 11.3 min row GyRoPE, 9.8 min none. FID is cheap
  here because the model is small.

<p align="center">
<img src="../assets/cifar10/cifar_rat_w96_4l_2dtable_16.webp" alt="learned 2D position table samples" width="32%">
<img src="../assets/cifar10/cifar_rat_w96_4l_rowrope_16.webp" alt="row-only GyRoPE samples" width="32%">
<img src="../assets/cifar10/cifar_rat_w96_4l_nopos_16.webp" alt="no explicit position samples" width="32%">
</p>

Left: learned 2D table. Middle: row-only GyRoPE. Right: no explicit position.
The patch seams are most visible in the no-position samples.

## What it means

The row-only rotor is not worse and is slightly better than the additive learned
table in this screen. More importantly, it removes the arbitrary additive 2D
table and keeps the position signal in the complex rotor. The columns are still
handled implicitly by RAT's sequence decay/order.

This is one seed, 10k steps, 0.55M params. Before making it the default, repeat
with a second seed and/or run it at the 6L × 384 / 20k scale.

## Artifacts

- FID JSON: [`2026-11-30-position-ablation-fid.json`](2026-11-30-position-ablation-fid.json)
- Kaggle notebook: `pavelburda/wink-position-ablation`
- Checkpoints are in the Kaggle run output, not committed.
- Sample grids: `docs/assets/cifar10/cifar_rat_w96_4l_{2dtable,rowrope,nopos}_16.webp`.
