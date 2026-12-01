# 2026-12-01 — RAT seed repeat and level 2 with row GyRoPE

Second seed for the RAT position comparison, plus a level-2 row-GyRoPE run at
the same small budget.

## Protocol

CIFAR-10, 4×4 patches, 4L × width 96, `n_head=48`, 547k params at level 1
(1.09M at level 2). 10k steps, batch 64, constant lr 1e-3, T=200, x0, EMA
0.999, DDIM 50, 10k/10k FID.

## RAT seed repeat

| position | seed | val x0-MSE | FID |
|---|---:|---:|---:|
| learned row+col | 1 | 0.0323 | 149.86 |
| learned row+col | 2 | 0.0337 | 154.99 |
| **row GyRoPE** | **1** | **0.0322** | **148.52** |
| **row GyRoPE** | **2** | **0.0328** | **144.48** |

Row-only GyRoPE wins both seeds: −1.34 FID at seed 1 and −10.51 at seed 2.
The seed spread is real (RAT learned: 5.1 FID; row: 4.0 FID), so a single-seed
gap of 1.3 is not decisive on its own. The two-seed direction is consistent.

## RAT level 2

| model | params | val x0-MSE | FID |
|---|---:|---:|---:|
| RAT row GyRoPE, level 1, seed 2 | 547k | 0.0328 | 144.48 |
| RAT row GyRoPE, level 1, seed 1 | 547k | 0.0322 | 148.52 |
| **RAT row GyRoPE, level 2** | **1.09M** | **0.0315** | **138.15** |

Level 2 improves val to 0.0315 and FID to 138.15, better than both level-1 seeds.
That reverses the earlier param-matched 0.25M result, where level 2 lost; the
difference here is the correct row-position rotor and the larger width.

## Cross-reference

Hyper was also rerun with proper 2D GyRoPE in
[`2026-12-01-hyper-position.md`](2026-12-01-hyper-position.md). At 4L×96/10k:

- Hyper rope2d level 1: **134.74**
- Hyper rope2d level 2: **134.62**
- RAT row GyRoPE level 1: 144.48–148.52
- RAT row GyRoPE level 2: 138.15

Hyper is ahead at this point; the earlier RAT-vs-hyper CIFAR comparison was not
position-controlled.

## Artifacts

- FID JSON: [`2026-12-01-hyper-rat-position-fid.json`](2026-12-01-hyper-rat-position-fid.json)
- Kaggle: `pavelburda/wink-rat-seed-level`
- Samples: `docs/assets/cifar10/cifar_rat_w96_4l_{rowrope_seed2,seed2,rowrope_l2}_16.png`
