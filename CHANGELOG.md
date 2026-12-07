# Changelog

All notable changes to WINK. `0.1.0` is the first tiny CPU release; `0.1.1` is
the first PyPI release under the `wink-diffusion` distribution name.

## [Unreleased]

### Added

- CIFAR-10 RAT width-256 capacity run (3.75M params, 10k on T4): val x0-MSE
  **0.0312**, FID **134.99** vs 149.60 for the 0.55M width-96 model. Report:
  `docs/experiments/2026-11-29-cifar10-w256.md`.
- CIFAR-10 RAT width-288 (4.74M params, 10k): val 0.0313, FID **138.02**;
  a local dip, not a saturation. Report:
  `docs/experiments/2026-11-29-cifar10-w288.md`.
- CIFAR-10 RAT width-384 / 6L / 20k (12.54M params): val 0.0306, **FID 96.92**;
  depth + more steps moved the curve well past the 3.75M point. Report:
  `docs/experiments/2026-11-30-cifar10-w384-6l-20k.md`.
- Position ablation at 4L×96 / 10k: RAT row-only GyRoPE **148.52 / 144.48**
  across two seeds vs learned table 149.86 / 154.99. Report:
  `docs/experiments/2026-11-30-position-ablation.md`.
- Hyper sequential 2D GyRoPE: **134.74** FID vs learned table 138.05 vs no
  position 266.99; Hyper level 2 is 134.62. At matched 4L×96/10k Hyper now
  beats RAT (row GyRoPE 144.48–148.52). Report:
  `docs/experiments/2026-12-01-hyper-position.md`.
- RAT row GyRoPE level 2 reaches **138.15** FID at 1.09M; seed repeat confirms
  the row rotor. Report: `docs/experiments/2026-12-01-rat-seed-level.md`.
- MNIST class-rotor conditioning (ℂ): strongest unguided (69.2% digit accuracy)
  but channel conditioning still wins at high guidance (96.9% vs 93.0%).
  Report: `docs/experiments/2026-12-01-mnist-class-rotor.md`.
- CIFAR-10 12.5M: RAT row GyRoPE **83.30** FID vs learned table 96.92; Hyper
  2D GyRoPE 101.26. Report:
  `docs/experiments/2026-12-01-cifar10-w384-6l-rowrope.md`.
- Joint text prefix on MNIST: one learned token, prepended to image patches,
  reaches **100%** prompted classifier accuracy at guidance 5 vs 96.9% for the
  channel plane. Report: `docs/experiments/2026-12-01-mnist-text-prefix.md`.
- Multi-token character prompts (`zero … nine`, 5 tokens): **81.4%** unguided,
  99.1% at guidance 5; val 0.0403. The learned text-position table was removed
  after its ablation. Report: `docs/experiments/2026-12-01-mnist-multi-token.md`.
- RAT-75k pretrained guidance: frozen 75k latent + one `HyperLinear` adapter
  reaches **78.3%** unguided / **99.8%** at guidance 5 after removing the
  redundant text-type vector; val improves to 0.0408. Report:
  `docs/experiments/2026-12-02-mnist-rat75k-guidance.md`.
- CIFAR-10 30M: L1 **93.47** FID, L2 **90.65** FID at 16k/batch64; L2 wins
  by 2.8 but both are behind the 12.5M 83.30 run. Report:
  `docs/experiments/2026-12-07-cifar10-30m-l1-l2.md`.

## [0.1.1] - 2026-11-26

### Changed

- PyPI distribution name is now **`wink-diffusion`**; the import and CLI names
  remain `wink`, `wtrain`, `wsample` and `weval`.
- No model or API changes from 0.1.0. This is the first PyPI release; the
  Forgejo registry keeps the original `wink` 0.1.0 package.

## [0.1.0] - 2026-11-26

### Added

- MNIST pixel-space diffusion with complex-valued `hyper` and bidirectional RAT
  denoisers; RAT-16 is the M1 reference, RAT-32 the CPU speed pick.
- Transparent-background MNIST: `wsample --alpha` renders white ink on RGBA,
  and `docs/scripts/mnist_to_alpha.py` exports the real dataset as RGBA PNGs.
  MNIST intensity is already an alpha mask, so the existing checkpoint is used.
- Promptable MNIST: class-conditional RAT-32 with a one-hot input channel,
  10% class dropout and classifier-free guidance (`wsample --guidance`).
- A pure-JS promptable toy in `web/`: level-1 RAT forward + DDIM in a Web Worker,
  digit buttons, guidance slider, transparent RGBA output. No server inference.
- CIFAR-10 class-conditional runs, FID harness, head/width/level experiments
  (post-0.1 research, documented in `docs/experiments/`).
- CI, Forgejo-registry publish, PyPI publish and release-page workflows.
- README translations: German, Czech, Simplified Chinese and Russian, with the
  Forge repo and GitHub mirror linked from every version.
- Public `examples/` trimmed to two MNIST entry points and the 11 MB MNIST cache;
  historical configs archived under `docs/experiments/configs/` and
  `AGENTS.d/examples/`.

### Notes

- The package is Apache-2.0. WINK is the image sibling of TARDITS, not the
  TARDITS language model; the RAT block and hypercomplex layers are shared.
