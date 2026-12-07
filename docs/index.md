# WINK — documentation index

WINK is a small lab for complex-valued image diffusion, the visual counterpart
to [TARDITS](https://git.pvlb.dev/ml-lab/tardits). The first model is a tiny
pixel-space diffusion transformer on MNIST. The research question for M1 is
whether the complex-valued denoiser learns images at all and whether the hyper
(softmax) or RAT (fast-weight) attention is the better prior at short sequence
length.

## Start here

- [`../README.md`](../README.md) — what it is, quickstart, status.
- [`model-internals.md`](model-internals.md) — algebra, patches, diffusion,
  conditioning, invariants.
- [`repo-map.md`](repo-map.md) — file tree and commands.
- [`findings/alpha-mnist.md`](findings/alpha-mnist.md)
  — transparent-background MNIST (`wsample --alpha`, exporter).
- [`experiments/2026-11-21-mnist-promptable.md`](experiments/2026-11-21-mnist-promptable.md)
  — promptable digits via channel conditioning + CFG.
- [`../web/README.md`](../web/README.md) — pure-JS promptable toy.
- [`findings/mnist-hyper-vs-rat.md`](findings/mnist-hyper-vs-rat.md) — the M1
  decision note (written after the run).
- [`findings/cifar10-first-fid.md`](findings/cifar10-first-fid.md) — the first
  CIFAR-10 FID baseline and the RAT 64-token blocker.
- [`experiments/2026-11-18-mnist.md`](experiments/2026-11-18-mnist.md) — the
  first run report with config, budget, metrics and MLflow IDs.
- [`experiments/2026-11-19-rat-head-sweep.md`](experiments/2026-11-19-rat-head-sweep.md)
  — the RAT head sweep.
- [`experiments/2026-11-19-cifar10-smoke.md`](experiments/2026-11-19-cifar10-smoke.md)
  — CIFAR-10 pipeline smoke (not a benchmark).
- [`experiments/2026-11-20-cifar10-head-sweep.md`](experiments/2026-11-20-cifar10-head-sweep.md)
  — CIFAR RAT head sweep at 10k.
- [`experiments/2026-11-20-cifar10-20k-cosine.md`](experiments/2026-11-20-cifar10-20k-cosine.md)
  — CIFAR RAT-32 20k cosine run and progression.
- [`experiments/2026-11-20-cifar10-capacity.md`](experiments/2026-11-20-cifar10-capacity.md)
  — width/depth capacity sweep; 4L×96 FID 149.60.
- [`experiments/2026-11-21-cifar10-levels.md`](experiments/2026-11-21-cifar10-levels.md)
  — quaternion/octonion first runs.
- [`experiments/2026-11-21-cifar10-param-matched.md`](experiments/2026-11-21-cifar10-param-matched.md)
  — level 1 vs level 2 at ~250k params (3k screen).
- [`experiments/2026-11-21-cifar10-param-matched-10k.md`](experiments/2026-11-21-cifar10-param-matched-10k.md)
  — the decisive 10k FID: level 2 170.04 vs level 1 156.12.
- [`experiments/2026-11-29-cifar10-w256.md`](experiments/2026-11-29-cifar10-w256.md)
  — 3.75M RAT width 256 at 10k: **FID 134.99** on T4.
- [`experiments/2026-11-29-cifar10-w288.md`](experiments/2026-11-29-cifar10-w288.md)
  — 4.74M width 288 at 10k: FID 138.02, a local dip.
- [`experiments/2026-11-30-cifar10-w384-6l-20k.md`](experiments/2026-11-30-cifar10-w384-6l-20k.md)
  — 12.54M / 6L / 20k: **FID 96.92**; scaling still moving.
- [`experiments/2026-11-30-position-ablation.md`](experiments/2026-11-30-position-ablation.md)
  — RAT row-only GyRoPE 148.52/144.48 vs learned table 149.86/154.99 at 0.55M.
- [`experiments/2026-12-01-hyper-position.md`](experiments/2026-12-01-hyper-position.md)
  — Hyper sequential 2D GyRoPE **134.74** vs table 138.05 vs no position 266.99.
- [`experiments/2026-12-01-rat-seed-level.md`](experiments/2026-12-01-rat-seed-level.md)
  — RAT seed repeat and level 2: 1.09M FID **138.15**.
- [`experiments/2026-12-01-mnist-class-rotor.md`](experiments/2026-12-01-mnist-class-rotor.md)
  — class rotor vs additive vs channel for CFG: channel wins guided, rotor wins unguided.
- [`experiments/2026-12-01-cifar10-w384-6l-rowrope.md`](experiments/2026-12-01-cifar10-w384-6l-rowrope.md)
  — 12.5M CIFAR: RAT row GyRoPE **83.30** FID, Hyper 2D GyRoPE 101.26.
- [`experiments/2026-12-01-mnist-text-prefix.md`](experiments/2026-12-01-mnist-text-prefix.md)
  — joint text prefix, one learned token: **100%** prompted accuracy at g=5.
- [`experiments/2026-12-01-mnist-multi-token.md`](experiments/2026-12-01-mnist-multi-token.md)
  — five character tokens, no text positions: **81.4%** unguided, 99.1% at g=5.
- [`experiments/2026-12-02-mnist-rat75k-guidance.md`](experiments/2026-12-02-mnist-rat75k-guidance.md)
  — frozen RAT-75k latent + adapter, no text type: **78.3%** unguided, 99.8% at g=5.
- [`experiments/2026-12-07-cifar10-30m-l1-l2.md`](experiments/2026-12-07-cifar10-30m-l1-l2.md)
  — 30M L1 vs L2: **93.47 / 90.65** FID; L2 +2.8, both behind 12.5M 83.30.

## Evidence so far

| milestone | question | status |
|---|---|---|
| M1 | Does a complex-valued diffusion transformer learn MNIST, and which attention is the better prior at 49 tokens? | **done**: RAT-16 beats hyper-4 at 3k steps; see the finding |
| M1 head sweep | How many RAT heads at 49 tokens? | **done**: h8/h32 tie on val; h32 is 1.8× faster than h16; see the sweep report |
| M2 head sweep | Does head count change CIFAR sample character? | **done at 10k**: h32 fastest, quality saturates; rows nearly identical; FID 156.12 only for h32 |
| M2 long run | Does a 20k cosine run learn objects? | **no**: val 0.0326 at 17k, but FID 178.68 at 16k vs 156.12 at 10k; capacity, not steps |
| M2 capacity | Does width/depth help? | **width yes**: 4L×96 val 0.0330, FID 149.60 vs 156.12; 6L depth control deferred (CPU) |
| M2 levels | Do quaternion/octonion image diffusion work? | **yes**: level 2 works, but param-matched 10k FID **170.04 vs 156.12** for complex; level 1 stays practical. Level 3 1k works, ~14× cost |
| M2 | Can it produce a reportable CIFAR-10 FID at 32×32? | hyper 10k: val 0.0347, **FID 160.36**; RAT 10k: val 0.0351, **FID 156.12** (chunked scan fix); width 256 / 3.75M at 10k: **FID 134.99**, val 0.0312; width 288 / 4.74M: FID 138.02 (local dip); width 384 / 6L / 20k / 12.54M: **FID 96.92**; position-controlled 4L×96: Hyper 2D GyRoPE **134.74** vs RAT row GyRoPE 144.48–148.52, RAT level 2 138.15 |

No number in this repo is a claim until the run report states the budget and the
sample count. The M1 prior was recorded before the run: hyper expected to win on
sample quality at short sequence length, based on dagoBERT's T=80 A/B (hyper CRPS
0.2965 vs RAT 0.3099, RAT ~1.41× slower). The prior lost: RAT-16 reached val
x0-MSE 0.0629 vs hyper-4 0.0801 and produced readable digits. The finding and
caveats are in [`findings/mnist-hyper-vs-rat.md`](findings/mnist-hyper-vs-rat.md).

## Design in one paragraph

Images are normalised to `[-1, 1]` and cut into 4×4 patches (49 tokens on MNIST,
64 on CIFAR-10). A real linear projection embeds each patch into a complex
`[n_embd, hyper_dim]` tensor; learned row/column positions and an optional class
embedding are added; a ported dagoBERT time rotor rotates the tokens by the
diffusion step. The denoiser is either a full complex softmax transformer
(`hyper`) or tardits' bidirectional RAT block (`rat`). A complex head maps back
to patch pixels. Diffusion is DDPM in pixel space with epsilon prediction and a
linear 1,000-step schedule; DDIM (50 steps) is the reporting sampler. There is no
VAE.
