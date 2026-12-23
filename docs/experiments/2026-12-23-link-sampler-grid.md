# 2026-12-23 — sampler step / sample-count probe on grid

Same SGraDeMom H2 rotor checkpoint, 10k train steps, T=200, complex noise,
HyperRMSNorm. No retraining.

- `n=64, steps=50`: grid appears in a large subset, but not all samples; some
  digit-ish shapes.
- `n=64, steps=200`: grid/noise is visibly reduced; images become smoother and
  meanier, still no reliable digits.
- `n=32, steps=20`: noisier, more fragmented.
- `n=32, steps=100`: between 50 and 200.

![n64 steps50](../assets/mnist/sgrademom_rotor_n64_s50.png)

![n64 steps200](../assets/mnist/sgrademom_rotor_n64_s200.png)

More samples do not remove the grid; the grid is sample-dependent. More denoise
steps turn it into a clean mean rather than into digits. This points at the
latent representation/position path, not at too few sampler steps.
