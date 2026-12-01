# 2026-12-01 — MNIST class conditioning: additive vs channel vs class rotor

Local CPU test of the class-rotor idea. The rotor replaces the additive class
vector with a norm-preserving per-class rotation; the null class is the identity.

## Protocol

MNIST, 28×28, 4×4 patches (49 tokens), RAT-32, 4L, `n_embd=64`, 10% class
dropout, 10k steps, batch 64, constant lr 1e-3, T=200, x0, EMA 0.999, DDIM 50,
seed 1337. CPU, 12 threads.

Evaluation:

- a small CNN trained on the real MNIST train split (test accuracy **98.34%**)
  classifies 64 generated samples per digit;
- target accuracy = fraction classified as the requested digit;
- guidance 1 and 5, plus a rotor sweep at 2/3/4.

Configs:

- [`mnist_rat_cond_additive_h32_10k.yaml`](configs/mnist_rat_cond_additive_h32_10k.yaml)
- [`mnist_rat_cond_rotor_h32_10k.yaml`](configs/mnist_rat_cond_rotor_h32_10k.yaml)
- channel baseline: `examples/configs/mnist_rat_cond_cfg_h32_10k.yaml`

## Result

| conditioning | val x0-MSE | guidance 1 | guidance 5 | best accuracy |
|---|---:|---:|---:|---:|
| channel one-hot | 0.0435 | 58.3% | **96.9%** | **96.9%** |
| additive class vector | 0.0441 | 55.3% | 94.4% | 94.4% |
| class rotor (ℂ) | 0.0464 | **69.2%** | 92.8% | **93.0%** (g=4) |

Rotor sweep: g2 **87.7%**, g3 **91.6%**, g4 **93.0%**, g5 **92.8%**.

## Interpretation

The class rotor is the strongest **unguided** conditioner (69.2% vs 55–58%),
but its guidance response saturates around 93% and it never catches the channel
baseline at its best guidance.

That is consistent with the complex-space limitation:

- in ℂ the class rotor is a global phase per channel, around one shared axis;
- it is norm-preserving and the null class is exactly identity, which is elegant;
- but it is a much smaller function class than the per-pixel one-hot plane, and
  at high guidance the channel plane wins.

The additive path was also fixed to mask `y=-1` so it can actually be trained
with class dropout and used for CFG; before this change it raised on the null
label. Its best guided accuracy is 94.4%, still below channel.

This is the expected place to test the rotor in ℍ/𝕆 next: more imaginary space
for the class phase, while keeping the null=identity property.

## Caveats

- 64 samples per class; one seed; classifier test accuracy 98.34%.
- Accuracy differences of 1–2 points are near the noise floor; the channel vs
  additive gap and the rotor's unguided lead are larger.
- No FID here; MNIST FID is not a useful signal at this scale.
- The channel baseline checkpoint was trained earlier; additive/rotor were
  trained now with identical budget.

## Artifacts

- Accuracy JSON: [`2026-12-01-mnist-guidance.json`](2026-12-01-mnist-guidance.json)
  and [`2026-12-01-mnist-rotor-guidance-sweep.json`](2026-12-01-mnist-rotor-guidance-sweep.json)
- Checkpoints under `examples/saved/mnist_rat_cond_{additive,rotor}_h32_10k/`
  (gitignored).
- Code: `ClassRotorEmbedding` in `src/wink/modules/diffusion.py`, applied in
  `ImageTransformerBase.forward`.
