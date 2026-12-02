# 2026-12-02 — RAT-75k pretrained guidance on MNIST

First pretrained-text-encoder test: frozen 75k RAT latents for `zero … nine`,
projected through one `HyperLinear` into WINK's token space.

## Text encoder

- checkpoint: `hijack/exports/tessa-step75000-init.pt`
- step 75k, **238.6M consumed tokens**
- 9 layers, `n_embd=768` complex (level 1), 48 heads
- SmolLM2-135M tokenizer
- each word is one token; take the **last latent** `h` after the 9 RAT blocks
- features are cached: `[11, 768]` complex, row 0 null, rows 1–10 `zero … nine`
- frozen; only the `HyperLinear(768 → 64)` adapter and WINK are trained
- no text-position table; one prefix token

Feature extraction: [`extract_rat75k_prompts.py`](../scripts/extract_rat75k_prompts.py).

## WINK protocol

MNIST, 4L RAT-32, `n_embd=64`, 10k steps, batch 64, lr 1e-3, T=200, x0,
EMA 0.999, DDIM 50, row GyRoPE on image tokens, time rotor image-only,
10% prompt dropout. 337,921 params including the adapter.

## Result

Classifier accuracy on 64 generated samples per digit (classifier test accuracy
98.36%):

| prompt | val x0-MSE | guidance 1 | guidance 5 |
|---|---:|---:|---:|
| one learned char token | 0.0404 | 76.1% | 100.0% |
| five char tokens, no text pos | **0.0403** | 81.4% | 99.1% |
| **frozen RAT-75k, one token + adapter** | 0.0418 | **88.0%** | **100.0%** |

<p align="center">
<img src="../assets/mnist/rat75k_g5_prompts.png" alt="RAT-75k prompts, guidance 5" width="45%">
</p>

Prompts `zero … nine`, guidance 5.

## Interpretation

The pretrained latent is the strongest **unguided** conditioner:

- +11.9 points over the one-token learned table;
- +6.6 points over the five-character token model;
- ties the 100% guided ceiling.

Val x0-MSE is worse (0.0418 vs 0.0403–0.0404), so the gain is in conditional
control, not unconditional image quality. That is the same tradeoff seen with the
multi-token model, but larger.

The 75k base is undertrained (238.6M / ~1–1.5B tokens), so this is a first
signal, not a semantic ceiling. The adapter is one linear projection; no text
positions, no cross-attention, no image latent.

## Caveats

- one pooled last-token latent per word; no phrase/full-text behavior yet;
- one seed, 64 samples/class, classifier-based accuracy;
- 100M text encoder frozen and cached; adapter only;
- no FID; MNIST.

## Artifacts

- Config: [`mnist_rat_rat75k_h32_10k.yaml`](configs/mnist_rat_rat75k_h32_10k.yaml)
- Features: [`smollm2_75k_mnist_prompts.pt`](assets/smollm2_75k_mnist_prompts.pt)
- Accuracy note: [`2026-12-02-mnist-rat75k-guidance.json`](2026-12-02-mnist-rat75k-guidance.json)
- Sample grid: [`rat75k_g5_prompts.png`](../assets/mnist/rat75k_g5_prompts.png)
