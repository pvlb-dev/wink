# 2026-12-01 — Joint text prefix on MNIST

First joint-sequence conditioning test: prepend learned word tokens to the image
patches and let the existing bidirectional RAT block mix them. No cross-attention,
no extra transformer, no pretrained text model.

## Protocol

MNIST, 4×4 patches (49 image tokens + 1 text token), RAT-32, 4L, `n_embd=64`,
10k steps, batch 64, lr 1e-3, T=200, x0, EMA 0.999, DDIM 50, row-only GyRoPE on
the image tokens, time rotor on image tokens only.

The text side is deliberately minimal:

- vocabulary 11: token 0 is null, tokens 1–10 are the ten digit words;
- one learned complex embedding per token;
- one learned modality/type vector added to text tokens;
- text positions are supported for `max_len > 1`, but this run is one token;
- text tokens are prepended, the output head selects image tokens only.

There is no class embedding, no one-hot plane, no cross-attention, and no
pretrained text model in this run.

## Result

Classifier accuracy on 64 generated samples per digit (classifier test accuracy
98.36%):

| conditioning | val x0-MSE | guidance 1 | guidance 5 |
|---|---:|---:|---:|
| channel one-hot | 0.0435 | 58.3% | 96.9% |
| additive class vector | 0.0441 | 55.3% | 94.4% |
| class rotor (ℂ) | 0.0464 | 69.2% | 92.8% |
| **joint text prefix** | **0.0404** | **76.1%** | **100.0%** |

The single learned prefix token is the strongest conditioner at both guidance
settings. It also has the lowest val x0-MSE of the four.

<p align="center">
<img src="../assets/mnist/text_prefix_10k_prompts.png" alt="joint text prefix, prompts zero through nine" width="45%">
</p>

Prompts `zero … nine`, guidance 5, one sample each.

## Interpretation

- The joint sequence works: the image tokens can use a clean prefix token, and
  the output head never has to decode text.
- A single text token is a stronger conditioning path than the additive class
  vector or the channel plane, even though it is one token against 49.
- The time rotor and image position rotors must stay image-only; otherwise the
  clean text token is time-conditioned and the image rope positions are wrong.
- This is still a learned token per digit, not a tokenizer or a pretrained text
  encoder. It proves the joint-sequence plumbing and the CFG null path.

## Caveats

- 64 samples/class, one seed, classifier-based accuracy. **100%** is classifier
  accuracy on generated images, not true labels.
- The “words” are learned ids 1–10; there is no language model behind them yet.
- `text_max_len=1`; multi-token prompts and padding/masking are not exercised.
- 10k steps, 0.24M params; no FID.

## Next

1. Use multi-token prompts with the learned table (exercise text positions and
   sequence layout).
2. Replace the learned token table with a frozen pretrained RAT text encoder and
   a `HyperLinear` adapter; cache prompt features.
3. Only then move to full-text prompts for CIFAR.

## Artifacts

- Config: [`mnist_rat_text_h32_10k.yaml`](configs/mnist_rat_text_h32_10k.yaml)
- Accuracy JSON: [`2026-12-01-mnist-text-prefix-guidance.json`](2026-12-01-mnist-text-prefix-guidance.json)
- Checkpoint: `examples/saved/mnist_rat_text_h32_10k/final.pt` (gitignored)
