# 2026-12-01 — Multi-token character prompts on MNIST

Second joint-prefix experiment: replace one learned word token with a real
character-level tokenization of `zero … nine`, padded to a fixed length.

## Protocol

MNIST, 4×4 patches (49 image tokens + 5 text tokens = 54-sequence), RAT-32, 4L,
`n_embd=64`, 10k steps, batch 64, lr 1e-3, T=200, x0, EMA 0.999, DDIM 50,
row GyRoPE on the image tokens, time rotor image-only. 10% prompt dropout.

The text side:

- vocab 27: 0 null/pad, 1–26 = `a…z`;
- `text_max_len=5` with a learned text-position table;
- prompts: `zero`, `one`, `two`, `three`, `four`, `five`, `six`, `seven`,
  `eight`, `nine`, each right-padded with token 0;
- one learned complex embedding per character, one modality vector.

This is a real tokenizer, just a tiny character-level one. No pretrained text
model, no cross-attention, no new block.

## Result

Classifier accuracy on 64 generated samples per digit (classifier test accuracy
98.36%):

| prompt | val x0-MSE | guidance 1 | guidance 5 |
|---|---:|---:|---:|
| one learned token | 0.0404 | 76.1% | 100.0% |
| **five character tokens** | **0.0414** | **87.8%** | **100.0%** |

<p align="center">
<img src="../assets/mnist/text5_prefix_10k_prompts.png" alt="character prompts zero through nine" width="45%">
</p>

Prompts `zero … nine`, guidance 5, trainer sample grid.

## Interpretation

Multi-token prompts improve the **unguided** conditioning substantially
(76.1% → 87.8%) while the high-guidance ceiling stays at 100%. Val x0-MSE is
slightly worse (0.0404 → 0.0414), which is a useful reminder that better class
control is not the same as a better unconditional x0 model.

The text-position table is now exercised, and the sequence is 54 tokens. The
character vocabulary is the minimum needed for real words; it is still not a
pretrained language model.

## Caveats

- 64 samples/class, one seed, classifier-based accuracy.
- Character-level tokenizer only; no BPE, no word embeddings, no pretraining.
- Fixed length 5 with null padding; no mask.
- 10k, 0.24M params, no FID.
- The browser bundle still ships the one-token model; multi-token JS is pending.

## Artifacts

- Config: [`mnist_rat_text5_h32_10k.yaml`](configs/mnist_rat_text5_h32_10k.yaml)
- Accuracy JSON: [`2026-12-01-mnist-multi-token-guidance.json`](2026-12-01-mnist-multi-token-guidance.json)
- Checkpoint: `examples/saved/mnist_rat_text5_h32_10k/final.pt` (gitignored)
