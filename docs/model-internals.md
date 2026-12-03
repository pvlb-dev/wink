# Model internals — WINK v0.1

This is the deep reference. The map is [`../AGENTS.md`](../AGENTS.md); the
machine-specific notes are in the private `AGENTS.d/` clone.

## `level` — the hypercomplex dimension

All complex tensors use `torch.complex64` with a trailing `hyper_dim` axis of
`2**(level-1)` complex components (`2**level` real dimensions), the same
convention as tardits.

| `level` | algebra | `hyper_dim` | real dims | note |
|---:|---|---:|---:|---|
| 1 | complex ℂ | 1 | 2 | default, complex linear fast path |
| 2 | quaternion ℍ | 2 | 4 | supported; smoke-tested |
| 3 | octonion 𝕆 | 4 | 8 | supported, CPU-costly |
| 4 | sedenion 𝕊 | 8 | 16 | non-alternative; RAT uses the exact recurrence |
| ≥5 | 2^level-dim | `2**(level-1)` | `2**level` | experimentally supported, not a target |

The image model has no token vocabulary; the patch embedding is continuous. The
`level` field selects the algebra in `HyperLinear`, `SAIL`, the time rotor and the
attention.

## Patchification

`F.unfold` with kernel = stride = `patch_size` produces non-overlapping patches.
For an `H×W` image with `p` patches, `P = (H/p) * (W/p)` tokens and each token has
`C*p*p` real values.

| dataset | image | patch | tokens | patch dim |
|---|---|---:|---:|---:|
| MNIST | 28×28×1 | 4 | 49 | 16 |
| CIFAR-10 | 32×32×3 | 4 | 64 | 48 |

`PatchEmbed` projects to `n_embd * hyper_dim * 2` real values and views them as
complex. `PatchHead` concatenates real and imaginary parts, flattens and
projects back to `C*p*p`. `Unpatchify` uses `F.fold`; the round trip is exact.

## Design rule: rotate, don't add

For complex and hypercomplex models, the first candidate for a marker is a
**multiplication by a unit rotor**, not an additive vector:

- time conditioning uses a rotor;
- the image vertical position is a row GyRoPE;
- the class-rotor experiment is a rotor;
- the row+col GyRoPE is a rotor.

Additions are the fallback, not the default. They perturb the norm and can often
be absorbed into an existing bias or table; rotations preserve the representation
and have consistently won when we replaced an additive position/class term in
WINK. Any additive marker needs its own ablation.

## Position and class conditioning

- `FactorizedPositionEmbedding` keeps separate learned complex tables for the
  patch row and column and adds them. This encodes the 2D grid without a 2D
  RoPE. `pos_embed: none` disables it for ablation.
- `pos_embed: row_rope` replaces the table with a vertical **row-only GyRoPE**
  applied to q/k inside RAT: every patch in a row gets the same rotor, and
  columns are left to RAT's sequence decay/order. 4L×96 at 10k: row GyRoPE
  **148.52 / 144.48** FID across two seeds vs learned table **149.86 / 154.99**
  vs no position **174.49**. Report:
  [`2026-11-30-position-ablation.md`](experiments/2026-11-30-position-ablation.md).
- `pos_embed: rope2d` is the Hyper path: two GyRoPE rotors, row then column,
  applied to q/k as `col_rope(row_rope(x))`. Same modules for q and k; no v
  rotation, no addition, no pre-multiplied rotor. 4L×96 at 10k: **134.74**
  FID vs learned table **138.05** vs no position **266.99**. Level 2 with
  the same rotors is **134.62**. Report:
  [`2026-12-01-hyper-position.md`](experiments/2026-12-01-hyper-position.md).
- `ClassEmbedding` is a learned `[num_classes, n_embd, hyper_dim]` complex table
  added to every token (`class_conditioning: additive`). The additive path masks
  null labels, so class dropout and CFG are supported.
- `class_conditioning: channel` concatenates a one-hot class plane to the image;
  null labels give an all-zero plane. This is the path used by the promptable
  MNIST demo and CFG.
- `class_conditioning: rotor` multiplies every token by a per-class rotor with a
  shared unit axis (`ClassRotorEmbedding`); null class is the identity. At 10k
  MNIST: channel **96.9%**, additive **94.4%**, rotor **69.2% unguided / 93.0%
  best guided** (classifier accuracy, 64 samples/class). In ℂ the rotor is a
  global phase and is the strongest unguided conditioner but loses at high
  guidance. Report:
  [`2026-12-01-mnist-class-rotor.md`](experiments/2026-12-01-mnist-class-rotor.md).
- `class_dropout` replaces labels with `-1`; `GaussianDiffusion.sample` uses
  guidance `pred_null + g * (pred_cond - pred_null)`.
- `text_vocab_size > 0` switches `y` to prompt token ids (0 = null). A learned
  complex text table is prepended to the image patches; text tokens get one
  modality vector, image tokens keep the row/col rotors, and the time rotor is
  image-only. The head/unpatchify take only image tokens. One learned token on
  MNIST reaches **100%** prompted accuracy at guidance 5; five character tokens
  (`zero … nine`) without a text-position table reach **81.4%** unguided and
  **99.1%** at guidance 5. A frozen RAT-75k latent + `HyperLinear` adapter
  reaches **88.0%** unguided / **100%** at g=5. Reports:
  [`2026-12-01-mnist-text-prefix.md`](experiments/2026-12-01-mnist-text-prefix.md),
  [`2026-12-01-mnist-multi-token.md`](experiments/2026-12-01-mnist-multi-token.md),
  [`2026-12-02-mnist-rat75k-guidance.md`](experiments/2026-12-02-mnist-rat75k-guidance.md).

## Time rotor

A direct port of dagoBERT's `DiffstepEmbedding`:

```text
u   = axis / ||axis||                         (shared unit axis)
phi = t * theta                               (learned per n_embd channel)
R_t = cos(phi) + i sin(phi) * u               (packed complex rotor)
h   = cd_mul(h, R_t)                          (applied to every patch token)
```

`theta` is a learned `[n_embd]` parameter; the axis is shared. The rotor is an
isometry, so it conditions the model without changing the scale of the
representation. The model is not given a separate sinusoidal time embedding in
v0. If the rotor underfits, an AdaLN or additive-time variant is a recorded
ablation, not a silent default.

## Denoisers

### hyper

Full (non-causal) multi-head complex attention:

```python
q, k, v = projections(x)                       # [B, nh, P, hs, hd]
wei = (q_flat @ k_flat.adjoint()) * scale      # complex
wei = wei.real                                 # Hermitian real part
wei = softmax(wei, dim=-1)                     # no causal mask
out = wei.to(complex64) @ v_flat
```

`scale = (hyper_dim * head_size) ** -0.5`. The block is post-norm residual:
`x = x + ln1(attn(x)); x = x + ln2(SAIL(x))`. `SAIL` is tardits'
activation-free `(W1x) ⊗ (W2x)` feed-forward path.

### rat

`tardits.models.rat.RATBlock` with an adapter `ModelConfig`:

```python
ModelConfig(level=..., block_size=P, vocab_size=1, n_head=..., n_embd=...,
            n_layer=1, dropout=..., bidirectional=True)
```

The fast-weight memory is

```text
A_s  = v_s ⊗ conj(k_s)
S_t  = Σ_s gamma^{|t-s|} ⊗ A_s
out_t = (S_t ⊗ q_t) * scale
```

computed as `scan(A) + flip(scan(flip(A))) - A` so every patch sees every other
patch, decayed by distance, in O(P). No RoPE; the learned 2D position embedding
carries order.

The stock tardits bidirectional path rejects `T > chunk`, where the chunk is
derived from the trained `min |gamma|`. A 64-token CIFAR run can therefore start
fine and later fail when gamma decays below the 64-token threshold. WINK replaces
it with `ChunkedBidirectionalRattention`: the forward and reversed scans are
split into safe chunks, the fast-weight state is carried between chunks, and the
usual `S_fwd + S_bwd - A_self` combination is applied. A test checks the chunked
result against the full scan (max diff ~2e-6) and a 64-token gamma-decayed
forward. This is how the CIFAR RAT window is supported.

## Diffusion

Training:

```text
t ~ U{0, ..., T-1}
eps ~ N(0, I)
x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps
loss = MSE(model(x_t, t, y), target)
```

| `prediction` | target | x0 recovery |
|---|---|---|
| `epsilon` | `eps` | `(x_t - sqrt(1-ab) * eps_hat) / sqrt(ab)` |
| `v` | `sqrt(ab) * eps - sqrt(1-ab) * x0` | `sqrt(ab) * x_t - sqrt(1-ab) * v_hat` |
| `x0` (M1 recipe) | `x0` | `x0_hat` directly |

Sampling is DDIM (`eta=0`) or DDPM (`eta=1`) with the general update

```text
x_next = sqrt(ab_next) * x0_hat
       + sqrt(1 - ab_next - sigma^2) * eps_hat
       + sigma * z
```

The reporting sampler is DDIM with 50 steps and a fixed seed. Sampling returns
raw `x0`; only the display path maps to `[0, 1]`. EMA is applied to the weights
(with a `(1+step)/(10+step)` warmup) and is what `wsample` loads by default when
the checkpoint was written by an EMA run.

### The M1 recipe

The first working MNIST run used `T=200`, **x0 prediction**, `lr=1e-3`,
`n_head=16` for RAT and EMA 0.999:

| knob | value | why |
|---|---|---|
| `timesteps` | 200 | 1,000-step linear schedule amplifies a high-t x0 error by ~160× at t=999; at 200 steps it is ~2.7× |
| `prediction` | x0 | bounded target, no 1/sqrt(ab) amplification in the sampler |
| `learning_rate` | 1e-3 | reaches the loss floor in ~3k steps at this size |
| `n_head` (RAT) | 16 | 398 ms/step vs 1,033 ms for 4 heads, and better val loss |
| `ema_decay` | 0.999 | stabilises samples; warmup avoids averaging in the random init |

At 1,000 steps with epsilon prediction, low-noise denoising was good but the
full DDIM chain stayed noise. That is recorded in the experiment report, not
hidden.

## The shared stack

`ImageTransformerBase` owns patchify/unpatchify, patch embedding, position,
class, time rotor, `ln_f` and the head. `HyperDiT` and `RATDiT` only build
blocks. That keeps the attention comparison controlled: same data, same patches,
same positions, same time conditioning, same schedule, same seed discipline.

## Training schedule

`TrainerConfig.lr_schedule` is `constant` for the short/M1 runs and `cosine` for
the longer runs: `lr(t) = min_lr + 0.5*(lr - min_lr)*(1 + cos(pi*t/max_iters))`.
The default is constant so older configs reproduce. The 20k CIFAR run uses
1e-3 -> 1e-4 cosine; the 10k runs use constant 1e-3. Both are recorded in the
config and the report.

## Invariants

1. Patchify/unpatchify round-trips exactly.
2. The schedule is monotone; `q_sample(t=0)` is a very small perturbation of
   `x0` (the schedule starts at `alpha_bar_0 = 1 - beta_0`, not exactly 1).
3. DDIM with a fixed seed is deterministic.
4. Both archs have finite gradients for every parameter.
5. Attention is non-causal: perturbing one patch changes another patch's output.
6. Time and class conditioning change the output.
7. A tiny fixed batch overfits in tens of steps.
8. Checkpoints record `format_version`, `arch` and the full config.
9. `n_embd % n_head == 0`, `image_size % patch_size == 0`, and the RAT window is
   inside its scan chunk; all are validated at config/build time.
10. No artificial clamp in training/sampling. Display clamping to `[0, 1]` is
    allowed; the RAT `|gamma| <= gamma_max` projection is an architectural
    invariant.

## Known limitations

- The time rotor is a global per-channel rotation; it may be a weak conditioner
  compared with AdaLN at higher resolutions.
- 2D position is learned, not rotary.
- No CFG, no VAE, no AdaLN. EMA is implemented behind a config flag.
- MNIST is a smoke test, not a benchmark; FID is a CIFAR-10 (M2) metric.
- At 49 tokens RAT-16 beat hyper-4 on val x0-MSE and sample readability in the
  first run. That is one seed and one budget; the long-sequence claim is still
  open. The prior (hyper) was recorded and it lost — see the finding.
- RAT-16 has a *smaller* state than RAT-4 at fixed `n_embd` (`n_embd * head_size`
  = 256 vs 1,024), so the win is not a memory-capacity effect. The many-head
  speed/quality observation needs a head sweep at fixed state size.
