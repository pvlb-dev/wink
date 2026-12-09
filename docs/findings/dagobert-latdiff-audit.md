# DagoBERT latent diffusion vs WINK pixel diffusion

Audit for the `link` branch / WINK v0.2. DagoBERT is the reference, not a
template to copy blindly.

## The important correction

DagoBERT's "latent" is **not a VAE latent and not a separate image tokenizer**.
It is the output of a learned task embedding:

```text
DagoBERT:  window -> CandleEmbedding -> unit-RMS latent h0
                                -> LatentDiffusion q_sample (+ time rotor)
                                -> HyperDiffBlocks
                                -> CandleHead -> data space
                                   (+ LatentHead for epsilon/v)
```

`CandleEmbedding` and `CandleHead` are trained jointly with the denoiser. WINK
already has the exact analogue: `PatchEmbed` and `PatchHead`.

Therefore the v0.2 adaptation is:

```text
WINK latent: image -> PatchEmbed -> latent h0
                         -> latent q_sample
                         -> existing RAT/Hyper blocks
                         -> PatchHead -> image
```

No VAE, no separate decoder training stage.

## DagoBERT pieces

### `LatentDiffusion`

- owns the linear beta schedule (`sqrt_alpha_bar`, `sqrt_one_minus_alpha_bar`);
- stores a time rotor (`theta`, shared unit axis);
- `q_sample_latent`: `h_t = R_t (sqrt(ab) h0 + sqrt(1-ab) eps)`;
- in the x0 objective the target is the `t-1` noisy latent, not clean `h0`;
- samplers: data-space `sample`, latent `sample_latent`, objective-consistent
  `sample_diffusion` for epsilon/v.

### Latent normalization

`DagoBERT._normalize_latent` does per-sample RMS normalization to the unit
sphere before noising. The diffusion noise is unit Gaussian, so clean and noisy
latents need a comparable scale. This is not VAE normalization.

### Objectives

- historical x0: data-space `UltimateSlopeLoss` + `cd_rotor_loss(h_pred, h_{t-1})`;
- epsilon/v: SNR-weighted latent MSE (min-SNR clip for epsilon) plus a
  data-head auxiliary weighted by `alpha_bar_t`;
- best recorded DagoBERT run: v-prediction + unit RMS.

### Sampling

The sampler keeps the diffusion state in latent space, recovers the implied
noise/`x0`, applies DDIM/DDPM, and decodes once at the end. The data-space
re-noising path is explicitly deprecated in the source because it double-noises.

## WINK v0.1 differences

- diffusion is in pixel space; `GaussianDiffusion.q_sample` acts on `[B,C,H,W]`;
- no latent RMS normalization;
- time rotor lives in `ImageTransformerBase.forward`, not in `q_sample`;
- x0 prediction everywhere (`GaussianDiffusion.loss`);
- no data/latent loss split, because there is no separate latent target;
- FID is computed on generated pixels, as it must remain.

## v0.2 decisions

1. **Latent = `PatchEmbed(patchify(x))`.** `PatchEmbed`/`PatchHead` stay jointly
   trained. No VAE.
2. **Unit-RMS is a config flag.** `latent_unit_rms: true|false`; default true,
   explicitly ablated. No silent normalization.
3. **One time rotor.** Phase A keeps the WINK time rotor in `forward_latent` and
   does **not** rotate in `q_sample`; otherwise the rotor acts twice. DagoBERT's
   q_sample rotation is a later, separate arm.
4. **Phase A is x0-latent.** The model predicts clean `h0`; `PatchHead` decodes;
   loss is latent MSE + pixel auxiliary MSE. This isolates the space change from
   the objective change.
5. **Phase B is epsilon/v.** Only after Phase A: latent head, SNR/min-SNR,
   data auxiliary weighted by `alpha_bar_t`, and a latent-state sampler.
6. **No text, no DDP, no new conditioning in v0.2.** CIFAR-10 with additive
   class conditioning, matching the v0.1 reference.

## Interfaces to add

- `ImageTransformerBase.encode_image(x,y)` -> raw patch latent.
- `ImageTransformerBase.forward_latent(h_t,t,y)` -> denoised latent; applies
  position/class/time but no `ln_f`, no head.
- `ImageTransformerBase.decode_latent(h)` -> `ln_f` + PatchHead + Unpatchify.
- `LatentGaussianDiffusion`:
  - `loss(model,x0,t,y,noise=None)`: x0 Phase A;
  - `sample(model,image_shape,...)`: latent DDIM then one decode.
- `DiffusionConfig.space`: `pixel` (default) or `latent`.
- `build_diffusion(config)` factory used by train/eval/sample.
- Trainer: latent runs pass no pixel noise; eval does the same.

## Open risks

- latent scale collapse if unit-RMS is wrong for image patches; log latent RMS;
- decoder may dominate the loss; log latent and pixel terms separately;
- a predicted latent is not guaranteed to decode cleanly; Phase A's pixel
  auxiliary is the guard;
- copying DagoBERT's q_sample rotor on top of WINK's model rotor would
  double-condition time; explicitly avoided.
