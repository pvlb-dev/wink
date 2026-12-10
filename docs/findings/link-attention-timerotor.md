# link: WINK attention vs DagoBERT, and the time rotor

Code audit for issue #56. Read-only analysis; no model change in this pass.

## Attention

WINK uses tardits `Rattention` with a WINK subclass, `ChunkedBidirectionalRattention`
([`src/wink/models/rat.py`](../../src/wink/models/rat.py)). DagoBERT has its own
`BidirectionalRattention` ([`dagolatdiff.py`](../../../dagoBERT/dagolatdiff.py)).

Both implement the same kernel:

```text
A_t   = v_t (x) conj(k_t)
S_fwd = causal_scan(A)
S_bwd = flip(causal_scan(flip(A)))
S_bi  = S_fwd + S_bwd - A_t
out_t = sum_key(S_bi (x) q_t) * scale
```

The scan is recurrent:

```text
S_t = S_{t-1} (x) gamma + A_t
```

so the only real differences are numerical and structural:

| item | WINK `ChunkedBidirectionalRattention` | DagoBERT `BidirectionalRattention` |
|---|---|---|
| base | tardits `Rattention`, inherits projections/gamma/SAIL block | standalone module |
| scan | stable prefix-scan `_compute_gamma_powers` | explicit `gpow = gamma**t`, `ginv = 1/gpow` |
| chunk | dynamic `_scan_chunk_size()` from trained `|gamma|` | fixed `chunk = 20` |
| level | tardits level 1–3 path; WINK uses level 1 here | level 1 only |
| q/k position | optional `RowGyRoPE` on image tokens | none |
| residual/norm | tardits `RATBlock` + SAIL + HyperRMSNorm | Dago `HyperDiffBlock` + SAIL + HyperRMSNorm |
| gamma cap | trainer `_project_gamma` caps `|gamma| <= gamma_max` | no trainer cap |

For the first latent run `pos_embed: learned2d`, so **`RowGyRoPE` was off**. The
attention math is effectively the same as DagoBERT's; the WINK version is a more
numerically stable implementation of the same recurrence.

This makes it unlikely that the grid is an attention-kernel bug. The pixel
w256 control uses the same attention and reaches FID 134.99.

## Time rotor

WINK's rotor is in [`src/wink/modules/diffusion.py`](../../src/wink/modules/diffusion.py):

```python
phi = timesteps.float().unsqueeze(-1) * self.theta.unsqueeze(0)
r_phi = phi.unsqueeze(1).unsqueeze(-1)
cos_p = torch.cos(r_phi)
sin_p = torch.sin(r_phi)
imag_part = sin_p * u.unsqueeze(0).unsqueeze(0)
real_components = torch.cat([cos_p, imag_part], dim=-1)
r_real = real_components[..., : self.hyper_dim]
r_imag = real_components[..., self.hyper_dim :]
rotor = torch.complex(r_real, r_imag)
return cd_mul(h, rotor, level=self.level)
```

DagoBERT has the same math in `LatentDiffusion._get_rotor`
([`dagolatdiff.py`](../../../dagoBERT/dagolatdiff.py)):

```python
phi = timesteps.float().unsqueeze(-1) * self.theta.unsqueeze(0)
r_phi = phi.unsqueeze(1).unsqueeze(-1)
cos_p = torch.cos(r_phi)
sin_p = torch.sin(r_phi)
imag_part = sin_p * u.unsqueeze(0).unsqueeze(0)
real_components = torch.cat([cos_p, imag_part], dim=-1)
...
return torch.complex(r_real, r_imag)
```

The math is identical. **The placement is not:**

DagoBERT:

```python
h_noisy = s1 * h_clean + s2 * noise
rotor = self._get_rotor(t)
return cd_mul(h_noisy, rotor)          # rotation in q_sample
# transformer sees an already-rotated latent
```

WINK:

```python
h_t = self.q_sample(h0, t, noise)      # no rotation here
...
h = model.forward_latent(h_t, t, y)    # model applies position/class/time
# forward_latent: h = pos(h); class(h); h = time_rotor(h, t); blocks
```

So WINK has **one time rotor**, but it acts **inside the denoiser, after the
position and class additions**, whereas DagoBERT acts **before the transformer,
inside q_sample**. Both are single-rotor designs; they are not the same
parameterization. In latent mode, the WINK position/class additions happen before
the rotation, so the rotor also rotates those added components.

## Whole-model differences besides attention

| item | WINK v0.2 Phase A | DagoBERT |
|---|---|---|
| latent target | clean `h0` | `h_{t-1}` noisy latent in x0 mode |
| latent normalization | per-sample unit RMS (`latent_unit_rms`) | per-sample unit RMS |
| decoder | `ln_f` then `PatchHead` | `ln_f`/`CandleHead`; `forward_latent` returns post-`ln_f` |
| time rotor | inside denoiser after pos/class | inside `q_sample`, before denoiser |
| position | learned row+col table by default | attention GyRoPE / no learned table |
| conditioning | additive class table | none (context tokens) |
| data loss | pixel x0 MSE | task-specific slope/data loss |
| objective | x0 | x0 / epsilon / v |

The strongest suspects for the grid are therefore **not** the attention kernel.
They are the latent parameterization around it:

1. **decoder/latent output norm**: WINK's `forward_latent` returns pre-`ln_f`,
   then `decode_latent` applies `ln_f`; DagoBERT's `forward_latent` returns
   post-`ln_f`. WINK's latent MSE target is raw `h0`; pred and target live on
   different sides of the final norm than DagoBERT's.
2. **time-rotor placement**: moving the rotor into `q_sample` (and disabling the
   model rotor in latent mode) would mirror DagoBERT and is a clean ablation.
3. **clean `h0` vs `h_{t-1}`**: DagoBERT's x0 target is deliberately the less
   noisy latent, not clean `h0`; WINK uses clean `h0`.
4. **learned2d position before rotation**: maybe the additive position table is
   being rotated with the signal and the model compensates by producing a
   patch-grid latent.

## Next diagnostics (in order)

1. Reconstruct a validation batch from `h0` with no diffusion: `decode(encode(x))`.
   If that is already a patch grid, the encoder/decoder pair is broken.
2. Log `|h0|`, `|h_pred|`, and the per-token variance at low/high t.
3. Run a no-unit-RMS arm.
4. Run the DagoBERT parameterization: time rotor in q_sample, no model rotor in
   latent mode; compare on w256 10k.
5. Only after the reconstruction test passes, revisit row GyRoPE and sampling
   steps.
