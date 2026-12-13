import torch

from wink.models import ImageModelConfig, build_model
from wink.modules.diffusion import DiffusionConfig
from wink.modules.latent_diffusion import LatentGaussianDiffusion


def _model():
    cfg = ImageModelConfig(
        level=1, image_size=8, in_channels=1, patch_size=4,
        n_head=2, n_embd=8, n_layer=1, num_classes=3,
        pos_embed="learned2d",
    )
    return build_model("rat", cfg)


def test_encode_decode_and_forward_latent_shapes():
    model = _model()
    x = torch.randn(2, 1, 8, 8)
    h0 = model.encode_image(x, torch.tensor([0, 1]))
    assert h0.shape == (2, 4, 8, 1)
    h = model.forward_latent(
        h0, torch.tensor([2, 3]), torch.tensor([0, 1])
    )
    assert h.shape == h0.shape
    assert model.decode_latent(h).shape == x.shape


def test_latent_diffusion_loss_and_sample():
    model = _model()
    diff = LatentGaussianDiffusion(
        DiffusionConfig(
            space="latent", prediction="x0", timesteps=10, sampler_steps=2,
        )
    )
    x = torch.randn(2, 1, 8, 8)
    t = torch.tensor([2, 3])
    y = torch.tensor([0, 1])
    loss, metrics = diff.loss(model, x, t, y)
    assert torch.isfinite(loss)
    assert set(metrics) == {"loss", "x0_mse", "latent_mse", "latent_loss", "data_loss", "data_w"}
    loss.backward()
    out = diff.sample(model, (2, 1, 8, 8), y=y, steps=2, seed=0)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_latent_rejects_epsilon():
    try:
        LatentGaussianDiffusion(
            DiffusionConfig(space="latent", prediction="epsilon")
        )
    except ValueError as exc:
        assert "epsilon" in str(exc)
    else:
        raise AssertionError("epsilon latent config should fail")


def test_latent_v_requires_head():
    try:
        LatentGaussianDiffusion(
            DiffusionConfig(space="latent", prediction="v")
        )
    except ValueError as exc:
        assert "latent_head" in str(exc)
    else:
        raise AssertionError("v without a latent head should fail")
