import torch

from wink.models import ImageModelConfig, build_model
from wink.modules.rope import RowGyRoPE


def test_row_gyrope_shape_and_grad():
    rope = RowGyRoPE(head_size=4, n_head=2, level=1)
    x = torch.randn(2, 2, 4, 4, 1, dtype=torch.complex64)
    positions = torch.tensor([0, 0, 1, 1])
    out = rope(x, positions)
    assert out.shape == x.shape
    out.abs().square().mean().backward()
    assert rope.theta.grad is not None
    assert rope.axis_params.grad is not None


def test_rat_row_rope_forward_and_backward():
    cfg = ImageModelConfig(
        level=1,
        image_size=8,
        in_channels=1,
        patch_size=4,
        n_head=2,
        n_embd=8,
        n_layer=1,
        pos_embed="row_rope",
    )
    model = build_model("rat", cfg)
    x = torch.randn(2, 1, 8, 8)
    out = model(x, torch.tensor([0, 7]))
    assert out.shape == x.shape
    out.square().mean().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_rat_row_rope_supports_64_patch_cifar_window():
    cfg = ImageModelConfig(
        level=1,
        image_size=32,
        in_channels=3,
        patch_size=4,
        n_head=1,
        n_embd=4,
        n_layer=1,
        pos_embed="row_rope",
    )
    model = build_model("rat", cfg).eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x, torch.tensor([0]))
    assert out.shape == x.shape


def test_hyper_two_axis_rope_forward_backward():
    cfg = ImageModelConfig(
        level=1,
        image_size=32,
        in_channels=3,
        patch_size=4,
        n_head=4,
        n_embd=8,
        n_layer=1,
        num_classes=10,
        pos_embed="rope2d",
    )
    model = build_model("hyper", cfg)
    x = torch.randn(2, 3, 32, 32)
    out = model(x, torch.tensor([0, 10]), torch.tensor([1, 2]))
    assert out.shape == x.shape
    out.square().mean().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
