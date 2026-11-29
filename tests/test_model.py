import pytest
import torch

from model import UNet


def test_unet_outputs_and_identity_initialisation():
    model = UNet()
    cloudy_and_radar = torch.randn(2, 15, 32, 32)

    correction, cloud_logits = model(cloudy_and_radar)

    assert correction.shape == (2, 13, 32, 32)
    assert cloud_logits.shape == (2, 1, 32, 32)
    assert torch.equal(correction, torch.zeros_like(correction))
    assert torch.isfinite(cloud_logits).all()


def test_unet_has_expected_parameter_scale():
    model = UNet()
    parameters = sum(parameter.numel() for parameter in model.parameters())

    # Guards against accidentally implementing the stale 65M-parameter design
    # or a materially smaller smoke-test network as the project default.
    assert 10_000_000 < parameters < 12_000_000


def test_unet_correction_and_cloud_head_receive_gradients():
    model = UNet()
    x = torch.randn(1, 15, 32, 32)
    correction, cloud_logits = model(x)
    (correction.square().mean() + cloud_logits.square().mean()).backward()

    assert model.correction_head.weight.grad is not None
    assert model.cloud_head.weight.grad is not None
    assert torch.isfinite(model.correction_head.weight.grad).all()
    assert torch.isfinite(model.cloud_head.weight.grad).all()


@pytest.mark.parametrize(
    "shape, message",
    [
        ((1, 14, 32, 32), "input channels"),
        ((1, 15, 30, 32), "divisible by 16"),
        ((15, 32, 32), "4D"),
    ],
)
def test_unet_rejects_invalid_inputs(shape, message):
    model = UNet()

    with pytest.raises(ValueError, match=message):
        model(torch.randn(*shape))
