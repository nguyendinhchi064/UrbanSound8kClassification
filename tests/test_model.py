import pytest

torch = pytest.importorskip("torch")

from src.model import INPUT_SHAPE_CHW, NUM_CLASSES, UrbanSoundCNN, count_parameters, model_summary


def expected_parameters(n_blocks=4, base_filters=32, convs_per_block=2, fc_hidden=128, in_channels=1):
    """Parameter count worked out by hand: conv weights (no bias), BatchNorm scale/shift, FC weights + bias."""
    total, previous = 0, in_channels
    for i in range(n_blocks):
        out = base_filters * 2 ** i
        for j in range(convs_per_block):
            total += (previous if j == 0 else out) * out * 9 + 2 * out
        previous = out
    return total + previous * fc_hidden + fc_hidden + fc_hidden * NUM_CLASSES + NUM_CLASSES


def test_output_shape():
    model = UrbanSoundCNN().eval()
    assert model(torch.randn(2, *INPUT_SHAPE_CHW)).shape == (2, NUM_CLASSES)


@pytest.mark.parametrize("shape", [(1, 128, 128), (1, 64, 87)])
def test_other_input_sizes(shape):
    model = UrbanSoundCNN(input_shape=shape).eval()
    assert model(torch.randn(3, *shape)).shape == (3, NUM_CLASSES)


@pytest.mark.parametrize("config", [{}, {"convs_per_block": 1}, {"n_blocks": 5, "base_filters": 16}])
def test_parameter_count(config):
    model = UrbanSoundCNN(**config)
    assert count_parameters(model) == expected_parameters(**config)


def test_default_parameter_count():
    assert count_parameters(UrbanSoundCNN()) == 1_206_826


def test_too_many_blocks():
    with pytest.raises(ValueError):
        UrbanSoundCNN(n_blocks=8)


def test_summary_keeps_training_mode():
    model = UrbanSoundCNN().train()
    text = model_summary(model)
    assert model.training
    assert "Total parameters:      1,206,826" in text
    assert f"Output shape:          (1, {NUM_CLASSES})" in text


def test_learns_a_small_batch():
    # Each sample has its own brightness, which survives global average pooling.
    torch.manual_seed(0)
    model = UrbanSoundCNN(base_filters=8, conv_dropout=0, dropout=0)
    levels = torch.arange(8, dtype=torch.float32).view(8, 1, 1, 1) / 8
    x, y = levels + 0.05 * torch.randn(8, *INPUT_SHAPE_CHW), torch.arange(8)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    losses = []
    for _ in range(60):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert losses[-1] < 0.8 * losses[0]
