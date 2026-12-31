import pytest

torch = pytest.importorskip("torch")

from loopguard.unlikelihood import repair_loss, repeat_mask, unlikelihood_loss  # noqa: E402


def test_matches_the_formula():
    logits, tokens = torch.randn(6, 10), torch.randint(10, (6,))
    mask = torch.tensor([0, 1, 1, 0, 0, 1], dtype=torch.bool)
    p = logits.softmax(-1).gather(-1, tokens[:, None])[:, 0]
    assert torch.allclose(unlikelihood_loss(logits, tokens, mask), -(1 - p[mask]).log().mean())


def test_gradient_survives_total_certainty():
    """The naive log(1 - p) gives infinity here, just when the penalty is needed most."""
    logits = torch.tensor([[200.0, 0.0, 0.0]], requires_grad=True)
    loss = unlikelihood_loss(logits, torch.tensor([0]), torch.tensor([True]))
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[0, 0] == pytest.approx(1.0)


def test_only_masked_positions_get_a_gradient():
    logits = torch.randn(4, 5, requires_grad=True)
    unlikelihood_loss(logits, torch.zeros(4, dtype=torch.long), repeat_mask(4, 2, 1)).backward()
    assert logits.grad.abs().sum(-1).nonzero().flatten().tolist() == [2]


def test_alpha_zero_is_plain_cross_entropy():
    good, bad = torch.randn(2, 3, 7), torch.randn(1, 3, 7)
    target = torch.randint(7, (2, 3))
    mask = torch.ones(1, 3, dtype=torch.bool)
    wrong = torch.zeros(1, 3, dtype=torch.long)
    expected = torch.nn.functional.cross_entropy(good.flatten(0, 1), target.flatten())
    assert torch.allclose(repair_loss(good, target, bad, wrong, mask, alpha=0.0), expected)


def test_masks():
    assert repeat_mask(6, 2, 3).tolist() == [False, False, True, True, True, False]
    assert repeat_mask(4, 3, 9).tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="inside"):
        repeat_mask(4, 4, 1)
    with pytest.raises(ValueError, match="no tokens"):
        unlikelihood_loss(torch.zeros(1, 2), torch.zeros(1).long(), torch.tensor([False]))
