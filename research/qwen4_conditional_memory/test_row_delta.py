import torch
from row_delta import RowDelta


def test_zero_parity_and_sparse_updates():
    base = torch.nn.Embedding(12, 3).requires_grad_(False)
    ids = torch.tensor([[2, 5, 7, 2]])
    expected = base(ids)
    delta = RowDelta(torch.tensor([7, 2, 7]), 3)
    hook = base.register_forward_hook(delta)
    assert torch.equal(base(ids), expected)
    base(ids).sum().backward()
    assert torch.equal(delta.delta.grad, torch.tensor([[2.] * 3, [1.] * 3]))
    assert base.weight.grad is None
    torch.optim.SGD(delta.parameters(), lr=1.0).step()
    torch.testing.assert_close(base(ids)[0, 1], expected[0, 1])
    assert not torch.equal(base(ids)[0, 0], expected[0, 0])
    hook.remove()
    assert torch.equal(base(ids), expected)


if __name__ == "__main__":
    test_zero_parity_and_sparse_updates()
