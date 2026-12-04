"""Sparse additive adaptation of retrieved Qwen4 n-gram rows."""

import torch


class RowDelta(torch.nn.Module):
    """Keep a compact FP32 parameter and add it after the frozen lookup."""

    def __init__(self, row_ids: torch.Tensor, width: int):
        super().__init__()
        if row_ids.ndim != 1:
            raise ValueError("Expected a one-dimensional row ID tensor")
        rows = torch.unique(row_ids.detach().to(torch.long), sorted=True)
        if not rows.numel() or rows[0] < 0 or width <= 0:
            raise ValueError("Expected nonempty, nonnegative row IDs and a positive width")
        self.register_buffer("row_ids", rows)
        self.delta = torch.nn.Parameter(torch.zeros((rows.numel(), width), device=rows.device))

    def forward(self, embedding, inputs, result):
        ids = inputs[0].to(self.row_ids.device)
        positions = torch.searchsorted(self.row_ids, ids).clamp_max(self.row_ids.numel() - 1)
        selected = self.row_ids[positions].eq(ids)
        update = torch.where(selected[..., None], self.delta[positions], 0)
        return result + update.to(device=result.device, dtype=result.dtype)
