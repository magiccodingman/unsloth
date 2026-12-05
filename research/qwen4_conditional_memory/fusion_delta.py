"""Reversible low-rank updates local to the PLE key and value projections."""
from contextlib import contextmanager
from math import sqrt

import torch


class ProjectionDelta(torch.nn.Module):
    def __init__(self, input_size, output_size, rank, device):
        super().__init__()
        if rank < 1:
            raise ValueError('Projection rank must be positive')
        self.down = torch.nn.Parameter(torch.empty(rank, input_size, device=device, dtype=torch.float32))
        self.up = torch.nn.Parameter(torch.zeros(output_size, rank, device=device, dtype=torch.float32))
        torch.nn.init.uniform_(self.down, -1/sqrt(input_size), 1/sqrt(input_size))

    def forward(self, layer, inputs, output):
        inputs = inputs[0].to(self.down.dtype)
        change = torch.nn.functional.linear(torch.nn.functional.linear(inputs, self.down), self.up)
        return output + change.to(output.dtype)


class FusionDelta(torch.nn.Module):
    def __init__(self, model, rank):
        super().__init__()
        matches = [module for name,module in model.named_modules()
                   if name.endswith('.ple') and hasattr(module,'ple_embedding')]
        if len(matches)!=1:
            raise ValueError(f'Expected one native Qwen4 PLE, found {len(matches)}')
        self.projections = {name:getattr(matches[0],name) for name in ('key_proj','value_proj')}
        self.delta = torch.nn.ModuleDict({
            name:ProjectionDelta(layer.in_features,layer.out_features,rank,layer.weight.device)
            for name,layer in self.projections.items()
        })

    @contextmanager
    def attached(self):
        handles=[]
        try:
            for name,layer in self.projections.items():
                handles.append(layer.register_forward_hook(self.delta[name]))
            yield self
        finally:
            for handle in handles:
                handle.remove()
