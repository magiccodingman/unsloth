"""Low-rank query/output projection updates that preserve native forward dispatch."""
from contextlib import contextmanager
import re

import torch

if __package__:
    from .fusion_delta import ProjectionDelta
else:
    from fusion_delta import ProjectionDelta


class ScaledProjectionDelta(ProjectionDelta):
    def forward(self, layer, inputs, output):
        inputs=inputs[0].to(self.down.dtype)
        change=torch.nn.functional.linear(torch.nn.functional.linear(inputs,self.down),self.up)
        return output + (2*change).to(output.dtype)


class BackboneDelta(torch.nn.Module):
    def __init__(self, model, rank):
        super().__init__()
        self.sites={name:module for name,module in model.named_modules()
                    if re.search(r'\.layers\.\d+\.self_attn\.(?:o_proj|q_proj)$',name)
                    and isinstance(module,torch.nn.Linear)}
        if not self.sites:
            raise ValueError('No supported native attention projection targets')
        self.deltas=torch.nn.ModuleList([ScaledProjectionDelta(
            layer.in_features,layer.out_features,rank,layer.weight.device) for layer in self.sites.values()])

    @contextmanager
    def attached(self):
        handles=[]
        try:
            for layer,delta in zip(self.sites.values(),self.deltas,strict=True):
                handles.append(layer.register_forward_hook(delta))
            yield self
        finally:
            for handle in handles:
                handle.remove()
