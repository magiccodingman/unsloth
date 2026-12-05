"""Differentiable target fitting through the real Qwen4 gated memory fusion."""
from contextlib import contextmanager
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F


@contextmanager
def observe(module, fn):
    handle=module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def positions_for_example(boundary, anchor_width):
    if boundary <= 0 or anchor_width <= 0:
        raise ValueError('Expected positive supervised boundary and anchor width')
    return slice(max(0,boundary-anchor_width),boundary)


def train_target(model, ple, examples, *, width=4, steps=8, lr=.002, norm_fraction=.12):
    """Fit one shared continuous PLE output offset over training examples in a concept."""
    if not examples or steps<1:
        raise ValueError('Expected examples and positive step count')
    first_ids,_,first_anchor_end=examples[0]
    baseline=[]
    with observe(ple,lambda _,__,y: baseline.append(y.detach())):
        with torch.no_grad():
            model(input_ids=first_ids[:,:-1],use_cache=False,logits_to_keep=1)
    anchor_scale=baseline[0][:,positions_for_example(first_anchor_end,width)].float().square().mean().sqrt()
    delta=torch.nn.Parameter(torch.zeros(baseline[0].shape[-1],device=first_ids.device,dtype=torch.float32))
    optimizer=torch.optim.AdamW([delta],lr=lr,weight_decay=0)
    active=[]
    def perturb(_,__,value):
        mask=torch.zeros(value.shape[1],device=value.device,dtype=value.dtype)
        mask[active[0]]=1
        return value+mask[None,:,None]*delta.to(value.dtype)[None,None,:]
    losses=[]
    with observe(ple,perturb):
        for step in range(steps):
            ids,boundary,anchor_end=examples[step%len(examples)]
            active[:]=[positions_for_example(anchor_end,width)]
            target_tokens=ids.shape[1]-boundary
            optimizer.zero_grad(set_to_none=True)
            out=model(input_ids=ids[:,:-1],use_cache=False,logits_to_keep=target_tokens)
            loss=F.cross_entropy(out.logits[0].float(),ids[0,boundary:])
            penalty=(delta.square().mean()/(anchor_scale.square()+1e-8))
            (loss + .01*penalty).backward()
            torch.nn.utils.clip_grad_norm_([delta],1,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                rms=delta.square().mean().sqrt()
                delta.mul_((norm_fraction*anchor_scale/(rms+1e-12)).clamp(max=1))
            losses.append(float(loss.detach()))
    return delta.detach(),losses


def fit_rows_to_targets(model, ple, examples, row_delta, row_reuse, *,
                        epochs=2, lr=.003, width=4, beta=.1, ridge=.01, normalize_repr=False,
                        order_seed=None):
    """Fit shared physical row values against target PLE activations and next tokens.

    Each example contains (ids, completion boundary, user anchor end, target continuous offset).
    Call with the persistent row hook temporarily detached initially. Return a
    training ledger and leave the saved pretrained weights frozen. A supplied
    order seed uses the same per-epoch shuffle as the hard-target comparator.
    """
    if not examples:
        raise ValueError('Expected training examples for row allocation')
    table,=(module for name,module in model.named_modules()
            if name.endswith('ple_embedding.ngram_embedding'))
    if row_reuse.shape != row_delta.row_ids.shape:
        raise ValueError('Reuse weights must align with sorted row IDs')
    desired=[]
    scales=[]
    captures=[]
    with observe(ple,lambda _,__,y: captures.append(y)), torch.no_grad():
        for ids,_,anchor_end,target in examples:
            captures.clear()
            model(input_ids=ids[:,:-1],use_cache=False,logits_to_keep=1)
            baseline,=captures
            desired.append(baseline[:,positions_for_example(anchor_end,width)].float()+target)
            scales.append(target.float().square().mean().clamp_min(1e-10) if normalize_repr else 1.)
    optimizer=torch.optim.AdamW(row_delta.parameters(),lr=lr,weight_decay=0)
    weights=torch.log1p(row_reuse.float()).clamp(max=8).to(row_delta.delta.device)+1
    ledger=[]
    order = Random(order_seed) if order_seed is not None else None
    with observe(table,row_delta), observe(ple,lambda _,__,y: captures.append(y)):
        for epoch in range(epochs):
            indices=list(range(len(examples)))
            if order is not None:
                order.shuffle(indices)
            for index in indices:
                ids,boundary,anchor_end,_ = examples[index]
                target,scale = desired[index],scales[index]
                started=monotonic()
                captures.clear()
                optimizer.zero_grad(set_to_none=True)
                out=model(input_ids=ids[:,:-1],use_cache=False,logits_to_keep=ids.shape[1]-boundary)
                live,=captures
                xent=F.cross_entropy(out.logits[0].float(),ids[0,boundary:])
                repr_loss=F.mse_loss(live[:,positions_for_example(anchor_end,width)].float(),target)
                reuse_loss=(row_delta.delta.square().mean(dim=1)*weights).mean()
                loss=xent+beta*repr_loss/scale+ridge*reuse_loss
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(row_delta.parameters(),1,error_if_nonfinite=True)
                optimizer.step()
                ledger.append(dict(epoch=epoch+1,example_index=index,loss=float(loss.detach()),xent=float(xent.detach()),
                                   representation=float(repr_loss.detach()),
                                   representation_scaled=float(repr_loss.detach()/scale),reuse=float(reuse_loss.detach()),grad_norm=float(norm),
                                   seconds=monotonic()-started,input_tokens=ids.numel()-1,
                                   target_tokens=ids.numel()-boundary,
                                   peak_vram_bytes=torch.cuda.max_memory_reserved() if ids.is_cuda else 0))
    return ledger
