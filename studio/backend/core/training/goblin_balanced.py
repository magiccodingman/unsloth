"""Conservative activation policy for supervised single-row Nanbeige runs."""

GIB = 2**30


def max_retained_width(limit_bytes):
    if limit_bytes < 14 * GIB:
        raise RuntimeError("Insufficient allocator budget for this profile")
    if limit_bytes >= 19 * GIB:
        return 1024
    if limit_bytes >= 16 * GIB:
        return 640
    return 0


def configure(model, width, limit_bytes):
    if width < 64 or width % 64 or width > 1216:
        raise ValueError(f"Unqualified training width {width}. Run a new memory survey.")
    checkpoint = width > max_retained_width(limit_bytes)
    if model.is_gradient_checkpointing != checkpoint:
        if checkpoint:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            model.gradient_checkpointing_disable()
    if model.is_gradient_checkpointing != checkpoint:
        raise RuntimeError("Model did not apply requested checkpoint mode")


def allocator_budget(free_bytes):
    """Compute a process cap before loading weights on a shared device."""
    cap = min(22 * GIB, free_bytes - 5 * GIB)
    max_retained_width(cap)
    return cap


def validate_profile(
    *,
    architecture,
    layers,
    loops,
    vocab,
    dtype,
    rank,
    alpha,
    dropout,
    batch_size,
    adapter_dtype,
    trainable_elements,
):
    """Reject profiles outside the calibrated single-sequence envelope."""
    if (
        architecture,
        layers,
        loops,
        vocab,
        dtype,
        rank,
        alpha,
        dropout,
        batch_size,
        adapter_dtype,
        trainable_elements,
    ) != ("nanbeige", 22, 2, 166144, "bfloat16", 8, 16, 0, 1, "float32", 2342912):
        raise ValueError("Goblin Balanced requires the calibrated Nanbeige LoRA profile")


class AdapterReset:
    """Restore a fixed adapter between jobs. The caller creates a new optimizer per job."""

    def __init__(self, model):
        import torch

        params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if (
            len(params) != 88
            or sum(v.numel() for v in params.values()) != 2342912
            or any(
                v.dtype != torch.float32
                or not any(
                    f".{proj}.lora_{side}.default.weight" in k
                    for proj in ("q_proj", "v_proj")
                    for side in ("A", "B")
                )
                for k, v in params.items()
            )
        ):
            raise ValueError("Unexpected trainable adapter")
        self.model = model
        self.parameters = params
        self.initial = {k: v.detach().clone() for k, v in params.items()}

    def restore(self, seed):
        import torch

        current = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        if current.keys() != self.parameters.keys() or any(
            current[k] is not p for k, p in self.parameters.items()
        ):
            raise RuntimeError("Trainable parameters changed between jobs")
        self.model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for key, parameter in current.items():
                parameter.copy_(self.initial[key])
                if parameter.grad is not None or not torch.equal(parameter, self.initial[key]):
                    raise RuntimeError("Adapter reset failed")
        torch.manual_seed(seed)
