# Goblin Balanced

An opt-in backend helper for custom Nanbeige LoRA training loops. Import
`core.training.goblin_balanced` from the Studio backend. Existing trainer
and UI defaults remain unchanged. There is no background service.

1. Validate the frozen recipe with `validate_profile`. Check actual target names,
   model revision, rank, adapter scaling, dtype, dropout and single-row input
   in the caller. Only BF16 Nanbeige with 22 physical layers, two passes,
   FP32 rank-eight Q/V adapters and zero dropout was qualified.
2. Use `allocator_budget(free_bytes)` before loading and enforce the returned
   cap through the device allocator. The limit is 22 GiB or free minus 5 GiB,
   whichever is smaller. Monitor total device memory separately and retire
   below 4 GiB free. Sampling cannot prevent every competing allocation.
3. Disable KV caching. After loading the pristine adapter, construct
   `reset = AdapterReset(model)` once. For each independent job call
   `reset.restore(seed)` then construct a fresh optimizer and scheduler.
   Do not reuse models with mutable training buffers, modified base weights,
   merged adapters or changed parameter sets. Reset covers trainable weights,
   gradients and the torch seed only.
4. Before each forward call `configure(model, padded_width, allocator_bytes)`.
   With at least 19 GiB keep activations through width 1024. With 16 to under
   19 GiB keep through 640. Otherwise recompute. Budgets below 14 GiB and
   widths outside 64 to 1216 in multiples of 64 are rejected. Retain
   gradient checkpointing for longer inputs after separate qualification.
5. Compare adapter bytes and training telemetry with a clean process before
   using new hardware or software. Release the process at queue completion.
   To roll back, use the original launcher in a new process.

Run CPU checks from the repository root with
`python -m unittest discover -s studio/backend/tests -p test_goblin_balanced.py`.
