# Qwen4 conditional memory experiment helpers

`RowDelta` attaches to the n-gram embedding as a post-forward hook. It updates
only explicitly named global rows, works after the native precision/scaling
step, and stores trainable deltas in FP32. The base table and model weights
remain untouched. Save this module's own state dictionary to restore an
experimental delta. Remove the hook to recover the original path. Keep it on the
same device as the experiment's input embeddings.

`checkpoint_reader()` is an opt-in, scoped reader override for Transformers
5.26's safetensors load. Set `QWEN4_CHECKPOINT_READER=pread` to substitute
safetensors' direct reads for its default CPU-backed private mappings. Use
synchronous loading with `HF_DEACTIVATE_ASYNC_LOAD=1`. This leaves Unsloth Zoo's
independent frozen n-gram store unchanged. It avoids the anonymous page growth
observed on the tested R9700 (gfx1201), ROCm 7.2, and BF16-derived NF4 checkpoint
when copying from the large private model shard maps. It is only intended for a
single isolated loader process. The override restores the original reader when
the call exits.

The offline qualification disables optional Hub kernels (`USE_HUB_KERNELS=0`,
`use_kernels=False`). Scoped row hooks are external trainables, so turn off
Unsloth's frozen-prefix skipping when needed to keep their gradient path active.
Neither helper changes normal model loading or training unless explicitly used.

`FusionDelta` attaches reversible FP32 low-rank updates to the native PLE
key and value projections. It registers only its own trainable state and
preserves the native projection implementation, including quantized base
weights. Use its `attached()` context during a forward pass, and combine
with the separate selected-row hook for a memory-plus-fusion arm. Its
zero update, gradient isolation, and removal were verified on a synthetic
CPU module. Qualification on the actual quantized checkpoint is pending.

### Matched backbone low-rank control

The acquisition follow-up used conventional FP32 low-rank deltas on native
query and output projections, applied after the original projection. This
preserves native dispatch. In the qualified NF4 setup, the PEFT wrapper
changed the longer witness at zero initialization while its disabled state
restored equality. The comparison instead used the same projection targets,
rank two, and alpha four through removable hooks. The native control matched
both frozen witnesses at initialization, and training, save/reload, and
removal were checked on one AMD Radeon PRO AI R9700. Its state dictionary is
a research format and needs the same topology and attachment path.

### Architecture-specific memory editing

The acquisition experiment optimized a shared, bounded temporary offset at
real PLE outputs over multiple educational prompts. It then fit persistent
native-row deltas through the frozen attention and gated/convolved PLE
using completion loss, activation matching, and a capped reuse penalty.
The experiment compares raw representation MSE with MSE normalized by the
target offset mean-square. It does not substitute the additive closed-form
EngramEdit solve for Qwen4's gated architecture. Both paths completed on the
single authorized R9700 and had exact removal and reload at the measured
witnesses. See the separate research chapter for practical transfer and
retention tradeoffs before choosing a recipe.

The educational-sufficiency experiments use `dose_schedule.py` to share a
repeatable example order across adapter types. The schedule counts supervised
tokens and assigns each milestone to a complete example update. The same
encoded curriculum and seed give matching exposure boundaries while preserving
one optimizer state across checkpoints.

### Fixed-budget technical support selection

`technical_support.select` compares the historical native-row ranking against a technical-span ranking over the same training-only trace. Positions contain the native address arrays for each prediction. The supervised index is the first address position which predicts a supervised token. Marked indexes are relative to that position. The policy pins a caller-specified prefix of the historical ranking, then fills the remaining slots by annotated technical occurrence and historical weighted frequency. Both exclude the historical chat header rows. The returned coverage distinguishes reached positions from selected lookup occurrences.

Trace capture and annotation linking use the pinned Qwen4 tokenizer and model address mapper. Compute support from locked training records only. The targeted closure campaign uses 2,560 rows and retains the top 1,920 as anchors.
