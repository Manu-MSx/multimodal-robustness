# Ordinary gated multimodal unit on supplied features

This example starts with invented image and text features and specifies every model parameter. It shows why the raw gate can stay at 0.5 even when only one branch supplies the classifier’s input.

Follow the [CPU installation instructions](scientific-interfaces.md#install-and-try-the-example), including the external source copy. From the checkout root, use the same [optional CPU wheel lock](../scientific/late-fusion-windows-cpu.txt) as the other tensor examples. The tested environment is Windows x86-64, CPython 3.12.7 and PyTorch 2.11.0+cpu.

```text
../science-env/Scripts/python -I -B -m pip install --only-binary=:all: --require-hashes -r ../science-src/late-fusion-windows-cpu.txt
../science-env/Scripts/python -I -B -m robust_mm.gmu_example
../science-env/Scripts/python -I -B -m unittest discover -s ../science-src/tests -p test_gmu.py -v
```

The [example](../scientific/src/robust_mm/gmu_example.py) supplies both streams, image alone and text alone. In the first row the first two logits are ½ tanh(2) and ½ tanh(1). On a single-branch row the surviving state receives unit weight. Fashion (142 outputs) and N24News (24) predict classes 0, 0 and 1. MM-IMDb (23) selects genres [0, 1], [0] and [1] using a supplied inclusive sigmoid threshold of 0.55.

### Forward and output

Load the installed YAML with `packaged_config(dataset_id)` from `robust_mm.models.gmu_cpu`. Construct `GatedMultimodalUnit(config, seed=17)` from `robust_mm.models.gmu` and call `.eval()`. The example replaces the initialized state with explicit toy tensors. Call `score_features(model, image_features, text_features, availability_mask=mask)` from `gmu_cpu`. The wrapper accepts dense strided CPU FP32 inputs [B,2048] and [B,768], disables autocast and gradients, and checks CPU parameter and target placement. Mask columns are Boolean and ordered image, text. Each row needs at least one available stream. Available input features must be finite. Values confined to an absent stream are discarded before projection. Optional targets undergo the native task-specific validation.

| Returned fields | Interpretation |
|---|---|
| `z_image`, `z_text`, `availability_mask` | Each stream receives an affine projection to 256 coordinates. Absent projected values, including biases, are zeroed. The mask is a separate contiguous copy. |
| `h_image`, `h_text` | Affine transforms and tanh produce the two modality states. A second mask zeros any state response from an absent stream. |
| `gate`, `modality_weights` | The 514 gate inputs are the two masked projections followed by both mask bits. An affine transform and sigmoid produce 256 image-side coefficients g. The model stacks g and 1−g, masks them and divides by their sum at each coordinate. The resulting effective weights have shape [B,2,256]. |
| `image_contribution`, `text_contribution`, `fused`, `logits` | Multiplying each state by its effective weight gives its summand. A final affine layer maps their sum to native task logits. These hidden-vector summands alone cannot measure branch reliability or the effect of removing a modality on a prediction. |

**Numerical boundary.** Single-branch normalization gives unit weight when the surviving raw coefficient is positive. In FP32 a saturated gate can leave that coefficient exactly zero, giving 0/0 and nonfinite scores. Check score finiteness before making decisions. An invented state demonstrates this boundary.

All 54 developmental ordinary-GMU single-branch test cells had finite saved logits and probabilities. All 105 final N24News matched-GMU test cells had finite saved logits. These checks cover classifier outputs. Final ordinary H3 native logits were unavailable. Coordinatewise gate saturation and training-time behavior remain unresolved.

The transformed-state and input-dependent gate formulation is credited to Arevalo, Solorio, Montes-y-Gómez and González, *Gated Multimodal Units for Information Fusion* (ICLR 2017 Workshop Track). The availability-aware implementation is Mritunjay Singh’s `src/robust_mm/models/gmu.py`, revision `214e6e6c89f2c33782a8a7dc5056752be596dd2b`, SHA-256 `4907b52897a42acfbadd5ec8a9169b237390caafdf96c1b6d5e8b5317177de11`. The installed `models.unimodal` subset supplies only the original configuration contract. Encoders, historical fitting and real checkpoint compatibility are outside this example. The N24News matched control started from frozen producer projections and fitted downstream components on a separate role. [Data and attribution](data-and-attribution.md)

