# Ordinary Early Fusion on supplied features

This CPU example shows how missing inputs affect a classifier that learns from image and text features together. It supplies invented features and explicit weights for every layer.

| Dataset | Native output per row | Decision in the example |
|---|---|---|
| Fashion | 142 logits | Class with the highest logit |
| N24News | 24 logits | Class with the highest logit |
| MM-IMDb | 23 genre logits | Genres with sigmoid probability ≥ 0.7, a synthetic threshold |

Follow the [base CPU installation](scientific-interfaces.md#install-and-try-the-example), including its sibling source copy. From the checkout root, use the same [optional CPU wheel lock](../scientific/late-fusion-windows-cpu.txt) as for Late Fusion. The tested platform is Windows x86-64 with CPython 3.12.7 and PyTorch 2.11.0+cpu.

```text
../science-env/Scripts/python -I -B -m pip install --only-binary=:all: --require-hashes -r ../science-src/late-fusion-windows-cpu.txt
../science-env/Scripts/python -I -B -m robust_mm.early_fusion_example
../science-env/Scripts/python -I -B -m unittest discover -s ../science-src/tests -p test_early_fusion.py -v
```

The example keeps both inputs in row one, only the image in row two and only the text in row three. For every dataset the first two logits are respectively `[2, 1]`, `[2, 0]` and `[0, 1]`. All other logits are zero. Fashion and N24News therefore predict classes 0, 0 and 1. The invented films select genres [0, 1], [0] and [1].

### Feature and score contract

Load the installed architecture with `packaged_config(dataset_id)` from `robust_mm.models.early_cpu`. Construct `EarlyFusionClassifier(config, seed=17)` from `robust_mm.models.early_fusion` and use `.eval()`. The constructor initializes weights. The [example](../scientific/src/robust_mm/early_fusion_example.py) replaces all of them with its toy state.

Call `score_features(model, image_features, text_features, availability_mask=mask)` from `early_cpu`. Image and text tensors must contain finite values with shapes [B, 2048] and [B, 768], in corresponding row order. The wrapper requires dense CPU FP32 features and parameters and disables autocast and gradients for scoring. The Boolean mask is [B, 2] in image, text order. Every row must have at least one available input. Optional targets undergo the historical task-specific validation and do not enter the classifier.

Separate affine layers project both inputs to 256 columns each. The model then zeros each absent projection, including its bias. It concatenates the two masked projections and both availability bits. Those bits distinguish an available zero projection from an absent stream. An affine 514-to-256 layer, ReLU and a final affine layer produce raw task logits. There is no normalization or dropout. Inspect `z_image`, `z_text`, `fused`, `logits` and the copied `availability_mask` on the output. The caller supplies features in the expected representation space and retains responsibility for row and label identity.

The classifier, strict configuration loader, representation mask and [model configuration](../scientific/src/robust_mm/models/early_fusion.yaml) come from Mritunjay Singh’s scientific revision `214e6e6c89f2c33782a8a7dc5056752be596dd2b`. The original classifier file has SHA-256 `a6de364a61398e73670914d52c6cff5c5abd0c422c1cc95cf9d86c2de6c12d09`. The package takes the two feature widths from the encoder definitions and can run without importing either encoder. The CPU wrapper and invented example are additions.

This demonstrates the ordinary feature-to-logit path. The MM-IMDb matched control used a 512-input head. Alignment-specific fitting involved an auxiliary objective, and the Fashion replacement-encoder study had a separate implementation. Those variants, learned checkpoint compatibility, feature extraction and fitting remain outside this demonstration. [Data and attribution](data-and-attribution.md)

