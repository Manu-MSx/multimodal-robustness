# Ordinary Late Fusion on invented branch logits

The interface starts after the image and text classifiers have each produced a score for every class. A caller supplies both tensors in the same class order and a Boolean mask with columns **image, text**. Both present gives weights (½, ½). A single available branch receives weight one, regardless of the other branch's confidence. The combiner has no fitted parameters.

### Run the CPU example

The tested environment is Windows x86-64, CPython 3.12.7 and PyTorch 2.11.0+cpu. Start by following the [base CPU installation](scientific-interfaces.md#install-and-try-the-example), including its sibling source copy and disposable environment. From the checkout root run:

```text
../science-env/Scripts/python -I -B -m pip install --only-binary=:all: --require-hashes -r ../science-src/late-fusion-windows-cpu.txt
../science-env/Scripts/python -I -B -m robust_mm.late_fusion_example
../science-env/Scripts/python -I -B -m unittest discover -s ../science-src/tests -p test_late_fusion.py -v
```

The [wheel requirements](../scientific/late-fusion-windows-cpu.txt) pin the tested CPU distribution and its dependencies by version and hash. An offline installation can use a local wheelhouse with these exact files. PyTorch is optional for the base package. The aggregate readers retain their separate environments.

The invented news rows predict classes `[7, 2, 7]` for both present, image only and text only. The invented film selects label `[1]` at the explicitly supplied threshold 0.6. Class indices and scores in this example are synthetic.

### Input and score conventions

Import `combine_logits` from `robust_mm.models.late_fusion` and call `combine_logits(image_logits, text_logits, availability_mask, dataset="mmimdb")`, for example. Both branch tensors must be finite, dense CPU FP32 arrays of shape `[batch, classes]`. The batch must be nonempty and the mask must have shape `[batch, 2]`, with at least one branch present per row. The registered widths are 142 for Fashion, 24 for N24News and 23 for MM-IMDb. The interface checks shape and task identity. A caller remains responsible for class order and row pairing.

| Returned field | Single-label Fashion and N24News | Multilabel MM-IMDb |
|---|---|---|
| `image_probabilities`, `text_probabilities` | Softmax across classes for each branch | Independent sigmoid for each genre and branch |
| `weights`, `fused_probabilities` | Availability-normalized branch weights and their probability average | The same averaging per genre |
| `logits` (native scores) | Log probability mixture via branch log-softmax and log-sum-exp | Log odds from the difference between log mixtures of the positive and negative sigmoid probabilities |
| Decision in the example | Argmax of the native scores | Sigmoid of the native scores, compared inclusively against the supplied threshold |

A zero branch weight contributes negative infinity in log space. The ordinary rule uses no epsilon or probability clamp. For example, a very small FP32 probability can round to zero while its separately computed native log probability remains finite. At the extreme finite limits of FP32, even a log-softmax difference can exceed its representable range. The returned fields preserve the original arithmetic.

The Fashion **matched Late** comparator used a different native-score calculation. It averaged softmax probabilities from available raw branch logits, clamped the result below at 10⁻¹⁵, and took its logarithm. Its probability average used no branch temperatures. In that study the temperatures supplied calibrated reliability features to Adaptive Fusion. Matching class decisions alone cannot verify the native scores. This package implements the ordinary combiner.

The scientific arithmetic is from Mritunjay Singh’s `src/robust_mm/models/late_fusion.py` at revision `214e6e6c89f2c33782a8a7dc5056752be596dd2b` (SHA-256 `b4bbd7aa4fa89e0ad30d6f4357baa3365263efe7341a46df498dbaa5775452dd`). The Python interface validates supplied logits in place of running the original branch heads. Synthetic execution therefore covers fusion of supplied scores. Real checkpoint inference and fitting require the corresponding models, ordered inputs and execution environment. [Data and attribution](data-and-attribution.md)
