# CPU scientific interfaces

This slice of `robust_mm` exposes the thesis task metrics, training-only fitting roles, raw-sample availability and seeded text perturbations. The example uses three invented score rows, ten invented role records and four words. The split name `test` in the example selects the mathematical scoring basis; it does not load test observations.

## Choose the input you have

The base example checks metrics and fitting-role rules. The four installed fusion examples below use invented CPU FP32 inputs. Availability is Boolean in image–text order, with at least one branch present per observation.

| Interface | Supplied inputs | What to inspect |
|---|---|---|
| [Ordinary Late Fusion](late-fusion.md) | Raw branch logits and availability | The task-specific probability combination and its native returned scores. The Fashion H4 matched Late control averaged available raw-logit softmax probabilities without using temperatures. |
| [Ordinary Early Fusion](early-fusion.md) | Supplied 2,048-wide image and 768-wide text features and availability | Two masked projections plus two availability bits feed the 514-input classifier. The MM-IMDb H4 matched Early head used 512 inputs. |
| [Ordinary gated multimodal unit](gmu.md) | Supplied image and text features at the same encoder widths and availability | Featurewise gates, availability-normalized weights and hidden-state contributions. Under single-branch FP32 saturation the historical denominator can be zero. |
| [Original full-feature Adaptive Fusion](adaptive-fusion.md) | Two **post-mask** 256-wide branch projections, raw auxiliary logits from the same producer, availability and two fixed branch temperatures | Calibrated probabilities supply evidence to the gate. The weighted projections feed the classifier. Extreme affine values can overflow FP32. |

The [GMU](gmu.md) and [Adaptive](adaptive-fusion.md) guides describe their distinct numerical boundaries. Check native scores for finiteness before assigning decisions. The synthetic probes give no frequency estimate for trained models. A gate weight alone cannot establish reliability or causal modality importance.

Each example begins at the stated input boundary. A synthetic state round trip checks tensor loading within that implementation. Restoring a historical selection requires the actual state and authenticated producer, calibration, label and input bindings. The N24News matched GMU used frozen producer projections and a separate fitting role. Contrastive Early Fusion training and the replacement-encoder Fashion implementation also have separate protocols. Branch temperatures were fitted on a training-only role. MM-IMDb decision thresholds were selected on outer validation and frozen for test evaluation.

## Install and try the example

The following commands target **Windows x86-64 with CPython 3.12**. Start in the repository root with fresh, unused sibling paths. Copy the build source and create the environment outside the checkout: pip may create build metadata alongside its input. Leave the strict aggregate inventory intact.

```text
python -I -B -c "import shutil; shutil.copytree('scientific', '../science-src')"
python -I -B -m venv ../science-env
../science-env/Scripts/python -I -B -m pip install -c ../science-src/constraints.txt ../science-src
../science-env/Scripts/python -I -B -m robust_mm.example
../science-env/Scripts/python -I -B -m unittest discover -s ../science-src/tests -v
```

Installation requires compatible wheels from an available package index or a local wheelhouse. Our installation check used only local wheels; build isolation requires setuptools 81.0.0. The base example runs without scientific data, model weights, Torch or a GPU. All four fusion examples share the optional [CPU Torch wheel lock](../scientific/late-fusion-windows-cpu.txt). The tested combination was CPython 3.12.7 and PyTorch 2.11.0+cpu on Windows x86-64. The [base constraints](../scientific/constraints.txt) also apply to the two statistical command modes. The [separate plotting requirements](../figures/requirements.txt) apply only to rebuilding the two figures. On other platforms, interpreter paths and binary wheel availability differ; this package has not been tested there. The standard-library [aggregate replay](reproduction.md) remains available without installation.

The example prints text-only availability, the prefix `one two`, and 7 head / 1 temperature / 2 gate fitting records. With true classes 0, 0, 1 and predicted classes 0, 1, 1, accuracy is 2/3. Each active class has F1 of 2/3. Dividing their summed F1 by 120 yields 0.011111 on the Fashion test basis; dividing by 142 yields 0.009390 on the full output basis.

| Interface | Contract exercised |
|---|---|
| `robust_mm.evaluation.task_metrics` | Fashion single-label argmax, 142 outputs and frozen represented-class bases (132 validation, 120 test); N24News ordered 24 classes; MM-IMDb ordered 23-label projection with sigmoid, inclusive probability threshold, Macro-F1, micro-F1 and mean average precision. Validation threshold selection retains the first best value in the supplied grid. Evaluation consumes an explicit frozen threshold. |
| `robust_mm.training.roles` | Deterministic group-safe assignment from an already frozen outer-training population. The assignment seed is 42 independently of fitting seed. Head, temperature and gate targets are 70%, 10% and 20%. Atomic groups can prevent exact target counts. The caller must supply the correct population and split digest. |
| `robust_mm.data.schema` | Raw records carry actual Boolean availability in image–text order. Empty but available text differs from absent text. A supervised record requires at least one available input and a reference for each available modality. The [ordinary Early Fusion interface](early-fusion.md) accepts batched feature tensors with the same mask order. The [ordinary GMU example](gmu.md) shows how the same mask affects a vector gate. The [Adaptive example](adaptive-fusion.md) begins with two projected representations and raw auxiliary logits and exposes calibrated evidence and learned weights. |
| `robust_mm.data.corruption_manifest` and `text_corruptions` | Derive the per-observation seed from the stable identity, family, severity and global seed. Raw whitespace-token deletion uses NumPy PCG64; truncation keeps a prefix. Both precede tokenization. The installed package includes the frozen text configuration and still accepts explicit paths in the configuration loader. |

The algorithms come from scientific Git revision `214e6e6c89f2c33782a8a7dc5056752be596dd2b`. The package includes the raw-record and seed-derivation parts of the larger source modules. It locates the default text configuration beside the installed implementation. The [experimental input and feature sources](../experimental/original/INPUTS_AND_FEATURES.md) include dataset adapters, perturbation and donor-generation rules, and encoders. These sources use a separate import root from the installed examples. Historical execution requires the original resource bindings, including realized donor manifests and model states. Synthetic contract checks cannot establish compatibility with a particular private checkpoint or confirm the provenance of a caller’s ordered arrays.

For a complete final-analysis panel, the new `robust_mm.training.roster.validate_final_seed_order` helper checks the frozen fitting-seed order 101, 211, 307, 401, 503. It rejects a developmental substitute, reordered panel or missing fit. It is separate from the seed-42 role assignment and corruption-seed derivation.

The package version identifies the tested CPU interfaces. See the attribution guide for source credits and reuse terms. [Data and attribution](data-and-attribution.md)

