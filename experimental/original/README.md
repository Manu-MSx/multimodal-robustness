# How the final H1 and H3 experiments were run

H1 asked whether robust training mitigates damage to image–text classifiers. H3 compared prediction changes after removing a modality under clean and corrupted inputs. This directory contains Mritunjay Singh’s original experimental source for the five-seed extension in Fashion, MM-IMDb and N24News, from scientific revision `214e6e6c89f2c33782a8a7dc5056752be596dd2b`. The [source index](manifests/source_bindings.json) identifies the ten files by path, Git blob and SHA-256. Their original relative paths and identifiers are preserved. The [packaged CPU interfaces](../../docs/scientific-interfaces.md) have a separate, synthetic scope.

## Check the fit and evaluation design

From the repository root, with Python 3.11 or later:

```text
python -I -S -B experimental/original/inspect_final_design.py
```

The command verifies the release inventory, runs the original training protocol and context builders in memory, then calls the original validation and held-out logical-ID functions. It compares all ordered fit and condition keys with expectations derived from the [fit-design manifest](manifests/final_fit_design.csv). Each parent inventory row already contains its fitting role and label-space identity. The projection preserves them after matching dataset, role-manifest identity and ordered label-space identity to the trainer constants. The eight columns describe fits. They contain no individual memberships. The provenance index gives separate parent and derivative digests.

| Checked design | Interpretation |
|---|---|
| 60 new fits and 15 reused clean Late producers | Each of three datasets and five seeds (101, 211, 307, 401, 503) supplies four new fits and one reuse. Fifteen clean Early fits serve both hypotheses. |
| H1: 60 arms × 21 conditions = 1,260 cells per split | Early and ordinary Late, each under clean and robust-mixed training. The clean Late arm uses the reused joint producer. |
| H3: 30 arms × 16 conditions = 480 records per split | Clean-trained Early and GMU evaluated on clean plus 15 graded conditions. Each record requires an intact state and two removal states, giving 960 removal forwards and 1,440 total forwards in the historical design. |

Validation keys and test keys have separate namespaces. The check constructs these keys without opening either population. No model forwards are performed. The matrix calls text prefix retention “truncation”; the evaluators retain the corresponding explicit input alias. The [results guide](../../docs/reproduction.md) covers the separate arithmetic on stored effects and scores.

## Read the experimental source

The [input and feature guide](INPUTS_AND_FEATURES.md) covers the dataset adapters, transformations, role and condition definitions, frozen encoders and cache dependencies now included. The table identifies the prerequisites beyond the original ten-file fit-design selection; the [input-source map](manifests/input_source_bindings.json) records that edition. The [model and evaluation guide](MODELS_AND_EVALUATION.md) and its [current import map](manifests/model_evaluation_sources.json) cover the downstream sources now included.

Read the four drivers in order. The production paths expect the original project root, working `src/robust_mm` package and its configuration tree, plus the study-specific resources below. Running the offline design check requires only the standard library. The historical commands that write caches, train models, freeze selections or score products require a different environment and have not been tested from this subset.

| Source | Included dependencies and purpose | Additional historical prerequisites |
|---|---|---|
| [Feature-cache driver](results/final_h1_h3/packet062b/packet062b_cache_production.py) | Uses the role contract and checks cache identities before use. | Dynamically opens `results/final_training_resources/packet060a_production.py`. Uses the original config paths, dataset/schema, conflict/corruption and encoder cache/extraction modules, Pillow, NumPy, PyArrow, Torch, torchvision and Transformers. Requires original inputs, frozen encoder assets, role and condition manifests and the hosted scratch layout for production. |
| [Training driver](results/final_h1_h3/packet062b/packet062b_training.py) | Loads the cache driver's canonicalization by file path and uses the included regimes, roles and shared trainer. Its metadata functions supply the design check. | Production uses config loader/schema, run registry, encoder cache, original Early/Late/GMU and unimodal model sources, per-model YAML, training regimes, NumPy, pandas, PyArrow and Torch. Its dependency record also names the final-seed producer and training-resource sources. Requires feature banks, training roles and compatible checkpoints for reuse. |
| [Validation and freeze](results/final_h1_h3/packet062b/packet062b_validation.py) | Dynamically opens the included training driver. Binds validation selection, MM-IMDb thresholds and paired contexts before held-out evaluation. | Also dynamically opens `results/stress_tests/packet049_validation_driver.py`. Needs schema and contribution code, Torch, pandas with Parquet support, original validation features/conditions, selections and role records. |
| [Held-out evaluation](results/final_h1_h3/packet062b/packet062b_heldout.py) | Dynamically opens the included validation driver and constructs separate test keys. Requires a compatible validation freeze before resolving held-out inputs. | Uses the same included stress driver, schema/contribution implementation, Torch and pandas with Parquet support. Test features, condition and donor realizations, decisions frozen on validation and selected states are controlled inputs. |
| [Shared trainer](src/robust_mm/training/trainer.py) | Uses the included checkpoints, role and task-metric code to optimize and track selections. | Config schema, run registry, model/optimizer, NumPy, pandas, Torch, compatible role data and run directories. |
| [Checkpoints](src/robust_mm/training/checkpoints.py) | Describes state, compatibility checks and restoration. | Config loader/schema, registry, NumPy, Torch and compatible serialized states. |
| [Regime definitions](src/robust_mm/training/regimes.py) | Defines clean and robust training mixtures and ordering. | Config paths, image and text corruption implementations, PyYAML, training-regime YAML and role-specific examples. |
| [Training roles](src/robust_mm/training/roles.py) | Standard-library assignment, disjointness and manifest checks. | Actual assignments require the frozen training population and split bindings. |
| [Task metrics](src/robust_mm/evaluation/task_metrics.py) | Original classification metrics and multilabel threshold policy. | NumPy, scikit-learn and role-appropriate targets and scores. Branch temperatures use the training-only temperature role. MM-IMDb thresholds are selected on outer validation and frozen for test. |
| [Final principal matrix](configs/experiments/final_matrix.yaml) | Binds seeds, condition order and the wider principal design, including H4. | Referenced scientific manifests, configurations, producer states and role-specific inputs. H1/H3 head fitting uses the trainer's head-fit protocol; the matrix's H4 gate-fitting settings apply to a different experiment. |

The historical [software and access notes](../../docs/reproduction.md#resource-and-source-boundaries) provide further context. A recorded representative Linux environment used Python 3.12.12, Torch 2.11.0, torchvision 0.26.0 and Transformers 4.57.6. A version recorded for one execution does not authenticate every study environment.

## Source limits

The surviving training module is authenticated for **59 new fits**. The first Fashion seed-101 clean Early fit used an earlier trainer. Its module digest, bundle identity and source-record digest are known separately; the exact earlier module bytes remain unrecovered. The held-out driver matches a source input independently recorded by a later H3 analysis. Its use for every earlier held-out result remains unverified.

The fit-design check runs offline. Full fitting or checkpoint inference still requires additional code and controlled assets. The [original H2 and H4 guide](H2_H4_WORKFLOWS.md) traces alignment, Adaptive fitting and the paired controls. The [follow-up study guide](../revisions/README.md) links the separate D1, D2, D3, D6 and D8 experimental sources and selections. The [study index](../../docs/studies.md) gives their published conclusions and limitations.
