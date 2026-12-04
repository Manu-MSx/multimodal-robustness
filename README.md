# Multimodal representations in deep learning

*Reprezentacje multimodalne w uczeniu głębokim*

- **Author** — Mritunjay Singh
- **Thesis supervisor** — Anna Wróblewska, PhD
- **Affiliation** — Warsaw University of Technology, Faculty of Mathematics and Information Science

How well can an image–text classifier predict when an input is missing, damaged or paired with the wrong example? This thesis studies that question across Fashion product classification, MM-IMDb genre prediction and N24News news classification.

The offline readers reproduce results from stored measurements across ten studies. Two figures can be regenerated, and four optional CPU examples illustrate fusion with invented inputs. The experimental sources show how data preparation, fitting, model selection and evaluation were carried out. A full historical run also requires the matching software environment, controlled inputs and model states.

## Start with the reported numbers

From the repository root, run the following command with Python 3.11 or later. It works offline with the included aggregates and requires no installation beyond Python.

```text
python -I -S -B replay.py
```

The output begins with an integrity check, then gives the original paired-effect summaries, the five-seed clean reference panel, the alignment schedule checks and the Fashion encoder comparison. The [command guide](docs/reproduction.md#command-guide) lists the inputs, calculations and optional environments for each route.

## Follow an experiment from inputs to results

| What you want to do | Where to start |
|---|---|
| Inspect how the original study prepared inputs and fitted models | [Inputs, splits, encoders and caches](experimental/original/INPUTS_AND_FEATURES.md) · [H1/H3 training, selection and evaluation](experimental/original/README.md) · [Model constructors and stress evaluation](experimental/original/MODELS_AND_EVALUATION.md) |
| Trace alignment, Adaptive Fusion or a follow-up study | [Original H2 and H4 implementations and matched controls](experimental/original/H2_H4_WORKFLOWS.md) · [Follow-up runners and selection manifests](experimental/revisions/README.md) |
| Check a design or examine a model on CPU | [Offline H1/H3 design check](experimental/original/README.md#check-the-fit-and-evaluation-design) · [Synthetic fusion examples](docs/scientific-interfaces.md) |
| Assess a historical rerun | [Required assets, software versions and source gaps](docs/reproduction.md#resource-and-source-boundaries) |

## Find a study

| Scientific question | Evidence and reproduction |
|---|---|
| How much does input damage hurt, and does robust training help (H1)? | [Original degradation, severity and mitigation](docs/reproduction.md#original-degradation-and-severity) · [Paired-seed tests](docs/reproduction.md#original-paired-seed-inference) |
| Does encouraging image–text alignment help classification (H2)? | [Original three-seed exploratory sweep](docs/reproduction.md#historical-alignment-sweep), including retrieval in both directions |
| Does severe damage change reliance on one input (H3)? | [Signed removal effects and decision changes](docs/reproduction.md#signed-removal-effects-and-decision-changes) · [MM-IMDb exact-poster sensitivity](docs/reproduction.md#identical-posters-in-mm-imdb) |
| Does Adaptive Fusion improve retention while preserving clean performance (H4)? | [Gate movement, matched controls and clean guardrails](docs/reproduction.md#adaptive-fusion-diagnostics) · [Original inference](docs/reproduction.md#original-paired-seed-inference) |
| Which stresses and classes account for errors in the developmental analyses? | [Developmental robustness and the Fashion wrong-image case](docs/reproduction.md#developmental-robustness-and-class-errors) |
| How do independent image and text heads compare with fusion and entropy weighting on clean inputs? | [Three-seed developmental panel](docs/reproduction.md#developmental-clean-reference-panel) and [five-seed final panel](docs/reproduction.md#offline-replay) |
| How sensitive are Fashion scores to fitting choices, and how often do descriptions name the category? | [Validation searches, held-out sensitivity and lexical counts](docs/reproduction.md#fashion-training-sensitivity-and-description-evidence) |
| How do the five-seed alignment results depend on the training schedule? | [Held-out coefficient sweep and separate validation schedule checks](docs/reproduction.md#five-seed-held-out-alignment-sweep). Training adequacy remains partially assessed. |
| What changes with a larger Fashion fusion-fitting set? | [Seed-101 allocation comparison](docs/reproduction.md#fashion-fusion-fitting-allocation). Class support and repetitions per example also changed. |
| Do Fashion robustness findings persist with a second frozen encoder pair? | [Five-seed original-recipe comparison](docs/reproduction.md#offline-replay) on a previously visible test population. The [longer schedules](figures/README.md) were examined separately on seed-101 validation data. |

For the replacement encoder pair, Adaptive and matched Late averaged **0.2845 and 0.3954 clean Macro-F1**, and **0.2604 and 0.3541 stressed Macro-F1**, respectively. Adaptive retained a larger fraction of its own clean score (0.9151 versus 0.8959). Its gain did not pass the separate exploratory Holm correction, and its clean difference missed the guardrail. [Study index](docs/studies.md) · [Absolute and relative scores](data/encoder_pair/arm_summary.csv)

## Examine the models and figures

The [CPU interface guide](docs/scientific-interfaces.md) gives a synthetic metrics and fitting-role example plus four fusion examples. [Late Fusion](docs/late-fusion.md) combines supplied branch logits. [Early Fusion](docs/early-fusion.md) and the [gated multimodal unit](docs/gmu.md) take supplied image and text features. [Full-feature Adaptive Fusion](docs/adaptive-fusion.md) takes post-mask branch projections, raw auxiliary logits, availability and two fixed temperatures.

One [figure generator](figures/README.md) rebuilds both the [paired retention contrasts (Figure 4.4)](figures/retention_contrasts.pdf) and the [validation learning curves (Figure H.1)](figures/encoder_validation_schedules.pdf) from stored aggregates.

## Scope and limitations

The readers recompute statistics from saved measurements. The model examples use invented inputs. Historical inference and full training require separately controlled data, exact features and selected model states. The alignment schedule checks give partial evidence about training adequacy. The Fashion fitting-allocation comparison used one seed and changed class support and repetitions together. The second-encoder comparison used the original training recipe on a previously visible Fashion test population. [Scientific limitations](docs/limitations.md)

## Data access and citation

For historical prediction or training, see the [required assets and software](docs/reproduction.md#resource-and-source-boundaries). Data acquisition, model provenance and third-party attributions are documented in the [data guide](docs/data-and-attribution.md). Access to the thesis PDF and model checkpoints is separate. [Request experimental materials](docs/data-and-attribution.md#access-to-additional-experimental-materials).

Mritunjay Singh, *Multimodal representations in deep learning*, master’s thesis, Warsaw University of Technology.
