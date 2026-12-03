# Fashion classification with two frozen encoder pairs

## Held-out retention contrasts · Figure 4.4

[View the paired retention figure](retention_contrasts.pdf). Each point is the mean of five within-seed differences on the same 3,555 Fashion test products. Each arm first divides its Macro-F1 under each of 20 stressed conditions by its own clean Macro-F1, then averages those ratios. The contrasts compare robust-mixed with clean training for Early and Late Fusion, and Adaptive with matched Late Fusion. The upper and lower lines in each group give the original and replacement encoder pairs, respectively.

The solid zero reference denotes equal mean retention. The dashed +0.02 reference marks the practical gain. The intervals are two-sided, pointwise paired-seed 95% *t* intervals (four degrees of freedom). The three replacement-pair contrasts form a separate exploratory Holm family. None passed correction, but all three upper interval bounds exceed +0.02, so the data remain compatible with gains of practical size. The intervals describe differences **within** an encoder pair. Comparing significance labels across pairs cannot establish an encoder-pair effect.

Worst-condition retention answers a separate question. For the replacement pair, the mean of the per-seed minima was 0.0083 for Adaptive and 0.0951 for matched Late. Their clean Macro-F1 scores averaged 0.2845 and 0.3954, respectively; the one-sided lower bound on the clean difference was −0.1213, below the −0.01 guardrail. [Plotted intervals](../data/encoder_pair/retention_intervals.csv) · [Absolute and relative scores](../data/encoder_pair/arm_summary.csv) · [Clean guardrail](../data/encoder_pair/paired_endpoints.json)

## Validation learning curves · Figure H.1

[View the learning curves](encoder_validation_schedules.pdf). The three panels follow Early clean, Early robust-mixed and Adaptive dropout with the replacement encoders at seed 101. The cosine horizon was set from the first update. The vertical guide marks equal training budgets at epoch 20. Each curve connects observed epoch scores; the circle marks its earliest best trained epoch on clean validation Macro-F1. The six runs contribute 185 observations including initialization. The stretched Adaptive run selected epoch 34 and stopped at 39. Only original-schedule selections entered the five-seed held-out comparison. [Observed validation histories](../data/encoder_pair/validation_curves.csv) · [Selected epochs](../data/encoder_pair/selected_epochs.csv)

## Rebuild both PDFs

The PDFs above are the thesis artwork. To regenerate them, start at the root of a fresh local export or checkout. Use fresh sibling directories for the environment and output. The generator reads three included CSVs and writes only to the new output directory. It requires no scientific-package installation, raw observations, model states or GPU.

On Windows x86-64 with CPython 3.12:

```text
python -I -B -m venv ../figure-env
../figure-env/Scripts/python -I -B -m pip install -r figures/requirements.txt
../figure-env/Scripts/python -I -B figures/rebuild.py --output ../rebuilt-fashion-figures
```

Installation requires the specified packages from a package index or local wheelhouse. Rebuilding works offline once they are installed. The output filenames match the two links above. The generator requires an unused destination outside the checkout so previously generated files and the strict release inventory are preserved. PDF container metadata can differ across writers; compare the page drawings when checking visual reproduction. The [standard-library aggregate replay](../docs/reproduction.md) remains independent of the plotting environment.

