# A tiny projectile-range surrogate

Learn a dimensionless idealized range equation. This educational approximation is not for physical targeting or safety-critical use.

## What this project does

- **Architecture:** mlp; inspect `model.py` for every layer.
- **Task:** regression; input shape `[2]`.
- **Data:** generated locally by `data.py`, with no downloads or private datasets.
- **Parameters:** 4,417; **training:** 600 CPU updates.

## Measured result

| Held-out test metric | Model | mean baseline |
| --- | ---: | ---: |
| mean_squared_error (lower is better) | 0.000224 | 0.061665 |

These are actual results from this project's published checkpoint, not example numbers.
There are 768 training, 192 validation, and 256 independently seeded test examples.
The best checkpoint is selected by validation loss; the test set is never used for
gradient updates or checkpoint selection. The publication gate requires validation
improvement of 15%
(relative MSE reduction).
Test results are reported honestly, even if they do not improve.
See `metrics.json` for seeds, timing, versions, baseline definition, and checkpoint hash.

## Run independently

Use Python 3.12 or 3.13 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python predict.py --seed 2027
python -m unittest discover -s tests
python train.py
```

`predict.py` works immediately with the included small checkpoint. `--seed` generates
a fresh demonstration input; its target is shown separately. To supply one example
yourself, use `python predict.py --input '<JSON array matching the input shape>'`.
Inspect `data.py` to understand the input's units and bounds.

Retraining regenerates data, chooses a new best checkpoint under the fixed recipe,
and replaces local model/metrics/README files only after passing its quality gate.
Exact floating-point results can differ across platforms despite seeded execution.

## Learn and extend

Read `data.py`, then `model.py`, then `runtime.py`. Try a different width, training
budget, or noise level, and compare measured results rather than assuming a deeper
network is better. The baseline uses only training statistics (or a declared
input-only identity/last-value rule), never test labels.

This is a small synthetic educational experiment, not evidence of real-world
performance, an economic forecast, or a safety-critical model. Published from a
pre-authored curated backlog by an automated pipeline; not freshly AI-generated.
Project code, generated data, and checkpoint use the repository's MIT license.
