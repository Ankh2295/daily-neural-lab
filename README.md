<h1 align="center">Daily Neural Lab</h1>
<p align="center"><strong>One small neural experiment. Real training. Measured results.</strong></p>
<p align="center">
  <a href="https://github.com/Ankh2295/daily-neural-lab/actions/workflows/daily.yml"><img src="https://github.com/Ankh2295/daily-neural-lab/actions/workflows/daily.yml/badge.svg" alt="Daily publishing" /></a>
  <a href="https://github.com/Ankh2295/daily-neural-lab/actions/workflows/verify.yml"><img src="https://github.com/Ankh2295/daily-neural-lab/actions/workflows/verify.yml/badge.svg" alt="Backlog verification" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-48694d" alt="MIT license" /></a>
</p>
<p align="center">
  <a href="PROJECTS.md">Browse published projects</a> &middot;
  <a href="catalog.json">Explore the curated backlog</a> &middot;
  <a href="CONTRIBUTING.md">Add an experiment</a>
</p>

A daily collection of **small, independently runnable deep-neural-network projects** built with PyTorch. Each one trains on a standard CPU, evaluates held-out examples, compares against a declared baseline, and ships its actual checkpoint and results.

This is a **pre-authored, curated curriculum**, not an AI pretending to invent a new research project every morning. The automation does real training, validation, testing, and publishing; it does not make empty commits or change dates on old experiments.

## The daily promise

**Target: 09:00 UTC+05:30 every day** (`03:30 UTC`).

```text
Check today's publication ledger
          |
Choose the next unused recipe
          |
Render a self-contained project
          |
Train on CPU -> select checkpoint using validation data
          |
Evaluate held-out test data -> verify checkpoint -> test inference
          |
Commit one dated project + updated index, only after success
```

Rerunning on the same local calendar day is a true no-op. Failed training, invalid data, missing artifacts, or a failed validation gate stop publication. Jobs are serialized; a concurrent change to `main` causes a safe failure instead of a forced push.

GitHub schedules are best-effort: runs can be delayed or dropped, and the platform does not offer an exact daily-delivery guarantee. Missed days are **not backdated or filled with fabricated activity**. A manual run can publish today's project if it has not already been published.

## Thirty starting points, not thirty renamed models

The initial backlog covers:

| Area | Experiments |
| --- | --- |
| Nonlinear classification | Noisy XOR, radial bands, spirals, colour contrast, star boundaries, composed logic |
| Neural function approximation | Sinc, coupled surfaces, idealized physics, vector-valued maps, implicit geometry |
| Convolutional vision | Silhouette classification, texture direction, localization, radius estimation, visual parity, ring gaps |
| Recurrent sequences | Wave forecasting, trailing filters, trend classification, motif detection, marked memory, sequence aggregation |
| Representation learning | Wave denoising, convolutional denoising, inpainting, bottleneck compression, low-rank recovery, impulse removal |

Related experiments deliberately share small, readable architectures and training machinery. Each task has its own data recipe and learning objective; these are educational exercises, not claims of research novelty or real-world benchmark performance.

The catalogue starts with **30 projects**. Once all are published, the pipeline opens **one replenishment issue** and performs no further publications until contributors add more validated recipes. It never silently loops the backlog.

## What's inside each published folder?

```text
projects/YYYY-MM-DD-project-slug/
  data.py          Seeded, synthetic dataset generator
  model.py         Every layer of the actual neural network
  train.py         Retrain the project independently
  runtime.py       Training, baseline, evaluation, and checkpoint checks
  predict.py       Run the included checkpoint or your own example
  model.pt         Small CPU state dictionary, not a downloaded model
  metrics.json     Actual validation/test measurements and checkpoint hash
  spec.json        Exact model/task recipe and seed
  tests/           Standalone inference and data-contract checks
  requirements.txt
  README.md
  LICENSE
```

Models use multiple hidden representation layers: two-hidden-layer MLPs, two convolutional blocks, two-layer GRUs, or encoder/decoder networks with a learned bottleneck. They are genuine trained networks, not API wrappers.

## Run a published project

Use **Python 3.12** (recommended) or 3.13 on Linux or Windows. The provided dependency files select the CPU-only PyTorch build.

```sh
cd projects/<published-folder>
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -r requirements.txt
python predict.py --seed 2027
python -m unittest discover -s tests
python train.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`; on Linux, use `source .venv/bin/activate`. Alternatively, call that environment's Python directly.

The checkpoint is included, so inference does not require retraining. For custom inputs, use `predict.py --input '<JSON array>'`; the array must match the shape in `spec.json`.

## Develop the publisher

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --frozen
uv run --frozen python -m pytest -q
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen python -m neural_lab verify-catalog --train-all
uv run --frozen python -m neural_lab plan
```

`verify-catalog --train-all` renders, trains, evaluates, tests, and runs standalone inference for **every** recipe. Its local summary is written to ignored `validation-results/catalog-validation.json`. These verification runs do not consume projects or update the public ledger.

`python -m neural_lab publish` stages today's project locally but **does not commit or push**. Use it only in a clean checkout when you intend to publish; GitHub Actions normally owns publication. There is intentionally no backdating CLI flag.

## Quality and honest evaluation

- **768 training, 192 validation, 256 test examples**, generated with independent fixed seeds.
- Adam training, finite-loss checks, bounded parameter counts, gradient clipping, and CPU-only execution.
- Best checkpoint selected by **validation loss**, never test performance.
- Publication requires at least **8 percentage points** of validation accuracy improvement for classification, or **15% relative validation MSE reduction** for regression/reconstruction.
- Baselines are training-majority, training-target mean, last-value persistence, or identity, as declared per recipe.
- Test measurements are reported honestly, including underperformance. They do not drive optimization or checkpoint selection.
- Checkpoints have a recorded SHA-256 digest and load with `weights_only=True`.

Seeded execution improves repeatability; floating-point results and timing may vary by hardware and PyTorch build. Synthetic tasks are intentionally small. An impressive score here is not evidence that a model is appropriate for production, finance, physical control, or safety-critical decisions.

## Automation, ownership, and cost

The public repository uses standard GitHub-hosted runners, which GitHub currently [provides free for public repositories](https://docs.github.com/en/actions/concepts/billing-and-usage). There are no paid AI APIs, GPU services, secrets to supply, or downloaded datasets.

The workflow uses GitHub's built-in repository token with only the permissions it needs. Publications are visibly authored by `github-actions[bot]`; no human activity is impersonated. Bot publications do not trigger another workflow loop: all new-project checks run before the commit.

To pause: open **Actions -> Publish daily neural project -> Disable workflow**. To resume, re-enable it; a manual **Run workflow** checks today's ledger before doing anything. Monitor failed runs in Actions. GitHub may also disable scheduled workflows on inactive public repositories after 60 days; re-enable the schedule if needed.

See [operations and recovery](docs/OPERATIONS.md) for failure handling, schedule changes, and backlog replenishment.

## License and contributions

Source code, original synthetic-data generators, generated datasets, and project checkpoints are [MIT licensed](LICENSE). PyTorch, NumPy, uv, and the development tools retain their own licenses; they are installed as dependencies rather than vendored.

Read [CONTRIBUTING.md](CONTRIBUTING.md) to add a genuinely distinct, reproducible experiment. Small fixes, clearer explanations, stronger baselines, and better tests are welcome.
