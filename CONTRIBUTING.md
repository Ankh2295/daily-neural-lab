# Contributing

Help make the collection educational, reproducible, and honest about what each network learns.

## Start small

Open an issue before a new project or architecture. Explain the learning objective, data distribution, baseline, and why the task is not just a renamed version of an existing recipe. Improvements to explanations, diagnostics, evaluation, and tests are useful too.

Use Python 3.12 and `uv sync --frozen`. Root commands do not need a GPU, account, private data, or external dataset.

## Add a recipe

1. Add `templates/datasets/<slug>.py` with `make_dataset(samples, seed) -> (inputs, targets)`.
2. Use a local `torch.Generator().manual_seed(seed)`. Do not modify global random state or download data.
3. Return finite `float32` inputs. Classification targets are integer class IDs; regression/reconstruction targets are floating-point tensors with the model's output shape.
4. Append a catalogue entry with a unique lowercase slug, clear title/summary, model family, task, input shape, outputs, and any justified training settings.
5. Choose a meaningful baseline. Identity and last-value rules use only the input; majority/mean baselines use only training targets.
6. Run the full catalogue verification and inspect both validation and test results. Do not select checkpoints or tune hyperparameters using the test set.
7. Include a short explanation of what the experiment teaches and what its results cannot establish.

Examples live in `templates/datasets`. Model factories in `templates/models` receive the complete specification and return `torch.nn.Module`. Existing families are `mlp`, `cnn`, `gru`, `autoencoder`, and `conv-autoencoder`.

Networks need multiple hidden representation layers and a real learning objective. Keep model parameters between 100 and 250,000, checkpoints below 1.1 MB, and training suitable for a standard CPU runner. A recipe has 20-2,000 update steps; default 600.

## Validation gate

Classification must improve validation accuracy by 0.08 absolute over the training-majority baseline. Other tasks must reduce validation MSE by 15% relative to the declared baseline. The test set is for honest reporting, not optimization.

Do not lower thresholds to hide a broken task, cherry-pick test seeds, invent metrics, include private data, or misrepresent synthetic performance as a real-world benchmark. If a simple baseline wins, report that and improve the experiment's design.

## Checks

```sh
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen python -m pytest -q
uv run --frozen python -m neural_lab verify-catalog --train-all
```

Use `uv run ruff format .` to format Python. Update `uv.lock` with uv when changing dependencies, and keep every dependency URL public. Never commit virtual environments, caches, tokens, private data, or local validation outputs.

## Preserve history

Append new recipes rather than recycling an already published slug. Published projects are independent snapshots. Do not regenerate old folders or backdate new work; any necessary correction should be a focused, transparent fix.

`published.json` is the authoritative publication ledger. One calendar date and one slug may appear only once. The date uses fixed UTC+05:30. Project source, checkpoint, metrics, README, index, and ledger are committed together after success.

For pipeline changes, add regression tests for no-op reruns, date boundaries, quality failures, or corruption as appropriate. Do not run `publish` directly on a contributor branch expecting it to push: the command only stages local files.

Be respectful, specific, and constructive in discussion. No harassment, discrimination, doxxing, or unsolicited personal information. Contributions use the repository's MIT license.
