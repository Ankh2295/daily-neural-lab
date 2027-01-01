import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from data import make_dataset
from model import build_model
from torch import nn

ROOT = Path(__file__).resolve().parent


def load_spec():
    return json.loads((ROOT / "spec.json").read_text(encoding="utf-8"))


def baseline_predictions(spec, inputs, train_targets):
    if spec["task"] == "classification":
        label = train_targets.bincount(minlength=spec["outputs"]).argmax()
        return label.expand(len(inputs))
    if spec["baseline"] == "identity":
        return inputs
    if spec["baseline"] == "last":
        return inputs[:, -1, :1].expand(len(inputs), spec["outputs"])
    return train_targets.mean(dim=0, keepdim=True).expand(len(inputs), *train_targets.shape[1:])


def score(spec, prediction, target):
    if spec["task"] == "classification":
        labels = prediction.argmax(dim=1) if prediction.ndim == 2 else prediction
        return float((labels == target).float().mean())
    return float((prediction - target).square().mean())


def improvement(spec, model_score, baseline_score):
    if spec["task"] == "classification":
        return model_score - baseline_score
    return (baseline_score - model_score) / max(baseline_score, 1e-12)


def train():
    spec = load_spec()
    torch.set_num_threads(1)
    torch.manual_seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    train_x, train_y = make_dataset(768, spec["seed"] + 100)
    valid_x, valid_y = make_dataset(192, spec["seed"] + 200)
    test_x, test_y = make_dataset(256, spec["seed"] + 300)
    model = build_model(spec)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if not 100 <= parameters <= 250_000:
        raise ValueError(
            "The model must stay small enough for CPU training and a compact checkpoint."
        )
    loss_function = nn.CrossEntropyLoss() if spec["task"] == "classification" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"])
    sampler = torch.Generator().manual_seed(spec["seed"] + 400)
    best_loss = math.inf
    best_state = None
    started = time.perf_counter()
    for step in range(spec["steps"]):
        model.train()
        indices = torch.randint(len(train_x), (64,), generator=sampler)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(train_x[indices]), train_y[indices])
        if not torch.isfinite(loss):
            raise ValueError("Training produced a non-finite loss; no project will be published.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if (step + 1) % 50 == 0 or step + 1 == spec["steps"]:
            model.eval()
            with torch.no_grad():
                validation_loss = float(loss_function(model(valid_x), valid_y))
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("No valid checkpoint was produced.")
    model.load_state_dict(best_state)
    model.eval()
    results = {}
    with torch.no_grad():
        for name, inputs, targets in [("validation", valid_x, valid_y), ("test", test_x, test_y)]:
            model_score = score(spec, model(inputs), targets)
            baseline_score = score(spec, baseline_predictions(spec, inputs, train_y), targets)
            results[name] = {
                "model": model_score,
                "baseline": baseline_score,
                "improvement": improvement(spec, model_score, baseline_score),
            }
    if not all(math.isfinite(value) for result in results.values() for value in result.values()):
        raise ValueError("Evaluation produced non-finite metrics.")
    threshold = 0.08 if spec["task"] == "classification" else 0.15
    passed = results["validation"]["improvement"] >= threshold
    metrics = {
        "metric": "accuracy" if spec["task"] == "classification" else "mean_squared_error",
        "higher_is_better": spec["task"] == "classification",
        "baseline_kind": "training-majority"
        if spec["task"] == "classification"
        else spec["baseline"],
        "validation": results["validation"],
        "test": results["test"],
        "quality_passed": passed,
        "validation_improvement_threshold": threshold,
        "samples": {"train": 768, "validation": 192, "test": 256},
        "seed": spec["seed"],
        "steps": spec["steps"],
        "parameters": parameters,
        "training_seconds": round(time.perf_counter() - started, 4),
        "torch_version": torch.__version__,
        "device": "cpu",
    }
    if not passed:
        raise ValueError(f"Validation quality gate failed: {json.dumps(metrics, sort_keys=True)}")
    checkpoint = ROOT / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    metrics["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_readme(spec, metrics)
    print(json.dumps(metrics, sort_keys=True))


def load_trained_model():
    spec = load_spec()
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    checkpoint = ROOT / "model.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metrics["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch.")
    model = build_model(spec)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return spec, model


def write_readme(spec, metrics):
    heldout = metrics["test"]
    direction = "higher is better" if metrics["higher_is_better"] else "lower is better"
    baseline = metrics["baseline_kind"]
    text = f"""# {spec["title"]}

{spec["summary"]}

## What this project does

- **Architecture:** {spec["family"]}; inspect `model.py` for every layer.
- **Task:** {spec["task"]}; input shape `{spec["input_shape"]}`.
- **Data:** generated locally by `data.py`, with no downloads or private datasets.
- **Parameters:** {metrics["parameters"]:,}; **training:** {spec["steps"]} CPU updates.

## Measured result

| Held-out test metric | Model | {baseline} baseline |
| --- | ---: | ---: |
| {metrics["metric"]} ({direction}) | {heldout["model"]:.6f} | {heldout["baseline"]:.6f} |

These are actual results from this project's published checkpoint, not example numbers.
There are 768 training, 192 validation, and 256 independently seeded test examples.
The best checkpoint is selected by validation loss; the test set is never used for
gradient updates or checkpoint selection. The publication gate requires validation
improvement of {metrics["validation_improvement_threshold"]:.0%}
({"accuracy points" if metrics["higher_is_better"] else "relative MSE reduction"}).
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
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
