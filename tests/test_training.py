import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neural_lab.catalog import load_catalog
from neural_lab.renderer import render_project

ROOT = Path(__file__).resolve().parents[1]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_dataset_is_seeded_finite_and_matches_its_model(tmp_path):
    torch.set_num_threads(1)
    for index, spec in enumerate(load_catalog(ROOT)):
        project = render_project(ROOT, spec, tmp_path / spec.slug)
        data = import_file(f"data_{index}", project / "data.py")
        model = import_file(f"model_{index}", project / "model.py")
        inputs, targets = data.make_dataset(16, 123)
        again, _ = data.make_dataset(16, 123)
        assert torch.equal(inputs, again)
        assert tuple(inputs.shape[1:]) == tuple(spec.input_shape)
        assert torch.isfinite(inputs).all()
        assert torch.isfinite(targets).all()
        output = model.build_model(spec.as_dict())(inputs)
        expected = (16, spec.outputs) if spec.task == "classification" else targets.shape
        assert output.shape == expected


@pytest.mark.training
@pytest.mark.parametrize("slug", ["noisy-xor", "image-denoising"])
def test_standalone_project_trains_beats_baseline_and_loads_its_checkpoint(tmp_path, slug):
    spec = next(spec for spec in load_catalog(ROOT) if spec.slug == slug)
    project = render_project(ROOT, spec, tmp_path / spec.slug)
    subprocess.run([sys.executable, "train.py"], cwd=project, check=True, timeout=90)
    metrics = json.loads((project / "metrics.json").read_text())
    assert metrics["quality_passed"]
    assert metrics["validation"]["improvement"] >= metrics["validation_improvement_threshold"]
    result = subprocess.run(
        [sys.executable, "predict.py", "--seed", "2027"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    prediction = json.loads(result.stdout)["prediction"]
    if spec.task == "classification":
        assert isinstance(prediction, int)
    else:
        assert torch.isfinite(torch.tensor(prediction)).all()
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=project,
        check=True,
        timeout=30,
    )
