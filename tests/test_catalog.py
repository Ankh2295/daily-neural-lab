import json
from pathlib import Path

import pytest

from neural_lab.catalog import load_catalog

ROOT = Path(__file__).resolve().parents[1]


def test_catalogue_contains_thirty_distinct_runnable_tasks():
    specs = load_catalog(ROOT)
    assert len(specs) >= 30
    assert len({spec.slug for spec in specs}) == len(specs)
    assert {spec.family for spec in specs} >= {"mlp", "cnn", "gru", "autoencoder"}
    for spec in specs:
        assert (ROOT / "templates" / "datasets" / f"{spec.slug}.py").is_file()
        assert len(spec.input_shape) in (1, 2, 3)


@pytest.mark.parametrize("slug", ["../escape", "/absolute", "Uppercase", "a;echo", ""])
def test_catalogue_rejects_unsafe_paths_before_loading_source(tmp_path, slug):
    original = json.loads((ROOT / "catalog.json").read_text())
    original[0]["slug"] = slug
    (tmp_path / "catalog.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="slug"):
        load_catalog(tmp_path)


def test_catalogue_rejects_duplicate_projects(tmp_path):
    original = json.loads((ROOT / "catalog.json").read_text())
    original.append(original[0])
    (tmp_path / "catalog.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Duplicate"):
        load_catalog(tmp_path)
