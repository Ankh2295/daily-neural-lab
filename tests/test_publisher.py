import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from neural_lab.publisher import publish

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace(tmp_path):
    shutil.copy(ROOT / "catalog.json", tmp_path)
    shutil.copy(ROOT / "requirements.txt", tmp_path)
    shutil.copytree(ROOT / "templates", tmp_path / "templates")
    (tmp_path / "published.json").write_text("[]\n")
    return tmp_path


def successful_training(project):
    (project / "model.pt").write_bytes(b"fixture-checkpoint")
    (project / "metrics.json").write_text(json.dumps({"quality_passed": True}))
    (project / "README.md").write_text("Verified fixture project\n")


def test_one_project_per_local_day_and_rerun_is_a_true_noop(workspace):
    before_midnight = datetime(2026, 12, 18, 18, 29, tzinfo=UTC)
    first = publish(workspace, before_midnight, runner=successful_training)
    assert first.status == "published"
    assert first.path.name == "2026-12-18-noisy-xor"
    state = (workspace / "published.json").read_bytes()
    repeat = publish(workspace, before_midnight, runner=successful_training)
    assert repeat.status == "already_published"
    assert (workspace / "published.json").read_bytes() == state
    after_midnight = datetime(2026, 12, 18, 18, 31, tzinfo=UTC)
    second = publish(workspace, after_midnight, runner=successful_training)
    assert second.path.name == "2026-12-19-concentric-rings"
    assert len(list((workspace / "projects").iterdir())) == 2


def test_training_failure_does_not_consume_a_project_or_publish_partial_files(workspace):
    def fail(_project):
        raise RuntimeError("Training failed")

    with pytest.raises(RuntimeError, match="Training failed"):
        publish(workspace, datetime.now(UTC), runner=fail)
    assert json.loads((workspace / "published.json").read_text()) == []
    assert not list((workspace / "projects").glob("*"))
    assert not list((workspace / ".staging").glob("*"))


def test_failed_quality_gate_never_publishes(workspace):
    def low_quality(project):
        successful_training(project)
        (project / "metrics.json").write_text(json.dumps({"quality_passed": False}))

    with pytest.raises(ValueError, match="quality"):
        publish(workspace, datetime.now(UTC), runner=low_quality)
    assert json.loads((workspace / "published.json").read_text()) == []


def test_a_destination_claimed_during_training_is_never_overwritten_or_nested(workspace):
    destination = workspace / "projects" / "2026-12-18-noisy-xor"

    def claim_destination(project):
        successful_training(project)
        destination.mkdir(parents=True)
        (destination / "keep.txt").write_text("Existing work")

    with pytest.raises(OSError):
        publish(workspace, datetime(2026, 12, 18, tzinfo=UTC), runner=claim_destination)
    assert (destination / "keep.txt").read_text() == "Existing work"
    assert not (destination / "project").exists()
    assert json.loads((workspace / "published.json").read_text()) == []


def test_exhaustion_is_a_noop_not_a_duplicate_project(workspace):
    specs = json.loads((workspace / "catalog.json").read_text())
    beginning = datetime(2026, 1, 1, tzinfo=UTC)
    entries = [
        {
            "date": (beginning + timedelta(days=i)).date().isoformat(),
            "slug": spec["slug"],
            "path": f"projects/{(beginning + timedelta(days=i)).date().isoformat()}-{spec['slug']}",
        }
        for i, spec in enumerate(specs)
    ]
    (workspace / "published.json").write_text(json.dumps(entries))
    result = publish(
        workspace, beginning + timedelta(days=len(specs) + 1), runner=successful_training
    )
    assert result.status == "exhausted"
    assert len(json.loads((workspace / "published.json").read_text())) == len(specs)
