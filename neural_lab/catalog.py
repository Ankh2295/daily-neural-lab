import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

FAMILIES = {"mlp", "cnn", "gru", "autoencoder", "conv-autoencoder"}


@dataclass(frozen=True)
class ProjectSpec:
    slug: str
    title: str
    summary: str
    family: str
    task: str
    input_shape: list[int]
    outputs: int
    seed: int = 17
    steps: int = 600
    baseline: str = "mean"
    learning_rate: float = 0.003

    def as_dict(self):
        return asdict(self)


def load_catalog(root: Path) -> list[ProjectSpec]:
    entries = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The catalogue must be a nonempty JSON array.")
    allowed = {field.name for field in fields(ProjectSpec)}
    seen = set()
    specs = []
    for item in entries:
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError("Unexpected catalogue fields.")
        slug = item.get("slug", "")
        if not isinstance(slug, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", slug):
            raise ValueError("Invalid project slug.")
        if slug in seen:
            raise ValueError(f"Duplicate project slug: {slug}")
        seen.add(slug)
        try:
            spec = ProjectSpec(**item)
        except TypeError as error:
            raise ValueError(f"Incomplete project specification: {slug}") from error
        if spec.family not in FAMILIES or spec.task not in {
            "classification",
            "regression",
            "reconstruction",
        }:
            raise ValueError(f"Unsupported model or task: {slug}")
        if (
            not isinstance(spec.title, str)
            or not 1 <= len(spec.title) <= 120
            or not isinstance(spec.summary, str)
            or not 1 <= len(spec.summary) <= 500
            or not isinstance(spec.input_shape, list)
            or not 1 <= len(spec.input_shape) <= 3
            or any(type(size) is not int or not 1 <= size <= 64 for size in spec.input_shape)
            or math.prod(spec.input_shape) > 1024
            or type(spec.outputs) is not int
            or not 1 <= spec.outputs <= 1024
            or type(spec.steps) is not int
            or not 20 <= spec.steps <= 2000
            or type(spec.seed) is not int
            or not 0 <= spec.seed < 2**31
            or type(spec.learning_rate) not in (int, float)
            or not 0 < spec.learning_rate <= 0.05
            or spec.baseline not in {"mean", "identity", "last"}
        ):
            raise ValueError(f"Invalid project settings: {slug}")
        specs.append(spec)
    return specs
