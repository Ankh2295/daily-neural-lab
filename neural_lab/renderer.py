import json
import shutil
from pathlib import Path

from .catalog import ProjectSpec


def render_project(root: Path, spec: ProjectSpec, destination: Path) -> Path:
    if destination.exists():
        raise FileExistsError(f"Project destination already exists: {destination}")
    shutil.copytree(root / "templates" / "project", destination)
    shutil.copy(root / "templates" / "datasets" / f"{spec.slug}.py", destination / "data.py")
    shutil.copy(root / "templates" / "models" / f"{spec.family}.py", destination / "model.py")
    shutil.copy(root / "requirements.txt", destination / "requirements.txt")
    if (root / "LICENSE").exists():
        shutil.copy(root / "LICENSE", destination / "LICENSE")
    (destination / "spec.json").write_text(
        json.dumps(spec.as_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return destination
