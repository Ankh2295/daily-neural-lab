import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .catalog import load_catalog
from .renderer import render_project

PUBLISHING_ZONE = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True)
class PublishResult:
    status: str
    slug: str = ""
    date: str = ""
    path: Path | None = None


def load_history(root: Path):
    entries = json.loads((root / "published.json").read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Publication history must be a JSON array.")
    dates, slugs = set(), set()
    known = {spec.slug for spec in load_catalog(root)}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"date", "slug", "path"}:
            raise ValueError("Invalid publication history entry.")
        day, slug = entry["date"], entry["slug"]
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError("Invalid publication date.")
        if slug not in known or slug in slugs or day in dates:
            raise ValueError("Unknown or duplicate publication.")
        if entry["path"] != f"projects/{day}-{slug}":
            raise ValueError("Invalid publication path.")
        dates.add(day)
        slugs.add(slug)
    if entries != sorted(entries, key=lambda entry: entry["date"]):
        raise ValueError("Publication history must be in chronological order.")
    return entries


def plan_publication(root: Path, at: datetime) -> PublishResult:
    if at.tzinfo is None:
        raise ValueError("Publication timestamps must include a timezone.")
    day = at.astimezone(PUBLISHING_ZONE).date().isoformat()
    entries = load_history(root)
    if any(entry["date"] == day for entry in entries):
        return PublishResult("already_published", date=day)
    if entries and entries[-1]["date"] > day:
        raise ValueError("Refusing to backdate a project before the latest publication.")
    used = {entry["slug"] for entry in entries}
    spec = next((spec for spec in load_catalog(root) if spec.slug not in used), None)
    if spec is None:
        return PublishResult("exhausted", date=day)
    destination = root / "projects" / f"{day}-{spec.slug}"
    if destination.exists():
        raise FileExistsError(f"Untracked project destination exists: {destination}")
    return PublishResult("ready", spec.slug, day, destination)


def train_project(project: Path):
    for command in [
        [sys.executable, "train.py"],
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        [sys.executable, "predict.py", "--seed", "2027"],
    ]:
        subprocess.run(command, cwd=project, check=True, timeout=180)


def project_index(root: Path, entries: list[dict]) -> str:
    specs = {spec.slug: spec for spec in load_catalog(root)}
    lines = [
        "# Published neural projects",
        "",
        f"**{len(entries)} / {len(specs)} curated projects published.**",
        "",
        "Each folder includes independently runnable code, measured metrics, and a trained checkpoint.",
        "Publishing target: 09:00 UTC+05:30 daily; scheduled runs can be delayed by GitHub.",
        "",
        "| Published date (UTC+05:30) | Project | Model | Task |",
        "| --- | --- | --- | --- |",
    ]
    for entry in entries:
        spec = specs[entry["slug"]]
        title = spec.title.replace("|", r"\|").replace("\n", " ")
        lines.append(
            f"| {entry['date']} | [{title}]({entry['path']}/) | {spec.family} | {spec.task} |"
        )
    if not entries:
        lines.extend(["", "The first project will appear after the publishing workflow succeeds."])
    return "\n".join(lines) + "\n"


def publish(
    root: Path,
    at: datetime,
    runner: Callable[[Path], None] = train_project,
) -> PublishResult:
    root = root.resolve()
    plan = plan_publication(root, at)
    if plan.status != "ready":
        return plan
    entries = load_history(root)
    spec = next(spec for spec in load_catalog(root) if spec.slug == plan.slug)
    staging_root = root / ".staging"
    staging_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="publish-", dir=staging_root) as temporary:
        staged = render_project(root, spec, Path(temporary) / "project")
        runner(staged)
        metrics = json.loads((staged / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("quality_passed") is not True:
            raise ValueError("The project's quality gate did not pass.")
        for name in ("model.pt", "README.md"):
            if not (staged / name).is_file() or (staged / name).stat().st_size == 0:
                raise ValueError(f"Missing publication artifact: {name}")
        if (staged / "model.pt").stat().st_size > 1_100_000:
            raise ValueError("Checkpoint exceeds the 1.1 MB project budget.")
        if load_history(root) != entries:
            raise RuntimeError(
                "Publication history changed during training. Retry from a fresh checkout."
            )
        new_entries = entries + [
            {
                "date": plan.date,
                "slug": plan.slug,
                "path": f"projects/{plan.path.name}",
            }
        ]
        new_history = json.dumps(new_entries, indent=2) + "\n"
        new_index = project_index(root, new_entries)
        (root / "projects").mkdir(exist_ok=True)
        staged.rename(plan.path)
        (root / "published.json").write_text(new_history, encoding="utf-8")
        (root / "PROJECTS.md").write_text(new_index, encoding="utf-8")
    return PublishResult("published", plan.slug, plan.date, plan.path)
