import argparse
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .catalog import load_catalog
from .publisher import plan_publication, publish, train_project
from .renderer import render_project

ROOT = Path(__file__).resolve().parents[1]


def verify_catalog(root: Path, train_all: bool):
    results = []
    for spec in load_catalog(root):
        with tempfile.TemporaryDirectory(prefix="neural-verify-") as directory:
            project = render_project(root, spec, Path(directory) / spec.slug)
            for name in ("data.py", "model.py", "runtime.py", "train.py", "predict.py"):
                compile((project / name).read_text(encoding="utf-8"), name, "exec")
            if train_all:
                try:
                    train_project(project)
                except subprocess.CalledProcessError:
                    print(f"FAILED: {spec.slug}", file=sys.stderr)
                    results.append({"slug": spec.slug, "passed": False})
                    continue
                metrics = json.loads((project / "metrics.json").read_text(encoding="utf-8"))
                results.append({"slug": spec.slug, "passed": True, **metrics})
                print(f"VERIFIED: {spec.slug}", flush=True)
    if train_all:
        destination = root / "validation-results"
        destination.mkdir(exist_ok=True)
        (destination / "catalog-validation.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        failed = [result["slug"] for result in results if not result["passed"]]
        if failed:
            raise ValueError(f"Catalogue training failed: {', '.join(failed)}")
    print(f"Validated {len(load_catalog(root))} project specifications.")


def main():
    parser = argparse.ArgumentParser(
        description="Publish tested projects from a curated neural backlog."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "publish"):
        command = commands.add_parser(name)
        command.add_argument("--github-output", type=Path)
    verify = commands.add_parser("verify-catalog")
    verify.add_argument("--train-all", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "verify-catalog":
            verify_catalog(ROOT, args.train_all)
            return
        now = datetime.now(UTC)
        result = plan_publication(ROOT, now) if args.command == "plan" else publish(ROOT, now)
        print(json.dumps({"status": result.status, "slug": result.slug, "date": result.date}))
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as output:
                output.write(f"status={result.status}\nslug={result.slug}\ndate={result.date}\n")
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Neural lab failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
