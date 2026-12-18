# Operations and recovery

## Schedule

`daily.yml` targets `30 3 * * *` in UTC: **09:00 at UTC+05:30**. The Python publisher independently uses fixed UTC+05:30 to determine the publication date. There is no daylight-saving shift.

If you change timezone, update both the cron and `PUBLISHING_ZONE` and its boundary tests. Changing only the comment does not change execution.

GitHub schedules are best-effort and run from the default branch. Queuing, load, and outages can delay or drop a scheduled run. There is no uptime guarantee. Scheduled workflows can be disabled after 60 days of public-repository inactivity; inspect the Actions UI if runs stop.

## Manual runs and retries

Use **Actions -> Publish daily neural project -> Run workflow -> main**.

The publisher reads `published.json` before training. If today's local date is already present, it does not install training dependencies, touch files, or create a commit. Multiple queued runs are serialized and recheck the ledger after checkout.

If a day was missed, a later run publishes for the actual current date. There is intentionally no automatic catch-up or fabricated historical commit.

## What a successful publication contains

A complete project directory, `published.json`, and `PROJECTS.md` are committed in one Git commit. All training and tests happen in a temporary staging directory first. Checkpoints, measured metrics, an explanation, runnable source, and standalone tests are required.

Git provides the atomic public transaction. Failed jobs do not commit partial working trees. Local disk I/O failures after staging may leave an uncommitted local directory; inspect it rather than assuming it reached GitHub.

The workflow compares the remote `main` SHA with its checkout before committing and never force-pushes. If another change wins the race, the push or precheck fails. Rerun from the new `main`; do not overwrite someone else's commit.

## Failure cases

| Symptom | Action |
| --- | --- |
| Dependency download fails | Inspect Actions logs; retry when the package service is available. Do not disable TLS or remove hashes. |
| Loss/metrics are non-finite | Fix the data/model or training settings; do not publish placeholder numbers. |
| Validation gate fails | Inspect training and validation behavior. Improve the recipe or model; do not tune using test labels. |
| Standalone tests/inference fail | Correct the self-contained files or checkpoint mismatch before retrying. |
| `main` changed during training | Rerun; the workflow deliberately made no forced push. |
| Invalid ledger or existing untracked destination | Inspect Git history and working files. Do not delete publication records to force a duplicate. |
| No project because the day already exists | Expected, successful no-op. Check `PROJECTS.md`. |
| Backlog exhausted | Add distinct validated catalogue entries through a reviewed change; the next scheduled run resumes automatically. |

## Exhaustion and replenishment

The initial 30-entry catalogue covers 30 successful publishing days, not an indefinite generator. Exhaustion opens one issue titled **Daily neural backlog exhausted**. Subsequent runs remain no-ops and do not spam duplicate issues or commits.

Append new slugs and dataset recipes, run the full verification, and merge to `main`. The publisher chooses the next unused catalogue entry. Close the replenishment issue after adding enough content.

## Credentials and identity

No long-lived token or AI key is required. GitHub supplies an ephemeral repository token. Only the publisher job can write contents or create the exhaustion issue; verification is read-only. Publication uses `github-actions[bot]` attribution and clearly identifies the pre-authored curated origin.

The automation does not run code from untrusted issues or use `pull_request_target`. Changes to model/data recipes execute only in ordinary read-only PR validation or after being accepted onto `main`.

## Local inspection

```sh
uv run --frozen python -m neural_lab plan
uv run --frozen python -m neural_lab verify-catalog --train-all
```

These commands do not consume the backlog or commit anything. The full verification writes its summary to ignored `validation-results/catalog-validation.json`.

`publish` writes a local working tree and does not commit/push. If you interrupt a local run, inspect only its specific `.staging` children and untracked project directory before cleaning up. Never remove the repository, ledger, or published collection wholesale.
