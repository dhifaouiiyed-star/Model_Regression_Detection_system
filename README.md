# Model Regression Detection System (mrds)

mrds is CI for model behavior. Every change that can alter what our LLM feature says (a prompt edit, a
model swap, new golden cases, a threshold change) is run against a hand-labelled golden dataset, scored
on several dimensions, and diffed against the last approved run. Pull requests get a verdict comment and
are blocked on critical regressions; the team gets Slack and email alerts on regressions and on slow
drift that no single run would trigger. The feature under test is a customer-support email classifier
(category + one-sentence summary) running on a local Ollama model.

---

## Contents
- [Setup](#setup)
- [Daily use](#daily-use)
- [Reading a result](#reading-a-result)
- [Adding golden cases](#adding-golden-cases)
- [Changing a prompt](#changing-a-prompt)
- [Adjusting thresholds](#adjusting-thresholds)
- [Alerts](#alerts)
- [CI/CD](#cicd)
- [Architecture and decisions](#architecture-and-decisions)
- [Known limitations](#known-limitations)

## Setup

### Local (development)
Requirements: Python 3.11+, Docker.

```bash
docker compose up -d ollama                      # Ollama on localhost:11434
docker exec ollama ollama pull llama3.2:3b       # models: python -m mrds models
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -m "not integration"            # offline tests, fake Ollama, ~5 s
```

With an NVIDIA GPU, add the override file to compose commands:
`docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up -d ollama`.

In PyCharm, mark `src/` as **Sources Root**, otherwise auto-import writes `from src.mrds...`, which loads
the package twice (`tests/test_imports.py` fails if that happens).

### Fully in Docker
```bash
cp .env.example .env            # fill in what you need; .env is gitignored
docker compose --profile eval run --rm mrds eval
```
This starts Ollama, pulls `MRDS_MODELS`, and runs the eval image; results and reports land in
`./results` and `./reports` on the host. On Linux, create those two folders first (the container runs as
uid 1000).

## Daily use

```bash
python -m mrds eval                      # full run: classify + judge, compare, report, drift
python -m mrds eval --no-judge --limit 20   # fast iteration while editing a prompt
python -m mrds eval --prompt path\to\draft.yaml   # try a prompt file without making it current
python -m mrds runs                      # history (* = approved baseline)
python -m mrds approve <run_id>          # make a run the baseline
python -m mrds compare <base> <candidate>
python -m mrds report <run_id>           # regenerate an HTML report
python -m mrds drift                     # slow-drift check over approved runs
python -m mrds notify-test               # check Slack/SMTP configuration
```

Exit codes, which CI relies on: `0` pass or warn, `1` critical regression, `2` could not evaluate
reliably (Ollama down or an outage during the run, unknown baseline, incomparable datasets).

On CPU, a judged run of 160 cases takes over an hour because each case makes two model calls; use
`--no-judge` while iterating.

## Reading a result

Each run writes `reports/<run_id>.html` (self-contained, works offline):

- **Verdict:** PASS / WARN / FAIL and the exact threshold that fired.
- **Scorecard:** baseline vs this run for strict and lenient accuracy, per category, judge score, latency
  and tokens. Comparisons use only the case IDs both runs share.
- **Regressions:** each case that went pass → fail, with the email, the reference, and the baseline and
  new outputs side by side, including the judge's reason.
- **McNemar p-value:** how likely the flips are to be noise. 2 one-way flips (p≈0.5) is noise; 10
  one-way flips (p≈0.002) is not. It is context; the verdict comes from the thresholds.
- **Trend and drift:** accuracy and judge score over recent runs, and the drift status.

## Adding golden cases

The dataset rules (format, tags, IDs, versioning) are in [golden/README.md](golden/README.md). In short:
append a case with the next free `gc-NNNN` ID, bump the dataset MINOR version, and run the tests.
Changing an existing label or removing a case is a MAJOR bump into a new file (`golden/v2.json`), and
runs across major versions are deliberately not compared.

> v1.0.0 of the dataset was LLM-generated and every case is `"verified": false`. Reviewing it is the
> highest-value open task: until then, scores measure agreement with an unverified answer key.

## Changing a prompt

1. Copy `prompts/v1.yaml` to `prompts/v2.yaml`, set `version: "v2"` and a new `created_at`.
2. Iterate locally: `python -m mrds eval --prompt v2 --no-judge`.
3. Point `prompts/current` at `v2` and open a PR. CI evaluates it and comments the verdict.

Never edit a released prompt file in place: the version label would lie. The `prompt_hash` stored with
every run catches it anyway (same version, different hash).

The judge prompt is versioned the same way in `prompts/judge/`. Changing it shifts every summary score,
so judge-version changes reset the drift history.

## Adjusting thresholds

All in [mrds.yaml](mrds.yaml), each overridable by an environment variable (listed in the file and in
`src/mrds/config.py`):

| Setting | Default | Meaning |
|---|---|---|
| `thresholds.accuracy_warn` / `accuracy_critical` | 0.03 / 0.08 | strict-accuracy drop vs baseline (must exceed) |
| `thresholds.judge_warn` / `judge_critical` | 0.25 / 0.50 | mean judge-score drop (1–5 scale) |
| `thresholds.category_warn` | 0.10 | any single category dropping this much → warn |
| `drift.window` | 7 | runs in the moving average |
| `drift.accuracy_drop` | 0.02 | window-vs-previous-window slide that counts as drift |
| `drift.min_strict_accuracy` | 0.80 | moving-average floor |

Before tightening a threshold, check the **noise floor**: run the same prompt twice and count flipped
cases (`python -m mrds eval --no-judge`, then compare the two runs). A threshold below the noise floor
makes CI flaky.

## Alerts

Channels are configured only through environment variables (a webhook URL or SMTP password in
`mrds.yaml` makes the loader refuse to start):

- **Slack:** `SLACK_WEBHOOK_URL` (an incoming webhook for the alert channel).
- **Email:** `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY` (`starttls`/`ssl`/`none`), `SMTP_USERNAME`,
  `SMTP_PASSWORD`, `SMTP_FROM`, `ALERT_EMAIL_TO` (comma separated). Gmail needs an app password.

`--notify` sends alerts for statuses in `alerts.notify_on` (default warn and fail) and always for slow
drift. A first run never alerts. A failing Slack or SMTP call is logged and never changes the exit code.
`--dry-run-notify` prints the payloads instead of sending.

## CI/CD

| Workflow | When | What |
|---|---|---|
| `tests` | every push and PR | offline unit tests; builds the Docker image and runs it |
| `model-eval` | every PR | if the PR touches `prompts/`, `golden/`, `src/mrds/`, `mrds.yaml` or `pyproject.toml`: evaluates against the approved baseline from main, posts a sticky PR comment, uploads the report, fails on exit code 1 or 2 |
| `eval-history` | push to main (same paths), Mondays 03:00 UTC, manual | full judged eval; approves the run unless it is a critical regression; stores the history database as the `mrds-history` artifact |

Required repository setup is in [Setting up the repository](#setting-up-the-repository).

**Baseline storage.** Runners are ephemeral, so the SQLite history travels as a GitHub Actions artifact:
each `eval-history` run downloads the previous `mrds-history`, adds its run, and re-uploads it; PR runs
download it read-only, and their own runs are discarded. The weekly schedule keeps the 90-day artifact
from expiring. If it ever expires, the next history run simply starts a new history.

**Speed.** Free runners have no GPU. PR evals skip the judge by default (category gate only); set the
repository variable `MRDS_PR_JUDGE=true` to judge PRs too. Models are cached between runs.

### Setting up the repository
1. Push the repository to GitHub.
2. Run **Actions → eval-history → Run workflow** once on `main` to create the first baseline.
3. **Settings → Branches → Add rule** for `main`: require the `model-eval` status check (and `unit`),
   require PRs before merging.
4. **Settings → Secrets and variables → Actions:** add `SLACK_WEBHOOK_URL` and/or the `SMTP_*` and
   `ALERT_EMAIL_TO` secrets. Optional variable: `MRDS_PR_JUDGE`.
5. **Settings → Actions → General → Workflow permissions:** "Read and write" is not needed; the
   workflows request what they use (`pull-requests: write` for the comment).

PRs from forks receive no secrets and a read-only token: they are still evaluated and gated, but post no
comment or alerts (the result is in the job summary).

## Architecture and decisions

```
prompts/*.yaml ─┐                      ┌─► SQLite (runs, case_results)
golden/v1.json ─┼─► runner ─► scoring ─┤
judge prompt  ──┘   (async,            └─► compare ─► verdict ─► report (HTML, Markdown)
                     shared client,                         └──► drift ─► alerts (Slack, email)
                     semaphore)                                         └► exit code ─► CI gate
```

Code lives in `src/mrds/`: `classifier` (feature under test), `golden`, `runner`, `judge`, `scoring`,
`storage`, `compare`, `drift`, `report` + `templates/`, `markdown`, `alerts`, `slack`, `emailer`, `cli`.

Decisions, and why:

- **Pass = strict category match.** The judge score is tracked as a separate dimension with its own
  thresholds. It is noisier than an exact match; mixing it into pass/fail would turn judge noise into
  "regressions".
- **One primary label plus `acceptable_categories`.** Ambiguous emails have a primary answer; defensible
  alternatives count only for lenient accuracy. Both are reported, so ambiguity is visible instead of
  hidden in the score.
- **Failed answers are failures, not exclusions.** Malformed output is what a user would have received.
  Network errors are retried; bad output never is (retrying until it parses would hide failures).
- **Outages are excluded, and make the run unreliable.** A case that still cannot reach Ollama after
  retries says nothing about the model: it is left out of every score and comparison, the run exits `2`,
  and it can never be approved. (Found the hard way: Ollama stopped during the first baseline and the
  last 5 cases were scored as model failures, understating accuracy by 3 points.)
- **Semver for the dataset.** Label changes are MAJOR and incomparable; additions are MINOR and compared
  on shared IDs. Otherwise a relabel would show up as a model regression.
- **Prompt hash next to the version label.** Catches content changes under an unchanged label.
- **Latency = Ollama compute time** (prompt + generation). Wall-clock time and even Ollama's
  `total_duration` include model loading and queueing, which measured the server's load, not the prompt
  (we saw 37 s total vs 2 s compute on the same request).
- **McNemar's exact test on flips.** Runs are paired (same cases), and only discordant pairs carry
  information. It contextualises the threshold verdict; it does not replace it, because a fixed
  threshold is easier to reason about in a PR.
- **Slow drift is separate from per-run checks.** Each PR is compared with the latest approved baseline,
  which moves with every approval, so a model that loses 1% per release passes every check. Drift
  compares the 7-run moving average of approved runs with the previous window and with a floor, using
  only runs on the same dataset major and judge version. Unapproved PR experiments are excluded.
- **A critical regression on main is not approved.** Otherwise it would become the new bar.
- **Secrets only from the environment;** alert channels never affect the exit code.
- **Self-contained HTML report** with inline SVG charts: it is a CI artifact opened offline, and
  autoescaping matters because the golden set contains `<script>`-like and `</email>` text on purpose.
- **Project files are found via `MRDS_HOME`** (the image sets it) or the working directory, never via
  `__file__`, so a normal `pip install` (Docker) works.

## Known limitations

- The golden dataset is LLM-generated and unreviewed (see above).
- The judge is the same 3B model it grades. Point `prompts/judge/v1.yaml` at a larger model for
  trustworthy summary scores (and bump the judge version).
- CPU-only CI is slow; a self-hosted GPU runner would allow judged PR evals.
- History lives in an artifact, not a database server: fine for one team, not for many concurrent
  pipelines.
