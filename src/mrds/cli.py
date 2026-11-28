"""Command line entry point: python -m mrds <command>.

Exit codes (what CI uses to block merges):
  0  pass or warn (drift warnings never change the exit code)
  1  critical regression (fail)
  2  could not evaluate (bad arguments, Ollama unreachable, incomparable baseline)
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from mrds import emailer, slack
from mrds.alerts import Alert, build_drift_alert, build_run_alert, should_alert_drift, should_alert_run
from mrds.compare import Comparison, IncomparableRunsError, Status, compare
from mrds.config import Settings, load_settings
from mrds.drift import DriftResult, DriftStatus, detect_drift
from mrds.golden import GoldenDataset, load_golden_dataset
from mrds.judge import load_judge_config
from mrds.markdown import render_markdown
from mrds.prompts import resolve_prompt
from mrds.report import render_report, write_report
from mrds.scoring import CaseResult, RunSummary
from mrds.storage import RunRecord, Store

EXIT_OK, EXIT_CRITICAL, EXIT_ERROR = 0, 1, 2
ALL_RUNS = 10_000


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value: float | None, fmt: str = ".2f") -> str:
    return "n/a" if value is None else format(value, fmt)


def _signed(value: float | None, pct: bool = False) -> str:
    if value is None:
        return ""
    return f"({value:+.1%})" if pct else f"({value:+.2f})"


# --- console output ----------------------------------------------------------

def print_summary(run: RunRecord) -> None:
    s: RunSummary = run.summary
    print(f"\nRun {run.run_id}")
    print(f"  prompt {run.prompt_version} ({run.prompt_hash[:12]})  model {run.model}  "
          f"dataset {run.dataset_version}  judge {run.judge_version or 'off'}")
    print(f"  strict {_pct(s.strict_accuracy)}  lenient {_pct(s.lenient_accuracy)}  "
          f"judge {_num(s.judge_mean)}  errors {s.n_errors}/{s.n_cases}"
          + (f"  OUTAGES {s.n_infra_errors} (excluded)" if s.n_infra_errors else ""))
    print(f"  latency p50 {_num(s.latency_p50_ms, '.0f')} ms  p95 {_num(s.latency_p95_ms, '.0f')} ms  "
          f"tokens/case {_num(s.mean_total_tokens, '.0f')}")
    print("  per category: " + "  ".join(f"{k} {_pct(v)}" for k, v in s.per_category.items()))


def print_comparison(c: Comparison) -> None:
    print(f"\nCompared with baseline {c.baseline_run_id} on {c.shared_cases} shared cases")
    rows = [
        ("strict accuracy", c.strict_accuracy, True),
        ("lenient accuracy", c.lenient_accuracy, True),
        ("mean judge score", c.judge_mean, False),
    ]
    for name, m, pct in rows:
        fmt = _pct if pct else _num
        print(f"  {name:<17} {fmt(m.baseline):>7} -> {fmt(m.candidate):>7} {_signed(m.delta, pct)}")
    for cat, m in c.per_category.items():
        print(f"  {cat:<17} {_pct(m.baseline):>7} -> {_pct(m.candidate):>7} {_signed(m.delta, True)}")

    print(f"  regressions {len(c.regressions)}  improvements {len(c.improvements)}  "
          f"summary drops {len(c.summary_drops)}  McNemar p={c.mcnemar_p_value:.3f}")
    for flip in c.regressions:
        b, n = flip.baseline, flip.candidate
        new = n.predicted_category.value if n.predicted_category else f"ERROR: {n.error}"
        print(f"    - {flip.case_id} expected {flip.expected_category.value}: "
              f"{b.predicted_category.value if b.predicted_category else '?'} -> {new}")
    if c.infra_excluded:
        print(f"  excluded (outage in either run): {', '.join(c.infra_excluded)}")
    if c.only_in_baseline or c.only_in_candidate:
        print(f"  not compared: {len(c.only_in_baseline)} only in baseline, "
              f"{len(c.only_in_candidate)} only in candidate")

    print(f"\nVERDICT: {c.verdict.status.value.upper()}")
    for reason in c.verdict.reasons:
        print(f"  - {reason}")


def print_drift(d: DriftResult) -> None:
    label = {DriftStatus.OK: "ok", DriftStatus.DRIFT: "SLOW DRIFT",
             DriftStatus.INSUFFICIENT_DATA: "not enough data"}[d.status]
    print(f"\nDrift ({d.window}-run moving average, {d.runs_considered} approved runs): {label}")
    for reason in d.reasons:
        print(f"  - {reason}")


def _progress(done: int, total: int, result: CaseResult) -> None:
    mark = "ok" if result.strict_pass else ("ERR" if result.error else "miss")
    print(f"\r  [{done:>3}/{total}] {result.case_id} {mark:<4}", end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


# --- shared steps ------------------------------------------------------------

def resolve_baseline(store: Store, spec: str, run: RunRecord) -> tuple[RunRecord | None, str]:
    if spec == "none":
        return None, "baseline disabled"
    if spec in ("approved", "latest"):
        found = store.find_baseline(run.dataset_major, run.run_id, approved_only=True) if spec == "approved" else None
        if found:
            return found, "latest approved run"
        found = store.find_baseline(run.dataset_major, run.run_id, approved_only=False)
        note = "previous run" if spec == "latest" else "no approved run yet, using the previous run"
        return found, note if found else "no earlier run on this dataset version (first run)"
    return store.get_run(spec), "explicit run id"


def _load_dataset_quietly(path: str) -> GoldenDataset | None:
    try:
        return load_golden_dataset(Path(path))
    except (OSError, ValueError):
        return None


def build_report(store: Store, settings: Settings, run: RunRecord, results: list[CaseResult],
                 comparison: Comparison | None, drift: DriftResult | None,
                 dataset: GoldenDataset | None, out: Path) -> Path:
    html = render_report(run, results, comparison, store.list_runs(settings.report.history),
                         dataset, drift)
    return write_report(html, out)


def dispatch(alerts: list[Alert], settings: Settings, report_path: Path | None, dry_run: bool) -> None:
    """Send each alert to every configured channel. Never raises."""
    if not alerts:
        print("\nAlerts: nothing to send (status not in alerts.notify_on, no drift)")
        return
    sl, em = settings.alerts.slack, settings.alerts.email
    if not dry_run and not sl.configured and not em.configured:
        print("\nAlerts: no channel configured (set SLACK_WEBHOOK_URL and/or SMTP_HOST + ALERT_EMAIL_TO)")
        return
    for alert in alerts:
        if dry_run or sl.configured:
            message = slack.build_message(alert)
            if dry_run:
                print(f"\n[dry run] Slack payload for {alert.kind.value} alert:")
                print(json.dumps(message, indent=2, ensure_ascii=False))
            else:
                ok = slack.send(sl.webhook_url.get_secret_value(), message)
                print(f"\nSlack {alert.kind.value} alert: {'sent' if ok else 'FAILED (see warning above)'}")
        if dry_run or em.configured:
            msg = emailer.build_email(alert, em, report_path)
            if dry_run:
                print(f"\n[dry run] Email for {alert.kind.value} alert to {msg['To'] or '(no recipients)'}:")
                print(f"Subject: {msg['Subject']}")
                print(msg.get_body(preferencelist=("plain",)).get_content())
            else:
                ok = emailer.send(msg, em)
                print(f"Email {alert.kind.value} alert: {'sent' if ok else 'FAILED (see warning above)'}")


def collect_alerts(settings: Settings, run: RunRecord, comparison: Comparison | None,
                   drift: DriftResult | None, report_url: str | None, force: bool) -> list[Alert]:
    alerts = []
    if force or should_alert_run(comparison, settings.alerts.notify_on):
        alerts.append(build_run_alert(run, comparison, report_url))
    if should_alert_drift(drift):
        alerts.append(build_drift_alert(drift, report_url))
    return alerts


# --- commands ----------------------------------------------------------------

def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    if args.concurrency:
        settings.runner.concurrency = args.concurrency
    config = resolve_prompt(args.prompt)
    dataset_path = settings.resolve(Path(args.dataset) if args.dataset else settings.dataset.path)
    dataset = load_golden_dataset(dataset_path)
    judge_config = None
    if settings.judge.enabled and not args.no_judge:
        judge_config = load_judge_config(settings.judge.version)

    n = min(args.limit or len(dataset.cases), len(dataset.cases))
    print(f"Evaluating prompt {config.version} on {n} cases "
          f"(judge {'on' if judge_config else 'off'}, concurrency {settings.runner.concurrency})",
          file=sys.stderr)

    from mrds.runner import run_eval  # imported here so other commands start fast

    run, results = asyncio.run(run_eval(
        config, dataset, settings, judge_config,
        dataset_path=str(dataset_path), limit=args.limit,
        progress=None if args.quiet else _progress,
    ))

    n_infra = run.summary.n_infra_errors
    if n_infra == run.summary.n_cases:
        first = next((r.error for r in results if r.error), "unknown")
        print(f"\nEvery case failed; not saving the run. First error: {first}", file=sys.stderr)
        return EXIT_ERROR
    if n_infra:
        print(f"\nWARNING: {n_infra} cases hit an Ollama outage after retries. They are excluded "
              "from scores; the run is saved but cannot be approved, and exits with code 2.",
              file=sys.stderr)

    comparison = None
    with Store(settings.resolve(settings.storage.db_path)) as store:
        store.save_run(run, results)
        if args.approve and not n_infra:
            store.approve(run.run_id)
            run.approved = True
        elif args.approve:
            print("Not approving: a run with outages must not become the baseline.", file=sys.stderr)
        print_summary(run)

        try:
            baseline, why = resolve_baseline(store, args.baseline, run)
        except KeyError as exc:
            print(f"\n{exc}", file=sys.stderr)
            return EXIT_ERROR
        print(f"\nBaseline: {baseline.run_id if baseline else 'none'} ({why})")
        if baseline:
            try:
                comparison = compare(baseline, store.get_results(baseline.run_id),
                                     run, results, settings.thresholds)
            except IncomparableRunsError as exc:
                print(f"Cannot compare: {exc}", file=sys.stderr)
                return EXIT_ERROR
            print_comparison(comparison)

        drift = detect_drift(store.list_runs(ALL_RUNS), settings.drift)
        print_drift(drift)

        report_path = None
        if not args.no_report:
            out = Path(args.report) if args.report else settings.resolve(settings.report.dir) / f"{run.run_id}.html"
            report_path = build_report(store, settings, run, results, comparison, drift, dataset, out)
            print(f"\nReport: {report_path}")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run": run.model_dump(mode="json"),
            "comparison": comparison.model_dump(mode="json") if comparison else None,
            "drift": drift.model_dump(mode="json"),
            "report_path": str(report_path) if report_path else None,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out}")

    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(run, comparison, drift, args.report_url), encoding="utf-8")
        print(f"Wrote {out}")

    if args.notify or args.dry_run_notify:
        report_url = args.report_url or (str(report_path) if report_path else None)
        alerts = collect_alerts(settings, run, comparison, drift, report_url, args.alert_always)
        dispatch(alerts, settings, report_path, dry_run=args.dry_run_notify)

    if comparison and comparison.verdict.status is Status.FAIL:
        return EXIT_CRITICAL
    if n_infra:
        return EXIT_ERROR
    return EXIT_OK


def cmd_runs(args: argparse.Namespace, settings: Settings) -> int:
    with Store(settings.resolve(settings.storage.db_path)) as store:
        runs = store.list_runs(args.limit)
    if not runs:
        print("No runs yet.")
    for r in runs:
        s = r.summary
        print(f"{r.run_id}  {'*' if r.approved else ' '} prompt {r.prompt_version:<4} "
              f"dataset {r.dataset_version:<6} n={s.n_cases:<4} strict {_pct(s.strict_accuracy):>6} "
              f"judge {_num(s.judge_mean):>4}  {r.git_branch or ''}")
    print("(* = approved baseline)")
    return EXIT_OK


def cmd_approve(args: argparse.Namespace, settings: Settings) -> int:
    with Store(settings.resolve(settings.storage.db_path)) as store:
        try:
            store.approve(args.run_id)
        except KeyError as exc:
            print(exc, file=sys.stderr)
            return EXIT_ERROR
    print(f"Approved {args.run_id} as a baseline.")
    return EXIT_OK


def cmd_compare(args: argparse.Namespace, settings: Settings) -> int:
    with Store(settings.resolve(settings.storage.db_path)) as store:
        try:
            base, cand = store.get_run(args.baseline), store.get_run(args.candidate)
            comparison = compare(base, store.get_results(base.run_id),
                                 cand, store.get_results(cand.run_id), settings.thresholds)
        except (KeyError, IncomparableRunsError) as exc:
            print(exc, file=sys.stderr)
            return EXIT_ERROR
    print_comparison(comparison)
    return EXIT_CRITICAL if comparison.verdict.status is Status.FAIL else EXIT_OK


def cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    """Regenerate the HTML report for any stored run."""
    with Store(settings.resolve(settings.storage.db_path)) as store:
        try:
            run = store.get_run(args.run_id)
            results = store.get_results(run.run_id)
            baseline, why = resolve_baseline(store, args.baseline, run)
            comparison = None
            if baseline:
                comparison = compare(baseline, store.get_results(baseline.run_id), run, results,
                                     settings.thresholds)
        except (KeyError, IncomparableRunsError) as exc:
            print(exc, file=sys.stderr)
            return EXIT_ERROR
        drift = detect_drift(store.list_runs(ALL_RUNS), settings.drift)
        out = Path(args.out) if args.out else settings.resolve(settings.report.dir) / f"{run.run_id}.html"
        path = build_report(store, settings, run, results, comparison, drift,
                            _load_dataset_quietly(run.dataset_path), out)
    print(f"Baseline: {baseline.run_id if baseline else 'none'} ({why})")
    print(f"Report: {path}")
    return EXIT_OK


def cmd_drift(args: argparse.Namespace, settings: Settings) -> int:
    with Store(settings.resolve(settings.storage.db_path)) as store:
        drift = detect_drift(store.list_runs(ALL_RUNS), settings.drift)
    print_drift(drift)
    if args.notify or args.dry_run_notify:
        alerts = [build_drift_alert(drift, args.report_url)] if should_alert_drift(drift) else []
        dispatch(alerts, settings, None, dry_run=args.dry_run_notify)
    return EXIT_OK


def cmd_models(args: argparse.Namespace, settings: Settings) -> int:
    """Print the Ollama models an eval needs (prompt + judge), one per line, for `ollama pull`."""
    models = [resolve_prompt(args.prompt).model]
    if settings.judge.enabled:
        models.append(load_judge_config(settings.judge.version).model)
    print("\n".join(dict.fromkeys(models)))
    return EXIT_OK


def cmd_notify_test(args: argparse.Namespace, settings: Settings) -> int:
    """Send a harmless test alert to check the Slack/SMTP configuration."""
    alert = Alert(kind="run", status="pass", title="TEST: mrds alert configuration",
                  headline="If you can read this, alerts are configured correctly.",
                  details=[], facts=[("Sent by", "python -m mrds notify-test")], top_cases=[])
    dispatch([alert], settings, None, dry_run=args.dry_run)
    return EXIT_OK


# --- parser ------------------------------------------------------------------

def _add_notify_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--notify", action="store_true", help="send alerts to configured Slack/email")
    p.add_argument("--dry-run-notify", action="store_true", help="print alert payloads instead of sending")
    p.add_argument("--report-url", default=None, help="link used in alerts (e.g. the CI run URL)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrds", description="Model Regression Detection System")
    parser.add_argument("--settings", type=Path, default=None, help="settings YAML (default: mrds.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="run the golden dataset, compare, report, alert")
    ev.add_argument("--prompt", default="current", help="'current', a version like v2, or a YAML path")
    ev.add_argument("--dataset", default=None, help="golden dataset JSON (default from settings)")
    ev.add_argument("--baseline", default="approved",
                    help="'approved' (default), 'latest', 'none', or a run id")
    ev.add_argument("--no-judge", action="store_true", help="skip summary judging (faster)")
    ev.add_argument("--limit", type=int, default=None, help="only the first N cases")
    ev.add_argument("--concurrency", type=int, default=None)
    ev.add_argument("--approve", action="store_true", help="mark this run as an approved baseline")
    ev.add_argument("--json-out", default=None, help="write run + comparison + drift as JSON")
    ev.add_argument("--markdown-out", default=None, help="write a Markdown summary (PR comment)")
    ev.add_argument("--report", default=None, help="HTML report path (default reports/<run_id>.html)")
    ev.add_argument("--no-report", action="store_true")
    ev.add_argument("--alert-always", action="store_true", help="alert even when the status is pass")
    ev.add_argument("--quiet", action="store_true", help="no progress output")
    _add_notify_flags(ev)
    ev.set_defaults(func=cmd_eval)

    runs = sub.add_parser("runs", help="list recent runs")
    runs.add_argument("--limit", type=int, default=20)
    runs.set_defaults(func=cmd_runs)

    ap = sub.add_parser("approve", help="mark a run as an approved baseline")
    ap.add_argument("run_id")
    ap.set_defaults(func=cmd_approve)

    cp = sub.add_parser("compare", help="compare two stored runs")
    cp.add_argument("baseline")
    cp.add_argument("candidate")
    cp.set_defaults(func=cmd_compare)

    rp = sub.add_parser("report", help="regenerate the HTML report for a stored run")
    rp.add_argument("run_id")
    rp.add_argument("--baseline", default="approved")
    rp.add_argument("--out", default=None)
    rp.set_defaults(func=cmd_report)

    dr = sub.add_parser("drift", help="check slow drift over approved runs")
    _add_notify_flags(dr)
    dr.set_defaults(func=cmd_drift)

    md = sub.add_parser("models", help="list the Ollama models an eval needs")
    md.add_argument("--prompt", default="current")
    md.set_defaults(func=cmd_models)

    nt = sub.add_parser("notify-test", help="send a test alert to check Slack/SMTP settings")
    nt.add_argument("--dry-run", action="store_true")
    nt.set_defaults(func=cmd_notify_test)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    settings = load_settings(args.settings) if args.settings else load_settings()
    return args.func(args, settings)
