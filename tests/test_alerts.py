import json

import httpx
import pytest

from helpers import make_results, make_run
from mrds import emailer, slack
from mrds.alerts import build_run_alert, run_headline, should_alert_run
from mrds.compare import compare
from mrds.config import EmailSettings, Thresholds, load_settings


@pytest.fixture
def failing_comparison():
    base = make_results(100)
    cand = make_results(100, failing=set(range(10)))
    run = make_run("cand", cand)
    return run, compare(make_run("base", base), base, run, cand, Thresholds())


def test_headline_numbers(failing_comparison):
    run, c = failing_comparison
    assert run_headline(run, c) == "10 regressions detected, accuracy dropped from 100.0% to 90.0%"


def test_alert_policy(failing_comparison):
    _, c = failing_comparison
    assert should_alert_run(c, ["warn", "fail"])
    assert not should_alert_run(c, ["pass"])
    assert not should_alert_run(None, ["pass", "warn", "fail"])  # first run never alerts


def test_slack_message(failing_comparison):
    run, c = failing_comparison
    msg = slack.build_message(build_run_alert(run, c, "https://ci.example/run/1"))
    text = json.dumps(msg)
    assert msg["text"].startswith("FAIL")
    assert "10 regressions detected" in text
    assert "https://ci.example/run/1" in text
    assert "... and 7 more" in text  # only the top 3 cases are listed


def test_slack_local_report_path_is_not_a_button(failing_comparison):
    run, c = failing_comparison
    msg = slack.build_message(build_run_alert(run, c, "reports/x.html"))
    assert not any(b["type"] == "actions" for b in msg["blocks"])


def test_slack_send_posts_json():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text="ok")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert slack.send("https://hooks.slack.test/x", {"text": "hi"}, client=client)
    assert seen["body"] == {"text": "hi"}


def test_slack_failure_never_raises():
    def handler(request):
        raise httpx.ConnectError("down")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert slack.send("https://hooks.slack.test/x", {"text": "hi"}, client=client) is False
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as client:
        assert slack.send("https://hooks.slack.test/x", {"text": "hi"}, client=client) is False


EMAIL = EmailSettings(host="smtp.test", port=587, username="bot@test", password="pw",
                      sender="bot@test", recipients=["a@test", "b@test"])


def test_email_content_and_attachment(failing_comparison, tmp_path):
    run, c = failing_comparison
    report = tmp_path / "r.html"
    report.write_text("<html>report</html>", encoding="utf-8")
    msg = emailer.build_email(build_run_alert(run, c, str(report)), EMAIL, report)
    assert msg["Subject"].startswith("[mrds] FAIL")
    assert msg["To"] == "a@test, b@test"
    assert "10 regressions detected" in msg.get_body(("plain",)).get_content()
    assert [a.get_filename() for a in msg.iter_attachments()] == ["r.html"]


class FakeSMTP:
    instances: list["FakeSMTP"] = []
    fail = False

    def __init__(self, host, port, timeout=None, context=None):
        if FakeSMTP.fail:
            raise OSError("connection refused")
        self.host, self.port, self.calls = host, port, []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user, password))

    def send_message(self, msg):
        self.calls.append(("send", msg["Subject"]))


def test_email_send_uses_starttls_and_login(monkeypatch, failing_comparison):
    run, c = failing_comparison
    FakeSMTP.instances, FakeSMTP.fail = [], False
    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    msg = emailer.build_email(build_run_alert(run, c, None), EMAIL)
    assert emailer.send(msg, EMAIL)
    calls = FakeSMTP.instances[0].calls
    assert calls[0] == "starttls"
    assert calls[1] == ("login", "bot@test", "pw")
    assert calls[2][0] == "send"


def test_email_failure_never_raises(monkeypatch, failing_comparison):
    run, c = failing_comparison
    FakeSMTP.fail = True
    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    assert emailer.send(emailer.build_email(build_run_alert(run, c, None), EMAIL), EMAIL) is False
    FakeSMTP.fail = False


def test_secrets_are_rejected_in_settings_file(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text("alerts:\n  slack:\n    webhook_url: https://hooks.slack.com/x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SLACK_WEBHOOK_URL"):
        load_settings(bad, env={})


def test_secret_is_not_printed():
    s = load_settings(env={"SLACK_WEBHOOK_URL": "https://hooks.slack.com/services/SECRET"})
    assert "SECRET" not in repr(s)
