"""SMTP email alerts, alongside Slack.

Named `emailer` (not `email`) so it never shadows Python's standard `email` package.
Like Slack, a mail failure is logged and never fails the eval.
"""

import logging
import smtplib
import ssl
from email.message import EmailMessage
from html import escape
from pathlib import Path

from mrds.alerts import Alert
from mrds.config import EmailSettings

log = logging.getLogger(__name__)

STATUS_COLOR = {"pass": "#1f7a4d", "warn": "#9a6200", "fail": "#b42318", "drift": "#9a6200", "baseline": "#2f5bb7"}


def build_email(alert: Alert, settings: EmailSettings, report_path: Path | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = f"[mrds] {alert.title}"
    msg["From"] = settings.sender or settings.username
    msg["To"] = ", ".join(settings.recipients)

    lines = [alert.headline, ""]
    lines += [f"- {d}" for d in alert.details]
    lines += [""] + [f"{name}: {value}" for name, value in alert.facts]
    if alert.top_cases:
        lines += ["", "Regressed cases:"] + [f"  {c}" for c in alert.top_cases]
    if alert.report_url:
        lines += ["", f"Full report: {alert.report_url}"]
    msg.set_content("\n".join(lines))

    color = STATUS_COLOR.get(alert.status, "#333")
    facts = "".join(
        f"<tr><td style='color:#666;padding:2px 12px 2px 0'>{escape(n)}</td><td>{escape(v)}</td></tr>"
        for n, v in alert.facts
    )
    details = "".join(f"<li>{escape(d)}</li>" for d in alert.details)
    cases = "".join(f"<li><code>{escape(c)}</code></li>" for c in alert.top_cases)
    link = ""
    if alert.report_url and alert.report_url.startswith(("http://", "https://")):
        link = f"<p><a href='{escape(alert.report_url)}'>Open the full report</a></p>"
    elif report_path:
        link = "<p>The full HTML report is attached.</p>"
    msg.add_alternative(
        f"""<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;font-size:15px;color:#1d1d1b">
<p style="margin:0 0 4px;font-weight:700;color:{color}">{escape(alert.title)}</p>
<p style="font-size:17px;margin:0 0 12px"><strong>{escape(alert.headline)}</strong></p>
{f"<ul>{details}</ul>" if details else ""}
<table style="font-size:14px">{facts}</table>
{f"<p><strong>Regressed cases</strong></p><ul>{cases}</ul>" if cases else ""}
{link}
</div>""",
        subtype="html",
    )

    if report_path and settings.attach_report and report_path.exists():
        msg.add_attachment(report_path.read_bytes(), maintype="text", subtype="html",
                           filename=report_path.name)
    return msg


def send(msg: EmailMessage, settings: EmailSettings, timeout: float = 20) -> bool:
    try:
        if settings.security == "ssl":
            server = smtplib.SMTP_SSL(settings.host, settings.port, timeout=timeout,
                                      context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(settings.host, settings.port, timeout=timeout)
        with server:
            if settings.security == "starttls":
                server.starttls(context=ssl.create_default_context())
            if settings.username and settings.password:
                server.login(settings.username, settings.password.get_secret_value())
            server.send_message(msg)
        return True
    except (smtplib.SMTPException, OSError) as exc:
        log.warning("Email alert failed: %r", exc)
        return False
