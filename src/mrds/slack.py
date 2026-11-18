"""Slack incoming-webhook alerts (Block Kit).

A Slack failure never fails the eval: the exit code reflects model quality,
not Slack's uptime. send() logs and returns False instead of raising.
"""

import logging

import httpx

from mrds.alerts import STATUS_EMOJI, Alert

log = logging.getLogger(__name__)


def build_message(alert: Alert) -> dict:
    emoji = STATUS_EMOJI.get(alert.status, "")
    blocks: list[dict] = [
        {"type": "header", "text": {"type": "plain_text", "text": alert.title[:150], "emoji": True}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"{emoji} *{alert.headline}*"}},
        {"type": "section", "fields": [
            {"type": "mrkdwn", "text": f"*{name}*\n{value}"} for name, value in alert.facts[:10]
        ]},
    ]
    if alert.details:
        blocks.append({"type": "section", "text": {"type": "mrkdwn",
                       "text": "\n".join(f"• {d}" for d in alert.details)[:2900]}})
    if alert.top_cases:
        blocks.append({"type": "section", "text": {"type": "mrkdwn",
                       "text": "*Regressed cases*\n" + "\n".join(f"`{c}`" for c in alert.top_cases)}})
    if alert.report_url:
        if alert.report_url.startswith(("http://", "https://")):
            blocks.append({"type": "actions", "elements": [{
                "type": "button", "text": {"type": "plain_text", "text": "Open full report"},
                "url": alert.report_url,
            }]})
        else:  # local path: Slack buttons need a URL
            blocks.append({"type": "context", "elements": [
                {"type": "mrkdwn", "text": f"Report: `{alert.report_url}`"}]})
    # `text` is the fallback shown in notifications and by clients without Block Kit.
    return {"text": f"{alert.title}: {alert.headline}", "blocks": blocks}


def send(webhook_url: str, message: dict, client: httpx.Client | None = None, timeout: float = 10) -> bool:
    owns = client is None
    client = client or httpx.Client(timeout=timeout)
    try:
        response = client.post(webhook_url, json=message)
        if response.status_code != 200:
            log.warning("Slack webhook returned %s: %s", response.status_code, response.text[:200])
            return False
        return True
    except httpx.HTTPError as exc:
        log.warning("Slack webhook failed: %r", exc)
        return False
    finally:
        if owns:
            client.close()
