"""Caregiver notification dispatch service (Email / SMS / WhatsApp + Local Demo Mode)."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()


def get_notification_capabilities() -> dict[str, bool]:
    """Inspect environment variables to determine configured external channels."""
    smtp_ready = bool(
        os.getenv("SMTP_HOST", "").strip()
        and os.getenv("SMTP_USER", "").strip()
        and os.getenv("SMTP_PASSWORD", "").strip()
    )
    twilio_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    twilio_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    sms_ready = bool(twilio_sid and twilio_token and os.getenv("TWILIO_SMS_FROM", "").strip())
    whatsapp_ready = bool(
        twilio_sid and twilio_token and os.getenv("TWILIO_WHATSAPP_FROM", "").strip()
    )
    return {
        "email_smtp": smtp_ready,
        "sms_twilio": sms_ready,
        "whatsapp_twilio": whatsapp_ready,
    }


def dispatch_caregiver_notification(
    *,
    channel: str,
    recipient: str,
    subject: str,
    message: str,
) -> dict[str, Any]:
    """Send notification via configured external service or log in Local Demonstration Mode."""
    caps = get_notification_capabilities()
    norm_channel = channel.strip().lower()

    if norm_channel == "email" and caps["email_smtp"] and recipient:
        try:
            host = os.getenv("SMTP_HOST", "").strip()
            port = int(os.getenv("SMTP_PORT", "587"))
            user = os.getenv("SMTP_USER", "").strip()
            password = os.getenv("SMTP_PASSWORD", "").strip()
            sender = os.getenv("SMTP_FROM_EMAIL", user).strip()

            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = sender
            msg["To"] = recipient
            msg.set_content(message)

            with smtplib.SMTP(host, port, timeout=10) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(msg)
            return {
                "delivered": True,
                "mode": "live",
                "channel": "Email (SMTP)",
                "status": f"Sent via SMTP to {recipient}",
            }
        except Exception as exc:
            return {
                "delivered": False,
                "mode": "error_fallback",
                "channel": "Email (SMTP)",
                "status": f"SMTP error ({exc}) — logged locally only",
            }

    if norm_channel in ("sms", "whatsapp") and recipient:
        use_wa = norm_channel == "whatsapp"
        if (use_wa and caps["whatsapp_twilio"]) or (not use_wa and caps["sms_twilio"]):
            try:
                sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
                token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
                from_num = os.getenv(
                    "TWILIO_WHATSAPP_FROM" if use_wa else "TWILIO_SMS_FROM", ""
                ).strip()
                to_num = f"whatsapp:{recipient}" if (use_wa and not recipient.startswith("whatsapp:")) else recipient
                from_fmt = f"whatsapp:{from_num}" if (use_wa and not from_num.startswith("whatsapp:")) else from_num
                url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
                resp = requests.post(
                    url,
                    data={"From": from_fmt, "To": to_num, "Body": f"{subject}\n{message}"},
                    auth=(sid, token),
                    timeout=10,
                )
                if resp.ok:
                    return {
                        "delivered": True,
                        "mode": "live",
                        "channel": "WhatsApp (Twilio)" if use_wa else "SMS (Twilio)",
                        "status": f"Sent to {recipient}",
                    }
                return {
                    "delivered": False,
                    "mode": "error_fallback",
                    "channel": "WhatsApp (Twilio)" if use_wa else "SMS (Twilio)",
                    "status": f"Twilio HTTP {resp.status_code} — logged locally only",
                }
            except Exception as exc:
                return {
                    "delivered": False,
                    "mode": "error_fallback",
                    "channel": "WhatsApp (Twilio)" if use_wa else "SMS (Twilio)",
                    "status": f"Twilio error ({exc}) — logged locally only",
                }

    return {
        "delivered": False,
        "mode": "demonstration",
        "channel": channel or "Local Demo Log",
        "status": f"Local Demonstration Mode ({channel or 'Log'}) — no external message sent",
    }
