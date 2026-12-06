"""
run.py – Launch driver_safety.py with a startup check of the Twilio settings.

driver_safety.py reads its Twilio settings from environment variables, or from
a `.env` file next to it (see `.env.example`). Never commit `.env`.

Required:
  TWILIO_SID    Account SID (starts with "AC")
  TWILIO_TOKEN  Auth Token
  TWILIO_FROM   Your Twilio phone number, E.164 format, e.g. +15551234567
  ALERT_TO      Number to alert, E.164 format, e.g. +919876543210

If a setting is missing or malformed, the app still runs but SMS is skipped.
"""
import re

import driver_safety

REQUIRED = ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "ALERT_TO")
E164 = re.compile(r"^\+[1-9]\d{6,14}$")


def check_config(cfg):
    """Return a list of problems with the Twilio settings (empty = OK)."""
    problems = [f"{k} is not set" for k in REQUIRED if not cfg[k]]
    if cfg["TWILIO_SID"] and not cfg["TWILIO_SID"].startswith("AC"):
        problems.append("TWILIO_SID should start with 'AC' (use the Account SID, not an API key SID)")
    for k in ("TWILIO_FROM", "ALERT_TO"):
        if cfg[k] and not E164.match(cfg[k]):
            problems.append(f"{k} must be in E.164 format, e.g. +15551234567 (no spaces or dashes)")
    return problems


def main():
    config = {k: getattr(driver_safety, k, "").strip() for k in REQUIRED}
    problems = check_config(config)

    if problems:
        print("WARNING: SMS alerts are DISABLED:")
        for problem in problems:
            print(f"   - {problem}")
        print("   Fill in .env (copy .env.example) and restart.\n")
        driver_safety.ALERT_TO = "(SMS disabled)"

        def sms_disabled(_secs):
            print("SMS skipped: Twilio credentials are not configured.")
            return False

        driver_safety.send_sms_alert = sms_disabled

    driver_safety.main()


if __name__ == "__main__":
    main()
